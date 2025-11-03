"""
tracker.py — UAV-mounted tracking of a moving ground target using Diffusion + EKF fusion
----------------------------------------------------------------------------------------

Overview
--------
This simulation models a UAV (unmanned aerial vehicle) flying along a curved,
quarter-circle arc while tracking a moving ground target — such as a race car.
The UAV carries a sensor that measures range, bearing, and elevation to the
target at each timestep.

The system fuses these noisy measurements using:
  1. **Conditional diffusion denoising** — to smooth nonlinear angular noise
     (especially during aggressive turns or occlusions),
  2. **Extended Kalman Filter (EKF)** — for recursive 3D state estimation
     (position and velocity) of the target.

Conceptually
------------
Think of a drone orbiting above a race track, maintaining visual contact
with a moving car. The drone’s onboard AI continuously estimates the car’s
trajectory, even as the viewing angle changes or noise increases.

Pipeline
--------
True target motion → Noisy range–bearing–elevation → Diffusion Denoiser →
EKF Fusion → 3D Estimated Track

Outputs
-------
- 3D Trajectory:
    - Blue: True ground target (e.g., race car)
    - Orange: EKF + Diffusion fused estimate
    - Green: UAV flight path (sensor position)
- 2D Metrics Dashboard:
    - Position error, velocity error, NEES, RMS error

Run
---
$ python tracker.py

Notes
-----
- The UAV acts only as a moving observer, not an estimated object.
- Diffusion improves angular measurement stability for better tracking.
- Both 3D and 2D plots pop up automatically at the end of each run.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import deque

from src.config import Config
from src.dynamics import nearly_constant_velocity_F, process_Q, simulate_target, simulate_uav_path
from src.sensors import h_range_bearing_elev, add_sensor_noise, R_matrix, H_jacobian
from src.ekf import EKF
from src.diffusion import ConditionalDDPM
from src.plots import plot_2d_all_in_one, plot_3d_traj

# ---------- helpers ----------
def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)

def wrap_to_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def cov_from_samples(samples, mean):
    """Covariance of [range,bearing,elev] samples with angle wrapping around mean."""
    X = samples.copy()
    X[:,1] = mean[1] + wrap_to_pi(X[:,1] - mean[1])
    X[:,2] = mean[2] + wrap_to_pi(X[:,2] - mean[2])
    C = np.cov(X.T)
    return C + np.diag([1e-4, 1e-6, 1e-6])  # tiny floors

def running_mean(dq):
    return float(np.mean(dq)) if len(dq) else 0.0

# ---------- main ----------
def main():
    cfg = Config()
    set_seed(cfg.sim.seed)
    dt, N = cfg.sim.dt, cfg.sim.steps

    # dynamics (slightly higher Q for consistency)
    F = nearly_constant_velocity_F(dt)
    Q = process_Q(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel) * 2.0

    # initial target + observer path
    x0 = np.array([-50.0, -30.0, 20.0, 1.2, 0.8, 0.2])
    P0 = np.diag([40,40,40, 6,6,6]).astype(float)
    xs_true = simulate_target(x0, F, Q, N, np.random.default_rng(cfg.sim.seed+1))
    uav_pos = simulate_uav_path(N, dt, center_xyz=(x0[0], x0[1], x0[2]))

    # measurements (true + noisy)
    R_nom = R_matrix(cfg.noise.meas_sigma_range, cfg.noise.meas_sigma_bearing, cfg.noise.meas_sigma_elev)
    rng_meas = np.random.default_rng(cfg.sim.seed+2)
    Z_true  = np.vstack([h_range_bearing_elev(xs_true[k], uav_pos[k]) for k in range(N)])
    Z_noisy = np.vstack([add_sensor_noise(Z_true[k],
                                          cfg.noise.meas_sigma_range,
                                          cfg.noise.meas_sigma_bearing,
                                          cfg.noise.meas_sigma_elev,
                                          rng_meas) for k in range(N)])

    # diffusion: learn z_noisy + r_sensor → z_clean (measurement-space)
    ddpm = None
    if cfg.diff.use:
        cond    = np.hstack([Z_noisy, uav_pos])  # (N,6)
        targets = Z_true
        ddpm = ConditionalDDPM(T=cfg.diff.T, hidden=cfg.diff.hidden, lr=cfg.diff.lr)
        ddpm.fit(targets, cond, epochs=max(3, cfg.diff.epochs), batch=cfg.diff.batch)

    # EKF
    ekf = EKF(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel)
    x, P = x0.copy(), P0.copy()

    # fusion knobs (stable defaults)
    M_SAMPLES    = 48
    alpha_r      = 0.10        # base diffusion weight: range (very conservative)
    alpha_ang    = 0.45        # base diffusion weight: angles
    drange_max   = 2.0         # max range step [m]
    dangle_max   = 0.015       # max angle step [rad] ~0.86°
    range_floor  = 6.0
    inflate_base = np.diag([0.9**2, 0.018**2, 0.018**2])
    gate         = 13.8        # chi^2(3) ~99.5%
    gamma_innov  = 0.45        # add γ*y*y^T to R
    ETA_UPDATE   = 0.55        # damp EKF posterior toward prior
    BIAS_WIN     = 20          # denoiser bias cancel window
    LOS_RATE_HI  = 0.05        # rad/s: high maneuver
    LOS_RATE_LO  = 0.02        # rad/s: steady

    # running bias (denoised - raw)
    bias_r = deque(maxlen=BIAS_WIN)
    bias_b = deque(maxlen=BIAS_WIN)
    bias_e = deque(maxlen=BIAS_WIN)

    # LOS-rate memory
    prev_z_raw = None

    # logs
    X_est, errs_pos, errs_vel, nees = [], [], [], []

    # ---------- filter loop ----------
    for k in range(N):
        # predict
        x_prior, P_prior = ekf.predict(x, P)
        z_raw    = Z_noisy[k]
        r_sensor = uav_pos[k]

        # estimate LOS angular rate from raw meas
        los_rate = 0.0
        if prev_z_raw is not None:
            d_b = wrap_to_pi(z_raw[1] - prev_z_raw[1])
            d_e = wrap_to_pi(z_raw[2] - prev_z_raw[2])
            los_rate = np.sqrt(d_b*d_b + d_e*d_e) / dt
        prev_z_raw = z_raw

        if ddpm is not None:
            # diffusion sampling
            cond_step = np.hstack([z_raw, r_sensor])[None, :]
            S = np.vstack([ddpm.sample(cond=cond_step)[0] for _ in range(M_SAMPLES)])

            # mean (wrap angles around RAW for local continuity)
            z_mean = S.mean(axis=0)
            z_mean[1] = z_raw[1] + wrap_to_pi(z_mean[1] - z_raw[1])
            z_mean[2] = z_raw[2] + wrap_to_pi(z_mean[2] - z_raw[2])

            # tight per-channel clamps
            z_mean[0] = np.clip(z_mean[0], z_raw[0]-drange_max, z_raw[0]+drange_max)
            z_mean[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean[1]-z_raw[1]), -dangle_max, dangle_max)
            z_mean[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean[2]-z_raw[2]), -dangle_max, dangle_max)
            z_mean[0] = max(z_mean[0], range_floor)

            # bias cancel (denoised - raw, sliding window)
            bias_r.append(float(z_mean[0] - z_raw[0]))
            bias_b.append(float(wrap_to_pi(z_mean[1] - z_raw[1])))
            bias_e.append(float(wrap_to_pi(z_mean[2] - z_raw[2])))
            z_mean_bc = z_mean.copy()
            z_mean_bc[0] -= running_mean(bias_r)
            z_mean_bc[1] -= running_mean(bias_b)
            z_mean_bc[2] -= running_mean(bias_e)

            # empirical covariance
            R_emp = cov_from_samples(S, z_mean)

            # --- adaptive trust based on maneuvering (LOS-rate) ---
            alpha_r_eff   = alpha_r
            alpha_ang_eff = alpha_ang
            dangle_eff    = dangle_max
            inflate_eff   = inflate_base.copy()

            if los_rate > LOS_RATE_HI:
                # turning hard: trust diffusion less, clamp angles tighter, inflate more
                alpha_r_eff   *= 0.6
                alpha_ang_eff *= 0.6
                dangle_eff    *= 0.6
                inflate_eff  += np.diag([0.3**2, 0.01**2, 0.01**2])
            elif los_rate < LOS_RATE_LO:
                # steady: allow a touch more angular help (still capped)
                alpha_ang_eff = min(alpha_ang_eff * 1.1, 0.5)

            # re-apply per-channel clamps using dangle_eff
            z_mean_bc[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean_bc[1]-z_raw[1]), -dangle_eff, dangle_eff)
            z_mean_bc[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean_bc[2]-z_raw[2]), -dangle_eff, dangle_eff)

            # channel-wise conservative blend
            z_cand = z_raw.copy()
            z_cand[0] = (1-alpha_r_eff  )*z_raw[0] + alpha_r_eff  *z_mean_bc[0]
            z_cand[1] = (1-alpha_ang_eff)*z_raw[1] + alpha_ang_eff*z_mean_bc[1]
            z_cand[2] = (1-alpha_ang_eff)*z_raw[2] + alpha_ang_eff*z_mean_bc[2]

            # candidate R
            R_cand = R_emp + inflate_eff

            # gate vs predicted measurement
            z_pred  = h_range_bearing_elev(x_prior, r_sensor)
            H       = H_jacobian(x_prior, r_sensor)
            S_innov = H @ P_prior @ H.T + R_cand
            y       = z_cand - z_pred
            y[1]    = wrap_to_pi(y[1]); y[2] = wrap_to_pi(y[2])
            maha    = float(y.T @ np.linalg.inv(S_innov) @ y)

            # if innovation already big, back off diffusion & inflate more
            if maha > gate/2:
                z_cand = z_raw + 0.5*(z_cand - z_raw)
                R_cand = R_cand + inflate_base

            if maha <= gate:
                z_upd, R_upd = z_cand, R_cand + gamma_innov*np.outer(y, y)
            else:
                z_upd, R_upd = z_raw, R_nom + 2.0*inflate_base
        else:
            z_upd, R_upd = z_raw, R_nom

        # EKF update, then damp (stronger damping in last 40% of the run)
        x_post, P_post, _, _ = ekf.update(x_prior, P_prior, z_upd, r_sensor, R_upd, h_func=h_range_bearing_elev)
        eta = ETA_UPDATE if k < 0.6*N else max(0.5, ETA_UPDATE - 0.1)
        x = x_prior + eta*(x_post - x_prior)
        P = (1-eta)*P_prior + eta*P_post + 1e-6*np.eye(6)

        # logs
        X_est.append(x.copy())
        e = x - xs_true[k]
        errs_pos.append(e[:3]); errs_vel.append(e[3:])
        nees.append(e @ np.linalg.inv(P + 1e-9*np.eye(6)) @ e)

    # ---------- plots ----------
    X_est   = np.vstack(X_est)
    errs_pos= np.vstack(errs_pos)
    errs_vel= np.vstack(errs_vel)
    nees    = np.array(nees)

    t = np.arange(N)*dt
    rms_pos = np.sqrt(np.mean(errs_pos**2, axis=1))
    rms_vel = np.sqrt(np.mean(errs_vel**2, axis=1))

    plot_3d_traj(xs_true[:,:3], X_est[:,:3], uav_pos, save_dir=cfg.plot.save_dir)
    plot_2d_all_in_one(t, errs_pos, errs_vel, nees, rms_pos, rms_vel, save_dir=cfg.plot.save_dir)
    plt.show()
    print("saved: uav_2d_metrics.png, uav_3d_traj.png")

if __name__ == "__main__":
    main()
