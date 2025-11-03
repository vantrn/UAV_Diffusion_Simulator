"""
follow.py — “rocket follows rocket” (pursuit) with diffusion+EKF

Overview
--------
Two rockets: a target and a pursuer. The pursuer has a sensor at its nose.
We denoise raw measurements with a conditional diffusion model and fuse with EKF.
The pursuer uses a range-dependent PD guidance (stronger far, softer near) with
acceleration and speed limits.

Why diffusion?
--------------
Angles are highly non-linear near crossing; diffusion produces smooth pseudo-obs
that stabilize EKF innovations and reduce zig-zagging.

Outputs
-------
- Popup figures: 3D trajectories (true target, EKF estimate, pursuer),
  plus a 3-panel 2D dashboard (range-to-go, closing speed, accel norm).

Run
---
$ python follow.py
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import deque

from src.config import Config
from src.dynamics import nearly_constant_velocity_F, process_Q, simulate_target, step_follower
from src.sensors import h_range_bearing_elev, add_sensor_noise, R_matrix, H_jacobian
from src.ekf import EKF
from src.diffusion import ConditionalDDPM
from src.controllers import pd_pursuit_control
from src.plots import plot_3d_follow, plot_2d_follow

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
    return C + np.diag([1e-4, 1e-6, 1e-6])  # tiny floors to avoid overconfidence

def running_mean(dq):
    return float(np.mean(dq)) if len(dq) else 0.0

# ---------- main ----------
def main():
    cfg = Config()
    set_seed(cfg.sim.seed)
    dt, N = cfg.sim.dt, cfg.sim.steps

    # Target dynamics (slightly higher Q = less rigid, more consistent)
    F = nearly_constant_velocity_F(dt)
    Q = process_Q(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel) * 2.0

    # Target truth (blue)
    x0_t = np.array([-50.0, -30.0, 20.0,  8.0, 0.0, 2.0])
    X_true = simulate_target(x0_t, F, Q, N, np.random.default_rng(cfg.sim.seed+10))

    # Pursuer/rocket initial state (green)
    x_p = np.array([-120.0, -50.0, 40.0,  25.0, 3.0, -1.0])
    A_MAX, V_MAX = 12.0, 80.0          # accel and speed limits (tune to your platform)
    rng_acc = np.random.default_rng(cfg.sim.seed+21)

    # EKF (orange) initial belief about target
    ekf = EKF(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel)
    x_hat = x0_t.copy()
    P_hat = np.diag([80,80,80, 20,20,20]).astype(float)  # soft init so it can converge

    # Sensor noise model + noisy measurements
    R_nom = R_matrix(cfg.noise.meas_sigma_range, cfg.noise.meas_sigma_bearing, cfg.noise.meas_sigma_elev)
    meas_rng = np.random.default_rng(cfg.sim.seed+20)
    Z_true  = np.vstack([h_range_bearing_elev(X_true[k], x_p[:3]) for k in range(N)])  # just to size; we’ll recompute each step

    # -------- Diffusion training (online after warmup) --------
    ddpm = None
    warmup = cfg.diff.warmup_steps  # collect a short buffer before training
    Z_noisy_buf, Z_true_buf, R_sensor_buf = [], [], []

    # ---------- Robust fusion knobs (same spirit as main.py) ----------
    M_SAMPLES    = 64
    alpha_r      = 0.12        # diffusion weight on RANGE (very conservative)
    alpha_ang    = 0.45        # diffusion weight on ANGLES
    drange_max   = 3.0         # max range step [m]
    dangle_max   = 0.02        # max angle step [rad]
    range_floor  = 6.0
    inflate_base = np.diag([0.9**2, 0.018**2, 0.018**2])
    gate         = 13.8        # chi^2(3) ~99.5%
    gamma_innov  = 0.45        # add γ*y*y^T to R
    ETA_UPDATE   = 0.60        # damp EKF posterior toward prior

    # LOS-rate thresholds for adaptive trust (maneuver-aware)
    LOS_RATE_HI  = 0.06        # rad/s: trust diffusion less in turns
    LOS_RATE_LO  = 0.02        # rad/s: steady

    # running bias (denoised - raw)
    from collections import deque
    bias_r = deque(maxlen=20)
    bias_b = deque(maxlen=20)
    bias_e = deque(maxlen=20)

    prev_z_raw = None

    # logs for plots
    pursuer_log, est_log = [], []
    range_to_go, closing_speed, acc_norm = [], [], []

    # ---------- main loop ----------
    for k in range(N):
        # Sensor location is the pursuer (green)
        r_sensor = x_p[:3]

        # Build measurement to the TRUE target (blue), then add noise
        z_true = h_range_bearing_elev(X_true[k], r_sensor)
        z_raw  = add_sensor_noise(z_true,
                                  cfg.noise.meas_sigma_range,
                                  cfg.noise.meas_sigma_bearing,
                                  cfg.noise.meas_sigma_elev,
                                  meas_rng)

        # Collect warmup data to train diffusion
        if cfg.diff.use and ddpm is None:
            Z_noisy_buf.append(z_raw); Z_true_buf.append(z_true); R_sensor_buf.append(r_sensor)
            if len(Z_noisy_buf) >= warmup:
                cond    = np.hstack([np.vstack(Z_noisy_buf), np.vstack(R_sensor_buf)])  # [z_noisy, r_sensor]
                targets = np.vstack(Z_true_buf)                                        # clean z
                ddpm = ConditionalDDPM(T=cfg.diff.T, hidden=cfg.diff.hidden, lr=cfg.diff.lr)
                ddpm.fit(targets, cond, epochs=max(3, cfg.diff.epochs), batch=cfg.diff.batch)

        # ---------- EKF predict ----------
        x_hat, P_hat = ekf.predict(x_hat, P_hat)

        # ---------- LOS-rate (maneuvering indicator) ----------
        los_rate = 0.0
        if prev_z_raw is not None:
            d_b = wrap_to_pi(z_raw[1] - prev_z_raw[1])
            d_e = wrap_to_pi(z_raw[2] - prev_z_raw[2])
            los_rate = np.sqrt(d_b*d_b + d_e*d_e) / dt
        prev_z_raw = z_raw

        # ---------- EKF update with diffusion-denoised measurement ----------
        if ddpm is not None:
            cond_step = np.hstack([z_raw, r_sensor])[None, :]
            S = np.vstack([ddpm.sample(cond=cond_step)[0] for _ in range(M_SAMPLES)])

            # mean (wrap angles around RAW for continuity)
            z_mean = S.mean(axis=0)
            z_mean[1] = z_raw[1] + wrap_to_pi(z_mean[1] - z_raw[1])
            z_mean[2] = z_raw[2] + wrap_to_pi(z_mean[2] - z_raw[2])

            # tight per-channel clamps
            z_mean[0] = np.clip(z_mean[0], z_raw[0]-drange_max, z_raw[0]+drange_max)
            z_mean[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean[1]-z_raw[1]), -dangle_max, dangle_max)
            z_mean[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean[2]-z_raw[2]), -dangle_max, dangle_max)
            z_mean[0] = max(z_mean[0], range_floor)

            # running bias cancel (denoised - raw)
            bias_r.append(float(z_mean[0] - z_raw[0]))
            bias_b.append(float(wrap_to_pi(z_mean[1] - z_raw[1])))
            bias_e.append(float(wrap_to_pi(z_mean[2] - z_raw[2])))
            z_mean_bc = z_mean.copy()
            z_mean_bc[0] -= running_mean(bias_r)
            z_mean_bc[1] -= running_mean(bias_b)
            z_mean_bc[2] -= running_mean(bias_e)

            # Adaptive trust by LOS-rate
            alpha_r_eff   = alpha_r
            alpha_ang_eff = alpha_ang
            dangle_eff    = dangle_max
            inflate_eff   = inflate_base.copy()
            if los_rate > LOS_RATE_HI:            # turning hard → trust less, clamp more
                alpha_r_eff   *= 0.6
                alpha_ang_eff *= 0.6
                dangle_eff    *= 0.6
                inflate_eff  += np.diag([0.3**2, 0.01**2, 0.01**2])
            elif los_rate < LOS_RATE_LO:          # steady → small extra help on angles
                alpha_ang_eff = min(alpha_ang_eff*1.1, 0.5)

            # re-apply angle clamp using dangle_eff
            z_mean_bc[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean_bc[1]-z_raw[1]), -dangle_eff, dangle_eff)
            z_mean_bc[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean_bc[2]-z_raw[2]), -dangle_eff, dangle_eff)

            # channel-wise conservative blend (angles help most)
            z_cand = z_raw.copy()
            z_cand[0] = (1-alpha_r_eff  )*z_raw[0] + alpha_r_eff  *z_mean_bc[0]
            z_cand[1] = (1-alpha_ang_eff)*z_raw[1] + alpha_ang_eff*z_mean_bc[1]
            z_cand[2] = (1-alpha_ang_eff)*z_raw[2] + alpha_ang_eff*z_mean_bc[2]

            # empirical covariance + inflation
            R_emp  = cov_from_samples(S, z_mean)
            R_cand = R_emp + inflate_eff

            # gate against predicted measurement
            z_pred  = h_range_bearing_elev(x_hat, r_sensor)
            H       = H_jacobian(x_hat, r_sensor)
            S_innov = H @ P_hat @ H.T + R_cand
            y       = z_cand - z_pred
            y[1]    = wrap_to_pi(y[1]); y[2] = wrap_to_pi(y[2])
            maha    = float(y.T @ np.linalg.inv(S_innov) @ y)

            # if innovation is already large, back off diffusion & inflate a bit
            if maha > gate/2:
                z_cand = z_raw + 0.5*(z_cand - z_raw)
                R_cand = R_cand + inflate_base

            if maha <= gate:
                z_upd, R_upd = z_cand, R_cand + gamma_innov*np.outer(y, y)
            else:
                z_upd, R_upd = z_raw, R_nom + 2.0*inflate_base
        else:
            z_upd, R_upd = z_raw, R_nom

        # EKF update, then damp toward prior (prevents overshoot)
        x_post, P_post, _, _ = ekf.update(x_hat, P_hat, z_upd, r_sensor, R_upd, h_func=h_range_bearing_elev)
        x_hat = x_hat + ETA_UPDATE*(x_post - x_hat)
        P_hat = (1-ETA_UPDATE)*P_hat + ETA_UPDATE*P_post + 1e-6*np.eye(6)

        # ---------- Guidance: range-dependent PD pursuit ----------
        p_f, v_f = x_p[:3], x_p[3:]
        p_t, v_t = x_hat[:3], x_hat[3:]
        dist = np.linalg.norm(p_t - p_f) + 1e-6
        # Gains adapt with distance: stronger far, softer near intercept
        kp_eff = np.clip(0.05 + 0.05*np.tanh(dist/30.0), 0.05, 0.10)
        kd_eff = 0.9 + 0.4*(1.0 - np.tanh(dist/40.0))
        a_cmd = pd_pursuit_control(p_f, v_f, p_t, v_t, kp=kp_eff, kd=kd_eff, a_max=A_MAX)
        x_p = step_follower(x_p, a_cmd, dt, sigma_acc=0.2, rng=rng_acc, vmax=V_MAX, ground_floor=0.0)

        # ---------- logs ----------
        pursuer_log.append(x_p.copy())
        est_log.append(x_hat.copy())
        r_rel, v_rel = (p_t - p_f), (v_t - v_f)
        range_to_go.append(np.linalg.norm(r_rel))
        closing_speed.append(-np.dot(r_rel, v_rel) / (np.linalg.norm(r_rel)+1e-9))
        acc_norm.append(np.linalg.norm(a_cmd))

        # Optional early stop if "intercepted"
        if range_to_go[-1] < 1.5 and abs(closing_speed[-1]) < 0.2:
            break

    # ---------- plots ----------
    pursuer_log = np.vstack(pursuer_log)
    est_log     = np.vstack(est_log)
    t = np.arange(len(pursuer_log))*dt

    plot_3d_follow(true_pos=X_true[:len(pursuer_log),:3],
                   est_pos=est_log[:,:3],
                   pursuer_pos=pursuer_log[:,:3],
                   save_dir=cfg.plot.save_dir)
    plot_2d_follow(t,
                   np.array(range_to_go),
                   np.array(closing_speed),
                   np.array(acc_norm),
                   save_dir=cfg.plot.save_dir)
    plt.show()
    print("saved: follow_3d_traj.png, follow_2d_metrics.png")

if __name__ == "__main__":
    main()
