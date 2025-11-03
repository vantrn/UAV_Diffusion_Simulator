"""
intercept.py — launch-on-close intercept with PN guidance + diffusion+EKF

Scenario
--------
An incoming (enemy) rocket heads toward our ship at the origin.
We auto-launch our pursuer when the target is within 10–50 m of the ship.
From launch onward we track with diffusion+EKF and steer with Proportional
Navigation (PN). PN is implemented with the correct sign and **lateral-only**
acceleration command to minimize miss distance.

Outputs
-------
- 3D: target (true), target (EKF), pursuer (our rocket)
- 2D: range-to-go, closing speed, acceleration norm

Run
---
$ python intercept.py

Notes
-----
- Simulation length is auto-extended (or target begins closer) so a launch
  definitely happens in a demo run.
- Diffusion warmup kept small to learn quickly after launch.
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
from src.plots import plot_3d_follow, plot_2d_follow

# ---------- helpers ----------
def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)

def wrap_to_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def cov_from_samples(samples, mean):
    X = samples.copy()
    X[:,1] = mean[1] + wrap_to_pi(X[:,1] - mean[1])
    X[:,2] = mean[2] + wrap_to_pi(X[:,2] - mean[2])
    C = np.cov(X.T)
    return C + np.diag([1e-4, 1e-6, 1e-6])

def running_mean(dq):
    return float(np.mean(dq)) if len(dq) else 0.0

def pn_command(pursuer_pos, pursuer_vel, target_pos, target_vel, N=3.0):
    """Proportional Navigation with correct sign; lateral-only accel."""
    r = target_pos - pursuer_pos
    rnorm = np.linalg.norm(r) + 1e-9
    u = r / rnorm
    vrel = target_vel - pursuer_vel
    vcl = -np.dot(r, vrel) / rnorm  # closing speed (positive when closing)
    omega = np.cross(r, vrel) / (rnorm**2 + 1e-9)   # LOS angular-rate vector
    a_cmd = N * vcl * np.cross(u, omega)            # NOTE: u × omega (sign fix)
    a_cmd -= np.dot(a_cmd, u) * u                   # lateral-only
    return a_cmd, vcl

# ---------- main ----------
def main():
    cfg = Config()
    set_seed(cfg.sim.seed)

    # === Scenario (set to GUARANTEE a launch during the run) ===
    ship_pos     = np.array([0.0, 0.0, 0.0])

    # Start the incoming rocket CLOSE enough to reach the 10–50m window
    target_start = np.array([400.0, 0.0, 50.0])     # << was 1250; now 400 m out
    target_vel   = np.array([-40.0, 0.0, -1.0])     # ~40 m/s toward ship

    launch_min, launch_max = 10.0, 50.0             # window to fire our pursuer

    # pursuer initial conditions (launched from our ship)
    pursuer_init_offset = np.array([0.0, 0.0, 0.0])
    pursuer_init_v      = np.array([20.0, 0.0, 0.0])

    # Ensure at least 60 s sim so we see launch + chase
    dt = cfg.sim.dt
    Nsteps = max(cfg.sim.steps, int(60.0 / dt))

    # dynamics + process noise
    F = nearly_constant_velocity_F(dt)
    Q = process_Q(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel) * 2.0

    # Ground truth target (blue)
    x_t0   = np.hstack([target_start, target_vel])
    X_true = simulate_target(x_t0, F, Q, Nsteps, np.random.default_rng(cfg.sim.seed + 100))

    # EKF (orange) — initialized at launch
    ekf  = EKF(dt, cfg.noise.process_sigma_pos, cfg.noise.process_sigma_vel)
    x_hat = np.zeros(6)
    P_hat = np.diag([80,80,80, 20,20,20]).astype(float)

    # sensor & diffusion
    R_nom    = R_matrix(cfg.noise.meas_sigma_range, cfg.noise.meas_sigma_bearing, cfg.noise.meas_sigma_elev)
    meas_rng = np.random.default_rng(cfg.sim.seed + 200)

    ddpm   = None
    warmup = 8  # small warmup for late launch
    Z_noisy_buf, Z_true_buf, R_sensor_buf = [], [], []

    # robust fusion knobs
    M_SAMPLES    = 48
    alpha_r      = 0.10
    alpha_ang    = 0.45
    drange_max   = 2.0
    dangle_max   = 0.02
    range_floor  = 6.0
    inflate_base = np.diag([0.9**2, 0.018**2, 0.018**2])
    gate         = 13.8
    gamma_innov  = 0.45
    ETA_UPDATE   = 0.60
    LOS_RATE_HI  = 0.06
    LOS_RATE_LO  = 0.02

    bias_r = deque(maxlen=20)
    bias_b = deque(maxlen=20)
    bias_e = deque(maxlen=20)
    prev_z_raw = None

    # pursuer rocket (green) — set at launch
    launched = False
    x_p = None
    P_MAX, V_MAX = 30.0, 400.0
    rng_acc = np.random.default_rng(cfg.sim.seed + 300)

    # logs
    true_log, est_log, pursuer_log = [], [], []
    range_to_go, closing_speed, acc_norm = [], [], []
    gate_rejections = 0

    for k in range(Nsteps):
        t  = k * dt
        xt = X_true[k]
        true_log.append(xt.copy())

        # check launch condition
        dist_to_ship = np.linalg.norm(xt[:3] - ship_pos)
        if (not launched) and (launch_min <= dist_to_ship <= launch_max):
            launched = True
            print(f"[{k}] LAUNCH: target-to-ship = {dist_to_ship:.2f} m")
            x_p   = np.hstack([ship_pos + pursuer_init_offset, pursuer_init_v])
            x_hat = np.hstack([xt[:3] + np.array([2.0, 0.0, 0.0]), xt[3:]])  # coarse seed
            P_hat = np.diag([200,200,200, 50,50,50]).astype(float)

        if not launched:
            # no pursuer/EKF until launch
            est_log.append(np.zeros(6))
            pursuer_log.append(np.zeros(6))
            range_to_go.append(dist_to_ship)
            closing_speed.append(0.0)
            acc_norm.append(0.0)
            continue

        # measurement from pursuer to target
        r_sensor = x_p[:3]
        z_true   = h_range_bearing_elev(xt, r_sensor)
        z_raw    = add_sensor_noise(z_true,
                                    cfg.noise.meas_sigma_range,
                                    cfg.noise.meas_sigma_bearing,
                                    cfg.noise.meas_sigma_elev,
                                    meas_rng)

        # train diffusion after small warmup
        if ddpm is None:
            Z_noisy_buf.append(z_raw); Z_true_buf.append(z_true); R_sensor_buf.append(r_sensor)
            if len(Z_noisy_buf) >= warmup:
                cond    = np.hstack([np.vstack(Z_noisy_buf), np.vstack(R_sensor_buf)])
                targets = np.vstack(Z_true_buf)
                ddpm = ConditionalDDPM(T=cfg.diff.T, hidden=cfg.diff.hidden, lr=cfg.diff.lr)
                ddpm.fit(targets, cond, epochs=max(3, cfg.diff.epochs), batch=cfg.diff.batch)
                print(f"[{k}] Diffusion trained (warmup={len(Z_noisy_buf)})")

        # EKF predict
        x_hat, P_hat = ekf.predict(x_hat, P_hat)

        # LOS-rate (maneuvering indicator)
        los_rate = 0.0
        if prev_z_raw is not None:
            db = wrap_to_pi(z_raw[1] - prev_z_raw[1])
            de = wrap_to_pi(z_raw[2] - prev_z_raw[2])
            los_rate = np.sqrt(db*db + de*de) / dt
        prev_z_raw = z_raw

        # diffusion fusion (with gating/limits) or fallback
        if ddpm is not None:
            cond_step = np.hstack([z_raw, r_sensor])[None, :]
            S = np.vstack([ddpm.sample(cond=cond_step)[0] for _ in range(M_SAMPLES)])

            z_mean = S.mean(axis=0)
            z_mean[1] = z_raw[1] + wrap_to_pi(z_mean[1] - z_raw[1])
            z_mean[2] = z_raw[2] + wrap_to_pi(z_mean[2] - z_raw[2])

            z_mean[0] = np.clip(z_mean[0], z_raw[0]-drange_max, z_raw[0]+drange_max)
            z_mean[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean[1]-z_raw[1]), -dangle_max, dangle_max)
            z_mean[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean[2]-z_raw[2]), -dangle_max, dangle_max)
            z_mean[0] = max(z_mean[0], range_floor)

            # bias cancel
            bias_r.append(float(z_mean[0] - z_raw[0]))
            bias_b.append(float(wrap_to_pi(z_mean[1] - z_raw[1])))
            bias_e.append(float(wrap_to_pi(z_mean[2] - z_raw[2])))
            z_mean_bc = z_mean.copy()
            z_mean_bc[0] -= running_mean(bias_r)
            z_mean_bc[1] -= running_mean(bias_b)
            z_mean_bc[2] -= running_mean(bias_e)

            # adaptive trust by LOS-rate
            alpha_r_eff, alpha_ang_eff = alpha_r, alpha_ang
            dangle_eff = dangle_max
            inflate_eff = inflate_base.copy()
            if los_rate > LOS_RATE_HI:
                alpha_r_eff *= 0.6; alpha_ang_eff *= 0.6; dangle_eff *= 0.6
                inflate_eff += np.diag([0.3**2, 0.01**2, 0.01**2])
            elif los_rate < LOS_RATE_LO:
                alpha_ang_eff = min(alpha_ang_eff * 1.1, 0.5)

            z_mean_bc[1] = z_raw[1] + np.clip(wrap_to_pi(z_mean_bc[1]-z_raw[1]), -dangle_eff, dangle_eff)
            z_mean_bc[2] = z_raw[2] + np.clip(wrap_to_pi(z_mean_bc[2]-z_raw[2]), -dangle_eff, dangle_eff)

            z_cand = z_raw.copy()
            z_cand[0] = (1-alpha_r_eff  )*z_raw[0] + alpha_r_eff  *z_mean_bc[0]
            z_cand[1] = (1-alpha_ang_eff)*z_raw[1] + alpha_ang_eff*z_mean_bc[1]
            z_cand[2] = (1-alpha_ang_eff)*z_raw[2] + alpha_ang_eff*z_mean_bc[2]

            R_emp  = cov_from_samples(S, z_mean)
            R_cand = R_emp + inflate_eff

            z_pred  = h_range_bearing_elev(x_hat, r_sensor)
            H       = H_jacobian(x_hat, r_sensor)
            S_innov = H @ P_hat @ H.T + R_cand
            y       = z_cand - z_pred
            y[1]    = wrap_to_pi(y[1]); y[2] = wrap_to_pi(y[2])
            maha    = float(y.T @ np.linalg.inv(S_innov) @ y)

            if maha > gate/2:
                z_cand = z_raw + 0.5*(z_cand - z_raw)
                R_cand = R_cand + inflate_base

            if maha <= gate:
                z_upd, R_upd = z_cand, R_cand + gamma_innov*np.outer(y, y)
            else:
                z_upd, R_upd = z_raw, R_nom + 2.0*inflate_base
                gate_rejections += 1
        else:
            z_upd, R_upd = z_raw, R_nom

        # EKF update (damped)
        x_post, P_post, _, _ = ekf.update(x_hat, P_hat, z_upd, r_sensor, R_upd, h_func=h_range_bearing_elev)
        eta = ETA_UPDATE if k < 0.6*Nsteps else max(0.5, ETA_UPDATE - 0.1)
        x_hat = x_hat + eta*(x_post - x_hat)
        P_hat = (1-eta)*P_hat + eta*P_post + 1e-6*np.eye(6)

        # PN guidance
        a_cmd_raw, vcl = pn_command(x_p[:3], x_p[3:], x_hat[:3], x_hat[3:], N=3.0)
        a_norm = np.linalg.norm(a_cmd_raw)
        a_cmd  = (a_cmd_raw / a_norm) * P_MAX if a_norm > P_MAX else a_cmd_raw

        # integrate pursuer
        x_p = step_follower(x_p, a_cmd, dt, sigma_acc=0.2, rng=rng_acc, vmax=V_MAX, ground_floor=0.0)

        # logs
        est_log.append(x_hat.copy())
        pursuer_log.append(x_p.copy())
        r_rel = x_hat[:3] - x_p[:3]
        range_to_go.append(np.linalg.norm(r_rel))
        closing_speed.append(vcl)
        acc_norm.append(np.linalg.norm(a_cmd))

        if range_to_go[-1] < 1.5 and abs(closing_speed[-1]) < 0.2:
            print(f"[{k}] Intercepted: t={t:.2f}s, miss={range_to_go[-1]:.2f} m")
            break

    # ---------- plotting (equal lengths) ----------
    if len(pursuer_log) == 0:
        print("Run completed (pursuer never launched). Try smaller start distance or longer sim.")
        return

    L = min(len(true_log), len(est_log), len(pursuer_log))
    true_arr = np.vstack(true_log)[:L, :3]
    est_arr  = np.vstack(est_log)[:L, :3]
    purs_arr = np.vstack(pursuer_log)[:L, :3]
    t_arr    = np.arange(L) * dt
    r2g      = np.array(range_to_go)[:L]
    cs       = np.array(closing_speed)[:L]
    an       = np.array(acc_norm)[:L]

    plot_3d_follow(true_pos=true_arr, est_pos=est_arr, pursuer_pos=purs_arr, save_dir=cfg.plot.save_dir)
    plot_2d_follow(t_arr, r2g, cs, an, save_dir=cfg.plot.save_dir)
    plt.show()

    print(f"Gate rejections: {gate_rejections} / {len(est_log)} updates")
    print("Saved intercept_3d_traj.png and intercept_2d_metrics.png (if save_dir configured).")

if __name__ == "__main__":
    main()
