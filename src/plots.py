import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa


def _equal_3d(ax, arrays):
    pts = np.vstack([np.asarray(A) for A in (arrays if isinstance(arrays, (list, tuple)) else [arrays])])
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    ctr = (mins + maxs) / 2
    r = (maxs - mins).max() / 2
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] - r, ctr[2] + r)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass


def plot_2d_all_in_one(t, pos_err, vel_err, nees, rms_pos, rms_vel, save_dir="."):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0, 0].plot(t, pos_err[:, 0], label="ex")
    axs[0, 0].plot(t, pos_err[:, 1], label="ey")
    axs[0, 0].plot(t, pos_err[:, 2], label="ez")
    axs[0, 0].set_title("Position Error")
    axs[0, 0].set_xlabel("t [s]")
    axs[0, 0].set_ylabel("m")
    axs[0, 0].legend()

    axs[0, 1].plot(t, vel_err[:, 0], label="evx")
    axs[0, 1].plot(t, vel_err[:, 1], label="evy")
    axs[0, 1].plot(t, vel_err[:, 2], label="evz")
    axs[0, 1].set_title("Velocity Error")
    axs[0, 1].set_xlabel("t [s]")
    axs[0, 1].set_ylabel("m/s")
    axs[0, 1].legend()

    axs[1, 0].plot(t, nees)
    axs[1, 0].set_title("NEES")
    axs[1, 0].set_xlabel("t [s]")

    axs[1, 1].plot(t, rms_pos, label="RMS pos")
    axs[1, 1].plot(t, rms_vel, label="RMS vel")
    axs[1, 1].set_title("RMS Errors")
    axs[1, 1].set_xlabel("t [s]")
    axs[1, 1].legend()

    fig.tight_layout()
    fig.savefig(f"{save_dir}/uav_2d_metrics.png", dpi=160)
    return fig


def plot_3d_traj(true_pos, est_pos, uav_pos, save_dir="."):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], label="target (true)")
    ax.plot(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2], label="target (EKF)")
    ax.plot(uav_pos[:, 0], uav_pos[:, 1], uav_pos[:, 2], label="uav path", alpha=0.7)
    ax.set_title("3D Trajectories")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    _equal_3d(ax, [true_pos, est_pos, uav_pos])
    fig.tight_layout()
    fig.savefig(f"{save_dir}/uav_3d_traj.png", dpi=160)
    return fig


def plot_3d_follow(true_pos, est_pos, pursuer_pos, save_dir="."):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], label="target (true)")
    ax.plot(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2], label="target (EKF)")
    ax.plot(pursuer_pos[:, 0], pursuer_pos[:, 1], pursuer_pos[:, 2], label="pursuer (rocket)", alpha=0.7)
    ax.set_title("3D Pursuit: Rocket vs Rocket")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    _equal_3d(ax, [true_pos, est_pos, pursuer_pos])
    fig.tight_layout()
    fig.savefig(f"{save_dir}/follow_3d_traj.png", dpi=160)
    return fig


def plot_2d_follow(t, range_to_go, closing_speed, acc_norm, save_dir="."):
    """
    Same plots as before (range, speed, accel), now arranged in a 2x2 grid
    for portfolio-friendly screenshots. The fourth cell is left blank.
    """
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs = axs.ravel()

    axs[0].plot(t, range_to_go)
    axs[0].set_title("Range-to-go")
    axs[0].set_xlabel("t [s]")
    axs[0].set_ylabel("m")

    axs[1].plot(t, closing_speed)
    axs[1].set_title("Closing speed")
    axs[1].set_xlabel("t [s]")
    axs[1].set_ylabel("m/s")

    axs[2].plot(t, acc_norm)
    axs[2].set_title("Command accel norm")
    axs[2].set_xlabel("t [s]")
    axs[2].set_ylabel("m/s²")

    # leave the last subplot blank for balance
    axs[3].axis("off")

    fig.tight_layout(pad=2.0)
    fig.savefig(f"{save_dir}/follow_2d_metrics.png", dpi=160)
    return fig
