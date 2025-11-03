import numpy as np

def nearly_constant_velocity_F(dt):
    F = np.eye(6)
    F[0,3]=dt; F[1,4]=dt; F[2,5]=dt
    return F

def process_Q(dt, sigma_pos, sigma_vel):
    return np.diag([sigma_pos**2]*3 + [sigma_vel**2]*3)

def simulate_target(x0, F, Q, steps, process_rng):
    xs = np.zeros((steps,6)); x = x0.copy()
    for k in range(steps):
        w = process_rng.multivariate_normal(np.zeros(6), Q)
        x = F @ x + w
        xs[k] = x
    return xs

def simulate_uav_path(steps, dt, center_xyz):
    # simple orbit around a given center (e.g., target start)
    cx,cy,cz = center_xyz
    t = np.arange(steps)*dt
    R = 80 + 10*np.sin(0.05*t)
    ang = 0.05*t
    x = cx + R*np.cos(ang)
    y = cy + R*np.sin(ang)
    z = cz + 30 + 10*np.sin(0.07*t)
    return np.vstack([x,y,z]).T

def step_follower(x, a_cmd, dt, sigma_acc=0.0, rng=None, vmax=None, ground_floor=None):
    """
    Constant-accel Euler step for pursuer.
    x = [px,py,pz,vx,vy,vz]
    a_cmd is accel (3,), optionally perturbed by N(0,sigma_acc^2).
    vmax caps speed; ground_floor clamps z >= ground_floor.
    """
    if rng is not None and sigma_acc>0:
        a_cmd = a_cmd + rng.normal(0, sigma_acc, size=3)
    x_next = x.copy()
    x_next[:3] = x[:3] + x[3:]*dt + 0.5*a_cmd*(dt**2)
    v = x[3:] + a_cmd*dt
    if vmax is not None:
        s = np.linalg.norm(v); 
        if s > vmax:
            v = v * (vmax/(s+1e-9))
    x_next[3:] = v
    if ground_floor is not None:
        x_next[2] = max(x_next[2], ground_floor)
    return x_next
