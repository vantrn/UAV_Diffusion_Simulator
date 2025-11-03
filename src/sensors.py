import numpy as np

def h_range_bearing_elev(x_target, r_uav):
    p = x_target[:3] - r_uav
    rng = np.linalg.norm(p) + 1e-9
    bearing = np.arctan2(p[1], p[0])
    elev = np.arcsin(np.clip(p[2]/rng, -1.0, 1.0))
    return np.array([rng, bearing, elev])

def H_jacobian(x_target, r_uav):
    # exact Jacobian wrt position; velocity rows are zero
    p = x_target[:3] - r_uav
    px, py, pz = p
    r2 = px*px + py*py + pz*pz + 1e-12
    r  = np.sqrt(r2)
    rxy2 = px*px + py*py + 1e-12

    Hr = np.array([px/r, py/r, pz/r])
    Hb = np.array([-py/rxy2, px/rxy2, 0.0])

    one_minus_s2 = max(1.0 - (pz*pz)/r2, 1e-12)
    scale = 1.0/np.sqrt(one_minus_s2)
    He = scale * np.array([
        -pz*px/(r2*r),
        -pz*py/(r2*r),
         1.0/r - (pz*pz)/(r2*r)
    ])

    H = np.zeros((3,6))
    H[0,:3] = Hr; H[1,:3] = Hb; H[2,:3] = He
    return H

def add_sensor_noise(z_true, sig_r, sig_b, sig_e, rng):
    z = z_true.copy()
    z[0] += rng.normal(0, sig_r)
    z[1] += rng.normal(0, sig_b)
    z[2] += rng.normal(0, sig_e)
    return z

def R_matrix(sig_r, sig_b, sig_e):
    return np.diag([sig_r**2, sig_b**2, sig_e**2])
