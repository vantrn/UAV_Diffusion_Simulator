import numpy as np

def pd_pursuit_control(p_f, v_f, p_t, v_t, kp=0.08, kd=0.9, a_max=15.0):
    a_cmd = kp*(p_t - p_f) + kd*(v_t - v_f)
    n = np.linalg.norm(a_cmd) + 1e-9
    if n > a_max:
        a_cmd = a_cmd * (a_max / n)
    return a_cmd

def pn_guidance(p_f, v_f, p_t, v_t, N_gain=3.0, a_max=20.0):
    r_vec = p_t - p_f
    r = np.linalg.norm(r_vec) + 1e-9
    u = r_vec / r
    v_rel = v_t - v_f
    Vc = -np.dot(v_rel, u)                         # closing speed (>=0 desired)
    lambda_dot = (v_rel - np.dot(v_rel, u)*u) / r  # LOS angular-rate vector
    a_lat = N_gain * max(Vc, 0.0) * lambda_dot
    a_rad = 0.6 * Vc * u
    a_cmd = a_lat + a_rad
    n = np.linalg.norm(a_cmd) + 1e-9
    if n > a_max:
        a_cmd = a_cmd * (a_max / n)
    return a_cmd
