import numpy as np
from .dynamics import nearly_constant_velocity_F, process_Q
from .sensors import H_jacobian

class EKF:
    def __init__(self, dt, sigma_pos, sigma_vel):
        self.F = nearly_constant_velocity_F(dt)
        self.Q = process_Q(dt, sigma_pos, sigma_vel)

    def predict(self, x, P):
        x = self.F @ x
        P = self.F @ P @ self.F.T + self.Q
        return x, P

    def update(self, x, P, z, r_uav, R, h_func):
        H = H_jacobian(x, r_uav)
        z_pred = h_func(x, r_uav)
        y = z - z_pred
        y[1] = (y[1] + np.pi)%(2*np.pi) - np.pi
        y[2] = (y[2] + np.pi)%(2*np.pi) - np.pi
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(len(x)) - K @ H) @ P
        return x, P, y, S
