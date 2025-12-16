# q1_phase_portrait.py
import numpy as np
import matplotlib.pyplot as plt
from omni_dynamics import OmniParams, simulate_omni_dynamics

# ------------- Define wheel torques (input) -------------
def tau_equal(t):
    # same as your Example 1: almost pure rotation
    return np.array([0.8, 0.8, 0.8])

# ------------- Simulate dynamics -------------
params = OmniParams()
T  = 10.0
dt = 0.01

res = simulate_omni_dynamics(params, tau_equal, T=T, dt=dt)
t     = res["t"]
x     = res["x"]
y     = res["y"]
theta = res["theta"]

# ------------- Choose desired trajectory for Q1 -------------
# Example: robot *should* follow a circle of radius 1 m
R_des   = 1.0
omega_d = 0.2   # rad/s

x_d   = R_des * np.cos(omega_d * t)
y_d   = R_des * np.sin(omega_d * t)
th_d  = omega_d * t

# ------------- Compute tracking errors -------------
ex   = x - x_d
ey   = y - y_d
eth  = theta - th_d

# ------------- Compute error derivatives (finite diff) -------------
dt = t[1] - t[0]
exdot  = np.gradient(ex, dt)
eydot  = np.gradient(ey, dt)
ethdot = np.gradient(eth, dt)

# ------------- Phase portraits: e vs e_dot -------------
plt.figure()
plt.plot(ex, exdot)
plt.xlabel("e_x [m]")
plt.ylabel("ė_x [m/s]")
plt.title("Phase Portrait: e_x vs ė_x")
plt.grid(True)

plt.figure()
plt.plot(ey, eydot)
plt.xlabel("e_y [m]")
plt.ylabel("ė_y [m/s]")
plt.title("Phase Portrait: e_y vs ė_y")
plt.grid(True)

plt.figure()
plt.plot(eth, ethdot)
plt.xlabel("e_θ [rad]")
plt.ylabel("ė_θ [rad/s]")
plt.title("Phase Portrait: e_θ vs ė_θ")
plt.grid(True)

plt.show()
