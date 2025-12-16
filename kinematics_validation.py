# Constant-velocity simulation for a 3-omni robot
# - Wheels at 60°, 180°, −60° from forward (used only if you want wheel speeds)
# - CCW is positive; body frame: x_forward, y_left
# - Euler integration: p_{k+1} = p_k + p_dot * dt

import numpy as np
import matplotlib.pyplot as plt

# ----------------- Config -----------------
T   = 10.0          # total time [s]
dt  = 0.01          # step [s]
N   = int(T/dt)
# print(N)

# Constant desired body twist (local frame) --- change these to test
vxl   = 0.00        # m/s (forward in body frame)
vyl   = 0.00        # m/s (left in body frame)
omega = 0.30        # rad/s (CCW)

# Geometry (only needed if you also want wheel speeds for validation)
r = 0.05            # wheel radius [m]
R = 0.20            # distance center -> wheel contact [m]
alpha_deg = np.array([60.0, 180.0, -60.0])
alpha = np.deg2rad(alpha_deg)

# Omni rolling kinematics matrix: r * phi_dot = A * [vxl, vyl, omega]^T
A = np.array([
    [np.sin(alpha[0]),  -np.cos(alpha[0]), -R],
    [np.sin(alpha[1]),  -np.cos(alpha[1]), -R],
    [np.sin(alpha[2]),  -np.cos(alpha[2]), -R],
], dtype=float)

# ----------------- Allocate -----------------
t     = np.arange(N) * dt
# print(t)
x     = np.zeros(N)
y     = np.zeros(N)
theta = np.zeros(N)

# ----------------- Simulate -----------------
for k in range(1, N):
    # global velocity from body velocity
    xd  = np.cos(theta[k-1]) * vxl - np.sin(theta[k-1]) * vyl
    yd  = np.sin(theta[k-1]) * vxl + np.cos(theta[k-1]) * vyl
    thd = omega

    # Euler step
    x[k]     = x[k-1]     + xd  * dt
    y[k]     = y[k-1]     + yd  * dt
    theta[k] = theta[k-1] + thd * dt

# ----------------- Wheel speeds for this constant twist -----------
uL = np.array([vxl, vyl, omega])
phi_dot = (1.0/r) * (A @ uL)   # rad/s for each wheel (constant)

print("Constant wheel speeds [rad/s] for this body twist:")
print(f"  wheel1={phi_dot[0]:.3f}, wheel2={phi_dot[1]:.3f}, wheel3={phi_dot[2]:.3f}")

# ----------------- Plot trajectory -----------------
plt.figure()
plt.plot(x, y)
plt.axis('equal')
plt.grid(True)
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('3-Omni Robot Trajectory (constant body velocity)')
plt.show()

# ----------------- Plot wheel inputs -----------------
plt.figure()
plt.plot(t, np.ones_like(t)*phi_dot[0], 'r--',  label='Wheel 1')
plt.plot(t, np.ones_like(t)*phi_dot[1], 'g-.',  label='Wheel 2')
plt.plot(t, np.ones_like(t)*phi_dot[2], 'b:',   label='Wheel 3')
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('Wheel Angular Speed [rad/s]')
plt.title('Wheel Speed Inputs (Constant Body Twist)')
plt.legend()
plt.show()

