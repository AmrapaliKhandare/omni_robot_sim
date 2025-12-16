# validation_dynamic_model.py
import numpy as np
import matplotlib.pyplot as plt
from omni_dynamics import OmniParams, simulate_omni_dynamics

# ---------------------------------------------------
# Test Input: Equal torques (pure rotation validation)
# ---------------------------------------------------
def tau_equal(t):
    return np.array([-0.8, 1.6, -0.8])

params = OmniParams()
T  = 10.0
dt = 0.01

res = simulate_omni_dynamics(params, tau_equal, T=T, dt=dt)

t     = res["t"]
x     = res["x"]
y     = res["y"]
theta = res["theta"]
vxl   = res["vxl"]
vyl   = res["vyl"]
om    = res["omega"]
Fx    = res["Fx"]
Fy    = res["Fy"]
Tz    = res["Tz"]
tau   = res["tau_log"]

# ---------- Plot trajectory ----------
plt.figure()
plt.plot(x, y, 'k--')
plt.axis('equal'); plt.grid()
plt.xlabel("x [m]"); plt.ylabel("y [m]")
plt.title("Trajectory Validation")
plt.show()

# ---------- Plot body velocities ----------
plt.figure()
plt.plot(t, vxl, 'r--', label="v_x^L")
plt.plot(t, vyl, 'g-.', label="v_y^L")
plt.plot(t, om,  'b:',  label="omega")
plt.grid(); plt.legend()
plt.xlabel("time [s]"); plt.ylabel("velocity")
plt.title("Body Velocities")
plt.show()

# ---------- Plot body wrench ----------
plt.figure()
plt.plot(t, Fx, 'r--', label="F_x")
plt.plot(t, Fy, 'g-.', label="F_y")
plt.plot(t, Tz, 'b:',  label="tau_z")
plt.grid(); plt.legend()
plt.xlabel("time [s]"); plt.ylabel("value")
plt.title("Body Wrench")
plt.show()

# ---
