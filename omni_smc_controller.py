# omni_smc_controller.py (Updated for Infinity Trajectory and Robustness Test)
import numpy as np
import matplotlib.pyplot as plt
# Make sure omni_dynamics.py is available for import
from omni_dynamics import OmniParams, feedback_linearizing_tau 

# --- 1. Define SMC Parameters and Utility Functions ---
# Adjusted Tuning Parameters for a Robustness Test
LAMBDA = np.diag([2.0, 2.0, 3.0])      # SMC slope gains for s = e_dot + LAMBDA * e
K_SMC  = np.diag([3.0, 3.0, 4.0])      # REDUCED SMC switching gains (Shows error/robustness better)
PHI    = np.diag([0.005, 0.005, 0.005])# REDUCED Boundary layer thickness (Allows more visible chattering)

def saturate(s, phi):
    """Vectorized saturation function for SMC robust control."""
    # phi is a 3x3 diagonal matrix, we take the diagonal elements for element-wise operation
    phi_diag = np.diag(phi) 
    return np.clip(s / phi_diag, -1.0, 1.0)

def smc_virtual_control(e_p, e_p_dot, p_d_dot, p_d_ddot):
    # 1. Sliding Surface s
    s = e_p_dot + LAMBDA @ e_p
    
    # 2. Equivalent Control (v_eq)
    v_eq = p_d_ddot - LAMBDA @ e_p_dot

    # 3. Robust Control (v_robust)
    v_robust = - K_SMC @ saturate(s, PHI)
    
    # 4. Desired World Acceleration (p_ddot_des)
    return v_eq + v_robust

# --- 2. Simulation Setup ---
params = OmniParams()
T = 61.0 # Increased time for infinity loop
dt = 0.01

# --- 3. Desired Trajectory (Lemniscate of Gerono / Infinity Loop) ---
t = np.arange(0, T, dt)
N = len(t)
a = 1.0 # Trajectory size parameter

# p_d, p_d_dot, p_d_ddot generation (Infinity Loop - using derivative approximation)
omega_t = 0.1 * t
x_d   = a * np.sin(omega_t)
y_d   = a * np.sin(omega_t) * np.cos(omega_t)
xd_dot  = a * 0.1 * np.cos(omega_t)
yd_dot  = a * 0.1 * (np.cos(omega_t)**2 - np.sin(omega_t)**2)
th_d = np.arctan2(yd_dot, xd_dot)
p_d = np.array([x_d, y_d, th_d])

thd_dot = np.gradient(th_d, dt)
p_d_dot = np.array([xd_dot, yd_dot, thd_dot])

xd_ddot = np.gradient(xd_dot, dt)
yd_ddot = np.gradient(yd_dot, dt)
thd_ddot = np.gradient(thd_dot, dt)
p_d_ddot = np.array([xd_ddot, yd_ddot, thd_ddot])


# --- 4. Custom SMC Simulation Loop (Initialization) ---
# [Storage initializations remain the same]
x, y, th = np.zeros(N), np.zeros(N), np.zeros(N)
vxl, vyl, om = np.zeros(N), np.zeros(N), np.zeros(N)
e_p, e_p_dot = np.zeros((3, N)), np.zeros((3, N))
s_hist = np.zeros((3, N))

nu_prev = np.zeros(3) # [vxl, vyl, om]

# SET INITIAL POSE (p_prev) TO MATCH THE START OF THE DESIRED TRAJECTORY (Zero Initial Error)
p_prev  = p_d[:, 0] 
x[0], y[0], th[0] = p_prev 

# System matrices (from omni_dynamics)
from omni_dynamics import coriolis_term, build_B_tau
M = np.diag([params.m, params.m, params.Iz])
D = np.diag([params.dx, params.dy, params.d_om])

# Increased UNCERTAINTY/DISTURBANCE in the simulated dynamics
M_sim = M * 1.5 # 50% mass uncertainty
W_dist = np.array([5.0, 3.0, 1.0]) # Constant disturbance wrench [N, N, Nm]

# The corrected loop:
for k in range(1, N):
    
    # ------------------ CONTROL LAW (INNER + OUTER) ------------------
    # World Frame Pose (p_k) and Orientation (th_k) from previous step
    p_k = p_prev
    th_k = p_k[2]
    
    # 1. Define Rotation Matrix R_th_k (THIS WAS MISSING/MISPLACED)
    R_th_k = np.array([
        [np.cos(th_k), -np.sin(th_k), 0.0],
        [np.sin(th_k),  np.cos(th_k), 0.0],
        [0.0,         0.0,       1.0]
    ])

    # Estimated World Velocity (p_dot) from current body velocity (nu_prev)
    p_dot_k = R_th_k @ nu_prev
    
    # 2. Compute Error Dynamics (e, e_dot)
    e_p_k     = p_k - p_d[:, k-1]
    e_p_dot_k = p_dot_k - p_d_dot[:, k-1]

    # 3. Compute SMC Virtual Control (p_ddot_des = nu_dot_des)
    p_ddot_des = smc_virtual_control(e_p_k, e_p_dot_k, p_d_dot[:, k-1], p_d_ddot[:, k-1])
    
    # 4. Transform desired World Acceleration (p_ddot_des) to desired Body Acceleration (nu_dot_d_k)
    nu_dot_d_k = np.linalg.solve(R_th_k, p_ddot_des) 
    
    # 5. Compute Feedback-Linearizing Torque (tau)
    tau_k = feedback_linearizing_tau(nu_prev, nu_dot_d_k, params)
    
    # ------------------ DYNAMICS PROPAGATION (SIMULATION) ------------------
    B_tau = build_B_tau(params)

    # Use UNCERTAIN M_sim for true dynamics, and ADD DISTURBANCE W_dist
    wL = B_tau @ tau_k           
    rhs = wL + W_dist - coriolis_term(nu_prev, params) - D @ nu_prev
    nudot = np.linalg.solve(M_sim, rhs) 

    # Integrate Body Velocities (nu)
    nu_curr = nu_prev + nudot * dt
    
    # Integrate Pose (p)
    vxl_curr, vyl_curr, om_curr = nu_curr
    # Use the same R_th_k (based on p_prev[2]) for this Euler integration step
    p_dot_curr = R_th_k @ np.array([vxl_curr, vyl_curr, om_curr]) 
    p_curr = p_prev + p_dot_curr * dt

    # ------------------ LOGGING ------------------
    x[k], y[k], th[k] = p_curr
    vxl[k], vyl[k], om[k] = nu_curr
    # Note: e_p_dot_k and e_p_k are based on the k-1 state, which is correct for logging s_hist
    s_hist[:, k] = e_p_dot_k + LAMBDA @ e_p_k 
    
    # Setup for next iteration
    nu_prev = nu_curr
    p_prev = p_curr

# --- 5. Analysis: Compute final error and derivatives ---
e_x, e_y, e_th = x - p_d[0], y - p_d[1], th - p_d[2]
e_hist = np.array([e_x, e_y, e_th])
# Compute e_dot using finite difference for plotting phase portrait
e_dot_hist = np.gradient(e_hist, dt, axis=1)


# --- 6. Plotting Results ---

labels_p = [r"x [m]", r"y [m]", r"$\theta$ [rad]"]
labels_e = [r"$e_x$ [m]", r"$e_y$ [m]", r"$e_\theta$ [rad]"]
labels_s = [r"$s_x$", r"$s_y$", r"$s_\theta$"]

# --- 7. Plotting Error and Sliding Surface Magnitudes ---

# Calculate the magnitude (Euclidean norm) of the error and sliding surface
# np.linalg.norm computes the L2 norm along the specified axis (axis=0 means across the 3 dimensions)
e_norm = np.linalg.norm(e_hist, axis=0)
s_norm = np.linalg.norm(s_hist, axis=0)

plt.figure(figsize=(8, 4))
plt.plot(t, e_norm, 'r-', label=r"$||\mathbf{e}||_2$ (Total Position Error)")
plt.plot(t, s_norm, 'b--', label=r"$||\mathbf{s}||_2$ (Total Sliding Surface)")
plt.xlabel("Time [s]")
plt.ylabel("Magnitude")
plt.title("Convergence of Tracking Error and Sliding Surface Magnitudes")
plt.grid(True)
plt.legend()
plt.savefig('error_and_sliding_surface_magnitude.png')

# ---
# Trajectory Plot
plt.figure(figsize=(6, 6))
plt.plot(x_d, y_d, 'k--', label="Desired Trajectory")
plt.plot(x, y, 'm-', label="SMC Trajectory") # Changed to 'm-'
plt.axis('equal'); plt.grid(True)
plt.xlabel("x [m]"); plt.ylabel("y [m]")
plt.title("SMC Trajectory Tracking (Infinity Loop)")
plt.legend()
plt.savefig('smc_trajectory_tracking.png')
plt.show()

# Error Convergence Plot
plt.figure(figsize=(9, 8))
for i in range(3):
    plt.subplot(3, 1, i+1)
    plt.plot(t, e_hist[i], label=labels_e[i])
    plt.plot(t, s_hist[i], 'r--', label=labels_s[i], alpha=0.6)
    plt.grid(True)
    plt.legend(loc='upper right')
    if i == 0:
        plt.title("Tracking Error and Sliding Surface (e and s)")
    if i == 2:
        plt.xlabel("Time [s]")

plt.tight_layout()
plt.savefig('error_and_sliding_surface_individual.png')

# Phase Portraits (e vs e_dot) for Q1 requirement
plt.figure(figsize=(10, 3.5))
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.plot(e_hist[i], e_dot_hist[i], 'b-')
    plt.xlabel(labels_e[i])
    plt.ylabel(r"$\dot{" + labels_e[i].replace("$", "").strip() + "}$")
    plt.title(f"Phase Portrait: {labels_e[i]}")
    plt.grid(True)

plt.tight_layout()
plt.savefig('smc_phase_portraits.png')