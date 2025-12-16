# omni_dynamics.py
import numpy as np
from dataclasses import dataclass

@dataclass
class OmniParams:
    m: float = 8.0       # mass [kg]
    Iz: float = 0.25     # yaw inertia [kg m^2]
    r: float = 0.05      # wheel radius [m]
    R: float = 0.20      # center->wheel [m]
    dx: float = 3.5      # viscous damping x [N s/m]
    dy: float = 3.5      # viscous damping y [N s/m]
    d_om: float = 0.5    # viscous damping yaw [N m s/rad]

def build_B_tau(params: OmniParams):
    """Body-wrench mapping matrix B_tau (wheel tangential forces -> body wrench)."""
    R = params.R
    # Same structure you already used
    B = np.array([
        [-np.sqrt(3)/2,  0.0,            np.sqrt(3)/2],
        [ 0.5,          -1.0,            0.5          ],
        [ R,             R,              R            ]
    ], dtype=float)
    return (1.0 / params.r) * B

def coriolis_term(nu, params: OmniParams):
    """Coriolis/centripetal vector C(nu)*nu in body frame."""
    vxl, vyl, om = nu
    m = params.m
    return np.array([-m * om * vyl, m * om * vxl, 0.0])

def simulate_omni_dynamics(
    params: OmniParams,
    tau_func,
    T: float = 10.0,
    dt: float = 0.01,
    x0=None,
    nu0=None,
):
    """
    Simulate 3-omni robot dynamics.

    tau_func: function(t) -> np.array([tau1, tau2, tau3])
    returns: dict with t, x, y, th, vxl, vyl, om, Fx, Fy, Tz, tau_log
    """
    N = int(T / dt)
    t = np.arange(N) * dt

    # Initial states
    if x0 is None:
        x0 = np.zeros(3)   # [x, y, theta]
    if nu0 is None:
        nu0 = np.zeros(3)  # [vxl, vyl, om]

    x = np.zeros(N)
    y = np.zeros(N)
    th = np.zeros(N)
    vxl = np.zeros(N)
    vyl = np.zeros(N)
    om = np.zeros(N)
    Fx = np.zeros(N)
    Fy = np.zeros(N)
    Tz = np.zeros(N)
    tau_log = np.zeros((3, N))

    # set initial values
    x[0], y[0], th[0] = x0
    vxl[0], vyl[0], om[0] = nu0

    M = np.diag([params.m, params.m, params.Iz])
    D = np.diag([params.dx, params.dy, params.d_om])
    B_tau = build_B_tau(params)

    for k in range(1, N):
        tk = t[k]

        tau = np.asarray(tau_func(tk)).reshape(3,)
        tau_log[:, k] = tau

        # body wrench from wheel torques
        wL = B_tau @ tau           # [Fx, Fy, Tz]
        Fx[k], Fy[k], Tz[k] = wL

        nu_prev = np.array([vxl[k-1], vyl[k-1], om[k-1]])

        # M * nu_dot = wL - C(nu)*nu - D*nu
        nudot = np.linalg.solve(M, wL - coriolis_term(nu_prev, params) - D @ nu_prev)

        # integrate body velocities
        vxl[k] = vxl[k-1] + nudot[0] * dt
        vyl[k] = vyl[k-1] + nudot[1] * dt
        om[k]  = om[k-1]  + nudot[2] * dt

        # pose kinematics in world frame
        xd  = np.cos(th[k-1]) * vxl[k-1] - np.sin(th[k-1]) * vyl[k-1]
        yd  = np.sin(th[k-1]) * vxl[k-1] + np.cos(th[k-1]) * vyl[k-1]
        thd = om[k-1]

        x[k]  = x[k-1]  + xd  * dt
        y[k]  = y[k-1]  + yd  * dt
        th[k] = th[k-1] + thd * dt

    return {
        "t": t,
        "x": x,
        "y": y,
        "theta": th,
        "vxl": vxl,
        "vyl": vyl,
        "omega": om,
        "Fx": Fx,
        "Fy": Fy,
        "Tz": Tz,
        "tau_log": tau_log,
    }

def full_dynamics_nudot(nu, tau, params: OmniParams):
    """
    True nonlinear dynamics:
        M * nu_dot = B_tau * tau - C(nu)*nu - D*nu
    """
    M = np.diag([params.m, params.m, params.Iz])
    D = np.diag([params.dx, params.dy, params.d_om])
    B_tau = build_B_tau(params)

    nu = np.asarray(nu).reshape(3,)
    tau = np.asarray(tau).reshape(3,)

    wL = B_tau @ tau
    rhs = wL - coriolis_term(nu, params) - D @ nu
    return np.linalg.solve(M, rhs)  # nu_dot

# ---------- Feedback-linearization pieces ----------

def f_d(nu, params: OmniParams):
    """
    Drift term in dynamic model:
        nu_dot = f_d(nu) + g_d * tau
    where f_d = M^{-1}(-C(nu)*nu - D*nu)
    """
    M = np.diag([params.m, params.m, params.Iz])
    D = np.diag([params.dx, params.dy, params.d_om])

    nu = np.asarray(nu).reshape(3,)
    rhs = - coriolis_term(nu, params) - D @ nu
    return np.linalg.solve(M, rhs)

def g_d_matrix(params: OmniParams):
    """
    Input matrix in dynamic model:
        nu_dot = f_d(nu) + g_d * tau
    where g_d = M^{-1} * B_tau  (3x3 constant)
    """
    M = np.diag([params.m, params.m, params.Iz])
    B_tau = build_B_tau(params)
    # solve M * g_d = B_tau  →  g_d = M^{-1} B_tau
    return np.linalg.solve(M, B_tau)

def feedback_linearizing_tau(nu, v_des, params: OmniParams):
    """
    Feedback-linearizing torque:
        tau = g_d^{-1} ( v_des - f_d(nu) )
    so that the closed-loop satisfies nu_dot = v_des (ideally).
    """
    gd = g_d_matrix(params)          # 3x3
    fd = f_d(nu, params)             # 3x1

    v_des = np.asarray(v_des).reshape(3,)
    # Solve g_d * tau = v_des - f_d
    rhs = v_des - fd
    tau = np.linalg.solve(gd, rhs)
    return tau