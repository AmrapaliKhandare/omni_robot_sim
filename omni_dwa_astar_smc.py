import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass, field
from queue import PriorityQueue

# -------------------------------------------------------------------
# 1. OMNI DYNAMICS & PARAMETERS
# -------------------------------------------------------------------
@dataclass
class OmniParams:
    m: float = 8.0
    Iz: float = 0.25
    r: float = 0.05
    R: float = 0.20
    dx: float = 3.5
    dy: float = 3.5
    d_om: float = 0.5
    
    # DWA Constraints
    v_max: float = 1.0      
    w_max: float = 2.0      
    acc_max: float = 3.0    
    w_acc_max: float = 5.0  

def build_B_tau(params: OmniParams):
    R = params.R
    B = np.array([
        [-np.sqrt(3)/2,  0.0,            np.sqrt(3)/2],
        [ 0.5,          -1.0,            0.5          ],
        [ R,             R,              R            ]
    ], dtype=float)
    return (1.0 / params.r) * B

def coriolis_term(nu, params: OmniParams):
    vxl, vyl, om = nu
    m = params.m
    return np.array([-m * om * vyl, m * om * vxl, 0.0])

def f_d(nu, params: OmniParams):
    M = np.diag([params.m, params.m, params.Iz])
    D = np.diag([params.dx, params.dy, params.d_om])
    nu = np.asarray(nu).reshape(3,)
    rhs = - coriolis_term(nu, params) - D @ nu
    return np.linalg.solve(M, rhs)

def g_d_matrix(params: OmniParams):
    M = np.diag([params.m, params.m, params.Iz])
    B_tau = build_B_tau(params)
    return np.linalg.solve(M, B_tau)

def feedback_linearizing_tau(nu, v_des, params: OmniParams):
    f_term = f_d(nu, params)
    g_d = g_d_matrix(params)
    return np.linalg.solve(g_d, v_des - f_term)

# -------------------------------------------------------------------
# 2. A* GLOBAL PLANNER
# -------------------------------------------------------------------
@dataclass(order=True)
class AStarNode:
    f_cost: float = field(compare=True) 
    g_cost: float = field(compare=False)
    pos: tuple = field(compare=False)
    parent: tuple = field(compare=False)

class AStarPlanner:
    def __init__(self, x_min, x_max, y_min, y_max, resolution, obstacles, safety_margin=0.2):
        self.resolution = resolution
        self.x_min, self.y_min = x_min, y_min
        self.x_size = int((x_max - x_min) / resolution)
        self.y_size = int((y_max - y_min) / resolution)
        self.grid = np.zeros((self.x_size, self.y_size), dtype=bool) 

        for obs_xy in obstacles:
            x_idx, y_idx = self._xy_to_grid(obs_xy[0], obs_xy[1])
            safety_cells = int(safety_margin / resolution)
            for i in range(-safety_cells, safety_cells + 1):
                for j in range(-safety_cells, safety_cells + 1):
                    new_x, new_y = x_idx + i, y_idx + j
                    if 0 <= new_x < self.x_size and 0 <= new_y < self.y_size:
                        self.grid[new_x, new_y] = True 

    def _xy_to_grid(self, x, y):
        x_idx = int((x - self.x_min) / self.resolution)
        y_idx = int((y - self.y_min) / self.resolution)
        return x_idx, y_idx

    def _grid_to_xy(self, x_idx, y_idx):
        x = x_idx * self.resolution + self.x_min + self.resolution / 2
        y = y_idx * self.resolution + self.y_min + self.resolution / 2
        return x, y

    def _is_valid(self, pos):
        x, y = pos
        return 0 <= x < self.x_size and 0 <= y < self.y_size and not self.grid[x, y]

    def _heuristic(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def _reconstruct_path(self, current_pos, parents):
        path = []
        while current_pos is not None:
            x, y = self._grid_to_xy(current_pos[0], current_pos[1])
            path.append((x, y))
            current_pos = parents.get(current_pos)
        return np.array(path[::-1])

    def find_path(self, start_xy, goal_xy):
        start_pos = self._xy_to_grid(start_xy[0], start_xy[1])
        goal_pos = self._xy_to_grid(goal_xy[0], goal_xy[1])
        
        open_list = PriorityQueue()
        open_list.put(AStarNode(0, 0, start_pos, None))
        g_costs = {start_pos: 0}
        parents = {start_pos: None}

        while not open_list.empty():
            current_node = open_list.get()
            if current_node.pos == goal_pos:
                return self._reconstruct_path(current_node.pos, parents)

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                neighbor_pos = (current_node.pos[0] + dx, current_node.pos[1] + dy)
                if not self._is_valid(neighbor_pos): continue
                
                cost = np.sqrt(dx**2 + dy**2) * self.resolution
                new_g = g_costs[current_node.pos] + cost
                
                if new_g < g_costs.get(neighbor_pos, float('inf')):
                    g_costs[neighbor_pos] = new_g
                    parents[neighbor_pos] = current_node.pos
                    h = self._heuristic(neighbor_pos, goal_pos) * self.resolution
                    open_list.put(AStarNode(new_g + h, new_g, neighbor_pos, current_node.pos))
                    
        return np.array([start_xy, goal_xy]) 

# -------------------------------------------------------------------
# 3. DYNAMIC WINDOW APPROACH (DWA) - WITH YAW CONTROL
# -------------------------------------------------------------------
class DWAPlanner:
    def __init__(self, params: OmniParams):
        self.p = params
        self.predict_time = 1.0 
        self.dt_pred = 0.1
        
        # Tuning Weights
        self.w_heading = 2.0  # Go to position
        self.w_dist = 2.0     # Avoid obstacles
        self.w_vel = 0.5      # Go fast
        self.w_yaw = 2.0      # NEW: Face the goal (Prevents spinning)
        
    def plan(self, p_curr, u_curr, goal, obstacles, dt_sim):
        # 1. Dynamic Window
        acc = self.p.acc_max * dt_sim
        w_acc = self.p.w_acc_max * dt_sim
        
        Vs = [-self.p.v_max, self.p.v_max, -self.p.v_max, self.p.v_max, -self.p.w_max, self.p.w_max]
        
        dw = [
            max(Vs[0], u_curr[0] - acc), min(Vs[1], u_curr[0] + acc),
            max(Vs[2], u_curr[1] - acc), min(Vs[3], u_curr[1] + acc),
            max(Vs[4], u_curr[2] - w_acc), min(Vs[5], u_curr[2] + w_acc)
        ]
        
        # 2. Search
        best_u = np.array([0.0, 0.0, 0.0])
        max_score = -float('inf')
        
        # Calc target heading (Face the goal point)
        to_goal = goal - p_curr[:2]
        target_yaw = np.arctan2(to_goal[1], to_goal[0])
        
        vx_rng = np.linspace(dw[0], dw[1], 5)
        vy_rng = np.linspace(dw[2], dw[3], 5)
        w_rng  = np.linspace(dw[4], dw[5], 5) # Check rotational speeds
        
        for vx in vx_rng:
            for vy in vy_rng:
                for w in w_rng:
                    u_cand = np.array([vx, vy, w])
                    
                    # Predict
                    traj = self.predict(p_curr, u_cand)
                    
                    # Score
                    score = self.calc_score(traj, u_cand, goal, obstacles, target_yaw)
                    
                    if score > max_score:
                        max_score = score
                        best_u = u_cand
                        
        return best_u

    def predict(self, p0, u):
        traj = []
        p = np.array(p0)
        steps = int(self.predict_time / self.dt_pred)
        for _ in range(steps):
            th = p[2]
            # Kinematic Model
            v_world = np.array([
                u[0]*np.cos(th) - u[1]*np.sin(th),
                u[0]*np.sin(th) + u[1]*np.cos(th),
                u[2]
            ])
            p = p + v_world * self.dt_pred
            traj.append(p)
        return np.array(traj)

    def calc_score(self, traj, u, goal, obstacles, target_yaw):
        # 1. Pos Heading
        final_pos = traj[-1, :2]
        dist_score = -np.linalg.norm(goal - final_pos)
        
        # 2. Obstacles
        min_obs_dist = float('inf')
        for obs in obstacles:
            dists = np.linalg.norm(traj[:, :2] - obs, axis=1)
            min_obs_dist = min(min_obs_dist, np.min(dists))
            
        if min_obs_dist < (self.p.R + 0.15): 
            return -float('inf')
            
        # 3. Velocity
        vel_score = np.linalg.norm(u[:2])
        
        # 4. YAW ALIGNMENT (The Fix)
        # Penalize difference between final heading and target heading
        final_yaw = traj[-1, 2]
        yaw_err = np.arctan2(np.sin(target_yaw - final_yaw), np.cos(target_yaw - final_yaw))
        yaw_score = -abs(yaw_err)
        
        return (self.w_heading * dist_score + 
                self.w_dist * min_obs_dist + 
                self.w_vel * vel_score + 
                self.w_yaw * yaw_score) # Add yaw penalty

# -------------------------------------------------------------------
# 4. SMC CONTROLLER
# -------------------------------------------------------------------
LAMBDA = np.diag([4.0, 4.0, 4.0]) 
K_SMC  = np.diag([6.0, 6.0, 6.0])
PHI    = np.diag([0.1, 0.1, 0.1])

def saturate(s, phi):
    phi_diag = np.diag(phi) 
    return np.clip(s / phi_diag, -1.0, 1.0)

def smc_velocity_tracking(nu_curr, nu_ref, params):
    e_nu = nu_curr - nu_ref
    s = e_nu 
    v_eq = -LAMBDA @ e_nu 
    v_robust = -K_SMC @ saturate(s, PHI)
    
    acc_cmd = v_eq + v_robust
    
    # Safety Clamping
    acc_cmd[0] = np.clip(acc_cmd[0], -params.acc_max, params.acc_max)
    acc_cmd[1] = np.clip(acc_cmd[1], -params.acc_max, params.acc_max)
    acc_cmd[2] = np.clip(acc_cmd[2], -params.w_acc_max, params.w_acc_max)
    
    return acc_cmd

# -------------------------------------------------------------------
# 5. SIMULATION
# -------------------------------------------------------------------
params = OmniParams()
T = 30.0
dt = 0.01; dt_dwa = 0.1
dwa_steps = int(dt_dwa / dt)
N = int(T / dt); t = np.arange(N) * dt

start_xy = np.array([-4.0, -4.0])
goal_xy = np.array([4.0, 4.0])
start_pos = np.array([-4.0, -4.0, 0.0]) # Start East
obstacles_xy = [
    np.array([0.0, 0.0]), np.array([-2.0, 2.0]), 
    np.array([2.0, -2.0]), np.array([-1.5, -1.0]), np.array([1.0, 2.5])
]

R_chassis = 0.3
astar = AStarPlanner(-5, 5, -5, 5, 0.2, obstacles_xy, safety_margin=R_chassis+0.2)
dwa = DWAPlanner(params)
global_path = astar.find_path(start_xy, goal_xy)

# Init
x, y, th = np.zeros(N), np.zeros(N), np.zeros(N)
x[0], y[0], th[0] = start_pos 
nu_prev = np.zeros(3); phi_dot_hist = np.zeros((N, 3)); p_prev = start_pos; nu_dwa = np.zeros(3)

M_sim = np.diag([params.m]*2 + [params.Iz]) * 1.2
D = np.diag([params.dx, params.dy, params.d_om])
W_dist = np.array([2.0, 1.0, 0.5]) 

# Lookahead Helper
def get_local_target(path, p_curr, lookahead_dist=1.0):
    dists = np.linalg.norm(path - p_curr[:2], axis=1)
    min_idx = np.argmin(dists)
    target_idx = min_idx
    curr_dist = 0.0
    while curr_dist < lookahead_dist and target_idx < len(path)-1:
        curr_dist += np.linalg.norm(path[target_idx+1] - path[target_idx])
        target_idx += 1
    return path[target_idx]

# Kinematics
alpha = np.deg2rad([60.0, 180.0, -60.0])
A_kin = np.array([
    [np.sin(alpha[0]), -np.cos(alpha[0]), -params.R],
    [np.sin(alpha[1]), -np.cos(alpha[1]), -params.R],
    [np.sin(alpha[2]), -np.cos(alpha[2]), -params.R]
])

print("Running Simulation...")
for k in range(1, N):
    p_k = p_prev
    
    # --- PLANNER LOOP (10Hz) ---
    if k % dwa_steps == 0:
        if np.linalg.norm(p_k[:2] - goal_xy) < 0.2:
            end_idx = k
            break
        else:
            end_idx = N
            
        local_target = get_local_target(global_path, p_k)
        nu_dwa = dwa.plan(p_k, nu_prev, local_target, obstacles_xy, dt_sim=dt_dwa)

    # --- CONTROL LOOP (100Hz) ---
    nu_dot_des = smc_velocity_tracking(nu_prev, nu_dwa, params)
    tau = feedback_linearizing_tau(nu_prev, nu_dot_des, params)
    
    wL = build_B_tau(params) @ tau
    rhs = wL + W_dist - coriolis_term(nu_prev, params) - D @ nu_prev
    nudot = np.linalg.inv(M_sim) @ rhs 
    nu_curr = nu_prev + nudot * dt
    
    th_k = p_k[2]
    R_th = np.array([[np.cos(th_k), -np.sin(th_k), 0], [np.sin(th_k), np.cos(th_k), 0], [0,0,1]])
    p_prev = p_prev + (R_th @ nu_curr) * dt
    
    x[k], y[k], th[k] = p_prev
    phi_dot_hist[k] = (1.0/params.r) * (A_kin @ nu_curr)
    nu_prev = nu_curr

# Truncate
x, y, th = x[:end_idx], y[:end_idx], th[:end_idx]
phi_dot_hist = phi_dot_hist[:end_idx]
t = t[:end_idx]

# ----------------- VISUALIZATION -----------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_aspect('equal'); ax.grid(True)
ax.set_xlim([-5, 5]); ax.set_ylim([-5, 5])
ax.set_title("A* + DWA + Robust SMC")

ax.plot(start_xy[0], start_xy[1], 'go', markersize=10, label="Start")
ax.plot(goal_xy[0], goal_xy[1], 'r*', markersize=15, label="Goal")
for obs in obstacles_xy:
    ax.add_patch(Circle(obs, radius=R_chassis + 0.2, color='gray', alpha=0.3))
    ax.plot(obs[0], obs[1], 'kX')
ax.plot(global_path[:, 0], global_path[:, 1], 'y-', linewidth=3, alpha=0.8, label="A* Path")

robot_poly = Polygon(np.zeros((3,2)), facecolor='m', edgecolor='k')
robot_circle = Circle((0,0), radius=R_chassis, color='m', alpha=0.1)
path_line, = ax.plot([], [], 'c--', label="Robot Path")
wheel_rects = [Polygon(np.zeros((4,2)), facecolor='k') for _ in range(3)]
for w in wheel_rects: ax.add_patch(w)
ax.add_patch(robot_poly); ax.add_patch(robot_circle)

dummy = [0]*3
quiver = ax.quiver(dummy, dummy, dummy, dummy, color='b', scale=50, width=0.005)

def get_geom(x, y, th):
    base = np.array([[R_chassis, 0], [-R_chassis/2, 0.26], [-R_chassis/2, -0.26]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    poly = (R @ base.T).T + np.array([x,y])
    alpha = np.deg2rad([60, 180, -60])
    w_pos = (R @ np.array([params.R*np.cos(alpha), params.R*np.sin(alpha)])).T + np.array([x,y])
    w_ang = th + alpha - np.pi/2
    return poly, w_pos, w_ang

def get_rect(c, a):
    corn = np.array([[0.07, 0.03], [-0.07, 0.03], [-0.07, -0.03], [0.07, -0.03]])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (R @ corn.T).T + c

def animate(i):
    poly, w_pos, w_ang = get_geom(x[i], y[i], th[i])
    robot_poly.set_xy(poly)
    robot_circle.center = (x[i], y[i])
    path_line.set_data(x[:i+1], y[:i+1])
    
    U, V, X, Y = [], [], [], []
    for j in range(3):
        wheel_rects[j].set_xy(get_rect(w_pos[j], w_ang[j]))
        mag = phi_dot_hist[i, j] * 0.2
        X.append(w_pos[j,0]); Y.append(w_pos[j,1])
        U.append(mag * np.cos(w_ang[j])); V.append(mag * np.sin(w_ang[j]))
    quiver.set_offsets(np.c_[X, Y])
    quiver.set_UVC(U, V)
    return [robot_poly, robot_circle, path_line, quiver] + wheel_rects

ani = FuncAnimation(fig, animate, frames=np.arange(0, len(x), 5), interval=30, blit=True)
ani.save('omni_astar_dwa_smc_yawfix.gif', writer='pillow', fps=30)