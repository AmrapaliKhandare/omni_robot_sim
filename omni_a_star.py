import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass, field
from queue import PriorityQueue
import os 

# -------------------------------------------------------------------
# OMNI DYNAMICS ESSENTIALS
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
# A* GLOBAL PATH PLANNER
# -------------------------------------------------------------------

@dataclass(order=True)
class AStarNode:
    f_cost: float = field(compare=True) 
    g_cost: float = field(compare=False)
    pos: tuple = field(compare=False)
    parent: tuple = field(compare=False)

class AStarPlanner:
    def __init__(self, x_min, x_max, y_min, y_max, resolution, obstacles, safety_margin=0.2):
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.resolution = resolution
        self.safety_margin = safety_margin 
        self.x_size = int((x_max - x_min) / resolution)
        self.y_size = int((y_max - y_min) / resolution)
        self.grid = np.zeros((self.x_size, self.y_size), dtype=bool) 

        # Build map with obstacles and safety margin
        for obs_xy in obstacles:
            x_idx, y_idx = self._xy_to_grid(obs_xy[0], obs_xy[1])
            safety_cells = int(safety_margin / resolution)
            
            # Inflate the obstacle area
            for i in range(-safety_cells, safety_cells + 1):
                for j in range(-safety_cells, safety_cells + 1):
                    new_x, new_y = x_idx + i, y_idx + j
                    if 0 <= new_x < self.x_size and 0 <= new_y < self.y_size:
                        self.grid[new_x, new_y] = True # Mark as True (Obstacle)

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
        # Euclidean distance heuristic in grid cells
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

        if not self._is_valid(start_pos) or not self._is_valid(goal_pos):
            print("Start or Goal is in an obstacle area. Path failed.")
            return np.array([start_xy, goal_xy])

        open_list = PriorityQueue()
        open_list.put(AStarNode(f_cost=0, g_cost=0, pos=start_pos, parent=None))
        g_costs = {start_pos: 0}
        parents = {start_pos: None}

        while not open_list.empty():
            current_node = open_list.get()
            current_pos = current_node.pos

            if current_pos == goal_pos:
                print("A* Path found successfully!")
                return self._reconstruct_path(current_pos, parents)

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                neighbor_pos = (current_pos[0] + dx, current_pos[1] + dy)
                
                if not self._is_valid(neighbor_pos):
                    continue

                cost = np.sqrt(dx**2 + dy**2) * self.resolution 
                new_g_cost = g_costs[current_pos] + cost

                if new_g_cost < g_costs.get(neighbor_pos, float('inf')):
                    g_costs[neighbor_pos] = new_g_cost
                    parents[neighbor_pos] = current_pos
                    
                    h_cost = self._heuristic(neighbor_pos, goal_pos) * self.resolution
                    f_cost = new_g_cost + h_cost
                    
                    open_list.put(AStarNode(f_cost=f_cost, g_cost=new_g_cost, pos=neighbor_pos, parent=current_pos))

        print("A* Failed to find a path. Returning start-goal line.")
        return np.array([start_xy, goal_xy])

# -------------------------------------------------------------------
# SMC TRACKING CONTROLLER 
# -------------------------------------------------------------------

LAMBDA = np.diag([2.0, 2.0, 3.0])      
K_SMC  = np.diag([3.0, 3.0, 4.0])      
PHI    = np.diag([0.005, 0.005, 0.005])

def saturate(s, phi):
    phi_diag = np.diag(phi) 
    return np.clip(s / phi_diag, -1.0, 1.0)

def track_waypoint_smc(p_curr, nu_curr, p_target, params: OmniParams):
    k_pos = 1.0 
    k_vel = 0.5 
    k_rot = 3.0 

    e_pos = p_target[:2] - p_curr[:2]
    dist = np.linalg.norm(e_pos)
    
    p_dot_d_xy = k_pos * e_pos
    v_mag = np.linalg.norm(p_dot_d_xy)
    if v_mag > 1.0:
        p_dot_d_xy = p_dot_d_xy * (1.0 / v_mag)
        
    if dist > 0.1:
        theta_d = np.arctan2(e_pos[1], e_pos[0])
    else:
        theta_d = p_curr[2]
        
    e_theta = theta_d - p_curr[2]
    e_theta = np.arctan2(np.sin(e_theta), np.cos(e_theta)) 
    p_dot_d_theta = k_rot * e_theta
    p_dot_d = np.array([p_dot_d_xy[0], p_dot_d_xy[1], p_dot_d_theta])
    
    th_k = p_curr[2]
    R_th_k = np.array([
        [np.cos(th_k), -np.sin(th_k), 0.0],
        [np.sin(th_k),  np.cos(th_k), 0.0],
        [0.0,         0.0,       1.0]
    ])
    p_dot_curr = R_th_k @ nu_curr
    
    p_ddot_d_xy = k_pos * e_pos - k_vel * p_dot_curr[:2] 
    p_ddot_d_theta = k_rot * e_theta 
    p_ddot_d = np.array([p_ddot_d_xy[0], p_ddot_d_xy[1], p_ddot_d_theta])
    
    # SMC Robust Control
    e_p = p_curr - p_target 
    e_p_dot = p_dot_curr - p_dot_d
    s = e_p_dot + LAMBDA @ e_p
    
    v_eq = p_ddot_d - LAMBDA @ e_p_dot
    v_robust = - K_SMC @ saturate(s, PHI)
    
    p_ddot_des_robust = v_eq + v_robust

    return p_ddot_des_robust, dist

# -------------------------------------------------------------------
# SIMULATION CORE
# -------------------------------------------------------------------

params = OmniParams()

T = 40.0 
dt = 0.01
N = int(T / dt)
t = np.arange(N) * dt

# Planner settings
start_xy = np.array([-4.0, -4.0])
goal_xy = np.array([4.0, 4.0])
start_pos = np.array([start_xy[0], start_xy[1], np.pi/4])
obstacles_xy = [
    np.array([0.0, 0.0]),
    np.array([-2.0, 2.0]),
    np.array([2.0, -2.0]),
    np.array([-1.5, -1.0]),
    np.array([1.0, 2.5]),
]

# --- A* Planning (Static Calculation) ---
# R_chassis is 0.3m. Safety margin = R_chassis + clearance (0.1m)
R_chassis = 0.3 
safety_margin = R_chassis + 0.2 
planner = AStarPlanner(
    x_min=-5.0, x_max=5.0, y_min=-5.0, y_max=5.0, 
    resolution=0.1, 
    obstacles=obstacles_xy, 
    safety_margin=safety_margin
)
global_path = planner.find_path(start_xy, goal_xy)
path_waypoints = global_path
current_waypoint_index = 0
waypoint_tolerance = 0.1 

# History storage and initialization
x, y, th = np.zeros(N), np.zeros(N), np.zeros(N)
x[0], y[0], th[0] = start_pos 
nu_prev = np.zeros(3)
p_prev  = start_pos 

# True System Dynamics Matrices (with uncertainty)
M = np.diag([params.m, params.m, params.Iz])
D = np.diag([params.dx, params.dy, params.d_om])
M_sim = M * 1.5 
W_dist = np.array([5.0, 3.0, 1.0])
M_sim_inv = np.linalg.inv(M_sim)

# Run Simulation
for k in range(1, N):
    
    p_k = p_prev 
    
    if current_waypoint_index >= len(path_waypoints):
        p_target = p_prev 
        p_ddot_des_robust = np.zeros(3)
        dist_to_target = 0.0
    else:
        p_target_xy = path_waypoints[current_waypoint_index]
        p_target = np.array([p_target_xy[0], p_target_xy[1], 0.0])
        
        p_ddot_des_robust, dist_to_target = track_waypoint_smc(p_k, nu_prev, p_target, params)

        if dist_to_target < waypoint_tolerance:
            current_waypoint_index += 1
            # print(f"Time {t[k]:.2f}s: Switched to Waypoint {current_waypoint_index}")

    if current_waypoint_index >= len(path_waypoints) and dist_to_target < waypoint_tolerance:
        x[k:] = x[k-1]; y[k:] = y[k-1]; th[k:] = th[k-1]
        break

    # ------------------ DYNAMICS PROPAGATION ------------------
    th_k = p_k[2]
    R_th_k = np.array([
        [np.cos(th_k), -np.sin(th_k), 0.0],
        [np.sin(th_k),  np.cos(th_k), 0.0],
        [0.0,         0.0,       1.0]
    ])
    
    nu_dot_d_k = np.linalg.solve(R_th_k, p_ddot_des_robust) 
    tau_k = feedback_linearizing_tau(nu_prev, nu_dot_d_k, params)
    
    B_tau = build_B_tau(params)
    wL = B_tau @ tau_k           
    rhs = wL + W_dist - coriolis_term(nu_prev, params) - D @ nu_prev
    nudot = M_sim_inv @ rhs 

    nu_curr = nu_prev + nudot * dt
    p_dot_curr = R_th_k @ nu_curr 
    p_curr = p_prev + p_dot_curr * dt

    # ------------------ LOGGING & UPDATE ------------------
    x[k], y[k], th[k] = p_curr
    nu_prev = nu_curr
    p_prev = p_curr

# Truncate to actual simulation length
end_k = np.where(x != 0)[0][-1] + 1 if np.any(x != 0) else 1
x, y, th = x[:end_k], y[:end_k], th[:end_k]
t = t[:end_k]

# -------------------------------------------------------------------
# VISUALIZATION LOGIC
# -------------------------------------------------------------------
R_chassis = 0.3 

def get_robot_polygon(x_curr, y_curr, th_curr):
    V_body = np.array([
        [ R_chassis, 0.0],
        [-R_chassis/2,  R_chassis*np.sqrt(3)/2],
        [-R_chassis/2, -R_chassis*np.sqrt(3)/2],
    ])
    R_world = np.array([
        [np.cos(th_curr), -np.sin(th_curr)],
        [np.sin(th_curr),  np.cos(th_curr)],
    ])
    V_world = (R_world @ V_body.T).T + np.array([x_curr, y_curr])
    return V_world

def get_wheel_positions(x_curr, y_curr, th_curr, R_wheel_pos=params.R):
    alpha = np.array([np.pi/3, np.pi, -np.pi/3]) 
    W_body = np.array([
        [R_wheel_pos * np.cos(alpha)],
        [R_wheel_pos * np.sin(alpha)]
    ]).T.reshape(3, 2)
    R_world = np.array([
        [np.cos(th_curr), -np.sin(th_curr)],
        [np.sin(th_curr),  np.cos(th_curr)],
    ])
    W_world = (R_world @ W_body.T).T + np.array([x_curr, y_curr])
    return W_world

# ----------------- PLOT SETUP -----------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_aspect('equal', adjustable='box')
ax.grid(True)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("A* Global Planner (Waypoint Tracking) with Robust SMC")
ax.set_xlim([-5.0, 5.0])
ax.set_ylim([-5.0, 5.0])

# Static Elements
ax.plot(x[0], y[0], 'go', markersize=10, label="Start")
ax.plot(goal_xy[0], goal_xy[1], 'r*', markersize=15, label="Goal")

# Plot obstacles and their safety zones
for obs in obstacles_xy:
    ax.plot(obs[0], obs[1], 'kX', markersize=10, zorder=2)
    # This gray circle represents the obstacle itself PLUS the safety margin
    circle = Circle(obs, radius=planner.safety_margin, color='gray', alpha=0.3, fill=True, zorder=-1)
    ax.add_patch(circle)

# Plot the A* Global Path
ax.plot(global_path[:, 0], global_path[:, 1], 'y-', linewidth=3, alpha=0.8, label="A* Global Path")

# Dynamic Elements Initialization
robot_patch = Polygon(get_robot_polygon(x[0], y[0], th[0]), closed=True, facecolor='m', edgecolor='k', linewidth=2)
ax.add_patch(robot_patch)

# NEW: Robot Safety Circle (visualizing its physical boundary)
robot_safety_circle = Circle((x[0], y[0]), radius=R_chassis, color='m', alpha=0.1, fill=True, zorder=0)
ax.add_patch(robot_safety_circle)

wheel_radius = params.r * 2
wheel_patches = []
for pos in get_wheel_positions(x[0], y[0], th[0]):
    wheel = Circle(pos, radius=wheel_radius, facecolor='k', edgecolor='k')
    ax.add_patch(wheel)
    wheel_patches.append(wheel)

path_line, = ax.plot([], [], 'c--', linewidth=1.5, label="Actual Path Trace (SMC)")
time_text = ax.text(-4.5, 4.5, '', transform=ax.transData)

# ----------------- ANIMATION FUNCTION -----------------
def animate(i):
    # Update Robot Chassis
    robot_patch.set_xy(get_robot_polygon(x[i], y[i], th[i]))
    
    # Update Robot Safety Circle
    robot_safety_circle.center = (x[i], y[i])
    
    # Update Wheels
    wheel_positions = get_wheel_positions(x[i], y[i], th[i])
    for j, wheel in enumerate(wheel_patches):
        wheel.center = wheel_positions[j]
        
    # Update Path Trace
    path_line.set_data(x[:i+1], y[:i+1])
    
    # Update Time
    time_text.set_text(f"Time: {t[i]:.2f}s")
    
    return [robot_patch, robot_safety_circle, path_line, time_text] + wheel_patches

# ----------------- RUN ANIMATION -----------------
skip_frames = 10 
animation = FuncAnimation(
    fig, 
    animate, 
    frames=np.arange(0, len(x), skip_frames), 
    interval=skip_frames * dt * 1000, 
    blit=True,
    repeat=False
)

# Save the animation as a GIF
animation.save('omni_astar_smc_runtime_viz_with_robot_radius.gif', writer='pillow', fps=30)
plt.close(fig) 
print("\nA* Path Planning and SMC Simulation complete. The animation has been generated with the robot's footprint.")