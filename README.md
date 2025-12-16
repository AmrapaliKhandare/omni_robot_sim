# Robust Autonomous Navigation for Omni-Directional Robots

## 🚀 Overview
This project implements a complete **Guidance, Navigation, and Control (GNC)** stack for a 3-wheeled omni-directional robot. It integrates **A* Global Planning**, **Dynamic Window Approach (DWA) Local Planning**, and **Robust Sliding Mode Control (SMC)** to achieve high-precision path following and obstacle avoidance in the presence of severe model uncertainties and external disturbances.

The system is validated through a high-fidelity Python simulation that visualizes the robot's holonomic motion, wheel kinematics, and dynamic response in real-time.

---

## ✨ Features
* **Global Planning:** A* algorithm calculates the optimal collision-free path on a static grid map using obstacle inflation for safety.
* **Local Planning:** DWA (Dynamic Window Approach) with a "carrot-chasing" lookahead ensures smooth local motion and dynamic obstacle avoidance.
* **Robust Control:** A cascaded architecture using Feedback Linearization (Inner Loop) and Sliding Mode Control (Outer Loop) effectively handles **50% mass uncertainty** and **constant wind disturbances**.
* **Holonomic Motion:** Demonstrates true omni-directional capabilities by strafing (moving sideways) while maintaining a fixed global heading.
* **Dual-Rate Simulation:** Implements a realistic 100Hz Control Loop and 10Hz Planning Loop architecture for numerical stability.

---

## 📂 File Structure

| File Name | Description |
| :--- | :--- |
| **`omni_dwa_astar_smc.py`** | **Main Simulation Script.** Contains the full stack (A*, DWA, SMC, Dynamics) and generates the final visualization GIF. |
| `omni_dynamics.py` | Defines the physical robot parameters (`OmniParams`) and the equations of motion (Lagrangian dynamics). |
| `kinematics_validation.py` | Script to verify the inverse kinematics matrix and wheel velocity mapping. |
| `omni_smc_controller.py` | Standalone script for testing the Sliding Mode Controller on simple trajectories. |

---

## 🛠️ Installation & Usage

### 1. Prerequisites
This project requires Python 3 and the following libraries:

```bash
pip install numpy matplotlib
