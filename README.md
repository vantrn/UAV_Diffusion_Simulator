# UAV Diffusion + EKF Tracking & Intercept Simulation 🚀

This project simulates **UAV-based target tracking**, **rocket pursuit**, and **intercept dynamics** using a hybrid of  
**diffusion denoising models**, **Extended Kalman Filters (EKF)**, and **guidance laws** (PD and PN).  
All runs produce real-time 3D and 2D visualizations.

---

## 🧠 Overview

Three core simulation modes demonstrate different behaviors:

| Mode | Script | Description |
|------|---------|-------------|
| **Tracker** | `tracker.py` | A UAV flying a curved path tracks a moving ground target (like a race car) using diffusion-enhanced EKF fusion. |
| **Follow** | `follow.py` | One rocket follows another using PD pursuit and diffusion-EKF state estimation. |
| **Intercept** | `intercept.py` | A defensive rocket launches when an incoming threat is 10–50 m away and intercepts it using Proportional Navigation (PN). |

---

## ⚙️ Architecture

**Core modules (in `src/`):**
- `config.py` – Simulation and noise parameters  
- `dynamics.py` – Target motion models (Nearly Constant Velocity)  
- `sensors.py` – Range–bearing–elevation model + Jacobian  
- `ekf.py` – EKF predict / update  
- `diffusion.py` – Conditional DDPM-lite denoiser  
- `controllers.py` – PD and PN guidance  
- `plots.py` – 3D & 2D Matplotlib visualization utilities  

---

## 🧪 Features

- 🌀 **Diffusion-Enhanced EKF** — smooths angular noise before EKF update  
- 🧭 **Adaptive Guidance** — PD pursuit & PN intercept with acceleration limits  
- 📈 **Performance Metrics** — range-to-go, closing speed, accel norm  
- 🖥️ **Pop-Up Plots** — simultaneous 3D + 2D dashboards  

---

## 🧰 Setup

```bash
git clone https://github.com/<your-username>/uav-diffusion-sim.git
cd uav-diffusion-sim
python -m venv .venv
source .venv/bin/activate   # (Mac/Linux)
pip install -r requirements.txt

## 🚀 Run Simulations

python tracker.py      # UAV tracking a moving ground target
python follow.py       # Pursuit: rocket follows another
python intercept.py    # Launch-on-close intercept