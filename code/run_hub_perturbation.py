"""
Command-Hub Lesion / Perturbation Analysis on Both Trained Connectome Controllers.
"""

import os
import sys
import json
import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from connectome import build_full_connectome
from cart_pole_env import CartPendulumEnv
from ballplane_env import BallPlaneEnv
from models import CElegansFullConnectomeController, BallPlaneConnectomeController


def forward_step_lesion(ctrl, obs, v_prev, lesioned_idx=None):
    effective_w = ctrl.W * ctrl.adj_mask
    synaptic_input = torch.matmul(torch.tanh(v_prev), effective_w.t())
    sensory_input = ctrl.sens_in(obs)
    tau_clamped = torch.clamp(torch.abs(ctrl.tau), min=0.005, max=0.5)
    dv = (-(v_prev - ctrl.v_leak) + synaptic_input + sensory_input) / tau_clamped
    v_next = torch.clamp(v_prev + ctrl.dt * dv, -5.0, 5.0)
    if lesioned_idx is not None and len(lesioned_idx) > 0:
        v_next = v_next.clone()
        v_next[:, lesioned_idx] = 0.0
    u_max = ctrl.u_max if hasattr(ctrl, "u_max") else ctrl.theta_max
    action = u_max * torch.tanh(ctrl.motor_out(torch.tanh(v_next))).squeeze(-1)
    return float(action.item()), v_next


def eval_cart_lesion(ctrl, lesioned_idx):
    dt = 0.02
    env = CartPendulumEnv(dt=dt, max_steps=400)
    obs = env.reset(initial_state=[-0.3, 0.0, 0.20, 0.0])
    h = ctrl.init_hidden(1)
    us = []
    survived = True
    for _ in range(400):
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            act, h = forward_step_lesion(ctrl, obs_t, h, lesioned_idx)
        obs, _, term, _, info = env.step(act)
        us.append(info["u"])
        if term:
            survived = False
    us_arr = np.array(us)
    effort = float(np.sum(us_arr ** 2) * dt)
    peak = float(np.max(np.abs(us_arr)))

    env_imp = CartPendulumEnv(dt=dt, max_steps=500)
    obs = env_imp.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
    h = ctrl.init_hidden(1)
    max_dev = 0.0
    surv_imp = True
    for step in range(500):
        cur_t = step * dt
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            act, h = forward_step_lesion(ctrl, obs_t, h, lesioned_idx)
        if 2.0 <= cur_t < 2.1:
            act += 5.0
        obs, _, term, _, _ = env_imp.step(np.clip(act, -20.0, 20.0))
        if cur_t >= 2.0:
            max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
        if term:
            surv_imp = False

    return {
        "survived_tilt": survived,
        "tilt_effort_N2s": effort,
        "tilt_peak_force_N": peak,
        "survived_imp": surv_imp,
        "impulse_max_deg": float(max_dev),
    }


def eval_bp_lesion(ctrl, lesioned_idx):
    dt = 0.002
    x_scale, v_scale, theta_max = 0.15, 0.50, 0.34906585
    env = BallPlaneEnv(dt=dt)
    env.reset(0.0, 0.0, 0.0)
    h = ctrl.init_hidden(1)
    steps = int(6.0 / dt)
    t_arr = np.linspace(0.0, 6.0, steps)
    xs, us = np.zeros(steps), np.zeros(steps)
    hit_rail = False
    for k in range(steps):
        t = t_arr[k]
        xr = 0.15 if t >= 1.0 else 0.0
        x, dx, th = env.state
        xs[k] = x
        if abs(x) >= 0.2999:
            hit_rail = True
        obs_t = torch.tensor([[(x - xr) / x_scale, dx / v_scale, th / theta_max, xr / x_scale]], dtype=torch.float32)
        with torch.no_grad():
            u_cmd, h = forward_step_lesion(ctrl, obs_t, h, lesioned_idx)
        us[k] = u_cmd
        env.step_rk4(u_cmd, dist_force=0.0)
    post = t_arr >= 1.0
    tp = t_arr[post] - 1.0
    xp = xs[post]
    up = us[post]
    iae = float(np.sum(np.abs(xp - 0.15)) * dt)
    mp = float(max(0.0, (np.max(xp) - 0.15) / 0.15 * 100.0))
    ess_mm = float(np.mean(np.abs(xp[tp >= tp[-1] - 1.0] - 0.15)) * 1000.0)
    effort = float(np.sum(up ** 2) * dt)
    return {
        "IAE": iae,
        "overshoot_pct": mp,
        "ess_mm": ess_mm,
        "effort_rad2s": effort,
        "hit_rail": hit_rail,
    }


def main():
    data_dir = os.path.join(BASE_DIR, "data", "connectome")
    models_dir = os.path.join(BASE_DIR, "models")
    results_dir = os.path.join(BASE_DIR, "results")

    fc = build_full_connectome(data_dir)
    adj_bin = (fc["adj_matrix"] > 0).astype(int)
    np.fill_diagonal(adj_bin, 0)
    tot_deg = adj_bin.sum(axis=0) + adj_bin.sum(axis=1)
    sorted_idx = np.argsort(tot_deg)[::-1].tolist()
    top4 = sorted_idx[:4]
    top8 = sorted_idx[:8]
    nonhub_pool = sorted_idx[12:]  # exclude top-12 hubs for matched random control

    cart_ctrl = CElegansFullConnectomeController(data_dir=data_dir)
    cart_ctrl.load_state_dict(torch.load(os.path.join(models_dir, "c_elegans_full_connectome.pt"), map_location="cpu"))
    cart_ctrl.eval()

    bp_ctrl = BallPlaneConnectomeController(data_dir=data_dir)
    bp_ctrl.load_state_dict(torch.load(os.path.join(models_dir, "connectome_ballplane.pt"), map_location="cpu"))
    bp_ctrl.eval()

    rng = np.random.default_rng(42)
    rand4_cart, rand4_bp = [], []
    rand8_cart, rand8_bp = [], []
    for _ in range(50):
        c4 = rng.choice(nonhub_pool, size=4, replace=False).tolist()
        c8 = rng.choice(nonhub_pool, size=8, replace=False).tolist()
        rand4_cart.append(eval_cart_lesion(cart_ctrl, c4))
        rand4_bp.append(eval_bp_lesion(bp_ctrl, c4))
        rand8_cart.append(eval_cart_lesion(cart_ctrl, c8))
        rand8_bp.append(eval_bp_lesion(bp_ctrl, c8))

    out = {
        "top4_indices": top4,
        "top4_degrees": [int(tot_deg[i]) for i in top4],
        "top8_indices": top8,
        "top8_degrees": [int(tot_deg[i]) for i in top8],
        "cart_pendulum": {
            "intact": eval_cart_lesion(cart_ctrl, []),
            "lesion_top4_hubs": eval_cart_lesion(cart_ctrl, top4),
            "lesion_top8_hubs": eval_cart_lesion(cart_ctrl, top8),
            "lesion_random4_nonhub_50draws": {
                "tilt_survival_count": int(sum(1 for r in rand4_cart if r["survived_tilt"])),
                "imp_survival_count": int(sum(1 for r in rand4_cart if r["survived_imp"])),
                "effort_mean": float(np.mean([r["tilt_effort_N2s"] for r in rand4_cart])),
                "effort_std": float(np.std([r["tilt_effort_N2s"] for r in rand4_cart], ddof=1)),
                "peak_force_mean": float(np.mean([r["tilt_peak_force_N"] for r in rand4_cart])),
                "impulse_mean_deg": float(np.mean([r["impulse_max_deg"] for r in rand4_cart])),
            },
            "lesion_random8_nonhub_50draws": {
                "tilt_survival_count": int(sum(1 for r in rand8_cart if r["survived_tilt"])),
                "imp_survival_count": int(sum(1 for r in rand8_cart if r["survived_imp"])),
                "effort_mean": float(np.mean([r["tilt_effort_N2s"] for r in rand8_cart])),
                "effort_std": float(np.std([r["tilt_effort_N2s"] for r in rand8_cart], ddof=1)),
                "peak_force_mean": float(np.mean([r["tilt_peak_force_N"] for r in rand8_cart])),
                "impulse_mean_deg": float(np.mean([r["impulse_max_deg"] for r in rand8_cart])),
            },
        },
        "ball_on_plane": {
            "intact": eval_bp_lesion(bp_ctrl, []),
            "lesion_top4_hubs": eval_bp_lesion(bp_ctrl, top4),
            "lesion_top8_hubs": eval_bp_lesion(bp_ctrl, top8),
            "lesion_random4_nonhub_50draws": {
                "IAE_mean": float(np.mean([r["IAE"] for r in rand4_bp])),
                "IAE_std": float(np.std([r["IAE"] for r in rand4_bp], ddof=1)),
                "overshoot_mean": float(np.mean([r["overshoot_pct"] for r in rand4_bp])),
                "ess_mm_mean": float(np.mean([r["ess_mm"] for r in rand4_bp])),
                "rail_fail_count": int(sum(1 for r in rand4_bp if r["hit_rail"])),
            },
            "lesion_random8_nonhub_50draws": {
                "IAE_mean": float(np.mean([r["IAE"] for r in rand8_bp])),
                "IAE_std": float(np.std([r["IAE"] for r in rand8_bp], ddof=1)),
                "overshoot_mean": float(np.mean([r["overshoot_pct"] for r in rand8_bp])),
                "ess_mm_mean": float(np.mean([r["ess_mm"] for r in rand8_bp])),
                "rail_fail_count": int(sum(1 for r in rand8_bp if r["hit_rail"])),
            },
        },
    }

    out_path = os.path.join(results_dir, "hub_perturbation_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("=== HUB PERTURBATION RESULTS ===")
    print(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
