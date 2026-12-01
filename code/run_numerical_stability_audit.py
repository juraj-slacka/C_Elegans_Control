"""
Numerical Stability, Sub-Stepping Sensitivity, and Membrane Clipping Audit
for BOTH Cart-Pendulum and Ball-on-a-Plane C. elegans Connectome Checkpoints.
"""

import os
import sys
import json
import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from cart_pole_env import CartPendulumEnv
from ballplane_env import BallPlaneEnv
from models import CElegansFullConnectomeController, BallPlaneConnectomeController


def integrate_connectome_step(ctrl, obs_tensor, v_prev, method="euler", n_sub=1, track_clip=False):
    # Integrate connectome ODE over ctrl.dt using Forward Euler or RK4 with n_sub sub-steps.
    effective_w = ctrl.W * ctrl.adj_mask
    sensory_input = ctrl.sens_in(obs_tensor)
    tau_clamped = torch.clamp(torch.abs(ctrl.tau), min=0.005, max=0.5)
    sub_dt = ctrl.dt / float(n_sub)

    def rhs(v):
        syn = torch.matmul(torch.tanh(v), effective_w.t())
        return (-(v - ctrl.v_leak) + syn + sensory_input) / tau_clamped

    v = v_prev
    clip_hits = 0
    clip_mask_any = torch.zeros(ctrl.n_neurons, dtype=torch.bool)
    total_evals = 0

    for _ in range(n_sub):
        if method == "euler":
            v = v + sub_dt * rhs(v)
        elif method == "rk4":
            k1 = rhs(v)
            k2 = rhs(v + 0.5 * sub_dt * k1)
            k3 = rhs(v + 0.5 * sub_dt * k2)
            k4 = rhs(v + sub_dt * k3)
            v = v + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            raise ValueError(f"Unknown method: {method}")

        if track_clip:
            clipped = (v.abs() >= 5.0 - 1e-6).squeeze(0)
            clip_hits += int(clipped.sum().item())
            clip_mask_any = clip_mask_any | clipped
            total_evals += ctrl.n_neurons
        v = torch.clamp(v, -5.0, 5.0)

    u_max = ctrl.u_max if hasattr(ctrl, "u_max") else ctrl.theta_max
    action = u_max * torch.tanh(ctrl.motor_out(torch.tanh(v))).squeeze(-1)
    return float(action.item()), v, clip_hits, clip_mask_any, total_evals


def eval_cart_config(ctrl, method="euler", n_sub=1, plant_sub=1):
    dt = 0.02
    plant_dt = dt / float(plant_sub)

    # 1. Severe initial tilt [-0.3, 0, 0.20, 0]
    env = CartPendulumEnv(dt=plant_dt, max_steps=400 * plant_sub)
    obs = env.reset(initial_state=[-0.3, 0.0, 0.20, 0.0])
    h = ctrl.init_hidden(1)
    us, thetas = [], []
    survived_tilt = True
    clip_hits_total, total_evals_total = 0, 0
    neurons_clipped = torch.zeros(ctrl.n_neurons, dtype=torch.bool)

    for _ in range(400):
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            act, h, hits, mask_any, evals = integrate_connectome_step(
                ctrl, obs_t, h, method=method, n_sub=n_sub, track_clip=True
            )
        clip_hits_total += hits
        total_evals_total += evals
        neurons_clipped = neurons_clipped | mask_any
        for _ in range(plant_sub):
            obs, _, term, _, info = env.step(act)
            thetas.append(abs(obs[2]))
            if term:
                survived_tilt = False
        us.append(info["u"])

    us_arr = np.array(us)
    tilt_effort = float(np.sum(us_arr ** 2) * dt)
    tilt_peak = float(np.max(np.abs(us_arr)))

    # 2. Deterministic impulse (+5.0 N for 0.1 s at t=2.0 s)
    env_imp = CartPendulumEnv(dt=plant_dt, max_steps=500 * plant_sub)
    obs = env_imp.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
    h = ctrl.init_hidden(1)
    max_dev = 0.0
    survived_imp = True
    for step in range(500):
        cur_t = step * dt
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            act, h, hits, mask_any, evals = integrate_connectome_step(
                ctrl, obs_t, h, method=method, n_sub=n_sub, track_clip=True
            )
        clip_hits_total += hits
        total_evals_total += evals
        neurons_clipped = neurons_clipped | mask_any
        u = act + (5.0 if 2.0 <= cur_t < 2.1 else 0.0)
        u = float(np.clip(u, -20.0, 20.0))
        for _ in range(plant_sub):
            obs, _, term, _, _ = env_imp.step(u)
            if cur_t >= 2.0:
                max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
            if term:
                survived_imp = False

    # 3. Nominal upright balancing (100 episodes with seed=42) - track clipping too
    np.random.seed(42)
    torch.manual_seed(42)
    nom_clip_hits, nom_evals = 0, 0
    nom_survivals = 0
    nom_efforts = []
    for _ in range(20):
        env_n = CartPendulumEnv(dt=plant_dt, max_steps=500 * plant_sub)
        obs = env_n.reset()
        h = ctrl.init_hidden(1)
        u_nom = []
        term_flag = False
        for _ in range(500):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act, h, hits, mask_any, evals = integrate_connectome_step(
                    ctrl, obs_t, h, method=method, n_sub=n_sub, track_clip=True
                )
            nom_clip_hits += hits
            nom_evals += evals
            for _ in range(plant_sub):
                obs, _, term, _, info = env_n.step(act)
                if term:
                    term_flag = True
            u_nom.append(info["u"])
            if term_flag:
                break
        if not term_flag:
            nom_survivals += 1
        nom_efforts.append(float(np.sum(np.array(u_nom) ** 2) * dt))

    return {
        "survived_tilt": survived_tilt,
        "tilt_effort_N2s": tilt_effort,
        "tilt_peak_force_N": tilt_peak,
        "survived_imp": survived_imp,
        "impulse_max_deg": float(max_dev),
        "nominal_20ep_survival": nom_survivals / 20.0,
        "nominal_20ep_effort": float(np.mean(nom_efforts)),
        "clip_pct_tilt_plus_imp": 100.0 * clip_hits_total / max(1, total_evals_total),
        "neurons_ever_clipped": int(neurons_clipped.sum().item()),
        "clip_pct_nominal": 100.0 * nom_clip_hits / max(1, nom_evals),
    }


def eval_ballplane_config(ctrl, method="euler", n_sub=1, plant_sub=1):
    dt = 0.002
    plant_dt = dt / float(plant_sub)
    x_scale, v_scale = 0.15, 0.50
    theta_max = 0.34906585

    def run_bp(duration, target_fn, dist_fn, x0=0.0):
        env = BallPlaneEnv(dt=plant_dt)
        env.reset(x=x0, dx=0.0, theta=0.0)
        h = ctrl.init_hidden(1)
        steps = int(round(duration / dt))
        t_arr = np.linspace(0.0, duration, steps)
        xs, us = np.zeros(steps), np.zeros(steps)
        hits_tot, evals_tot = 0, 0
        neurons_clipped = torch.zeros(ctrl.n_neurons, dtype=torch.bool)
        for k in range(steps):
            t = t_arr[k]
            xr = target_fn(t)
            fd = dist_fn(t) if dist_fn is not None else 0.0
            x, dx, th = env.state
            xs[k] = x
            obs_t = torch.tensor([[(x - xr) / x_scale, dx / v_scale, th / theta_max, xr / x_scale]], dtype=torch.float32)
            with torch.no_grad():
                u_cmd, h, hits, mask_any, evals = integrate_connectome_step(
                    ctrl, obs_t, h, method=method, n_sub=n_sub, track_clip=True
                )
            us[k] = u_cmd
            hits_tot += hits
            evals_tot += evals
            neurons_clipped = neurons_clipped | mask_any
            for _ in range(plant_sub):
                env.step_rk4(u_cmd, dist_force=fd)
        return t_arr, xs, us, hits_tot, evals_tot, neurons_clipped

    # 1. Step 0 -> 0.15 m at t=1.0 s
    t_arr, xs, us, h1, e1, m1 = run_bp(6.0, lambda t: 0.15 if t >= 1.0 else 0.0, None, x0=0.0)
    post = t_arr >= 1.0
    t_post = t_arr[post] - 1.0
    x_post = xs[post]
    u_post = us[post]
    err = np.abs(x_post - 0.15)
    iae = float(np.sum(err) * dt)
    itae = float(np.sum(t_post * err) * dt)
    mp = float(max(0.0, (np.max(x_post) - 0.15) / 0.15 * 100.0))
    ess_mm = float(np.mean(np.abs(x_post[t_post >= t_post[-1] - 1.0] - 0.15)) * 1000.0)
    effort = float(np.sum(u_post ** 2) * dt)

    # 2. Lateral impulse 0.15 N for 50 ms at t=3.0 s
    t_d, xs_d, _, h2, e2, m2 = run_bp(
        6.0, lambda t: 0.15, lambda t: 0.15 if 3.0 <= t < 3.05 else 0.0, x0=0.15
    )
    max_def_mm = float(np.max(np.abs(xs_d[t_d >= 3.0] - 0.15)) * 1000.0)

    return {
        "IAE": iae,
        "ITAE": itae,
        "overshoot_pct": mp,
        "ess_mm": ess_mm,
        "effort_rad2s": effort,
        "disturbance_deflection_mm": max_def_mm,
        "clip_pct": 100.0 * (h1 + h2) / max(1, e1 + e2),
        "neurons_ever_clipped": int((m1 | m2).sum().item()),
    }


def main():
    data_dir = os.path.join(BASE_DIR, "data", "connectome")
    models_dir = os.path.join(BASE_DIR, "models")
    results_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Cart-pendulum checkpoint
    cart_ctrl = CElegansFullConnectomeController(data_dir=data_dir)
    cart_ctrl.load_state_dict(torch.load(os.path.join(models_dir, "c_elegans_full_connectome.pt"), map_location="cpu"))
    cart_ctrl.eval()
    tau_cart = torch.clamp(torch.abs(cart_ctrl.tau), 0.005, 0.5).detach().numpy() * 1000.0

    # Ball-plane checkpoint
    bp_ctrl = BallPlaneConnectomeController(data_dir=data_dir)
    bp_ctrl.load_state_dict(torch.load(os.path.join(models_dir, "connectome_ballplane.pt"), map_location="cpu"))
    bp_ctrl.eval()
    tau_bp = torch.clamp(torch.abs(bp_ctrl.tau), 0.005, 0.5).detach().numpy() * 1000.0

    configs = [
        ("euler_1_baseline", "euler", 1, 1),
        ("euler_2", "euler", 2, 1),
        ("euler_4", "euler", 4, 1),
        ("euler_10", "euler", 10, 1),
        ("rk4_1", "rk4", 1, 1),
        ("rk4_4", "rk4", 4, 1),
        ("euler_1_plant_halfdt", "euler", 1, 2),
    ]

    cart_audit = {}
    bp_audit = {}
    print("=== NUMERICAL STABILITY AUDIT: CART-PENDULUM (dt = 20 ms) ===")
    for cname, method, n_sub, p_sub in configs:
        res = eval_cart_config(cart_ctrl, method=method, n_sub=n_sub, plant_sub=p_sub)
        cart_audit[cname] = res
        print(
            f"  [{cname:22s}] surv=({res['survived_tilt']},{res['survived_imp']}) "
            f"eff={res['tilt_effort_N2s']:.3f} Fmax={res['tilt_peak_force_N']:.3f}N "
            f"imp={res['impulse_max_deg']:.3f}deg clip={res['clip_pct_tilt_plus_imp']:.3f}% "
            f"({res['neurons_ever_clipped']} neurons)"
        )

    print("\n=== NUMERICAL STABILITY AUDIT: BALL-ON-A-PLANE (dt = 2 ms) ===")
    for cname, method, n_sub, p_sub in configs:
        res = eval_ballplane_config(bp_ctrl, method=method, n_sub=n_sub, plant_sub=p_sub)
        bp_audit[cname] = res
        print(
            f"  [{cname:22s}] IAE={res['IAE']:.5f} Mp={res['overshoot_pct']:.3f}% "
            f"ess={res['ess_mm']:.3f}mm eff={res['effort_rad2s']:.5f} "
            f"dist={res['disturbance_deflection_mm']:.2f}mm clip={res['clip_pct']:.3f}% "
            f"({res['neurons_ever_clipped']} neurons)"
        )

    out = {
        "tau_summary": {
            "cart_pendulum": {
                "min_ms": float(tau_cart.min()),
                "max_ms": float(tau_cart.max()),
                "lt_10ms_count": int((tau_cart < 10.0).sum()),
                "lt_20ms_count": int((tau_cart < 20.0).sum()),
            },
            "ball_on_plane": {
                "min_ms": float(tau_bp.min()),
                "max_ms": float(tau_bp.max()),
                "lt_10ms_count": int((tau_bp < 10.0).sum()),
                "lt_20ms_count": int((tau_bp < 20.0).sum()),
            },
        },
        "cart_pendulum_audit": cart_audit,
        "ball_on_plane_audit": bp_audit,
    }
    out_path = os.path.join(results_dir, "numerical_stability_audit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
