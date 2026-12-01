"""
Multi-Seed Independent Training Variability Study across ALL Neural Controllers
(Connectome, MLP, LSTM) on BOTH Cart-Pendulum and Ball-on-a-Plane.
"""

import os
import sys
import json
import time
import argparse
import multiprocessing as mp
import numpy as np
import torch
import torch.optim as optim

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from cart_pole_env import CartPendulumEnv
from ballplane_env import BallPlaneEnv, ballplane_step_torch_rk4
from models import (
    CElegansFullConnectomeController,
    MLPController,
    LSTMController,
    BallPlaneConnectomeController,
    BallPlaneMLPController,
    BallPlaneLSTMController,
)

SEEDS = [101, 202, 303, 404, 505]
T_CRIT_DF4 = 2.7764451051977987  # exact 95% two-sided t critical value for df = 4


def _summary_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(T_CRIT_DF4 * std / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95_halfwidth": ci95, "values": [float(v) for v in arr]}


# =============================================================================
# 1. CART-PENDULUM MULTI-SEED WORKER
# =============================================================================

def _cart_rollout_loss(model, state, horizon=180, env=None):
    batch_size = state.shape[0]
    hidden = model.init_hidden(batch_size)
    total_loss = 0.0
    prev_action = torch.zeros(batch_size)
    for _ in range(horizon):
        action, hidden = model.forward_step(state, hidden)
        next_state = env.step_torch_rk4(state, action)
        x, x_dot, th, th_dot = next_state[:, 0], next_state[:, 1], next_state[:, 2], next_state[:, 3]
        act_diff = action - prev_action
        step_loss = (
            25.0 * (th ** 2) + 2.5 * (th_dot ** 2) + 4.0 * (x ** 2) +
            0.5 * (x_dot ** 2) + 0.01 * (action ** 2) + 0.08 * (act_diff ** 2)
        ).mean()
        total_loss = total_loss + step_loss
        prev_action = action
        state = next_state
    return total_loss / horizon


def _eval_cart_model(model, dt=0.02):
    model.eval()

    def step_fn(obs, h):
        with torch.no_grad():
            a, hn = model.forward_step(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), h)
        return float(a.item()), hn

    # 1. Severe initial tilt [-0.3, 0, 0.20, 0] (400 steps)
    env = CartPendulumEnv(dt=dt, max_steps=400)
    obs = env.reset(initial_state=[-0.3, 0.0, 0.20, 0.0])
    h = model.init_hidden(1)
    us, thetas = [], []
    survived_tilt = True
    for _ in range(400):
        act, h = step_fn(obs, h)
        obs, _, term, _, info = env.step(act)
        us.append(info["u"])
        thetas.append(abs(obs[2]))
        if term:
            survived_tilt = False
    us_arr = np.array(us)
    tilt_effort = float(np.sum(us_arr ** 2) * dt)
    tilt_peak = float(np.max(np.abs(us_arr)))

    # 2. Deterministic +5 N impulse
    env_imp = CartPendulumEnv(dt=dt, max_steps=500)
    obs = env_imp.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
    h = model.init_hidden(1)
    max_dev = 0.0
    survived_imp = True
    for step in range(500):
        cur_t = step * dt
        act, h = step_fn(obs, h)
        if 2.0 <= cur_t < 2.1:
            act += 5.0
        act = float(np.clip(act, -20.0, 20.0))
        obs, _, term, _, _ = env_imp.step(act)
        if cur_t >= 2.0:
            max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
        if term:
            survived_imp = False

    # 3. Identical 50-trial Monte Carlo
    rng_mc = np.random.default_rng(999)
    mc_effs, mc_peaks = [], []
    mc_falls = 0
    for _ in range(50):
        x_init = rng_mc.uniform(-0.4, 0.4)
        th_init = rng_mc.uniform(-0.25, 0.25)
        m_rand = float(0.5 * rng_mc.uniform(0.85, 1.15))
        env_mc = CartPendulumEnv(dt=dt, max_steps=400, m=m_rand)
        obs = env_mc.reset(initial_state=[x_init, 0.0, th_init, 0.0])
        h = model.init_hidden(1)
        u_t = []
        fell = False
        for _ in range(400):
            act, h = step_fn(obs, h)
            obs, _, term, _, info = env_mc.step(act)
            u_t.append(info["u"])
            if term:
                fell = True
        if fell:
            mc_falls += 1
        mc_effs.append(float(np.sum(np.array(u_t) ** 2) * dt))
        mc_peaks.append(float(np.max(np.abs(u_t))))

    # 4. Identical 20-trial random shock
    rng_sh = np.random.default_rng(42)
    sh_devs = []
    sh_falls = 0
    for _ in range(20):
        m_val = float(0.5 * rng_sh.uniform(0.85, 1.15))
        imp_val = float(rng_sh.uniform(4.0, 6.0))
        env_sh = CartPendulumEnv(dt=dt, max_steps=500, m=m_val)
        obs = env_sh.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
        h = model.init_hidden(1)
        mdev = 0.0
        fell = False
        for step in range(500):
            cur_t = step * dt
            act, h = step_fn(obs, h)
            if 2.0 <= cur_t < 2.1:
                act += imp_val
            act = float(np.clip(act, -20.0, 20.0))
            obs, _, term, _, _ = env_sh.step(act)
            if cur_t >= 2.0:
                mdev = max(mdev, abs(np.rad2deg(obs[2])))
            if term:
                fell = True
        if fell:
            sh_falls += 1
        sh_devs.append(mdev)

    return {
        "survived_tilt": survived_tilt,
        "tilt_effort_N2s": tilt_effort,
        "tilt_peak_force_N": tilt_peak,
        "survived_imp": survived_imp,
        "impulse_max_deg": float(max_dev),
        "mc50_mean_effort_N2s": float(np.mean(mc_effs)),
        "mc50_mean_peak_N": float(np.mean(mc_peaks)),
        "mc50_fail_count": mc_falls,
        "shock20_mean_deg": float(np.mean(sh_devs)),
        "shock20_fail_count": sh_falls,
    }


def _train_cart_worker(task):
    arch, seed, data_dir = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if arch == "Connectome":
        model = CElegansFullConnectomeController(data_dir=data_dir)
    elif arch == "MLP":
        model = MLPController()
    elif arch == "LSTM":
        model = LSTMController()
    else:
        raise ValueError(arch)

    optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    num_epochs = 300
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)
    env = CartPendulumEnv()

    val_gen = torch.Generator(device="cpu").manual_seed(9999)
    val_state = torch.cat([
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.8,
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.2,
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.35,
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.2,
    ], dim=-1)

    best_val = float("inf")
    best_sd = None
    batch_size = 32
    horizon = 180

    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        state = torch.cat([
            (torch.rand(batch_size, 1) - 0.5) * 0.8,
            (torch.rand(batch_size, 1) - 0.5) * 0.2,
            (torch.rand(batch_size, 1) - 0.5) * 0.35,
            (torch.rand(batch_size, 1) - 0.5) * 0.2,
        ], dim=-1)
        loss = _cart_rollout_loss(model, state, horizon=horizon, env=env)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == num_epochs:
            model.eval()
            with torch.no_grad():
                vloss = _cart_rollout_loss(model, val_state, horizon=horizon, env=env).item()
            if vloss < best_val:
                best_val = vloss
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    m = _eval_cart_model(model)
    m["seed"] = seed
    m["best_val_loss"] = best_val
    print(f"[Cart-{arch:10s} | seed={seed}] eff={m['tilt_effort_N2s']:.2f}, Fmax={m['tilt_peak_force_N']:.2f}N, imp={m['impulse_max_deg']:.2f}deg, MC50={m['mc50_mean_effort_N2s']:.2f}, fails=({m['mc50_fail_count']}/50,{m['shock20_fail_count']}/20)")
    return m


# =============================================================================
# 2. BALL-ON-A-PLANE MULTI-SEED WORKER
# =============================================================================

def _bp_rollout_loss(model, state, x_ref, horizon=350, dt=0.002, w_du=1.0):
    batch_size = state.shape[0]
    hidden = model.init_hidden(batch_size)
    total_loss = 0.0
    prev_u = torch.zeros(batch_size)
    theta_max = 0.34906585
    x_scale = 0.15
    v_scale = 0.50

    for _ in range(horizon):
        x_curr, dx_curr, th_curr = state[:, 0:1], state[:, 1:2], state[:, 2:3]
        e_x = x_curr - x_ref
        obs = torch.cat([e_x / x_scale, dx_curr / v_scale, th_curr / theta_max, x_ref / x_scale], dim=-1)
        u_cmd, hidden = model.forward_step(obs, hidden)
        if u_cmd.dim() > 1:
            u_cmd = u_cmd.squeeze(-1)
        next_state = ballplane_step_torch_rk4(state, u_cmd, dt=dt)
        x_next, dx_next, th_next = next_state[:, 0], next_state[:, 1], next_state[:, 2]
        pos_err = (x_next - x_ref.squeeze(-1)) / x_scale
        vel_err = dx_next / v_scale
        th_err = th_next / theta_max
        u_pen = u_cmd / theta_max
        u_diff = (u_cmd - prev_u) / theta_max
        stopper_pen = torch.relu(-0.28 - x_next) ** 2 + torch.relu(x_next - 0.28) ** 2
        step_loss = (
            30.0 * (pos_err ** 2) + 6.0 * (vel_err ** 2) + 1.5 * (th_err ** 2) +
            0.05 * (u_pen ** 2) + w_du * (u_diff ** 2) + 100.0 * stopper_pen
        ).mean()
        total_loss = total_loss + step_loss
        prev_u = u_cmd
        state = next_state
    return total_loss / horizon


def _eval_bp_model(model):
    model.eval()
    dt = 0.002
    x_scale, v_scale, theta_max = 0.15, 0.50, 0.34906585

    def sim_bp(env, duration, target_fn, dist_fn=None):
        steps = int(round(duration / dt))
        t_arr = np.linspace(0.0, duration, steps)
        xs, us = np.zeros(steps), np.zeros(steps)
        h = model.init_hidden(1)
        hit_rail = False
        for k in range(steps):
            t = t_arr[k]
            xr = target_fn(t)
            fd = dist_fn(t) if dist_fn is not None else 0.0
            x, dx, th = env.state
            xs[k] = x
            if abs(x) >= 0.2999:
                hit_rail = True
            obs = torch.tensor([[(x - xr) / x_scale, dx / v_scale, th / theta_max, xr / x_scale]], dtype=torch.float32)
            with torch.no_grad():
                u_t, h = model.forward_step(obs, h)
                u_cmd = float(u_t.item())
            us[k] = u_cmd
            env.step_rk4(u_cmd, dist_force=fd)
        return t_arr, xs, us, hit_rail

    # 1. Nominal 15 cm step
    env = BallPlaneEnv()
    env.reset(0.0, 0.0, 0.0)
    t_arr, xs, us, hit_step = sim_bp(env, 6.0, lambda t: 0.15 if t >= 1.0 else 0.0)
    post = t_arr >= 1.0
    t_p = t_arr[post] - 1.0
    x_p = xs[post]
    u_p = us[post]
    err = np.abs(x_p - 0.15)
    iae = float(np.sum(err) * dt)
    itae = float(np.sum(t_p * err) * dt)
    mp = float(max(0.0, (np.max(x_p) - 0.15) / 0.15 * 100.0))
    ess_mm = float(np.mean(np.abs(x_p[t_p >= t_p[-1] - 1.0] - 0.15)) * 1000.0)
    effort = float(np.sum(u_p ** 2) * dt)
    band_5 = 0.05 * 0.15
    out_5 = np.where(np.abs(x_p - 0.15) > band_5)[0]
    ts5 = 0.0 if len(out_5) == 0 else (float(t_p[out_5[-1] + 1]) if out_5[-1] + 1 < len(t_p) else float(t_p[-1]))

    # 2. Lateral impulse (0.15 N for 50 ms at t=3.0 s)
    env_d = BallPlaneEnv()
    env_d.reset(0.15, 0.0, 0.0)
    t_d, xs_d, _, hit_imp = sim_bp(env_d, 6.0, lambda t: 0.15, lambda t: 0.15 if 3.0 <= t < 3.05 else 0.0)
    dist_mm = float(np.max(np.abs(xs_d[t_d >= 3.0] - 0.15)) * 1000.0)

    # 3. Identical 50-trial Monte Carlo
    rng = np.random.default_rng(123)
    mc_iaes, mc_effs = [], []
    mc_fails = 0
    for _ in range(50):
        x0 = float(rng.uniform(-0.08, 0.08))
        dx0 = float(rng.uniform(-0.04, 0.04))
        th0 = float(rng.uniform(-0.04, 0.04))
        xt = float(rng.uniform(0.10, 0.20))
        m_r = float(0.05 * rng.uniform(0.85, 1.15))
        b_r = float(0.005 * rng.uniform(0.70, 1.30))
        env_m = BallPlaneEnv(m=m_r, b=b_r)
        env_m.reset(x=x0, dx=dx0, theta=th0)
        tm, xm, um, hit_m = sim_bp(env_m, 6.0, lambda t, xt=xt, x0=x0: xt if t >= 1.0 else x0)
        mpost = tm >= 1.0
        tp = tm[mpost] - 1.0
        xp = xm[mpost]
        up = um[mpost]
        ess_m = float(np.mean(np.abs(xp[tp >= tp[-1] - 1.0] - xt)) * 1000.0)
        if hit_m or ess_m > 20.0:
            mc_fails += 1
        mc_iaes.append(float(np.sum(np.abs(xp - xt)) * dt))
        mc_effs.append(float(np.sum(up ** 2) * dt))

    return {
        "step_IAE": iae,
        "step_ITAE": itae,
        "step_overshoot_pct": mp,
        "step_ess_mm": ess_mm,
        "step_settling_s": ts5,
        "step_effort_rad2s": effort,
        "step_hit_rail": hit_step,
        "disturbance_deflection_mm": dist_mm,
        "mc50_mean_IAE": float(np.mean(mc_iaes)),
        "mc50_mean_effort": float(np.mean(mc_effs)),
        "mc50_fail_count": mc_fails,
    }


def _train_bp_worker(task):
    arch, seed, data_dir = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if arch == "Connectome":
        model = BallPlaneConnectomeController(data_dir=data_dir)
    elif arch == "MLP":
        model = BallPlaneMLPController()
    elif arch == "LSTM":
        model = BallPlaneLSTMController()
    else:
        raise ValueError(arch)

    num_epochs = 300
    horizon = 350
    dt = 0.002
    batch_size = 32
    optimizer = optim.AdamW(model.parameters(), lr=0.004, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)

    val_gen = torch.Generator(device="cpu").manual_seed(9999)
    val_state = torch.cat([
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.40,
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.20,
        (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.20,
    ], dim=-1)
    val_xref = (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.40

    best_val = float("inf")
    best_sd = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        state = torch.cat([
            (torch.rand(batch_size, 1) - 0.5) * 0.40,
            (torch.rand(batch_size, 1) - 0.5) * 0.20,
            (torch.rand(batch_size, 1) - 0.5) * 0.20,
        ], dim=-1)
        x_ref = (torch.rand(batch_size, 1) - 0.5) * 0.40
        loss = _bp_rollout_loss(model, state, x_ref, horizon=horizon, dt=dt, w_du=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == num_epochs:
            model.eval()
            with torch.no_grad():
                vloss = _bp_rollout_loss(model, val_state, val_xref, horizon=horizon, dt=dt, w_du=1.0).item()
            if vloss < best_val:
                best_val = vloss
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    m = _eval_bp_model(model)
    m["seed"] = seed
    m["best_val_loss"] = best_val
    print(f"[BP-{arch:10s} | seed={seed}] IAE={m['step_IAE']:.4f}, Mp={m['step_overshoot_pct']:.2f}%, ess={m['step_ess_mm']:.2f}mm, eff={m['step_effort_rad2s']:.4f}, fails={m['mc50_fail_count']}/50")
    return m


def _merge_json(path, arch_key, seed_runs, summary):
    data = {"seeds": SEEDS, "architectures": {}}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data["seeds"] = SEEDS
    data.setdefault("architectures", {})[arch_key] = {
        "per_seed": seed_runs,
        "summary": summary,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=["cart_connectome", "cart_mlp", "cart_lstm", "bp_connectome", "bp_mlp", "bp_lstm"],
    )
    args = parser.parse_args()

    t0 = time.time()
    data_dir = os.path.join(BASE_DIR, "data", "connectome")
    results_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    stage_map = {
        "cart_connectome": ("cart", "Connectome"),
        "cart_mlp": ("cart", "MLP"),
        "cart_lstm": ("cart", "LSTM"),
        "bp_connectome": ("bp", "Connectome"),
        "bp_mlp": ("bp", "MLP"),
        "bp_lstm": ("bp", "LSTM"),
    }
    plant, arch = stage_map[args.stage]
    tasks = [(arch, s, data_dir) for s in SEEDS]

    worker = _train_cart_worker if plant == "cart" else _train_bp_worker
    with mp.Pool(processes=5) as pool:
        runs = pool.map(worker, tasks)

    if plant == "cart":
        summary = {
            "tilt_effort_N2s": _summary_stats([r["tilt_effort_N2s"] for r in runs]),
            "tilt_peak_force_N": _summary_stats([r["tilt_peak_force_N"] for r in runs]),
            "impulse_max_deg": _summary_stats([r["impulse_max_deg"] for r in runs]),
            "mc50_mean_effort_N2s": _summary_stats([r["mc50_mean_effort_N2s"] for r in runs]),
            "mc50_mean_peak_N": _summary_stats([r["mc50_mean_peak_N"] for r in runs]),
            "shock20_mean_deg": _summary_stats([r["shock20_mean_deg"] for r in runs]),
            "tilt_survival_count": int(sum(1 for r in runs if r["survived_tilt"])),
            "imp_survival_count": int(sum(1 for r in runs if r["survived_imp"])),
            "mc50_total_fails": int(sum(r["mc50_fail_count"] for r in runs)),
            "mc50_total_trials": 50 * len(runs),
            "mc50_fail_rate_pct": 100.0 * sum(r["mc50_fail_count"] for r in runs) / (50.0 * len(runs)),
            "shock20_total_fails": int(sum(r["shock20_fail_count"] for r in runs)),
            "shock20_fail_rate_pct": 100.0 * sum(r["shock20_fail_count"] for r in runs) / (20.0 * len(runs)),
        }
        out_path = os.path.join(results_dir, "multiseed_cart_results.json")
        _merge_json(out_path, arch, runs, summary)
    else:
        summary = {
            "step_IAE": _summary_stats([r["step_IAE"] for r in runs]),
            "step_overshoot_pct": _summary_stats([r["step_overshoot_pct"] for r in runs]),
            "step_ess_mm": _summary_stats([r["step_ess_mm"] for r in runs]),
            "step_settling_s": _summary_stats([r["step_settling_s"] for r in runs]),
            "step_effort_rad2s": _summary_stats([r["step_effort_rad2s"] for r in runs]),
            "disturbance_deflection_mm": _summary_stats([r["disturbance_deflection_mm"] for r in runs]),
            "mc50_mean_IAE": _summary_stats([r["mc50_mean_IAE"] for r in runs]),
            "mc50_mean_effort": _summary_stats([r["mc50_mean_effort"] for r in runs]),
            "step_rail_fail_count": int(sum(1 for r in runs if r["step_hit_rail"])),
            "mc50_total_fails": int(sum(r["mc50_fail_count"] for r in runs)),
            "mc50_total_trials": 50 * len(runs),
            "mc50_fail_rate_pct": 100.0 * sum(r["mc50_fail_count"] for r in runs) / (50.0 * len(runs)),
        }
        out_path = os.path.join(results_dir, "multiseed_ballplane_results.json")
        _merge_json(out_path, arch, runs, summary)

    print(f"Stage {args.stage} completed in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
