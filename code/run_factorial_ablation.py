"""
Revision 1 Reproducible 2x2 Factorial Ablation Study (Cart-Pendulum):
Isolates Evolved Biological Topology vs. Continuous Leaky Biophysics.
"""

import os
import sys
import json
import time
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from connectome import build_full_connectome
from cart_pole_env import CartPendulumEnv


class AblationConnectomeController(nn.Module):
    def __init__(self, adj_mask_np, learn_tau=True, u_max=20.0, dt=0.02):
        super().__init__()
        self.n_neurons = adj_mask_np.shape[0]
        self.u_max = u_max
        self.dt = dt
        self.register_buffer('adj_mask', torch.tensor(adj_mask_np, dtype=torch.float32))
        self.W = nn.Parameter(torch.randn(self.n_neurons, self.n_neurons) * 0.15)
        self.tau = nn.Parameter(torch.ones(self.n_neurons) * 0.05, requires_grad=learn_tau)
        self.v_leak = nn.Parameter(torch.zeros(self.n_neurons))
        self.sens_in = nn.Linear(4, self.n_neurons, bias=False)
        self.motor_out = nn.Linear(self.n_neurons, 1, bias=False)

    def init_hidden(self, batch_size=1, device=None):
        return torch.zeros(batch_size, self.n_neurons, device=self.W.device if device is None else device)

    def forward_step(self, obs, v_prev):
        effective_w = self.W * self.adj_mask
        synaptic_input = torch.matmul(torch.tanh(v_prev), effective_w.t())
        sensory_input = self.sens_in(obs)
        tau_clamped = torch.clamp(torch.abs(self.tau), min=0.005, max=0.5)
        dv = (-(v_prev - self.v_leak) + synaptic_input + sensory_input) / tau_clamped
        v_next = torch.clamp(v_prev + self.dt * dv, -5.0, 5.0)
        action = self.u_max * torch.tanh(self.motor_out(torch.tanh(v_next))).squeeze(-1)
        return action, v_next


def make_random_sparse_mask(n_neurons=279, n_off_diag=1300, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_neurons, n_neurons), dtype=np.float32)
    off_rows, off_cols = np.where(~np.eye(n_neurons, dtype=bool))
    chosen = rng.choice(len(off_rows), size=n_off_diag, replace=False)
    mask[off_rows[chosen], off_cols[chosen]] = 1.0
    np.fill_diagonal(mask, 1.0)
    return mask


def evaluate_model(model, dt=0.02):
    model.eval()
    # 1. Severe initial tilt recovery
    env = CartPendulumEnv(dt=dt, max_steps=400)
    obs = env.reset(initial_state=[-0.3, 0.0, 0.20, 0.0])
    h = model.init_hidden(1)
    us, thetas = [], []
    survived_tilt = True
    for _ in range(400):
        with torch.no_grad():
            act, h = model.forward_step(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), h)
        obs, _, term, _, info = env.step(float(act.item()))
        us.append(info['u'])
        thetas.append(abs(obs[2]))
        if term:
            survived_tilt = False
    us_arr = np.array(us)
    tilt_effort = float(np.sum(us_arr ** 2) * dt)
    tilt_peak_force = float(np.max(np.abs(us_arr)))

    # 2. Deterministic +5.0 N impulse at t=2.0s for 0.1s
    env_imp = CartPendulumEnv(dt=dt, max_steps=500)
    obs = env_imp.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
    h = model.init_hidden(1)
    max_dev = 0.0
    survived_imp = True
    for step in range(500):
        cur_t = step * dt
        with torch.no_grad():
            act, h = model.forward_step(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), h)
            u = float(act.item())
        if 2.0 <= cur_t < 2.1:
            u += 5.0
        obs, _, term, _, _ = env_imp.step(u)
        if cur_t >= 2.0:
            max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
        if term:
            survived_imp = False

    return {
        'survived_tilt': survived_tilt,
        'tilt_effort_N2s': tilt_effort,
        'tilt_peak_force_N': tilt_peak_force,
        'survived_imp': survived_imp,
        'impulse_max_deg': float(max_dev),
    }


def run_worker(task):
    config_name, use_bio, learn_tau, seed, data_dir = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if use_bio:
        fc = build_full_connectome(data_dir)
        mask = (fc['adj_matrix'] > 0).astype(np.float32)
        np.fill_diagonal(mask, 1.0)
    else:
        mask = make_random_sparse_mask(279, 1300, seed=seed + 5000)

    model = AblationConnectomeController(mask, learn_tau=learn_tau, u_max=20.0, dt=0.02)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=0.01, weight_decay=1e-4)
    num_epochs = 200
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)
    env = CartPendulumEnv()

    batch_size = 32
    horizon = 180
    model.train()
    for _ in range(num_epochs):
        optimizer.zero_grad()
        x0 = (torch.rand(batch_size, 1) - 0.5) * 0.8
        x_dot0 = (torch.rand(batch_size, 1) - 0.5) * 0.2
        th0 = (torch.rand(batch_size, 1) - 0.5) * 0.35
        th_dot0 = (torch.rand(batch_size, 1) - 0.5) * 0.2
        state = torch.cat([x0, x_dot0, th0, th_dot0], dim=-1)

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

        (total_loss / horizon).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        optimizer.step()
        scheduler.step()

    metrics = evaluate_model(model)
    print(f"[{config_name:28s} | seed={seed}] effort={metrics['tilt_effort_N2s']:.2f} N^2s, F_max={metrics['tilt_peak_force_N']:.2f} N, imp={metrics['impulse_max_deg']:.2f} deg, surv=({metrics['survived_tilt']},{metrics['survived_imp']})")
    return config_name, seed, metrics


def main():
    t0 = time.time()
    data_dir = os.path.join(BASE_DIR, 'data', 'connectome')
    results_dir = os.path.join(BASE_DIR, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Topological degree statistics
    fc = build_full_connectome(data_dir)
    bio_off = (fc['adj_matrix'] > 0).astype(int)
    np.fill_diagonal(bio_off, 0)
    bio_in = bio_off.sum(axis=0)
    bio_out = bio_off.sum(axis=1)

    rand_masks = [make_random_sparse_mask(279, 1300, seed=s + 5000) for s in [101, 202, 303, 404, 505]]
    rand_in_all = []
    for rm in rand_masks:
        ro = rm.copy()
        np.fill_diagonal(ro, 0)
        rand_in_all.append(ro.sum(axis=0))
    rand_in_flat = np.concatenate(rand_in_all)

    topo_stats = {
        'connectome_off_diag_edges': int(bio_off.sum()),
        'connectome_total_active_with_autapses': int(bio_off.sum() + 279),
        'connectome_in_degree': {
            'mean': float(bio_in.mean()),
            'std_pop': float(bio_in.std(ddof=0)),
            'max': int(bio_in.max()),
        },
        'connectome_out_degree': {
            'mean': float(bio_out.mean()),
            'std_pop': float(bio_out.std(ddof=0)),
            'max': int(bio_out.max()),
        },
        'random_er_in_degree_across_5seeds': {
            'mean': float(rand_in_flat.mean()),
            'std_pop': float(rand_in_flat.std(ddof=0)),
            'max': int(rand_in_flat.max()),
        },
    }

    configs = [
        ('Connectome_Heterogeneous_tau', True, True),
        ('Connectome_Homogeneous_tau50', True, False),
        ('RandomSparse_Heterogeneous_tau', False, True),
        ('RandomSparse_Homogeneous_tau50', False, False),
    ]
    seeds = [1000, 1037, 1074, 1111, 1148]
    tasks = [(cname, bio, lt, s, data_dir) for (cname, bio, lt) in configs for s in seeds]

    print(f"Running 2x2 factorial ablation: {len(tasks)} runs (4 configs x 5 seeds, 200 epochs)...")
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=5) as pool:
        raw_out = pool.map(run_worker, tasks)

    grouped = {c[0]: [] for c in configs}
    for cname, seed, met in raw_out:
        grouped[cname].append({'seed': seed, **met})

    summary = {}
    print("\n=== 2x2 FACTORIAL ABLATION SUMMARY (200 epochs) ===")
    for cname, runs in grouped.items():
        effs = [r['tilt_effort_N2s'] for r in runs]
        pfs = [r['tilt_peak_force_N'] for r in runs]
        imps = [r['impulse_max_deg'] for r in runs]
        conv = [r for r in runs if r['survived_tilt'] and r['survived_imp']]
        c_effs = [r['tilt_effort_N2s'] for r in conv]
        c_pfs = [r['tilt_peak_force_N'] for r in conv]
        c_imps = [r['impulse_max_deg'] for r in conv]
        summary[cname] = {
            'effort_mean': float(np.mean(effs)),
            'effort_std': float(np.std(effs, ddof=1)),
            'peak_force_mean': float(np.mean(pfs)),
            'peak_force_std': float(np.std(pfs, ddof=1)),
            'impulse_mean_deg': float(np.mean(imps)),
            'impulse_std_deg': float(np.std(imps, ddof=1)),
            'survival_tilt_count': int(sum(r['survived_tilt'] for r in runs)),
            'survival_imp_count': int(sum(r['survived_imp'] for r in runs)),
            'converged_count': len(conv),
            'converged_only': {
                'effort_mean': float(np.mean(c_effs)) if conv else None,
                'effort_std': float(np.std(c_effs, ddof=1)) if len(conv) > 1 else 0.0,
                'peak_force_mean': float(np.mean(c_pfs)) if conv else None,
                'peak_force_std': float(np.std(c_pfs, ddof=1)) if len(conv) > 1 else 0.0,
                'impulse_mean_deg': float(np.mean(c_imps)) if conv else None,
                'impulse_std_deg': float(np.std(c_imps, ddof=1)) if len(conv) > 1 else 0.0,
            }
        }
        s = summary[cname]
        print(f"  {cname:30s} | Surv=({s['survival_tilt_count']},{s['survival_imp_count']})/5 | "
              f"Effort={s['effort_mean']:.2f}+/-{s['effort_std']:.2f} N^2s | "
              f"PeakF={s['peak_force_mean']:.2f}+/-{s['peak_force_std']:.2f} N | "
              f"Impulse={s['impulse_mean_deg']:.2f}+/-{s['impulse_std_deg']:.2f} deg")

    out_path = os.path.join(results_dir, 'factorial_ablation_results.json')
    with open(out_path, 'w') as f:
        json.dump({'topology_stats': topo_stats, 'summary': summary, 'per_seed': grouped, 'elapsed_s': time.time() - t0}, f, indent=2)
    print(f"Saved ablation results in {time.time() - t0:.1f}s to {out_path}")


if __name__ == '__main__':
    main()
