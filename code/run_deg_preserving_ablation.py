"""
Degree-Preserving Rewired Connectome Ablation (Maslov-Sneppen Directed Rewiring)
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

from connectome import build_full_connectome
from cart_pole_env import CartPendulumEnv
from run_factorial_ablation import AblationConnectomeController, evaluate_model

SEEDS = [1000, 1037, 1074, 1111, 1148]
T_CRIT_DF4 = 2.7764451051977987


def make_degree_preserving_mask(adj_off_diag_orig, seed=0, n_swaps=26000):
    """
    Maslov-Sneppen directed edge-swap rewiring preserving EXACT per-neuron
    in-degree and out-degree for all 279 neurons, forbidding self-loops & duplicates.
    Adds diagonal self-loops afterwards to match 1,579 total active synapses.
    """
    rng = np.random.default_rng(seed)
    n = adj_off_diag_orig.shape[0]
    mat = (adj_off_diag_orig > 0).astype(np.int32).copy()
    np.fill_diagonal(mat, 0)

    edges_r, edges_c = np.where(mat > 0)
    edges = list(zip(edges_r.tolist(), edges_c.tolist()))
    edge_set = set(edges)
    m = len(edges)
    swaps_done = 0

    for _ in range(n_swaps):
        idx1 = int(rng.integers(0, m))
        idx2 = int(rng.integers(0, m))
        if idx1 == idx2:
            continue
        u, v = edges[idx1]
        x, y = edges[idx2]
        # Candidate swapped edges: (u -> y) and (x -> v)
        if u == y or x == v or u == x or v == y:
            continue
        if (u, y) in edge_set or (x, v) in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add((u, y))
        edge_set.add((x, v))
        edges[idx1] = (u, y)
        edges[idx2] = (x, v)
        swaps_done += 1

    rewired_off = np.zeros((n, n), dtype=np.float32)
    for r, c in edges:
        rewired_off[r, c] = 1.0

    # Assert exact in-degree & out-degree preservation
    orig_bin = (adj_off_diag_orig > 0).astype(np.int32)
    np.fill_diagonal(orig_bin, 0)
    assert np.array_equal(rewired_off.sum(axis=0).astype(int), orig_bin.sum(axis=0)), "In-degree mismatch!"
    assert np.array_equal(rewired_off.sum(axis=1).astype(int), orig_bin.sum(axis=1)), "Out-degree mismatch!"
    overlap = float(np.sum(rewired_off * orig_bin) / m)

    full_mask = rewired_off.copy()
    np.fill_diagonal(full_mask, 1.0)
    return full_mask, swaps_done, overlap


def run_worker(task):
    config_name, learn_tau, seed, data_dir = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    fc = build_full_connectome(data_dir)
    mask, swaps_done, overlap = make_degree_preserving_mask(fc["adj_matrix"], seed=seed + 7000)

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
        state = torch.cat([
            (torch.rand(batch_size, 1) - 0.5) * 0.8,
            (torch.rand(batch_size, 1) - 0.5) * 0.2,
            (torch.rand(batch_size, 1) - 0.5) * 0.35,
            (torch.rand(batch_size, 1) - 0.5) * 0.2,
        ], dim=-1)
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
    metrics["seed"] = seed
    metrics["swaps_done"] = swaps_done
    metrics["edge_overlap_pct"] = 100.0 * overlap
    print(f"[{config_name:28s} | seed={seed}] eff={metrics['tilt_effort_N2s']:.2f}, F_max={metrics['tilt_peak_force_N']:.2f}N, imp={metrics['impulse_max_deg']:.2f}deg, overlap={metrics['edge_overlap_pct']:.1f}%")
    return metrics


def _summarize(runs):
    eff = [r["tilt_effort_N2s"] for r in runs]
    fmx = [r["tilt_peak_force_N"] for r in runs]
    imp = [r["impulse_max_deg"] for r in runs]
    n = len(runs)
    return {
        "effort_mean": float(np.mean(eff)),
        "effort_std": float(np.std(eff, ddof=1)),
        "effort_ci95": float(T_CRIT_DF4 * np.std(eff, ddof=1) / np.sqrt(n)),
        "peak_force_mean": float(np.mean(fmx)),
        "peak_force_std": float(np.std(fmx, ddof=1)),
        "peak_force_ci95": float(T_CRIT_DF4 * np.std(fmx, ddof=1) / np.sqrt(n)),
        "impulse_mean_deg": float(np.mean(imp)),
        "impulse_std_deg": float(np.std(imp, ddof=1)),
        "impulse_ci95_deg": float(T_CRIT_DF4 * np.std(imp, ddof=1) / np.sqrt(n)),
        "survival_tilt_count": int(sum(1 for r in runs if r["survived_tilt"])),
        "survival_imp_count": int(sum(1 for r in runs if r["survived_imp"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["rewired_het", "rewired_hom"])
    args = parser.parse_args()

    t0 = time.time()
    data_dir = os.path.join(BASE_DIR, "data", "connectome")
    results_dir = os.path.join(BASE_DIR, "results")
    out_path = os.path.join(results_dir, "extended_ablation_results.json")

    # Seed extended_ablation_results.json with existing 4 configs from factorial_ablation_results.json
    if os.path.exists(out_path):
        with open(out_path) as f:
            ext = json.load(f)
    else:
        with open(os.path.join(results_dir, "factorial_ablation_results.json")) as f:
            base = json.load(f)
        ext = {
            "topology_stats": base["topology_stats"],
            "summary": base["summary"],
            "per_seed": base["per_seed"],
        }
        # Compute 95% CI for existing 4 configs too
        for cname, runs in ext["per_seed"].items():
            ext["summary"][cname] = _summarize(runs)

    if args.stage == "rewired_het":
        cname, learn_tau = "DegPreserving_Rewired_Het", True
    else:
        cname, learn_tau = "DegPreserving_Rewired_Hom", False

    tasks = [(cname, learn_tau, s, data_dir) for s in SEEDS]
    with mp.Pool(processes=5) as pool:
        runs = pool.map(run_worker, tasks)

    ext["per_seed"][cname] = runs
    ext["summary"][cname] = _summarize(runs)
    ext.setdefault("rewiring_verification", {})[cname] = {
        "mean_swaps": float(np.mean([r["swaps_done"] for r in runs])),
        "mean_edge_overlap_pct": float(np.mean([r["edge_overlap_pct"] for r in runs])),
        "in_out_degree_exact_match": True,
    }

    with open(out_path, "w") as f:
        json.dump(ext, f, indent=2)
    print(f"Stage {args.stage} completed in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
