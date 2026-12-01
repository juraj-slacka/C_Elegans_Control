"""
Revision 1 Comprehensive Benchmark for Inverted Cart-Pendulum:
Evaluates the saved checkpoints (Connectome, MLP, LSTM) and Saturated LQR
"""

import os
import sys
import json
import time
import numpy as np
import torch
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from cart_pole_env import CartPendulumEnv
from models import (
    CElegansFullConnectomeController,
    MLPController,
    LSTMController,
    CartPendulumLQRController,
)


def make_step_fn(name, ctrl):
    if name == 'LQR Controller':
        return lambda obs, h: (ctrl.compute_action(obs), None)
    elif name == 'Scale-Matched MLP':
        def fn(obs, h):
            with torch.no_grad():
                a, _ = ctrl.forward_step(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), None)
            return float(a.item()), None
        return fn
    else:
        def fn(obs, h):
            with torch.no_grad():
                a, hn = ctrl.forward_step(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), h)
            return float(a.item()), hn
        return fn


def evaluate_nominal_all(controllers, n_episodes=100, max_steps=500, dt=0.02, seed=42):
    out = {}
    for name, (_, _, ctrl) in controllers.items():
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = CartPendulumEnv(dt=dt, max_steps=max_steps)
        step_fn = make_step_fn(name, ctrl)
        survivals = 0
        efforts = []
        settling_times = []
        for _ in range(n_episodes):
            obs = env.reset()
            h = ctrl.init_hidden(1)
            done = False
            step = 0
            us = []
            settled_step = None
            while not done:
                action, h = step_fn(obs, h)
                obs, _, terminated, truncated, info = env.step(action)
                us.append(info['u'])
                if abs(obs[2]) < 0.03 and abs(obs[0]) < 0.1:
                    if settled_step is None:
                        settled_step = step
                else:
                    settled_step = None
                step += 1
                done = terminated or truncated
            if not terminated:
                survivals += 1
                settling_times.append((settled_step * dt) if settled_step is not None else (max_steps * dt))
            else:
                settling_times.append(max_steps * dt)
            efforts.append(float(np.sum(np.array(us) ** 2) * dt))
        out[name] = {
            'survival_rate': survivals / n_episodes,
            'mean_effort_N2s': float(np.mean(efforts)),
            'std_effort_N2s': float(np.std(efforts, ddof=1)),
            'mean_settling_time_s': float(np.mean(settling_times)),
        }
    return out


def main():
    models_dir = os.path.join(BASE_DIR, 'models')
    results_dir = os.path.join(BASE_DIR, 'results')
    fig_dir = os.path.join(BASE_DIR, 'outputs', 'figures')
    data_dir = os.path.join(BASE_DIR, 'data', 'connectome')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    dt = 0.02

    fc = CElegansFullConnectomeController(data_dir=data_dir, u_max=20.0, dt=dt)
    fc.load_state_dict(torch.load(os.path.join(models_dir, 'c_elegans_full_connectome.pt'), map_location='cpu'))
    fc.eval()

    mlp = MLPController(in_features=4, hidden_dims=[128, 96, 55], u_max=20.0)
    mlp.load_state_dict(torch.load(os.path.join(models_dir, 'mlp_controller.pt'), map_location='cpu'))
    mlp.eval()

    lstm = LSTMController(in_features=4, hidden_size=64, u_max=20.0)
    lstm.load_state_dict(torch.load(os.path.join(models_dir, 'lstm_controller.pt'), map_location='cpu'))
    lstm.eval()

    lqr = CartPendulumLQRController(dt=dt, u_max=20.0)

    controllers = {
        'C. elegans Connectome': ('#2ca02c', '-', fc),
        'Scale-Matched MLP': ('#1f77b4', '-.', mlp),
        'LSTM Controller (H=64)': ('#9467bd', '--', lstm),
        'LQR Controller': ('#d62728', ':', lqr),
    }

    # 1. Nominal 100-episode evaluation
    nominal_metrics = evaluate_nominal_all(controllers, n_episodes=100, max_steps=500, dt=dt, seed=42)
    print("\n--- 1. Nominal 100-Episode Upright Balancing ---")
    for name, nm in nominal_metrics.items():
        print(f"  {name:24s}: effort={nm['mean_effort_N2s']:.2f} N^2 s, settle={nm['mean_settling_time_s']:.2f} s, surv={nm['survival_rate']*100:.0f}%")

    # 2. Severe Initial Tilt Recovery (8.0 s, 400 steps)
    steps = 400
    t = np.arange(steps) * dt
    init_state = np.array([-0.3, 0.0, 0.20, 0.0], dtype=np.float32)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    tilt_metrics = {}
    print("\n--- 2. Severe Initial Tilt Recovery ---")
    for name, (color, ls, ctrl) in controllers.items():
        step_fn = make_step_fn(name, ctrl)
        env = CartPendulumEnv(dt=dt, max_steps=steps)
        obs = env.reset(initial_state=init_state)
        h = ctrl.init_hidden(1)
        thetas, xs, us, works = [], [], [], []
        t0 = time.time()
        for _ in range(steps):
            act, h = step_fn(obs, h)
            obs, _, _, _, info = env.step(act)
            thetas.append(np.rad2deg(obs[2]))
            xs.append(obs[0])
            us.append(info['u'])
            works.append(abs(info['u'] * obs[1]) * dt)
        dur = time.time() - t0
        us_arr = np.array(us)
        sat_steps = int(np.sum(np.abs(us_arr) >= 19.999))
        t_sat = float(sat_steps * dt)
        pct_sat = float(sat_steps / steps * 100.0)

        theta_rad = np.abs(np.deg2rad(thetas))
        within_band = theta_rad <= 0.004  # 2% of 0.20 rad (~0.23 deg)
        settling_time = t[-1]
        for idx in range(len(within_band) - 1, -1, -1):
            if not within_band[idx]:
                settling_time = float(t[idx + 1]) if idx + 1 < len(t) else float(t[-1])
                break
        else:
            settling_time = 0.0

        tilt_metrics[name] = {
            'peak_force_N': float(np.max(np.abs(us_arr))),
            'effort_N2s': float(np.sum(us_arr ** 2) * dt),
            'mechanical_work_J': float(np.sum(works)),
            't_sat_s': t_sat,
            'pct_sat': pct_sat,
            'settling_time_2pct_0.23deg_s': float(settling_time),
            'latency_ms': float((dur / steps) * 1000.0),
        }
        print(f"  {name:24s}: F_max={tilt_metrics[name]['peak_force_N']:6.2f} N | Effort={tilt_metrics[name]['effort_N2s']:6.2f} N^2 s | t_sat={t_sat:.2f}s ({pct_sat:.2f}%) | ts={settling_time:.2f}s")
        axes[0].plot(t, thetas, label=name, color=color, ls=ls, lw=2.0)
        axes[1].plot(t, xs, label=name, color=color, ls=ls, lw=2.0)
        axes[2].plot(t, us, label=name, color=color, ls=ls, lw=1.8, alpha=0.9)

    axes[0].axhline(0, color='black', linestyle='--', alpha=0.4)
    axes[0].set_ylabel('Angle $\\theta$ (deg)', fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right', frameon=True)
    axes[0].set_title('Extreme Initial Tilt Recovery ($x_0 = -0.3$ m, $\\theta_0 = 11.46^\\circ$)', fontsize=12, fontweight='bold')
    axes[1].axhline(0, color='black', linestyle='--', alpha=0.4)
    axes[1].set_ylabel('Position $x$ (m)', fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[2].axhline(0, color='black', linestyle='--', alpha=0.4)
    axes[2].axhline(+20, color='red', linestyle=':', alpha=0.6, label='Saturation ($\\pm 20$ N)')
    axes[2].axhline(-20, color='red', linestyle=':', alpha=0.6)
    axes[2].set_ylabel('Force $u$ (N)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Time (s)', fontsize=11, fontweight='bold')
    axes[2].set_ylim([-23, 23])
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'cart_pendulum_4way_tilt_recovery.png'), dpi=300)
    plt.close()

    # 3. Deterministic Impulse (+5.0 N for 0.1 s at t=2.0s)
    steps_imp = 500
    t_imp = np.arange(steps_imp) * dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    impulse_metrics = {}
    print("\n--- 3. Deterministic Impulse (+5.0 N, 0.1 s at t=2.0s) ---")
    for name, (color, ls, ctrl) in controllers.items():
        step_fn = make_step_fn(name, ctrl)
        env = CartPendulumEnv(dt=dt, max_steps=steps_imp)
        obs = env.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
        h = ctrl.init_hidden(1)
        thetas, us = [], []
        max_dev = 0.0
        for step in range(steps_imp):
            cur_t = step * dt
            act, h = step_fn(obs, h)
            if 2.0 <= cur_t < 2.1:
                act += 5.0
            act = float(np.clip(act, -20.0, 20.0))
            obs, _, _, _, info = env.step(act)
            thetas.append(np.rad2deg(obs[2]))
            us.append(info['u'])
            if cur_t >= 2.0:
                max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
        impulse_metrics[name] = {'max_angle_deg': float(max_dev)}
        print(f"  {name:24s}: max_angle = {max_dev:.2f} deg")
        axes[0].plot(t_imp, thetas, label=name, color=color, ls=ls, lw=2.0)
        axes[1].plot(t_imp, us, label=name, color=color, ls=ls, lw=1.8, alpha=0.9)

    axes[0].axvspan(2.0, 2.1, color='orange', alpha=0.25, label='Disturbance Kick (+5.0 N, 0.1s)')
    axes[0].axhline(0, color='black', linestyle='--', alpha=0.4)
    axes[0].set_ylabel('Angle $\\theta$ (deg)', fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right', frameon=True)
    axes[0].set_title('Impulse Disturbance Response (+5.0 N Kick applied at $t = 2.0$ s)', fontsize=12, fontweight='bold')
    axes[1].axhline(0, color='black', linestyle='--', alpha=0.4)
    axes[1].set_ylabel('Force $u$ (N)', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Time (s)', fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'cart_pendulum_4way_impulse_response.png'), dpi=300)
    plt.close()

    # 4. 50-Trial Monte Carlo with BOTH randomized initial states AND +/-15% bob mass uncertainty
    print("\n--- 4. 50-Trial Monte Carlo (Random x0, theta0, and +/-15% bob mass) ---")
    np.random.seed(999)
    mc_results = {name: [] for name in controllers}
    for _ in range(50):
        x_init = np.random.uniform(-0.4, 0.4)
        th_init = np.random.uniform(-0.25, 0.25)
        m_rand = float(0.5 * np.random.uniform(0.85, 1.15))
        state_rand = np.array([x_init, 0.0, th_init, 0.0], dtype=np.float32)

        for name, (_, _, ctrl) in controllers.items():
            step_fn = make_step_fn(name, ctrl)
            env = CartPendulumEnv(dt=dt, max_steps=steps, m=m_rand)
            obs = env.reset(initial_state=state_rand)
            h = ctrl.init_hidden(1)
            thetas_t, us_t = [], []
            for _ in range(steps):
                act, h = step_fn(obs, h)
                obs, _, _, _, info = env.step(act)
                thetas_t.append(abs(obs[2]))
                us_t.append(info['u'])
            eff = float(np.sum(np.array(us_t) ** 2) * dt)
            peak = float(np.max(np.abs(us_t)))
            w_band = np.array(thetas_t) <= 0.004
            st = float(t[-1])
            for idx in range(len(w_band) - 1, -1, -1):
                if not w_band[idx]:
                    st = float(t[idx + 1]) if idx + 1 < len(t) else float(t[-1])
                    break
            else:
                st = 0.0
            mc_results[name].append({'effort': eff, 'peak_force': peak, 'settling_time': st})

    mc_summary = {}
    plot_order = ['C. elegans Connectome', 'Scale-Matched MLP', 'LQR Controller', 'LSTM Controller (H=64)']
    short_names = ['Connectome', 'MLP', 'LQR', 'LSTM']
    for name in plot_order:
        effs = [r['effort'] for r in mc_results[name]]
        pfs = [r['peak_force'] for r in mc_results[name]]
        sts = [r['settling_time'] for r in mc_results[name]]
        mc_summary[name] = {
            'effort_mean': float(np.mean(effs)),
            'effort_std': float(np.std(effs, ddof=1)),
            'peak_force_mean': float(np.mean(pfs)),
            'peak_force_std': float(np.std(pfs, ddof=1)),
            'settling_mean': float(np.mean(sts)),
            'settling_std': float(np.std(sts, ddof=1)),
        }
        print(f"  {name:24s}: Effort={mc_summary[name]['effort_mean']:.2f}+/-{mc_summary[name]['effort_std']:.2f} N^2s | "
              f"PeakF={mc_summary[name]['peak_force_mean']:.2f}+/-{mc_summary[name]['peak_force_std']:.2f} N | "
              f"Settle={mc_summary[name]['settling_mean']:.2f}+/-{mc_summary[name]['settling_std']:.2f} s")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    bp0 = axes[0].boxplot([[r['effort'] for r in mc_results[n]] for n in plot_order], tick_labels=short_names, patch_artist=True)
    axes[0].set_ylabel('Control Effort ($\\mathrm{N^2 s}$)', fontsize=11, fontweight='bold')
    axes[0].set_title('Control Effort ($\\int u^2 dt$)', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    bp1 = axes[1].boxplot([[r['settling_time'] for r in mc_results[n]] for n in plot_order], tick_labels=short_names, patch_artist=True)
    axes[1].set_ylabel('Settling Time (s)', fontsize=11, fontweight='bold')
    axes[1].set_title('Settling Time (2% criterion)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    bp2 = axes[2].boxplot([[r['peak_force'] for r in mc_results[n]] for n in plot_order], tick_labels=short_names, patch_artist=True)
    axes[2].set_ylabel('Peak Force (N)', fontsize=11, fontweight='bold')
    axes[2].set_title('Peak Actuation Force', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)

    c_list = ['#2ca02c', '#1f77b4', '#d62728', '#9467bd']
    for bp in [bp0, bp1, bp2]:
        for patch, c in zip(bp['boxes'], c_list):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'cart_pendulum_4way_monte_carlo.png'), dpi=300)
    plt.close()

    # 5. 20-Trial Fixed-Checkpoint Perturbation Verification (+/-15% mass, 5.0 +/- 1.0 N kick)
    print("\n--- 5. 20-Trial Fixed-Checkpoint Perturbation (+/-15% mass, 5+/-1 N kick) ---")
    np.random.seed(42)
    masses_20 = 0.5 * np.random.uniform(0.85, 1.15, 20)
    imps_20 = np.random.uniform(4.0, 6.0, 20)
    pert_20 = {name: [] for name in controllers}
    for m_val, imp_val in zip(masses_20, imps_20):
        for name, (_, _, ctrl) in controllers.items():
            step_fn = make_step_fn(name, ctrl)
            env = CartPendulumEnv(dt=dt, max_steps=500, m=float(m_val))
            obs = env.reset(initial_state=[0.0, 0.0, 0.0, 0.0])
            h = ctrl.init_hidden(1)
            max_dev = 0.0
            for step in range(500):
                cur_t = step * dt
                act, h = step_fn(obs, h)
                if 2.0 <= cur_t < 2.1:
                    act += float(imp_val)
                act = float(np.clip(act, -20.0, 20.0))
                obs, _, _, _, _ = env.step(act)
                if cur_t >= 2.0:
                    max_dev = max(max_dev, abs(np.rad2deg(obs[2])))
            pert_20[name].append(max_dev)

    c20 = np.array(pert_20['C. elegans Connectome'])
    m20 = np.array(pert_20['Scale-Matched MLP'])
    t_p, p_p = stats.ttest_rel(c20, m20)
    t_w, p_w = stats.ttest_ind(c20, m20, equal_var=False)
    diff20 = c20 - m20
    ci20 = stats.t.interval(0.95, len(diff20) - 1, loc=diff20.mean(), scale=stats.sem(diff20))
    d20 = (c20.mean() - m20.mean()) / np.sqrt((c20.var(ddof=1) + m20.var(ddof=1)) / 2.0)

    pert_20_summary = {
        name: {'mean_deg': float(np.mean(vals)), 'std_deg': float(np.std(vals, ddof=1))}
        for name, vals in pert_20.items()
    }
    pert_20_stats = {
        'paired_t': float(t_p),
        'paired_p': float(p_p),
        'welch_t': float(t_w),
        'welch_df': float((c20.var(ddof=1)/20 + m20.var(ddof=1)/20)**2 / ((c20.var(ddof=1)/20)**2/19 + (m20.var(ddof=1)/20)**2/19)),
        'welch_p': float(p_w),
        'mean_diff_deg': float(diff20.mean()),
        'ci95_low': float(ci20[0]),
        'ci95_high': float(ci20[1]),
        'cohens_d': float(d20),
    }
    for name, s in pert_20_summary.items():
        print(f"  {name:24s}: {s['mean_deg']:.2f} +/- {s['std_deg']:.2f} deg")
    print(f"  Stats (Conn vs MLP): paired t={t_p:.2f} (p={p_p:.2e}), Welch t={t_w:.2f} (p={p_w:.2e}), d={d20:.2f}")

    # 6. Multi-seed 20-training-run comparison summary
    multi20_summary = {}
    multi20_path = os.path.join(results_dir, 'twenty_trials_comparison.json')
    if os.path.exists(multi20_path):
        with open(multi20_path) as f:
            r20 = json.load(f)
        ci_arr = np.array([r['connectome']['impulse']['max_angle_deg'] for r in r20])
        mi_arr = np.array([r['mlp']['impulse']['max_angle_deg'] for r in r20])
        tp2, pp2 = stats.ttest_rel(ci_arr, mi_arr)
        tw2, pw2 = stats.ttest_ind(ci_arr, mi_arr, equal_var=False)
        d_diff = ci_arr - mi_arr
        ci_int = stats.t.interval(0.95, len(d_diff) - 1, loc=d_diff.mean(), scale=stats.sem(d_diff))
        cohen2 = (ci_arr.mean() - mi_arr.mean()) / np.sqrt((ci_arr.var(ddof=1) + mi_arr.var(ddof=1)) / 2.0)
        multi20_summary = {
            'connectome_impulse_mean_deg': float(ci_arr.mean()),
            'connectome_impulse_std_deg': float(ci_arr.std(ddof=1)),
            'mlp_impulse_mean_deg': float(mi_arr.mean()),
            'mlp_impulse_std_deg': float(mi_arr.std(ddof=1)),
            'paired_t': float(tp2),
            'paired_p': float(pp2),
            'welch_t': float(tw2),
            'welch_p': float(pw2),
            'mean_diff_deg': float(d_diff.mean()),
            'ci95': [float(ci_int[0]), float(ci_int[1])],
            'cohens_d': float(cohen2),
        }

    # 7. Tau distribution
    tau_ms = np.clip(np.abs(fc.tau.detach().numpy()), 0.005, 0.5) * 1000.0
    tau_stats = {
        'min_ms': float(tau_ms.min()),
        'max_ms': float(tau_ms.max()),
        'mean_ms': float(tau_ms.mean()),
        'std_ms': float(tau_ms.std(ddof=0)),
        'median_ms': float(np.median(tau_ms)),
        'iqr_ms': [float(x) for x in np.percentile(tau_ms, [25, 75])],
        'n_below_10ms': int(np.sum(tau_ms < 10.0)),
    }

    output = {
        'nominal_100ep': nominal_metrics,
        'tilt_recovery': tilt_metrics,
        'deterministic_impulse_5N': impulse_metrics,
        'monte_carlo_50trials': mc_summary,
        'perturbation_20trials_fixed_ckpt': {
            'summary': pert_20_summary,
            'stats_connectome_vs_mlp': pert_20_stats,
        },
        'multi_seed_20trials_training': multi20_summary,
        'connectome_tau_stats': tau_stats,
    }

    out_path = os.path.join(results_dir, 'cart_pendulum_results.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved Cart-Pendulum Revision 1 results to {out_path}")


if __name__ == '__main__':
    main()
