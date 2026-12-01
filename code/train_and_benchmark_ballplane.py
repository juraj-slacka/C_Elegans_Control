"""
Revision 1 Training and Complete Benchmarking for Ball-on-a-Plane
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from ballplane_env import BallPlaneEnv, ballplane_step_torch_rk4
from models import (
    BallPlaneConnectomeController,
    BallPlaneMLPController,
    BallPlaneLSTMController,
    BallPlaneLQRController,
)


def _rollout_loss(model, state, x_ref, horizon, dt, theta_max, x_scale, v_scale, w_du, device):
    batch_size = state.shape[0]
    hidden = model.init_hidden(batch_size, device=device)
    total_loss = 0.0
    prev_u = torch.zeros(batch_size, device=device)

    for _ in range(horizon):
        x_curr = state[:, 0:1]
        dx_curr = state[:, 1:2]
        theta_curr = state[:, 2:3]
        e_x = x_curr - x_ref
        obs = torch.cat([e_x / x_scale, dx_curr / v_scale, theta_curr / theta_max, x_ref / x_scale], dim=-1)

        u_cmd, hidden = model.forward_step(obs, hidden)
        if u_cmd.dim() > 1:
            u_cmd = u_cmd.squeeze(-1)

        next_state = ballplane_step_torch_rk4(state, u_cmd, dt=dt)
        x_next, dx_next, theta_next = next_state[:, 0], next_state[:, 1], next_state[:, 2]

        pos_err = (x_next - x_ref.squeeze(-1)) / x_scale
        vel_err = dx_next / v_scale
        th_err = theta_next / theta_max
        u_pen = u_cmd / theta_max
        u_diff = (u_cmd - prev_u) / theta_max
        stopper_penalty = torch.relu(-0.28 - x_next) ** 2 + torch.relu(x_next - 0.28) ** 2

        step_loss = (
            30.0 * (pos_err ** 2) +
            6.0 * (vel_err ** 2) +
            1.5 * (th_err ** 2) +
            0.05 * (u_pen ** 2) +
            w_du * (u_diff ** 2) +
            100.0 * stopper_penalty
        ).mean()

        total_loss = total_loss + step_loss
        prev_u = u_cmd
        state = next_state

    return total_loss / horizon


def train_ballplane_model(
    model,
    num_epochs=300,
    batch_size=32,
    horizon=350,
    dt=0.002,
    lr=0.004,
    w_du=1.0,
    weight_decay=1e-4,
    device='cpu',
    name='Model',
    save_path=None
):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)

    theta_max = 0.34906585
    x_scale = 0.15
    v_scale = 0.50

    # Fixed deterministic validation batch (seed=9999) for unbiased checkpoint selection
    val_gen = torch.Generator(device='cpu').manual_seed(9999)
    val_x = (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.40
    val_dx = (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.20
    val_th = (torch.rand(32, 1, generator=val_gen) - 0.5) * 0.20
    val_state = torch.cat([val_x, val_dx, val_th], dim=-1).to(device)
    val_xref = ((torch.rand(32, 1, generator=val_gen) - 0.5) * 0.40).to(device)

    best_val_loss = float('inf')
    start_time = time.time()
    print(f"\n[{name}] Training {num_epochs} epochs (horizon={horizon} [{horizon*dt:.2f}s], dt={dt*1000:.1f}ms, lr={lr}, w_du={w_du})")

    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        x_init = (torch.rand(batch_size, 1, device=device) - 0.5) * 0.40
        dx_init = (torch.rand(batch_size, 1, device=device) - 0.5) * 0.20
        theta_init = (torch.rand(batch_size, 1, device=device) - 0.5) * 0.20
        state = torch.cat([x_init, dx_init, theta_init], dim=-1)
        x_ref = (torch.rand(batch_size, 1, device=device) - 0.5) * 0.40

        avg_loss = _rollout_loss(model, state, x_ref, horizon, dt, theta_max, x_scale, v_scale, w_du, device)
        avg_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == num_epochs:
            model.eval()
            with torch.no_grad():
                val_loss = _rollout_loss(model, val_state, val_xref, horizon, dt, theta_max, x_scale, v_scale, w_du, device).item()
            if val_loss < best_val_loss and save_path is not None:
                best_val_loss = val_loss
                torch.save(model.state_dict(), save_path)
            if epoch % 50 == 0 or epoch == num_epochs:
                print(f"[{name}] Epoch {epoch:3d}/{num_epochs} | Train: {avg_loss.item():.4f} | Val: {val_loss:.4f} (BestVal: {best_val_loss:.4f}) | {time.time() - start_time:.1f}s")
        elif epoch == 1:
            print(f"[{name}] Epoch   1/{num_epochs} | Train: {avg_loss.item():.4f} | {time.time() - start_time:.1f}s")

    if save_path is not None:
        model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    return best_val_loss


def simulate_ballplane(controller_name, controller, env, duration=6.0, target_func=None, dist_func=None, device='cpu'):
    dt = env.dt
    steps = int(duration / dt)
    time_arr = np.linspace(0.0, duration, steps)

    x_hist = np.zeros(steps)
    dx_hist = np.zeros(steps)
    theta_hist = np.zeros(steps)
    u_hist = np.zeros(steps)
    ref_hist = np.zeros(steps)

    if hasattr(controller, 'reset'):
        controller.reset()
    hidden = controller.init_hidden(1, device=device) if hasattr(controller, 'init_hidden') else None

    theta_max = env.theta_max
    x_scale = 0.15
    v_scale = 0.50

    for k in range(steps):
        t = time_arr[k]
        x_ref = target_func(t) if target_func is not None else 0.15
        f_dist = dist_func(t) if dist_func is not None else 0.0
        x, dx, theta = env.state

        x_hist[k] = x
        dx_hist[k] = dx
        theta_hist[k] = theta
        ref_hist[k] = x_ref

        if controller_name == 'LQR':
            u_cmd = controller.compute_action(x, dx, theta, x_ref)
        else:
            e_x = x - x_ref
            obs = torch.tensor([[e_x / x_scale, dx / v_scale, theta / theta_max, x_ref / x_scale]], dtype=torch.float32, device=device)
            with torch.no_grad():
                u_cmd_t, hidden = controller.forward_step(obs, hidden)
                u_cmd = float(u_cmd_t.cpu().item())

        u_hist[k] = u_cmd
        env.step_rk4(u_cmd, dist_force=f_dist)

    return {'time': time_arr, 'x': x_hist, 'dx': dx_hist, 'theta': theta_hist, 'u': u_hist, 'ref': ref_hist}


def compute_metrics(res, step_time=1.0, step_val=0.15):
    t = res['time']
    x = res['x']
    u = res['u']
    dt = t[1] - t[0]

    post_mask = t >= step_time
    t_post = t[post_mask] - step_time
    x_post = x[post_mask]
    u_post = u[post_mask]
    error = np.abs(x_post - step_val)

    last_1s = t_post >= (t_post[-1] - 1.0)
    ess = float(np.mean(np.abs(x_post[last_1s] - step_val)))

    # Handle positive or signed step relative to x=0
    val_10 = 0.10 * step_val
    val_90 = 0.90 * step_val
    t_10, t_90 = None, None
    for ti, xi in zip(t_post, x_post):
        if t_10 is None and xi >= val_10:
            t_10 = ti
        if t_90 is None and xi >= val_90:
            t_90 = ti
            break
    rise_time = float(t_90 - t_10) if (t_10 is not None and t_90 is not None) else float('nan')

    max_x = float(np.max(x_post))
    overshoot = max(0.0, (max_x - step_val) / step_val * 100.0)

    # Consistent 5% settling band: |e_x| <= 0.05 * step_val
    band_5 = 0.05 * abs(step_val)
    out_5 = np.where(np.abs(x_post - step_val) > band_5)[0]
    if len(out_5) == 0:
        settling_5 = 0.0
    elif out_5[-1] + 1 < len(t_post):
        settling_5 = float(t_post[out_5[-1] + 1])
    else:
        settling_5 = float(t_post[-1])

    iae = float(np.sum(error) * dt)
    itae = float(np.sum(t_post * error) * dt)
    ise = float(np.sum(error ** 2) * dt)
    energy = float(np.sum(u_post ** 2) * dt)

    return {
        'rise_time': rise_time,
        'settling_time': settling_5,
        'overshoot_pct': overshoot,
        'max_x_m': max_x,
        'steady_state_error_mm': ess * 1000.0,
        'IAE': iae,
        'ITAE': itae,
        'ISE': ise,
        'control_effort_rad2s': energy,
    }


def train_suite(data_dir, models_dir, w_du=1.0, epochs=300, horizon=350):
    torch.manual_seed(42)
    np.random.seed(42)
    conn = BallPlaneConnectomeController(data_dir=data_dir)
    train_ballplane_model(conn, num_epochs=epochs, horizon=horizon, lr=0.004, w_du=w_du, name='Connectome',
                          save_path=os.path.join(models_dir, 'connectome_ballplane.pt'))

    torch.manual_seed(42)
    np.random.seed(42)
    mlp = BallPlaneMLPController()
    train_ballplane_model(mlp, num_epochs=epochs, horizon=horizon, lr=0.004, w_du=w_du, name='MLP',
                          save_path=os.path.join(models_dir, 'mlp_ballplane.pt'))

    torch.manual_seed(42)
    np.random.seed(42)
    lstm = BallPlaneLSTMController()
    train_ballplane_model(lstm, num_epochs=epochs, horizon=horizon, lr=0.004, w_du=w_du, name='LSTM',
                          save_path=os.path.join(models_dir, 'lstm_ballplane.pt'))

    lqr = BallPlaneLQRController()
    return {'Connectome': conn, 'MLP': mlp, 'LSTM': lstm, 'LQR': lqr}


def main():
    data_dir = os.path.join(BASE_DIR, 'data', 'connectome')
    models_dir = os.path.join(BASE_DIR, 'models')
    results_dir = os.path.join(BASE_DIR, 'results')
    fig_dir = os.path.join(BASE_DIR, 'outputs', 'figures')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    used_w_du = 1.0
    controllers = train_suite(data_dir, models_dir, w_du=used_w_du, epochs=300, horizon=350)

    def step_target(t):
        return 0.15 if t >= 1.0 else 0.0

    # Check stability / no stopper collision on nominal 15 cm step
    need_retry = False
    for name in ['Connectome', 'MLP', 'LSTM']:
        env = BallPlaneEnv()
        env.reset(0.0, 0.0, 0.0)
        r = simulate_ballplane(name, controllers[name], env, duration=6.0, target_func=step_target)
        m = compute_metrics(r, 1.0, 0.15)
        print(f"[Check w_du={used_w_du}] {name:10s}: max_x={m['max_x_m']:.4f} m, Mp={m['overshoot_pct']:.2f}%, IAE={m['IAE']:.4f}, ess={m['steady_state_error_mm']:.2f} mm")
        if m['max_x_m'] >= 0.25 or m['overshoot_pct'] >= 30.0:
            need_retry = True

    if need_retry:
        print("\n[Retry Triggered] Raising w_du symmetrically to 2.5 to suppress centrifugal fling-out...")
        used_w_du = 2.5
        controllers = train_suite(data_dir, models_dir, w_du=used_w_du, epochs=300, horizon=350)

    colors = {'Connectome': '#1f77b4', 'MLP': '#ff7f0e', 'LSTM': '#9467bd', 'LQR': '#2ca02c'}
    linestyles = {'Connectome': '-', 'MLP': '--', 'LSTM': '-.', 'LQR': ':'}

    # Scenario 1: Nominal 15 cm Step
    print("\n--- Scenario 1: Nominal 15 cm Step Tracking ---")
    step_res, step_metrics = {}, {}
    for name, ctrl in controllers.items():
        env = BallPlaneEnv(); env.reset(0.0, 0.0, 0.0)
        res = simulate_ballplane(name, ctrl, env, duration=6.0, target_func=step_target)
        step_res[name] = res
        step_metrics[name] = compute_metrics(res, 1.0, 0.15)
        m = step_metrics[name]
        print(f"  [{name:10s}] tr={m['rise_time']:.2f}s | Mp={m['overshoot_pct']:.2f}% | ess={m['steady_state_error_mm']:.2f}mm | ts5={m['settling_time']:.2f}s | IAE={m['IAE']:.4f} | ITAE={m['ITAE']:.4f} | eff={m['control_effort_rad2s']:.4f}")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    time_arr = step_res['LQR']['time']
    axes[0].plot(time_arr, step_res['LQR']['ref'] * 100, 'k--', label='Setpoint (15 cm)', linewidth=1.8, alpha=0.8)
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[0].plot(time_arr, step_res[name]['x'] * 100, label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
    axes[0].set_ylabel('Ball Position [cm]', fontsize=11, fontweight='bold')
    axes[0].set_title('Ball-on-Plane: Nominal 15 cm Step Response Tracking', fontsize=13, fontweight='bold')
    axes[0].grid(True, linestyle=':', alpha=0.6); axes[0].legend(loc='lower right', framealpha=0.9)

    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[1].plot(time_arr, np.degrees(step_res[name]['theta']), label=name, color=colors[name], linestyle=linestyles[name], linewidth=1.8)
    axes[1].axhline(20.0, color='red', linestyle=':', label='Limit (+/-20 deg)')
    axes[1].axhline(-20.0, color='red', linestyle=':')
    axes[1].set_ylabel('Plane Tilt θ [deg]', fontsize=11, fontweight='bold')
    axes[1].grid(True, linestyle=':', alpha=0.6); axes[1].legend(loc='upper right', framealpha=0.9)

    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[2].plot(time_arr, np.degrees(step_res[name]['u']), label=name, color=colors[name], linestyle=linestyles[name], linewidth=1.8)
    axes[2].set_ylabel('Command u [deg]', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Time [s]', fontsize=11, fontweight='bold')
    axes[2].grid(True, linestyle=':', alpha=0.6); axes[2].legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'ballplane_nominal_step_comparison.png'), dpi=300)
    plt.close()

    # Scenario 2: Multi-Step Tracking
    print("\n--- Scenario 2: Multi-Step Dynamic Tracking ---")
    def multi_target(t):
        if t < 2.0: return 0.0
        elif t < 5.0: return 0.15
        elif t < 8.5: return -0.15
        return 0.0

    multi_res = {}
    for name, ctrl in controllers.items():
        env = BallPlaneEnv(); env.reset(0.0, 0.0, 0.0)
        multi_res[name] = simulate_ballplane(name, ctrl, env, duration=12.0, target_func=multi_target)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    t_m = multi_res['LQR']['time']
    axes[0].plot(t_m, multi_res['LQR']['ref'] * 100, 'k--', label='Multi-Step Ref', linewidth=1.8, alpha=0.8)
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[0].plot(t_m, multi_res[name]['x'] * 100, label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
    axes[0].set_ylabel('Ball Position [cm]', fontsize=11, fontweight='bold')
    axes[0].set_title('Ball-on-Plane: Multi-Step Dynamic Tracking (+/-15 cm Reversals)', fontsize=13, fontweight='bold')
    axes[0].grid(True, linestyle=':', alpha=0.6); axes[0].legend(loc='upper right', framealpha=0.9)
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[1].plot(t_m, np.degrees(multi_res[name]['u']), label=name, color=colors[name], linestyle=linestyles[name], linewidth=1.8)
    axes[1].set_ylabel('Command u [deg]', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Time [s]', fontsize=11, fontweight='bold')
    axes[1].grid(True, linestyle=':', alpha=0.6); axes[1].legend(loc='lower right', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'ballplane_multistep_tracking.png'), dpi=300)
    plt.close()

    # Scenario 3: Impulse Disturbance Rejection
    print("\n--- Scenario 3: Impulse Disturbance Rejection (0.15 N, 50 ms at t=3.0 s) ---")
    def dist_func(t):
        return 0.15 if (3.0 <= t < 3.05) else 0.0

    dist_res, dist_metrics = {}, {}
    for name, ctrl in controllers.items():
        env = BallPlaneEnv(); env.reset(x=0.15, dx=0.0, theta=0.0)
        res = simulate_ballplane(name, ctrl, env, duration=6.0, target_func=lambda t: 0.15, dist_func=dist_func)
        dist_res[name] = res
        post_kick = res['time'] >= 3.0
        max_dev = float(np.max(np.abs(res['x'][post_kick] - 0.15))) * 1000.0
        rec_idx = np.where(post_kick & (np.abs(res['x'] - 0.15) > 0.002))[0]
        rec_time = 0.0 if len(rec_idx) == 0 else float(res['time'][rec_idx[-1]] - 3.0)
        dist_metrics[name] = {'max_deflection_mm': max_dev, 'recovery_time_s': rec_time}
        print(f"  [{name:10s}] max_deflection={max_dev:.2f} mm | recovery_time={rec_time:.2f} s")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    t_d = dist_res['LQR']['time']
    axes[0].axhline(15.0, color='k', linestyle='--', label='Setpoint (15 cm)', linewidth=1.5, alpha=0.7)
    axes[0].axvspan(3.0, 3.05, color='gray', alpha=0.3, label='Impulse Force (0.15 N, 50ms)')
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[0].plot(t_d, dist_res[name]['x'] * 100, label=name, color=colors[name], linestyle=linestyles[name], linewidth=2.0)
    axes[0].set_ylabel('Ball Position [cm]', fontsize=11, fontweight='bold')
    axes[0].set_title('Ball-on-Plane: Lateral Impulse Disturbance Rejection at t=3.0 s', fontsize=13, fontweight='bold')
    axes[0].set_xlim(2.5, 6.0); axes[0].grid(True, linestyle=':', alpha=0.6); axes[0].legend(loc='lower right', framealpha=0.9)
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        axes[1].plot(t_d, np.degrees(dist_res[name]['u']), label=name, color=colors[name], linestyle=linestyles[name], linewidth=1.8)
    axes[1].set_ylabel('Command u [deg]', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Time [s]', fontsize=11, fontweight='bold')
    axes[1].set_xlim(2.5, 6.0); axes[1].grid(True, linestyle=':', alpha=0.6); axes[1].legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'ballplane_disturbance_rejection.png'), dpi=300)
    plt.close()

    # Scenario 4: Parameter Variations Robustness
    print("\n--- Scenario 4: Parameter Variations Robustness ---")
    param_variations = [
        {'label': 'Heavy Ball (+25% m, +50% b)', 'm': 0.05 * 1.25, 'b': 0.005 * 1.50, 'tau_m': 0.05},
        {'label': 'Light Ball (-25% m, -50% b)', 'm': 0.05 * 0.75, 'b': 0.005 * 0.50, 'tau_m': 0.05},
        {'label': 'Actuator Delay (+60% tau_m)', 'm': 0.05, 'b': 0.005, 'tau_m': 0.08},
    ]
    robustness_results = {}
    for var in param_variations:
        lbl = var['label']
        robustness_results[lbl] = {}
        for name, ctrl in controllers.items():
            env = BallPlaneEnv(m=var['m'], b=var['b'], tau_m=var['tau_m'])
            env.reset(0.0, 0.0, 0.0)
            res = simulate_ballplane(name, ctrl, env, duration=6.0, target_func=step_target)
            m = compute_metrics(res, 1.0, 0.15)
            robustness_results[lbl][name] = m
            print(f"  [{lbl}] {name:10s} -> Mp={m['overshoot_pct']:.2f}% | ess={m['steady_state_error_mm']:.2f}mm | IAE={m['IAE']:.4f} | ts5={m['settling_time']:.2f}s")

    # Scenario 5: 50 Monte Carlo Randomized Trials (consistent 5% band)
    print("\n--- Scenario 5: 50 Monte Carlo Randomized Trials (5% settling band) ---")
    np.random.seed(123)
    mc_results = {name: {'IAE': [], 'ITAE': [], 'effort': [], 'settling': [], 'ess': []} for name in controllers}
    for _ in range(50):
        x0 = float(np.random.uniform(-0.08, 0.08))
        dx0 = float(np.random.uniform(-0.04, 0.04))
        th0 = float(np.random.uniform(-0.04, 0.04))
        x_target = float(np.random.uniform(0.10, 0.20))
        m_rand = float(0.05 * np.random.uniform(0.85, 1.15))
        b_rand = float(0.005 * np.random.uniform(0.70, 1.30))
        mc_t = lambda t, xt=x_target, xi=x0: xt if t >= 1.0 else xi
        for name, ctrl in controllers.items():
            env = BallPlaneEnv(m=m_rand, b=b_rand); env.reset(x=x0, dx=dx0, theta=th0)
            res = simulate_ballplane(name, ctrl, env, duration=6.0, target_func=mc_t)
            m = compute_metrics(res, 1.0, x_target)
            mc_results[name]['IAE'].append(m['IAE'])
            mc_results[name]['ITAE'].append(m['ITAE'])
            mc_results[name]['effort'].append(m['control_effort_rad2s'])
            mc_results[name]['settling'].append(m['settling_time'])
            mc_results[name]['ess'].append(m['steady_state_error_mm'])

    mc_summary = {}
    for name in ['Connectome', 'MLP', 'LSTM', 'LQR']:
        mc_summary[name] = {
            'IAE_mean': float(np.mean(mc_results[name]['IAE'])),
            'IAE_std': float(np.std(mc_results[name]['IAE'], ddof=1)),
            'ITAE_mean': float(np.mean(mc_results[name]['ITAE'])),
            'ITAE_std': float(np.std(mc_results[name]['ITAE'], ddof=1)),
            'effort_mean': float(np.mean(mc_results[name]['effort'])),
            'effort_std': float(np.std(mc_results[name]['effort'], ddof=1)),
            'settling_mean': float(np.mean(mc_results[name]['settling'])),
            'settling_std': float(np.std(mc_results[name]['settling'], ddof=1)),
            'ess_mean_mm': float(np.mean(mc_results[name]['ess'])),
            'ess_std_mm': float(np.std(mc_results[name]['ess'], ddof=1)),
        }
        s = mc_summary[name]
        print(f"  [{name:10s}] IAE={s['IAE_mean']:.4f}+/-{s['IAE_std']:.4f} | ITAE={s['ITAE_mean']:.4f}+/-{s['ITAE_std']:.4f} | ts5={s['settling_mean']:.2f}+/-{s['settling_std']:.2f}s")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    metrics_to_plot = [
        ('IAE', 'Integrated Absolute Error [m*s]', 'IAE Distribution'),
        ('ITAE', 'ITAE [m*s^2]', 'ITAE Distribution'),
        ('effort', 'Control Effort [rad^2*s]', 'Control Effort (u^2 dt)'),
        ('settling', 'Settling Time [s]', 'Settling Time (5% Band)'),
    ]
    ctrl_names = ['Connectome', 'MLP', 'LSTM', 'LQR']
    box_colors = [colors[c] for c in ctrl_names]
    for ax, (mkey, ylab, title) in zip(axes, metrics_to_plot):
        bplot = ax.boxplot([mc_results[c][mkey] for c in ctrl_names], tick_labels=ctrl_names, patch_artist=True, medianprops=dict(color='black', linewidth=1.5))
        for patch, col in zip(bplot['boxes'], box_colors):
            patch.set_facecolor(col); patch.set_alpha(0.7)
        ax.set_ylabel(ylab, fontsize=10, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'ballplane_monte_carlo_boxplots.png'), dpi=300)
    plt.close()

    # Learned tau stats for Connectome
    tau_ms = np.clip(np.abs(controllers['Connectome'].tau.detach().numpy()), 0.005, 0.5) * 1000.0
    tau_stats = {
        'min_ms': float(tau_ms.min()),
        'max_ms': float(tau_ms.max()),
        'mean_ms': float(tau_ms.mean()),
        'std_ms': float(tau_ms.std(ddof=0)),
        'median_ms': float(np.median(tau_ms)),
        'iqr_ms': [float(x) for x in np.percentile(tau_ms, [25, 75])],
    }

    out_path = os.path.join(results_dir, 'ballplane_results.json')
    with open(out_path, 'w') as f:
        json.dump({
            'training_config': {'w_du': used_w_du, 'epochs': 300, 'horizon': 350, 'dt': 0.002, 'lr': 0.004, 'tau_clamp_ms': [5.0, 500.0]},
            'connectome_tau_stats': tau_stats,
            'step_metrics': step_metrics,
            'disturbance_metrics': dist_metrics,
            'robustness_metrics': robustness_results,
            'monte_carlo_summary': mc_summary,
        }, f, indent=2)
    print(f"\nSaved Ball-on-a-Plane Revision 1 results to {out_path}")


if __name__ == '__main__':
    main()
