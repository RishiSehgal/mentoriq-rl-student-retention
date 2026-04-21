"""
Generate all figures used in the MentorIQ technical report.
Saves PNGs to data/figures/.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))

FIGDIR = os.path.join(os.path.dirname(__file__), "data", "figures")
os.makedirs(FIGDIR, exist_ok=True)

BLUE   = '#1e4fbd'
RED    = '#e05252'
GREEN  = '#1a7a4a'
AMBER  = '#d97706'
GRAY   = '#888888'
LIGHT  = '#f7f6f3'

def save(name):
    plt.savefig(f"{FIGDIR}/{name}.png", dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved {name}.png")


def load_metrics():
    with open(os.path.join(os.path.dirname(__file__), "data", "metrics.json")) as f:
        return json.load(f)


def smooth(vals, w=20):
    return [float(np.mean(vals[max(0,i-w):i+1])) for i in range(len(vals))]


def fig_architecture():
    """System architecture diagram."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
    fig.patch.set_facecolor('white')

    def box(x, y, w, h, label, sublabel='', color=BLUE, fontsize=10):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                               facecolor=color, alpha=0.1, edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2 + (0.12 if sublabel else 0), label,
                ha='center', va='center', fontsize=fontsize, fontweight='bold', color=color)
        if sublabel:
            ax.text(x+w/2, y+h/2 - 0.18, sublabel, ha='center', va='center',
                    fontsize=7.5, color=GRAY)

    def arrow(x1, y1, x2, y2, label=''):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=GRAY, lw=1.5))
        if label:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx+0.05, my+0.1, label, fontsize=7.5, color=GRAY)

    # Environment
    box(0.3, 0.4, 2.2, 1.0, 'Student Environment', '16-week semester simulation', '#555', 9)

    # Orchestrator
    box(3.9, 2.4, 2.2, 1.0, 'Orchestrator', 'PPO Policy Network', BLUE)

    # Sub-agents
    box(0.5, 4.2, 2.0, 0.9, 'Risk Agent', 'RiskScoringTool', GREEN)
    box(3.9, 4.2, 2.0, 0.9, 'Intervention Agent', 'LinUCB Bandit', BLUE)
    box(7.2, 4.2, 2.0, 0.9, 'Financial Agent', 'EligibilityTool', AMBER)

    # Tools row
    box(0.5, 0.4, 1.5, 0.7, 'RiskScoring', 'Tool', GREEN, 8)
    box(2.2, 0.4, 1.5, 0.7, 'InterventionMatch', 'Tool', BLUE, 8)
    box(3.9, 0.4, 1.5, 0.7, 'FinancialEligibility', 'Tool', AMBER, 8)
    box(5.6, 0.4, 1.5, 0.7, 'Escalation', 'Tool', RED, 8)
    box(7.3, 0.4, 1.5, 0.7, 'Memory', 'Tool', GRAY, 8)

    # Arrows: env -> orchestrator
    arrow(1.4, 1.4, 5.0, 2.4, 'state s_t')
    arrow(5.0, 2.4, 1.4, 1.4, 'action a_t')

    # Orchestrator -> agents
    arrow(4.5, 3.4, 1.5, 5.1, 'weekly')
    arrow(5.0, 3.4, 4.9, 4.2, 'select')
    arrow(5.5, 3.4, 8.2, 4.2, 'if fin_stress>0.6')

    # Agents -> tools
    arrow(1.5, 4.2, 1.2, 1.1)
    arrow(4.9, 4.2, 4.6, 1.1)
    arrow(8.2, 4.2, 8.0, 1.1)

    # Labels
    ax.text(5.0, 5.6, 'MentorIQ Multi-Agent Architecture', ha='center', fontsize=13,
            fontweight='bold', color='#1a1a1a')
    ax.text(5.0, 5.2, 'OrchestratorAgent (PPO) coordinates three specialized agents each week',
            ha='center', fontsize=9, color=GRAY)

    # Legend
    for label, color, x in [('PPO (RL Method 2)', BLUE, 0.5),
                              ('LinUCB (RL Method 1)', '#7c3aed', 2.8),
                              ('Custom Tools', AMBER, 5.1)]:
        ax.add_patch(plt.Rectangle((x, 0.05), 0.25, 0.18, facecolor=color, alpha=0.8))
        ax.text(x+0.32, 0.14, label, fontsize=8, va='center', color='#333')

    save('fig1_architecture')


def fig_learning_curves(metrics):
    """Retention learning curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('white')

    # Retention curve
    ax = axes[0]
    ret = metrics['smoothed_retention']
    x = list(range(len(ret)))
    ax.plot(x, ret, color=BLUE, linewidth=2, label='MentorIQ (PPO+LinUCB)')
    ax.fill_between(x, ret, alpha=0.08, color=BLUE)
    rb = metrics['baselines']['rule_based']['retention_rate']
    ae = metrics['baselines']['always_email']['retention_rate']
    rr = metrics['baselines']['random']['retention_rate']
    ax.axhline(rb, color=AMBER, linestyle='--', linewidth=1.5, label=f'Rule-Based ({rb:.1%})')
    ax.axhline(ae, color=GRAY, linestyle=':', linewidth=1.2, label=f'Always Email ({ae:.1%})')
    ax.axhline(rr, color=RED, linestyle=':', linewidth=1.0, label=f'Random ({rr:.1%})', alpha=0.6)
    ax.set_ylim(0.75, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_xlabel('Training Episode', fontsize=11)
    ax.set_ylabel('Retention Rate (smoothed, w=30)', fontsize=11)
    ax.set_title('Learning Curve: Retention Rate', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(alpha=0.25)
    ax.set_facecolor(LIGHT)

    # Eval checkpoints
    ax2 = axes[1]
    checkpoints = metrics['eval_checkpoints']
    eps = [c['episode'] for c in checkpoints]
    rets = [c['retention'] for c in checkpoints]
    rews = [c['avg_reward'] for c in checkpoints]
    ax2.plot(eps, rets, 'o-', color=BLUE, linewidth=2, markersize=6, label='Eval Retention')
    ax2b = ax2.twinx()
    ax2b.plot(eps, rews, 's--', color=GREEN, linewidth=1.5, markersize=5, label='Avg Reward')
    ax2b.set_ylabel('Average Episode Reward', fontsize=10, color=GREEN)
    ax2b.tick_params(axis='y', labelcolor=GREEN)
    ax2.axhline(rb, color=AMBER, linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax2.set_xlabel('Training Episode', fontsize=11)
    ax2.set_ylabel('Retention Rate', fontsize=11)
    ax2.set_title('Evaluation Checkpoints', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.25)
    ax2.set_facecolor(LIGHT)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    plt.tight_layout()
    save('fig2_learning_curves')


def fig_ppo_losses(metrics):
    """PPO training losses."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    fig.patch.set_facecolor('white')

    data = [
        (metrics.get('ppo_policy_losses', []), 'Policy Loss', '#7c3aed'),
        (metrics.get('ppo_value_losses', []), 'Value Loss (MSE)', '#0891b2'),
        (metrics.get('ppo_entropies', []), 'Policy Entropy', AMBER),
    ]

    for ax, (vals, title, color) in zip(axes, data):
        if vals:
            ax.plot(vals, color=color, linewidth=1.5, alpha=0.8)
            sm = smooth(vals, 5)
            ax.plot(sm, color=color, linewidth=2.5, label='Smoothed')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('PPO Update Step', fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_facecolor(LIGHT)

    axes[0].set_ylabel('Loss', fontsize=10)
    axes[2].set_ylabel('Entropy (nats)', fontsize=10)
    plt.suptitle('PPO Training Diagnostics', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save('fig3_ppo_losses')


def fig_bandit_arms(metrics):
    """LinUCB arm statistics."""
    from environment.student_env import INTERVENTION_LABELS
    arm_stats = metrics['bandit_arm_stats']
    labels = [INTERVENTION_LABELS[int(k)] for k in arm_stats]
    pulls  = [v['pulls'] for v in arm_stats.values()]
    avg_r  = [v['avg_reward'] for v in arm_stats.values()]

    # Sort by avg reward
    order = np.argsort(avg_r)[::-1]
    labels = [labels[i] for i in order]
    pulls  = [pulls[i] for i in order]
    avg_r  = [avg_r[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('white')

    colors = [BLUE if r > 0 else RED for r in avg_r]

    axes[0].barh(labels, avg_r, color=colors, edgecolor='white', height=0.6)
    axes[0].axvline(0, color='#333', linewidth=0.8)
    axes[0].set_xlabel('Average Reward per Pull', fontsize=11)
    axes[0].set_title('LinUCB: Learned Arm Values', fontsize=12, fontweight='bold')
    axes[0].grid(axis='x', alpha=0.25)
    axes[0].set_facecolor(LIGHT)
    for i, (r, p) in enumerate(zip(avg_r, pulls)):
        axes[0].text(r + 0.02, i, f'{r:.3f}', va='center', fontsize=9)

    axes[1].barh(labels, pulls, color=[BLUE]*len(pulls), edgecolor='white', height=0.6, alpha=0.7)
    axes[1].set_xlabel('Total Times Selected (exploration)', fontsize=11)
    axes[1].set_title('LinUCB: Arm Pull Counts', fontsize=12, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.25)
    axes[1].set_facecolor(LIGHT)

    plt.tight_layout()
    save('fig4_bandit_arms')


def fig_baseline_comparison(metrics):
    """Baseline comparison bar chart."""
    methods = ['MentorIQ\n(PPO+LinUCB)', 'Rule-Based', 'Always Email', 'Random']
    retentions = [
        metrics['final_stats']['retention_rate'],
        metrics['baselines']['rule_based']['retention_rate'],
        metrics['baselines']['always_email']['retention_rate'],
        metrics['baselines']['random']['retention_rate'],
    ]
    rewards = [
        metrics['final_stats']['avg_reward'],
        metrics['baselines']['rule_based']['avg_reward'],
        metrics['baselines']['always_email']['avg_reward'],
        metrics['baselines']['random']['avg_reward'],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor('white')

    colors_bar = [BLUE, AMBER, GRAY, RED]

    bars = axes[0].bar(methods, retentions, color=colors_bar, edgecolor='white',
                        width=0.55, zorder=3)
    axes[0].set_ylim(0.80, 1.02)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    axes[0].set_ylabel('Retention Rate', fontsize=11)
    axes[0].set_title('Retention Rate by Policy', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3, zorder=0)
    axes[0].set_facecolor(LIGHT)
    for bar, val in zip(bars, retentions):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                     f'{val:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    # Improvement annotation
    diff = retentions[0] - retentions[1]
    axes[0].annotate(f'+{diff:.1%}\nimprovement',
                     xy=(0, retentions[0]), xytext=(1, retentions[0] + 0.01),
                     arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.5),
                     fontsize=9, color=GREEN, fontweight='bold')

    bars2 = axes[1].bar(methods, rewards, color=colors_bar, edgecolor='white',
                         width=0.55, zorder=3)
    axes[1].set_ylabel('Average Episode Reward', fontsize=11)
    axes[1].set_title('Average Reward by Policy', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3, zorder=0)
    axes[1].set_facecolor(LIGHT)
    for bar, val in zip(bars2, rewards):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    save('fig5_baseline_comparison')


def fig_weekly_dynamics(metrics):
    """Average weekly risk and engagement trajectories."""
    weekly_risk = {int(k): v for k, v in metrics['weekly_avg_risk'].items()}
    weekly_eng  = {int(k): v for k, v in metrics['weekly_avg_engagement'].items()}
    weeks = sorted(weekly_risk.keys())
    risks = [weekly_risk[w] for w in weeks]
    engs  = [weekly_eng[w] for w in weeks]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('white')

    ax.plot(weeks, risks, 'o-', color=RED, linewidth=2.5, markersize=5, label='Avg Dropout Risk')
    ax.plot(weeks, engs, 's-', color=GREEN, linewidth=2.5, markersize=5, label='Avg Engagement')
    ax.axvspan(6, 8, alpha=0.12, color=AMBER, label='Midterm period')
    ax.set_xlabel('Semester Week', fontsize=11)
    ax.set_ylabel('Score (0–1)', fontsize=11)
    ax.set_title('Average Student Trajectory Across Semester (n=500)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)
    ax.set_facecolor(LIGHT)
    ax.set_xlim(1, 16)

    # Annotate midterm spike
    ax.annotate('Midterm stress\nspike', xy=(7, max(risks[5:8])+0.01), xytext=(9, max(risks)+0.04),
                arrowprops=dict(arrowstyle='->', color=AMBER, lw=1.2),
                fontsize=9, color=AMBER, fontweight='bold')

    plt.tight_layout()
    save('fig6_weekly_dynamics')


def fig_action_distribution(metrics):
    """Pie chart of action distribution."""
    action_dist = metrics['action_distribution']
    labels = list(action_dist.keys())
    vals   = list(action_dist.values())

    colors = [BLUE, '#60a5fa', GREEN, '#34d399', RED, AMBER, '#a78bfa', '#f472b6']
    explode = [0.04] * len(labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('white')
    wedges, texts, autotexts = ax.pie(
        vals, labels=labels, autopct='%1.1f%%', colors=colors[:len(labels)],
        explode=explode, startangle=140,
        textprops={'fontsize': 9}, pctdistance=0.82,
        wedgeprops={'linewidth': 1.5, 'edgecolor': 'white'}
    )
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_fontweight('bold')
    ax.set_title('Intervention Distribution Across 500 Students (8000 decisions)',
                 fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    save('fig7_action_distribution')


def fig_reward_function():
    """Reward function visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor('white')

    # Risk reduction reward component
    risk_reductions = np.linspace(-0.05, 0.15, 100)
    reward_component = 3.0 * risk_reductions
    axes[0].plot(risk_reductions, reward_component, color=BLUE, linewidth=2.5)
    axes[0].axhline(0, color='#333', linewidth=0.8)
    axes[0].axvline(0, color='#333', linewidth=0.8)
    axes[0].fill_between(risk_reductions, reward_component,
                          where=(risk_reductions > 0), alpha=0.15, color=GREEN)
    axes[0].fill_between(risk_reductions, reward_component,
                          where=(risk_reductions < 0), alpha=0.15, color=RED)
    axes[0].set_xlabel('Risk Reduction (prev_risk - new_risk)', fontsize=10)
    axes[0].set_ylabel('Reward Component', fontsize=10)
    axes[0].set_title('Risk Reduction Reward (weight=3.0)', fontsize=11, fontweight='bold')
    axes[0].grid(alpha=0.25); axes[0].set_facecolor(LIGHT)
    axes[0].text(0.08, 0.3, '✓ Rewarded', color=GREEN, fontsize=9)
    axes[0].text(-0.04, -0.3, '✗ Penalized', color=RED, fontsize=9)

    # Cost penalties per action
    from environment.student_env import INTERVENTION_LABELS, REWARD_WEIGHTS
    actions = list(range(8))
    costs = [REWARD_WEIGHTS['cost_penalty'][a] for a in actions]
    colors_c = [RED if c < -0.5 else AMBER if c < -0.2 else BLUE for c in costs]
    bars = axes[1].bar([INTERVENTION_LABELS[a] for a in actions], costs,
                        color=colors_c, edgecolor='white', width=0.6)
    axes[1].set_ylabel('Cost Penalty', fontsize=10)
    axes[1].set_title('Action Cost Penalties', fontsize=11, fontweight='bold')
    axes[1].tick_params(axis='x', labelrotation=35, labelsize=8)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].set_facecolor(LIGHT)
    for bar, val in zip(bars, costs):
        axes[1].text(bar.get_x() + bar.get_width()/2, val - 0.02,
                     f'{val:.2f}', ha='center', va='top', fontsize=8.5)

    plt.tight_layout()
    save('fig8_reward_function')


if __name__ == '__main__':
    print("Generating figures...")
    m = load_metrics()
    fig_architecture()
    fig_learning_curves(m)
    fig_ppo_losses(m)
    fig_bandit_arms(m)
    fig_baseline_comparison(m)
    fig_weekly_dynamics(m)
    fig_action_distribution(m)
    fig_reward_function()
    print(f"All figures saved to data/figures/")
