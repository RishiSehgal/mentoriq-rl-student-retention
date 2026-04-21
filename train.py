"""
MentorIQ — Training & Evaluation
==================================
Trains MentorIQ across 1000 simulated student semesters.
Evaluates against baseline policies.
Saves all metrics for dashboard visualization.
"""

import numpy as np
import json
import os
import sys
import pickle
from collections import defaultdict
from typing import Dict, List

sys.path.insert(0, os.path.dirname(__file__))

from environment.student_env import StudentEnv, N_ACTIONS
from rl.contextual_bandits import LinUCBBandit
from rl.ppo_agent import PPOAgent
from agents.orchestrator import OrchestratorAgent, RiskAssessmentAgent, InterventionAgent, FinancialAidAgent
from environment.student_env import Intervention, INTERVENTION_LABELS


def smooth(values: List[float], window: int = 20) -> List[float]:
    if len(values) < window:
        return values
    return [float(np.mean(values[max(0, i-window):i+1])) for i in range(len(values))]


# ── Baseline Policies ─────────────────────────────────────────────────────────

def baseline_random(state, env):
    return np.random.randint(0, N_ACTIONS)

def baseline_always_email(state, env):
    return int(Intervention.EMAIL_CHECKIN)

def baseline_rule_based(state, env):
    """Simple rule: if risk > 0.5 → counselor call, else email."""
    risk = state[12]
    fin_stress = state[4]
    if fin_stress > 0.65: return int(Intervention.FINANCIAL_AID_ALERT)
    if risk > 0.6:        return int(Intervention.COUNSELOR_CALL)
    if risk > 0.4:        return int(Intervention.SMS_REMINDER)
    return int(Intervention.NO_ACTION)


def evaluate_baseline(policy_fn, env: StudentEnv, n_episodes: int = 200,
                       seed_offset: int = 0) -> Dict:
    results = []
    for i in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = policy_fn(state, env)
            state, reward, done, info = env.step(action)
            total_reward += reward
        results.append({
            "retained": not info["dropped_out"],
            "total_reward": total_reward,
            "final_risk": env.student.dropout_risk,
            "final_gpa": env.student.gpa,
        })
    return {
        "retention_rate": float(np.mean([r["retained"] for r in results])),
        "avg_reward": float(np.mean([r["total_reward"] for r in results])),
        "avg_final_risk": float(np.mean([r["final_risk"] for r in results])),
        "avg_final_gpa": float(np.mean([r["final_gpa"] for r in results])),
        "n": n_episodes,
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train_mentoriq(n_episodes: int = 800, eval_every: int = 50,
                   save_dir: str = "data") -> Dict:
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print("  MentorIQ Training — RL-Powered Student Retention")
    print(f"{'='*60}")

    env = StudentEnv(seed=42)

    # Initialize RL components
    bandit = LinUCBBandit(n_actions=N_ACTIONS, state_dim=env.state_dim, alpha=1.2)
    ppo = PPOAgent(state_dim=env.state_dim, n_actions=N_ACTIONS,
                   hidden_dim=64, lr_policy=3e-4, lr_value=1e-3,
                   gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
                   entropy_coef=0.01, n_epochs=4, batch_size=32)

    # Initialize agents
    risk_agent  = RiskAssessmentAgent()
    interv_agent = InterventionAgent(bandit)
    fin_agent   = FinancialAidAgent()
    orchestrator = OrchestratorAgent(ppo, risk_agent, interv_agent, fin_agent)

    # Evaluate baselines first
    print("\n[1/4] Evaluating baselines...")
    eval_env = StudentEnv(seed=999)
    baselines = {
        "random":     evaluate_baseline(baseline_random, eval_env, n_episodes=200),
        "always_email": evaluate_baseline(baseline_always_email, eval_env, n_episodes=200),
        "rule_based": evaluate_baseline(baseline_rule_based, eval_env, n_episodes=200),
    }
    for name, stats in baselines.items():
        print(f"  Baseline [{name}]: retention={stats['retention_rate']:.1%}, "
              f"avg_reward={stats['avg_reward']:.1f}")

    # Training loop
    print(f"\n[2/4] Training MentorIQ ({n_episodes} episodes)...")
    all_results = []
    eval_checkpoints = []
    retention_curve = []
    reward_curve = []
    risk_curve = []

    for ep in range(n_episodes):
        result = orchestrator.run_semester(env, train=True)
        all_results.append(result)

        # PPO update every 8 episodes
        if (ep + 1) % 8 == 0:
            orchestrator.ppo.update()

        retention_curve.append(float(result["retained"]))
        reward_curve.append(result["total_reward"])
        risk_curve.append(result["final_risk"])

        # Periodic evaluation on held-out students
        if (ep + 1) % eval_every == 0:
            eval_results = [orchestrator.run_semester(StudentEnv(seed=1000+i), train=False)
                           for i in range(50)]
            eval_retention = float(np.mean([r["retained"] for r in eval_results]))
            eval_reward = float(np.mean([r["total_reward"] for r in eval_results]))
            eval_checkpoints.append({
                "episode": ep + 1,
                "retention": eval_retention,
                "avg_reward": eval_reward,
            })
            print(f"  Ep {ep+1:4d}/{n_episodes} | "
                  f"Train retention (last 50): {np.mean(retention_curve[-50:]):.1%} | "
                  f"Eval retention: {eval_retention:.1%} | "
                  f"Avg reward: {eval_reward:.1f}")

    # Final evaluation
    print("\n[3/4] Final evaluation (500 held-out students)...")
    final_eval = [orchestrator.run_semester(StudentEnv(seed=2000+i), train=False)
                 for i in range(500)]
    final_stats = {
        "retention_rate": float(np.mean([r["retained"] for r in final_eval])),
        "avg_reward": float(np.mean([r["total_reward"] for r in final_eval])),
        "avg_final_risk": float(np.mean([r["final_risk"] for r in final_eval])),
        "avg_final_gpa": float(np.mean([r["final_gpa"] for r in final_eval])),
        "avg_interventions": float(np.mean([r["n_interventions"] for r in final_eval])),
        "financial_screening_rate": float(np.mean([r["financial_screened"] for r in final_eval])),
        "escalation_rate": float(np.mean([r["counselor_escalated"] for r in final_eval])),
        "n": 500,
    }
    print(f"\n  Final MentorIQ retention: {final_stats['retention_rate']:.1%}")
    print(f"  Baseline (rule-based):    {baselines['rule_based']['retention_rate']:.1%}")
    print(f"  Improvement:              +{(final_stats['retention_rate'] - baselines['rule_based']['retention_rate']):.1%}")

    # Save everything
    print("\n[4/4] Saving models and metrics...")
    with open(f"{save_dir}/bandit.pkl", "wb") as f:
        pickle.dump(bandit, f)
    ppo.save(f"{save_dir}/ppo.pkl")

    metrics = {
        "baselines": baselines,
        "final_stats": final_stats,
        "eval_checkpoints": eval_checkpoints,
        "retention_curve": retention_curve,
        "reward_curve": reward_curve,
        "risk_curve": risk_curve,
        "smoothed_retention": smooth(retention_curve, 30),
        "smoothed_reward": smooth(reward_curve, 30),
        "bandit_arm_stats": bandit.get_arm_stats(),
        "ppo_policy_losses": ppo.policy_losses,
        "ppo_value_losses": ppo.value_losses,
        "ppo_entropies": ppo.entropies,
        "n_episodes": n_episodes,
    }

    # Action distribution from final eval
    action_counts = defaultdict(int)
    for r in final_eval:
        for entry in r["weekly_log"]:
            action_counts[entry["action"]] += 1
    metrics["action_distribution"] = dict(action_counts)

    # Weekly risk/engagement curves (average across final eval)
    weekly_risk = defaultdict(list)
    weekly_eng = defaultdict(list)
    for r in final_eval:
        for entry in r["weekly_log"]:
            weekly_risk[entry["week"]].append(entry["risk"])
            weekly_eng[entry["week"]].append(entry["engagement"])
    metrics["weekly_avg_risk"] = {k: float(np.mean(v)) for k, v in weekly_risk.items()}
    metrics["weekly_avg_engagement"] = {k: float(np.mean(v)) for k, v in weekly_eng.items()}

    # Sample case studies (5 detailed student trajectories)
    metrics["case_studies"] = [
        {k: v for k, v in r.items() if k != "memory"}
        for r in final_eval[:5]
    ]

    with open(f"{save_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  All outputs saved to ./{save_dir}/")
    print(f"{'='*60}\n")
    return metrics


if __name__ == "__main__":
    train_mentoriq(n_episodes=800)
