"""
MentorIQ — Contextual Bandits (LinUCB)
========================================
RL Method 1: Contextual Bandits with LinUCB for intervention selection.

LinUCB maintains a separate ridge regression model per action, estimating
expected reward given the student context. The UCB bonus drives exploration
of less-tried intervention/context combinations.

Math:
  For each arm a:
    A_a = I + sum of outer products of contexts
    b_a = sum of context * reward
    theta_a = A_a^{-1} b_a
    UCB_a(x) = theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)
  
  Select: a* = argmax_a UCB_a(x)
"""

import numpy as np
from typing import Dict, List, Tuple


class LinUCBBandit:
    """
    Linear UCB Contextual Bandit.
    Learns which intervention is most effective for each student context.
    
    This is RL Method 1 — handles the IMMEDIATE intervention selection problem:
    given a student's current state, which single intervention maximizes
    expected short-term engagement gain?
    """

    def __init__(self, n_actions: int, state_dim: int, alpha: float = 1.0):
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.alpha = alpha          # exploration parameter

        # Per-arm ridge regression matrices
        self.A = [np.eye(state_dim) for _ in range(n_actions)]   # d x d
        self.b = [np.zeros(state_dim) for _ in range(n_actions)] # d x 1
        self.theta = [np.zeros(state_dim) for _ in range(n_actions)]

        # Tracking
        self.n_pulls = np.zeros(n_actions, dtype=int)
        self.cumulative_reward = np.zeros(n_actions)
        self.history: List[Dict] = []

    def select_action(self, context: np.ndarray) -> Tuple[int, np.ndarray]:
        """Select action using UCB: argmax theta^T x + alpha * sqrt(x^T A^{-1} x)"""
        x = context.astype(np.float64)
        ucb_values = np.zeros(self.n_actions)

        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]
            exploit = theta_a @ x
            explore = self.alpha * np.sqrt(x @ A_inv @ x)
            ucb_values[a] = exploit + explore

        action = int(np.argmax(ucb_values))
        return action, ucb_values

    def update(self, context: np.ndarray, action: int, reward: float):
        """Update ridge regression for selected arm."""
        x = context.astype(np.float64)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.theta[action] = np.linalg.inv(self.A[action]) @ self.b[action]
        self.n_pulls[action] += 1
        self.cumulative_reward[action] += reward
        self.history.append({
            "action": action, "reward": reward,
            "n_pulls": self.n_pulls.copy(),
        })

    def get_arm_stats(self) -> Dict:
        """Return per-arm statistics for analysis."""
        stats = {}
        for a in range(self.n_actions):
            avg_reward = (self.cumulative_reward[a] / self.n_pulls[a]
                          if self.n_pulls[a] > 0 else 0.0)
            stats[a] = {
                "pulls": int(self.n_pulls[a]),
                "avg_reward": float(avg_reward),
                "total_reward": float(self.cumulative_reward[a]),
                "theta_norm": float(np.linalg.norm(self.theta[a])),
            }
        return stats

    def get_policy_heatmap(self, student_profiles: List[np.ndarray]) -> np.ndarray:
        """
        For visualization: given a set of student contexts,
        return the probability distribution over actions (softmax of UCB values).
        """
        heatmap = np.zeros((len(student_profiles), self.n_actions))
        for i, ctx in enumerate(student_profiles):
            _, ucb_vals = self.select_action(ctx)
            exp_vals = np.exp(ucb_vals - ucb_vals.max())
            heatmap[i] = exp_vals / exp_vals.sum()
        return heatmap

    def save(self, path: str):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> 'LinUCBBandit':
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)


class ThompsonSamplingBandit:
    """
    Thompson Sampling variant — Bayesian exploration via posterior sampling.
    Used for comparison / ablation study in evaluation.
    """

    def __init__(self, n_actions: int, state_dim: int):
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.successes = np.ones(n_actions)   # Beta prior alpha
        self.failures = np.ones(n_actions)    # Beta prior beta
        self.n_pulls = np.zeros(n_actions, dtype=int)
        self.history: List[Dict] = []

    def select_action(self, context: np.ndarray) -> Tuple[int, np.ndarray]:
        samples = np.random.beta(self.successes, self.failures)
        action = int(np.argmax(samples))
        return action, samples

    def update(self, context: np.ndarray, action: int, reward: float):
        # Treat positive reward as success
        if reward > 0:
            self.successes[action] += reward
        else:
            self.failures[action] += abs(reward)
        self.n_pulls[action] += 1
        self.history.append({"action": action, "reward": reward})

    def get_arm_stats(self) -> Dict:
        stats = {}
        for a in range(self.n_actions):
            mean = self.successes[a] / (self.successes[a] + self.failures[a])
            stats[a] = {
                "pulls": int(self.n_pulls[a]),
                "beta_mean": float(mean),
                "alpha": float(self.successes[a]),
                "beta": float(self.failures[a]),
            }
        return stats
