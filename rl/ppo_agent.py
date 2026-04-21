"""
MentorIQ — Proximal Policy Optimization (PPO)
===============================================
RL Method 2: PPO for learning the full semester-long intervention policy.

While LinUCB handles single-step intervention selection, PPO learns the
complete sequential strategy across 16 weeks — when to intervene, when to
wait, how to escalate, and how to adapt based on prior responses.

PPO uses clipped surrogate objective to ensure stable policy updates:
  L^CLIP(theta) = E[min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)]
  where r_t = pi_theta(a|s) / pi_theta_old(a|s)

Architecture (pure NumPy):
  Policy network  : state -> action probabilities (softmax)
  Value network   : state -> V(s) (critic)
  Both implemented as 2-layer MLPs with ReLU activations
"""

import numpy as np
from typing import List, Tuple, Dict, Optional


# ── Neural Network Primitives ─────────────────────────────────────────────────

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)

def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()

def softmax_batch(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    """
    Simple 2-layer MLP: input -> hidden -> output
    Supports forward pass and gradient-based updates.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 learning_rate: float = 3e-4, seed: int = 0):
        rng = np.random.RandomState(seed)
        # He initialization
        self.W1 = rng.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)
        self.lr = learning_rate

        # Adam optimizer state
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.t = 0

    def _params(self) -> Dict:
        return {'W1': self.W1, 'b1': self.b1, 'W2': self.W2, 'b2': self.b2}

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Forward pass, returns output and cache for backprop."""
        h1 = x @ self.W1 + self.b1
        a1 = relu(h1)
        out = a1 @ self.W2 + self.b2
        cache = {'x': x, 'h1': h1, 'a1': a1}
        return out, cache

    def backward(self, dout: np.ndarray, cache: Dict) -> Dict:
        """Backprop, returns gradients."""
        x, h1, a1 = cache['x'], cache['h1'], cache['a1']
        dW2 = a1.T @ dout
        db2 = dout.sum(axis=0)
        da1 = dout @ self.W2.T
        dh1 = da1 * relu_grad(h1)
        dW1 = x.T @ dh1
        db1 = dh1.sum(axis=0)
        return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

    def adam_update(self, grads: Dict, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam optimizer update."""
        self.t += 1
        for key, grad in grads.items():
            self.m[key] = beta1 * self.m[key] + (1 - beta1) * grad
            self.v[key] = beta2 * self.v[key] + (1 - beta2) * grad ** 2
            m_hat = self.m[key] / (1 - beta1 ** self.t)
            v_hat = self.v[key] / (1 - beta2 ** self.t)
            param = getattr(self, key)
            setattr(self, key, param - self.lr * m_hat / (np.sqrt(v_hat) + eps))

    def get_weights(self) -> Dict:
        return {k: v.copy() for k, v in self._params().items()}

    def set_weights(self, weights: Dict):
        for k, v in weights.items():
            setattr(self, k, v.copy())


# ── Experience Buffer ─────────────────────────────────────────────────────────

class Trajectory:
    """Stores one episode's worth of transitions."""
    def __init__(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def add(self, state, action, reward, log_prob, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def __len__(self):
        return len(self.states)


# ── PPO Agent ─────────────────────────────────────────────────────────────────

class PPOAgent:
    """
    Proximal Policy Optimization agent for sequential intervention scheduling.
    
    Learns the full 16-week semester policy:
    - When to intervene vs. wait
    - How to escalate across the semester
    - How to adapt to student response patterns
    
    PPO clipped objective ensures stable policy improvement without
    catastrophically forgetting good strategies.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
        lr_policy: float = 3e-4,
        lr_value: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        n_epochs: int = 4,
        batch_size: int = 32,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size

        # Policy network: state -> action logits
        self.policy_net = MLP(state_dim, hidden_dim, n_actions,
                              learning_rate=lr_policy, seed=42)
        # Value network: state -> V(s)
        self.value_net = MLP(state_dim, hidden_dim, 1,
                             learning_rate=lr_value, seed=43)

        self.trajectories: List[Trajectory] = []
        self.current_traj = Trajectory()

        # Training metrics
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
        self.entropies: List[float] = []
        self.episode_rewards: List[float] = []
        self.episode_returns: List[float] = []
        self.update_count: int = 0

    # ── Action Selection ───────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """
        Sample action from policy, return (action, log_prob, value).
        """
        x = state.reshape(1, -1).astype(np.float64)

        logits, _ = self.policy_net.forward(x)
        probs = softmax(logits[0])
        action = int(np.random.choice(self.n_actions, p=probs))
        log_prob = float(np.log(probs[action] + 1e-10))

        value_out, _ = self.value_net.forward(x)
        value = float(value_out[0, 0])

        return action, log_prob, value

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """Get full action probability distribution (for visualization)."""
        x = state.reshape(1, -1).astype(np.float64)
        logits, _ = self.policy_net.forward(x)
        return softmax(logits[0])

    # ── Trajectory Collection ──────────────────────────────────────────────────

    def store_transition(self, state, action, reward, log_prob, value, done):
        self.current_traj.add(state, action, reward, log_prob, value, done)

    def end_episode(self, final_value: float = 0.0):
        self.current_traj.values.append(final_value)
        self.trajectories.append(self.current_traj)
        episode_return = sum(self.current_traj.rewards)
        self.episode_returns.append(episode_return)
        self.current_traj = Trajectory()

    # ── GAE Advantage Estimation ───────────────────────────────────────────────

    def _compute_gae(self, rewards, values, dones) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generalized Advantage Estimation (GAE-lambda):
        A_t = sum_{l=0}^{inf} (gamma*lambda)^l * delta_{t+l}
        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        
        Balances bias-variance tradeoff in advantage estimates.
        """
        T = len(rewards)
        advantages = np.zeros(T)
        returns = np.zeros(T)
        gae = 0.0

        for t in reversed(range(T)):
            next_val = values[t + 1] if t + 1 < len(values) else 0.0
            done_mask = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_val * done_mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * done_mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        # Normalize advantages
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    # ── PPO Update ────────────────────────────────────────────────────────────

    def update(self):
        """
        Run PPO update over collected trajectories.
        Clipped surrogate objective prevents destructive policy updates.
        """
        if not self.trajectories:
            return {}

        # Flatten all trajectories
        all_states, all_actions, all_rewards = [], [], []
        all_log_probs, all_values, all_dones = [], [], []

        for traj in self.trajectories:
            all_states.extend(traj.states)
            all_actions.extend(traj.actions)
            all_rewards.extend(traj.rewards)
            all_log_probs.extend(traj.log_probs)
            all_values.extend(traj.values[:-1])
            all_dones.extend(traj.dones)

        states = np.array(all_states, dtype=np.float64)
        actions = np.array(all_actions, dtype=int)
        old_log_probs = np.array(all_log_probs, dtype=np.float64)
        values = np.array(all_values + [0.0], dtype=np.float64)
        dones = np.array(all_dones, dtype=bool)
        rewards = np.array(all_rewards, dtype=np.float64)

        advantages, returns = self._compute_gae(rewards, values, dones)

        T = len(states)
        epoch_policy_losses, epoch_value_losses, epoch_entropies = [], [], []

        for epoch in range(self.n_epochs):
            indices = np.random.permutation(T)
            for start in range(0, T, self.batch_size):
                idx = indices[start:start + self.batch_size]
                if len(idx) < 2:
                    continue

                s_batch = states[idx]
                a_batch = actions[idx]
                adv_batch = advantages[idx]
                ret_batch = returns[idx]
                old_lp_batch = old_log_probs[idx]

                # ── Policy Loss (PPO Clip) ─────────────────────────────────────
                logits, cache_p = self.policy_net.forward(s_batch)
                probs_batch = softmax_batch(logits)
                new_log_probs = np.log(probs_batch[np.arange(len(idx)), a_batch] + 1e-10)

                ratio = np.exp(new_log_probs - old_lp_batch)
                surr1 = ratio * adv_batch
                surr2 = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_batch
                policy_loss = -np.mean(np.minimum(surr1, surr2))

                # Entropy bonus (encourages exploration)
                entropy = -np.mean(np.sum(probs_batch * np.log(probs_batch + 1e-10), axis=1))

                # Policy gradient
                total_policy_loss = policy_loss - self.entropy_coef * entropy
                dlogits = probs_batch.copy()
                for i, (a, adv, r, old_lp) in enumerate(
                        zip(a_batch, adv_batch, ratio, old_lp_batch)):
                    clip_mask = float(
                        (1 - self.clip_eps) <= r <= (1 + self.clip_eps))
                    dlogits[i, a] -= clip_mask * adv / len(idx)
                dlogits /= len(idx)

                grads_p = self.policy_net.backward(dlogits, cache_p)
                self.policy_net.adam_update(grads_p)

                # ── Value Loss (MSE) ───────────────────────────────────────────
                v_out, cache_v = self.value_net.forward(s_batch)
                v_pred = v_out[:, 0]
                value_loss = float(np.mean((v_pred - ret_batch) ** 2))
                dv = 2 * (v_pred - ret_batch).reshape(-1, 1) / len(idx)
                grads_v = self.value_net.backward(dv, cache_v)
                self.value_net.adam_update(grads_v)

                epoch_policy_losses.append(policy_loss)
                epoch_value_losses.append(value_loss)
                epoch_entropies.append(entropy)

        self.trajectories = []
        self.update_count += 1

        metrics = {
            "policy_loss": float(np.mean(epoch_policy_losses)),
            "value_loss": float(np.mean(epoch_value_losses)),
            "entropy": float(np.mean(epoch_entropies)),
            "update": self.update_count,
        }
        self.policy_losses.append(metrics["policy_loss"])
        self.value_losses.append(metrics["value_loss"])
        self.entropies.append(metrics["entropy"])
        return metrics

    def save(self, path: str):
        import pickle
        data = {
            "policy_weights": self.policy_net.get_weights(),
            "value_weights": self.value_net.get_weights(),
            "episode_returns": self.episode_returns,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropies": self.entropies,
            "update_count": self.update_count,
        }
        with open(path, 'wb') as f:
            import pickle
            pickle.dump(data, f)

    def load(self, path: str):
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.policy_net.set_weights(data["policy_weights"])
        self.value_net.set_weights(data["value_weights"])
        self.episode_returns = data.get("episode_returns", [])
        self.policy_losses = data.get("policy_losses", [])
        self.value_losses = data.get("value_losses", [])
        self.entropies = data.get("entropies", [])
        self.update_count = data.get("update_count", 0)
