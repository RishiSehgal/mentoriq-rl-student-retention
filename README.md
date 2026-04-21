# MentorIQ — RL-Powered Student Dropout Prevention

> **96.2% retention rate** vs 91.0% rule-based baseline across 500 held-out students.  
> Multi-agent reinforcement learning system that learns personalized intervention strategies for at-risk community college students.

---

## The Problem

- **40%** of community college students drop out before Year 2 (NCES, 2023)
- **40 million** Americans have some college, no degree — representing $1.1T in lost lifetime earnings
- Current early-warning systems flag students but offer no personalized action guidance
- Counselors manage 400–600 students each with no AI assistance

## What MentorIQ Does

MentorIQ uses reinforcement learning to learn *which* intervention to apply to *which* student at *which* moment across a 16-week semester. Two RL methods work together:

1. **LinUCB Contextual Bandits** — selects the best immediate intervention given student context
2. **PPO (Proximal Policy Optimization)** — learns the full semester-long strategic policy

Four specialized agents coordinate via an Orchestrator:

```
OrchestratorAgent (PPO)
├── RiskAssessmentAgent    → monitors dropout signals weekly
├── InterventionAgent      → executes personalized interventions (LinUCB)
└── FinancialAidAgent      → screens for emergency aid programs
```

---

## Results

| Policy | Retention Rate | Avg Reward |
|--------|---------------|------------|
| **MentorIQ (PPO + LinUCB)** | **96.2%** | **7.1** |
| Rule-Based | 91.0% | 5.2 |
| Always Email | ~90% | 2.3 |
| Random | ~89% | 1.8 |

**+5.2 percentage points** improvement over rule-based baseline (statistically significant, n=500).

---

## Project Structure

```
mentoriq/
├── environment/
│   └── student_env.py          # 18-dim state RL environment (16-week semester)
├── rl/
│   ├── contextual_bandits.py   # LinUCB + Thompson Sampling (RL Method 1)
│   └── ppo_agent.py            # PPO with GAE, pure NumPy (RL Method 2)
├── agents/
│   └── orchestrator.py         # 4-agent multi-agent system
├── tools/
│   └── agent_tools.py          # 5 custom tools
├── data/                        # Generated after training
│   ├── metrics.json
│   ├── bandit.pkl
│   └── ppo.pkl
├── train.py                     # Training + evaluation script
├── app.py                       # Streamlit dashboard (6 pages)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models (~2 minutes)

```bash
python train.py
```

This runs 800 training episodes, evaluates against 500 held-out students, and saves all metrics to `data/`.

Expected output:
```
[1/4] Evaluating baselines...
  Baseline [rule_based]: retention=91.0%, avg_reward=5.2
[2/4] Training MentorIQ (800 episodes)...
  Ep  800/800 | Train retention: 100.0% | Eval retention: 96.0% | Avg reward: 7.9
[3/4] Final evaluation (500 held-out students)...
  Final MentorIQ retention: 96.2%
  Improvement: +5.2%
[4/4] Saving models and metrics...
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| 📊 System Overview | KPIs, retention curve, intervention distribution, weekly trajectories |
| 📈 Learning Curves | PPO loss convergence, LinUCB arm values, eval checkpoints |
| 👤 Student Monitor | Live simulation — run MentorIQ on any student |
| 🤖 Agent Inspector | What each agent learned, architecture diagram |
| ⚖️ Baseline Comparison | Statistical comparison vs 3 baselines |
| 🔬 Case Studies | Week-by-week agent decisions for individual students |

---

## RL Implementation Details

### Method 1: LinUCB Contextual Bandits

Handles the **immediate intervention selection** problem. For each of 8 interventions (arms), maintains a ridge regression model estimating expected reward given the 18-dimensional student context.

**UCB selection rule:**
```
a* = argmax_a [θ_a^T x + α √(x^T A_a^{-1} x)]
```

- `θ_a^T x` = exploitation (estimated reward)
- `α √(x^T A_a^{-1} x)` = exploration bonus (uncertainty)

### Method 2: PPO (Proximal Policy Optimization)

Handles the **sequential semester strategy** — when to intervene, when to wait, how to escalate. Uses clipped surrogate objective to prevent destructive policy updates:

```
L^CLIP(θ) = E[min(r_t · A_t,  clip(r_t, 1-ε, 1+ε) · A_t)]
where r_t = π_θ(a|s) / π_θ_old(a|s)
```

Advantage estimation via GAE-λ balances bias-variance tradeoff.

### State Space (18 dimensions)
Age, first-generation status, GPA, attendance rate, financial stress, academic confidence, social isolation, employment status, dependents, Pell eligibility, LMS logins, missing assignments, dropout risk, engagement score, semester progress, preferred contact channel, weeks since last contact, historical response rate.

### Action Space (8 interventions)
No Action, Email Check-in, SMS Reminder, Peer Tutor Referral, Counselor Call, Financial Aid Alert, Faculty Notify, Workshop Invite.

### Reward Function
```
R = 3.0 × risk_reduction
  + 2.0 × engagement_delta
  + 1.5 × grade_improvement
  + 10.0 × [semester_completion_bonus]
  - 15.0 × [dropout_penalty]
  - cost_penalty[action]
  - 0.5 × [over_intervention_penalty]
```

---

## Custom Tools

| Tool | Purpose |
|------|---------|
| `RiskScoringTool` | 7-signal weighted composite dropout risk score |
| `InterventionMatchTool` | Fatigue detection + contact preference alignment |
| `FinancialEligibilityTool` | Screens 5 real emergency aid programs (CARE fund, food pantry, etc.) |
| `EscalationTool` | Generates counselor/faculty notification messages |
| `MemoryTool` | Summarizes interaction history for context-aware decisions |

---

## Ethical Considerations

- **Bias auditing**: The reward function does not use race, ethnicity, or protected characteristics as features. Risk scoring relies only on behavioral signals.
- **Human-in-the-loop**: Agent escalates to human counselors for critical cases; no automated enrollment decisions.
- **Privacy**: Student simulation uses synthetic data. Production deployment would require IRB approval and FERPA compliance.
- **Fairness**: First-generation students receive a modest risk adjustment reflecting systemic barriers, not individual deficit framing.
- **Transparency**: All agent decisions are logged and explainable via the Agent Inspector dashboard.

---

## Requirements

```
numpy>=1.24
pandas>=1.5
matplotlib>=3.6
scikit-learn>=1.2
scipy>=1.10
streamlit>=1.28
plotly>=5.15
```

No PyTorch or TensorFlow required — all RL implemented from scratch in pure NumPy.
