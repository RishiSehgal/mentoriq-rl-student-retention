"""
MentorIQ — Multi-Agent Orchestration System
=============================================
Three specialized agents coordinated by an Orchestrator:

1. RiskAssessmentAgent   — evaluates student dropout risk from signals
2. InterventionAgent     — selects & executes interventions (uses LinUCB)
3. FinancialAidAgent     — handles financial emergency screening
4. OrchestratorAgent     — coordinates agents, manages weekly workflow (uses PPO)

The Orchestrator decides WHEN and WHICH agent to activate.
Each agent has specialized tools and memory.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from environment.student_env import Student, Intervention, INTERVENTION_LABELS, StudentEnv
from rl.contextual_bandits import LinUCBBandit
from rl.ppo_agent import PPOAgent
from tools.agent_tools import (
    RiskScoringTool, InterventionMatchTool,
    FinancialEligibilityTool, EscalationTool, MemoryTool
)


# ── Agent Base ────────────────────────────────────────────────────────────────

@dataclass
class AgentMemory:
    """Shared memory across agent interactions for one student."""
    student_id: str
    interaction_log: List[Dict] = field(default_factory=list)
    risk_history: List[float] = field(default_factory=list)
    engagement_history: List[float] = field(default_factory=list)
    interventions_tried: List[int] = field(default_factory=list)
    financial_screened: bool = False
    counselor_notified: bool = False
    faculty_notified: bool = False
    notes: List[str] = field(default_factory=list)

    def log(self, agent: str, action: str, result: Any, week: int):
        self.interaction_log.append({
            "week": week, "agent": agent,
            "action": action, "result": str(result)
        })


class BaseAgent:
    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role
        self.actions_taken: int = 0

    def __repr__(self):
        return f"{self.name}({self.role})"


# ── Specialized Agents ────────────────────────────────────────────────────────

class RiskAssessmentAgent(BaseAgent):
    """
    Monitors student signals and maintains a running risk score.
    Synthesizes: LMS activity, missing assignments, attendance, financial signals.
    """

    def __init__(self):
        super().__init__("RiskAssessmentAgent", "risk_monitor")
        self.risk_tool = RiskScoringTool()
        self.alerts_issued: int = 0

    def assess(self, student: Student, memory: AgentMemory, week: int) -> Dict:
        """Compute composite risk score and flag critical signals."""
        result = self.risk_tool.run(student)
        risk_score = result["composite_risk"]
        flags = result["flags"]

        memory.risk_history.append(risk_score)
        memory.log(self.name, "risk_assessment", risk_score, week)
        self.actions_taken += 1

        # Trend analysis
        trend = "stable"
        if len(memory.risk_history) >= 3:
            recent = memory.risk_history[-3:]
            if recent[-1] > recent[0] + 0.05:
                trend = "increasing"
                self.alerts_issued += 1
            elif recent[-1] < recent[0] - 0.05:
                trend = "decreasing"

        return {
            "risk_score": risk_score,
            "flags": flags,
            "trend": trend,
            "alert": trend == "increasing" and risk_score > 0.5,
        }


class InterventionAgent(BaseAgent):
    """
    Selects and executes personalized interventions using LinUCB.
    Learns which intervention works best for each student context.
    """

    def __init__(self, bandit: LinUCBBandit):
        super().__init__("InterventionAgent", "intervention_selector")
        self.bandit = bandit
        self.match_tool = InterventionMatchTool()
        self.interventions_executed: int = 0

    def select_intervention(self, state: np.ndarray, student: Student,
                             memory: AgentMemory, week: int) -> Tuple[int, Dict]:
        """Use LinUCB to select the best intervention for this student context."""
        # Get bandit recommendation
        action, ucb_values = self.bandit.select_action(state)

        # Tool: check for intervention fatigue
        match_result = self.match_tool.run(student, memory.interventions_tried)
        if match_result["fatigue_detected"] and action != Intervention.NO_ACTION:
            # Override to no-action if student is fatigued
            action = int(Intervention.NO_ACTION)

        memory.log(self.name, f"selected_{INTERVENTION_LABELS[action]}",
                   {"ucb_top3": ucb_values.argsort()[-3:][::-1].tolist()}, week)
        self.actions_taken += 1

        return action, {
            "ucb_values": ucb_values.tolist(),
            "selected": INTERVENTION_LABELS[action],
            "fatigue_override": match_result["fatigue_detected"],
        }

    def record_outcome(self, state: np.ndarray, action: int, reward: float):
        """Update LinUCB with observed reward."""
        self.bandit.update(state, action, reward)
        self.interventions_executed += 1


class FinancialAidAgent(BaseAgent):
    """
    Specialized agent for financial emergency screening.
    Activated when financial stress signals exceed threshold.
    """

    def __init__(self):
        super().__init__("FinancialAidAgent", "financial_specialist")
        self.eligibility_tool = FinancialEligibilityTool()
        self.referrals_made: int = 0

    def screen(self, student: Student, memory: AgentMemory, week: int) -> Dict:
        """Screen student for emergency financial aid eligibility."""
        if memory.financial_screened:
            return {"status": "already_screened", "action": None}

        result = self.eligibility_tool.run(student)
        memory.financial_screened = True
        memory.log(self.name, "financial_screening", result, week)
        self.actions_taken += 1

        if result["eligible"]:
            self.referrals_made += 1
            memory.notes.append(f"Week {week}: Financial aid referral — {result['programs']}")

        return result


class OrchestratorAgent(BaseAgent):
    """
    Master coordinator — uses PPO to learn the optimal weekly workflow.
    Decides which agents to activate and in what order.
    Manages the semester-long strategy for each student.
    """

    def __init__(self, ppo: PPOAgent,
                 risk_agent: RiskAssessmentAgent,
                 intervention_agent: InterventionAgent,
                 financial_agent: FinancialAidAgent):
        super().__init__("OrchestratorAgent", "coordinator")
        self.ppo = ppo
        self.risk_agent = risk_agent
        self.intervention_agent = intervention_agent
        self.financial_agent = financial_agent
        self.escalation_tool = EscalationTool()
        self.memory_tool = MemoryTool()
        self.episodes_run: int = 0

    def run_semester(self, env: StudentEnv, train: bool = True) -> Dict:
        """
        Run one full 16-week semester for one student.
        Orchestrator coordinates all agents weekly.
        Returns episode metrics.
        """
        state = env.reset()
        student = env.student
        memory = AgentMemory(student_id=student.student_id)

        total_reward = 0.0
        weekly_log = []
        done = False
        week = 0

        while not done:
            # ── Step 1: Risk Assessment (every week) ──────────────────────────
            risk_result = self.risk_agent.assess(student, memory, week)
            memory.engagement_history.append(student.engagement_score)

            # ── Step 2: Financial screening (triggered once if stressed) ──────
            if student.financial_stress > 0.6 and not memory.financial_screened:
                fin_result = self.financial_agent.screen(student, memory, week)
            else:
                fin_result = {"status": "not_triggered"}

            # ── Step 3: PPO decides the intervention action ───────────────────
            action, log_prob, value = self.ppo.select_action(state)

            # ── Step 4: InterventionAgent executes with LinUCB refinement ─────
            final_action, intervention_meta = self.intervention_agent.select_intervention(
                state, student, memory, week)

            # Blend: PPO provides strategic direction, bandit refines tactically
            # If risk is critical (>0.75), override to high-touch intervention
            if risk_result["risk_score"] > 0.75 and final_action in [0, 1, 2]:
                final_action = int(Intervention.COUNSELOR_CALL)
                intervention_meta["crisis_override"] = True

            # ── Step 5: Execute in environment ────────────────────────────────
            next_state, reward, done, info = env.step(final_action)

            # ── Step 6: Update memory and agents ──────────────────────────────
            memory.interventions_tried.append(final_action)
            self.intervention_agent.record_outcome(state, final_action, reward)

            if train:
                self.ppo.store_transition(state, action, reward, log_prob, value, done)

            # ── Step 7: Escalation check ──────────────────────────────────────
            escalation = None
            if risk_result["alert"] and not memory.counselor_notified:
                esc = self.escalation_tool.run(student, "counselor")
                memory.counselor_notified = True
                memory.log(self.name, "escalation_counselor", esc, week)
                escalation = esc

            weekly_log.append({
                "week": week + 1,
                "risk": round(risk_result["risk_score"], 3),
                "engagement": round(student.engagement_score, 3),
                "action": INTERVENTION_LABELS[final_action],
                "reward": round(reward, 3),
                "responded": info.get("responded", False),
                "escalated": escalation is not None,
            })

            total_reward += reward
            state = next_state
            week += 1

        # ── End of semester ───────────────────────────────────────────────────
        if train:
            final_val = 0.0 if info["dropped_out"] else float(
                self.ppo.value_net.forward(state.reshape(1, -1).astype(np.float64))[0][0, 0])
            self.ppo.end_episode(final_val)

        self.episodes_run += 1

        return {
            "student_id": student.student_id,
            "retained": not info["dropped_out"],
            "total_reward": round(total_reward, 2),
            "final_risk": round(student.dropout_risk, 3),
            "final_engagement": round(student.engagement_score, 3),
            "final_gpa": round(student.gpa, 2),
            "weeks_survived": week,
            "n_interventions": len([a for a in memory.interventions_tried if a != 0]),
            "financial_screened": memory.financial_screened,
            "counselor_escalated": memory.counselor_notified,
            "weekly_log": weekly_log,
            "memory": memory,
        }

    def train_batch(self, env: StudentEnv, n_episodes: int,
                    update_every: int = 8) -> List[Dict]:
        """Train across n_episodes students, updating PPO every update_every episodes."""
        results = []
        for ep in range(n_episodes):
            result = self.run_semester(env, train=True)
            results.append(result)
            if (ep + 1) % update_every == 0:
                metrics = self.ppo.update()
                results[-1]["ppo_update"] = metrics
        return results
