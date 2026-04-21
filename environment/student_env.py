"""
MentorIQ — Student Dropout Prevention Environment
===================================================
Simulates a community college student population with realistic dropout dynamics.
Based on NCES statistics: ~40% dropout rate before Year 2.

State space  : 18-dimensional student feature vector
Action space : 8 intervention types
Reward       : weighted (engagement delta + retention probability + grade improvement)
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import IntEnum


class Intervention(IntEnum):
    NO_ACTION            = 0
    EMAIL_CHECKIN        = 1
    SMS_REMINDER         = 2
    PEER_TUTOR_REFERRAL  = 3
    COUNSELOR_CALL       = 4
    FINANCIAL_AID_ALERT  = 5
    FACULTY_NOTIFY       = 6
    WORKSHOP_INVITE      = 7

N_ACTIONS = len(Intervention)

INTERVENTION_LABELS = {
    0: "No Action",
    1: "Email Check-in",
    2: "SMS Reminder",
    3: "Peer Tutor Referral",
    4: "Counselor Call",
    5: "Financial Aid Alert",
    6: "Faculty Notify",
    7: "Workshop Invite",
}

REWARD_WEIGHTS = {
    "engagement_delta"  : 2.0,
    "risk_reduction"    : 3.0,
    "grade_improvement" : 1.5,
    "retention_bonus"   : 10.0,
    "dropout_penalty"   : -15.0,
    "over_intervention" : -0.5,
    "cost_penalty": {
        0: 0.0, 1: -0.1, 2: -0.15, 3: -0.3,
        4: -0.8, 5: -0.4, 6: -0.3, 7: -0.2,
    }
}


@dataclass
class Student:
    student_id: str
    age: int
    gpa: float
    credits_attempted: int
    credits_completed: int
    attendance_rate: float
    financial_stress: float
    social_isolation: float
    academic_confidence: float
    first_generation: bool
    part_time_job: bool
    has_dependents: bool
    pell_grant_eligible: bool
    preferred_contact: str
    lms_logins_last_week: int
    assignments_missing: int
    weeks_enrolled: int
    engagement_score: float = 0.5
    dropout_risk: float = 0.3
    dropped_out: bool = False
    graduated: bool = False
    interventions_received: List[int] = field(default_factory=list)
    response_history: List[float] = field(default_factory=list)
    weeks_since_last_contact: int = 0


class StudentEnv:
    """
    Single-student episodic RL environment.
    One episode = one 16-week semester for one student.
    The agent decides weekly which intervention (if any) to apply.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.student: Optional[Student] = None
        self.week: int = 0
        self.max_weeks: int = 16
        self.state_dim: int = 18
        self.action_dim: int = N_ACTIONS

    def _age_dist(self):
        weights = np.array([
            8, 9, 8, 7, 6, 5, 4.5, 4, 3.5, 3,
            2.8, 2.5, 2.2, 2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.2,
            1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5
        ], dtype=float)
        return weights / weights.sum()

    def _generate_student(self) -> Student:
        rng = self.rng
        age = int(rng.choice(range(18, 45), p=self._age_dist()))
        first_gen = bool(rng.random() < 0.42)
        pell = bool(rng.random() < 0.58)
        dependents = bool(rng.random() < 0.24)
        job = bool(rng.random() < 0.62)

        fin_stress = float(np.clip(
            rng.beta(2, 3) + 0.2 * pell + 0.15 * dependents + 0.1 * job
            + rng.normal(0, 0.05), 0, 1))
        conf = float(np.clip(
            rng.beta(3, 2) - 0.15 * first_gen + rng.normal(0, 0.05), 0, 1))
        gpa = float(np.clip(rng.normal(2.4, 0.7) + 0.3 * conf - 0.2 * fin_stress, 0, 4))
        attendance = float(np.clip(rng.beta(5, 2) - 0.1 * fin_stress - 0.05 * job, 0.1, 1))
        contacts = ['email', 'sms', 'phone']
        preferred = rng.choice(contacts, p=[0.5, 0.35, 0.15])

        dropout_base = (
            0.10
            + 0.08 * fin_stress
            + 0.06 * (1 - conf)
            + 0.05 * float(first_gen)
            + 0.04 * float(dependents)
            - 0.03 * (gpa / 4.0)
        )
        sid = f"S{rng.randint(10000, 99999)}"
        return Student(
            student_id=sid, age=age, gpa=gpa,
            credits_attempted=int(rng.choice([12, 15, 18], p=[0.3, 0.5, 0.2])),
            credits_completed=0, attendance_rate=attendance,
            financial_stress=fin_stress,
            social_isolation=float(np.clip(rng.beta(2, 4) + 0.1 * (1 - conf), 0, 1)),
            academic_confidence=conf,
            first_generation=first_gen, part_time_job=job,
            has_dependents=dependents, pell_grant_eligible=pell,
            preferred_contact=preferred,
            lms_logins_last_week=int(rng.poisson(4 * attendance)),
            assignments_missing=int(rng.poisson(max(0, (1 - attendance) * 3))),
            weeks_enrolled=0,
            engagement_score=float(np.clip((gpa / 4) * 0.5 + attendance * 0.5, 0, 1)),
            dropout_risk=float(np.clip(dropout_base + rng.normal(0, 0.02), 0.02, 0.95)),
        )

    def _encode_state(self, s: Student) -> np.ndarray:
        contact_map = {'email': 0, 'sms': 1, 'phone': 2}
        recent = s.response_history[-3:] if s.response_history else []
        avg_response = float(np.mean(recent)) if recent else 0.5
        return np.array([
            (s.age - 18) / 30.0,
            float(s.first_generation),
            s.gpa / 4.0,
            s.attendance_rate,
            s.financial_stress,
            s.academic_confidence,
            s.social_isolation,
            float(s.part_time_job),
            float(s.has_dependents),
            float(s.pell_grant_eligible),
            min(s.lms_logins_last_week, 10) / 10.0,
            min(s.assignments_missing, 5) / 5.0,
            s.dropout_risk,
            s.engagement_score,
            s.weeks_enrolled / self.max_weeks,
            contact_map.get(s.preferred_contact, 0) / 2.0,
            min(s.weeks_since_last_contact, 4) / 4.0,
            avg_response,
        ], dtype=np.float32)

    def reset(self, student: Optional[Student] = None) -> np.ndarray:
        self.student = student if student else self._generate_student()
        self.week = 0
        return self._encode_state(self.student)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        s = self.student
        prev_risk = s.dropout_risk
        prev_engagement = s.engagement_score

        response_prob = self._response_probability(action, s)
        responded = bool(self.rng.random() < response_prob)
        s.response_history.append(float(responded))

        if action != Intervention.NO_ACTION:
            s.interventions_received.append(action)
            s.weeks_since_last_contact = 0
        else:
            s.weeks_since_last_contact += 1

        self._apply_intervention(action, responded, s)
        self._natural_drift(s)
        s.weeks_enrolled += 1
        self.week += 1

        dropped = self._check_dropout(s)
        done = dropped or (self.week >= self.max_weeks)
        if done and not dropped:
            s.graduated = True
            s.credits_completed = s.credits_attempted

        reward = self._compute_reward(action, s, prev_risk, prev_engagement, dropped)
        info = {
            "student_id": s.student_id, "week": self.week,
            "dropout_risk": s.dropout_risk, "engagement_score": s.engagement_score,
            "gpa": s.gpa, "dropped_out": dropped, "responded": responded,
            "action_name": INTERVENTION_LABELS[action],
        }
        return self._encode_state(s), reward, done, info

    def _response_probability(self, action: int, s: Student) -> float:
        base = {0: 0.0, 1: 0.35, 2: 0.45, 3: 0.40, 4: 0.55, 5: 0.60, 6: 0.45, 7: 0.30}[action]
        if action == 1 and s.preferred_contact == 'email': base += 0.15
        elif action == 2 and s.preferred_contact == 'sms': base += 0.15
        elif action == 4 and s.preferred_contact == 'phone': base += 0.10
        if action == 5: base += 0.2 * s.financial_stress
        if action == 3: base += 0.15 * (1 - s.academic_confidence)
        recent = s.interventions_received[-3:] if len(s.interventions_received) >= 3 else []
        if len(recent) == 3 and action != 0:
            base -= 0.20
        return float(np.clip(base, 0.0, 0.95))

    def _apply_intervention(self, action: int, responded: bool, s: Student):
        if not responded:
            return
        impacts = {
            1: (0.03, {'social_isolation': -0.02}),
            2: (0.04, {'assignments_missing': -1}),
            3: (0.06, {'academic_confidence': 0.05, 'gpa': 0.05}),
            4: (0.08, {'social_isolation': -0.06, 'financial_stress': -0.03}),
            5: (0.10, {'financial_stress': -0.12}),
            6: (0.05, {'attendance_rate': 0.04}),
            7: (0.04, {'academic_confidence': 0.03, 'social_isolation': -0.03}),
        }
        if action in impacts:
            impact, attrs = impacts[action]
            s.engagement_score = float(np.clip(s.engagement_score + impact, 0, 1))
            s.dropout_risk = float(np.clip(s.dropout_risk - impact * 0.8, 0.01, 0.99))
            for attr, delta in attrs.items():
                if attr == 'assignments_missing':
                    s.assignments_missing = max(0, s.assignments_missing + delta)
                else:
                    val = getattr(s, attr)
                    setattr(s, attr, float(np.clip(val + delta, 0, 1 if attr != 'gpa' else 4.0)))

    def _natural_drift(self, s: Student):
        noise = self.rng.normal(0, 0.01)
        midterm = 0.02 if 6 <= self.week <= 8 else 0.0
        risk_delta = 0.005 * s.financial_stress + midterm + noise
        if s.lms_logins_last_week < 2: risk_delta += 0.015
        if s.assignments_missing > 2: risk_delta += 0.01
        s.dropout_risk = float(np.clip(s.dropout_risk + risk_delta, 0.01, 0.99))
        s.engagement_score = float(np.clip(
            s.engagement_score - 0.003 * s.financial_stress + noise * 0.5, 0.01, 0.99))
        s.lms_logins_last_week = max(0, int(self.rng.poisson(max(0.1, s.engagement_score * 6))))
        if s.attendance_rate < 0.6:
            s.assignments_missing = min(5, s.assignments_missing + 1)

    def _check_dropout(self, s: Student) -> bool:
        if s.dropout_risk > 0.72: return bool(self.rng.random() < 0.28)
        elif s.dropout_risk > 0.52: return bool(self.rng.random() < 0.10)
        elif s.dropout_risk > 0.35: return bool(self.rng.random() < 0.04)
        return False

    def _compute_reward(self, action, s, prev_risk, prev_engagement, dropped) -> float:
        W = REWARD_WEIGHTS
        r = 0.0
        r += W["risk_reduction"] * (prev_risk - s.dropout_risk)
        r += W["engagement_delta"] * (s.engagement_score - prev_engagement)
        r += W["grade_improvement"] * max(0, s.gpa - 2.4) * 0.1
        r += W["cost_penalty"][action]
        recent = s.interventions_received[-4:] if len(s.interventions_received) >= 4 else []
        if len(recent) == 4 and len(set(recent)) <= 2:
            r += W["over_intervention"]
        r += W["dropout_penalty"] if dropped else (W["retention_bonus"] if s.weeks_enrolled >= self.max_weeks else 0)
        return float(r)

    def generate_population(self, n: int) -> List[Student]:
        return [self._generate_student() for _ in range(n)]
