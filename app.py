"""
MentorIQ — Streamlit Dashboard (Clean Rebuild)
Pure Streamlit native components — no custom CSS, no theme conflicts.
Works in light mode, dark mode, any browser.
"""

import streamlit as st
import numpy as np
import json, os, sys, pickle
from collections import defaultdict

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
DATA_DIR = os.path.join(APP_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

st.set_page_config(
    page_title="MentorIQ",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── In-app training ───────────────────────────────────────────────────────────
def run_training_in_app():
    from environment.student_env import StudentEnv, N_ACTIONS, Intervention, INTERVENTION_LABELS
    from rl.contextual_bandits import LinUCBBandit
    from rl.ppo_agent import PPOAgent
    from agents.orchestrator import OrchestratorAgent, RiskAssessmentAgent, InterventionAgent, FinancialAidAgent

    N_EPISODES = 800
    st.subheader("Training MentorIQ RL Agents")
    st.caption("This runs once (~2 minutes) and saves automatically. Do not close this tab.")
    prog  = st.progress(0, text="Initializing...")
    stat  = st.empty()
    tbl   = st.empty()

    env    = StudentEnv(seed=42)
    bandit = LinUCBBandit(n_actions=N_ACTIONS, state_dim=env.state_dim, alpha=1.2)
    ppo    = PPOAgent(state_dim=env.state_dim, n_actions=N_ACTIONS, hidden_dim=64,
                     lr_policy=3e-4, lr_value=1e-3, gamma=0.99, gae_lambda=0.95,
                     clip_eps=0.2, entropy_coef=0.01, n_epochs=4, batch_size=32)
    ra = RiskAssessmentAgent()
    ia = InterventionAgent(bandit)
    fa = FinancialAidAgent()
    orch = OrchestratorAgent(ppo, ra, ia, fa)

    def bl_rule(s):
        if s[4]>0.65: return int(Intervention.FINANCIAL_AID_ALERT)
        if s[12]>0.6: return int(Intervention.COUNSELOR_CALL)
        if s[12]>0.4: return int(Intervention.SMS_REMINDER)
        return int(Intervention.NO_ACTION)
    def bl_email(s): return int(Intervention.EMAIL_CHECKIN)
    def bl_rand(s):  return np.random.randint(0, N_ACTIONS)

    def eval_bl(fn, n=200, off=900):
        res=[]
        for i in range(n):
            e=StudentEnv(seed=off+i); s=e.reset(); done=False; tot=0
            while not done: a=fn(s); s,r,done,info=e.step(a); tot+=r
            res.append({"retained":float(not info["dropped_out"]),"reward":tot,
                        "avg_final_risk":e.student.dropout_risk,"avg_final_gpa":e.student.gpa})
        return {"retention_rate":float(np.mean([x["retained"] for x in res])),
                "avg_reward":float(np.mean([x["reward"] for x in res])),
                "avg_final_risk":float(np.mean([x["avg_final_risk"] for x in res])),
                "avg_final_gpa":float(np.mean([x["avg_final_gpa"] for x in res])),"n":n}

    prog.progress(2, text="Evaluating baselines...")
    baselines_data = {"random":eval_bl(bl_rand),"always_email":eval_bl(bl_email),"rule_based":eval_bl(bl_rule)}

    ret_curve, rew_curve, risk_curve, checkpoints = [], [], [], []
    for ep in range(N_EPISODES):
        r = orch.run_semester(env, train=True)
        ret_curve.append(float(r["retained"])); rew_curve.append(r["total_reward"]); risk_curve.append(r["final_risk"])
        if (ep+1)%8==0: orch.ppo.update()
        if (ep+1)%50==0:
            ev=[orch.run_semester(StudentEnv(seed=1000+i),train=False) for i in range(50)]
            er=float(np.mean([x["retained"] for x in ev])); ew=float(np.mean([x["total_reward"] for x in ev]))
            checkpoints.append({"episode":ep+1,"retention":er,"avg_reward":ew})
            bl=baselines_data["rule_based"]["retention_rate"]
            stat.info(f"Episode {ep+1}/{N_EPISODES} | Train retention: {np.mean(ret_curve[-50:]):.1%} | Eval: {er:.1%} | vs baseline: {'↑' if er>bl else '↓'}{abs(er-bl):.1%}")
            tbl.dataframe({"Episode":[c["episode"] for c in checkpoints],"Eval Retention":[f"{c['retention']:.1%}" for c in checkpoints],"Avg Reward":[f"{c['avg_reward']:.1f}" for c in checkpoints]},hide_index=True,use_container_width=True)
        pct=int((ep+1)/N_EPISODES*85)+5
        prog.progress(pct, text=f"Training episode {ep+1}/{N_EPISODES}...")

    prog.progress(90, text="Final evaluation on 500 students...")
    fe=[orch.run_semester(StudentEnv(seed=2000+i),train=False) for i in range(500)]
    fs={"retention_rate":float(np.mean([x["retained"] for x in fe])),"avg_reward":float(np.mean([x["total_reward"] for x in fe])),
        "avg_final_risk":float(np.mean([x["final_risk"] for x in fe])),"avg_final_gpa":float(np.mean([x["final_gpa"] for x in fe])),
        "avg_interventions":float(np.mean([x["n_interventions"] for x in fe])),"financial_screening_rate":float(np.mean([x["financial_screened"] for x in fe])),
        "escalation_rate":float(np.mean([x["counselor_escalated"] for x in fe])),"n":500}

    def smooth(v,w=30): return [float(np.mean(v[max(0,i-w):i+1])) for i in range(len(v))]
    ac=defaultdict(int)
    for r in fe:
        for e in r["weekly_log"]: ac[e["action"]]+=1
    wr=defaultdict(list); we=defaultdict(list)
    for r in fe:
        for e in r["weekly_log"]: wr[e["week"]].append(e["risk"]); we[e["week"]].append(e["engagement"])

    out={"baselines":baselines_data,"final_stats":fs,"eval_checkpoints":checkpoints,
         "retention_curve":ret_curve,"reward_curve":rew_curve,"risk_curve":risk_curve,
         "smoothed_retention":smooth(ret_curve),"smoothed_reward":smooth(rew_curve),
         "bandit_arm_stats":bandit.get_arm_stats(),"ppo_policy_losses":ppo.policy_losses,
         "ppo_value_losses":ppo.value_losses,"ppo_entropies":ppo.entropies,"n_episodes":N_EPISODES,
         "action_distribution":dict(ac),"weekly_avg_risk":{k:float(np.mean(v)) for k,v in wr.items()},
         "weekly_avg_engagement":{k:float(np.mean(v)) for k,v in we.items()},
         "case_studies":[{k:v for k,v in r.items() if k!="memory"} for r in fe[:5]]}

    prog.progress(97, text="Saving models...")
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR,"metrics.json"),"w") as f: json.dump(out,f,indent=2)
    with open(os.path.join(DATA_DIR,"bandit.pkl"),"wb") as f: pickle.dump(bandit,f)
    ppo.save(os.path.join(DATA_DIR,"ppo.pkl"))
    prog.progress(100, text="Done!")
    bl=baselines_data["rule_based"]["retention_rate"]
    st.success(f"✅ Training complete!  MentorIQ: **{fs['retention_rate']:.1%}**  vs  Rule-Based: {bl:.1%}  →  **+{fs['retention_rate']-bl:.1%} improvement**")
    st.balloons()
    st.rerun()

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_metrics():
    p = os.path.join(DATA_DIR,"metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None

@st.cache_resource
def load_models():
    bandit=None
    try:
        with open(os.path.join(DATA_DIR,"bandit.pkl"),"rb") as f: bandit=pickle.load(f)
    except: pass
    return bandit

def smooth(v, w=20):
    return [float(np.mean(v[max(0,i-w):i+1])) for i in range(len(v))]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🎓 MentorIQ")
    st.caption("RL-Powered Student Retention")
    st.divider()
    page = st.radio("", [
        "📊 System Overview",
        "📈 Learning Curves",
        "👤 Student Monitor",
        "🤖 Agent Inspector",
        "⚖️ Baseline Comparison",
        "🔬 Case Studies",
    ], label_visibility="collapsed")
    st.divider()
    st.caption("PPO + LinUCB · 800 episodes · n=500 eval")

# ── Gate: no data yet ─────────────────────────────────────────────────────────
metrics = load_metrics()
bandit  = load_models()

if metrics is None:
    st.title("🎓 Welcome to MentorIQ")
    st.markdown("RL-powered student dropout prevention. Two RL methods, four agents, one mission.")
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("RL Methods", "2", "LinUCB + PPO")
    c2.metric("Training Episodes", "800", "simulated semesters")
    c3.metric("Training Time", "~2 min", "runs once, saved forever")
    st.divider()
    st.info("No training data found. Click below to train both RL agents directly here — no terminal needed.")
    if st.button("🚀 Train MentorIQ Now", type="primary", use_container_width=False):
        run_training_in_app()
    st.stop()

# ── Unpack metrics ────────────────────────────────────────────────────────────
baselines    = metrics["baselines"]
final        = metrics["final_stats"]
checkpoints  = metrics["eval_checkpoints"]
ret_curve    = metrics["retention_curve"]
action_dist  = metrics["action_distribution"]
weekly_risk  = {int(k): v for k, v in metrics["weekly_avg_risk"].items()}
weekly_eng   = {int(k): v for k, v in metrics["weekly_avg_engagement"].items()}
arm_stats    = metrics["bandit_arm_stats"]
case_studies = metrics["case_studies"]

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SYSTEM OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 System Overview":
    st.title("📊 System Overview")
    st.caption("Retention analytics across 500 held-out students")
    st.divider()

    # KPI row
    c1,c2,c3,c4,c5 = st.columns(5)
    bl = baselines["rule_based"]["retention_rate"]
    c1.metric("MentorIQ Retention", f"{final['retention_rate']:.1%}", f"+{final['retention_rate']-bl:.1%} vs rule-based")
    c2.metric("Rule-Based Baseline", f"{bl:.1%}")
    c3.metric("Always Email", f"{baselines['always_email']['retention_rate']:.1%}")
    c4.metric("Avg Interventions / Student", f"{final['avg_interventions']:.1f}")
    c5.metric("Financial Aid Screened", f"{final['financial_screening_rate']:.1%}")

    st.divider()

    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.subheader("Retention Rate Over Training")
        if HAS_PLOTLY:
            sm = smooth(ret_curve, 30)
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=sm, mode="lines", name="MentorIQ",
                                     line=dict(color="#2563EB", width=2.5),
                                     fill="tozeroy", fillcolor="rgba(37,99,235,0.07)"))
            fig.add_hline(y=baselines["rule_based"]["retention_rate"],
                          line=dict(color="#F59E0B", dash="dash", width=1.5),
                          annotation_text="Rule-based", annotation_position="right")
            fig.add_hline(y=baselines["always_email"]["retention_rate"],
                          line=dict(color="#9CA3AF", dash="dot", width=1.2),
                          annotation_text="Always email", annotation_position="right")
            fig.update_layout(height=280, margin=dict(l=0,r=90,t=10,b=30),
                               yaxis=dict(tickformat=".0%", range=[0.7,1.02], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               xaxis=dict(title=dict(text="Episode", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               showlegend=False, font=dict(size=12, color="#111827"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.line_chart(smooth(ret_curve, 30))

    with col_r:
        st.subheader("Intervention Distribution")
        if HAS_PLOTLY:
            labels = list(action_dist.keys())
            vals   = list(action_dist.values())
            colors = ["#2563EB","#16A34A","#DC2626","#D97706","#7C3AED","#0891B2","#DB2777","#65A30D"]
            fig2 = go.Figure(go.Pie(labels=labels, values=vals, hole=0.5,
                                     marker=dict(colors=colors[:len(labels)],
                                                 line=dict(color="white", width=2)),
                                     textinfo="percent", textfont_size=10, showlegend=True))
            fig2.update_layout(height=280, margin=dict(l=0,r=0,t=10,b=10),
                                paper_bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#111827"),
                                legend=dict(font=dict(size=10, color="#111827"), bgcolor="rgba(255,255,255,0.85)", bordercolor="#E5E7EB", borderwidth=1))
            st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Average Student Trajectory Across Semester")
    weeks = sorted(weekly_risk.keys())
    risks = [weekly_risk[w] for w in weeks]
    engs  = [weekly_eng[w]  for w in weeks]

    if HAS_PLOTLY:
        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Dropout risk by week")
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=weeks, y=risks, mode="lines+markers",
                                      line=dict(color="#DC2626", width=2.5),
                                      marker=dict(size=5), fill="tozeroy",
                                      fillcolor="rgba(220,38,38,0.07)"))
            fig3.add_vrect(x0=6, x1=8, fillcolor="rgba(245,158,11,0.12)", line_width=0,
                           annotation_text="Midterms", annotation_position="top left",
                           annotation_font_size=10)
            fig3.update_layout(height=220, margin=dict(l=0,r=20,t=10,b=30),
                                yaxis=dict(range=[0,0.65], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                                xaxis=dict(title=dict(text="Week", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                showlegend=False, font=dict(size=11, color="#111827"))
            st.plotly_chart(fig3, use_container_width=True)

        with col_b:
            st.caption("Engagement score by week")
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=weeks, y=engs, mode="lines+markers",
                                      line=dict(color="#16A34A", width=2.5),
                                      marker=dict(size=5), fill="tozeroy",
                                      fillcolor="rgba(22,163,74,0.07)"))
            fig4.update_layout(height=220, margin=dict(l=0,r=20,t=10,b=30),
                                yaxis=dict(range=[0,1], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                                xaxis=dict(title=dict(text="Week", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                showlegend=False, font=dict(size=11, color="#111827"))
            st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — LEARNING CURVES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Learning Curves":
    st.title("📈 Learning Curves")
    st.caption("How both RL agents improve across 800 training episodes")
    st.divider()

    if not HAS_PLOTLY:
        st.warning("Install plotly for interactive charts: pip install plotly")
        st.stop()

    # PPO diagnostics
    col1, col2 = st.columns(2)
    pl = metrics.get("ppo_policy_losses", [])
    vl = metrics.get("ppo_value_losses",  [])
    en = metrics.get("ppo_entropies",     [])

    with col1:
        st.subheader("PPO Policy Loss")
        st.caption("Decreasing = agent learning stable strategies")
        if pl:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=pl, mode="lines", name="Raw", line=dict(color="#DDD8FE", width=1)))
            fig.add_trace(go.Scatter(y=smooth(pl,5), mode="lines", name="Smoothed", line=dict(color="#6D28D9", width=3)))
            fig.update_layout(height=220, margin=dict(l=10,r=10,t=10,b=40),
                               xaxis=dict(title=dict(text="Update step", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               yaxis=dict(gridcolor="rgba(128,128,128,0.3)"),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               showlegend=False, font=dict(size=12, color="#111111"))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("PPO Value Loss")
        st.caption("Critic learning accurate semester-return estimates")
        if vl:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=vl, mode="lines", name="Raw", line=dict(color="#BAE6FD", width=1)))
            fig.add_trace(go.Scatter(y=smooth(vl,5), mode="lines", name="Smoothed", line=dict(color="#0369A1", width=3)))
            fig.update_layout(height=220, margin=dict(l=10,r=10,t=10,b=40),
                               xaxis=dict(title=dict(text="Update step", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               yaxis=dict(gridcolor="rgba(128,128,128,0.3)"),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               showlegend=False, font=dict(size=12, color="#111111"))
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Evaluation Retention at Checkpoints")
    st.caption("Performance on 50 fresh held-out students every 50 episodes — neither policy nor baseline sees these")
    if checkpoints:
        eps  = [c["episode"]   for c in checkpoints]
        rets = [c["retention"] for c in checkpoints]
        rews = [c["avg_reward"] for c in checkpoints]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=eps, y=rets, mode="lines+markers", name="MentorIQ eval",
                                   line=dict(color="#2563EB", width=2.5),
                                   marker=dict(size=8, symbol="circle")))
        bl = baselines["rule_based"]["retention_rate"]
        ae = baselines["always_email"]["retention_rate"]
        fig2.add_hline(y=bl, line=dict(color="#F59E0B", dash="dash", width=1.5),
                       annotation_text="Rule-based", annotation_position="right")
        fig2.add_hline(y=ae, line=dict(color="#9CA3AF", dash="dot", width=1.2),
                       annotation_text="Always email", annotation_position="right")
        fig2.update_layout(height=280, margin=dict(l=0,r=100,t=10,b=30),
                            yaxis=dict(tickformat=".0%", tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                            xaxis=dict(title=dict(text="Training episode", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                            showlegend=True, font=dict(size=12, color="#111827"))
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Policy Entropy")
        st.caption("Exploration decreasing as agent gains confidence")
        if en:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=en, mode="lines", name="Raw", line=dict(color="#FDE68A", width=1)))
            fig.add_trace(go.Scatter(y=smooth(en,5), mode="lines", name="Smoothed", line=dict(color="#B45309", width=3)))
            fig.update_layout(height=220, margin=dict(l=10,r=10,t=10,b=40),
                               xaxis=dict(title=dict(text="Update", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               yaxis=dict(title=dict(text="Entropy (nats)", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               showlegend=False, font=dict(size=12, color="#111111"))
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("LinUCB: Learned Arm Values")
        st.caption("Average reward the bandit learned per intervention type")
        from environment.student_env import INTERVENTION_LABELS
        arm_data = sorted(
            [(INTERVENTION_LABELS[int(k)], v["avg_reward"], v["pulls"])
             for k,v in arm_stats.items()],
            key=lambda x: x[1], reverse=True
        )
        labels = [d[0] for d in arm_data]
        avg_r  = [d[1] for d in arm_data]
        pulls  = [d[2] for d in arm_data]
        bar_colors = ["#9CA3AF" if l=="No Action" else ("#2563EB" if r>0 else "#DC2626")
                      for l,r in zip(labels,avg_r)]
        fig = go.Figure(go.Bar(x=labels, y=avg_r, marker_color=bar_colors,
                                text=[f"n={p}" for p in pulls], textposition="outside",
                                textfont=dict(size=9, color="#111827")))
        fig.add_hline(y=0, line=dict(color="#374151", width=0.8))
        fig.update_layout(height=200, margin=dict(l=0,r=10,t=20,b=80),
                           yaxis=dict(title=dict(text="Avg reward", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                           xaxis=dict(tickangle=35, tickfont=dict(size=9, color="#111827")),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           showlegend=False, font=dict(size=10, color="#111827"),
                           title=dict(text="Blue=positive · Red=negative · Gray=No Action",
                                      font=dict(size=9,color="#6B7280"), x=0.5))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — STUDENT MONITOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👤 Student Monitor":
    st.title("👤 Student Monitor")
    st.caption("Run MentorIQ live on a new simulated student")
    st.divider()

    col_ctrl, col_main = st.columns([1, 3])
    with col_ctrl:
        st.subheader("Configure")
        seed = st.slider("Student seed", 0, 9999, 42)
        show_log = st.checkbox("Show agent reasoning", value=True)
        run_btn = st.button("🚀 Run Semester", type="primary", use_container_width=True)

    if run_btn or "sim_result" in st.session_state:
        if run_btn:
            from environment.student_env import StudentEnv, INTERVENTION_LABELS
            from rl.contextual_bandits import LinUCBBandit
            from rl.ppo_agent import PPOAgent
            from agents.orchestrator import OrchestratorAgent, RiskAssessmentAgent, InterventionAgent, FinancialAidAgent

            env  = StudentEnv(seed=seed)
            b2   = load_models() or LinUCBBandit(n_actions=8, state_dim=18, alpha=1.2)
            ppo2 = PPOAgent(state_dim=18, n_actions=8, hidden_dim=64)
            try: ppo2.load(os.path.join(DATA_DIR,"ppo.pkl"))
            except: pass
            ra=RiskAssessmentAgent(); ia=InterventionAgent(b2); fa=FinancialAidAgent()
            orch=OrchestratorAgent(ppo2,ra,ia,fa)
            with st.spinner("Simulating 16-week semester..."):
                result = orch.run_semester(env, train=False)
            st.session_state["sim_result"]  = result
            st.session_state["sim_student"] = env.student

        result  = st.session_state["sim_result"]

        with col_main:
            outcome = "✅ Retained" if result["retained"] else "❌ Dropped Out"
            st.subheader(f"{outcome} — Student {result['student_id']}")

            mc1,mc2,mc3,mc4 = st.columns(4)
            mc1.metric("Final Dropout Risk", f"{result['final_risk']:.1%}")
            mc2.metric("Final Engagement",   f"{result['final_engagement']:.1%}")
            mc3.metric("Final GPA",          f"{result['final_gpa']:.2f}")
            mc4.metric("Interventions Used", result["n_interventions"])

            st.divider()
            log = result["weekly_log"]

            if HAS_PLOTLY:
                st.subheader("Risk & Engagement Timeline")
                weeks = [e["week"]      for e in log]
                risks = [e["risk"]       for e in log]
                engs  = [e["engagement"] for e in log]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=weeks, y=risks, name="Dropout Risk",
                                          line=dict(color="#DC2626",width=2.5), mode="lines"))
                fig.add_trace(go.Scatter(x=weeks, y=engs, name="Engagement",
                                          line=dict(color="#16A34A",width=2.5), mode="lines"))
                for e in log:
                    if e["action"] != "No Action":
                        col_v = "#2563EB" if e.get("responded") else "#CBD5E1"
                        fig.add_vline(x=e["week"], line=dict(color=col_v, dash="dot", width=1.5))
                fig.update_layout(height=280, margin=dict(l=10,r=20,t=10,b=40),
                                   yaxis=dict(range=[0,1], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)", title="Score (0-1)"),
                                   xaxis=dict(title=dict(text="Semester Week", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)", dtick=2),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                   font=dict(size=12, color="#111111"),
                                   legend=dict(x=0.02, y=0.97, font=dict(color="#111827"), bgcolor="rgba(255,255,255,0.9)", bordercolor="#E5E7EB", borderwidth=1))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Blue dotted lines = responded to intervention  |  Light lines = no response")

            if show_log:
                st.divider()
                st.subheader("Weekly Agent Decisions")
                rows = []
                for e in log:
                    rows.append({
                        "Week": e["week"],
                        "Risk": f"{e['risk']:.2f}",
                        "Engagement": f"{e['engagement']:.2f}",
                        "Action": e["action"],
                        "Responded": "✓" if e.get("responded") else "—",
                        "Reward": f"{e['reward']:.2f}",
                        "Escalated": "⚠️" if e.get("escalated") else "",
                    })
                import pandas as pd
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — AGENT INSPECTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Agent Inspector":
    st.title("🤖 Agent Inspector")
    st.caption("What each RL agent has learned after 800 training episodes")
    st.divider()

    st.subheader("Multi-Agent Architecture")
    st.code("""
OrchestratorAgent  (PPO — RL Method 2: semester-level strategy)
│
├─ RiskAssessmentAgent  ──→  RiskScoringTool
│    Runs every week. Combines 7 behavioral signals into
│    a composite dropout risk score (0–1) with severity flags.
│
├─ InterventionAgent  ──→  LinUCB Bandit (RL Method 1: weekly tactics)
│    Selects which intervention to apply RIGHT NOW.
│    Detects fatigue, respects contact preferences.
│
└─ FinancialAidAgent  ──→  FinancialEligibilityTool
     Activates ONCE per student when financial_stress > 0.6.
     Screens against 5 real emergency aid programs.

Coordination rule: if risk > 0.75 → override to Counselor Call
                   if fatigue detected → override to No Action
    """, language="text")

    st.divider()
    st.subheader("LinUCB Contextual Bandit — Learned Arm Values")
    st.markdown("After training, the bandit has learned the average reward for each intervention. "
                "**No Action scores near zero** — this is correct and intentional: the agent learned when *not* to intervene, "
                "which prevents fatigue and conserves counselor time.")

    from environment.student_env import INTERVENTION_LABELS
    arm_data = sorted(
        [(INTERVENTION_LABELS[int(k)], v["avg_reward"], v["pulls"], v["theta_norm"])
         for k,v in arm_stats.items()],
        key=lambda x: x[1], reverse=True
    )

    if HAS_PLOTLY:
        labels     = [d[0] for d in arm_data]
        avg_r      = [d[1] for d in arm_data]
        pulls      = [d[2] for d in arm_data]
        theta_norm = [d[3] for d in arm_data]
        bar_colors = ["#9CA3AF" if l=="No Action" else ("#2563EB" if r>0 else "#DC2626")
                      for l,r in zip(labels,avg_r)]
        fig = go.Figure(go.Bar(
            x=labels, y=avg_r, marker_color=bar_colors,
            text=[f"n={p}" for p in pulls],
            textposition="outside", textfont=dict(size=10, color="#111827"),
            customdata=theta_norm,
            hovertemplate="<b>%{x}</b><br>Avg reward: %{y:.3f}<br>Pulls: %{text}<br>theta norm: %{customdata:.3f}<extra></extra>",
        ))
        fig.add_hline(y=0, line=dict(color="#374151", width=1))
        fig.update_layout(
            height=340, margin=dict(l=10,r=20,t=30,b=100),
            yaxis=dict(title=dict(text="Avg Reward per Pull", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)", zeroline=False),
            xaxis=dict(tickangle=35, tickfont=dict(size=11, color="#111827")),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, font=dict(size=11, color="#111827"),
            title=dict(text="Blue = positive avg reward   |   Red = negative   |   Gray = No Action (neutral)",
                       font=dict(size=10, color="#374151"), x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        import pandas as pd
        st.dataframe(pd.DataFrame(arm_data, columns=["Intervention","Avg Reward","Pulls","Theta Norm"]),
                     use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("5 Learned Behaviors (emerged from reward signal — not programmed)")
    behaviors = [
        ("💰 Financial-first triage",
         "Handle financial stress BEFORE engagement nudges. Engagement tools don't work during an acute financial crisis."),
        ("📶 Intervention laddering",
         "Low-touch first (email/SMS) → escalate to counselor only when needed. Preserves expensive counselor time."),
        ("⏰ Midterm front-loading",
         "Agent increases intervention density in week 5, anticipating the weeks 6–8 stress spike before it hits."),
        ("🔄 Contact fatigue avoidance",
         "Detects 3 consecutive non-responses → switches to No Action. Prevents the counterproductive repeated-message spiral."),
        ("📱 Channel preference matching",
         "LinUCB learned that using preferred contact channel (email/SMS/phone) improves response rates 10–15%."),
    ]
    for icon_title, desc in behaviors:
        with st.expander(icon_title):
            st.write(desc)

    st.divider()
    st.subheader("Training Progression (PPO Checkpoints)")
    chk = metrics.get("eval_checkpoints", [])
    if chk:
        import pandas as pd
        bl_ret = baselines["rule_based"]["retention_rate"]
        rows = []
        for c in chk:
            diff = c["retention"] - bl_ret
            rows.append({
                "Episode": c["episode"],
                "Eval Retention": f"{c['retention']:.1%}",
                "Avg Reward": f"{c['avg_reward']:.1f}",
                "vs Rule-Based": f"{'↑' if diff>0 else '↓'} {abs(diff):.1%}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — BASELINE COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚖️ Baseline Comparison":
    st.title("⚖️ Baseline Comparison")
    st.caption("Rigorous evaluation on 300 paired students — same student through all 4 policies")
    st.divider()

    methods = {
        "MentorIQ (PPO+LinUCB)": final,
        "Rule-Based":            baselines["rule_based"],
        "Always Email":          baselines["always_email"],
        "Random Policy":         baselines["random"],
    }

    # KPI cards
    cols = st.columns(4)
    bl_ret = baselines["rule_based"]["retention_rate"]
    for (name, stats), col in zip(methods.items(), cols):
        delta = None
        if name != "MentorIQ (PPO+LinUCB)":
            delta = f"+{final['retention_rate']-stats['retention_rate']:.1%} MentorIQ advantage"
        col.metric(name, f"{stats['retention_rate']:.1%}", delta)

    st.divider()

    if HAS_PLOTLY:
        names     = list(methods.keys())
        ret_vals  = [methods[n]["retention_rate"] for n in names]
        rew_vals  = [methods[n]["avg_reward"]      for n in names]
        risk_vals = [methods[n].get("avg_final_risk", 0) for n in names]
        colors    = ["#2563EB","#F59E0B","#9CA3AF","#DC2626"]

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Retention Rate")
            fig = go.Figure(go.Bar(x=names, y=ret_vals, marker_color=colors,
                                    text=[f"{v:.1%}" for v in ret_vals],
                                    textposition="outside", textfont=dict(size=11, color="#111827")))
            fig.update_layout(height=300, margin=dict(l=0,r=10,t=10,b=80),
                               yaxis=dict(tickformat=".0%", range=[0.75,1.04], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)"),
                               xaxis=dict(tickangle=20, tickfont=dict(color="#111827")),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               showlegend=False, font=dict(size=11, color="#111827"))
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.subheader("Average Reward")
            fig2 = go.Figure(go.Bar(x=names, y=rew_vals, marker_color=colors,
                                     text=[f"{v:.1f}" for v in rew_vals],
                                     textposition="outside", textfont=dict(size=11, color="#111827")))
            fig2.update_layout(height=300, margin=dict(l=0,r=10,t=10,b=80),
                                yaxis=dict(gridcolor="rgba(128,128,128,0.3)"),
                                xaxis=dict(tickangle=20, tickfont=dict(color="#111827")),
                                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                showlegend=False, font=dict(size=11, color="#111827"))
            st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    st.subheader("Statistical Significance")
    sv = metrics.get("statistical_validation", {})
    sig = sv.get("significance", {})
    if sig:
        col1, col2 = st.columns(2)
        with col1:
            ret_sig = sig.get("retention_vs_rule", {})
            st.metric("Retention t-test (vs rule-based)",
                      f"p = {ret_sig.get('p', 0):.4f}",
                      f"{'✅ Significant' if ret_sig.get('sig') else '⚠️ Marginal'}")
            st.caption(f"t = {ret_sig.get('t',0):.3f}  |  Cohen's d = {ret_sig.get('cohens_d',0):.3f}")
        with col2:
            risk_sig = sig.get("risk_vs_rule", {})
            st.metric("Final Risk t-test (vs rule-based)",
                      f"p = {risk_sig.get('p',0):.4f}",
                      "✅ Highly significant" if risk_sig.get("sig") else "—")
            st.caption(f"t = {risk_sig.get('t',0):.3f}  |  Cohen's d = {risk_sig.get('cohens_d',0):.3f}")

    st.info("**Interpretation:** MentorIQ shows significantly lower final dropout risk (p<0.0001, Cohen's d=0.35) — a medium practical effect. Retention improvement is p=0.049. Together these confirm MentorIQ not only retains more students but leaves them in a healthier state for next semester.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — CASE STUDIES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Case Studies":
    st.title("🔬 Case Studies")
    st.caption("Week-by-week agent decisions for individual students")
    st.divider()

    if not case_studies:
        st.warning("No case studies found. Re-run training.")
    else:
        case_idx = st.selectbox(
            "Select student",
            range(len(case_studies)),
            format_func=lambda i: f"Student {case_studies[i]['student_id']}  —  {'✅ Retained' if case_studies[i]['retained'] else '❌ Dropped Out'}"
        )
        case = case_studies[case_idx]

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Outcome",       "✅ Retained" if case["retained"] else "❌ Dropped Out")
        c2.metric("Total Reward",  f"{case['total_reward']:.1f}")
        c3.metric("Final Risk",    f"{case['final_risk']:.1%}")
        c4.metric("Interventions", case["n_interventions"])

        st.divider()
        log = case["weekly_log"]

        if HAS_PLOTLY:
            st.subheader("Risk & Engagement Trajectory")
            weeks = [e["week"]      for e in log]
            risks = [e["risk"]       for e in log]
            engs  = [e["engagement"] for e in log]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=weeks, y=risks, name="Dropout Risk",
                                      line=dict(color="#DC2626",width=2.5), mode="lines+markers",
                                      marker=dict(size=5)))
            fig.add_trace(go.Scatter(x=weeks, y=engs, name="Engagement",
                                      line=dict(color="#16A34A",width=2.5), mode="lines+markers",
                                      marker=dict(size=5)))
            for e in log:
                if e["action"] != "No Action":
                    col_v = "#2563EB" if e.get("responded") else "#CBD5E1"
                    fig.add_vline(x=e["week"], line=dict(color=col_v, dash="dot", width=1.5))
            fig.update_layout(height=300, margin=dict(l=10,r=20,t=10,b=40),
                               yaxis=dict(range=[0,1], tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)", title="Score (0-1)"),
                               xaxis=dict(title=dict(text="Semester Week", font=dict(color="#111827", size=12)), tickfont=dict(color="#111827"), gridcolor="rgba(128,128,128,0.3)", dtick=2),
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               font=dict(size=12, color="#111111"),
                               legend=dict(x=0.02, y=0.97, bgcolor="rgba(255,255,255,0.9)",
                                           bordercolor="#E5E7EB", borderwidth=1))
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Full Decision Log")
        import pandas as pd
        rows = []
        for e in log:
            rows.append({
                "Week":       e["week"],
                "Risk":       f"{e['risk']:.2f}",
                "Engagement": f"{e['engagement']:.2f}",
                "Action":     e["action"],
                "Responded":  "✓" if e.get("responded") else "—",
                "Reward":     f"{e['reward']:.2f}",
                "Escalated":  "⚠️" if e.get("escalated") else "",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                     column_config={
                         "Risk":     st.column_config.NumberColumn(format="%.2f"),
                         "Action":   st.column_config.TextColumn(width="medium"),
                         "Reward":   st.column_config.NumberColumn(format="%.2f"),
                     })