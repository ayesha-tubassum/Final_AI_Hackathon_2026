"""Sahulat AI - protected fintech fraud intelligence workspace."""
import datetime
import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.auth import authenticate, create_user, get_user, init_auth_db, update_profile, validate_registration
from src.database import get_all_predictions, get_prediction_count, init_db, save_prediction
from src.predict import predict_fraud
from src.preprocess import PAYMENT_METHODS, load_data

CSV_PATH = os.path.join(BASE_DIR, "data", "payments.csv")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")

st.set_page_config(page_title="Sahulat AI | Fraud Intelligence", page_icon="S", layout="wide", initial_sidebar_state="expanded")

def apply_theme():
    """Apply one light-mode-safe theme to authentication and workspace views."""
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root{--forest:#123C32;--deep:#0B2923;--mint:#B8E4D3;--wash:#EAF5EF;--accent:#0F766E;--muted:#4B635A;--line:#D1D5DB;--ink:#1F2937;--placeholder:#6B7280}
.stApp{background:#EAF5EF!important;color:var(--ink)!important;font-family:'DM Sans',sans-serif;font-size:16px}
.block-container{max-width:1480px;padding:2rem 3rem 4rem}
[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--forest)!important;letter-spacing:-.03em}p,li,span,label,div{font-size:16px}
[data-testid="stSidebar"]{background:var(--deep);border-right:0}
[data-testid="stSidebar"] *{color:#DCEDE5!important}
[data-testid="stSidebar"] .stButton>button{background:transparent;border:0;color:#B6CCC3!important;text-align:left;justify-content:flex-start;box-shadow:none}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(184,228,211,.12);color:#fff!important}
.brand{padding:1rem .4rem 2.2rem}.brand-name{color:#fff;font:800 1.35rem 'Manrope';letter-spacing:-.04em}
.brand-mark{display:inline-flex;width:34px;height:34px;align-items:center;justify-content:center;background:var(--mint);color:var(--deep);border-radius:11px;margin-right:9px;font-weight:800}
.eyebrow{color:#0F5F58;font-size:.8rem;font-weight:800;text-transform:uppercase;letter-spacing:.15em}
.hero{background:var(--deep);border-radius:24px;padding:2rem 2.25rem;color:#fff;position:relative;overflow:hidden;box-shadow:0 18px 42px rgba(18,60,50,.15);animation:rise .55s ease both}
.hero:after{content:'';position:absolute;width:280px;height:280px;border-radius:50%;right:-80px;top:-130px;background:rgba(184,228,211,.16)}
.hero h1{color:#fff!important;font-size:clamp(2rem,4vw,3rem);margin:.4rem 0 .7rem}.hero p{color:#B8CEC5;max-width:680px;margin:0;font-size:1.02rem}
.topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:1.25rem}
.pill{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:999px;background:#fff;padding:.45rem .8rem;color:var(--ink);font-size:.85rem}
.card,.auth-card{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.25rem;box-shadow:0 10px 30px rgba(18,60,50,.06);animation:rise .45s ease both}
.card:hover{transform:translateY(-2px);box-shadow:0 16px 34px rgba(18,60,50,.1);transition:.25s ease}
.stat-label{color:var(--muted);font-size:.9rem;font-weight:700}.stat-value{color:var(--forest);font:800 1.85rem 'Manrope';margin-top:.55rem}.stat-foot{color:#0F5F58;font-size:.85rem;margin-top:.45rem}
.stButton>button{border:0;border-radius:9px;background:#0F766E!important;color:#fff!important;font-size:17px;font-weight:700;min-height:2.9rem;padding:.75rem 1rem;transition:.2s ease}
.stButton>button:hover{background:#115E59!important;color:#fff!important;transform:translateY(-1px)}
button[kind="tertiary"]{background:transparent!important;color:#0F5F58!important;min-height:2rem;padding:.25rem .4rem}
.stTextInput label,.stNumberInput label,.stSelectbox label,.stDateInput label,.stTimeInput label{color:#1F2937!important;font-size:16px!important;font-weight:600!important;margin-bottom:.35rem}
.stTextInput input,.stNumberInput input,.stSelectbox [data-baseweb="select"],.stDateInput input,.stTimeInput input{border-radius:8px!important;border:1px solid #D1D5DB!important;background:#fff!important;color:#1F2937!important;font-size:16px!important;padding:12px 14px!important;min-height:48px;box-shadow:none!important}
.stTextInput input::placeholder,.stNumberInput input::placeholder{color:#6B7280!important;opacity:1!important}
.stTextInput input:focus,.stNumberInput input:focus,.stDateInput input:focus,.stTimeInput input:focus{border-color:#0F766E!important;box-shadow:0 0 0 3px rgba(15,118,110,.16)!important;outline:none!important}
.stTextInput [data-testid="stPasswordInput"] button,.stTextInput button{background:transparent!important;color:#4B635A!important;border:0!important;box-shadow:none!important}
.stTextInput [data-testid="stPasswordInput"] button:hover,.stTextInput button:hover{background:#EAF5EF!important;color:#0F766E!important}
.stCheckbox label{color:#1F2937!important;font-size:15px!important}.stForm{border:0!important;padding:0!important}.stAlert{font-size:16px!important}
.risk-low{color:#257050;background:#DDF2E7}.risk-medium{color:#8B6A20;background:#FFF3D4}.risk-high{color:#A33C3C;background:#FBE2E2}
.risk-badge{display:inline-block;border-radius:999px;padding:.35rem .75rem;font-weight:700;font-size:.8rem}
.auth-shell{min-height:88vh;display:flex;align-items:center;justify-content:center;background:radial-gradient(circle at 10% 10%,#D6F0E4,transparent 35%),#EAF5EF}
.auth-card{max-width:560px;width:100%;padding:3rem;box-shadow:0 24px 70px rgba(18,60,50,.14)}.auth-card h1{font-size:40px;line-height:1.1;margin:1.1rem 0 .7rem}.auth-copy{color:#4B635A;font-size:18px;line-height:1.5;margin-bottom:2rem}.auth-card .stTextInput{margin-bottom:.8rem}.auth-foot{text-align:center;color:#1F2937;font-size:16px!important;margin:1.5rem 0 .3rem}.auth-card .brand-name{font-size:22px}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}@media(max-width:800px){.block-container{padding:1rem}.hero{padding:1.4rem}}
</style>
""", unsafe_allow_html=True)

apply_theme()

@st.cache_resource
def boot():
    init_db()
    init_auth_db()
    return True

boot()
for key, value in (("user", None), ("auth_view", "login"), ("page", "Overview")):
    if key not in st.session_state:
        st.session_state[key] = value

def auth_screen():
    st.markdown("<div class='auth-shell'><div class='auth-card'><span class='brand-mark'>S</span><span class='brand-name' style='color:#123C32'>Sahulat AI</span>", unsafe_allow_html=True)
    if st.session_state.auth_view == "login":
        st.markdown("<h1>Welcome back</h1><div class='auth-copy'>Sign in to your fraud intelligence workspace.</div>", unsafe_allow_html=True)
        with st.form("login_form"):
            email = st.text_input("Email address", placeholder="you@company.com")
            show = st.checkbox("Show password", key="login_show")
            password = st.text_input("Password", type="default" if show else "password")
            st.checkbox("Remember me")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            if not email or not password:
                st.error("Enter your email and password.")
            else:
                user = authenticate(email, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Email or password is incorrect.")
        if st.button("Forgot password?", key="forgot", type="tertiary"):
            st.info("Email recovery is not configured in this local build. Ask the workspace administrator to reset your account securely.")
        st.markdown("<div class='auth-foot'>New to Sahulat AI?</div>", unsafe_allow_html=True)
        if st.button("Create an account", key="to_signup", use_container_width=True):
            st.session_state.auth_view = "signup"
            st.rerun()
    else:
        st.markdown("<h1>Create your workspace</h1><div class='auth-copy'>Set up a secure account for your fraud operations team.</div>", unsafe_allow_html=True)
        with st.form("signup_form"):
            name = st.text_input("Full name", placeholder="Ayesha Khan")
            email = st.text_input("Work email", placeholder="you@company.com")
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            error = validate_registration(name, email, password, confirm)
            if error:
                st.error(error)
            elif create_user(name, email, password) is None:
                st.error("An account with that email already exists.")
            else:
                st.success("Account created. You can now sign in.")
                st.session_state.auth_view = "login"
                st.rerun()
        st.markdown("<div class='auth-foot'>Already have an account?</div>", unsafe_allow_html=True)
        if st.button("Log in", key="to_login", type="tertiary", use_container_width=True):
            st.session_state.auth_view = "login"
            st.rerun()
    st.markdown("</div></div>", unsafe_allow_html=True)

if not st.session_state.user:
    auth_screen()
    st.stop()

def data():
    return load_data(CSV_PATH)

@st.cache_data
def metrics():
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)

def stat_card(label, value, detail):
    st.markdown(f"<div class='card'><div class='stat-label'>{label}</div><div class='stat-value'>{value}</div><div class='stat-foot'>{detail}</div></div>", unsafe_allow_html=True)

def workspace_sidebar():
    user = st.session_state.user
    with st.sidebar:
        st.markdown(f"<div class='brand'><span class='brand-mark'>S</span><span class='brand-name'>Sahulat AI</span><div style='color:#8EA99E;font-size:.75rem;margin:.6rem 0 0 43px'>Fraud intelligence</div></div>", unsafe_allow_html=True)
        st.caption("WORKSPACE")
        for label in ["Overview", "Fraud Analytics", "Predict Transaction", "Model Performance", "Prediction History", "Account Settings"]:
            if st.button(label, key=f"nav_{label}", use_container_width=True):
                st.session_state.page = label
                st.rerun()
        st.markdown("<div style='height:25vh'></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='border-top:1px solid #275044;padding-top:1rem;font-size:.82rem'><b>{user['full_name']}</b><br><span style='color:#8EA99E'>{user['email']}</span></div>", unsafe_allow_html=True)
        if st.button("Log out", key="logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.auth_view = "login"
            st.rerun()

def header(title, subtitle):
    st.markdown(f"<div class='topbar'><div><div class='eyebrow'>Sahulat AI / Workspace</div><h2 style='margin:.25rem 0 0'>{title}</h2><div style='color:#71847B'>{subtitle}</div></div><div class='pill'>Signed in as {st.session_state.user['full_name']}</div></div>", unsafe_allow_html=True)

def overview():
    df = data()
    total = len(df)
    fraud = int(df.is_flagged_fraud.sum())
    normal = total - fraud
    rate = fraud / total * 100
    st.markdown(f"<div class='hero'><div class='eyebrow' style='color:#B8E4D3'>Operational overview</div><h1>Good morning, {st.session_state.user['full_name'].split()[0]}.</h1><p>Monitor payment activity, review model signals, and make faster, safer decisions from one workspace.</p></div>", unsafe_allow_html=True)
    st.markdown("### Portfolio health")
    cols = st.columns(5)
    values = [("Total transactions", f"{total:,}", "Historical dataset"), ("Fraudulent transactions", f"{fraud:,}", "Requires review"), ("Normal transactions", f"{normal:,}", "No alert raised"), ("Detection rate", f"{rate:.2f}%", "Dataset-derived"), ("Model status", "Active", "Random Forest")]
    for col, (label, value, detail) in zip(cols, values):
        with col:
            stat_card(label, value, detail)
    st.markdown("### Activity snapshot")
    left, right = st.columns([1.4, 1])
    with left:
        monthly = df.assign(month=df.paid_at.dt.to_period("M").astype(str)).groupby("month").size().reset_index(name="Transactions")
        fig = px.area(monthly, x="month", y="Transactions", color_discrete_sequence=["#4A9B78"])
        fig.update_layout(height=310, margin=dict(l=10,r=10,t=20,b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font_color="#71847B")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown(f"<div class='card'><div class='stat-label'>Review posture</div><h3>Keep high-signal activity close</h3><p style='color:#71847B'>Use Analyze Transaction for a live score. Predictions are model outputs and should be reviewed by a human analyst.</p><hr><div class='stat-label'>Prediction records</div><div class='stat-value'>{get_prediction_count():,}</div></div>", unsafe_allow_html=True)

def analytics():
    df = data()
    header("Fraud analytics", "Explore historical activity and identify the patterns worth reviewing.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Dataset size", f"{len(df):,}")
    c2.metric("Fraud rate", f"{df.is_flagged_fraud.mean():.2%}")
    c3.metric("Average amount", f"PKR {df.amount_pkr.mean():,.0f}")
    f1,f2 = st.columns(2)
    with f1:
        labels = df.is_flagged_fraud.map({0:"Normal",1:"Fraud"})
        fig = px.pie(df, names=labels, hole=.62, color_discrete_map={"Normal":"#B8E4D3","Fraud":"#123C32"})
        fig.update_layout(height=360, margin=dict(l=10,r=10,t=25,b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with f2:
        by = df.groupby("method", as_index=False).agg(Transactions=("is_flagged_fraud","count"), Fraud=("is_flagged_fraud","sum"))
        by["Fraud rate"] = by.Fraud / by.Transactions
        fig = px.bar(by, x="method", y="Fraud rate", color="Fraud rate", color_continuous_scale=["#B8E4D3","#123C32"])
        fig.update_layout(height=360, margin=dict(l=10,r=10,t=25,b=10), paper_bgcolor="rgba(0,0,0,0)", yaxis_tickformat=".0%", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    df["type"] = df.is_flagged_fraud.map({0:"Normal",1:"Fraud"})
    fig = px.histogram(df, x="amount_pkr", color="type", nbins=40, marginal="box", color_discrete_map={"Normal":"#B8E4D3","Fraud":"#123C32"})
    fig.update_layout(height=390, margin=dict(l=10,r=10,t=25,b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

def predict_page():
    header("Analyze a transaction", "Score a payment with the active Random Forest model and log the decision.")
    with st.form("prediction_form"):
        a,b = st.columns(2)
        amount = a.number_input("Transaction amount (PKR)", min_value=1.0, max_value=10_000_000.0, value=5000.0, step=100.0)
        method = a.selectbox("Payment method", PAYMENT_METHODS)
        date = b.date_input("Transaction date", datetime.date.today())
        time = b.time_input("Transaction time", datetime.time(12,0))
        submitted = st.form_submit_button("Analyze transaction", use_container_width=True)
    if submitted:
        try:
            with st.spinner("Analyzing transaction signals..."):
                result = predict_fraud(float(amount), method, f"{date} {time}")
            saved = save_prediction(amount, method, str(date), str(time), result["fraud_probability"], result["risk_level"], result["prediction"])
            risk = result["risk_level"]
            cls = f"risk-{risk.lower()}"
            outcome = "Flagged for review" if result["prediction"] else "No fraud signal detected"
            st.markdown(f"<div class='card' style='margin-top:1.3rem;border-left:5px solid #4A9B78'><div class='eyebrow'>Analysis complete</div><h2>{outcome}</h2><span class='risk-badge {cls}'>{risk} risk</span><p style='color:#71847B;margin-top:1rem'>This is a model prediction, not a confirmed fraud finding. Consider human review before taking action.</p></div>", unsafe_allow_html=True)
            x,y,z = st.columns(3)
            x.metric("Fraud probability", f"{result['fraud_probability']:.1%}")
            y.metric("Risk level", risk)
            z.metric("History status", "Saved" if saved else "Not saved")
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
        except Exception:
            st.error("The transaction could not be analyzed. Check the inputs and try again.")

def performance():
    header("Model performance", "Evaluation metrics from the saved held-out test set.")
    m = metrics()
    rf = m.get("Random Forest", {})
    lr = m.get("Logistic Regression", {})
    cols = st.columns(4)
    for col, label, key in zip(cols, ["PR-AUC","Precision","Recall","F1 score"], ["pr_auc","precision","recall","f1_score"]):
        with col:
            stat_card(label, f"{rf.get(key,0):.4f}", "Random Forest")
    c1,c2 = st.columns([1.15,1])
    cm = rf.get("confusion_matrix", [[0,0],[0,0]])
    with c1:
        fig = go.Figure(go.Heatmap(z=cm, x=["Predicted normal","Predicted fraud"], y=["Actual normal","Actual fraud"], text=cm, texttemplate="%{text}", colorscale=[[0,"#EAF5EF"],[1,"#123C32"]], showscale=False))
        fig.update_layout(title="Confusion matrix", height=350, margin=dict(l=10,r=10,t=50,b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        comp = pd.DataFrame({"Metric":["PR-AUC","Precision","Recall","F1 score"], "Random Forest":[rf.get(k,0) for k in ["pr_auc","precision","recall","f1_score"]], "Baseline":[lr.get(k,0) for k in ["pr_auc","precision","recall","f1_score"]]})
        fig = px.bar(comp, x="Metric", y=["Random Forest","Baseline"], barmode="group", color_discrete_sequence=["#123C32","#B8E4D3"])
        fig.update_layout(title="Model comparison", height=350, margin=dict(l=10,r=10,t=50,b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

def history():
    header("Prediction history", "Every score is stored locally in SQLite and remains available after restart.")
    rows = get_all_predictions()
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No predictions have been logged yet.")
        return
    a,b,c = st.columns([2,1,1])
    search = a.text_input("Search method or risk", placeholder="e.g. Card or High")
    risks = b.multiselect("Risk", ["Low","Medium","High"])
    outcomes = c.multiselect("Outcome", ["Normal","Fraud"])
    df["Outcome"] = df.prediction.map({0:"Normal",1:"Fraud"})
    df["Amount (PKR)"] = df.amount_pkr.map(lambda v: f"PKR {v:,.0f}")
    df["Probability"] = df.fraud_prob.map(lambda v: f"{v:.1%}")
    df["Date/time"] = df.txn_date + " " + df.txn_time
    if search:
        df = df[df.method.str.contains(search, case=False, na=False) | df.risk_level.str.contains(search, case=False, na=False)]
    if risks: df = df[df.risk_level.isin(risks)]
    if outcomes: df = df[df.Outcome.isin(outcomes)]
    st.caption(f"Showing {len(df)} of {len(rows)} records")
    st.dataframe(df[["Date/time","Amount (PKR)","method","Outcome","Probability","risk_level"]].rename(columns={"method":"Payment method","risk_level":"Risk"}), use_container_width=True, hide_index=True)

def settings():
    header("Account settings", "Manage the profile used to access this workspace.")
    user = st.session_state.user
    with st.form("settings_form"):
        name = st.text_input("Full name", value=user["full_name"])
        st.text_input("Email address", value=user["email"], disabled=True)
        new_password = st.text_input("New password (optional)", type="password")
        submitted = st.form_submit_button("Save changes", use_container_width=True)
    if submitted:
        if len(name.strip()) < 2: st.error("Enter a valid full name.")
        elif new_password and len(new_password) < 8: st.error("New password must be at least 8 characters.")
        else:
            update_profile(user["id"], name, new_password or None)
            st.session_state.user = get_user(user["id"])
            st.success("Account settings updated.")

def main():
    with st.sidebar:
        st.markdown(f"<div class='brand'><span class='brand-mark'>S</span><span class='brand-name'>Sahulat AI</span><div style='color:#8EA99E;font-size:.75rem;margin:.6rem 0 0 43px'>Fraud intelligence</div></div>", unsafe_allow_html=True)
        st.caption("WORKSPACE")
        for label in ["Overview","Fraud Analytics","Predict Transaction","Model Performance","Prediction History","Account Settings"]:
            if st.button(label, key=f"nav_{label}", use_container_width=True):
                st.session_state.page = label
                st.rerun()
        st.markdown("<div style='height:25vh'></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='border-top:1px solid #275044;padding-top:1rem;font-size:.82rem'><b>{st.session_state.user['full_name']}</b><br><span style='color:#8EA99E'>{st.session_state.user['email']}</span></div>", unsafe_allow_html=True)
        if st.button("Log out", key="logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.auth_view = "login"
            st.rerun()
    page = st.session_state.page
    if page == "Overview": overview()
    elif page == "Fraud Analytics": analytics()
    elif page == "Predict Transaction": predict_page()
    elif page == "Model Performance": performance()
    elif page == "Prediction History": history()
    else: settings()

if not st.session_state.user:
    auth_screen()
    st.stop()
main()

