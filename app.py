"""
RailSmart — Train Delay Prediction Dashboard
Streamlit app: shows the Neural Network results and predicts arrival delay live.

Run:  streamlit run app.py
"""
import json 
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ----------------------------------------------------------------------
# Page config + theme
# ----------------------------------------------------------------------
st.set_page_config(page_title="RailSmart · Delay Predictor",
                   page_icon="🚆", layout="wide",
                   initial_sidebar_state="expanded")

PRIMARY = "#0369a1"      # deep sky (readable on white)
ACCENT  = "#c2410c"      # burnt amber
INK     = "#0f172a"      # slate-900 (main text)
GOOD    = "#15803d"
BAD     = "#dc2626"

st.markdown(f"""
<style>
    .stApp {{ background:#f1f5f9; color:{INK}; }}
    section[data-testid="stSidebar"] {{ background:#ffffff; border-right:1px solid #e2e8f0; }}
    h1,h2,h3,h4 {{ color:{INK}; }}
    p, span, label, li {{ color:#1e293b; }}
    .hero {{
        background: linear-gradient(110deg,#0f3b73 0%, #1d6fb8 60%, {PRIMARY} 150%);
        border-radius:18px; padding:26px 30px; margin-bottom:8px;
        box-shadow:0 8px 24px rgba(15,59,115,.18);
    }}
    .hero h1 {{ margin:0; font-size:2.0rem; color:#ffffff; }}
    .hero p  {{ margin:.35rem 0 0 0; color:#e7f0fb; font-size:1.02rem; }}
    .metric-card {{
        background:#ffffff; border:1px solid #e2e8f0; border-radius:16px;
        padding:18px 20px; text-align:center; box-shadow:0 2px 8px rgba(2,8,23,.05);
    }}
    .metric-card .v {{ font-size:1.9rem; font-weight:800; color:{PRIMARY}; }}
    .metric-card .l {{ font-size:.82rem; color:#64748b; text-transform:uppercase; letter-spacing:.06em; }}
    .pill {{ display:inline-block; padding:4px 12px; border-radius:999px;
            font-size:.8rem; font-weight:700; }}
    .stTabs [data-baseweb="tab-list"] {{ gap:6px; }}
    .stTabs [data-baseweb="tab"] {{ background:#ffffff; border:1px solid #e2e8f0;
        border-radius:10px 10px 0 0; padding:8px 18px; color:#334155; }}
    .stTabs [aria-selected="true"] {{ background:{PRIMARY}; color:#ffffff !important; }}
    .stTabs [aria-selected="true"] * {{ color:#ffffff !important; }}
    .result-box {{ background:#ffffff; border:1px solid #e2e8f0; border-radius:18px;
                   padding:26px; text-align:center; box-shadow:0 2px 8px rgba(2,8,23,.05); }}
    .result-box .big {{ font-size:3.2rem; font-weight:800; }}
    .result-box .l {{ color:#64748b; }}
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] {{ color:{PRIMARY}; font-size:1.45rem; font-weight:800; }}
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {{ color:#64748b; font-weight:600; }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
                     font=dict(color="#1e293b"), margin=dict(l=10, r=10, t=50, b=10),
                     xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
                     yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"))

MODEL_DIR = "model"
TARGET = "arrival_delay_min"

# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model_bundle():
    import keras, joblib
    model = keras.models.load_model(f"{MODEL_DIR}/best_model.keras")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    feat_cols = json.load(open(f"{MODEL_DIR}/feature_columns.json"))
    options = json.load(open(f"{MODEL_DIR}/options.json"))
    return model, scaler, feat_cols, options

@st.cache_data(show_spinner=False)
def load_scores():
    return pd.read_csv(f"{MODEL_DIR}/model_scores.csv")

@st.cache_data(show_spinner=False)
def load_avp():
    return pd.read_csv(f"{MODEL_DIR}/actual_vs_pred.csv")

@st.cache_data(show_spinner=True)
def load_data():
    """Load the sample + rebuild the same features used for training (for EDA)."""
    df = pd.read_csv("railways_delays_sample.csv")
    zones = pd.read_csv("station_zone.csv")
    df = df.dropna(subset=[TARGET]).copy()
    df = df[df[TARGET] <= 600]
    df["category"] = df["category"].fillna("UNKNOWN")
    sched = pd.to_datetime(df["scheduled_arrival"], errors="coerce")
    df["sched_hour"] = sched.dt.hour
    df["sched_dow"] = sched.dt.dayofweek
    df["sched_month"] = sched.dt.month
    for c in ["sched_hour", "sched_dow", "sched_month"]:
        df[c] = df[c].fillna(df[c].median())
    df = df.sort_values(["train_number", "start_date", "seq"])
    df["prev_delay"] = df.groupby(["train_number", "start_date"])[TARGET].shift(1).fillna(0)
    zmap = zones.drop_duplicates("station_code").set_index("station_code")["zone"]
    df["zone"] = df["station_code"].map(zmap).fillna("UNKNOWN")
    return df.reset_index(drop=True)

def predict_delay(model, scaler, feat_cols, inp: dict) -> float:
    row = pd.DataFrame([inp])
    row = pd.get_dummies(row, columns=["category", "zone"], drop_first=True, dtype="float32")
    row = row.reindex(columns=feat_cols, fill_value=0)
    x = scaler.transform(row).astype("float32")
    return float(model.predict(x, verbose=0).flatten()[0])

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CAT_NAME = {"PAS": "Passenger", "MEX": "Mail/Express", "SUF": "Superfast",
            "VNDB": "Vande Bharat", "SHT": "Shatabdi", "RAJ": "Rajdhani",
            "GBR": "Garib Rath", "UNKNOWN": "Unknown"}

model, scaler, feat_cols, options = load_model_bundle()
scores = load_scores()
best_row = scores.sort_values("MAE").iloc[0]

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🚆 RailSmart")
    st.caption("Train-delay prediction with Neural Networks")
    st.markdown("---")
    st.metric("Best model", options["best_model"])
    st.metric("Test R²", f"{best_row['R2']:.3f}")
    st.metric("Mean error (MAE)", f"{best_row['MAE']:.1f} min")
    st.markdown("---")
    st.caption(f"Trained on **{options['n_rows']:,}** station records · "
               f"{options['n_features_encoded']} encoded features.")
    st.caption("Target: **arrival delay (minutes)**.")

# ----------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <h1>🚆 RailSmart — Train Delay Predictor</h1>
  <p>A feed-forward Neural Network that predicts a train's <b>arrival delay in minutes</b>
     at a station, from information known before it arrives.</p>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_overview, tab_models, tab_eda = st.tabs(
    ["🔮  Predict", "📊  Overview", "🤖  Model Comparison", "🔎  Insights (EDA)"])

# ======================================================================
# TAB 1 — PREDICT
# ======================================================================
with tab_pred:
    st.subheader("Predict a train's arrival delay")
    st.caption("Enter what is known about the train and the upcoming station, then predict.")

    c1, c2, c3 = st.columns(3)
    with c1:
        prev_delay = st.number_input("Delay at previous stop (min)", -30, 400, 25, step=5,
                                     help="How late the train already was — the strongest signal.")
        seq = st.slider("Stop number on route (seq)", options["seq"][0], min(options["seq"][1], 60), 6)
    with c2:
        hour = st.slider("Scheduled arrival hour", 0, 23, 15)
        dow = st.selectbox("Day of week", range(7), index=2, format_func=lambda i: DOW[i])
    with c3:
        cat = st.selectbox("Train category", options["categories"],
                           index=options["categories"].index("MEX") if "MEX" in options["categories"] else 0,
                           format_func=lambda c: f"{c} · {CAT_NAME.get(c, c)}")
        zone = st.selectbox("Railway zone", options["zones"],
                            index=options["zones"].index("NR") if "NR" in options["zones"] else 0)
    month = st.slider("Month", 1, 12, 10)

    if st.button("🔮  Predict delay", type="primary", use_container_width=True):
        inp = dict(seq=seq, sched_hour=hour, sched_dow=dow, sched_month=month,
                   prev_delay=prev_delay, category=cat, zone=zone)
        pred = predict_delay(model, scaler, feat_cols, inp)

        if pred < 10:
            verdict, color = "On time / minor", GOOD
        elif pred < 30:
            verdict, color = "Moderate delay", ACCENT
        else:
            verdict, color = "Major delay", BAD

        colA, colB = st.columns([1, 1])
        with colA:
            st.markdown(f"""
            <div class="result-box">
              <div class="l">PREDICTED ARRIVAL DELAY</div>
              <div class="big" style="color:{color};">{pred:.0f} min</div>
              <span class="pill" style="background:{color}22;color:{color};">{verdict}</span>
            </div>""", unsafe_allow_html=True)
        with colB:
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=pred,
                number={"suffix": " min", "font": {"color": color}},
                gauge={"axis": {"range": [-20, 180], "tickcolor": "#64748b"},
                       "bar": {"color": color},
                       "bgcolor": "#ffffff",
                       "steps": [{"range": [-20, 10], "color": "#dcfce7"},
                                 {"range": [10, 30], "color": "#fef3c7"},
                                 {"range": [30, 180], "color": "#fee2e2"}]}))
            g.update_layout(height=260, **PLOTLY_LAYOUT)
            st.plotly_chart(g, use_container_width=True)
        st.caption("Rule of thumb from this model: a train already running late tends to stay "
                   "late, with some recovery — change the *previous-stop delay* to see it.")

# ======================================================================
# TAB 2 — OVERVIEW
# ======================================================================
with tab_overview:
    st.subheader("Project at a glance")
    cards = [("Best model", options["best_model"]),
             ("Test R²", f"{best_row['R2']:.3f}"),
             ("Mean error", f"{best_row['MAE']:.1f} min"),
             ("RMSE", f"{best_row['RMSE']:.1f} min"),
             ("Records", f"{options['n_rows']:,}")]
    cols = st.columns(len(cards))
    for col, (l, v) in zip(cols, cards):
        col.markdown(f'<div class="metric-card"><div class="v">{v}</div>'
                     f'<div class="l">{l}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    st.markdown("""
    **What this does** — Earlier RailSmart used a timetable file and could only predict *scheduled*
    travel time. This dashboard uses the real **Indian Railways delays** dataset (actual vs scheduled
    times), so it predicts the **real arrival delay** at a station.

    **Inputs the model uses** (all known before arrival):
    stop number, scheduled hour / day / month, train category, railway zone, and — most important —
    the **delay already carried from the previous stop** (delay propagation).

    **Models compared** — Linear Regression baseline, then three ANNs (plain, regularised with
    BatchNorm + Dropout + L2, and a deeper variant). The best is selected by test MAE.
    """)

# ======================================================================
# TAB 3 — MODEL COMPARISON
# ======================================================================
with tab_models:
    st.subheader("How the models compare")
    left, right = st.columns([1, 1])
    with left:
        show = scores.sort_values("MAE").copy()
        st.dataframe(
            show.style.format({"R2": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}"})
                      .background_gradient(subset=["MAE", "RMSE"], cmap="RdYlGn_r")
                      .background_gradient(subset=["R2"], cmap="RdYlGn"),
            use_container_width=True, hide_index=True)
        st.caption("All three ANNs beat the linear baseline; **ANN-Deep** has the lowest error, "
                   "just ahead of the lighter regularised model.")
    with right:
        m = scores.melt(id_vars="Model", value_vars=["MAE", "RMSE"],
                        var_name="metric", value_name="minutes")
        fig = px.bar(m, x="Model", y="minutes", color="metric", barmode="group",
                     color_discrete_sequence=[PRIMARY, ACCENT], title="Error by model (lower is better)")
        fig.update_layout(height=340, **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Actual vs predicted")
    avp = load_avp()
    model_cols = [c for c in avp.columns if c != "actual"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=model_cols)
    lo, hi = avp["actual"].min(), avp["actual"].max()
    for i, mc in enumerate(model_cols):
        r, c = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scattergl(x=avp["actual"], y=avp[mc], mode="markers",
                                   marker=dict(size=4, color=PRIMARY, opacity=0.35),
                                   showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 line=dict(color=BAD, dash="dash"), showlegend=False), row=r, col=c)
    fig.update_layout(height=640, title_text="Points on the red line = perfect prediction",
                      **PLOTLY_LAYOUT)
    fig.update_xaxes(title_text="actual (min)")
    fig.update_yaxes(title_text="predicted (min)")
    st.plotly_chart(fig, use_container_width=True)

# ======================================================================
# TAB 4 — EDA / INSIGHTS
# ======================================================================
with tab_eda:
    df = load_data()
    st.subheader("What the data tells us")

    # --- The Delay Clock (unique polar chart) ---
    st.markdown("#### 🕐 The Delay Clock — average delay by scheduled hour")
    hourly = df.groupby("sched_hour")[TARGET].mean().reindex(range(24)).fillna(0)
    clock = go.Figure(go.Barpolar(
        r=hourly.values, theta=[h * 15 for h in range(24)],
        marker=dict(color=hourly.values, colorscale="YlOrRd", showscale=True,
                    colorbar=dict(title="min")),
        width=[14] * 24))
    clock.update_layout(height=460, **PLOTLY_LAYOUT,
        polar=dict(bgcolor="#f8fafc",
                   radialaxis=dict(showticklabels=True, color="#475569", gridcolor="#e2e8f0"),
                   angularaxis=dict(rotation=90, direction="clockwise", gridcolor="#e2e8f0",
                                    tickmode="array", tickvals=[h * 15 for h in range(24)],
                                    ticktext=[f"{h}:00" for h in range(24)], color="#475569")))
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.plotly_chart(clock, use_container_width=True)
    with c2:
        st.markdown("")
        st.markdown("")
        worst = hourly.idxmax()
        best = hourly.idxmin()
        st.info(f"**Worst hour:** trains scheduled around **{worst}:00** are the most delayed "
                f"(avg **{hourly.max():.0f} min**).")
        st.success(f"**Best hour:** around **{best}:00** delays are smallest "
                   f"(avg **{hourly.min():.0f} min**).")
        st.caption("Wrapping the 24 hours around a clock makes the daily rhythm obvious — "
                   "late-night and late-afternoon trains run worst.")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Delay distribution")
        d = df[df[TARGET].between(-30, 200)]
        fig = px.histogram(d, x=TARGET, nbins=60, color_discrete_sequence=[PRIMARY])
        fig.update_layout(height=330, **PLOTLY_LAYOUT, xaxis_title="arrival delay (min)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("#### Delay by train category")
        order = df.groupby("category")[TARGET].median().sort_values().index.tolist()
        fig = px.box(df, x="category", y=TARGET, category_orders={"category": order},
                     color_discrete_sequence=[ACCENT])
        fig.update_yaxes(range=[-30, 150])
        fig.update_layout(height=330, **PLOTLY_LAYOUT, xaxis_title="", yaxis_title="delay (min)")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Delay propagation (previous → current stop)")
        s = df.sample(min(5000, len(df)), random_state=42)
        fig = px.density_heatmap(s, x="prev_delay", y=TARGET, nbinsx=40, nbinsy=40,
                                 color_continuous_scale="Viridis")
        fig.add_trace(go.Scatter(x=[-30, 300], y=[-30, 300], mode="lines",
                                 line=dict(color=BAD, dash="dash"), showlegend=False))
        fig.update_layout(height=340, **PLOTLY_LAYOUT,
                          xaxis_title="previous-stop delay (min)", yaxis_title="this-stop delay (min)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("#### Average delay — hour × day of week")
        piv = df.pivot_table(index="sched_dow", columns="sched_hour",
                             values=TARGET, aggfunc="mean")
        fig = px.imshow(piv, color_continuous_scale="YlOrRd", aspect="auto",
                        labels=dict(color="min"))
        fig.update_yaxes(tickmode="array", tickvals=list(range(7)), ticktext=DOW)
        fig.update_layout(height=340, **PLOTLY_LAYOUT,
                          xaxis_title="scheduled hour", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("RailSmart · Neural-network delay prediction · built with Streamlit, TensorFlow/Keras & Plotly")
