import time
import pathlib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data import generate_baseline, get_next_reading, append_reading, SENSORS
from src.model import AnomalyDetector, label_stream
from src.alerts import update_alert_log, summarize_alerts

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AnomalyWatch · Real-time Detection",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
css_path = pathlib.Path("assets/style.css")
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Theme ─────────────────────────────────────────────────────────────────────
CARD_BG    = "#13131a"
GRID_COLOR = "#1e1e2a"
TEXT_COLOR = "#e8e4dc"
GREEN      = "#00ff88"
RED        = "#ff4444"
YELLOW     = "#f5c842"
BLUE       = "#6ec6f5"
SENSOR_COLORS = {"temperature": GREEN, "pressure": BLUE, "vibration": YELLOW}

LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(family="Space Grotesk, sans-serif", color=TEXT_COLOR, size=12),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
)

# ── Session state ─────────────────────────────────────────────────────────────
if "stream_df" not in st.session_state:
    st.session_state.stream_df = pd.DataFrame()

if "alert_log" not in st.session_state:
    st.session_state.alert_log = []

if "detector" not in st.session_state:
    with st.spinner("Training anomaly detector on baseline data..."):
        baseline = generate_baseline(n=500)
        detector = AnomalyDetector()
        detector.fit(baseline)
        st.session_state.detector = detector

if "total_readings" not in st.session_state:
    st.session_state.total_readings = 0

if "running" not in st.session_state:
    st.session_state.running = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    refresh_rate = st.slider("Refresh rate (seconds)", 0.5, 5.0, 1.0, step=0.5)
    anomaly_prob = st.slider("Anomaly injection probability", 0.0, 0.5, 0.08, step=0.01)
    window_size  = st.slider("Chart window (readings)", 50, 300, 100, step=10)
    contamination = st.slider("Model contamination", 0.01, 0.2, 0.05, step=0.01)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ Start", use_container_width=True):
            st.session_state.running = True
    with col2:
        if st.button("⏹ Stop", use_container_width=True):
            st.session_state.running = False

    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.stream_df    = pd.DataFrame()
        st.session_state.alert_log    = []
        st.session_state.total_readings = 0
        st.session_state.running      = False
        baseline = generate_baseline(n=500)
        detector = AnomalyDetector(contamination=contamination)
        detector.fit(baseline)
        st.session_state.detector = detector
        st.rerun()

    st.markdown("---")
    st.markdown("**Status**")
    status = "🟢 Running" if st.session_state.running else "🔴 Stopped"
    st.markdown(status)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">AnomalyWatch</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Real-time sensor stream monitoring · Isolation Forest anomaly detection</div>',
    unsafe_allow_html=True,
)

# ── Fetch new reading if running ──────────────────────────────────────────────
if st.session_state.running:
    reading = get_next_reading(anomaly_probability=anomaly_prob)
    is_anomaly, score = st.session_state.detector.predict_single(reading)
    reading["is_anomaly"]    = is_anomaly
    reading["anomaly_score"] = score

    st.session_state.stream_df = append_reading(
        st.session_state.stream_df, reading, max_rows=window_size
    )
    st.session_state.alert_log = update_alert_log(
        st.session_state.alert_log, reading, is_anomaly, score
    )
    st.session_state.total_readings += 1

df     = st.session_state.stream_df
alerts = st.session_state.alert_log

# ── Overview cards ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">System Overview</div>', unsafe_allow_html=True)

health = st.session_state.detector.health_score(df) if len(df) > 0 else 100.0
summary = summarize_alerts(alerts)

c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    ("Total Readings",  str(st.session_state.total_readings), ""),
    ("Health Score",    f"{health:.1f}%", "critical" if health < 60 else "warning" if health < 80 else ""),
    ("Total Alerts",    str(summary["total"]), ""),
    ("Critical",        str(summary["critical"]), "critical" if summary["critical"] > 0 else ""),
    ("Warnings",        str(summary["warning"]),  "warning"  if summary["warning"]  > 0 else ""),
]
for col, (label, val, cls) in zip([c1, c2, c3, c4, c5], cards):
    with col:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value {cls}">{val}</div>
        </div>""", unsafe_allow_html=True)

# Health bar
st.markdown("")
st.markdown(f"""
<div style="margin-bottom:1.5rem">
    <div style="font-size:0.78rem;color:#555;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.3rem">
        System Health
    </div>
    <div class="health-bar-wrap">
        <div class="health-bar-fill" style="width:{health}%"></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Live Sensor Stream</div>', unsafe_allow_html=True)

if len(df) == 0:
    st.info("Press ▶ Start in the sidebar to begin streaming.")
else:
    tabs = st.tabs(["📡 All Sensors", "🌡 Temperature", "💨 Pressure", "📳 Vibration", "📋 Alert Log"])

    with tabs[0]:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                            subplot_titles=SENSORS, vertical_spacing=0.08)
        for idx, sensor in enumerate(SENSORS):
            color = SENSOR_COLORS[sensor]
            fig.add_trace(go.Scatter(
                x=df["timestamp"], y=df[sensor],
                mode="lines", name=sensor,
                line=dict(color=color, width=1.5),
                showlegend=False,
            ), row=idx + 1, col=1)

            if "is_anomaly" in df.columns:
                anom = df[df["is_anomaly"]]
                if len(anom) > 0:
                    fig.add_trace(go.Scatter(
                        x=anom["timestamp"], y=anom[sensor],
                        mode="markers", name="anomaly",
                        marker=dict(color=RED, size=8, symbol="x"),
                        showlegend=(idx == 0),
                    ), row=idx + 1, col=1)

        fig.update_layout(**LAYOUT, height=500)
        st.plotly_chart(fig, use_container_width=True)

    for tab_idx, sensor in enumerate(SENSORS):
        with tabs[tab_idx + 1]:
            color = SENSOR_COLORS[sensor]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["timestamp"], y=df[sensor],
                mode="lines", name=sensor,
                line=dict(color=color, width=2),
                fill="tozeroy",
                fillcolor="rgba(0,255,136,0.08)" if sensor == "temperature" else "rgba(110,198,245,0.08)" if sensor == "pressure" else "rgba(245,200,66,0.08)",
            ))
            if "is_anomaly" in df.columns:
                anom = df[df["is_anomaly"]]
                if len(anom) > 0:
                    fig.add_trace(go.Scatter(
                        x=anom["timestamp"], y=anom[sensor],
                        mode="markers", name="Anomaly",
                        marker=dict(color=RED, size=10, symbol="x"),
                    ))
            fig.update_layout(**LAYOUT, height=350,
                              title=dict(text=sensor.title(), font=dict(size=16)))
            st.plotly_chart(fig, use_container_width=True)

    with tabs[4]:

        if not alerts:
            st.success("✅ No anomalies detected yet.")
        else:
            for alert in alerts[:20]:
                ts = alert["timestamp"].strftime("%H:%M:%S") if hasattr(alert["timestamp"], "strftime") else str(alert["timestamp"])
                st.markdown(f"""
                <div class="alert-card {alert['severity']}">
                    <div class="alert-time">{ts}</div>
                    {alert['emoji']} <strong>{alert['severity'].upper()}</strong> — {alert['message']}
                </div>""", unsafe_allow_html=True)

# ── Auto refresh ──────────────────────────────────────────────────────────────
if st.session_state.running:
    time.sleep(refresh_rate)
    st.rerun()