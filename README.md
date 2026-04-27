# 🚨 AnomalyWatch — Real-time Anomaly Detection Dashboard

> Simulate live sensor streams, detect anomalies in real time using Isolation Forest, and monitor system health through an auto-refreshing Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📡 **Live Data Stream** | Simulates real-time sensor readings (temperature, pressure, vibration) |
| 🤖 **Isolation Forest** | Unsupervised anomaly detection trained on normal operating conditions |
| 🚨 **Live Alerts** | Instant flagging of anomalous readings with severity levels |
| 📊 **Auto-refresh Dashboard** | Charts update every few seconds without manual reload |
| 🔍 **Anomaly Inspector** | Drill down into flagged points with feature-level context |
| 📈 **Health Score** | Rolling system health metric derived from anomaly rate |

---

## 🗂 Project Structure
anomaly-dashboard/
├── app.py                  # Entry point
├── src/
│   ├── init.py
│   ├── data.py             # Sensor data stream simulation
│   ├── model.py            # Isolation Forest training + inference
│   └── alerts.py           # Anomaly alert logic + severity scoring
├── assets/
│   └── style.css           # App styling
├── tests/
│   ├── init.py
│   └── test_model.py       # Unit tests
├── .streamlit/
│   └── config.toml         # Streamlit theme + server config
├── requirements.txt
├── .gitignore
└── README.md

---

## 🚀 Getting Started

```bash
git clone https://github.com/GayathreVaidyanathan/anomaly-dashboard.git
cd anomaly-dashboard
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 🛠 Tech Stack

- **Streamlit** — App framework + live auto-refresh
- **Scikit-learn** — Isolation Forest anomaly detection
- **Pandas + NumPy** — Data wrangling and stream simulation
- **Plotly** — Interactive real-time charts

---

## 📡 How It Works

1. A sensor stream is simulated with normal operating patterns plus injected anomalies
2. Isolation Forest is trained on a clean baseline window of normal data
3. Each new reading is scored in real time — anomalies are flagged instantly
4. The dashboard refreshes automatically, updating charts, alerts, and health score

---

## 🙋 Author

Built by [Gayathre Vaidyanathan](https://github.com/GayathreVaidyanathan) · Final Year M.Sc. Data Science · Amrita Vishwa Vidyapeetham