import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="CorroScan - Pipeline Integrity AI", layout="wide")

st.title("🛢️ CorroScan – Pipeline Corrosion Integrity Agent")

st.markdown("""
Expert simulation tool based on API 579 / ASME B31.8S / NACE SP0169 principles.
Upload inspection history and evaluate corrosion risk, RUL, and RBI recommendations.
""")

# ---------------- INPUTS ----------------
col1, col2 = st.columns(2)

with col1:
    segment_id = st.text_input("Pipe Segment ID", "SEG-001")
    mawt = st.number_input("Minimum Allowable Wall Thickness (MAWT) mm", 0.0, 100.0, 6.0)
    nominal = st.number_input("Nominal Wall Thickness mm", 0.0, 100.0, 10.0)
    cp_potential = st.number_input("CP Potential (mV vs Cu/CuSO4)", -2000, 0, -900)

with col2:
    pressure = st.number_input("Operating Pressure (bar)", 0.0, 500.0, 70.0)
    temperature = st.number_input("Operating Temperature (°C)", -50.0, 200.0, 40.0)
    soil = st.selectbox("Soil Type", ["Sandy", "Clay", "Loamy", "Rocky"])
    coating = st.selectbox("Coating Condition", ["Good", "Moderate", "Poor"])

st.subheader("📂 Upload Thickness History (CSV)")
st.markdown("CSV format: `time_year, thickness_mm`")

file = st.file_uploader("Upload data", type=["csv"])

# ---------------- FUNCTIONS ----------------
def corrosion_rate(df):
    X = df["time_year"].values.reshape(-1, 1)
    y = df["thickness_mm"].values
    model = LinearRegression().fit(X, y)
    slope = model.coef_[0]
    return abs(slope), model

def classify_risk(rul):
    if rul < 0.5:
        return "CRITICAL"
    elif rul < 1:
        return "HIGH"
    elif rul < 3:
        return "MEDIUM"
    else:
        return "LOW"

def pitting_indicator(df):
    cv = df["thickness_mm"].std() / df["thickness_mm"].mean()
    return "Pitting likely" if cv > 0.05 else "Uniform corrosion"

def cp_effect(rate, cp):
    # Improved CP reduces corrosion rate
    if cp < -850:
        return rate * 0.7
    return rate * 1.0

# ---------------- MAIN LOGIC ----------------
if file:
    df = pd.read_csv(file)

    st.subheader("📊 Inspection Data")
    st.dataframe(df)

    rate, model = corrosion_rate(df)
    rate = cp_effect(rate, cp_potential)

    latest_thickness = df["thickness_mm"].iloc[-1]
    years_to_mawt = (latest_thickness - mawt) / rate if rate > 0 else np.inf

    risk = classify_risk(years_to_mawt)
    corrosion_type = pitting_indicator(df)

    # ---------------- OUTPUTS ----------------
    st.subheader("⚙️ Corrosion Integrity Results")

    colA, colB, colC = st.columns(3)
    colA.metric("Corrosion Rate (mm/year)", f"{rate:.4f}")
    colB.metric("Remaining Life (years)", f"{years_to_mawt:.2f}")
    colC.metric("Risk Level", risk)

    st.markdown(f"**Corrosion Pattern:** {corrosion_type}")

    st.markdown("### 📉 Thickness Trend")

    fig, ax = plt.subplots()
    ax.scatter(df["time_year"], df["thickness_mm"])
    ax.plot(df["time_year"], model.predict(df[["time_year"]]), color="red")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Wall Thickness (mm)")
    st.pyplot(fig)

    # ---------------- RECOMMENDATIONS ----------------
    st.subheader("🧠 Integrity Recommendations")

    if risk == "CRITICAL":
        st.error("Immediate action required – RUL < threshold")
        inspection = "ILI + UT confirmation"
        repair = "Immediate repair / replace section"
        priority = "IMMEDIATE"
    elif risk == "HIGH":
        inspection = "ILI + CIPS + DCVG"
        repair = "Plan repair in next shutdown"
        priority = "NEXT SHUTDOWN"
    elif risk == "MEDIUM":
        inspection = "Routine UT + CP survey"
        repair = "Monitor and schedule maintenance"
        priority = "SCHEDULED"
    else:
        inspection = "Routine ILI"
        repair = "No immediate action"
        priority = "ROUTINE"

    st.write(f"**Recommended Inspection Method:** {inspection}")
    st.write(f"**Repair Strategy:** {repair}")
    st.write(f"**Priority Level:** {priority}")

    st.subheader("📡 RBI Recommendation")
    rbi_interval = max(0.5, years_to_mawt / 3)
    st.write(f"Recommended Risk-Based Inspection Interval: **{rbi_interval:.2f} years**")

else:
    st.info("Upload a CSV file to begin CorroScan analysis.")