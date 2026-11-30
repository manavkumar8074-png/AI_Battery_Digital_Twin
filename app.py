from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from battery_simulator import simulate_battery
from maintenance import assess_battery


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI-Powered Battery Digital Twin",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""<style>
[data-testid="stSidebar"] {min-width: 290px;}
</style>""", unsafe_allow_html=True)
st.title("🔋 AI-Powered Battery Digital Twin")
st.subheader(
    "Electric Vehicle Battery Monitoring and Predictive Maintenance System"
)

st.info(
    "Software-only educational prototype using simulated battery "
    "measurements and synthetic-data machine learning models."
)


@st.cache_resource
def load_ai_models(path, modified_time):
    return joblib.load(path)


st.sidebar.title("Battery Simulation Controls")

initial_soc = st.sidebar.slider(
    "Initial State of Charge (%)",
    min_value=10,
    max_value=100,
    value=90
)

current = st.sidebar.slider(
    "Discharge Current (A)",
    min_value=1,
    max_value=100,
    value=20
)

capacity = st.sidebar.slider(
    "Battery Capacity (Ah)",
    min_value=20,
    max_value=200,
    value=100
)

duration = st.sidebar.slider(
    "Simulation Duration (minutes)",
    min_value=30,
    max_value=240,
    value=120
)

initial_temperature = st.sidebar.slider(
    "Initial Battery Temperature (°C)",
    min_value=0,
    max_value=80,
    value=30
)

ambient_temperature = st.sidebar.slider(
    "Ambient Temperature (°C)",
    min_value=0,
    max_value=60,
    value=25
)

data = simulate_battery(
    initial_soc=initial_soc,
    capacity_ah=capacity,
    current_a=current,
    steps=duration,
    initial_temperature=initial_temperature,
    ambient_temperature=ambient_temperature
)

latest = data.iloc[-1]

soc = float(latest["SOC (%)"])
voltage = float(latest["Voltage (V)"])
battery_current = float(latest["Current (A)"])
temperature = float(latest["Temperature (C)"])


st.divider()
st.header("Battery Digital Twin Monitoring")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "State of Charge",
        f"{soc:.2f}%"
    )

with col2:
    st.metric(
        "Battery Voltage",
        f"{voltage:.2f} V"
    )

with col3:
    st.metric(
        "Battery Current",
        f"{battery_current:.2f} A"
    )

with col4:
    st.metric(
        "Battery Temperature",
        f"{temperature:.2f} °C"
    )


st.subheader("Virtual Battery Visualization")

st.progress(
    min(max(soc / 100, 0.0), 1.0)
)

st.write(
    f"Remaining Battery Charge: {soc:.2f}%"
)

if soc >= 80:
    st.success("Battery charge level is high")
elif soc >= 40:
    st.info("Battery charge level is moderate")
elif soc >= 20:
    st.warning("Battery charge level is low")
else:
    st.error("Critical battery charge level")


st.divider()
st.header("Battery Monitoring Graphs")

graph1, graph2 = st.columns(2)

with graph1:
    fig_soc = px.line(
        data,
        x="Time (min)",
        y="SOC (%)",
        title="Battery State of Charge",
        markers=True
    )

    st.plotly_chart(
        fig_soc,
        width="stretch"
    )

with graph2:
    fig_voltage = px.line(
        data,
        x="Time (min)",
        y="Voltage (V)",
        title="Battery Voltage Monitoring"
    )

    st.plotly_chart(
        fig_voltage,
        width="stretch"
    )


graph3, graph4 = st.columns(2)

with graph3:
    fig_temperature = px.line(
        data,
        x="Time (min)",
        y="Temperature (C)",
        title="Battery Temperature Monitoring"
    )

    st.plotly_chart(
        fig_temperature,
        width="stretch"
    )

with graph4:
    fig_current = px.line(
        data,
        x="Time (min)",
        y="Current (A)",
        title="Battery Current Monitoring"
    )

    st.plotly_chart(
        fig_current,
        width="stretch"
    )


st.divider()
st.header("Battery Performance Summary")

maximum_temperature = float(
    data["Temperature (C)"].max()
)

maximum_voltage = float(
    data["Voltage (V)"].max()
)

maximum_current = float(
    data["Current (A)"].max()
)

summary = pd.DataFrame({
    "Parameter": [
        "Initial SOC",
        "Final SOC",
        "Minimum Voltage",
        "Maximum Voltage",
        "Average Current",
        "Maximum Temperature",
        "Simulation Duration"
    ],
    "Value": [
        f"{data['SOC (%)'].iloc[0]:.2f}%",
        f"{soc:.2f}%",
        f"{data['Voltage (V)'].min():.2f} V",
        f"{maximum_voltage:.2f} V",
        f"{data['Current (A)'].mean():.2f} A",
        f"{maximum_temperature:.2f} °C",
        f"{duration} minutes"
    ]
})

st.dataframe(
    summary,
    width="stretch",
    hide_index=True
)


st.divider()
st.header("AI-Based Battery Health Prediction")

st.info(
    "The machine-learning models were trained on synthetic "
    "battery-aging profiles. Predictions are for demonstration "
    "and are not validated for real electric vehicles."
)

model_path = ROOT / "battery_ai_models.joblib"

if not model_path.exists():
    st.error(
        "Trained model file is missing. "
        "Run aging_model.py to create it."
    )
    st.stop()

if model_path.stat().st_size == 0:
    st.error(
        "The trained model file is empty. "
        "Run aging_model.py again."
    )
    st.stop()

try:
    bundle = load_ai_models(
        str(model_path),
        model_path.stat().st_mtime_ns
    )
except Exception as error:
    st.error(
        f"Unable to load the trained AI models: {error}"
    )
    st.stop()


st.sidebar.divider()
st.sidebar.header("AI Battery Aging Controls")

cycle = st.sidebar.slider(
    "Completed Charge Cycles",
    min_value=0,
    max_value=1400,
    value=300,
    step=10
)

aging_temperature = st.sidebar.slider(
    "Average Aging Temperature (°C)",
    min_value=18,
    max_value=43,
    value=30
)

discharge_rate = st.sidebar.slider(
    "Average Discharge Rate (C)",
    min_value=0.3,
    max_value=1.8,
    value=0.8,
    step=0.1
)

diagnostic_fade = st.sidebar.slider("Estimated capacity fade per cycle (percentage points)", 0.005, 0.045, 0.020, 0.001, format="%.3f")
st.sidebar.caption("Simulated diagnostic input representing an independent estimate from historical capacity tests; not a measured EV value.")

if not 80 <= capacity <= 120:
    st.warning("Capacity is outside the synthetic training range (80–120 Ah). AI predictions may be unreliable.")

features = pd.DataFrame([
    {
        "cycle": cycle,
        "temperature_c": aging_temperature,
        "discharge_rate_c": discharge_rate,
        "initial_capacity_ah": float(capacity),
        "diagnostic_fade": diagnostic_fade
    }
])

try:
    feature_columns = bundle["features"]

    prediction_data = features[feature_columns]

    soh_prediction = bundle["models"]["soh_pct"].predict(
        prediction_data
    )

    rul_prediction = bundle["models"]["rul_cycles"].predict(
        prediction_data
    )

    soh = float(soh_prediction[0])
    rul = float(rul_prediction[0])

    soh = max(0.0, min(100.0, soh))
    rul = max(0, int(round(rul)))

except Exception as error:
    st.error(
        f"AI prediction failed: {error}"
    )
    st.stop()


st.subheader("AI Battery Health Prediction Results")

health_col, life_col = st.columns(2)

with health_col:
    st.metric(
        "Predicted State of Health (SOH)",
        f"{soh:.2f}%"
    )

with life_col:
    st.metric(
        "Predicted Remaining Useful Life (RUL)",
        f"{rul} cycles"
    )

st.caption(
    "SOH estimates retained battery capacity relative to "
    "initial capacity. RUL estimates remaining charge cycles "
    "until the synthetic model's 80% SOH threshold."
)


st.subheader("Battery Health Condition")

if soh >= 90:
    st.success("Battery Health: Excellent")
elif soh >= 85:
    st.info("Battery Health: Good")
elif soh >= 80:
    st.warning("Battery Health: Degrading")
else:
    st.error("Battery Health: Below Demo End-of-Life Threshold")


st.subheader("Battery Health Indicator")

st.progress(
    min(max(soh / 100, 0.0), 1.0)
)


st.divider()
st.header("AI Model Performance Evaluation")
comparison_path = ROOT / "model_comparison.csv"
if comparison_path.exists():
    with st.expander("Model selection: validation MAE"):
        st.dataframe(pd.read_csv(comparison_path), hide_index=True, width="stretch")

try:
    metrics = pd.DataFrame(bundle["metrics"])

    st.dataframe(
        metrics,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Evaluation uses held-out synthetic battery profiles. "
        "MAE and RMSE are in percentage points for SOH and "
        "charge cycles for RUL. Higher R² is generally better."
    )

except Exception as error:
    st.warning(
        f"Model evaluation metrics could not be displayed: {error}"
    )


st.divider()
st.header("Intelligent Battery Fault Detection")

alerts = assess_battery(
    soh,
    rul,
    soc,
    maximum_temperature,
    maximum_voltage,
    maximum_current
)

for severity, issue, action in alerts:
    message = f"{issue}: {action}"

    if severity == "Critical":
        st.error(message)
    elif severity == "Warning":
        st.warning(message)
    else:
        st.success(message)


st.divider()
st.header("AI-Assisted Predictive Maintenance")

if soh < 80:
    st.error(
        "Maintenance Priority: High. "
        "Arrange a qualified battery capacity and health inspection."
    )
elif soh < 85:
    st.warning(
        "Maintenance Priority: Moderate. "
        "Monitor battery degradation and schedule a health check."
    )
else:
    st.success(
        "Maintenance Priority: Routine. "
        "Continue monitoring battery condition."
    )

if rul < 100:
    st.warning(
        "The synthetic model estimates fewer than 100 "
        "remaining cycles. Schedule a battery capacity test."
    )

if maximum_temperature >= 45:
    st.error(
        "High temperature detected. Inspect the cooling system "
        "and review the operating load."
    )
elif maximum_temperature >= 40:
    st.warning(
        "Elevated temperature detected. "
        "Monitor thermal conditions."
    )

if soc <= 20:
    st.warning(
        "Battery charge is low. Schedule charging."
    )

st.caption(
    "Maintenance recommendations are based on illustrative "
    "thresholds and synthetic model predictions, not a "
    "certified vehicle battery management system."
)


st.divider()
st.header("Battery Aging and Degradation Visualization")

aging_path = ROOT / "synthetic_battery_aging.csv"

if aging_path.exists():
    try:
        aging_data = pd.read_csv(aging_path)

        battery_ids = sorted(
            aging_data["battery_id"].unique().tolist()
        )

        selected_battery = st.selectbox(
            "Select Synthetic Battery Profile",
            battery_ids
        )

        selected_data = aging_data[
            aging_data["battery_id"] == selected_battery
        ].sort_values("cycle")

        fig_aging = px.line(
            selected_data,
            x="cycle",
            y="soh_pct",
            title="Battery SOH Degradation Across Charge Cycles"
        )

        fig_aging.add_hline(
            y=80,
            line_dash="dash",
            annotation_text="80% SOH Demo Threshold"
        )

        st.plotly_chart(
            fig_aging,
            width="stretch"
        )

        st.caption(
            "This graph shows an illustrative synthetic battery "
            "aging profile, not measurements from an actual EV."
        )

    except Exception as error:
        st.warning(
            f"Unable to display battery aging graph: {error}"
        )
else:
    st.warning(
        "Synthetic aging dataset not found. "
        "Run aging_model.py to generate it."
    )


st.divider()
st.header("Battery Simulation Dataset")

st.dataframe(
    data,
    width="stretch",
    hide_index=True
)

st.download_button(
    label="Download Battery Simulation Dataset (CSV)",
    data=data.to_csv(index=False),
    file_name="battery_data.csv",
    mime="text/csv"
)


st.divider()
st.header("Project Information")

st.write(
    "Project: AI-Powered Battery Digital Twin "
    "for Electric Vehicles"
)


st.write(
    "Battery Simulation and Real-Time Monitoring"
)

st.write(
    "AI-Based State of Health and Remaining Useful Life Prediction"
)

st.write(
    "Intelligent Fault Detection and Predictive Maintenance"
)


st.write(
    "Technologies: Python, Streamlit, NumPy, Pandas, "
    "Scikit-learn, Plotly and Joblib"
)

st.caption(
    "Educational demonstration only. All battery readings "
    "are simulated, AI models are trained on synthetic data, "
    "and warning thresholds are illustrative. "
    "This application is not a certified BMS."
)

