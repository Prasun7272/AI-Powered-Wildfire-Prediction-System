"""Interactive dashboard for historical fire/non-fire weather classifications."""
import json
import joblib
import pandas as pd
import streamlit as st
from wildfire_ml import MODEL_PATH, METRICS_PATH, predict_conditions

st.set_page_config(page_title="AI Wildfire Conditions Explorer", page_icon="🔥", layout="wide")
st.title("🔥 AI-Powered Wildfire Conditions Explorer")
st.warning("Educational prototype, NOT a wildfire forecast or safety advisory. Classifies weather resembling historical same-day fire observations in Algeria in 2012.")

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Run python train.py before launching this dashboard.")
    st.stop()

# Load only trusted, locally trained joblib model files.
bundle = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
st.subheader("Analyze conditions")
a, b = st.columns(2)
with a:
    temperature = st.number_input("Temperature (°C)", -80.0, 65.0, 33.0)
    humidity = st.number_input("Relative humidity (%)", 0.0, 100.0, 35.0)
with b:
    wind = st.number_input("Wind speed (km/h)", 0.0, 400.0, 18.0)
    rain = st.number_input("Daily rain (mm)", 0.0, 1000.0, 0.0, step=0.1)

if st.button("Analyze", type="primary"):
    score, outside = predict_conditions(bundle, temperature, humidity, wind, rain)
    st.metric("Fire-class score (uncalibrated)", f"{100 * score:.1f}%")
    if score >= 0.5:
        st.error("Classified as similar to the dataset's FIRE observations.")
    else:
        st.success("Classified as similar to the dataset's NON-FIRE observations.")
    if outside:
        st.warning("Inputs outside model training range: " + ", ".join(outside))
    st.caption("This score is NOT the probability of a future wildfire.")

st.divider()
st.subheader("Evaluation on later dates")
st.write(f"Training: {metrics['train_rows']} records through {metrics['train_end']}. Testing: {metrics['test_rows']} records from {metrics['test_start']} to {metrics['test_end']}.")
results = pd.DataFrame({
    "Random Forest": metrics["random_forest"],
    "Logistic regression baseline": metrics["logistic_regression_baseline"]
}).loc[["accuracy", "precision", "recall", "f1", "roc_auc"]]
st.dataframe(results.style.format("{:.3f}"), use_container_width=True)
st.subheader("Random Forest feature importance")
st.bar_chart(pd.Series(metrics["feature_importances"]).sort_values(ascending=False))
with st.expander("About this project and limitations"):
    st.write("The original main.py uses fixed risk thresholds. This ML extension trains on real UCI-labeled historical weather observations.")
    st.write("The 2012 Algerian data lack vegetation proximity, lightning and ignition factors. Rain is DAILY millimeters, not the original seven-day rainfall in inches. Temperature is Celsius and wind is km/h.")
    st.write("Scores are not calibrated; no generalization to other regions or future dates has been established.")
    st.markdown("[UCI dataset](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset)")
