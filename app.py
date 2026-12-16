"""Interactive visual analytics for the historical fire/non-fire classifier."""
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from wildfire_ml import (
    FEATURES, HISTORY_PATH, METRICS_PATH, MODEL_PATH,
    compare_scenarios, historical_summary, predict_conditions,
)

st.set_page_config(page_title="AI Wildfire Conditions Explorer", page_icon="🔥", layout="wide")
st.title("🔥 AI-Powered Wildfire Conditions Explorer")
st.warning(
    "Educational research prototype only. The model classifies historical same-day "
    "fire/non-fire weather observations from Algeria in 2012. It does NOT forecast "
    "future wildfires or provide safety advice. Scores are uncalibrated."
)

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Missing trained model. Run py train.py --csv Algerian_forest_fires_dataset_UPDATE.csv")
    st.stop()

# Never open untrusted joblib files: deserialization can execute code.
bundle = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

st.header("1. Analyze weather conditions")
left, right = st.columns(2)
with left:
    temp = st.number_input("Temperature (°C)", -80.0, 65.0, 33.0)
    humidity = st.number_input("Relative humidity (%)", 0.0, 100.0, 35.0)
with right:
    wind = st.number_input("Wind speed (km/h)", 0.0, 400.0, 18.0)
    rain = st.number_input("Daily rain (mm)", 0.0, 1000.0, 0.0, step=0.1)

if st.button("Analyze conditions", type="primary"):
    score, outside = predict_conditions(bundle, temp, humidity, wind, rain)
    st.metric("Uncalibrated fire-class score", f"{score * 100:.1f}%")
    st.write("Classification:", "**Fire**" if score >= 0.5 else "**Not fire**")
    if outside:
        st.warning("Beyond historical training range: " + ", ".join(outside))
    st.caption("Not a probability of a future wildfire.")

st.divider()
st.header("2. Interactive scenario comparison")
st.write("Compare two hypothetical weather observations using the SAME model. Scores are not future risk estimates.")
a, b = st.columns(2)
with a:
    st.subheader("Scenario A: hot and dry")
    a_temp = st.number_input("Temperature A (°C)", -80.0, 65.0, 38.0, key="a_temp")
    a_humidity = st.number_input("Humidity A (%)", 0.0, 100.0, 15.0, key="a_humidity")
    a_wind = st.number_input("Wind A (km/h)", 0.0, 400.0, 25.0, key="a_wind")
    a_rain = st.number_input("Rain A (mm/day)", 0.0, 1000.0, 0.0, key="a_rain", step=0.1)
with b:
    st.subheader("Scenario B: cool and wet")
    b_temp = st.number_input("Temperature B (°C)", -80.0, 65.0, 22.0, key="b_temp")
    b_humidity = st.number_input("Humidity B (%)", 0.0, 100.0, 85.0, key="b_humidity")
    b_wind = st.number_input("Wind B (km/h)", 0.0, 400.0, 8.0, key="b_wind")
    b_rain = st.number_input("Rain B (mm/day)", 0.0, 1000.0, 10.0, key="b_rain", step=0.1)
if st.button("Compare scenarios"):
    comparisons = compare_scenarios(bundle, {
        "Scenario A": (a_temp, a_humidity, a_wind, a_rain),
        "Scenario B": (b_temp, b_humidity, b_wind, b_rain),
    })
    st.dataframe(comparisons, hide_index=True, use_container_width=True)
    chart = (alt.Chart(comparisons).mark_bar()
        .encode(
            x=alt.X("scenario:N", title="Scenario"),
            y=alt.Y("fire_class_score:Q", title="Uncalibrated fire-class score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("scenario:N", legend=None),
            tooltip=["scenario", alt.Tooltip("fire_class_score:Q", format=".3f"), "predicted_class"],
        ).properties(height=260))
    st.altair_chart(chart, use_container_width=True)
    if (comparisons["outside_training_range"] != "None").any():
        st.warning("At least one input falls outside the model training range. Interpret scores cautiously.")

st.divider()
st.header("3. Model performance")
st.write(
    f"Training: {metrics['train_rows']} observations through {metrics['train_end']}. "
    f"Testing: {metrics['test_rows']} observations from "
    f"{metrics['test_start']} to {metrics['test_end']}."
)
metric_labels = {
    "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1": "F1-score", "roc_auc": "ROC AUC",
}
comparison_rows = []
for key, label in (("random_forest", "Random Forest"), ("logistic_regression_baseline", "Logistic Regression")):
    for metric, display in metric_labels.items():
        value = metrics[key].get(metric)
        if value is not None:
            comparison_rows.append({"Model": label, "Metric": display, "Value": value})
comparison_data = pd.DataFrame(comparison_rows)
st.subheader("Side-by-side model comparison")
st.altair_chart(
    alt.Chart(comparison_data).mark_bar().encode(
        x=alt.X("Metric:N", sort=list(metric_labels.values())),
        y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1])),
        color="Model:N",
        xOffset="Model:N",
        tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".3f")],
    ).properties(height=320),
    use_container_width=True,
)
st.dataframe(
    comparison_data.pivot(index="Metric", columns="Model", values="Value").round(3),
    use_container_width=True,
)
st.caption("Metrics are computed on held-out later dates. These do not measure performance in another region or season.")

st.subheader("Confusion matrix — Random Forest")
matrix = metrics["random_forest"]["confusion_matrix"]
cells = pd.DataFrame([
    {"Actual": actual, "Predicted": predicted, "Count": int(matrix[i][j])}
    for i, actual in enumerate(["Not fire", "Fire"])
    for j, predicted in enumerate(["Not fire", "Fire"])
])
heatmap = (alt.Chart(cells).mark_rect().encode(
    x=alt.X("Predicted:N", sort=["Not fire", "Fire"]),
    y=alt.Y("Actual:N", sort=["Not fire", "Fire"]),
    color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
    tooltip=["Actual", "Predicted", "Count"],
).properties(height=270, width=410))
numbers = alt.Chart(cells).mark_text(fontSize=18).encode(
    x=alt.X("Predicted:N", sort=["Not fire", "Fire"]),
    y=alt.Y("Actual:N", sort=["Not fire", "Fire"]),
    text="Count:Q",
)
st.altair_chart(heatmap + numbers, use_container_width=False)
st.caption("Rows = actual labels, columns = predictions. The FIRE class is positive.")

st.subheader("Global model feature importance")
importance = pd.DataFrame(
    [{"Feature": key, "Importance": value} for key, value in metrics["feature_importances"].items()]
)
st.altair_chart(
    alt.Chart(importance).mark_bar().encode(
        x="Importance:Q", y=alt.Y("Feature:N", sort="-x"),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
    ).properties(height=220),
    use_container_width=True,
)
st.caption("Feature importance describes the classifier, not causality.")

st.divider()
st.header("4. Historical weather and recorded fire observations")
if HISTORY_PATH.exists():
    history = pd.read_csv(HISTORY_PATH, parse_dates=["date"])
    summary = historical_summary(history)
    st.caption("Each observation is a labeled weather row, NOT a unique wildfire event.")
    st.subheader("Recorded fire observations by date")
    st.altair_chart(
        alt.Chart(summary).mark_line(point=True).encode(
            x=alt.X("date:T", title="Observation date"),
            y=alt.Y("fire_observations:Q", title="Rows labeled fire"),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "fire_observations", "observations"],
        ).properties(height=280),
        use_container_width=True,
    )
    st.subheader("Explore weather measurements and historical labels")
    choices = {
        "Temperature (°C)": "temperature_c", "Humidity (%)": "humidity_pct",
        "Wind speed (km/h)": "wind_kmh", "Daily rainfall (mm)": "rain_mm",
    }
    left, right = st.columns(2)
    with left:
        x_label = st.selectbox("Horizontal axis", list(choices), index=0)
    with right:
        y_label = st.selectbox("Vertical axis", list(choices), index=1)
    plotted = history.copy()
    plotted["Recorded label"] = plotted["fire"].map({0: "Not fire", 1: "Fire"})
    st.altair_chart(
        alt.Chart(plotted).mark_circle(size=65, opacity=0.65).encode(
            x=alt.X(choices[x_label] + ":Q", title=x_label),
            y=alt.Y(choices[y_label] + ":Q", title=y_label),
            color=alt.Color("Recorded label:N"),
            tooltip=[
                alt.Tooltip("date:T", format="%Y-%m-%d"),
                "Recorded label",
                *[alt.Tooltip(feature + ":Q") for feature in FEATURES],
            ],
        ).interactive().properties(height=370),
        use_container_width=True,
    )
    st.subheader("Historical class distribution")
    counts = history["fire"].map({0: "Not fire", 1: "Fire"}).value_counts().rename_axis("Label").reset_index(name="Observations")
    st.bar_chart(counts, x="Label", y="Observations")
else:
    st.info(
        "Historical charts require a locally saved dataset snapshot. Retrain using "
        "py train.py --csv Algerian_forest_fires_dataset_UPDATE.csv and restart Streamlit."
    )

with st.expander("Methodology, scope, and data attribution"):
    st.write("Dataset: UCI Algerian Forest Fires; Bejaia and Sidi Bel-Abbes regions, June–September 2012.")
    st.write("Rain uses daily millimeters, unlike the original main.py seven-day rainfall in inches. Vegetation proximity is not in this dataset and was omitted.")
    st.write("The chronological split holds out later dates but does not validate other years, locations or future ignition forecasts.")
    st.markdown("[Source: UCI Algerian Forest Fires](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset)")
