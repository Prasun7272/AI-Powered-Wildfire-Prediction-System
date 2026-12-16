# AI-Powered Wildfire Conditions Explorer

A machine-learning extension of the original Wildfire Risk Alert System. The original rule-based Python coursework project is **unchanged** in main.py.

**Important:** Educational prototype only. It classifies *same-day observed fire/non-fire weather conditions* in a small historical dataset. It does **not** forecast future wildfires or provide safety advice.

## What was added

- Random Forest model trained using real labels from the [UCI Algerian Forest Fires dataset](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset), with observations from two Algerian regions during June–September 2012.
- Logistic regression baseline for comparison.
- Chronological train/test split holding out the most recent 20% of distinct dates, with accuracy, fire-class precision/recall/F1, ROC AUC and confusion matrix.
- Streamlit dashboard to enter weather conditions, inspect an uncalibrated fire-class score, compare models and visualize feature importance.
- Unit tests and GitHub Actions workflow.

## How to run

Python 3.10 or later is required.

1. Clone the repository and check out the feature/ai-wildfire-prediction branch.
2. Create and activate a Python virtual environment.
3. Install dependencies: pip install -r requirements.txt
4. Train the model: python train.py
5. Launch the dashboard: streamlit run app.py

Training downloads the original UCI ZIP archive and writes ignored model/metrics artifacts to artifacts/. For offline training, download the source CSV from UCI and pass it with the --csv option to train.py.

Run tests: python -m unittest discover -s tests -v

Run the original rule-based CLI: python main.py

## Files

- main.py — original, unchanged coursework project.
- wildfire_ml.py — data loading, model training, metrics, and inference.
- train.py — training entry point.
- app.py — Streamlit dashboard.
- tests/test_wildfire_ml.py — unit tests.
- .github/workflows/python-tests.yml — automated test workflow.

## Technical and safety limitations

This data covers two regions of Algeria in 2012. The training labels denote observed fire/non-fire conditions, not future ignition events. The classifier's score is **not a calibrated chance of wildfire occurring**. Its accuracy has not been established outside the source data. Temperature is in Celsius, wind in km/h, and rainfall is daily mm; the original main.py uses Fahrenheit, mph and seven-day inches. Vegetation proximity from the original project is omitted because the UCI data lack this feature.

For genuine future wildfire prediction one would need historical ignitions and non-ignitions, weather forecasts available ahead of time, location and vegetation data, carefully designed temporal/spatial testing, and independent validation.

Dataset: Abid, F. (2019), Algerian Forest Fires, UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C5KW4N . Licensed CC BY 4.0.

## Possible resume bullets (after training and verifying results)

- Extended a rule-based wildfire assessment project with a Random Forest classifier trained on real historical weather/fire observations.
- Developed a reproducible preprocessing pipeline, chronological train/test split, logistic regression baseline, and evaluation using classification metrics.
- Created an interactive Streamlit dashboard for weather-condition classification, feature importance, and input-range warnings.
