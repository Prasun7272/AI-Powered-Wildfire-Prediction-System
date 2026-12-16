# AI-Powered Wildfire Conditions Explorer

A machine-learning extension of the original Wildfire Risk Alert System. The original rule-based Python coursework project is **unchanged** in main.py.

**Important:** Educational prototype only. It classifies *same-day observed fire/non-fire weather conditions* in a small historical dataset. It does **not** forecast future wildfires or provide safety advice.

## What was added

- Random Forest model trained using real labels from the [UCI Algerian Forest Fires dataset](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset), with observations from two Algerian regions during June–September 2012.
- Logistic regression baseline for comparison.
- Chronological train/test split holding out the most recent 20% of distinct dates, with accuracy, fire-class precision/recall/F1, ROC AUC and confusion matrix.
- Streamlit dashboard to enter weather conditions, inspect an uncalibrated fire-class score, compare models and visualize feature importance.
- Unit tests and GitHub Actions workflow.
- Historical observation trends and selectable weather-variable scatterplots.
- Random Forest confusion matrix heatmap and side-by-side model performance chart.
- Interactive two-scenario comparison with input-range warnings.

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

## Dashboard guide (new visuals)

**1. Weather classification:** Submit a weather observation to see a Random Forest class label and its *uncalibrated* score. An alert appears when inputs fall outside the training data range.

**2. Scenario comparison:** Enter two sets of temperature, humidity, wind and daily rainfall readings. Click **Compare scenarios** to display their scores, classifications, warnings and a side-by-side chart. Scenarios are hypothetical, not future forecasts.

**3. Model comparison and confusion matrix:** Compare Random Forest with a logistic regression baseline on the same chronological holdout. Accuracy, precision, recall, F1 and ROC AUC are shown side by side. The confusion matrix for the Random Forest has actual classes in rows and predicted classes in columns. It counts **observations**, not unique wildfire events.

**4. Historical trends:** Explore dates, recorded fire/non-fire labels, class distribution and selectable weather-feature scatterplots. Training saves the cleaned UCI observations to artifacts/historical_observations.csv. This is generated locally and intentionally excluded from git. Retrain once with the original UCI CSV to create the file and unlock charts.

### Windows commands and offline dataset instructions

After downloading the AI development branch ZIP and extracting it, open its folder in VS Code. In PowerShell:

    py -m pip install -r requirements.txt
    py train.py --csv Algerian_forest_fires_dataset_UPDATE.csv
    py -m streamlit run app.py

The CSV must be located beside train.py, or replace the CSV name with its full local file path. You can get the original CSV from the UCI dataset linked above. Using a local CSV avoids SSL certificate problems while downloading through Python.

**If you already trained the earlier version**, you must retrain using the updated train.py to generate the historical snapshot and refreshed model artifacts. Restart Streamlit after retraining.

To run automated tests locally:

    py -m unittest discover -s tests -v

### Interpretation

Dates show recorded observations from the source dataset, not a general history of wildfires. Counts of rows labeled "Fire" are not counts of unique fire incidents. Comparing two scenarios does not estimate real wildfire danger or provide probability calibration. Always follow local fire officials for real-world safety decisions.
