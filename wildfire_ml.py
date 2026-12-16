"""Model utilities. Fire/non-fire observation classification, not future forecasting."""
import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://archive.ics.uci.edu/static/public/547/algerian+forest+fires+dataset.zip"
FEATURES = ["temperature_c", "humidity_pct", "wind_kmh", "rain_mm"]
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "wildfire_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def parse_fire_csv(content):
    """Parse UCI CSV with repeated region headers and column headings."""
    examples = []
    for row in csv.reader(io.StringIO(content)):
        if len(row) < 14:
            continue
        values = [cell.strip() for cell in row]
        try:
            day, month, year = (int(values[i]) for i in range(3))
            if not (1 <= day <= 31 and 1 <= month <= 12):
                continue
            weather = [float(values[i]) for i in (3, 4, 5, 6)]
            date = pd.Timestamp(year=year, month=month, day=day)
        except (ValueError, TypeError):
            continue
        label = values[13].lower().replace(" ", "").replace("-", "")
        if label not in ("fire", "notfire"):
            continue
        examples.append(dict(
            date=date, temperature_c=weather[0], humidity_pct=weather[1],
            wind_kmh=weather[2], rain_mm=weather[3], fire=int(label == "fire")
        ))
    if not examples:
        raise ValueError("No valid fire/non-fire observations found in CSV.")
    return pd.DataFrame(examples).sort_values("date").reset_index(drop=True)


def load_dataset(local_csv=None):
    """Download the original UCI ZIP, or use a manually downloaded source CSV."""
    if local_csv:
        content = Path(local_csv).read_text(encoding="utf-8-sig", errors="replace")
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            zip_bytes = response.read()
        with ZipFile(io.BytesIO(zip_bytes)) as archive:
            csv_files = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("No CSV file found in UCI ZIP.")
            content = archive.read(csv_files[0]).decode("utf-8-sig", errors="replace")
    data = parse_fire_csv(content)
    if len(data) < 100 or data["fire"].nunique() != 2:
        raise ValueError("Expected at least 100 observations with both fire classes.")
    if not data[FEATURES].notna().all().all():
        raise ValueError("Weather features contain missing values.")
    return data


def chronological_split(data, test_fraction=0.2):
    """Hold out entire later dates, not random rows from both regions."""
    dates = sorted(data["date"].unique())
    cut = int(len(dates) * (1 - test_fraction))
    if cut < 1 or cut >= len(dates):
        raise ValueError("Insufficient distinct dates.")
    boundary = dates[cut]
    train = data[data["date"] < boundary].copy()
    test = data[data["date"] >= boundary].copy()
    if train["fire"].nunique() < 2:
        raise ValueError("Training period must contain both labels.")
    return train, test


def evaluate(model, test):
    actual = test["fire"]
    predicted = model.predict(test[FEATURES])
    result = dict(
        accuracy=float(accuracy_score(actual, predicted)),
        precision=float(precision_score(actual, predicted, zero_division=0)),
        recall=float(recall_score(actual, predicted, zero_division=0)),
        f1=float(f1_score(actual, predicted, zero_division=0)),
        confusion_matrix=confusion_matrix(actual, predicted, labels=[0, 1]).tolist()
    )
    result["roc_auc"] = (
        float(roc_auc_score(actual, model.predict_proba(test[FEATURES])[:, 1]))
        if actual.nunique() == 2 else None
    )
    return result


def train_and_save(local_csv=None, output_dir=ARTIFACT_DIR):
    """Train and report a preselected Random Forest plus a logistic baseline."""
    data = load_dataset(local_csv)
    train, test = chronological_split(data)
    forest = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    )
    forest.fit(train[FEATURES], train["fire"])
    baseline.fit(train[FEATURES], train["fire"])
    metrics = dict(
        dataset="UCI Algerian Forest Fires, two regions, June-September 2012",
        target="Same-day recorded fire/non-fire class, NOT future ignition",
        train_rows=int(len(train)), test_rows=int(len(test)),
        train_end=str(train["date"].max().date()),
        test_start=str(test["date"].min().date()),
        test_end=str(test["date"].max().date()),
        random_forest=evaluate(forest, test),
        logistic_regression_baseline=evaluate(baseline, test),
        feature_importances={name: round(float(value), 4)
            for name, value in zip(FEATURES, forest.feature_importances_)}
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = dict(
        model=forest, features=FEATURES,
        min_values=train[FEATURES].min().to_dict(),
        max_values=train[FEATURES].max().to_dict()
    )
    # Store the same labeled observations used for training in a local snapshot.
    # The dashboard can now render historical charts without network access.
    data.to_csv(output_dir / HISTORY_PATH.name, index=False)
    joblib.dump(bundle, output_dir / MODEL_PATH.name)
    (output_dir / METRICS_PATH.name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict_conditions(bundle, temperature_c, humidity_pct, wind_kmh, rain_mm):
    """Return uncalibrated fire-class score and training-range warnings."""
    values = [temperature_c, humidity_pct, wind_kmh, rain_mm]
    if not all(isinstance(v, (int, float)) for v in values):
        raise ValueError("Inputs must be numeric.")
    if not (-80 <= temperature_c <= 65 and 0 <= humidity_pct <= 100
            and 0 <= wind_kmh <= 400 and 0 <= rain_mm <= 1000):
        raise ValueError("Inputs outside valid physical/allowed limits.")
    features = pd.DataFrame([dict(zip(FEATURES, values))], columns=FEATURES)
    score = float(bundle["model"].predict_proba(features)[0][1])
    warnings = [feature for feature in FEATURES
        if float(features.iloc[0][feature]) < bundle["min_values"][feature]
        or float(features.iloc[0][feature]) > bundle["max_values"][feature]]
    return score, warnings

# Dataset snapshot generated by training, so the dashboard never needs Internet.
HISTORY_PATH = ARTIFACT_DIR / "historical_observations.csv"


def historical_summary(data):
    """Aggregate observed labels by date; count observations, not unique fires."""
    required = {"date", "fire", *FEATURES}
    if not required.issubset(data.columns):
        raise ValueError("Historical dataset missing expected columns.")
    return (data.groupby("date", as_index=False)
            .agg(observations=("fire", "size"), fire_observations=("fire", "sum"))
            .sort_values("date"))


def compare_scenarios(bundle, scenarios):
    """Score two or more observation scenarios with the same trained model."""
    results = []
    for name, values in scenarios.items():
        if len(values) != 4:
            raise ValueError("Each scenario requires four weather measurements.")
        score, outside = predict_conditions(bundle, *values)
        results.append({
            "scenario": name,
            "fire_class_score": score,
            "predicted_class": "Fire" if score >= 0.5 else "Not fire",
            "outside_training_range": ", ".join(outside) if outside else "None",
        })
    return pd.DataFrame(results)
