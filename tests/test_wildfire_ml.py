"""Basic tests of the parsing, data splitting, and prediction interface."""
import unittest
import pandas as pd
from wildfire_ml import FEATURES, chronological_split, parse_fire_csv, predict_conditions, historical_summary, compare_scenarios, train_and_save
from unittest.mock import patch
import json
import tempfile
from pathlib import Path

class DummyModel:
    def predict_proba(self, frame):
        return [[0.3, 0.7]]

class WildfireTests(unittest.TestCase):
    def test_parser(self):
        content = ("Region name\n"
            "day,month,year,Temperature,RH,Ws,Rain,FFMC,DMC,DC,ISI,BUI,FWI,Classes\n"
            "1,6,2012,29,57,18,0,65,3,7,1,3,0.5,not fire\n"
            "1,6,2012,32,35,18,0,80,8,20,7,12,9,fire\n")
        data = parse_fire_csv(content)
        self.assertEqual(sorted(data["fire"].tolist()), [0, 1])
    def test_temporal_split(self):
        data = pd.DataFrame([{"date": pd.Timestamp(2012, 6, d), "fire": y}
            for d in range(1, 11) for y in (0, 1)])
        train, test = chronological_split(data)
        self.assertEqual((len(train), len(test)), (16, 4))
        self.assertTrue(set(train["date"]).isdisjoint(set(test["date"])))
    def test_prediction(self):
        bundle = {"model": DummyModel(),
            "min_values": dict(zip(FEATURES, [20, 20, 5, 0])),
            "max_values": dict(zip(FEATURES, [42, 90, 30, 17]))}
        score, outside = predict_conditions(bundle, 50, 30, 10, 1)
        self.assertAlmostEqual(score, 0.7)
        self.assertEqual(outside, ["temperature_c"])
        with self.assertRaises(ValueError):
            predict_conditions(bundle, 30, 110, 10, 0)


    def test_historical_summary_counts_observations(self):
        data = pd.DataFrame([
            {"date": pd.Timestamp(2012, 6, 1), "fire": 1},
            {"date": pd.Timestamp(2012, 6, 1), "fire": 0},
            {"date": pd.Timestamp(2012, 6, 2), "fire": 1},
        ])
        for feature in FEATURES:
            data[feature] = 2.0
        result = historical_summary(data)
        self.assertEqual(result["observations"].tolist(), [2, 1])
        self.assertEqual(result["fire_observations"].tolist(), [1, 1])

    def test_scenario_comparison_and_warnings(self):
        bundle = {"model": DummyModel(),
            "min_values": dict(zip(FEATURES, [20, 20, 5, 0])),
            "max_values": dict(zip(FEATURES, [42, 90, 30, 17]))}
        result = compare_scenarios(bundle, {
            "A": [50, 30, 10, 1],
            "B": [30, 50, 10, 2],
        })
        self.assertEqual(result["scenario"].tolist(), ["A", "B"])
        self.assertEqual(result["predicted_class"].tolist(), ["Fire", "Fire"])
        self.assertEqual(result["outside_training_range"].tolist(),
                         ["temperature_c", "None"])
        self.assertTrue((result["fire_class_score"] == 0.7).all())
        with self.assertRaises(ValueError):
            compare_scenarios(bundle, {"incomplete": [30, 40]})

    def test_training_creates_historical_snapshot_and_metrics(self):
        rows = []
        for day in range(1, 16):
            for label in (0, 1):
                rows.append({
                    "date": pd.Timestamp(2012, 6, day),
                    "fire": label,
                    "temperature_c": 22.0 + day + label,
                    "humidity_pct": 75.0 - day - label,
                    "wind_kmh": 10.0 + label + day % 3,
                    "rain_mm": 2.0 if label == 0 else 0.0,
                })
        sample = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as folder:
            with patch("wildfire_ml.load_dataset", return_value=sample):
                metrics = train_and_save(output_dir=folder)
            saved = pd.read_csv(Path(folder) / "historical_observations.csv")
            self.assertEqual(len(saved), len(sample))
            self.assertTrue((Path(folder) / "wildfire_model.joblib").exists())
            recorded = json.loads((Path(folder) / "metrics.json").read_text())
            self.assertEqual(recorded["train_rows"], metrics["train_rows"])
            self.assertEqual(len(recorded["random_forest"]["confusion_matrix"]), 2)

if __name__ == "__main__":
    unittest.main()
