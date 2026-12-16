"""Basic tests of the parsing, data splitting, and prediction interface."""
import unittest
import pandas as pd
from wildfire_ml import FEATURES, chronological_split, parse_fire_csv, predict_conditions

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

if __name__ == "__main__":
    unittest.main()
