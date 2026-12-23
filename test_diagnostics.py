"""Run with python -m unittest test_diagnostics. No raw data required."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import usercf as cf

diag = cf.load_script("38_recommendation_diagnostics")
audit = cf.load_script("40_support_audit")


class Diagnostics(unittest.TestCase):
    def test_random_ten_of_twelve(self):
        metrics = diag.random_expectation(np.array([12]), np.array([2]), np.array([3]))
        self.assertAlmostEqual(metrics["hit"][0], 1 - 1/66)
        self.assertAlmostEqual(metrics["precision"][0], 2/12)
        self.assertAlmostEqual(metrics["recall"][0], 10*2/12/3)

    def test_panel_matches_existing_engine(self):
        # User 1 contributes item 14. User 2 has only one overlap and
        # user 3 has no unseen positive despite two overlaps.
        rows = [(0,0,4),(0,1,3),(1,0,5),(1,1,3),(1,14,4),(3,0,4),(3,1,5),(3,2,2)]
        rows += [(2,i,5) for i in [0,*range(2,14)]]
        hist = pl.DataFrame(rows, schema=["user_idx","item_idx","rating"], orient="row")
        masks = {"all": np.ones(4,bool), "drop": np.array([True,False,True,True])}
        w = cf.Window(hist, np.arange(15), 4, 15)
        counts, scores = audit.support([0], masks, w.R, {0:{14}})
        self.assertEqual(counts["all"][0], 1)
        self.assertEqual(counts["drop"][0], 0)
        for key,mask in masks.items():
            subset = hist.filter(pl.Series(mask[hist["user_idx"].to_numpy()]))
            window = cf.Window(subset, subset["item_idx"].unique(), 4, 15)
            result = cf.run(window,[0],[cf.Spec("cf",50,2)],log=None)["cf"]
            self.assertEqual(scores[key][0], float(result["recs"][0,0] == 14))

    def test_saved_counts(self):
        for name in ("train","train_valid"):
            d = json.loads((diag.OUT/f"{name}.json").read_text())
            arms = json.loads((diag.OUT/f"support_{name}.json").read_text())
            self.assertEqual(sum(d["support_counts"]), d["positive_events"])
            self.assertEqual(arms["sample"]["reachable"], d["positive_events"]-d["cold_events"])
            self.assertAlmostEqual(arms["sample"]["ndcg"], d["segments"]["all"]["metrics"]["recent"]["all"]["ndcg"])
            for field in ("reachable","panel_has_neighbor","items"):
                self.assertLessEqual(arms["sample"][field], arms["eligible"][field])
                self.assertLessEqual(arms["eligible"][field], arms["full"][field])
