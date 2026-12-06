"""Pipeline tests (no Flask needed). Run from the project root: python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from analysis import config, loading, processing, stats
from analysis.errors import (DatasetNotFoundError, EmptySubsetError, InsufficientDataError,
                             MissingColumnsError)


class StatsTests(unittest.TestCase):
    def test_sample_statistics_match_numpy(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
        d = stats.describe_variable(x)
        self.assertAlmostEqual(d["variance"], np.var(x, ddof=1))
        self.assertAlmostEqual(d["std"], np.std(x, ddof=1))
        self.assertEqual(d["median"], 3.0)

    def test_skewness_matches_scipy(self):
        from scipy.stats import skew
        x = np.random.default_rng(1).gamma(2.0, size=200)
        self.assertAlmostEqual(stats.describe_variable(x)["skewness"], float(skew(x)), places=9)

    def test_constant_variable_has_no_skewness_or_correlation(self):
        d = stats.describe_variable([100, 100, 100, 100])
        self.assertTrue(d["constant"])
        self.assertIsNone(d["skewness"])
        c = stats.correlation_pair([100, 100, 100, 100], [1, 2, 3, 4])
        self.assertIsNone(c["pearson"])
        self.assertIn("constant", c["note"])

    def test_single_observation_has_no_variance(self):
        d = stats.describe_variable([5.0])
        self.assertIsNone(d["variance"])

    def test_empty_sample_raises(self):
        with self.assertRaises(InsufficientDataError):
            stats.describe_variable([np.nan])

    def test_perfect_correlation(self):
        c = stats.correlation_pair([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(c["pearson"], 1.0)
        self.assertAlmostEqual(c["spearman"], 1.0)


class PipelineStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, cls.meta = loading.load_dataset()
        cls.raw = raw
        cls.std, cls.report = loading.standardize(raw)

    def test_row_counts_are_traceable(self):
        subset, steps = processing.apply_filter(self.std)
        self.assertEqual(steps[0]["rows_in"], len(self.raw))
        self.assertEqual(steps[-1]["rows_out"], len(subset))
        cleaned, summary = processing.clean_data(subset)
        self.assertEqual(summary["rows_out"], len(cleaned))
        self.assertEqual(set(cleaned["workload_type"]), set(config.GROUPS))

    def test_original_data_not_modified(self):
        again = pd.read_csv(config.TELEMETRY_FILE)
        self.assertEqual(len(again), len(self.raw))

    def test_missing_values_are_removed_not_imputed(self):
        subset, _ = processing.apply_filter(self.std)
        broken = subset.copy()
        broken.loc[broken.index[:3], "temperature_c"] = np.nan
        cleaned, summary = processing.clean_data(broken)
        self.assertEqual(summary["rows_removed_missing"], 3)
        self.assertFalse(cleaned["temperature_c"].isna().any())

    def test_duplicates_and_invalid_values(self):
        subset, _ = processing.apply_filter(self.std)
        extra = pd.concat([subset, subset.iloc[[0]]], ignore_index=True)
        extra.loc[extra.index[5], "temperature_c"] = 400.0
        cleaned, summary = processing.clean_data(extra)
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual(summary["rows_removed_invalid"], 1)

    def test_empty_subset_raises(self):
        spec = {**config.SUBSET_FILTER, "workload_type": ["nonexistent"]}
        with self.assertRaises(EmptySubsetError):
            processing.apply_filter(self.std, spec)

    def test_too_few_rows_raises(self):
        subset, _ = processing.apply_filter(self.std)
        tiny = subset.groupby("workload_type").head(5)
        with self.assertRaises(InsufficientDataError):
            processing.clean_data(tiny)

    def test_bad_values_are_counted_as_conversion_failures(self):
        bad = self.raw.copy()
        bad["temperature_c"] = bad["temperature_c"].astype(object)
        bad.loc[bad.index[0], "temperature_c"] = "hot"
        _, report = loading.standardize(bad)
        self.assertEqual(report["numeric_failures"]["temperature_c"], 1)

    def test_missing_file_and_columns(self):
        from pathlib import Path
        with self.assertRaises(DatasetNotFoundError):
            loading.load_dataset(Path("nope.csv"), config.METADATA_FILE)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.csv"
            self.raw.drop(columns=["clock_sm_mhz"]).to_csv(path, index=False)
            with self.assertRaises(MissingColumnsError):
                loading.load_dataset(path, config.METADATA_FILE)

    def test_no_thermal_flags_in_subset(self):
        subset, _ = processing.apply_filter(self.std)
        cleaned, _ = processing.clean_data(subset)
        thr = stats.throttle_summary(cleaned)
        self.assertEqual(sum(v["thermal_any_active"] for v in thr.values()), 0)


if __name__ == "__main__":
    unittest.main()
