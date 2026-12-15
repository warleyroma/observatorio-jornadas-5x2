import unittest
import pandas as pd
import numpy as np
from observatorio_5x2.survey.sampling import StratifiedSurveySampler


class TestAllocateProportionalStrata(unittest.TestCase):
    def _strata_df(self):
        return pd.DataFrame({
            "strato": ["A", "B", "C"],
            "pop": [1000, 2000, 3000],
        })

    def test_allocated_sums_to_total(self):
        df = StratifiedSurveySampler.allocate_proportional_strata(
            self._strata_df(), "strato", "pop", total_sample_n=300, min_per_stratum=30
        )
        self.assertEqual(int(df["allocated_n"].sum()), 300)
        self.assertTrue((df["allocated_n"] >= 0).all())

    def test_proportional_allocation(self):
        df = StratifiedSurveySampler.allocate_proportional_strata(
            self._strata_df(), "strato", "pop", total_sample_n=300, min_per_stratum=1
        )
        # total pop = 6000; A=1000/6000*300=50, B=100, C=150
        alloc = dict(zip(df["strato"], df["allocated_n"]))
        self.assertEqual(alloc["A"], 50)
        self.assertEqual(alloc["B"], 100)
        self.assertEqual(alloc["C"], 150)

    def test_min_per_stratum_capped_at_population(self):
        df = StratifiedSurveySampler.allocate_proportional_strata(
            self._strata_df(), "strato", "pop", total_sample_n=300, min_per_stratum=100
        )
        # A pop=1000 -> min effective 100, fine; none capped below pop here.
        alloc = dict(zip(df["strato"], df["allocated_n"]))
        self.assertTrue(all(alloc[s] <= pop for s, pop in zip(df["strato"], df["pop"])))

    def test_minima_exceeding_total_raises(self):
        with self.assertRaises(ValueError):
            StratifiedSurveySampler.allocate_proportional_strata(
                self._strata_df(), "strato", "pop", total_sample_n=50, min_per_stratum=30
            )  # 3*30=90 > 50

    def test_negative_population_raises(self):
        df = pd.DataFrame({"strato": ["A"], "pop": [-5]})
        with self.assertRaises(ValueError):
            StratifiedSurveySampler.allocate_proportional_strata(df, "strato", "pop", 100)


class TestRakeWithDiagnostics(unittest.TestCase):
    def _sample_df(self):
        return pd.DataFrame({
            "sexo": ["M", "M", "F", "F", "F"],
            "idade": ["jovem", "jovem", "idoso", "idoso", "idoso"],
            "base_weight": [1.0, 1.0, 1.0, 1.0, 1.0],
        })

    def test_returns_weights_and_diagnostics(self):
        margins = {
            "sexo": {"M": 2.0, "F": 3.0},
            "idade": {"jovem": 2.0, "idoso": 3.0},
        }
        out = StratifiedSurveySampler.rake_with_diagnostics(
            self._sample_df(), margins, initial_weight_col="base_weight"
        )
        self.assertIn("weights", out)
        self.assertIn("diagnostics", out)
        d = out["diagnostics"]
        self.assertIn("converged", d)
        self.assertIn("iterations", d)
        self.assertIn("ess", d)
        self.assertIn("ess_ratio", d)
        self.assertIn("weight_cv", d)
        self.assertIn("extreme_weight_count", d)
        self.assertIn("achieved_margins", d)
        self.assertIn("target_margins", d)
        self.assertIn("differences", d)
        self.assertEqual(len(out["weights"]), 5)

    def test_raking_reaches_target_margins(self):
        margins = {
            "sexo": {"M": 2.0, "F": 3.0},
            "idade": {"jovem": 2.0, "idoso": 3.0},
        }
        out = StratifiedSurveySampler.rake_with_diagnostics(
            self._sample_df(), margins, initial_weight_col="base_weight"
        )
        d = out["diagnostics"]
        self.assertTrue(d["converged"])
        # Diferenças entre margem alcançada e alvo devem ser pequenas
        for col, cats in d["differences"].items():
            for cat, diff in cats.items():
                self.assertLessEqual(abs(diff), 1e-4)

    def test_missing_margin_column_raises(self):
        with self.assertRaises(ValueError):
            StratifiedSurveySampler.rake_with_diagnostics(
                self._sample_df(), {"inexistente": {"x": 1.0}},
            )

    def test_non_positive_initial_weights_raise(self):
        df = pd.DataFrame({"sexo": ["M", "F"], "w": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            StratifiedSurveySampler.rake_with_diagnostics(
                df, {"sexo": {"M": 1.0, "F": 1.0}}, initial_weight_col="w",
            )


if __name__ == "__main__":
    unittest.main()
