import unittest
import pandas as pd
from observatorio_5x2.validation.quality import DataQualityAuditor


class TestDataQualityAuditor(unittest.TestCase):
    def _df(self):
        return pd.DataFrame({
            "id": [1, 2, 3, 4],
            "score": [10.0, 20.0, 30.0, 40.0],
            "regime": ["6x1", "5x2", "5x2", "6x1"],
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        })

    def test_passed_when_no_duplicates_and_no_out_of_bounds(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(df, key_columns=["id"])
        self.assertTrue(res["passed"])
        self.assertEqual(res["total_rows"], 4)
        self.assertEqual(res["duplicate_key_rows"], 0)

    def test_duplicate_keys_fail(self):
        df = pd.DataFrame({"id": [1, 1, 2], "score": [1.0, 2.0, 3.0]})
        res = DataQualityAuditor.audit_dataframe(df, key_columns=["id"])
        self.assertFalse(res["passed"])
        self.assertEqual(res["duplicate_key_rows"], 1)

    def test_out_of_bounds_fail(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], numeric_bounds={"score": (0.0, 35.0)},
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["out_of_bounds_violations"]["score"], 1)  # 40 > 35

    def test_schema_check_expected_columns(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], expected_columns=["id", "score", "regime", "date", "extra"],
        )
        self.assertFalse(res["schema_check"]["passed"])
        self.assertIn("extra", res["schema_check"]["missing"])

    def test_type_check_numeric(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], column_types={"score": "numeric", "regime": "categorical"},
        )
        self.assertTrue(res["type_check"]["passed"])
        self.assertTrue(res["type_check"]["details"]["score"])

    def test_domain_check(self):
        df = self._df()
        # Todos os valores de regime estão entre os permitidos -> passed True
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], domains={"regime": ["6x1", "5x2", "5x1"]},
        )
        self.assertTrue(res["domain_check"]["passed"])
        # Valor fora do domínio -> passed False e detalha inválidos
        res2 = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], domains={"regime": ["6x1"]},
        )
        self.assertFalse(res2["domain_check"]["passed"])
        self.assertIn("5x2", res2["domain_check"]["details"]["regime"]["invalid_values"])

    def test_temporal_consistency(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], date_column="date",
        )
        self.assertTrue(res["temporal_consistency"]["passed"])
        self.assertEqual(res["temporal_consistency"]["details"]["min_date"], "2024-01-01")
        self.assertEqual(res["temporal_consistency"]["details"]["max_date"], "2024-01-04")

    def test_extremes_informative(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], extreme_bounds={"score": (0.0, 100.0)},
        )
        self.assertTrue(res["extremes"]["passed"])  # extremes are informative only
        self.assertEqual(res["extremes"]["details"]["score"]["extreme_count"], 0)

    def test_coverage_check(self):
        df = self._df()
        res = DataQualityAuditor.audit_dataframe(
            df, key_columns=["id"], coverage_column="regime",
            coverage_periods=["6x1", "5x2"],
        )
        self.assertTrue(res["coverage"]["passed"])
        self.assertEqual(res["coverage"]["details"]["coverage_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()
