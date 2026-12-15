import math
import numpy as np
import pandas as pd


class StratifiedSurveySampler:
    """
    Calculadora de tamanho amostral estratificado, alocação por estrato
    e pós-estratificação (raking) para alinhamento com a PNAD Contínua.
    """

    @staticmethod
    def compute_sample_size(
        margin_of_error: float = 0.015,
        confidence_z: float = 1.96,
        expected_proportion: float = 0.5,
        design_effect: float = 1.5,
        expected_attrition_t12: float = 0.35,
    ) -> dict[str, int]:
        if not (0 < margin_of_error < 0.2):
            raise ValueError("margin_of_error deve estar entre 0 e 0.2.")
        if not (0 <= expected_attrition_t12 < 0.9):
            raise ValueError("expected_attrition_t12 deve estar entre 0 e 0.9.")

        n_srs = (confidence_z**2 * expected_proportion * (1.0 - expected_proportion)) / (margin_of_error**2)
        n_valid_t12 = math.ceil(n_srs * design_effect)
        n_target_t0 = math.ceil(n_valid_t12 / (1.0 - expected_attrition_t12))

        return {
            "n_simple_random_base": math.ceil(n_srs),
            "n_required_valid_t12": n_valid_t12,
            "n_target_recruitment_t0": n_target_t0,
        }

    @staticmethod
    def allocate_proportional_strata(
        population_strata: pd.DataFrame,
        strata_col: str,
        pop_count_col: str,
        total_sample_n: int,
        min_per_stratum: int = 30,
    ) -> pd.DataFrame:
        df = population_strata.copy()
        total_pop = df[pop_count_col].sum()
        if total_pop <= 0:
            raise ValueError("População total nos estratos deve ser positiva.")

        df["pop_share"] = df[pop_count_col] / total_pop
        raw_alloc = np.maximum(min_per_stratum, np.round(df["pop_share"] * total_sample_n)).astype(int)
        df["allocated_n"] = raw_alloc
        df["base_sampling_weight"] = df[pop_count_col] / df["allocated_n"]
        return df

    @staticmethod
    def rake_post_stratification(
        sample_df: pd.DataFrame,
        margins: dict[str, dict[str, float]],
        initial_weight_col: str = "base_weight",
        max_iter: int = 50,
        tol: float = 1e-6,
    ) -> pd.Series:
        if initial_weight_col in sample_df.columns:
            weights = sample_df[initial_weight_col].astype(float).to_numpy().copy()
        else:
            weights = np.ones(len(sample_df), dtype=float)

        for _ in range(max_iter):
            prev_weights = weights.copy()
            for col, target_totals in margins.items():
                for category, target_sum in target_totals.items():
                    mask = (sample_df[col] == category).to_numpy()
                    current_sum = weights[mask].sum()
                    if current_sum > 0:
                        weights[mask] *= target_sum / current_sum

            max_rel_diff = np.max(np.abs(weights - prev_weights) / np.maximum(prev_weights, 1e-12))
            if max_rel_diff < tol:
                break

        return pd.Series(weights, index=sample_df.index, name="calibrated_weight")
