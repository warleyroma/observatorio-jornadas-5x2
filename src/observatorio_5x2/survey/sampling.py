import math

import numpy as np
import pandas as pd


class StratifiedSurveySampler:
    """
    Calculadora de tamanho amostral estratificado, alocação por estrato
    e pós-estratificação (raking) para alinhamento com a PNAD Contínua.

    Toda alocação é um planejamento amostral (estimativa de projeto), não um
    dado observado. Nenhum coeficiente é calibrado empiricamente aqui.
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
        """
        Aloca o tamanho amostral total pelos estratos proporcionalmente ao
        tamanho populacional, usando o método do maior resto (largest remainder).

        Regras aplicadas:
        - cada estrato recebe pelo menos `min_per_stratum` (piso), limitado ao
          tamanho da população do estrato (não se amostra mais do que existe);
        - se a soma dos mínimos efetivos exceder `total_sample_n`, levanta
          ValueError (não há alocação viável);
        - qualquer resto é redistribuído pelos estratos com maiores partes
          fracionárias (maior resto), preservando a soma total igual a
          `total_sample_n`;
        - `base_sampling_weight` = população do estrato / alocação do estrato.

        Retorna DataFrame com colunas `pop_share`, `allocated_n` e
        `base_sampling_weight` acrescidas às colunas originais.
        """
        df = population_strata.copy().reset_index(drop=True)
        if strata_col not in df.columns:
            raise ValueError(f"Coluna de estrato ausente: {strata_col!r}")
        if pop_count_col not in df.columns:
            raise ValueError(f"Coluna de população ausente: {pop_count_col!r}")
        if not isinstance(total_sample_n, (int, np.integer)) or total_sample_n < 0:
            raise ValueError("total_sample_n deve ser um inteiro não negativo.")
        if not isinstance(min_per_stratum, (int, np.integer)) or min_per_stratum < 0:
            raise ValueError("min_per_stratum deve ser um inteiro não negativo.")

        total_sample_n = int(total_sample_n)
        min_per_stratum = int(min_per_stratum)

        pops = df[pop_count_col].astype(float).to_numpy()
        if (pops < 0).any():
            raise ValueError("Populações de estrato não podem ser negativas.")
        total_pop = float(pops.sum())
        if total_pop <= 0:
            raise ValueError("População total nos estratos deve ser positiva.")

        n = len(df)
        effective_min = np.minimum(min_per_stratum, pops)
        if effective_min.sum() > total_sample_n:
            raise ValueError(
                "Soma dos mínimos por estrato "
                f"({int(effective_min.sum())}) excede total_sample_n ({total_sample_n}). "
                "Reduza min_per_stratum ou aumente total_sample_n."
            )

        # Alocação proporcional por maior resto (soma total preservada).
        exact = pops / total_pop * total_sample_n
        floors = np.floor(exact).astype(int)
        remainder = exact - floors
        seats_left = int(total_sample_n - int(floors.sum()))
        allocated = floors.copy()
        if seats_left > 0:
            order = np.argsort(-remainder, kind="stable")
            for i in order[:seats_left]:
                allocated[i] += 1

        # Aplica o piso (mínimo por estrato), limitado à população do estrato.
        allocated = np.maximum(allocated, effective_min)

        # Se o piso fez a soma ultrapassar total_sample_n, retira o excesso de
        # estratos que estão acima do seu mínimo, sem descer abaixo dele.
        excess = int(allocated.sum() - total_sample_n)
        if excess > 0:
            can_reduce = allocated > effective_min
            order = np.argsort(-allocated, kind="stable")
            idx = 0
            while excess > 0 and idx < n:
                i = int(order[idx])
                if can_reduce[i]:
                    cut = min(int(allocated[i] - effective_min[i]), excess)
                    allocated[i] -= cut
                    excess -= cut
                idx += 1
            if excess > 0:
                raise ValueError(
                    "Não foi possível viabilizar os mínimos de estrato dentro de "
                    f"total_sample_n ({total_sample_n})."
                )

        allocated = allocated.astype(int)
        df["pop_share"] = pops / total_pop
        df["allocated_n"] = allocated
        with np.errstate(divide="ignore", invalid="ignore"):
            df["base_sampling_weight"] = np.where(
                allocated > 0, pops / np.maximum(allocated, 1), np.nan
            )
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

    @staticmethod
    def rake_with_diagnostics(
        sample_df: pd.DataFrame,
        margins: dict[str, dict[str, float]],
        initial_weight_col: str = "base_weight",
        max_iter: int = 50,
        tol: float = 1e-6,
    ) -> dict:
        """
        Executa pós-estratificação iterativa (raking) e retorna os pesos
        calibrados junto com um diagnóstico da convergência e qualidade dos pesos.

        Diagnóstico inclui: convergência, iterações realizadas, mudança relativa
        máxima, margens alcançadas vs. alvo, diferenças, estatísticas dos pesos
        (mín/máx/média/desvio/CV), tamanho amostral efetivo (ESS) e sua razão
        sobre n, e contagem de pesos extremos (acima de 10× a mediana).

        Retorna dicionário com chaves "weights" (pd.Series) e "diagnostics" (dict).
        """
        if initial_weight_col in sample_df.columns:
            weights = sample_df[initial_weight_col].astype(float).to_numpy().copy()
        else:
            weights = np.ones(len(sample_df), dtype=float)
        if (weights <= 0).any():
            raise ValueError("Pesos iniciais devem ser estritamente positivos.")

        for col in margins:
            if col not in sample_df.columns:
                raise ValueError(f"Coluna de margem ausente na amostra: {col!r}")

        n = len(sample_df)
        iterations = 0
        converged = False
        max_rel = np.inf
        for it in range(1, int(max_iter) + 1):
            prev = weights.copy()
            for col, target_totals in margins.items():
                for category, target_sum in target_totals.items():
                    mask = (sample_df[col] == category).to_numpy()
                    current = float(weights[mask].sum())
                    if current > 0:
                        weights[mask] *= target_sum / current
            iterations = it
            max_rel = float(np.max(np.abs(weights - prev) / np.maximum(prev, 1e-12)))
            if max_rel < float(tol):
                converged = True
                break

        w = pd.Series(weights, index=sample_df.index, name="calibrated_weight")

        # Margens alcançadas vs. alvo.
        achieved: dict[str, dict[str, float]] = {}
        differences: dict[str, dict[str, float]] = {}
        max_abs_diff = 0.0
        for col, target_totals in margins.items():
            achieved[col] = {}
            differences[col] = {}
            grouped = w.groupby(sample_df[col]).sum()
            for category, target in target_totals.items():
                got = float(grouped.get(category, 0.0))
                achieved[col][category] = got
                diff = got - float(target)
                differences[col][category] = diff
                max_abs_diff = max(max_abs_diff, abs(diff))

        mean_w = float(w.mean())
        std_w = float(w.std(ddof=0))
        cv = std_w / mean_w if mean_w > 0 else float("inf")
        ess = float(w.sum() ** 2 / float((w ** 2).sum())) if float((w ** 2).sum()) > 0 else 0.0
        median_w = float(w.median())
        extreme_threshold = 10.0 * median_w if median_w > 0 else float("inf")
        extreme_count = int((w > extreme_threshold).sum())

        diagnostics = {
            "converged": bool(converged),
            "iterations": int(iterations),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "max_relative_change": max_rel,
            "achieved_margins": achieved,
            "target_margins": {k: dict(v) for k, v in margins.items()},
            "differences": differences,
            "max_abs_difference": float(max_abs_diff),
            "weight_min": float(w.min()),
            "weight_max": float(w.max()),
            "weight_mean": mean_w,
            "weight_std": std_w,
            "weight_cv": float(cv),
            "ess": ess,
            "ess_ratio": float(ess / n) if n > 0 else 0.0,
            "extreme_weight_count": extreme_count,
            "extreme_weight_threshold": float(extreme_threshold),
            "n": int(n),
        }
        return {"weights": w, "diagnostics": diagnostics}
