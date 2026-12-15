from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class MethodExecutionReport:
    method_name: str
    purpose: str
    required_data: list[str]
    identification_assumptions: list[str]
    assumptions_checked: dict[str, bool | float | str]
    limitations: list[str]
    evidence_status: str  # "descriptive_association", "causal_estimate", "exploratory_estimate"
    estimates: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


class CausalAndStatisticalEngine:
    """
    Motor estatístico e de inferência causal para análise de jornadas (6x1 vs 5x2).
    Não trata correlação como causalidade e exige verificação explícita de pressupostos.
    """

    @staticmethod
    def welch_t_test(group_a: pd.Series, group_b: pd.Series, label_a: str = "A", label_b: str = "B") -> dict:
        a = pd.to_numeric(group_a, errors="coerce").dropna().to_numpy(dtype=float)
        b = pd.to_numeric(group_b, errors="coerce").dropna().to_numpy(dtype=float)
        if len(a) < 2 or len(b) < 2:
            raise ValueError("Cada grupo deve conter ao menos 2 observações válidas para o teste t de Welch.")

        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
        mean_diff = float(np.mean(a) - np.mean(b))
        pooled_sd = np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)))
        cohens_d = float(mean_diff / pooled_sd) if pooled_sd > 0 else 0.0

        return {
            "method": "Welch two-sample t-test",
            f"mean_{label_a}": float(np.mean(a)),
            f"mean_{label_b}": float(np.mean(b)),
            "mean_diff_A_minus_B": mean_diff,
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "cohens_d": cohens_d,
            "n_A": int(len(a)),
            "n_B": int(len(b)),
            "evidence_status": "descriptive_comparison",
        }

    @staticmethod
    def difference_in_differences(
        df: pd.DataFrame,
        outcome_col: str,
        treated_col: str,
        post_col: str,
    ) -> MethodExecutionReport:
        """
        Estima o efeito médio do tratamento sobre os tratados (ATT) em desenho 2x2
        (Treated x Post) via mínimos quadrados ordinários (OLS).
        """
        needed = [outcome_col, treated_col, post_col]
        for col in needed:
            if col not in df.columns:
                raise ValueError(f"Coluna obrigatória ausente: {col}")

        work = df[needed].dropna().copy()
        y = work[outcome_col].to_numpy(dtype=float)
        d = work[treated_col].to_numpy(dtype=float)
        t = work[post_col].to_numpy(dtype=float)
        dt = d * t

        # Matriz de desenho [1, D, T, D*T]
        X = np.column_stack([np.ones(len(y)), d, t, dt])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ beta

        n, k = X.shape
        dof = max(n - k, 1)
        sigma2 = float(np.sum(residuals**2) / dof)
        cov_beta = sigma2 * np.linalg.pinv(X.T @ X)
        se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))

        att = float(beta[3])
        se_att = float(se_beta[3])
        t_att = float(att / se_att) if se_att > 0 else 0.0
        p_att = float(2 * (1 - stats.t.cdf(abs(t_att), df=dof)))

        # Verificação básica de suporte nas 4 células (D in {0,1}, T in {0,1})
        cell_counts = {
            "control_pre": int(np.sum((d == 0) & (t == 0))),
            "control_post": int(np.sum((d == 0) & (t == 1))),
            "treated_pre": int(np.sum((d == 1) & (t == 0))),
            "treated_post": int(np.sum((d == 1) & (t == 1))),
        }
        has_full_support = all(cnt >= 5 for cnt in cell_counts.values())

        return MethodExecutionReport(
            method_name="Difference-in-Differences (2x2 OLS)",
            purpose="Estimar o efeito causal médio (ATT) da transição de escala sobre o desfecho ao longo do tempo.",
            required_data=[outcome_col, treated_col, post_col],
            identification_assumptions=[
                "Tendências paralelas entre grupo tratado e controle na ausência da mudança de escala.",
                "Ausência de efeitos de antecipação antes do período pós.",
                "SUTVA: ausência de transbordamento relevante entre tratados e controles.",
            ],
            assumptions_checked={
                "has_minimum_cell_support_n_ge_5": has_full_support,
                "cell_counts": str(cell_counts),
                "residual_df": int(dof),
            },
            limitations=[
                "Não testa diretamente tendências paralelas sem múltiplos períodos pré-intervenção.",
                "Sujeito a viés se houver choques específicos do grupo tratado no período pós.",
            ],
            evidence_status="causal_estimate" if has_full_support else "exploratory_estimate",
            estimates={
                "att_estimate": att,
                "std_error": se_att,
                "t_stat": t_att,
                "p_value": p_att,
                "ci95_low": float(att - 1.96 * se_att),
                "ci95_high": float(att + 1.96 * se_att),
            },
        )

    @staticmethod
    def propensity_score_ipw_ate(
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        covariate_cols: list[str],
        clip_bounds: tuple[float, float] = (0.05, 0.95),
    ) -> MethodExecutionReport:
        """
        Estima o Efeito Médio do Tratamento (ATE) via ponderação pelo inverso
        do escore de propensão (IPW) usando regressão logística ajustada por gradiente.
        """
        cols = [outcome_col, treatment_col] + list(covariate_cols)
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"Coluna ausente: {c}")

        work = df[cols].dropna().copy()
        y = work[outcome_col].to_numpy(dtype=float)
        t = work[treatment_col].to_numpy(dtype=float)
        X_cov = work[covariate_cols].to_numpy(dtype=float)

        # Padronização das covariáveis para estabilidade numérica
        mu = np.mean(X_cov, axis=0)
        sd = np.std(X_cov, axis=0)
        sd = np.where(sd == 0, 1.0, sd)
        X_std = np.column_stack([np.ones(len(t)), (X_cov - mu) / sd])

        # Ajuste logístico via Newton-Raphson / IRLS
        w_coef = np.zeros(X_std.shape[1], dtype=float)
        for _ in range(25):
            logits = np.clip(X_std @ w_coef, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = X_std.T @ (t - p) - 1e-3 * w_coef
            W_diag = np.maximum(p * (1.0 - p), 1e-6)
            H = (X_std.T * W_diag) @ X_std + 1e-3 * np.eye(X_std.shape[1])
            step = np.linalg.solve(H, grad)
            w_coef += step
            if np.max(np.abs(step)) < 1e-7:
                break

        ps = 1.0 / (1.0 + np.exp(-np.clip(X_std @ w_coef, -20.0, 20.0)))
        ps_clipped = np.clip(ps, clip_bounds[0], clip_bounds[1])

        overlap_ok = bool(np.min(ps) > 0.02 and np.max(ps) < 0.98)

        # Estimador IPW normalizado de Hájek para ATE
        w1 = t / ps_clipped
        w0 = (1.0 - t) / (1.0 - ps_clipped)
        mu1 = float(np.sum(w1 * y) / np.sum(w1))
        mu0 = float(np.sum(w0 * y) / np.sum(w0))
        ate = float(mu1 - mu0)

        return MethodExecutionReport(
            method_name="Propensity Score Weighting (IPW / Hájek ATE)",
            purpose="Estimar o efeito médio da escala/intervenção (ATE) balanceando covariáveis observadas.",
            required_data=[outcome_col, treatment_col] + list(covariate_cols),
            identification_assumptions=[
                "Ignorabilidade condicional: ausência de confundidores não observados dado X.",
                "Sobreposição (positivity): 0 < P(T=1|X) < 1 para toda a distribuição relevante.",
                "Especificação funcional adequada do escore de propensão.",
            ],
            assumptions_checked={
                "overlap_within_0_02_to_0_98": overlap_ok,
                "ps_min_raw": float(np.min(ps)),
                "ps_max_raw": float(np.max(ps)),
                "clip_bounds": str(clip_bounds),
            },
            limitations=[
                "Não corrige confundimento não observado (ex.: motivação individual ou políticas internas não medidas).",
                "Pesos extremos podem aumentar variância em amostras pequenas.",
            ],
            evidence_status="causal_estimate" if overlap_ok else "exploratory_estimate",
            estimates={
                "ate_ipw": ate,
                "weighted_mean_treated": mu1,
                "weighted_mean_control": mu0,
            },
        )

    @staticmethod
    def subgroup_heterogeneity(
        df: pd.DataFrame,
        group_col: str,
        outcome_col: str,
        treatment_col: str,
    ) -> pd.DataFrame:
        """Calcula diferenças médias ajustadas por grupo (análise de heterogeneidade / CATE descritivo)."""
        rows = []
        for g_val, sub in df.groupby(group_col, dropna=False):
            t1 = pd.to_numeric(sub.loc[sub[treatment_col] == 1, outcome_col], errors="coerce").dropna()
            t0 = pd.to_numeric(sub.loc[sub[treatment_col] == 0, outcome_col], errors="coerce").dropna()
            if len(t1) > 0 and len(t0) > 0:
                diff = float(t1.mean() - t0.mean())
            else:
                diff = np.nan
            rows.append(
                {
                    "subgroup_col": group_col,
                    "subgroup_value": str(g_val),
                    "n_treated": int(len(t1)),
                    "n_control": int(len(t0)),
                    "mean_treated": float(t1.mean()) if len(t1) > 0 else np.nan,
                    "mean_control": float(t0.mean()) if len(t0) > 0 else np.nan,
                    "diff_treated_minus_control": diff,
                    "evidence_status": "subgroup_association_or_estimate",
                }
            )
        return pd.DataFrame(rows)
