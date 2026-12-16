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
    # --- Campos de validade científica estendida ---
    pre_period_count: int | None = None
    post_period_count: int | None = None
    parallel_trends_test: dict | None = None
    balance_diagnostics: dict | None = None
    bootstrap_se: dict | None = None
    trimmed_observations: int = 0
    support_common_ok: bool | None = None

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
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        n_a, n_b = len(a), len(b)

        # Desvio padrão pooled (variâncias assumidas iguais) — mantido para referência.
        pooled_sd = np.sqrt(0.5 * (var_a + var_b))
        cohens_d_pooled = float(mean_diff / pooled_sd) if pooled_sd > 0 else 0.0

        # Cohen's d ajustado para variâncias desiguais: delta de Glass usando o
        # desvio padrão do grupo de referência (label_b = controle) como denominador.
        # É o denominador coerente com o pressuposto de variâncias desiguais do Welch.
        control_sd = np.sqrt(var_b) if var_b > 0 else 0.0
        cohens_d_glass = float(mean_diff / control_sd) if control_sd > 0 else 0.0

        return {
            "method": "Welch two-sample t-test",
            f"mean_{label_a}": float(np.mean(a)),
            f"mean_{label_b}": float(np.mean(b)),
            "mean_diff_A_minus_B": mean_diff,
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "cohens_d": cohens_d_glass,
            "cohens_d_pooled": cohens_d_pooled,
            "cohens_d_note": "d de Cohen calculado com desvio padrão do grupo controle (Glass's delta), coerente com variâncias desiguais do Welch.",
            "n_A": int(n_a),
            "n_B": int(n_b),
            "evidence_status": "descriptive_comparison",
        }

    @staticmethod
    def _t_critical_95(dof: int) -> float:
        """Quantil de 97,5% da distribuição t de Student para intervalos de confiança."""
        return float(stats.t.ppf(0.975, df=max(dof, 1)))

    @staticmethod
    def difference_in_differences(
        df: pd.DataFrame,
        outcome_col: str,
        treated_col: str,
        post_col: str,
        has_multiple_pre_periods: bool = False,
    ) -> MethodExecutionReport:
        """
        Estima o efeito médio do tratamento sobre os tratados (ATT) em desenho 2x2
        (Treated x Post) via mínimos quadrados ordinários (OLS).

        Parameters
        ----------
        has_multiple_pre_periods : bool
            Indica se o desenho possui múltiplos períodos pré-intervenção,
            permitindo teste de tendências paralelas. Com um único pré e um único
            pós, o status permanece como exploratory_estimate mesmo com suporte
            mínimo nas células.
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

        # Critério de IC com distribuição t de Student (não 1,96 da normal).
        t_crit = CausalAndStatisticalEngine._t_critical_95(dof)
        ci95_low = float(att - t_crit * se_att)
        ci95_high = float(att + t_crit * se_att)

        # Verificação básica de suporte nas 4 células (D in {0,1}, T in {0,1})
        cell_counts = {
            "control_pre": int(np.sum((d == 0) & (t == 0))),
            "control_post": int(np.sum((d == 0) & (t == 1))),
            "treated_pre": int(np.sum((d == 1) & (t == 0))),
            "treated_post": int(np.sum((d == 1) & (t == 1))),
        }
        has_full_support = all(cnt >= 5 for cnt in cell_counts.values())

        # Teste de tendências paralelas só é possível com múltiplos períodos pré.
        parallel_trends_test = None
        if has_multiple_pre_periods:
            parallel_trends_test = {
                "testable": False,
                "note": "Múltiplos períodos pré declarados, mas o modelo 2x2 agrega todos em um único pré; teste de tendências não executado neste desenho.",
            }
        else:
            parallel_trends_test = {
                "testable": False,
                "note": "Não testável com um único período pré e um único pós. Suporte de células (n >= 5) não valida paralelismo de tendências.",
            }

        # O status causal exige múltiplos períodos pré (ou encaminhamento a event_study).
        # Com um único pré/pós, mesmo com suporte mínimo, classificamos como exploratory.
        evidence_status = (
            "causal_estimate"
            if (has_full_support and has_multiple_pre_periods)
            else "exploratory_estimate"
        )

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
                "has_multiple_pre_periods": bool(has_multiple_pre_periods),
                "parallel_trends_testable": bool(parallel_trends_test["testable"]),
            },
            limitations=[
                "Não testa diretamente tendências paralelas sem múltiplos períodos pré-intervenção.",
                "Sujeito a viés se houver choques específicos do grupo tratado no período pós.",
                "Intervalos de confiança usam quantil t-Student com dof = n - k.",
            ],
            evidence_status=evidence_status,
            pre_period_count=1,
            post_period_count=1,
            parallel_trends_test=parallel_trends_test,
            estimates={
                "att_estimate": att,
                "std_error": se_att,
                "t_stat": t_att,
                "p_value": p_att,
                "ci95_low": ci95_low,
                "ci95_high": ci95_high,
                "t_critical_95": t_crit,
            },
        )

    @staticmethod
    def _std_diff(
        treated_vals: np.ndarray,
        control_vals: np.ndarray,
        treated_weights: np.ndarray | None = None,
        control_weights: np.ndarray | None = None,
    ) -> float:
        """Diferença média padronizada (std diff) entre tratados e controles."""
        if treated_weights is None:
            treated_weights = np.ones_like(treated_vals)
        if control_weights is None:
            control_weights = np.ones_like(control_vals)

        treated_weights = np.asarray(treated_weights, dtype=float)
        control_weights = np.asarray(control_weights, dtype=float)

        tw_sum = treated_weights.sum()
        cw_sum = control_weights.sum()
        if tw_sum <= 0 or cw_sum <= 0:
            return float("nan")

        mean_t = float(np.sum(treated_weights * treated_vals) / tw_sum)
        mean_c = float(np.sum(control_weights * control_vals) / cw_sum)

        # Variância ponderada pooled
        var_t = float(np.sum(treated_weights * (treated_vals - mean_t) ** 2) / tw_sum)
        var_c = float(np.sum(control_weights * (control_vals - mean_c) ** 2) / cw_sum)
        pooled_sd = np.sqrt(0.5 * (var_t + var_c))
        if pooled_sd == 0:
            return 0.0
        return float((mean_t - mean_c) / pooled_sd)

    @staticmethod
    def propensity_score_ipw_ate(
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        covariate_cols: list[str],
        clip_bounds: tuple[float, float] = (0.05, 0.95),
        n_bootstrap: int = 0,
        seed: int = 42,
    ) -> MethodExecutionReport:
        """
        Estima o Efeito Médio do Tratamento (ATE) via ponderação pelo inverso
        do escore de propensão (IPW) usando regressão logística ajustada por gradiente.

        Parameters
        ----------
        n_bootstrap : int
            Número de réplicas bootstrap para erro-padrão do ATE (0 = não calcular).
        seed : int
            Semente para reprodução do bootstrap.
        """
        cols = [outcome_col, treatment_col] + list(covariate_cols)
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"Coluna ausente: {c}")

        work = df[cols].dropna().copy()
        y = work[outcome_col].to_numpy(dtype=float)
        t = work[treatment_col].to_numpy(dtype=float)
        X_cov = work[covariate_cols].to_numpy(dtype=float)
        n = len(y)

        # Padronização das covariáveis para estabilidade numérica
        mu = np.mean(X_cov, axis=0)
        sd = np.std(X_cov, axis=0)
        sd = np.where(sd == 0, 1.0, sd)
        X_std = np.column_stack([np.ones(len(t)), (X_cov - mu) / sd])

        # Ajuste logístico via Newton-Raphson / IRLS
        w_coef = np.zeros(X_std.shape[1], dtype=float)
        converged = False
        for _ in range(25):
            logits = np.clip(X_std @ w_coef, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = X_std.T @ (t - p) - 1e-3 * w_coef
            W_diag = np.maximum(p * (1.0 - p), 1e-6)
            H = (X_std.T * W_diag) @ X_std + 1e-3 * np.eye(X_std.shape[1])
            step = np.linalg.solve(H, grad)
            w_coef += step
            if np.max(np.abs(step)) < 1e-7:
                converged = True
                break

        ps = 1.0 / (1.0 + np.exp(-np.clip(X_std @ w_coef, -20.0, 20.0)))

        # Diagnóstico de suporte comum e clipping
        ps_min_raw = float(np.min(ps))
        ps_max_raw = float(np.max(ps))
        support_common_ok = bool(ps_min_raw > clip_bounds[0] and ps_max_raw < clip_bounds[1])

        ps_clipped = np.clip(ps, clip_bounds[0], clip_bounds[1])
        trimmed_observations = int(
            np.sum((ps < clip_bounds[0]) | (ps > clip_bounds[1]))
        )

        # Diagnóstico de balanço: std diff pré e pós-ponderação por covariável
        balance_pre: dict[str, float] = {}
        balance_post: dict[str, float] = {}
        w1 = t / ps_clipped
        w0 = (1.0 - t) / (1.0 - ps_clipped)
        for j, cov in enumerate(covariate_cols):
            cov_vals = X_cov[:, j]
            treated_mask = t == 1
            control_mask = t == 0
            balance_pre[cov] = CausalAndStatisticalEngine._std_diff(
                cov_vals[treated_mask], cov_vals[control_mask]
            )
            balance_post[cov] = CausalAndStatisticalEngine._std_diff(
                cov_vals[treated_mask],
                cov_vals[control_mask],
                treated_weights=w1[treated_mask],
                control_weights=w0[control_mask],
            )

        # Estimador IPW normalizado de Hájek para ATE
        mu1 = float(np.sum(w1 * y) / np.sum(w1))
        mu0 = float(np.sum(w0 * y) / np.sum(w0))
        ate = float(mu1 - mu0)

        # Erro-padrão por bootstrap (re-estima PS e ATE em cada réplica)
        bootstrap_se = None
        if n_bootstrap and n_bootstrap > 0:
            rng = np.random.default_rng(seed)
            ate_reps = np.zeros(n_bootstrap, dtype=float)
            for b in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                y_b = y[idx]
                t_b = t[idx]
                X_b = X_std[idx]
                # Re-estimar PS na amostra bootstrap
                w_b = np.zeros(X_b.shape[1], dtype=float)
                for _ in range(25):
                    logits_b = np.clip(X_b @ w_b, -20.0, 20.0)
                    p_b = 1.0 / (1.0 + np.exp(-logits_b))
                    grad_b = X_b.T @ (t_b - p_b) - 1e-3 * w_b
                    W_b = np.maximum(p_b * (1.0 - p_b), 1e-6)
                    H_b = (X_b.T * W_b) @ X_b + 1e-3 * np.eye(X_b.shape[1])
                    step_b = np.linalg.solve(H_b, grad_b)
                    w_b += step_b
                    if np.max(np.abs(step_b)) < 1e-7:
                        break
                ps_b = 1.0 / (1.0 + np.exp(-np.clip(X_b @ w_b, -20.0, 20.0)))
                ps_clip_b = np.clip(ps_b, clip_bounds[0], clip_bounds[1])
                w1_b = t_b / ps_clip_b
                w0_b = (1.0 - t_b) / (1.0 - ps_clip_b)
                mu1_b = float(np.sum(w1_b * y_b) / np.sum(w1_b))
                mu0_b = float(np.sum(w0_b * y_b) / np.sum(w0_b))
                ate_reps[b] = mu1_b - mu0_b
            bootstrap_se = {
                "se": float(np.std(ate_reps, ddof=1)) if n_bootstrap > 1 else 0.0,
                "n_replications": int(n_bootstrap),
                "ate_bootstrap_mean": float(np.mean(ate_reps)),
                "ate_bootstrap_std": float(np.std(ate_reps, ddof=1)) if n_bootstrap > 1 else 0.0,
                "ci95_bootstrap_low": float(np.percentile(ate_reps, 2.5)),
                "ci95_bootstrap_high": float(np.percentile(ate_reps, 97.5)),
            }

        overlap_ok = bool(np.min(ps) > 0.02 and np.max(ps) < 0.98)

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
                "support_common_within_clip_bounds": support_common_ok,
                "ps_min_raw": ps_min_raw,
                "ps_max_raw": ps_max_raw,
                "clip_bounds": str(clip_bounds),
                "logistic_converged": bool(converged),
                "trimmed_observations": trimmed_observations,
            },
            limitations=[
                "Não corrige confundimento não observado (ex.: motivação individual ou políticas internas não medidas).",
                "Pesos extremos podem aumentar variância em amostras pequenas.",
                "Std diff pós-ponderação avalia balanço apenas nas covariáveis modeladas.",
            ],
            evidence_status="causal_estimate" if (overlap_ok and support_common_ok) else "exploratory_estimate",
            estimates={
                "ate_ipw": ate,
                "weighted_mean_treated": mu1,
                "weighted_mean_control": mu0,
                "std_diff_pre_mean": float(np.mean(list(balance_pre.values()))) if balance_pre else 0.0,
                "std_diff_post_mean": float(np.mean(list(balance_post.values()))) if balance_post else 0.0,
            },
            balance_diagnostics={
                "std_diff_pre": balance_pre,
                "std_diff_post": balance_post,
                "max_std_diff_pre": float(max(abs(v) for v in balance_pre.values())) if balance_pre else 0.0,
                "max_std_diff_post": float(max(abs(v) for v in balance_post.values())) if balance_post else 0.0,
            },
            bootstrap_se=bootstrap_se,
            trimmed_observations=trimmed_observations,
            support_common_ok=support_common_ok,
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

    @staticmethod
    def mann_whitney_u(group_a: pd.Series, group_b: pd.Series, label_a: str = "A", label_b: str = "B", alpha: float = 0.05) -> dict:
        """
        Teste de Mann-Whitney U (Wilcoxon rank-sum): compara se duas amostras independentes
        são extraídas da mesma distribuição (hipótese nula de estocástica igualdade).
        É não paramétrico e NÃO é um estimador causal por si só.
        """
        a = pd.to_numeric(group_a, errors="coerce").dropna().to_numpy(dtype=float)
        b = pd.to_numeric(group_b, errors="coerce").dropna().to_numpy(dtype=float)
        if len(a) < 2 or len(b) < 2:
            raise ValueError("Cada grupo deve conter ao menos 2 observações válidas para o teste de Mann-Whitney U.")

        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        n_a, n_b = int(len(a)), int(len(b))
        # Correlação biserial-postos: +1 quando todo A > B, -1 quando todo A < B, 0 sem diferença.
        rank_biserial = (2.0 * float(u_stat)) / (n_a * n_b) - 1.0

        return {
            "method": "Mann-Whitney U test (Wilcoxon rank-sum)",
            f"median_{label_a}": float(np.median(a)),
            f"median_{label_b}": float(np.median(b)),
            "u_statistic": float(u_stat),
            "p_value": float(p_val),
            "rank_biserial_correlation": float(rank_biserial),
            "n_A": n_a,
            "n_B": n_b,
            "alpha": float(alpha),
            "significant_at_alpha": bool(p_val < alpha),
            "evidence_status": "descriptive_comparison",
            "limitations": [
                "Compara distribuições/estocástica, não diferença de médias.",
                "Não é um estimador causal; pressupõe amostras independentes e não trata confundidores.",
            ],
        }

    @staticmethod
    def _cluster_robust_vcov(
        X: np.ndarray,
        residuals: np.ndarray,
        clusters: np.ndarray,
    ) -> np.ndarray:
        """
        Matriz de variância-covariância robusta a clusters (cluster-robust, Arellano / Liang-Zeger).

        Agrupa observações por cluster (unidade), soma os escores (e_i * x_i) dentro
        de cada cluster, constrói o "meat" como soma dos produtos externos dos escores
        de cluster e aplica o sanduíche (X'X)^-1 meat (X'X)^-1 com ajuste de graus
        de liberdade.
        """
        n, k = X.shape
        xtx_inv = np.linalg.pinv(X.T @ X)
        unique_clusters = np.unique(clusters)
        n_clusters = len(unique_clusters)

        meat = np.zeros((k, k))
        for c in unique_clusters:
            mask = clusters == c
            scores = residuals[mask][:, None] * X[mask]  # shape (n_c, k)
            cluster_score = scores.sum(axis=0)  # shape (k,)
            meat += np.outer(cluster_score, cluster_score)

        # Ajuste de dof: (M / (M - 1)) * ((n - 1) / (n - k))
        dof_adj = (n_clusters / max(n_clusters - 1, 1)) * max((n - 1) / max(n - k, 1), 1.0)
        vcov = dof_adj * (xtx_inv @ meat @ xtx_inv)
        return vcov

    @staticmethod
    def ols_hc3_robust(y, X, feature_names: list[str] | None = None, alpha: float = 0.05) -> dict:
        """
        Regressão linear por Mínimos Quadrados Ordinários com erros-padrão robustos HC3
        (heteroscedasticidade-consistente de tipo 3). Corrige heterocedasticidade de forma
        assintótica; não corrige endogeneidade nem variáveis omitidas.
        """
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        n, k = X.shape
        if n < k + 1:
            raise ValueError("Observações insuficientes para o número de regressores.")
        if feature_names is None:
            feature_names = [f"x{j}" for j in range(k)]

        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ beta

        # Alavancagem h_i (diagonal da matriz do chapéu H = X (X'X)^-1 X')
        xtx_inv = np.linalg.pinv(X.T @ X)
        hat = X @ xtx_inv @ X.T
        h = np.clip(np.diag(hat), 0.0, 1.0 - 1e-9)

        # HC3: V = (X'X)^-1 [ sum e_i^2 / (1-h_i)^2 * x_i x_i' ] (X'X)^-1
        meat = np.zeros((k, k))
        for i in range(n):
            xi = X[i:i + 1, :]
            ei = float(residuals[i])
            weight = (ei ** 2) / ((1.0 - h[i]) ** 2)
            meat += weight * (xi.T @ xi)
        vcov = xtx_inv @ meat @ xtx_inv
        se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

        dof = max(n - k, 1)
        t_crit = CausalAndStatisticalEngine._t_critical_95(dof)
        results = []
        for j in range(k):
            t_stat = float(beta[j] / se[j]) if se[j] > 0 else 0.0
            p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=dof)))
            results.append({
                "feature": feature_names[j],
                "coef": float(beta[j]),
                "se_hc3": float(se[j]),
                "t_stat": t_stat,
                "p_value": p_val,
                "ci95_low": float(beta[j] - t_crit * se[j]),
                "ci95_high": float(beta[j] + t_crit * se[j]),
                "t_critical_95": t_crit,
            })

        return {
            "method": "OLS com erros-padrão robustos HC3 (heteroscedasticidade-consistente)",
            "n_obs": int(n),
            "n_params": int(k),
            "dof_residual": int(dof),
            "coefficients": results,
            "evidence_status": "associational_estimate",
            "limitations": [
                "HC3 corrige heterocedasticidade de forma assintótica, não endogeneidade nem variáveis omitidas.",
                "Pequenas amostras podem ter inferência instável mesmo com HC3.",
                "Intervalos usam quantil t-Student com dof = n - k.",
            ],
        }

    @staticmethod
    def multiple_comparisons_correction(p_values: list[float], alpha: float = 0.05, methods: tuple[str, ...] = ("bonferroni", "holm")) -> dict:
        """
        Correção de múltiplas comparações (controle da taxa de erro familiar - FWER).
        Suporta Bonferroni e Holm (step-down, mais potente). Retorna p-valor ajustado
        e hipótese rejeitada para cada teste original (mesma ordem de entrada).
        """
        p_vals = np.asarray([float(p) for p in p_values], dtype=float)
        m = int(len(p_vals))
        if m == 0:
            return {"n_hypotheses": 0, "alpha": float(alpha), "methods": {}}

        out: dict = {"n_hypotheses": m, "alpha": float(alpha), "methods": {}}
        order = np.argsort(p_vals)
        sorted_p = p_vals[order]

        if "bonferroni" in methods:
            p_adj_bonf = np.minimum(p_vals * m, 1.0)
            rejected_bonf = p_vals < (alpha / m)
            out["methods"]["bonferroni"] = {
                "adjusted_p_values": [float(x) for x in p_adj_bonf],
                "rejected": [bool(x) for x in rejected_bonf],
                "threshold": float(alpha / m),
            }

        if "holm" in methods:
            # Holm step-down: ajuste monotônico crescente nos p-ordenados.
            adj_sorted = np.zeros(m)
            running_max = 0.0
            for i in range(m):
                running_max = max(running_max, (m - i) * sorted_p[i])
                adj_sorted[i] = min(running_max, 1.0)
            p_adj_holm = np.empty(m)
            p_adj_holm[order] = adj_sorted

            # Rejeição step-down: rejeita até o primeiro não-rejeitado.
            rejected_holm = np.zeros(m, dtype=bool)
            for i in range(m):
                if sorted_p[i] < alpha / (m - i):
                    rejected_holm[order[i]] = True
                else:
                    break

            out["methods"]["holm"] = {
                "adjusted_p_values": [float(x) for x in p_adj_holm],
                "rejected": [bool(x) for x in rejected_holm],
                "thresholds": [float(alpha / (m - i)) for i in range(m)],
            }

        return out

    @staticmethod
    def event_study(
        df: pd.DataFrame,
        outcome_col: str,
        unit_col: str,
        time_col: str,
        event_col: str,
        pre_periods: int = 4,
        post_periods: int = 8,
        reference_period: int = -1,
        cluster_se: bool = True,
    ) -> dict:
        """
        Event study de efeitos dinâmicos (leads/lags) com efeitos fixos de unidade e
        erros-padrão robustos HC3 (opcionalmente em cluster por unidade).

        Para cada unidade tratada, define o tempo do evento (primeiro período com event_col==1)
        e constrói o período relativo (tempo - tempo_evento). Estima:
            outcome = efeitos fixos unidade + dummies de período relativo (excluindo o de referência).
        Os coeficientes das dummies de período relativo são os efeitos estimados:
        leads (k < 0) devem ser ~0 sob tendências paralelas; lags (k > 0) capturam o efeito pós-tratamento.
        """
        needed = [outcome_col, unit_col, time_col, event_col]
        for c in needed:
            if c not in df.columns:
                raise ValueError(f"Coluna ausente: {c}")

        work = df[needed].copy()
        work["_y"] = pd.to_numeric(work[outcome_col], errors="coerce")
        work["_t"] = pd.to_numeric(work[time_col], errors="coerce")
        work["_event"] = pd.to_numeric(work[event_col], errors="coerce").fillna(0).astype(int)
        work = work.dropna(subset=["_y", "_t"])

        # Tempo do evento por unidade tratada (primeiro período com evento == 1)
        event_times: dict = {}
        for unit, sub in work.groupby(unit_col):
            treated = sub[sub["_event"] == 1]
            if len(treated) > 0:
                event_times[unit] = float(treated["_t"].min())

        treated_units = list(event_times.keys())
        if len(treated_units) == 0:
            raise ValueError("Nenhuma unidade tratada encontrada (event_col == 1) para o event study.")

        pieces = []
        for unit in treated_units:
            et = event_times[unit]
            sub = work[work[unit_col] == unit].copy()
            sub["_rel"] = np.round(sub["_t"] - et).astype(int)
            sub = sub[(sub["_rel"] >= -pre_periods) & (sub["_rel"] <= post_periods)]
            pieces.append(sub[[unit_col, "_t", "_rel", "_y", "_event"]])

        est_data = pd.concat(pieces, ignore_index=True)

        # Dummies de período relativo (omitindo o período de referência)
        rel_periods = sorted(est_data["_rel"].unique())
        dummy_cols = []
        for k in rel_periods:
            if k == reference_period:
                continue
            colname = f"rel_{int(k)}"
            est_data[colname] = (est_data["_rel"] == k).astype(float)
            dummy_cols.append(colname)

        # Efeitos fixos de unidade (drop_first)
        unit_dummies = pd.get_dummies(est_data[unit_col], prefix="unit", drop_first=True)
        est_data = pd.concat([est_data.reset_index(drop=True), unit_dummies.reset_index(drop=True)], axis=1)
        unit_dummy_cols = [c for c in est_data.columns if c.startswith("unit_")]

        X_cols = dummy_cols + unit_dummy_cols
        X = est_data[X_cols].to_numpy(dtype=float)
        y = est_data["_y"].to_numpy(dtype=float)

        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ beta
        n, k = X.shape
        dof = max(n - k, 1)

        # Erros-padrão: HC3 simples ou cluster-robust por unidade
        if cluster_se:
            clusters = est_data[unit_col].to_numpy()
            vcov = CausalAndStatisticalEngine._cluster_robust_vcov(X, residuals, clusters)
            se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
            se_label = "se_cluster_robust"
        else:
            xtx_inv = np.linalg.pinv(X.T @ X)
            hat = X @ xtx_inv @ X.T
            h = np.clip(np.diag(hat), 0.0, 1.0 - 1e-9)
            meat = np.zeros((k, k))
            for i in range(n):
                xi = X[i:i + 1, :]
                ei = float(residuals[i])
                weight = (ei ** 2) / ((1.0 - h[i]) ** 2)
                meat += weight * (xi.T @ xi)
            vcov = xtx_inv @ meat @ xtx_inv
            se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
            se_label = "se_hc3"

        t_crit = CausalAndStatisticalEngine._t_critical_95(dof)

        effects = {}
        for j, colname in enumerate(dummy_cols):
            k_val = int(colname.split("_", 1)[1])
            coef = float(beta[j])
            se_j = float(se[j])
            t_stat = coef / se_j if se_j > 0 else 0.0
            p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=dof)))
            effects[k_val] = {
                "relative_period": k_val,
                "period_type": "lead" if k_val < 0 else "lag",
                "effect": coef,
                "se_hc3": se_j,  # mantido para retrocompatibilidade
                se_label: se_j,
                "t_stat": t_stat,
                "p_value": p_val,
                "ci95_low": float(coef - t_crit * se_j),
                "ci95_high": float(coef + t_crit * se_j),
                "n_obs_period": int((est_data["_rel"] == k_val).sum()),
            }

        return {
            "method": "Event Study (efeitos dinâmicos leads/lags) com efeitos fixos de unidade e erros robustos",
            "n_treated_units": int(len(treated_units)),
            "n_observations": int(n),
            "n_clusters": int(est_data[unit_col].nunique()),
            "pre_periods": int(pre_periods),
            "post_periods": int(post_periods),
            "reference_period": int(reference_period),
            "cluster_se": bool(cluster_se),
            "effects_by_period": effects,
            "parallel_trends_note": "Leads (períodos pré-tratamento) próximos de zero são compatíveis com tendências paralelas; leads significativos sugerem violação da pressuposição.",
            "evidence_status": "exploratory_estimate",
            "limitations": [
                "Implementação simplificada com efeitos fixos de unidade; não inclui efeitos fixos de tempo nem controles nunca-tratados de forma completa.",
                "Não é prova causal: pressupõe tendências paralelas e ausência de efeitos de antecipação relevantes.",
                "HC3 corrige heterocedasticidade, não endogeneidade.",
                "Cluster-robust por unidade controla autocorrelação serial intra-unidade quando cluster_se=True.",
            ],
        }


@dataclass
class TargetTrialProtocol:
    """
    Protocolo de emulação de ensaio clínico-alvo (target trial).

    Documenta, de forma explícita e prévia, os elementos do desenho que uma
    análise observacional pretende emular. Separar o protocolo da estimativa
    evita p-hacking e deixa transparente que o resultado é uma associação
    ajustada, não evidência causal de um ensaio randomizado.
    """

    eligibility_criteria: list[str]
    treatment_strategies: list[str]
    time_zero_definition: str
    follow_up_period: str
    outcomes: list[str]
    analysis_plan: str

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            "Protocolo de Emulação de Ensaio-Alvo (Target Trial)",
            f"Critérios de elegibilidade: {'; '.join(self.eligibility_criteria)}",
            f"Estratégias de tratamento: {'; '.join(self.treatment_strategies)}",
            f"Definição do tempo zero: {self.time_zero_definition}",
            f"Período de acompanhamento: {self.follow_up_period}",
            f"Desfechos: {'; '.join(self.outcomes)}",
            f"Plano de análise: {self.analysis_plan}",
        ]
        return "\n".join(lines)
