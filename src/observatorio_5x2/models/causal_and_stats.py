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
        # scipy.stats.mannwhitneyu retorna U_x = #pares (a_i > b_j) + 0.5*empates.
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
                "ci95_low": float(beta[j] - 1.96 * se[j]),
                "ci95_high": float(beta[j] + 1.96 * se[j]),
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
    ) -> dict:
        """
        Event study de efeitos dinâmicos (leads/lags) com efeitos fixos de unidade e
        erros-padrão robustos HC3.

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

        # Erros-padrão robustos HC3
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
                "se_hc3": se_j,
                "t_stat": t_stat,
                "p_value": p_val,
                "ci95_low": float(coef - 1.96 * se_j),
                "ci95_high": float(coef + 1.96 * se_j),
                "n_obs_period": int((est_data["_rel"] == k_val).sum()),
            }

        return {
            "method": "Event Study (efeitos dinâmicos leads/lags) com efeitos fixos de unidade e HC3 robusto",
            "n_treated_units": int(len(treated_units)),
            "n_observations": int(n),
            "pre_periods": int(pre_periods),
            "post_periods": int(post_periods),
            "reference_period": int(reference_period),
            "effects_by_period": effects,
            "parallel_trends_note": "Leads (períodos pré-tratamento) próximos de zero são compatíveis com tendências paralelas; leads significativos sugerem violação da pressuposição.",
            "evidence_status": "exploratory_estimate",
            "limitations": [
                "Implementação simplificada com efeitos fixos de unidade; não inclui efeitos fixos de tempo nem controles nunca-tratados de forma completa.",
                "Não é prova causal: pressupõe tendências paralelas e ausência de efeitos de antecipação relevantes.",
                "HC3 corrige heterocedasticidade, não endogeneidade.",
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
