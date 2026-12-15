from dataclasses import dataclass, asdict
from typing import Literal
import numpy as np
import pandas as pd


@dataclass
class FutureImpactEngine:
    """
    5x2 Future Impact Engine: motor de projeção probabilística (Monte Carlo)
    para horizontes de curto (<=3m), médio (3-12m) e longo prazo (>12m).
    Separa explicitamente projeções hipotéticas de dados observados.
    """

    seed: int = 42

    @staticmethod
    def _horizon_factor(horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"]) -> float:
        factors = {
            "short_0_3m": 0.65,   # Adaptação inicial e choque de rotina
            "medium_3_12m": 1.00, # Estabilização operacional e de sono/família
            "long_gt_12m": 1.20,  # Efeito acumulado em rotatividade/bem-estar
        }
        if horizon not in factors:
            raise ValueError(f"Horizonte inválido: {horizon}")
        return factors[horizon]

    def project_worker_outcomes(
        self,
        baseline_free_time_hours: float,
        baseline_sleep_hours: float,
        baseline_wellbeing_0_10: float,
        weekly_hours_delta: float,
        daily_commute_hours: float,
        consecutive_days_off: bool,
        worker_choice_autonomy: bool,
        horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m",
        n_simulations: int = 2000,
    ) -> dict:
        rng = np.random.default_rng(self.seed)
        h_mult = self._horizon_factor(horizon)

        # Efeito determinístico base (parametrização explícita de cenário)
        # Redução de carga semanal libera tempo; aumento de carga diária concentra fadiga
        hours_effect = -0.18 * (weekly_hours_delta / 5.0) * h_mult
        commute_penalty = -0.25 * max(daily_commute_hours - 1.5, 0.0) * h_mult
        consecutive_bonus = 0.45 * h_mult if consecutive_days_off else -0.35 * h_mult
        autonomy_bonus = 0.40 * h_mult if worker_choice_autonomy else -0.30 * h_mult

        delta_wellbeing_mean = hours_effect + commute_penalty + consecutive_bonus + autonomy_bonus
        delta_sleep_mean = (0.12 if consecutive_days_off else -0.10) - 0.05 * max(weekly_hours_delta, 0.0)
        delta_sleep_mean *= h_mult

        noise_wb = rng.normal(loc=0.0, scale=0.65, size=n_simulations)
        noise_sl = rng.normal(loc=0.0, scale=0.35, size=n_simulations)

        proj_wellbeing = np.clip(baseline_wellbeing_0_10 + delta_wellbeing_mean + noise_wb, 0.0, 10.0)
        proj_sleep = np.clip(baseline_sleep_hours + delta_sleep_mean + noise_sl, 3.0, 12.0)
        proj_free_time = np.maximum(
            baseline_free_time_hours - (weekly_hours_delta / 5.0) * 0.5 + rng.normal(0, 0.25, n_simulations),
            0.0,
        )

        return {
            "evidence_type": "predictive_simulation_monte_carlo",
            "is_observed_data": False,
            "horizon": horizon,
            "n_simulations": int(n_simulations),
            "wellbeing_0_10": {
                "mean": float(np.mean(proj_wellbeing)),
                "p05": float(np.percentile(proj_wellbeing, 5)),
                "p50": float(np.percentile(proj_wellbeing, 50)),
                "p95": float(np.percentile(proj_wellbeing, 95)),
                "prob_improvement_vs_baseline": float(np.mean(proj_wellbeing > baseline_wellbeing_0_10)),
            },
            "sleep_hours_workday": {
                "mean": float(np.mean(proj_sleep)),
                "p05": float(np.percentile(proj_sleep, 5)),
                "p95": float(np.percentile(proj_sleep, 95)),
            },
            "weekday_free_time_hours": {
                "mean": float(np.mean(proj_free_time)),
                "p05": float(np.percentile(proj_free_time, 5)),
                "p95": float(np.percentile(proj_free_time, 95)),
            },
        }

    def project_firm_outcomes(
        self,
        headcount: int,
        weekly_hours_delta: float,
        continuous_operation: bool,
        baseline_turnover_rate: float,
        baseline_absenteeism_rate: float,
        horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m",
        n_simulations: int = 2000,
    ) -> dict:
        rng = np.random.default_rng(self.seed + 101)
        h_mult = self._horizon_factor(horizon)

        # Se a carga semanal é reduzida (ex.: -4h), pode haver necessidade de cobertura/contratação
        # Se a carga semanal é mantida (delta = 0) em 5x2, o impacto de contratação é menor, mas há ajuste de turnos
        coverage_pressure = max(-weekly_hours_delta / 44.0, 0.0) * (1.35 if continuous_operation else 0.85)
        hiring_need_pct_mean = coverage_pressure * 12.0 * h_mult

        turnover_delta_mean = (-0.04 * h_mult) + (0.015 if continuous_operation and weekly_hours_delta < 0 else 0.0)
        absenteeism_delta_mean = (-0.012 * h_mult) + (0.008 * max(weekly_hours_delta / 5.0, 0.0))

        hiring_sim = np.clip(hiring_need_pct_mean + rng.normal(0, 2.5, n_simulations), 0.0, 60.0)
        turnover_sim = np.clip(baseline_turnover_rate + turnover_delta_mean + rng.normal(0, 0.03, n_simulations), 0.0, 1.5)
        absenteeism_sim = np.clip(
            baseline_absenteeism_rate + absenteeism_delta_mean + rng.normal(0, 0.01, n_simulations), 0.0, 0.5
        )

        return {
            "evidence_type": "predictive_simulation_monte_carlo",
            "is_observed_data": False,
            "horizon": horizon,
            "headcount": int(headcount),
            "hiring_need_pct": {
                "mean": float(np.mean(hiring_sim)),
                "p05": float(np.percentile(hiring_sim, 5)),
                "p95": float(np.percentile(hiring_sim, 95)),
            },
            "projected_annual_turnover": {
                "mean": float(np.mean(turnover_sim)),
                "p05": float(np.percentile(turnover_sim, 5)),
                "p95": float(np.percentile(turnover_sim, 95)),
            },
            "projected_absenteeism_rate": {
                "mean": float(np.mean(absenteeism_sim)),
                "p05": float(np.percentile(absenteeism_sim, 5)),
                "p95": float(np.percentile(absenteeism_sim, 95)),
            },
        }

    def parameter_specs(self) -> list[dict]:
        """
        Retorna a classificação epistemológica de cada parâmetro/coeficiente
        utilizado pelo FutureImpactEngine.

        Todos os coeficientes de efeito (horas, deslocamento, folgas, autonomia)
        são parametrizações de cenário NÃO CALIBRADAS empiricamente: não há
        fonte pública brasileira que identifique escala 5x2/6x1 com poder para
        calibrar esses coeficientes. Resultados deste motor são, portanto,
        simulações exploratórias (is_observed_data=False) e nunca evidência
        empírica de efeito causal.
        """
        return [
            {
                "param_id": "wb_hours_effect_coef",
                "name": "Coeficiente de efeito da carga horária semanal sobre o bem-estar",
                "value": -0.18,
                "unit": "pontos_0_10_por_delta_semanal_5dias",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Efeito direcional ilustrativo: redução de carga semanal tende a aumentar o bem-estar percebido; magnitude não calibrada.",
                "limitations": "Sem calibração empírica. Não captura não-linearidades, efeitos de renda nem heterogeneia setorial.",
                "calibration_status": "uncalibrated",
            },
            {
                "param_id": "wb_commute_penalty_coef",
                "name": "Penalidade de deslocamento sobre o bem-estar",
                "value": -0.25,
                "unit": "pontos_0_10_por_hora_acima_de_1_5_diaria",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Deslocamentos longos reduzem o tempo de recuperação e o bem-estar; aplicado apenas acima de 1,5h/dia.",
                "limitations": "Sem calibração empírica; limite de 1,5h é uma convenção de cenário, não evidência.",
                "calibration_status": "uncalibrated",
            },
            {
                "param_id": "wb_consecutive_bonus_coef",
                "name": "Bônus/penalidade de folgas consecutivas",
                "value": 0.45,
                "unit": "pontos_0_10",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Folgas consecutivas permitem recuperação mais longa e deslocamentos economizados nos dias de folga.",
                "limitations": "Sem calibração empírica. O efeito real depende da intensidade de uso da folga.",
                "calibration_status": "uncalibrated",
            },
            {
                "param_id": "wb_autonomy_bonus_coef",
                "name": "Bônus/penalidade de autonomia na escolha da escala",
                "value": 0.40,
                "unit": "pontos_0_10",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Autonomia percebida está associada a maior satisfação com a jornada; magnitude não calibrada.",
                "limitations": "Sem calibração empírica.",
                "calibration_status": "uncalibrated",
            },
            {
                "param_id": "wb_sleep_consecutive_coef",
                "name": "Efeito de folgas consecutivas no sono",
                "value": 0.12,
                "unit": "horas_por_noite",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Folgas consecutivas tendem a permitir sono mais longo nos dias de folga.",
                "limitations": "Sem calibração empírica.",
                "calibration_status": "uncalibrated",
            },
            {
                "param_id": "firm_coverage_pressure_coef",
                "name": "Pressão de cobertura por redução de carga semanal",
                "value": 1.0,
                "unit": "fração_da_reducao_relativa_44h",
                "nature": "hypothetical",
                "source": "Parametrização de cenário (não observado em fonte pública).",
                "justification": "Redução de carga semanal pode exigir recomposição de cobertura operacional; magnitude não calibrada.",
                "limitations": "Não considera reorganização de turnos, flexibilidade de escalas nem substituições internas.",
                "calibration_status": "uncalibrated",
            },
        ]


# ============================================================================
# FASE 2 — Estruturas de jornada, orçamento de tempo e comparação de regimes
# ============================================================================

PARAMETER_NATURES = ("observed", "estimated", "derived", "hypothetical", "user_configured")
CALIBRATION_STATUSES = ("uncalibrated", "calibrated_empirically", "calibrated_by_assumption")
REGIME_CLASSIFICATIONS = ("6x1", "5x2", "5x1", "12x36", "variable", "unknown", "other")

# Fator de conversão semana -> mês (52.1429 semanas / 12 meses). Parâmetro derivado,
# documentado explicitamente; não é uma observação empírica.
WEEKS_PER_MONTH = 52.14285714285714 / 12.0


def fmt_hours_minutes(hours: float) -> str:
    """Formata uma quantidade de horas decimais no padrão `08h30min`.

    Evita resultados ambíguos (ex.: "8.5h") e conversões incorretas de minutos.
    Valores negativos mantêm o sinal (úteis para deltas de comparação).
    """
    total_minutes = int(round(float(hours) * 60))
    sign = "-" if total_minutes < 0 else ""
    h, m = divmod(abs(total_minutes), 60)
    return f"{sign}{h:02d}h{m:02d}min"


def parse_hhmm(value: str | None) -> int | None:
    """Converte uma string "HH:MM" em minutos desde a meia-noite. Retorna None se ausente/inválida."""
    if value is None:
        return None
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Horário inválido (esperado HH:MM): {value!r}")
    h, m = int(parts[0]), int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Horário fora do alcance: {value!r}")
    return h * 60 + m


@dataclass(frozen=True)
class ParameterSpec:
    """Especificação epistemológica de um parâmetro do modelo.

    Toda variável de entrada, coeficiente ou parâmetro configurável deve
    declarar sua natureza (observado/estimado/derivado/hipotético/configurado
    pelo usuário), origem, unidade, justificativa e limitações, de modo que
    nenhum resultado seja apresentado como cientificamente comprovado sem
    fundamentação adequada.
    """

    param_id: str
    name: str
    value: float | int | str | bool
    unit: str
    nature: Literal["observed", "estimated", "derived", "hypothetical", "user_configured"]
    source: str
    justification: str
    limitations: str
    calibration_status: Literal["uncalibrated", "calibrated_empirically", "calibrated_by_assumption"] = "uncalibrated"

    def __post_init__(self) -> None:
        if self.nature not in PARAMETER_NATURES:
            raise ValueError(f"nature inválida: {self.nature!r}. Use uma de {PARAMETER_NATURES}")
        if self.calibration_status not in CALIBRATION_STATUSES:
            raise ValueError(
                f"calibration_status inválido: {self.calibration_status!r}. Use uma de {CALIBRATION_STATUSES}"
            )

    def is_exploratory(self) -> bool:
        """True quando o resultado que depende deste parâmetro é exploratório (não calibrado)."""
        return self.nature in ("hypothetical", "user_configured") or self.calibration_status == "uncalibrated"

    def to_dict(self) -> dict:
        return {
            "param_id": self.param_id,
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "nature": self.nature,
            "source": self.source,
            "justification": self.justification,
            "limitations": self.limitations,
            "calibration_status": self.calibration_status,
            "exploratory": self.is_exploratory(),
        }


@dataclass(frozen=True)
class DailySchedule:
    """Configuração de um único dia da semana dentro de uma distribuição de jornada."""

    day_of_week: Literal["seg", "ter", "qua", "qui", "sex", "sab", "dom"]
    is_workday: bool
    work_hours: float = 0.0
    start_time: str | None = None  # "HH:MM"
    end_time: str | None = None  # "HH:MM"
    break_minutes: int = 0
    commute_minutes: int = 0
    sleep_hours: float | None = None  # None = usar valor padrão do regime

    def __post_init__(self) -> None:
        if not (0.0 <= self.work_hours <= 24.0):
            raise ValueError(f"work_hours inválido para {self.day_of_week}: {self.work_hours}")
        if self.break_minutes < 0 or self.break_minutes > 24 * 60:
            raise ValueError(f"break_minutes inválido para {self.day_of_week}: {self.break_minutes}")
        if self.commute_minutes < 0 or self.commute_minutes > 24 * 60:
            raise ValueError(f"commute_minutes inválido para {self.day_of_week}: {self.commute_minutes}")
        if self.sleep_hours is not None and not (0.0 <= self.sleep_hours <= 24.0):
            raise ValueError(f"sleep_hours inválido para {self.day_of_week}: {self.sleep_hours}")
        start = parse_hhmm(self.start_time)
        end = parse_hhmm(self.end_time)
        if start is not None and end is not None and end <= start:
            raise ValueError(f"end_time deve ser posterior a start_time para {self.day_of_week}")


@dataclass
class WorkerScheduleDistribution:
    """
    Representa uma configuração de jornada de trabalho, permitindo diferentes
    combinações de dias trabalhados, dias de descanso, horas diárias/semanais,
    horários de entrada/saída, intervalos, deslocamento e distribuição das folgas.

    Não infere o regime a partir de dados incompletos: regime_classification é
    explícito (6x1, 5x2, 5x1, 12x36, variable, unknown, other) e nunca é
    preenchido automaticamente como "5x2" por não ser 6x1.
    """

    regime_id: str
    regime_name: str
    regime_classification: Literal["6x1", "5x2", "5x1", "12x36", "variable", "unknown", "other"]
    workdays_per_week: int
    rest_days_per_week: int
    daily_work_hours: float
    weekly_work_hours: float
    start_time: str | None = None
    end_time: str | None = None
    break_minutes_per_day: int = 0
    daily_commute_minutes: int = 0
    days_off_pattern: Literal["consecutive", "separated", "variable", "unknown"] = "unknown"
    daily_schedules: list[DailySchedule] | None = None  # sobreposições por dia da semana

    def __post_init__(self) -> None:
        if not (0 <= self.workdays_per_week <= 7):
            raise ValueError("workdays_per_week deve estar entre 0 e 7.")
        if self.workdays_per_week + self.rest_days_per_week != 7:
            raise ValueError(
                "workdays_per_week + rest_days_per_week deve ser 7 "
                f"({self.workdays_per_week} + {self.rest_days_per_week} = {self.workdays_per_week + self.rest_days_per_week})."
            )
        if not (0.0 <= self.daily_work_hours <= 24.0):
            raise ValueError("daily_work_hours deve estar entre 0 e 24.")
        if self.weekly_work_hours < 0 or self.weekly_work_hours > 168.0:
            raise ValueError("weekly_work_hours deve estar entre 0 e 168.")
        implied = round(self.daily_work_hours * self.workdays_per_week, 6)
        if abs(implied - round(self.weekly_work_hours, 6)) > 1e-6:
            raise ValueError(
                "Inconsistência de carga horária: "
                f"daily_work_hours ({self.daily_work_hours}) × workdays_per_week ({self.workdays_per_week}) = {implied}h, "
                f"mas weekly_work_hours = {self.weekly_work_hours}h."
            )
        if self.break_minutes_per_day < 0 or self.break_minutes_per_day > 24 * 60:
            raise ValueError("break_minutes_per_day inválido.")
        if self.daily_commute_minutes < 0 or self.daily_commute_minutes > 24 * 60:
            raise ValueError("daily_commute_minutes inválido.")
        if self.start_time is not None:
            parse_hhmm(self.start_time)
        if self.end_time is not None:
            parse_hhmm(self.end_time)

    @property
    def implied_daily_work_hours(self) -> float:
        return round(self.weekly_work_hours / self.workdays_per_week, 6) if self.workdays_per_week > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "regime_id": self.regime_id,
            "regime_name": self.regime_name,
            "regime_classification": self.regime_classification,
            "workdays_per_week": self.workdays_per_week,
            "rest_days_per_week": self.rest_days_per_week,
            "daily_work_hours": self.daily_work_hours,
            "weekly_work_hours": self.weekly_work_hours,
            "implied_daily_work_hours": self.implied_daily_work_hours,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "break_minutes_per_day": self.break_minutes_per_day,
            "daily_commute_minutes": self.daily_commute_minutes,
            "days_off_pattern": self.days_off_pattern,
            "daily_schedules": [asdict(s) for s in (self.daily_schedules or [])],
        }


# Componentes do orçamento físico de tempo (partição mutuamente exclusiva de 24h/dia).
TIME_BUDGET_CATEGORIES: tuple[str, ...] = (
    "trabalho_h",
    "deslocamento_h",
    "sono_h",
    "alimentacao_h",
    "higiene_cuidados_pessoais_h",
    "responsabilidades_familiares_h",
    "atividades_domesticas_h",
    "lazer_h",
    "recuperacao_h",
)


@dataclass(frozen=True)
class TimeBudgetComponents:
    trabalho_h: float
    deslocamento_h: float
    sono_h: float
    alimentacao_h: float
    higiene_cuidados_pessoais_h: float
    responsabilidades_familiares_h: float
    atividades_domesticas_h: float
    lazer_h: float
    recuperacao_h: float

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def total_except_unallocated(self) -> float:
        return sum(float(getattr(self, c)) for c in TIME_BUDGET_CATEGORIES)


@dataclass
class TimeBudgetResult:
    day_type: Literal["workday", "rest_day", "weekly", "monthly"]
    period_label: str
    components: TimeBudgetComponents
    total_committed_h: float
    unallocated_h: float
    feasible: bool
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "day_type": self.day_type,
            "period_label": self.period_label,
            "components": self.components.to_dict(),
            "total_committed_h": round(self.total_committed_h, 4),
            "unallocated_h": round(self.unallocated_h, 4),
            "feasible": self.feasible,
            "notes": self.notes,
        }


_DEFAULT_TIME_BUDGET_PARAMS: dict[str, ParameterSpec] = {
    "alimentacao": ParameterSpec(
        param_id="budget_alimentacao_dia",
        name="Tempo de alimentação (refeições)",
        value=1.5,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo (não observado em fonte pública).",
        justification="Convenção de alocação de 1,5h/dia para refeições; ajustável pelo usuário.",
        limitations="Não varia por tipo de dia nem por trabalhador; não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "higiene_cuidados_pessoais": ParameterSpec(
        param_id="budget_higiene_dia",
        name="Higiene e cuidados pessoais",
        value=1.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 1h/dia para higiene e cuidados pessoais; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "responsabilidades_familiares_workday": ParameterSpec(
        param_id="budget_familiares_dia_util",
        name="Responsabilidades familiares em dias trabalhados",
        value=1.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 1h/dia em dias úteis trabalhados; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "responsabilidades_familiares_rest_day": ParameterSpec(
        param_id="budget_familiares_dia_folga",
        name="Responsabilidades familiares em dias de folga",
        value=3.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 3h/dia em dias de folga; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "atividades_domesticas_workday": ParameterSpec(
        param_id="budget_domesticas_dia_util",
        name="Atividades domésticas em dias trabalhados",
        value=1.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 1h/dia em dias úteis trabalhados; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "atividades_domesticas_rest_day": ParameterSpec(
        param_id="budget_domesticas_dia_folga",
        name="Atividades domésticas em dias de folga",
        value=2.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 2h/dia em dias de folga; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "recuperacao": ParameterSpec(
        param_id="budget_recuperacao_dia",
        name="Recuperação ativa (descanso não-sono)",
        value=1.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Convenção de 1h/dia para recuperação ativa além do sono; ajustável pelo usuário.",
        limitations="Não é dado observado.",
        calibration_status="uncalibrated",
    ),
    "lazer": ParameterSpec(
        param_id="budget_lazer_dia",
        name="Lazer, atividade física e descanso ativo",
        value=0.0,
        unit="horas_por_dia",
        nature="user_configured",
        source="Pressuposto de planejamento do orçamento de tempo.",
        justification="Valor inicial de planejamento; o tempo não alocado (unallocated_h) é reportado separadamente para não ocultar folga não contabilizada.",
        limitations="Não é dado observado; deve ser preenchido com dados da pesquisa primária quando disponível.",
        calibration_status="uncalibrated",
    ),
}


def _budget_components_for_day(
    work_hours: float,
    commute_hours: float,
    sleep_hours: float,
    overrides: dict[str, float] | None,
    day_kind: Literal["workday", "rest_day"],
) -> TimeBudgetComponents:
    """Monta os componentes do orçamento de um único dia, aplicando overrides opcionais."""
    params = dict(_DEFAULT_TIME_BUDGET_PARAMS)
    if overrides:
        for key, val in overrides.items():
            if key in params and isinstance(params[key], ParameterSpec):
                base = params[key]
                params[key] = ParameterSpec(
                    param_id=base.param_id,
                    name=base.name,
                    value=val,
                    unit=base.unit,
                    nature=base.nature,
                    source=base.source,
                    justification=base.justification,
                    limitations=base.limitations,
                    calibration_status=base.calibration_status,
                )

    familiars_key = (
        "responsabilidades_familiares_workday"
        if day_kind == "workday"
        else "responsabilidades_familiares_rest_day"
    )
    domesticas_key = (
        "atividades_domesticas_workday" if day_kind == "workday" else "atividades_domesticas_rest_day"
    )
    return TimeBudgetComponents(
        trabalho_h=round(work_hours, 4),
        deslocamento_h=round(commute_hours, 4),
        sono_h=round(sleep_hours, 4),
        alimentacao_h=round(params["alimentacao"].value, 4),
        higiene_cuidados_pessoais_h=round(params["higiene_cuidados_pessoais"].value, 4),
        responsabilidades_familiares_h=round(params[familiars_key].value, 4),
        atividades_domesticas_h=round(params[domesticas_key].value, 4),
        lazer_h=round(params["lazer"].value, 4),
        recuperacao_h=round(params["recuperacao"].value, 4),
    )


def _weekly_budget_result(
    schedule: WorkerScheduleDistribution,
    res_workday: TimeBudgetResult,
    res_rest: TimeBudgetResult,
    notes_common: list[str],
) -> TimeBudgetResult:
    """Agrega o orçamento semanal: workdays_per_week dias úteis + rest_days_per_week folgas."""

    def weekly_field(field_name: str) -> float:
        return round(
            getattr(res_workday.components, field_name) * schedule.workdays_per_week
            + getattr(res_rest.components, field_name) * schedule.rest_days_per_week,
            4,
        )

    comps_weekly = TimeBudgetComponents(
        trabalho_h=weekly_field("trabalho_h"),
        deslocamento_h=weekly_field("deslocamento_h"),
        sono_h=weekly_field("sono_h"),
        alimentacao_h=weekly_field("alimentacao_h"),
        higiene_cuidados_pessoais_h=weekly_field("higiene_cuidados_pessoais_h"),
        responsabilidades_familiares_h=weekly_field("responsabilidades_familiares_h"),
        atividades_domesticas_h=weekly_field("atividades_domesticas_h"),
        lazer_h=weekly_field("lazer_h"),
        recuperacao_h=weekly_field("recuperacao_h"),
    )
    total_committed = round(
        res_workday.total_committed_h * schedule.workdays_per_week
        + res_rest.total_committed_h * schedule.rest_days_per_week,
        4,
    )
    unallocated = round(7 * 24.0 - total_committed, 4)
    feasible = unallocated >= -1e-9
    notes = list(notes_common)
    notes.append(
        f"Agregação semanal: {schedule.workdays_per_week} dias úteis + {schedule.rest_days_per_week} dias de folga."
    )
    if not feasible:
        notes.append(f"INVIÁVEL: soma semanal ({total_committed:.2f}h) excede 168h/semana.")
    return TimeBudgetResult(
        day_type="weekly",
        period_label="semana",
        components=comps_weekly,
        total_committed_h=total_committed,
        unallocated_h=unallocated if feasible else 0.0,
        feasible=feasible,
        notes=notes,
    )


def compute_time_budget(
    schedule: WorkerScheduleDistribution,
    horizon: Literal["daily", "weekly", "monthly"] = "daily",
    day_type: Literal["workday", "rest_day", "both"] = "both",
    sleep_hours_workday: float = 6.5,
    sleep_hours_rest_day: float = 8.0,
    components_overrides: dict[str, float] | None = None,
) -> dict[str, TimeBudgetResult] | TimeBudgetResult:
    """
    Calcula o orçamento físico de tempo do trabalhador (24h/dia), sem dupla
    contagem: cada categoria é mutuamente exclusiva e a soma nunca excede 24h
    por dia. O que sobra da partição é reportado como `unallocated_h` (tempo
    não alocado), nunca atribuído silenciosamente a outra categoria.

    - horizon="daily": orçamento de um dia (workday ou rest_day, conforme day_type).
    - horizon="weekly": soma ponderada sobre 7 dias (workdays_per_week dias úteis +
      rest_days_per_week dias de folga).
    - horizon="monthly": semanal × WEEKS_PER_MONTH (fator de conversão calendário
      derivado, documentado explicitamente).

    sleep_hours_workday / sleep_hours_rest_day permitem noites de sono diferentes
    entre dias trabalhados e folgas (não se presume que todos os dias são iguais).
    """
    if sleep_hours_workday < 0 or sleep_hours_workday > 24:
        raise ValueError("sleep_hours_workday deve estar entre 0 e 24.")
    if sleep_hours_rest_day < 0 or sleep_hours_rest_day > 24:
        raise ValueError("sleep_hours_rest_day deve estar entre 0 e 24.")

    commute_h = schedule.daily_commute_minutes / 60.0
    notes_common: list[str] = [
        "Orçamento físico de 24h/dia; categorias mutuamente exclusivas (sem dupla contagem).",
        "Parâmetros de alimentação, higiene, familiares, domésticas, lazer e recuperação são pressupostos de planejamento (user_configured, não calibrados).",
    ]

    def build(day_kind: Literal["workday", "rest_day"], work_hours: float, sleep_h: float) -> TimeBudgetResult:
        comps = _budget_components_for_day(work_hours, commute_h, sleep_h, components_overrides, day_kind)
        total = comps.total_except_unallocated
        unallocated = round(24.0 - total, 4)
        feasible = unallocated >= -1e-9
        notes = list(notes_common)
        if not feasible:
            notes.append(f"INVIÁVEL: soma das categorias ({total:.2f}h) excede 24h/dia.")
        elif unallocated > 1.0:
            notes.append(f"Atenção: {unallocated:.2f}h/dia não alocadas a nenhuma categoria do orçamento.")
        return TimeBudgetResult(
            day_type=day_kind,
            period_label=("dia útil trabalhado" if day_kind == "workday" else "dia de folga"),
            components=comps,
            total_committed_h=round(total, 4),
            unallocated_h=unallocated if feasible else 0.0,
            feasible=feasible,
            notes=notes,
        )

    res_workday = build("workday", schedule.daily_work_hours, sleep_hours_workday)
    res_rest = build("rest_day", 0.0, sleep_hours_rest_day)

    if horizon == "daily":
        if day_type == "workday":
            return res_workday
        if day_type == "rest_day":
            return res_rest
        return {"workday": res_workday, "rest_day": res_rest}

    if horizon == "weekly":
        return _weekly_budget_result(schedule, res_workday, res_rest, notes_common)

    if horizon == "monthly":
        weekly_res = _weekly_budget_result(schedule, res_workday, res_rest, notes_common)
        factor_spec = ParameterSpec(
            param_id="budget_weeks_per_month",
            name="Semanas por mês (conversão semanal -> mensal)",
            value=WEEKS_PER_MONTH,
            unit="semanas_por_mes",
            nature="derived",
            source="Conversão calendário: 52,1429 semanas/ano ÷ 12 meses/ano.",
            justification="Fator calendário, não dado empírico.",
            limitations="Meses têm durações variadas; a média anual aproxima o mês.",
            calibration_status="calibrated_by_assumption",
        )
        comps_w = weekly_res.components
        comps_m = TimeBudgetComponents(
            **{c: round(getattr(comps_w, c) * WEEKS_PER_MONTH, 4) for c in TIME_BUDGET_CATEGORIES}
        )
        total_committed = round(weekly_res.total_committed_h * WEEKS_PER_MONTH, 4)
        unallocated = round(weekly_res.unallocated_h * WEEKS_PER_MONTH, 4)
        feasible = weekly_res.feasible and unallocated >= -1e-9
        notes = list(weekly_res.notes)
        notes.append(
            f"Conversão mensal = semanal × {WEEKS_PER_MONTH:.4f} semanas/mês (fator calendário derivado)."
        )
        return TimeBudgetResult(
            day_type="monthly",
            period_label="mês",
            components=comps_m,
            total_committed_h=total_committed,
            unallocated_h=unallocated,
            feasible=feasible,
            notes=notes,
        )

    raise ValueError(f"horizon inválido: {horizon}")


def compare_6x1_to_5x2_time_impact(
    regime_a: WorkerScheduleDistribution,
    regime_b: WorkerScheduleDistribution,
    sleep_hours_workday: float = 6.5,
    sleep_hours_rest_day: float = 8.0,
    components_overrides: dict[str, float] | None = None,
) -> dict:
    """
    Compara dois regimes de jornada pelo impacto no tempo disponível do trabalhador.

    Apresenta separadamente: delta de trabalho semanal, delta de deslocamento
    semanal, tempo disponível em dias trabalhados, tempo disponível em dias de
    folga, recuperação semanal, tempo de convivência familiar semanal e lazer
    potencial semanal. Funciona para cargas semanais equivalentes (isola o efeito
    da distribuição) e não equivalentes (volume + distribuição simultâneos).

    Todo resultado é derivado de parâmetros user_configured não calibrados:
    simulação hipotética (is_observed_data=False), não evidência empírica.
    """
    for label, reg in (("regime_a", regime_a), ("regime_b", regime_b)):
        if reg.regime_classification not in REGIME_CLASSIFICATIONS:
            raise ValueError(f"{label}.regime_classification inválido: {reg.regime_classification}")

    kw = dict(
        sleep_hours_workday=sleep_hours_workday,
        sleep_hours_rest_day=sleep_hours_rest_day,
        components_overrides=components_overrides,
    )
    budget_a_w = compute_time_budget(regime_a, horizon="weekly", day_type="both", **kw)
    budget_b_w = compute_time_budget(regime_b, horizon="weekly", day_type="both", **kw)
    budget_a_dw = compute_time_budget(regime_a, horizon="daily", day_type="workday", **kw)
    budget_b_dw = compute_time_budget(regime_b, horizon="daily", day_type="workday", **kw)
    budget_a_dr = compute_time_budget(regime_a, horizon="daily", day_type="rest_day", **kw)
    budget_b_dr = compute_time_budget(regime_b, horizon="daily", day_type="rest_day", **kw)

    ca, cb = budget_a_w.components, budget_b_w.components

    same_weekly_hours = abs(regime_a.weekly_work_hours - regime_b.weekly_work_hours) < 1e-9
    explanatory_note = (
        "Cargas semanais equivalentes: diferenças refletem a distribuição da jornada (5 dias vs 6 dias), não redução de volume."
        if same_weekly_hours
        else "Cargas semanais NÃO equivalentes: diferenças refletem volume e distribuição simultaneamente; não se pode atribuir o efeito apenas à escala."
    )

    return {
        "comparison_id": f"{regime_a.regime_id}_vs_{regime_b.regime_id}",
        "regime_a": regime_a.to_dict(),
        "regime_b": regime_b.to_dict(),
        "same_weekly_hours": bool(same_weekly_hours),
        "epistemic_note": explanatory_note,
        "evidence_type": "time_budget_simulation_hypothetical",
        "is_observed_data": False,
        "weekly_delta_work_hours": round(cb.trabalho_h - ca.trabalho_h, 4),
        "weekly_delta_commute_hours": round(cb.deslocamento_h - ca.deslocamento_h, 4),
        "weekly_delta_sono_h": round(cb.sono_h - ca.sono_h, 4),
        "free_time_workday_hours_a": round(24.0 - budget_a_dw.total_committed_h, 4),
        "free_time_workday_hours_b": round(24.0 - budget_b_dw.total_committed_h, 4),
        "free_time_rest_day_hours_a": round(24.0 - budget_a_dr.total_committed_h, 4),
        "free_time_rest_day_hours_b": round(24.0 - budget_b_dr.total_committed_h, 4),
        "weekly_recovery_hours_a": round(ca.recuperacao_h, 4),
        "weekly_recovery_hours_b": round(cb.recuperacao_h, 4),
        "weekly_family_time_hours_a": round(ca.responsabilidades_familiares_h, 4),
        "weekly_family_time_hours_b": round(cb.responsabilidades_familiares_h, 4),
        "weekly_leisure_potential_hours_a": round(ca.lazer_h, 4),
        "weekly_leisure_potential_hours_b": round(cb.lazer_h, 4),
        "weekly_unallocated_hours_a": round(budget_a_w.unallocated_h, 4),
        "weekly_unallocated_hours_b": round(budget_b_w.unallocated_h, 4),
        "budget_a_weekly": budget_a_w.to_dict(),
        "budget_b_weekly": budget_b_w.to_dict(),
        "parameters_used": {k: v.to_dict() for k, v in _DEFAULT_TIME_BUDGET_PARAMS.items()},
        "notes": [
            "Resultado de simulação de orçamento de tempo (is_observed_data=False): não é evidência empírica.",
            "Não se confunde redução de carga horária com redistribuição da mesma carga (ver explanatory_note).",
        ],
    }


def _deep_get(mapping: dict, dotted_key: str):
    cur = mapping
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def sensitivity_analysis(
    base_callable,
    param_variations: dict[str, list[float]],
    output_key: str = "mean",
    fixed_kwargs: dict | None = None,
) -> pd.DataFrame:
    """
    Análise de sensibilidade um-parâmetro-de-cada-vez: varia cada parâmetro em
    `param_variations` (nome do parâmetro -> lista de valores) mantendo os demais
    fixos (via `fixed_kwargs`), e reporta o intervalo de variação da saída.

    Cada linha carrega o valor testado, permitindo classificar o cenário como
    exploratório quando o parâmetro variado não é calibrado empiricamente.
    """
    import inspect

    sig = inspect.signature(base_callable)
    fixed_kwargs = fixed_kwargs or {}
    for extra in fixed_kwargs:
        if extra not in sig.parameters:
            raise ValueError(f"Parâmetro fixo {extra!r} não existe na assinatura de {base_callable}.")
    rows = []
    for param_name, values in param_variations.items():
        if param_name not in sig.parameters:
            raise ValueError(f"Parâmetro {param_name!r} não existe na assinatura de {base_callable}.")
        for value in values:
            kwargs = {**fixed_kwargs, param_name: value}
            result = base_callable(**kwargs)
            if isinstance(result, dict):
                out = _deep_get(result, output_key)
                if out is None:
                    out = result
            else:
                out = result
            if isinstance(out, dict):
                out_val = float(_deep_get(out, output_key) if _deep_get(out, output_key) is not None else next(iter(out.values()))) if out else np.nan
            else:
                out_val = float(out)
            rows.append(
                {
                    "parameter": param_name,
                    "value": float(value),
                    "output_key": output_key,
                    "output_value": float(out_val),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        summary = (
            df.groupby("parameter", sort=False)["output_value"]
            .agg(["min", "max", "mean"])
            .reset_index()
            .rename(columns={"min": "output_min", "max": "output_max", "mean": "output_mean"})
        )
        summary["output_range"] = (summary["output_max"] - summary["output_min"]).round(6)
    else:
        summary = df
    return df
