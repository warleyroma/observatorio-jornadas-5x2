"""
Simulador de cenários de jornada de trabalho — Fase 4.

Compara cenários de escala (6x1, 5x2, 5x1, 12x36, variável, desconhecido, outro)
com ou sem redução de carga horária semanal, folgas consecutivas vs. separadas,
autonomia na escolha da escala, deslocamento e perfil setorial/empresarial.

Regras de validação explícitas (ScenarioConfig.validate):
- dias trabalhados + dias de descanso = 7;
- carga semanal = carga diária × dias trabalhados;
- horário de saída posterior ao de entrada;
- saída − entrada − intervalo ≈ carga diária (dentro de uma pequena tolerância);
- deslocamento não negativo.

O regime é uma classificação EXPLÍCITA declarada pelo usuário: nunca é inferido
automaticamente como "5x2" por não ser 6x1, e nenhuma tabela oculta de
multiplicadores por setor ou porte é aplicada aos resultados. Toda saída é
explicitamente marcada como simulada (is_observed_data=False).
"""

from dataclasses import dataclass, asdict, field
from typing import Literal

import pandas as pd

from observatorio_5x2.models.predictive_engine import (
    FutureImpactEngine,
    REGIME_CLASSIFICATIONS,
    fmt_hours_minutes,
    parse_hhmm,
)

REGIMES: tuple[str, ...] = REGIME_CLASSIFICATIONS  # ("6x1", "5x2", "5x1", "12x36", "variable", "unknown", "other")

# Padrões de dias trabalhados / dias de descanso por regime (configuráveis; somam 7).
# Para regimes diferentes de 6x1 e 5x2 o padrão é apenas indicativo: o usuário deve
# conferir e ajustar conforme a escala real, pois não há inferência automática.
_REGIME_DEFAULT_DAYS: dict[str, tuple[int, int]] = {
    "6x1": (6, 1),
    "5x2": (5, 2),
    "5x1": (5, 2),
    "12x36": (4, 3),
    "variable": (5, 2),
    "unknown": (5, 2),
    "other": (5, 2),
}

_HOURS_TOLERANCE = 0.05  # tolerância (~3 min) na conferência de carga diária por turno


@dataclass(frozen=True)
class ScenarioConfig:
    # Campos na ordem original (posicional) para compatibilidade com chamadas
    # existentes (ex.: src/observatorio_5x2/api/service.py).
    scenario_name: str
    schedule_regime: Literal["6x1", "5x2", "5x1", "12x36", "variable", "unknown", "other"]
    weekly_contracted_hours: float
    consecutive_days_off: bool = False
    worker_choice_autonomy: bool = False
    daily_commute_hours: float = 1.5
    sector: str = "Comércio e Serviços"
    firm_size: Literal["MEI/Micro", "Pequena", "Média", "Grande"] = "Média"
    continuous_operation: bool = False
    horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m"

    # Novos campos (Fase 4), com valor padrão None: quando omitidos, são
    # preenchidos automaticamente a partir do regime em __post_init__.
    workdays_per_week: int | None = None
    rest_days_per_week: int | None = None
    daily_work_hours: float | None = None
    start_time: str | None = None  # "HH:MM"
    end_time: str | None = None  # "HH:MM"
    break_minutes: int = 0
    premises: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.schedule_regime not in REGIMES:
            raise ValueError(
                f"schedule_regime inválido: {self.schedule_regime!r}. Use um de {REGIMES}"
            )
        if (self.workdays_per_week is None) != (self.rest_days_per_week is None):
            raise ValueError("Informe workdays_per_week e rest_days_per_week juntos, ou deixe ambos como padrão.")
        if self.workdays_per_week is None:
            wd, rd = _REGIME_DEFAULT_DAYS[self.schedule_regime]
            object.__setattr__(self, "workdays_per_week", wd)
            object.__setattr__(self, "rest_days_per_week", rd)
        if not (0 <= self.workdays_per_week <= 7):
            raise ValueError("workdays_per_week deve estar entre 0 e 7.")
        if not (0 <= self.rest_days_per_week <= 7):
            raise ValueError("rest_days_per_week deve estar entre 0 e 7.")
        if self.weekly_contracted_hours < 0 or self.weekly_contracted_hours > 168:
            raise ValueError("weekly_contracted_hours deve estar entre 0 e 168.")
        if self.daily_commute_hours < 0 or self.daily_commute_hours > 24:
            raise ValueError("daily_commute_hours deve estar entre 0 e 24.")
        if self.break_minutes < 0 or self.break_minutes > 24 * 60:
            raise ValueError("break_minutes inválido.")
        if self.daily_work_hours is None and self.workdays_per_week > 0:
            object.__setattr__(
                self,
                "daily_work_hours",
                round(self.weekly_contracted_hours / self.workdays_per_week, 6),
            )

    def validate(self) -> list[str]:
        """Retorna mensagens de erro de validação (lista vazia = válido)."""
        errors: list[str] = []

        if self.workdays_per_week + self.rest_days_per_week != 7:
            errors.append(
                "workdays_per_week + rest_days_per_week deve ser 7 "
                f"({self.workdays_per_week} + {self.rest_days_per_week} = "
                f"{self.workdays_per_week + self.rest_days_per_week})."
            )

        if self.workdays_per_week > 0 and self.daily_work_hours is not None:
            implied = round(self.daily_work_hours * self.workdays_per_week, 6)
            target = round(self.weekly_contracted_hours, 6)
            # daily_work_hours é armazenado arredondado (6 casas), de modo que
            # implied pode afastar-se de weekly em até algumas partes por milhão;
            # a tolerância de 1e-4 h (~0,4 s) absorve esse arredondamento sem
            # mascarar inconsistências reais de carga.
            if abs(implied - target) > 1e-4:
                errors.append(
                    "Inconsistência de carga horária: "
                    f"daily_work_hours ({self.daily_work_hours}) × workdays_per_week "
                    f"({self.workdays_per_week}) = {implied}h, "
                    f"mas weekly_contracted_hours = {self.weekly_contracted_hours}h."
                )

        start = parse_hhmm(self.start_time) if self.start_time is not None else None
        end = parse_hhmm(self.end_time) if self.end_time is not None else None
        if start is not None and end is not None:
            if end <= start:
                errors.append("end_time deve ser posterior a start_time.")
            if self.workdays_per_week > 0 and self.daily_work_hours is not None:
                computed_h = (end - start - self.break_minutes) / 60.0
                if abs(computed_h - self.daily_work_hours) > _HOURS_TOLERANCE:
                    errors.append(
                        f"Turno: saída − entrada − intervalo = {computed_h:.2f}h difere de "
                        f"daily_work_hours ({self.daily_work_hours:.2f}h) além da "
                        f"tolerância de {_HOURS_TOLERANCE}h."
                    )

        if self.daily_commute_hours < 0:
            errors.append("daily_commute_hours não pode ser negativo.")

        return errors

    @property
    def daily_work_hours_formatted(self) -> str:
        """Carga diária no formato legível `08h30min` (sem decimais ambíguos)."""
        if self.daily_work_hours is None:
            return "00h00min"
        return fmt_hours_minutes(self.daily_work_hours)

    @property
    def weekly_work_hours_formatted(self) -> str:
        return fmt_hours_minutes(self.weekly_contracted_hours)

    def is_valid(self) -> bool:
        return len(self.validate()) == 0


@dataclass
class ScenarioSimulationResult:
    scenario: dict
    is_observed_data: bool
    evidence_label: str
    daily_work_hours_avg: float
    daily_work_hours_formatted: str
    worker_projection: dict
    firm_projection: dict
    methodological_notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class WorkScheduleScenarioSimulator:
    """
    Simulador de Cenários e Escalas.

    Compara regimes de jornada de forma puramente paramétrica (Monte Carlo).
    Não aplica multiplicadores ocultos por setor ou porte: setor e porte são
    apenas contexto descritivo do cenário. Nenhum resultado é dado observado.
    """

    def __init__(self, seed: int = 42):
        self.engine = FutureImpactEngine(seed=seed)

    def simulate_scenario(
        self,
        config: ScenarioConfig,
        baseline_weekly_hours: float = 44.0,
        baseline_free_time_hours: float = 2.5,
        baseline_sleep_hours: float = 6.2,
        baseline_wellbeing_0_10: float = 5.2,
        headcount: int = 60,
        baseline_turnover_rate: float = 0.35,
        baseline_absenteeism_rate: float = 0.04,
        n_simulations: int = 2000,
        observed_baselines: dict[str, float] | None = None,
    ) -> ScenarioSimulationResult:
        # Validação explícita do cenário antes de projetar.
        validation_errors = config.validate()
        if validation_errors:
            raise ValueError(
                f"Cenário '{config.scenario_name}' inválido: " + "; ".join(validation_errors)
            )

        workdays = config.workdays_per_week
        daily_work_avg = round(config.weekly_contracted_hours / workdays, 2) if workdays > 0 else 0.0
        weekly_delta = float(config.weekly_contracted_hours - baseline_weekly_hours)

        worker_proj = self.engine.project_worker_outcomes(
            baseline_free_time_hours=baseline_free_time_hours,
            baseline_sleep_hours=baseline_sleep_hours,
            baseline_wellbeing_0_10=baseline_wellbeing_0_10,
            weekly_hours_delta=weekly_delta,
            daily_commute_hours=config.daily_commute_hours,
            consecutive_days_off=config.consecutive_days_off,
            worker_choice_autonomy=config.worker_choice_autonomy,
            horizon=config.horizon,
            n_simulations=n_simulations,
            observed_baselines=observed_baselines,
        )

        firm_proj = self.engine.project_firm_outcomes(
            headcount=headcount,
            weekly_hours_delta=weekly_delta,
            continuous_operation=config.continuous_operation,
            baseline_turnover_rate=baseline_turnover_rate,
            baseline_absenteeism_rate=baseline_absenteeism_rate,
            horizon=config.horizon,
            n_simulations=n_simulations,
            observed_baselines=observed_baselines,
        )

        notes = [
            "Resultado simulado (is_observed_data=False): não substitui evidência empírica longitudinal.",
            "Bases públicas oficiais (PNAD Contínua, RAIS, CAGED) não identificam escala 5x2/6x1 diretamente.",
            f"Jornada média estimada por dia trabalhado: {config.daily_work_hours_formatted} "
            f"({workdays} dias/semana, carga semanal {config.weekly_work_hours_formatted}).",
            "Não há multiplicador oculto por setor ou porte: setor e porte são contexto descritivo do cenário.",
            f"Regime declarado explicitamente: {config.schedule_regime} (não inferido a partir de outros campos).",
        ]
        notes.extend(validation_errors)  # validações não-bloqueantes, se houver

        return ScenarioSimulationResult(
            scenario=asdict(config),
            is_observed_data=False,
            evidence_label="SIMULAÇÃO PARAMÉTRICA / MONTE CARLO (NÃO OBSERVADO)",
            daily_work_hours_avg=daily_work_avg,
            daily_work_hours_formatted=config.daily_work_hours_formatted,
            worker_projection=worker_proj,
            firm_projection=firm_proj,
            methodological_notes=notes,
        )

    def compare_scenarios(
        self,
        scenarios: list[ScenarioConfig],
        baseline_weekly_hours: float = 44.0,
        n_simulations: int = 1500,
        premises: list[str] | None = None,
    ) -> pd.DataFrame:
        """Compara vários cenários lado a lado. `premises` são pressupostos compartilhados da comparação."""
        rows = []
        for idx, cfg in enumerate(scenarios):
            sim = WorkScheduleScenarioSimulator(seed=42 + idx).simulate_scenario(
                cfg,
                baseline_weekly_hours=baseline_weekly_hours,
                n_simulations=n_simulations,
            )
            rows.append(
                {
                    "cenario": cfg.scenario_name,
                    "regime": cfg.schedule_regime,
                    "horas_semanais": cfg.weekly_contracted_hours,
                    "horas_semanais_formatado": cfg.weekly_work_hours_formatted,
                    "horas_dia_media": sim.daily_work_hours_avg,
                    "horas_dia_formatado": sim.daily_work_hours_formatted,
                    "dias_trabalhados": cfg.workdays_per_week,
                    "dias_descanso": cfg.rest_days_per_week,
                    "folgas_consecutivas": cfg.consecutive_days_off,
                    "autonomia_folga": cfg.worker_choice_autonomy,
                    "deslocamento_h_dia": cfg.daily_commute_hours,
                    "setor": cfg.sector,
                    "porte": cfg.firm_size,
                    "operacao_continua": cfg.continuous_operation,
                    "horizonte": cfg.horizon,
                    "premises_cenario": " | ".join(cfg.premises),
                    "bem_estar_medio": round(sim.worker_projection["wellbeing_0_10"]["mean"], 2),
                    "bem_estar_p05": round(sim.worker_projection["wellbeing_0_10"]["p05"], 2),
                    "bem_estar_p95": round(sim.worker_projection["wellbeing_0_10"]["p95"], 2),
                    "sono_medio_h": round(sim.worker_projection["sleep_hours_workday"]["mean"], 2),
                    "contratacao_est_pct": round(sim.firm_projection["hiring_need_pct"]["mean"], 2),
                    "rotatividade_proj": round(sim.firm_projection["projected_annual_turnover"]["mean"], 3),
                    "is_observed_data": False,
                    "evidence_label": sim.evidence_label,
                }
            )
        df = pd.DataFrame(rows)
        if premises:
            df.attrs["comparison_premises"] = list(premises)
        return df
