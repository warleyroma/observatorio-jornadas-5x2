from dataclasses import dataclass, asdict
from typing import Literal
import pandas as pd
from observatorio_5x2.models.predictive_engine import FutureImpactEngine


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_name: str
    schedule_regime: Literal["6x1", "5x2"]
    weekly_contracted_hours: float
    consecutive_days_off: bool
    worker_choice_autonomy: bool
    daily_commute_hours: float = 1.5
    sector: str = "Comércio e Serviços"
    firm_size: Literal["MEI/Micro", "Pequena", "Média", "Grande"] = "Média"
    continuous_operation: bool = False
    horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m"


@dataclass
class ScenarioSimulationResult:
    scenario: dict
    is_observed_data: bool
    evidence_label: str
    daily_work_hours_avg: float
    worker_projection: dict
    firm_projection: dict
    methodological_notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class WorkScheduleScenarioSimulator:
    """
    Simulador de Cenários e Escalas (Fase 5):
    Compara cenários 6x1 e 5x2 (com ou sem redução de carga horária semanal),
    folgas consecutivas vs. separadas, autonomia/negociação de folgas, deslocamento
    e perfil setorial/empresarial. Toda saída é explicitamente marcada como simulada.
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
    ) -> ScenarioSimulationResult:
        workdays = 6 if config.schedule_regime == "6x1" else 5
        daily_work_avg = round(config.weekly_contracted_hours / workdays, 2)
        weekly_delta = float(config.weekly_contracted_hours - baseline_weekly_hours)

        # Ajuste setorial/porte leve e explícito para cobertura de escala
        sector_multiplier = 1.15 if config.continuous_operation else (
            1.05 if "supermercado" in config.sector.lower() or "hospital" in config.sector.lower() else 1.0
        )
        size_factor = {
            "MEI/Micro": 1.15,
            "Pequena": 1.08,
            "Média": 1.00,
            "Grande": 0.95,
        }[config.firm_size]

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
        )

        firm_proj = self.engine.project_firm_outcomes(
            headcount=headcount,
            weekly_hours_delta=weekly_delta,
            continuous_operation=config.continuous_operation or (sector_multiplier > 1.05),
            baseline_turnover_rate=baseline_turnover_rate,
            baseline_absenteeism_rate=baseline_absenteeism_rate,
            horizon=config.horizon,
            n_simulations=n_simulations,
        )
        firm_proj["hiring_need_pct"]["mean"] = round(
            float(firm_proj["hiring_need_pct"]["mean"] * size_factor), 2
        )
        firm_proj["hiring_need_pct"]["p05"] = round(
            float(firm_proj["hiring_need_pct"]["p05"] * size_factor), 2
        )
        firm_proj["hiring_need_pct"]["p95"] = round(
            float(firm_proj["hiring_need_pct"]["p95"] * size_factor), 2
        )

        notes = [
            "Resultado simulado (is_observed_data=False): não substitui evidência empírica longitudinal.",
            "Bases públicas oficiais (PNAD Contínua, RAIS, CAGED) não identificam escala 5x2/6x1 diretamente.",
            f"Jornada média estimada por dia trabalhado: {daily_work_avg:.2f}h ({workdays} dias/semana).",
        ]

        return ScenarioSimulationResult(
            scenario=asdict(config),
            is_observed_data=False,
            evidence_label="SIMULAÇÃO PARAMÉTRICA / MONTE CARLO (NÃO OBSERVADO)",
            daily_work_hours_avg=daily_work_avg,
            worker_projection=worker_proj,
            firm_projection=firm_proj,
            methodological_notes=notes,
        )

    def compare_scenarios(
        self,
        scenarios: list[ScenarioConfig],
        baseline_weekly_hours: float = 44.0,
        n_simulations: int = 1500,
    ) -> pd.DataFrame:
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
                    "horas_dia_media": sim.daily_work_hours_avg,
                    "folgas_consecutivas": cfg.consecutive_days_off,
                    "autonomia_folga": cfg.worker_choice_autonomy,
                    "setor": cfg.sector,
                    "porte": cfg.firm_size,
                    "horizonte": cfg.horizon,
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
        return pd.DataFrame(rows)
