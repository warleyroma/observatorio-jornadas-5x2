from dataclasses import dataclass, asdict
from typing import Literal
import pandas as pd


@dataclass
class IndicatorRecord:
    indicator_id: str
    name: str
    category: Literal["worker", "firm", "macro_context"]
    value: float
    unit: str
    evidence_type: Literal["observed", "causal_estimate", "simulation"]
    is_observed_data: bool
    caveat: str

    def to_dict(self) -> dict:
        return asdict(self)


class ObservatoryIndicatorBuilder:
    """Consolida indicadores do Observatório 5x2 preservando a distinção epistêmica."""

    @staticmethod
    def build_worker_kpis(
        avg_daily_work_hours: float,
        avg_commute_hours: float,
        avg_sleep_hours: float,
        avg_free_time_hours: float,
        wellbeing_score_0_10: float,
        is_observed_data: bool,
    ) -> list[IndicatorRecord]:
        ev_type = "observed" if is_observed_data else "simulation"
        caveat = (
            "Dado observado em pesquisa/registro."
            if is_observed_data
            else "Resultado simulado/projetado; não substitui medição longitudinal observada."
        )
        return [
            IndicatorRecord("W01", "Jornada diária média", "worker", round(avg_daily_work_hours, 2), "horas/dia", ev_type, is_observed_data, caveat),
            IndicatorRecord("W02", "Deslocamento diário médio", "worker", round(avg_commute_hours, 2), "horas/dia", ev_type, is_observed_data, caveat),
            IndicatorRecord("W03", "Sono médio em dias úteis", "worker", round(avg_sleep_hours, 2), "horas/noite", ev_type, is_observed_data, caveat),
            IndicatorRecord("W04", "Tempo livre líquido em dias úteis", "worker", round(avg_free_time_hours, 2), "horas/dia", ev_type, is_observed_data, caveat),
            IndicatorRecord("W05", "Índice de bem-estar percebido", "worker", round(wellbeing_score_0_10, 2), "0-10", ev_type, is_observed_data, caveat),
        ]

    @staticmethod
    def to_dataframe(records: list[IndicatorRecord]) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in records])
