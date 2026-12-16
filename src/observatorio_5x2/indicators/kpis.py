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
    source: str = ""
    period: str = ""
    methodology: str = ""
    nature: str = ""
    limitations: str = ""
    ci95_low: float | None = None
    ci95_high: float | None = None
    uncertainty_note: str | None = None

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
        ci95: dict[str, tuple[float, float]] | None = None,
        parameters_used: list[dict] | None = None,
    ) -> list[IndicatorRecord]:
        ev_type = "observed" if is_observed_data else "simulation"
        caveat = (
            "Dado observado em pesquisa/registro."
            if is_observed_data
            else "Resultado simulado/projetado; não substitui medição longitudinal observada."
        )
        nature_text = "observado" if is_observed_data else "simulado"
        methodology_text = (
            "Medição direta em pesquisa de campo ou registro administrativo."
            if is_observed_data
            else "Projeção paramétrica via Monte Carlo (não observado)."
        )
        ci95 = ci95 or {}
        parameters_used = parameters_used or []

        # Quando simulado, anexa referência aos parâmetros não calibrados no caveat/limitations.
        param_note = ""
        if not is_observed_data and parameters_used:
            ids = ", ".join(p.get("param_id", p.get("name", str(p))) for p in parameters_used[:6])
            param_note = f" Parâmetros de cenário utilizados: {ids}."

        return [
            IndicatorRecord(
                "W01", "Jornada diária média", "worker", round(avg_daily_work_hours, 2), "horas/dia",
                ev_type, is_observed_data, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Não mede escala de folgas (5x2 vs 6x1) diretamente." + param_note,
                ci95_low=(ci95.get("W01", (None, None))[0] if "W01" in ci95 else None),
                ci95_high=(ci95.get("W01", (None, None))[1] if "W01" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed_data else None,
            ),
            IndicatorRecord(
                "W02", "Deslocamento diário médio", "worker", round(avg_commute_hours, 2), "horas/dia",
                ev_type, is_observed_data, caveat,
                source="Pesquisa própria / entrada do usuário",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Deslocamento total ida+volta; não distingue modalidade de transporte." + param_note,
                ci95_low=(ci95.get("W02", (None, None))[0] if "W02" in ci95 else None),
                ci95_high=(ci95.get("W02", (None, None))[1] if "W02" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed_data else None,
            ),
            IndicatorRecord(
                "W03", "Sono médio em dias úteis", "worker", round(avg_sleep_hours, 2), "horas/noite",
                ev_type, is_observed_data, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Dias úteis de trabalho",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Sono autorreferido; sujeito a viés de memória." + param_note,
                ci95_low=(ci95.get("W03", (None, None))[0] if "W03" in ci95 else None),
                ci95_high=(ci95.get("W03", (None, None))[1] if "W03" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed_data else None,
            ),
            IndicatorRecord(
                "W04", "Tempo livre líquido em dias úteis", "worker", round(avg_free_time_hours, 2), "horas/dia",
                ev_type, is_observed_data, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Dias úteis de trabalho",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Tempo livre = 24h − trabalho − deslocamento − sono; não inclui tempo de cuidado doméstico." + param_note,
                ci95_low=(ci95.get("W04", (None, None))[0] if "W04" in ci95 else None),
                ci95_high=(ci95.get("W04", (None, None))[1] if "W04" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed_data else None,
            ),
            IndicatorRecord(
                "W05", "Índice de bem-estar percebido", "worker", round(wellbeing_score_0_10, 2), "0-10",
                ev_type, is_observed_data, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Escala subjetiva 0–10; não é diagnóstico clínico." + param_note,
                ci95_low=(ci95.get("W05", (None, None))[0] if "W05" in ci95 else None),
                ci95_high=(ci95.get("W05", (None, None))[1] if "W05" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed_data else None,
            ),
        ]

    @staticmethod
    def to_dataframe(records: list[IndicatorRecord]) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in records])
