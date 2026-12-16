from dataclasses import dataclass, asdict
from typing import Literal
import pandas as pd


EVIDENCE_ORIGINS: tuple[str, ...] = (
    "observed_official",   # fonte oficial pública (SIDRA, Ipeadata, RAIS, CAGED, DATASUS)
    "primary_research",    # pesquisa primária validada (pesquisa longitudinal do Observatório)
    "user_informed",       # entrada manual via interface (número informado pelo usuário)
    "estimated",           # derivado por modelo estatístico (DiD, IPW, OLS, etc.)
    "simulated",           # projeção Monte Carlo / cenário paramétrico
)


@dataclass
class IndicatorRecord:
    indicator_id: str
    name: str
    category: Literal["worker", "firm", "macro_context"]
    value: float
    unit: str
    evidence_origin: Literal["observed_official", "primary_research", "user_informed", "estimated", "simulated"]
    is_observed_data: bool
    is_user_input: bool
    caveat: str
    source: str = ""
    period: str = ""
    methodology: str = ""
    nature: str = ""
    limitations: str = ""
    ci95_low: float | None = None
    ci95_high: float | None = None
    uncertainty_note: str | None = None

    def __post_init__(self) -> None:
        if self.evidence_origin not in EVIDENCE_ORIGINS:
            raise ValueError(
                f"evidence_origin inválido: {self.evidence_origin!r}. Use um de {EVIDENCE_ORIGINS}"
            )
        # is_observed_data é True APENAS para origens oficiais ou de pesquisa primária.
        # Entradas do usuário (user_informed), estimativas e simulações nunca são observadas.
        expected_observed = self.evidence_origin in ("observed_official", "primary_research")
        if self.is_observed_data != expected_observed:
            raise ValueError(
                f"is_observed_data inconsistente com evidence_origin: "
                f"{self.evidence_origin!r} implica is_observed_data={expected_observed}, "
                f"mas recebeu {self.is_observed_data}."
            )
        # is_user_input só pode ser True quando evidence_origin == "user_informed".
        if self.is_user_input and self.evidence_origin != "user_informed":
            raise ValueError(
                "is_user_input=True só é permitido quando evidence_origin='user_informed'."
            )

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
        evidence_origin: Literal["observed_official", "primary_research", "user_informed", "estimated", "simulated"] = "simulated",
        ci95: dict[str, tuple[float, float]] | None = None,
        parameters_used: list[dict] | None = None,
    ) -> list[IndicatorRecord]:
        """
        Constrói KPIs do trabalhador com classificação epistêmica rigorosa.

        `evidence_origin` deve ser passado explicitamente pelo chamador. Nunca é
        inferido automaticamente a partir dos valores. Entradas manuais do
        usuário devem ser classificadas como "user_informed" (nunca "observed").
        """
        is_observed = evidence_origin in ("observed_official", "primary_research")
        is_user_input = evidence_origin == "user_informed"

        if is_observed:
            caveat = "Dado observado em fonte oficial ou pesquisa de campo validada."
            nature_text = "observado"
            methodology_text = (
                "Medição direta em registro administrativo oficial ou pesquisa de campo validada."
            )
        elif is_user_input:
            caveat = (
                "Entrada manual informada pelo usuário via interface. Não constitui "
                "observação empírica e nunca deve ser classificada como dado observado."
            )
            nature_text = "informado pelo usuário"
            methodology_text = "Entrada manual via widgets da interface (Streamlit)."
        elif evidence_origin == "estimated":
            caveat = "Estimativa gerada por modelo estatístico (DiD, IPW, OLS, etc.)."
            nature_text = "estimado"
            methodology_text = "Estimativa estatística com pressupostos de identificação explícitos."
        else:
            caveat = (
                "Resultado simulado/projetado; não substitui medição longitudinal observada."
            )
            nature_text = "simulado"
            methodology_text = "Projeção paramétrica via Monte Carlo (não observado)."

        ci95 = ci95 or {}
        parameters_used = parameters_used or []

        # Quando simulado ou informado pelo usuário, anexa referência aos parâmetros no limitations.
        param_note = ""
        if parameters_used and evidence_origin in ("simulated", "user_informed"):
            ids = ", ".join(p.get("param_id", p.get("name", str(p))) for p in parameters_used[:6])
            param_note = f" Parâmetros de cenário utilizados: {ids}."

        return [
            IndicatorRecord(
                "W01", "Jornada diária média", "worker", round(avg_daily_work_hours, 2), "horas/dia",
                evidence_origin, is_observed, is_user_input, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Não mede escala de folgas (5x2 vs 6x1) diretamente." + param_note,
                ci95_low=(ci95.get("W01", (None, None))[0] if "W01" in ci95 else None),
                ci95_high=(ci95.get("W01", (None, None))[1] if "W01" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed else None,
            ),
            IndicatorRecord(
                "W02", "Deslocamento diário médio", "worker", round(avg_commute_hours, 2), "horas/dia",
                evidence_origin, is_observed, is_user_input, caveat,
                source="Pesquisa própria / entrada do usuário",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Deslocamento total ida+volta; não distingue modalidade de transporte." + param_note,
                ci95_low=(ci95.get("W02", (None, None))[0] if "W02" in ci95 else None),
                ci95_high=(ci95.get("W02", (None, None))[1] if "W02" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed else None,
            ),
            IndicatorRecord(
                "W03", "Sono médio em dias úteis", "worker", round(avg_sleep_hours, 2), "horas/noite",
                evidence_origin, is_observed, is_user_input, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Dias úteis de trabalho",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Sono autorreferido; sujeito a viés de memória." + param_note,
                ci95_low=(ci95.get("W03", (None, None))[0] if "W03" in ci95 else None),
                ci95_high=(ci95.get("W03", (None, None))[1] if "W03" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed else None,
            ),
            IndicatorRecord(
                "W04", "Tempo livre líquido em dias úteis", "worker", round(avg_free_time_hours, 2), "horas/dia",
                evidence_origin, is_observed, is_user_input, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Dias úteis de trabalho",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Tempo livre = 24h − trabalho − deslocamento − sono; não inclui tempo de cuidado doméstico." + param_note,
                ci95_low=(ci95.get("W04", (None, None))[0] if "W04" in ci95 else None),
                ci95_high=(ci95.get("W04", (None, None))[1] if "W04" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed else None,
            ),
            IndicatorRecord(
                "W05", "Índice de bem-estar percebido", "worker", round(wellbeing_score_0_10, 2), "0-10",
                evidence_origin, is_observed, is_user_input, caveat,
                source="Pesquisa própria / projeção do simulador",
                period="Período de referência do cenário",
                methodology=methodology_text,
                nature=nature_text,
                limitations="Escala subjetiva 0–10; não é diagnóstico clínico." + param_note,
                ci95_low=(ci95.get("W05", (None, None))[0] if "W05" in ci95 else None),
                ci95_high=(ci95.get("W05", (None, None))[1] if "W05" in ci95 else None),
                uncertainty_note="Intervalo de incerteza da simulação Monte Carlo (p05–p95)." if not is_observed else None,
            ),
        ]

    @staticmethod
    def to_dataframe(records: list[IndicatorRecord]) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in records])
