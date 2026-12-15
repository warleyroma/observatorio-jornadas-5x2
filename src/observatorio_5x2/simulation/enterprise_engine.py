"""
Motor de simulação empresarial — Fase 3.

Avalia a viabilidade operacional e econômica de diferentes regimes de jornada
por meio de cobertura por intervalos de tempo:

- dada a quantidade de funcionários, os turnos e a demanda de cobertura por
  intervalo, calcula disponível vs. necessário, déficit/excedente de cobertura,
  necessidade de substituição, contratação adicional e horas extras;
- custos são rotulados com sua natureza epistêmica (observado / informado pelo
  usuário / estimado) e nenhum multiplicador arbitrário por porte ou setor é
  aplicado sem justificativa documentada;
- operação contínua (24h/dia, 7 dias/semana) é configurada explicitamente, nunca
  inferida a partir do setor.

Toda projeção de custo/necessidade de contratação é uma estimativa de cenário,
não dado observado.
"""

from dataclasses import dataclass, field, asdict
from typing import Literal

OPERATING_MODES: tuple[str, ...] = (
    "commercial",      # funcionamento comercial (ex.: de segunda a sexta, horário comercial)
    "extended",        # funcionamento estendido (ex.: finais de semana e horário ampliado)
    "alternating_shifts",  # turnos alternados (revezamento, não cobre 24h ininterrupto)
    "continuous_24h",  # operação ininterrupta 24h x 7d — deve ser explicitamente configurada
)

COST_NATURES: tuple[str, ...] = ("observed", "user_informed", "estimated")


@dataclass(frozen=True)
class CoverageInterval:
    """Intervalo de tempo com uma necessidade de cobertura (funcionários presentes)."""

    interval_id: str
    label: str  # ex.: "08:00-12:00"
    start_minutes: int
    end_minutes: int
    required_headcount: int

    def __post_init__(self) -> None:
        if not (0 <= self.start_minutes <= 24 * 60):
            raise ValueError("start_minutes fora do intervalo [0, 1440].")
        if not (0 <= self.end_minutes <= 24 * 60):
            raise ValueError("end_minutes fora do intervalo [0, 1440].")
        if self.end_minutes <= self.start_minutes:
            raise ValueError("end_minutes deve ser maior que start_minutes.")
        if self.required_headcount < 0:
            raise ValueError("required_headcount não pode ser negativo.")

    @property
    def length_hours(self) -> float:
        return (self.end_minutes - self.start_minutes) / 60.0


@dataclass(frozen=True)
class ShiftPattern:
    """Turno de trabalho: horário, intervalo e duração efetiva."""

    shift_id: str
    label: str
    start_minutes: int
    end_minutes: int
    break_minutes: int
    intervals_covered: tuple[str, ...]  # interval_ids cobertos integralmente por este turno
    max_assignments: int | None = None  # limite de funcionários neste turno (None = sem limite)

    def __post_init__(self) -> None:
        if not (0 <= self.start_minutes <= 24 * 60):
            raise ValueError("start_minutes fora do intervalo [0, 1440].")
        if not (0 <= self.end_minutes <= 24 * 60):
            raise ValueError("end_minutes fora do intervalo [0, 1440].")
        if self.end_minutes <= self.start_minutes:
            raise ValueError("end_minutes deve ser maior que start_minutes.")
        if self.break_minutes < 0:
            raise ValueError("break_minutes não pode ser negativo.")
        if self.break_minutes > (self.end_minutes - self.start_minutes):
            raise ValueError("intervalo maior que a duração do turno.")

    @property
    def work_hours(self) -> float:
        return (self.end_minutes - self.start_minutes - self.break_minutes) / 60.0

    def covers(self, interval_id: str) -> bool:
        return interval_id in self.intervals_covered


@dataclass
class EconomicParameter:
    """Parâmetro econômico com classificação da origem do valor."""

    param_id: str
    name: str
    value: float
    unit: str
    nature: Literal["observed", "user_informed", "estimated"]
    source: str
    justification: str
    limitations: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IntervalCoverageResult:
    interval_id: str
    label: str
    required_headcount: int
    available_headcount: int
    deficit: int
    surplus: int
    coverage_ratio: float  # available / required (inf quando required = 0 e available = 0 -> 1.0)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnterpriseCoverageResult:
    operating_mode: str
    days_per_week: int
    headcount: int
    total_assigned: int
    unassigned_headcount: int
    interval_results: list[IntervalCoverageResult]
    total_required_interval_shifts: int  # soma de required_headcount over intervals (interval-ocorrências)
    total_available_interval_shifts: int
    total_deficit: int
    total_surplus: int
    deficit_hours_weekly: float  # sum(deficit * interval_length) * days_per_week
    hiring_need_employees: int
    substitution_need_shifts_weekly: int
    overtime_hours_weekly: float
    cost_base_monthly: float
    cost_additional_hiring_monthly: float
    cost_overtime_monthly: float
    cost_total_monthly: float
    feasible: bool
    notes: list[str]
    economic_parameters: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


class EnterpriseCoverageEngine:
    """
    Avalia cobertura operacional por intervalo para um cenário de escalas.

    Parâmetros de custo (salário, hora-extra, multiplicador) devem vir de dados
    observados da empresa ou informações do usuário; valores estimados são
    explicitamente rotulados. Não há multiplicador arbitrário por porte ou
    setor.
    """

    def __init__(
        self,
        operating_mode: Literal["commercial", "extended", "alternating_shifts", "continuous_24h"],
        days_per_week: int,
        intervals: list[CoverageInterval],
        shifts: list[ShiftPattern],
        headcount: int,
        weekly_work_hours_per_employee: float = 44.0,
    ):
        if operating_mode not in OPERATING_MODES:
            raise ValueError(f"operating_mode inválido: {operating_mode}. Use um de {OPERATING_MODES}")
        if not (1 <= days_per_week <= 7):
            raise ValueError("days_per_week deve estar entre 1 e 7.")
        if operating_mode == "continuous_24h" and days_per_week != 7:
            raise ValueError("Operação contínua (24h) requer days_per_week = 7.")
        if headcount < 0:
            raise ValueError("headcount não pode ser negativo.")
        if not (0 < weekly_work_hours_per_employee <= 168):
            raise ValueError("weekly_work_hours_per_employee deve estar entre 0 e 168.")
        self.operating_mode = operating_mode
        self.days_per_week = days_per_week
        self.intervals = list(intervals)
        self.shifts = list(shifts)
        self.headcount = headcount
        self.weekly_work_hours_per_employee = weekly_work_hours_per_employee
        self._shift_by_id = {s.shift_id: s for s in shifts}
        for s in shifts:
            if s.max_assignments is not None and s.max_assignments < 0:
                raise ValueError(f"max_assignments inválido no turno {s.shift_id}.")

    def _available_by_interval(self, assignments: dict[str, int]) -> dict[str, int]:
        available = {iv.interval_id: 0 for iv in self.intervals}
        for shift_id, n in assignments.items():
            if n < 0:
                raise ValueError(f"Atribuição negativa no turno {shift_id}: {n}")
            shift = self._shift_by_id.get(shift_id)
            if shift is None:
                raise ValueError(f"Turno desconhecido: {shift_id}")
            if shift.max_assignments is not None and n > shift.max_assignments:
                raise ValueError(
                    f"Atribuição de {n} funcionários excede o limite do turno {shift_id} "
                    f"({shift.max_assignments})."
                )
            for iv in self.intervals:
                if shift.covers(iv.interval_id):
                    available[iv.interval_id] += n
        return available

    def simulate_coverage(
        self,
        assignments: dict[str, int],
        salary_monthly: EconomicParameter,
        hourly_rate: EconomicParameter,
        overtime_multiplier: EconomicParameter | None = None,
    ) -> EnterpriseCoverageResult:
        """
        Avalia o cenário de atribuições de funcionários por turno.

        `assignments`: turno -> quantidade de funcionários alocados naquele turno
        (soma pode ser menor que headcount; o restante fica não alocado).
        """
        if overtime_multiplier is None:
            # Hora extra no Brasil: acréscimo mínimo de 50% sobre a hora normal
            # (referência CLT, não multiplicador arbitrário por porte/setor).
            overtime_multiplier = EconomicParameter(
                param_id="cost_overtime_multiplier",
                name="Multiplicador de hora extra",
                value=1.5,
                unit="fator_sobre_hora_normal",
                nature="estimated",
                source="Referência trabalhista (hora extra com acréscimo mínimo de 50%).",
                justification="Padrão mínimo legal; convenções coletivas podem prever valores diferentes.",
                limitations="Não reflete acordo coletivo específico da empresa.",
            )

        available = self._available_by_interval(assignments)
        total_assigned = sum(assignments.values())
        if total_assigned > self.headcount:
            raise ValueError(
                f"Soma das atribuições ({total_assigned}) excede o headcount disponível ({self.headcount})."
            )

        interval_results = []
        total_required = 0
        total_available = 0
        total_deficit = 0
        total_surplus = 0
        deficit_hours_daily = 0.0

        for iv in self.intervals:
            avail = available[iv.interval_id]
            req = iv.required_headcount
            deficit = max(req - avail, 0)
            surplus = max(avail - req, 0)
            if req > 0:
                ratio = round(avail / req, 4)
            else:
                ratio = 1.0 if avail == 0 else float("inf")
            interval_results.append(
                IntervalCoverageResult(
                    interval_id=iv.interval_id,
                    label=iv.label,
                    required_headcount=req,
                    available_headcount=avail,
                    deficit=deficit,
                    surplus=surplus,
                    coverage_ratio=ratio,
                )
            )
            total_required += req
            total_available += avail
            total_deficit += deficit
            total_surplus += surplus
            deficit_hours_daily += deficit * iv.length_hours

        deficit_hours_weekly = round(deficit_hours_daily * self.days_per_week, 4)

        # Necessidade de contratação: cada funcionário integral adiciona
        # weekly_work_hours_per_employee horas de cobertura por semana.
        # Hipótese documentada (não há dado empírico que a calibre).
        if self.weekly_work_hours_per_employee > 0:
            hiring_need = int(
                __import__("math").ceil(deficit_hours_weekly / self.weekly_work_hours_per_employee)
            )
        else:
            hiring_need = 0

        # Substituição: turnos de intervalo com déficit que não podem ser cobertos
        # por nenhum turno existente (gap de cobertura estrutural).
        substitution_need = 0
        for ivr in interval_results:
            if ivr.deficit > 0 and not any(
                s.covers(ivr.interval_id) for s in self.shifts
            ):
                substitution_need += ivr.deficit * self.days_per_week

        # Horas extras: parte do déficit absorvível pela equipe atual (hipótese
        # de que cada funcionário pode estender até 2h/dia — pressuposto, não dado).
        overtime_capacity_daily = self.headcount * 2.0
        overtime_hours_daily = min(deficit_hours_daily, overtime_capacity_daily)
        overtime_hours_weekly = round(overtime_hours_daily * self.days_per_week, 4)

        # Custos (natureza epistêmica preservada nos parâmetros econômicos).
        hourly_rate_from_salary = (
            salary_monthly.value / (self.weekly_work_hours_per_employee * 4.34524)
            if self.weekly_work_hours_per_employee > 0
            else 0.0
        )
        cost_base_monthly = round(self.headcount * salary_monthly.value, 4)
        cost_additional_hiring_monthly = round(hiring_need * salary_monthly.value, 4)
        cost_overtime_monthly = round(
            overtime_hours_weekly * 4.34524 * hourly_rate_from_salary * overtime_multiplier.value,
            4,
        )
        cost_total_monthly = round(
            cost_base_monthly + cost_additional_hiring_monthly + cost_overtime_monthly, 4
        )

        feasible = total_deficit == 0
        notes: list[str] = [
            f"Modo de operação: {self.operating_mode} ({self.days_per_week} dias/semana).",
            "Cobertura calculada por intervalo de turno; não se assume redução linear de capacidade "
            "com redução de dias trabalhados.",
            "Nenhum multiplicador arbitrário por porte ou setor foi aplicado.",
            "Custos: base = headcount × salário mensal; adicional = necessidade de contratação × salário; "
            "hora extra = horas × hora normal × multiplicador (1,5 = referência trabalhista mínima).",
            "Resultado de simulação operacional (estimativa de cenário), não dado observado.",
        ]

        return EnterpriseCoverageResult(
            operating_mode=self.operating_mode,
            days_per_week=self.days_per_week,
            headcount=self.headcount,
            total_assigned=total_assigned,
            unassigned_headcount=self.headcount - total_assigned,
            interval_results=interval_results,
            total_required_interval_shifts=total_required,
            total_available_interval_shifts=total_available,
            total_deficit=total_deficit,
            total_surplus=total_surplus,
            deficit_hours_weekly=deficit_hours_weekly,
            hiring_need_employees=hiring_need,
            substitution_need_shifts_weekly=substitution_need,
            overtime_hours_weekly=overtime_hours_weekly,
            cost_base_monthly=cost_base_monthly,
            cost_additional_hiring_monthly=cost_additional_hiring_monthly,
            cost_overtime_monthly=cost_overtime_monthly,
            cost_total_monthly=cost_total_monthly,
            feasible=feasible,
            notes=notes,
            economic_parameters=[
                salary_monthly.to_dict(),
                hourly_rate.to_dict(),
                overtime_multiplier.to_dict(),
            ],
        )

    def coverage_summary(self, assignments: dict[str, int]) -> dict:
        """Resumo leve de cobertura (sem custos) para comparação rápida de cenários."""
        available = self._available_by_interval(assignments)
        rows = []
        for iv in self.intervals:
            avail = available[iv.interval_id]
            rows.append(
                {
                    "interval_id": iv.interval_id,
                    "label": iv.label,
                    "required": iv.required_headcount,
                    "available": avail,
                    "deficit": max(iv.required_headcount - avail, 0),
                    "surplus": max(avail - iv.required_headcount, 0),
                }
            )
        return {
            "operating_mode": self.operating_mode,
            "days_per_week": self.days_per_week,
            "headcount": self.headcount,
            "total_assigned": sum(assignments.values()),
            "intervals": rows,
            "total_deficit": sum(r["deficit"] for r in rows),
            "total_surplus": sum(r["surplus"] for r in rows),
        }
