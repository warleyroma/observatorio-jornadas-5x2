import hashlib
import hmac
from dataclasses import dataclass


@dataclass
class LGPDAnonymizer:
    """Pseudonimização determinística via HMAC-SHA256 com segredo institucional segregado."""

    secret_salt: bytes

    def pseudonymize_respondent(self, raw_identifier: str) -> str:
        cleaned = raw_identifier.strip().lower().encode("utf-8")
        digest = hmac.new(self.secret_salt, cleaned, hashlib.sha256).hexdigest()
        return f"RESP_{digest[:24]}"


def validate_respondent_time_budget(
    weekly_effective_hours: float,
    daily_commute_minutes: float,
    workday_sleep_hours: float,
    workdays_per_week: int,
) -> tuple[bool, list[str]]:
    errors = []
    if not (1 <= workdays_per_week <= 7):
        errors.append("Dias trabalhados por semana fora do intervalo [1, 7].")
        return False, errors

    daily_work_hours = weekly_effective_hours / workdays_per_week
    daily_commute_hours = daily_commute_minutes / 60.0
    total_committed_plus_sleep = daily_work_hours + daily_commute_hours + workday_sleep_hours

    if daily_work_hours > 16.0:
        errors.append(f"Jornada diária média implausível ({daily_work_hours:.2f}h/dia).")
    if total_committed_plus_sleep > 23.5:
        errors.append(
            f"Soma de trabalho ({daily_work_hours:.1f}h) + deslocamento ({daily_commute_hours:.1f}h) "
            f"+ sono ({workday_sleep_hours:.1f}h) excede o limite físico diário ({total_committed_plus_sleep:.1f}h > 23.5h)."
        )
    if workday_sleep_hours < 2.0 or workday_sleep_hours > 16.0:
        errors.append(f"Horas de sono relatadas fora de faixa plausível ({workday_sleep_hours}h).")

    return len(errors) == 0, errors
