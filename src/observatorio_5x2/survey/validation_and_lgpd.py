import hashlib
import hmac
from dataclasses import dataclass


# Aviso epistemológico (LGPD):
# Pseudonimização NÃO é anonimização. A LGPD trata pseudonimização como uma
# medida de segurança sobre dados pessoais que continuam identificáveis
# indiretamente (o dado pseudonimizado ainda permite reidentificação com o
# segredo/informação adicional). HMAC-SHA256 é um código de autenticação de
# mensagem, não uma função de anonimização: com o segredo institucional é
# possível reidentificar, e sem ele o ataque de dicionário/força bruta sobre
# identificadores de baixo entropia (ex.: CPF, e-mail corporativo) é viável.
# Portanto, dados pseudonimizados por HMAC devem continuar sendo tratados como
# dados pessoais, sujeitos aos direitos dos titulares e à base legal adequada.
PSEUDONIMIZACAO_NAO_E_ANONIMIZACAO = (
    "Pseudonimização != anonimização: o identificador HMAC-SHA256 é reversível "
    "com o segredo institucional e não elimina o risco de reidentificação."
)


@dataclass
class LGPDAnonymizer:
    """
    Pseudonimização determinística via HMAC-SHA256 com segredo institucional
    segregado.

    Atenção: este mecanismo pseudonimiza (rotula de forma estável e reversível
    com o segredo), não anonimiza. Não garante anonimização nem impossibilita
    a reidentificação. Não deve ser apresentado como proteção suficiente para
    divulgação pública de dados.
    """

    secret_salt: bytes

    def pseudonymize_respondent(self, raw_identifier: str) -> str:
        """
        Retorna um pseudônimo determinístico para o identificador bruto do
        respondente (ex.: e-mail, matrícula, CPF).

        O mesmo identificador produz sempre o mesmo pseudônimo; o segredo é
        necessário para reidentificar. Não armazene o segredo junto aos dados
        pseudonimizados.
        """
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
