from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class SurveyQuestion:
    question_id: str
    block: str
    text: str
    response_type: Literal["single_choice", "numeric", "time_hhmm", "likert_1_5", "likert_0_10", "boolean"]
    options: list[str] = field(default_factory=list)
    unit: str | None = None
    waves: tuple[str, ...] = ("T0", "T3", "T6", "T12")
    required: bool = True


SURVEY_INSTRUMENT: list[SurveyQuestion] = [
    SurveyQuestion("A01", "Perfil e Estratificação", "Qual a sua Unidade da Federação (UF) de residência?", "single_choice", ["AC","AL","AP","AM","BA","CE","DF","ES","GO","MA","MT","MS","MG","PA","PB","PR","PE","PI","RJ","RN","RS","RO","RR","SC","SP","SE","TO"], waves=("T0",)),
    SurveyQuestion("A02", "Perfil e Estratificação", "Qual a sua idade em anos completos?", "numeric", unit="anos", waves=("T0",)),
    SurveyQuestion("A03", "Perfil e Estratificação", "Qual o seu gênero?", "single_choice", ["Feminino", "Masculino", "Não-binário / Outro", "Prefiro não responder"], waves=("T0",)),
    SurveyQuestion("A04", "Perfil e Estratificação", "Qual o setor principal da empresa/estabelecimento onde você trabalha?", "single_choice", ["Comércio varejista", "Supermercados e atacado", "Indústria", "Hospitais", "Serviços de saúde", "Educação", "Transporte", "Logística e armazenagem", "Construção civil", "Tecnologia e informação", "Atendimento ao cliente / Call center", "Segurança patrimonial", "Hotelaria e turismo", "Alimentação e restaurantes", "Administração pública", "Serviços financeiros", "Agricultura e pecuária", "Serviços terceirizados / limpeza / manutenção", "Outro"], waves=("T0", "T3", "T6", "T12")),
    SurveyQuestion("A05", "Perfil e Estratificação", "Qual o porte aproximado do estabelecimento (unidade física) onde você atua?", "single_choice", ["Até 9 trabalhadores", "10 a 49 trabalhadores", "50 a 249 trabalhadores", "250 ou mais trabalhadores", "Não sei informar"], waves=("T0", "T6", "T12")),
    SurveyQuestion("A06", "Perfil e Estratificação", "Qual o seu vínculo principal de trabalho?", "single_choice", ["CLT (carteira assinada)", "Servidor público / estatutário", "PJ / MEI prestador contínuo", "Informal sem carteira", "Temporário / intermitente"], waves=("T0", "T3", "T6", "T12")),
    SurveyQuestion("A07", "Perfil e Estratificação", "Qual a sua modalidade de trabalho predominante?", "single_choice", ["100% Presencial", "Híbrido", "100% Remoto / Teletrabalho"], waves=("T0", "T3", "T6", "T12")),

    SurveyQuestion("B01", "Jornada e Escala", "Qual é a sua escala atual de dias trabalhados por dias de folga?", "single_choice", ["6x1 (6 dias de trabalho, 1 de folga)", "5x2 (5 dias de trabalho, 2 de folga)", "5x1", "12x36", "Escala variável / rodízio", "Outra"]),
    SurveyQuestion("B02", "Jornada e Escala", "Sua escala mudou nos últimos 3 meses?", "single_choice", ["Não mudou", "Sim, mudei de 6x1 para 5x2 mantendo horas semanais", "Sim, mudei de 6x1 para 5x2 com redução de horas semanais", "Sim, mudei de 5x2 para 6x1", "Sim, outra mudança"]),
    SurveyQuestion("B03", "Jornada e Escala", "Qual a sua carga horária semanal contratual (em horas)?", "numeric", unit="horas/semana"),
    SurveyQuestion("B04", "Jornada e Escala", "Quantas horas você efetivamente trabalha em uma semana típica (incluindo horas extras)?", "numeric", unit="horas/semana"),
    SurveyQuestion("B05", "Jornada e Escala", "Em um dia típico de trabalho, qual o seu horário habitual de entrada?", "time_hhmm", unit="HH:MM"),
    SurveyQuestion("B06", "Jornada e Escala", "Em um dia típico de trabalho, qual o seu horário habitual de saída?", "time_hhmm", unit="HH:MM"),
    SurveyQuestion("B07", "Jornada e Escala", "Qual a duração total dos seus intervalos (almoço/descanso) em um dia típico, em minutos?", "numeric", unit="minutos/dia"),
    SurveyQuestion("B08", "Jornada e Escala", "Quanto tempo você gasta no deslocamento total (ida + volta) entre casa e trabalho por dia, em minutos?", "numeric", unit="minutos/dia"),
    SurveyQuestion("B09", "Jornada e Escala", "Quando você tem 2 dias de folga na semana, eles são consecutivos (seguidos) ou separados?", "single_choice", ["Não tenho 2 folgas na semana", "Sempre consecutivos (ex: sábado e domingo)", "Na maioria das vezes consecutivos", "Geralmente separados (ex: quarta e domingo)", "Sempre separados"]),
    SurveyQuestion("B10", "Jornada e Escala", "Você participa da escolha ou negociação dos seus dias de folga?", "single_choice", ["Nenhuma participação (empresa define unilateralmente)", "Pouca participação (posso sugerir raramente)", "Participação moderada (escala negociada com equipe)", "Alta participação / flexibilidade"]),

    SurveyQuestion("C01", "Sono e Recuperação", "Em dias de trabalho, quantas horas você dorme em média por noite?", "numeric", unit="horas/noite"),
    SurveyQuestion("C02", "Sono e Recuperação", "Nos dias de folga, quantas horas você dorme em média por noite?", "numeric", unit="horas/noite"),
    SurveyQuestion("C03", "Sono e Recuperação", "Com que frequência você sente exaustão física ao final do expediente?", "likert_1_5", ["1 - Nunca", "2 - Raramente", "3 - Às vezes", "4 - Frequentemente", "5 - Sempre"]),
    SurveyQuestion("C04", "Sono e Recuperação", "Com que frequência você sente esgotamento mental ou estresse relacionado ao horário de trabalho?", "likert_1_5", ["1 - Nunca", "2 - Raramente", "3 - Às vezes", "4 - Frequentemente", "5 - Sempre"]),
    SurveyQuestion("C05", "Sono e Recuperação", "Você sente que seus dias de folga atuais são suficientes para recuperar sua energia física e mental?", "likert_1_5", ["1 - Totalmente insuficientes", "2 - Insuficientes", "3 - Parcialmente suficientes", "4 - Suficientes", "5 - Totalmente suficientes"]),

    SurveyQuestion("D01", "Tempo Social e Familiar", "Nos dias úteis (dias trabalhados), quantas horas livres líquidas você tem para convívio familiar ou pessoal?", "numeric", unit="horas/dia"),
    SurveyQuestion("D02", "Tempo Social e Familiar", "Com que frequência seu horário de saída do trabalho dificulta encontrar familiares ou cuidar de filhos/dependentes durante a semana?", "likert_1_5", ["1 - Nunca", "2 - Raramente", "3 - Às vezes", "4 - Frequentemente", "5 - Sempre"]),
    SurveyQuestion("D03", "Tempo Social e Familiar", "Quantas horas por semana você dedica a estudos, cursos ou qualificação profissional?", "numeric", unit="horas/semana"),
    SurveyQuestion("D04", "Tempo Social e Familiar", "Quantas horas por semana você dedica a tarefas domésticas e cuidados (limpeza, compras, refeições, cuidados)?", "numeric", unit="horas/semana"),
    SurveyQuestion("D05", "Tempo Social e Familiar", "Quantas horas por semana você dedica a lazer, atividade física ou descanso ativo?", "numeric", unit="horas/semana"),

    SurveyQuestion("E01", "Renda e Produtividade", "Qual a sua faixa de rendimento mensal líquido no trabalho principal?", "single_choice", ["Até 1 salário mínimo", "Mais de 1 a 2 salários mínimos", "Mais de 2 a 3 salários mínimos", "Mais de 3 a 5 salários mínimos", "Acima de 5 salários mínimos", "Prefiro não informar"]),
    SurveyQuestion("E02", "Renda e Produtividade", "Houve alteração na sua remuneração mensal (salário base, comissões ou adicionais) devido à sua escala atual?", "single_choice", ["Não houve alteração", "Sim, aumentou", "Sim, diminuiu (ex: perda de horas extras/comissões)", "Não se aplica"]),
    SurveyQuestion("E03", "Renda e Produtividade", "Como você avalia sua produtividade e concentração ao longo do expediente atual (0 a 10)?", "likert_0_10"),
    SurveyQuestion("E04", "Renda e Produtividade", "Qual o seu nível geral de satisfação com a sua jornada de trabalho atual (0 a 10)?", "likert_0_10"),
    SurveyQuestion("E05", "Renda e Produtividade", "Se pudesse escolher livremente mantendo o mesmo salário mensal, qual modelo você preferiria?", "single_choice", ["Escala 6x1 com jornadas diárias mais curtas (ex: 7h20/dia)", "Escala 5x2 mantendo 44h semanais (jornada diária mais longa, ~8h48/dia)", "Escala 5x2 com redução para 40h semanais (8h/dia)", "Escala 5x2 com redução para 36h semanais (7h12/dia)", "Indiferente"]),
]


def get_questionnaire_by_wave(wave: str) -> list[SurveyQuestion]:
    if wave not in ("T0", "T3", "T6", "T12"):
        raise ValueError(f"Onda inválida: {wave}. Use T0, T3, T6 ou T12.")
    return [q for q in SURVEY_INSTRUMENT if wave in q.waves]
