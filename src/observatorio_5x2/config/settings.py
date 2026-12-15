from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
ANALYTICAL_DIR = DATA_DIR / "analytical"
METADATA_DIR = DATA_DIR / "metadata"


@dataclass(frozen=True)
class DataSourceSpec:
    source_id: str
    name: str
    institution: str
    api_url: str | None
    download_format: str
    periodicity: str
    geographic_granularity: str
    available_proxy_variables: list[str]
    methodological_limitations: str
    has_direct_shift_schedule: bool = False


OFFICIAL_DATA_CATALOG: dict[str, DataSourceSpec] = {
    "ibge_sidra_pnadc": DataSourceSpec(
        source_id="ibge_sidra_pnadc",
        name="PNAD Contínua Trimestral (Tabelas Agregadas SIDRA)",
        institution="IBGE",
        api_url="https://apisidra.ibge.gov.br/values",
        download_format="JSON / CSV",
        periodicity="Trimestral",
        geographic_granularity="Brasil, Grandes Regiões, UF, Capitais",
        has_direct_shift_schedule=False,
        available_proxy_variables=[
            "Habitualmente trabalhadas na semana (faixas de horas)",
            "Efetivamente trabalhadas na semana",
            "Posição na ocupação e categoria do emprego",
            "Grupamento de atividade (CNAE agregada)",
            "Rendimento médio real",
        ],
        methodological_limitations=(
            "A PNAD Contínua mede horas semanais habituais e efetivas, mas NÃO coleta "
            "a escala de folgas (5x2 vs 6x1) nem horários de entrada/saída."
        ),
    ),
    "ipeadata_macro": DataSourceSpec(
        source_id="ipeadata_macro",
        name="Séries Macroeconômicas e Mercado de Trabalho (Ipeadata OData)",
        institution="IPEA",
        api_url="http://www.ipeadata.gov.br/api/odata4",
        download_format="JSON (OData v4)",
        periodicity="Mensal / Trimestral / Anual",
        geographic_granularity="Nacional / Regional",
        has_direct_shift_schedule=False,
        available_proxy_variables=[
            "Taxa de desocupação",
            "Rendimento médio real",
            "Produtividade do trabalho",
            "Massa salarial",
        ],
        methodological_limitations=(
            "Séries agregadas macroeconômicas; úteis para controle de ciclo econômico "
            "e calibragem macro, sem microdados de jornada individual."
        ),
    ),
    "mte_rais": DataSourceSpec(
        source_id="mte_rais",
        name="Relação Anual de Informações Sociais (RAIS - Vínculos e Estabelecimentos)",
        institution="Ministério do Trabalho e Emprego (MTE)",
        api_url="ftp://ftp.mtps.gov.br/pdet/microdados/RAIS",
        download_format="TXT/CSV comprimido (7z) -> CSV",
        periodicity="Anual",
        geographic_granularity="Município / Estabelecimento (CNPJ raiz/ordem)",
        has_direct_shift_schedule=False,
        available_proxy_variables=[
            "Qtd Hora Contr (horas contratuais semanais)",
            "CNAE 2.0 Subclasse (7 dígitos)",
            "CBO 2002 (Ocupação)",
            "Tamanho do Estabelecimento",
            "Remuneração Média Nominal e Real",
            "Motivo e Mês de Desligamento (rotatividade)",
            "Afastamentos por doença/acidente",
        ],
        methodological_limitations=(
            "Cobre exclusivamente o mercado formal celetista/estatutário. "
            "Informa apenas a carga horária semanal contratual (ex: 44h, 40h, 36h), "
            "não discriminando distribuição diária ou escala de folgas."
        ),
    ),
    "mte_novo_caged": DataSourceSpec(
        source_id="mte_novo_caged",
        name="Novo Cadastro Geral de Empregados e Desempregados (Novo CAGED)",
        institution="Ministério do Trabalho e Emprego (MTE)",
        api_url="ftp://ftp.mtps.gov.br/pdet/microdados/NOVO%20CAGED",
        download_format="TXT/CSV comprimido (7z) -> CSV",
        periodicity="Mensal",
        geographic_granularity="Município / CNAE / CBO",
        has_direct_shift_schedule=False,
        available_proxy_variables=[
            "Horas Contratuais",
            "Salário Mensal de Admissão/Desligamento",
            "Saldo de Movimentação",
            "Subclasse CNAE 2.0",
            "Tipo de Movimentação",
        ],
        methodological_limitations=(
            "Registra fluxos mensais (admissões e desligamentos) formais, não estoque total. "
            "Não identifica escala de trabalho (5x2 ou 6x1)."
        ),
    ),
    "datasus_sinan_sim": DataSourceSpec(
        source_id="datasus_sinan_sim",
        name="Sistemas de Informação em Saúde Ocupacional (SINAN / SIM / SIH)",
        institution="Ministério da Saúde / DATASUS",
        api_url="ftp://ftp.datasus.gov.br/dissemin/publicos",
        download_format="DBC -> DBF -> CSV",
        periodicity="Mensal / Anual",
        geographic_granularity="Município",
        has_direct_shift_schedule=False,
        available_proxy_variables=[
            "Notificações de LER/DORT e transtornos mentais relacionados ao trabalho (SINAN)",
            "Acidentes de trabalho graves e de trajeto",
            "CID-10 e ocupação (CBO)",
        ],
        methodological_limitations=(
            "Subnotificação conhecida em saúde ocupacional e ausência de denominador "
            "direto por escala de turno."
        ),
    ),
}
