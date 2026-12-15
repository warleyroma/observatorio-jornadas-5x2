from dataclasses import dataclass, asdict
from typing import Literal


@dataclass
class LineageMetadata:
    dataset_id: str
    layer: Literal["raw", "clean", "analytical"]
    source_system: str
    extraction_timestamp_utc: str
    record_count: int
    is_observed_data: bool
    notes: str
    schema_version: str = "1.0.0"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EstablishmentProfileContract:
    establishment_id: str
    cnae_divisao: str
    setor_agregado: str
    porte_estabelecimento: Literal["MEI/Micro", "Pequena", "Média", "Grande"]
    regiao: Literal["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"]
    uf: str
    qtd_vinculos_ativos: int
    carga_horaria_contratual_media: float
    salario_medio_mensal: float
    taxa_rotatividade_anual: float
    operacao_continua: bool
    is_observed: bool

    def __post_init__(self):
        if len(self.cnae_divisao) != 2:
            raise ValueError("cnae_divisao deve conter exatamente 2 dígitos.")
        if len(self.uf) != 2:
            raise ValueError("uf deve conter exatamente 2 caracteres.")
        if self.qtd_vinculos_ativos < 1:
            raise ValueError("qtd_vinculos_ativos deve ser >= 1.")
        if not (0 < self.carga_horaria_contratual_media <= 60):
            raise ValueError("carga_horaria_contratual_media deve estar entre (0, 60].")
        if self.salario_medio_mensal < 0:
            raise ValueError("salario_medio_mensal não pode ser negativo.")
        if self.taxa_rotatividade_anual < 0:
            raise ValueError("taxa_rotatividade_anual não pode ser negativa.")
        self.carga_horaria_contratual_media = round(self.carga_horaria_contratual_media, 2)
