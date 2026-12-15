from pathlib import Path
from typing import Literal
import pandas as pd


class RaisCagedMicrodataProcessor:
    """
    Processador de microdados oficiais do MTE (RAIS e Novo CAGED) em formato CSV/TXT
    separado por ponto-e-vírgula (padrão PDET/MTE) para camadas Clean e Analytical.

    Distinção de estoque vs. fluxo:
    - RAIS é um estoque (vínculos ativos em 31/12 de cada ano);
    - CAGED é um fluxo (admissões e desligamentos no mês).
    Essa distinção é declarada pelo parâmetro `stock_flow` e nunca inferida do
    nome do arquivo.
    """

    # Nomes alternativos (aliases) das colunas do PDET/MTE, aceitando variantes
    # com/sem acento, espaços e letras minúsculas, para leitura robusta de
    # diferentes layouts de arquivo.
    _COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
        "municipio_ibge": ("Município", "Municipio", "municipio", "Código Município"),
        "cnae_classe": ("CNAE 2.0 Classe", "CNAE 2.0 Classe ", "CNAE Classe", "cnae_classe"),
        "cbo_2002": ("CBO Ocupação 2002", "CBO Ocupacao 2002", "CBO 2002", "cbo_2002"),
        "horas_contratuais_semanais": (
            "Qtd Hora Contr",
            "Qtd. Hora Contratual",
            "Horas Contratuais Semanais",
            "horas_contratuais_semanais",
        ),
        "remuneracao_media_nominal": (
            "Vl Remun Média Nom",
            "Vl Remun Media Nom",
            "Remuneração Média Nominal",
            "remuneracao_media_nominal",
        ),
        "faixa_tamanho_estabelecimento": (
            "Tamanho Estabelecimento",
            "Tamanho do Estabelecimento",
            "faixa_tamanho_estabelecimento",
        ),
        "vinculo_ativo_dez": (
            "Vínculo Ativo 31/12",
            "Vinculo Ativo 31/12",
            "Vínculo Ativo 31/12 ",
            "vinculo_ativo_dez",
        ),
    }

    @classmethod
    def _resolve_column(cls, df: pd.DataFrame, logical_name: str) -> str:
        for alias in cls._COLUMN_ALIASES.get(logical_name, ()):
            if alias in df.columns:
                return alias
        raise KeyError(f"Coluna obrigatória não encontrada para '{logical_name}'. Aliases tentados: {cls._COLUMN_ALIASES.get(logical_name)}")

    @classmethod
    def _read_flexible(cls, raw_csv_path: Path) -> pd.DataFrame:
        last_exc: Exception | None = None
        for encoding in ("latin1", "utf-8", "cp1252"):
            try:
                df = pd.read_csv(
                    raw_csv_path,
                    sep=";",
                    encoding=encoding,
                    dtype=str,
                    low_memory=False,
                )
                # Valida que pelo menos uma coluna obrigatória está presente.
                cls._resolve_column(df, "cnae_classe")
                cls._resolve_column(df, "horas_contratuais_semanais")
                return df
            except Exception as exc:
                last_exc = exc
        raise last_exc if last_exc else ValueError(f"Não foi possível ler {raw_csv_path}")

    @staticmethod
    def _to_number(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series.str.replace(",", ".", regex=False), errors="coerce")

    @classmethod
    def normalize_microdata(
        cls,
        raw_csv_path: Path,
        source: Literal["rais", "caged"] = "rais",
        stock_flow: Literal["stock", "flow"] = "stock",
    ) -> pd.DataFrame:
        """Lê um arquivo microdados PDET/MTE com layout flexível.

        `source` indica a origem (RAIS ou CAGED) e `stock_flow` declara se o
        arquivo representa um estoque (RAIS, vínculos ativos em 31/12) ou um
        fluxo (CAGED, admissões/desligamentos). Nenhum dos dois é inferido do
        nome do arquivo.
        """
        df = cls._read_flexible(raw_csv_path)
        out = pd.DataFrame(
            {
                "source_system": source.upper(),
                "stock_flow": stock_flow,
                "municipio_ibge": df[cls._resolve_column(df, "municipio_ibge")].astype(str),
                "cnae_classe": df[cls._resolve_column(df, "cnae_classe")].astype(str),
                "cbo_2002": df[cls._resolve_column(df, "cbo_2002")].astype(str),
                "horas_contratuais_semanais": cls._to_number(
                    df[cls._resolve_column(df, "horas_contratuais_semanais")]
                ),
                "remuneracao_media_nominal": cls._to_number(
                    df[cls._resolve_column(df, "remuneracao_media_nominal")]
                ),
                "faixa_tamanho_estabelecimento": cls._to_number(
                    df[cls._resolve_column(df, "faixa_tamanho_estabelecimento")]
                ),
                "vinculo_ativo_dez": cls._to_number(
                    df[cls._resolve_column(df, "vinculo_ativo_dez")]
                ),
                "is_observed": True,
                "identifica_escala_5x2_diretamente": False,
            }
        )
        return out

    @staticmethod
    def normalize_rais_vinculos(raw_csv_path: Path) -> pd.DataFrame:
        """Normaliza microdados RAIS (estoque de vínculos ativos em 31/12).

        Mantido para compatibilidade com chamadas existentes. Equivalente a
        ``normalize_microdata(path, source="rais", stock_flow="stock")``.
        """
        return RaisCagedMicrodataProcessor.normalize_microdata(
            raw_csv_path, source="rais", stock_flow="stock"
        )
