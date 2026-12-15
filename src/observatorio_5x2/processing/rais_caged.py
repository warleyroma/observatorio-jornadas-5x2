from pathlib import Path
import pandas as pd


class RaisCagedMicrodataProcessor:
    """
    Processador de microdados oficiais do MTE (RAIS e Novo CAGED) em formato CSV/TXT
    separado por ponto-e-vírgula (padrão PDET/MTE) para camadas Clean e Analytical.
    """

    @staticmethod
    def normalize_rais_vinculos(raw_csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(
            raw_csv_path,
            sep=";",
            encoding="latin1",
            dtype=str,
            low_memory=False,
        )
        return pd.DataFrame(
            {
                "municipio_ibge": df["Município"].astype(str),
                "cnae_classe": df["CNAE 2.0 Classe"].astype(str),
                "cbo_2002": df["CBO Ocupação 2002"].astype(str),
                "horas_contratuais_semanais": pd.to_numeric(df["Qtd Hora Contr"], errors="coerce"),
                "remuneracao_media_nominal": pd.to_numeric(
                    df["Vl Remun Média Nom"].str.replace(",", ".", regex=False), errors="coerce"
                ),
                "faixa_tamanho_estabelecimento": pd.to_numeric(df["Tamanho Estabelecimento"], errors="coerce"),
                "vinculo_ativo_dez": pd.to_numeric(df["Vínculo Ativo 31/12"], errors="coerce"),
                "is_observed": True,
                "identifica_escala_5x2_diretamente": False,
            }
        )
