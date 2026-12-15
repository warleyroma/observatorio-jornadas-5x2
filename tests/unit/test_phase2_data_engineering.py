import unittest
import tempfile
from pathlib import Path
import pandas as pd
from observatorio_5x2.config.settings import OFFICIAL_DATA_CATALOG
from observatorio_5x2.validation.quality import DataQualityAuditor
from observatorio_5x2.ingestion.ibge_sidra import IBGESidraConnector
from observatorio_5x2.validation.schemas import EstablishmentProfileContract, LineageMetadata
from observatorio_5x2.processing.rais_caged import RaisCagedMicrodataProcessor


class TestPhase2DataEngineering(unittest.TestCase):
    def test_official_catalog_does_not_hallucinate_shift_variable(self):
        for source_id, spec in OFFICIAL_DATA_CATALOG.items():
            self.assertFalse(
                spec.has_direct_shift_schedule,
                f"A base {source_id} não deve ser marcada como tendo identificação direta de escala 5x2.",
            )
            self.assertGreater(len(spec.methodological_limitations), 20)

    def test_sidra_parser_and_lineage_persistence(self):
        mock_sidra_json = [
            {"D1C": "Brasil (Código)", "D1N": "Brasil", "D2C": "Variável (Código)", "D2N": "Variável", "D3C": "Trimestre (Código)", "D3N": "Trimestre", "MN": "Unidade de Medida", "V": "Valor"},
            {"D1C": "1", "D1N": "Brasil", "D2C": "4090", "D2N": "Pessoas ocupadas", "D3C": "202401", "D3N": "1º trimestre 2024", "MN": "Mil pessoas", "V": "100234"},
            {"D1C": "1", "D1N": "Brasil", "D2C": "4090", "D2N": "Pessoas ocupadas", "D3C": "202402", "D3N": "2º trimestre 2024", "MN": "Mil pessoas", "V": "101300"},
        ]
        connector = IBGESidraConnector()
        df = connector.parse_sidra_response(mock_sidra_json, source_tag="SIDRA_T4093")

        self.assertEqual(len(df), 2)
        self.assertEqual(df["value"].tolist(), [100234.0, 101300.0])
        self.assertEqual(df["is_observed"].tolist(), [True, True])

        audit = DataQualityAuditor.audit_dataframe(
            df,
            key_columns=["territory_code", "variable_code", "period_code"],
            numeric_bounds={"value": (0.0, 300000.0)},
        )
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["duplicate_key_rows"], 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_csv = tmp_path / "clean" / "test_sidra.csv"
            meta_dir = tmp_path / "metadata"
            lineage = LineageMetadata(
                dataset_id="test_sidra",
                layer="clean",
                source_system="SIDRA_MOCK",
                extraction_timestamp_utc="2026-12-14T20:00:00Z",
                record_count=len(df),
                is_observed_data=True,
                notes="Teste unitário de linhagem.",
            )
            DataQualityAuditor.save_with_lineage(df, out_csv, meta_dir, lineage)
            self.assertTrue(out_csv.exists())
            self.assertTrue((meta_dir / "test_sidra_clean_lineage.json").exists())

    def test_data_quality_auditor_catches_duplicates_and_bounds(self):
        df = pd.DataFrame(
            {
                "id": ["A", "A", "B"],
                "horas": [40.0, 40.0, -5.0],
            }
        )
        audit = DataQualityAuditor.audit_dataframe(
            df,
            key_columns=["id"],
            numeric_bounds={"horas": (1.0, 60.0)},
        )
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["duplicate_key_rows"], 1)
        self.assertEqual(audit["out_of_bounds_violations"]["horas"], 1)

    def test_establishment_contract_validation(self):
        est = EstablishmentProfileContract(
            establishment_id="EST_001",
            cnae_divisao="47",
            setor_agregado="Comércio Varejista",
            porte_estabelecimento="Média",
            regiao="Nordeste",
            uf="MA",
            qtd_vinculos_ativos=65,
            carga_horaria_contratual_media=44.0,
            salario_medio_mensal=2150.0,
            taxa_rotatividade_anual=0.42,
            operacao_continua=False,
            is_observed=False,
        )
        self.assertEqual(est.qtd_vinculos_ativos, 65)
        self.assertFalse(est.is_observed)

        with self.assertRaises(ValueError):
            EstablishmentProfileContract(
                establishment_id="EST_ERR",
                cnae_divisao="471",
                setor_agregado="Comércio",
                porte_estabelecimento="Pequena",
                regiao="Sul",
                uf="RS",
                qtd_vinculos_ativos=10,
                carga_horaria_contratual_media=40.0,
                salario_medio_mensal=2000.0,
                taxa_rotatividade_anual=0.2,
                operacao_continua=False,
                is_observed=False,
            )

    def test_rais_normalizer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_file = Path(tmpdir) / "rais_sample.csv"
            raw_file.write_text(
                "Município;CNAE 2.0 Classe;CBO Ocupação 2002;Qtd Hora Contr;Vl Remun Média Nom;Tamanho Estabelecimento;Vínculo Ativo 31/12\n"
                "210530;47113;521110;44;1850,50;5;1\n",
                encoding="latin1",
            )
            df = RaisCagedMicrodataProcessor.normalize_rais_vinculos(raw_file)
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(df["remuneracao_media_nominal"].iloc[0], 1850.50)
            self.assertFalse(bool(df["identifica_escala_5x2_diretamente"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
