import json
from pathlib import Path
from datetime import datetime, timezone
from observatorio_5x2.config.settings import ANALYTICAL_DIR, OFFICIAL_DATA_CATALOG
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator
from observatorio_5x2.indicators.kpis import ObservatoryIndicatorBuilder


class ObservatoryService:
    """Camada de serviço para consulta de catálogo, simulações e exportação de resumo executivo."""

    def __init__(self, seed: int = 42):
        self.simulator = WorkScheduleScenarioSimulator(seed=seed)

    def get_catalog_summary(self) -> list[dict]:
        return [
            {
                "source_id": spec.source_id,
                "institution": spec.institution,
                "has_direct_shift_schedule": spec.has_direct_shift_schedule,
                "methodological_limitations": spec.methodological_limitations,
            }
            for spec in OFFICIAL_DATA_CATALOG.values()
        ]

    def run_executive_report(self, output_dir: Path = ANALYTICAL_DIR) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        scenarios = [
            ScenarioConfig("Base 6x1 (44h)", "6x1", 44.0, False, False, 1.5, "Comércio varejista", "Média", False, "medium_3_12m"),
            ScenarioConfig("5x2 44h folgas seguidas", "5x2", 44.0, True, True, 1.5, "Comércio varejista", "Média", False, "medium_3_12m"),
            ScenarioConfig("5x2 36h folgas seguidas + escolha", "5x2", 36.0, True, True, 1.5, "Comércio varejista", "Média", False, "medium_3_12m"),
        ]
        df_comp = self.simulator.compare_scenarios(scenarios, baseline_weekly_hours=44.0, n_simulations=1000)
        comp_path = output_dir / "executive_scenarios_comparison.csv"
        df_comp.to_csv(comp_path, index=False, encoding="utf-8")

        best_row = df_comp.iloc[-1]
        kpis = ObservatoryIndicatorBuilder.build_worker_kpis(
            avg_daily_work_hours=float(best_row["horas_dia_media"]),
            avg_commute_hours=1.5,
            avg_sleep_hours=float(best_row["sono_medio_h"]),
            avg_free_time_hours=3.2,
            wellbeing_score_0_10=float(best_row["bem_estar_medio"]),
            evidence_origin="simulated",
        )
        kpis_path = output_dir / "executive_worker_kpis.csv"
        ObservatoryIndicatorBuilder.to_dataframe(kpis).to_csv(kpis_path, index=False, encoding="utf-8")

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "is_observed_data": False,
            "official_sources_count": len(OFFICIAL_DATA_CATALOG),
            "any_official_source_identifies_5x2_directly": any(
                s.has_direct_shift_schedule for s in OFFICIAL_DATA_CATALOG.values()
            ),
            "scenarios_compared": int(len(df_comp)),
            "artifacts": {
                "scenarios_comparison_csv": str(comp_path),
                "worker_kpis_csv": str(kpis_path),
            },
        }
        report_path = output_dir / "executive_summary.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        report["artifacts"]["executive_summary_json"] = str(report_path)
        return report
