import sys
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.config.settings import OFFICIAL_DATA_CATALOG, CLEAN_DIR, ANALYTICAL_DIR, RAW_DIR
from observatorio_5x2.ingestion.historical_pipeline import (
    HistoricalIngestionOrchestrator,
    RECOMMENDED_WINDOW,
    DEFAULT_SERIES_SPECS,
)
from observatorio_5x2.models.historical_forecaster import HistoricalTimeSeriesForecaster
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator
from observatorio_5x2.indicators.kpis import ObservatoryIndicatorBuilder
from observatorio_5x2.api.service import ObservatoryService
from observatorio_5x2.survey.sampling import StratifiedSurveySampler
from observatorio_5x2.survey.instrument import get_questionnaire_by_wave
from observatorio_5x2.processing.local_data_pipeline import LocalEmpiricalDataPipeline

st.set_page_config(page_title="Observatório 5x2 — Inteligência sobre Jornadas", layout="wide")

st.title("Observatório 5x2 — Inteligência Estatística, Simulação e Previsão")
st.caption(
    "Transparência epistêmica: dados oficiais (IBGE SIDRA, Ipeadata, RAIS, CAGED, DATASUS) "
    "são observados (is_observed_data=True) e NÃO identificam diretamente a escala 5x2 vs 6x1. "
    "Projeções e simulações de cenário são explicitamente marcadas como não observadas (is_observed_data=False)."
)

with st.sidebar:
    st.header("Parâmetros do Simulador")
    regime = st.selectbox("Regime de escala", ["5x2", "6x1"], index=0)
    weekly_hours = st.slider("Carga horária semanal contratual (h)", 30.0, 48.0, 40.0, 1.0)
    baseline_hours = st.number_input("Jornada semanal de referência (h)", 30.0, 48.0, 44.0, 1.0)
    consecutive_off = st.checkbox("Folgas consecutivas (ex.: sáb/dom)", value=True)
    autonomy = st.checkbox("Autonomia/negociação de escolha da escala", value=True)
    commute_h = st.slider("Deslocamento diário total (h)", 0.0, 5.0, 1.5, 0.25)
    sector = st.selectbox(
        "Setor econômico",
        [
            "Comércio varejista",
            "Supermercados e atacado",
            "Indústria",
            "Hospitais",
            "Tecnologia e informação",
            "Atendimento ao cliente / Call center",
            "Hotelaria e turismo",
            "Alimentação e restaurantes",
        ],
    )
    firm_size = st.selectbox("Porte do estabelecimento", ["MEI/Micro", "Pequena", "Média", "Grande"], index=2)
    continuous_op = st.checkbox("Operação contínua (7 dias/semana)", value=False)
    horizon = st.selectbox(
        "Horizonte de projeção",
        ["short_0_3m", "medium_3_12m", "long_gt_12m"],
        index=1,
        format_func=lambda x: {
            "short_0_3m": "Curto prazo (<= 3 meses)",
            "medium_3_12m": "Médio prazo (3 a 12 meses)",
            "long_gt_12m": "Longo prazo (> 12 meses)",
        }[x],
    )
    n_sims = st.slider("Simulações Monte Carlo", 500, 5000, 1500, 500)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Dados Históricos & Previsão Empírica",
        "2. Simulador 6x1 vs 5x2",
        "3. Bases Locais (RAIS / Pesquisa)",
        "4. Pesquisa Longitudinal (T0–T12)",
        "5. Catálogo Oficial & Exportação",
    ]
)

with tab1:
    st.subheader("Séries Históricas Oficiais (IBGE SIDRA & Ipeadata) e Previsão Temporal")
    st.info(f"**Janela científica:** {RECOMMENDED_WINDOW.label} — {RECOMMENDED_WINDOW.rationale}")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Executar / Atualizar Ingestão Oficial (SIDRA + Ipeadata)"):
            with st.spinner("Coletando séries oficiais e auditando linhagem..."):
                orch = HistoricalIngestionOrchestrator()
                man = orch.ingest_series_list(DEFAULT_SERIES_SPECS, RECOMMENDED_WINDOW)
                st.success("Ingestão concluída e manifesto atualizado!")
                st.json(man["series_results"])

    with col_btn2:
        horizon_steps = st.number_input("Passos futuros para previsão das séries", 2, 16, 8, 1)
        if st.button("Rodar Previsão Empírica (com Backtest Rolling)"):
            forecaster = HistoricalTimeSeriesForecaster(seed=42)
            fc_out = forecaster.run_on_ingested_clean_dir(horizon_steps=int(horizon_steps))
            if fc_out["series_forecasted"] == 0:
                st.warning("Nenhuma série limpa encontrada em data/clean/. Rode primeiro a ingestão oficial.")
            else:
                st.success(f"Previsão gerada para {fc_out['series_forecasted']} séries observadas.")

    manifest_file = ANALYTICAL_DIR / "historical_ingestion_manifest.json"
    if manifest_file.exists():
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        st.markdown("#### Arquivos Ingeridos (`is_observed_data=True`)")
        files_df = pd.DataFrame.from_dict(manifest_data.get("files", {}), orient="index")
        if not files_df.empty:
            st.dataframe(files_df, use_container_width=True)
            selected_ds = st.selectbox("Visualizar série observada", list(manifest_data["files"].keys()))
            csv_p = Path(manifest_data["files"][selected_ds]["csv_path"])
            if csv_p.exists():
                df_obs = pd.read_csv(csv_p)
                st.dataframe(df_obs.tail(12), use_container_width=True)
                if "value" in df_obs.columns:
                    chart_col = "period_code" if "period_code" in df_obs.columns else "reference_date"
                    st.line_chart(df_obs.set_index(chart_col)["value"])
    else:
        st.warning("Manifesto de ingestão ainda não encontrado. Clique no botão acima ou rode `python3 run_ingestion.py`.")

    fc_json = ANALYTICAL_DIR / "historical_series_forecasts.json"
    if fc_json.exists():
        fc_data = json.loads(fc_json.read_text(encoding="utf-8"))
        st.markdown("#### Projeções Empíricas das Séries Históricas (`is_observed_data=False`)")
        for ds_id, summary in fc_data.get("forecasts", {}).items():
            with st.expander(
                f"{summary['series_description']} | Último observado: {summary['last_observed_value']} "
                f"({summary['last_observed_period']}) | Backtest MAE={summary['backtest_mae']} | MAPE={summary['backtest_mape_pct']}%"
            ):
                st.dataframe(pd.DataFrame(summary["forecast_table"]), use_container_width=True)

with tab2:
    st.subheader("Simulação Comparativa de Cenários (Monte Carlo — Não Observado)")
    sim = WorkScheduleScenarioSimulator(seed=42)
    custom_cfg = ScenarioConfig(
        scenario_name=f"Cenário Customizado ({regime} - {weekly_hours:.0f}h)",
        schedule_regime=regime,
        weekly_contracted_hours=weekly_hours,
        consecutive_days_off=consecutive_off,
        worker_choice_autonomy=autonomy,
        daily_commute_hours=commute_h,
        sector=sector,
        firm_size=firm_size,
        continuous_operation=continuous_op,
        horizon=horizon,
    )
    ref_6x1 = ScenarioConfig(
        scenario_name="Referência 6x1 (44h)",
        schedule_regime="6x1",
        weekly_contracted_hours=44.0,
        consecutive_days_off=False,
        worker_choice_autonomy=False,
        daily_commute_hours=commute_h,
        sector=sector,
        firm_size=firm_size,
        continuous_operation=continuous_op,
        horizon=horizon,
    )
    ref_5x2_40 = ScenarioConfig(
        scenario_name="Referência 5x2 (40h, folgas seguidas + escolha)",
        schedule_regime="5x2",
        weekly_contracted_hours=40.0,
        consecutive_days_off=True,
        worker_choice_autonomy=True,
        daily_commute_hours=commute_h,
        sector=sector,
        firm_size=firm_size,
        continuous_operation=continuous_op,
        horizon=horizon,
    )

    single_res = sim.simulate_scenario(custom_cfg, baseline_weekly_hours=baseline_hours, n_simulations=n_sims)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jornada diária média", f"{single_res.daily_work_hours_avg:.2f} h")
    c2.metric(
        "Bem-estar projetado (0–10)",
        f"{single_res.worker_projection['wellbeing_0_10']['mean']:.2f}",
        f"IC90: {single_res.worker_projection['wellbeing_0_10']['p05']:.2f}–{single_res.worker_projection['wellbeing_0_10']['p95']:.2f}",
    )
    c3.metric("Sono projetado (dias úteis)", f"{single_res.worker_projection['sleep_hours_workday']['mean']:.2f} h")
    c4.metric("Necessidade contratação est.", f"{single_res.firm_projection['hiring_need_pct']['mean']:.1f}%")

    df_comp = sim.compare_scenarios([ref_6x1, custom_cfg, ref_5x2_40], baseline_weekly_hours=baseline_hours, n_simulations=n_sims)
    st.dataframe(df_comp, use_container_width=True)

    kpis = ObservatoryIndicatorBuilder.build_worker_kpis(
        avg_daily_work_hours=single_res.daily_work_hours_avg,
        avg_commute_hours=commute_h,
        avg_sleep_hours=single_res.worker_projection["sleep_hours_workday"]["mean"],
        avg_free_time_hours=single_res.worker_projection["weekday_free_time_hours"]["mean"],
        wellbeing_score_0_10=single_res.worker_projection["wellbeing_0_10"]["mean"],
        is_observed_data=False,
    )
    st.markdown("#### Indicadores Consolidados do Trabalhador (`is_observed_data=False`)")
    st.dataframe(ObservatoryIndicatorBuilder.to_dataframe(kpis), use_container_width=True)

with tab3:
    st.subheader("Ingestão de Microdados Locais (RAIS) e Dados da Pesquisa")
    st.write(f"Pasta monitorada para arquivos brutos locais: `{RAW_DIR}`")
    if st.button("Processar arquivos RAIS locais (data/raw/rais*.csv ou .txt)"):
        res_rais = LocalEmpiricalDataPipeline.ingest_rais_directory()
        st.json(res_rais)

    uploaded_survey = st.file_uploader("Enviar CSV da pesquisa longitudinal (T0–T12)", type=["csv"])
    if uploaded_survey is not None:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        tmp_survey = RAW_DIR / uploaded_survey.name
        tmp_survey.write_bytes(uploaded_survey.getvalue())
        res_surv = LocalEmpiricalDataPipeline.validate_and_ingest_survey_csv(tmp_survey)
        st.success("Base da pesquisa validada (orçamento de 24h) e salva na camada clean!")
        st.json(res_surv)

with tab4:
    st.subheader("Protocolo Longitudinal Original (Ondas T0, T3, T6 e T12)")
    sample_plan = StratifiedSurveySampler.compute_sample_size()
    st.json(sample_plan)
    wave_sel = st.selectbox("Inspecionar questionário por onda", ["T0", "T3", "T6", "T12"])
    qs = get_questionnaire_by_wave(wave_sel)
    st.dataframe(
        pd.DataFrame(
            [{"id": q.question_id, "bloco": q.block, "pergunta": q.text, "tipo": q.response_type} for q in qs]
        ),
        use_container_width=True,
    )

with tab5:
    st.subheader("Catálogo de Fontes Oficiais e Resumo Executivo")
    svc = ObservatoryService(seed=42)
    st.dataframe(pd.DataFrame(svc.get_catalog_summary()), use_container_width=True)
    if st.button("Gerar Artefatos Executivos em data/analytical/"):
        rep = svc.run_executive_report()
        st.success("Artefatos executivos gerados!")
        st.json(rep)
