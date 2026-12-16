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
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator, REGIMES
from observatorio_5x2.indicators.kpis import ObservatoryIndicatorBuilder
from observatorio_5x2.api.service import ObservatoryService
from observatorio_5x2.survey.sampling import StratifiedSurveySampler
from observatorio_5x2.survey.instrument import get_questionnaire_by_wave
from observatorio_5x2.processing.local_data_pipeline import LocalEmpiricalDataPipeline
from observatorio_5x2.models.predictive_engine import FutureImpactEngine

st.set_page_config(page_title="Observatório 5x2 — Inteligência sobre Jornadas", layout="wide")

st.title("Observatório 5x2 — Inteligência Estatística, Simulação e Previsão")
st.caption(
    "Transparência epistêmica: dados oficiais (IBGE SIDRA, Ipeadata, RAIS, CAGED, DATASUS) "
    "são observados (is_observed_data=True) e NÃO identificam diretamente a escala 5x2 vs 6x1. "
    "Projeções e simulações de cenário são explicitamente marcadas como não observadas (is_observed_data=False)."
)

# --------------------------------------------------------------------------- #
# Sidebar: parâmetros do simulador
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Parâmetros do Simulador")
    regime = st.selectbox(
        "Regime de escala (classificação explícita — nunca inferida)",
        list(REGIMES),
        index=list(REGIMES).index("5x2") if "5x2" in REGIMES else 0,
        help="Informe o regime declarado pelo trabalhador. O sistema não infere 5x2 a partir de outros campos.",
    )
    weekly_hours = st.slider("Carga horária semanal contratual (h)", 30.0, 48.0, 40.0, 1.0)
    baseline_hours = st.number_input("Jornada semanal de referência (h)", 30.0, 48.0, 44.0, 1.0)
    consecutive_off = st.checkbox("Folgas consecutivas (ex.: sáb/dom)", value=True)
    autonomy = st.checkbox("Autonomia/negociação de escolha da escala", value=True)
    commute_h = st.slider("Deslocamento diário total (h)", 0.0, 5.0, 1.5, 0.25)
    sector = st.selectbox(
        "Setor econômico (contexto descritivo, sem multiplicador oculto)",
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
    firm_size = st.selectbox("Porte do estabelecimento (contexto descritivo)", ["MEI/Micro", "Pequena", "Média", "Grande"], index=2)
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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Dados Históricos & Previsão Empírica",
        "2. Simulador 6x1 vs 5x2",
        "3. Bases Locais (RAIS / Pesquisa)",
        "4. Pesquisa Longitudinal (T0–T12)",
        "5. Catálogo Oficial & Exportação",
        "6. Metodologia e Limitações",
    ]
)


# --------------------------------------------------------------------------- #
# Tab 1 — Dados Históricos & Previsão Empírica
# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("Séries Históricas Oficiais (IBGE SIDRA & Ipeadata) e Previsão Temporal")
    st.info(f"**Janela científica:** {RECOMMENDED_WINDOW.label} — {RECOMMENDED_WINDOW.rationale}")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Executar / Atualizar Ingestão Oficial (SIDRA + Ipeadata)"):
            try:
                with st.spinner("Coletando séries oficiais e auditando linhagem..."):
                    orch = HistoricalIngestionOrchestrator()
                    man = orch.ingest_series_list(DEFAULT_SERIES_SPECS, RECOMMENDED_WINDOW)
                st.success("Ingestão concluída e manifesto atualizado!")
                st.json(man["series_results"])
            except Exception as exc:  # noqa: BLE001 — user-facing error boundary
                st.error(f"Falha na ingestão oficial: {exc}")

    with col_btn2:
        horizon_steps = st.number_input("Passos futuros para previsão das séries", 2, 16, 8, 1)
        if st.button("Rodar Previsão Empírica (com Backtest Rolling)"):
            try:
                forecaster = HistoricalTimeSeriesForecaster(seed=42)
                fc_out = forecaster.run_on_ingested_clean_dir(horizon_steps=int(horizon_steps))
                if fc_out["series_forecasted"] == 0:
                    st.warning("Nenhuma série limpa encontrada em data/clean/. Rode primeiro a ingestão oficial.")
                else:
                    st.success(f"Previsão gerada para {fc_out['series_forecasted']} séries.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falha na previsão empírica: {exc}")

    manifest_file = ANALYTICAL_DIR / "historical_ingestion_manifest.json"
    if manifest_file.exists():
        try:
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
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falha ao ler o manifesto de ingestão: {exc}")
    else:
        st.warning("Manifesto de ingestão ainda não encontrado. Clique no botão acima.")

    fc_json = ANALYTICAL_DIR / "historical_series_forecasts.json"
    if fc_json.exists():
        try:
            fc_data = json.loads(fc_json.read_text(encoding="utf-8"))
            st.markdown("#### Projeções Empíricas das Séries Históricas (`is_observed_data=False`)")
            for ds_id, summary in fc_data.get("forecasts", {}).items():
                with st.expander(
                    f"{summary['series_description']} | Último observado: {summary['last_observed_value']} "
                    f"({summary['last_observed_period']}) | Backtest MAE={summary['backtest_mae']} | "
                    f"MAPE={'N/A' if summary['backtest_mape_pct'] is None else summary['backtest_mape_pct']}%"
                ):
                    st.dataframe(pd.DataFrame(summary["forecast_table"]), use_container_width=True)
                    st.caption(f"Frequência detectada: {summary.get('detected_period_season', 'não informada')} — {summary.get('frequency_note', '')}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falha ao ler as projeções empíricas: {exc}")


# --------------------------------------------------------------------------- #
# Tab 2 — Simulador 6x1 vs 5x2
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("Simulação Comparativa de Cenários (Monte Carlo — Não Observado)")
    sim = WorkScheduleScenarioSimulator(seed=42)
    try:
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
    except ValueError as exc:
        st.error(f"Configuração de cenário inválida: {exc}")
        custom_cfg = ref_6x1 = ref_5x2_40 = None

    if custom_cfg is not None:
        val_errors = custom_cfg.validate()
        if val_errors:
            st.error("Cenário customizado com inconsistências: " + "; ".join(val_errors))

        # Persiste o engine no session_state para que calibrações de baseline
        # sobrevivem a reruns do Streamlit.
        if "impact_engine" not in st.session_state:
            st.session_state.impact_engine = FutureImpactEngine(seed=42)
        engine = st.session_state.impact_engine

        # Se o engine persistido foi criado por uma versão anterior do código
        # (sem os novos métodos de calibração), recria-o para garantir a API completa.
        if not hasattr(engine, "set_observed_baseline") or not hasattr(engine, "calibration_summary"):
            st.session_state.impact_engine = FutureImpactEngine(seed=42)
            engine = st.session_state.impact_engine

        # Compartilha a mesma instância calibrada com o simulador de cenário.
        sim = WorkScheduleScenarioSimulator(seed=42)
        sim.engine = engine

        obs_baselines = dict(getattr(engine, "observed_baselines", {})) if getattr(engine, "observed_baselines", None) else None

        # --- Calibração de parâmetros de entrada com dados oficiais do governo ---
        with st.expander("Calibração de parâmetros de entrada com dados oficiais (IBGE SIDRA, RAIS, CAGED, Ipeadata, DATASUS)", expanded=False):
            st.write(
                "Ancore os parâmetros de **entrada** da simulação em séries oficiais do governo. "
                "Isso **não calibra coeficientes de efeito** (bem-estar, sono, turnover), que permanecem "
                "hipotéticos a menos que você insira dados empíricos próprios via `calibrate_from_observed`. "
                "Bases oficiais não identificam escala 5x2 vs 6x1 diretamente; servem apenas como referência de entrada."
            )
            st.info(
                "⚠️ **Entradas manuais via interface nunca são classificadas como observadas.** "
                "Valores digitados nos campos abaixo são registrados como `user_informed` (informado pelo usuário), "
                "não como `observed_official`. Apenas dados ingeridos via fontes oficiais (SIDRA, Ipeadata, RAIS, "
                "CAGED, DATASUS) ou pesquisa primária validada recebem classificação `observed_official` / `primary_research`."
            )
            cal_col1, cal_col2 = st.columns(2)
            with cal_col1:
                baseline_obs = engine.get_observed_baseline("baseline_weekly_hours") if hasattr(engine, "get_observed_baseline") else None
                default_hours = float(baseline_obs) if baseline_obs is not None else float(baseline_hours)
                baseline_weekly_hours_off = st.number_input(
                    "Carga semanal de referência (h) — entrada manual do usuário",
                    min_value=30.0, max_value=60.0,
                    value=default_hours,
                    step=1.0,
                )
                if st.button("Registrar carga semanal como informada pelo usuário"):
                    engine.set_observed_baseline(
                        "baseline_weekly_hours", baseline_weekly_hours_off,
                        source="Entrada manual via interface (user_informed — nunca classificada como observada)",
                        period="não informado",
                        nature="user_informed",
                    )
                    st.success("Baseline de carga semanal registrado como informado pelo usuário.")
                    st.rerun()
            with cal_col2:
                baseline_turnover_obs = engine.get_observed_baseline("baseline_turnover_rate") if hasattr(engine, "get_observed_baseline") else None
                default_turnover = float(baseline_turnover_obs) if baseline_turnover_obs is not None else 0.35
                baseline_turnover_off = st.number_input(
                    "Taxa de turnover baseline — entrada manual do usuário",
                    min_value=0.0, max_value=1.0,
                    value=default_turnover,
                    step=0.01,
                    format="%.3f",
                )
                if st.button("Registrar turnover como informado pelo usuário"):
                    engine.set_observed_baseline(
                        "baseline_turnover_rate", baseline_turnover_off,
                        source="Entrada manual via interface (user_informed — nunca classificada como observada)",
                        period="não informado",
                        nature="user_informed",
                    )
                    st.success("Baseline de turnover registrado como informado pelo usuário.")
                    st.rerun()

            st.markdown("#### Status de calibração atual")
            cal_summary = engine.calibration_summary()
            cal_rows = []
            for s in cal_summary["parametros_entrada_observados"]:
                cal_rows.append({
                    "parâmetro": s["param_id"],
                    "valor": s["value"],
                    "natureza": s["nature"],
                    "fonte": s["source"],
                    "período": s.get("period") or "—",
                    "status": s["calibration_status"],
                })
            if cal_rows:
                st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Nenhum parâmetro de entrada ancorado em fonte oficial ainda.")
            st.caption(cal_summary["evidence_note"])

        single_res = sim.simulate_scenario(
            custom_cfg,
            baseline_weekly_hours=baseline_hours,
            n_simulations=n_sims,
            observed_baselines=obs_baselines,
        )

        # --- Badge epistêmico obrigatório (Tab 2: simulação não observada) ---
        cal_summary = engine.calibration_summary()
        has_observed_input = cal_summary["n_parametros_entrada_observados"] > 0
        has_calibrated_coef = cal_summary["coeficientes_calibrados"] > 0

        if has_observed_input and not has_calibrated_coef:
            badge = (
                "⚠️ **SIMULAÇÃO PARAMÉTRICA / MONTE CARLO — NÃO OBSERVADO — PARÂMETROS DE ENTRADA ANCORADOS EM DADOS OFICIAIS — "
                "COEFICIENTES DE EFEITO HIPOTÉTICOS — NÃO É EVIDÊNCIA CAUSAL DA ESCALA 5x2 vs 6x1.** "
            )
        elif has_calibrated_coef:
            badge = (
                "⚠️ **SIMULAÇÃO PARAMÉTRICA / MONTE CARLO — NÃO OBSERVADO — ALGUNS PARÂMETROS CALIBRADOS — "
                "COEFICIENTES DE EFEITO AINDA PODEM SER HIPOTÉTICOS — NÃO É EVIDÊNCIA CAUSAL POPULACIONAL.** "
            )
        else:
            badge = (
                "⚠️ **SIMULAÇÃO PARAMÉTRICA / MONTE CARLO — NÃO OBSERVADO — PARÂMETROS NÃO CALIBRADOS — NÃO É EVIDÊNCIA EMPIRÍCA.** "
            )
        st.error(
            badge + "Os valores abaixo são projeções de cenário com coeficientes hipotéticos, não medições de efeito real da escala 5x2 vs 6x1."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jornada diária média", f"{single_res.daily_work_hours_avg:.2f} h")
        wb = single_res.worker_projection["wellbeing_0_10"]
        sl = single_res.worker_projection["sleep_hours_workday"]
        c2.metric(
            "Bem-estar projetado (0–10)",
            f"{wb['mean']:.2f}",
            f"p05–p95 (simulação): {wb['p05']:.2f}–{wb['p95']:.2f}",
        )
        c3.metric("Sono projetado (dias úteis)", f"{sl['mean']:.2f} h", f"p05–p95: {sl['p05']:.2f}–{sl['p95']:.2f}")
        c4.metric("Necessidade contratação est.", f"{single_res.firm_projection['hiring_need_pct']['mean']:.1f}%")

        # --- Coeficientes de cenário utilizados (transparência de parâmetros) ---
        coeffs_wb = single_res.worker_projection.get("coefficients_used", {})
        coeffs_firm = single_res.firm_projection.get("coefficients_used", {})
        with st.expander("Parâmetros de cenário utilizados nesta projeção (status de calibração)"):
            st.write(
                "A tabela abaixo mostra cada parâmetro, seu valor, natureza (observado/estimado/derivado/hipotético) "
                "e status de calibração. Coeficientes com status `uncalibrated` são hipotéticos e não constituem "
                "evidência empírica. Parâmetros de entrada com status `calibrated_empirically` foram ancorados em "
                "fonte oficial registrada pelo usuário."
            )
            specs = engine.parameter_specs()
            param_rows = []
            for s in specs:
                param_rows.append({
                    "parâmetro": s["param_id"],
                    "nome": s["name"],
                    "valor": s["value"],
                    "natureza": s["nature"],
                    "status_calibração": s["calibration_status"],
                    "fonte": s["source"],
                })
            st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Use `FutureImpactEngine.set_coefficients(...)` ou "
                "`.calibrate_from_observed(...)` no código para substituir valores hipotéticos "
                "por valores calibrados a partir de dados observados. Na aba 'Catálogo Oficial & Exportação' "
                "você pode consultar as fontes oficiais disponíveis."
            )

        # --- Análise de sensibilidade dos coeficientes hipotéticos ---
        with st.expander("Análise de sensibilidade (um-parâmetro-de-cada-vez)"):
            st.write(
                "Varia cada coeficiente hipotético ±20% e mostra o impacto na média de "
                "bem-estar projetado. Quanto maior o intervalo de saída, mais sensível é a projeção."
            )
            # Usa o engine persistido (pode conter coeficientes calibrados via session_state).
            base_engine = engine
            fixed = dict(
                baseline_free_time_hours=2.5,
                baseline_sleep_hours=6.2,
                baseline_wellbeing_0_10=5.2,
                weekly_hours_delta=float(custom_cfg.weekly_contracted_hours - baseline_hours),
                daily_commute_hours=custom_cfg.daily_commute_hours,
                consecutive_days_off=custom_cfg.consecutive_days_off,
                worker_choice_autonomy=custom_cfg.worker_choice_autonomy,
                horizon=custom_cfg.horizon,
                n_simulations=n_sims,
            )
            sens_rows = []
            for coef_name in [
                "coef_wb_hours", "coef_wb_commute", "coef_wb_consecutive",
                "coef_wb_autonomy", "coef_sleep_consecutive",
            ]:
                base_val = float(getattr(base_engine, coef_name))
                for mult in (0.8, 1.2):
                    test_engine = FutureImpactEngine(seed=42)
                    test_engine.set_coefficients(**{coef_name: base_val * mult})
                    res = test_engine.project_worker_outcomes(**fixed)
                    sens_rows.append({
                        "parameter": coef_name,
                        "value": round(base_val * mult, 4),
                        "multiplier": mult,
                        "output_value": round(res["wellbeing_0_10"]["mean"], 4),
                    })
            if sens_rows:
                sens_df = pd.DataFrame(sens_rows)
                summary = (
                    sens_df.groupby("parameter")["output_value"]
                    .agg(["min", "max", "mean"])
                    .reset_index()
                    .rename(columns={"min": "output_min", "max": "output_max", "mean": "output_mean"})
                )
                summary["output_range"] = (summary["output_max"] - summary["output_min"]).round(6)
                st.write("**Resumo por parâmetro:**")
                st.dataframe(summary.round(4), use_container_width=True, hide_index=True)
                st.write("**Detalhe das variações:**")
                st.dataframe(sens_df.round(4), use_container_width=True, hide_index=True)

        df_comp = sim.compare_scenarios([ref_6x1, custom_cfg, ref_5x2_40], baseline_weekly_hours=baseline_hours, n_simulations=n_sims)
        st.dataframe(df_comp, use_container_width=True)

        # --- KPIs com intervalos de incerteza da simulação ---
        ci95 = {
            "W03": (sl["p05"], sl["p95"]),
            "W05": (wb["p05"], wb["p95"]),
        }
        kpis = ObservatoryIndicatorBuilder.build_worker_kpis(
            avg_daily_work_hours=single_res.daily_work_hours_avg,
            avg_commute_hours=commute_h,
            avg_sleep_hours=single_res.worker_projection["sleep_hours_workday"]["mean"],
            avg_free_time_hours=single_res.worker_projection["weekday_free_time_hours"]["mean"],
            wellbeing_score_0_10=single_res.worker_projection["wellbeing_0_10"]["mean"],
            evidence_origin="simulated",
            ci95=ci95,
            parameters_used=engine.parameter_specs(),
        )
        st.markdown("#### Indicadores Consolidados do Trabalhador (`is_observed_data=False`)")
        kpi_df = ObservatoryIndicatorBuilder.to_dataframe(kpis)
        st.dataframe(kpi_df, use_container_width=True)

        with st.expander("Detalhe epistêmico dos indicadores (fonte, período, método, natureza, limitações)"):
            for k in kpis:
                st.markdown(f"**{k.indicator_id} — {k.name}**")
                st.write(
                    f"- Valor: {k.value} {k.unit} | Categoria: {k.category} | "
                    f"Natureza: {k.nature} | Origem: {k.evidence_origin} | Observado: {k.is_observed_data} | Usuário: {k.is_user_input} | "
                )
                if k.ci95_low is not None and k.ci95_high is not None:
                    st.write(f"- Intervalo p05–p95: {k.ci95_low:.2f} – {k.ci95_high:.2f}")
                if k.uncertainty_note:
                    st.write(f"- {k.uncertainty_note}")
                st.write(f"- Fonte: {k.source}")
                st.write(f"- Período: {k.period}")
                st.write(f"- Metodologia: {k.methodology}")
                st.write(f"- Limitações: {k.limitations}")
                st.write(f"- Caveat: {k.caveat}")
                st.divider()

        with st.expander("Notas metodológicas da simulação"):
            for note in single_res.methodological_notes:
                st.write(f"- {note}")


# --------------------------------------------------------------------------- #
# Tab 3 — Bases Locais (RAIS / Pesquisa)
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Ingestão de Microdados Locais (RAIS) e Dados da Pesquisa")
    st.write(f"Pasta monitorada para arquivos brutos locais: `{RAW_DIR}`")
    if st.button("Processar arquivos RAIS locais (data/raw/rais*.csv ou .txt)"):
        try:
            res_rais = LocalEmpiricalDataPipeline.ingest_rais_directory()
            st.json(res_rais)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falha ao processar arquivos RAIS locais: {exc}")

    uploaded_survey = st.file_uploader("Enviar CSV da pesquisa longitudinal (T0–T12)", type=["csv"])
    if uploaded_survey is not None:
        try:
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            tmp_survey = RAW_DIR / uploaded_survey.name
            tmp_survey.write_bytes(uploaded_survey.getvalue())

            # Validação de schema antes de ingestar: colunas obrigatórias.
            preview = pd.read_csv(tmp_survey, nrows=5)
            required = {"respondent_id", "wave", "escala_atual", "horas_semanais"}
            missing = required - set(preview.columns)
            if missing:
                st.error(
                    "CSV da pesquisa não possui as colunas obrigatórias: "
                    + ", ".join(sorted(missing))
                    + ". Colunas encontradas: " + ", ".join(map(str, list(preview.columns)))
                )
            else:
                res_surv = LocalEmpiricalDataPipeline.validate_and_ingest_survey_csv(tmp_survey)
                st.success("Base da pesquisa validada (orçamento de 24h) e salva na camada clean!")
                st.json(res_surv)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falha ao validar/ingestir CSV da pesquisa: {exc}")


# --------------------------------------------------------------------------- #
# Tab 4 — Pesquisa Longitudinal (T0–T12)
# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("Protocolo Longitudinal Original (Ondas T0, T3, T6 e T12)")
    try:
        sample_plan = StratifiedSurveySampler.compute_sample_size()
        st.json(sample_plan)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Falha ao calcular plano amostral: {exc}")
    wave_sel = st.selectbox("Inspecionar questionário por onda", ["T0", "T3", "T6", "T12"])
    try:
        qs = get_questionnaire_by_wave(wave_sel)
        st.dataframe(
            pd.DataFrame(
                [{"id": q.question_id, "bloco": q.block, "pergunta": q.text, "tipo": q.response_type} for q in qs]
            ),
            use_container_width=True,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Falha ao carregar questionário da onda {wave_sel}: {exc}")


# --------------------------------------------------------------------------- #
# Tab 5 — Catálogo Oficial & Exportação
# --------------------------------------------------------------------------- #
with tab5:
    st.subheader("Catálogo de Fontes Oficiais e Resumo Executivo")
    svc = ObservatoryService(seed=42)
    try:
        st.dataframe(pd.DataFrame(svc.get_catalog_summary()), use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Falha ao carregar o catálogo de fontes oficiais: {exc}")
    if st.button("Gerar Artefatos Executivos em data/analytical/"):
        try:
            rep = svc.run_executive_report()
            st.success("Artefatos executivos gerados!")
            st.json(rep)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falha ao gerar artefatos executivos: {exc}")


# --------------------------------------------------------------------------- #
# Tab 6 — Metodologia e Limitações
# --------------------------------------------------------------------------- #
with tab6:
    st.subheader("Metodologia, Classificação Epistêmica e Limitações")

    st.markdown("### 1. Classificação epistêmica de cada dado")
    st.write(
        "Todo dado do Observatório carrega uma classificação explícita de natureza, "
        "para que nunca se confunda observação com simulação ou associação com causalidade:"
    )
    st.markdown(
        "- **observado**: valor medido em pesquisa de campo ou registro administrativo (`is_observed_data=True`).\n"
        "- **estimado / simulado**: projeção gerada por modelo estatístico ou Monte Carlo (`is_observed_data=False`).\n"
        "- **associação**: diferença de médias ou regressão que NÃO prova causalidade.\n"
        "- **causal_estimate**: estimativa sob pressupostos de identificação explícitos (ex.: DiD, IPW), ainda assim limitada."
    )

    st.markdown("### 2. O que as fontes oficiais NÃO identificam")
    st.write(
        "Nenhuma base oficial pública utilizada (PNAD Contínua/IBGE SIDRA, RAIS/CAGED/MTE, "
        "Ipeadata, DATASUS) coleta a escala de folgas (5x2 vs 6x1) nem horários de entrada/saída. "
        "Elas fornecem apenas variáveis proxy (horas semanais habituais/efetivas, carga contratual). "
        "Portanto, nenhum resultado do Observatório identifica diretamente a escala 5x2 vs 6x1."
    )
    st.markdown(
        "Fontes do catálogo: " + ", ".join(s.name for s in OFFICIAL_DATA_CATALOG.values())
    )

    st.markdown("### 3. Simulação ≠ evidência empírica")
    st.warning(
        "Os resultados do simulador de cenários e do motor de previsão são **simulações paramétricas "
        "(Monte Carlo / OLS com bootstrap)**. Eles não são evidência empírica de efeito da escala 5x2 "
        "sobre saúde, sono ou bem-estar, e não devem ser citados como tal."
    )

    st.markdown("### 4. Causalidade")
    st.write(
        "O módulo de inferência causal (`causal_and_stats.py`) oferece testes descritivos (t de Welch, "
        "Mann-Whitney U), DiD, IPW e event study. Todos exigem pressupostos de identificação explicitados "
        "(tendências paralelas, ignorabilidade condicional, sobreposição) e nenhum deles substitui um "
        "ensaio clínico randomizado. O `TargetTrialProtocol` documenta o desenho prévio da emulação."
    )

    st.markdown("### 5. Limitações gerais")
    st.markdown(
        "- Séries históricas curtas limitam a precisão de previsão e a detecção de sazonalidade.\n"
        "- Bootstrap em blocos (block-bootstrap-ish) aproxima a autocorrelação, mas pressupõe resíduos estacionários.\n"
        "- MAPE é reportado apenas quando significativo (média dos observados distante de zero).\n"
        "- Erros-padrão HC3 corrigem heterocedasticidade, não endogeneidade nem variáveis omitidas.\n"
        "- Setor e porte são contexto descritivo: não há multiplicador oculto por esses critérios.\n"
        "- Pseudonimização (HMAC-SHA256) não é anonimização e é reversível com o segredo."
    )

    st.markdown("### 6. Regimes de escala suportados")
    st.write("Classificações explícitas aceitas (nunca inferidas automaticamente):")
    for r in REGIMES:
        st.write(f"- **{r}**")
