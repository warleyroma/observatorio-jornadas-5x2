# Observatório 5x2

Arquitetura analítica, estatística e de simulação para investigar impactos de regimes de jornada de trabalho (`6x1` vs `5x2`, com ou sem redução de carga horária semanal) sobre trabalhadores e estabelecimentos no Brasil.

## Principais Módulos e Fases

- **Configuração e Fontes Oficiais (`config/settings.py`, `ingestion/`, `processing/`, `validation/`):** Catálogo de fontes públicas (IBGE SIDRA/PNAD Contínua, Ipeadata, RAIS, Novo CAGED, DATASUS), contratos de dados, auditoria de qualidade e linhagem JSON (`is_observed_data`).
- **Pesquisa Longitudinal Original (`survey/`):** Instrumento multi-onda (`T0`, `T3`, `T6`, `T12`), dimensionamento amostral estratificado, pós-estratificação (*raking*), pseudonimização HMAC-SHA256 (LGPD) e validação do orçamento de 24h.
- **Modelagem Estatística, Causal e Preditiva (`models/`):** Teste $t$ de Welch, *Difference-in-Differences* (DiD 2x2), *Propensity Score Weighting* (IPW / Hájek ATE), heterogeneidade por subgrupos, teste de Mann-Whitney $U$, regressão OLS com erros-padrão robustos HC3, correção de múltiplas comparações (Bonferroni/Holm), *event study* com efeitos fixos por unidade, protocolo de ensaio clínico-alvo (*target trial*), e projeção Monte Carlo (`FutureImpactEngine`) em horizontes curto, médio e longo prazo.
- **Previsão de Séries Históricas (`models/historical_forecaster.py`):** Detecção automática de frequência (mensal/trimestral/anual), backtesting com MAE/RMSE/sMAPE/MASE (MAPE apenas quando significativo), intervalos por *moving-block bootstrap* sobre resíduos, marcando resultados como projeção não-causal.
- **Simulador de Cenários (`simulation/scenario_simulator.py`):** Comparação configurável entre cenários `6x1` e `5x2` (folgas consecutivas vs. separadas, autonomia de escolha, deslocamento, setor, porte e operação contínua).
- **Cobertura Operacional Empresarial (`simulation/enterprise_engine.py`):** Cobertura por intervalo de turno, déficit/excedente de pessoal, necessidade de contratação (teto de horas), horas extras (capacidade da equipe), custos com multiplicador 1,5x (referência CLT) e classificação epistêmica dos parâmetros econômicos.
- **Indicadores, Serviço e Resumo Executivo (`indicators/kpis.py`, `api/service.py`, `docs/`):** Consolidação de KPIs com fonte/período/metodologia/natureza/limitações, geração de CSVs/JSON executivos em `data/analytical/` e documentação metodológica.

## Orçamento de Tempo e Classificação de Regime

- `compute_time_budget`: partição de 24h/dia em sono, trabalho, deslocamento, cuidados, lazer e tempo livre não alocado (explicitamente reportado).
- `classify_schedule_regime`: classifica escala com base na declaração do respondente; **nunca infere 5x2 a partir de regimes diferentes de 6x1**; exige `workdays + rest_days = 7` e `daily_hours × workdays = weekly_hours`.
- `fmt_hours_minutes` / `parse_hhmm`: formatação sem ambiguidade decimal (`08h30min`) e conversão `HH:MM` → minutos.

## Regras de Transparência Epistêmica

Todo dado ou métrica produzido declara explicitamente sua natureza:

| Natureza | Significado |
|---|---|
| `observed` | Coletado de fonte oficial ou pesquisa primária (`is_observed_data=True`) |
| `estimated` | Estimado a partir de dados observados, com intervalo de incerteza |
| `simulated` | Resultado de simulação de cenário (não é evidência empírica) |
| `predictive_projection` | Projeção paramétrica de série histórica (não é causal) |

**Regra fundamental:** simulação e previsão nunca se apresentam como evidência empírica; causalidade requer estratégia de identificação explícita (DiD, IPW, ensaio clínico-alvo, etc.).

## Limitações Conhecidas

1. As bases oficiais brasileiras (PNAD Contínua/IBGE, RAIS, Novo CAGED/MTE, Ipeadata, DATASUS) **não identificam diretamente** o regime de escala (`5x2` vs `6x1`), a consecutividade das folgas nem a autonomia de negociação da escala.
2. Estimativas causais de transição de escala exigem dados longitudinais com grupo de comparação ou variáveis observadas de transição/carga horária.
3. Projeções de `FutureImpactEngine` e `historical_forecaster` usam coeficientes marcados como *hypothetical*/*uncalibrated*; não constituem evidência empírica.
4. O multiplicador de horas extras (1,5x) é uma referência legal (CLT), não um parâmetro arbitrário por setor ou porte.
5. Pseudonimização (HMAC-SHA256) ≠ anonimização: é reversível com o segredo e não impede reidentificação.

## Execução Rápida

- Executar tudo de uma vez e rodar todos os testes: `python3 run_all.py`
- Executar por fase: `run_phase2.py`, `run_phase3.py`, `run_phase4.py`, `run_phase5.py`, `run_phase6.py`
- Rodar a suíte de testes: `python -m pytest tests/ -q`
- Rodar o app Streamlit: `streamlit run app_streamlit.py`

## Variáveis de Ambiente

Copie `.env.example` para `.env` se precisar sobrescrever configurações. Este repositório **não armazena segredos**; não commite `.env` com valores reais.

## Integração Contínua

O workflow `.github/workflows/ci.yml` roda a suíte de testes no Python 3.10, 3.11 e 3.12 a cada push/PR na branch `main`. O arquivo está presente localmente e não é executado remotamente neste repositório.

## Fases do Projeto

| Fase | Conteúdo | Status |
|---|---|---|
| Fases 1–6 | Estrutura base: config, ingestion, processing, validation, survey, models, simulation, indicators, app | Implementado |
| FASE 7 | Previsão de séries históricas (`historical_forecaster.py`) | Concluído |
| FASE 8 | Inferência causal estendida (`causal_and_stats.py`) | Concluído |
| FASE 9 | App Streamlit: aba Metodologia e Limitações, validação de upload, indicação epistêmica | Concluído |
| FASE 10 | Novos testes unitários (11 arquivos, 80 testes; 98 total passando) | Concluído |
| FASE 11 | `.env.example` sem segredos + workflow CI | Concluído |
| FASE 12 | Documentação atualizada (README, data dictionary, limitações) | Concluído |
| FASE 13 | Relatório final de auditoria + empacotamento em `observatorio_5x2_final.zip` | Pendente |

## Documentação Relacionada

- `docs/METODOLOGIA_ESTATISTICA_E_CAUSAL_5X2.md` — Métodos estatísticos, inferência causal e motor preditivo.
- `docs/PROTOCOLO_PESQUISA_ORIGINAL_5X2.md` — Protocolo científico da pesquisa longitudinal original.
- `docs/SUMARIO_EXECUTIVO_OBSERVATORIO_5X2.md` — Sumário executivo do sistema.