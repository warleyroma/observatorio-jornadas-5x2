# Observatório 5x2

Arquitetura analítica, estatística e de simulação para investigar impactos de regimes de jornada de trabalho (`6x1` vs `5x2`, com ou sem redução de carga horária semanal) sobre trabalhadores e estabelecimentos no Brasil.

## Principais Módulos e Fases
- **Configuração e Fontes Oficiais (`config/settings.py`, `ingestion/`, `processing/`, `validation/`):** Catálogo de fontes públicas (IBGE SIDRA/PNAD Contínua, Ipeadata, RAIS, Novo CAGED, DATASUS), contratos de dados, auditoria de qualidade e linhagem JSON (`is_observed_data`).
- **Pesquisa Longitudinal Original (`survey/`):** Instrumento multi-onda (`T0`, `T3`, `T6`, `T12`), dimensionamento amostral estratificado, pós-estratificação (*raking*), pseudonimização HMAC-SHA256 (LGPD) e validação do orçamento de 24h.
- **Modelagem Estatística, Causal e Preditiva (`models/`):** Teste $t$ de Welch, *Difference-in-Differences* (DiD 2x2), *Propensity Score Weighting* (IPW / Hájek ATE), heterogeneidade por subgrupos e projeção Monte Carlo (`FutureImpactEngine`) em horizontes curto, médio e longo prazo.
- **Simulador de Cenários (`simulation/scenario_simulator.py`):** Comparação configurável entre cenários `6x1` e `5x2` (folgas consecutivas vs. separadas, autonomia de escolha, deslocamento, setor, porte e operação contínua).
- **Indicadores, Serviço e Resumo Executivo (`indicators/kpis.py`, `api/service.py`, `docs/`):** Consolidação de KPIs, geração de CSVs/JSON executivos em `data/analytical/` e documentação metodológica.

## Execução Rápida
- Executar tudo de uma vez e rodar todos os testes: `python3 run_all.py`
- Executar por fase: `run_phase2.py`, `run_phase3.py`, `run_phase4.py`, `run_phase5.py`, `run_phase6.py`
