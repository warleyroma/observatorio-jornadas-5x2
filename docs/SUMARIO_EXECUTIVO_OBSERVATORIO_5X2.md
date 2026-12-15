# SUMÁRIO EXECUTIVO — OBSERVATÓRIO 5x2

## 1. Visão Geral do Sistema
O **Observatório 5x2** estrutura uma arquitetura analítica e metodológica para investigar os impactos da transição entre escalas de trabalho (em especial `6x1` vs `5x2`, com ou sem redução de carga horária semanal) sobre trabalhadores e estabelecimentos no Brasil.

## 2. Limite Estrutural das Bases Oficiais
As bases públicas oficiais brasileiras (PNAD Contínua/IBGE, RAIS e Novo CAGED/MTE, Ipeadata e DATASUS) **não identificam diretamente** o regime de escala (`5x2` vs `6x1`), a consecutividade das folgas ou a autonomia de negociação da escala. Por isso, o projeto combina:
1. **Engenharia de dados e linhagem auditável** (Fases 1–2);
2. **Protocolo de pesquisa longitudinal original** nas ondas T0, T3, T6 e T12 com salvaguardas LGPD (Fase 3);
3. **Motor estatístico, inferência causal e projeção Monte Carlo** (Fase 4);
4. **Simulador comparativo de cenários** (Fase 5);
5. **Camada de indicadores, serviço de consulta e artefatos executivos** (Fase 6).

## 3. Regra de Transparência Epistêmica
Todo dado ou métrica produzido pelo sistema declara explicitamente se é **observado** (`is_observed_data=True`), **estimado/causal** ou **simulado** (`is_observed_data=False`), evitando confundir projeções paramétricas com evidência empírica coletada.
