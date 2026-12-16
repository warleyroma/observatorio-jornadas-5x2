# Auditoria dos Modelos Matemáticos e Estatísticos — Observatório 5x2

**Objetivo:** avaliar se os resultados exibidos no dashboard (Streamlit) têm validade científica, focando nos modelos estatísticos, causais preditivos e de simulação utilizados.
**Escopo:** repositório `observatorio-jornadas-5x2`, módulos `src/observatorio_5x2/models/`, `simulation/`, `indicators/`, `survey/`, `validation/`, `processing/` e o dashboard `app_streamlit.py`.
**Data da auditoria:** 16/12/2026 · **Auditor:** Codex (agente de revisão de código)

---

## 1. Resumo Executivo

O projeto demonstra um **nível elevado de transparência epistêmica**: quase toda saída declara explicitamente se é observada (`is_observed_data=True`), estimada, simulada ou uma projeção (`is_observed_data=False`), documenta pressupostos de identificação, limitações e natureza de cada parâmetro (`observed` / `estimated` / `derived` / `hypothetical` / `user_configured`). Esse é um ponto forte raro e deve ser preservado.

No entanto, **nem todo resultado exibido no dashboard tem validade científica para ser interpretado como evidência empírica do efeito da escala 5x2 vs 6x1**. Os principais riscos são:

1. **Coeficientes do `FutureImpactEngine` não calibrados:** todos os efeitos (bem-estar, sono, contratação, rotatividade) são parâmetros de cenário *hypothetical*/*uncalibrated* sem fonte empírica brasileira. O dashboard exibe esses valores como métricas ("Bem-estar projetado", "Sono projetado") com intervalos p05–p95, o que pode ser lido pelo usuário como estimativa real.
2. **Difference-in-Differences (DiD) com um único pré e um único pós:** não é possível testar tendências paralelas; o código classifica a evidência como `causal_estimate` apenas com base no suporte mínimo de células (n ≥ 5), o que superestima a validade causal.
3. **IPW sem erros-padrão nem diagnósticos de balanço:** apenas o ponto do ATE é reportado; não há erros-padrão, intervalos de confiança, diferenças médias padronizadas antes/depois, nem trimming de escores extremos.
4. **Event study sem agrupamento de erros-padrão (clustering) por unidade:** com dados longitudinais repetidos por unidade, erros HC3 simples não controlam a autocorrelação serial intra-unidade (problema clássico de Bertrand et al., 2004).
5. **Previsão de séries históricas:** o block-bootstrap implementado é uma versão simplificada ("block-bootstrap-ish") com inflação de variância ad-hoc (`scale_h = sqrt(1 + 0.15*h)`) não fundamentada estatisticamente; sazonalidade alinhada por posição do índice, não por calendário.
6. **OLS-HC3 com crítico 1,96:** intervalos usam 1,96 (normal) enquanto os testes usam distribuição t; para amostras pequenas isso é inadequado.

**Recomendação central:** o dashboard deve separar visualmente (badges, cores, avisos obrigatórios) o que é **dado observado** do que é **simulação paramétrica não calibrada**, e os cenários do simulador nunca devem ser exportados ou apresentados como "indicadores" de efeito causal sem declaração explícita do usuário.

---

## 2. Inventário de Modelos e Métodos

| Módulo | Classe/Função | Método estatístico | Natureza da evidência |
|---|---|---|---|
| `models/causal_and_stats.py` | `welch_t_test` | Teste t de Welch (duas amostras, variâncias desiguais), d de Cohen | Associação descritiva |
| `models/causal_and_stats.py` | `difference_in_differences` | DiD 2x2 por OLS; ATT; erros HC3; IC 95% | Estimativa causal (sob pressupostos) |
| `models/causal_and_stats.py` | `propensity_score_ipw_ate` | Escore de propensão (logística IRLS com regularização) + IPW de Hájek; ATE | Estimativa causal (sob pressupostos) |
| `models/causal_and_stats.py` | `subgroup_heterogeneity` | Diferença de médias por subgrupo (CATE descritivo) | Associação descritiva |
| `models/causal_and_stats.py` | `mann_whitney_u` | Mann-Whitney U (Wilcoxon rank-sum); correlação biserial de postos | Associação descritiva |
| `models/causal_and_stats.py` | `ols_hc3_robust` | OLS com erros-padrão robustos HC3 | Estimativa associacional |
| `models/causal_and_stats.py` | `multiple_comparisons_correction` | Bonferroni e Holm (step-down) para controle de FWER | Inferência ajustada |
| `models/causal_and_stats.py` | `event_study` | Event study leads/lags com efeitos fixos de unidade e HC3 | Estimativa exploratória |
| `models/causal_and_stats.py` | `TargetTrialProtocol` | Protocolo de ensaio clínico-alvo (documentação de desenho) | Documentação metodológica |
| `models/predictive_engine.py` | `FutureImpactEngine` | Simulação de Monte Carlo paramétrica; coeficientes de cenário | Simulação (não observado) |
| `models/historical_forecaster.py` | `HistoricalTimeSeriesForecaster` | Tendência linear + sazonalidade fixa por OLS; backtest rolling 1-passo; block-bootstrap simplificado para intervalos P05–P95 | Projeção estatística (não causal) |
| `indicators/kpis.py` | `ObservatoryIndicatorBuilder` | Consolidação de KPIs com classificação epistêmica | Relatório de indicadores |
| `simulation/scenario_simulator.py` | `WorkScheduleScenarioSimulator` | Simulação de cenários comparativa (Monte Carlo via `FutureImpactEngine`) | Simulação (não observado) |
| `simulation/enterprise_engine.py` | `EnterpriseCoverageEngine` | Cobertura operacional por intervalo; déficit/excedente; custo com multiplicador 1,5x (referência CLT) | Simulação operacional (cenário) |
| `survey/sampling.py` | `StratifiedSurveySampler` | Tamanho amostral estratificado; alocação por maior resto; pós-estratificação iterativa (raking/IPF); ESS | Planejamento amostral (projeto) |
| `validation/quality.py` | `DataQualityAuditor` | Auditoria de qualidade: schema, tipos, domínios, duplicatas, extremos, cobertura temporal | Controle de qualidade de dados |

---

## 3. Avaliação Detalhada por Modelo

### 3.1 `causal_and_stats.py` — Motor estatístico e de inferência causal

#### Pontos fortes
- **Não trata correlação como causalidade:** a docstring da classe é explícita e cada método declara `evidence_status` (`descriptive_comparison`, `causal_estimate`, `exploratory_estimate`, `associational_estimate`).
- **Pressupostos de identificação listados:** DiD declara tendências paralelas, ausência de antecipação e SUTVA; IPW declara ignorabilidade condicional, sobreposição e especificação funcional.
- **Verificações mínimas de suporte:** DiD checa contagem nas 4 células (mínimo 5); IPW checa sobreposição do escore de propensão (0,02–0,98).
- **Correção de múltiplas comparações:** Bonferroni e Holm implementados corretamente (controle de FWER).
- **OLS-HC3:** correção de heterocedasticidade adequada; fórmula do HC3 implementada corretamente com alavancagem `h_i` no denominador.
- **TargetTrialProtocol:** boa prática para evitar p-hacking em análises observacionais.

#### Riscos à validade científica

**a) DiD com um único período pré e um único pós (`difference_in_differences`)**
O modelo `y ~ D + T + D*T` com apenas dois períodos não permite testar tendências paralelas — a principal suposição de identificação do DiD. O código marca `evidence_status = "causal_estimate"` se todas as 4 células têm n ≥ 5, mas suporte de células não valida paralelismo. **Recomendação:** exigir múltiplos períodos pré-intervenção (ou usar o `event_study` para checar leads) antes de rotular como `causal_estimate`; caso contrário, classificar como `exploratory_estimate`.

**b) IPW sem incerteza nem balanço (`propensity_score_ipw_ate`)**
- Não há erros-padrão nem intervalos de confiança para o ATE (apenas ponto).
- Não há teste de balanço (diferenças médias padronizadas antes/after da ponderação).
- Não há trimming de unidades fora da região de suporte comum; o clipping em (0,05, 0,95) reduz viés mas não é reportado quantas unidades foram afetadas.
- A regularização L2 (1e-3) no IRLS não tem diagnóstico de convergência além do limite de iterações.
**Recomendação:** adicionar erros-padrão por bootstrap ou função de influência, relatar diferenças médias padronizadas (std diff) pré/pós-ponderação por covariável, e reportar o percentual de observações com escore de propensão fora do suporte comum.

**c) Event study sem clustering (`event_study`)**
- Erros-padrão HC3 correm heterocedasticidade mas **não** a autocorrelação serial dentro de unidade. Com múltiplas observações por unidade tratada, isso tende a superestimar a significância (problema conhecido em painéis; Bertrand et al., 2004).
- Não inclui efeitos fixos de tempo nem controles "never-treated" completos.
**Recomendação:** agregar erros-padrão em cluster por unidade (cluster-robust) ou notificar explicitamente que os intervalos são aproximados.

**d) OLS-HC3 com crítico 1,96 (`ols_hc3_robust`)**
- O p-valor usa distribuição t com `dof = n - k`, mas o IC 95% usa 1,96 (normal). Para amostras pequenas/médias, o crítico correto é o quantil da t de Student. **Recomendação:** usar `stats.t.ppf(0.975, df=dof)` para os intervalos.

**e) Cohen's d no Welch t-test**
- Usa desvio padrão pooled sob variâncias iguais para calcular d, o que é inconsistente com o teste de Welch (variâncias desiguais). Não invalida o teste t, mas o tamanho do efeito pode ser enviesado. **Recomendação:** usar denominador adequado para Welch (ex.: desvio padrão do grupo controle ou média quadrática ponderada por Welch) ou rotular como "aproximado".

**f) Mann-Whitney**
- Implementação correta da correlação biserial de postos (`2U/(n1·n2) − 1`, conforme verificado na auditoria anterior). Documentação afirma corretamente que não é estimador causal. Adequado.

---

### 3.2 `predictive_engine.py` — FutureImpactEngine (Monte Carlo)

#### Pontos fortes
- Separa estritamente projeções hipotéticas de dados observados (`is_observed_data = False`).
- `parameter_specs()` classifica cada parâmetro com natureza `hypothetical`, fonte, justificativa e limitações — excelente prática de transparência.
- Intervalo de incerteza (p05–p95) e probabilidade de melhora são reportados.
- Semente fixa para reprodutibilidade.

#### Riscos à validade científica (CRÍTICO)

**Todos os coeficientes de efeito são não calibrados:** `-0.18` (horas), `-0.25` (deslocamento), `0.45` (folgas consecutivas), `0.40` (autonomia), `1.0` (pressão de cobertura), etc. A documentação própria afirma: *"não há fonte pública brasileira que identifique escala 5x2/6x1 com poder para calibrar esses coeficientes"* e *"resultados deste motor são simulações exploratórias e nunca evidência empírica de efeito causal"*.

**Problema no dashboard:** o dashboard exibe esses resultados como métricas diretas ("Bem-estar projetado 0–10", "Sono projetado", "Necessidade de contratação") com intervalos p05–p95, sem um aviso visível de que a **pontualidade central vem de parâmetros inventados para o cenário**, e não de dados. Um gestor pode interpretar o intervalo p05–p95 como "intervalo de confiança de um efeito real", quando na verdade é apenas dispersão de uma simulação com coeficientes hipotéticos.

**Recomendação:**
1. Nunca exibir `project_worker_outcomes` ou `project_firm_outcomes` como métricas de resultado sem um rótulo obrigatório tipo **"SIMULAÇÃO — PARÂMETROS NÃO CALIBRADOS — NÃO É EVIDÊNCIA EMPIRÍCA"**.
2. Adicionar análise de sensibilidade (variação dos coeficientes) para mostrar quão sensíveis são as projeções.
3. Exibir os coeficientes usados (`parameter_specs`) na tela de resultados, para o usuário inspecionar.
4. Não permitir exportação desses valores como "KPIs" sem confirmação explícita de que o usuário entende a natureza hipotética.

---

### 3.3 `historical_forecaster.py` — Previsão de séries históricas oficiais

#### Pontos fortes
- Modelo simples e transparente: tendência linear + sazonalidade fixa por OLS (caixa preta mínima).
- Backtest rolling 1-passo-à-frente com MAE, RMSE, MAPE (apenas quando significativo), sMAPE e MASE.
- Intervalos de predição por bootstrap de resíduos (block-bootstrapping).
- Declara `directly_identifies_5x2 = False` — reconhece que séries oficiais não identificam escala de folgas.

#### Riscos à validade científica

**a) Block-bootstrap simplificado ("block-bootstrap-ish")**
O código escolhe um único `start` por réplica e usa `res_pool[(start + h) % len(res_pool)]` para cada passo `h`. Isso **não é um moving block bootstrap padrão**: um MBB adequado amostra blocos com reposição e os concatena. Além disso, o `block_length` calculado (raiz quadrada de n) não é efetivamente usado para delimitar o tamanho do bloco — apenas `start` é sorteado e a sequência continua com wrap-around. A inflação de variância `scale_h = sqrt(1 + 0.15*h)` é ad-hoc, sem fundamentação estatística documentada.

**Recomendação:** implementar MBB correto (amostrar blocos de tamanho `block_length` com reposição até completar o horizonte) ou substituir por bootstrap de resíduos iid com intervalos paramétricos; documentar o método de intervalo e evitar "heurísticas não fundamentadas".

**b) Sazonalidade alinhada pelo índice, não pelo calendário**
As dummies sazonais usam `np.arange(n) % period_season`. Se a série não iniciar exatamente no início de um ciclo sazonal (ou tiver períodos faltantes), as dummies estarão desalinhadas do calendário real.

**c) Poucas observações para backtest**
`n_bt = min(8, max(3, n // 3))` — com séries curtas (ex.: n = 12), só 3–4 pontos de backtest, o que torna MAE/RMSE instáveis.

**Recomendação:** reportar o número de pontos de backtest junto com as métricas e evitar decisões com séries < 20 observações.

---

### 3.4 `indicators/kpis.py` — ObservatórioIndicatorBuilder

#### Pontos fortes
- Cada `IndicatorRecord` carrega `evidence_type`, `is_observed_data`, `nature`, `source`, `period`, `methodology`, `limitations` e `caveat`.
- Separa claramente observado vs. simulado.

#### Risco
- Valores são arredondados e exibidos sem contexto de incerteza quando simulados (o IC vem do simulador, mas o registro do KPI mostra apenas o ponto médio).
**Recomendação:** quando `is_observed_data = False`, incluir no `caveat` ou `limitations` uma referência explícita aos parâmetros não calibrados usados.

---

### 3.5 `simulation/scenario_simulator.py` e `enterprise_engine.py`

#### Pontos fortes
- Não aplica multiplicadores ocultos por setor/porte (esses são apenas contexto descritivo).
- Validação explícita de consistência de carga horária (`workdays × daily = weekly`).
- Todo resultado marcado `is_observed_data = False`.
- Custos da empresa classificados por natureza epistêmica (`observed` / `user_informed` / `estimated`).

#### Riscos
Dependência direta do `FutureImpactEngine` (coeficientes não calibrados) para projeções de bem-estar, sono, rotatividade e contratação. Os mesmos problemas da seção 3.2 se aplicam.

---

### 3.6 `survey/sampling.py` — Planejamento amostral e raking

#### Pontos fortes
- Fórmula padrão para tamanho amostral com efeito de delineamento (design effect) e attrition.
- Alocação estratificada por maior resto com piso por estrato e controle de viabilidade.
- Raking iterativo (IPF) com diagnóstico completo: convergência, ESS, razão ESS/n, pesos extremos, margens atingidas vs. alvo.
- ESS calculado corretamente: `(Σw)² / Σw²`.

#### Observação
- Se uma categoria de margem estiver ausente da amostra (`current_sum == 0`), o raking ignora essa categoria e pode não convergir para o alvo. Isso é documentado implicitamente; recomenda-se validar suporte das categorias antes do raking.

---

### 3.7 `validation/quality.py` — Auditoria de qualidade de dados

#### Pontos fortes
- Abrangente: schema, tipos, domínios, duplicatas, bounds, consistência temporal, extremos e cobertura.
- Grava linhagem (lineage) JSON com data/hora UTC.
- Semântica clara de `passed` (duplicatas de chave e violações de bounds).

#### Recomendação menor
- Falhas de schema/tipo/domínio não alteram o `passed` global (ficam em chaves próprias). Considere agregar uma flag `quality_passed_strict` que inclua todas as dimensões, para uso em portais de dados.

---

## 4. Problemas Críticos Priorizados (Impacto no Dashboard)

| Prioridade | Componente | Problema | Impacto na validade do dashboard |
|------------|-----------|----------|----------------------------------|
| **1 (Crítico)** | `FutureImpactEngine` | Coeficientes 100% hipotéticos, não calibrados, exibidos como métricas de resultado | O usuário pode interpretar simulação de cenário como evidência empírica do efeito 5x2 vs 6x1 |
| **2 (Alto)** | DiD | `evidence_status = causal_estimate` sem teste de tendências paralelas (pré único) | Afirmações causais não suportadas |
| **3 (Alto)** | IPW | Sem erros-padrão, sem balanço, sem trimming | Incerteza do ATE desconhecida; viés de amostra não avaliado |
| **4 (Médio)** | Event study | Sem clustering de erros por unidade | Superestima significância em dados longitudinais |
| **5 (Médio)** | Previsão de séries | Block-bootstrap não padrão + inflação ad-hoc de variância | Intervalos P05–P95 não têm cobertura garantida |
| **6 (Médio)** | OLS-HC3 | IC com 1,96 (normal) em vez de t de Student | Intervalos ligeiramente estreitos demais em amostras pequenas |

---

## 5. Recomendações para Garantir Validade Científica no Dashboard

### 5.1 Regras de apresentação (dashboard / `app_streamlit.py`)

1. **Badge epistêmico obrigatório:** todo card/métrica do Tab 2 (Simulador) deve exibir um selo visível: **"SIMULAÇÃO — NÃO OBSERVADO — PARÂMETROS NÃO CALIBRADOS"**.
2. **Separação visual:** dados observados (Tabs 1, 3, 5) em uma cor; simulações/projeções (Tabs 2, 4) em outra.
3. **Não exportar simulado como indicador:** o botão "Gerar Artefatos Executivos" (Tab 5) já marca `is_observed_data=False`; manter isso e adicionar confirmação do usuário.
4. **Exibir parâmetros usados:** ao mostrar resultados do simulador, listar os coeficientes de cenário (`parameter_specs`) utilizados para aquela projeção.
5. **Adicionar análise de sensibilidade:** variar os coeficientes hipotéticos ±X% e mostrar o intervalo resultante, para o usuário ver a fragilidade dos números centrais.

### 5.2 Correções nos modelos

1. **DiD:** exigir ≥ 3 períodos pré-intervenção ou encaminhar para `event_study`; apenas então classificar como `causal_estimate`.
2. **IPW:** adicionar (i) erros-padrão por bootstrap, (ii) diagnóstico de balanço (std diff pré/pós), (iii) trimming de suporte comum, (iv) relato de observações descartadas por clipping.
3. **Event study:** erro-padrão em cluster por unidade (ou declarar limitação como principal).
4. **OLS-HC3:** usar quantil t-Student com `dof` para ICs.
5. **Previsão:** implementar MBB correto ou intervalo paramétrico documentado; remover ou fundamentar `scale_h`.
6. **Welch t-test:** revisar denominador do d de Cohen para variâncias desiguais.

### 5.3 Documentação e rastreabilidade

1. Manter um **registro de decisões de modelagem** (model card) para cada método usado no dashboard, com: fonte dos dados, pressupostos, testes de validação realizados e limitações conhecidas.
2. Publicar no Tab 6 (Metodologia e Limitações) a lista dos coeficientes não calibrados e seu impacto nas projeções.
3. Versionar os parâmetros de cenário para que resultados reproduzíveis possam ser auditados posteriormente.

---

## 6. O que já está correto e deve ser preservado

- A classificação epistêmica (`observed` / `simulated` / `causal_estimate` / `associational`) está consistente em quase todo o código.
- Nenhuma fonte oficial (PNAD, RAIS, CAGED, Ipeadata) é apresentada como identificando escala 5x2 vs 6x1 — a limitação está documentada no código e no dashboard.
- Não há multiplicadores ocultos por setor ou porte.
- Testes unitários (98 passando) cobrem boa parte desses componentes; manter e ampliar a cobertura para os novos diagnósticos recomendados.
- O relatório de auditoria anterior (`RELATORIO_FINAL_AUDITORIA.md`) já registrou a maioria das limitações conhecidas — este documento as aprofunda do ponto de vista da validade estatística.

---

## 7. Conclusão

Os resultados exibidos no dashboard **têm validade científica apenas quando interpretados dentro de sua natureza epistêmica declarada**:

- **Dados observados oficiais** (PNAD, Ipeadata, RAIS): válidos como contexto macro, mas **não identificam escala 5x2 vs 6x1**.
- **Estimativas causais (DiD, IPW, event study):** válidas **apenas sob os pressupostos de identificação declarados**, que atualmente não são totalmente testáveis no código (ex: tendências paralelas com pré único). Não devem ser apresentadas como prova causal sem ressalvas.
- **Simulações de cenário e projeções (`FutureImpactEngine`, previsão de séries):** **não são evidência empírica**. São exercícios de "e se" com parâmetros não calibrados. Exibi-los como métricas de resultado no dashboard sem aviso explícito compromete a validade científica da ferramenta.

A adoção das recomendações da Seção 5 — especialmente a separação visual e textual entre observado e simulado, a correção do DiD/IPW/event study e a não-exportação de simulados como indicadores — é condição necessária para que o dashboard apresente resultados com validade científica defensível.

---

*Este relatório é uma revisão técnica de código e não substitui uma revisão por pares (peer review) dos métodos estatísticos aplicados ao contexto específico de políticas de jornada de trabalho no Brasil.*

