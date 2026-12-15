# METODOLOGIA ESTATÍSTICA, INFERÊNCIA CAUSAL E MOTOR PREDITIVO (FASE 4)

## 1. Princípios Científicos Obrigatórios
1. **Correlação não é causalidade:** Associações transversais entre escalas (`6x1` vs `5x2`) e bem-estar/produtividade não devem ser interpretadas como efeito causal sem estratégia de identificação explícita e verificação de pressupostos.
2. **Separação estrita entre observado, estimado e simulado:** Toda saída deve declarar explicitamente sua natureza epistêmica (`observed`, `causal_estimate`, `predictive_projection` ou `simulation`).
3. **Transparência sobre dados faltantes de escala nas bases públicas:** Como RAIS, Novo CAGED e PNAD Contínua não identificam diretamente a escala `5x2` vs `6x1`, estimações causais de transição de escala exigem dados longitudinais com grupo de comparação ou variáveis observadas de transição/carga horária.

## 2. Métodos Implementados no Motor Estatístico e Causal (`models/causal_and_stats.py`)
Para cada método, o motor documenta **finalidade**, **dados necessários**, **hipóteses de identificação**, **pressupostos**, **limitações** e **resultados**:
- **Estatística Descritiva Ponderada e Testes de Hipóteses:** Médias, desvios-padrão, quantis, teste $t$ de Welch (variâncias desiguais) e teste de Mann-Whitney $U$ não paramétrico.
- **Regressão Linear (MQO) com Erros-Padrão Robustos (HC3):** Estima associações ajustadas por covariáveis (idade, setor, deslocamento, carga horária) sem alegar causalidade quando há endogeneidade.
- **Difference-in-Differences (DiD 2x2):** Estima o efeito médio do tratamento sobre os tratados (*ATT*) comparando a variação pré e pós-mudança entre grupo tratado (ex.: transição `6x1 -> 5x2`) e grupo controle (`6x1` mantido). Requer **Tendências Paralelas** e ausência de antecipação.
- **Propensity Score Weighting (IPW / ATE):** Estima o Efeito Médio do Tratamento (*ATE*) reponderando observações pelo inverso do escore de propensão estimado via regressão logística estabilizada. Requer **Ignorabilidade Condicional**, **Sobreposição (*Positivity*)** e **SUTVA**.
- **Análise de Heterogeneidade (CATE por Subgrupos):** Estima efeitos estratificados por subgrupos (ex.: deslocamento longo vs. curto, folgas consecutivas vs. separadas, setor).

## 3. Motor Preditivo — 5x2 Future Impact Engine (`models/predictive_engine.py`)
- **Horizontes:** Curto prazo (`<= 3 meses`), Médio prazo (`3 a 12 meses`) e Longo prazo (`> 12 meses`).
- **Variáveis de Trabalhadores:** Tempo livre líquido diário, sono em dias úteis, recuperação, bem-estar, convívio familiar, renda e produtividade percebida.
- **Variáveis de Empresas:** Custos operacionais, necessidade de contratação, cobertura de turnos, produtividade, absenteísmo, rotatividade e horas extras.
- **Incerteza:** Simulação de Monte Carlo gerando média, desvio-padrão e intervalo de incerteza (percentis P5–P95 / IC 90%), além de análise de sensibilidade a parâmetros críticos.
