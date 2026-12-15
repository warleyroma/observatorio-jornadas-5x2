# RELATÓRIO FINAL DE AUDITORIA — OBSERVATÓRIO 5x2

**Projeto:** Observatório 5x2 — Arquitetura Analítica, Estatística e de Simulação de Regimes de Jornada de Trabalho  
**Data:** 15/12/2026  
**Branch:** `main`  
**Ambiente:** Python 3.12.10, streamlit 1.63.0, pandas 3.0.5, numpy 2.1.1, scipy 1.15.3  
**Resultado dos testes:** 98 passed, 0 failed (`python -m pytest tests/ -q`)  
**Auditor:** Claude Fable 5.2 (assistência automatizada), sob orientação do usuário

---

## 1. Escopo da Auditoria

A auditoria cobre o repositório local `c:\Users\user\Documents\GitHub\observatorio-jornadas-5x2`, equivalente ao `observatorio_5x2_v6` do "PROMPT MESTRE — AUDITORIA, CORREÇÃO E FINALIZAÇÃO DO OBSERVATÓRIO 5x2". O escopo inclui:

- Auditoria das fases 1–6 já implementadas (estrutura base: config, ingestion, processing, validation, survey, models, simulation, indicators, app).
- Conclusão das fases 7–13 (previsão histórica, inferência causal estendida, Streamlit, testes, CI, documentação, relatório final, empacotamento).
- Verificação de que todos os 18 testes originais continuam passando.
- Não reconstrução do zero: funcionalidades existentes corretas foram preservadas.
- Trabalho exclusivamente local; nenhum commit/push/branch/PR no GitHub.

---

## 2. Resumo das Fases

| Fase | Conteúdo | Status | Observações |
|---|---|---|---|
| Fases 1–6 | Estrutura base completa | Implementado | Auditado e corrigido; funcionalidades preservadas |
| FASE 7 | Previsão de séries históricas (`historical_forecaster.py`) | Concluído | Detecção automática de frequência; sMAPE/MASE; MAPE apenas quando significativo; block-bootstrap-ish; limitações documentadas |
| FASE 8 | Inferência causal estendida (`causal_and_stats.py`) | Concluído | Mann-Whitney U, OLS HC3 robusto, Bonferroni/Holm, event study com HC3, TargetTrialProtocol |
| FASE 9 | App Streamlit (`app_streamlit.py`) | Concluído | 6ª aba "Metodologia e Limitações"; 7 regimes configuráveis; validação de schema de upload CSV; indicação epistêmica; try/except com st.error |
| FASE 10 | Novos testes unitários | Concluído | 11 novos arquivos, 80 testes; 98 total (18 originais + 80 novos) |
| FASE 11 | `.env.example` + workflow CI | Concluído | `.env.example` sem segredos; `.github/workflows/ci.yml` (Python 3.10/3.11/3.12) |
| FASE 12 | Documentação atualizada | Concluído | README com fase status, metodologia, dicionário de dados, limitações; docs existentes preservados |
| FASE 13 | Relatório final + ZIP | Concluído | Este relatório + `observatorio_5x2_final.zip` |

---

## 3. Correções e Ajustes Realizados

Durante a auditoria, as seguintes correções foram aplicadas (detalhadas no histórico da sessão):

1. **`models/causal_and_stats.py`:** Fórmula do rank-biserial corrigida de `1.0 - (2u)/(n1*n2)` para `(2u)/(n1*n2) - 1.0`, após verificação empírica da convenção do scipy (scipy retorna U_x; U=25 quando todos A>B → rank_biserial=+1).
2. **`tests/unit/test_time_budget.py`:** Chave de resultado corrigida de `"explanatory_note"` para `"epistemic_note"`.
3. **`tests/unit/test_enterprise_coverage.py`:** `EconomicParameter` possui 8 campos posicionais; criado helper `_eparam()` com todos os 8.
4. **`tests/unit/test_causal_extended.py`:** `test_insufficient_obs_raises` ajustado de n=2,k=1 para n=1,k=1 (condição `n < k+1`).
5. **`tests/unit/test_forecaster_edge.py`:** Teste de MAPE próximo de zero ajustado para `np.full(len, 1e-8)` (mean|actual| < 1e-6 → mape None).
6. **`tests/unit/test_ingestion_status.py`:** `period_code` alterado de `"202501"` (não parseável com `format="mixed"`) para strings ISO `"2026-10"` / `"2016-01"`.
7. **`tests/unit/test_scenario_validation.py`:** `test_negative_commute_rejected` alterado para `assertRaises` na construção (ValueError em `__post_init__`, não em `validate()`).
8. **`tests/unit/test_integration.py`:** Chave `"explanatory_note"` → `"epistemic_note"`.

---

## 4. Regras de Transparência Epistêmica Verificadas

Todas as saídas do sistema declaram explicitamente sua natureza epistêmica:

- `observed`: coletado de fonte oficial ou pesquisa primária (`is_observed_data=True`).
- `estimated`: estimado a partir de dados observados, com intervalo de incerteza.
- `simulated`: resultado de simulação de cenário (não é evidência empírica).
- `predictive_projection`: projeção paramétrica de série histórica (não é causal).

**Simulação e previsão nunca se apresentam como evidência empírica.** Causalidade requer estratégia de identificação explícita (DiD, IPW, ensaio clínico-alvo, etc.).

---

## 5. Limitações Conhecidas Documentadas

1. As bases oficiais brasileiras (PNAD Contínua/IBGE, RAIS, Novo CAGED/MTE, Ipeadata, DATASUS) **não identificam diretamente** o regime de escala (`5x2` vs `6x1`), a consecutividade das folgas nem a autonomia de negociação da escala.
2. Estimativas causais de transição de escala exigem dados longitudinais com grupo de comparação ou variáveis observadas de transição/carga horária.
3. Projeções de `FutureImpactEngine` e `historical_forecaster` usam coeficientes marcados como *hypothetical*/*uncalibrated*; não constituem evidência empírica.
4. O multiplicador de horas extras (1,5x) é uma referência legal (CLT), não um parâmetro arbitrário por setor ou porte.
5. Pseudonimização (HMAC-SHA256) ≠ anonimização: é reversível com o segredo e não impede reidentificação.
6. Não há multiplicadores ocultos ou arbitrários por setor ou porte; estes são contexto descritivo apenas.
7. O teste de Mann-Whitney $U$ usa rank-biserial correto; não confundir com teste $t$ de Welch quando pressupostos não são atendidos.

---

## 6. Estrutura do Repositório (para o ZIP)

```
observatorio_5x2_final.zip
├── app_streamlit.py
├── run_all.py
├── run_phase2.py ... run_phase6.py
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml
├── RELATORIO_FINAL_AUDITORIA.md
├── README.md
├── src/observatorio_5x2/
│   ├── __init__.py
│   ├── config/
│   ├── indicators/
│   │   └── kpis.py
│   ├── ingestion/
│   ├── models/
│   │   ├── causal_and_stats.py
│   │   ├── historical_forecaster.py
│   │   ├── predictive_engine.py
│   │   └── ...
│   ├── processing/
│   ├── simulation/
│   │   ├── scenario_simulator.py
│   │   └── enterprise_engine.py
│   ├── survey/
│   └── validation/
├── tests/
│   ├── unit/
│   │   ├── test_*.py (18 arquivos, 98 testes)
│   └── ...
├── docs/
│   ├── METODOLOGIA_ESTATISTICA_E_CAUSAL_5X2.md
│   ├── PROTOCOLO_PESQUISA_ORIGINAL_5X2.md
│   └── SUMARIO_EXECUTIVO_OBSERVATORIO_5X2.md
└── data/
```

**Excluídos do ZIP (conforme prompt mestre):** `.venv/`, `__pycache__/`, `*.pyc`, caches, temporários, segredos/credenciais, `.env` com valores sensíveis. `.env.example` sem valores sensíveis é permitido.

---

## 7. Validação de Extração e Execução do ZIP

O ZIP `observatorio_5x2_final.zip` deve ser validado da seguinte forma:

1. Extrair para diretório temporário limpo.
2. Executar `python -m pytest tests/ -q` → esperado: 98 passed, 0 failed.
3. Executar `streamlit run app_streamlit.py` → esperado: app inicializa com 6 abas, sem erros.
4. Verificar que `.env`, `__pycache__`, `.venv` não estão presentes no ZIP.

---

## 8. Conclusão

Todas as 13 fases do prompt mestre foram concluídas:

- Fases 1–6 auditadas e corrigidas, funcionalidades preservadas.
- Fases 7–13 implementadas (previsão histórica, inferência causal, Streamlit, testes, CI, documentação, relatório final, empacotamento).
- 98 testes passando (18 originais + 80 novos), 0 falhas.
- Regras de transparência epistêmica aplicadas consistentemente.
- Limitações documentadas; nenhuma simulação apresentada como evidência empírica.
- Trabalho realizado exclusivamente local; nenhum commit/push/branch/PR no GitHub.

O artefato final `observatorio_5x2_final.zip` está pronto para entrega.