# Risco de crédito: quem tem mais chance de não pagar?

Projeto Integrado em Ciência de Dados, PPGMCS/UNIMONTES · **Rael Oliveira Flores**

Classificador que estima a probabilidade de um pedido de crédito virar **mau crédito**, com um dashboard
Streamlit que explica cada decisão com SHAP. É uma **ferramenta de apoio** à análise humana, não de decisão automática.

## Problema
- **Quem é afetado:** analistas de crédito e solicitantes de empréstimo.
- **Problema:** identificar, no momento do pedido, os solicitantes com maior risco de inadimplência.
- **Impacto:** aprovar um mau pagador custa cerca de 5× mais do que recusar um bom (matriz de custo da documentação da base).
- **Hipótese:** atributos do pedido e do histórico (saldo em conta, prazo, histórico de crédito, poupança) permitem ordenar o risco melhor que o acaso (ROC-AUC > 0,75).
- **Métricas:** ROC-AUC (ordenação do risco), F1 e recall da classe "mau crédito" e o custo 5·FN + FP.

## Dados
[UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), baixado em 31/10/2026.
São 1.000 pedidos, 20 atributos e 30% de maus créditos. É uma base **pública e anonimizada**, por isso o repositório é público.
O arquivo `data/raw/german.data` é pequeno (80 KB) e está versionado. Se for apagado, `src/data.py` baixa de novo da UCI.

## Resultados (teste, 200 casos, limiar 0,5)

| Modelo | ROC-AUC CV | F1 mau CV | ROC-AUC teste | F1 mau teste | Recall mau teste |
|---|---|---|---|---|---|
| Baseline (classe majoritária) | 0,500 | 0,000 | – | – | – |
| Regressão logística | 0,771 | 0,494 | – | – | – |
| **Random Forest (escolhido)** | **0,788** | 0,230 | **0,797** | 0,316 | 0,20 |
| Gradient Boosting | 0,776 | 0,432 | – | – | – |

Seleção pela maior ROC-AUC média na validação cruzada (critério definido antes). O teste só foi usado depois.
Detalhes e hiperparâmetros: [`experiments_log.md`](experiments_log.md).

## Como executar

Requer Python 3.11 ou mais recente.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train          # treina, gera models/, reports/ e experiments_log.md (seed 42)
streamlit run app/app.py     # abre o dashboard em http://localhost:8501
```

O modelo treinado já está em `models/modelo.joblib`, então dá para rodar só o `streamlit run`.

## Dashboard (3 visões)
1. **Panorama geral:** a narrativa em 4 atos (problema → dados → modelo → limitações), as métricas, um limiar interativo com o custo e a taxa de mau crédito por variável.
2. **Predição individual + SHAP:** um caso do teste, o preenchimento manual ou o envio de um CSV de novos casos (`reports/exemplo_novos_casos.csv`). Mostra a probabilidade e o waterfall SHAP.
3. **Interpretabilidade global:** a importância SHAP média e o efeito de cada variável no risco.

As limitações aparecem no topo de todas as telas (`st.warning`).

## Estrutura
```
data/raw/german.data        base original (UCI)
src/data.py                 carga e tradução dos códigos para rótulos legíveis
src/preprocess.py           pipeline (imputação, padronização, one-hot), o mesmo no treino e no app
src/train.py                validação cruzada, seleção, teste, log de experimentos
models/modelo.joblib        pipeline final (pré-processamento + Random Forest)
reports/                    métricas, análise de erros e CSV de exemplo
notebooks/                  01_eda, 02_modelagem, 03_interpretabilidade
app/app.py                  dashboard Streamlit
experiments_log.md          registro dos experimentos
```

## Limitações
- O recall de mau crédito é de apenas 20% no limiar 0,5: o modelo ordena bem o risco, mas o corte padrão deixa passar muitos maus pagadores. O limiar deve ser escolhido por custo **na validação**.
- A base é alemã, dos anos 1990, com 1.000 casos. Não representa clientes brasileiros atuais e não tem datas, o que impede validação temporal.
- O modelo usa atributos pessoais e possíveis proxies (idade, estado civil/sexo, estrangeiro) sem auditoria completa de equidade. Os erros são maiores em menores de 30 anos (36,7% contra 19,0%).
- As probabilidades não são calibradas, e o holdout de 200 casos gera incerteza.
- SHAP explica associações aprendidas pelo modelo, não causas.
