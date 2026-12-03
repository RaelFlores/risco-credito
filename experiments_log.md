# experiments_log.md

Projeto: risco de crédito, German Credit (UCI). Execução: 03/12/2026. Seed fixa: 42.
Protocolo: holdout estratificado 800/200; CV estratificada de 5 folds no treino, com pré-processamento
refeito em cada fold. Critério de seleção definido antes: **maior ROC-AUC média na CV**. O teste só é consultado depois.
Classe positiva = mau crédito (30%).

## Runs na validação cruzada (média ± desvio padrão entre folds)

| Run | ROC-AUC CV | F1 mau crédito CV | Acurácia CV | Hiperparâmetros |
|---|---|---|---|---|
| Baseline | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.7000 | DummyClassifier(strategy=most_frequent): piso sem informação dos atributos. |
| Regressão logística | 0.7706 ± 0.0598 | 0.4940 ± 0.1130 | 0.7375 | C=1, max_iter=2000. Fronteira aditiva de menor variância. |
| Random Forest | 0.7875 ± 0.0475 | 0.2302 ± 0.0790 | 0.7213 | 200 árvores, max_depth=6, min_samples_leaf=4, max_features=sqrt. |
| Gradient Boosting | 0.7756 ± 0.0428 | 0.4321 ± 0.0860 | 0.7375 | 100 estágios, learning_rate=0.05, max_depth=2, subsample=0.8. |

## Decisão
Selecionado: **Random Forest** (maior ROC-AUC média). Reajustado nos 800 exemplos de treino, sem nova seleção.

## Teste (holdout, limiar 0,5)
- ROC-AUC = 0.7973 · Acurácia = 0.7400 · F1 mau = 0.3158 · Recall mau = 0.2000
- Matriz: VP=12, FN=48, FP=4, VN=136
- Custo histórico 5·FN + FP = 244 (contra 300 aprovando todos)

## Observações
- Acurácia sozinha engana: prever sempre "bom" já dá 70%.
- O recall de mau crédito no limiar 0,5 é baixo. Uma melhoria seria escolher o limiar por custo **na validação**, nunca no teste.
- Sem calibração de probabilidades e sem auditoria completa de equidade.
