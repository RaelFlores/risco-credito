"""Treino e avaliação. Uso: python -m src.train

Reproduz o protocolo do relatório de modelagem: holdout estratificado 800/200,
CV estratificada de 5 folds no treino, seleção pela maior ROC-AUC média na CV.
O teste só é usado depois da escolha.
"""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.data import ALVO, RAIZ, SEED, carregar
from src.preprocess import preprocessador

MODELOS = {
    "Baseline": (DummyClassifier(strategy="most_frequent"),
                 "DummyClassifier(strategy=most_frequent): piso sem informação dos atributos."),
    "Regressão logística": (LogisticRegression(C=1, max_iter=2000, random_state=SEED),
                            "C=1, max_iter=2000. Fronteira aditiva de menor variância."),
    "Random Forest": (RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4,
                                             max_features="sqrt", random_state=SEED, n_jobs=-1),
                      "200 árvores, max_depth=6, min_samples_leaf=4, max_features=sqrt."),
    "Gradient Boosting": (GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2,
                                                     subsample=0.8, random_state=SEED),
                          "100 estágios, learning_rate=0.05, max_depth=2, subsample=0.8."),
}


def dividir(df):
    X, y = df.drop(columns=ALVO), df[ALVO]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def main():
    df = carregar()
    X_tr, X_te, y_tr, y_te = dividir(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    linhas, resultados = [], {}
    for nome, (est, desc) in MODELOS.items():
        pipe = Pipeline([("prep", preprocessador()), ("modelo", est)])
        r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1", "accuracy"])
        res = {k: (float(np.mean(r[f"test_{k}"])), float(np.std(r[f"test_{k}"], ddof=1)))
               for k in ["roc_auc", "f1", "accuracy"]}
        resultados[nome] = res
        linhas.append(f"| {nome} | {res['roc_auc'][0]:.4f} ± {res['roc_auc'][1]:.4f} | "
                      f"{res['f1'][0]:.4f} ± {res['f1'][1]:.4f} | {res['accuracy'][0]:.4f} | {desc} |")
        print(nome, {k: round(v[0], 4) for k, v in res.items()})

    escolhido = max(resultados, key=lambda n: resultados[n]["roc_auc"][0])
    final = Pipeline([("prep", preprocessador()), ("modelo", MODELOS[escolhido][0])]).fit(X_tr, y_tr)
    proba = final.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    teste = {"modelo": escolhido, "roc_auc": roc_auc_score(y_te, proba), "acuracia": accuracy_score(y_te, pred),
             "f1_mau": f1_score(y_te, pred), "recall_mau": tp / (tp + fn), "precisao_mau": tp / (tp + fp) if tp + fp else 0.0,
             "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn),
             "custo_5fn_fp": int(5 * fn + fp), "custo_tudo_bom": int(5 * (tp + fn)),
             "n_treino": len(X_tr), "n_teste": len(X_te), "cv": resultados}
    print(f"\nEscolhido: {escolhido}\n", classification_report(y_te, pred, target_names=["Bom", "Mau"], digits=4))

    (RAIZ / "models").mkdir(exist_ok=True)
    (RAIZ / "reports").mkdir(exist_ok=True)
    joblib.dump(final, RAIZ / "models" / "modelo.joblib")
    (RAIZ / "reports" / "metricas.json").write_text(json.dumps(teste, indent=2, ensure_ascii=False), encoding="utf-8")
    erros = X_te.assign(real=y_te.values, prob_mau=proba.round(4), previsto=pred)
    erros[erros.real != erros.previsto].to_csv(RAIZ / "reports" / "analise_erros.csv", index=False)

    log = f"""# experiments_log.md

Projeto: risco de crédito, German Credit (UCI). Execução: {date.today():%d/%m/%Y}. Seed fixa: {SEED}.
Protocolo: holdout estratificado {len(X_tr)}/{len(X_te)}; CV estratificada de 5 folds no treino, com pré-processamento
refeito em cada fold. Critério de seleção definido antes: **maior ROC-AUC média na CV**. O teste só é consultado depois.
Classe positiva = mau crédito (30%).

## Runs na validação cruzada (média ± desvio padrão entre folds)

| Run | ROC-AUC CV | F1 mau crédito CV | Acurácia CV | Hiperparâmetros |
|---|---|---|---|---|
{chr(10).join(linhas)}

## Decisão
Selecionado: **{escolhido}** (maior ROC-AUC média). Reajustado nos {len(X_tr)} exemplos de treino, sem nova seleção.

## Teste (holdout, limiar 0,5)
- ROC-AUC = {teste['roc_auc']:.4f} · Acurácia = {teste['acuracia']:.4f} · F1 mau = {teste['f1_mau']:.4f} · Recall mau = {teste['recall_mau']:.4f}
- Matriz: VP={tp}, FN={fn}, FP={fp}, VN={tn}
- Custo histórico 5·FN + FP = {teste['custo_5fn_fp']} (contra {teste['custo_tudo_bom']} aprovando todos)

## Observações
- Acurácia sozinha engana: prever sempre "bom" já dá 70%.
- O recall de mau crédito no limiar 0,5 é baixo. Uma melhoria seria escolher o limiar por custo **na validação**, nunca no teste.
- Sem calibração de probabilidades e sem auditoria completa de equidade.
"""
    (RAIZ / "experiments_log.md").write_text(log, encoding="utf-8")


if __name__ == "__main__":
    main()
