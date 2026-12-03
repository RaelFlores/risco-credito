"""Gera os 3 notebooks do projeto. Uso: python notebooks/_gerar_notebooks.py (depois execute-os)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = code("""import sys, pathlib
RAIZ = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()
sys.path.insert(0, str(RAIZ))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.data import carregar, ALVO, NUMERICAS, CATEGORICAS, SEED
plt.rcParams['figure.dpi'] = 100
df = carregar()""")

eda = [
    md("# 01 · Análise exploratória: German Credit\nBase UCI Statlog (German Credit Data), baixada em 31/10/2026. Alvo: `mau_credito` (1 = mau)."),
    SETUP,
    md("## Qualidade: ausentes e duplicatas"),
    code("print(df.shape)\nprint('Ausentes:', int(df.isna().sum().sum()), '| Duplicatas completas:', int(df.duplicated().sum()))\ndf.head()"),
    md("## Distribuição do alvo\nA classe majoritária tem 70%, então prever sempre \"bom\" já dá 70% de acurácia."),
    code("print(df[ALVO].value_counts().rename({0:'bom',1:'mau'}))\nprint('Razão: %.2f:1' % ((df[ALVO]==0).sum()/(df[ALVO]==1).sum()))"),
    md("## Distribuições numéricas"),
    code("df[NUMERICAS].hist(figsize=(12, 6), bins=25); plt.tight_layout(); plt.show()\ndf[NUMERICAS].describe().T.round(2)"),
    md("## Relações com o alvo\nPearson só entre atributos numéricos e o alvo. Categorias nominais **não** foram convertidas em números arbitrários."),
    code("corr = df[NUMERICAS + [ALVO]].corr()[ALVO].drop(ALVO)\ncorr.reindex(corr.abs().sort_values(ascending=False).index).round(4)"),
    code("""fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, (x, y) in zip(axs, [('duracao_meses', 'valor_credito'), ('idade', 'valor_credito')]):
    for k, cor in [(0, 'tab:blue'), (1, 'tab:red')]:
        s = df[df[ALVO] == k]; ax.scatter(s[x], s[y], s=8, alpha=.5, c=cor, label=['bom', 'mau'][k])
    ax.set_xlabel(x); ax.set_ylabel(y); ax.legend()
plt.tight_layout(); plt.show()"""),
    md("## Taxa de mau crédito por categoria"),
    code("for c in ['saldo_conta', 'historico_credito', 'poupanca']:\n    display(df.groupby(c)[ALVO].agg(taxa_mau='mean', n='size').sort_values('taxa_mau').round(3))"),
    md("## Conclusões\n- Não há ausentes nem duplicatas, e nenhuma linha foi removida.\n- A classe é desbalanceada (2,33:1). Métricas: ROC-AUC, F1 e recall de mau crédito, além do custo.\n- Prazo e valor têm associação positiva e fraca com o risco, e idade tem associação negativa. Nenhum corte único separa as classes.\n- O saldo em conta corrente é a variável categórica mais discriminante."),
]

modelagem = [
    md("# 02 · Modelagem e experimentos\nMesmo protocolo de `src/train.py`: holdout estratificado 800/200, CV de 5 folds, seed 42 e seleção pela ROC-AUC média na CV."),
    SETUP,
    code("from src import train\ntrain.main()"),
    md("## Log de experimentos"),
    code("from IPython.display import Markdown\nMarkdown((RAIZ / 'experiments_log.md').read_text(encoding='utf-8'))"),
    md("## Análise de erros por subgrupo (diagnóstico descritivo)"),
    code("""import joblib
from src.train import dividir
X_tr, X_te, y_tr, y_te = dividir(df)
m = joblib.load(RAIZ / 'models' / 'modelo.joblib')
p = m.predict(X_te); erro = (p != y_te.values)
grupos = {'Idade < 30': X_te.idade < 30, 'Idade >= 30': X_te.idade >= 30,
          'Prazo <= 24 meses': X_te.duracao_meses <= 24, 'Prazo > 24 meses': X_te.duracao_meses > 24}
pd.DataFrame({g: {'N': int(f.sum()), 'Erros': int(erro[f.values].sum()), 'Taxa de erro': f'{erro[f.values].mean():.1%}'}
              for g, f in grupos.items()}).T"""),
    code("""from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_estimator(m, X_te, y_te, display_labels=['bom', 'mau'], ax=axs[0])
RocCurveDisplay.from_estimator(m, X_te, y_te, ax=axs[1]); axs[1].plot([0, 1], [0, 1], 'k--', lw=.7)
plt.tight_layout(); plt.show()"""),
]

interp = [
    md("# 03 · Interpretabilidade com SHAP\nTreeExplainer no Random Forest final. Os valores das colunas one-hot são **somados** por variável original, para leitura em linguagem do usuário."),
    SETUP,
    code("""import joblib, shap
from src.train import dividir
from src.preprocess import nome_original
X_tr, X_te, y_tr, y_te = dividir(df)
m = joblib.load(RAIZ / 'models' / 'modelo.joblib')
exp = shap.TreeExplainer(m['modelo'])
Xt = m['prep'].transform(X_te)
v = np.asarray(exp.shap_values(Xt)); v = v[..., 1] if v.ndim == 3 else v
sv = pd.DataFrame(v, columns=m['prep'].get_feature_names_out()).T.groupby(nome_original).sum().T
base = np.ravel(exp.expected_value)[-1]
print('Valor base (média prevista de mau crédito): %.3f' % base)"""),
    md("## Global: importância média |SHAP|"),
    code("imp = sv.abs().mean().sort_values()\nimp.plot.barh(figsize=(7, 6)); plt.xlabel('média |SHAP|'); plt.title('Importância global (teste)'); plt.show()"),
    md("## Global: beeswarm nas colunas transformadas"),
    code("shap.summary_plot(v, Xt, feature_names=m['prep'].get_feature_names_out(), max_display=15, show=False); plt.tight_layout(); plt.show()"),
    md("## Local: waterfall de uma predição (caso de maior risco no teste)"),
    code("""i = int(np.argmax(m.predict_proba(X_te)[:, 1]))
e = shap.Explanation(values=sv.iloc[i].values, base_values=base,
                     data=np.array([str(x) for x in X_te.iloc[i][sv.columns].values], dtype=object),
                     feature_names=list(sv.columns))
print('Probabilidade prevista: %.3f | real: %s' % (m.predict_proba(X_te.iloc[[i]])[0, 1], 'mau' if y_te.iloc[i] else 'bom'))
shap.plots.waterfall(e, max_display=10)"""),
    md("## Leitura\n- **Saldo em conta corrente** domina. Saldo negativo aumenta o risco, e *sem conta corrente* reduz (padrão histórico da base, a checar antes de qualquer uso real).\n- **Prazo**, **poupança**, **histórico de crédito** e **valor** completam o grupo principal. Prazos longos aumentam o risco.\n- SHAP descreve o que o modelo aprendeu, não relações causais."),
]

pasta = Path(__file__).parent
for nome, cells in [("01_eda", eda), ("02_modelagem", modelagem), ("03_interpretabilidade", interp)]:
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbf.write(nb, pasta / f"{nome}.ipynb")
