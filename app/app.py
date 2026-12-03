"""Dashboard de risco de crédito. Uso (na raiz do repositório): streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.data import ALVO, CATEGORICAS, COLUNAS, NUMERICAS, carregar, categorias_ordenadas  # noqa: E402
from src.preprocess import nome_original  # noqa: E402
from src.train import dividir  # noqa: E402

NOMES = {
    "saldo_conta": "Saldo em conta corrente", "duracao_meses": "Prazo (meses)",
    "historico_credito": "Histórico de crédito", "finalidade": "Finalidade",
    "valor_credito": "Valor do crédito (DM)", "poupanca": "Poupança", "tempo_emprego": "Tempo no emprego",
    "taxa_prestacao": "Prestação (% da renda, faixa 1–4)", "estado_civil_sexo": "Estado civil / sexo",
    "outros_devedores": "Outros devedores / fiador", "tempo_residencia": "Tempo na residência (faixa 1–4)",
    "propriedade": "Propriedade", "idade": "Idade", "outros_planos": "Outros parcelamentos",
    "moradia": "Moradia", "creditos_existentes": "Créditos já existentes neste banco",
    "ocupacao": "Ocupação", "dependentes": "Dependentes", "telefone": "Telefone registrado",
    "trabalhador_estrangeiro": "Trabalhador estrangeiro",
}

st.set_page_config(page_title="Risco de crédito", page_icon="💳", layout="wide")


@st.cache_resource
def recursos():
    modelo = joblib.load(RAIZ / "models" / "modelo.joblib")
    metricas = json.loads((RAIZ / "reports" / "metricas.json").read_text(encoding="utf-8"))
    df = carregar()
    X_tr, X_te, y_tr, y_te = dividir(df)
    explicador = shap.TreeExplainer(modelo["modelo"])
    return modelo, metricas, df, X_te, y_te, explicador


def shap_por_variavel(modelo, explicador, X):
    """SHAP da classe 'mau crédito', somando as colunas one-hot de cada variável original."""
    Xt = modelo["prep"].transform(X)
    vals = np.asarray(explicador.shap_values(Xt))
    vals = vals[..., 1] if vals.ndim == 3 else vals
    feats = modelo["prep"].get_feature_names_out()
    df = pd.DataFrame(vals, columns=feats).T.groupby(nome_original).sum().T
    base = np.ravel(explicador.expected_value)[-1]
    return df[COLUNAS], base


modelo, metricas, df, X_te, y_te, explicador = recursos()

st.title("💳 Risco de crédito: quem tem mais chance de não pagar?")
st.caption("Projeto Integrado em Ciência de Dados, PPGMCS/UNIMONTES · Rael Oliveira Flores · "
           "Dados: UCI Statlog (German Credit Data)")
st.warning(
    "**Limitações, leia antes de usar.** Ferramenta de apoio, **não de decisão automática**. "
    f"No limiar de 50%, o modelo encontra só **{metricas['recall_mau']:.0%} dos maus pagadores** do teste. "
    "A base é alemã (anos 1990), com 1.000 casos, e não representa clientes brasileiros atuais. "
    "Usa atributos pessoais (idade, estado civil/sexo, estrangeiro) sem auditoria de equidade. "
    "Probabilidades não calibradas e holdout de apenas 200 casos."
)

aba1, aba2, aba3 = st.tabs(["📊 Panorama geral", "🧍 Predição individual + SHAP", "🌐 Interpretabilidade global"])

# ---------------------------------------------------------------- 1. Panorama
with aba1:
    st.subheader("A história em 4 atos")
    a, b, c, d = st.columns(4)
    a.markdown("**1 · Problema**\n\nUm banco precisa decidir a quem conceder crédito. Aprovar um mau pagador "
               "custa cerca de **5×** mais do que recusar um bom.")
    b.markdown(f"**2 · Dados**\n\n{len(df)} solicitações, 20 atributos. **{df[ALVO].mean():.0%}** foram "
               "maus créditos. Prever sempre \"bom\" já acerta 70%, então acurácia não basta.")
    c.markdown(f"**3 · Modelo**\n\n{metricas['modelo']} escolhido pela maior ROC-AUC na validação cruzada. "
               f"No teste: ROC-AUC **{metricas['roc_auc']:.2f}**.")
    d.markdown("**4 · Limitações**\n\nO recall de mau crédito é baixo no limiar padrão, a base é pequena e antiga, "
               "e há atributos sensíveis. Use para priorizar a análise humana.")

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC (teste)", f"{metricas['roc_auc']:.3f}")
    m2.metric("Acurácia (teste)", f"{metricas['acuracia']:.1%}", help="Prever sempre 'bom' daria 70%.")
    m3.metric("Maus pagadores encontrados", f"{metricas['vp']} de {metricas['vp'] + metricas['fn']}")
    m4.metric("Custo 5·FN + FP", metricas["custo_5fn_fp"], f"{metricas['custo_5fn_fp'] - metricas['custo_tudo_bom']} vs aprovar todos",
              delta_color="inverse")

    proba = modelo.predict_proba(X_te)[:, 1]
    limiar = st.slider("Limiar de corte para classificar como **mau crédito**", 0.05, 0.95, 0.50, 0.05,
                       help="Baixar o limiar encontra mais maus pagadores, mas recusa mais bons clientes.")
    pred = (proba >= limiar).astype(int)
    vp = int(((pred == 1) & (y_te == 1)).sum()); fn = int(((pred == 0) & (y_te == 1)).sum())
    fp = int(((pred == 1) & (y_te == 0)).sum()); vn = int(((pred == 0) & (y_te == 0)).sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Recall de mau crédito", f"{vp / (vp + fn):.0%}")
    k2.metric("Bons clientes recusados", f"{fp} de {fp + vn}")
    k3.metric("Custo 5·FN + FP", 5 * fn + fp)
    st.caption("⚠️ Este controle é exploratório e usa o conjunto de teste. Um limiar para uso real deveria ser "
               "escolhido na validação, não no teste.")

    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.hist(proba[y_te.values == 0], bins=20, range=(0, 1), alpha=.65, label="Bom crédito (real)")
        ax.hist(proba[y_te.values == 1], bins=20, range=(0, 1), alpha=.65, label="Mau crédito (real)")
        ax.axvline(limiar, color="k", ls="--", lw=1)
        ax.set_xlabel("Probabilidade prevista de mau crédito"); ax.set_ylabel("Casos"); ax.legend()
        ax.set_title("Distribuição do risco no teste"); st.pyplot(fig, clear_figure=True)
    with g2:
        var = st.selectbox("Taxa de mau crédito por:", CATEGORICAS, index=0, format_func=NOMES.get)
        taxa = df.groupby(var)[ALVO].agg(["mean", "size"]).sort_values("mean")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(taxa.index, taxa["mean"] * 100, color="#c0504d")
        for i, (m, n) in enumerate(zip(taxa["mean"], taxa["size"])):
            ax.text(m * 100 + .5, i, f"{m:.0%} (n={n})", va="center", fontsize=8)
        ax.set_xlabel("% de mau crédito"); ax.set_title(NOMES[var]); ax.set_xlim(0, max(taxa["mean"]) * 130)
        st.pyplot(fig, clear_figure=True)
        st.caption("Associação descritiva na base completa, não causalidade.")

# ---------------------------------------------------------------- 2. Predição individual
with aba2:
    st.subheader("Simule uma solicitação")
    origem = st.radio("Origem do caso", ["Escolher um caso do teste", "Preencher manualmente", "Enviar CSV com novos casos"],
                      horizontal=True)
    casos = None
    if origem == "Escolher um caso do teste":
        i = st.number_input("Nº do caso no conjunto de teste (0–199)", 0, len(X_te) - 1, 0)
        casos = X_te.iloc[[i]]
        st.caption(f"Resultado real deste caso: **{'mau' if y_te.iloc[i] else 'bom'} crédito**")
    elif origem == "Preencher manualmente":
        cats = dict(zip(CATEGORICAS, categorias_ordenadas()))
        with st.form("form"):
            cols = st.columns(4)
            linha = {}
            for j, col in enumerate(COLUNAS):
                alvo = cols[j % 4]
                if col in NUMERICAS:
                    s = df[col]
                    linha[col] = alvo.number_input(NOMES[col], int(s.min()), int(s.max()), int(s.median()))
                else:
                    moda = df[col].mode()[0]
                    linha[col] = alvo.selectbox(NOMES[col], cats[col], index=cats[col].index(moda))
            if st.form_submit_button("Calcular risco"):
                casos = pd.DataFrame([linha])
    else:
        st.caption("O CSV deve ter as 20 colunas com os mesmos nomes e rótulos da base, por exemplo "
                   "`reports/exemplo_novos_casos.csv`.")
        arq = st.file_uploader("CSV de novos casos", type="csv")
        if arq is not None:
            novo = pd.read_csv(arq)
            faltam = [c for c in COLUNAS if c not in novo.columns]
            if faltam:
                st.error(f"Colunas ausentes: {faltam}")
            elif novo[COLUNAS].isna().any().any():
                st.error("Há valores ausentes. O protótipo exige casos completos.")
            else:
                novo = novo[COLUNAS]
                novo["prob_mau_credito"] = modelo.predict_proba(novo)[:, 1].round(3)
                st.dataframe(novo, use_container_width=True)
                i = st.number_input("Explicar o caso nº", 0, len(novo) - 1, 0)
                casos = novo[COLUNAS].iloc[[i]]

    if casos is not None:
        p = float(modelo.predict_proba(casos)[0, 1])
        r1, r2 = st.columns([1, 2])
        r1.metric("Probabilidade de mau crédito", f"{p:.0%}")
        (r1.error if p >= .5 else r1.success)("Risco ALTO: encaminhar para análise" if p >= .5
                                              else "Risco abaixo do limiar de 50%")
        sv, base = shap_por_variavel(modelo, explicador, casos)
        exp = shap.Explanation(values=sv.values[0], base_values=base,
                               data=np.array([str(v) for v in casos.iloc[0].values], dtype=object),
                               feature_names=[NOMES[c] for c in COLUNAS])
        with r2:
            st.markdown("**Por que o modelo deu essa probabilidade? (SHAP)**")
            plt.figure()
            shap.plots.waterfall(exp, max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            st.caption("Barras vermelhas **aumentam** o risco de mau crédito e azuis **diminuem**, a partir da média "
                       f"do modelo ({base:.0%}). Mostra associação aprendida, não causa.")

# ---------------------------------------------------------------- 3. Global
with aba3:
    st.subheader("O que mais pesa nas decisões do modelo")
    sv_te, base = shap_por_variavel(modelo, explicador, X_te)
    imp = sv_te.abs().mean().sort_values()
    top = st.slider("Quantas variáveis mostrar", 5, 20, 10)
    fig, ax = plt.subplots(figsize=(7, .38 * top + 1))
    ax.barh([NOMES[c] for c in imp.index[-top:]], imp.values[-top:], color="#1f77b4")
    ax.set_xlabel("Média de |SHAP| (impacto médio na probabilidade de mau crédito)")
    ax.set_title("Importância global (200 casos do teste)")
    st.pyplot(fig, clear_figure=True)

    st.subheader("Como cada variável empurra o risco")
    var = st.selectbox("Variável", list(imp.index[::-1]), format_func=NOMES.get)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if var in NUMERICAS:
        ax.scatter(X_te[var], sv_te[var], s=14, alpha=.7)
        ax.set_xlabel(NOMES[var])
    else:
        dados = pd.DataFrame({"cat": X_te[var].values, "shap": sv_te[var].values})
        ordem = dados.groupby("cat")["shap"].mean().sort_values().index
        ax.boxplot([dados.loc[dados.cat == c, "shap"] for c in ordem], vert=False, tick_labels=list(ordem))
    ax.axhline(0, color="k", lw=.6) if var in NUMERICAS else ax.axvline(0, color="k", lw=.6)
    ax.set_ylabel("SHAP (→ mais risco)") if var in NUMERICAS else ax.set_xlabel("SHAP (→ mais risco)")
    ax.set_title(NOMES[var]); st.pyplot(fig, clear_figure=True)
    st.info("Leitura: prazos mais longos e conta corrente com saldo negativo ou baixo aumentam o risco previsto. "
            "Não ter conta corrente aparece associado a menor risco nesta base, um padrão histórico que deve ser "
            "checado antes de qualquer uso real.")
