"""Carga da base Statlog (German Credit Data) com nomes e categorias em português."""
from pathlib import Path
import urllib.request
import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = RAIZ / "data" / "raw" / "german.data"
SEED = 42

COLUNAS = [
    "saldo_conta", "duracao_meses", "historico_credito", "finalidade", "valor_credito",
    "poupanca", "tempo_emprego", "taxa_prestacao", "estado_civil_sexo", "outros_devedores",
    "tempo_residencia", "propriedade", "idade", "outros_planos", "moradia",
    "creditos_existentes", "ocupacao", "dependentes", "telefone", "trabalhador_estrangeiro",
]
NUMERICAS = ["duracao_meses", "valor_credito", "taxa_prestacao", "tempo_residencia",
             "idade", "creditos_existentes", "dependentes"]
CATEGORICAS = [c for c in COLUNAS if c not in NUMERICAS]
ALVO = "mau_credito"

# Tradução dos códigos Axx da documentação da UCI (german.doc).
ROTULOS = {
    "A11": "< 0 DM", "A12": "0 a 200 DM", "A13": ">= 200 DM", "A14": "sem conta corrente",
    "A30": "sem créditos / todos pagos", "A31": "todos pagos neste banco", "A32": "créditos em dia",
    "A33": "atrasos no passado", "A34": "conta crítica / créditos em outros bancos",
    "A40": "carro novo", "A41": "carro usado", "A42": "móveis", "A43": "rádio/TV",
    "A44": "eletrodomésticos", "A45": "reformas", "A46": "educação", "A47": "férias",
    "A48": "requalificação", "A49": "negócios", "A410": "outros",
    "A61": "< 100 DM", "A62": "100 a 500 DM", "A63": "500 a 1000 DM", "A64": ">= 1000 DM",
    "A65": "desconhecida / sem poupança",
    "A71": "desempregado", "A72": "< 1 ano", "A73": "1 a 4 anos", "A74": "4 a 7 anos", "A75": ">= 7 anos",
    "A91": "homem divorciado/separado", "A92": "mulher div./sep./casada", "A93": "homem solteiro",
    "A94": "homem casado/viúvo", "A95": "mulher solteira",
    "A101": "nenhum", "A102": "co-solicitante", "A103": "fiador",
    "A121": "imóvel", "A122": "poupança/seguro de vida", "A123": "carro ou outro", "A124": "desconhecida / nenhuma",
    "A141": "banco", "A142": "lojas", "A143": "nenhum",
    "A151": "aluguel", "A152": "própria", "A153": "gratuita",
    "A171": "desempregado/não qualificado (não residente)", "A172": "não qualificado (residente)",
    "A173": "qualificado / servidor", "A174": "gestão / autônomo / altamente qualificado",
    "A191": "não", "A192": "sim",
    "A201": "sim", "A202": "não",
}


def baixar():
    if not ARQUIVO.exists():
        ARQUIVO.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ARQUIVO)
    return ARQUIVO


def _bruto() -> pd.DataFrame:
    return pd.read_csv(baixar(), sep=" ", header=None, names=COLUNAS + ["classe"])


def categorias_ordenadas() -> list[list[str]]:
    """Rótulos de cada coluna categórica na ordem dos códigos originais (A11, A12, ...).
    Mantém a mesma ordem de colunas one-hot dos experimentos feitos com os códigos."""
    bruto = _bruto()
    return [[ROTULOS[c] for c in sorted(bruto[col].unique())] for col in CATEGORICAS]


def carregar() -> pd.DataFrame:
    df = _bruto()
    for c in CATEGORICAS:
        df[c] = df[c].map(ROTULOS)
    df[ALVO] = (df.pop("classe") == 2).astype(int)  # 1 = bom, 2 = mau na base original
    assert df[CATEGORICAS].notna().all().all(), "código categórico sem tradução"
    return df
