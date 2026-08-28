"""
AgroSearch - Motor de Busca Inteligente
Laboratorio Pratico 04 - Desafio Integrador
Disciplina: Topicos Avancados - Recuperacao de Informacao / PLN

Implementacao 100% "from scratch": tokenizacao, normalizacao, stopwords,
stemming, indice invertido, TF-IDF e similaridade de cosseno sao
implementados sem bibliotecas de alto nivel (sem scikit-learn / NLTK).
"""

import math
import re
import unicodedata
from pathlib import Path

import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# 0. CARGA DO CORPUS
# ----------------------------------------------------------------------------

DOCS_DIR = Path(__file__).parent / "docs"

DOC_LABELS = {
    "doc1_irrigacao_soja.txt": "Doc 1 - Irrigacao da soja na floracao",
    "doc2_controle_biologico_lagartas.txt": "Doc 2 - Controle biologico de lagartas (Trichogramma)",
    "doc3_adubacao_verde_milho.txt": "Doc 3 - Adubacao verde com leguminosas para o milho",
    "doc4_lagartas_desfolhadoras.txt": "Doc 4 - Lagartas desfolhadoras em soja e algodao",
    "doc5_irrigacao_gotejamento.txt": "Doc 5 - Irrigacao por gotejamento e cultivo organico",
}


@st.cache_data
def load_corpus() -> dict:
    """Carrega os documentos .txt da pasta docs/ em um dicionario id -> texto."""
    corpus = {}
    for filename in sorted(DOC_LABELS.keys()):
        path = DOCS_DIR / filename
        corpus[filename] = path.read_text(encoding="utf-8")
    return corpus


# ----------------------------------------------------------------------------
# 1. PIPELINE DE PRE-PROCESSAMENTO (implementado do zero)
# ----------------------------------------------------------------------------

# Lista de stopwords em portugues (baseada nos exemplos da Aula 2 + extensoes
# comuns). Mantida como constante Python simples, sem depender de NLTK.
STOPWORDS_PT = {
    "a", "o", "as", "os", "de", "da", "do", "das", "dos", "e", "em", "para",
    "com", "um", "uma", "uns", "umas", "que", "se", "é", "ao", "aos", "à",
    "às", "no", "na", "nos", "nas", "por", "pela", "pelo", "pelas", "pelos",
    "como", "mais", "mas", "ou", "quando", "muito", "ja", "eu", "tambem",
    "so", "pelo", "pela", "ate", "isso", "ela", "entre", "depois", "sem",
    "mesmo", "aos", "seus", "quem", "nas", "me", "esse", "eles", "voce",
    "essa", "num", "nem", "suas", "meu", "as", "minha", "numa", "pelos",
    "elas", "qual", "sera", "nos", "ha", "seja", "qual", "sera", "estao",
    "sua", "seu", "ser", "ter", "foi", "foram", "sao", "esta", "estao",
    "era", "eram", "isso", "aquele", "aquela", "aqueles", "aquelas",
}

# Sufixos removidos pelo stemmer (do mais especifico/longo para o mais
# generico/curto), inspirado em regras de stemmers para lingua portuguesa
# (estilo RSLP), porem reimplementado de forma simplificada e sem
# dependencias externas.
_STEM_SUFFIX_RULES = [
    # sufixos derivacionais mais longos primeiro
    "mente",
    "amente",
    "acao", "acoes",
    "izacao", "izacoes",
    "idade", "idades",
    "issimo", "issima", "issimos", "issimas",
    # gerundio / particip / infinitivo
    "ando", "endo", "indo",
    "ado", "ada", "ados", "adas",
    "ido", "ida", "idos", "idas",
    "ar", "er", "ir",
    # plural / feminino simples (aplicados por ultimo)
    "oes", "aes", "ais",
    "es",
    "s",
]


def strip_accents(text: str) -> str:
    """Remove acentuacao mantendo os caracteres base (NFKD)."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize(text: str) -> list:
    """Passo 1: Tokenizacao - separa o texto em tokens por padrao alfanumerico."""
    # mantem apenas sequencias de letras/numeros (unicode-aware) como tokens
    return re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)


def normalize(tokens: list) -> list:
    """Passo 2: Normalizacao - lowercase + remocao de acentos/pontuacao residual."""
    normalized = []
    for tok in tokens:
        t = tok.lower()
        t = strip_accents(t)
        t = re.sub(r"[^a-z]", "", t)  # remove qualquer simbolo remanescente
        if t:
            normalized.append(t)
    return normalized


def remove_stopwords(tokens: list) -> list:
    """Passo 3: Remocao de stopwords (lista em portugues definida acima)."""
    stop_norm = {strip_accents(w) for w in STOPWORDS_PT}
    return [t for t in tokens if t not in stop_norm]


def stem(token: str) -> str:
    """Stemmer simplificado por sufixos, implementado do zero (sem NLTK)."""
    if len(token) <= 3:
        return token
    for suf in _STEM_SUFFIX_RULES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)]
    return token


def apply_stemming(tokens: list) -> list:
    """Passo 4: Stemming - reducao de cada token a seu radical aproximado."""
    return [stem(t) for t in tokens]


def preprocess(text: str, use_stopwords: bool, use_stemming: bool) -> list:
    """Executa o pipeline completo, respeitando os toggles da UI."""
    tokens = tokenize(text)
    tokens = normalize(tokens)
    if use_stopwords:
        tokens = remove_stopwords(tokens)
    if use_stemming:
        tokens = apply_stemming(tokens)
    return tokens


# ----------------------------------------------------------------------------
# 2. INDICE INVERTIDO (implementado do zero)
# ----------------------------------------------------------------------------

def build_inverted_index(processed_docs: dict) -> dict:
    """
    Constroi o indice invertido: termo -> lista ordenada de doc_ids que
    contem o termo. processed_docs: {doc_id: [tokens...]}
    """
    index = {}
    for doc_id, tokens in processed_docs.items():
        for term in set(tokens):
            index.setdefault(term, [])
            if doc_id not in index[term]:
                index[term].append(doc_id)
    # ordena as postings lists e o proprio indice por termo
    for term in index:
        index[term] = sorted(index[term])
    return dict(sorted(index.items()))


# ----------------------------------------------------------------------------
# 3. TF-IDF E RANQUEAMENTO (implementado do zero)
# ----------------------------------------------------------------------------

def compute_tf(tokens: list) -> dict:
    """TF(t, d) = ocorrencias de t em d / total de termos em d."""
    total = len(tokens)
    if total == 0:
        return {}
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return {t: c / total for t, c in counts.items()}


def compute_idf(processed_docs: dict) -> dict:
    """IDF(t) = log(N / df(t)), N = numero de documentos na colecao."""
    n_docs = len(processed_docs)
    df = {}
    for tokens in processed_docs.values():
        for t in set(tokens):
            df[t] = df.get(t, 0) + 1
    return {t: math.log(n_docs / df_t) if df_t > 0 else 0.0 for t, df_t in df.items()}


def compute_tfidf_matrix(processed_docs: dict) -> tuple:
    """
    Retorna (tfidf_por_doc, idf) onde tfidf_por_doc = {doc_id: {termo: peso}}
    """
    idf = compute_idf(processed_docs)
    tfidf_por_doc = {}
    for doc_id, tokens in processed_docs.items():
        tf = compute_tf(tokens)
        tfidf_por_doc[doc_id] = {t: tf_val * idf.get(t, 0.0) for t, tf_val in tf.items()}
    return tfidf_por_doc, idf


def search_tfidf(query_tokens: list, processed_docs: dict) -> pd.DataFrame:
    """
    Score acumulado por documento = soma do TF-IDF de cada termo da query
    que aparece no documento (modelo classico de RI baseado em TF-IDF).
    """
    tfidf_por_doc, idf = compute_tfidf_matrix(processed_docs)
    rows = []
    for doc_id in processed_docs:
        tf_doc = compute_tf(processed_docs[doc_id])
        detalhe = {}
        score = 0.0
        for term in query_tokens:
            tf_val = tf_doc.get(term, 0.0)
            idf_val = idf.get(term, 0.0)
            peso = tf_val * idf_val
            detalhe[term] = {"tf": tf_val, "idf": idf_val, "tfidf": peso}
            score += peso
        rows.append({
            "doc_id": doc_id,
            "documento": DOC_LABELS.get(doc_id, doc_id),
            "score_tfidf_acumulado": score,
            "_detalhe": detalhe,
        })
    df = pd.DataFrame(rows).sort_values("score_tfidf_acumulado", ascending=False).reset_index(drop=True)
    return df, tfidf_por_doc, idf


# ----------------------------------------------------------------------------
# 4. BONUS: SIMILARIDADE DE COSSENO (implementado do zero)
# ----------------------------------------------------------------------------

def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Similaridade de cosseno entre dois vetores esparsos representados como dict."""
    common_terms = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in common_terms)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search_cosine(query_tokens: list, processed_docs: dict) -> pd.DataFrame:
    """Ranqueia documentos pela similaridade de cosseno entre o vetor TF-IDF
    da query e o vetor TF-IDF de cada documento (sobre o vocabulario global)."""
    tfidf_por_doc, idf = compute_tfidf_matrix(processed_docs)

    # vetor TF-IDF da query, usando o IDF ja calculado sobre a colecao
    tf_query = compute_tf(query_tokens)
    query_vec = {t: tf_val * idf.get(t, 0.0) for t, tf_val in tf_query.items()}

    rows = []
    for doc_id, doc_vec in tfidf_por_doc.items():
        sim = cosine_similarity(query_vec, doc_vec)
        rows.append({
            "doc_id": doc_id,
            "documento": DOC_LABELS.get(doc_id, doc_id),
            "similaridade_cosseno": sim,
        })
    df = pd.DataFrame(rows).sort_values("similaridade_cosseno", ascending=False).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 5. INTERFACE STREAMLIT
# ----------------------------------------------------------------------------

st.set_page_config(page_title="AgroSearch", page_icon="🌱", layout="wide")

st.title("🌱 AgroSearch - Motor de Busca Inteligente")
st.caption(
    "Prototipo de motor de busca textual para manuais tecnicos da AgroTech Solutions. "
    "Pipeline de pre-processamento, indice invertido e TF-IDF implementados do zero."
)

corpus = load_corpus()

# --- Sidebar: configuracoes do pipeline ---
st.sidebar.header("⚙️ Configuracoes do Pipeline")
use_stopwords = st.sidebar.checkbox("Remover stopwords", value=True)
use_stemming = st.sidebar.checkbox("Aplicar stemming", value=True)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Ligue/desligue as opcoes acima para ver o vocabulario e o indice "
    "invertido mudarem dinamicamente."
)

# processa o corpus inteiro com as opcoes atuais (usado em todas as abas)
processed_docs = {
    doc_id: preprocess(text, use_stopwords, use_stemming)
    for doc_id, text in corpus.items()
}

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Pipeline de Pre-processamento",
    "2️⃣ Indice Invertido",
    "3️⃣ Busca e Ranqueamento (TF-IDF)",
    "🏆 Bonus: Similaridade de Cosseno",
])

# ---------------------------------------------------------------- ABA 1 ----
with tab1:
    st.subheader("Fase 1 - Pipeline de Pre-processamento de Texto")
    st.write(
        "Selecione um documento para visualizar cada etapa do pipeline "
        "(Tokenizacao -> Normalizacao -> Stopwords -> Stemming) aplicada ao texto bruto."
    )

    doc_choice = st.selectbox(
        "Documento", options=list(corpus.keys()), format_func=lambda d: DOC_LABELS.get(d, d)
    )
    raw_text = corpus[doc_choice]

    with st.expander("📄 Texto bruto (primeiros 600 caracteres)", expanded=False):
        st.text(raw_text[:600] + ("..." if len(raw_text) > 600 else ""))

    tokens_step = tokenize(raw_text)
    normalized_step = normalize(tokens_step)
    stopwords_step = remove_stopwords(normalized_step) if use_stopwords else normalized_step
    final_step = apply_stemming(stopwords_step) if use_stemming else stopwords_step

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**1. Tokenizacao**")
        st.write(f"`{len(tokens_step)}` tokens")
        st.code(tokens_step[:25], language="python")

        st.markdown("**2. Normalizacao** (lowercase + remocao de acentos/pontuacao)")
        st.write(f"`{len(normalized_step)}` tokens")
        st.code(normalized_step[:25], language="python")

    with col2:
        label3 = "**3. Remocao de Stopwords**" if use_stopwords else "**3. Remocao de Stopwords (desativada)**"
        st.markdown(label3)
        st.write(f"`{len(stopwords_step)}` tokens")
        st.code(stopwords_step[:25], language="python")

        label4 = "**4. Stemming**" if use_stemming else "**4. Stemming (desativado)**"
        st.markdown(label4)
        st.write(f"`{len(final_step)}` tokens")
        st.code(final_step[:25], language="python")

    st.markdown("---")
    st.markdown("**📚 Vocabulario final da colecao (todos os documentos, com as opcoes atuais)**")
    vocab = sorted(set(t for toks in processed_docs.values() for t in toks))
    st.write(f"Tamanho do vocabulario: **{len(vocab)}** termos unicos")
    st.dataframe(pd.DataFrame({"termo": vocab}), use_container_width=True, height=250)

# ---------------------------------------------------------------- ABA 2 ----
with tab2:
    st.subheader("Fase 2 - Indice Invertido")
    st.write(
        "Estrutura Termo -> [IDs de Documentos], construida a partir dos "
        "tokens ja pre-processados (respeitando os toggles do pipeline)."
    )

    inverted_index = build_inverted_index(processed_docs)

    view_mode = st.radio("Modo de visualizacao", ["Tabela (st.dataframe)", "JSON (st.json)"], horizontal=True)

    if view_mode.startswith("Tabela"):
        idx_rows = [
            {
                "termo": term,
                "documentos": ", ".join(DOC_LABELS.get(d, d).split(" - ")[0] for d in doc_ids),
                "df (num. docs)": len(doc_ids),
            }
            for term, doc_ids in inverted_index.items()
        ]
        st.dataframe(pd.DataFrame(idx_rows), use_container_width=True, height=450)
    else:
        st.json(inverted_index)

    st.info(f"O indice invertido possui **{len(inverted_index)}** termos distintos.")

# ---------------------------------------------------------------- ABA 3 ----
with tab3:
    st.subheader("Fase 3 - Busca e Ranqueamento por TF-IDF")
    query = st.text_input("Digite sua consulta (query):", placeholder="ex: irrigacao soja floracao")

    if query:
        query_tokens = preprocess(query, use_stopwords, use_stemming)
        st.write(f"Tokens da query apos o pipeline: `{query_tokens}`")

        if not query_tokens:
            st.warning("A query nao gerou nenhum token valido apos o pre-processamento.")
        else:
            result_df, tfidf_por_doc, idf = search_tfidf(query_tokens, processed_docs)

            st.markdown("### 🏁 Ranking de resultados")
            display_df = result_df[["documento", "score_tfidf_acumulado"]].copy()
            display_df.columns = ["Documento", "Score TF-IDF acumulado"]

            def highlight_winner(row):
                is_winner = row.name == display_df["Score TF-IDF acumulado"].idxmax()
                color = "background-color: #d4f4dd" if is_winner and row["Score TF-IDF acumulado"] > 0 else ""
                return [color] * len(row)

            st.dataframe(
                display_df.style.apply(highlight_winner, axis=1).format({"Score TF-IDF acumulado": "{:.5f}"}),
                use_container_width=True,
            )

            if result_df.iloc[0]["score_tfidf_acumulado"] > 0:
                st.success(
                    f"🏆 Documento vencedor: **{result_df.iloc[0]['documento']}** "
                    f"(score = {result_df.iloc[0]['score_tfidf_acumulado']:.5f})"
                )
            else:
                st.warning("Nenhum termo da query foi encontrado nos documentos.")

            with st.expander("🔍 Detalhamento TF / IDF / TF-IDF por termo e documento"):
                for _, row in result_df.iterrows():
                    st.markdown(f"**{row['documento']}**")
                    det_rows = [
                        {"termo": t, "TF": d["tf"], "IDF": d["idf"], "TF-IDF": d["tfidf"]}
                        for t, d in row["_detalhe"].items()
                    ]
                    st.dataframe(pd.DataFrame(det_rows), use_container_width=True)
    else:
        st.caption("Digite uma consulta acima para ver o ranking de documentos.")

# ---------------------------------------------------------------- ABA 4 ----
with tab4:
    st.subheader("🏆 Desafio Bonus - Similaridade de Cosseno")
    st.write(
        "Ranqueia os documentos pela similaridade de cosseno entre o vetor "
        "TF-IDF da query e o vetor TF-IDF de cada documento, lidando melhor "
        "com consultas de multiplas palavras do que a soma simples de TF-IDF."
    )

    query_cos = st.text_input(
        "Digite sua consulta para similaridade de cosseno:",
        placeholder="ex: controle de pragas na soja",
        key="cosine_query",
    )

    if query_cos:
        query_tokens_cos = preprocess(query_cos, use_stopwords, use_stemming)
        st.write(f"Tokens da query apos o pipeline: `{query_tokens_cos}`")

        if not query_tokens_cos:
            st.warning("A query nao gerou nenhum token valido apos o pre-processamento.")
        else:
            cos_df = search_cosine(query_tokens_cos, processed_docs)
            display_cos = cos_df[["documento", "similaridade_cosseno"]].copy()
            display_cos.columns = ["Documento", "Similaridade de Cosseno"]

            def highlight_winner_cos(row):
                is_winner = row.name == display_cos["Similaridade de Cosseno"].idxmax()
                color = "background-color: #d4e8f4" if is_winner and row["Similaridade de Cosseno"] > 0 else ""
                return [color] * len(row)

            st.dataframe(
                display_cos.style.apply(highlight_winner_cos, axis=1).format({"Similaridade de Cosseno": "{:.5f}"}),
                use_container_width=True,
            )

            if cos_df.iloc[0]["similaridade_cosseno"] > 0:
                st.success(
                    f"🏆 Documento mais similar: **{cos_df.iloc[0]['documento']}** "
                    f"(cosseno = {cos_df.iloc[0]['similaridade_cosseno']:.5f})"
                )
    else:
        st.caption("Digite uma consulta acima para ver o ranking por similaridade de cosseno.")

st.markdown("---")
st.caption("AgroSearch - Laboratorio Pratico 04 - Topicos Avancados em RI/PLN - UNIPE")
