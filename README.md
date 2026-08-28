# 🌱 AgroSearch — Motor de Busca Inteligente

Protótipo de motor de busca textual desenvolvido para o **Laboratório Prático 04 — Desafio Integrador**
da disciplina *Tópicos Avançados em Ciência da Computação — Recuperação de Informação / PLN* (UNIPÊ,
Prof. Me. Ricardo Roberto de Lima).

O projeto simula o caso de uso da fictícia **AgroTech Solutions**: uma base de manuais técnicos sobre
agricultura sustentável, controle de pragas e irrigação, na qual um técnico de campo digita uma
consulta em linguagem natural e recebe os trechos mais relevantes, ranqueados por relevância.

> **Restrição do desafio:** nenhuma biblioteca de alto nível de PLN/RI foi utilizada. Tokenização,
> normalização, stopwords, stemming, índice invertido, TF-IDF e similaridade de cosseno foram
> **implementados do zero** em Python puro (sem `scikit-learn`, `NLTK`, `spaCy` etc.). As únicas
> dependências externas são `streamlit` (interface) e `pandas` (exibição em tabelas).

---

## 🎯 O que o projeto faz

1. **Pipeline de pré-processamento de texto**, com tokenização, normalização, remoção de stopwords e
   stemming — cada etapa ativável/desativável em tempo real pela interface.
2. **Índice invertido** (termo → lista de documentos), construído a partir dos tokens já processados.
3. **Busca e ranqueamento por TF-IDF**, calculando `TF`, `IDF` e o score acumulado por documento para
   uma consulta livre.
4. **Bônus: similaridade de cosseno** entre o vetor TF-IDF da consulta e o vetor TF-IDF de cada
   documento, lidando melhor com consultas de múltiplas palavras do que a soma simples de TF-IDF.

---

## 🗂️ Estrutura do repositório

```
AgroSearch/
├── app.py                              # aplicação Streamlit (single-file, pipeline "from scratch")
├── requirements.txt                    # dependências (streamlit, pandas)
├── docs/                                # corpus de documentos usado pelo motor de busca
│   ├── doc1_irrigacao_soja.txt
│   ├── doc2_controle_biologico_lagartas.txt
│   ├── doc3_adubacao_verde_milho.txt
│   ├── doc4_lagartas_desfolhadoras.txt
│   └── doc5_irrigacao_gotejamento.txt
├── relatorio.pdf                       # relatório técnico do desafio (máx. 2 páginas)
└── README.md
```

Cada arquivo em `docs/` corresponde a um dos cinco tópicos sugeridos no enunciado do desafio, expandido
para um manual técnico completo (pelo menos duas páginas de texto corrido), em vez do documento de uma
única frase sugerido como placeholder — o que torna a busca e o ranqueamento por TF-IDF mais realistas
e interessantes de explorar.

| Documento | Tópico |
|---|---|
| Doc 1 | Irrigação da soja durante o período de floração |
| Doc 2 | Controle biológico de lagartas na soja com a vespa *Trichogramma* |
| Doc 3 | Adubação verde com leguminosas para o cultivo do milho |
| Doc 4 | Lagartas desfolhadoras: prejuízos e manejo em soja e algodão |
| Doc 5 | Irrigação por gotejamento: economia de água e cultivo orgânico |

---

## ▶️ Como executar

```bash
# 1. crie e ative um ambiente virtual (opcional, mas recomendado)
python3 -m venv .venv
source .venv/bin/activate

# 2. instale as dependências
pip install -r requirements.txt

# 3. rode a aplicação
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`. A interface é dividida em quatro abas: Pipeline,
Índice Invertido, Busca (TF-IDF) e Bônus (Similaridade de Cosseno). As checkboxes de *stopwords* e
*stemming*, na barra lateral, afetam simultaneamente todas as abas.

---

## 🧠 Como funciona (detalhes técnicos)

### 1. Pipeline de pré-processamento

Implementado em `app.py` sem dependências de PLN externas:

- **Tokenização** (`tokenize`) — separa o texto em tokens usando uma expressão regular Unicode-aware
  (`[^\W\d_]+`), que captura sequências de letras (inclusive acentuadas) e descarta números e pontuação
  como tokens isolados.
- **Normalização** (`normalize`) — `lowercase` + remoção de acentuação via `unicodedata.normalize("NFKD", ...)`
  (decompõe caracteres acentuados em base + diacrítico e descarta os diacríticos) + remoção de qualquer
  símbolo residual.
- **Remoção de stopwords** (`remove_stopwords`) — compara contra uma lista de stopwords em português
  definida como constante Python (`STOPWORDS_PT`), baseada nos exemplos discutidos em aula e ampliada
  com termos de alta frequência adicionais.
- **Stemming** (`stem` / `apply_stemming`) — stemmer por sufixos implementado do zero, inspirado nas
  regras de stemmers para português (estilo RSLP): testa uma lista ordenada de sufixos comuns
  (`mente`, `acao`, `izacao`, `ando`/`endo`/`indo`, `ado`/`ada`, `ar`/`er`/`ir`, plurais `s`/`es`/`oes`
  etc.) do mais específico para o mais genérico, removendo o primeiro que casar — desde que o radical
  resultante mantenha pelo menos 3 caracteres.

Cada etapa é reexecutada dinamicamente conforme as checkboxes de *stopwords* e *stemming* são
alternadas, permitindo observar a mudança de vocabulário na Aba 1.

### 2. Índice invertido

`build_inverted_index` recebe `{doc_id: [tokens]}` já pré-processado e devolve um dicionário
`termo -> [doc_ids]` ordenado, no qual cada termo aponta apenas para os documentos em que aparece pelo
menos uma vez (sem duplicatas, postings ordenadas). É a estrutura clássica termo→documento discutida em
aula: em vez de varrer todos os documentos para saber se um termo aparece, a consulta ao índice é direta.

### 3. TF-IDF e ranqueamento

Implementado exatamente conforme as fórmulas clássicas:

```
TF(t, d)  = (nº de ocorrências de t em d) / (nº total de termos em d)
IDF(t)    = log( N / df(t) )
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

Para uma consulta com múltiplos termos, o **score de cada documento é a soma dos TF-IDF de cada termo
da query** que aparece nele (`search_tfidf`). Os documentos são ordenados do maior para o menor score, e
o vencedor é destacado na interface.

### 4. Bônus — Similaridade de cosseno

`cosine_similarity` implementa o cálculo `dot(A, B) / (||A|| × ||B||)` sobre vetores esparsos
representados como dicionários `{termo: peso_tfidf}`. `search_cosine` constrói o vetor TF-IDF da
consulta usando o mesmo IDF calculado sobre a coleção, e compara com o vetor TF-IDF de cada documento —
uma forma de ranqueamento mais robusta a consultas com múltiplas palavras do que a soma simples de
TF-IDF, pois normaliza pelo "tamanho" (norma) dos vetores.

---

## ⚠️ Limitações conhecidas

- O stemmer é uma implementação simplificada por sufixos: não trata todos os casos irregulares da
  língua portuguesa (ex.: alguns plurais e conjugações verbais irregulares) e ocasionalmente reduz
  palavras distintas a um radical que colide com outra palavra (o mesmo tipo de limitação citado na
  Aula 2 para o *stemming* em geral, em contraste com a lematização).
- O modelo é puramente léxico (bag-of-words): não trata sinônimos nem ordem/proximidade entre termos,
  limitação discutida na Aula 3 do material da disciplina e motivação para a próxima unidade (busca
  semântica vetorial).

---

## 📚 Créditos

Desafio proposto na disciplina *Tópicos Avançados em Ciência da Computação — Recuperação de Informação
/ PLN*, UNIPÊ, ministrada pelo **Prof. Me. Ricardo Roberto de Lima**. Implementação do protótipo,
expansão do corpus de documentos e documentação por **[seu nome aqui]**.
