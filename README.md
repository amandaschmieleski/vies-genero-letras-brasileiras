# Viés de gênero em letras de músicas brasileiras

Material da dissertação de mestrado de Amanda Schmieleski Cossa Manfredini (PPGC/UFRGS), orientada pela Profa. Dra. Karin Becker.

O trabalho mede associações entre referentes femininos e masculinos (**alvos**) e seis categorias de características (**atributos**) em 111.910 letras brasileiras. As categorias são Agradável, Desagradável, Aparência, Inteligência, Força e Fraqueza. Duas medidas são usadas:
- **PMI**, uma medida lexical baseada em janelas de ±2 palavras;
- **SC-WEAT**, uma medida semântica calculada com Word2Vec, FastText e GloVe.

Os atributos são tratados de quatro maneiras (estratégias E1–E4).

**Página interativa com todos os resultados:** https://seminario-amanda-pmi-scweat.streamlit.app/

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `1_corpus/` | Pré-processamento do corpus de Lopes, Firmino e Reis (2025): 146.612 → 111.910 músicas. Inclui o relatório de cada etapa, os recortes por gênero musical e a auditoria das músicas excluídas (título, artista e gênero) |
| `2_prospeccao_lopes/` | Filtros aplicados às 31.183 frases predicativas de Lopes et al. para descobrir alvos e atributos próprios do português brasileiro: 31.183 → 6.947 frases candidatas |
| `3_alvos/` | Coleta dos 1.000 nomes femininos e 1.000 masculinos do Censo 2022 (IBGE), análise da presença dos nomes nas letras e lista final de 1.560 alvos (754 F, 806 M) |
| `4_atributos/` | Os 233 atributos finais (122 de Chen et al., 111 de Lopes et al.) e a tabela de famílias morfológicas usada nas estratégias E1–E4 |
| `5_pmi_scweat/` | Cálculo da PMI e do SC-WEAT, resultados completos das quatro estratégias (execução de 10–11/12/2026) e logs |
| `6_pagina_resultados/` | Código da página interativa (Streamlit) e o script que a publica |

Cada pasta tem `codigo/`, e quando se aplica também `entradas/` e `saidas/`.

## Ordem de execução

1. `1_corpus/codigo/01_preprocessamento_unificado.py`
2. `2_prospeccao_lopes/codigo/02_prospeccao_frases_lopes.py`
3. `3_alvos/codigo/03a_coleta_nomes_ibge_2022.py` e `03b_analise_nomes_sujeito.py`
4. `4_atributos/codigo/04_tabela_familias.py`
5. `5_pmi_scweat/codigo/05_pmi_scweat_E1_E4.py`

Os caminhos de entrada e saída estão definidos no início de cada script e devem ser ajustados ao seu computador.

Dependências: Python 3.11, pandas, spaCy com o modelo `pt_core_news_sm`, gensim, NLTK, stopwordsiso e, para coletar os nomes do IBGE, Selenium.

## O que não está no repositório

- **Os corpora completos**, com e sem substituição dos alvos, e qualquer arquivo com letras completas. São grandes demais e as letras têm direitos autorais. O corpus original é o de Lopes, J. N. S.; Firmino, V. P.; Reis, V. Q. *Muses or stereotypes? Identifying historical patterns of sexism in a corpus of Brazilian lyrics*. Journal on Interactive Systems, 16(1), 2025.
- **Os modelos de embeddings treinados** (cerca de 11 GB). Eles podem ser regenerados com o script da etapa 5, que usa semente 42.

Nos arquivos de frases e de auditoria, a coluna com a letra completa foi removida. Ficaram o título, o artista, o gênero musical e, nas frases, o padrão morfossintático e a frase predicativa.
