# Viés de gênero em letras de músicas brasileiras

Material da dissertação de mestrado de Amanda Schmieleski Cossa Manfredini (PPGC/UFRGS), orientada pela Profa. Dra. Karin Becker.

O trabalho mede associações entre referentes femininos e masculinos (**alvos**) e seis categorias de características (**atributos**) em 111.910 letras brasileiras. As categorias são Agradável, Desagradável, Aparência, Inteligência, Força e Fraqueza.

Duas medidas são usadas:
- **PMI**, uma medida lexical calculada em janelas de ±2 palavras;
- **SC-WEAT**, uma medida semântica calculada com Word2Vec, FastText e GloVe.

Os atributos são tratados de quatro maneiras, as estratégias E1–E4.

**Página interativa com todos os resultados:** https://seminario-amanda-pmi-scweat.streamlit.app/

## Estrutura

Cada etapa tem `codigo/` e, quando se aplica, `entradas/` e `saidas/`. Os scripts são numerados na ordem de execução.

| Pasta | Scripts | Conteúdo |
|---|---|---|
| `1_corpus/` | 01, 02 | Pré-processamento do corpus de Lopes, Firmino e Reis (2025), de 146.612 para 111.910 músicas. Inclui o relatório de cada etapa, as músicas excluídas em cada critério e os **cinco corpora por gênero musical** (forró, funk, MPB, pagode e sertanejo), sem e com a substituição dos alvos por marcadores |
| `2_prospeccao_lopes/` | 03 | Filtros aplicados às 31.183 frases predicativas de Lopes et al. para descobrir alvos e atributos próprios do português brasileiro. Resultam 6.947 frases candidatas. Contém a entrada e a saída |
| `3_alvos/` | 04, 05 | Coleta dos 1.000 nomes femininos e 1.000 masculinos do Censo 2022 (IBGE), análise da presença dos nomes nas letras (25,5% das músicas têm ao menos um nome) e lista final de 1.560 alvos (754 F, 806 M) |
| `4_atributos/` | 06 | Os 233 atributos finais (122 de Chen et al. e 111 de Lopes et al.) e a tabela de famílias morfológicas das estratégias E1–E4 |
| `5_pmi_scweat/` | 07 | PMI e SC-WEAT: resultados completos das quatro estratégias, das duas condições de alvos, dos seis corpora e dos três modelos, além dos logs |
| `6_pagina_resultados/` | | Código da página interativa (Streamlit) e o script que a publica |
| `7_metadados_interpretes_anos/` | 08, 08b–08d | Ano de lançamento e intérpretes: data do primeiro lançamento de cada gravação no MusicBrainz (49.247 músicas datadas); tipo, sexo e integrantes de cada artista no Wikidata e no MusicBrainz, com o primeiro nome no IBGE como último recurso; classificação em solo, dupla ou grupo, masculino, feminino ou misto. O Deezer (08d) foi testado e descartado: informa a data de digitalização, não a de lançamento |
| `8_analise_ano_interprete/` | 09, 09a, 09b, 10 | PMI e SC-WEAT, com o mesmo código e os mesmos parâmetros do script 07, em recortes do corpus: por gênero do intérprete (`interpretes/`, 7 recortes) e por período de lançamento (`periodos/`, até 1979, 1980–89, 1990–99, 2000–09, 2010 em diante). Cada pasta tem as entradas (músicas de cada recorte), as saídas completas, os resumos por recorte, os logs e um PDF com o método e os resultados |
| `9_seminario_andamento/` | | Seminário de andamento em PPTX e PDF: a versão de apresentação (`seminario_andamento_apresentacao`, 20 minutos) e a versão detalhada (`seminario_andamento_detalhado`), com o passo a passo de cada etapa, as justificativas das decisões, a leitura das tabelas e os resultados das estratégias E1–E4 por gênero do intérprete e por período de lançamento. As notas do apresentador trazem a explicação completa de cada slide |

## Ordem de execução

```
1_corpus/codigo/01_preprocessamento.py
1_corpus/codigo/02_substituicao_alvos.py
2_prospeccao_lopes/codigo/03_prospeccao_frases_lopes.py
3_alvos/codigo/04_coleta_nomes_ibge_2022.py
3_alvos/codigo/05_analise_nomes_sujeito.py
4_atributos/codigo/06_tabela_familias.py
5_pmi_scweat/codigo/07_pmi_scweat_E1_E4.py
7_metadados_interpretes_anos/codigo/08_coleta_musicbrainz.py
7_metadados_interpretes_anos/codigo/08b_coleta_wikidata.py
7_metadados_interpretes_anos/codigo/08c_classificacao_interpretes.py
8_analise_ano_interprete/codigo/09a_pmi_scweat_interpretes.py   # usa 09 e o 07
8_analise_ano_interprete/codigo/09b_pmi_scweat_periodos.py       # usa 09 e o 07
8_analise_ano_interprete/codigo/10_resumir_recortes.py
```

Os caminhos de entrada e saída estão definidos no início de cada script e devem ser ajustados ao seu computador.

Dependências: Python 3.11, pandas, spaCy (modelo `pt_core_news_sm`), gensim, NLTK e stopwordsiso. A coleta dos nomes do IBGE também precisa do Selenium.

## O que não está no repositório

- **O corpus bruto e os dois corpora completos** (111.910 músicas, sem e com substituição). Têm mais de 100 MB cada, o limite do GitHub.
  - Os scripts 01 e 02 os regeneram a partir do corpus original: Lopes, J. N. S.; Firmino, V. P.; Reis, V. Q. *Muses or stereotypes? Identifying historical patterns of sexism in a corpus of Brazilian lyrics*. Journal on Interactive Systems, 16(1), 2025.
  - Por isso, as etapas que leem o corpus completo (04, 05, 06 e a parte do 07 que usa esse corpus) têm a saída no repositório, mas não a entrada.
- **Os modelos de embeddings treinados**, com cerca de 11 GB. O script 07 os regenera (semente 42).
