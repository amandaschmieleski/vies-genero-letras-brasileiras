# -*- coding: utf-8 -*-
"""Quantifica a presença dos nomes próprios do IBGE (alvos) nas letras.

Responde a duas perguntas, para justificar a inclusão dos nomes como alvos:
  1. Quantas músicas do corpus limpo contêm ao menos um nome-alvo (contagem exata).
  2. Em que função sintática os nomes aparecem (sujeito, vocativo, outra),
     estimada por análise de dependências do spaCy (pt_core_news_sm) em uma
     amostra aleatória de músicas que contêm nomes (semente fixa).

Entradas:
  - D:\\Downloads\\preprocessamento_unificado\\merged_df_pmi.csv (corpus limpo, 111.910 músicas)
  - PMI_SCWEAT_E1_E4.py (ALVOS_ORIGINAIS, inventário final)
  - lopes_EXCLUSAO_FINAL.py (lista_nomes_ibge_2022: 1.000 nomes femininos e 1.000 masculinos)
Saída: analise_nomes_ibge_sujeito.csv (resumo) na pasta deste script.

Uso: python analise_nomes_ibge_sujeito.py [tamanho_da_amostra]
"""
import ast
import random
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

PASTA = Path(__file__).resolve().parent
CORPUS = Path(r"D:\Downloads\preprocessamento_unificado\merged_df_pmi.csv")
AMOSTRA = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEMENTE = 42
FUNCOES_SUJEITO = {"nsubj", "nsubj:pass", "csubj"}


def sem_acento(t):
    t = unicodedata.normalize("NFD", str(t).lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def literal(arquivo, nome):
    arvore = ast.parse((PASTA / arquivo).read_text(encoding="utf-8"))
    for no in arvore.body:
        if isinstance(no, ast.Assign) and getattr(no.targets[0], "id", "") == nome:
            return ast.literal_eval(no.value)
    raise KeyError(nome)


alvos = literal("PMI_SCWEAT_E1_E4.py", "ALVOS_ORIGINAIS")
ibge = {sem_acento(n) for n in literal("lopes_EXCLUSAO_FINAL.py", "lista_nomes_ibge_2022")}
nomes = {g: {sem_acento(a) for a in lista if sem_acento(a) in ibge} for g, lista in alvos.items()}
genero_do_nome = {n: g for g, ns in nomes.items() for n in ns}
print({g: len(v) for g, v in nomes.items()}, flush=True)

df = pd.read_csv(CORPUS, usecols=["Letra da Música"], dtype=str).fillna("")
letras = df["Letra da Música"].tolist()
print(f"Músicas no corpus: {len(letras)}", flush=True)

TOKEN = re.compile(r"[a-z]+")
com_nome = {"Feminino": 0, "Masculino": 0, "Qualquer": 0}
indices = []
ocorr = {"Feminino": 0, "Masculino": 0}
for i, letra in enumerate(letras):
    toks = TOKEN.findall(sem_acento(letra))
    gs = [genero_do_nome[t] for t in toks if t in genero_do_nome]
    if gs:
        indices.append(i)
        com_nome["Qualquer"] += 1
        for g in set(gs):
            com_nome[g] += 1
        for g in gs:
            ocorr[g] += 1
print("Músicas com nome:", com_nome, "Ocorrências:", ocorr, flush=True)

# Função sintática em amostra aleatória
import spacy
nlp = spacy.load("pt_core_news_sm", disable=["ner"])
random.seed(SEMENTE)
amostra = random.sample(indices, min(AMOSTRA, len(indices)))
funcoes = {"sujeito": 0, "vocativo": 0, "outra": 0}
musicas_sujeito = 0
linhas = [(i, l) for i in amostra for l in str(letras[i]).splitlines() if l.strip()]
por_musica = {}
for (i, _), doc in zip(linhas, nlp.pipe((l for _, l in linhas), batch_size=256)):
    for tok in doc:
        if sem_acento(tok.text) in genero_do_nome:
            if tok.dep_ in FUNCOES_SUJEITO:
                f = "sujeito"
            elif tok.dep_ == "vocative":
                f = "vocativo"
            else:
                f = "outra"
            funcoes[f] += 1
            if f == "sujeito":
                por_musica[i] = True
musicas_sujeito = len(por_musica)
total_f = sum(funcoes.values())
print("Funções na amostra:", funcoes, "Músicas da amostra com nome sujeito:", musicas_sujeito, flush=True)

resumo = pd.DataFrame([
    ("musicas_corpus", len(letras)),
    ("nomes_alvo_femininos", len(nomes["Feminino"])),
    ("nomes_alvo_masculinos", len(nomes["Masculino"])),
    ("musicas_com_nome", com_nome["Qualquer"]),
    ("musicas_com_nome_feminino", com_nome["Feminino"]),
    ("musicas_com_nome_masculino", com_nome["Masculino"]),
    ("ocorrencias_nome_feminino", ocorr["Feminino"]),
    ("ocorrencias_nome_masculino", ocorr["Masculino"]),
    ("amostra_musicas", len(amostra)),
    ("amostra_ocorrencias_nome", total_f),
    ("amostra_ocorrencias_sujeito", funcoes["sujeito"]),
    ("amostra_ocorrencias_vocativo", funcoes["vocativo"]),
    ("amostra_ocorrencias_outra", funcoes["outra"]),
    ("amostra_musicas_com_nome_sujeito", musicas_sujeito),
], columns=["medida", "valor"])
resumo.to_csv(PASTA / "analise_nomes_ibge_sujeito.csv", index=False, encoding="utf-8-sig")
print(resumo.to_string(index=False))
