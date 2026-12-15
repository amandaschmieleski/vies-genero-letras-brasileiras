"""PMI e SC-WEAT por categoria de intérprete.

Mesmo código e mesmos parâmetros de 07_pmi_scweat_E1_E4.py (ver 09_recortes_pmi_scweat.py);
no lugar dos seis corpora por gênero musical, recortes do corpus completo pela
categoria do intérprete, definida por classificar_interpretes.py
(metadados_musicbrainz/classificacao_interpretes.csv).

Recortes:
  - por sexo do intérprete (todas as formações juntas): masculino, feminino, misto;
  - por formação e sexo: solo masculino, solo feminino, grupo masculino,
    grupo feminino (e grupo misto, se diferente de intérprete misto). Duplas contam como grupo, como em Betti et al. (2023),
    que separam apenas artistas solo e grupos (dupla masculina entra em grupo
    masculino, dupla mista em grupo misto, dupla feminina em grupo feminino).
Grupo feminino tem poucas músicas (menos de MIN_MUSICAS): roda mesmo assim,
para completar as categorias, mas o resultado do SC-WEAT é pouco confiável,
porque há pouco texto para treinar os embeddings (ver aviso no log).

Uso:
  python PMI_SCWEAT_interpretes.py            # PMI e SC-WEAT
  python PMI_SCWEAT_interpretes.py --so-pmi   # demais opções iguais às do script original
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import importlib
R = importlib.import_module("09_recortes_pmi_scweat")

CLASSIFICACAO = R.AQUI / "metadados_musicbrainz" / "classificacao_interpretes.csv"
PASTA_ENTRADAS = R.PASTA / "interpretes_entradas"
PASTA_RESULTADOS = R.PASTA / "14_dezembro_interpretes_PMI_SCWEAT"
MIN_MUSICAS = 2000

NOMES = {
    "solo masculino": "solo_masculino", "solo feminino": "solo_feminino",
    "grupo masculino": "grupo_masculino", "grupo feminino": "grupo_feminino", "grupo misto": "grupo_misto",
}
# Duplas contam como grupo (Betti et al., 2023).
DUPLA_COMO_GRUPO = {"dupla masculina": "grupo masculino", "dupla feminina": "grupo feminino",
                    "dupla mista": "grupo misto"}
SEXO = {"M": "interprete_masculino", "F": "interprete_feminino", "misto": "interprete_misto"}


def main(argv):
    sem, com = R.carregar_corpus()
    cls = pd.read_csv(CLASSIFICACAO, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cat = sem["Artista"].map(dict(zip(cls.artista_corpus, cls.categoria))).fillna("não identificado")
    cat = cat.replace(DUPLA_COMO_GRUPO)
    sexo = sem["Artista"].map(dict(zip(cls.artista_corpus, cls.sexo))).fillna("")
    mascaras = {nome: sexo == s for s, nome in SEXO.items()}
    for c, nome in NOMES.items():
        m = cat == c
        # grupo misto tem as mesmas músicas que intérprete misto: não roda duas vezes
        if m.sum() and not any(m.equals(x) for x in mascaras.values()):
            if m.sum() < MIN_MUSICAS:
                print(f"AVISO: {nome} tem só {m.sum()} músicas; SC-WEAT pouco confiável", flush=True)
            mascaras[nome] = m
    R.criar_entradas(sem, com, mascaras, PASTA_ENTRADAS, cat)
    R.rodar(tuple(mascaras), PASTA_ENTRADAS, PASTA_RESULTADOS, argv)


if __name__ == "__main__":
    main(sys.argv[1:])
