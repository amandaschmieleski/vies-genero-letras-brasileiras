"""PMI e SC-WEAT por período de lançamento (análise temporal).

Mesmo código e mesmos parâmetros de 07_pmi_scweat_E1_E4.py (ver 09_recortes_pmi_scweat.py);
no lugar dos seis corpora por gênero musical, cinco recortes do corpus completo pelo
ano de lançamento.

O ano de cada música vem do MusicBrainz (data do primeiro lançamento da gravação),
em metadados_musicbrainz/anos_musicas_final.csv, coluna ano_musicbrainz. O ano do
Deezer não é usado (ver concordancia_deezer_musicbrainz.csv).

Uso:
  python PMI_SCWEAT_decadas.py                          # PMI e SC-WEAT
  python PMI_SCWEAT_decadas.py --saida PASTA --so-pmi   # demais opções iguais às do original
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import importlib
R = importlib.import_module("09_recortes_pmi_scweat")

ANOS = R.AQUI / "metadados_musicbrainz" / "anos_musicas_final.csv"
PASTA_ENTRADAS = R.PASTA / "decadas_entradas"
PASTA_RESULTADOS = R.PASTA / "13_dezembro_decadas_PMI_SCWEAT"

# Períodos (ano inicial, ano final), inclusive. As décadas de 1940 a 1970 são unidas
# porque 1940 (31 músicas) e 1950 (284) são pequenas demais para treinar embeddings;
# a de 2020 (835) é unida a 2010 pelo mesmo motivo. O último período vai até o ano
# mais recente do MusicBrainz (2026).
PERIODOS = {
    "ate_1979": (0, 1979),
    "1980_1989": (1980, 1989),
    "1990_1999": (1990, 1999),
    "2000_2009": (2000, 2009),
    "2010_em_diante": (2010, 2100),
}


def main(argv):
    saida = PASTA_RESULTADOS
    if "--saida" in argv:
        i = argv.index("--saida")
        saida = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    sem, com = R.carregar_corpus()
    anos = R.ler(ANOS)
    if not sem[["Nome da Música", "Artista"]].equals(anos[["Nome da Música", "Artista"]]):
        raise ValueError("anos_musicas_final.csv não está na mesma ordem do merged_df_pmi.csv.")
    ano = pd.to_numeric(anos["ano_musicbrainz"], errors="coerce")
    mascaras = {p: ano.between(a, b) for p, (a, b) in PERIODOS.items()}
    rotulo = pd.Series("sem ano", index=sem.index)
    for p, m in mascaras.items():
        rotulo[m] = p
    resumo = R.criar_entradas(sem, com, mascaras, PASTA_ENTRADAS, rotulo)
    resumo["ano_inicial"] = [int(ano[m].min()) for m in mascaras.values()]
    resumo["ano_final"] = [int(ano[m].max()) for m in mascaras.values()]
    resumo.to_csv(PASTA_ENTRADAS / "resumo_recortes.csv", index=False, encoding="utf-8-sig")
    R.rodar(tuple(PERIODOS), PASTA_ENTRADAS, saida, argv)


if __name__ == "__main__":
    main(sys.argv[1:])
