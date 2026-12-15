"""Executa 07_pmi_scweat_E1_E4.py sobre recortes do corpus completo.

Usado pelas análises por período de lançamento (PMI_SCWEAT_decadas.py) e por
categoria de intérprete (PMI_SCWEAT_interpretes.py). O código e os parâmetros são
exatamente os da análise por gênero musical; só mudam os corpora: cada recorte é um
subconjunto das linhas de merged_df_pmi.csv (sem substituição) e de
merged_df_pmi_substituido.csv (com substituição), com as mesmas colunas e na mesma
ordem, para que o pareamento com/sem substituição seja validado como no original.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
SCRIPT_ORIGINAL = AQUI.parent.parent / "5_pmi_scweat" / "codigo" / "07_pmi_scweat_E1_E4.py"
PASTA = Path(r"D:\Downloads")
MERGED_SEM = PASTA / "preprocessamento_unificado" / "merged_df_pmi.csv"
MERGED_COM = PASTA / "substituicao_alvos_V38" / "merged_df_pmi_substituido.csv"
CHAVES = ["linha_original_aproximada", "Nome da Música", "Artista", "Gênero Musical"]


def ler(caminho: Path) -> pd.DataFrame:
    return pd.read_csv(caminho, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def carregar_corpus():
    sem, com = ler(MERGED_SEM), ler(MERGED_COM)
    if not sem[CHAVES].equals(com[CHAVES]):
        raise ValueError("merged_df com e sem substituição não estão pareados.")
    return sem, com


def gravar_se_mudou(df: pd.DataFrame, caminho: Path) -> None:
    """Só regrava se o conteúdo mudou: a data do arquivo entra na assinatura dos
    checkpoints do SC-WEAT, e regravar um CSV idêntico faria o reinício recomeçar do zero."""
    texto = df.to_csv(index=False).encode("utf-8-sig")
    if caminho.is_file() and caminho.read_bytes() == texto:
        return
    caminho.write_bytes(texto)


def criar_entradas(sem, com, mascaras: dict, pasta_entradas: Path, rotulos: pd.Series) -> pd.DataFrame:
    """mascaras: nome do recorte -> pd.Series booleana alinhada a merged_df_pmi.csv."""
    (pasta_entradas / "sem_substituicao").mkdir(parents=True, exist_ok=True)
    (pasta_entradas / "com_substituicao").mkdir(parents=True, exist_ok=True)
    linhas = []
    for nome, m in mascaras.items():
        m = m.values
        gravar_se_mudou(sem.loc[m], pasta_entradas / "sem_substituicao" / f"{nome}_pmi.csv")
        gravar_se_mudou(com.loc[m], pasta_entradas / "com_substituicao" / f"{nome}_pmi_substituido.csv")
        linhas.append({"recorte": nome, "musicas": int(m.sum()), "artistas": int(sem.loc[m, "Artista"].nunique())})
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(pasta_entradas / "resumo_recortes.csv", index=False, encoding="utf-8-sig")
    mapa = sem[["linha_original_aproximada", "Nome da Música", "Artista"]].copy()
    mapa["recorte"] = rotulos.values
    mapa.to_csv(pasta_entradas / "musicas_por_recorte.csv", index=False, encoding="utf-8-sig")
    print(resumo.to_string(index=False), flush=True)
    return resumo


def carregar_original():
    spec = importlib.util.spec_from_file_location("PMI_SCWEAT_E1_E4", SCRIPT_ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["PMI_SCWEAT_E1_E4"] = mod
    spec.loader.exec_module(mod)
    return mod


def rodar(corpora: tuple, pasta_entradas: Path, pasta_resultados: Path, argv) -> None:
    m = carregar_original()
    # Só muda o que define QUAIS corpora são analisados e ONDE ficam entradas e saídas.
    m.PASTA_SEM_SUBSTITUICAO = pasta_entradas / "sem_substituicao"
    m.PASTA_COM_SUBSTITUICAO = pasta_entradas / "com_substituicao"
    m.CORPORA_PMI = corpora
    m.CORPORA_SCWEAT = corpora
    m.ARQUIVOS_ENTRADA = m.montar_entradas(corpora)
    m.SCWEAT_ARQUIVOS_ENTRADA = m.montar_entradas(corpora)
    m.CACHES_TOKENS_EXTERNOS = []
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    m.configurar_pastas(pasta_resultados)
    args = m.aplicar_argumentos(argv)
    if args.piloto:
        raise SystemExit("--piloto não é suportado aqui (troca os corpora pelo merged_df).")
    if m.EXECUTAR_PMI or m.EXECUTAR_SCWEAT:
        m.validar_pares_corpora()
    if m.EXECUTAR_SCWEAT and "glove" in m.MODELOS_EMBEDDING:
        try:
            m.testar_glove_oficial()
        except Exception as exc:
            print(f"[AVISO] Pré-teste GloVe falhou: {exc}", flush=True)
    if m.EXECUTAR_PMI:
        print(f"\n===== PMI: {corpora}, com e sem substituição =====", flush=True)
        m.main_lote()
    if m.EXECUTAR_SCWEAT:
        print(f"\n===== SC-WEAT: {corpora}, com e sem substituição =====", flush=True)
        m.scweat_main_lote()
