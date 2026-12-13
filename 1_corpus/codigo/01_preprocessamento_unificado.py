#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pré-processamento do corpus de Lopes e dos cinco recortes musicais.

Requer pandas: python -m pip install pandas
Uso padrão: python 01_preprocessamento_unificado.py
Entrada: D:\\Downloads\\merged_df.txt
Saída: D:\\Downloads\\preprocessamento_unificado
Não realiza substituição de alvos, lematização nem PMI/SC-WEAT.
"""
from pathlib import Path
import argparse
import csv
import re
import unicodedata

import pandas as pd

PASTA = Path(r"D:\Downloads")
ENTRADA = PASTA / "merged_df.txt"
SAIDA = PASTA / "preprocessamento_unificado"
CORPUS_ESPERADO = 146_612
TITULO = "Nome da Música"
ARTISTA = "Artista"
GENERO = "Gênero Musical"
LETRA = "Letra da Música"
LINHA = "linha_original_aproximada"
GENEROS_FILTRAR = {
    "pagode": "pagode", "sertanejo": "sertanejo", "forro": "forró",
    "funk": "funk", "mpb": "mpb",
}
ROTULOS_EXCLUIR = {"coletânea", "trilha sonora", "instrumental", "black music"}
TITULOS_PROTEGIDOS = {"não tem tradução", "o amor é tradução"}
RE_TAB = r"\b(?:tablatura|tab)\b"
RE_VERSOES = (
    r"ao vivo|\blive\b|part\.|feat\.|ft\.|\(com|\bremix\b|"
    r"\b(?:ac[uú]stico(?:zinho)?|acoustic)\b|\bmedley\b|"
    r"\b(?:pot|pout)[\s-]*pourri\b"
)
RE_TRADUCOES = (
    r"(?:tradução|traduções|traduzida|translation|traducao|traducción|"
    r"traduction|tradiução|tradulção|traduçã)"
)
RE_ARTISTA = r"\((?:novela|filme|anime|trilha\s+sonora|trilha-sonora)\)"
RE_INFANTIL = r"\binfantil\b"


def para_minusculo(valor):
    if pd.isna(valor):
        return ""
    return re.sub(r"\s+", " ", str(valor).strip().lower())


def normalizar_texto(valor):
    texto = unicodedata.normalize("NFKD", para_minusculo(valor))
    return "".join(c for c in texto if not unicodedata.combining(c))


def normalizar_nome_coluna(valor):
    return normalizar_texto(valor).replace(" ", "")


def limpar_letra(valor):
    if pd.isna(valor):
        return ""
    return "".join(c if c.isalpha() or c.isspace() else " " for c in str(valor).lower())


def normalizar_genero(valor):
    # Regras de normalização semântica do script de 27/11.
    valor = re.sub(r"\s*[-–—]\s*", " ", str(valor).strip())
    valor = re.sub(r"\s+", " ", valor).strip()
    # Regra original: funk carioca substitui TODA a célula.
    if re.search(r"\bfunk\s+carioca\b", valor, flags=re.IGNORECASE):
        return "funk"
    for padrao, novo in [
        (r"\baxe\b", "axé"),
        (r"\bp[oó]s[\s-]+punk\b", "punk"),
        (r"\b(?:soft\s+rock|punk\s+rock|rock\s+alternativo|hard\s+rock|surf\s+music)\b", "rock"),
        (r"\b(?:forro|piseiro)\b", "forró"),
    ]:
        valor = re.sub(padrao, novo, valor, flags=re.IGNORECASE)
    vistos = set()
    generos = []
    for item in valor.split(";"):
        item = item.strip()
        if item and item.casefold() not in vistos:
            vistos.add(item.casefold())
            generos.append(item)
    return re.sub(r"\s+", " ", "; ".join(generos)).strip()


def remover_generos_indesejados(valor):
    # Retira rótulos, não registros. A exclusão de campos vazios vem depois.
    return "; ".join(item.strip() for item in re.split(r"\s*[;,/|]\s*", valor)
                     if item.strip() and item.strip().lower() not in ROTULOS_EXCLUIR)


def separar_generos(valor):
    return [item.strip() for item in re.split(r"[,;/|]+", normalizar_texto(valor)) if item.strip()]


def mascara_genero(coluna, alvo):
    # Mesmo critério do primeiro script: palavra inteira, sem acentos.
    padrao = rf"(^|[^a-z]){re.escape(normalizar_texto(alvo))}([^a-z]|$)"
    regex = re.compile(padrao)
    return coluna.map(lambda valor: bool(regex.search(normalizar_texto(valor))))


def ler_corpus(caminho):
    # Não descarta silenciosamente registros malformados.
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(caminho, sep=",", encoding=encoding, dtype=str,
                             engine="python", on_bad_lines="error")
            return df, encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Não foi possível ler o encoding de {caminho}")


def salvar_csv(df, caminho):
    df.to_csv(caminho, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)


def numero(n):
    return f"{n:,}".replace(",", ".")


def processar(entrada, saida):
    df, encoding = ler_corpus(entrada)
    renomear = {}
    for nome in (TITULO, ARTISTA, GENERO, LETRA):
        encontrados = [c for c in df.columns if normalizar_nome_coluna(c) == normalizar_nome_coluna(nome)]
        if len(encontrados) != 1:
            raise ValueError(f"Esperava uma coluna correspondente a {nome!r}; encontrei {encontrados}.")
        renomear[encontrados[0]] = nome
    df = df.rename(columns=renomear)
    if LINHA not in df.columns:
        df.insert(0, LINHA, range(2, len(df) + 2))
    total_inicial = len(df)
    saida.mkdir(parents=True, exist_ok=True)
    auditoria = saida / "auditoria"
    auditoria.mkdir(exist_ok=True)
    print(f"Entrada: {entrada}\nEncoding: {encoding}\nRegistros iniciais: {numero(total_inicial)}", flush=True)
    if total_inicial != CORPUS_ESPERADO:
        print(f"ATENÇÃO: Lopes informa {numero(CORPUS_ESPERADO)} músicas; o arquivo contém {numero(total_inicial)} registros lidos.", flush=True)

    # Guarda o gênero original pelo índice. Necessário porque a regra de funk
    # carioca pode apagar a indicação de infantil durante a normalização.
    # A marcação NÃO exclui nenhuma música: a exclusão ocorre apenas na etapa 10.
    genero_original = df[GENERO].fillna("").copy()
    infantil_original = genero_original.str.contains(RE_INFANTIL, case=False, regex=True)
    recortes_iniciais = {chave: int(mascara_genero(genero_original, nome).sum())
                         for chave, nome in GENEROS_FILTRAR.items()}
    relatorio = []

    def registrar(etapa, nome, antes, depois, alterados=None):
        relatorio.append({"etapa": etapa, "criterio": nome, "antes": antes,
                          "excluidas": antes - depois, "depois": depois,
                          "registros_alterados": alterados})
        print(f"{etapa:02d}. {nome}: antes {numero(antes)} | excluídas {numero(antes-depois)} | depois {numero(depois)}"
              + (f" | alteradas {numero(alterados)}" if alterados is not None else ""), flush=True)

    def excluir(dados, mascara, etapa, nome, arquivo):
        removidas = dados.loc[mascara].copy()
        removidas["motivo_exclusao"] = nome
        removidas["genero_original_auditoria"] = genero_original.loc[removidas.index]
        salvar_csv(removidas, auditoria / arquivo)
        mantidas = dados.loc[~mascara].copy()
        registrar(etapa, nome, len(dados), len(mantidas))
        return mantidas

    registrar(0, "Corpus de entrada", len(df), len(df))

    # 1. Padronização dos metadados (acentos e pontuação preservados).
    mudou = pd.Series(False, index=df.index)
    for coluna in (TITULO, ARTISTA, GENERO):
        novo = df[coluna].map(para_minusculo)
        mudou |= df[coluna].isna() | df[coluna].fillna("").ne(novo)
        df[coluna] = novo
    registrar(1, "Padronização dos metadados", len(df), len(df), int(mudou.sum()))

    # 2. Limpeza textual; preserva letras acentuadas e espaços/quebras de linha.
    novo = df[LETRA].map(limpar_letra)
    alteradas = int((df[LETRA].isna() | df[LETRA].fillna("").ne(novo)).sum())
    df[LETRA] = novo
    registrar(2, "Limpeza das letras", len(df), len(df), alteradas)

    # 3. Normalização e remoção dos rótulos indesejados, sem excluir linhas.
    anterior = df[GENERO].copy()
    df[GENERO] = df[GENERO].map(normalizar_genero).map(remover_generos_indesejados)
    registrar(3, "Normalização dos gêneros e retirada de rótulos", len(df), len(df), int(anterior.ne(df[GENERO]).sum()))

    # 4–6. Exclusões por título, na ordem original.
    df = excluir(df, df[TITULO].str.contains(RE_TAB, case=False, regex=True),
                 4, "Título: tablaturas", "04_tablaturas.csv")
    df = excluir(df, df[TITULO].str.contains(RE_VERSOES, case=False, regex=True),
                 5, "Título: versões, participações e compilações", "05_versoes_participacoes.csv")
    mascara = df[TITULO].str.contains(RE_TRADUCOES, case=False, regex=True) & ~df[TITULO].str.casefold().isin(TITULOS_PROTEGIDOS)
    df = excluir(df, mascara, 6, "Título: traduções", "06_traducoes.csv")

    # 7. Exclusões por artista.
    df = excluir(df, df[ARTISTA].str.contains(RE_ARTISTA, case=False, regex=True),
                 7, "Artista: produções audiovisuais", "07_producoes_audiovisuais.csv")

    # 8. Campos ausentes. Não acrescenta filtros de título ou letra vazios.
    df = excluir(df, df[ARTISTA].str.strip().eq("") | df[GENERO].str.strip().eq(""),
                 8, "Artista ou gênero musical vazio", "08_campos_ausentes.csv")

    # 9. ÚNICA deduplicação: título + gênero musical já normalizado.
    # A chave ignora acentos, capitalização e espaços excedentes, não o artista.
    chaves = pd.DataFrame({TITULO: df[TITULO].map(normalizar_texto),
                           GENERO: df[GENERO].map(normalizar_texto)}, index=df.index)
    df = excluir(df, chaves.duplicated(keep="first"), 9,
                 "Deduplicação: título + gênero musical", "09_duplicados.csv")

    # 10. Infantil: exclusão integral, APÓS deduplicar e ANTES dos recortes.
    mascara = infantil_original.loc[df.index] | df[GENERO].str.contains(RE_INFANTIL, case=False, regex=True)
    df = excluir(df, mascara, 10, "Gênero musical: infantil", "10_infantil.csv")

    total_final = len(df)
    assert sum(item["excluidas"] for item in relatorio) == total_inicial - total_final
    # 11. Salva o corpus completo limpo e, a partir DELE, cria os recortes.
    salvar_csv(df, saida / "merged_df_pmi.csv")
    recortes = [{"corpus": "Completo", "antes": total_inicial, "depois": total_final,
                 "diferenca_liquida": total_inicial - total_final}]
    for chave, nome in GENEROS_FILTRAR.items():
        recorte = df.loc[mascara_genero(df[GENERO], nome)].copy()
        recorte["genero_filtrado"] = nome
        recorte["genero_normalizado"] = recorte[GENERO].map(normalizar_texto)
        recorte["qtd_generos_detectados"] = recorte[GENERO].map(lambda x: len(separar_generos(x)))
        recorte["nome_musica_normalizado"] = recorte[TITULO].map(normalizar_texto)
        recorte["artista_normalizado"] = recorte[ARTISTA].map(normalizar_texto)
        recorte["chave_musica_artista"] = recorte["nome_musica_normalizado"] + " || " + recorte["artista_normalizado"]
        salvar_csv(recorte, saida / f"{chave}_pmi.csv")
        antes = recortes_iniciais[chave]
        recortes.append({"corpus": nome, "antes": antes, "depois": len(recorte),
                         "diferenca_liquida": antes - len(recorte)})
        print(f"Recorte {nome}: antes {numero(antes)} | depois {numero(len(recorte))}", flush=True)

    salvar_csv(pd.DataFrame(relatorio), saida / "relatorio_etapas.csv")
    salvar_csv(pd.DataFrame(recortes), saida / "relatorio_recortes.csv")
    print("\n" + "=" * 70)
    print(f"Corpus: {numero(total_inicial)} -> {numero(total_final)} | excluídas: {numero(total_inicial-total_final)}")
    print("Os recortes podem se sobrepor; sua diferença líquida inclui mudanças de classificação.")
    print(f"Arquivos salvos em: {saida.resolve()}")
    print("FIM DO PRÉ-PROCESSAMENTO. Nenhum termo-alvo foi substituído.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, default=ENTRADA)
    parser.add_argument("--saida", type=Path, default=SAIDA)
    args = parser.parse_args()
    processar(args.entrada, args.saida)


if __name__ == "__main__":
    main()
