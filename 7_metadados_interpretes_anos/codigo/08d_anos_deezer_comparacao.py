# -*- coding: utf-8 -*-
"""Coleta, na API pública do Deezer, o ano de lançamento de cada música do corpus.

Para cada par (título, artista), busca  "<artista> <título>"  e aceita
os resultados cujo título normalizado coincide com o do corpus e cujo artista
normalizado coincide com o do corpus (ou o contém). O ano da música é o MENOR ano
de lançamento entre os álbuns dos resultados aceitos (até 3 álbuns distintos), o que reduz o efeito
de reedições, coletâneas e gravações ao vivo posteriores.

Complementa a coleta do MusicBrainz: o ano final de cada música é o do MusicBrainz
(primeiro lançamento) e, quando ausente, o do Deezer (ver anos_musicas_final.csv,
gerado por --consolidar, e concordancia_deezer_musicbrainz.csv).

Limite da API: 50 requisições a cada 5 s por IP; usamos no máximo 8 por segundo.
Retomável: o progresso fica em anos_deezer.jsonl.

Entrada: D:\\Downloads\\preprocessamento_unificado\\merged_df_pmi.csv
Saídas (pasta metadados_musicbrainz/): anos_deezer.jsonl, anos_deezer.csv, anos_musicas_final.csv
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

from coletar_metadados_musicbrainz import CORPUS, SAIDA, norm, norm_titulo

API = "https://api.deezer.com/"
UA = "vies-genero-letras-brasileiras/1.0 (pesquisa academica)"
CHECKPOINT = SAIDA / "anos_deezer.jsonl"
POR_SEGUNDO = 9
AMOSTRA_VALIDACAO = 2000   # músicas que já têm ano no MusicBrainz, para medir a concordância
_trava = threading.Lock()
_marcas = []
_albuns = {}


def limitar():
    with _trava:
        while True:
            agora = time.time()
            while _marcas and agora - _marcas[0] > 1:
                _marcas.pop(0)
            if len(_marcas) < POR_SEGUNDO:
                _marcas.append(agora)
                return
            time.sleep(0.05)


def get(caminho, tentativas=6):
    for k in range(tentativas):
        limitar()
        try:
            with urlopen(Request(API + caminho, headers={"User-Agent": UA}), timeout=30) as r:
                d = json.load(r)
            if isinstance(d, dict) and "error" in d:
                if d["error"].get("code") == 4:          # cota excedida
                    time.sleep(5 * (k + 1)); continue
                return None
            return d
        except (HTTPError, URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            time.sleep(2 * (k + 1))
    return None


def ano_album(album_id):
    if album_id in _albuns:
        return _albuns[album_id]
    d = get(f"album/{album_id}")
    data = (d or {}).get("release_date") or ""
    ano = int(data[:4]) if data[:4].isdigit() and 1900 <= int(data[:4]) <= 2026 else None
    _albuns[album_id] = ano
    return ano


def buscar(titulo, artista):
    t_alvo, a_alvo = norm_titulo(titulo), norm(artista)
    # Busca simples "artista título": em dez/2026 a busca avançada artist:"" track:""
    # deixou de devolver resultados para a maioria das músicas.
    consulta = quote(f"{artista} {titulo}")
    d = get(f"search?q={consulta}&limit=25")
    aceitos = []
    for r in (d or {}).get("data", []):
        t = norm_titulo((r.get("title_short") or r.get("title", "")).split(" / ")[0])
        a = norm((r.get("artist") or {}).get("name", ""))
        if t == t_alvo and (a == a_alvo or a_alvo in a or a in a_alvo):
            aceitos.append(r["album"]["id"])
    anos = [ano_album(al) for al in list(dict.fromkeys(aceitos))[:3]]
    anos = [x for x in anos if x]
    return {"titulo": titulo, "artista": artista, "resultados_aceitos": len(aceitos),
            "ano_deezer": min(anos) if anos else None}


def main():
    df = pd.read_csv(CORPUS, usecols=["Nome da Música", "Artista"], dtype=str).fillna("")
    pares = list(dict.fromkeys(zip(df["Nome da Música"], df["Artista"])))
    # O Deezer costuma informar a data da edição disponível (reedição, coletânea), não a
    # original; por isso só é consultado para músicas sem ano no MusicBrainz, mais uma
    # amostra aleatória das que têm ano, usada para medir a concordância entre as fontes.
    mb = {}
    arq_mb = SAIDA / "artistas_musicbrainz.jsonl"
    if arq_mb.exists():
        for l in arq_mb.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); mb[r["artista_corpus"]] = r.get("anos_por_titulo") or {}
    com_mb = [p for p in pares if norm_titulo(p[0]) in mb.get(p[1], {})]
    sem_mb = [p for p in pares if norm_titulo(p[0]) not in mb.get(p[1], {})]
    amostra = pd.Series(range(len(com_mb))).sample(min(AMOSTRA_VALIDACAO, len(com_mb)), random_state=42)
    pares = sem_mb + [com_mb[i] for i in sorted(amostra)]
    feitos = set()
    if CHECKPOINT.exists():
        for l in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
                if r.get("resultados_aceitos"):        # sem resultado: tenta de novo
                    feitos.add((r["titulo"], r["artista"]))
            except json.JSONDecodeError:
                pass
    faltam = [p for p in pares if p not in feitos]
    print(f"{len(pares)} pares; {len(feitos)} já coletados; faltam {len(faltam)}", flush=True)
    inicio, n = time.time(), 0
    with CHECKPOINT.open("a", encoding="utf-8") as f, ThreadPoolExecutor(6) as ex:
        for res in ex.map(lambda p: buscar(*p), faltam):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            n += 1
            if n % 1000 == 0:
                f.flush()
                print(f"{n}/{len(faltam)} ({(time.time() - inicio) / 3600:.2f} h)", flush=True)
    consolidar()


def consolidar():
    regs = {}
    for l in CHECKPOINT.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(l); regs[(r["titulo"], r["artista"])] = r.get("ano_deezer")
        except json.JSONDecodeError:
            pass
    df = pd.read_csv(CORPUS, usecols=["Nome da Música", "Artista", "Gênero Musical"], dtype=str).fillna("")
    df["ano_deezer"] = [regs.get(p) for p in zip(df["Nome da Música"], df["Artista"])]
    df[["Nome da Música", "Artista", "ano_deezer"]].to_csv(SAIDA / "anos_deezer.csv", index=False, encoding="utf-8-sig")
    mb = SAIDA / "anos_musicas.csv"
    df["ano_musicbrainz"] = pd.read_csv(mb)["ano"].values if mb.exists() else None
    # Prioridade ao MusicBrainz (data do primeiro lançamento); Deezer só quando falta.
    df["ano"] = df["ano_musicbrainz"].where(df["ano_musicbrainz"].notna(), df["ano_deezer"])
    ambos = df.dropna(subset=["ano_deezer", "ano_musicbrainz"])
    if len(ambos):
        dif = ambos["ano_deezer"] - ambos["ano_musicbrainz"]
        mesma_decada = (ambos["ano_deezer"] // 10 == ambos["ano_musicbrainz"] // 10).mean()
        pd.DataFrame([{"musicas_com_as_duas_fontes": len(ambos), "mesmo_ano": (dif == 0).mean(),
                       "mesma_decada": mesma_decada, "diferenca_mediana_anos": dif.median(),
                       "deezer_posterior": (dif > 0).mean()}]).to_csv(
            SAIDA / "concordancia_deezer_musicbrainz.csv", index=False, encoding="utf-8-sig")
    df["fonte_ano"] = [
        "ambas" if pd.notna(d) and pd.notna(m) else "Deezer" if pd.notna(d) else "MusicBrainz" if pd.notna(m) else ""
        for d, m in zip(df["ano_deezer"], df["ano_musicbrainz"])]
    df.to_csv(SAIDA / "anos_musicas_final.csv", index=False, encoding="utf-8-sig")
    print(f"Músicas com ano: {df['ano'].notna().sum()} de {len(df)}; "
          f"Deezer {df['ano_deezer'].notna().sum()}, MusicBrainz {df['ano_musicbrainz'].notna().sum()}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    consolidar() if "--consolidar" in sys.argv else main()
