# -*- coding: utf-8 -*-
"""Coleta, no MusicBrainz, o tipo/gênero dos intérpretes e o ano de lançamento das músicas.

Para cada artista do corpus limpo (111.910 músicas, 3.448 artistas):
  1. Busca o artista no MusicBrainz e aceita o resultado quando o nome (ou um alias)
     coincide com o do corpus após normalização, ou quando o escore da busca é 100.
  2. Pessoa: usa o gênero informado (masculino/feminino).
     Grupo: consulta os integrantes ("member of band") e o gênero de cada um.
  3. Lista todas as gravações do artista (100 por página) com a data do primeiro
     lançamento e associa cada música do corpus pelo título normalizado; o ano da música
     é o menor ano entre as gravações com o mesmo título (evita reedições e coletâneas).

Política de uso do MusicBrainz: no máximo 1 requisição por segundo e User-Agent identificado.
O progresso é salvo a cada artista (retomável): basta executar de novo.

Entrada: D:\\Downloads\\preprocessamento_unificado\\merged_df_pmi.csv
Saídas (pasta metadados_musicbrainz/):
  artistas_musicbrainz.jsonl   respostas brutas por artista (checkpoint)
  artistas_musicbrainz.csv     um registro por artista
  anos_musicas.csv             um registro por música do corpus com o ano encontrado
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

PASTA = Path(__file__).resolve().parent
CORPUS = Path(r"D:\Downloads\preprocessamento_unificado\merged_df_pmi.csv")
SAIDA = PASTA / "metadados_musicbrainz"
SAIDA.mkdir(exist_ok=True)
CHECKPOINT = SAIDA / "artistas_musicbrainz.jsonl"
# Gravações listadas depois, para artistas coletados com --so-artistas.
CHECKPOINT_GRAVACOES = SAIDA / "gravacoes_complemento.jsonl"
API = "https://musicbrainz.org/ws/2/"
UA = "vies-genero-letras-brasileiras/1.0 (pesquisa academica PPGC/UFRGS)"
INTERVALO = 1.5          # segundos entre requisições (com 1,1 s o servidor devolvia 503 com frequência)
MAX_PAGINAS = 20         # até 2.000 gravações por artista
# --so-artistas: coleta apenas tipo/gênero/integrantes (o ano vem do Deezer).
# Na execução da dissertação, os 264 artistas com mais músicas tiveram também as
# gravações percorridas; os demais foram coletados com --so-artistas.
SO_ARTISTAS = "--so-artistas" in sys.argv
_ultima = [0.0]


def norm(t):
    t = unicodedata.normalize("NFD", str(t).lower().replace("&", " e "))
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def norm_titulo(t):
    t = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", str(t))          # (ao vivo), [remix]
    t = re.split(r"\s+-\s+", t)[0]                             # "Título - Ao Vivo"
    return norm(t)


class FalhaConsulta(RuntimeError):
    """A consulta não pôde ser feita (servidor indisponível). O artista não é gravado
    no checkpoint e será tentado de novo, em vez de ficar registrado como não encontrado."""


def get(caminho, tentativas=30):
    falhas_servidor = 0
    while True:
        espera = INTERVALO - (time.time() - _ultima[0])
        if espera > 0:
            time.sleep(espera)
        _ultima[0] = time.time()
        try:
            with urlopen(Request(API + caminho, headers={"User-Agent": UA, "Accept": "application/json"}), timeout=60) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code == 404:
                return None
            falhas_servidor += 1                                # 503 = limite de taxa / sobrecarga
            if falhas_servidor >= tentativas:
                raise FalhaConsulta(f"HTTP {e.code} em {caminho}")
            time.sleep(min(60, 2 + 2 * falhas_servidor))
        except (URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError):
            # Sem internet: espera a conexão voltar, sem limite de tentativas.
            print("  [sem conexão] nova tentativa em 30 s", flush=True)
            time.sleep(30)


def buscar_artista(nome):
    """Tenta o nome como está e, em duplas, com "&" no lugar de " e "."""
    alvo = norm(nome)
    variantes = [nome] + ([re.sub(r"\s+e\s+", " & ", nome)] if re.search(r"\s+e\s+", nome) else [])
    melhor = None
    for v in variantes:
        for campo in ("artist",):          # o campo "artist" já pesquisa os aliases
            consulta = quote(campo + ':"' + v + '"')
            d = get(f"artist/?query={consulta}&fmt=json&limit=5")
            for a in (d or {}).get("artists", []):
                nomes = [a.get("name", "")] + [x.get("name", "") for x in a.get("aliases", []) or []]
                if alvo in {norm(n) for n in nomes}:
                    return a
                if melhor is None and a.get("score", 0) >= 100:
                    melhor = a
    return melhor


def integrantes(mbid):
    d = get(f"artist/{mbid}?inc=artist-rels&fmt=json")
    if not d:
        return []
    membros = {}
    for r in d.get("relations", []):
        if r.get("type") == "member of band" and r.get("direction") == "backward":
            membros[r["artist"]["id"]] = r["artist"]["name"]
    saida = []
    for mid, nome in membros.items():
        m = get(f"artist/{mid}?fmt=json")
        saida.append({"nome": nome, "tipo": (m or {}).get("type"), "genero": (m or {}).get("gender")})
    return saida


def gravacoes(mbid):
    anos, offset, total = {}, 0, None
    for _ in range(MAX_PAGINAS):
        d = get(f"recording?artist={mbid}&fmt=json&limit=100&offset={offset}")
        if not d:
            break
        total = d.get("recording-count", 0)
        for r in d.get("recordings", []):
            data = r.get("first-release-date") or ""
            if re.match(r"^\d{4}", data):
                t = norm_titulo(r.get("title", ""))
                ano = int(data[:4])
                if t and 1900 <= ano <= 2026:
                    anos[t] = min(ano, anos.get(t, 9999))
        offset += 100
        if offset >= total:
            break
    return anos, total


def main():
    df = pd.read_csv(CORPUS, usecols=["Nome da Música", "Artista", "Gênero Musical"], dtype=str).fillna("")
    artistas = df["Artista"].value_counts().index.tolist()     # mais frequentes primeiro
    feitos = set()
    if CHECKPOINT.exists():
        for linha in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            feitos.add(json.loads(linha)["artista_corpus"])
    print(f"{len(artistas)} artistas; {len(feitos)} já coletados.", flush=True)
    inicio = time.time()
    with CHECKPOINT.open("a", encoding="utf-8") as f:
        for i, nome in enumerate(artistas, 1):
            if nome in feitos or not nome.strip():
                continue
            try:
                reg = coletar_artista(nome)
            except FalhaConsulta as e:
                print(f"  [adiado] {nome}: {e}", flush=True)
                continue
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                h = (time.time() - inicio) / 3600
                print(f"{i}/{len(artistas)} artistas ({h:.2f} h)", flush=True)
    consolidar(df)


def coletar_artista(nome):
    a = buscar_artista(nome)
    reg = {"artista_corpus": nome, "encontrado": bool(a)}
    if a:
        reg.update({"mbid": a["id"], "nome_mb": a.get("name"), "tipo": a.get("type"),
                    "genero": a.get("gender"), "pais": a.get("country"), "score": a.get("score"),
                    "inicio": (a.get("life-span") or {}).get("begin")})
        if a.get("type") in ("Group", "Orchestra", "Choir"):
            reg["integrantes"] = integrantes(a["id"])
        if not SO_ARTISTAS:
            anos, total = gravacoes(a["id"])
            reg["gravacoes_total"] = total
            reg["anos_por_titulo"] = anos
    return reg


def refazer_nao_encontrados():
    """Consulta de novo os artistas registrados como não encontrados: antes desta versão,
    uma falha do servidor (503 repetido) ou da conexão também era registrada assim.
    Um novo registro só é acrescentado se o artista for encontrado; na consolidação,
    vale o último registro de cada artista."""
    regs = [json.loads(l) for l in CHECKPOINT.read_text(encoding="utf-8").splitlines()]
    ultimo = {r["artista_corpus"]: r for r in regs}
    feitos = set()
    marca = SAIDA / "refeitos_nao_encontrados.txt"
    if marca.exists():
        feitos = set(marca.read_text(encoding="utf-8").splitlines())
    pendentes = [n for n, r in ultimo.items() if not r["encontrado"] and n not in feitos and n.strip()]
    print(f"Não encontrados a consultar de novo: {len(pendentes)}", flush=True)
    inicio, achados = time.time(), 0
    with CHECKPOINT.open("a", encoding="utf-8") as f, marca.open("a", encoding="utf-8") as m:
        for i, nome in enumerate(pendentes, 1):
            try:
                reg = coletar_artista(nome)
            except FalhaConsulta as e:
                print(f"  [adiado] {nome}: {e}", flush=True)
                continue
            if reg["encontrado"]:
                achados += 1
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
                f.flush()
            m.write(nome + "\n")
            m.flush()
            if i % 25 == 0:
                print(f"refeitos {i}/{len(pendentes)}; encontrados agora {achados} "
                      f"({(time.time() - inicio) / 3600:.2f} h)", flush=True)
    consolidar()


def consolidar(df=None):
    if df is None:
        df = pd.read_csv(CORPUS, usecols=["Nome da Música", "Artista", "Gênero Musical"], dtype=str).fillna("")
    regs = [json.loads(l) for l in CHECKPOINT.read_text(encoding="utf-8").splitlines()]
    regs = list({r["artista_corpus"]: r for r in regs}.values())   # vale o último registro
    complemento = {}
    if CHECKPOINT_GRAVACOES.exists():
        for l in CHECKPOINT_GRAVACOES.read_text(encoding="utf-8").splitlines():
            g = json.loads(l)
            complemento[g["artista_corpus"]] = g.get("anos_por_titulo", {})
    linhas, anos = [], {}
    for r in regs:
        anos[r["artista_corpus"]] = r.get("anos_por_titulo", {}) or complemento.get(r["artista_corpus"], {})
        integ = r.get("integrantes") or []
        linhas.append({
            "artista_corpus": r["artista_corpus"], "encontrado": r["encontrado"], "mbid": r.get("mbid"),
            "nome_mb": r.get("nome_mb"), "tipo": r.get("tipo"), "genero": r.get("genero"), "pais": r.get("pais"),
            "score": r.get("score"), "inicio_carreira": r.get("inicio"),
            "n_integrantes": len(integ),
            "integrantes_masc": sum(1 for m in integ if (m.get("genero") or "").lower() == "male"),
            "integrantes_fem": sum(1 for m in integ if (m.get("genero") or "").lower() == "female"),
            "integrantes": "; ".join(f"{m['nome']} ({m.get('genero') or '?'})" for m in integ),
            "gravacoes_total": r.get("gravacoes_total"),
        })
    pd.DataFrame(linhas).to_csv(SAIDA / "artistas_musicbrainz.csv", index=False, encoding="utf-8-sig")
    df = df.copy()
    df["titulo_norm"] = df["Nome da Música"].map(norm_titulo)
    df["ano"] = [anos.get(a, {}).get(t) for a, t in zip(df["Artista"], df["titulo_norm"])]
    df[["Nome da Música", "Artista", "Gênero Musical", "ano"]].to_csv(
        SAIDA / "anos_musicas.csv", index=False, encoding="utf-8-sig")
    print(f"Artistas: {len(linhas)}; encontrados: {sum(l['encontrado'] for l in linhas)}; "
          f"músicas com ano: {df['ano'].notna().sum()} de {len(df)}", flush=True)


def completar_gravacoes():
    """Lista as gravações dos artistas encontrados que foram coletados com --so-artistas."""
    feitos = set()
    if CHECKPOINT_GRAVACOES.exists():
        feitos = {json.loads(l)["artista_corpus"]
                  for l in CHECKPOINT_GRAVACOES.read_text(encoding="utf-8").splitlines()}
    pendentes = [r for r in map(json.loads, CHECKPOINT.read_text(encoding="utf-8").splitlines())
                 if r.get("mbid") and "anos_por_titulo" not in r and r["artista_corpus"] not in feitos]
    print(f"Gravações a listar: {len(pendentes)} artistas; {len(feitos)} já listados.", flush=True)
    inicio = time.time()
    with CHECKPOINT_GRAVACOES.open("a", encoding="utf-8") as f:
        for i, r in enumerate(pendentes, 1):
            try:
                anos, total = gravacoes(r["mbid"])
            except FalhaConsulta as e:
                print(f"  [adiado] {r['artista_corpus']}: {e}", flush=True)
                continue
            f.write(json.dumps({"artista_corpus": r["artista_corpus"], "mbid": r["mbid"],
                                "gravacoes_total": total, "anos_por_titulo": anos},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                h = (time.time() - inicio) / 3600
                print(f"gravações {i}/{len(pendentes)} artistas ({h:.2f} h)", flush=True)
    consolidar()


if __name__ == "__main__":
    if "--consolidar" in sys.argv:
        consolidar()
    elif "--completar-gravacoes" in sys.argv:
        completar_gravacoes()
    elif "--refazer-nao-encontrados" in sys.argv:
        refazer_nao_encontrados()
    else:
        main()
