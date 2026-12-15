# -*- coding: utf-8 -*-
"""Coleta, no Wikidata, o tipo (pessoa/grupo), o gênero e os integrantes dos intérpretes.

Complementa a coleta do MusicBrainz (coletar_metadados_musicbrainz.py), cujo servidor
estava sobrecarregado durante a coleta (respostas 503 "global"/"search-shed").

Para cada artista do corpus:
  1. Uma consulta SPARQL por lote de 150 artistas devolve os itens cujo rótulo ou alias
     (pt/en) coincide exatamente com grafias prováveis do nome (iniciais maiúsculas,
     "e"/"&", siglas como MC e DJ); aceitam-se apenas candidatos cuja descrição indica
     atividade musical (cantor/a, banda, dupla, grupo, músico/a, compositor/a, rapper...)
     ou cujo item é instância de grupo musical/dupla.
  2. Pessoa (P31 = Q5): gênero em P21 (masculino/feminino; mulher trans → feminino,
     homem trans → masculino).
  3. Grupo: integrantes em P527 ("tem parte") e nos itens com P463 ("membro de")
     apontando para o grupo, e o gênero (P21) de cada integrante; quando não há
     integrantes, a descrição pode indicar a composição ("girl group", "grupo feminino");
     dupla quando P31 = dupla musical (Q9212979) ou quando há exatamente 2 integrantes.

Saídas (pasta metadados_musicbrainz/): interpretes_wikidata.jsonl (checkpoint) e
interpretes_wikidata.csv.
"""
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coletar_metadados_musicbrainz import CORPUS, SAIDA, norm

API = "https://www.wikidata.org/w/api.php"
UA = "vies-genero-letras-brasileiras/1.0 (pesquisa academica)"
CHECKPOINT = SAIDA / "interpretes_wikidata.jsonl"
SPARQL = "https://query.wikidata.org/sparql"
INTERVALO = 0.12          # ~8 requisições/s no total, divididas entre 4 threads
_ultima = [0.0]
_trava = threading.Lock()
FEM_DESCR = re.compile(r"girl group|grupo (vocal )?feminino|banda feminina|dupla feminina|trio feminino|cantoras", re.I)
MASC_DESCR = re.compile(r"boy band|boyband|grupo (vocal )?masculino|banda masculina|dupla masculina|trio masculino", re.I)

MASC = {"Q6581097", "Q2449503"}      # masculino; homem trans
FEM = {"Q6581072", "Q1052281"}       # feminino; mulher trans
DUPLA = {"Q9212979"}
GRUPOS = {"Q215380", "Q9212979", "Q2088357", "Q5741069", "Q641066", "Q56816954", "Q105543609",
          "Q281643", "Q4438121", "Q1218115"}
DESCR_MUSICA = re.compile(r"cantor|singer|music|músic|banda|band\b|dupla|duo\b|grupo|group|"
                          r"compositor|composer|rapper|mc\b|sambista|violonista|guitarr|pianista|"
                          r"sanfoneir|acordeon|forr|sertanej|pagode|funk|samba|vocalist|artist", re.I)


def esperar_vez():
    with _trava:
        espera = INTERVALO - (time.time() - _ultima[0])
        if espera > 0:
            time.sleep(espera)
        _ultima[0] = time.time()


def get(params, tentativas=6, url=API):
    params = {**params, "format": "json"}
    for k in range(tentativas):
        esperar_vez()
        try:
            with urlopen(Request(url + "?" + urlencode(params), headers={"User-Agent": UA}), timeout=60) as r:
                return json.load(r)
        except (HTTPError, URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            time.sleep(2 + 3 * k)
    return None


def entidades(ids):
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 50):
        d = get({"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                 "props": "claims|labels", "languages": "pt|en"})
        out.update((d or {}).get("entities", {}))
    return out


def valores(ent, prop):
    vs = []
    for c in ent.get("claims", {}).get(prop, []):
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(v, dict) and "id" in v:
            vs.append(v["id"])
    return vs


def genero(ent):
    g = set(valores(ent, "P21"))
    return "male" if g & MASC else "female" if g & FEM else None


def membros_reversos(qid):
    """Integrantes que declaram P463 (membro de) apontando para o grupo."""
    d = get({"query": f"SELECT ?m WHERE {{ ?m wdt:P463 wd:{qid} . ?m wdt:P31 wd:Q5 }}"}, url=SPARQL)
    try:
        return [b["m"]["value"].rsplit("/", 1)[1] for b in d["results"]["bindings"]]
    except (TypeError, KeyError):
        return []


def norm_rotulo(t):
    return norm(re.sub(r"\([^)]*\)", " ", str(t)))


MINUSCULAS = {"e", "de", "da", "do", "das", "dos", "di", "du", "o", "a", "os", "as", "em", "no", "na", "y", "and", "the", "of"}
SIGLAS = {"mc", "dj", "mpb", "ii", "iii", "iv", "bb", "rpm", "zz", "abba", "nx", "cpm", "ira"}


# Grafias do corpus que diferem do nome oficial do artista (correções indicadas pela autora).
CORRECOES_NOMES = {
    "bamda mel": ["Banda Mel", "Bamdamel", "BamdaMel"],
}


def variantes_rotulo(nome):
    """Grafias prováveis do rótulo no Wikidata (rótulos diferenciam maiúsculas)."""
    extras = CORRECOES_NOMES.get(nome, [])
    pal = nome.split()
    def cap(w, i):
        if w in SIGLAS: return w.upper()
        if i > 0 and w in MINUSCULAS: return w
        return w[:1].upper() + w[1:]
    pt = " ".join(cap(w, i) for i, w in enumerate(pal))
    vs = {nome, nome.title(), pt, pt.replace(" e ", " & "), pt.replace(" & ", " e "), nome.upper(), *extras}
    return {v for v in vs if v}


def sparql(q):
    for k in range(5):
        esperar_vez()
        try:
            req = Request(SPARQL, data=urlencode({"query": q, "format": "json"}).encode(),
                          headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
            with urlopen(req, timeout=180) as r:
                return json.load(r)["results"]["bindings"]
        except (HTTPError, URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError):
            time.sleep(5 + 10 * k)
    return None


def qid(uri):
    return uri.rsplit("/", 1)[1]


def candidatos_sparql(nomes):
    """Itens cujo rótulo ou alias (pt/en/mul) coincide exatamente com uma grafia provável."""
    lit, mapa = [], {}
    for n in nomes:
        for v in variantes_rotulo(n):
            for lg in ("pt", "en", "mul"):
                lit.append(json.dumps(v, ensure_ascii=False) + "@" + lg)
            mapa[v] = n
    b = sparql("SELECT ?l ?item ?d WHERE { VALUES ?l { " + " ".join(lit) + " } "
               "?item rdfs:label|skos:altLabel ?l . "
               "OPTIONAL { ?item schema:description ?d FILTER(lang(?d) = 'pt') } }")
    if b is None:
        return None
    out = {n: [] for n in nomes}
    for x in b:
        n = mapa.get(x["l"]["value"])
        q = qid(x["item"]["value"])
        if n and q not in [c for c, _ in out[n]]:
            out[n].append((q, x.get("d", {}).get("value", "")))
    return out


def propriedades_sparql(qids):
    """P31 e P21 dos candidatos e integrantes (P527 ou P463 reverso) com o gênero de cada um."""
    vals = " ".join("wd:" + q for q in qids)
    info = {q: {"p31": set(), "p21": set(), "membros": {}} for q in qids}
    b = sparql("SELECT ?item ?p31 ?g WHERE { VALUES ?item { " + vals + " } "
               "OPTIONAL { ?item wdt:P31 ?p31 } OPTIONAL { ?item wdt:P21 ?g } }")
    m = sparql("SELECT ?item ?m ?ml ?mg WHERE { VALUES ?item { " + vals + " } "
               "{ ?item wdt:P527 ?m } UNION { ?m wdt:P463 ?item } ?m wdt:P31 wd:Q5 . "
               "OPTIONAL { ?m wdt:P21 ?mg } "
               "OPTIONAL { ?m rdfs:label ?ml FILTER(lang(?ml) = 'pt') } }")
    if b is None or m is None:
        return None
    for x in b:
        i = info[qid(x["item"]["value"])]
        if "p31" in x: i["p31"].add(qid(x["p31"]["value"]))
        if "g" in x: i["p21"].add(qid(x["g"]["value"]))
    for x in m:
        i = info[qid(x["item"]["value"])]
        mq = qid(x["m"]["value"])
        reg = i["membros"].setdefault(mq, {"nome": x.get("ml", {}).get("value", mq), "p21": set()})
        if "mg" in x: reg["p21"].add(qid(x["mg"]["value"]))
    return info


def gen(p21):
    return "male" if p21 & MASC else "female" if p21 & FEM else None


def buscar(nome, cands, info):
    # Candidatos brasileiros primeiro (ex.: evita grupo japonês "Melon" quando há homônimo brasileiro)
    cands = sorted(cands, key=lambda c: "brasil" not in (c[1] or "").lower())
    for q, descr in cands:
        e = info.get(q)
        if not e:
            continue
        musical = bool(DESCR_MUSICA.search(descr or ""))
        if "Q5" in e["p31"]:
            if musical:
                return {"qid": q, "descricao": descr, "tipo": "Person", "genero": gen(e["p21"])}
            continue
        if e["p31"] & GRUPOS or (musical and e["membros"]):
            integ = [{"nome": v["nome"], "genero": gen(v["p21"])} for v in e["membros"].values()]
            comp = "F" if FEM_DESCR.search(descr or "") else "M" if MASC_DESCR.search(descr or "") else None
            return {"qid": q, "descricao": descr, "tipo": "Group", "dupla_wikidata": bool(e["p31"] & DUPLA),
                    "composicao_pela_descricao": comp, "integrantes": integ}
    return None


def main():
    artistas = pd.read_csv(CORPUS, usecols=["Artista"], dtype=str).fillna("")["Artista"].value_counts().index.tolist()
    feitos = set()
    if CHECKPOINT.exists():
        for l in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            try:
                feitos.add(json.loads(l)["artista_corpus"])
            except json.JSONDecodeError:
                pass
    print(f"{len(artistas)} artistas; {len(feitos)} já coletados.", flush=True)
    inicio = time.time()
    faltam = [a for a in artistas if a not in feitos and a.strip()]

    LOTE = 150
    with CHECKPOINT.open("a", encoding="utf-8") as f:
        for j in range(0, len(faltam), LOTE):
            lote = faltam[j:j + LOTE]
            cands = candidatos_sparql(lote)
            qids = sorted({q for n in lote for q, _ in (cands or {}).get(n, [])})
            info = propriedades_sparql(qids) if qids else {}
            if cands is None or info is None:
                print(f"[AVISO] consulta em lote falhou ({j}); lote adiado para a próxima execução", flush=True)
                continue
            for n in lote:
                r = buscar(n, cands[n], info)
                f.write(json.dumps({"artista_corpus": n, "encontrado": bool(r), **(r or {})}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(j + LOTE, len(faltam))}/{len(faltam)} ({(time.time() - inicio) / 60:.1f} min)", flush=True)
    consolidar()


def consolidar():
    linhas = []
    for l in CHECKPOINT.read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        integ = r.get("integrantes") or []
        linhas.append({
            "artista_corpus": r["artista_corpus"], "encontrado": r["encontrado"], "qid": r.get("qid"),
            "descricao": r.get("descricao"), "tipo": r.get("tipo"), "genero": r.get("genero"),
            "dupla_wikidata": r.get("dupla_wikidata"),
            "composicao_pela_descricao": r.get("composicao_pela_descricao"), "n_integrantes": len(integ),
            "integrantes_masc": sum(1 for m in integ if m.get("genero") == "male"),
            "integrantes_fem": sum(1 for m in integ if m.get("genero") == "female"),
            "integrantes": "; ".join(f"{m['nome']} ({m.get('genero') or '?'})" for m in integ),
        })
    df = pd.DataFrame(linhas)
    df.to_csv(SAIDA / "interpretes_wikidata.csv", index=False, encoding="utf-8-sig")
    print(f"Wikidata: {len(df)} artistas; encontrados {df['encontrado'].sum()}; "
          f"pessoas com gênero {((df['tipo'] == 'Person') & df['genero'].notna()).sum()}; "
          f"grupos com integrantes {(df['n_integrantes'] > 0).sum()}", flush=True)


if __name__ == "__main__":
    consolidar() if "--consolidar" in sys.argv else main()
