"""Classifica cada intérprete do corpus por formação (solo, dupla, grupo) e sexo.

Categorias: solo masculino, solo feminino, dupla masculina, dupla feminina,
dupla mista, grupo masculino, grupo feminino, grupo misto e não identificado.

Fontes, em ordem de prioridade:
  1. Wikidata (interpretes_wikidata.csv): tipo (pessoa ou grupo), sexo da pessoa,
     integrantes e o sexo de cada um, indicação de dupla (Q9212979) e descrição
     ("dupla", "duo", "girl group", "boy band"...);
  2. MusicBrainz (artistas_musicbrainz.csv): tipo, sexo e integrantes;
  3. nome do intérprete: o primeiro nome é procurado na lista dos 1.000 nomes
     femininos e 1.000 masculinos mais frequentes do Censo 2022 do IBGE; nomes com
     " e " ou "&" (por exemplo, "Zezé Di Camargo e Luciano") são tratados como
     dupla ou grupo, e cada parte é classificada pelo primeiro nome.

Regras de composição de duplas e grupos: a formação é masculina (feminina) se todos
os integrantes de sexo conhecido são homens (mulheres) e é mista se há os dois
sexos. Exige-se que pelo menos metade dos integrantes listados tenha sexo conhecido
e, para grupos, pelo menos dois integrantes listados, porque o Wikidata e o
MusicBrainz às vezes registram só o vocalista.

Saídas (metadados_musicbrainz/):
  classificacao_interpretes.csv          uma linha por intérprete, com as evidências
  resumo_classificacao_interpretes.csv   intérpretes e músicas por categoria
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "metadados_musicbrainz"
CORPUS = Path(r"D:\Downloads\preprocessamento_unificado\merged_df_pmi.csv")
IBGE = Path(r"C:\ufrgs\vies-genero-letras-brasileiras\3_alvos\saidas\1000_nomes_femininos_1000_masculinos_ibge.csv")

TIPOS_GRUPO = {"Group", "Orchestra", "Choir"}
SEXO = {"male": "M", "female": "F"}


def sem_acento(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(t).lower()) if unicodedata.category(c) != "Mn")


def carregar_ibge():
    """Nome -> sexo. Um nome nas duas listas (por exemplo, João, registrado também para
    19.735 mulheres) fica com o sexo que tem pelo menos 90% dos registros; senão, é ambíguo."""
    d = pd.read_csv(IBGE, encoding="utf-8-sig", dtype={"frequencia_ibge": float, "nome": str})
    d["nome"] = d["nome"].map(sem_acento)
    t = d.pivot_table(index="nome", columns="genero", values="frequencia_ibge", aggfunc="sum").fillna(0)
    prop_f = t["feminino"] / (t["feminino"] + t["masculino"])
    return set(prop_f[prop_f >= 0.9].index), set(prop_f[prop_f <= 0.1].index)


FEM_IBGE, MASC_IBGE = carregar_ibge()
# Prefixos que não são o primeiro nome: "MC Livinho", "Dona Ivone Lara", "Padre Marcelo"...
PREFIXOS_M = {"mc", "dj", "padre", "frei", "pastor", "seu", "mestre", "irmao", "tio", "cabo", "sargento"}
PREFIXOS_F = {"dona", "irma", "tia", "madre", "pastora"}


def sexo_pelo_nome(nome: str):
    p = re.findall(r"[a-z]+", sem_acento(nome))
    if not p:
        return None
    if p[0] in PREFIXOS_F:
        return "F"
    if p[0] in PREFIXOS_M and len(p) > 1:
        p = p[1:]
    if p[0] in MASC_IBGE:
        return "M"
    if p[0] in FEM_IBGE:
        return "F"
    return None


def partes_do_nome(nome: str):
    return [p.strip() for p in re.split(r"\s+e\s+|\s*&\s*", nome) if p.strip()]


def composicao(masc: int, fem: int, listados: int):
    conhecidos = masc + fem
    if listados == 0 or conhecidos < listados / 2 or conhecidos == 0:
        return None
    if masc and fem:
        return "misto"
    return "M" if masc else "F"


def rotulo(formacao: str, sexo):
    if formacao == "solo":
        return {"M": "solo masculino", "F": "solo feminino"}.get(sexo, "não identificado")
    if sexo is None:
        return "não identificado"
    if formacao == "dupla":
        return {"M": "dupla masculina", "F": "dupla feminina", "misto": "dupla mista"}[sexo]
    return {"M": "grupo masculino", "F": "grupo feminino", "misto": "grupo misto"}[sexo]


def inteiro(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def classificar_um(nome: str, wd: dict | None, mb: dict | None) -> dict:
    ev = []
    fontes = [("Wikidata", wd), ("MusicBrainz", mb)]
    fontes = [(n, r) for n, r in fontes if r and r.get("encontrado") == "True"]
    tipo = None
    for n, r in fontes:
        t = r.get("tipo")
        if t == "Person" or t in TIPOS_GRUPO:
            tipo = "pessoa" if t == "Person" else "grupo"
            ev.append(f"tipo={t} ({n})")
            break
    partes = partes_do_nome(nome)
    descricao = sem_acento((wd or {}).get("descricao") or "")

    if tipo == "pessoa":
        for n, r in fontes:
            s = SEXO.get(r.get("genero") or "")
            if s:
                return {"formacao": "solo", "sexo": s, "fonte": n, "evidencia": "; ".join(ev + [f"sexo={s} ({n})"])}
        s = sexo_pelo_nome(nome)
        return {"formacao": "solo", "sexo": s, "fonte": "nome IBGE" if s else "não identificado",
                "evidencia": "; ".join(ev + [f"primeiro nome={s}"])}

    if tipo == "grupo":
        dupla = (wd or {}).get("dupla_wikidata") == "True" or bool(re.search(r"\b(dupla|duo)\b", descricao))
        melhor = None   # fonte com mais integrantes listados
        for n, r in fontes:
            listados = inteiro(r.get("n_integrantes"))
            if listados and (melhor is None or listados > melhor[1]):
                melhor = (n, listados, inteiro(r.get("integrantes_masc")), inteiro(r.get("integrantes_fem")))
        # Dois integrantes listados só indicam dupla se o nome também tem duas partes
        # ("Tonico e Tinoco"); bandas como Aviões do Forró têm só parte dos membros listada.
        if melhor and melhor[1] == 2 and len(partes) == 2:
            dupla = True
        formacao = "dupla" if dupla else "grupo"
        if melhor and melhor[1] >= 2:
            # dupla: os dois sexos precisam ser conhecidos
            s = composicao(melhor[2], melhor[3], melhor[1]) if not dupla or melhor[2] + melhor[3] >= 2 else None
            if s:
                return {"formacao": formacao, "sexo": s, "fonte": melhor[0],
                        "evidencia": "; ".join(ev + [f"integrantes={melhor[1]} M={melhor[2]} F={melhor[3]} ({melhor[0]})"])}
        desc = (wd or {}).get("composicao_pela_descricao")
        if desc in ("M", "F"):
            return {"formacao": formacao, "sexo": desc, "fonte": "Wikidata (descrição)",
                    "evidencia": "; ".join(ev + [f"descrição: {descricao}"])}
        if len(partes) >= 2:
            sexos = [sexo_pelo_nome(p) for p in partes]
            s = composicao(sexos.count("M"), sexos.count("F"), len(sexos))
            f = "dupla" if len(partes) == 2 else "grupo"
            return {"formacao": f, "sexo": s, "fonte": "nome IBGE" if s else "não identificado",
                    "evidencia": "; ".join(ev + [f"partes do nome={partes} sexos={sexos}"])}
        return {"formacao": formacao, "sexo": None, "fonte": "não identificado",
                "evidencia": "; ".join(ev + ["sem integrantes suficientes"])}

    # Sem registro nas bases: só o nome.
    if len(partes) >= 2:
        sexos = [sexo_pelo_nome(p) for p in partes]
        if all(sexos):
            s = composicao(sexos.count("M"), sexos.count("F"), len(sexos))
            return {"formacao": "dupla" if len(partes) == 2 else "grupo", "sexo": s, "fonte": "nome IBGE",
                    "evidencia": f"partes do nome={partes} sexos={sexos}"}
        return {"formacao": "dupla" if len(partes) == 2 else "grupo", "sexo": None,
                "fonte": "não identificado", "evidencia": f"partes do nome={partes} sexos={sexos}"}
    s = sexo_pelo_nome(nome)
    return {"formacao": "solo", "sexo": s, "fonte": "nome IBGE" if s else "não identificado",
            "evidencia": f"primeiro nome={s}"}


def main():
    corpus = pd.read_csv(CORPUS, usecols=["Artista"], dtype=str, encoding="utf-8-sig")
    musicas = corpus["Artista"].value_counts()
    wd = pd.read_csv(SAIDA / "interpretes_wikidata.csv", dtype=str, encoding="utf-8-sig").set_index("artista_corpus")
    mb = pd.read_csv(SAIDA / "artistas_musicbrainz.csv", dtype=str, encoding="utf-8-sig").set_index("artista_corpus")
    wd = wd[~wd.index.duplicated()].where(wd.notna(), None)
    mb = mb[~mb.index.duplicated()].where(mb.notna(), None)
    linhas = []
    for nome, n in musicas.items():
        r = classificar_um(nome, wd.loc[nome].to_dict() if nome in wd.index else None,
                           mb.loc[nome].to_dict() if nome in mb.index else None)
        r.update({"artista_corpus": nome, "musicas": int(n), "categoria": rotulo(r["formacao"], r["sexo"])})
        if r["categoria"] == "não identificado":
            r["sexo"] = None
        linhas.append(r)
    out = pd.DataFrame(linhas)[["artista_corpus", "musicas", "categoria", "formacao", "sexo", "fonte", "evidencia"]]
    out.to_csv(SAIDA / "classificacao_interpretes.csv", index=False, encoding="utf-8-sig")
    ordem = ["solo masculino", "solo feminino", "dupla masculina", "dupla feminina", "dupla mista",
             "grupo masculino", "grupo feminino", "grupo misto", "não identificado"]
    resumo = out.groupby("categoria").agg(interpretes=("artista_corpus", "size"), musicas=("musicas", "sum"))
    resumo = resumo.reindex(ordem).fillna(0).astype(int)
    resumo["pct_musicas"] = (100 * resumo.musicas / resumo.musicas.sum()).round(1)
    resumo.to_csv(SAIDA / "resumo_classificacao_interpretes.csv", encoding="utf-8-sig")
    print(resumo.to_string())
    print(out.groupby("fonte").musicas.agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
