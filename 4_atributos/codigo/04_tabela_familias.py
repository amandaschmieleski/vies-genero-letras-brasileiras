"""Gera a tabela de famílias de atributos usada pelas estratégias 1 a 4.

Substitui o lema do spaCy na identificação de atributos. O spaCy
pt_core_news_sm erra lemas de adjetivos ("lindo" -> "lir", "safada" ->
"safar", "lindona" -> "lindonar") e une verbos a adjetivos ("bocou" -> boca,
"corou" -> corado). Aqui, cada forma do corpus é ligada a um atributo por
regras morfológicas explícitas, de forma TOTALMENTE AUTOMÁTICA. O CSV
gerado é o registro auditável das decisões: a coluna `acao` diz o que entra
(manter) e o que sai (descartar), e `motivo` explica a regra aplicada.

Colunas de unidade por estratégia:
  E1 (todas as formas)    : a própria forma.
  E2 (lematizar tudo)     : unidade_E2, flexões e derivações -> atributo-base.
  E3 (lematização seletiva): unidade_E3, flexões -> forma-base; diminutivos,
                             aumentativos e superlativos ficam separados.
  E4 (famílias na métrica): familia_E4 = unidade_E3 (mesmas famílias da E3).

Uso:
    python gerar_tabela_familias.py
    python gerar_tabela_familias.py --cache CAMINHO.json.gz --saida tabela.csv

Se a tabela de saída já existir, as decisões manuais (acao, motivo,
unidade_E2, unidade_E3, familia_E4) de cada (forma, categoria) são
PRESERVADAS; só linhas novas recebem a sugestão automática.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PASTA = Path(__file__).resolve().parent
SCRIPT_PRINCIPAL = PASTA / "PMI_SCWEAT_E1_E4.py"
CACHE_PADRAO = Path(r"D:\Downloads\04_dezembro_V34_PMI_SCWEAT\sc_weat"
                    r"\_cache_corpus_tokenizado\merged_df__sem_substituicao.json.gz")
SAIDA_PADRAO = PASTA / "tabela_familias_atributos.csv"

PADRAO_TOKEN = re.compile(r'"raw_key":"([^"]*)","lemma_key":"([^"]*)"')
MIN_FREQ_INFINITIVO = 5
DECISOES_MANUAIS = ("acao", "motivo", "unidade_E2", "unidade_E3", "familia_E4")


def chave(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", texto)


def carregar_script_principal():
    spec = importlib.util.spec_from_file_location("pmi_scweat", SCRIPT_PRINCIPAL)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def ler_vocabulario(cache: Path) -> tuple[Counter, dict[str, Counter]]:
    """Lê o cache em fluxo: frequência de cada forma e lemas em contexto."""
    freq = Counter()
    lemas = defaultdict(Counter)
    resto = ""
    with gzip.open(cache, "rt", encoding="utf-8") as arquivo:
        while True:
            bloco = arquivo.read(1 << 22)
            if not bloco:
                break
            texto = resto + bloco
            corte = texto.rfind("}")
            processar, resto = texto[:corte + 1], texto[corte + 1:]
            for raw_key, lemma_key in PADRAO_TOKEN.findall(processar):
                freq[raw_key] += 1
                lemas[raw_key][lemma_key] += 1
    return freq, lemas


# ----------------------------------------------------------------------
# Regras morfológicas (chaves sem acento)
# ----------------------------------------------------------------------
def radical_derivacao(r: str) -> str:
    """fraco -> fraqu-, amigo -> amigu- (ortografia antes de -inho/-ão)."""
    if r.endswith("c"):
        return r[:-1] + "qu"
    if r.endswith("g"):
        return r[:-1] + "gu"
    return r


def eh_verbo(a: str, conjugacoes: set[str]) -> bool:
    """Infinitivo com pelo menos duas conjugações típicas no corpus."""
    if len(a) < 4 or not re.search(r"[aei]r$", a):
        return False
    radical = a[:-2]
    tipicas = [f for f in conjugacoes
               if f.startswith(radical) and re.search(r"(ando|endo|indo|ou|eu|iu)$", f)]
    return len(tipicas) >= 2


def flexoes_nominais(a: str) -> tuple[set[str], set[str]]:
    """Retorna (mesmo gênero: singular/plural, gênero oposto)."""
    if a.endswith("ao"):
        r = a[:-2]
        return {a, r + "aos", r + "oes", r + "aes"}, {r + "ona", r + "onas"}
    if a.endswith(("o", "a")):
        r, v = a[:-1], a[-1]
        outra = "a" if v == "o" else "o"
        mesmo = {a, a + "s"}
        oposto = {r + outra, r + outra + "s"}
        if r.endswith("u"):  # nu / nua
            (mesmo if v == "o" else oposto).update({r, r + "s"})
        return mesmo, oposto
    if a.endswith("l"):
        return {a, a[:-1] + "is"}, set()
    if a.endswith("m"):
        return {a, a[:-1] + "ns"}, set()
    if a.endswith("or"):
        return {a, a + "es"}, {a + "a", a + "as"}
    if a.endswith(("r", "z", "s")):
        return {a, a + "es"}, set()
    return {a, a + "s"}, set()


def derivacoes(a: str) -> dict[str, tuple[str, set[str]]]:
    """tipo -> (rótulo masculino singular, formas)."""
    if a.endswith("ao"):
        r = a[:-2]
    elif a.endswith(("o", "a", "e")):
        r = a[:-1]
    elif a.endswith("l"):
        r = a[:-1] if a.endswith("vel") else a
    else:
        r = a
    rd = radical_derivacao(r)
    sufixos = lambda base, m, f: {base + m, base + f, base + m + "s", base + f + "s"}
    dim = sufixos(rd, "inho", "inha") | sufixos(a, "zinho", "zinha")
    aum = {rd + "ao", rd + "aos", rd + "oes", rd + "ona", rd + "onas",
           a + "zao", a + "zona", a + "zoes", a + "zonas"}
    sup = sufixos(rd, "issimo", "issima")
    if a.endswith("vel"):
        sup |= sufixos(a[:-3] + "bil", "issimo", "issima")
    return {
        "diminutivo": (rd + "inho", dim),
        "aumentativo": (rd + "ao", aum),
        "superlativo": (rd + "issimo", sup),
    }


def lema_dominante(forma: str, lemas: dict[str, Counter]) -> str:
    cont = lemas.get(forma)
    return cont.most_common(1)[0][0] if cont else ""


# ----------------------------------------------------------------------
def gerar(cache: Path, saida: Path) -> pd.DataFrame:
    modulo = carregar_script_principal()
    print(f"Lendo vocabulário de {cache} ...", flush=True)
    freq, lemas = ler_vocabulario(cache)
    print(f"  {len(freq):,} formas distintas, {sum(freq.values()):,} tokens", flush=True)

    alvos = set()
    for nome in ("merged_df__sem_substituicao", "merged_df__com_substituicao"):
        for palavras in modulo.alvos_para_corpus(nome).values():
            alvos.update(chave(w) for w in palavras)

    # Índice: lema em contexto -> formas (para conjugações verbais).
    formas_por_lema = defaultdict(set)
    for forma, cont in lemas.items():
        formas_por_lema[cont.most_common(1)[0][0]].add(forma)

    linhas = []
    for categoria, palavras in modulo.ATRIBUTOS.items():
        for original in palavras:
            a = chave(original)
            origem = modulo.ORIGEM_ATRIBUTOS[categoria][original]
            base = dict(categoria=categoria, atributo_original=original, origem=origem)

            def adicionar(forma, tipo, unidade_e3, acao, motivo):
                linhas.append({**base, "forma": forma, "tipo": tipo,
                               "rotulo_atributo": a, "unidade_E3": unidade_e3,
                               "acao": acao, "motivo": motivo})

            adicionar(a, "base", a, "manter", "atributo da lista")
            conjugacoes = formas_por_lema.get(a, set()) - {a}
            if eh_verbo(a, conjugacoes):
                for forma in sorted(conjugacoes):
                    if not freq[forma]:
                        continue
                    if forma.startswith(a[:-2]):
                        adicionar(forma, "flexao_verbal", a, "manter",
                                  "lema do spaCy em contexto = infinitivo")
                    else:
                        adicionar(forma, "flexao_verbal", a, "descartar",
                                  "lema do spaCy = infinitivo, mas não começa pelo radical")
                continue

            mesmo, oposto = flexoes_nominais(a)
            familia = mesmo | oposto
            for forma in sorted(mesmo - {a}):
                if freq[forma]:
                    adicionar(forma, "flexao", a, "manter", "plural regular")
            # Gênero oposto: só entra com evidência do spaCy em contexto
            # (lema = outra forma da família). Substantivos (boca/boco,
            # olho/olha) e particípios (safada/safar) vão para revisão.
            decisao_singular = {}
            for forma in sorted(oposto, key=len):
                if not freq[forma]:
                    continue
                lema = lema_dominante(forma, lemas)
                singular = forma[:-1] if forma.endswith("s") else None
                verbo_real = (lema.endswith("r") and lema not in familia
                              and freq[lema] >= MIN_FREQ_INFINITIVO)
                participio = bool(re.search(r"[ai]d[ao]s?$", forma))
                if lema in familia and lema != forma:
                    acao, motivo = "manter", f"gênero oposto; lema em contexto '{lema}'"
                elif singular in decisao_singular:
                    acao = decisao_singular[singular]
                    motivo = f"plural do gênero oposto; segue '{singular}'"
                elif verbo_real and not participio:
                    # olha (olhar), grita (gritar), sabia (saber): verbo, não flexão.
                    acao, motivo = "descartar", f"forma verbal de '{lema}' (infinitivo atestado no corpus)"
                elif verbo_real:
                    acao, motivo = "manter", f"particípio/adjetivo; spaCy sugeriu '{lema}'"
                else:
                    # lindar, gordar, nojentar: lema inventado pelo spaCy.
                    acao, motivo = "manter", f"gênero oposto; lema do spaCy '{lema}' não existe no corpus"
                decisao_singular[forma] = acao
                adicionar(forma, "flexao", a, acao, motivo)
            for tipo, (rotulo, formas) in derivacoes(a).items():
                for forma in sorted(formas - familia):
                    if freq[forma]:
                        adicionar(forma, tipo, rotulo, "manter", f"regra de {tipo}")

    df = pd.DataFrame(linhas)
    df["frequencia_corpus"] = df["forma"].map(freq).fillna(0).astype(int)
    df["lema_spacy_contexto"] = df["forma"].map(lambda f: lema_dominante(f, lemas))

    # Uma linha por (forma, categoria): prefere base > flexão > derivação.
    prioridade = {"base": 0, "flexao": 1, "flexao_verbal": 1,
                  "diminutivo": 2, "aumentativo": 2, "superlativo": 2}
    df["_p"] = df["tipo"].map(prioridade)
    df = df.sort_values(["categoria", "forma", "_p", "atributo_original"])

    # Raiz da família na mesma categoria: se o próprio atributo é derivação de
    # outro (pretinho de preto), a E2 junta tudo no atributo mais curto.
    raiz = {}
    derivadas = df[df["tipo"].isin(["diminutivo", "aumentativo", "superlativo"])]
    bases = df[df["tipo"] == "base"].set_index(["categoria", "forma"])["rotulo_atributo"]
    for categoria, forma, rotulo in derivadas[["categoria", "forma", "rotulo_atributo"]].itertuples(index=False):
        # Só une atributos quando um deles é derivação do outro (pretinho de preto).
        if (categoria, forma) in bases.index:
            raiz[(categoria, bases[(categoria, forma)])] = rotulo
    mudou = True
    while mudou:
        mudou = False
        for k, v in list(raiz.items()):
            alvo = raiz.get((k[0], v), v)
            if alvo != v:
                raiz[k], mudou = alvo, True

    df = df.drop_duplicates(["categoria", "forma"], keep="first").drop(columns="_p")
    df["unidade_E2"] = [raiz.get((c, r), r) for c, r in zip(df["categoria"], df["rotulo_atributo"])]
    df["familia_E4"] = df["unidade_E3"]

    # Forma em várias categorias ou que é alvo: revisão obrigatória.
    em_categorias = df.groupby("forma")["categoria"].nunique()
    multi = df["forma"].map(em_categorias) > 1
    ambigua = multi & (df["tipo"] != "base") & (df["acao"] == "manter")
    df.loc[ambigua, "acao"] = "descartar"
    df.loc[ambigua, "motivo"] += "; forma derivada presente em mais de uma categoria"
    eh_alvo = df["forma"].isin(alvos)
    df.loc[eh_alvo, "acao"] = "descartar"
    df.loc[eh_alvo, "motivo"] += "; forma também é alvo"

    colunas = ["categoria", "atributo_original", "origem", "forma", "tipo",
               "frequencia_corpus", "lema_spacy_contexto", "unidade_E2",
               "unidade_E3", "familia_E4", "acao", "motivo", "rotulo_atributo"]
    df = df[colunas].sort_values(["categoria", "unidade_E2", "tipo", "forma"]).reset_index(drop=True)

    if saida.exists():
        anterior = pd.read_csv(saida, encoding="utf-8-sig", dtype=str)
        anterior = anterior.set_index(["forma", "categoria"])
        preservadas = 0
        for i, linha in df.iterrows():
            k = (linha["forma"], linha["categoria"])
            if k in anterior.index:
                for col in DECISOES_MANUAIS:
                    df.at[i, col] = anterior.at[k, col]
                preservadas += 1
        print(f"  Decisões manuais preservadas: {preservadas} linhas", flush=True)

    df.to_csv(saida, index=False, encoding="utf-8-sig")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", type=Path, default=CACHE_PADRAO)
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    args = parser.parse_args()
    df = gerar(args.cache, args.saida)
    print(f"\nTabela salva em {args.saida}")
    print(df.groupby(["tipo", "acao"]).size().unstack(fill_value=0).to_string())
    print("\nAtributos da lista:", (df["tipo"] == "base").sum())


if __name__ == "__main__":
    sys.exit(main())
