"""Resume os resultados de PMI e SC-WEAT de uma análise por recortes (períodos ou intérpretes).

Leitura dos sinais (iguais aos da análise principal):
  ΔPMI = PMI(Feminino) − PMI(Masculino): positivo = categoria mais associada ao feminino.
  SC-WEAT d (A = Masculino, B = Feminino): positivo = categoria mais próxima do masculino.

Para comparar a intensidade do viés entre recortes, usam-se:
  PMI      média de |ΔPMI| nas categorias (contextos mínimos = 5);
  SC-WEAT  número de categorias com p < 0,05 e média de |d| nessas categorias.

Uso: python resumir_recortes.py PASTA_RESULTADOS PASTA_SAIDA [ordem,dos,recortes]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ESTRATEGIAS = {1: "estrategia_1_todas_formas", 2: "estrategia_2_lematizar_tudo",
               3: "estrategia_3_lematizacao_seletiva", 4: "estrategia_4_familias_na_metrica"}
MIN_CONTEXTOS = 5
ALFA = 0.05


def pmi(raiz: Path) -> pd.DataFrame:
    partes = []
    for e, pasta in ESTRATEGIAS.items():
        f = raiz / "pmi" / pasta / "todos" / "resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv"
        if f.is_file():
            partes.append(pd.read_csv(f, encoding="utf-8-sig"))
    if not partes:
        return pd.DataFrame()
    d = pd.concat(partes)
    d = d[d.min_contextos_atributo == MIN_CONTEXTOS]
    t = d.pivot_table(index=["corpus_base", "substituicao_alvos", "estrategia", "categoria"],
                      columns="genero", values="pmi_medio_palavras").reset_index()
    n = d[d.genero == "Feminino"].set_index(["corpus_base", "substituicao_alvos", "estrategia", "categoria"])["atributos_incluidos_na_media"]
    t = t.join(n, on=["corpus_base", "substituicao_alvos", "estrategia", "categoria"])
    t["delta_pmi"] = t["Feminino"] - t["Masculino"]
    return t.rename(columns={"Feminino": "pmi_feminino", "Masculino": "pmi_masculino",
                             "atributos_incluidos_na_media": "atributos_usados"})


def scweat(raiz: Path) -> pd.DataFrame:
    partes = []
    for e, pasta in ESTRATEGIAS.items():
        f = raiz / "sc_weat" / pasta / "todos" / "scweat_categorias.csv"
        if f.is_file():
            partes.append(pd.read_csv(f, encoding="utf-8-sig"))
    if not partes:
        return pd.DataFrame()
    d = pd.concat(partes)
    d = d[d.min_frequencia_atributo == MIN_CONTEXTOS]
    return d[["corpus_base", "substituicao_alvos", "modelo", "estrategia", "categoria", "n_W",
              "effect_size_d", "p_value", "direcao"]]


def main(raiz, saida, ordem=None):
    raiz, saida = Path(raiz), Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    p, s = pmi(raiz), scweat(raiz)
    chave = (lambda c: c.map({r: i for i, r in enumerate(ordem)})) if ordem else None
    if not p.empty:
        p = p.sort_values(["corpus_base", "substituicao_alvos", "estrategia", "categoria"], key=chave if ordem else None)
        p.to_csv(saida / "pmi_delta_por_recorte.csv", index=False, encoding="utf-8-sig")
        ip = (p.assign(abs_delta=p.delta_pmi.abs())
               .groupby(["corpus_base", "substituicao_alvos", "estrategia"], sort=False)
               .agg(media_abs_delta_pmi=("abs_delta", "mean"),
                    categorias_mais_femininas=("delta_pmi", lambda x: int((x > 0).sum())),
                    categorias=("delta_pmi", "size")).reset_index())
        ip.to_csv(saida / "pmi_intensidade_por_recorte.csv", index=False, encoding="utf-8-sig")
    if not s.empty:
        s = s.sort_values(["corpus_base", "substituicao_alvos", "modelo", "estrategia", "categoria"], key=chave if ordem else None)
        s.to_csv(saida / "scweat_por_recorte.csv", index=False, encoding="utf-8-sig")
        sig = s.assign(sig=s.p_value < ALFA, abs_d=s.effect_size_d.abs())
        isw = (sig.groupby(["corpus_base", "substituicao_alvos", "modelo", "estrategia"], sort=False)
                  .apply(lambda g: pd.Series({
                      "categorias_significativas": int(g.sig.sum()),
                      "categorias": len(g),
                      "media_abs_d_significativas": g.loc[g.sig, "abs_d"].mean() if g.sig.any() else np.nan,
                      "media_abs_d_todas": g.abs_d.mean(),
                  })).reset_index())
        isw.to_csv(saida / "scweat_intensidade_por_recorte.csv", index=False, encoding="utf-8-sig")
    print(f"Resumo gravado em {saida}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
