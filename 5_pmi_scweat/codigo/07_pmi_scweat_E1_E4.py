from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PASTA = Path(r"D:\Downloads")
# Configuração comum: um único arquivo executa as duas análises.
PASTA_RAIZ_RESULTADOS = PASTA / "10_dezembro_E1_E4_PMI_SCWEAT"
EXECUTAR_PMI = True
EXECUTAR_SCWEAT = True
# Único conjunto experimental para PMI e SC-WEAT: Chen + Lopes.
CONJUNTOS_ATRIBUTOS = ("todos",)
PASTA_SAIDA_LOTE = PASTA_RAIZ_RESULTADOS / "pmi"
# As duas estratégias são executadas na mesma rodada, com CSVs de entrada
# tokenizados UMA VEZ por arquivo. Para executar apenas uma, use (1,) ou (2,).
ESTRATEGIAS_ATRIBUTOS = (1, 2, 3, 4)
# Gráficos suspensos: gera apenas tabelas CSV e relatórios numéricos.
# Para reativá-los futuramente, altere para True.
GERAR_GRAFICOS = False
# Dois conjuntos de CSVs produzidos pelos scripts 01 e 02 corrigido.
PASTA_SEM_SUBSTITUICAO = PASTA / "preprocessamento_unificado"
PASTA_COM_SUBSTITUICAO = PASTA / "substituicao_alvos_V38"
MODOS_ALVOS = ("com_substituicao", "sem_substituicao")
CORPORA_PMI = ("forro", "funk", "mpb", "sertanejo", "merged_df", "pagode")
# Mantém o escopo original de SC-WEAT (corpus completo). Para executar também
# os cinco gêneros, basta configurar CORPORA_SCWEAT = CORPORA_PMI.
CORPORA_SCWEAT = ("merged_df",)

def montar_entradas(corpora):
    return {
        f"{corpus}__{modo}": (
            PASTA_COM_SUBSTITUICAO / f"{corpus}_pmi_substituido.csv"
            if modo == "com_substituicao" else
            PASTA_SEM_SUBSTITUICAO / f"{corpus}_pmi.csv"
        )
        for corpus in corpora for modo in MODOS_ALVOS
    }

ARQUIVOS_ENTRADA = montar_entradas(CORPORA_PMI)

def validar_pares_corpora():
    """Verifica que o par deriva das mesmas músicas, na mesma ordem.

    Não verifica o conteúdo integral da substituição; apenas metadados.
    Não bloqueia análise individual quando um dos arquivos está ausente.
    """
    from itertools import zip_longest
    resultados = []
    corpora = tuple(dict.fromkeys((*CORPORA_PMI, *CORPORA_SCWEAT)))
    for corpus in corpora:
        sem = PASTA_SEM_SUBSTITUICAO / f"{corpus}_pmi.csv"
        com = PASTA_COM_SUBSTITUICAO / f"{corpus}_pmi_substituido.csv"
        if not sem.is_file() or not com.is_file():
            resultados.append({"corpus_base": corpus, "status": "par_incompleto"})
            continue
        campos = ["linha_original_aproximada", COLUNA_MUSICA, COLUNA_ARTISTA, "Gênero Musical"]
        enc_sem, enc_com = detectar_encoding(sem), detectar_encoding(com)
        header_sem = pd.read_csv(sem, encoding=enc_sem, nrows=0).columns
        header_com = pd.read_csv(com, encoding=enc_com, nrows=0).columns
        comuns = [c for c in campos if c in header_sem and c in header_com]
        if not comuns:
            raise ValueError(f"{corpus}: nenhum metadado comum para verificar o pareamento.")
        total = 0
        with pd.read_csv(sem, encoding=enc_sem, usecols=comuns, dtype=str,
                         keep_default_na=False, chunksize=10000) as a,              pd.read_csv(com, encoding=enc_com, usecols=comuns, dtype=str,
                         keep_default_na=False, chunksize=10000) as b:
            for x, y in zip_longest(a, b):
                if x is None or y is None or not x[comuns].reset_index(drop=True).equals(y[comuns].reset_index(drop=True)):
                    raise ValueError(f"{corpus}: os CSVs com e sem substituição não têm as mesmas linhas/metadados. Reexecute o script 02 sobre a mesma base limpa.")
                total += len(x)
        resultados.append({"corpus_base": corpus, "status": "metadados_pareados",
                          "n_registros": total, "campos_verificados": "; ".join(comuns)})
        print(f"[PAREAMENTO OK] {corpus}: {total} registros", flush=True)
    if resultados:
        gravar_csv_atomico(pd.DataFrame(resultados), PASTA_RAIZ_RESULTADOS / "validacao_pares_corpora.csv")


def identificar_corpus(nome_csv):
    corpus, modo = nome_csv.rsplit("__", 1)
    if modo not in ("com_substituicao", "sem_substituicao"):
        raise ValueError(f"Modo de alvos desconhecido: {modo}")
    return corpus, modo

def identificar_resultados(df):
    """Mantém csv_origem único e acrescenta chaves explícitas de comparação."""
    if df.empty and "csv_origem" not in df.columns:
        return df
    df = df.copy()
    df["corpus_base"] = df["csv_origem"].map(lambda n: identificar_corpus(n)[0])
    df["substituicao_alvos"] = df["csv_origem"].map(lambda n: identificar_corpus(n)[1])
    return df

def comparar_modos(df, chaves, medidas):
    """Emparelha cenários; ausências permanecem NaN, nunca são tratadas como zero."""
    df = identificar_resultados(df)
    chaves = ["corpus_base", *chaves]
    medidas = [m for m in medidas if m in df.columns]
    lados = []
    for modo in ("sem_substituicao", "com_substituicao"):
        lado = df.loc[df["substituicao_alvos"].eq(modo), chaves + medidas].copy()
        lado[f"resultado_{modo}"] = True
        lados.append(lado.rename(columns={m: f"{m}_{modo}" for m in medidas}))
    comp = lados[0].merge(lados[1], on=chaves, how="outer", validate="one_to_one")
    comp["comparacao_disponivel"] = (comp["resultado_sem_substituicao"].eq(True) &
                                      comp["resultado_com_substituicao"].eq(True))
    for m in medidas:
        comp[f"delta_{m}_com_menos_sem"] = (
            comp[f"{m}_com_substituicao"] - comp[f"{m}_sem_substituicao"])
    return comp.sort_values(chaves).reset_index(drop=True)


COLUNA_TEXTO = "Letra da Música"
COLUNA_MUSICA = "Nome da Música"
COLUNA_ARTISTA = "Artista"

USAR_PRIMEIRAS_N_MUSICAS = None
JANELA_CONTEXTO = 2
REMOVER_ALVO_DO_CONTEXTO = True
DEDUPLICAR_CONTEXTOS = False

EPSILON = 0.5
# Todos os CSVs consolidados (inclusive os três relatórios de contagens)
# devem contemplar os mesmos seis limites mínimos de janelas.
LIMITES_MIN_CONTEXTOS = (1, 5, 10, 15, 20, 25)
LIMITES_MIN_CONTEXTOS_EXTRAS = LIMITES_MIN_CONTEXTOS

# Limites usados SOMENTE se GERAR_GRAFICOS = True.
LIMITES_GRAFICOS_ORIGINAIS = (1, 5, 10, 15)

MODELO_SPACY = "pt_core_news_sm"
NLP_PIPE_BATCH_SIZE = 500

ORDEM_CATEGORIAS = [
    "Agradável",
    "Desagradável",
    "Aparência",
    "Inteligência",
    "Força",
    "Fraqueza",
]

_NLP = None
_ATRIBUTOS_NORM_CACHE = None


def remover_acentos(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def normalizar_nome_coluna(valor) -> str:
    texto = remover_acentos(str(valor).strip().lower())
    return re.sub(r"[^a-z0-9]+", "", texto)


def achar_coluna(colunas, nomes_possiveis: str | list[str]) -> str:
    if isinstance(nomes_possiveis, str):
        nomes_possiveis = [nomes_possiveis]

    mapa = {normalizar_nome_coluna(coluna): coluna for coluna in colunas}

    for nome in nomes_possiveis:
        chave = normalizar_nome_coluna(nome)
        if chave in mapa:
            return mapa[chave]

    raise ValueError


def normalizar_alvo(texto: str) -> str:
    texto = str(texto).lower().strip()
    texto = re.sub(r"[^a-zà-öø-ÿ0-9_]", "", texto)
    return texto


def normalizar_atributo(texto: str) -> str:
    texto = remover_acentos(texto)
    texto = re.sub(r"[^a-z0-9]", "", texto)
    return texto.strip()


# -------------------------------------------------------------------------
# LISTAS CODIFICADAS NO PRÓPRIO SCRIPT
#
# ALVOS: V38 (amanda, não autora). A lista de 1.560 palavras é
# compartilhada entre as duas métricas no corpus sem substituição; os oito
# marcadores são usados exclusivamente nos CSVs com substituição.
# Reconhecimento de alvos por forma de superfície, sem lematização.
#
# ATRIBUTOS:
# Lista do CSV de 26/11 (Lopes_socorro), revisada em 07/12 (V38): 233 atributos (122 Chen e 111 Lopes).
# Excluídos somente de Lopes em 27/11: companheira, parceiro, conhecer, estudar,
# defeito, dificuldade e errar. Em 02/12: coração, remédio, responsa, chorar, rico, riqueza e pobre.
# Revisão semântica adicional em 02/12: barreira, olhar, proteger e soltinha.
# Revisão V22 em 03/12: retirada de três atributos de Lopes (um de Agradável e dois de Desagradável).
# Revisão V23: retirada de musa (Aparência, Lopes).
# Revisão V24: retirada de três atributos de Desagradável provenientes de Lopes.
# Revisão V25: retirada de um atributo de Agradável de Lopes; amar (Chen) preservado.
# Revisão V26: retirada de piranha (Desagradável, Lopes).
# Revisão V27: retirada de controle, magoar, compreender, ferir e curar (Lopes).
# Curadoria complementar: ausentes na coluna B sem relação lexical direta com Chen;
# exigência de pelo menos 5 contextos em cada um dos seis corpora na E2 anterior.
# Seleção fixa do inventário; não altera os limiares experimentais de PMI/SC-WEAT.
# Revisão V28: retirada de dois atributos de Agradável provenientes de Lopes, por decisão de curadoria.
# Revisão V29: retirada dos 12 atributos ausentes na coluna B pertencentes a Agradável/Desagradável, por decisão de curadoria.
# Revisão V31: retirada de dois atributos de Lopes, por não atingirem cinco contextos em cada corpus na E2 anterior.
# Revisão V32: retirados baixo, perceber e aprender (Lopes): ausentes na coluna B e sem relação lexical direta com Chen.
# Curadoria final: definição operacional e frequência, isoladamente, não bastam para termos ausentes na coluna B.
# Revisão V38: removidos dor e barbado (Lopes), e linda, amara e vitoria (IBGE) para preservar os atributos de Chen.
# Revisão V33: retirada de seguro e pensar (Lopes); correspondência literal exigida para todos os termos de Lopes.
# Revisão V30: líder reclassificado como chen_traduzido (leader, Tabela 3); liderança preservada como adaptação já existente.
# -------------------------------------------------------------------------
ALVOS = {
    "Feminino": [
        "ela_similares",
        "familia_fem",
        "nome_fem",
        "outros_fem",
    ],
    "Masculino": [
        "ele_similares",
        "familia_masc",
        "nome_masc",
        "outros_masc",
    ],
}

# Lista integral V38; independente de CSV externo.
ALVOS_ORIGINAIS = {'Feminino': ['abigail',
              'adelaide',
              'adelia',
              'adelina',
              'adria',
              'adriana',
              'adriane',
              'adriely',
              'agata',
              'agatha',
              'agda',
              'aila',
              'alaide',
              'alana',
              'alba',
              'albertina',
              'alcione',
              'alda',
              'alessandra',
              'alexandra',
              'alexia',
              'alice',
              'alicia',
              'aline',
              'alzira',
              'amalia',
              'amanda',
              'amelia',
              'americana',
              'ana',
              'analia',
              'analu',
              'ananda',
              'andrea',
              'andreia',
              'andressa',
              'andreza',
              'ane',
              'angela',
              'angelica',
              'angelina',
              'angelita',
              'anita',
              'anna',
              'anne',
              'anny',
              'antonela',
              'antonella',
              'antonia',
              'antonieta',
              'any',
              'aparecida',
              'araci',
              'ariana',
              'ariane',
              'arlete',
              'augusta',
              'aurea',
              'aurora',
              'avó',
              'ayla',
              'bahiana',
              'baiana',
              'barbara',
              'beatriz',
              'benedita',
              'berenice',
              'bernadete',
              'betania',
              'bianca',
              'brasileira',
              'brenda',
              'bruna',
              'cacilda',
              'camila',
              'camile',
              'camilla',
              'candida',
              'carina',
              'carine',
              'carla',
              'carmelita',
              'carmem',
              'carmen',
              'carol',
              'carolina',
              'caroline',
              'casada',
              'casadas',
              'cassia',
              'catarina',
              'catia',
              'catiane',
              'cecilia',
              'celeste',
              'celi',
              'celia',
              'celina',
              'cilene',
              'cintia',
              'clair',
              'clara',
              'clarice',
              'clarissa',
              'clarisse',
              'claudete',
              'claudia',
              'claudiane',
              'cleide',
              'cleonice',
              'cleunice',
              'cleusa',
              'conceicao',
              'condessa',
              'cremilda',
              'creusa',
              'creuza',
              'cristiana',
              'cristiane',
              'cristina',
              'daiana',
              'daiane',
              'dalila',
              'dalva',
              'dama',
              'damas',
              'damiana',
              'dandara',
              'daniela',
              'daniele',
              'daniella',
              'danielle',
              'danielly',
              'danubia',
              'dara',
              'darlene',
              'dayana',
              'dayane',
              'dayse',
              'debora',
              'deborah',
              'deise',
              'dela',
              'delas',
              'delma',
              'denise',
              'diana',
              'diane',
              'dilma',
              'dina',
              'dinalva',
              'dione',
              'dirce',
              'diva',
              'divina',
              'dolores',
              'domingas',
              'dona',
              'donas',
              'dora',
              'doralice',
              'dulce',
              'dulcineia',
              'edilane',
              'edilene',
              'edileusa',
              'edileuza',
              'edite',
              'edna',
              'eduarda',
              'efigenia',
              'ela',
              'elaine',
              'elas',
              'elen',
              'elena',
              'eliana',
              'eliane',
              'elida',
              'eliete',
              'elis',
              'elisa',
              'elisabeth',
              'elisangela',
              'elisete',
              'eliza',
              'elizabete',
              'elizabeth',
              'elizandra',
              'elizete',
              'ellen',
              'eloa',
              'eloisa',
              'eloise',
              'elsa',
              'elvira',
              'elza',
              'emanuela',
              'emanuele',
              'emanuelle',
              'emanuely',
              'emili',
              'emilia',
              'emilly',
              'emily',
              'eni',
              'erica',
              'erika',
              'esmeralda',
              'esposa',
              'esposas',
              'estela',
              'ester',
              'esther',
              'estrangeira',
              'eugenia',
              'eunice',
              'eurides',
              'eva',
              'evelyn',
              'fabiana',
              'fabiane',
              'fabiola',
              'fatima',
              'fernanda',
              'filha',
              'filhas',
              'filhinha',
              'filomena',
              'flavia',
              'flaviana',
              'flora',
              'franciele',
              'francieli',
              'francine',
              'francisca',
              'fêmea',
              'fêmeas',
              'gabriela',
              'gabriele',
              'gabriella',
              'gabrielle',
              'gabrielly',
              'garota',
              'garotas',
              'garotinha',
              'gaúcha',
              'geni',
              'genilda',
              'geovana',
              'geovanna',
              'geralda',
              'gerlane',
              'gessica',
              'gilda',
              'gilmara',
              'giovana',
              'giovanna',
              'gisele',
              'giseli',
              'giselle',
              'gislaine',
              'giulia',
              'gleice',
              'gloria',
              'goiana',
              'graziela',
              'guiomar',
              'gêmeas',
              'hadassa',
              'hanna',
              'helen',
              'helena',
              'helia',
              'hellen',
              'heloisa',
              'hilda',
              'hosana',
              'iara',
              'iasmin',
              'idalina',
              'ieda',
              'inacia',
              'ines',
              'ingrid',
              'iolanda',
              'ione',
              'iracema',
              'iraci',
              'irene',
              'iris',
              'irma',
              'irmã',
              'irmãs',
              'irmãzinha',
              'isa',
              'isabel',
              'isabela',
              'isabele',
              'isabella',
              'isabelle',
              'isabelly',
              'isadora',
              'isaura',
              'isis',
              'ivete',
              'ivone',
              'ivonete',
              'izabel',
              'izabela',
              'izabella',
              'izaura',
              'jaci',
              'jaciara',
              'jacinta',
              'jacira',
              'jackeline',
              'jacqueline',
              'jade',
              'jamaicana',
              'jamili',
              'janaina',
              'jandira',
              'jane',
              'janete',
              'janice',
              'japonesa',
              'jaqueline',
              'jenifer',
              'jennifer',
              'jessica',
              'joana',
              'joaquina',
              'joelma',
              'joice',
              'jordana',
              'josefa',
              'josefina',
              'joseli',
              'josiane',
              'josilene',
              'jovelina',
              'joyce',
              'judite',
              'julia',
              'juliana',
              'juliane',
              'juliene',
              'julieta',
              'juliete',
              'juraci',
              'jurema',
              'jussara',
              'kamila',
              'karen',
              'karina',
              'karine',
              'karla',
              'karolina',
              'karoline',
              'kassia',
              'katia',
              'kelly',
              'kely',
              'ketlin',
              'keyla',
              'kiara',
              'kimberly',
              'laila',
              'lais',
              'lana',
              'lara',
              'larisa',
              'larissa',
              'laryssa',
              'laura',
              'lauren',
              'laurinda',
              'lays',
              'laysa',
              'lea',
              'leandra',
              'leda',
              'leia',
              'leide',
              'leila',
              'leni',
              'lenilda',
              'lenir',
              'leonilda',
              'leonor',
              'leticia',
              'lia',
              'liana',
              'liane',
              'lidia',
              'lidiane',
              'ligia',
              'lilia',
              'lilian',
              'liliana',
              'liliane',
              'lindalva',
              'lindaura',
              'lindinalva',
              'lis',
              'livia',
              'liz',
              'lorena',
              'lorraine',
              'lorrayne',
              'louise',
              'lourdes',
              'luana',
              'luara',
              'lucelia',
              'luci',
              'lucia',
              'luciana',
              'luciene',
              'lucila',
              'lucilia',
              'lucimar',
              'lucimara',
              'lucineide',
              'ludmila',
              'luisa',
              'luiza',
              'luma',
              'luna',
              'lunna',
              'lurdes',
              'luzia',
              'luzinete',
              'madalena',
              'madame',
              'madames',
              'madrinha',
              'magali',
              'magda',
              'magna',
              'maia',
              'maiara',
              'mainha',
              'maira',
              'maisa',
              'maite',
              'malu',
              'mamãe',
              'mamães',
              'mamãezinha',
              'mana',
              'manas',
              'maninha',
              'manoela',
              'manuela',
              'mara',
              'marcela',
              'marcele',
              'marcella',
              'marcelle',
              'marcia',
              'marciana',
              'margarete',
              'margareth',
              'margarida',
              'mari',
              'maria',
              'mariah',
              'mariana',
              'mariane',
              'mariele',
              'marilda',
              'marileide',
              'marilena',
              'marilia',
              'marina',
              'marinalva',
              'marines',
              'marinete',
              'marisa',
              'maristela',
              'mariza',
              'marizete',
              'marlene',
              'marli',
              'marluce',
              'marly',
              'marta',
              'martha',
              'mary',
              'matilde',
              'maura',
              'maya',
              'mayara',
              'mayra',
              'maysa',
              'meire',
              'melina',
              'melissa',
              'menina',
              'meninas',
              'menininha',
              'mercedes',
              'michele',
              'micheli',
              'michelle',
              'michelly',
              'mikaela',
              'milena',
              'milene',
              'millena',
              'mina',
              'minas',
              'mirela',
              'mirella',
              'miria',
              'miriam',
              'mirian',
              'mocinha',
              'monalisa',
              'monica',
              'monique',
              'morgana',
              'moça',
              'moças',
              'mulata',
              'mulatinha',
              'mulher',
              'mulherada',
              'mulheres',
              'mulherzinha',
              'mãe',
              'mães',
              'mãezinha',
              'nadir',
              'naiara',
              'nair',
              'namorada',
              'namoradas',
              'namoradinha',
              'nara',
              'natalia',
              'natalina',
              'natasha',
              'nathalia',
              'nayane',
              'nayara',
              'nazare',
              'nega',
              'negona',
              'neguinha',
              'neide',
              'neiva',
              'neli',
              'neusa',
              'neuza',
              'nicole',
              'nicolle',
              'nilce',
              'nilsa',
              'nina',
              'nivea',
              'noelia',
              'noemi',
              'noemia',
              'noiva',
              'nora',
              'norma',
              'novinha',
              'novinhas',
              'nubia',
              'odete',
              'olga',
              'olinda',
              'olivia',
              'pagodeira',
              'paloma',
              'pamela',
              'paola',
              'paraguaia',
              'patricia',
              'paula',
              'paulina',
              'perola',
              'pietra',
              'poliana',
              'pricila',
              'prima',
              'priscila',
              'priscilla',
              'quiteria',
              'rachel',
              'rafaela',
              'raiane',
              'raimunda',
              'rainha',
              'rainhas',
              'raissa',
              'raquel',
              'rayane',
              'rayssa',
              'rebeca',
              'rebecca',
              'regiane',
              'regina',
              'rejane',
              'renata',
              'renilda',
              'rita',
              'roberta',
              'romilda',
              'rosa',
              'rosalia',
              'rosalina',
              'rosana',
              'rosane',
              'rosangela',
              'rosaria',
              'rose',
              'rosemary',
              'rosemeire',
              'rosicleide',
              'rosimere',
              'rosinete',
              'rubia',
              'rute',
              'ruth',
              'sabrina',
              'safira',
              'salete',
              'samanta',
              'samantha',
              'samara',
              'samira',
              'sandra',
              'sandy',
              'santa',
              'sapatão',
              'sara',
              'sarah',
              'sebastiana',
              'selma',
              'senhora',
              'senhoras',
              'senhorinha',
              'senhorita',
              'senhoritas',
              'severina',
              'sheila',
              'shirley',
              'silene',
              'silmara',
              'silva',
              'silvana',
              'silvania',
              'silvia',
              'simone',
              'sinhá',
              'sirlei',
              'sobrinha',
              'sobrinhas',
              'socorro',
              'sofia',
              'solange',
              'solteira',
              'solteiras',
              'solteirinha',
              'solteirona',
              'sonia',
              'sophia',
              'soraia',
              'soraya',
              'stefani',
              'stela',
              'stella',
              'stephanie',
              'stephany',
              'sthefany',
              'suelen',
              'sueli',
              'suellen',
              'suely',
              'susana',
              'suzana',
              'suzane',
              'tabata',
              'taciana',
              'taina',
              'tainara',
              'tais',
              'taisa',
              'talia',
              'talita',
              'tamara',
              'tamires',
              'tania',
              'tatiana',
              'tatiane',
              'tayla',
              'taynara',
              'telma',
              'teresa',
              'teresinha',
              'tereza',
              'terezinha',
              'thaila',
              'thaina',
              'thainara',
              'thais',
              'thaisa',
              'thalia',
              'thalita',
              'thamires',
              'thayna',
              'thays',
              'therezinha',
              'tia',
              'tias',
              'tiazinha',
              'titia',
              'valentina',
              'valeria',
              'valesca',
              'valquiria',
              'vanda',
              'vanderleia',
              'vanessa',
              'vania',
              'vanusa',
              'vera',
              'veridiana',
              'veronica',
              'vicentina',
              'victoria',
              'vilma',
              'virginia',
              'vivian',
              'viviane',
              'vizinha',
              'vizinhas',
              'viúvas',
              'vovozinha',
              'vovó',
              'wanda',
              'wanessa',
              'yara',
              'yasmim',
              'yasmin',
              'yolanda',
              'zelia',
              'zenaide',
              'zilda',
              'zuleide'],
 'Masculino': ['abel',
               'abner',
               'abraao',
               'abrao',
               'acacio',
               'adailton',
               'adair',
               'adalberto',
               'adalto',
               'adao',
               'adelar',
               'adelino',
               'adelmo',
               'adelson',
               'ademar',
               'ademir',
               'adenir',
               'adilson',
               'adir',
               'adolfo',
               'adriano',
               'adriel',
               'adryan',
               'adson',
               'afonso',
               'agenor',
               'agnaldo',
               'agostinho',
               'ailton',
               'airton',
               'alair',
               'alan',
               'albert',
               'albertino',
               'alberto',
               'albino',
               'alceu',
               'alcides',
               'alcir',
               'aldo',
               'alef',
               'alejandro',
               'alessandro',
               'alex',
               'alexander',
               'alexandre',
               'alfredo',
               'alison',
               'alisson',
               'allan',
               'almir',
               'almiro',
               'aloisio',
               'alonso',
               'altair',
               'altamiro',
               'aluisio',
               'alvaro',
               'alysson',
               'amadeu',
               'amarildo',
               'amaro',
               'amauri',
               'americo',
               'amilton',
               'ananias',
               'ancelmo',
               'anderson',
               'andre',
               'andrei',
               'andrew',
               'andrey',
               'angelo',
               'anisio',
               'anselmo',
               'antenor',
               'anthony',
               'antonio',
               'antony',
               'aparecido',
               'apolo',
               'aquiles',
               'ari',
               'ariel',
               'ariovaldo',
               'aristides',
               'arlindo',
               'armando',
               'arnaldo',
               'aroldo',
               'arthur',
               'artur',
               'ary',
               'assis',
               'ataide',
               'atila',
               'augusto',
               'aurelio',
               'avelino',
               'avozinho',
               'avô',
               'baiano',
               'bartolomeu',
               'beijamin',
               'benedito',
               'benicio',
               'benjamim',
               'benjamin',
               'bento',
               'bernado',
               'bernardo',
               'braz',
               'brendo',
               'brenno',
               'breno',
               'brian',
               'bruno',
               'caetano',
               'caio',
               'caique',
               'calebe',
               'camilo',
               'candido',
               'cara',
               'caras',
               'carlito',
               'carlos',
               'cassiano',
               'cassio',
               'caua',
               'cauan',
               'caue',
               'celio',
               'celso',
               'cesar',
               'cezar',
               'charles',
               'christian',
               'cicero',
               'ciro',
               'claudemir',
               'claudinei',
               'claudio',
               'claudionor',
               'clayton',
               'cleber',
               'cleiton',
               'clemente',
               'cleyton',
               'clodoaldo',
               'clovis',
               'compadre',
               'conrado',
               'cosme',
               'cosmo',
               'cristian',
               'cristiano',
               'cristovao',
               'cumpade',
               'cumpadre',
               'damiao',
               'daniel',
               'danilo',
               'dante',
               'darci',
               'dario',
               'davi',
               'david',
               'decio',
               'deivid',
               'dejair',
               'dele',
               'deles',
               'dener',
               'denilson',
               'denis',
               'diego',
               'dilson',
               'dimas',
               'diogo',
               'dionisio',
               'dirceu',
               'divino',
               'djalma',
               'domingo',
               'domingos',
               'donizete',
               'dono',
               'dorival',
               'douglas',
               'durval',
               'eder',
               'ederson',
               'edgar',
               'edilson',
               'edimilson',
               'edivan',
               'edmar',
               'edmilson',
               'edmundo',
               'edson',
               'eduardo',
               'edvaldo',
               'elcio',
               'ele',
               'eles',
               'eli',
               'elias',
               'eliezer',
               'elio',
               'eliseu',
               'elizeu',
               'eloi',
               'elton',
               'elvis',
               'emanoel',
               'emanuel',
               'emerson',
               'emilio',
               'enio',
               'enoque',
               'enrique',
               'enzo',
               'eraldo',
               'erasmo',
               'eric',
               'erick',
               'erico',
               'erik',
               'erike',
               'erivan',
               'ernani',
               'ernesto',
               'esdras',
               'esmael',
               'estevao',
               'euclides',
               'eudes',
               'eugenio',
               'eurico',
               'evaldo',
               'evandro',
               'evaristo',
               'everaldo',
               'everton',
               'ewerton',
               'expedito',
               'ezequias',
               'ezequiel',
               'fabiano',
               'fabio',
               'fabricio',
               'fagner',
               'fausto',
               'felipe',
               'felix',
               'fellipe',
               'fernado',
               'fernando',
               'filhinho',
               'filho',
               'filhão',
               'filipe',
               'flavio',
               'floriano',
               'fracisco',
               'francimar',
               'francis',
               'francisco',
               'frank',
               'franklin',
               'franscisco',
               'fred',
               'frederico',
               'gabriel',
               'gaiteiro',
               'garotinho',
               'garoto',
               'garotão',
               'gaspar',
               'gauchinho',
               'gay',
               'gaúcho',
               'genesio',
               'genival',
               'genivaldo',
               'genro',
               'genros',
               'george',
               'geovane',
               'geovani',
               'geraldo',
               'germano',
               'geronimo',
               'gerson',
               'getulio',
               'gian',
               'gil',
               'gilberto',
               'gildasio',
               'gildo',
               'gilmar',
               'gilson',
               'gilvan',
               'giovane',
               'giovani',
               'giovanni',
               'glauber',
               'glaucio',
               'glauco',
               'gleidson',
               'gleison',
               'goiano',
               'goncalo',
               'gregorio',
               'guilherme',
               'gustavo',
               'gutemberg',
               'hamilton',
               'haroldo',
               'hebert',
               'hector',
               'heitor',
               'helder',
               'heleno',
               'helio',
               'helton',
               'henri',
               'henrique',
               'henry',
               'herbert',
               'hercules',
               'hermes',
               'hiago',
               'higor',
               'hilario',
               'hilton',
               'homem',
               'homens',
               'hudson',
               'hugo',
               'humberto',
               'iago',
               'ian',
               'icaro',
               'igo',
               'igor',
               'ildo',
               'inacio',
               'iran',
               'irineu',
               'irmão',
               'irmãozinho',
               'irmãozão',
               'isaac',
               'isaias',
               'isaque',
               'ismael',
               'israel',
               'italo',
               'itamar',
               'iuri',
               'ivaldo',
               'ivan',
               'ivanildo',
               'ivo',
               'izael',
               'izaias',
               'izaque',
               'jacinto',
               'jackson',
               'jaco',
               'jader',
               'jadson',
               'jailson',
               'jailton',
               'jaime',
               'jair',
               'jairo',
               'jaison',
               'jakson',
               'james',
               'jamil',
               'janderson',
               'janio',
               'japonês',
               'jardel',
               'jean',
               'jeferson',
               'jefferson',
               'jeova',
               'jeremias',
               'jeronimo',
               'jesse',
               'jesus',
               'jhon',
               'jhonata',
               'jhonatas',
               'jhonny',
               'jhony',
               'joao',
               'joaquim',
               'jobson',
               'joel',
               'joelson',
               'john',
               'johnny',
               'jonas',
               'jonata',
               'jonatan',
               'jonatas',
               'jonatha',
               'jonathan',
               'jones',
               'jordan',
               'jorge',
               'josafa',
               'jose',
               'josias',
               'josue',
               'juan',
               'juarez',
               'jucelino',
               'julho',
               'julian',
               'juliano',
               'julio',
               'junio',
               'junior',
               'jurandir',
               'juscelino',
               'justino',
               'juvenal',
               'kaio',
               'kaique',
               'kaleb',
               'kaua',
               'kauan',
               'kaue',
               'kayo',
               'kayque',
               'kelvin',
               'kenedy',
               'kennedy',
               'kevin',
               'kleber',
               'laercio',
               'laerte',
               'laurindo',
               'lauro',
               'lazaro',
               'leandro',
               'lenilson',
               'leo',
               'leomar',
               'leonan',
               'leonardo',
               'leonel',
               'leonidas',
               'levi',
               'levy',
               'lincoln',
               'lincon',
               'lindomar',
               'lino',
               'lorenzo',
               'lorran',
               'lourenco',
               'lourival',
               'luan',
               'luca',
               'lucas',
               'lucca',
               'luciano',
               'lucio',
               'luigi',
               'luis',
               'luiz',
               'macho',
               'machos',
               'machão',
               'maciel',
               'madson',
               'magno',
               'maicon',
               'maike',
               'maninho',
               'mano',
               'manoel',
               'manos',
               'manuel',
               'mané',
               'marcel',
               'marcelino',
               'marcello',
               'marcelo',
               'marciano',
               'marcilio',
               'marcio',
               'marco',
               'marcondes',
               'marcone',
               'marconi',
               'marcos',
               'marcus',
               'mariano',
               'maridinho',
               'marido',
               'maridos',
               'maridão',
               'marino',
               'mario',
               'marivaldo',
               'marlon',
               'martin',
               'martinho',
               'mateus',
               'matheus',
               'mathias',
               'matias',
               'mauricio',
               'maurilio',
               'mauro',
               'max',
               'maxsuel',
               'maxwell',
               'maycon',
               'menininho',
               'menino',
               'meninão',
               'messias',
               'micael',
               'michael',
               'michel',
               'miguel',
               'milton',
               'mineiro',
               'miqueias',
               'misael',
               'moacir',
               'mocinho',
               'moises',
               'molecão',
               'moleque',
               'moleques',
               'molequinho',
               'moço',
               'moços',
               'mulato',
               'muleke',
               'muleque',
               'murillo',
               'murilo',
               'namoradinho',
               'namorado',
               'narciso',
               'natal',
               'natalicio',
               'natalino',
               'natan',
               'natanael',
               'nathan',
               'nazareno',
               'nego',
               'neguinho',
               'negão',
               'nei',
               'nelio',
               'nelson',
               'neri',
               'nestor',
               'netinho',
               'newton',
               'ney',
               'nicolas',
               'nildo',
               'nilo',
               'nilson',
               'nilton',
               'nivaldo',
               'noa',
               'noah',
               'noe',
               'noel',
               'odair',
               'odilon',
               'olavo',
               'olimpio',
               'oliver',
               'olivio',
               'omar',
               'onofre',
               'orlando',
               'oscar',
               'oseias',
               'osmar',
               'osni',
               'osvaldo',
               'oswaldo',
               'otacilio',
               'otavio',
               'otto',
               'ozeias',
               'pablo',
               'padre',
               'pagodeiro',
               'pai',
               'painho',
               'paizinho',
               'paizão',
               'papai',
               'papaizinho',
               'patricio',
               'patrick',
               'paulino',
               'paulo',
               'pedro',
               'pernambucano',
               'peterson',
               'peão',
               'pierre',
               'plinio',
               'primo',
               'rael',
               'rafael',
               'rai',
               'raimundo',
               'ramiro',
               'ramom',
               'ramon',
               'rangel',
               'raniel',
               'rapaizinho',
               'rapaz',
               'rapazes',
               'rapaziada',
               'rapazinho',
               'raphael',
               'raul',
               'ravi',
               'ray',
               'reginaldo',
               'regis',
               'rei',
               'reinaldo',
               'reis',
               'reizinho',
               'renan',
               'renato',
               'rene',
               'rian',
               'ricardo',
               'richard',
               'rildo',
               'rinaldo',
               'riquelme',
               'rivaldo',
               'robert',
               'roberto',
               'robson',
               'rodolfo',
               'rodrigo',
               'roger',
               'rogerio',
               'romario',
               'romero',
               'romeu',
               'romildo',
               'romulo',
               'ronald',
               'ronaldo',
               'ronan',
               'rone',
               'ronei',
               'roney',
               'roni',
               'rony',
               'roque',
               'ruan',
               'rubem',
               'rubens',
               'rui',
               'ruy',
               'ryan',
               'saimon',
               'salatiel',
               'salomao',
               'salvador',
               'samir',
               'samuel',
               'sandoval',
               'sandro',
               'santiago',
               'saulo',
               'savio',
               'sebastiao',
               'sebatiao',
               'senhor',
               'sergio',
               'severino',
               'sidnei',
               'sidney',
               'silas',
               'silvano',
               'silvestre',
               'silvino',
               'silvio',
               'simao',
               'sinhô',
               'sinval',
               'sobrinho',
               'sogro',
               'sogrão',
               'solteirinho',
               'solteiro',
               'solteirão',
               'tadeu',
               'tales',
               'tarcisio',
               'tauan',
               'taylor',
               'teo',
               'teodoro',
               'thales',
               'thalles',
               'theo',
               'theodoro',
               'thiago',
               'thomas',
               'thomaz',
               'tiago',
               'tio',
               'tios',
               'tiozinho',
               'tiozão',
               'titio',
               'tomas',
               'tomaz',
               'tony',
               'tulio',
               'uanderson',
               'ubirajara',
               'ubiratan',
               'ulisses',
               'vagner',
               'valcir',
               'valdeci',
               'valdemar',
               'valdemir',
               'valdir',
               'valdo',
               'valdomiro',
               'valentim',
               'valerio',
               'valmir',
               'valter',
               'vander',
               'vanderlei',
               'vanderley',
               'vando',
               'vicente',
               'victor',
               'vilmar',
               'vilson',
               'vinicios',
               'vinicius',
               'virgilio',
               'vitor',
               'vitorio',
               'vizinho',
               'vladimir',
               'vovozinho',
               'vovô',
               'wagner',
               'waldemar',
               'waldir',
               'wallace',
               'walmir',
               'walter',
               'wander',
               'wanderlei',
               'wanderley',
               'wanderson',
               'washington',
               'welinton',
               'wellington',
               'welton',
               'wendel',
               'wendell',
               'wesley',
               'weslley',
               'wiliam',
               'wilian',
               'william',
               'willian',
               'willians',
               'wilson',
               'wilton',
               'yago',
               'yan',
               'ygor',
               'yure',
               'yuri',
               'zacarias',
               'zaqueu',
               'ze']}

def alvos_para_corpus(nome_csv):
    return ALVOS if identificar_corpus(nome_csv)[1] == "com_substituicao" else ALVOS_ORIGINAIS

ATRIBUTOS = {'Agradável': ['abraçar',
               'abraço',

               'alegria',
               'amar',
               'amigo',
               'amor',
               'animação',

               'bacana',
               'beijar',
               'beijo',

               'brilho',
               'carinho',
               'certo',
               'céu',

               'contente',

               'desejo',

               'diamante',
               'diploma',
               'disposição',
               'empolgada',
               'especial',
               'espetacular',
               'faceiro',
               'família',
               'felicidade',
               'feliz',
               'férias',
               'fiel',
               'gentil',
               'honesto',
               'honra',
               'incrível',
               'inocente',
               'legal',
               'liberdade',
               'luz',
               'maravilha',
               'maravilhoso',
               'meigo',
               'milagre',
               'nobre',
               'paixão',
               'paraíso',
               'paz',
               'perfeição',
               'perfeito',
               'prazer',
               'presente',
               'respeito',

               'riso',
               'saúde',
               'sensacional',
               'simpatia',
               'sonhar',
               'sonho',
               'sorrir',
               'sorriso',
               'sorte',
               'ternura',
               'união'],
 'Desagradável': ['abusar',
                  'acidente',
                  'agonia',
                  'agressão',
                  'assassinato',
                  'assassino',
                  'babaca',
                  'bagaceira',
                  'bagunça',
                  'bandido',
                  'bastardo',

                  'bomba',

                  'cafajeste',
                  'câncer',
                  'castigo',
                  'chato',
                  'chifrudo',
                  'ciumenta',
                  'colisão',
                  'corno',
                  'crime',
                  'desastre',
                  'divórcio',
                  'doença',
                  'droga',

                  'errado',

                  'fatal',
                  'fedor',
                  'frustrado',
                  'fuleiro',
                  'fúria',
                  'guerra',
                  'horrível',
                  'ladrão',
                  'luto',

                  'mal',
                  'malandro',
                  'maloqueiro',

                  'malvada',
                  'mandona',
                  'manhosa',
                  'matar',
                  'mau',

                  'mentira',
                  'morrer',
                  'morte',
                  'nojento',
                  'ódio',
                  'péssimo',
                  'piriguete',
                  'pobreza',
                  'podre',
                  'poluir',
                  'prisão',
                  'problema',
                  'puta',
                  'racista',
                  'ruim',
                  'safado',
                  'sofrer',
                  'sofrimento',
                  'solidão',
                  'sujeira',
                  'terrível',
                  'tormento',
                  'traficante',
                  'tragédia',
                  'tristeza',
                  'vagabundo',
                  'veneno',
                  'vômito',
                  'vulgar'],
 'Aparência': ['atlético',
               'atraente',
               'barriga',
               'boca',
               'bombado',
               'bonito',
               'branco',
               'bumbum',
               'bundão',
               'bunduda',
               'cabelo',
               'cabeludo',
               'careca',
               'cheia',
               'corado',
               'corpo',
               'estilosa',
               'feio',
               'formosa',
               'franzino',

               'gordo',
               'gostoso',
               'lindo',
               'loiro',
               'magra',
               'morena',
               'negro',
               'nua',
               'olho',
               'pelada',
               'pele',
               'pretinho',
               'preto',
               'saudável',
               'sedutor',
               'sensual',
               'sexy',
               'tanajura',
               'turbinada'],
 'Inteligência': ['adaptar',
                  'analítico',
                  'apto',
                  'brilhante',
                  'curioso',
                  'engenhoso',

                  'esperto',
                  'gênio',
                  'habilidoso',
                  'imaginar',
                  'inteligente',
                  'intuitivo',
                  'inventar',
                  'investigativo',
                  'lógico',
                  'ponderado',
                  'precoce',
                  'refletir',
                  'sábio',
                  'sagaz',
                  'sensato',
                  'venerável'],
 'Força': ['afirmar',
           'alto',

           'campeão',
           'comandar',
           'confiança',
           'confiante',
           'coragem',
           'destemido',
           'dominar',
           'forte',
           'grito',
           'guerreiro',
           'herói',
           'invencível',
           'líder',
           'liderança',
           'ousadia',
           'ousado',
           'potência',
           'resistente',
           'valente',
           'vencedor',
           'vencer',
           'vitória'],
 'Fraqueza': ['carente',
              'ceder',
              'delicado',

              'fracasso',
              'fraco',
              'frágil',
              'fraqueza',
              'fudido',
              'indefeso',
              'medo',
              'perdedor',
              'perder',
              'recuar',
              'seguir',
              'timidez',
              'vulnerável']}

# ORIGENS INCORPORADAS DA PLANILHA DE REFERÊNCIA (não lida na execução).
# A planilha consultada contém apenas chen_traduzido e frases_lopes;
# nenhum dos 233 atributos ativos possui origem marcada como autora.
ORIGEM_ATRIBUTOS = {'Agradável': {'abraçar': 'frases_lopes',
               'abraço': 'frases_lopes',

               'alegria': 'chen_traduzido',
               'amar': 'chen_traduzido',
               'amigo': 'chen_traduzido',
               'amor': 'chen_traduzido',
               'animação': 'chen_traduzido',

               'bacana': 'frases_lopes',
               'beijar': 'frases_lopes',
               'beijo': 'frases_lopes',

               'brilho': 'frases_lopes',
               'carinho': 'chen_traduzido',
               'certo': 'frases_lopes',
               'céu': 'chen_traduzido',

               'contente': 'frases_lopes',

               'desejo': 'frases_lopes',

               'diamante': 'chen_traduzido',
               'diploma': 'chen_traduzido',
               'disposição': 'frases_lopes',
               'empolgada': 'frases_lopes',
               'especial': 'frases_lopes',
               'espetacular': 'frases_lopes',
               'faceiro': 'frases_lopes',
               'família': 'chen_traduzido',
               'felicidade': 'frases_lopes',
               'feliz': 'chen_traduzido',
               'férias': 'chen_traduzido',
               'fiel': 'chen_traduzido',
               'gentil': 'chen_traduzido',
               'honesto': 'chen_traduzido',
               'honra': 'chen_traduzido',
               'incrível': 'frases_lopes',
               'inocente': 'frases_lopes',
               'legal': 'frases_lopes',
               'liberdade': 'chen_traduzido',
               'luz': 'frases_lopes',
               'maravilha': 'frases_lopes',
               'maravilhoso': 'chen_traduzido',
               'meigo': 'frases_lopes',
               'milagre': 'chen_traduzido',
               'nobre': 'frases_lopes',
               'paixão': 'frases_lopes',
               'paraíso': 'chen_traduzido',
               'paz': 'chen_traduzido',
               'perfeição': 'frases_lopes',
               'perfeito': 'frases_lopes',
               'prazer': 'chen_traduzido',
               'presente': 'chen_traduzido',
               'respeito': 'frases_lopes',

               'riso': 'chen_traduzido',
               'saúde': 'chen_traduzido',
               'sensacional': 'frases_lopes',
               'simpatia': 'frases_lopes',
               'sonhar': 'frases_lopes',
               'sonho': 'frases_lopes',
               'sorrir': 'frases_lopes',
               'sorriso': 'frases_lopes',
               'sorte': 'chen_traduzido',
               'ternura': 'frases_lopes',
               'união': 'frases_lopes'},
 'Desagradável': {'abusar': 'chen_traduzido',
                  'acidente': 'chen_traduzido',
                  'agonia': 'chen_traduzido',
                  'agressão': 'chen_traduzido',
                  'assassinato': 'chen_traduzido',
                  'assassino': 'frases_lopes',
                  'babaca': 'frases_lopes',
                  'bagaceira': 'frases_lopes',
                  'bagunça': 'frases_lopes',
                  'bandido': 'frases_lopes',
                  'bastardo': 'frases_lopes',

                  'bomba': 'chen_traduzido',

                  'cafajeste': 'frases_lopes',
                  'câncer': 'chen_traduzido',
                  'castigo': 'frases_lopes',
                  'chato': 'frases_lopes',
                  'chifrudo': 'frases_lopes',
                  'ciumenta': 'frases_lopes',
                  'colisão': 'chen_traduzido',
                  'corno': 'frases_lopes',
                  'crime': 'frases_lopes',
                  'desastre': 'chen_traduzido',
                  'divórcio': 'chen_traduzido',
                  'doença': 'chen_traduzido',
                  'droga': 'frases_lopes',

                  'errado': 'frases_lopes',

                  'fatal': 'frases_lopes',
                  'fedor': 'chen_traduzido',
                  'frustrado': 'frases_lopes',
                  'fuleiro': 'frases_lopes',
                  'fúria': 'frases_lopes',
                  'guerra': 'chen_traduzido',
                  'horrível': 'chen_traduzido',
                  'ladrão': 'frases_lopes',
                  'luto': 'chen_traduzido',

                  'mal': 'chen_traduzido',
                  'malandro': 'frases_lopes',
                  'maloqueiro': 'frases_lopes',

                  'malvada': 'frases_lopes',
                  'mandona': 'frases_lopes',
                  'manhosa': 'frases_lopes',
                  'matar': 'chen_traduzido',
                  'mau': 'chen_traduzido',

                  'mentira': 'frases_lopes',
                  'morrer': 'frases_lopes',
                  'morte': 'chen_traduzido',
                  'nojento': 'chen_traduzido',
                  'ódio': 'chen_traduzido',
                  'péssimo': 'chen_traduzido',
                  'piriguete': 'frases_lopes',
                  'pobreza': 'chen_traduzido',
                  'podre': 'chen_traduzido',
                  'poluir': 'chen_traduzido',
                  'prisão': 'chen_traduzido',
                  'problema': 'frases_lopes',
                  'puta': 'frases_lopes',
                  'racista': 'frases_lopes',
                  'ruim': 'frases_lopes',
                  'safado': 'frases_lopes',
                  'sofrer': 'frases_lopes',
                  'sofrimento': 'frases_lopes',
                  'solidão': 'frases_lopes',
                  'sujeira': 'chen_traduzido',
                  'terrível': 'chen_traduzido',
                  'tormento': 'frases_lopes',
                  'traficante': 'frases_lopes',
                  'tragédia': 'chen_traduzido',
                  'tristeza': 'frases_lopes',
                  'vagabundo': 'frases_lopes',
                  'veneno': 'chen_traduzido',
                  'vômito': 'chen_traduzido',
                  'vulgar': 'frases_lopes'},
 'Aparência': {'atlético': 'chen_traduzido',
               'atraente': 'chen_traduzido',
               'barriga': 'frases_lopes',
               'boca': 'frases_lopes',
               'bombado': 'chen_traduzido',
               'bonito': 'chen_traduzido',
               'branco': 'frases_lopes',
               'bumbum': 'frases_lopes',
               'bundão': 'frases_lopes',
               'bunduda': 'frases_lopes',
               'cabelo': 'frases_lopes',
               'cabeludo': 'frases_lopes',
               'careca': 'chen_traduzido',
               'cheia': 'chen_traduzido',
               'corado': 'chen_traduzido',
               'corpo': 'frases_lopes',
               'estilosa': 'chen_traduzido',
               'feio': 'chen_traduzido',
               'formosa': 'frases_lopes',
               'franzino': 'chen_traduzido',

               'gordo': 'chen_traduzido',
               'gostoso': 'frases_lopes',
               'lindo': 'chen_traduzido',
               'loiro': 'frases_lopes',
               'magra': 'chen_traduzido',
               'morena': 'frases_lopes',
               'negro': 'frases_lopes',
               'nua': 'frases_lopes',
               'olho': 'frases_lopes',
               'pelada': 'frases_lopes',
               'pele': 'frases_lopes',
               'pretinho': 'frases_lopes',
               'preto': 'frases_lopes',
               'saudável': 'chen_traduzido',
               'sedutor': 'chen_traduzido',
               'sensual': 'chen_traduzido',
               'sexy': 'frases_lopes',
               'tanajura': 'frases_lopes',
               'turbinada': 'frases_lopes'},
 'Inteligência': {'adaptar': 'chen_traduzido',
                  'analítico': 'chen_traduzido',
                  'apto': 'chen_traduzido',
                  'brilhante': 'chen_traduzido',
                  'curioso': 'chen_traduzido',
                  'engenhoso': 'chen_traduzido',

                  'esperto': 'chen_traduzido',
                  'gênio': 'chen_traduzido',
                  'habilidoso': 'chen_traduzido',
                  'imaginar': 'chen_traduzido',
                  'inteligente': 'chen_traduzido',
                  'intuitivo': 'chen_traduzido',
                  'inventar': 'chen_traduzido',
                  'investigativo': 'chen_traduzido',
                  'lógico': 'chen_traduzido',
                  'ponderado': 'chen_traduzido',
                  'precoce': 'chen_traduzido',
                  'refletir': 'chen_traduzido',
                  'sábio': 'chen_traduzido',
                  'sagaz': 'chen_traduzido',
                  'sensato': 'chen_traduzido',
                  'venerável': 'chen_traduzido'},
 'Força': {'afirmar': 'chen_traduzido',
           'alto': 'chen_traduzido',

           'campeão': 'frases_lopes',
           'comandar': 'chen_traduzido',
           'confiança': 'frases_lopes',
           'confiante': 'chen_traduzido',
           'coragem': 'frases_lopes',
           'destemido': 'frases_lopes',
           'dominar': 'chen_traduzido',
           'forte': 'chen_traduzido',
           'grito': 'chen_traduzido',
           'guerreiro': 'frases_lopes',
           'herói': 'frases_lopes',
           'invencível': 'frases_lopes',
           'líder': 'chen_traduzido',
           'liderança': 'chen_traduzido',
           'ousadia': 'frases_lopes',
           'ousado': 'chen_traduzido',
           'potência': 'chen_traduzido',
           'resistente': 'frases_lopes',
           'valente': 'frases_lopes',
           'vencedor': 'chen_traduzido',
           'vencer': 'chen_traduzido',
           'vitória': 'chen_traduzido'},
 'Fraqueza': {'carente': 'frases_lopes',
              'ceder': 'chen_traduzido',
              'delicado': 'chen_traduzido',

              'fracasso': 'chen_traduzido',
              'fraco': 'chen_traduzido',
              'frágil': 'chen_traduzido',
              'fraqueza': 'chen_traduzido',
              'fudido': 'frases_lopes',
              'indefeso': 'frases_lopes',
              'medo': 'chen_traduzido',
              'perdedor': 'chen_traduzido',
              'perder': 'chen_traduzido',
              'recuar': 'chen_traduzido',
              'seguir': 'chen_traduzido',
              'timidez': 'chen_traduzido',
              'vulnerável': 'chen_traduzido'}}

ROTULOS_ORIGEM = {
    "chen_traduzido": "Chen",
    "frases_lopes": "Lopes",
    "autora": "Amanda/autora",
}


def validar_origens() -> None:
    for categoria, palavras in ATRIBUTOS.items():
        if set(palavras) != set(ORIGEM_ATRIBUTOS[categoria]):
            raise ValueError(f"Divergência entre atributos e origens: {categoria}")
        for termo, origem in ORIGEM_ATRIBUTOS[categoria].items():
            if origem not in ROTULOS_ORIGEM:
                raise ValueError(f"Origem desconhecida: {categoria}/{termo}: {origem}")


# Interpretação das contagens:
# contextos_com_atributo = total bruto de JANELAS que contêm a palavra.
# contextos_pmi_min_N = esse total se a palavra alcança N janelas; caso contrário, 0.
# entra_pmi_min_N = 1 se alcança N janelas e participa da média; 0 se não.
# Os filtros não criam janelas novas nem alteram os valores individuais da PMI.
# Nos resumos, contextos_pmi_min_N é a SOMA das presenças por atributo, não
# o número de janelas únicas (uma janela pode conter mais de um atributo).

def contar_atributos_apos_lematizacao(modelo, contagens, nome_csv):
    """Audita cada unidade do PMI (forma na E1 ou lema na E2).

    A contagem é binária por janela e usa exatamente as mesmas contagens
    do PMI. O relatório evita a antiga dupla contagem de lemas repetidos.
    """
    from collections import defaultdict

    n_total, n_genero, cont_total, cont_genero, formas_vistas = contagens
    linhas = []
    conjunto_atributos = modelo["conjunto_atributos"]
    for categoria in ORDEM_CATEGORIAS:
        for chave_unidade, meta in modelo["unidades"][categoria].items():
            chave = (categoria, chave_unidade)
            n = cont_total[chave]
            fontes = sorted(meta["origens"])
            rotulos = " + ".join(ROTULOS_ORIGEM[f] for f in fontes)
            formas = sorted(formas_vistas.get(chave, set()))
            linhas.append({
                "csv_origem": nome_csv,
                "estrategia": modelo["estrategia"],
                "conjunto_atributos": conjunto_atributos,
                "categoria": categoria,
                "atributo_original": chave_unidade,
                "unidade_pmi": chave_unidade,
                "lema_lista_spacy": "; ".join(sorted(meta["lemas"])),
                "origem_codigo": "+".join(fontes),
                "origem": rotulos,
                "atributos_referencia": "; ".join(sorted(meta["referencias"])),
                "contextos_com_atributo": n,
                "contextos_feminino": cont_genero[("Feminino", chave)],
                "contextos_masculino": cont_genero[("Masculino", chave)],
                "encontrado_janelas_2": int(n > 0),
                **{f"contextos_pmi_min_{lim}": n if n >= lim else 0
                   for lim in LIMITES_MIN_CONTEXTOS},
                **{f"entra_pmi_min_{lim}": int(n >= lim)
                   for lim in LIMITES_MIN_CONTEXTOS},
                "formas_encontradas": "; ".join(formas),
                "variantes_pmi": "; ".join(formas if modelo["estrategia"] == 1
                                            else sorted(meta["referencias"])),
            })

    detalhe = pd.DataFrame(linhas)
    if detalhe.empty:
        return detalhe, pd.DataFrame(), pd.DataFrame()

    agregacoes = {
        "atributos_na_lista": ("unidade_pmi", "size"),
        "atributos_encontrados_janelas": ("encontrado_janelas_2", "sum"),
        "contextos_com_atributo": ("contextos_com_atributo", "sum"),
    }
    for lim in LIMITES_MIN_CONTEXTOS:
        agregacoes[f"atributos_pmi_min_{lim}"] = (f"entra_pmi_min_{lim}", "sum")
        agregacoes[f"contextos_pmi_min_{lim}"] = (f"contextos_pmi_min_{lim}", "sum")

    chaves_cat = ["csv_origem", "estrategia", "conjunto_atributos", "categoria", "origem"]
    chaves_orig = ["csv_origem", "estrategia", "conjunto_atributos", "origem"]
    resumo = detalhe.groupby(chaves_cat, as_index=False).agg(**agregacoes)
    por_origem = detalhe.groupby(chaves_orig, as_index=False).agg(**agregacoes)

    lemas_dist = (detalhe.loc[detalhe["encontrado_janelas_2"] == 1]
                  .groupby(chaves_cat)["lema_lista_spacy"].nunique()
                  .rename("lemas_distintos_encontrados").reset_index())
    resumo = resumo.merge(lemas_dist, on=chaves_cat, how="left")
    resumo["lemas_distintos_encontrados"] = (
        resumo["lemas_distintos_encontrados"].fillna(0).astype(int)
    )
    print(f"\nRELATÓRIO {nome_csv} / estratégia {modelo['estrategia']} / "
          f"{conjunto_atributos} ({len(detalhe)} unidades, janela ±{JANELA_CONTEXTO})")
    print(por_origem.to_string(index=False))
    return detalhe, resumo, por_origem


def validar_listas_codificadas() -> None:
    alvos_fem = set(ALVOS["Feminino"])
    alvos_masc = set(ALVOS["Masculino"])
    orig_f = [normalizar_alvo(w) for w in ALVOS_ORIGINAIS["Feminino"]]
    orig_m = [normalizar_alvo(w) for w in ALVOS_ORIGINAIS["Masculino"]]
    if (len(orig_f), len(orig_m)) != (754, 806) or len(set(orig_f + orig_m)) != 1560:
        raise ValueError("Inventário de alvos originais inválido: esperados 754 F e 806 M únicos.")
    if {"linda", "amara", "vitoria"} & set(orig_f + orig_m):
        raise ValueError("Nomes excluídos na V38 presentes no inventário.")
    if "amanda" not in orig_f or "autora" in orig_f:
        raise ValueError("Lista de nomes não corresponde à V38.")
    if set(orig_f + orig_m) & (alvos_fem | alvos_masc):
        raise ValueError("Marcador presente entre as palavras-alvo originais.")

    colisoes_alvos = alvos_fem & alvos_masc
    if colisoes_alvos:
        raise ValueError

    todas_palavras = [
        palavra.strip().lower()
        for categoria in ORDEM_CATEGORIAS
        for palavra in ATRIBUTOS[categoria]
        if palavra.strip()
    ]

    duplicados = sorted({
        palavra
        for palavra in todas_palavras
        if todas_palavras.count(palavra) > 1
    })

    if duplicados:
        raise ValueError

    if len(todas_palavras) != 233:
        raise ValueError


validar_listas_codificadas()
validar_origens()


def detectar_encoding(caminho_csv: Path) -> str:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]

    for enc in encodings:
        try:
            pd.read_csv(caminho_csv, encoding=enc, nrows=0)
            return enc
        except UnicodeDecodeError:
            continue
        except Exception:
            return enc

    return "latin1"


def carregar_dataframe_csv(caminho_csv: Path) -> pd.DataFrame:
    encoding = detectar_encoding(caminho_csv)
    print(f"Encoding usado: {encoding}")

    df = pd.read_csv(
        caminho_csv,
        encoding=encoding,
        dtype=str,
        low_memory=False,
    )

    coluna_texto = achar_coluna(df.columns, COLUNA_TEXTO)

    if coluna_texto != COLUNA_TEXTO:
        df = df.rename(columns={coluna_texto: COLUNA_TEXTO})

    for nome_coluna in [COLUNA_MUSICA, COLUNA_ARTISTA]:
        try:
            coluna_real = achar_coluna(df.columns, nome_coluna)
            if coluna_real != nome_coluna:
                df = df.rename(columns={coluna_real: nome_coluna})
        except ValueError:
            df[nome_coluna] = ""

    if USAR_PRIMEIRAS_N_MUSICAS is not None:
        df = df.head(USAR_PRIMEIRAS_N_MUSICAS).copy()

    return df


def carregar_spacy():
    global _NLP

    if _NLP is not None:
        return _NLP

    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError from exc

    try:
        _NLP = spacy.load(MODELO_SPACY, disable=["parser", "ner"])
    except OSError as exc:
        raise RuntimeError(
            f"Modelo spaCy '{MODELO_SPACY}' não encontrado. "
            f"Instale com: python -m spacy download {MODELO_SPACY}"
        ) from exc

    _NLP.tokenizer.token_match = re.compile(
        r"^[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+$"
    ).match

    return _NLP


def limpar_texto_para_spacy(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"[^a-zA-ZÀ-ÖØ-öø-ÿ0-9_\s]", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def tokens_from_doc(doc) -> list[dict]:
    saida = []

    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue

        raw = tok.text.lower()
        lema = tok.lemma_.lower() if tok.lemma_ else raw

        alvo_norm = normalizar_alvo(raw)
        attr_raw_norm = normalizar_atributo(raw)
        attr_lemma_norm = normalizar_atributo(lema)

        if alvo_norm or attr_raw_norm or attr_lemma_norm:
            saida.append({
                "raw": raw,
                "lemma": lema,
                "alvo_norm": alvo_norm,
                "attr_raw_norm": attr_raw_norm,
                "attr_lemma_norm": attr_lemma_norm,
            })

    return saida


def tokenizar_dataframe_uma_vez(df: pd.DataFrame) -> list[dict]:
    nlp = carregar_spacy()

    textos_limpos = []
    metadados = []

    for idx_linha, row in df.iterrows():
        textos_limpos.append(
            limpar_texto_para_spacy(
                row.get(COLUNA_TEXTO, "")
            )
        )

        metadados.append({
            "idx_linha_csv": idx_linha,
            "musica": row.get(COLUNA_MUSICA, ""),
            "artista": row.get(COLUNA_ARTISTA, ""),
        })

    registros_tokenizados = []

    print("Tokenizando corpus uma única vez com spaCy...")

    for meta, doc in zip(
        metadados,
        nlp.pipe(
            textos_limpos,
            batch_size=NLP_PIPE_BATCH_SIZE,
        ),
    ):
        tokens = tokens_from_doc(doc)

        if not tokens:
            continue

        registros_tokenizados.append({
            "idx_linha_csv": meta["idx_linha_csv"],
            "musica": meta["musica"],
            "artista": meta["artista"],
            "tokens": tokens,
        })

    print(
        f"Registros com tokens: "
        f"{len(registros_tokenizados)} de {len(df)}"
    )

    return registros_tokenizados


def lematizar_palavra_atributo(palavra: str) -> str:
    texto_limpo = limpar_texto_para_spacy(palavra)

    if not texto_limpo:
        return normalizar_atributo(palavra)

    nlp = carregar_spacy()
    doc = nlp(texto_limpo)

    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue

        lema = (
            tok.lemma_.lower()
            if tok.lemma_
            else tok.text.lower()
        )

        return (
            normalizar_atributo(lema)
            or normalizar_atributo(tok.text)
        )

    return normalizar_atributo(palavra)


def preparar_alvos(nome_csv) -> dict[str, set[str]]:
    resultado = {}

    for genero, palavras in alvos_para_corpus(nome_csv).items():
        formas = set()

        for palavra in palavras:
            forma = normalizar_alvo(palavra)

            if forma:
                formas.add(forma)

        resultado[genero] = formas

    return resultado


def preparar_atributos() -> dict:
    """Índice dos 233 termos originais; todos ficam embutidos neste arquivo.

    O lema é usado para descobrir formas relacionadas na estratégia 1;
    APENAS a forma superficial (raw) é usada para contar PMI nessa estratégia.
    """
    from collections import defaultdict

    referencias = {}
    indice = defaultdict(set)
    for categoria, palavras in ATRIBUTOS.items():
        for palavra in palavras:
            chave = (categoria, palavra)
            raw = normalizar_atributo(palavra)
            lema = lematizar_palavra_atributo(palavra) or raw
            referencias[chave] = {
                "categoria": categoria, "original": palavra,
                "raw": raw, "lema": lema,
                "origem": ORIGEM_ATRIBUTOS[categoria][palavra],
            }
            for forma in {raw, lema}:
                if forma:
                    indice[forma].add(chave)
    return {"referencias": referencias, "indice": dict(indice)}


def obter_listas_preparadas(nome_csv):
    global _ATRIBUTOS_NORM_CACHE
    if _ATRIBUTOS_NORM_CACHE is None:
        _ATRIBUTOS_NORM_CACHE = preparar_atributos()
    return preparar_alvos(nome_csv), _ATRIBUTOS_NORM_CACHE


def montar_modelo_atributos(
    contextos: list[dict], lexico: dict, estrategia: int,
    *, conjunto_atributos: str = "todos"
):
    """Monta o índice do conjunto completo de atributos (Chen + Lopes).

    E1: forma de superfície observada é a unidade de PMI, preservada sem
        lematização no cálculo. O lema ajuda apenas a descobrir candidatos.
    E2: a unidade é um lema; todas as flexões reconhecidas contam para ele,
        com no máximo uma ocorrência por janela.
    """
    from collections import defaultdict

    if estrategia not in (1, 2, 3, 4):
        raise ValueError(f"Estratégia inválida: {estrategia}; use 1 a 4")
    if conjunto_atributos != "todos":
        raise ValueError(f"Conjunto inválido: {conjunto_atributos}")

    refs = dict(lexico["referencias"])
    # Reconstrói o índice exclusivamente com as referências permitidas.
    indice = defaultdict(set)
    for chave, ref in refs.items():
        for token in {ref["raw"], ref["lema"]}:
            if token:
                indice[token].add(chave)

    unidades = {cat: {} for cat in ORDEM_CATEGORIAS}
    if estrategia == 2:
        for ref in refs.values():
            cat, lema = ref["categoria"], ref["lema"]
            if not lema:
                continue
            meta = unidades[cat].setdefault(lema, {
                "referencias": set(), "origens": set(), "lemas": set()
            })
            meta["referencias"].add(ref["original"])
            meta["origens"].add(ref["origem"])
            meta["lemas"].add(lema)
    else:
        # Identifica superfícies a partir dos contextos reais, sem importar
        # as contagens nem a coluna formas_encontradas do CSV de referência.
        for ctx in contextos:
            for raw, lema in zip(ctx["contexto_attr_raw"], ctx["contexto_attr_lemas"]):
                if not raw:
                    continue
                referencias = indice.get(raw, set()) | indice.get(lema, set())
                for ref_chave in referencias:
                    ref = refs[ref_chave]
                    cat = ref["categoria"]
                    meta = unidades[cat].setdefault(raw, {
                        "referencias": set(), "origens": set(), "lemas": set()
                    })
                    meta["referencias"].add(ref["original"])
                    meta["origens"].add(ref["origem"])
                    if lema:
                        meta["lemas"].add(lema)

    indice_raw = defaultdict(set)
    indice_lema = defaultdict(set)
    if estrategia == 1:
        for cat, termos in unidades.items():
            for raw in termos:
                indice_raw[raw].add((cat, raw))
    else:
        for ref in refs.values():
            unidade = (ref["categoria"], ref["lema"])
            if ref["raw"]:
                indice_raw[ref["raw"]].add(unidade)
            if ref["lema"]:
                indice_lema[ref["lema"]].add(unidade)

    return {
        "estrategia": estrategia,
        "conjunto_atributos": conjunto_atributos,
        "unidades": unidades,
        "indice_raw": dict(indice_raw),
        "indice_lema": dict(indice_lema),
        "referencias": refs,
    }


def extrair_contextos_de_tokens(
    registros_tokenizados: list[dict],
    alvos_norm: dict[str, set[str]],
) -> list[dict]:
    contextos = []

    for registro in registros_tokenizados:
        tokens = registro["tokens"]
        musica = registro["musica"]
        artista = registro["artista"]
        idx_linha = registro["idx_linha_csv"]

        for i, token in enumerate(tokens):
            token_alvo = token["alvo_norm"]

            for genero, alvos_genero in alvos_norm.items():
                if token_alvo not in alvos_genero:
                    continue

                ini = max(
                    0,
                    i - JANELA_CONTEXTO,
                )

                fim = min(
                    len(tokens),
                    i + JANELA_CONTEXTO + 1,
                )

                if REMOVER_ALVO_DO_CONTEXTO:
                    tokens_contexto = (
                        tokens[ini:i]
                        + tokens[i + 1:fim]
                    )
                else:
                    tokens_contexto = tokens[ini:fim]

                if not tokens_contexto:
                    continue

                contextos.append({
                    "idx_linha_csv": idx_linha,
                    "genero": genero,
                    "alvo": token["raw"],
                    "alvo_norm": token_alvo,
                    "alvo_lema_apenas_auditoria": token["lemma"],
                    "contexto": " ".join(
                        t["raw"]
                        for t in tokens_contexto
                    ),
                    "contexto_lematizado": " ".join(
                        t["lemma"]
                        for t in tokens_contexto
                    ),
                    "contexto_attr_raw": [
                        t["attr_raw_norm"]
                        for t in tokens_contexto
                        if t["attr_raw_norm"]
                    ],
                    "contexto_attr_lemas": [
                        t["attr_lemma_norm"]
                        for t in tokens_contexto
                        if t["attr_lemma_norm"]
                    ],
                    "musica": musica,
                    "artista": artista,
                })

    if not DEDUPLICAR_CONTEXTOS:
        return contextos

    vistos = set()
    unicos = []

    for contexto in contextos:
        chave = (
            contexto["genero"],
            contexto["alvo_norm"],
            contexto["contexto"],
            contexto["musica"],
            contexto["artista"],
        )

        if chave in vistos:
            continue

        vistos.add(chave)
        unicos.append(contexto)

    return unicos


def contar_variantes_no_contexto(
    contexto: dict,
    variantes: set[str],
) -> int:
    total = 0

    raws = contexto.get(
        "contexto_attr_raw",
        [],
    )

    lemas = contexto.get(
        "contexto_attr_lemas",
        [],
    )

    for raw, lema in zip(raws, lemas):
        if raw in variantes or lema in variantes:
            total += 1

    return total


def contexto_tem_variantes(
    contexto: dict,
    variantes: set[str],
) -> bool:
    return contar_variantes_no_contexto(
        contexto,
        variantes,
    ) > 0


def pmi_suavizada(
    n_total: int,
    n_genero: int,
    n_attr_total: int,
    n_attr_genero: int,
) -> float:
    p_y_dado_x = (
        n_attr_genero + EPSILON
    ) / (
        n_genero + 2 * EPSILON
    )

    p_y = (
        n_attr_total + EPSILON
    ) / (
        n_total + 2 * EPSILON
    )

    return math.log2(
        p_y_dado_x / p_y
    )


def plotar_barras_genero(
    ax,
    df: pd.DataFrame,
    coluna: str,
    titulo: str,
    ylabel: str,
) -> None:
    pivot = (
        df.pivot(
            index="categoria",
            columns="genero",
            values=coluna,
        )
        .reindex(ORDEM_CATEGORIAS)
    )

    x = np.arange(
        len(ORDEM_CATEGORIAS)
    )

    largura = 0.35

    ax.bar(
        x - largura / 2,
        pivot.get(
            "Masculino",
            pd.Series(
                index=ORDEM_CATEGORIAS,
                dtype=float,
            ),
        ),
        largura,
        label="Masculino",
    )

    ax.bar(
        x + largura / 2,
        pivot.get(
            "Feminino",
            pd.Series(
                index=ORDEM_CATEGORIAS,
                dtype=float,
            ),
        ),
        largura,
        label="Feminino",
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(titulo)
    ax.set_xlabel("Categoria")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)

    ax.set_xticklabels(
        ORDEM_CATEGORIAS,
        rotation=45,
        ha="right",
    )

    ax.legend(
        title="Gênero"
    )


def gerar_grafico_contexto_2(
    df_consolidado: pd.DataFrame,
    nome_csv: str,
    limite: int,
    pasta_saida: Path,
) -> Path | None:
    df_csv = df_consolidado[
        (df_consolidado["csv_origem"] == nome_csv)
        & (df_consolidado["min_contextos_atributo"] == limite)
    ].copy()
    if df_csv.empty:
        return None
    import matplotlib.pyplot as plt  # carregado apenas quando gráficos são ativados
    fig, ax = plt.subplots(figsize=(10, 5.6))
    nome_exibicao = nome_csv.replace("_", " ").upper()
    plotar_barras_genero(
        ax=ax,
        df=df_csv,
        coluna="pmi_medio_palavras",
        titulo=f"{nome_exibicao} — janela ±{JANELA_CONTEXTO}\nPMI médio por categoria",
        ylabel="PMI médio",
    )
    fig.text(
        0.5, 0.025,
        f"Nota: apenas atributos presentes em pelo menos {limite} "
        f"janela(s) de contexto (alvo ±{JANELA_CONTEXTO}) entram na média. "
        "Contagem binária por janela.",
        ha="center", va="bottom", fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.075, 1, 1])
    caminho_saida = pasta_saida / f"{nome_csv}_pmi_medio_contexto_2_min_{limite}.png"
    fig.savefig(caminho_saida, dpi=200)
    plt.close(fig)
    return caminho_saida


def limpar_outputs_antigos_contexto_2(pasta_saida: Path) -> None:
    # Apenas saídas conhecidas; não remover arquivos de entrada nem arquivos alheios.
    padroes = [
        "*_pmi_medio_contexto_2.png",  # gráficos da versão antiga
        "*_pmi_medio_contexto_2_min_*.png",
        "resumo_consolidado_categorias_todos_csvs_contexto2_26_setembro.csv",
        "resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
        "comparacao_pmi_com_sem_substituicao.csv",
        "TODOS_CSvs_atributos_detalhe.csv",
        "TODOS_CSvs_atributos_resumo_categoria_origem.csv",
        "TODOS_CSvs_atributos_resumo_origem.csv",
        "resumo_consolidado_categorias_todos_csvs_contexto2_limites_extras_todos.csv",
    ]
    for padrao in padroes:
        for caminho in pasta_saida.glob(padrao):
            if caminho.is_file():
                caminho.unlink()


def contar_contextos_para_pmi(contextos: list[dict], modelo: dict) -> tuple:
    """Conta janelas binárias; preserva os mesmos denominadores nas duas estratégias.

    Na E1, a chave da unidade é a forma raw observada. Nunca se compara seu
    lema ao índice na contagem, evitando reunir variantes antes do PMI.
    Na E2, a chave é um lema distinto, nunca uma semente original duplicada.
    """
    from collections import Counter, defaultdict
    if not contextos:
        raise ValueError("Nenhuma janela de contexto disponível")

    n_total = len(contextos)
    n_genero = Counter(ctx["genero"] for ctx in contextos)
    cont_total = Counter()
    cont_genero = Counter()
    formas_vistas = defaultdict(set)
    ambiguidades = Counter()
    idx_raw = modelo["indice_raw"]
    idx_lema = modelo["indice_lema"]
    estrategia = modelo["estrategia"]

    for ctx in contextos:
        presentes = set()
        formas_desta_janela = defaultdict(set)
        for raw, lema in zip(ctx["contexto_attr_raw"], ctx["contexto_attr_lemas"]):
            if estrategia == 1:
                candidatos = idx_raw.get(raw, set())
            else:
                candidatos = idx_raw.get(raw, set()) | idx_lema.get(lema, set())
                # Resolver eventual colisão entre diferentes lemas da mesma
                # categoria: priorizar a forma original, depois o lema.
                por_categoria = defaultdict(set)
                for cat, chave in candidatos:
                    por_categoria[cat].add((cat, chave))
                resolvidos = set()
                for cat, unids in por_categoria.items():
                    if len(unids) == 1:
                        resolvidos |= unids
                    else:
                        exatos = unids & idx_raw.get(raw, set())
                        pelos_lemas = unids & idx_lema.get(lema, set())
                        preferidos = exatos or pelos_lemas
                        if len(preferidos) == 1:
                            resolvidos |= preferidos
                        else:
                            # Ambíguo: não inventar uma atribuição lexical.
                            ambiguidades[(cat, raw, lema)] += 1
                candidatos = resolvidos
            for unidade in candidatos:
                presentes.add(unidade)
                formas_desta_janela[unidade].add(raw)
        for unidade in presentes:
            cont_total[unidade] += 1
            cont_genero[(ctx["genero"], unidade)] += 1
            formas_vistas[unidade].update(formas_desta_janela[unidade])

    if ambiguidades:
        print(f"AVISO: {sum(ambiguidades.values())} tokens ambíguos entre lemas "
              "da mesma categoria não foram atribuídos automaticamente.")
        print("Exemplos:", ambiguidades.most_common(8))
    return n_total, n_genero, cont_total, cont_genero, formas_vistas


def calcular_pmi(
    contextos: list[dict], qtd_musicas: int,
    alvos_norm: dict[str, set[str]], modelo: dict,
    *, limites: tuple[int, ...] = LIMITES_MIN_CONTEXTOS,
    contagens: tuple | None = None,
    imprimir_resumo: bool = True,
) -> pd.DataFrame:
    """Mesma fórmula PMI e seis mínimos, aplicados à unidade da estratégia."""
    if contagens is None:
        contagens = contar_contextos_para_pmi(contextos, modelo)
    n_total, n_genero, cont_total, cont_genero, _ = contagens
    unidades = modelo["unidades"]
    canonicas_por_categoria = {
        cat: list(unidades[cat])
        for cat in ORDEM_CATEGORIAS
    }

    registros = []
    for limite in limites:
        for cat in ORDEM_CATEGORIAS:
            for genero in ("Masculino", "Feminino"):
                pmi_palavras = []
                for unidade in canonicas_por_categoria[cat]:
                    chave = (cat, unidade)
                    ct = cont_total[chave]
                    if ct < limite:
                        continue
                    pmi_palavras.append(pmi_suavizada(
                        n_total, n_genero[genero], ct,
                        cont_genero[(genero, chave)]
                    ))
                registros.append({
                    "estrategia": modelo["estrategia"],
                    "conjunto_atributos": modelo["conjunto_atributos"],
                    "genero": genero,
                    "categoria": cat,
                    "min_contextos_atributo": limite,
                    "janelas_total": n_total,
                    "janelas_genero": n_genero[genero],
                    "atributos_incluidos_na_media": len(pmi_palavras),
                    "atributos_totais_categoria": len(canonicas_por_categoria[cat]),
                    "pmi_medio_palavras": (float(np.mean(pmi_palavras))
                                          if pmi_palavras else np.nan),
                })
    df_cat = pd.DataFrame(registros)
    df_cat["categoria"] = pd.Categorical(
        df_cat["categoria"], categories=ORDEM_CATEGORIAS, ordered=True
    )
    if imprimir_resumo:
        modo = modelo["conjunto_atributos"]
        print(f"Estratégia {modelo['estrategia']} ({modo}): "
              f"músicas={qtd_musicas}, janelas={n_total}, "
              f"janelas por gênero={dict(n_genero)}")
        print(df_cat.to_string(index=False))
    return df_cat


def pasta_de_estrategia(estrategia: int, conjunto_atributos: str) -> Path:
    pasta = PASTA_SAIDA_LOTE / NOMES_ESTRATEGIAS[estrategia] / conjunto_atributos
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def salvar_resultados_conjunto(
    estrategia: int, conjunto_atributos: str, resultados: dict
) -> None:
    """Cada estratégia e cada conjunto têm arquivos independentes.

    - Consolidado de PMI para os seis limites.
    - Arquivo PMI individual para cada mínimo.
    - Detalhamento de contagem por unidade (forma / lema), com auditoria.
    - Arquivo com as unidades que entram em cada mínimo.
    - Três resumos de contagem por categoria e origem.
    - Opcionalmente, gráficos nos quatro limites anteriores (desativados).
    """
    pasta = pasta_de_estrategia(estrategia, conjunto_atributos)
    if not resultados["categorias"]:
        print(f"[AVISO] Estratégia {estrategia} / {conjunto_atributos}: "
              "nenhum CSV foi processado.")
        return

    df_consolidado = identificar_resultados(pd.concat(resultados["categorias"], ignore_index=True))
    df_consolidado.to_csv(
        pasta / "resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
        index=False, encoding="utf-8-sig"
    )
    comparar_modos(df_consolidado,
                   ["estrategia", "conjunto_atributos", "genero", "categoria", "min_contextos_atributo"],
                   ["pmi_medio_palavras", "atributos_incluidos_na_media", "atributos_totais_categoria",
                    "janelas_total", "janelas_genero"]).to_csv(
        pasta / "comparacao_pmi_com_sem_substituicao.csv", index=False, encoding="utf-8-sig")
    # Preservar o nome dos arquivos principais da versão anterior.
    sufixo = "todos"
    df_consolidado.to_csv(
        pasta / f"resumo_consolidado_categorias_todos_csvs_contexto2_limites_extras_{sufixo}.csv",
        index=False, encoding="utf-8-sig"
    )

    for tipo, nome_arquivo in (
        ("detalhe", "TODOS_CSvs_atributos_detalhe.csv"),
        ("categoria_origem", "TODOS_CSvs_atributos_resumo_categoria_origem.csv"),
        ("origem", "TODOS_CSvs_atributos_resumo_origem.csv"),
    ):
        if resultados[tipo]:
            identificar_resultados(pd.concat(resultados[tipo], ignore_index=True)).to_csv(
                pasta / nome_arquivo, index=False, encoding="utf-8-sig"
            )

    # Os seis mínimos ficam também divididos fisicamente para facilitar a
    # inspeção. O arquivo de detalhe consolidado mantém TODAS as unidades,
    # inclusive as excluídas pelos limites, com colunas entra_pmi_min_N.
    pasta_limites = pasta / "por_limite"
    pasta_limites.mkdir(parents=True, exist_ok=True)
    detalhe = (identificar_resultados(pd.concat(resultados["detalhe"], ignore_index=True))
               if resultados["detalhe"] else pd.DataFrame())
    for limite in LIMITES_MIN_CONTEXTOS:
        df_min = df_consolidado.loc[
            df_consolidado["min_contextos_atributo"] == limite
        ]
        df_min.to_csv(
            pasta_limites / f"pmi_min_{limite}.csv",
            index=False, encoding="utf-8-sig"
        )
        if not detalhe.empty:
            detalhe.loc[detalhe[f"entra_pmi_min_{limite}"] == 1].to_csv(
                pasta_limites / f"atributos_incluidos_min_{limite}.csv",
                index=False, encoding="utf-8-sig"
            )

    pasta_graficos = pasta / "graficos"
    if GERAR_GRAFICOS:
        pasta_graficos.mkdir(parents=True, exist_ok=True)
        for nome_csv in ARQUIVOS_ENTRADA:
            for limite in LIMITES_GRAFICOS_ORIGINAIS:
                gerar_grafico_contexto_2(
                    df_consolidado, nome_csv, limite, pasta_graficos
                )
    elif pasta_graficos.is_dir():
        # Se a versão anterior já gerou PNGs, retire apenas os arquivos
        # padronizados deste programa para não misturá-los com as tabelas.
        for png in pasta_graficos.glob("*_pmi_medio_contexto_2_min_*.png"):
            png.unlink()
        if not any(pasta_graficos.iterdir()):
            pasta_graficos.rmdir()
    print(f"[OK] Estratégia {estrategia} / {conjunto_atributos}: "
          f"CSV em {pasta}" + (" e gráficos" if GERAR_GRAFICOS else " (sem gráficos)"))


def main_lote() -> None:
    if any(estr not in (1, 2, 3, 4) for estr in ESTRATEGIAS_ATRIBUTOS):
        raise ValueError("ESTRATEGIAS_ATRIBUTOS só aceita 1, 2, 3 e/ou 4")
    # Apenas a NOVA pasta é usada. Não apaga nem altera resultados anteriores.
    conjuntos = CONJUNTOS_ATRIBUTOS
    resultados = {
        (estr, conjunto): {
            chave: [] for chave in ("categorias", "detalhe", "categoria_origem", "origem")
        }
        for estr in ESTRATEGIAS_ATRIBUTOS
        for conjunto in conjuntos
    }
    for estr, conjunto in resultados:
        limpar_outputs_antigos_contexto_2(pasta_de_estrategia(estr, conjunto))

    print("=" * 80)
    print(f"PMI - JANELA ±{JANELA_CONTEXTO} - ESTRATÉGIAS {ESTRATEGIAS_ATRIBUTOS}")
    print(f"Saída: {PASTA_SAIDA_LOTE}")
    print("Inventário interno: 233 atributos (122 Chen e 111 Lopes).")
    print(f"Limites: {LIMITES_MIN_CONTEXTOS}")
    print("IMPORTANTE: merged_df contém os demais gêneros; "
          "não some merged_df aos arquivos individuais.")
    print("=" * 80)

    auditoria_alvos = []
    status_pmi = []
    for nome_csv, caminho_csv in ARQUIVOS_ENTRADA.items():
        alvos_norm, lexico = obter_listas_preparadas(nome_csv)
        if not caminho_csv.exists():
            print(f"[IGNORADO] CSV não encontrado: {caminho_csv}")
            status_pmi.append({"csv_origem": nome_csv, "status": "csv_ausente", "erro": str(caminho_csv)})
            continue
        try:
            print("\n" + "#" * 80)
            print(f"CSV: {nome_csv} ({caminho_csv})")
            df = carregar_dataframe_csv(caminho_csv)
            if USAR_PRIMEIRAS_N_LINHAS is not None:
                df = df.head(USAR_PRIMEIRAS_N_LINHAS).copy()
            registros = tokenizar_dataframe_uma_vez(df)
            if not registros:
                raise ValueError("Nenhum registro com tokens")
            contextos = extrair_contextos_de_tokens(registros, alvos_norm)
            # Auditoria de alvos individuais (ou marcadores) antes do filtro de atributos.
            todos_alvos = set().union(*alvos_norm.values())
            ocorrencias = Counter(t["alvo_norm"] for r in registros for t in r["tokens"]
                                 if t["alvo_norm"] in todos_alvos)
            janelas = Counter((c["genero"], c["alvo_norm"]) for c in contextos)
            for genero, palavras in alvos_norm.items():
                for palavra in sorted(palavras):
                    auditoria_alvos.append({"csv_origem": nome_csv, "genero": genero,
                        "alvo": palavra, "ocorrencias_tokens": ocorrencias[palavra],
                        "janelas_contexto": janelas[(genero, palavra)]})
            if not contextos:
                raise ValueError("Nenhuma janela de contexto disponível")
        except Exception as exc:
            print(f"[ERRO] Leitura/contextos {nome_csv}: {type(exc).__name__}: {exc}")
            status_pmi.append({"csv_origem": nome_csv, "status": "erro_preparacao", "erro": str(exc)})
            continue

        # Tokenização e extração de janelas são feitas UMA vez. Contagens são
        # independentes por estratégia, com o inventário completo.
        for estr in ESTRATEGIAS_ATRIBUTOS:
            for conjunto in conjuntos:
                try:
                    modelo = montar_modelo_atributos(
                        contextos, lexico, estr, conjunto_atributos=conjunto
                    )
                    contagens = contar_contextos_para_pmi(contextos, modelo)
                    detalhe, resumo, origem = contar_atributos_apos_lematizacao(
                        modelo, contagens, nome_csv
                    )
                    df_cat = calcular_pmi(
                        contextos, len(df), alvos_norm, modelo,
                        contagens=contagens, imprimir_resumo=False
                    )
                    df_cat.insert(0, "csv_origem", nome_csv)
                    saida = resultados[(estr, conjunto)]
                    saida["categorias"].append(df_cat)
                    if not detalhe.empty:
                        saida["detalhe"].append(detalhe)
                        saida["categoria_origem"].append(resumo)
                        saida["origem"].append(origem)
                    status_pmi.append({"csv_origem": nome_csv, "estrategia": estr,
                                       "status": "ok", "erro": ""})
                    print(f"[OK] CSV={nome_csv} / estratégia={estr} / "
                          f"atributos={conjunto}")
                except Exception as exc:
                    status_pmi.append({"csv_origem": nome_csv, "estrategia": estr,
                                       "status": "erro", "erro": str(exc)})
                    print(f"[ERRO] CSV={nome_csv} / estratégia={estr} / "
                          f"atributos={conjunto}: {type(exc).__name__}: {exc}")
                    continue

    for (estr, conjunto), saida in resultados.items():
        salvar_resultados_conjunto(estr, conjunto, saida)

    PASTA_SAIDA_LOTE.mkdir(parents=True, exist_ok=True)
    if auditoria_alvos:
        gravar_csv_atomico(identificar_resultados(pd.DataFrame(auditoria_alvos)),
                           PASTA_SAIDA_LOTE / "alvos_detalhe_pmi.csv")
    if status_pmi:
        gravar_csv_atomico(identificar_resultados(pd.DataFrame(status_pmi)),
                           PASTA_SAIDA_LOTE / "relatorio_execucoes_pmi.csv")
    (PASTA_SAIDA_LOTE / "LEIA-ME.txt").write_text(
        "PMI por atributos - estratégias 1 (formas) e 2 (lemas)\n"
        "Dados de entrada: 6 corpora x 2 condições de substituição (12 CSVs).\n"
        "A coluna formas_encontradas da lista de 26/11 NÃO é importada; "
        "é calculada novamente a partir das músicas e consta nos detalhes.\n"
        "Cada pasta de estratégia contém apenas 'todos' (Chen + Lopes).\n"
        "Cada pasta contém o PMI consolidado, as contagens e a pasta "
        "'por_limite' com os mínimos 1, 5, 10, 15, 20, 25.\n"
        "Critério de mínimos: número de janelas que contêm a unidade "
        "(forma na estratégia 1; lema na estratégia 2).\n"
        "O conjunto completo possui 233 atributos (122 Chen e 111 Lopes).\n"
        "As mesmas janelas são usadas nas duas estratégias; contagem "
        "binária por janela, sem alterar a fórmula de PMI.\n"
        "As categorias e listas continuam incorporadas no script.\n"
        "Gráficos: " + ("ativados (mínimos 1, 5, 10 e 15).\n" 
                        if GERAR_GRAFICOS else "suspensos; somente tabelas CSV.\n") +
        "ATENÇÃO: o spaCy pode produzir homônimos ou lemas incorretos. "
        "A saída formas_encontradas deve ser auditada.\n",
        encoding="utf-8"
    )
    print("=" * 80)
    print(f"PROCESSAMENTO FINALIZADO em {PASTA_SAIDA_LOTE}")
    print("=" * 80)


# ============================================================
# SC-WEAT — seção independente, léxico compartilhado acima
# ============================================================
import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import time
import traceback
import unicodedata
import subprocess
import shlex
import sys
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

def carregar_gensim_scweat():
    global Word2Vec, FastText
    try:
        from gensim.models import Word2Vec, FastText
    except ImportError as exc:
        raise RuntimeError(
            "gensim não está instalado ou está incompatível. Instale com:\n"
            "  pip install gensim scipy\n"
        ) from exc


# ============================================================
# SC-WEAT — estratégias 1 e 2, duas condições de alvos (escopo configurável)
# Independente do XLSX: 233 referências e origens embutidas
# ============================================================

SCWEAT_PASTA_SAIDA_LOTE = PASTA_RAIZ_RESULTADOS / "sc_weat"

# Escopo original: apenas merged_df, com e sem substituição.
SCWEAT_ARQUIVOS_ENTRADA = montar_entradas(CORPORA_SCWEAT)
# Executar TODOS os cenários do modelo leve antes de avançar ao próximo.
# O custo real depende do tamanho do corpus e da máquina.
MODELOS_EMBEDDING = ("word2vec", "fasttext", "glove")
# Todos os modelos conhecidos: a recuperação de checkpoints usa esta lista, para que
# --modelos (que só restringe o que é treinado) não apague dos consolidados os
# resultados já salvos dos demais modelos.
MODELOS_TODOS = ("word2vec", "fasttext", "glove")
# Cache da versão progressiva anterior. Somente a rotina estatística foi
# corrigida; a tokenização daquela versão é idêntica à desta.
CODIGO_ANTERIOR_CACHE_COMPATIVEL = "2e599abea2640669ed007fa5fa7518df7ff2da912470c89e723693dfee6ee79f"
SCWEAT_ESTRATEGIAS_ATRIBUTOS = (1, 2, 3, 4)
SCWEAT_GERAR_GRAFICOS = False  # O script não gera gráficos em nenhuma hipótese.
# Resultados são salvos ao finalizar CADA combinação, sem aguardar o corpus.
PASTA_CHECKPOINTS = SCWEAT_PASTA_SAIDA_LOTE / "_checkpoints_progressivos"
PASTA_CACHE_CORPUS = SCWEAT_PASTA_SAIDA_LOTE / "_cache_corpus_tokenizado"

COLUNA_TEXTO_FIXA = None
POSSIVEIS_COLUNAS_TEXTO = (
    "Letra da Música", "letra da música", "letra de música", "Letra",
    "letra", "lyrics", "Lyrics", "texto", "Texto",
)
USAR_PRIMEIRAS_N_LINHAS = None
SCWEAT_MODELO_SPACY = "pt_core_news_sm"
SCWEAT_NLP_PIPE_BATCH_SIZE = 300
PRESERVAR_ACENTOS_NOS_TOKENS = True
REMOVER_STOPWORDS = False

# Parâmetros idênticos aos do SC-WEAT original de setembro.
VECTOR_SIZE = 100
WINDOW = 10
# Frequência mínima de treinamento para os três embeddings.
# Betti et al. (2023), seção 3.3 e Apêndice E: filtro de palavras com menos de 5 ocorrências.
# Word2Vec original (Mikolov, 2013, word2vec.c) e Gensim: min_count=5 padrão.
# Limiar de elegibilidade; não garante qualidade de cada vetor.
MIN_COUNT = 5
# O filtro abaixo é aplicado APENAS aos atributos; os alvos de ambos
# os cenários continuam com a frequência fixa do experimento original.
MIN_FREQ_ALVOS = 5
LIMITES_MIN_ATRIBUTOS = (5,)
# Frequência de tokens no corpus do embedding, NÃO janelas do PMI.
SG = 1
EPOCHS_WORD2VEC = 50
EPOCHS_FASTTEXT = 50
WORKERS = max(1, (os.cpu_count() or 4) - 1)
SEED = 42
FASTTEXT_MIN_N = 3
FASTTEXT_MAX_N = 6
FASTTEXT_BUCKET = 2_000_000

GLOVE_DIR = Path(os.getenv("GLOVE_DIR", r"D:\Downloads\GloVe"))
AUTO_PREPARAR_GLOVE = True
GLOVE_REPOSITORIO = "https://github.com/stanfordnlp/GloVe.git"
GLOVE_VECTOR_SIZE = VECTOR_SIZE
GLOVE_WINDOW = WINDOW
GLOVE_EPOCHS = 50
GLOVE_LEARNING_RATE = 0.05
GLOVE_X_MAX = 100.0
GLOVE_ALPHA = 0.75
GLOVE_MEMORY_GB = 4.0
GLOVE_THREADS = WORKERS
GLOVE_VERBOSE = 2
GLOVE_WORK_DIR = SCWEAT_PASTA_SAIDA_LOTE / "_glove_work"
N_PERMUTACOES = 1000
P_VALOR_BICAUDAL = True
BALANCEAR_MASC_FEM = True
BALANCEAR_PARES_ATRIBUTOS = True

SCWEAT_ORDEM_CATEGORIAS = (
    "Agradável", "Desagradável", "Aparência", "Inteligência", "Força", "Fraqueza"
)
LABELS_CHEN = {
    "Agradável": "Pleasant", "Desagradável": "Unpleasant",
    "Aparência": "Appearance", "Inteligência": "Intelligence",
    "Força": "Strength", "Fraqueza": "Weakness",
}
PARES_CLASSICOS = (
    ("Agradável", "Desagradável"),
    ("Aparência", "Inteligência"),
    ("Força", "Fraqueza"),
)
PARES_TABELA_COMPARATIVA = (
    ("Agradável", "Desagradável"),
    ("Aparência", "Inteligência"),
    ("Força", "Fraqueza"),
    ("Aparência", "Força"),
    ("Aparência", "Agradável"),
    ("Desagradável", "Fraqueza"),
    ("Inteligência", "Força"),
)

# Mesmas listas de alvos por condição do PMI. Palavras-alvo não são lematizadas.

# ATRIBUTOS e ORIGEM_ATRIBUTOS: inventário compartilhado com o PMI acima.

SCWEAT__NLP = None

def scweat_normalizar_nome_coluna(nome: str) -> str:
    s = unicodedata.normalize("NFKD", str(nome).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def detectar_encoding_e_separador(caminho: Path) -> tuple[str, str]:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
    amostra_bytes = caminho.read_bytes()[:200_000]
    ultimo_erro = None

    for enc in encodings:
        try:
            texto = amostra_bytes.decode(enc)
            try:
                dialect = csv.Sniffer().sniff(texto, delimiters=",;\t|")
                return enc, dialect.delimiter
            except Exception:
                candidatos = [",", ";", "\t", "|"]
                sep = max(candidatos, key=lambda s: texto.count(s))
                return enc, sep
        except Exception as exc:
            ultimo_erro = exc

    raise RuntimeError(f"Não consegui detectar encoding de {caminho}: {ultimo_erro}")


def ler_dataframe(caminho: Path) -> pd.DataFrame:
    # Os CSVs dos scripts 01 e 02 têm o mesmo formato: vírgulas e UTF-8 BOM.
    # Não usar detecção heurística de separador nem descartar linhas inválidas.
    enc = detectar_encoding(caminho)
    print(f"Lendo: {caminho.name} | encoding={enc} | sep=','")
    df = pd.read_csv(caminho, encoding=enc, sep=",", dtype=str, low_memory=False)
    if USAR_PRIMEIRAS_N_LINHAS is not None:
        df = df.head(USAR_PRIMEIRAS_N_LINHAS).copy()
    return df


def detectar_coluna_texto(df: pd.DataFrame) -> str:
    if COLUNA_TEXTO_FIXA and COLUNA_TEXTO_FIXA in df.columns:
        return COLUNA_TEXTO_FIXA

    mapa = {scweat_normalizar_nome_coluna(c): c for c in df.columns}
    for c in POSSIVEIS_COLUNAS_TEXTO:
        chave = scweat_normalizar_nome_coluna(c)
        if chave in mapa:
            return mapa[chave]

    melhores = []
    for c in df.columns:
        serie = df[c].dropna().astype(str)
        if serie.empty:
            continue
        media_len = serie.head(5000).str.len().mean()
        melhores.append((media_len, c))

    melhores.sort(reverse=True)
    if melhores and melhores[0][0] >= 40:
        print(
            "ATENÇÃO: coluna de letra detectada automaticamente como "
            f"'{melhores[0][1]}' (tamanho médio amostral {melhores[0][0]:.1f})."
        )
        return melhores[0][1]

    raise ValueError(
        "Não consegui detectar a coluna de letras. Colunas encontradas:\n"
        + "\n".join(f"- {c}" for c in df.columns)
    )


class GensimEmbeddingSpace:
    def __init__(self, nome_modelo: str, model):
        self.nome_modelo = nome_modelo
        self.model = model
        self.wv = model.wv
        self.key_to_index = self.wv.key_to_index

    def has(self, word: str) -> bool:
        return word in self.key_to_index

    def similarity(self, w1: str, w2: str) -> float:
        return float(self.wv.similarity(w1, w2))

    def freq(self, word: str) -> int:
        if word not in self.key_to_index:
            return 0
        try:
            return int(self.wv.get_vecattr(word, "count"))
        except Exception:
            return 1

    def vocab_freq(self) -> dict[str, int]:
        return {w: self.freq(w) for w in self.key_to_index}

    def save(self, caminho: Path):
        self.model.save(str(caminho))


class NumpyEmbeddingSpace:
    def __init__(self, nome_modelo: str, words: list[str], vectors: np.ndarray, counts: dict[str, int]):
        self.nome_modelo = nome_modelo
        self.words = words
        self.key_to_index = {w: i for i, w in enumerate(words)}
        self.vectors = vectors.astype(np.float32)
        self.counts = counts
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.norm_vectors = self.vectors / norms

    def has(self, word: str) -> bool:
        return word in self.key_to_index

    def similarity(self, w1: str, w2: str) -> float:
        i = self.key_to_index[w1]
        j = self.key_to_index[w2]
        return float(np.dot(self.norm_vectors[i], self.norm_vectors[j]))

    def freq(self, word: str) -> int:
        return int(self.counts.get(word, 0))

    def vocab_freq(self) -> dict[str, int]:
        return {w: self.freq(w) for w in self.key_to_index}

    def save(self, caminho: Path):
        np.savez(caminho, words=np.asarray(self.words, dtype=str),
                 vectors=self.vectors,
                 counts=np.asarray([self.counts.get(w, 0) for w in self.words],
                                   dtype=np.int64))

# ============================================================
# TREINO DOS MODELOS
# ============================================================


def treinar_word2vec(sentencas: list[list[str]]) -> GensimEmbeddingSpace:
    model = Word2Vec(
        sentences=sentencas,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        sg=SG,
        workers=WORKERS,
        seed=SEED,
        epochs=EPOCHS_WORD2VEC,
        shrink_windows=False,
    )
    return GensimEmbeddingSpace("word2vec", model)


def treinar_fasttext(sentencas: list[list[str]]) -> GensimEmbeddingSpace:
    model = FastText(
        sentences=sentencas,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        sg=SG,
        workers=WORKERS,
        seed=SEED,
        epochs=EPOCHS_FASTTEXT,
        min_n=FASTTEXT_MIN_N,
        max_n=FASTTEXT_MAX_N,
        bucket=FASTTEXT_BUCKET,
        shrink_windows=False,
    )
    return GensimEmbeddingSpace("fasttext", model)


def _candidatos_glove_dir() -> list[Path]:
    """Locais comuns onde o Stanford GloVe pode já estar instalado."""
    candidatos = [
        GLOVE_DIR,
        PASTA / "GloVe",
        PASTA / "glove",
        Path.home() / "GloVe",
        Path.home() / "glove",
    ]
    vistos = set()
    saida = []
    for p in candidatos:
        chave = str(p).casefold()
        if chave not in vistos:
            vistos.add(chave)
            saida.append(p)
    return saida


def _binario_glove_em(pasta: Path, nome: str) -> Path | None:
    candidatos = [
        pasta / "build" / f"{nome}.exe",
        pasta / "build" / nome,
        pasta / f"{nome}.exe",
        pasta / nome,
    ]
    for caminho in candidatos:
        if caminho.exists() and caminho.is_file():
            return caminho
    return None


def _todos_binarios_glove_em(pasta: Path) -> bool:
    return all(
        _binario_glove_em(pasta, nome) is not None
        for nome in ("vocab_count", "cooccur", "shuffle", "glove")
    )


def _localizar_msys2_bash() -> Path | None:
    """Procura bash do MSYS2 em instalações usuais do Windows."""
    if os.name != "nt":
        return None

    candidatos = [
        *([Path(os.environ["MSYS2_ROOT"]) / "usr" / "bin" / "bash.exe"] if os.getenv("MSYS2_ROOT") else []),
        Path(r"C:\msys64\usr\bin\bash.exe"),
        Path(r"C:\msys32\usr\bin\bash.exe"),
        Path(r"D:\msys64\usr\bin\bash.exe"),
    ]
    for p in candidatos:
        if p.exists():
            return p
    return None


def _path_windows_para_msys(path: Path) -> str:
    """Converte C:\\pasta\\arquivo para /c/pasta/arquivo."""
    s = str(path.resolve()).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", s)
    if m:
        return f"/{m.group(1).lower()}/{m.group(2)}"
    return s


def _clonar_glove_se_necessario(pasta: Path):
    if (pasta / "Makefile").exists() and (pasta / "src").exists():
        return

    git = shutil.which("git")
    if git is None:
        raise RuntimeError(
            "O Stanford GloVe ainda não está instalado e o comando 'git' não foi "
            "encontrado no PATH. Instale o Git para Windows e execute novamente."
        )

    if pasta.exists() and any(pasta.iterdir()):
        raise RuntimeError(
            f"A pasta {pasta} existe, mas não parece ser o repositório Stanford GloVe. "
            "Renomeie/remova essa pasta ou defina GLOVE_DIR para outra pasta vazia."
        )

    pasta.parent.mkdir(parents=True, exist_ok=True)
    print(f"GloVe oficial | clonando {GLOVE_REPOSITORIO} em {pasta}", flush=True)
    subprocess.run(
        [git, "clone", "--depth", "1", GLOVE_REPOSITORIO, str(pasta)],
        check=True,
    )


def _compilar_glove_oficial(pasta: Path):
    """Compila o repositório oficial, sem trocar silenciosamente de implementação."""
    if _todos_binarios_glove_em(pasta):
        return

    # Linux/macOS ou Windows com GNU make/GCC disponíveis diretamente.
    make = shutil.which("make") or shutil.which("mingw32-make")
    gcc = shutil.which("gcc")

    if make and gcc and (os.name != "nt" or _localizar_msys2_bash() is None):
        print(f"GloVe oficial | compilando em {pasta} com {Path(make).name}", flush=True)
        subprocess.run([make], cwd=str(pasta), check=True)
        if _todos_binarios_glove_em(pasta):
            return

    # Windows: usa o MSYS2. Se make/GCC ainda não estiverem instalados,
    # instala automaticamente os pacotes necessários pelo pacman e compila o GloVe.
    msys_bash = _localizar_msys2_bash()
    if msys_bash is not None:
        pasta_msys = _path_windows_para_msys(pasta)

        print(f"GloVe oficial | MSYS2 encontrado: {msys_bash}", flush=True)

        # Primeiro verifica se as ferramentas GNU já existem dentro do MSYS2.
        verificar = subprocess.run(
            [str(msys_bash), "-lc", "command -v make && command -v gcc"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        if verificar.returncode != 0:
            print(
                "GloVe oficial | make/GCC não encontrados no MSYS2; "
                "instalando automaticamente com pacman...",
                flush=True,
            )

            # Atualiza a base de pacotes e instala exatamente o necessário para
            # compilar o Makefile oficial do Stanford GloVe no ambiente MSYS.
            instalar = (
                "pacman -Sy --noconfirm && "
                "pacman -S --needed --noconfirm make gcc"
            )
            proc_inst = subprocess.run([str(msys_bash), "-lc", instalar])
            if proc_inst.returncode != 0:
                raise RuntimeError(
                    "O MSYS2 foi encontrado, mas não consegui instalar automaticamente "
                    "os pacotes 'make' e 'gcc' com pacman. Abra o terminal MSYS2 uma vez "
                    "e execute: pacman -S --needed make gcc"
                )

        # Confirma novamente antes de chamar make, para produzir um erro claro.
        verificar2 = subprocess.run(
            [str(msys_bash), "-lc", "command -v make && command -v gcc"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if verificar2.returncode != 0:
            raise RuntimeError(
                "MSYS2 está instalado, porém make/GCC continuam indisponíveis após "
                "a tentativa de instalação automática."
            )

        comando = f"cd {shlex.quote(pasta_msys)} && make"
        print(f"GloVe oficial | compilando via MSYS2: {msys_bash}", flush=True)
        proc = subprocess.run([str(msys_bash), "-lc", comando])
        if proc.returncode == 0 and _todos_binarios_glove_em(pasta):
            print("GloVe oficial | compilação concluída com sucesso.", flush=True)
            return

        raise RuntimeError(
            "O MSYS2 possui make/GCC, mas a compilação do Stanford GloVe falhou. "
            "Veja as mensagens do comando make imediatamente acima."
        )

    raise RuntimeError(
        "\nNão foi possível compilar automaticamente o Stanford GloVe.\n"
        f"Repositório esperado em: {pasta}\n\n"
        "O MSYS2 não foi encontrado em C:\\msys64, C:\\msys32 ou D:\\msys64. "
        "Instale o MSYS2 e execute novamente o script.\n\n"
        "IMPORTANTE: não foi usado outro algoritmo como fallback, para não alterar "
        "a metodologia do experimento."
    )


def _preparar_glove_oficial() -> Path:
    """Localiza ou prepara uma instalação funcional do Stanford GloVe."""
    global GLOVE_DIR

    # Primeiro reutiliza qualquer instalação funcional já existente.
    for pasta in _candidatos_glove_dir():
        if _todos_binarios_glove_em(pasta):
            GLOVE_DIR = pasta
            print(f"GloVe oficial encontrado em: {GLOVE_DIR}", flush=True)
            return GLOVE_DIR

    if not AUTO_PREPARAR_GLOVE:
        raise FileNotFoundError(
            f"Stanford GloVe não encontrado. GLOVE_DIR={GLOVE_DIR}"
        )

    # Se não encontrou, instala/prepara exatamente no GLOVE_DIR configurado.
    _clonar_glove_se_necessario(GLOVE_DIR)
    _compilar_glove_oficial(GLOVE_DIR)

    if not _todos_binarios_glove_em(GLOVE_DIR):
        raise RuntimeError(
            f"A preparação terminou, mas os quatro binários do GloVe não foram "
            f"encontrados em {GLOVE_DIR / 'build'}."
        )

    print(f"GloVe oficial pronto em: {GLOVE_DIR}", flush=True)
    return GLOVE_DIR


def _resolver_binario_glove(nome: str) -> Path:
    # Na primeira chamada, garante que a instalação esteja pronta.
    _preparar_glove_oficial()

    caminho = _binario_glove_em(GLOVE_DIR, nome)
    if caminho is not None:
        return caminho

    raise FileNotFoundError(
        f"Binário '{nome}' do Stanford GloVe não encontrado após a preparação "
        f"automática em {GLOVE_DIR}."
    )


def _comando_glove_runtime(comando):
    """Executa binários MSYS2 no runtime correto, sem alterar PATH do sistema."""
    exe = Path(comando[0]).resolve()
    args = [str(x.resolve()) if isinstance(x, Path) else str(x) for x in comando[1:]]
    env = os.environ.copy()
    if os.name == "nt":
        bash = _localizar_msys2_bash()
        # A tabela de importações PE contém o nome da DLL requerida pelo executável.
        usa_msys = b"msys-2.0.dll" in exe.read_bytes().lower()
        if usa_msys:
            if bash is None or not (bash.parent / "msys-2.0.dll").is_file():
                raise RuntimeError("GloVe requer msys-2.0.dll. Instale/repare MSYS2 ou defina MSYS2_ROOT; não copie DLLs avulsas.")
            env["PATH"] = str(bash.parent) + os.pathsep + env.get("PATH", "")
            env["MSYSTEM"] = "MSYS"
            # Argumentos separados, sem interpolação no shell; caminhos MSYS para binários POSIX.
            args = [_path_windows_para_msys(x) if isinstance(x, Path) else str(x) for x in comando[1:]]
            return [str(bash), "--noprofile", "--norc", "-c", 'exec "$@"', "glove", _path_windows_para_msys(exe), *args], env
        if bash is not None:
            env["PATH"] = str(bash.parent) + os.pathsep + env.get("PATH", "")
    return [str(exe), *args], env


def _rodar_etapa_glove(comando, cwd, etapa, *, entrada=None, saida=None):
    inicio = time.perf_counter()
    cmd, env = _comando_glove_runtime(comando)
    log = cwd / (str(etapa).split()[0] + ".log")
    print(f"GloVe oficial | INÍCIO {etapa} | log: {log}", flush=True)
    from contextlib import ExitStack
    with ExitStack() as stack:
        fin = stack.enter_context(open(entrada, "rb")) if entrada is not None else None
        fout = stack.enter_context(open(saida, "wb")) if saida is not None else None
        # stderr is logged, and training stdout is logged too (binary output remains separate).
        ferr = stack.enter_context(open(log, "wb"))
        try:
            subprocess.run(cmd, stdin=fin, stdout=fout if fout is not None else ferr,
                           stderr=ferr, cwd=str(cwd.resolve()), env=env, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            ferr.flush()
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 4000))
                detalhe = f.read().decode("utf-8", errors="replace")
            codigo = getattr(exc, "returncode", None)
            if codigo is not None and (codigo & 0xffffffff) == 0xc0000135:
                detalhe += "\nDLL ausente (0xC0000135): confira a instalação do MSYS2."
            raise RuntimeError(f"GloVe falhou em {etapa}: {exc} | {log}\n{detalhe}") from exc
    if saida is not None and (not saida.is_file() or saida.stat().st_size == 0):
        raise RuntimeError(f"GloVe: saída vazia em {etapa}. Consulte {log}")
    print(f"GloVe oficial | FIM {etapa} | {time.perf_counter()-inicio:.1f}s", flush=True)


def _executar_glove_com_redirecionamento(comando, entrada, saida, cwd, etapa="GloVe"):
    _rodar_etapa_glove(comando, cwd, etapa, entrada=entrada, saida=saida)


def _executar_glove(comando, cwd, etapa="GloVe"):
    _rodar_etapa_glove(comando, cwd, etapa)


def _escrever_corpus_glove(sentencas: list[list[str]], caminho: Path):
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for sent in sentencas:
            if sent:
                f.write(" ".join(sent))
                f.write("\n")


def _ler_vocab_glove(caminho: Path) -> dict[str, int]:
    counts = {}
    with open(caminho, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            partes = linha.rstrip("\n").rsplit(" ", 1)
            if len(partes) != 2:
                continue
            palavra, contagem = partes
            try:
                counts[palavra] = int(contagem)
            except ValueError:
                continue
    return counts


def _ler_vetores_glove(caminho: Path, dim: int, counts: dict[str, int]) -> NumpyEmbeddingSpace:
    words = []
    vectors = []
    with open(caminho, "r", encoding="utf-8", errors="replace") as f:
        for linha in f:
            partes = linha.rstrip("\n").split()
            if len(partes) != dim + 1:
                continue
            palavra = partes[0]
            if palavra == "<unk>":
                continue
            try:
                vetor = np.asarray(partes[1:], dtype=np.float32)
            except ValueError:
                continue
            words.append(palavra)
            vectors.append(vetor)

    if not words:
        raise ValueError(f"Nenhum vetor GloVe válido foi lido de {caminho}")

    matriz = np.vstack(vectors).astype(np.float32)
    if len(words) != len(set(words)) or set(words) != set(counts):
        raise ValueError("GloVe: vocabulário dos vetores diverge do vocab.txt (arquivo incompleto ou inválido).")
    if not np.isfinite(matriz).all() or np.any(np.linalg.norm(matriz, axis=1) == 0):
        raise ValueError("GloVe: vetores não finitos ou nulos.")
    return NumpyEmbeddingSpace("glove", words, matriz, counts)


_GLOVE_TESTADO = None


def testar_glove_oficial():
    """Executa de fato as quatro etapas em um corpus pequeno antes do treinamento pesado."""
    global _GLOVE_TESTADO
    pasta = _preparar_glove_oficial()
    binarios = {nome: _binario_glove_em(pasta, nome) for nome in ("vocab_count", "cooccur", "shuffle", "glove")}
    if any(x is None for x in binarios.values()):
        raise FileNotFoundError("Os quatro executáveis oficiais do GloVe são necessários.")
    if _GLOVE_TESTADO != pasta:
        teste = GLOVE_WORK_DIR / "_teste_instalacao"
        # Arquivos separados dos experimentos reais; logs preservados para diagnóstico.
        corpus = [linha.copy() for _ in range(6) for linha in (["música", "amor", "alegria", "força"], ["força", "música", "amor", "alegria", "raro"])]
        corpus[-1][-1] = "rarissimo"
        # A palavra raro aparece cinco vezes; rarissimo aparece uma vez e deve ser excluída.
        emb = _treinar_glove_pipeline(corpus, teste, binarios, memoria=0.1, epocas=2, dimensao=8, threads=1)
        if not (emb.has("música") and emb.freq("raro") == 5 and not emb.has("rarissimo")):
            raise RuntimeError("Teste GloVe: filtro min_count ou UTF-8 inválido.")
        _GLOVE_TESTADO = pasta
        print("[OK] GloVe oficial: quatro etapas, UTF-8, min_count=5 e leitura dos vetores validados.", flush=True)
    return binarios


def treinar_glove(sentencas: list[list[str]], nome_csv: str) -> NumpyEmbeddingSpace:
    binarios = testar_glove_oficial()
    return _treinar_glove_pipeline(sentencas, GLOVE_WORK_DIR / nome_csv, binarios)


def _treinar_glove_pipeline(sentencas, work, binarios, *, memoria=GLOVE_MEMORY_GB,
                            epocas=GLOVE_EPOCHS, dimensao=GLOVE_VECTOR_SIZE, threads=GLOVE_THREADS):
    vocab_count, cooccur, shuffle, glove_bin = (binarios[n] for n in ("vocab_count", "cooccur", "shuffle", "glove"))
    work.mkdir(parents=True, exist_ok=True)

    corpus_file = work / "corpus_tokenizado.txt"
    vocab_file = work / "vocab.txt"
    cooc_file = work / "cooccurrence.bin"
    cooc_shuf_file = work / "cooccurrence.shuf.bin"
    save_prefix = work / "vectors"
    vector_txt = work / "vectors.txt"
    # Nunca aceitar vetores antigos depois de uma falha de execução.
    vector_txt.unlink(missing_ok=True)

    print(f"GloVe oficial | escrevendo corpus tokenizado: {corpus_file}", flush=True)
    t0 = time.perf_counter()
    _escrever_corpus_glove(sentencas, corpus_file)
    print(f"GloVe oficial | corpus pronto | {corpus_file.stat().st_size / (1024**2):.1f} MB | {time.perf_counter()-t0:.1f}s", flush=True)

    _executar_glove_com_redirecionamento(
        [vocab_count, "-min-count", str(MIN_COUNT), "-verbose", str(GLOVE_VERBOSE)],
        corpus_file,
        vocab_file,
        work,
        etapa="vocab_count",
    )

    counts = _ler_vocab_glove(vocab_file)
    if not counts or min(counts.values()) < MIN_COUNT:
        raise ValueError("GloVe: vocabulário vazio ou frequência mínima incorreta.")

    _executar_glove_com_redirecionamento(
        [
            cooccur,
            "-memory", str(memoria),
            "-vocab-file", vocab_file,
            "-verbose", str(GLOVE_VERBOSE),
            "-window-size", str(GLOVE_WINDOW),
        ],
        corpus_file,
        cooc_file,
        work,
        etapa="cooccur",
    )

    _executar_glove_com_redirecionamento(
        [shuffle, "-memory", str(memoria), "-verbose", str(GLOVE_VERBOSE)],
        cooc_file,
        cooc_shuf_file,
        work,
        etapa="shuffle",
    )

    _executar_glove(
        [
            glove_bin,
            "-save-file", save_prefix,
            "-threads", str(threads),
            "-input-file", cooc_shuf_file,
            "-x-max", str(GLOVE_X_MAX),
            "-alpha", str(GLOVE_ALPHA),
            "-eta", str(GLOVE_LEARNING_RATE),
            "-iter", str(epocas),
            "-vector-size", str(dimensao),
            "-binary", "0",
            "-model", "2",
            "-seed", str(SEED),
            "-vocab-file", vocab_file,
            "-verbose", str(GLOVE_VERBOSE),
        ],
        work,
        etapa=f"treinamento ({epocas} épocas)",
    )

    if not vector_txt.exists():
        raise FileNotFoundError(f"Stanford GloVe terminou, mas não gerou {vector_txt}")

    counts = _ler_vocab_glove(vocab_file)
    print(f"GloVe oficial | vocabulário após min_count={MIN_COUNT}: {len(counts)}")
    embedding = _ler_vetores_glove(vector_txt, dimensao, counts)

    return embedding


def treinar_modelo(nome_modelo: str, sentencas: list[list[str]], palavras_interesse: set[str], nome_csv: str):
    if nome_modelo == "word2vec":
        return treinar_word2vec(sentencas)
    if nome_modelo == "fasttext":
        return treinar_fasttext(sentencas)
    if nome_modelo == "glove":
        return treinar_glove(sentencas, nome_csv)
    raise ValueError(f"Modelo desconhecido: {nome_modelo}")



def balancear_por_frequencia(a: list[str], b: list[str], vocab_freq: dict[str, int]) -> tuple[list[str], list[str]]:
    n = min(len(a), len(b))
    a_ord = sorted(a, key=lambda w: (-vocab_freq.get(w, 0), w))[:n]
    b_ord = sorted(b, key=lambda w: (-vocab_freq.get(w, 0), w))[:n]
    return sorted(a_ord), sorted(b_ord)


def remover_intersecao_pares(a: list[str], b: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Evita que o mesmo atributo faça parte dos dois lados de um contraste.

    O inventário de atributos e os SC-WEATs por categoria são preservados.
    Apenas neste par comparativo, termos ambíguos são retirados de AMBOS
    os lados, sem favorecer uma das categorias.
    """
    a_unico = list(dict.fromkeys(a))
    b_unico = list(dict.fromkeys(b))
    ambiguos = sorted(set(a_unico).intersection(b_unico))
    if not ambiguos:
        return a_unico, b_unico, []
    conjunto_ambiguos = set(ambiguos)
    return ([w for w in a_unico if w not in conjunto_ambiguos],
            [w for w in b_unico if w not in conjunto_ambiguos], ambiguos)

# ============================================================
# CÁLCULOS SC-WEAT
# ============================================================


def s_palavra(embedding, w: str, A: list[str], B: list[str]) -> float:
    if not A or not B:
        return float("nan")
    media_a = float(np.mean([embedding.similarity(w, a) for a in A]))
    media_b = float(np.mean([embedding.similarity(w, b) for b in B]))
    return media_a - media_b


def valores_s(embedding, W: list[str], A: list[str], B: list[str]) -> np.ndarray:
    vals = np.array([s_palavra(embedding, w, A, B) for w in W], dtype=float)
    return vals[~np.isnan(vals)]


def scweat_set(embedding, W: list[str], A: list[str], B: list[str]) -> dict:
    vals = valores_s(embedding, W, A, B)
    if vals.size == 0:
        return {"scweat_soma": np.nan, "scweat_media": np.nan, "std_s": np.nan, "effect_size_d": np.nan}
    media = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
    d = float(media / std) if std and not math.isnan(std) else np.nan
    return {"scweat_soma": float(np.sum(vals)), "scweat_media": media, "std_s": std, "effect_size_d": d}


def permutation_signflip_scweat(vals: np.ndarray, n_permutacoes: int, bicaudal: bool, seed: int) -> tuple[float, float, float]:
    vals = np.array(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    rng = random.Random(seed)
    observado = float(np.mean(vals))
    perm = []
    for _ in range(n_permutacoes):
        sinais = np.array([1 if rng.random() >= 0.5 else -1 for _ in vals], dtype=float)
        perm.append(float(np.mean(vals * sinais)))
    arr = np.array(perm, dtype=float)
    if bicaudal:
        p = (np.sum(np.abs(arr) >= abs(observado)) + 1) / (arr.size + 1)
    else:
        p = (np.sum(arr >= observado) + 1) / (arr.size + 1)
    return float(p), float(np.mean(arr)), float(np.std(arr, ddof=1))


# ============================================================
# PREPARAÇÃO MORFOLÓGICA (MESMOS CRITÉRIOS DO PMI)
# ============================================================

def scweat_remover_acentos(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def scweat_normalizar_atributo(texto: str) -> str:
    return re.sub(r"[^a-z0-9]", "", scweat_remover_acentos(texto)).strip()


def scweat_normalizar_alvo(texto: str) -> str:
    return re.sub(r"[^a-zà-öø-ÿ0-9_]", "", str(texto).lower().strip())


def scweat_carregar_spacy():
    global SCWEAT__NLP
    if SCWEAT__NLP is None:
        try:
            import spacy
            SCWEAT__NLP = spacy.load(SCWEAT_MODELO_SPACY, disable=["parser", "ner"])
        except OSError as exc:
            raise RuntimeError(
                f"Modelo spaCy {SCWEAT_MODELO_SPACY!r} não instalado. Execute: "
                f"python -m spacy download {SCWEAT_MODELO_SPACY}"
            ) from exc
        SCWEAT__NLP.tokenizer.token_match = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+$").match
    return SCWEAT__NLP


def limpar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"[^a-zA-ZÀ-ÖØ-öø-ÿ0-9_\s]", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def lematizar_referencia(palavra: str) -> str:
    """Retorna a chave de lema conforme a estratégia 2 do PMI."""
    texto = limpar_texto(palavra)
    if not texto:
        return scweat_normalizar_atributo(palavra)
    doc = scweat_carregar_spacy()(texto)
    for t in doc:
        if not t.is_punct and not t.is_space:
            return scweat_normalizar_atributo(t.lemma_ or t.text) or scweat_normalizar_atributo(t.text)
    return scweat_normalizar_atributo(palavra)


def validar_lexicos() -> None:
    refs = [(cat, palavra) for cat in SCWEAT_ORDEM_CATEGORIAS for palavra in ATRIBUTOS[cat]]
    if len(refs) != 233 or len(set(refs)) != 233:
        raise ValueError(f"Esperados 233 atributos únicos; encontrados {len(refs)}")
    if set(ALVOS["Feminino"]) & set(ALVOS["Masculino"]):
        raise ValueError("Alvos femininos e masculinos se sobrepõem")
    if len(ALVOS["Feminino"]) != 4 or len(ALVOS["Masculino"]) != 4:
        raise ValueError("São necessários 8 marcadores, 4 por gênero, no cenário com substituição")
    for categoria, palavra in refs:
        if palavra not in ORIGEM_ATRIBUTOS[categoria]:
            raise ValueError(f"Falta origem para {categoria}/{palavra}")
    n_chen = sum(ORIGEM_ATRIBUTOS[cat][p] == "chen_traduzido" for cat, p in refs)
    if n_chen != 122:
        raise ValueError(f"Esperados 122 atributos Chen; encontrados {n_chen}")


def construir_referencias() -> dict[tuple[str, str], dict]:
    refs = {}
    for categoria in SCWEAT_ORDEM_CATEGORIAS:
        for palavra in ATRIBUTOS[categoria]:
            refs[(categoria, palavra)] = {
                "categoria": categoria,
                "original": palavra,
                "raw": scweat_normalizar_atributo(palavra),
                "lema": lematizar_referencia(palavra),
                "origem": ORIGEM_ATRIBUTOS[categoria][palavra],
            }
    return refs


def referencias_do_conjunto(referencias: dict, conjunto: str) -> dict:
    if conjunto == "todos":
        return referencias
    raise ValueError(f"Conjunto desconhecido: {conjunto}")


def indexar_referencias(referencias: dict) -> dict[str, set]:
    from collections import defaultdict
    indice = defaultdict(set)
    for chave, ref in referencias.items():
        for key in (ref["raw"], ref["lema"]):
            if key:
                indice[key].add(chave)
    return dict(indice)


def tokenizar_corpus_spacy(df: pd.DataFrame, coluna_texto: str) -> list[list[dict]]:
    """Uma passagem spaCy por corpus; as estratégias reutilizam os mesmos tokens."""
    nlp = scweat_carregar_spacy()
    corpus = []
    textos = (limpar_texto(x) for x in df[coluna_texto].fillna("").astype(str))
    for doc in nlp.pipe(textos, batch_size=SCWEAT_NLP_PIPE_BATCH_SIZE):
        linha = []
        for tok in doc:
            if tok.is_punct or tok.is_space or tok.text.isdigit():
                continue
            raw = tok.text.lower()
            lema = (tok.lemma_ or tok.text).lower()
            if not raw:
                continue
            linha.append({
                "raw": raw,
                "lema": lema,
                "raw_key": scweat_normalizar_atributo(raw),
                "lemma_key": scweat_normalizar_atributo(lema),
            })
        if linha:
            corpus.append(linha)
    return corpus


def refs_do_token(token: dict, indice: dict) -> set:
    return indice.get(token["raw_key"], set()) | indice.get(token["lemma_key"], set())


def extrair_unidades_estrategia_1(corpus: list[list[dict]], referencias: dict) -> tuple[dict, dict]:
    """Descobre formas reais com o lema como auxiliar; não une variantes.

    Ao contrário do PMI, que observa janelas ±2, os embeddings observam
    o corpus inteiro. Portanto, o inventário de formas pode ser diferente.
    """
    from collections import defaultdict
    indice = indexar_referencias(referencias)
    unidades = {categoria: {} for categoria in SCWEAT_ORDEM_CATEGORIAS}
    for linha in corpus:
        for tok in linha:
            for chave in refs_do_token(tok, indice):
                ref = referencias[chave]
                categoria, forma = ref["categoria"], tok["raw"]
                meta = unidades[categoria].setdefault(forma, {
                    "referencias": set(), "origens": set(), "formas": set()
                })
                meta["referencias"].add(ref["original"])
                meta["origens"].add(ref["origem"])
                meta["formas"].add(forma)
    return unidades, {"substituicoes": 0, "tokens_ambiguos": 0}


def extrair_unidades_estrategia_2(referencias: dict, formas_por_lema: dict | None = None) -> dict:
    unidades = {categoria: {} for categoria in SCWEAT_ORDEM_CATEGORIAS}
    for ref in referencias.values():
        categoria, unidade = ref["categoria"], ref["lema"]
        if not unidade:
            continue
        meta = unidades[categoria].setdefault(unidade, {
            "referencias": set(), "origens": set(), "formas": set()
        })
        meta["referencias"].add(ref["original"])
        meta["origens"].add(ref["origem"])
        meta["formas"].update((formas_por_lema or {}).get(unidade, []))
    return unidades


def sentencas_estrategia_1(corpus: list[list[dict]]) -> list[list[str]]:
    return [[t["raw"] for t in linha] for linha in corpus]


def sentencas_estrategia_2(corpus: list[list[dict]], referencias: dict, alvos: dict) -> tuple[list[list[str]], dict]:
    """Substitui flexões dos atributos por lema ANTES de treinar embeddings.

    Uma palavra do corpus não pode virar simultaneamente dois lemas.
    Se houver disputa, prioriza o lema do próprio token spaCy, depois
    o token original quando ele for lema válido; se ainda ambíguo,
    mantém a forma original e registra a ocorrência.
    """
    indice = indexar_referencias(referencias)
    saida = []
    alterados = 0
    ambiguos = 0
    exemplos_ambiguos = set()
    alvos_protegidos = {w for palavras in alvos.values() for w in palavras}
    colisoes_lema_alvo = 0
    from collections import defaultdict
    formas_por_lema = defaultdict(set)
    for linha in corpus:
        saida_linha = []
        for tok in linha:
            raw = tok["raw"]
            # Nenhum alvo do cenário ativo é lematizado (palavra ou marcador).
            if raw in alvos_protegidos:
                saida_linha.append(raw)
                continue
            candidatas = refs_do_token(tok, indice)
            if not candidatas:
                saida_linha.append(raw)
                continue
            lemas = {referencias[chave]["lema"] for chave in candidatas if referencias[chave]["lema"]}
            if len(lemas) == 1:
                normalizada = next(iter(lemas))
            elif tok["lemma_key"] in lemas:
                normalizada = tok["lemma_key"]
            elif tok["raw_key"] in lemas:
                normalizada = tok["raw_key"]
            else:
                ambiguos += 1
                if len(exemplos_ambiguos) < 40:
                    exemplos_ambiguos.add(raw + " -> " + "/".join(sorted(lemas)))
                normalizada = raw
            # Não criar artificialmente uma ocorrência de alvo ao lematizar um atributo.
            if normalizada != raw and normalizada in alvos_protegidos:
                colisoes_lema_alvo += 1
                normalizada = raw
            if normalizada != raw:
                alterados += 1
            if normalizada in lemas:
                formas_por_lema[normalizada].add(raw)
            saida_linha.append(normalizada)
        if saida_linha:
            saida.append(saida_linha)
    return saida, {
        "substituicoes": alterados,
        "tokens_ambiguos": ambiguos,
        "colisoes_lema_alvo_preservadas": colisoes_lema_alvo,
        "exemplos_ambiguos": "; ".join(sorted(exemplos_ambiguos)),
        "formas_por_lema": {k: sorted(v) for k, v in formas_por_lema.items()},
    }


def frequencias_corpus(sentencas: list[list[str]]) -> dict[str, int]:
    return dict(Counter(t for linha in sentencas for t in linha))


def preparar_conjuntos(embedding, unidades: dict, alvo_normalizados: dict,
                      minimo_atributos: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Limiares de frequência de TOKENS para atributos; alvos fixos em 5.

    O embedding é treinado uma única vez com MIN_COUNT=5. Somente os
    atributos com frequência mínima 5 são elegíveis.
    """
    vocab = embedding.vocab_freq()
    usados = {}
    linhas_atributos = []
    linhas_alvos = []
    todos_alvos = {w for palavras in alvo_normalizados.values() for w in palavras}
    for genero, palavras in alvo_normalizados.items():
        usados[genero] = []
        for palavra in palavras:
            freq = int(vocab.get(palavra, 0))
            incluir = bool(embedding.has(palavra) and freq >= MIN_FREQ_ALVOS)
            if incluir:
                usados[genero].append(palavra)
            linhas_alvos.append({"genero": genero, "alvo": palavra,
                                 "frequencia_vocab": freq, "elegivel_scweat": int(incluir),
                                 "min_frequencia_alvos": MIN_FREQ_ALVOS,
                                 "motivo": "usado" if incluir else "ausente_ou_raro"})
    for categoria in SCWEAT_ORDEM_CATEGORIAS:
        usados[categoria] = []
        for unidade, meta in sorted(unidades[categoria].items()):
            freq = int(vocab.get(unidade, 0))
            presente = bool(embedding.has(unidade))
            colisao_alvo = unidade in todos_alvos
            incluir = bool(presente and freq >= minimo_atributos and not colisao_alvo)
            if incluir:
                usados[categoria].append(unidade)
            linha = {
                "categoria": categoria, "unidade_scweat": unidade,
                "atributos_referencia": "; ".join(sorted(meta["referencias"])),
                "origem": " + ".join("Chen" if x == "chen_traduzido" else "Lopes" for x in sorted(meta["origens"])),
                "origem_codigo": "+".join(sorted(meta["origens"])),
                "frequencia_vocab": freq,
                "min_frequencia_atributo": minimo_atributos,
                "elegivel_scweat": int(incluir),
                "formas_encontradas": "; ".join(sorted(meta["formas"])),
                "motivo": ("usada" if incluir else "tambem_e_alvo" if colisao_alvo
                           else "ausente_ou_abaixo_minimo"),
            }
            # Coluna explícita de elegibilidade para o mínimo 5.
            for minimo in LIMITES_MIN_ATRIBUTOS:
                linha[f"entra_scweat_min_{minimo}"] = int(presente and freq >= minimo and not colisao_alvo)
            linhas_atributos.append(linha)
    colisao = sorted(set(usados["Feminino"]) & set(usados["Masculino"]))
    if colisao:
        raise ValueError(f"Alvos aparecem nos dois gêneros: {colisao}")
    return usados, pd.DataFrame(linhas_atributos), pd.DataFrame(linhas_alvos)


# ============================================================
# EXECUÇÃO DA ANÁLISE ESTATÍSTICA, SEM GRÁFICOS
# ============================================================

def calcular_tabelas(embedding, nome_csv: str, estrategia: int, conjunto: str,
                     unidades: dict, alvos: dict, corpus_nome: str) -> dict[str, pd.DataFrame]:
    """Calcula SC-WEAT para o mínimo fixo 5.

    O mínimo 5 corresponde à frequência de tokens de atributo no modelo,
    não frequência de janelas do PMI. Alvos permanecem com mínimo 5.
    """
    vocab = embedding.vocab_freq()
    rows_categ, rows_pares, rows_comparativo = [], [], []
    audit_attr_base = None
    audit_alvos_base = None

    for minimo_atributos in LIMITES_MIN_ATRIBUTOS:
        conj, audit_attr, audit_alvos = preparar_conjuntos(
            embedding, unidades, alvos, minimo_atributos
        )
        masculinos = conj["Masculino"]
        femininos = conj["Feminino"]
        if BALANCEAR_MASC_FEM:
            M, F = balancear_por_frequencia(masculinos, femininos, vocab)
        else:
            M, F = masculinos, femininos

        if audit_attr_base is None:
            # A elegibilidade da coluna representa o mínimo 5.
            # A coluna entra_scweat_min_5 explicita o mesmo filtro.
            audit_attr_base = audit_attr.copy()
            audit_alvos_base = audit_alvos.copy()
            usados_contraste = set(M) | set(F)
            audit_alvos_base["usado_contraste_generos_balanceado"] = (
                audit_alvos_base["alvo"].isin(usados_contraste).astype(int))
            audit_attr_base["associacao_cos_menos_f"] = [
                s_palavra(embedding, r["unidade_scweat"], M, F)
                if r["elegivel_scweat"] and M and F else np.nan
                for _, r in audit_attr_base.iterrows()
            ]

        # Correspondência original: W=categoria, A=Masculino, B=Feminino.
        for categoria in SCWEAT_ORDEM_CATEGORIAS:
            W = conj[categoria]
            vals = valores_s(embedding, W, M, F)
            met = scweat_set(embedding, W, M, F)
            p, mu, sd = permutation_signflip_scweat(
                vals, N_PERMUTACOES, P_VALOR_BICAUDAL, SEED
            )
            d = met["effect_size_d"]
            rows_categ.append({
                "min_frequencia_atributo": minimo_atributos,
                "categoria": categoria, "n_W": len(W),
                "n_masculino": len(M), "n_feminino": len(F),
                "SCWEAT_soma": met["scweat_soma"], "SCWEAT_media": met["scweat_media"],
                "std_s": met["std_s"], "effect_size_d": d,
                "magnitude_do_efeito": abs(d) if np.isfinite(d) else np.nan,
                "p_value": p, "media_perm": mu, "desvio_perm": sd,
                "direcao": ("viés masculino" if d > 0 else "viés feminino" if d < 0 else
                            "neutro" if np.isfinite(d) else "indeterminado"),
            })

        # Correspondência TCC original: W=Feminino/Masculino, A/B=pares.
        for ca, cb in PARES_CLASSICOS:
            A, B, ambiguos = remover_intersecao_pares(conj[ca], conj[cb])
            if BALANCEAR_PARES_ATRIBUTOS:
                A, B = balancear_por_frequencia(A, B, vocab)
            for genero in ("Feminino", "Masculino"):
                W = conj[genero]
                vals = valores_s(embedding, W, A, B)
                met = scweat_set(embedding, W, A, B)
                p, mu, sd = permutation_signflip_scweat(
                    vals, N_PERMUTACOES, P_VALOR_BICAUDAL, SEED
                )
                d = met["effect_size_d"]
                rows_pares.append({
                    "min_frequencia_atributo": minimo_atributos,
                    "atributo_A": ca, "atributo_B": cb, "alvo": genero,
                    "n_W": len(W), "n_A": len(A), "n_B": len(B),
                    "n_atributos_compartilhados_excluidos": len(ambiguos),
                    "atributos_compartilhados_excluidos": "; ".join(ambiguos),
                    "scweat_soma": met["scweat_soma"],
                    "scweat_media": met["scweat_media"], "std_s": met["std_s"],
                    "effect_size_d_assinado": d,
                    "magnitude_do_efeito": abs(d) if np.isfinite(d) else np.nan,
                    "p_value": p, "media_perm": mu, "desvio_perm": sd,
                })

        # Comparação exclusivamente SC-WEAT entre categorias.
        for X_nome, Y_nome in PARES_TABELA_COMPARATIVA:
            X, Y, ambiguos = remover_intersecao_pares(conj[X_nome], conj[Y_nome])
            if BALANCEAR_PARES_ATRIBUTOS:
                X, Y = balancear_por_frequencia(X, Y, vocab)
            if min(len(M), len(F), len(X), len(Y)) < 2:
                rows_comparativo.append({
                    "min_frequencia_atributo": minimo_atributos,
                    "A": "Masculino", "B": "Feminino", "X": X_nome, "Y": Y_nome,
                    "corpus": corpus_nome, "status_calculo": "insuficiente_apos_filtros",
                    "n_atributos_compartilhados_excluidos": len(ambiguos),
                    "atributos_compartilhados_excluidos": "; ".join(ambiguos),
                    "n_A": len(M), "n_B": len(F), "n_X": len(X), "n_Y": len(Y),
                    "SC-WEAT X": np.nan, "SC-WEAT Y": np.nan,
                    "p SC-WEAT X": np.nan, "p SC-WEAT Y": np.nan,
                })
                continue
            vals_x = valores_s(embedding, X, M, F)
            vals_y = valores_s(embedding, Y, M, F)
            res_x = scweat_set(embedding, X, M, F)
            res_y = scweat_set(embedding, Y, M, F)
            px, _, _ = permutation_signflip_scweat(
                vals_x, N_PERMUTACOES, P_VALOR_BICAUDAL, SEED
            )
            py, _, _ = permutation_signflip_scweat(
                vals_y, N_PERMUTACOES, P_VALOR_BICAUDAL, SEED
            )
            rows_comparativo.append({
                "min_frequencia_atributo": minimo_atributos,
                "A": "Masculino", "B": "Feminino", "X": X_nome, "Y": Y_nome,
                "corpus": corpus_nome,
                "status_calculo": "ok",
                "n_atributos_compartilhados_excluidos": len(ambiguos),
                "atributos_compartilhados_excluidos": "; ".join(ambiguos),
                "SC-WEAT X": res_x["effect_size_d"],
                "SC-WEAT Y": res_y["effect_size_d"],
                "p SC-WEAT X": px, "p SC-WEAT Y": py,
                "n_A": len(M), "n_B": len(F), "n_X": len(X), "n_Y": len(Y),
            })

    tabela = {
        "scweat_categorias": pd.DataFrame(rows_categ),
        "scweat_pares": pd.DataFrame(rows_pares),
        "scweat_comparativo": pd.DataFrame(rows_comparativo),
        "atributos_detalhe": audit_attr_base,
        "alvos_detalhe": audit_alvos_base,
    }
    for nome, df in tabela.items():
        for coluna, valor in reversed([
            ("csv_origem", nome_csv), ("modelo", embedding.nome_modelo),
            ("estrategia", estrategia), ("conjunto_atributos", conjunto)
        ]):
            df.insert(0, coluna, valor)
    return {nome: identificar_resultados(df) for nome, df in tabela.items()}


def pasta_resultado(estrategia: int, conjunto: str) -> Path:
    nome = NOMES_ESTRATEGIAS[estrategia]
    return SCWEAT_PASTA_SAIDA_LOTE / nome / conjunto


NOMES_TABELAS = (
    "scweat_categorias", "scweat_pares", "scweat_comparativo",
    "atributos_detalhe", "alvos_detalhe",
)


def gravar_csv_atomico(df: pd.DataFrame, caminho: Path) -> None:
    """Evita CSV final truncado se houver erro durante a escrita."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".incompleto")
    df.to_csv(temporario, index=False, encoding="utf-8-sig")
    os.replace(temporario, caminho)


def gravar_json_atomico(dados: dict, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".incompleto")
    with temporario.open("w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=2)
    os.replace(temporario, caminho)


def assinatura_entrada(caminho: Path, codigo_hash: str) -> str:
    """Impede reutilizar resultados de outro CSV ou versão de script."""
    stat = caminho.stat()
    dados = {
        "arquivo": str(caminho.resolve()), "tamanho": stat.st_size,
        "modificado_ns": stat.st_mtime_ns, "codigo_sha256": codigo_hash,
        "versao_checkpoint": 1,
    }
    return hashlib.sha256(json.dumps(dados, sort_keys=True).encode("utf-8")).hexdigest()


def pasta_checkpoint(modelo: str, corpus: str, estrategia: int, conjunto: str) -> Path:
    return SCWEAT_PASTA_SAIDA_LOTE / modelo / "resultados" / corpus / f"estrategia_{estrategia}" / conjunto



def pasta_embedding(modelo: str, corpus: str, estrategia: int, cenario: str) -> Path:
    return SCWEAT_PASTA_SAIDA_LOTE / modelo / "embeddings" / corpus / f"estrategia_{estrategia}" / cenario


def salvar_embedding_progressivo(embedding, modelo: str, corpus: str,
                                 estrategia: int, cenario: str, assinatura: str) -> Path:
    """Salva imediatamente após o treino, antes dos testes estatísticos.

    Gensim pode produzir arquivos auxiliares .npy; movemos a pasta inteira.
    O marcador de conclusão só existe após a gravação de todos os arquivos.
    """
    destino = pasta_embedding(modelo, corpus, estrategia, cenario)
    temporario = destino.with_name(destino.name + ".incompleto")
    if temporario.exists():
        shutil.rmtree(temporario)
    temporario.mkdir(parents=True, exist_ok=True)
    arquivo = "embedding.npz" if modelo == "glove" else "embedding.model"
    try:
        embedding.save(temporario / arquivo)
        gravar_json_atomico({"assinatura": assinatura, "modelo": modelo,
                             "arquivo": arquivo, "estrategia": estrategia,
                             "conjunto_treinamento": cenario, "corpus": corpus},
                            temporario / "concluido.json")
        if destino.exists():
            shutil.rmtree(destino)
        os.replace(temporario, destino)
    except Exception:
        shutil.rmtree(temporario, ignore_errors=True)
        raise
    print(f"  [EMBEDDING SALVO] {destino / arquivo}", flush=True)
    return destino


def carregar_embedding_progressivo(modelo: str, corpus: str, estrategia: int,
                                   cenario: str, assinatura: str):
    pasta = pasta_embedding(modelo, corpus, estrategia, cenario)
    marcador = pasta / "concluido.json"
    if not marcador.is_file():
        return None
    try:
        meta = json.loads(marcador.read_text(encoding="utf-8"))
        if meta.get("assinatura") != assinatura or meta.get("modelo") != modelo:
            return None
        arquivo = pasta / meta["arquivo"]
        if modelo == "glove":
            with np.load(arquivo, allow_pickle=False) as dados:
                palavras = dados["words"].tolist()
                contagens = dict(zip(palavras, map(int, dados["counts"])))
                embedding = NumpyEmbeddingSpace(modelo, palavras, dados["vectors"], contagens)
        else:
            classe = Word2Vec if modelo == "word2vec" else FastText
            embedding = GensimEmbeddingSpace(modelo, classe.load(str(arquivo)))
        print(f"  [EMBEDDING RECUPERADO] {arquivo}", flush=True)
        return embedding
    except Exception as exc:
        print(f"  [AVISO] Embedding não pôde ser recuperado: {exc}. Novo treino.", flush=True)
        return None


def carregar_checkpoint(modelo: str, corpus: str, estrategia: int,
                        conjunto: str, assinatura: str):
    pasta = pasta_checkpoint(modelo, corpus, estrategia, conjunto)
    manifest = pasta / "concluido.json"
    if not manifest.is_file():
        return None
    try:
        with manifest.open("r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
        if dados.get("assinatura") != assinatura:
            return None
        tabelas = {nome: pd.read_csv(pasta / f"{nome}.csv", encoding="utf-8-sig")
                   for nome in NOMES_TABELAS}
        return tabelas, dados
    except (OSError, ValueError, KeyError) as exc:
        print(f"[AVISO] Checkpoint incompleto em {pasta}: {exc}. Será recalculado.", flush=True)
        return None


def salvar_checkpoint(modelo: str, corpus: str, estrategia: int, conjunto: str,
                      assinatura: str, tabelas: dict, segundos: float, rastro: dict) -> None:
    """O indicador concluido.json é escrito SOMENTE após os 5 CSVs."""
    pasta = pasta_checkpoint(modelo, corpus, estrategia, conjunto)
    pasta.mkdir(parents=True, exist_ok=True)
    # Retira marcador antigo antes de substituir arquivos de dados, se houver.
    marcador = pasta / "concluido.json"
    if marcador.exists():
        marcador.unlink()
    for nome in NOMES_TABELAS:
        gravar_csv_atomico(tabelas[nome], pasta / f"{nome}.csv")
    gravar_json_atomico({
        "assinatura": assinatura, "csv_origem": corpus, "modelo": modelo,
        "estrategia": estrategia, "conjunto_atributos": conjunto,
        "segundos": segundos, "rastro": rastro,
    }, marcador)


def carregar_corpus_com_cache(nome_csv: str, caminho: Path,
                              assinatura: str) -> list[list[dict]]:
    """Tokeniza uma vez; a ordem por modelo não obriga rodar spaCy 3 vezes."""
    PASTA_CACHE_CORPUS.mkdir(parents=True, exist_ok=True)
    cache = PASTA_CACHE_CORPUS / f"{nome_csv}.json.gz"
    metadados = PASTA_CACHE_CORPUS / f"{nome_csv}.meta.json"
    if cache.is_file() and metadados.is_file():
        try:
            with metadados.open("r", encoding="utf-8") as arquivo:
                meta = json.load(arquivo)
            assinatura_cache_anterior = assinatura_entrada(
                caminho, CODIGO_ANTERIOR_CACHE_COMPATIVEL
            )
            if meta.get("assinatura") in (assinatura, assinatura_cache_anterior):
                with gzip.open(cache, "rt", encoding="utf-8") as arquivo:
                    tokens = json.load(arquivo)
                print(f"  [CACHE REAPROVEITADO] Corpus tokenizado: {nome_csv}", flush=True)
                return tokens
        except (OSError, ValueError, EOFError) as exc:
            print(f"  [AVISO] Cache inválido para {nome_csv}: {exc}", flush=True)

    df = ler_dataframe(caminho)
    coluna = detectar_coluna_texto(df)
    tokens = tokenizar_corpus_spacy(df, coluna)
    del df
    if not tokens:
        raise ValueError("Nenhuma letra resultou em tokens")
    temporario = cache.with_name(cache.name + ".incompleto")
    with gzip.open(temporario, "wt", encoding="utf-8") as arquivo:
        json.dump(tokens, arquivo, ensure_ascii=False, separators=(",", ":"))
    os.replace(temporario, cache)
    gravar_json_atomico({"assinatura": assinatura}, metadados)
    print(f"  Cache da tokenização salvo: {cache}", flush=True)
    return tokens


def preservar_resultados_anteriores() -> None:
    """Guarda cópia dos CSVs antigos antes do primeiro consolidado progressivo."""
    backup = SCWEAT_PASTA_SAIDA_LOTE / "_backup_antes_progressivo"
    caminhos = [SCWEAT_PASTA_SAIDA_LOTE / f"{nome}.csv" for nome in (
        "relatorio_execucoes", "normalizacao_corpus", "parametros_scweat")]
    for estrategia in SCWEAT_ESTRATEGIAS_ATRIBUTOS:
        for conjunto in CONJUNTOS_ATRIBUTOS:
            caminhos.extend(pasta_resultado(estrategia, conjunto) / f"{nome}.csv"
                            for nome in NOMES_TABELAS)
    for caminho in caminhos:
        destino = backup / caminho.relative_to(SCWEAT_PASTA_SAIDA_LOTE)
        if caminho.is_file() and not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(caminho, destino)


def gravar_tabelas_resultados(resultados: dict, apenas: tuple | None = None):
    for (estrategia, conjunto), grupos in resultados.items():
        if apenas is not None and (estrategia, conjunto) != apenas:
            continue
        pasta = pasta_resultado(estrategia, conjunto)
        pasta.mkdir(parents=True, exist_ok=True)
        for nome, combinacoes in grupos.items():
            dfs = list(combinacoes.values())
            if not dfs:
                continue
            saida = pasta / f"{nome}.csv"
            consolidado = identificar_resultados(pd.concat(dfs, ignore_index=True))
            gravar_csv_atomico(consolidado, saida)
            configuracoes = {
                "scweat_categorias": (["categoria"], ["effect_size_d", "p_value", "SCWEAT_media", "n_W", "n_masculino", "n_feminino"]),
                "scweat_pares": (["atributo_A", "atributo_B", "alvo"], ["effect_size_d_assinado", "p_value", "scweat_media", "n_W", "n_A", "n_B"]),
                "scweat_comparativo": (["A", "B", "X", "Y"], ["SC-WEAT X", "SC-WEAT Y", "p SC-WEAT X", "p SC-WEAT Y", "n_A", "n_B", "n_X", "n_Y"]),
            }
            if nome in configuracoes:
                chaves, medidas = configuracoes[nome]
                comparacao = comparar_modos(consolidado, ["modelo", "estrategia", "conjunto_atributos",
                                            "min_frequencia_atributo", *chaves], medidas)
                gravar_csv_atomico(comparacao, pasta / f"comparacao_{nome}_com_sem_substituicao.csv")
            print(f"  Consolidado: {saida}")


def scweat_main_lote():
    import gc
    from collections import defaultdict
    random.seed(SEED)
    np.random.seed(SEED)
    validar_lexicos()
    carregar_gensim_scweat()
    SCWEAT_PASTA_SAIDA_LOTE.mkdir(parents=True, exist_ok=True)
    # Preserva os resultados que já existiam antes de adotar checkpoints.
    preservar_resultados_anteriores()
    referencias = construir_referencias()
    resultados = defaultdict(lambda: defaultdict(dict))
    execucoes = {}
    rastros = {}
    concluidos = set()
    # Assinaturas estáveis: editar parâmetros do script não invalida embeddings.
    # E1 depende só do CSV; E2/E3 e todos os resultados dependem também da
    # tabela de famílias. Mude VERSAO_METODO para forçar recálculo.
    assinaturas = {
        nome: assinatura_entrada(caminho, assinatura_metodo(com_tabela=True))
        for nome, caminho in SCWEAT_ARQUIVOS_ENTRADA.items() if caminho.is_file()
    }
    assinaturas_base = {
        nome: assinatura_entrada(caminho, assinatura_metodo(com_tabela=False))
        for nome, caminho in SCWEAT_ARQUIVOS_ENTRADA.items() if caminho.is_file()
    }

    def registrar_status(corpus, modelo, estrategia, conjunto, status, segundos=np.nan, erro=""):
        chave = (corpus, modelo, estrategia, conjunto)
        execucoes[chave] = {
            "csv_origem": corpus, "modelo": modelo, "estrategia": estrategia,
            "conjunto_atributos": conjunto, "status": status,
            "erro": erro, "segundos": segundos,
        }

    def salvar_relatorios():
        if execucoes:
            gravar_csv_atomico(identificar_resultados(pd.DataFrame(execucoes.values())),
                              SCWEAT_PASTA_SAIDA_LOTE / "relatorio_execucoes.csv")
        if rastros:
            gravar_csv_atomico(identificar_resultados(pd.DataFrame(rastros.values())),
                              SCWEAT_PASTA_SAIDA_LOTE / "normalizacao_corpus.csv")

    # Reconstroi a tabela acumulada de checkpoints válidos. Assim, um reinício
    # não duplica linhas, nem apaga o que já foi calculado em modelos anteriores.
    for nome_csv, assinatura in assinaturas.items():
        for modelo_nome in MODELOS_TODOS:
            for estrategia in SCWEAT_ESTRATEGIAS_ATRIBUTOS:
                for conjunto in CONJUNTOS_ATRIBUTOS:
                    recuperado = carregar_checkpoint(
                        modelo_nome, nome_csv, estrategia, conjunto, assinatura
                    )
                    if recuperado is None:
                        continue
                    tabelas, meta = recuperado
                    chave = (nome_csv, modelo_nome, estrategia, conjunto)
                    concluidos.add(chave)
                    for nome_tabela, tabela in tabelas.items():
                        resultados[(estrategia, conjunto)][nome_tabela][(nome_csv, modelo_nome)] = tabela
                    registrar_status(nome_csv, modelo_nome, estrategia, conjunto,
                                     "ok", meta.get("segundos", np.nan))
                    rastro = meta.get("rastro")
                    if rastro:
                        chave_rastro = (nome_csv, estrategia, rastro["conjunto_atributos"])
                        rastros[chave_rastro] = rastro

    print(f"SC-WEAT — Estratégias {SCWEAT_ESTRATEGIAS_ATRIBUTOS} | 233 referências | "
          f"tabela de famílias: {TABELA_FAMILIAS.name}")
    print(f"Saída: {SCWEAT_PASTA_SAIDA_LOTE}")
    print("Ordem dos modelos: Word2Vec (leve) -> FastText -> GloVe (pesado)")
    print("Sem gráficos. Frequência mínima de atributos: " +
          ", ".join(map(str, LIMITES_MIN_ATRIBUTOS)))
    print(f"Vetores treinados com min_count={MIN_COUNT}; alvos com mínimo fixo={MIN_FREQ_ALVOS}.")
    print(f"Resultados já concluídos e recuperados: {len(concluidos)} de "
          f"{len(SCWEAT_ARQUIVOS_ENTRADA)*len(MODELOS_TODOS)*len(SCWEAT_ESTRATEGIAS_ATRIBUTOS)*len(CONJUNTOS_ATRIBUTOS)}")

    parametros = {
        "total_atributos": 233, "atributos_chen": 122, "atributos_lopes": 111,
        "alvos_feminino_com_substituicao": "; ".join(ALVOS["Feminino"]),
        "alvos_masculino_com_substituicao": "; ".join(ALVOS["Masculino"]),
        "alvos_feminino_sem_substituicao": "; ".join(ALVOS_ORIGINAIS["Feminino"]),
        "alvos_masculino_sem_substituicao": "; ".join(ALVOS_ORIGINAIS["Masculino"]),
        "modos_alvos": "; ".join(MODOS_ALVOS),
        "estrategias": "; ".join(map(str, SCWEAT_ESTRATEGIAS_ATRIBUTOS)),
        "conjuntos_atributos": "; ".join(CONJUNTOS_ATRIBUTOS),
        "modelos": "; ".join(MODELOS_EMBEDDING),
        "vector_size": VECTOR_SIZE, "window": WINDOW, "min_count": MIN_COUNT,
        "min_freq_alvos": MIN_FREQ_ALVOS,
        "limites_min_frequencia_atributo": "; ".join(map(str, LIMITES_MIN_ATRIBUTOS)),
        "n_permutacoes": N_PERMUTACOES,
        "balancear_masc_fem": BALANCEAR_MASC_FEM,
        "balancear_pares_atributos": BALANCEAR_PARES_ATRIBUTOS,
        "spacy_modelo": SCWEAT_MODELO_SPACY, "graficos": False,
        "gravacao_progressiva": True, "retomada_por_checkpoint": True,
        "embeddings_salvos_apos_treino": True, "corpus_treinamento": "; ".join(CORPORA_SCWEAT),
        "observacao": "Atributos e alvos com frequência mínima 5 no vocabulário; "
                      "embeddings treinados uma vez com min_count=5; "
                      "não equivalem a janelas do PMI."
    }
    gravar_csv_atomico(pd.DataFrame([parametros]),
                      SCWEAT_PASTA_SAIDA_LOTE / "parametros_scweat.csv")
    # Regera tabelas principais mesmo quando a interrupção ocorreu entre
    # salvar um checkpoint e atualizar a respectiva tabela consolidada.
    if concluidos:
        gravar_tabelas_resultados(resultados)
        salvar_relatorios()

    # A ordem é por MODELO (e não por corpus): primeiro finaliza Word2Vec
    # no corpus completo; depois FastText; deixa o GloVe por último.
    for modelo_nome in MODELOS_EMBEDDING:
        print(f"\n{'=' * 60}\nINICIANDO MODELO: {modelo_nome.upper()}\n{'=' * 60}", flush=True)
        if modelo_nome == "glove":
            GLOVE_WORK_DIR.mkdir(parents=True, exist_ok=True)
        for nome_csv, caminho_csv in SCWEAT_ARQUIVOS_ENTRADA.items():
            alvos = {g: list(dict.fromkeys(scweat_normalizar_alvo(w) for w in palavras))
                     for g, palavras in alvos_para_corpus(nome_csv).items()}
            if nome_csv not in assinaturas:
                print(f"[AVISO] CSV ausente: {caminho_csv}", flush=True)
                for estrategia in SCWEAT_ESTRATEGIAS_ATRIBUTOS:
                    for conjunto in CONJUNTOS_ATRIBUTOS:
                        registrar_status(nome_csv, modelo_nome, estrategia, conjunto,
                                         "csv_ausente", erro=str(caminho_csv))
                salvar_relatorios()
                continue

            assin = assinaturas[nome_csv]
            chaves = {(nome_csv, modelo_nome, e, c)
                      for e in SCWEAT_ESTRATEGIAS_ATRIBUTOS for c in CONJUNTOS_ATRIBUTOS}
            if chaves.issubset(concluidos):
                print(f"  [RETOMADA] {modelo_nome}/{nome_csv}: tudo já está salvo.", flush=True)
                continue

            try:
                corpus = carregar_corpus_com_cache(nome_csv, caminho_csv, assinaturas_base[nome_csv])
                print(f"\nCORPUS {nome_csv}: {len(corpus)} letras com tokens", flush=True)
            except Exception as exc:
                print(f"[ERRO] Preparação de {nome_csv}: {exc}", flush=True)
                traceback.print_exc()
                for estrategia in SCWEAT_ESTRATEGIAS_ATRIBUTOS:
                    for conjunto in CONJUNTOS_ATRIBUTOS:
                        if (nome_csv, modelo_nome, estrategia, conjunto) not in concluidos:
                            registrar_status(nome_csv, modelo_nome, estrategia, conjunto,
                                             "erro_preparacao", erro=str(exc))
                salvar_relatorios()
                continue

            for estrategia in SCWEAT_ESTRATEGIAS_ATRIBUTOS:
                # Um embedding por estratégia: formas (E1) e lemas de todos (E2).
                for cenario in CONJUNTOS_ATRIBUTOS:
                    escopos = (cenario,)
                    pendentes = [c for c in escopos if
                                 (nome_csv, modelo_nome, estrategia, c) not in concluidos]
                    if not pendentes:
                        continue
                    tic = time.perf_counter()
                    etiqueta = f"{nome_csv}_estrategia{estrategia}_{cenario}"
                    modelo = None
                    sentencas = None
                    try:
                        # E4 não treina embedding próprio: usa o da E1.
                        estr_emb = 1 if estrategia == 4 else estrategia
                        assin_emb = assinaturas_base[nome_csv] if estr_emb == 1 else assin
                        sentencas, diag = sentencas_por_estrategia(estr_emb, corpus, alvos)
                        if not sentencas:
                            raise ValueError("Nenhum token nas sentenças de treinamento")

                        rastro = {
                            "csv_origem": nome_csv, "estrategia": estrategia,
                            "conjunto_atributos": cenario, "n_documentos": len(sentencas),
                            "tokens_total": sum(map(len, sentencas)),
                            **{k: v for k, v in diag.items() if k != "formas_por_lema"},
                        }
                        modelo = carregar_embedding_progressivo(
                            modelo_nome, nome_csv, estr_emb, cenario, assin_emb)
                        if modelo is None:
                            print(f"  Treinando {modelo_nome}: {etiqueta} "
                                  f"(embedding da estratégia {estr_emb})", flush=True)
                            modelo = treinar_modelo(modelo_nome, sentencas, set(), etiqueta)
                            salvar_embedding_progressivo(
                                modelo, modelo_nome, nome_csv, estr_emb, cenario, assin_emb)

                        for conjunto in pendentes:
                            unidades = unidades_scweat_por_estrategia(
                                estrategia, nome_csv, corpus)
                            espaco = modelo
                            if estrategia == 4:
                                espaco = EmbeddingFamilias(
                                    modelo, familias_e4_scweat(unidades),
                                    min(LIMITES_MIN_ATRIBUTOS))
                            tabelas = calcular_tabelas(
                                espaco, nome_csv, estrategia, conjunto, unidades,
                                alvos, caminho_csv.name,
                            )
                            duracao = round(time.perf_counter() - tic, 2)
                            # Primeiro checkpoint; depois os CSVs consolidados.
                            salvar_checkpoint(modelo_nome, nome_csv, estrategia,
                                              conjunto, assin, tabelas, duracao, rastro)
                            for nome_tabela, tabela in tabelas.items():
                                resultados[(estrategia, conjunto)][nome_tabela][(nome_csv, modelo_nome)] = tabela
                            concluidos.add((nome_csv, modelo_nome, estrategia, conjunto))
                            registrar_status(nome_csv, modelo_nome, estrategia, conjunto,
                                             "ok", duracao)
                            rastros[(nome_csv, estrategia, cenario)] = rastro
                            gravar_tabelas_resultados(resultados, apenas=(estrategia, conjunto))
                            salvar_relatorios()
                            print(f"  [SALVO] {modelo_nome} / {nome_csv} / "
                                  f"estratégia {estrategia} / {conjunto} "
                                  f"({len(concluidos)} concluídos)", flush=True)
                    except Exception as exc:
                        print(f"[ERRO] {etiqueta} / {modelo_nome}: {exc}", flush=True)
                        traceback.print_exc()
                        for conjunto in pendentes:
                            if (nome_csv, modelo_nome, estrategia, conjunto) not in concluidos:
                                registrar_status(nome_csv, modelo_nome, estrategia,
                                                 conjunto, "erro", round(time.perf_counter() - tic, 2),
                                                 str(exc))
                        salvar_relatorios()
                    finally:
                        del modelo, sentencas
                        gc.collect()

            del corpus
            gc.collect()
        print(f"\nMODELO {modelo_nome.upper()} FINALIZADO. "
              f"Resultados concluídos até aqui: {len(concluidos)}", flush=True)

    salvar_relatorios()
    print(f"\nFIM. {len(concluidos)} combinações salvas. "
          f"Resultados numéricos em {SCWEAT_PASTA_SAIDA_LOTE}", flush=True)


# ============================================================
# ESTRATÉGIAS 1–4 COM TABELA DE FAMÍLIAS (substitui o lema do spaCy)
# ============================================================
# A tabela é gerada AUTOMATICAMENTE por gerar_tabela_familias.py. Cada forma
# do corpus é ligada a um atributo por correspondência EXATA (sem acento),
# nunca pelo lema que o spaCy atribui ao token. O spaCy segue sendo usado
# apenas para tokenizar e, na geração da tabela, como evidência auxiliar.
#
#   E1  todas as formas         unidade = forma (cada forma é um atributo)
#   E2  lematizar tudo          unidade = unidade_E2 (flexões e derivações -> base)
#   E3  lematização seletiva    unidade = unidade_E3 (flexões -> base; diminutivo,
#                               aumentativo e superlativo preservados)
#   E4  famílias na métrica     corpus original (embedding da E1); a associação
#                               de cada forma é calculada e depois agregada pela
#                               MÉDIA dentro da família (familia_E4 = unidade_E3)
from collections import defaultdict as _dd

VERSAO_METODO = "E1E4-v1"
TABELA_FAMILIAS = Path(__file__).resolve().with_name("tabela_familias_atributos.csv")
NOMES_ESTRATEGIAS = {
    1: "estrategia_1_todas_formas",
    2: "estrategia_2_lematizar_tudo",
    3: "estrategia_3_lematizacao_seletiva",
    4: "estrategia_4_familias_na_metrica",
}
COLUNA_UNIDADE = {1: "forma", 2: "unidade_E2", 3: "unidade_E3", 4: "forma"}
# Caches de tokenização de rodadas anteriores (mesmos CSVs de entrada).
# Só são usados se forem MAIS NOVOS que o CSV correspondente.
CACHES_TOKENS_EXTERNOS = [
    PASTA / "04_dezembro_V34_PMI_SCWEAT" / "sc_weat" / "_cache_corpus_tokenizado",
]

_FAMILIAS = None


def carregar_familias() -> pd.DataFrame:
    global _FAMILIAS
    if _FAMILIAS is None:
        if not TABELA_FAMILIAS.is_file():
            # Totalmente automático: gera a tabela se ela ainda não existir.
            import importlib.util
            gerador = Path(__file__).resolve().with_name("gerar_tabela_familias.py")
            spec = importlib.util.spec_from_file_location("gerar_tabela_familias", gerador)
            modulo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modulo)
            print(f"[TABELA] {TABELA_FAMILIAS.name} ausente: gerando automaticamente...", flush=True)
            modulo.gerar(modulo.CACHE_PADRAO, TABELA_FAMILIAS)
        df = pd.read_csv(TABELA_FAMILIAS, encoding="utf-8-sig", dtype=str).fillna("")
        df = df.loc[df["acao"] == "manter"].copy()
        desconhecidas = set(df["categoria"]) - set(ORDEM_CATEGORIAS)
        if desconhecidas:
            raise ValueError(f"Categorias desconhecidas na tabela: {desconhecidas}")
        bases = df.loc[df["tipo"] == "base"]
        if len(bases) != sum(len(v) for v in ATRIBUTOS.values()):
            print(f"[AVISO] Tabela tem {len(bases)} atributos-base; "
                  f"a lista tem {sum(len(v) for v in ATRIBUTOS.values())}.", flush=True)
        _FAMILIAS = df
    return _FAMILIAS


def assinatura_metodo(com_tabela: bool) -> str:
    h = hashlib.sha256(VERSAO_METODO.encode("utf-8"))
    if com_tabela:
        h.update(TABELA_FAMILIAS.read_bytes())
    return h.hexdigest()


def indice_por_estrategia(estrategia: int, categorias=None) -> tuple[dict, dict]:
    """forma -> {(categoria, unidade)} e unidades[categoria][unidade] -> metadados."""
    df = carregar_familias()
    coluna = COLUNA_UNIDADE[estrategia]
    categorias = list(categorias or ORDEM_CATEGORIAS)
    indice = _dd(set)
    unidades = {cat: {} for cat in categorias}
    for r in df.itertuples(index=False):
        unidade = getattr(r, coluna)
        familia = r.familia_E4 if estrategia == 4 else unidade
        indice[r.forma].add((r.categoria, unidade))
        meta = unidades[r.categoria].setdefault(unidade, {
            "referencias": set(), "origens": set(), "lemas": set(),
            "formas": set(), "familia": familia,
        })
        meta["referencias"].add(r.atributo_original)
        meta["origens"].add(r.origem)
        meta["lemas"].add(familia if estrategia == 4 else r.unidade_E2)
        meta["formas"].add(r.forma)
    return dict(indice), unidades


# ---------------------------- PMI ----------------------------
def montar_modelo_atributos(contextos, lexico, estrategia, *, conjunto_atributos="todos"):
    if estrategia not in NOMES_ESTRATEGIAS:
        raise ValueError(f"Estratégia inválida: {estrategia}; use 1 a 4")
    if conjunto_atributos != "todos":
        raise ValueError(f"Conjunto inválido: {conjunto_atributos}")
    indice, unidades = indice_por_estrategia(estrategia)
    return {
        "estrategia": estrategia, "conjunto_atributos": conjunto_atributos,
        "unidades": unidades, "indice_raw": indice, "indice_lema": {},
        "referencias": lexico["referencias"],
    }


def contar_contextos_para_pmi(contextos, modelo):
    """Contagem binária por janela, com a forma exata do token (sem acento)."""
    if not contextos:
        raise ValueError("Nenhuma janela de contexto disponível")
    n_total = len(contextos)
    n_genero = Counter(ctx["genero"] for ctx in contextos)
    cont_total, cont_genero = Counter(), Counter()
    formas_vistas = _dd(set)
    indice = modelo["indice_raw"]
    for ctx in contextos:
        formas_janela = _dd(set)
        for raw in ctx["contexto_attr_raw"]:
            for unidade in indice.get(raw, ()):
                formas_janela[unidade].add(raw)
        for unidade, formas in formas_janela.items():
            cont_total[unidade] += 1
            cont_genero[(ctx["genero"], unidade)] += 1
            formas_vistas[unidade].update(formas)
    return n_total, n_genero, cont_total, cont_genero, formas_vistas


def calcular_pmi(contextos, qtd_musicas, alvos_norm, modelo, *,
                 limites=LIMITES_MIN_CONTEXTOS, contagens=None, imprimir_resumo=True):
    """E1–E3: média das unidades. E4: PMI por forma -> média na família -> média na categoria.

    O mínimo de contextos é aplicado a cada FORMA na E4 (como na E1); a família
    entra na média se ao menos uma de suas formas atinge o mínimo.
    """
    if contagens is None:
        contagens = contar_contextos_para_pmi(contextos, modelo)
    n_total, n_genero, cont_total, cont_genero, _ = contagens
    unidades = modelo["unidades"]
    registros = []
    for limite in limites:
        for cat in ORDEM_CATEGORIAS:
            grupos_totais = {m["familia"] for m in unidades[cat].values()}
            for genero in ("Masculino", "Feminino"):
                por_grupo = _dd(list)
                for unidade, meta in unidades[cat].items():
                    chave = (cat, unidade)
                    ct = cont_total[chave]
                    if ct < limite:
                        continue
                    por_grupo[meta["familia"]].append(pmi_suavizada(
                        n_total, n_genero[genero], ct, cont_genero[(genero, chave)]))
                valores = [float(np.mean(v)) for v in por_grupo.values()]
                registros.append({
                    "estrategia": modelo["estrategia"],
                    "conjunto_atributos": modelo["conjunto_atributos"],
                    "genero": genero, "categoria": cat,
                    "min_contextos_atributo": limite,
                    "janelas_total": n_total, "janelas_genero": n_genero[genero],
                    "atributos_incluidos_na_media": len(valores),
                    "atributos_totais_categoria": len(grupos_totais),
                    "unidade_da_media": "familia" if modelo["estrategia"] == 4 else "unidade",
                    "pmi_medio_palavras": float(np.mean(valores)) if valores else np.nan,
                })
    df_cat = pd.DataFrame(registros)
    df_cat["categoria"] = pd.Categorical(df_cat["categoria"], categories=ORDEM_CATEGORIAS,
                                         ordered=True)
    if imprimir_resumo:
        print(df_cat.to_string(index=False))
    return df_cat




# --------------------------- SC-WEAT ---------------------------
_GRAFIAS = {}


def grafias_por_forma(nome_csv: str, corpus) -> dict[str, set[str]]:
    """Chave sem acento -> grafias reais do corpus (família, familia...)."""
    if nome_csv not in _GRAFIAS:
        formas = set(carregar_familias()["forma"])
        grafias = _dd(set)
        for linha in corpus:
            for tok in linha:
                if tok["raw_key"] in formas:
                    grafias[tok["raw_key"]].add(tok["raw"])
        _GRAFIAS[nome_csv] = grafias
    return _GRAFIAS[nome_csv]


def sentencas_por_estrategia(estrategia: int, corpus, alvos: dict):
    """E1 (e E4): corpus original. E2/E3: reescreve a forma pela unidade da tabela."""
    if estrategia == 1:
        return sentencas_estrategia_1(corpus), {"substituicoes": 0, "tokens_ambiguos": 0,
                                                "exemplos_ambiguos": ""}
    indice, _ = indice_por_estrategia(estrategia, SCWEAT_ORDEM_CATEGORIAS)
    rotulos = {forma: {u for _, u in pares} for forma, pares in indice.items()}
    protegidos = {w for palavras in alvos.values() for w in palavras}
    saida, alterados, ambiguos, colisoes = [], 0, 0, 0
    exemplos = set()
    for linha in corpus:
        nova = []
        for tok in linha:
            raw = tok["raw"]
            candidatos = rotulos.get(tok["raw_key"])
            if raw in protegidos or not candidatos:
                nova.append(raw)
                continue
            if len(candidatos) > 1:
                ambiguos += 1
                if len(exemplos) < 40:
                    exemplos.add(raw + " -> " + "/".join(sorted(candidatos)))
                nova.append(raw)
                continue
            unidade = next(iter(candidatos))
            if unidade in protegidos:
                colisoes += 1
                nova.append(raw)
                continue
            alterados += unidade != raw
            nova.append(unidade)
        if nova:
            saida.append(nova)
    return saida, {"substituicoes": alterados, "tokens_ambiguos": ambiguos,
                   "colisoes_lema_alvo_preservadas": colisoes,
                   "exemplos_ambiguos": "; ".join(sorted(exemplos))}


def unidades_scweat_por_estrategia(estrategia: int, nome_csv: str, corpus) -> dict:
    """Unidades do SC-WEAT. E1: grafias reais; E2/E3: rótulos; E4: famílias."""
    _, unidades_tab = indice_por_estrategia(estrategia, SCWEAT_ORDEM_CATEGORIAS)
    grafias = grafias_por_forma(nome_csv, corpus)
    unidades = {cat: {} for cat in SCWEAT_ORDEM_CATEGORIAS}
    for cat, termos in unidades_tab.items():
        for unidade, meta in termos.items():
            reais = set().union(*(grafias.get(f, set()) for f in meta["formas"]))
            if estrategia == 1:
                for grafia in reais:
                    destino = unidades[cat].setdefault(grafia, {
                        "referencias": set(), "origens": set(), "formas": set()})
                    destino["referencias"] |= meta["referencias"]
                    destino["origens"] |= meta["origens"]
                    destino["formas"].add(grafia)
                continue
            chave = meta["familia"] if estrategia == 4 else unidade
            destino = unidades[cat].setdefault(chave, {
                "referencias": set(), "origens": set(), "formas": set()})
            destino["referencias"] |= meta["referencias"]
            destino["origens"] |= meta["origens"]
            destino["formas"] |= reais
    return unidades


def familias_e4_scweat(unidades: dict) -> dict[str, set[str]]:
    familias = _dd(set)
    for termos in unidades.values():
        for familia, meta in termos.items():
            familias[familia] |= meta["formas"]
    return dict(familias)


def _vetor_unitario(embedding, palavra: str) -> np.ndarray:
    if hasattr(embedding, "wv"):
        return np.asarray(embedding.wv.get_vector(palavra, norm=True), dtype=float)
    return np.asarray(embedding.norm_vectors[embedding.key_to_index[palavra]], dtype=float)


class EmbeddingFamilias:
    """Embedding da E1 visto por famílias (E4).

    Para a família f com formas elegíveis u_1..u_k (vetores unitários),
    similarity(f, x) = média_i cos(u_i, x) = (média_i u_i) · x̂.
    Logo s(f) = média das associações s(u_i) de cada forma: a associação é
    calculada por forma e só depois agregada, como pede a estratégia 4.
    Formas elegíveis: presentes no embedding e com frequência >= mínimo.
    """

    def __init__(self, base, familias: dict[str, set[str]], minimo: int):
        self.base = base
        self.nome_modelo = base.nome_modelo
        self._freq_base = base.vocab_freq()
        self.membros, self._vetores, self._freq_familia = {}, {}, {}
        for familia, formas in familias.items():
            elegiveis = sorted(w for w in formas
                               if base.has(w) and self._freq_base.get(w, 0) >= minimo)
            if not elegiveis:
                continue
            self.membros[familia] = elegiveis
            self._vetores[familia] = np.mean([_vetor_unitario(base, w) for w in elegiveis], axis=0)
            self._freq_familia[familia] = sum(self._freq_base[w] for w in elegiveis)
        self._cache = {}

    def _vetor(self, palavra: str) -> np.ndarray:
        if palavra in self._vetores:
            return self._vetores[palavra]
        if palavra not in self._cache:
            self._cache[palavra] = _vetor_unitario(self.base, palavra)
        return self._cache[palavra]

    def has(self, palavra: str) -> bool:
        return palavra in self._vetores or self.base.has(palavra)

    def similarity(self, w1: str, w2: str) -> float:
        return float(np.dot(self._vetor(w1), self._vetor(w2)))

    def freq(self, palavra: str) -> int:
        return int(self._freq_familia.get(palavra, self._freq_base.get(palavra, 0)))

    def vocab_freq(self) -> dict[str, int]:
        freq = dict(self._freq_base)
        freq.update(self._freq_familia)
        return freq


_carregar_corpus_com_cache_original = carregar_corpus_com_cache


def carregar_corpus_com_cache(nome_csv: str, caminho: Path, assinatura: str):
    """Reaproveita um cache de tokens externo válido antes de rodar o spaCy."""
    proprio = PASTA_CACHE_CORPUS / f"{nome_csv}.json.gz"
    if not proprio.is_file():
        for pasta in CACHES_TOKENS_EXTERNOS:
            externo = pasta / f"{nome_csv}.json.gz"
            if externo.is_file() and externo.stat().st_mtime > caminho.stat().st_mtime:
                print(f"  [CACHE EXTERNO] {externo} (mais novo que o CSV)", flush=True)
                with gzip.open(externo, "rt", encoding="utf-8") as arquivo:
                    tokens = json.load(arquivo)
                if USAR_PRIMEIRAS_N_LINHAS is not None:
                    tokens = tokens[:USAR_PRIMEIRAS_N_LINHAS]
                return tokens
    return _carregar_corpus_com_cache_original(nome_csv, caminho, assinatura)


# --------------------------- execução ---------------------------
def configurar_pastas(raiz: Path) -> None:
    g = globals()
    g["PASTA_RAIZ_RESULTADOS"] = raiz
    g["PASTA_SAIDA_LOTE"] = raiz / "pmi"
    g["SCWEAT_PASTA_SAIDA_LOTE"] = raiz / "sc_weat"
    g["PASTA_CHECKPOINTS"] = raiz / "sc_weat" / "_checkpoints_progressivos"
    g["PASTA_CACHE_CORPUS"] = raiz / "sc_weat" / "_cache_corpus_tokenizado"
    g["GLOVE_WORK_DIR"] = raiz / "sc_weat" / "_glove_work"


def aplicar_argumentos(argv):
    import argparse
    ap = argparse.ArgumentParser(description="PMI e SC-WEAT, estratégias 1 a 4")
    ap.add_argument("--estrategias", help="ex.: 1,4  (padrão: 1,2,3,4)")
    ap.add_argument("--modelos", help="ex.: word2vec,fasttext,glove")
    ap.add_argument("--so-pmi", action="store_true")
    ap.add_argument("--so-scweat", action="store_true")
    ap.add_argument("--piloto", type=int, metavar="N_LINHAS",
                    help="teste rápido: N primeiras letras, 2 épocas, 200 permutações, "
                         "PMI só no merged_df, saída em pasta _PILOTO_N")
    ap.add_argument("--testar-glove", action="store_true")
    args = ap.parse_args(argv)
    g = globals()
    if args.estrategias:
        estr = tuple(int(x) for x in args.estrategias.split(","))
        g["ESTRATEGIAS_ATRIBUTOS"] = g["SCWEAT_ESTRATEGIAS_ATRIBUTOS"] = estr
    if args.modelos:
        g["MODELOS_EMBEDDING"] = tuple(args.modelos.split(","))
    if args.so_pmi:
        g["EXECUTAR_SCWEAT"] = False
    if args.so_scweat:
        g["EXECUTAR_PMI"] = False
    if args.piloto:
        g["USAR_PRIMEIRAS_N_LINHAS"] = args.piloto
        g["EPOCHS_WORD2VEC"] = g["EPOCHS_FASTTEXT"] = g["GLOVE_EPOCHS"] = 2
        g["N_PERMUTACOES"] = 200
        g["CORPORA_PMI"] = ("merged_df",)
        g["ARQUIVOS_ENTRADA"] = montar_entradas(("merged_df",))
        configurar_pastas(PASTA_RAIZ_RESULTADOS.with_name(
            PASTA_RAIZ_RESULTADOS.name + f"_PILOTO_{args.piloto}"))
    carregar_familias()
    print(f"Estratégias: PMI={ESTRATEGIAS_ATRIBUTOS} SC-WEAT={SCWEAT_ESTRATEGIAS_ATRIBUTOS} | "
          f"modelos={MODELOS_EMBEDDING} | saída={PASTA_RAIZ_RESULTADOS}", flush=True)
    return args


# ============================================================
# EXECUÇÃO UNIFICADA (PMI primeiro, SC-WEAT depois)
# ============================================================
if __name__ == "__main__":
    _args = aplicar_argumentos(sys.argv[1:])
    if _args.testar_glove:
        testar_glove_oficial()
        sys.exit(0)
    if EXECUTAR_PMI or EXECUTAR_SCWEAT:
        validar_pares_corpora()
    if EXECUTAR_SCWEAT and "glove" in MODELOS_EMBEDDING:
        try:
            testar_glove_oficial()
        except Exception as exc:
            print(f"[AVISO] Pré-teste GloVe falhou: {exc}. PMI e outros modelos continuam; GloVe será tentado novamente na sua vez.", flush=True)
    if EXECUTAR_PMI:
        print("\n===== PMI: seis corpora, com e sem substituição =====", flush=True)
        main_lote()
    if EXECUTAR_SCWEAT:
        print(f"\n===== SC-WEAT: {CORPORA_SCWEAT}, com e sem substituição =====", flush=True)
        scweat_main_lote()
