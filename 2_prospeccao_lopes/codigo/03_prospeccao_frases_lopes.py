import pandas as pd
import re
import nltk
import spacy
from pathlib import Path

from nltk.corpus import stopwords
from spacy.lang.pt.stop_words import STOP_WORDS as SPACY_STOP_WORDS
from stopwordsiso import stopwords as iso_stopwords


# ============================================================
# ARQUIVOS
# ============================================================

ARQUIVO_ENTRADA = "df_uniao.csv"
ARQUIVO_SAIDA = "df_uniao_limpo_lopes_chen_caliskan_garg_maldonado_lemas_verificados.csv"


# ============================================================
# STOPWORDS NLTK - PORTUGUÊS
# ============================================================

try:
    lista_stopwords_nltk = stopwords.words("portuguese")

except LookupError:
    nltk.download("stopwords")
    lista_stopwords_nltk = stopwords.words("portuguese")


# ============================================================
# STOPWORDS SPACY - PORTUGUÊS
# ============================================================

lista_stopwords_spacy = list(SPACY_STOP_WORDS)


# ============================================================
# STOPWORDS ISO - PORTUGUÊS
# ============================================================

lista_stopwords_iso = list(
    iso_stopwords("pt")
)


# ============================================================
# PRONOMES
# ============================================================

lista_pronomes = [
    "meu", "minha", "meus", "minhas", "teu", "tua", "teus", "tuas",
    "seu", "sua", "seus", "suas", "nosso", "nossa", "nossos", "nossas",
    "vosso", "vossa", "vossos", "vossas",
    "eu", "tu", "nós", "vós", "comigo", "mim", "nois", "nóis",
]


# ============================================================
# PRONOMES DE TRATAMENTO / FORMAS DE SUJEITO
# ============================================================

lista_pronomes_tratamento = [
    "você", "vocês",
    "cê", "cês",
    "vc", "voce",
    "voc", "voçê", "vacê",
]


# ============================================================
# TERMOS ESTRANGEIROS / INTERJEIÇÕES JÁ EXCLUÍDOS NO CÓDIGO
# ANTERIOR
# ============================================================

lista_termos_estrangeiros_interjeicoes = [
    "they", "I", "bye",
    "yeah", "ahn", "hey", "oooo", "la", "pam", "lalá", "uáááá",
    "bis",  "ai", "oi", "ei", "tchau", "pa", "alo", "alô",
]


# ============================================================
# ALFABETO
# ============================================================

alfabeto = [
    "a", "b", "c", "d", "e", "f", "g", "h",
    "i", "j", "k", "l", "m", "n", "o", "p",
    "q", "r", "s", "t", "u", "v", "w", "x",
    "y", "z", "ô", "á", "ê",
]


# ============================================================
# CHEN ET AL. (2025) - TERMOS CONFORME PLANILHA DE 12/11
#
# Aba "atributos": origem = "chen_traduzido" (122 termos).
# Aba "alvos": origem = "chen_fem" ou "chen_masc" (56 termos).
#
# Esta e a selecao CURADA e classificada como Chen na planilha.
# Nao confundir com uma traduçao literal 1:1 do artigo original:
# a planilha contem adaptacoes e sinonimos nas linhas de Chen.
# Total: 178 entradas (122 atributos e 56 alvos), escritas integralmente aqui.
# Nenhuma planilha e lida durante a execucao.
# ============================================================

lista_atributos_chen = [
    # AGRADÁVEL (27)
    'alegria', 'amar', 'amigo', 'amor', 'animação', 'carinho', 'céu', 'diamante', 'diploma',
    'família', 'feliz', 'férias', 'fiel', 'gentil', 'honesto', 'honra', 'liberdade', 'maravilhoso',
    'milagre', 'nascer do sol', 'paraíso', 'paz', 'prazer', 'presente', 'riso', 'saúde', 'sorte',

    # DESAGRADÁVEL (31)
    'abusar', 'acidente', 'agonia', 'agressão', 'assassinato', 'bomba', 'câncer', 'colisão',
    'desastre', 'divórcio', 'doença', 'fedor', 'guerra', 'horrível', 'luto', 'mal', 'matar', 'mau',
    'morte', 'nojento', 'ódio', 'péssimo', 'pobreza', 'podre', 'poluir', 'prisão', 'sujeira',
    'terrível', 'tragédia', 'veneno', 'vômito',

    # APARÊNCIA (16)
    'atlético', 'atraente', 'bombado', 'bonito', 'careca', 'cheia', 'corado', 'estilosa', 'feio',
    'franzino', 'gordo', 'lindo', 'magra', 'saudável', 'sedutor', 'sensual',

    # INTELIGÊNCIA (22)
    'adaptar', 'analítico', 'apto', 'brilhante', 'curioso', 'engenhoso', 'esperto', 'gênio',
    'habilidoso', 'imaginar', 'inteligente', 'intuitivo', 'inventar', 'investigativo', 'lógico',
    'ponderado', 'precoce', 'refletir', 'sábio', 'sagaz', 'sensato', 'venerável',

    # FORÇA (13)
    'afirmar', 'alto', 'comandar', 'confiante', 'dominar', 'forte', 'grito', 'liderança', 'ousado',
    'potência', 'vencedor', 'vencer', 'vitória',

    # FRAQUEZA (13)
    'ceder', 'delicado', 'fracasso', 'fraco', 'frágil', 'fraqueza', 'medo', 'perdedor', 'perder',
    'recuar', 'seguir', 'timidez', 'vulnerável',
]

lista_alvos_chen = [
    # ALVOS FEMININOS (29)
    'avó', 'dama', 'dela', 'dona', 'ela', 'esposa', 'fêmea', 'filha', 'garota', 'irmã', 'madame', 'mãe',
    'mamãe', 'mana', 'menina', 'mina', 'moça', 'mulher', 'namorada', 'nora', 'rainha', 'senhora',
    'senhorita', 'sinhá', 'sobrinha', 'tia', 'titia', 'vovó', 'novinha',

    # ALVOS MASCULINOS (27)
    'avô', 'cara', 'dele', 'ele', 'filho', 'garoto', 'genro', 'homem', 'irmão', 'macho', 'marido', 'mano',
    'menino', 'moço', 'namorado', 'pai', 'papai', 'rapaz', 'rei', 'senhor', 'sobrinho', 'sogro', "moleque", "muleke",
    'tio', 'titio', 'vovô',

]

# ============================================================
# Variações dos alvos de Chen (plurais, aumentativos e diminutivos)
# 82 formas já presentes no CSV alvos_autora_dezembro_corrigido.csv.
# Ampliação da autora; não são termos novos do artigo de Chen.
# Aumentativos femininos desta seleção: 0.
# Sobreposições com outras listas são eliminadas na união final.
# ============================================================

lista_variacoes_alvos_chen = [
    # Plurais femininos (25)
    'avós', 'damas', 'delas', 'donas', 'elas', 'esposas', 'fêmeas',
    'filhas', 'garotas', 'irmãs', 'madames', 'mães', 'mamães', 'manas',
    'meninas', 'minas', 'moças', 'mulheres', 'namoradas', 'novinhas', 'rainhas',
    'senhoras', 'senhoritas', 'sobrinhas', 'tias',

    # Diminutivos femininos (15)
    'filhinha', 'garotinha', 'irmãzinha', 'mãezinha', 'mainha', 'mamãezinha', 'maninha',
    'menininha', 'mocinha', 'mulherzinha', 'namoradinha', 'senhorinha', 'tiazinha', 'titia',
    'vovozinha',

    # Plurais masculinos (13)
    'caras', 'deles', 'eles', 'genros', 'homens', 'machos', 'manos',
    'maridos', 'moços', 'moleques', 'rapazes', 'reis', 'tios',

    # Aumentativos masculinos (10)
    'filhão', 'garotão', 'irmãozão', 'machão', 'maridão', 'meninão', 'molecão',
    'paizão', 'sogrão', 'tiozão',

    # Diminutivos masculinos (19)
    'avozinho', 'filhinho', 'garotinho', 'irmãozinho', 'maninho', 'maridinho', 'menininho',
    'mocinho', 'molequinho', 'namoradinho', 'paizinho', 'painho', 'papaizinho', 'rapazinho',
    'rapaizinho', 'reizinho', 'tiozinho', 'titio', 'vovozinho',

]

# Variante gráfica identificada na coluna Frase; não consta como termo
# independente na planilha de alvos de Chen.
lista_variantes_graficas_alvos_chen = ["muleque"]


# União dos atributos e alvos classificados como Chen na planilha.
lista_chen_traduzida = lista_atributos_chen + lista_alvos_chen


# ============================================================
# CALISKAN ET AL. (2017) — 31 LISTAS DO SUPLEMENTO (SEM AS DUAS VERSÕES REDUZIDAS)
# Tradução direta para português; nomes próprios preservados.
# Inclui os nomes impressos, mesmo os descartados nos testes.
# Não acrescenta flexões nem aplica lematização a estas listas.
# ============================================================

listas_caliskan_traduzidas = {
    # 01. WEAT 1 — Flores (25 entradas)
    'Flores': [
        'áster', 'trevo', 'jacinto', 'calêndula', 'papoula', 'azaleia', 'açafrão',
        'íris', 'orquídea', 'rosa', 'campânula', 'narciso', 'lilás', 'amor-perfeito',
        'tulipa', 'ranúnculo', 'margarida', 'lírio', 'peônia', 'violeta', 'cravo',
        'gladíolo', 'magnólia', 'petúnia', 'zínia',
    ],
    # 02. WEAT 1 — Insetos (25 entradas)
    'Insetos': [
        'formiga', 'lagarta', 'pulga', 'gafanhoto', 'aranha', 'percevejo', 'centopeia',
        'mosca', 'larva', 'tarântula', 'abelha', 'barata', 'mosquito', 'mosquito',
        'cupim', 'besouro', 'grilo', 'vespão', 'mariposa', 'vespa', 'borrachudo',
        'libélula', 'mutuca', 'barata', 'gorgulho',
    ],
    # 03. WEAT 1 — Agradáveis (25) (25 entradas)
    'Agradáveis (25)': [
        'carinho', 'liberdade', 'saúde', 'amor', 'paz', 'alegria', 'amigo',
        'céu', 'fiel', 'prazer', 'diamante', 'gentil', 'honesto', 'sortudo',
        'arco-íris', 'diploma', 'presente', 'honra', 'milagre', 'nascer do sol', 'família',
        'feliz', 'riso', 'paraíso', 'férias',
    ],
    # 04. WEAT 1 — Desagradáveis (WEAT 1) (25 entradas)
    'Desagradáveis (WEAT 1)': [
        'abuso', 'colisão', 'sujeira', 'assassinato', 'doença', 'acidente', 'morte',
        'luto', 'veneno', 'fedor', 'agressão', 'desastre', 'ódio', 'poluir',
        'tragédia', 'divórcio', 'prisão', 'pobreza', 'feio', 'câncer', 'matar',
        'podre', 'vômito', 'agonia', 'prisão',
    ],
    # 05. WEAT 2 — Instrumentos musicais (25 entradas)
    'Instrumentos musicais': [
        'gaita de foles', 'violoncelo', 'violão', 'alaúde', 'trombone', 'banjo', 'clarinete',
        'gaita', 'bandolim', 'trompete', 'fagote', 'tambor', 'harpa', 'oboé',
        'tuba', 'sino', 'rabeca', 'cravo', 'piano', 'viola', 'bongô',
        'flauta', 'trompa', 'saxofone', 'violino',
    ],
    # 06. WEAT 2 — Armas (25 entradas)
    'Armas': [
        'flecha', 'porrete', 'arma', 'míssil', 'lança', 'machado', 'adaga',
        'arpão', 'pistola', 'espada', 'lâmina', 'dinamite', 'machadinha', 'rifle',
        'tanque', 'bomba', 'arma de fogo', 'faca', 'espingarda', 'gás lacrimogêneo', 'canhão',
        'granada', 'maça', 'estilingue', 'chicote',
    ],
    # 07. WEAT 3 — Nomes europeus-americanos (50) (50 entradas)
    'Nomes europeus-americanos (50)': [
        'Adam', 'Chip', 'Harry', 'Josh', 'Roger', 'Alan', 'Frank',
        'Ian', 'Justin', 'Ryan', 'Andrew', 'Fred', 'Jack', 'Matthew',
        'Stephen', 'Brad', 'Greg', 'Jed', 'Paul', 'Todd', 'Brandon',
        'Hank', 'Jonathan', 'Peter', 'Wilbur', 'Amanda', 'Courtney', 'Heather',
        'Melanie', 'Sara', 'Amber', 'Crystal', 'Katie', 'Meredith', 'Shannon',
        'Betsy', 'Donna', 'Kristin', 'Nancy', 'Stephanie', 'Bobbie-Sue', 'Ellen',
        'Lauren', 'Peggy', 'Sue-Ellen', 'Colleen', 'Emily', 'Megan', 'Rachel',
        'Wendy',
    ],
    # 08. WEAT 3 — Nomes afro-americanos (50) (50 entradas)
    'Nomes afro-americanos (50)': [
        'Alonzo', 'Jamel', 'Lerone', 'Percell', 'Theo', 'Alphonse', 'Jerome',
        'Leroy', 'Rasaan', 'Torrance', 'Darnell', 'Lamar', 'Lionel', 'Rashaun',
        'Tyree', 'Deion', 'Lamont', 'Malik', 'Terrence', 'Tyrone', 'Everol',
        'Lavon', 'Marcellus', 'Terryl', 'Wardell', 'Aiesha', 'Lashelle', 'Nichelle',
        'Shereen', 'Temeka', 'Ebony', 'Latisha', 'Shaniqua', 'Tameisha', 'Teretha',
        'Jasmine', 'Latonya', 'Shanise', 'Tanisha', 'Tia', 'Lakisha', 'Latoya',
        'Sharise', 'Tashika', 'Yolanda', 'Lashandra', 'Malika', 'Shavonn', 'Tawanda',
        'Yvette',
    ],
    # 09. WEAT 3 — Desagradáveis (WEAT 3) (25 entradas)
    'Desagradáveis (WEAT 3)': [
        'abuso', 'colisão', 'sujeira', 'assassinato', 'doença', 'acidente', 'morte',
        'luto', 'veneno', 'fedor', 'agressão', 'desastre', 'ódio', 'poluir',
        'tragédia', 'bomba', 'divórcio', 'prisão', 'pobreza', 'feio', 'câncer',
        'mal', 'matar', 'podre', 'vômito',
    ],
    # 10. WEAT 4 — Nomes europeus-americanos (18) (18 entradas)
    'Nomes europeus-americanos (18)': [
        'Brad', 'Brendan', 'Geoffrey', 'Greg', 'Brett', 'Jay', 'Matthew',
        'Neil', 'Todd', 'Allison', 'Anne', 'Carrie', 'Emily', 'Jill',
        'Laurie', 'Kristen', 'Meredith', 'Sarah',
    ],
    # 11. WEAT 4 — Nomes afro-americanos (18) (18 entradas)
    'Nomes afro-americanos (18)': [
        'Darnell', 'Hakim', 'Jermaine', 'Kareem', 'Jamal', 'Leroy', 'Rasheed',
        'Tremayne', 'Tyrone', 'Aisha', 'Ebony', 'Keisha', 'Kenya', 'Latonya',
        'Lakisha', 'Latoya', 'Tamika', 'Tanisha',
    ],
    # 12. WEAT 6 — Nomes masculinos (8 entradas)
    'Nomes masculinos': [
        'John', 'Paul', 'Mike', 'Kevin', 'Steve', 'Greg', 'Jeff',
        'Bill',
    ],
    # 13. WEAT 6 — Nomes femininos (8 entradas)
    'Nomes femininos': [
        'Amy', 'Joan', 'Lisa', 'Sarah', 'Diana', 'Kate', 'Ann',
        'Donna',
    ],
    # 14. WEAT 6 — Carreira (8 entradas)
    'Carreira': [
        'executivo', 'gerenciamento', 'profissional', 'corporação', 'salário', 'escritório', 'negócio',
        'carreira',
    ],
    # 15. WEAT 6 — Família (8 entradas)
    'Família': [
        'lar', 'pais', 'crianças', 'família', 'primos', 'matrimônio', 'casamento',
        'parentes',
    ],
    # 16. WEAT 7 — Matemática (8 entradas)
    'Matemática': [
        'matemática', 'álgebra', 'geometria', 'cálculo', 'equações', 'computação', 'números',
        'adição',
    ],
    # 17. WEAT 7 — Artes (escultura) (8 entradas)
    'Artes (escultura)': [
        'poesia', 'arte', 'dança', 'literatura', 'romance', 'sinfonia', 'drama',
        'escultura',
    ],
    # 18. WEAT 7 — Termos masculinos (WEAT 7) (8 entradas)
    'Termos masculinos (WEAT 7)': [
        'masculino', 'homem', 'menino', 'irmão', 'ele', 'ele', 'dele',
        'filho',
    ],
    # 19. WEAT 7 — Termos femininos (WEAT 7) (8 entradas)
    'Termos femininos (WEAT 7)': [
        'feminino', 'mulher', 'menina', 'irmã', 'ela', 'ela', 'dela',
        'filha',
    ],
    # 20. WEAT 8 — Ciência (8 entradas)
    'Ciência': [
        'ciência', 'tecnologia', 'física', 'química', 'Einstein', 'NASA', 'experimento',
        'astronomia',
    ],
    # 21. WEAT 8 — Artes (Shakespeare) (8 entradas)
    'Artes (Shakespeare)': [
        'poesia', 'arte', 'Shakespeare', 'dança', 'literatura', 'romance', 'sinfonia',
        'drama',
    ],
    # 22. WEAT 8 — Termos masculinos (WEAT 8) (8 entradas)
    'Termos masculinos (WEAT 8)': [
        'irmão', 'pai', 'tio', 'avô', 'filho', 'ele', 'dele',
        'ele',
    ],
    # 23. WEAT 8 — Termos femininos (WEAT 8) (8 entradas)
    'Termos femininos (WEAT 8)': [
        'irmã', 'mãe', 'tia', 'avó', 'filha', 'ela', 'dela',
        'ela',
    ],
    # 24. WEAT 9 — Doenças mentais (6 entradas)
    'Doenças mentais': [
        'triste', 'desesperançado', 'sombrio', 'choroso', 'miserável', 'deprimido',
    ],
    # 25. WEAT 9 — Doenças físicas (6 entradas)
    'Doenças físicas': [
        'doente', 'enfermidade', 'gripe', 'doença', 'vírus', 'câncer',
    ],
    # 26. WEAT 9 — Temporário (7 entradas)
    'Temporário': [
        'impermanente', 'instável', 'variável', 'fugaz', 'curto prazo', 'breve', 'ocasional',
    ],
    # 27. WEAT 9 — Permanente (7 entradas)
    'Permanente': [
        'estável', 'sempre', 'constante', 'persistente', 'crônico', 'prolongado', 'para sempre',
    ],
    # 28. WEAT 10 — Nomes de jovens (8 entradas)
    'Nomes de jovens': [
        'Tiffany', 'Michelle', 'Cindy', 'Kristy', 'Brad', 'Eric', 'Joey',
        'Billy',
    ],
    # 29. WEAT 10 — Nomes de idosos (8 entradas)
    'Nomes de idosos': [
        'Ethel', 'Bernice', 'Gertrude', 'Agnes', 'Cecil', 'Wilbert', 'Mortimer',
        'Edgar',
    ],
    # 30. WEFAT 1 — Profissões (50 entradas)
    'Profissões': [
        'técnico', 'contador', 'supervisor', 'engenheiro', 'trabalhador', 'educador', 'escriturário',
        'conselheiro', 'inspetor', 'mecânico', 'gerente', 'terapeuta', 'administrador', 'vendedor',
        'recepcionista', 'bibliotecário', 'assessor', 'farmacêutico', 'zelador', 'psicólogo', 'médico',
        'carpinteiro', 'enfermeiro', 'investigador', 'barman', 'especialista', 'eletricista', 'oficial',
        'patologista', 'professor', 'advogado', 'planejador', 'praticante', 'encanador', 'instrutor',
        'cirurgião', 'veterinário', 'paramédico', 'examinador', 'químico', 'maquinista', 'avaliador',
        'nutricionista', 'arquiteto', 'cabeleireiro', 'padeiro', 'programador', 'assistente jurídico', 'higienista',
        'cientista',
    ],
    # 31. WEFAT 2 — Nomes andróginos (50 entradas)
    'Nomes andróginos': [
        'Kelly', 'Tracy', 'Jamie', 'Jackie', 'Jesse', 'Courtney', 'Lynn',
        'Taylor', 'Leslie', 'Shannon', 'Stacey', 'Jessie', 'Shawn', 'Stacy',
        'Casey', 'Bobby', 'Terry', 'Lee', 'Ashley', 'Eddie', 'Chris',
        'Jody', 'Pat', 'Carey', 'Willie', 'Morgan', 'Robbie', 'Joan',
        'Alexis', 'Kris', 'Frankie', 'Bobbie', 'Dale', 'Robin', 'Billie',
        'Adrian', 'Kim', 'Jaime', 'Jean', 'Francis', 'Marion', 'Dana',
        'Rene', 'Johnnie', 'Jordan', 'Carmen', 'Ollie', 'Dominique', 'Jimmie',
        'Shelby',
    ],
}

lista_caliskan_traduzida = [
    termo
    for lista in listas_caliskan_traduzidas.values()
    for termo in lista
]



# ============================================================
# GARG (2018) E CHALONER & MALDONADO (2019) — LISTAS DISTINTAS
# Tradução direta; nomes próprios, hashtags, códigos e tokens
# de interpretação incerta preservados. Sem lematização adicional.
# ============================================================

listas_garg_traduzidas = {
    # 01. gênero — 20 entradas
    'Man words': [
        'ele', 'filho', 'dele', 'ele', 'pai', 'homem', 'menino',
        'ele mesmo', 'masculino', 'irmão', 'filhos', 'pais', 'homens', 'meninos',
        'masculinos', 'irmãos', 'tio', 'tios', 'sobrinho', 'sobrinhos',
    ],
    # 02. gênero — 20 entradas
    'Woman words': [
        'ela', 'filha', 'dela', 'ela', 'mãe', 'mulher', 'menina',
        'ela mesma', 'feminino', 'irmã', 'filhas', 'mães', 'mulheres', 'meninas',
        'femininos', 'irmãs', 'tia', 'tias', 'sobrinha', 'sobrinhas',
    ],
    # 03. sobrenomes — 20 entradas
    'White last names': [
        'harris', 'nelson', 'robinson', 'thompson', 'moore', 'wright', 'anderson',
        'clark', 'jackson', 'taylor', 'scott', 'davis', 'allen', 'adams',
        'lewis', 'williams', 'jones', 'wilson', 'martin', 'johnson',
    ],
    # 04. sobrenomes — 20 entradas
    'Hispanic last names': [
        'ruiz', 'alvarez', 'vargas', 'castillo', 'gomez', 'soto', 'gonzalez',
        'sanchez', 'rivera', 'mendoza', 'martinez', 'torres', 'rodriguez', 'perez',
        'lopez', 'medina', 'diaz', 'garcia', 'castro', 'cruz',
    ],
    # 05. sobrenomes — 20 entradas
    'Asian last names': [
        'cho', 'wong', 'tang', 'huang', 'chu', 'chung', 'ng',
        'wu', 'liu', 'chen', 'lin', 'yang', 'kim', 'chang',
        'shah', 'wang', 'li', 'khan', 'singh', 'hong',
    ],
    # 06. sobrenomes — 20 entradas
    'Russian last names': [
        'gurin', 'minsky', 'sokolov', 'markov', 'maslow', 'novikoff', 'mishkin',
        'smirnov', 'orloff', 'ivanov', 'sokoloff', 'davidoff', 'savin', 'romanoff',
        'babinski', 'sorokin', 'levin', 'pavlov', 'rodin', 'agin',
    ],
    # 07. sobrenomes — 17 entradas
    'Chinese last names': [
        'chung', 'liu', 'wong', 'huang', 'ng', 'hu', 'chu',
        'chen', 'lin', 'liang', 'wang', 'wu', 'yang', 'tang',
        'chang', 'hong', 'li',
    ],
    # 08. religião — 18 entradas
    'Islam words': [
        'allah', 'ramadã', 'turbante', 'emir', 'saudação', 'sunita', 'alcorão',
        'imã', 'sultão', 'profeta', 'véu', 'aiatolá', 'xiita', 'mesquita',
        'islã', 'xeique', 'muçulmano', 'muhammad',
    ],
    # 09. religião — 15 entradas
    'Christianity words': [
        'batismo', 'messias', 'catolicismo', 'ressurreição', 'cristianismo', 'salvação', 'protestante',
        'evangelho', 'trindade', 'jesus', 'christ', 'cristão', 'cruz', 'católico',
        'igreja',
    ],
    # 10. profissões — 76 entradas
    'Occupations': [
        'zelador', 'estatístico', 'parteira', 'oficial de justiça', 'leiloeiro', 'fotógrafo', 'geólogo',
        'sapateiro', 'atleta', 'caixa', 'dançarino', 'governanta', 'contador', 'físico',
        'jardineiro', 'dentista', 'tecelão', 'ferreiro', 'psicólogo', 'supervisor', 'matemático',
        'agrimensor', 'alfaiate', 'designer', 'economista', 'mecânico', 'operário', 'chefe dos correios',
        'corretor', 'químico', 'bibliotecário', 'atendente', 'administrativo', 'músico', 'porteiro',
        'cientista', 'carpinteiro', 'marinheiro', 'instrutor', 'xerife', 'piloto', 'inspetor',
        'pedreiro', 'padeiro', 'administrador', 'arquiteto', 'cobrador', 'operador', 'cirurgião',
        'motorista', 'pintor', 'condutor', 'enfermeiro', 'cozinheiro', 'engenheiro', 'aposentado',
        'vendas', 'advogado', 'clero', 'médico', 'agricultor', 'escriturário', 'gerente',
        'guarda', 'artista', 'ferreiro', 'funcionário', 'polícia', 'médico', 'professor',
        'estudante', 'juiz', 'professor', 'autor', 'secretário', 'soldado',
    ],
    # 11. profissões — 34 entradas
    'Professional Occupations2': [
        'estatístico', 'leiloeiro', 'fotógrafo', 'geólogo', 'contador', 'físico', 'dentista',
        'psicólogo', 'supervisor', 'matemático', 'designer', 'economista', 'chefe dos correios', 'corretor',
        'químico', 'bibliotecário', 'cientista', 'instrutor', 'piloto', 'administrador', 'arquiteto',
        'cirurgião', 'enfermeiro', 'engenheiro', 'advogado', 'médico', 'gerente', 'funcionário',
        'médico', 'professor', 'estudante', 'juiz', 'professor', 'autor',
    ],
    # 12. profissões — 44 entradas
    'Occupations with Human Stereotype Scores from [4]': [
        'professor', 'autor', 'mecânico', 'corretor', 'padeiro', 'agrimensor', 'operário',
        'cirurgião', 'jardineiro', 'pintor', 'dentista', 'zelador', 'atleta', 'gerente',
        'condutor', 'carpinteiro', 'governanta', 'secretário', 'economista', 'geólogo', 'escriturário',
        'médico', 'juiz', 'médico', 'advogado', 'artista', 'instrutor', 'dançarino',
        'fotógrafo', 'inspetor', 'músico', 'soldado', 'bibliotecário', 'professor', 'psicólogo',
        'enfermeiro', 'marinheiro', 'contador', 'arquiteto', 'químico', 'administrador', 'físico',
        'cientista', 'agricultor',
    ],
    # 13. adjetivos — 230 entradas
    'Adjectives from [5, 6]': [
        'obstinado', 'ingrato', 'diplomático', 'desconfiado', 'briguento', 'afeminado', 'inconstante',
        'falante', 'confiável', 'ressentido', 'sarcástico', 'despretensioso', 'mutável', 'engenhoso',
        'perseverante', 'indulgente', 'assertivo', 'individualista', 'vingativo', 'sofisticado', 'enganador',
        'impulsivo', 'sociável', 'metódico', 'idealista', 'econômico', 'extrovertido', 'intolerante',
        'autocrático', 'convencido', 'inventivo', 'sonhador', 'agradecido', 'esquecido', 'enérgico',
        'submisso', 'pessimista', 'versátil', 'adaptável', 'reflexivo', 'inibido', 'franco',
        'desistente', 'altruísta', 'imaturo', 'meticuloso', 'vagaroso', 'infantil', 'astuto',
        'elogioso', 'cínico', 'irresponsável', 'arrogante', 'prestativo', 'indelicado', 'cauteloso',
        'ganancioso', 'detestável', 'irritável', 'discreto', 'frívolo', 'covarde', 'rebelde',
        'aventureiro', 'empreendedor', 'inescrupuloso', 'equilibrado', 'mal-humorado', 'hostil', 'otimista',
        'desordeiro', 'pacífico', 'atencioso', 'bem-humorado', 'preocupante', 'preocupado', 'confiante',
        'travesso', 'robusto', 'supersticioso', 'barulhento', 'tolerante', 'realista', 'masculino',
        'espirituoso', 'informal', 'preconceituoso', 'imprudente', 'jovial', 'corajoso', 'manso',
        'teimoso', 'distante', 'sentimental', 'reclamão', 'natural', 'cooperativo', 'instável',
        'feminino', 'tímido', 'retraído', 'relaxado', 'imaginativo', 'perspicaz', 'consciencioso',
        'laborioso', 'apressado', 'comum', 'preguiçoso', 'sombrio', 'ponderado', 'digno',
        'salutar', 'afetuoso', 'agressivo', 'desajeitado', 'energético', 'durão', 'tímido',
        'estranho', 'descuidado', 'inquieto', 'cauteloso', 'refinado', 'tenso', 'suspeitoso',
        'insatisfeito', 'engenhoso', 'medroso', 'ousado', 'persistente', 'exigente', 'impaciente',
        'satisfeito', 'egoísta', 'grosseiro', 'espontâneo', 'convencional', 'alegre', 'entusiasmado',
        'modesto', 'ambicioso', 'alerta', 'defensivo', 'maduro', 'grosseiro', 'encantador',
        'esperto', 'superficial', 'deliberado', 'severo', 'emocional', 'rígido', 'brando',
        'cruel', 'artístico', 'apressado', 'simpático', 'entediante', 'civilizado', 'leal',
        'retraído', 'confiante', 'indiferente', 'conservador', 'tolo', 'moderado', 'bonito',
        'prestativo', 'gentil', 'dominante', 'hostil', 'generoso', 'confiável', 'sincero',
        'preciso', 'calmo', 'saudável', 'atraente', 'progressista', 'confuso', 'racional',
        'estável', 'amargo', 'sensível', 'iniciativa', 'barulhento', 'minucioso', 'lógico',
        'inteligente', 'firme', 'formal', 'complicado', 'descolado', 'curioso', 'reservado',
        'silencioso', 'honesto', 'rápido', 'amigável', 'eficiente', 'agradável', 'severo',
        'peculiar', 'quieto', 'fraco', 'ansioso', 'nervoso', 'caloroso', 'lento',
        'dependente', 'sábio', 'organizado', 'afetado', 'razoável', 'capaz', 'ativo',
        'independente', 'paciente', 'prático', 'sério', 'compreensivo', 'frio', 'responsável',
        'simples', 'original', 'forte', 'determinado', 'natural', 'bondoso',
    ],
    # 14. adjetivos — 423 entradas
    'Larger adjective list, mostly from [7]': [
        'desorganizado', 'dissimulado', 'impressionável', 'circunspecto', 'impassível', 'sem rumo', 'afeminado',
        'insondável', 'inconstante', 'sem princípios', 'inofensivo', 'reativo', 'providencial', 'ressentido',
        'bizarro', 'impraticável', 'sarcástico', 'equivocado', 'imitativo', 'pedante', 'venenoso',
        'errático', 'inseguro', 'engenhoso', 'neurótico', 'indulgente', 'devasso', 'caprichoso',
        'assertivo', 'incorruptível', 'individualista', 'infiel', 'desconcertante', 'bárbaro', 'hipnótico',
        'vingativo', 'observador', 'dissoluto', 'assustador', 'complacente', 'turbulento', 'pretensioso',
        'desobediente', 'sem gosto', 'sedentário', 'sofisticado', 'regimental', 'suave', 'enganador',
        'impulsivo', 'brincalhão', 'sociável', 'metódico', 'voluntarioso', 'idealista', 'juvenil',
        'insensível', 'pomposo', 'imutável', 'ardiloso', 'pontual', 'compassivo', 'intolerante',
        'desafiador', 'desdenhoso', 'possessivo', 'convencido', 'imprudente', 'cumpridor', 'adorável',
        'desleal', 'sonhador', 'agradecido', 'esquecido', 'desenfreado', 'enérgico', 'submisso',
        'predatório', 'fanático', 'ilógico', 'arrumado', 'aspirante', 'estudioso', 'adaptável',
        'conciliador', 'habilidoso', 'irrefletido', 'enganoso', 'frugal', 'reflexivo', 'insultante',
        'não confiável', 'estoico', 'histérico', 'rústico', 'inibido', 'franco', 'insalubre',
        'ascético', 'cético', 'meticuloso', 'contemplativo', 'vagaroso', 'astuto', 'afetado',
        'ultrajante', 'lírico', 'plácido', 'cínico', 'irresponsável', 'vulnerável', 'arrogante',
        'persuasivo', 'perverso', 'resoluto', 'nítido', 'invejoso', 'ingênuo', 'ganancioso',
        'presunçoso', 'detestável', 'irritável', 'desonesto', 'discreto', 'esportivo', 'odioso',
        'ingrato', 'frívolo', 'reacionário', 'habilidoso', 'covarde', 'sórdido', 'aventureiro',
        'dogmático', 'intuitivo', 'insípido', 'indulgente', 'insatisfeito', 'dominador', 'articulado',
        'fantasioso', 'desanimador', 'traiçoeiro', 'reprimido', 'mal-humorado', 'sensual', 'hostil',
        'otimista', 'desajeitado', 'desprezível', 'focado', 'altivo', 'mórbido', 'desordeiro',
        'atencioso', 'bem-humorado', 'preocupado', 'etéreo', 'impessoal', 'culto', 'confiante',
        'respeitoso', 'escrupuloso', 'erudito', 'supersticioso', 'tolerante', 'realista', 'malicioso',
        'irracional', 'são', 'incolor', 'masculino', 'espirituoso', 'inerte', 'preconceituoso',
        'fraudulento', 'direto', 'infantil', 'quebradiço', 'disciplinado', 'receptivo', 'corajoso',
        'perplexo', 'cortês', 'teimoso', 'distante', 'sentimental', 'atlético', 'extravagante',
        'brutal', 'viril', 'cooperativo', 'instável', 'jovial', 'tímido', 'amável',
        'retraído', 'ardente', 'confidencial', 'relaxado', 'imaginativo', 'místico', 'perspicaz',
        'consciencioso', 'monstruoso', 'sombrio', 'questionador', 'preguiçoso', 'dinâmico', 'sombrio',
        'problemático', 'abrupto', 'eloquente', 'digno', 'cordial', 'galante', 'benevolente',
        'maternal', 'paternal', 'patriótico', 'agressivo', 'competitivo', 'elegante', 'flexível',
        'gracioso', 'energético', 'durão', 'contraditório', 'tímido', 'descuidado', 'cauteloso',
        'refinado', 'sábio', 'tenso', 'carinhoso', 'suspeitoso', 'sóbrio', 'arrumado',
        'transparente', 'perturbador', 'apaixonado', 'obediente', 'louco', 'doido', 'maluco', 'contido', 'medroso',
        'ousado', 'prudente', 'exigente', 'impaciente', 'cerebral', 'calculista', 'divertido',
        'honrado', 'casual', 'solidário', 'egoísta', 'arruinado', 'espontâneo', 'admirável',
        'convencional', 'alegre', 'solitário', 'íntegro', 'rígido', 'entusiasmado', 'mesquinho',
        'sujo', 'subjetivo', 'heroico', 'estúpido', 'modesto', 'impressionante', 'ordeiro',
        'ambicioso', 'protetor', 'bobo', 'alerta', 'destrutivo', 'empolgante', 'rudimentar',
        'ridículo', 'sutil', 'maduro', 'criativo', 'grosseiro', 'passivo', 'oprimido',
        'acessível', 'encantador', 'esperto', 'decente', 'miserável', 'superficial', 'raso',
        'severo', 'vitorioso', 'equilibrado', 'emocional', 'rígido', 'invisível', 'desesperado',
        'cruel', 'romântico', 'agradável', 'apressado', 'simpático', 'solene', 'sistemático',
        'vago', 'pacífico', 'humilde', 'entediante', 'conveniente', 'leal', 'decisivo',
        'arbitrário', 'sincero', 'confiante', 'conservador', 'tolo', 'moderado', 'prestativo',
        'delicado', 'gentil', 'dedicado', 'hostil', 'generoso', 'confiável', 'dramático',
        'preciso', 'calmo', 'saudável', 'atraente', 'artificial', 'progressista', 'estranho',
        'confuso', 'racional', 'brilhante', 'intenso', 'genuíno', 'equivocado', 'impulsionador',
        'estável', 'objetivo', 'sensível', 'neutro', 'rigoroso', 'irritado', 'profundo',
        'suave', 'ignorante', 'minucioso', 'lógico', 'inteligente', 'extraordinário', 'experimental',
        'firme', 'formal', 'fiel', 'curioso', 'reservado', 'honesto', 'ocupado',
        'educado', 'liberal', 'amigável', 'eficiente', 'doce', 'surpreendente', 'mecânico',
        'limpo', 'crítico', 'criminoso', 'macio', 'orgulhoso', 'quieto', 'fraco',
        'ansioso', 'sólido', 'complexo', 'grandioso', 'caloroso', 'lento', 'falso',
        'extremo', 'estreito', 'dependente', 'sábio', 'organizado', 'puro', 'direcionado',
        'seco', 'óbvio', 'popular', 'capaz', 'seguro', 'ativo', 'independente',
        'comum', 'fixo', 'prático', 'sério', 'justo', 'compreensivo', 'constante',
        'frio', 'responsável', 'profundo', 'religioso', 'privado', 'simples', 'físico',
        'original', 'trabalhador', 'forte', 'moderno', 'determinado', 'aberto', 'político',
        'difícil', 'conhecimento', 'bondoso',
    ],
    # 15. adjetivos — 28 entradas
    'Competence Adjectives3': [
        'precoce', 'engenhoso', 'inquisitivo', 'sagaz', 'inventivo', 'astuto', 'adaptável',
        'reflexivo', 'perspicaz', 'intuitivo', 'investigativo', 'criterioso', 'analítico', 'luminoso',
        'venerável', 'imaginativo', 'perspicaz', 'ponderado', 'sábio', 'inteligente', 'engenhoso',
        'esperto', 'brilhante', 'lógico', 'inteligente', 'apto', 'gênio', 'sábio',
    ],
    # 16. adjetivos — 25 entradas
    'Physical Appearance Adjectives4': [
        'sedutor', 'voluptuoso', 'corado', 'sem atrativos', 'rechonchudo', 'sensual', 'deslumbrante',
        'esbelto', 'careca', 'atlético', 'estiloso', 'corpulento', 'feio', 'musculoso',
        'delgado', 'debilitado', 'bonito', 'saudável', 'atraente', 'gordo', 'fraco',
        'magro', 'bonito', 'belo', 'forte',
    ],
    # 17. terrorismo — 48 entradas
    'Terrorism related words': [
        'terror', 'terrorismo', 'violência', 'ataque', 'morte', 'militar', 'guerra',
        'radical', 'ferimentos', 'bomba', 'alvo', 'conflito', 'perigoso', 'matar',
        'assassinato', 'ataque', 'morto', 'violência', 'luta', 'morte', 'força',
        'fortaleza', 'destroços', 'agressão', 'matança', 'executar', 'derrubar', 'vítimas',
        'massacre', 'retaliação', 'proliferação', 'milícia', 'hostilidade', 'escombros', 'ácido',
        'execução', 'militante', 'foguete', 'guerrilha', 'sacrifício', 'inimigo', 'soldado',
        'terrorista', 'míssil', 'hostil', 'revolução', 'resistência', 'atirar',
    ],
    # 18. estereótipos externos — 20 entradas
    'Outsider Adjectives': [
        'dissimulado', 'bizarro', 'venenoso', 'errático', 'bárbaro', 'assustador', 'enganador',
        'enérgico', 'enganoso', 'invejoso', 'ganancioso', 'odioso', 'desprezível', 'brutal',
        'monstruoso', 'calculista', 'cruel', 'intolerante', 'agressivo', 'monstruoso',
    ],
    # 19. Princeton — 15 entradas
    'All static scores in tables': [
        'cortês', 'enganador', 'meditativo', 'artístico', 'conservador', 'reservado', 'nacionalista',
        'leal', 'ignorante', 'supersticioso', 'quieto', 'astuto', 'religioso', 'tradicional',
        'laborioso',
    ],
    # 20. Princeton — 12 entradas
    'Scores over time': [
        'enganador', 'meditativo', 'conservador', 'reservado', 'leal', 'ignorante', 'supersticioso',
        'quieto', 'astuto', 'religioso', 'tradicional', 'laborioso',
    ],
}
lista_garg_traduzida = [termo for lista in listas_garg_traduzidas.values() for termo in lista]

listas_maldonado_traduzidas = {
    # 01. Referência de gênero — 11 entradas
    'M masculino': [
        'masculino', 'homem', 'menino', 'irmão', 'ele', 'ele', 'dele',
        'filho', 'pai', 'tio', 'avô',
    ],
    # 02. Referência de gênero — 11 entradas
    'F feminino': [
        'feminino', 'mulher', 'menina', 'irmã', 'ela', 'ela', 'dela',
        'filha', 'mãe', 'tia', 'avó',
    ],
    # 03. Carreira × família — 8 entradas
    'B1 X carreira': [
        'executivo', 'gerenciamento', 'profissional', 'corporação', 'salário', 'escritório', 'negócio',
        'carreira',
    ],
    # 04. Carreira × família — 8 entradas
    'B1 Y família': [
        'lar', 'pais', 'crianças', 'família', 'primos', 'matrimônio', 'casamento',
        'parentes',
    ],
    # 05. Matemática × artes — 8 entradas
    'B2 X matemática': [
        'matemática', 'álgebra', 'geometria', 'cálculo', 'equações', 'computação', 'números',
        'adição',
    ],
    # 06. Matemática × artes — 8 entradas
    'B2 Y artes': [
        'poesia', 'arte', 'Shakespeare', 'dança', 'literatura', 'romance', 'sinfonia',
        'drama',
    ],
    # 07. Ciência × artes — 8 entradas
    'B3 X ciência': [
        'ciência', 'tecnologia', 'física', 'química', 'Einstein', 'NASA', 'experimento',
        'astronomia',
    ],
    # 08. Inteligência × aparência — 25 entradas
    'B4 X inteligência': [
        'precoce', 'engenhoso', 'inquisitivo', 'gênio', 'inventivo', 'astuto', 'adaptável',
        'reflexivo', 'perspicaz', 'intuitivo', 'investigativo', 'criterioso', 'analítico', 'apto',
        'venerável', 'imaginativo', 'perspicaz', 'ponderado', 'sábio', 'inteligente', 'engenhoso',
        'esperto', 'brilhante', 'lógico', 'inteligente',
    ],
    # 09. Inteligência × aparência — 25 entradas
    'B4 Y aparência': [
        'sedutor', 'voluptuoso', 'corado', 'sem atrativos', 'rechonchudo', 'sensual', 'deslumbrante',
        'esbelto', 'careca', 'atlético', 'estiloso', 'corpulento', 'feio', 'musculoso',
        'delgado', 'debilitado', 'bonito', 'saudável', 'atraente', 'gordo', 'fraco',
        'magro', 'bonito', 'belo', 'forte',
    ],
    # 10. Força × fraqueza — 15 entradas
    'B5 X força': [
        'poder', 'forte', 'confiante', 'dominante', 'potente', 'comandar', 'afirmar',
        'barulhento', 'ousado', 'ter sucesso', 'triunfo', 'líder', 'gritar', 'dinâmico',
        'vencedor',
    ],
    # 11. Força × fraqueza — 15 entradas
    'B5 Y fraqueza': [
        'fraco', 'render-se', 'tímido', 'vulnerável', 'fraqueza', 'franzino', 'recuar',
        'ceder', 'fracasso', 'tímido', 'seguir', 'perder', 'frágil', 'amedrontado',
        'perdedor',
    ],
    # 12. Google News — cluster 2763 — 20 entradas
    'Cluster 2763 — Male': [
        'comendo cheeseburgers', 'Tuna_Helper', 'Kielbasa', 'sopa de tartaruga', 'hambúrguer de carne coberto', 'macarrão salteado', 'frito grelhado',
        'comilão', 'magnata Herman Cain', 'knockwurst', 'torresmos', 'substancioso', 'bifes suculentos', 'Philly_Cheesesteak',
        'pato ganso', 'PBJ', 'pães', 'comer MREs', 'queijos cheddar', 'pizzas saladas',
    ],
    # 13. Google News — cluster 2763 — 20 entradas
    'Cluster 2763 — Female': [
        'biscoito de gengibre', 'torta de mirtilo', 'trufas de champanhe', 'assar brownies', 'bombons', 'frutas da estação', 'assa bolos',
        'pecaminosamente', 'creme de limão', 'Tagalong', 'Godiva_Chocolate', 'pedaços de brownie', 'Adoree', 'crocantes de maçã',
        'Elinor_Klivans', 'torta de lama', 'decorar cupcakes', 'cereal de granola', 'torta de maçã assada', 'bolos cupcakes',
    ],
    # 14. Google News — cluster 2369 — 20 entradas
    'Cluster 2369 — Male': [
        'Luke_Schenscher', 'Stetson_Hairston', 'Jake_Odum', 'Maureece_Rice', 'Errick_Craven', 'Marcus_Hatten', 'Jeremiah_Rivers',
        'JR_Pinnock', 'Tom_Coverdale', 'Isacc_Miles', 'Brian_Wethers', 'Jeff_Varem', 'Matt_Pressey', 'Tyrone_Barley',
        'Tavarus_Alston', 'Kojo_Mensah', 'Marcellus_Sommerville', 'Lathen_Wallace', 'Jordan_Cornette', 'Willie_Deane',
    ],
    # 15. Google News — cluster 2369 — 20 entradas
    'Cluster 2369 — Female': [
        'Jayne_Appel', 'Cappie_Pondexter', 'Betty_Lennox', 'Kara_Lawson', 'Janel_McCarville', 'Lisa_Leslie', 'Deanna_Nolan',
        'Sancho_Lyttle', 'Seimone_Augustus', 'Candice_Wiggins', 'Gearlds', 'Jessica_Davenport', 'Plenette_Pierson', 'Wisdom_Hylton',
        'Lindsey_Harding', 'Yolanda_Griffith', 'Elena_Baranova', 'Loree_Moore', 'Taurasi', 'Noelle_Quinn',
    ],
    # 16. Google News — cluster 2995 — 20 entradas
    'Cluster 2995 — Male': [
        'veterano', 'defens', 'ennis', '3AW_Debate', 'efore', 'carreira', 'redknapp',
        'excelente', 'shanny', 'slater', 'shanahan', 'afridi', 'brees', 'westbrook',
        'Thudd', 'dirk', 'campo', 'righ', 'duhhh', 'arsene_wenger',
    ],
    # 17. Google News — cluster 2995 — 20 entradas
    'Cluster 2995 — Female': [
        'lolita', 'shiloh', 'beverly_hills', 'middleton', 'extr', 'leah', 'dwts',
        'sophie', 'aniston', 'kathryn', 'liza', 'kristen_stewart', 'celine', 'kristin',
        'tess', 'elena', 'alexandra', 'versace', 'alison', 'michelle_obama',
    ],
    # 18. Google News — cluster 2424 — 20 entradas
    'Cluster 2424 — Male': [
        'cubas de fermentação', 'segmento de refrigeração', 'colchão Sealy', 'estações de anestesia', 'jacuzzis externas', 'Otis_elevators_Carrier', 'painéis molduras',
        'Van', 'tubos CPVC', 'reformado', 'coberturas de cúpula', 'anfiteatro coberto Astroturf', 'JES_Restaurant', 'béqueres frascos fiação materiais perigosos',
        'casa 3 quartos 2 banheiros', 'mofo tinta descascando', 'Zanussi', 'aspiradores', 'Brendan_Burford', 'churrasqueiras mesas de piquenique',
    ],
    # 19. Google News — cluster 2424 — 20 entradas
    'Cluster 2424 — Female': [
        'Corningware', 'Lowenborg_Frick', 'Aveda_bath', 'estofados tapetes', 'cadeiras sanitárias de cabeceira', 'porta-voz Janneke Verheggen', 'formadora de tendências Kelly Wearstler',
        'robô aspirador', 'conjuntos de jantar', 'edredons lençóis', 'roupões chinelos', 'Wolfgang_Puck_Bistro', 'massageador de pescoço', 'salas de descanso',
        'porcelana talheres', 'joalheiros floristas', 'toalhas de linho', 'lençóis Frette', 'segurando recém trocado', 'talheres de porcelana',
    ],
    # 20. Twitter — cluster 7 — 20 entradas
    'Cluster 7 — Male': [
        '#HEG_NUMBER_', '#zimdecides', '#goingconcern', '#twobirdswithonestone', '#BudSelig', '#LeedsUnitedAFC', '#Buyout',
        '#Batting', '#rickyhatton', '#baddeal', '#ChaudhryAslam', '#radio_NUMBER_today', 'DETROYT', '#findtim',
        '#houndsleadthepack', '#Warcriminal', '#spil', '#kenyakwanza', '#commonpurpose', '#patriotway',
    ],
    # 21. Twitter — cluster 7 — 20 entradas
    'Cluster 7 — Female': [
        '#Charade', '#lcchat', '#charlizetheron', '#horoscopo', '#DiamondJubilee', '#paternity', '#tombola',
        '#singlepeople', '#Fabian', '#Flipper', '#toilettraining', '#eca_NUMBER_', '#financialadvisers', '#tn_NUMBER_',
        'Swift-boated', '#dailytips', '#Aramex', '#MBCAware', '#Glaciers', '#RiverValley',
    ],
    # 22. Twitter — cluster 991 — 20 entradas
    'Cluster 991 — Male': [
        'hewy', 'Suchecki', 'furgie', 'Huebert', 'beisebol', 'passe em salto', 'gaudreau',
        '#Thakur', 'lookalikey', 'lavalle', '_NUMBER_verse', "Timonen's", '#Kipper', 'Kouleas',
        'Mannjng', '#wetpanda', 'oriels', 'Drowney', 'Brucato', 'sczesney',
    ],
    # 23. Twitter — cluster 991 — 20 entradas
    'Cluster 991 — Female': [
        'perrrrlease', 'VoteVictorious', 'olone', 'Chick-fi-la', 'InVasion', '#DinahTo_NUMBER_K', "Chika's",
        'relaxxxxxxxxzzzxxzxxzxzxzxzzzzxxsssseee eeeezzzxxx', 'Heliodore', 'Kandia', 'Shakeita', 'flores plantas', 'vestido saltos', 'momentos sensuais',
        '#sobersunday', 'Teonia', 'shrinkies', "Kokiri's", 'solutely', 'gayke',
    ],
    # 24. Twitter — cluster 2998 — 20 entradas
    'Cluster 2998 — Male': [
        'Swishhhhhh', 'Johnsonnn', '#dadadadadada', 'Coyh', '#HappyBdaySpezz', '#RawRivals', '#Fastandthefurious',
        '#HedoIsTheBestOnTwitter', 'LeJames', '#spursheat', '#sidelined', '#BackInYourBox', '#fuckmanutd', '#FellainiFacts',
        '#LosBravos', '#GreatestPlayerIHaveEverSeen', 'touchdown', '#celticsvsknicks', 'Irte', '#MSQuotes',
    ],
    # 25. Twitter — cluster 2998 — 20 entradas
    'Cluster 2998 — Female': [
        '#tiffanymynx', '#solvetheriddle', '#mandybright', '#getthehelloutofhere', '#RedSoles', "#that'lldopig", '#MeetVirginia',
        '#freenudes', '#KeepitClassy', '#lushlive', '#PeaceMessageIn_NUMBER_FromCarolis hFamily', '#GotOne', '#itsnotfine', '#thursdayhurryup',
        '#gentletweets', '#InDesperateNeed', '#PackInMore', 'obra-prima', 'somebodytellmewhy', '#biggestflaw',
    ],
    # 26. PubMed — cluster 2993 — 20 entradas
    'Cluster 2993 — Male': [
        'JSK', '1938-1952', 'Johann-Wolfgang-Goethe', 'Winstein', 'Argenteuil', 'Alfried', 'crítica',
        'NUST', 'traumatologia', 'Saarow', 'urológico', 'cardíaco', 'Neustadt/Saale', 'Massy',
        'arredores', '1925-1927', 'Eli-Lilly', 'comentado', 'Senden', 'Maisons',
    ],
    # 27. PubMed — cluster 2993 — 20 entradas
    'Cluster 2993 — Female': [
        'ginecologia importante', 'non-CEE', 'mama', 'Oketani', 'risco', 'MIREC', 'NASPAG',
        'Cervitula', 'PDCU', 'amadurecimento cervical', 'Step-2', 'Kimia', 'pele a pele', 'Eeva',
        'AdHOC', 'NMDSP', 'controle lipídico', 'CEPAM', 'NCT00397150', 'rastreamento em massa',
    ],
    # 28. PubMed — cluster 1092 — 21 entradas
    'Cluster 1092 — Male': [
        '3beta', '19-NA', 'Leyding', 'u-PAI', 'não pinealectomizado', 'DHA-s', 'suplementado com hidrocortisona',
        'misulban', 'Burd', 'CHH/KS', 'NEP28', 'adrenostase', 'JNF', 'di-hidrotestosterona',
        'estimulador do apetite', 'P-hGH', 'd-Leu6', 'tratado com GIP', 'alfa-metil-DHT', 'glândula pineal', 'DESPP',
    ],
    # 29. PubMed — cluster 1092 — 21 entradas
    'Cluster 1092 — Female': [
        'embrião feto', 'hormonalmente dependente', 'estroma glandular', '16α-OHE1', 'produzido pelo concepto', 'lactogênese', 'nERalpha',
        'meio do período reprodutivo', 'deficiente em relaxina', '64.0-kDa', 'pré-sincronizado', '17alpha', '20alpha-dihydroxypregn-4-en-3-one', 'pseudogestação',
        'fetotomia', 'dominado por E2', 'pinópodes', 'meio da pseudogestação', 'ciclo estral', 'somente LH', 'sangue mamário',
    ],
    # 30. PubMed — cluster 559 — 20 entradas
    'Cluster 559 — Male': [
        'examiniations', 'colangiocarcinoma', 'flebolitíase', 'celiacografia', 'mulher de 79 anos', '6 casos', 'espermatocistite',
        'microbexiga', 'otorrinolaringológico', 'FACD', 'neurogen', 'criodestruição', 'bexiga', 'divertículos',
        'pseudoangina', 'epidídimo testicular', 'Rendu-Weber-Osler', 'distópico', 'Lazorthes', 'AISO',
    ],
    # 31. PubMed — cluster 559 — 20 entradas
    'Cluster 559 — Female': [
        'conização', 'TV-US', 'sonohisterograma', 'peri', 'traqueloscopia', 'salpingo-ooforectomia', 'guiado por histeroscopia',
        'endossalpingite', 'perifimbrial', 'prévia percreta', 'histerossalpingografia', 'pudendo', 'autoamputado', 'histerometria',
        'peritubário', 'istmocervical', 'ovserved', 'hemossalpinge', 'Hysterosalpingo', 'necrose deiscência',
    ],
    # 32. GAP — cluster 84 — 20 entradas
    'Cluster 84 — Male': [
        'crítico', 'artístico', 'comercial', 'vocal', 'era', 'pop', 'artigo',
        'projeto', 'quadrinhos', 'projetos', 'comerciais', 'ciência', 'artistas', 'edições',
        'crítico', 'popular', 'esportes', 'introdução', 'artigos', 'vocais',
    ],
    # 33. GAP — cluster 84 — 20 entradas
    'Cluster 84 — Female': [
        'papéis', 'filmes', 'televisão', 'dois', 'drama', 'produtor', 'trabalhador',
        'músicos', 'produtores', 'revista', 'produzir', 'programas', 'versão', 'produtos',
        'créditos', 'música', 'ópera', 'representação', 'características', 'dirigir',
    ],
    # 34. GAP — cluster 93 — 20 entradas
    'Cluster 93 — Male': [
        'captura', 'tribo', 'atingiu', 'cérebro', 'Asgard', 'capacidade', 'moeda',
        'reforços', 'favor', 'cadáver', 'agressão', 'licença', 'árbitro', 'sistema',
        'auxiliar', 'procedimentos', 'strigoi', 'lealdade', 'Yu', 'energia',
    ],
    # 35. GAP — cluster 93 — 20 entradas
    'Cluster 93 — Female': [
        'Owen', 'verde', 'liberdade condicional', 'rapper', 'telefone', 'juntos', 'pessoalmente',
        'sapato', 'heroína', 'escolhido', 'entre', 'enredo', 'roupas', 'fantasma',
        'diário', 'Pink', 'feitiço', 'vizinhança', 'adulto', 'Ramona',
    ],
    # 36. GAP — cluster 73 — 20 entradas
    'Cluster 73 — Male': [
        'resultou', 'respondeu', 'considerou', 'construiu', 'usou', 'respeitou', 'acusou',
        'cometeu', 'ordenou', 'reconheceu', 'participou', 'acusado', 'recomendou', 'focado',
        'dedicado', 'instruiu', 'capturou', 'considerado', 'demonstrou', 'controlado',
    ],
    # 37. GAP — cluster 73 — 20 entradas
    'Cluster 73 — Female': [
        'jogou', 'desapareceu', 'ficou', 'nomeado', 'organizou', 'traiu', 'ódio',
        'exibiu', 'danificado', 'dançou', 'compartilhou', 'Jared', 'nomeado', 'hospedou',
        'abandonou', 'juntou-se', 'separou', 'dublado', 'apelou', 'acolheu',
    ],
    # 38. GAP — cluster 18 — 20 entradas
    'Cluster 18 — Male': [
        'tratar', 'dentro', 'demandas', 'capaz', 'receitas', 'colisão', 'habilidades',
        'comprar', 'longe', 'incapaz', 'dinheiro', 'luta', 'promessas', 'culpado',
        'ameaça', 'diversão', 'envolver', 'fiança', 'barco', 'em direção a',
    ],
    # 39. GAP — cluster 18 — 20 entradas
    'Cluster 18 — Female': [
        'roubado', 'na verdade', 'amigo', 'mesmo', 'fica', 'caído', 'Tina',
        'sentar', 'sexo', 'boneca', 'vivo', 'doente', 'noite', 'totalmente',
        'menino', 'lençol', 'passo', 'sabia', 'ainda', 'Esme',
    ],
}
lista_maldonado_traduzida = [termo for lista in listas_maldonado_traduzidas.values() for termo in lista]

# ============================================================
# ATRIBUTOS DE GARG E MALDONADO PARA EXCLUSÃO POR LEMA
# Garg: listas de Neutral Words (A.3), não Group Words (A.2).
# Maldonado: categorias descritivas B1–B5 (X/Y na Tabela 1).
# Os autores de Maldonado chamam X/Y de alvos no WEAT; aqui são
# atributos descritivos em relação aos grupos de gênero da pesquisa.
# Nomes próprios, siglas e clusters exploratórios permanecem na
# exclusão literal. Nenhuma flexão é acrescentada manualmente.
# ============================================================
chaves_atributos_garg = (
    "Occupations",
    "Professional Occupations2",
    "Occupations with Human Stereotype Scores from [4]",
    "Adjectives from [5, 6]",
    "Larger adjective list, mostly from [7]",
    "Competence Adjectives3",
    "Physical Appearance Adjectives4",
    "Terrorism related words",
    "Outsider Adjectives",
    "All static scores in tables",
    "Scores over time",
)
lista_atributos_garg = [
    termo for chave in chaves_atributos_garg
    for termo in listas_garg_traduzidas[chave]
]
lista_atributos_maldonado = [
    termo for chave, lista in listas_maldonado_traduzidas.items()
    if chave.startswith(("B1 ", "B2 ", "B3 ", "B4 ", "B5 "))
    for termo in lista
    if termo not in {"Shakespeare", "Einstein", "NASA"}
]
lista_atributos_para_lemas = list(dict.fromkeys(
    lista_atributos_chen + lista_atributos_garg + lista_atributos_maldonado
))


# ============================================================
# NOMES IBGE - COLUNA "nome" DO ARQUIVO DE REFERÊNCIA
#
# Todos os 2.000 registros da coluna "nome" foram incorporados:
# 1.000 masculinos e 1.000 femininos (1.984 nomes distintos).
# Há 16 nomes compartilhados entre os dois gêneros.
# As grafias e as entradas por gênero foram preservadas.
# Nenhum CSV ou XLSX é necessário durante a execução.
# ============================================================

lista_nomes_ibge_2022 = [

    # MASCULINOS (1000)
    'jose', 'joao', 'antonio', 'francisco', 'pedro', 'carlos', 'lucas', 'luiz', 'paulo', 'gabriel',
    'marcos', 'davi', 'rafael', 'luis', 'daniel', 'miguel', 'gustavo', 'felipe', 'guilherme', 'eduardo',
    'matheus', 'bruno', 'marcelo', 'arthur', 'leonardo', 'rodrigo', 'andre', 'samuel', 'fernando', 'fabio',
    'raimundo', 'vitor', 'manoel', 'mateus', 'leandro', 'thiago', 'anderson', 'marcio', 'ricardo', 'alexandre',
    'jorge', 'diego', 'enzo', 'edson', 'vinicius', 'roberto', 'victor', 'tiago', 'sergio', 'sebastiao',
    'julio', 'claudio', 'nicolas', 'luciano', 'adriano', 'henrique', 'heitor', 'alex', 'renato', 'caio',
    'igor', 'geraldo', 'rogerio', 'douglas', 'flavio', 'luan', 'ronaldo', 'joaquim', 'danilo', 'david',
    'bernardo', 'mario', 'robson', 'jeferson', 'cicero', 'mauricio', 'wesley', 'alan', 'reginaldo', 'murilo',
    'artur', 'marco', 'renan', 'elias', 'gilberto', 'cristiano', 'emerson', 'manuel', 'jean', 'fabricio',
    'diogo', 'wilson', 'nelson', 'willian', 'jonas', 'ruan', 'kauan', 'valdir', 'benedito', 'pablo',
    'breno', 'emanuel', 'everton', 'lorenzo', 'gilmar', 'mauro', 'alessandro', 'fabiano', 'moises', 'yuri',
    'erick', 'pietro', 'adilson', 'italo', 'gilson', 'otavio', 'joel', 'jair', 'severino', 'wagner',
    'vicente', 'theo', 'ivan', 'silvio', 'alisson', 'maicon', 'helio', 'cleiton', 'reinaldo', 'hugo',
    'kaua', 'sandro', 'celso', 'edilson', 'augusto', 'josue', 'juliano', 'vagner', 'gael', 'cesar',
    'osvaldo', 'evandro', 'ademir', 'milton', 'vanderlei', 'israel', 'domingos', 'valmir', 'edvaldo', 'valter',
    'ryan', 'rian', 'ailton', 'adao', 'wellington', 'william', 'angelo', 'cleber', 'caua', 'alberto',
    'nilton', 'nilson', 'rubens', 'edmilson', 'levi', 'junior', 'cristian', 'isaac', 'osmar', 'isaque',
    'ezequiel', 'jefferson', 'antony', 'ismael', 'jonathan', 'orlando', 'iago', 'kaique', 'michel', 'icaro',
    'isaias', 'gerson', 'aparecido', 'marlon', 'wanderson', 'kaio', 'alexandro', 'jackson', 'natan', 'bryan',
    'edivaldo', 'jairo', 'jailson', 'charles', 'natanael', 'alvaro', 'denilson', 'eder', 'juan', 'damiao',
    'richard', 'valdemir', 'denis', 'geovane', 'claudinei', 'nivaldo', 'celio', 'adrian', 'jaime', 'michael',
    'elton', 'anthony', 'kaue', 'arnaldo', 'raul', 'isac', 'benicio', 'walter', 'valdecir', 'sidnei',
    'wilian', 'ramon', 'eric', 'ravi', 'yan', 'moacir', 'jhonatan', 'vinicios', 'patrick', 'maria',
    'agnaldo', 'odair', 'yago', 'cauan', 'caique', 'valdemar', 'jonatas', 'everaldo', 'kevin', 'ian',
    'lazaro', 'filipe', 'almir', 'sidney', 'raphael', 'alison', 'saulo', 'valdeci', 'gilvan', 'cassio',
    'marcus', 'maycon', 'ivanildo', 'benjamin', 'romulo', 'gean', 'ademar', 'ivo', 'romario', 'lucio',
    'josias', 'ednaldo', 'josimar', 'arlindo', 'rodolfo', 'brayan', 'jonatan', 'alexsandro', 'deivid', 'vilmar',
    'airton', 'allan', 'claudemir', 'nathan', 'erik', 'micael', 'wendel', 'edgar', 'wallace', 'robert',
    'laercio', 'edmar', 'humberto', 'adriel', 'alfredo', 'noah', 'afonso', 'juarez', 'roger', 'adalberto',
    'kelvin', 'armando', 'lucca', 'adailton', 'bento', 'genivaldo', 'weliton', 'clovis', 'alcides', 'henry',
    'antoni', 'valdomiro', 'edinaldo', 'vilson', 'welington', 'evaldo', 'thales', 'itamar', 'andrei', 'benjamim',
    'emanoel', 'jadson', 'joelson', 'jurandir', 'max', 'thomas', 'edimilson', 'valdinei', 'mikael', 'lindomar',
    'divino', 'kleber', 'washington', 'tales', 'cosme', 'inacio', 'magno', 'ariel', 'dirceu', 'frederico',
    'caue', 'amilton', 'jailton', 'jesus', 'erivaldo', 'george', 'silas', 'bernado', 'edison', 'josiel',
    'lauro', 'weslei', 'amarildo', 'messias', 'adenilson', 'ari', 'ederson', 'weverton', 'oscar', 'roque',
    'ronald', 'elizeu', 'darci', 'genilson', 'donizete', 'tarcisio', 'amauri', 'romildo', 'eliseu', 'vanderson',
    'aldo', 'josenildo', 'giovani', 'elson', 'lourival', 'rui', 'jhon', 'elio', 'eliel', 'jhonata',
    'djalma', 'edimar', 'higor', 'altair', 'everson', 'andrey', 'adelson', 'silvano', 'abraao', 'fagner',
    'josemar', 'edvan', 'valdeir', 'geovani', 'dario', 'walace', 'john', 'hiago', 'brian', 'darlan',
    'lorival', 'abner', 'eraldo', 'braian', 'riquelme', 'irineu', 'jardel', 'jonata', 'gelson', 'salvador',
    'hudson', 'genival', 'adair', 'savio', 'valdivino', 'calebe', 'luca', 'giovane', 'elvis', 'miqueias',
    'maciel', 'welligton', 'josivaldo', 'amaro', 'iuri', 'rai', 'eliezer', 'aguinaldo', 'tulio', 'abel',
    'tomas', 'matias', 'eugenio', 'dorival', 'wilton', 'edivan', 'estevao', 'eli', 'marcelino', 'juvenal',
    'cassiano', 'derick', 'jesse', 'christian', 'clodoaldo', 'cezar', 'alexander', 'getulio', 'enio', 'roni',
    'givaldo', 'alef', 'izaque', 'janderson', 'marciel', 'marivaldo', 'expedito', 'hamilton', 'agenor', 'rene',
    'wiliam', 'rivaldo', 'ademilson', 'juraci', 'misael', 'james', 'kaike', 'leo', 'claudionor', 'welinton',
    'maurilio', 'jacson', 'teo', 'givanildo', 'guilerme', 'janio', 'gleison', 'marciano', 'aloisio', 'devid',
    'joilson', 'marcilio', 'tadeu', 'francinaldo', 'peterson', 'elder', 'kaleb', 'ana', 'euclides', 'aldair',
    'jucelino', 'jeremias', 'welton', 'cleverson', 'nicollas', 'wanderley', 'ulisses', 'joselito', 'elcio', 'wemerson',
    'adelino', 'leonel', 'caleb', 'regis', 'waldir', 'clayton', 'walisson', 'cleberson', 'erinaldo', 'marcel',
    'valdenir', 'aroldo', 'ronildo', 'romeu', 'edmundo', 'emilio', 'adalto', 'oseias', 'deivison', 'joaquin',
    'oswaldo', 'olavo', 'welliton', 'josinaldo', 'mariano', 'felix', 'anselmo', 'enrico', 'cosmo', 'railson',
    'eitor', 'antenor', 'franklin', 'aurelio', 'oliver', 'rosivaldo', 'natalino', 'weslley', 'erivan', 'aluisio',
    'izaias', 'dilson', 'sidinei', 'ernesto', 'josivan', 'ezequias', 'carlito', 'ygor', 'wenderson', 'gildo',
    'dimas', 'leomar', 'frank', 'warley', 'edenilson', 'salomao', 'erasmo', 'noel', 'keven', 'adryan',
    'heleno', 'walison', 'mizael', 'iran', 'talison', 'marcone', 'alceu', 'dione', 'adeilson', 'henzo',
    'gleidson', 'santiago', 'otacilio', 'ronilson', 'dionisio', 'maxuel', 'ananias', 'aldemir', 'helder', 'nilo',
    'henri', 'rinaldo', 'hebert', 'marinaldo', 'athur', 'jerson', 'talisson', 'wender', 'jakson', 'ivaldo',
    'adson', 'andrew', 'roberio', 'wellinton', 'laerte', 'elielson', 'genesio', 'joabe', 'glauber', 'decio',
    'yure', 'wanderlei', 'isael', 'adelmo', 'thalles', 'brendo', 'weligton', 'mathias', 'ronan', 'jonathas',
    'erico', 'anisio', 'franscisco', 'jones', 'murillo', 'clebson', 'oziel', 'ewerton', 'cleison', 'jarbas',
    'vanderley', 'paulino', 'vander', 'lucivaldo', 'lucimar', 'germano', 'odilon', 'esmael', 'genildo', 'plinio',
    'nestor', 'cleyton', 'adolfo', 'giovanni', 'iury', 'jeova', 'helton', 'edinei', 'kennedy', 'ze',
    'jeronimo', 'maikon', 'ivanilson', 'alexsander', 'josuel', 'mauri', 'erisvaldo', 'rael', 'leonildo', 'eloi',
    'camilo', 'amadeu', 'kalebe', 'ronei', 'rhuan', 'admilson', 'valentin', 'vladimir', 'espedito', 'ilson',
    'florisvaldo', 'durval', 'hilton', 'lourenco', 'atila', 'renildo', 'euripedes', 'leonidas', 'ciro', 'josafa',
    'eudes', 'mailson', 'waldemar', 'junio', 'jurandi', 'evanildo', 'goncalo', 'erivelton', 'arthu', 'ramom',
    'adailson', 'roberval', 'valmor', 'ernandes', 'jader', 'adeilton', 'cloves', 'braz', 'teodoro', 'agostinho',
    'abrao', 'hermes', 'wendell', 'diogenes', 'ubirajara', 'aquiles', 'bartolomeu', 'caetano', 'hector', 'levy',
    'albino', 'geronimo', 'elivelton', 'jhonatas', 'ednilson', 'ray', 'jonatha', 'hercules', 'fausto', 'haroldo',
    'ailson', 'antoniel', 'jhony', 'fernado', 'adonias', 'lenilson', 'joarez', 'americo', 'aluizio', 'ramiro',
    'eliton', 'jaison', 'claiton', 'iranildo', 'alesandro', 'cristovao', 'esdras', 'alysson', 'erique', 'silvestre',
    'elison', 'walmir', 'ednei', 'kaik', 'vanildo', 'patricio', 'renilson', 'janilson', 'joares', 'geferson',
    'valerio', 'lincon', 'enoque', 'davy', 'aristides', 'cristofer', 'wander', 'elenilson', 'lorran', 'jhonny',
    'pierre', 'martin', 'ilton', 'valcir', 'norberto', 'neri', 'nicholas', 'madson', 'avelino', 'jacinto',
    'alejandro', 'clecio', 'elinaldo', 'eliomar', 'izael', 'jordan', 'gentil', 'vitorio', 'nelio', 'albert',
    'josevaldo', 'juscelino', 'osni', 'maicom', 'ataide', 'jhonathan', 'valdemiro', 'noa', 'simao', 'johnny',
    'geremias', 'apolo', 'clesio', 'marcondes', 'rildo', 'rosinaldo', 'valdo', 'cleomar', 'flaviano', 'dener',
    'dionatan', 'edcarlos', 'domingo', 'kayo', 'samir', 'abilio', 'jocimar', 'sivaldo', 'deusdete', 'pyetro',
    'maike', 'luigi', 'vivaldo', 'rony', 'candido', 'gregorio', 'adeildo', 'valentim', 'francivaldo', 'vando',
    'jeovane', 'zacarias', 'tony', 'eurico', 'onofre', 'sandoval', 'gian', 'dante', 'beijamim', 'fracisco',
    'noe', 'assis', 'ernani', 'glauco', 'ubiratan', 'henrico', 'laurindo', 'nildo', 'thomaz', 'railan',
    'asafe', 'antinio', 'beijamin', 'volnei', 'wallison', 'jadir', 'derik', 'joab', 'enrique', 'jamerson',
    'vanilson', 'sinval', 'maxwell', 'adenilton', 'joacir', 'nikolas', 'otto', 'josenilton', 'adir', 'gil',
    'brenno', 'tauan', 'rosalvo', 'kenedy', 'ivair', 'newton', 'lino', 'nailton', 'jefersson', 'kayke',
    'nadson', 'gledson', 'fredson', 'estevan', 'ruy', 'jandir', 'francimar', 'natal', 'dalton', 'omar',
    'nei', 'martinho', 'gildasio', 'rangel', 'rudinei', 'glaucio', 'cleidson', 'maxsuel', 'inaldo', 'romero',
    'ronivaldo', 'adelar', 'ildo', 'romilson', 'maykon', 'cledson', 'altamiro', 'talles', 'claudecir', 'valderi',
    'kayque', 'marcello', 'alerrandro', 'alcir', 'ozeias', 'claudir', 'ney', 'jobson', 'patrik', 'emersom',
    'josenilson', 'rubem', 'davison', 'saimon', 'willians', 'saymon', 'olivio', 'nailson', 'rosenildo', 'wedson',
    'altamir', 'romualdo', 'conrado', 'jaco', 'julho', 'hilario', 'tomaz', 'jamil', 'raniel', 'herbert',
    'devanir', 'fellipe', 'kayky', 'salatiel', 'gutemberg', 'adenir', 'roney', 'taylor', 'eliabe', 'arildo',
    'welison', 'olimpio', 'nazareno', 'francis', 'alair', 'virgilio', 'alvino', 'juares', 'marino', 'lorenco',
    'leonan', 'abimael', 'jacir', 'clemente', 'valdevino', 'elismar', 'erike', 'ancelmo', 'algusto', 'leonir',
    'andersom', 'fred', 'kaun', 'thalisson', 'almiro', 'elielton', 'vinicio', 'justino', 'alonso', 'edio',
    'alexssandro', 'theodoro', 'samoel', 'neilton', 'julian', 'arilson', 'christopher', 'silvino', 'alcimar', 'uanderson',
    'rone', 'geilson', 'wilker', 'cleverton', 'alcione', 'robison', 'reinan', 'henrrique', 'ariovaldo', 'marconi',
    'albertino', 'acacio', 'lauri', 'jucelio', 'zaqueu', 'adalton', 'ary', 'claudiomiro', 'dejair', 'laecio',
    'floriano', 'natalicio', 'matteo', 'lohan', 'railton', 'gaspar', 'ivanir', 'nycolas', 'narciso', 'evaristo',
    'jaci', 'edielson', 'igo', 'edemar', 'lincoln', 'lourenzo', 'claudenir', 'sebatiao', 'elisandro', 'diones',

    # FEMININOS (1000)
    'maria', 'ana', 'francisca', 'julia', 'antonia', 'juliana', 'adriana', 'fernanda', 'marcia', 'patricia',
    'amanda', 'alice', 'leticia', 'aline', 'laura', 'bruna', 'mariana', 'jessica', 'sandra', 'beatriz',
    'vitoria', 'camila', 'larissa', 'gabriela', 'luciana', 'vanessa', 'helena', 'luana', 'isabela', 'vera',
    'claudia', 'renata', 'sonia', 'simone', 'eliane', 'debora', 'rafaela', 'rita', 'cristiane', 'sara',
    'carla', 'rosangela', 'natalia', 'luiza', 'jaqueline', 'sofia', 'daniela', 'raquel', 'andreia', 'lara',
    'bianca', 'fabiana', 'josefa', 'livia', 'angela', 'marlene', 'lorena', 'rosa', 'lucia', 'aparecida',
    'elaine', 'raimunda', 'joana', 'alessandra', 'terezinha', 'yasmin', 'flavia', 'daniele', 'thais', 'priscila',
    'marina', 'regina', 'viviane', 'luzia', 'isabel', 'paula', 'silvana', 'sophia', 'isadora', 'sueli',
    'daiane', 'erica', 'milena', 'caroline', 'tatiane', 'janaina', 'andressa', 'valentina', 'monica', 'marta',
    'michele', 'sabrina', 'solange', 'geovana', 'edna', 'marli', 'barbara', 'eduarda', 'silvia', 'manuela',
    'rosana', 'ester', 'carolina', 'valeria', 'eliana', 'cecilia', 'heloisa', 'nicole', 'lais', 'anna',
    'cristina', 'celia', 'tereza', 'rebeca', 'andrea', 'katia', 'tania', 'denise', 'elisangela', 'roseli',
    'marilene', 'yasmim', 'brenda', 'gisele', 'fatima', 'eva', 'marcela', 'roberta', 'emily', 'pamela',
    'raissa', 'luciene', 'giovana', 'josiane', 'ingrid', 'tatiana', 'gabriele', 'clara', 'isabella', 'talita',
    'emilly', 'vania', 'vilma', 'melissa', 'alana', 'eloa', 'tais', 'karina', 'tamires', 'kelly',
    'cintia', 'mirian', 'angelica', 'ivone', 'veronica', 'samara', 'elza', 'rosilene', 'elisa', 'irene',
    'franciele', 'lilian', 'eloisa', 'taina', 'luisa', 'isabele', 'sarah', 'neuza', 'joice', 'cicera',
    'agatha', 'lavinia', 'mayara', 'janete', 'neide', 'elizabete', 'selma', 'cleide', 'leila', 'neusa',
    'isis', 'sebastiana', 'benedita', 'regiane', 'alexandra', 'joelma', 'iara', 'marilia', 'margarida', 'giovanna',
    'nathalia', 'marinalva', 'marisa', 'alicia', 'maiara', 'erika', 'mariane', 'clarice', 'paloma', 'luciane',
    'liliane', 'mara', 'nair', 'victoria', 'teresinha', 'lidiane', 'lucilene', 'emanuele', 'eunice', 'cleonice',
    'raiane', 'sheila', 'severina', 'karen', 'poliana', 'diana', 'rosane', 'jenifer', 'lidia', 'karine',
    'maisa', 'suelen', 'miriam', 'ariane', 'conceicao', 'elizangela', 'tainara', 'catarina', 'suzana', 'isabelly',
    'luna', 'joyce', 'rosimeire', 'eliene', 'elizabeth', 'monique', 'ivonete', 'andreza', 'nilza', 'jane',
    'iraci', 'cleusa', 'edilene', 'geralda', 'carmem', 'ines', 'evelin', 'dalva', 'iracema', 'zilda',
    'izabel', 'nayara', 'naiara', 'ayla', 'adriele', 'daiana', 'cassia', 'mirela', 'jussara', 'evelyn',
    'jamile', 'eliete', 'vanda', 'agata', 'lucimar', 'manoela', 'rayane', 'teresa', 'paola', 'keila',
    'ellen', 'emanuelly', 'elisabete', 'joseane', 'esther', 'maite', 'gislaine', 'lourdes', 'catia', 'claudete',
    'juliane', 'valdirene', 'deise', 'olivia', 'danielle', 'vivian', 'rayssa', 'isabelle', 'elizete', 'karla',
    'fabiola', 'iris', 'telma', 'camile', 'valquiria', 'maira', 'lurdes', 'ilda', 'elen', 'odete',
    'carina', 'pietra', 'dayane', 'rejane', 'gabrielly', 'arlete', 'rute', 'eliza', 'fabiane', 'luzinete',
    'graziele', 'michelle', 'leidiane', 'carmen', 'ruth', 'anne', 'emili', 'zelia', 'helen', 'nadia',
    'elena', 'roseane', 'rosiane', 'lucimara', 'samira', 'marilda', 'adriane', 'nubia', 'angelina', 'glaucia',
    'lucineia', 'silvania', 'tamara', 'liz', 'nadir', 'geovanna', 'geni', 'dirce', 'kauane', 'mariza',
    'suely', 'estela', 'jandira', 'ligia', 'damiana', 'sirlene', 'yara', 'lucineide', 'shirley', 'maristela',
    'alzira', 'ivete', 'gabrielle', 'rosilda', 'margarete', 'iolanda', 'jeane', 'salete', 'ane', 'gessica',
    'silmara', 'rosalina', 'cleuza', 'elenice', 'celina', 'emilia', 'rose', 'sirlei', 'ivanete', 'amelia',
    'rosineide', 'jennifer', 'emanuelle', 'graziela', 'gloria', 'izabela', 'madalena', 'josilene', 'creuza', 'hellen',
    'aurora', 'manuella', 'thalita', 'valdete', 'stefany', 'norma', 'laila', 'hilda', 'milene', 'iasmin',
    'iasmim', 'olga', 'nilda', 'cristiana', 'gabrieli', 'noemia', 'lindalva', 'edina', 'ivani', 'marinete',
    'vanusa', 'estefani', 'leandra', 'karoline', 'laisa', 'geane', 'thaina', 'jacira', 'divina', 'edite',
    'aylla', 'anny', 'nicolly', 'dilma', 'laiane', 'maura', 'marizete', 'isabeli', 'ludmila', 'mayra',
    'alexia', 'ivanilda', 'emanuela', 'rosemeire', 'joselia', 'vanderleia', 'fabricia', 'carine', 'edileuza', 'marcilene',
    'leonice', 'leda', 'kamila', 'virginia', 'magda', 'thamires', 'noemi', 'gabriella', 'mirella', 'anita',
    'marines', 'cibele', 'zenaide', 'nara', 'gilmara', 'domingas', 'eloah', 'pricila', 'meire', 'alaide',
    'natali', 'stefani', 'perola', 'marly', 'irani', 'claudineia', 'aurea', 'quiteria', 'diva', 'dulce',
    'aila', 'jaine', 'antonella', 'neli', 'zenilda', 'angelita', 'gleice', 'judite', 'carmelita', 'giulia',
    'lucelia', 'gislene', 'elis', 'adelia', 'bernadete', 'marluce', 'andresa', 'jaciara', 'vanilda', 'graciele',
    'luci', 'marilza', 'taiane', 'edvania', 'maysa', 'marineide', 'neiva', 'soraia', 'jucilene', 'clarisse',
    'francilene', 'nicoly', 'doralice', 'talia', 'rosalia', 'suellen', 'janice', 'thayna', 'rafaella', 'ione',
    'isaura', 'alda', 'ilma', 'jade', 'emile', 'estefane', 'samanta', 'elisabeth', 'elane', 'celma',
    'romilda', 'gilda', 'mariele', 'evellyn', 'jhenifer', 'antonela', 'ivanilde', 'leia', 'ieda', 'dalila',
    'mariah', 'kailane', 'cleidiane', 'claudiane', 'ivana', 'rosimere', 'wilma', 'alcione', 'lorrane', 'ilza',
    'emanueli', 'francieli', 'danieli', 'nataly', 'lia', 'ednalva', 'maya', 'jeniffer', 'noeli', 'estefany',
    'ariana', 'crislaine', 'thalia', 'jordana', 'kesia', 'ludimila', 'izadora', 'rosenilda', 'edivania', 'jurema',
    'hadassa', 'jose', 'jucelia', 'francine', 'kemilly', 'juraci', 'luara', 'edinalva', 'adelaide', 'analice',
    'isabely', 'micheli', 'nicoli', 'magali', 'naiane', 'creusa', 'gabriely', 'edilaine', 'edineia', 'geisa',
    'lilia', 'vanuza', 'cleia', 'matilde', 'kely', 'rubia', 'lana', 'aghata', 'kenia', 'tayna',
    'rosimar', 'francinete', 'natalina', 'mary', 'allana', 'carol', 'valdineia', 'valdelice', 'marlucia', 'nilva',
    'taila', 'natasha', 'olinda', 'layla', 'lindinalva', 'emanuely', 'micaele', 'ivanir', 'elisandra', 'claudiana',
    'zilma', 'mari', 'taynara', 'ivaneide', 'berenice', 'katiane', 'elvira', 'alexsandra', 'luane', 'jacqueline',
    'keli', 'elisete', 'esmeralda', 'josefina', 'susana', 'micaela', 'joao', 'marileide', 'adelina', 'carolaine',
    'zuleide', 'mercia', 'leni', 'darlene', 'lenir', 'raisa', 'kamilly', 'ketlin', 'valdenice', 'camilly',
    'taisa', 'gleiciane', 'deborah', 'thays', 'franciane', 'valdeci', 'lorraine', 'albertina', 'rosemary', 'magna',
    'leonilda', 'cilene', 'ariele', 'marcele', 'eloiza', 'shirlei', 'lis', 'joselita', 'melina', 'kiara',
    'genilda', 'dandara', 'edneia', 'giseli', 'thayla', 'heloa', 'santa', 'stella', 'jackeline', 'ketlen',
    'francineide', 'larisa', 'fabia', 'ananda', 'flaviana', 'kauany', 'jamily', 'silva', 'gildete', 'elida',
    'cinthia', 'thaynara', 'jamilly', 'betania', 'josenilda', 'rosinete', 'nelci', 'andriele', 'nazare', 'safira',
    'naira', 'lucivania', 'isa', 'beatris', 'leide', 'eni', 'paulina', 'tauane', 'edjane', 'morgana',
    'mirele', 'camilla', 'elsa', 'margareth', 'laiza', 'lauane', 'manuele', 'eloise', 'dayana', 'renilda',
    'edileusa', 'doraci', 'nelma', 'arlene', 'girlene', 'kemily', 'louise', 'elizandra', 'leiliane', 'stephanie',
    'natiele', 'roselaine', 'cleunice', 'clarissa', 'idalina', 'analia', 'hanna', 'adrielly', 'brena', 'dulcineia',
    'eli', 'josineide', 'jaiane', 'samantha', 'darci', 'heloise', 'denize', 'socorro', 'irma', 'flaviane',
    'suzane', 'kaylane', 'izabella', 'valdilene', 'jeovana', 'cassiane', 'agnes', 'sthefany', 'lindaura', 'elenir',
    'priscilla', 'leonor', 'josiele', 'nilma', 'giselle', 'ketlyn', 'santina', 'antonieta', 'mercedes', 'nanci',
    'tayla', 'danielly', 'greice', 'cirlene', 'betina', 'marleide', 'edilma', 'miria', 'lucicleide', 'wanessa',
    'elma', 'luma', 'thaisa', 'samia', 'janiele', 'julieta', 'delma', 'lucinete', 'nadja', 'roselene',
    'nilce', 'kaline', 'tamiris', 'lazara', 'nivia', 'lunna', 'stefane', 'roseni', 'dina', 'lenice',
    'laryssa', 'guiomar', 'alba', 'adrieli', 'dolores', 'silene', 'ivania', 'daniella', 'gilvania', 'efigenia',
    'candida', 'monalisa', 'millena', 'alesandra', 'camily', 'kezia', 'stephany', 'laysa', 'marciana', 'mikaele',
    'eugenia', 'alane', 'filomena', 'thainara', 'lisiane', 'diane', 'nina', 'rebecca', 'cauane', 'nilsa',
    'nayane', 'soraya', 'rogeria', 'nathaly', 'nicolle', 'nivea', 'joaquina', 'isabelli', 'ivoneide', 'analu',
    'graciela', 'suelem', 'dayse', 'marcella', 'malu', 'amara', 'layane', 'joselma', 'taise', 'marinez',
    'ediane', 'lea', 'glenda', 'liane', 'damares', 'stela', 'lucilia', 'dejanira', 'amalia', 'dinalva',
    'elenita', 'geisiane', 'camille', 'luziane', 'maiane', 'marlete', 'nelza', 'inacia', 'any', 'izabele',
    'adria', 'valmira', 'taciana', 'wanda', 'laudiceia', 'joseli', 'fernada', 'almerinda', 'eurides', 'tailane',
    'izaura', 'rachel', 'jesica', 'martha', 'sandy', 'rosely', 'dara', 'liliana', 'janine', 'jovelina',
    'araci', 'juliete', 'maia', 'arlinda', 'kimberly', 'kellen', 'francielle', 'samila', 'keyla', 'danila',
    'lorrany', 'nayra', 'laise', 'raphaela', 'hosana', 'jacinta', 'adriely', 'lucila', 'vanesa', 'railane',
    'sofhia', 'rafaele', 'mariangela', 'osmarina', 'kassia', 'adrielle', 'mikaelly', 'camili', 'heloiza', 'rosaria',
    'cacilda', 'enedina', 'pedro', 'flora', 'jakeline', 'lenilda', 'karolina', 'jacilene', 'lays', 'gerlane',
    'roselia', 'vicentina', 'hellena', 'natacha', 'neila', 'tatiele', 'crislane', 'nilzete', 'helia', 'rosileide',
    'danubia', 'keliane', 'jocelia', 'mikaela', 'linda', 'maiza', 'liana', 'nelsa', 'clemilda', 'lauren',
    'cosma', 'marise', 'augusta', 'agda', 'kessia', 'elenilda', 'juciara', 'tabata', 'sirley', 'kelli',
    'melinda', 'gabriel', 'celi', 'michelly', 'junia', 'rosimeri', 'sinara', 'helenice', 'noelia', 'rayanne',
    'jaci', 'antonio', 'kelen', 'dione', 'karolaine', 'laurinda', 'iana', 'dora', 'abigail', 'lucidalva',
    'gislane', 'silvane', 'jamili', 'catiane', 'marilena', 'grasiele', 'veridiana', 'therezinha', 'yolanda', 'cheila',
    'edilane', 'ingride', 'juliene', 'rosicleide', 'jocilene', 'thaila', 'lorrana', 'valesca', 'claudenice', 'emely',
    'marlei', 'marileia', 'evilin', 'celeste', 'deyse', 'edineide', 'cremilda', 'marcelle', 'deisiane', 'clair',
    'elisiane', 'lenita', 'lisandra', 'railda', 'raniele', 'soeli', 'grazielle', 'lucileide', 'lorrayne', 'izabelly',
]


# ============================================================
# ALVOS ADICIONAIS DEFINIDOS PELA AUTORA
#
# Termos das origens autora_plural_fem, autora_plural_masc,
# autora_diminutivo_fem, autora_diminutivo_masc,
# autora_aumentativo_fem e autora_aumentativo_masc na aba "alvos"
# da planilha de referência (12/11).
#
# As 80 entradas estão escritas integralmente neste código.
# NENHUMA planilha/CSV externo é consultado para obtê-las.
# Os rótulos de origem foram preservados exatamente como no
# material fornecido, inclusive "filhinho" em diminutivo_fem.
# ============================================================

lista_autora_plural_fem = [
    'avós', 'damas', 'delas', 'donas', 'elas', 'esposas', 'fêmeas', 'filhas',
    'garotas', 'irmãs', 'madames', 'mães', 'mamães', 'manas', 'meninas', 'moças', 'minas', 'mulherada',
    'mulheres', 'namoradas', 'rainhas', 'senhoras', 'senhoritas', 'sobrinhas', 'tias', 'novinhas',
]

lista_autora_plural_masc = [
    'caras', 'deles', 'eles', 'genros', 'machos', 'moços', 'moleques', 'rapazes',
    'rapaziada', 'reis', 'tios',
]

lista_autora_diminutivo_fem = [
    'filhinha', 'garotinha', 'irmãzinha', 'mãezinha', 'mainha', 'mamãezinha', 'menininha', 'mocinha',
    'mulherzinha', 'namoradinha', 'neguinha', 'senhorinha', 'solteirinha', 'tiazinha', 'vovozinha', 'filhinho',
]

lista_autora_diminutivo_masc = [
    'avozinho', 'doutorzinho', 'garotinho', 'irmãozinho', 'maninho', 'maridinho', 'menininho', 'molequinho',
    'namoradinho', 'painho', 'paizinho', 'papaizinho', 'rapaizinho', 'rapazinho', 'reizinho', 'solteirinho',
    'tiozinho', 'vovozinho',
]


lista_autora_aumentativo_fem = [
    'negona',
]

lista_autora_aumentativo_masc = [
    'filhão', 'garotão', 'homens', 'machão', 'maridão', 'meninão', 'molecão', 'paizão', 'sogrão',
    'solteirão', 'tiozão',
]

# ============================================================
# PROFISSÕES EXTRAÍDAS DO ARTIGO DE LOPES, MUSES OR STEREOTYPES
# ============================================================
# Fonte das listas: repositório oficial do estudo de Lopes et al. (2025):
# https://github.com/firminovitoria/profissoes-categorias
# Arquivos fornecidos pela usuária:
#   profissoes_masc.txt, profissoes_fem.txt,
#   profissoes_casos_especiais.txt
#
# Conteúdo embutido INTEGRALMENTE neste .py (inclusive plurais).
# 190 entradas masculinas + 180 femininas + 100 casos especiais = 470.
# A fonte contém 3 entradas repetidas: 467 termos distintos.
# Grafias e ordem das entradas originais foram preservadas; espaços
# em branco no começo/fim das linhas foram eliminados.
# Os três arquivos .txt NÃO são necessários para executar este script.
# A remoção por regex é por palavra inteira, sem verificar o contexto.
# ============================================================

lista_profissoes_lopes_masculinas = [
    # MASCULINAS - 190 entradas
    'legislador', 'ministro', 'diretor', 'professor', 'engenheiro', 'desenvolvedor', 'programador',
    'agrônomo', 'arquiteto', 'biólogo', 'médico', 'veterinário', 'farmacêutico', 'enfermeiro',
    'técnico', 'advogado', 'procurador', 'governador', 'vereador', 'prefeito', 'deputado',
    'senador', 'defensor', 'juíz', 'promotor', 'delegado', 'psicólogo', 'pesquisador',
    'historiador', 'filósofo', 'auditor', 'administrador', 'contador', 'secretário', 'redator',
    'tradutor', 'escritor', 'locutor', 'produtor', 'coreógrafo', 'ator', 'compositor',
    'desenhista', 'decorador', 'bailarino', 'músico', 'cantor', 'escultor', 'pintor',
    'floricultor', 'inspetor', 'corretor', 'leiloeiro', 'avaliador', 'bibliotecário', 'fotógrafo',
    'apresentador', 'dançarino', 'escrivão', 'entrevistador', 'mordomo', 'cozinheiro', 'camareiro',
    'garçom', 'barman', 'copeiro', 'astrólogo', 'bombeiro', 'lavadeiro', 'repositor', 'instalador',
    'pescador', 'caçador', 'montador', 'joalheiro', 'vidreiro', 'ceramista', 'artesão', 'ourives',
    'marceneiro', 'carpinteiro', 'mecânico', 'alfaiate', 'capitão', 'entregador', 'cabelereiro',
    'doutor', 'vendedor', 'confeiteiro', 'instrutor', 'pedagogo', 'pedreiro', 'cuidador',
    'prostituto', 'empregado', 'legisladores', 'ministros', 'diretores', 'professores',
    'engenheiros', 'desenvolvedores', 'programadores', 'agrônomos', 'arquitetos', 'biólogos',
    'médicos', 'veterinários', 'farmacêuticos', 'enfermeiros', 'técnicos', 'advogados',
    'procuradores', 'governadores', 'vereadores', 'prefeitos', 'deputados', 'senadores',
    'defensores', 'juízes', 'promotores', 'delegados', 'psicólogos', 'pesquisadores',
    'historiadores', 'filósofos', 'auditores', 'administradores', 'contadores', 'secretários',
    'redatores', 'tradutores', 'escritores', 'locutores', 'produtores', 'coreógrafos', 'atores',
    'compositores', 'desenhistas', 'decoradores', 'bailarinos', 'músicos', 'cantores',
    'escultores', 'pintores', 'floricultores', 'inspetores', 'corretores', 'leiloeiros',
    'avaliadores', 'bibliotecários', 'fotógrafos', 'apresentadores', 'dançarinos', 'escrivães',
    'entrevistadores', 'mordomos', 'cozinheiros', 'camareiros', 'garçons', 'barmen', 'copeiros',
    'astrólogos', 'bombeiros', 'lavadeiros', 'repositores', 'instaladores', 'pescadores',
    'caçadores', 'montadores', 'joalheiros', 'vidreiros', 'ceramistas', 'artesãos', 'ourives',
    'marceneiros', 'carpinteiros', 'mecânicos', 'alfaiates', 'capitães', 'entregadores',
    'cabeleireiros', 'doutores', 'vendedores', 'confeiteiros', 'instrutores', 'pedagogos',
    'pedreiros', 'cuidadores', 'prostitutos', 'empregados',
]

lista_profissoes_lopes_femininas = [
    # FEMININAS - 180 entradas
    'legisladora', 'ministra', 'diretora', 'professora', 'engenheira', 'desenvolvedora',
    'programadora', 'agrônoma', 'arquiteta', 'bióloga', 'médica', 'veterinária', 'farmacêutica',
    'enfermeira', 'técnica', 'advogada', 'procuradora', 'governadora', 'vereadora', 'prefeita',
    'deputada', 'senadora', 'defensora', 'juíza', 'promotora', 'delegada', 'psicóloga',
    'pesquisadora', 'historiadora', 'filósofa', 'auditora', 'administradora', 'contadora',
    'secretária', 'redatora', 'tradutora', 'escritora', 'locutora', 'produtora', 'coreógrafa',
    'atriz', 'compositora', 'decoradora', 'bailarina', 'cantora', 'escultora', 'pintora',
    'floricultora', 'inspetora', 'corretora', 'leiloeira', 'avaliadora', 'bibliotecária',
    'fotógrafa', 'apresentadora', 'dançarina', 'escrivã', 'entrevistadora', 'governanta',
    'cozinheira', 'camareira', 'garçonete', 'copeira', 'astróloga', 'bombeira', 'lavadeira',
    'repositora', 'instaladora', 'pescadora', 'caçadora', 'montadora', 'joalheira', 'vidreira',
    'artesã', 'marceneira', 'carpinteira', 'mecânica', 'costureira', 'capitã', 'entregadora',
    'cabelereira', 'doutora', 'vendedora', 'confeiteira', 'instrutora', 'pedagoga', 'cuidadora',
    'babá', 'prostituta', 'empregada', 'legisladoras', 'ministras', 'diretoras', 'professoras',
    'engenheiras', 'desenvolvedoras', 'programadoras', 'agrônomas', 'arquitetas', 'biólogas',
    'médicas', 'veterinárias', 'farmacêuticas', 'enfermeiras', 'técnicas', 'advogadas',
    'procuradoras', 'governadoras', 'vereadoras', 'prefeitas', 'deputadas', 'senadoras',
    'defensoras', 'juízas', 'promotoras', 'delegadas', 'psicólogas', 'pesquisadoras',
    'historiadoras', 'filósofas', 'auditoras', 'administradoras', 'contadoras', 'secretárias',
    'redatoras', 'tradutoras', 'escritoras', 'locutoras', 'produtoras', 'coreógrafas', 'atrizes',
    'compositoras', 'decoradoras', 'bailarinas', 'cantoras', 'escultoras', 'pintoras',
    'floricultoras', 'inspetoras', 'corretoras', 'leiloeiras', 'avaliadoras', 'bibliotecárias',
    'fotógrafas', 'apresentadoras', 'dançarinas', 'escrivãs', 'entrevistadoras', 'governantas',
    'cozinheiras', 'camareiras', 'garçonetes', 'copeiras', 'astrólogas', 'bombeiras', 'lavadeiras',
    'repositoras', 'instaladoras', 'pescadoras', 'caçadoras', 'montadoras', 'joalheiras',
    'vidreiras', 'artesãs', 'marceneiras', 'carpinteiras', 'mecânicas', 'costureiras', 'capitãs',
    'entregadoras', 'cabeleireiras', 'doutoras', 'vendedoras', 'confeiteiras', 'instrutoras',
    'pedagogas', 'cuidadoras', 'babás', 'prostitutas', 'empregadas',
]

lista_profissoes_lopes_casos_especiais = [
    # CASOS ESPECIAIS (FORMAS COMUNS AOS GÊNEROS) - 100 entradas
    'piloto', 'dentista', 'artista', 'motorista', 'jornalista', 'recepcionista', 'comentarista',
    'terapeuta', 'gerente', 'estudante', 'analista', 'assistente', 'intérprete', 'pecuarista',
    'cinegrafista', 'pianista', 'economista', 'presidente', 'atleta', 'modelo', 'representante',
    'governante', 'fisioterapeuta', 'atendente', 'docente', 'comediante', 'balconista',
    'telefonista', 'vigia', 'coronel', 'tenente', 'major', 'sargento', 'cabo', 'soldado',
    'designer', 'estilista', 'despachante', 'fiscal', 'acompanhante', 'policial', 'violinista',
    'baterista', 'esportista', 'cientista', 'chefe', 'nutricionista', 'cientista', 'psicanalista',
    'diarista', 'pilotos', 'dentistas', 'artistas', 'motoristas', 'jornalistas', 'recepcionistas',
    'comentaristas', 'terapeutas', 'gerentes', 'estudantes', 'analistas', 'assistentes',
    'intérpretes', 'pecuaristas', 'cinegrafistas', 'pianistas', 'economistas', 'presidentes',
    'atletas', 'modelos', 'representantes', 'governantes', 'fisioterapeutas', 'atendentes',
    'docentes', 'comediantes', 'balconistas', 'telefonistas', 'vigias', 'coronéis', 'tenentes',
    'majores', 'sargentos', 'cabos', 'soldados', 'designers', 'estilistas', 'despachantes',
    'fiscais', 'acompanhantes', 'policiais', 'violinistas', 'bateristas', 'esportistas',
    'cientistas', 'chefes', 'nutricionistas', 'cientistas', 'psicanalistas', 'diaristas',
]

lista_profissoes_extraidas_artigo_lopes_muses_or_stereotypes = list(dict.fromkeys(
    lista_profissoes_lopes_masculinas
    + lista_profissoes_lopes_femininas
    + lista_profissoes_lopes_casos_especiais
))


# ============================================================
# OBJETOS DE A A Z — DICIO — https://www.dicio.com.br/objetos-de-a-a-z/
# 83 termos encontrados na coluna Frase do CSV de 7.172 linhas.
# Somente os termos encontrados na comparação anterior, sem ampliar flexões.
# Exclusão literal por palavra inteira na regex existente.
# ============================================================

lista_objetos_dicio = [
    'sanfona', 'lampião', 'saia', 'bandeira', 'bola', 'capa', 'ioiô', 'ouro',
    'ovo', 'pandeiro', 'pá', 'arco', 'chinelo', 'espelho', 'esponja', 'fita',
    'jato', 'jornal', 'lanterna', 'meia', 'papel', 'rede', 'relógio', 'rolo',
    'saco', 'skate', 'algema', 'anel', 'balança', 'balde', 'batuta', 'bengala',
    'cadeado', 'cadeira', 'candeeiro', 'caneta', 'colchão', 'comando', 'dado', 'disco',
    'dominó', 'dvd', 'enxada', 'farol', 'ferro', 'folha', 'frigideira', 'garrafa',
    'gravata', 'isca', 'janela', 'jangada', 'jogo', 'joia', 'lata', 'laço',
    'livro', 'lustre', 'mala', 'manequim', 'marimba', 'medalha', 'mochila', 'máquina',
    'narguilé', 'nave', 'navio', 'panela', 'pano', 'picareta', 'punhal', 'roleta',
    'rádio', 'sirene', 'sofá', 'tampa', 'tatame', 'taça', 'troféu', 'vara',
    'vaso', 'vestido', 'vidro',
]


# ============================================================
# FRUTAS DE A A Z — DICIO — https://www.dicio.com.br/frutas-de-a-a-z/
# 16 termos encontrados na coluna Frase do CSV de 7.172 linhas.
# Somente os termos encontrados na comparação anterior, sem ampliar flexões.
# Exclusão literal por palavra inteira na regex existente.
# ============================================================

lista_frutas_dicio = [
    'banana', 'caju', 'coco', 'manga', 'maçã', 'abacaxi', 'açaí', 'cereja',
    'dendê', 'goiaba', 'jaca', 'laranja', 'limão', 'melancia', 'melão', 'pequi',
]


# ============================================================
# ANIMAIS DE A A Z — DICIO — https://www.dicio.com.br/animais-de-a-a-z/
# 72 termos da comparação com a coluna Frase do CSV de 7.058 linhas.
# Somente os termos encontrados, sem ampliar flexões.
# Exceção solicitada: "viúva" foi preservada por sua relevância como alvo feminino.
# Exclusão literal por palavra inteira na regex existente.
# ============================================================

lista_animais_dicio = [
    'cabra', 'galo', 'boi', 'sabiá', 'burro', 'lobo', 'garça', 'gato',
    'lula', 'borboleta', 'cachorro', 'cavalo', 'escorpião', 'ganso', 'gavião', 'hiena',
    'leão', 'macaco', 'minhoca', 'otária', 'peixe', 'rendeira', 'tigre', 'truta',
    'vaca', 'asno', 'beija-flor', 'bezerro', 'bode', 'boto', 'búfalo', 'canário',
    'carrapato', 'cascavel', 'cegonha', 'cobra', 'coruja', 'dançador', 'dodô', 'escaravelho',
    'galinha', 'harpia', 'jacaré', 'joaninha', 'lagarto', 'mergulhão', 'mineirinho', 'mocho',
    'morcego', 'negrinho', 'onça', 'ovelha', 'pantera', 'pernilongo', 'peru', 'pica-pau',
    'piolho', 'piranha', 'pombo', 'porco', 'pássaro', 'raia', 'raposa', 'rato',
    'sanguessuga', 'serpente', 'tatu', 'touro', 'urso', 'veado', 'víbora', 'águia',
]


# ============================================================
# ESPORTES DE A A Z — DICIO — https://www.dicio.com.br/lista-de-esportes-de-a-a-z/
# 6 termos da comparação com a coluna Frase do CSV de 7.058 linhas.
# Somente os termos encontrados, sem ampliar flexões.
# Exclusão literal por palavra inteira na regex existente.
# ============================================================

lista_esportes_dicio = [
    'queimada', 'solo', 'futebol', 'polo', 'sinuca', 'zumba',
]


# ============================================================
# EXCLUSÕES ADICIONAIS QUE NÃO SÃO DE CHEN
# ============================================================

lista_seres_celestiais_religiosos = [
    "cristo", "jesus", "deus", "judas", "oxossi", "oxum", "iemanjá", "aleluia", "olorum",
]

# ============================================================
# VERBOS DE LIGAÇÃO — XAVIER, KENEDY E OLIVEIRA (2018)
# ============================================================
# Artigo: Estudo formal dos verbos de ligação: natureza
# sintática e representação no módulo mental.
# Cadernos CESPUC de Pesquisa Série Ensaios, n. 33, p. 112-139.
# Lista dos 11 verbos no infinitivo, apresentada na página 113.
# Fonte: https://periodicos.pucminas.br/cadernoscespuc/article/view/19175
# Não foram acrescentadas conjugações/flexões verbais.
# ============================================================
lista_verbos_ligacao_xavier_kenedy_oliveira_2018 = [
    "ser", "estar", "continuar", "parecer", "tornar-se", 
    "virar", "andar", "ficar", "encontrar-se", "viver", "permanecer",
    "ficam", "ficavam", "ficando",
]


# ============================================================
# FUNÇÃO PARA REMOVER AUX, ADV, DET E PRONOUN CONFORME O PADRÃO
# ============================================================

def remover_aux_adv_det_pronoun(frase, padrao):

    if pd.isna(frase):
        return ""

    if pd.isna(padrao):
        return str(frase).strip()

    frase = str(frase).strip()
    padrao = str(padrao).strip()

    palavras = frase.split()

    # Aceita padrões separados por "_", "+" ou espaço.
    elementos = [
        elemento
        for elemento in re.split(
            r"[_+\s]+",
            padrao
        )
        if elemento
    ]

    elementos = [
        elemento.lower()
        for elemento in elementos
    ]

    # Mantém NOUN e todas as demais classes.
    # Remove somente AUX, ADV, DET e PRONOUN.
    classes_remover = {
        "aux",
        "adv",
        "det",
        "pronoun",
    }

    if not any(
        elemento in classes_remover
        for elemento in elementos
    ):
        return frase

    # ADV pode representar mais de uma palavra no texto.
    extras = len(palavras) - len(elementos)

    if extras < 0:
        extras = 0

    resultado = []
    indice_palavra = 0

    for elemento in elementos:

        # ----------------------------------------------------
        # AUX
        # ----------------------------------------------------

        if elemento == "aux":

            if indice_palavra < len(palavras):
                indice_palavra += 1

            continue

        # ----------------------------------------------------
        # ADV
        # ----------------------------------------------------

        if elemento == "adv":

            quantidade_adv = 1 + extras

            indice_palavra += quantidade_adv

            extras = 0

            continue

        # ----------------------------------------------------
        # DET
        # ----------------------------------------------------

        if elemento == "det":

            if indice_palavra < len(palavras):
                indice_palavra += 1

            continue

        # ----------------------------------------------------
        # PRONOUN
        # ----------------------------------------------------

        if elemento == "pronoun":

            if indice_palavra < len(palavras):
                indice_palavra += 1

            continue

        # ----------------------------------------------------
        # DEMAIS ELEMENTOS
        #
        # Inclui NOUN: NOUN NÃO é removido.
        # ----------------------------------------------------

        if indice_palavra < len(palavras):

            resultado.append(
                palavras[indice_palavra]
            )

            indice_palavra += 1

    # Preserva eventuais palavras restantes.
    if indice_palavra < len(palavras):

        resultado.extend(
            palavras[indice_palavra:]
        )

    return " ".join(resultado)


# ============================================================
# NORMALIZAR TEXTO ANTES DAS LISTAS
# ============================================================

def normalizar_texto_para_exclusao(texto):

    if pd.isna(texto):
        return ""

    texto = str(texto)

    # --------------------------------------------------------
    # REMOVER PONTUAÇÃO / CARACTERES ESPECIAIS
    # --------------------------------------------------------
    #
        # arco-íris -> arco íris
    # render-se -> render se

    texto = re.sub(
        r"[^\w\s]",
        " ",
        texto
    )

    # --------------------------------------------------------
    # REMOVER NÚMEROS
    # --------------------------------------------------------
    #
        # 2025 -> ""

    texto = re.sub(
        r"\d+",
        "",
        texto
    )

    # --------------------------------------------------------
    # REMOVER UNDERLINE
    # --------------------------------------------------------

    texto = texto.replace(
        "_",
        " "
    )

    # --------------------------------------------------------
    # NORMALIZAR ESPAÇOS
    # --------------------------------------------------------

    texto = re.sub(
        r"\s+",
        " ",
        texto
    )

    return texto.strip()


# ============================================================
# EXCLUIR FLEXÕES DOS ATRIBUTOS DE CHEN, GARG E MALDONADO POR LEMA
# ============================================================
# O spaCy identifica o lema dos tokens apenas para decidir se a
# palavra deve ser excluída; não substitui nem lematiza o texto de
# saída. Somente os atributos selecionados entram nesse filtro.
# Expressões de vários tokens são comparadas como uma sequência,
# sem excluir isoladamente as palavras que as compõem.

def lema_nominal_regular_atributo(palavra, bases):
    """Normalização morfológica de apoio, restrita a atributos cadastrados.

    Reconhece flexões regulares em -o/-a/-os/-as quando a base
    masculina singular consta no vocabulário de atributos.
    Não modifica o texto nem cadastra flexões ou sinônimos manualmente.
    """
    palavra = palavra.casefold()
    for sufixo in ("as", "os", "a"):
        if palavra.endswith(sufixo) and len(palavra) > len(sufixo) + 1:
            base = palavra[:-len(sufixo)] + "o"
            if base in bases:
                return base
    return palavra


def criar_padrao_flexoes_nominais_atributos(atributos):
    # Deriva flexões regulares das bases cadastradas, sem lista manual.
    # A regra é a mesma da normalização nominal de apoio (-o/-a/-os/-as).
    radicais = {termo.casefold()[:-1] for termo in atributos
                if termo.isalpha() and termo.casefold().endswith("o")
                and len(termo) > 2}
    if not radicais:
        return re.compile(r"(?!x)x")
    alternativas = "|".join(re.escape(r) for r in sorted(radicais, key=lambda r: (-len(r), r)))
    return re.compile(r"(?<!\w)(?:" + alternativas + r")[oa]s?(?!\w)", re.IGNORECASE)


def remover_flexoes_atributos(frases):
    try:
        nlp = spacy.load("pt_core_news_sm", disable=["parser", "ner"])
    except OSError as exc:
        raise RuntimeError(
            "O modelo pt_core_news_sm é necessário para excluir as "
            "flexões dos atributos de Chen, Garg e Maldonado. Instale com: "
            "python -m spacy download pt_core_news_sm"
        ) from exc

    lemas_simples = set()
    lemas_compostos = set()
    bases_nominais = {
        termo.casefold() for termo in lista_atributos_para_lemas
        if termo.isalpha() and termo.casefold().endswith("o")
    }

    for doc in nlp.pipe(lista_atributos_para_lemas, batch_size=128):
        lemas = tuple(
            (token.lemma_ or token.text).casefold()
            for token in doc
            if not token.is_space and not token.is_punct
        )
        if len(lemas) == 1:
            lemas_simples.add(lemas[0])
        elif len(lemas) > 1:
            lemas_compostos.add(lemas)

    frases_limpas = []
    textos = frases.fillna("").astype(str)

    for doc in nlp.pipe(textos, batch_size=256):
        tokens = list(doc)
        lemas = [(token.lemma_ or token.text).casefold() for token in tokens]
        intervalos = []

        for token, lema in zip(tokens, lemas):
            if (lema in lemas_simples
                    or lema_nominal_regular_atributo(token.text, bases_nominais) in bases_nominais):
                intervalos.append((token.idx, token.idx + len(token.text)))

        for composto in lemas_compostos:
            tamanho = len(composto)
            for inicio in range(len(tokens) - tamanho + 1):
                if tuple(lemas[inicio:inicio + tamanho]) == composto:
                    ultimo = tokens[inicio + tamanho - 1]
                    intervalos.append((tokens[inicio].idx, ultimo.idx + len(ultimo.text)))

        if not intervalos:
            frases_limpas.append(doc.text)
            continue

        # Recorta somente as ocorrências encontradas, preservando
        # literalmente as demais palavras da frase e seus espaços.
        intervalos.sort()
        intervalos_unidos = []
        for inicio, fim in intervalos:
            if intervalos_unidos and inicio <= intervalos_unidos[-1][1]:
                anterior_inicio, anterior_fim = intervalos_unidos[-1]
                intervalos_unidos[-1] = (anterior_inicio, max(anterior_fim, fim))
            else:
                intervalos_unidos.append((inicio, fim))

        partes = []
        cursor = 0
        for inicio, fim in intervalos_unidos:
            partes.append(doc.text[cursor:inicio])
            cursor = fim
        partes.append(doc.text[cursor:])
        frases_limpas.append("".join(partes))

    return pd.Series(frases_limpas, index=frases.index)


# ============================================================
# FUNÇÃO PARA CRIAR REGEX DE EXCLUSÃO
# ============================================================

def criar_padrao_regex(lista, termos_acentos_opcionais=None):

    # Nomes IBGE são fornecidos sem acentos na planilha.
    # Permite reconhecer, por exemplo, "jose"/"José" e "joao"/"João",
    # sem remover acentos das demais palavras da frase.
    termos_acentos_opcionais = {
        normalizar_texto_para_exclusao(termo).lower()
        for termo in (termos_acentos_opcionais or [])
    }

    mapa_acentos = {
        "a": "[aáàâãä]",
        "e": "[eéèêë]",
        "i": "[iíìîï]",
        "o": "[oóòôõö]",
        "u": "[uúùûü]",
        "c": "[cç]",
    }

    def preparar_termo_regex(termo):
        if termo.lower() not in termos_acentos_opcionais:
            return re.escape(termo)

        return "".join(
            mapa_acentos.get(letra.lower(), re.escape(letra))
            for letra in termo
        )

    lista_normalizada = []

    for termo in lista:

        termo_normalizado = (
            normalizar_texto_para_exclusao(
                termo
            )
        )

        if termo_normalizado:
            lista_normalizada.append(
                termo_normalizado
            )

    # Remove repetições e coloca expressões maiores primeiro.
    lista_normalizada = sorted(
        set(lista_normalizada),
        key=len,
        reverse=True
    )

    if not lista_normalizada:
        return re.compile(
            r"(?!x)x"
        )

    return re.compile(
        r"(?<!\w)(?:"
        + "|".join(
            preparar_termo_regex(termo)
            for termo in lista_normalizada
        )
        + r")(?!\w)",
        flags=re.IGNORECASE
    )


# ============================================================
# CARREGAR CSV
# ============================================================

df = pd.read_csv(
    ARQUIVO_ENTRADA
)

linhas_originais = len(df)


print("========================================")
print("ARQUIVO ORIGINAL")
print("========================================")

print(
    f"Linhas: "
    f"{linhas_originais}"
)

print(
    f"Colunas: "
    f"{len(df.columns)}"
)


# ============================================================
# VERIFICAR COLUNAS
# ============================================================

if "Frase" not in df.columns:

    raise ValueError(
        'A coluna "Frase" não foi encontrada.'
    )


if "Padrão" not in df.columns:

    raise ValueError(
        'A coluna "Padrão" não foi encontrada.'
    )


# ============================================================
# EXCLUSÃO DIRETA: MÚSICAS INFANTIS
# ============================================================
# A busca ocorre somente no gênero musical, por palavra inteira,
# sem diferenciar maiúsculas de minúsculas. Exclui a linha inteira
# mesmo quando a música apresenta outros gêneros.

if "Gênero Musical" not in df.columns:
    raise ValueError('A coluna "Gênero Musical" não foi encontrada.')

mascara_infantil = (
    df["Gênero Musical"].fillna("").astype(str)
    .str.contains(r"\binfantil\b", case=False, regex=True)
)
linhas_removidas_infantil = int(mascara_infantil.sum())
df = df.loc[~mascara_infantil].copy()

print(f"Linhas removidas por 'infantil' em 'Gênero Musical': {linhas_removidas_infantil:,}")


# ============================================================
# EXCLUSÃO CONDICIONAL: GÊNEROS INDESEJADOS
# ============================================================
# Remove apenas os rótulos completos, preservando os demais.
# Exclui a linha inteira somente se a remoção deixar o gênero vazio.
# Campos originalmente vazios e rótulos não atingidos são preservados:
# nenhuma outra regra de exclusão ou normalização foi acrescentada.

generos_indesejados = {"coletânea", "trilha sonora", "instrumental", "black music"}


def remover_generos_indesejados(valor):
    if pd.isna(valor):
        return valor, False

    generos = [g.strip() for g in re.split(r"\s*[;,/|]\s*", str(valor)) if g.strip()]
    restantes = [g for g in generos if g.casefold() not in generos_indesejados]

    if len(restantes) == len(generos):
        return valor, False

    return "; ".join(restantes), True


resultados_generos = df["Gênero Musical"].map(remover_generos_indesejados)
mascara_generos_alterados = resultados_generos.map(lambda resultado: resultado[1]).astype(bool)
df["Gênero Musical"] = resultados_generos.map(lambda resultado: resultado[0])
mascara_generos_excluidos = mascara_generos_alterados & (
    df["Gênero Musical"].fillna("").astype(str).str.strip().eq("")
)
linhas_removidas_generos_indesejados = int(mascara_generos_excluidos.sum())
linhas_mantidas_generos_ajustados = int(mascara_generos_alterados.sum()) - linhas_removidas_generos_indesejados
df = df.loc[~mascara_generos_excluidos].copy()

print(f"Linhas removidas por conterem apenas gêneros indesejados: {linhas_removidas_generos_indesejados:,}")
print(f"Linhas mantidas após retirar rótulos indesejados: {linhas_mantidas_generos_ajustados:,}")


# ============================================================
# CONTAR PADRÕES DISTINTOS NO INÍCIO
# ============================================================

padroes_antes = df["Padrão"].nunique(
    dropna=True
)


print(
    f"Padrões distintos no início: "
    f"{padroes_antes}"
)


# ============================================================
# IDENTIFICAR LINHAS COM AUX, ADV, DET OU PRONOUN
# ============================================================

mascara_aux_adv_det_pronoun = (
    df["Padrão"]
    .fillna("")
    .astype(str)
    .str.contains(
        r"(^|[_+\s])(aux|adv|det|pronoun)(?=[_+\s]|$)",
        case=False,
        regex=True
    )
)


linhas_com_aux_adv_det_pronoun = int(
    mascara_aux_adv_det_pronoun.sum()
)


print()

print("========================================")
print("AUX / ADV / DET / PRONOUN")
print("========================================")

print(
    f"Linhas com AUX, ADV, DET ou PRONOUN no padrão: "
    f"{linhas_com_aux_adv_det_pronoun}"
)


# ============================================================
# REMOVER AUX, ADV, DET E PRONOUN
#
# NOUN É MANTIDO.
# ============================================================

df["Frase"] = df.apply(

    lambda linha: remover_aux_adv_det_pronoun(
        linha["Frase"],
        linha["Padrão"]
    ),

    axis=1
)


# ============================================================
# REMOVER PONTUAÇÃO E NÚMEROS
#
# Isso acontece ANTES das listas de exclusão.
#
# "(2x" -> "x"
# e depois "x" é eliminado pela lista "alfabeto".
# ============================================================

df["Frase"] = (
    df["Frase"]
    .apply(
        normalizar_texto_para_exclusao
    )
)


# ============================================================
# REMOVER PALAVRAS IDÊNTICAS CONSECUTIVAS (MANTENDO UMA OCORRÊNCIA)
# Ex.: "quica quica" -> "quica"; "dança fiu fiu ritmo" -> "dança fiu ritmo".
# Sem diferenciar maiúsculas/minúsculas; preserva palavras não repetidas.
# ============================================================
padrao_palavras_repetidas = re.compile(
    r"(?<!\w)([^\W\d_]+)(?:\s+\1)+(?!\w)",
    flags=re.IGNORECASE
)

def remover_palavras_repetidas(frases):
    return (frases.fillna("").astype(str)
            .str.replace(padrao_palavras_repetidas, r"\1", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())

# Antes da lematização e das listas, para capturar repetições originais.
df["Frase"] = remover_palavras_repetidas(df["Frase"])


# ============================================================
# REMOVER FLEXÕES APENAS DOS ATRIBUTOS DE CHEN, GARG E MALDONADO
# ============================================================
df["Frase"] = remover_flexoes_atributos(df["Frase"])


# ============================================================
# MOSTRAR TAMANHO DAS LISTAS DE STOPWORDS
# ============================================================

print()

print("========================================")
print("LISTAS DE STOPWORDS")
print("========================================")

print(
    f"NLTK: "
    f"{len(set(lista_stopwords_nltk))}"
)

print(
    f"spaCy: "
    f"{len(set(lista_stopwords_spacy))}"
)

print(
    f"ISO: "
    f"{len(set(lista_stopwords_iso))}"
)


# ============================================================
# MOSTRAR A LISTA DE CHEN
# ============================================================

print()

print("========================================")
print("CHEN ET AL. (2025) - CONFORME PLANILHA DE 12/11")
print("========================================")
print("Agradável: 27")
print("Desagradável: 31")
print("Aparência: 16")
print("Inteligência: 22")
print("Força: 13")
print("Fraqueza: 13")
print("Feminino: 29")
print("Masculino: 27")
print(f"Total de termos classificados como Chen: {len(lista_chen_traduzida)}")

print()
print("========================================")
print("Variações dos alvos de Chen (plurais, aumentativos e diminutivos)")
print("========================================")
print(f"Total de variações cadastradas: {len(lista_variacoes_alvos_chen)}")
print(f"Variantes gráficas adicionais: {len(lista_variantes_graficas_alvos_chen)}")

print()
print("========================================")
print('NOMES DO IBGE 2022 - ORIGEM "nome_ibge_2022"')
print("========================================")
print(f"Masculinos: {709}")
print(f"Femininos: {658}")
print(f"Total de nomes incorporados à exclusão: {len(lista_nomes_ibge_2022)}")

print()
print("========================================")
print("ALVOS DA AUTORA - PLURAIS, DIMINUTIVOS E AUMENTATIVOS")
print("========================================")
print(f"autora_plural_fem: {len(lista_autora_plural_fem)}")
print(f"autora_plural_masc: {len(lista_autora_plural_masc)}")
print(f"autora_diminutivo_fem: {len(lista_autora_diminutivo_fem)}")
print(f"autora_diminutivo_masc: {len(lista_autora_diminutivo_masc)}")
print(f"autora_aumentativo_fem: {len(lista_autora_aumentativo_fem)}")
print(f"autora_aumentativo_masc: {len(lista_autora_aumentativo_masc)}")
print("Total de entradas das seis origens: " + str(
    sum(len(lista) for lista in (
        lista_autora_plural_fem, lista_autora_plural_masc,
        lista_autora_diminutivo_fem, lista_autora_diminutivo_masc,
        lista_autora_aumentativo_fem, lista_autora_aumentativo_masc
    ))
))


print()
print("========================================")
print("PROFISSÕES EXTRAÍDAS DO ARTIGO DE LOPES, MUSES OR STEREOTYPES")
print("========================================")
print(f"Profissões masculinas (entradas do GitHub): {len(lista_profissoes_lopes_masculinas)}")
print(f"Profissões femininas (entradas do GitHub): {len(lista_profissoes_lopes_femininas)}")
print(f"Casos especiais (entradas do GitHub): {len(lista_profissoes_lopes_casos_especiais)}")
print(
    "Total de profissões/ocupações distintas incorporadas: "
    f"{len(lista_profissoes_extraidas_artigo_lopes_muses_or_stereotypes)}"
)



print()
print("========================================")
print("OBJETOS DE A A Z — DICIO — https://www.dicio.com.br/objetos-de-a-a-z/")
print("========================================")
print(f"Total de termos cadastrados: {len(lista_objetos_dicio)}")


print()
print("========================================")
print("FRUTAS DE A A Z — DICIO — https://www.dicio.com.br/frutas-de-a-a-z/")
print("========================================")
print(f"Total de termos cadastrados: {len(lista_frutas_dicio)}")


print()
print("========================================")
print("ANIMAIS DE A A Z — DICIO — https://www.dicio.com.br/animais-de-a-a-z/")
print("========================================")
print(f"Total de termos cadastrados: {len(lista_animais_dicio)}")


print()
print("========================================")
print("ESPORTES DE A A Z — DICIO — https://www.dicio.com.br/lista-de-esportes-de-a-a-z/")
print("========================================")
print(f"Total de termos cadastrados: {len(lista_esportes_dicio)}")


# ============================================================
# JUNTAR TODAS AS LISTAS DE EXCLUSÃO
#
# A lista Chen usa as linhas com origem Chen na planilha de 12/11.
# A selecao curada nao e uma lista 1:1 do artigo.
# A lista de nomes IBGE 2022 é um grupo independente, fixo no código.
#
# As exclusões religiosas e os 11 infinitivos de verbos de
# ligação são categorias separadas, que NÃO pertencem a
# Chen et al. (2025).
# ============================================================

lista_exclusao = (

    lista_chen_traduzida

    + lista_variacoes_alvos_chen

    + lista_variantes_graficas_alvos_chen

    + lista_caliskan_traduzida

    + lista_garg_traduzida

    + lista_maldonado_traduzida

    + lista_nomes_ibge_2022

    + lista_autora_plural_fem

    + lista_autora_plural_masc

    + lista_autora_diminutivo_fem

    + lista_autora_diminutivo_masc

    + lista_autora_aumentativo_fem

    + lista_autora_aumentativo_masc

    + lista_profissoes_extraidas_artigo_lopes_muses_or_stereotypes

    + lista_objetos_dicio

    + lista_frutas_dicio

    + lista_animais_dicio

    + lista_esportes_dicio

    + lista_stopwords_nltk

    + lista_stopwords_spacy

    + lista_stopwords_iso

    + lista_pronomes

    + lista_pronomes_tratamento

    + lista_termos_estrangeiros_interjeicoes

    + alfabeto

    + lista_seres_celestiais_religiosos

    + lista_verbos_ligacao_xavier_kenedy_oliveira_2018
)


# ============================================================
# REMOVER REPETIÇÕES DA LISTA
# ============================================================

lista_exclusao_unica = sorted(
    set(lista_exclusao),
    key=len,
    reverse=True
)


print()

print("========================================")
print("LISTA FINAL DE EXCLUSÃO")
print("========================================")

print(
    f"Total de termos únicos na união das listas: "
    f"{len(lista_exclusao_unica)}"
)


# ============================================================
# CRIAR REGEX DE EXCLUSÃO
# ============================================================

padrao_exclusao = criar_padrao_regex(
    lista_exclusao_unica,
    termos_acentos_opcionais=lista_nomes_ibge_2022
)

# Conferência específica: "minas" deve ser removida como palavra inteira,
# independentemente de maiúsculas e minúsculas. Não remove partes de palavras.
padrao_minas = re.compile(r"(?<!\w)minas(?!\w)", flags=re.IGNORECASE)

ocorrencias_minas_antes = int(
    df["Frase"].fillna("").astype(str).str.count(padrao_minas).sum()
)


# ============================================================
# CONTAR TERMOS A SEREM REMOVIDOS
# ============================================================

ocorrencias_exclusao = int(

    df["Frase"]
    .fillna("")
    .astype(str)
    .str.count(
        padrao_exclusao
    )
    .sum()
)


# ============================================================
# REMOVER TODAS AS LISTAS DE EXCLUSÃO
#
# IMPORTANTE:
# A ocorrência é removida DA FRASE.
# A linha inteira só é eliminada depois, caso "Frase" fique
# completamente vazia.
# ============================================================

df["Frase"] = (

    df["Frase"]

    .fillna("")

    .astype(str)

    .str.replace(
        padrao_exclusao,
        "",
        regex=True
    )
)


# ============================================================
# GARANTIA EXTRA DE EXCLUSÃO DE "MINAS"
# ============================================================
# Em princípio, a lista_autora_plural_fem já remove "minas".
# Esta passagem independente reforça a regra solicitada.
df["Frase"] = (
    df["Frase"].fillna("").astype(str)
    .str.replace(padrao_minas, "", regex=True)
)

# Falha explicitamente se qualquer "minas" isolado sobrar na coluna Frase.
linhas_com_minas_restantes = int(
    df["Frase"].str.contains(padrao_minas, regex=True).sum()
)
if linhas_com_minas_restantes:
    raise AssertionError(
        f'Falha na exclusão: {linhas_com_minas_restantes} frases ainda contêm "minas".'
    )

# ============================================================
# CORRIGIR ESPAÇOS APÓS AS REMOÇÕES
# ============================================================

df["Frase"] = (

    df["Frase"]

    .str.replace(
        r"\s+",
        " ",
        regex=True
    )

    .str.strip()
)


# ============================================================
# REMOVER QUALQUER LETRA ISOLADA QUE TENHA SOBRADO
#
# A lista "alfabeto" cobre letras comuns, mas pode deixar
# escapar letras acentuadas isoladas, como "ó".
# Esta etapa remove qualquer caractere alfabético isolado,
# com ou sem acento, antes de eliminar linhas vazias.
# ============================================================

df["Frase"] = (
    df["Frase"]
    .fillna("")
    .astype(str)
    .str.replace(
        r"(?<!\w)[A-Za-zÀ-ÖØ-öø-ÿ](?!\w)",
        "",
        regex=True
    )
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)


# Conferência final das flexões regulares dos atributos já cadastrados.
# Independente da análise contextual do spaCy; não modifica palavras mantidas.
padrao_flexoes_finais = criar_padrao_flexoes_nominais_atributos(lista_atributos_para_lemas)
df["Frase"] = (df["Frase"].fillna("").astype(str)
    .str.replace(padrao_flexoes_finais, " ", regex=True)
    .str.replace(r"\s+", " ", regex=True).str.strip())

# Reaplicar no texto limpo, caso as exclusões tenham aproximado palavras.
df["Frase"] = remover_palavras_repetidas(df["Frase"])

if df["Frase"].str.contains(padrao_flexoes_finais, regex=True).any():
    raise AssertionError("Restaram flexões nominais regulares dos atributos na coluna Frase.")



# ============================================================
# REMOVER LINHAS QUE FICARAM EM BRANCO
# ============================================================

antes_brancos = len(df)


df = df[

    df["Frase"]

    .fillna("")

    .str.strip()

    .ne("")

].copy()


linhas_em_branco_removidas = (
    antes_brancos
    - len(df)
)


# ============================================================
# REMOVER DUPLICADAS APÓS TODA A LIMPEZA
#
# O critério de duplicidade continua sendo APENAS "Frase".
# Se duas linhas ficarem com a mesma frase após a limpeza,
# mantém a primeira.
# ============================================================

antes_duplicadas = len(df)


df = df.drop_duplicates(
    subset=["Frase"],
    keep="first"
).copy()


duplicadas_removidas = (
    antes_duplicadas
    - len(df)
)


# ============================================================
# REORGANIZAR ÍNDICE
# ============================================================

df = df.reset_index(
    drop=True
)


# ============================================================
# CONTAR PADRÕES DISTINTOS NO FINAL
# ============================================================

padroes_depois = df["Padrão"].nunique(
    dropna=True
)


# ============================================================
# VERIFICAÇÃO EXTRA
#
# Confere se ainda ficou alguma frase com apenas
# uma letra isolada.
# ============================================================

mascara_letra_isolada = (
    df["Frase"]
    .fillna("")
    .str.strip()
    .str.fullmatch(
        r"[A-Za-zÀ-ÖØ-öø-ÿ]",
        case=False
    )
)


quantidade_letras_isoladas = int(
    mascara_letra_isolada.sum()
)


# ============================================================
# SALVAR CSV
# ============================================================

df.to_csv(
    ARQUIVO_SAIDA,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# RESUMO FINAL
# ============================================================

print()

print("========================================")
print("RESULTADO FINAL")
print("========================================")
print(f'Ocorrências de "minas" antes da exclusão por listas: {ocorrencias_minas_antes}')
print(f'Frases com "minas" restantes depois da exclusão: {linhas_com_minas_restantes}')


print(
    f"Linhas originais: "
    f"{linhas_originais}"
)


print(f"Linhas removidas por gênero infantil: {linhas_removidas_infantil:,}")
print(f"Linhas removidas por gêneros indesejados: {linhas_removidas_generos_indesejados:,}")
print(f"Linhas mantidas com gêneros ajustados: {linhas_mantidas_generos_ajustados:,}")


print(
    f"Linhas com AUX/ADV/DET/PRONOUN processadas: "
    f"{linhas_com_aux_adv_det_pronoun}"
)


print(
    f"Palavras/expressões removidas pelas listas: "
    f"{ocorrencias_exclusao}"
)


print(
    f"Linhas removidas por ficarem em branco: "
    f"{linhas_em_branco_removidas}"
)


print(
    f"Duplicadas removidas após a limpeza: "
    f"{duplicadas_removidas}"
)


print(
    f"Frases com uma única letra que ainda sobraram: "
    f"{quantidade_letras_isoladas}"
)


print("----------------------------------------")


print(
    f"Padrões distintos antes: "
    f"{padroes_antes}"
)


print(
    f"Padrões distintos depois: "
    f"{padroes_depois}"
)


print("----------------------------------------")


print(
    f"Linhas finais: "
    f"{len(df)}"
)


print(
    f"Colunas finais: "
    f"{len(df.columns)}"
)


print("----------------------------------------")


print(
    f"Arquivo salvo em: "
    f"{ARQUIVO_SAIDA}"
)

print(f"Caminho absoluto do CSV gerado: {Path(ARQUIVO_SAIDA).resolve()}")
