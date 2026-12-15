"""Explorador de resultados E1–E4 (inventário refinado: 1.560 alvos, 233 atributos). Não recalcula as métricas nem treina modelos.
Publicação: Streamlit Community Cloud, app.py na raiz do repositório.
Local: python -m streamlit run app.py
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.request import urlopen, Request
from zipfile import ZipFile
import pandas as pd
import streamlit as st

REPO = 'amandaschmieleski/Seminario-de-andamento-outouts-pmi-e-sc-weat'
BRANCH = 'main'
ROOT = Path(__file__).resolve().parent
GITHUB = f'https://github.com/{REPO}'
EST = {1: 'E1. Todas as formas', 2: 'E2. Lematizar tudo', 3: 'E3. Lematização seletiva', 4: 'E4. Famílias na métrica'}
PASTAS = {1: 'estrategia_1_todas_formas', 2: 'estrategia_2_lematizar_tudo', 3: 'estrategia_3_lematizacao_seletiva', 4: 'estrategia_4_familias_na_metrica'}
MODOS = {'com_substituicao': 'Com substituição', 'sem_substituicao': 'Sem substituição'}
CORPORA = {'merged_df': 'Geral (merged_df)', 'forro': 'Forró', 'funk': 'Funk', 'mpb': 'MPB', 'pagode': 'Pagode', 'sertanejo': 'Sertanejo'}
MODELOS = {'word2vec': 'Word2Vec', 'fasttext': 'FastText', 'glove': 'GloVe'}
CATEGORIAS = ['Agradável', 'Desagradável', 'Aparência', 'Inteligência', 'Força', 'Fraqueza']
LIMITES = [1, 5, 10, 15, 20, 25]
PMI = 'resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv'
DET = 'TODOS_CSvs_atributos_detalhe.csv'
SC = {'Categorias': 'scweat_categorias.csv', 'Pares de atributos': 'scweat_pares.csv', 'Sete contrastes': 'scweat_comparativo.csv'}
CORES = {'Com substituição': '#147d92', 'Sem substituição': '#d47b35', 'Feminino': '#a34e89', 'Masculino': '#3268a8'}

@st.cache_data(ttl=300, show_spinner=False)
def baixar_github() -> dict[str, bytes]:
    """Fallback para execução local fora do clone. Não extrai nada no disco."""
    url = f'https://codeload.github.com/{REPO}/zip/refs/heads/{BRANCH}'
    with urlopen(Request(url, headers={'User-Agent': 'Seminario-PMI-SCWEAT'}), timeout=60) as r:
        dados = r.read(80 * 1024 * 1024 + 1)
    if len(dados) > 80 * 1024 * 1024:
        raise ValueError('Repositório muito grande para leitura remota. Use a cópia local do GitHub.')
    with ZipFile(BytesIO(dados)) as z:
        arquivos = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.csv')]
        if sum(i.file_size for i in arquivos) > 100 * 1024 * 1024:
            raise ValueError('CSV(s) excedem o limite de memória do carregamento remoto.')
        return {'/'.join(PurePosixPath(i.filename).parts[1:]): z.read(i) for i in arquivos}

def elegivel_caminho(p):
    return not any(x.startswith('.') or x.startswith('_') or x in ('embeddings', 'resultados') for x in PurePosixPath(p).parts)

def fontes():
    # Community Cloud faz checkout do repositório. Não depende de API ou token.
    locais = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob('*.csv') if elegivel_caminho(p.relative_to(ROOT).as_posix())}
    if any(PurePosixPath(p).name in (PMI, SC['Categorias']) for p in locais):
        return locais, 'Arquivos do repositório (cópia local / Community Cloud)'
    return {p: b for p, b in baixar_github().items() if elegivel_caminho(p)}, 'GitHub público (download da branch main)'

@st.cache_data(show_spinner=False, max_entries=80)
def ler_local(path, mtime):
    return pd.read_csv(path, encoding='utf-8-sig', low_memory=False)

@st.cache_data(show_spinner=False, max_entries=80)
def ler_remoto(data):
    return pd.read_csv(BytesIO(data), encoding='utf-8-sig', low_memory=False)

def localizar(arquivos, sufixo):
    partes = PurePosixPath(sufixo).parts
    matches = [p for p in arquivos if PurePosixPath(p).parts[-len(partes):] == partes]
    if len(matches) > 1:
        raise ValueError(f'Mais de um arquivo corresponde a {sufixo}. Remova cópias duplicadas: {matches}')
    return matches[0] if matches else None

def ler(arquivos, sufixo):
    p = localizar(arquivos, sufixo)
    if p is None:
        return None
    obj = arquivos[p]
    return ler_local(str(obj), obj.stat().st_mtime_ns) if isinstance(obj, Path) else ler_remoto(obj)

def normalizar(df, estrategia=None):
    """Aceita identificadores explícitos ou o sufixo de csv_origem; nunca adivinha o modo."""
    df = df.copy()
    if 'csv_origem' in df:
        ids = df['csv_origem'].astype(str).str.rsplit('__', n=1, expand=True)
        if ids.shape[1] == 2:
            if 'corpus_base' not in df: df['corpus_base'] = ids[0]
            if 'substituicao_alvos' not in df: df['substituicao_alvos'] = ids[1]
    if estrategia is not None:
        if 'estrategia' in df and not pd.to_numeric(df['estrategia'], errors='coerce').eq(estrategia).all():
            raise ValueError('Estratégia da tabela diverge da pasta.')
        df['estrategia'] = estrategia
    if 'conjunto_atributos' in df and not df['conjunto_atributos'].eq('todos').all():
        raise ValueError('Tabela não pertence exclusivamente ao conjunto Chen + Lopes.')
    for c in ('corpus_base', 'substituicao_alvos'):
        if c not in df: raise ValueError(f'Coluna {c} ausente: resultado sem identificação de corpus e condição.')
    if not df['substituicao_alvos'].isin(MODOS).all(): raise ValueError('Condição de substituição desconhecida.')
    return df

def carregar(arquivos, metodo, nome, estrategias=(1,2,3,4)):
    partes, avisos = [], []
    for e in estrategias:
        path = f'{metodo}/{PASTAS[e]}/todos/{nome}'
        try:
            df = ler(arquivos, path)
            if df is None: avisos.append(f'Arquivo ausente: {path}'); continue
            partes.append(normalizar(df, e))
        except Exception as exc: avisos.append(f'{path}: {exc}')
    return (pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()), avisos

def filtrar(df, f, tipo=None):
    df = df.copy()
    for c, k in [('estrategia','estrategias'),('corpus_base','corpora'),('substituicao_alvos','modos'),('modelo','modelos'),('min_contextos_atributo','minimos'),('min_frequencia_atributo','minimos')]:
        if c in df and k in f: df = df.loc[df[c].isin(f[k])]
    if 'categoria' in df and 'categorias' in f: df = df.loc[df['categoria'].isin(f['categorias'])]
    if tipo == 'Pares de atributos' and not df.empty:
        df = df.loc[df['atributo_A'].isin(f['categorias']) | df['atributo_B'].isin(f['categorias'])]
        if f['genero'] != 'Ambos': df = df.loc[df['alvo'].eq(f['genero'])]
    if tipo == 'Sete contrastes' and not df.empty:
        df = df.loc[df['X'].isin(f['categorias']) | df['Y'].isin(f['categorias'])]
    if tipo == 'PMI' and f['genero'] != 'Ambos' and 'genero' in df: df = df.loc[df['genero'].eq(f['genero'])]
    return df

def comparar(df, chaves, medidas):
    """Diferença descritiva com−sem, não um novo teste estatístico."""
    if df.empty: return pd.DataFrame()
    chaves = [c for c in chaves if c in df]
    medidas = [c for c in medidas if c in df]
    if df.duplicated(chaves + ['substituicao_alvos']).any():
        raise ValueError('Existem linhas duplicadas para a mesma combinação. Comparação suspensa.')
    lados = []
    for m in ('sem_substituicao','com_substituicao'):
        d = df.loc[df['substituicao_alvos'].eq(m), chaves+medidas].copy()
        for c in medidas: d[c] = pd.to_numeric(d[c], errors='coerce')
        d[f'resultado_{m}'] = True
        lados.append(d.rename(columns={c:f'{c}_{m}' for c in medidas}))
    comp = lados[0].merge(lados[1], on=chaves, how='outer', validate='one_to_one')
    comp['par_disponivel'] = comp['resultado_sem_substituicao'].eq(True) & comp['resultado_com_substituicao'].eq(True)
    for c in medidas: comp[f'delta_{c}_com_menos_sem'] = comp[f'{c}_com_substituicao'] - comp[f'{c}_sem_substituicao']
    return comp

NOMES = {'estrategia':'Estratégia','corpus_base':'Corpus musical','substituicao_alvos':'Generalização dos alvos','modelo':'Modelo','categoria':'Categoria','genero':'Gênero','min_contextos_atributo':'Mínimo de contextos','min_frequencia_atributo':'Mínimo de frequência','pmi_medio_palavras':'PMI médio','atributos_incluidos_na_media':'Unidades incluídas','atributos_totais_categoria':'Unidades na categoria','janelas_total':'Janelas totais','janelas_genero':'Janelas do gênero','effect_size_d':'Tamanho de efeito (d)','effect_size_d_assinado':'Tamanho de efeito (d)','p_value':'Valor-p','SCWEAT_media':'Associação média (M − F)','n_W':'N de unidades (W)','n_masculino':'Alvos masculinos','n_feminino':'Alvos femininos','direcao':'Direção','alvo':'Alvo','atributo_A':'Categoria A','atributo_B':'Categoria B','unidade_pmi':'Forma / lema','unidade_scweat':'Forma / lema','origem':'Origem','atributos_referencia':'Referências','formas_encontradas':'Formas encontradas','contextos_com_atributo':'Contextos totais','contextos_feminino':'Contextos femininos','contextos_masculino':'Contextos masculinos','frequencia_vocab':'Frequência no vocabulário','associacao_cos_menos_f':'Associação individual (M − F)','ocorrencias_tokens':'Ocorrências','janelas_contexto':'Janelas geradas','elegivel_scweat':'Elegível (mín. 5)','usado_contraste_generos_balanceado':'Usado no contraste balanceado','motivo':'Motivo','incluido':'Incluído no mínimo','minimo_auditoria':'Mínimo de auditoria'}

def visual(df):
    d = df.copy()
    for c, mapa in [('estrategia',EST),('corpus_base',CORPORA),('substituicao_alvos',MODOS),('modelo',MODELOS)]:
        if c in d: d[c] = d[c].map(mapa).fillna(d[c])
    nomes = {c:NOMES.get(c,c) for c in d.columns}
    # Se dois campos diferentes receberem o mesmo rótulo, preserve seus nomes originais.
    repetidos={n for n in nomes.values() if list(nomes.values()).count(n)>1}
    return d.rename(columns={c:(c if n in repetidos else n) for c,n in nomes.items()})

def tabela(df, key, colunas=None):
    if df.empty: st.info('Não há resultados para esta seleção.'); return
    d = visual(df[[c for c in colunas if c in df]] if colunas else df)
    cfg = {c:st.column_config.NumberColumn(format='%.4f') for c in d if pd.api.types.is_float_dtype(d[c]) and ('pmi' in c.lower() or 'efeito' in c.lower() or 'valor-p' in c.lower() or 'SC-WEAT' in c or 'delta' in c or 'associação' in c.lower())}
    st.caption(f'{len(d):,} linhas na seleção'.replace(',', '.'))
    st.dataframe(d, hide_index=True, use_container_width=True, column_config=cfg, key=f'tabela_{key}')
    st.download_button('Baixar tabela (CSV para Excel)', d.to_csv(index=False,sep=';',decimal=',').encode('utf-8-sig'),file_name=f'{key}.csv',mime='text/csv',key=f'dl_{key}')

def avisar(avisos):
    if avisos:
        with st.expander(f'Arquivos indisponíveis ou incompatíveis ({len(avisos)})'):
            for a in avisos: st.write(a)

def escolher(df, metodo):
    f = {}
    c1,c2 = st.columns(2)
    with c1:
        f['estrategias'] = st.multiselect('Estratégias', [e for e in EST if e in df['estrategia'].unique()], default=[e for e in EST if e in df['estrategia'].unique()],format_func=EST.get,key=f'{metodo}_e')
        f['modos'] = st.multiselect('Generalização dos alvos', list(MODOS),default=list(MODOS),format_func=MODOS.get,key=f'{metodo}_s')
        f['categorias'] = st.multiselect('Categorias de atributos',CATEGORIAS,default=CATEGORIAS,key=f'{metodo}_c')
    with c2:
        corp = [c for c in CORPORA if c in df['corpus_base'].unique()]
        f['corpora'] = st.multiselect('Corpora musicais',corp,default=['merged_df'] if 'merged_df' in corp else corp[:1],format_func=CORPORA.get,key=f'{metodo}_g')
        if metodo=='pmi':
            lim = [x for x in LIMITES if x in df['min_contextos_atributo'].unique()]
            f['minimos'] = st.multiselect('Mínimos de contextos',lim,default=[5] if 5 in lim else lim[:1],key='pmi_l')
        else:
            modelos = [x for x in MODELOS if x in df['modelo'].unique()]
            f['modelos'] = st.multiselect('Modelos de embeddings',modelos,default=modelos,format_func=MODELOS.get)
            f['minimos']=[5]
            st.caption('Frequência mínima fixa: 5 tokens (alvos e atributos).')
        f['genero'] = st.radio('Gênero analisado' if metodo=='pmi' else 'Gênero nos pares de atributos',['Ambos','Feminino','Masculino'],horizontal=True,key=f'{metodo}_sexo')
    st.caption('Conjunto único: Chen + Lopes. Corpora, estratégias e modelos não são somados nem promediados.')
    if 'merged_df' in f['corpora'] and len(f['corpora'])>1: st.warning('O corpus geral já inclui os gêneros individuais; não some os resultados.')
    if not all(v for v in f.values()): st.info('Selecione ao menos uma opção em cada filtro.'); return None
    return f

def painel_comparacao(df, chaves, medidas, key):
    st.caption('Δ = com substituição − sem substituição. Ausências não são zeros. A diferença é descritiva, não um teste de significância entre cenários.')
    try: comp=comparar(df,chaves,medidas)
    except ValueError as exc: st.warning(str(exc)); return
    if not comp.empty: st.metric('Combinações pareadas',int(comp['par_disponivel'].sum()))
    tabela(comp,key)

BASE=['corpus_base','estrategia','substituicao_alvos']
CHAVES_PMI=['corpus_base','estrategia','conjunto_atributos','categoria','genero','min_contextos_atributo']
CHAVES_SC=['corpus_base','estrategia','conjunto_atributos','modelo','min_frequencia_atributo']

def detalhe_atributos(arquivos, metodo, f):
    df,a=carregar(arquivos,metodo,DET if metodo=='pmi' else 'atributos_detalhe.csv',f['estrategias']); avisar(a)
    df=filtrar(df,f)
    if df.empty: st.info('Relatório de atributos indisponível para a seleção.'); return
    # Os detalhes PMI trazem os mínimos em colunas. Exibir todos os
    # mínimos selecionados, preservando uma linha por unidade e limiar.
    partes=[]
    for minimo in f['minimos']:
        col=f'entra_pmi_min_{minimo}' if metodo=='pmi' else f'entra_scweat_min_{minimo}'
        if col not in df:
            st.warning(f'Coluna ausente: {col}'); continue
        d=df.copy()
        d['minimo_auditoria']=minimo
        d['incluido']=pd.to_numeric(d[col],errors='coerce').eq(1)
        partes.append(d)
    if not partes: return
    df=pd.concat(partes,ignore_index=True)
    c1,c2,c3=st.columns(3)
    origem=c1.selectbox('Origem',['Todas','Chen','Lopes'],key=f'{metodo}_o')
    status=c2.selectbox('Elegibilidade',['Todos','Incluídos','Excluídos'],key=f'{metodo}_status')
    busca=c3.text_input('Buscar forma, lema ou referência',key=f'{metodo}_search')
    if origem!='Todas' and 'origem_codigo' in df: df=df.loc[df['origem_codigo'].fillna('').str.contains('chen_traduzido' if origem=='Chen' else 'frases_lopes',regex=False)]
    if status!='Todos': df=df.loc[df['incluido'].eq(status=='Incluídos')]
    if busca.strip():
        cs=[c for c in ['unidade_pmi','unidade_scweat','atributos_referencia','formas_encontradas'] if c in df]
        df=df.loc[df[cs].fillna('').astype(str).agg(' '.join,axis=1).str.contains(busca.strip(),case=False,regex=False)]
    freq='contextos_com_atributo' if metodo=='pmi' else 'frequencia_vocab'
    st.metric('Linhas de auditoria',len(df))
    st.caption('Cada unidade é uma forma (E1 e E4), um lema (E2) ou um lema seletivo (E3); na E4 as formas são agregadas por família. A mesma unidade pode aparecer em mais de uma combinação. No PMI, contagens por atributo não equivalem a janelas únicas.')
    if freq in df: df=df.sort_values(freq,ascending=False)
    tabela(df,f'{metodo}_atributos',BASE+['modelo','minimo_auditoria','categoria','unidade_pmi','unidade_scweat','atributos_referencia','origem',freq,'contextos_feminino','contextos_masculino','associacao_cos_menos_f','formas_encontradas','incluido','motivo'])

def detalhe_alvos(arquivos, metodo, f):
    if metodo=='pmi':
        try:
            d=ler(arquivos,'pmi/alvos_detalhe_pmi.csv')
            df=normalizar(d) if d is not None else pd.DataFrame()
        except Exception as exc: st.warning(str(exc)); return
    else:
        df,a=carregar(arquivos,metodo,'alvos_detalhe.csv',f['estrategias']); avisar(a)
    df=filtrar(df,f)
    if df.empty: st.info('Auditoria de alvos indisponível.'); return
    if f['genero']!='Ambos': df=df.loc[df['genero'].eq(f['genero'])]
    freq='janelas_contexto' if metodo=='pmi' else 'frequencia_vocab'
    d=df.copy(); d['encontrado']=pd.to_numeric(d[freq],errors='coerce').gt(0).astype(int)
    grupos=[c for c in BASE+['modelo','genero'] if c in d]
    agg={'alvos_na_lista':('alvo','nunique'),'alvos_encontrados':('encontrado','sum')}
    if metodo=='pmi': agg['janelas_geradas']=(freq,'sum')
    else:
        agg['alvos_elegiveis']=('elegivel_scweat','sum')
        if 'usado_contraste_generos_balanceado' in d: agg['alvos_balanceados']=('usado_contraste_generos_balanceado','sum')
    tabela(d.groupby(grupos,as_index=False).agg(**agg),f'{metodo}_alvos_resumo')
    st.caption('PMI: janelas geradas antes do filtro dos atributos, independentes da estratégia. SC-WEAT: elegibilidade por frequência não significa necessariamente inclusão após balanceamento.')
    busca=st.text_input('Pesquisar alvo',key=f'{metodo}_alvos_busca')
    somente=st.checkbox('Somente alvos encontrados',key=f'{metodo}_alvos_encontrados')
    if somente: d=d.loc[d['encontrado'].eq(1)]
    if busca: d=d.loc[d['alvo'].str.contains(busca,case=False,regex=False,na=False)]
    tabela(d.sort_values(freq,ascending=False),f'{metodo}_alvos_detalhe',grupos+['alvo','ocorrencias_tokens',freq,'elegivel_scweat','usado_contraste_generos_balanceado','motivo'])

def secao_segura(funcao, *args):
    try:
        return funcao(*args)
    except Exception as exc:
        st.warning(f'Não foi possível exibir esta seção: {type(exc).__name__}: {exc}')
        st.caption('Os demais resultados continuam disponíveis. Nenhum valor foi alterado.')

def painel_pmi(arquivos):
    st.header('PMI — associação em janelas ±2')
    df,a=carregar(arquivos,'pmi',PMI); avisar(a)
    if df.empty: st.error('Nenhum consolidado PMI encontrado.'); return
    f=escolher(df,'pmi')
    if not f: return
    d=filtrar(df,f,'PMI')
    t1,t2,t3,t4,t5=st.tabs(['Resultados','Com × sem substituição','Atributos','Alvos','Contagens por origem'])
    with t1:
        st.caption('PMI médio por categoria; os mínimos são números de janelas que contêm a unidade. Valores ausentes permanecem vazios.')

        tabela(d,'pmi_resultados',BASE+['genero','categoria','min_contextos_atributo','pmi_medio_palavras','atributos_incluidos_na_media','atributos_totais_categoria','janelas_genero','janelas_total'])
        if f['genero']=='Ambos' and not d.empty:
            ch=[c for c in CHAVES_PMI+['substituicao_alvos'] if c!='genero' and c in d]
            if not d.duplicated(ch+['genero']).any():
                w=d.pivot(index=ch,columns='genero',values='pmi_medio_palavras').reset_index()
                if {'Feminino','Masculino'}<=set(w):
                    w['Diferença (F − M)']=w['Feminino']-w['Masculino']; st.subheader('Diferença entre gêneros'); tabela(w,'pmi_f_m')
    with t2: painel_comparacao(d,CHAVES_PMI,['pmi_medio_palavras','atributos_incluidos_na_media','janelas_total','janelas_genero'],'pmi_com_sem')
    with t3: secao_segura(detalhe_atributos,arquivos,'pmi',f)
    with t4: secao_segura(detalhe_alvos,arquivos,'pmi',f)
    with t5:
        for nome in ['TODOS_CSvs_atributos_resumo_categoria_origem.csv','TODOS_CSvs_atributos_resumo_origem.csv']:
            st.subheader('Categoria e origem' if 'categoria' in nome else 'Origem')
            r,a=carregar(arquivos,'pmi',nome,f['estrategias']); avisar(a)
            tabela(filtrar(r,f),nome.removesuffix('.csv'))
        st.caption('Os relatórios de origem preservam as colunas de todos os mínimos disponíveis. Origens mistas são mantidas conforme os CSVs. Totais de presenças por atributo não são janelas únicas.')

def painel_sc(arquivos):
    st.header('SC-WEAT — associação nos embeddings')
    df,a=carregar(arquivos,'sc_weat',SC['Categorias']); avisar(a)
    if df.empty: st.error('Nenhum consolidado SC-WEAT encontrado.'); return
    f=escolher(df,'sc_weat')
    if not f: return
    tabs=st.tabs(['Por categoria','Pares de atributos','Sete contrastes','Com × sem substituição','Atributos','Alvos'])
    dados={}
    for tipo,aba in zip(SC,tabs[:3]):
        with aba:
            r,a=(df,[]) if tipo=='Categorias' else carregar(arquivos,'sc_weat',SC[tipo],f['estrategias']); avisar(a)
            r=filtrar(r,f,tipo); dados[tipo]=r
            if tipo=='Categorias':
                st.caption('d positivo: associação relativa ao masculino; negativo: ao feminino. Valor-p do teste de permutação.')

            elif tipo=='Pares de atributos': st.caption('d positivo: associação relativa à categoria A; negativo: à B, para o gênero indicado.')
            else: st.caption('Dois SC-WEATs por contraste X/Y; não é WEAT tradicional. Sete contrastes previstos.')
            tabela(r,f'sc_{tipo.replace(" ","_")}')
    with tabs[3]:
        for tipo in SC:
            st.subheader(tipo)
            extra,medidas={'Categorias':(['categoria'],['effect_size_d','p_value','SCWEAT_media','n_W','n_masculino','n_feminino']),'Pares de atributos':(['atributo_A','atributo_B','alvo'],['effect_size_d_assinado','p_value','scweat_media','n_W','n_A','n_B']),'Sete contrastes':(['A','B','X','Y'],['SC-WEAT X','SC-WEAT Y','p SC-WEAT X','p SC-WEAT Y','n_A','n_B','n_X','n_Y'])}[tipo]
            secao_segura(painel_comparacao,dados[tipo],CHAVES_SC+extra,medidas,'sc_com_sem_'+tipo.replace(' ','_'))
    with tabs[4]: secao_segura(detalhe_atributos,arquivos,'sc_weat',f)
    with tabs[5]: secao_segura(detalhe_alvos,arquivos,'sc_weat',f)

# ---------------------------------------------------------------- recortes do corpus
RECORTES = {
    'interpretes': {
        'titulo': 'Gênero do intérprete',
        'rotulo': 'Recorte (intérprete)',
        'ordem': {'interprete_masculino': 'Masculino (todos)', 'interprete_feminino': 'Feminino (todos)',
                  'interprete_misto': 'Misto', 'solo_masculino': 'Solo masculino', 'solo_feminino': 'Solo feminino',
                  'grupo_masculino': 'Grupo masculino', 'grupo_feminino': 'Grupo feminino*'},
        'fora': {'grupo_feminino'},
        'total': 168,
    },
    'periodos': {
        'titulo': 'Período de lançamento',
        'rotulo': 'Período',
        'ordem': {'ate_1979': 'Até 1979', '1980_1989': '1980–1989', '1990_1999': '1990–1999',
                  '2000_2009': '2000–2009', '2010_em_diante': '2010 em diante'},
        'fora': set(),
        'total': 120,
    },
}
BASE_REC = 'Corpus completo'

EXPLICA = {
    'interpretes': """
**Pergunta (RQ4).** O viés de gênero medido no corpus muda conforme quem canta a música?

**Como os intérpretes foram classificados (automático, sem revisão manual).**
1. Para cada artista do corpus, buscou-se o tipo (pessoa, dupla ou grupo) e o sexo no **Wikidata**; para grupos, o sexo dos integrantes.
2. Quando o Wikidata não tinha a informação, usou-se o **MusicBrainz** (tipo, sexo e integrantes).
3. Para artistas solo ainda sem sexo, usou-se o **primeiro nome** no Censo 2022 do **IBGE** (nome classificado como feminino ou masculino pela maioria dos registros).
4. Classes: solo masculino, solo feminino, grupo masculino, grupo feminino e misto (grupo ou dupla com homens e mulheres). **Duplas contam como grupo**, seguindo Betti et al. (2023), que separam apenas solo e grupo.
5. Artistas sem informação ficam como **não identificados** e não entram em nenhum recorte.

**Recortes analisados.** Cada recorte é um subconjunto do corpus geral (merged_df), processado com **o mesmo código e os mesmos parâmetros** da análise principal: PMI em janelas ±2 e SC-WEAT com Word2Vec, FastText e GloVe treinados só no recorte, nas quatro estratégias (E1–E4) e nas duas condições de alvos. São 7 recortes × 2 condições × 3 modelos × 4 estratégias = **168 combinações** de SC-WEAT.
Os recortes se sobrepõem: *Masculino (todos)* contém solo masculino, grupo masculino e duplas masculinas.

**Justificativas.** O Wikidata vem primeiro por ter sexo e integrantes mais completos para artistas brasileiros; o IBGE só entra para solo, onde o primeiro nome identifica uma pessoa. O **grupo feminino** (831 músicas) é mostrado, mas fica **fora das comparações**: há pouco texto para treinar embeddings estáveis.
""",
    'periodos': """
**Pergunta (RQ4).** O viés de gênero medido no corpus muda ao longo do tempo?

**Como o ano foi obtido.** Ano do **primeiro lançamento da gravação no MusicBrainz** (busca por artista e título). O ano do Deezer foi testado e **descartado**: ele guarda a data de digitalização/relançamento, e só coincidiu na mesma década em cerca de metade das músicas com os dois anos.

**Períodos.** Até 1979 (décadas de 1940–1970 unidas), 1980–1989, 1990–1999, 2000–2009 e 2010 em diante (2020 unida a 2010). As décadas com poucas músicas foram unidas porque os embeddings precisam de texto suficiente para treinar.

**Processamento.** Mesmo código e parâmetros da análise principal (PMI ±2; SC-WEAT com Word2Vec, FastText e GloVe treinados só no período; E1–E4; com e sem substituição): 5 períodos × 2 × 3 × 4 = **120 combinações**. Só entram as músicas com ano.
""",
}


def ler_rec(arquivos, tipo, nome):
    try:
        d = ler(arquivos, f'recortes/{tipo}/{nome}')
    except Exception:
        return None
    return d


def base_corpus_pmi(arquivos, est, cond):
    d, _ = carregar(arquivos, 'pmi', PMI, (est,))
    if d.empty: return {}
    d = d[(d.corpus_base == 'merged_df') & (d.substituicao_alvos == cond) & (d.min_contextos_atributo == 5)]
    w = d.pivot_table(index='categoria', columns='genero', values='pmi_medio_palavras', aggfunc='first')
    if not {'Feminino', 'Masculino'} <= set(w): return {}
    return (w['Feminino'] - w['Masculino']).to_dict()


def base_corpus_sc(arquivos, est, cond):
    d, _ = carregar(arquivos, 'sc_weat', SC['Categorias'], (est,))
    if d.empty: return pd.DataFrame()
    d = d[(d.corpus_base == 'merged_df') & (d.substituicao_alvos == cond)]
    if 'min_frequencia_atributo' in d: d = d[d.min_frequencia_atributo == 5]
    return d


def colorir(v, inverter=False):
    if pd.isna(v): return ''
    pos = v > 0
    if inverter: pos = not pos
    return 'background-color: #fde2ea' if pos else 'background-color: #dbe8f6'


def painel_recortes(arquivos, tipo):
    cfg = RECORTES[tipo]
    st.header(f'{cfg["titulo"]} — PMI e SC-WEAT por recorte')
    rec = ler_rec(arquivos, tipo, 'resumo_recortes.csv')
    if rec is None:
        st.info('Resultados deste recorte ainda em execução; serão publicados aqui quando a rodada terminar.')
        st.markdown(EXPLICA[tipo]); return
    c1, c2 = st.columns(2)
    est = c1.selectbox('Estratégia', list(EST), format_func=EST.get, key=f'rec_{tipo}_est')
    cond = c2.selectbox('Generalização dos alvos', list(MODOS), format_func=MODOS.get, key=f'rec_{tipo}_cond')
    t0, t1, t2, t3, t4 = st.tabs(['Método e descritiva', 'PMI por recorte', 'SC-WEAT por recorte', 'Onde o viés é mais intenso', 'Tabelas completas'])
    ordem = cfg['ordem']

    with t0:
        st.markdown(EXPLICA[tipo])
        if tipo == 'interpretes':
            cl = ler_rec(arquivos, tipo, 'resumo_classificacao_interpretes.csv')
            if cl is not None:
                st.subheader('Classificação dos intérpretes')
                cl = cl.rename(columns={'categoria': 'Categoria', 'interpretes': 'Intérpretes', 'musicas': 'Músicas', 'pct_musicas': '% das músicas'})
                st.dataframe(cl, hide_index=True, use_container_width=True)
            fo = ler_rec(arquivos, tipo, 'fontes_classificacao.csv')
            if fo is not None:
                st.subheader('Fonte usada na classificação')
                st.dataframe(fo, hide_index=True, use_container_width=True)
        st.subheader('Recortes analisados')
        r = rec.copy(); r['recorte'] = r['recorte'].map(ordem).fillna(r['recorte'])
        st.dataframe(r.rename(columns={'recorte': cfg['rotulo'], 'musicas': 'Músicas', 'artistas': 'Intérpretes'}), hide_index=True, use_container_width=True)
        if cfg['fora']: st.caption('* Fora das comparações: pouco texto para treinar os embeddings.')
        if tipo == 'interpretes':
            det = ler_rec(arquivos, tipo, 'classificacao_interpretes.csv')
            if det is not None:
                with st.expander('Classificação de cada artista (busca)'):
                    b = st.text_input('Buscar artista', key='rec_busca_art')
                    d = det if not b else det[det['artista_corpus'].astype(str).str.contains(b, case=False, regex=False)]
                    tabela(d, 'classificacao_interpretes')


    pmi = ler_rec(arquivos, tipo, 'pmi_delta_por_recorte.csv')
    sc = ler_rec(arquivos, tipo, 'scweat_por_recorte.csv')

    with t1:
        st.caption('ΔPMI = PMI feminino − PMI masculino (mínimo de 5 janelas). Positivo (rosa): associação feminina; negativo (azul): masculina. Vazio: nenhum atributo da categoria atingiu o mínimo no recorte.')
        if pmi is None or pmi.empty: st.info('PMI ainda em execução.')
        else:
            d = pmi[(pmi.estrategia == est) & (pmi.substituicao_alvos == cond)]
            w = d.pivot_table(index='corpus_base', columns='categoria', values='delta_pmi', aggfunc='first')
            w = w.reindex([k for k in ordem if k in w.index]).rename(index=ordem)
            base = base_corpus_pmi(arquivos, est, cond)
            if base: w = pd.concat([pd.DataFrame([base], index=[BASE_REC]), w])
            w = w[[c for c in CATEGORIAS if c in w]]
            w.index.name = cfg['rotulo']
            st.dataframe(w.style.format('{:.2f}', na_rep='').map(colorir), use_container_width=True)
            if base:
                comp = w.drop(index=[BASE_REC] + [ordem[k] for k in cfg['fora'] if k in ordem], errors='ignore')
                mesma = sum(1 for r in comp.index for c in comp.columns if pd.notna(comp.loc[r, c]) and pd.notna(w.loc[BASE_REC, c]) and (comp.loc[r, c] > 0) == (w.loc[BASE_REC, c] > 0))
                tot = int(comp.notna().sum().sum())
                st.markdown(f'**Leitura:** {mesma} de {tot} células seguem a direção do corpus completo.')

    with t2:
        st.caption('d do SC-WEAT: positivo (azul) = mais próximo do masculino; negativo (rosa) = do feminino. Negrito: p < 0,05 (teste de permutação, nominal). Embeddings treinados só com as músicas de cada recorte.')
        if sc is None or sc.empty: st.info('SC-WEAT ainda em execução.')
        else:
            mod = st.radio('Modelo', list(MODELOS), format_func=MODELOS.get, horizontal=True, key=f'rec_{tipo}_mod')
            d = sc[(sc.estrategia == est) & (sc.substituicao_alvos == cond) & (sc.modelo == mod)]
            b = base_corpus_sc(arquivos, est, cond)
            linhas = []
            if not b.empty:
                bb = b[b.modelo == mod]
                linhas.append(bb.assign(corpus_base=BASE_REC)[['corpus_base', 'categoria', 'effect_size_d', 'p_value']])
            linhas.append(d[['corpus_base', 'categoria', 'effect_size_d', 'p_value']])
            t = pd.concat(linhas)
            dd = t.pivot_table(index='corpus_base', columns='categoria', values='effect_size_d', aggfunc='first')
            pp = t.pivot_table(index='corpus_base', columns='categoria', values='p_value', aggfunc='first')
            idx = [BASE_REC] + [k for k in ordem if k in dd.index]
            dd = dd.reindex([i for i in idx if i in dd.index]); pp = pp.reindex(dd.index)
            dd = dd[[c for c in CATEGORIAS if c in dd]]; pp = pp[dd.columns]
            dd.index = [ordem.get(i, i) for i in dd.index]; pp.index = dd.index
            dd.index.name = cfg['rotulo']
            sig = pp.lt(0.05)
            st.dataframe(dd.style.format('{:.2f}', na_rep='').map(lambda v: colorir(v, inverter=True))
                         .apply(lambda _: sig.map(lambda x: 'font-weight: bold' if x else 'color: #888').values, axis=None),
                         use_container_width=True)
            comp = d[~d.corpus_base.isin(cfg['fora'])]
            ns = int((comp.p_value < 0.05).sum())
            st.markdown(f'**Leitura ({MODELOS[mod]}):** {ns} de {len(comp)} testes com p < 0,05 nos recortes comparados.')
            feitas = sc.groupby(['corpus_base', 'substituicao_alvos', 'modelo', 'estrategia']).ngroups
            if feitas < cfg['total']: st.caption(f'Em execução: {feitas} de {cfg["total"]} combinações.')

    with t3:
        st.caption('Intensidade descritiva por recorte: |ΔPMI| médio nas categorias e número de testes SC-WEAT significativos (6 categorias × 3 modelos = 18). Recortes de tamanhos diferentes: mais texto tende a dar mais testes significativos; não há teste de diferença entre recortes.')
        pi = ler_rec(arquivos, tipo, 'pmi_intensidade_por_recorte.csv')
        si = ler_rec(arquivos, tipo, 'scweat_intensidade_por_recorte.csv')
        tab = pd.DataFrame(index=[k for k in ordem])
        tab['Músicas'] = rec.set_index('recorte')['musicas']
        if pi is not None and not pi.empty:
            x = pi[(pi.estrategia == est) & (pi.substituicao_alvos == cond)].set_index('corpus_base')
            tab['|ΔPMI| médio'] = x['media_abs_delta_pmi']
        if si is not None and not si.empty:
            x = si[(si.estrategia == est) & (si.substituicao_alvos == cond)].groupby('corpus_base')
            tab['SC-WEAT p<0,05 (de 18)'] = x['categorias_significativas'].sum()
            tab['|d| médio (significativos)'] = x['media_abs_d_significativas'].mean()
        tab.index = [ordem[k] for k in tab.index]; tab.index.name = cfg['rotulo']
        st.dataframe(tab.style.format({'Músicas': '{:,.0f}', '|ΔPMI| médio': '{:.2f}', 'SC-WEAT p<0,05 (de 18)': '{:.0f}', '|d| médio (significativos)': '{:.2f}'}, na_rep=''), use_container_width=True)

    with t4:
        for nome, titulo in [('pmi_delta_por_recorte.csv', 'ΔPMI por recorte, categoria, estratégia e condição'),
                             ('scweat_por_recorte.csv', 'SC-WEAT por recorte, modelo, categoria, estratégia e condição'),
                             ('pmi_intensidade_por_recorte.csv', 'Intensidade PMI'),
                             ('scweat_intensidade_por_recorte.csv', 'Intensidade SC-WEAT')]:
            d = ler_rec(arquivos, tipo, nome)
            if d is None: continue
            st.subheader(titulo)
            d = d.copy(); d['corpus_base'] = d['corpus_base'].map(ordem).fillna(d['corpus_base'])
            tabela(d, f'{tipo}_{nome.removesuffix(".csv")}')


def main():
    st.set_page_config(page_title='Seminário | PMI e SC-WEAT',page_icon='🎼',layout='wide')
    st.title('Viés de gênero em letras de músicas')
    st.caption('Seminário em andamento · Resultados E1–E4 · análises por gênero do intérprete e por período de lançamento')
    atualizado=ROOT/'atualizado_em.txt'
    if atualizado.is_file():
        st.markdown(f"🕒 **Última atualização:** {atualizado.read_text(encoding='utf-8').strip()}")
    with st.sidebar:
        st.markdown('### Explorar resultados')
        PAGS=['Início','PMI','SC-WEAT','Gênero do intérprete','Período de lançamento','Auditoria da execução']
        ATALHOS={'interpretes':3,'periodos':4,'pmi':1,'scweat':2}
        pagina=st.radio('Análise',PAGS,index=ATALHOS.get(st.query_params.get('pagina',''),0))
        st.markdown(f'[Repositório GitHub]({GITHUB})')
        if atualizado.is_file(): st.caption(f"Atualizado em {atualizado.read_text(encoding='utf-8').strip()}")
        if st.button('Atualizar leitura dos dados'): st.cache_data.clear(); st.rerun()
    try:
        with st.spinner('Localizando CSVs de resultados…'): arquivos,fonte=fontes()
    except Exception as exc:
        st.error(f'Não foi possível acessar os dados: {exc}'); st.info('Confira se o repositório está público, a branch é main e os CSVs estão presentes.'); return
    st.caption(f'Fonte: {fonte}')
    if pagina=='Início':
        a,b,c=st.columns(3); a.metric('Alvos originais',1560); b.metric('Marcadores generalizados',8); c.metric('Atributos de referência',233)
        st.caption('Inventário: 754 alvos femininos, 806 masculinos; 122 atributos de Chen e 111 de Lopes. Não são contagens de elegibilidade.')
        l,r=st.columns(2)
        with l:
            st.subheader('PMI'); st.write('Seis corpora, dois modos de alvos, quatro estratégias (E1–E4) e seis mínimos de contexto (1, 5, 10, 15, 20, 25).')
        with r:
            st.subheader('SC-WEAT'); st.write('Word2Vec, FastText e GloVe; corpus completo nas duas condições, quatro estratégias (E1–E4) e frequência mínima 5.')
        st.info('Escolha a métrica no menu lateral. A aplicação apenas lê resultados pré-calculados; não treina modelos nem recalcula PMI ou SC-WEAT.')
        st.subheader('Disponibilidade dos resultados')
        rows=[]
        for metodo,nome in [('pmi',PMI),('sc_weat',SC['Categorias'])]:
            d,a=carregar(arquivos,metodo,nome); avisar(a)
            if not d.empty:
                dims=[c for c in BASE+['modelo'] if c in d]
                for row in d[dims].drop_duplicates().to_dict('records'): rows.append({'métrica':metodo.upper(),**row})
        tabela(pd.DataFrame(rows),'disponibilidade')
    elif pagina=='PMI': painel_pmi(arquivos)
    elif pagina=='SC-WEAT': painel_sc(arquivos)
    elif pagina=='Gênero do intérprete': secao_segura(painel_recortes,arquivos,'interpretes')
    elif pagina=='Período de lançamento': secao_segura(painel_recortes,arquivos,'periodos')
    else:
        st.header('Auditoria e parâmetros')
        for p in ['validacao_pares_corpora.csv','pmi/relatorio_execucoes_pmi.csv','sc_weat/relatorio_execucoes.csv','sc_weat/normalizacao_corpus.csv','sc_weat/parametros_scweat.csv']:
            st.subheader(PurePosixPath(p).stem.replace('_',' ').capitalize())
            try:
                d=ler(arquivos,p)
                if d is None: st.info('Arquivo não disponível no repositório.'); continue
                tabela(d,p.replace('/','_').removesuffix('.csv'))
            except Exception as exc: st.warning(str(exc))
    st.divider(); st.caption('Resultados pré-calculados · Nenhum arquivo de dados é alterado pelo aplicativo.')

if __name__=='__main__': main()
