# -*- coding: utf-8 -*-
"""Publica o app do Seminário (PMI e SC-WEAT) no Streamlit Community Cloud.

Uso (na raiz do projeto scweat-viewer):
    python publicar_app_seminario_somente_tabelas.py ["mensagem do commit"]

O que faz:
  1. Clona o repositório do site em uma pasta temporária.
  2. Substitui o conteúdo do repositório por:
       - app.py e requirements.txt de  output/streamlit/
       - tabelas (.csv) e LEIA-ME (.txt) da execução E1–E4 (variável DADOS)
         (sem embeddings, sem pastas iniciadas por "_" e sem .json)
  3. Faz commit e push na branch main. O Streamlit Cloud atualiza o app
     sozinho em 1-2 minutos. Não crie outro app no Streamlit.

Nenhum dado experimental é alterado ou recalculado.
"""
from pathlib import Path, PurePosixPath
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import datetime

try:
    from zoneinfo import ZoneInfo
    ZoneInfo("America/Sao_Paulo")
except Exception:  # Windows sem o pacote tzdata: usa o relógio local
    ZoneInfo = None

PROJETO = Path(__file__).resolve().parent
# Resultados E1–E4 (execução de 10–11/12/2026, PMI_SCWEAT_E1_E4.py).
# Para publicar outra execução: defina a variável de ambiente DADOS_PMI_SCWEAT.
DADOS = Path(os.environ.get("DADOS_PMI_SCWEAT", r"D:\Downloads\10_dezembro_E1_E4_PMI_SCWEAT"))
APP_DIR = PROJETO / "output" / "streamlit"      # app.py e requirements.txt do visualizador

REPO = "amandaschmieleski/Seminario-de-andamento-outouts-pmi-e-sc-weat"
URL = f"https://github.com/{REPO}.git"
BRANCH = "main"
CLOUD = "https://seminario-amanda-pmi-scweat.streamlit.app/"

ARQUIVOS_APP = ("app.py", "requirements.txt")
ARQUIVO_DATA = "atualizado_em.txt"              # data/hora da publicação, mostrada no app
EXTENSOES_DADOS = {".csv", ".txt"}
PASTAS_EXCLUIDAS = {"embeddings"}               # além de qualquer pasta iniciada por "_" ou "."
LIMITE_ARQUIVO = 95 * 1024 * 1024               # GitHub recusa arquivos > 100 MB

# Arquivos que o app precisa para abrir (confere antes de publicar).
OBRIGATORIOS = [
    "pmi/estrategia_1_todas_formas/todos/resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
    "pmi/estrategia_2_lematizar_tudo/todos/resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
    "pmi/estrategia_3_lematizacao_seletiva/todos/resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
    "pmi/estrategia_4_familias_na_metrica/todos/resumo_consolidado_categorias_todos_csvs_contexto2_limites.csv",
    "sc_weat/estrategia_1_todas_formas/todos/scweat_categorias.csv",
    "sc_weat/estrategia_2_lematizar_tudo/todos/scweat_categorias.csv",
    "sc_weat/estrategia_3_lematizacao_seletiva/todos/scweat_categorias.csv",
    "sc_weat/estrategia_4_familias_na_metrica/todos/scweat_categorias.csv",
]


def git(*args, cwd, capture=False, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, text=True, capture_output=capture)


def arquivos_de_dados():
    """Lista (origem, destino relativo) dos arquivos de DADOS a publicar."""
    selecionados = []
    for origem in sorted(DADOS.rglob("*")):
        if not origem.is_file() or origem.suffix.lower() not in EXTENSOES_DADOS:
            continue
        rel = PurePosixPath(origem.relative_to(DADOS).as_posix())
        if any(p.startswith(("_", ".")) or p in PASTAS_EXCLUIDAS for p in rel.parts[:-1]):
            continue
        if origem.stat().st_size > LIMITE_ARQUIVO:
            raise RuntimeError(f"Arquivo grande demais para o GitHub: {origem}")
        selecionados.append((origem, rel))
    return selecionados


def _remover_somente_leitura(func, caminho, _exc):
    os.chmod(caminho, stat.S_IWRITE)
    func(caminho)


def abrir_no_navegador(url):
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass


def main():
    mensagem = sys.argv[1] if len(sys.argv) > 1 else "Atualiza resultados PMI e SC-WEAT e visualizador"

    print("Conferindo arquivos locais...", flush=True)
    if not DADOS.is_dir():
        raise RuntimeError(f"Pasta de dados não encontrada: {DADOS}")
    for nome in ARQUIVOS_APP:
        if not (APP_DIR / nome).is_file():
            raise RuntimeError(f"Arquivo do app não encontrado: {APP_DIR / nome}")
    faltando = [p for p in OBRIGATORIOS if not (DADOS / p).is_file()]
    if faltando:
        raise RuntimeError(f"Faltam tabelas obrigatórias em {DADOS}:\n  " + "\n  ".join(faltando))
    dados = arquivos_de_dados()
    print(f"  {len(dados)} arquivos de dados + {len(ARQUIVOS_APP)} do app.", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="publicar_seminario_"))
    clone = tmp / "repo"
    try:
        print("Baixando o repositório do site...", flush=True)
        git("clone", "--quiet", "--branch", BRANCH, URL, str(clone), cwd=tmp)

        # Remove tudo o que está versionado e recoloca o conteúdo atual.
        git("rm", "-r", "-q", "--ignore-unmatch", ".", cwd=clone)
        for nome in ARQUIVOS_APP:
            shutil.copy2(APP_DIR / nome, clone / nome)
        for origem, rel in dados:
            destino = clone / Path(*rel.parts)
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origem, destino)
        git("add", "-A", cwd=clone)

        resumo = git("diff", "--cached", "--shortstat", cwd=clone, capture=True).stdout.strip()
        if not resumo:
            print("\nO site já está com estes dados. Nada a publicar.", flush=True)
            return
        print(f"  Alterações: {resumo}", flush=True)
        # Marca de data/hora exibida no topo do app (horário de Brasília).
        agora = datetime.now(ZoneInfo("America/Sao_Paulo")) if ZoneInfo else datetime.now()
        carimbo = agora.strftime("%d/%m/%Y às %H:%M") + " (horário de Brasília)"
        (clone / ARQUIVO_DATA).write_text(carimbo + "\n", encoding="utf-8")
        git("add", ARQUIVO_DATA, cwd=clone)
        git("commit", "-q", "-m", mensagem, cwd=clone)
        print("Enviando ao GitHub...", flush=True)
        git("push", "origin", BRANCH, cwd=clone)
    finally:
        shutil.rmtree(tmp, onerror=_remover_somente_leitura)

    print("\nPublicado! O Streamlit Cloud atualiza o app em 1-2 minutos:", flush=True)
    print(CLOUD, flush=True)
    abrir_no_navegador(CLOUD)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"\nERRO: {exc}\nA publicação não foi concluída.", file=sys.stderr)
        sys.exit(1)
