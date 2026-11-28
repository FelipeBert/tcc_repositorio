import fitz
import logging
import sys
import os
from pathlib import Path
from typing import List, Dict

import chromadb
from sentence_transformers import SentenceTransformer

NOME_MODELO = "intfloat/multilingual-e5-large"
TAMANHO_CHUNK = 300
SOBREPOSICAO  = 50
NOME_COLECAO = "knowledge_base_e5"
BASE_DIR      = Path(__file__).resolve().parent
CAMINHO_DB    = str(BASE_DIR / "chroma_db")
PASTA_AULAS   = BASE_DIR.parent / "materiais" / "aulas"

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

def criar_chunks_do_pdf(caminho_pdf: str) -> List[Dict]:
    todos_chunks = []

    with fitz.open(str(caminho_pdf)) as doc:
        for num_pagina, pagina in enumerate(doc, start=1):
            blocos = pagina.get_text("blocks")

            buffer_texto  = ""
            buffer_palavras = 0

            for bloco in blocos:
                if bloco[6] != 0:
                    continue

                texto_bloco = bloco[4].strip()
                if not texto_bloco:
                    continue

                palavras_bloco = len(texto_bloco.split())

                if buffer_palavras + palavras_bloco <= TAMANHO_CHUNK:
                    buffer_texto    += " " + texto_bloco
                    buffer_palavras += palavras_bloco

                else:
                    if buffer_texto.strip():
                        todos_chunks.append({
                            "texto":       buffer_texto.strip(),
                            "pagina":      num_pagina,
                            "chunk_index": len(todos_chunks),
                        })

                    if palavras_bloco > TAMANHO_CHUNK:
                        frases = texto_bloco.replace("? ", ".\n").replace("! ", ".\n").split(".\n")
                        buffer_texto    = ""
                        buffer_palavras = 0

                        for frase in frases:
                            frase = frase.strip()
                            palavras_frase = len(frase.split())

                            if buffer_palavras + palavras_frase <= TAMANHO_CHUNK:
                                buffer_texto    += " " + frase
                                buffer_palavras += palavras_frase
                            else:
                                if buffer_texto.strip():
                                    todos_chunks.append({
                                        "texto":       buffer_texto.strip(),
                                        "pagina":      num_pagina,
                                        "chunk_index": len(todos_chunks),
                                    })
                                buffer_texto    = frase
                                buffer_palavras = palavras_frase
                    else:
                        buffer_texto    = texto_bloco
                        buffer_palavras = palavras_bloco

            if buffer_texto.strip():
                todos_chunks.append({
                    "texto":       buffer_texto.strip(),
                    "pagina":      num_pagina,
                    "chunk_index": len(todos_chunks),
                })

    log.info(f"Total de chunks gerados: {len(todos_chunks)}")
    return todos_chunks

def carregar_modelo() -> SentenceTransformer:
    log.info(f"Carregando modelo '{NOME_MODELO}' (download só na 1ª vez)...")
    return SentenceTransformer(NOME_MODELO)

def gerar_embeddings(modelo: SentenceTransformer, chunks: List[Dict]) -> List[List[float]]:
    textos = [c["texto"] for c in chunks]
    log.info(f"Gerando embeddings para {len(textos)} chunks...")
    vetores = modelo.encode(
        textos,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True,
    )
    return vetores.tolist()

def obter_colecao() -> chromadb.Collection:
    cliente = chromadb.PersistentClient(path=CAMINHO_DB)
    return cliente.get_or_create_collection(
        name=NOME_COLECAO,
        metadata={"hnsw:space": "cosine"},
    )

def salvar_no_banco(colecao: chromadb.Collection, chunks: List[Dict],
                    embeddings: List[List[float]], nome_arquivo: str):
    existentes = colecao.get(where={"source_file": nome_arquivo})
    if existentes["ids"]:
        colecao.delete(ids=existentes["ids"])
        log.info(f"Removidos {len(existentes['ids'])} chunks antigos de '{nome_arquivo}'")

    colecao.add(
        ids=[f"{nome_arquivo}::chunk_{c['chunk_index']}" for c in chunks],
        embeddings=embeddings,
        documents=[c["texto"] for c in chunks],
        metadatas=[
            {
                "source_file":  nome_arquivo,
                "page_number":  c["pagina"],
                "chunk_index":  c["chunk_index"],
            }
            for c in chunks
        ],
    )
    log.info(f"✅ {len(chunks)} chunks de '{nome_arquivo}' salvos no ChromaDB")

def ingerir_pdf(caminho_pdf: str, modelo: SentenceTransformer,
                colecao: chromadb.Collection):
    nome_arquivo = Path(caminho_pdf).name
    log.info(f"── Iniciando ingestão: {nome_arquivo} ──")

    chunks     = criar_chunks_do_pdf(caminho_pdf)
    embeddings = gerar_embeddings(modelo, chunks)
    salvar_no_banco(colecao, chunks, embeddings, nome_arquivo)

if __name__ == "__main__":
    pdfs = [PASTA_AULAS / "aula11.pdf"]

    modelo  = carregar_modelo()
    colecao = obter_colecao()

    for pdf in pdfs:
        if os.path.exists(pdf):
            ingerir_pdf(pdf, modelo, colecao)
        else:
            log.warning(f"Arquivo não encontrado: {pdf}")

    log.info(f"📊 Banco final: {colecao.count()} chunks em '{NOME_COLECAO}'")