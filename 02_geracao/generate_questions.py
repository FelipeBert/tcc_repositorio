import json
import time
import itertools
from pathlib import Path

from gerador_llama  import gerar_questoes as _gerar_llama
from gerador_gemini import gerar_questoes as _gerar_gemini
from gerador_gpt    import gerar_questoes as _gerar_gpt

from gerador_llama import buscar_contexto, carregar_modelo_embedding

PDFS             = ["aula10.pdf", "aula11.pdf"]
QUESTOES_POR_PDF = 25

CONSULTA_RAG_POR_FORMATO = {
    "multipla_escolha_codigo": (
        "trechos de código, implementações, exemplos de programação, "
        "métodos e funções definidos no material"
    ),
    "assercao_razao": (
        "conceitos, definições, propriedades, regras e comportamentos "
        "descritos no material"
    ),
    "discursiva_rubrica": (
        "exemplos práticos, casos de uso, situações-problema e "
        "aplicações dos conceitos do material"
    ),
}

PERSONAS = ["academico_rigoroso", "banca_concurso", "pedagogico_reflexivo"]
FORMATOS = ["multipla_escolha_codigo", "assercao_razao", "discursiva_rubrica"]
BLOOMS   = ["Lembrar", "Compreender", "Aplicar", "Analisar"]

DELAY = {"llama": 0.0, "gemini": 1.5, "gpt": 1.2}

CAMINHO_SAIDA = Path(__file__).resolve().parent / "resultados" / "tcc_banco_questoes.json"

def _gerar(modelo: str, **kwargs) -> dict:
    if modelo == "llama":
        return _gerar_llama(**kwargs)
    elif modelo == "gemini":
        return _gerar_gemini(**kwargs)
    elif modelo == "gpt":
        return _gerar_gpt(**kwargs)
    else:
        raise ValueError(f"Modelo desconhecido: '{modelo}'")


def _resultado_valido(resultado: dict) -> bool:
    if "erro" in resultado:
        return False
    questoes = resultado.get("questoes", [])
    return len(questoes) > 0

def _plano_balanceado(n: int) -> list[dict]:
    modelos = itertools.cycle(["llama", "gemini", "gpt"])
    combos  = itertools.cycle(itertools.product(PERSONAS, FORMATOS))
    blooms  = itertools.cycle(BLOOMS)

    plano = []
    for _ in range(n):
        persona, formato = next(combos)
        plano.append({
            "modelo":  next(modelos),
            "persona": persona,
            "formato": formato,
            "bloom":   next(blooms),
        })
    return plano

def main() -> None:
    total_alvo = len(PDFS) * QUESTOES_POR_PDF

    print(f"\n{'═'*70}")
    print(f"🎯 GERAÇÃO EM LOTE — {total_alvo} questões | {len(PDFS)} PDFs | 3 LLMs")
    print(f"   LLMs    : LLaMA · Gemini · GPT")
    print(f"   Personas: {' · '.join(PERSONAS)}")
    print(f"   Formatos: {' · '.join(FORMATOS)}")
    print(f"{'═'*70}\n")

    modelo_emb = carregar_modelo_embedding()

    banco_questoes: list[dict] = []
    contador_global = 1

    for pdf in PDFS:
        print(f"\n{'─'*70}")
        print(f"📄 Documento: {pdf}")
        print(f"{'─'*70}")

        print("🔍 Buscando contextos RAG por formato...")
        contextos: dict[str, str] = {}
        for formato in FORMATOS:
            query = CONSULTA_RAG_POR_FORMATO[formato]
            try:
                ctx, paginas = buscar_contexto(query, pdf, modelo_emb)
                contextos[formato] = ctx
                print(f"   ✅ [{formato}] {len(paginas)} chunks — páginas: {paginas}")
            except Exception as e:
                contextos[formato] = ""
                print(f"   ⚠️  [{formato}] Falha no RAG: {e}")

        print()

        plano = _plano_balanceado(QUESTOES_POR_PDF)

        for slot in plano:
            modelo  = slot["modelo"]
            persona = slot["persona"]
            formato = slot["formato"]
            bloom   = slot["bloom"]

            print(
                f"  [{contador_global:02d}/{total_alvo}] "
                f"🤖 {modelo.upper():<6} | "
                f"🎭 {persona:<22} | "
                f"📐 {formato:<24} | "
                f"🧠 {bloom}"
            )

            contexto = contextos.get(formato, "")
            if not contexto:
                print(f"     ⚠️  Sem contexto para '{formato}' — pulando.")
                contador_global += 1
                continue

            try:
                resultado = _gerar(
                    modelo,
                    num_questoes=1,
                    nivel_bloom=bloom,
                    consulta="Elabore uma questão avaliativa sobre os temas principais do texto.",
                    contexto=contexto,
                    persona=persona,
                    formato_questao=formato,
                    exemplos_prof="",
                )

                if _resultado_valido(resultado):
                    for q in resultado["questoes"]:
                        q["metadados_geracao"] = {
                            "documento_origem": pdf,
                            "modelo_llm":       modelo,
                            "persona":          persona,
                            "formato":          formato,
                            "nivel_bloom":      bloom,
                            "numero_global":    contador_global,
                        }
                        banco_questoes.append(q)
                    print(f"     ✅ {len(resultado['questoes'])} questão(ões) gerada(s)")
                else:
                    motivo = resultado.get("erro", "sem chave 'questoes' — possível alucinação")
                    print(f"     ⚠️  Descartada: {motivo}")

            except Exception as e:
                print(f"     ❌ Erro: {e}")

            time.sleep(DELAY.get(modelo, 0))
            contador_global += 1

    contagem_llm: dict[str, int] = {}
    contagem_formato: dict[str, int] = {}
    for q in banco_questoes:
        m = q.get("metadados_geracao", {}).get("modelo_llm", "?")
        f = q.get("metadados_geracao", {}).get("formato", "?")
        contagem_llm[m]      = contagem_llm.get(m, 0) + 1
        contagem_formato[f]  = contagem_formato.get(f, 0) + 1

    saida = {
        "projeto":             "TCC - Gerador de Questões",
        "total_alvo":          total_alvo,
        "total_gerado":        len(banco_questoes),
        "pdfs":                PDFS,
        "distribuicao_llm":    contagem_llm,
        "distribuicao_formato": contagem_formato,
        "questoes":            banco_questoes,
    }

    with open(CAMINHO_SAIDA, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=2)

    print(f"\n{'═'*70}")
    print(f"✅ Concluído!")
    print(f"   Geradas         : {len(banco_questoes)}/{total_alvo} questões")
    print(f"   Por LLM         : {contagem_llm}")
    print(f"   Por formato     : {contagem_formato}")
    print(f"   Arquivo         : {CAMINHO_SAIDA}")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()