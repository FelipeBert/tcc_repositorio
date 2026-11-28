import os
import json
from pathlib import Path
import textwrap
import requests
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# "academico_rigoroso" | "banca_concurso" | "pedagogico_reflexivo"
PERSONA = "pedagogico_reflexivo"

# "multipla_escolha_codigo" | "assercao_razao" | "discursiva_rubrica"
FORMATO_QUESTAO = "discursiva_rubrica"

OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL   = "http://localhost:11434/api/chat"

TEMPERATURE  = 0.1
NUM_QUESTOES = 2
N_CHUNKS     = 5

NOME_MODELO     = "intfloat/multilingual-e5-large"
NOME_COLECAO    = "knowledge_base_e5"
BASE_DIR        = Path(__file__).resolve().parent
CAMINHO_DB      = str(BASE_DIR.parent / "01_embeddings" / "chroma_db")
CAMINHO_PROMPTS = str(BASE_DIR / "prompts" / "prompts.json")
CAMINHO_SAIDA   = str(BASE_DIR / "resultados" / "questoes_geradas.json")

_FORMATOS_LOOP = {"discursiva_rubrica"}


def carregar_prompts(caminho: str = CAMINHO_PROMPTS) -> dict:
    if not os.path.exists(caminho):
        raise FileNotFoundError(f"Arquivo de prompts não encontrado: {caminho}")
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def obter_persona(persona: str) -> str:
    opcoes = carregar_prompts().get("personas", {})
    if persona not in opcoes:
        raise ValueError(f"Persona '{persona}' inválida. Disponíveis: {list(opcoes.keys())}")
    return opcoes[persona]


def obter_formato_instrucoes(formato_questao: str) -> str:
    prompts  = carregar_prompts()
    formatos = prompts.get("formatos", {})
    if formato_questao not in formatos:
        raise ValueError(f"Formato '{formato_questao}' inválido. Disponíveis: {list(formatos.keys())}")
    return formatos[formato_questao]["instrucoes"]


def obter_schema(formato_questao: str) -> str:
    prompts  = carregar_prompts()
    formatos = prompts.get("formatos", {})
    if formato_questao not in formatos:
        raise ValueError(f"Formato '{formato_questao}' inválido.")
    schema = formatos[formato_questao]["schema"]
    if isinstance(schema, dict):
        return json.dumps(schema, ensure_ascii=False, indent=2)
    try:
        return json.dumps(json.loads(schema), ensure_ascii=False, indent=2)
    except Exception:
        return schema

BLOOM_MAP: dict[str, str] = {
    "Lembrar":    "Formule questões que exijam IDENTIFICAR, RECONHECER ou DEFINIR conceitos. Verbos: defina, identifique, liste, nomeie.",
    "Compreender":"Formule questões que exijam EXPLICAR ou DESCREVER o significado com as próprias palavras. Verbos: explique, descreva, resuma, interprete.",
    "Aplicar":    "Formule questões que exijam USAR o conceito em situação concreta. Verbos: aplique, demonstre, resolva, utilize.",
    "Analisar":   "Formule questões que exijam COMPARAR, DIFERENCIAR ou examinar relações entre conceitos. Verbos: compare, analise, diferencie, examine.",
    "Avaliar":    "Formule questões que exijam JULGAR ou JUSTIFICAR uma afirmação. Verbos: avalie, justifique, defenda, critique.",
    "Criar":      "Formule questões que exijam PROPOR ou ELABORAR algo novo. Verbos: proponha, elabore, formule, construa.",
}

def build_system_prompt(
    nivel_bloom:    str = "Analisar",
    persona:        str = PERSONA,
    formato_questao:str = FORMATO_QUESTAO,
) -> str:
    texto_persona   = obter_persona(persona)
    texto_formato   = obter_formato_instrucoes(formato_questao)
    instrucao_bloom = BLOOM_MAP.get(nivel_bloom, BLOOM_MAP["Analisar"])
    schema          = obter_schema(formato_questao)

    return (
        f"{texto_persona}\n\n"
        f"{'─'*60}\n"
        f"{texto_formato}\n\n"
        f"NÍVEL COGNITIVO (Taxonomia de Bloom): {nivel_bloom}\n"
        f"INSTRUÇÃO DE PROFUNDIDADE: {instrucao_bloom}\n\n"
        f"Siga rigorosamente o schema JSON abaixo — não adicione nem remova campos:\n"
        f"{schema}"
    )


def build_user_prompt(
    num_questoes:   int,
    consulta:       str,
    formato_questao:str = FORMATO_QUESTAO,
    contexto:       str = "",
    exemplos_prof:  str = "",
) -> str:
    bloco_exemplos = ""
    if exemplos_prof.strip():
        bloco_exemplos = (
            "\n\n--- EXEMPLOS FORNECIDOS PELO PROFESSOR ---\n"
            "Use como referência de estilo e nível desejados. "
            "NÃO repita nem parafraseie esses exemplos.\n"
            f"{exemplos_prof.strip()}\n"
            "--- FIM DOS EXEMPLOS ---"
        )

    nome_formato = {
        "multipla_escolha_codigo": "questões com código + 5 alternativas (A–E)",
        "assercao_razao":          "questões no formato asserção-razão (padrão CESPE/FCC)",
        "discursiva_rubrica":      "questões discursivas abertas com rubrica de avaliação",
    }.get(formato_questao, "questões")

    return (
        f"ASSUNTO-ALVO: {consulta.strip()}\n\n"
        f"Gere {num_questoes} {nome_formato} sobre o ASSUNTO-ALVO acima."
        f"{bloco_exemplos}\n\n"
        "Utilize o CONTEXTO RECUPERADO abaixo como única fonte de evidência.\n\n"
        "--- INÍCIO DO CONTEXTO RECUPERADO ---\n"
        f"{contexto.strip()}\n"
        "--- FIM DO CONTEXTO RECUPERADO ---"
    )

def carregar_modelo_embedding() -> SentenceTransformer:
    print("🔍 Carregando modelo de embedding...")
    return SentenceTransformer(NOME_MODELO)


def buscar_contexto(
    consulta:     str,
    nome_arquivo: str,
    modelo:       SentenceTransformer,
    n_chunks:     int = N_CHUNKS,
) -> tuple[str, list]:
    cliente = chromadb.PersistentClient(path=CAMINHO_DB)
    colecao = cliente.get_collection(name=NOME_COLECAO)
    vetor   = modelo.encode(consulta, normalize_embeddings=True).tolist()
    res     = colecao.query(
        query_embeddings=[vetor], n_results=n_chunks,
        where={"source_file": nome_arquivo},
        include=["documents", "metadatas", "distances"],
    )
    partes, paginas = [], []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        pag = meta.get("page_number", "?")
        paginas.append(pag)
        partes.append(f"[Página {pag} | relevância: {1 - dist:.2f}]\n{doc}")
    return "\n\n---\n\n".join(partes), paginas

def _montar_messages(
    num_questoes:   int,
    nivel_bloom:    str,
    consulta:       str,
    contexto:       str      = "",
    persona:        str      = PERSONA,
    formato_questao:str      = FORMATO_QUESTAO,
    exemplos_prof:  str      = "",
) -> list[dict]:
    return [
        {"role": "system", "content": build_system_prompt(nivel_bloom, persona, formato_questao)},
        {"role": "user",   "content": build_user_prompt(num_questoes, consulta, formato_questao, contexto, exemplos_prof)},
    ]


def gerar_via_ollama(**kwargs) -> dict:
    messages = _montar_messages(**kwargs)
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "options": {"temperature": TEMPERATURE, "num_predict": 16384, "num_ctx": 32768},
            "stream": False,
            "messages": messages,
        },
        timeout=600,
    )
    resp.raise_for_status()
    raw = resp.json()["message"]["content"]
    try:
        resultado = _parse_json(raw)
    except json.JSONDecodeError:
        print("⚠️  JSON incompleto — tentando reparo automático...")
        resultado = _reparar_json_via_ollama(raw)

    if "questoes" not in resultado and "erro" not in resultado:
        print(f"⚠️  JSON sem 'questoes' — raw (500 chars):\n{raw[:500]}")

    return resultado


def _reparar_json_via_ollama(raw_quebrado: str) -> dict:
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "options": {"temperature": 0.0, "num_predict": 4096, "num_ctx": 32768},
            "stream": False,
            "messages": [{"role": "user", "content":
                "O JSON abaixo foi cortado. Complete-o fechando todos os objetos e arrays abertos. "
                "Não adicione novas questões. Retorne APENAS o JSON válido.\n\n" + raw_quebrado
            }],
        },
        timeout=300,
    )
    resp.raise_for_status()
    return _parse_json(resp.json()["message"]["content"])


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if "```" in raw:
        for parte in raw.split("```")[1::2]:
            parte = parte.strip()
            if parte.startswith("json"):
                parte = parte[4:].strip()
            if parte.startswith("{"):
                raw = parte
                break
    inicio = raw.find("{")
    if inicio == -1:
        raise json.JSONDecodeError("Nenhum '{' encontrado", raw, 0)
    profundidade = fim = 0
    dentro_string = escape = False
    for i, ch in enumerate(raw[inicio:], start=inicio):
        if escape:            escape = False; continue
        if ch == "\\" and dentro_string: escape = True; continue
        if ch == '"':         dentro_string = not dentro_string; continue
        if dentro_string:     continue
        if ch == "{":         profundidade += 1
        elif ch == "}":
            profundidade -= 1
            if profundidade == 0: fim = i + 1; break
    if not fim:
        raise json.JSONDecodeError("JSON truncado", raw, len(raw))
    return json.loads(raw[inicio:fim])

def _gerar_em_loop(
    num_questoes:   int,
    nivel_bloom:    str,
    consulta:       str,
    contexto:       str,
    persona:        str,
    formato_questao:str,
    exemplos_prof:  str,
) -> dict:
    todas: list[dict] = []
    kwargs = dict(nivel_bloom=nivel_bloom, consulta=consulta, contexto=contexto,
                  persona=persona, formato_questao=formato_questao,
                  exemplos_prof=exemplos_prof)
    for i in range(1, num_questoes + 1):
        print(f"  ⏳ Gerando questão {i}/{num_questoes}...")
        try:
            res = gerar_via_ollama(num_questoes=1, **kwargs)
            qs  = res.get("questoes", [])
            if qs:
                qs[0]["numero"] = i
                todas.append(qs[0])
            else:
                print(f"  ⚠️  Questão {i} vazia — pulando.")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  ⚠️  Erro questão {i}: {e} — pulando.")
    return {"questoes": todas}


def gerar_questoes(
    num_questoes:   int = NUM_QUESTOES,
    nivel_bloom:    str = "Analisar",
    consulta:       str = "",
    contexto:       str = "",
    persona:        str = PERSONA,
    formato_questao:str = FORMATO_QUESTAO,
    exemplos_prof:  str = "",
) -> dict:
    print(f"\n{'═'*60}")
    print(f"  ⚙️  LLM          : Ollama ({OLLAMA_MODEL})")
    print(f"  🎭 Persona      : {persona}")
    print(f"  📐 Formato      : {formato_questao}")
    print(f"  🧠 Bloom        : {nivel_bloom}")
    print(f"  📝 Quantidade   : {num_questoes} questões")
    print(f"  💬 Exemplos     : {'Sim' if exemplos_prof.strip() else 'Não'}")
    if formato_questao in _FORMATOS_LOOP:
        print(f"  🔁 Modo geração : 1 por chamada (formato discursivo)")
    print(f"{'═'*60}\n")

    kwargs = dict(num_questoes=num_questoes, nivel_bloom=nivel_bloom, consulta=consulta,
                  contexto=contexto, persona=persona,
                  formato_questao=formato_questao, exemplos_prof=exemplos_prof)

    if formato_questao in _FORMATOS_LOOP:
        return _gerar_em_loop(**kwargs)
    return gerar_via_ollama(**kwargs)

def _wrap(texto: str, largura: int = 90, prefixo: str = "   ") -> str:
    return textwrap.fill(str(texto), width=largura, initial_indent=prefixo, subsequent_indent=prefixo)


def exibir_questoes(resultado: dict, formato_questao: str = FORMATO_QUESTAO) -> None:
    if "erro" in resultado:
        print(f"⚠️  {resultado['erro']}")
        return
    questoes = resultado.get("questoes", [])
    if not questoes:
        print("⚠️  Nenhuma questão foi retornada.")
        return

    sep = "─" * 60
    print(f"\n{'═'*60}")
    print(f"  {len(questoes)} QUESTÃO(ÕES) — formato: {formato_questao.upper()}")
    print(f"{'═'*60}")

    for q in questoes:
        print(f"\n🔢 Questão {q.get('numero','?')}  |  Bloom: {q.get('nivel_bloom','?')}  |  📄 Página: {q.get('pagina_origem','?')}")
        print(sep)

        if formato_questao == "multipla_escolha_codigo":
            print(f"\n❓ {q.get('enunciado','')}\n")
            for letra, texto in q.get("alternativas", {}).items():
                marcador = "✅" if letra == q.get("resposta_correta") else "  "
                print(f"  {marcador} {letra}) {texto}")
            exp = q.get("explicacao", {})
            if isinstance(exp, dict):
                print(f"\n📖 Fundamentação:\n{_wrap(exp.get('fundamentacao',''))}")
                for k, v in exp.items():
                    if k.startswith("erro_"):
                        print(f"   ✗ Alt. {k[-1].upper()}: {v}")
            else:
                print(f"\n📖 Explicação:\n{_wrap(str(exp))}")

        elif formato_questao == "assercao_razao":
            print(f"\n  ASSERTIVA I:  {q.get('assertiva_I','')}")
            print(f"  ASSERTIVA II: {q.get('assertiva_II','')}\n")
            for letra, texto in q.get("alternativas", {}).items():
                marcador = "✅" if letra == q.get("resposta_correta") else "  "
                print(f"  {marcador} {letra}) {texto}")
            gc = q.get("gabarito_comentado", {})
            if gc:
                print(f"\n📖 Gabarito Comentado:")
                print(f"   Assertiva I  → {gc.get('veredicto_I','')}")
                print(f"   Assertiva II → {gc.get('veredicto_II','')}")
                print(f"   Relação causal: {gc.get('relacao_causal','')}")
                print(f"\n{_wrap(gc.get('justificativa_final',''))}")
                print(f"\n   Armadilha:\n{_wrap(gc.get('armadilha_dos_distratores',''))}")

        elif formato_questao == "discursiva_rubrica":
            cenario = q.get("cenario", "")
            if cenario:
                print("\n📋 Cenário:")
                for linha in cenario.splitlines():
                    print(f"   {linha}")
            print(f"\n✏️  Questão (aberta):\n{_wrap(q.get('questao',''))}")
            pontos = q.get("pontos_obrigatorios", [])
            if pontos:
                print("\n📌 Pontos obrigatórios na resposta:")
                for i, p in enumerate(pontos, 1):
                    print(f"   {i}. {p}")
            if q.get("gabarito_referencia"):
                print(f"\n📖 Gabarito de referência:\n{_wrap(q['gabarito_referencia'])}")
            rubrica = q.get("rubrica", {})
            if rubrica:
                print("\n🎯 Rubrica de avaliação:")
                for criterio, info in rubrica.items():
                    if isinstance(info, dict):
                        print(f"   • {criterio} (peso {info.get('peso','?')}): {info.get('criterio','')}")

        print(f"\n{sep}")


def salvar_json(resultado: dict, caminho: str = CAMINHO_SAIDA) -> None:
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Questões salvas em: {caminho}")


if __name__ == "__main__":
    ARQUIVO_ALVO = "aula3.pdf"

    CONSULTA = (
        "Quais são as regras obrigatórias e as convenções de nomenclatura "
        "para criar identificadores (nomes de variáveis, classes e constantes) em Java?"
    )

    NIVEL_BLOOM        = "Analisar"
    EXEMPLOS_PROFESSOR = ""

    try:
        resultado_final = {}

        modelo_emb        = carregar_modelo_embedding()
        contexto, paginas = buscar_contexto(CONSULTA, ARQUIVO_ALVO, modelo_emb)
        print(f"📚 Contexto recuperado de {len(paginas)} chunks | Páginas: {paginas}")
        resultado_final = gerar_questoes(
            num_questoes=NUM_QUESTOES, nivel_bloom=NIVEL_BLOOM,
            consulta=CONSULTA, contexto=contexto,
            persona=PERSONA,
            formato_questao=FORMATO_QUESTAO, exemplos_prof=EXEMPLOS_PROFESSOR,
        )

        exibir_questoes(resultado_final, formato_questao=FORMATO_QUESTAO)
        salvar_json(resultado_final)

    except requests.exceptions.ConnectionError:
        print("❌ Erro de conexão. Verifique se o Ollama está rodando.")
    except json.JSONDecodeError as e:
        print(f"❌ O modelo não retornou JSON válido: {e}")
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")