import html
import json
import os
import re
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from sqlalchemy import (
    Column, Integer, String, Text, DateTime,
    UniqueConstraint, create_engine, func, text,
)
from sqlalchemy.orm import DeclarativeBase, Session

DATABASE_URL=os.getenv("DATABASE_URL", "")

CAMINHO_QUESTOES = os.environ.get("CAMINHO_QUESTOES", "data/tcc_banco_questoes.json")

if DATABASE_URL.startswith("sqlite"):
    os.makedirs("data", exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)

class Base(DeclarativeBase):
    pass

class Avaliador(Base):
    __tablename__ = "avaliadores"
    id        = Column(Integer, primary_key=True, autoincrement=True)
    nome      = Column(String(200), nullable=False)
    email     = Column(String(200), nullable=False, unique=True)
    criado_em = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

_COLUNAS_CRITERIOS = {c["chave"]: Column(String(50)) for c in [
    {"chave": "correcao_tecnica"},
    {"chave": "alinhamento_material"},
    {"chave": "clareza_enunciado"},
    {"chave": "qualidade_alternativas"},
    {"chave": "adequacao_pedagogica"},
    {"chave": "decisao_final"},
]}

class Avaliacao(Base):
    __tablename__ = "avaliacoes"
    __table_args__ = (UniqueConstraint("email_avaliador", "numero_global"),)

    id               = Column(Integer, primary_key=True, autoincrement=True)
    avaliador_id     = Column(Integer)
    email_avaliador  = Column(String(200))
    numero_global    = Column(Integer)
    documento_origem = Column(String(200))
    modelo_llm       = Column(String(100))
    persona          = Column(String(100))
    formato          = Column(String(100))
    nivel_bloom      = Column(String(50))
    pagina_origem    = Column(String(50))
    correcao_tecnica      = Column(String(50))
    alinhamento_material  = Column(String(50))
    clareza_enunciado     = Column(String(50))
    qualidade_alternativas= Column(String(50))
    adequacao_pedagogica  = Column(String(50))
    decisao_final         = Column(String(50))
    feedback_aberto       = Column(Text)
    timestamp             = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"),
                                   onupdate=func.now())


def init_db() -> None:
    """Cria todas as tabelas se ainda não existirem. Funciona em SQLite e PostgreSQL."""
    Base.metadata.create_all(engine)


def upsert_avaliador(nome: str, email: str) -> int:
    with Session(engine) as s:
        obj = s.query(Avaliador).filter_by(email=email).first()
        if obj:
            obj.nome = nome
        else:
            obj = Avaliador(nome=nome, email=email)
            s.add(obj)
        s.commit()
        s.refresh(obj)
        return obj.id


def salvar_avaliacao(linha: dict) -> None:
    """Insere ou atualiza (upsert) a avaliação pelo par (email, numero_global)."""
    with Session(engine) as s:
        obj = s.query(Avaliacao).filter_by(
            email_avaliador=linha["email_avaliador"],
            numero_global=linha["numero_global"],
        ).first()
        if obj:
            for k, v in linha.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
        else:
            obj = Avaliacao(**{k: v for k, v in linha.items() if hasattr(Avaliacao, k)})
            s.add(obj)
        s.commit()


def obter_avaliacao(email: str, numero_global: int):
    with Session(engine) as s:
        obj = s.query(Avaliacao).filter_by(
            email_avaliador=email, numero_global=numero_global
        ).first()
        if obj is None:
            return None
        return {c.name: getattr(obj, c.name) for c in Avaliacao.__table__.columns}


def contar_avaliacoes(email: str) -> int:
    with Session(engine) as s:
        return s.query(func.count(Avaliacao.id)).filter_by(email_avaliador=email).scalar() or 0

CRITERIOS = [
    {
        "chave":   "correcao_tecnica",
        "rotulo":  "1. Correção técnica e gabarito",
        "ajuda":   "A questão está correta em Java? O código compila? O gabarito está certo?",
        "opcoes":  ["Adequado", "Parcial", "Inadequado"],
    },
    {
        "chave":   "clareza_enunciado",
        "rotulo":  "2. Clareza do enunciado",
        "ajuda":   "O enunciado é compreensível, sem ambiguidade e com informações suficientes?",
        "opcoes":  ["Adequado", "Parcial", "Inadequado"],
    },
    {
        "chave":   "qualidade_alternativas",
        "rotulo":  "3. Qualidade das alternativas",
        "ajuda":   "Existe apenas uma correta? Os distratores são plausíveis e não óbvios?",
        "opcoes":  ["Adequado", "Parcial", "Inadequado"],
    },
    {
        "chave":   "adequacao_pedagogica",
        "rotulo":  "4. Adequação pedagógica",
        "ajuda":   "A dificuldade e o nível cognitivo são adequados ao que foi solicitado?",
        "opcoes":  ["Adequado", "Parcial", "Inadequado"],
    },
    {
        "chave":   "decisao_final",
        "rotulo":  "5. Decisão final",
        "ajuda":   "O item poderia ser usado em uma lista/prova?",
        "opcoes":  ["Aprovar", "Rejeitar"],
    },
]


@st.cache_data
def carregar_questoes(caminho: str) -> list:
    if not os.path.exists(caminho):
        st.error(f"Arquivo não encontrado: {caminho}")
        st.stop()
    with open(caminho, "r", encoding="utf-8") as f:
        dados = json.load(f)
    return dados.get("questoes", [])


def email_valido(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", (email or "").strip()))

st.set_page_config(page_title="Avaliação de Questões — TCC", page_icon="📝", layout="centered")

st.markdown("""
<style>
.section-label {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em;
    color: #9CA3AF; font-weight: 700; margin: 1.1rem 0 0.35rem 0;
}
.alt-card {
    display: flex; align-items: flex-start; gap: 0.75rem;
    padding: 0.65rem 1rem; margin-bottom: 0.45rem;
    border: 1px solid rgba(135,135,135,0.2); border-radius: 10px;
    background: rgba(135,135,135,0.04);
}
.alt-letter {
    flex-shrink: 0; width: 28px; height: 28px; border-radius: 50%;
    background: #FF4B4B; color: white; font-weight: 700; font-size: 0.8rem;
    display: flex; align-items: center; justify-content: center; margin-top: 0.05rem;
}
.alt-text { line-height: 1.5; font-size: 0.95rem; padding-top: 0.15rem; }
.assertion-box {
    border-left: 3px solid #FF4B4B; padding: 0.6rem 1rem; margin-bottom: 0.55rem;
    background: rgba(255,75,75,0.05); border-radius: 0 8px 8px 0; line-height: 1.5;
}
.q-counter {
    text-align: center; color: #9CA3AF; font-size: 0.88rem; padding-top: 0.35rem;
}
.criterio-bloco {
    border: 1px solid rgba(135,135,135,0.18); border-radius: 10px;
    padding: 1rem 1.1rem 0.8rem; margin-bottom: 0.9rem;
    background: rgba(135,135,135,0.03);
}
.criterio-titulo {
    font-weight: 600; font-size: 0.97rem; margin-bottom: 0.2rem;
}
.criterio-ajuda {
    font-size: 0.82rem; color: #9CA3AF; margin-bottom: 0.65rem; line-height: 1.4;
}
.prev-eval-banner {
    border: 1px solid rgba(46,160,67,0.35); background: rgba(46,160,67,0.07);
    padding: 0.55rem 1rem; border-radius: 8px; margin-bottom: 0.8rem;
    font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)

init_db()

if "logado" not in st.session_state:
    st.session_state.logado = False
if "email" not in st.session_state:
    st.session_state.email = ""
if "nome" not in st.session_state:
    st.session_state.nome = ""
if "avaliador_id" not in st.session_state:
    st.session_state.avaliador_id = None
if "indice_atual" not in st.session_state:
    st.session_state.indice_atual = 0

if not st.session_state.logado:
    st.title("📝 Avaliação de Questões — TCC")
    st.markdown("Identifique-se para iniciar a avaliação. Seus dados serão usados apenas para registrar suas respostas.")
    st.divider()

    with st.form("login_form"):
        nome_input  = st.text_input("Nome completo", placeholder="Ex: João da Silva")
        email_input = st.text_input("E-mail", placeholder="joao@exemplo.com")
        entrar      = st.form_submit_button("Entrar →", use_container_width=True)

    if entrar:
        if not nome_input.strip():
            st.error("Por favor, informe seu nome.")
        elif not email_valido(email_input):
            st.error("E-mail inválido. Verifique o formato.")
        else:
            aid = upsert_avaliador(nome_input.strip(), email_input.strip().lower())
            st.session_state.logado      = True
            st.session_state.email       = email_input.strip().lower()
            st.session_state.nome        = nome_input.strip()
            st.session_state.avaliador_id = aid
            st.rerun()
    st.stop()

questoes = carregar_questoes(CAMINHO_QUESTOES)
total    = len(questoes)

def _esc(texto) -> str:
    return html.escape(str(texto or ""), quote=False).replace("\n", "<br>")

def label(texto: str) -> None:
    st.markdown(f'<div class="section-label">{_esc(texto)}</div>', unsafe_allow_html=True)

_MARCADORES_CODIGO = [
    "public ", "private ", "protected ", "class ", "void ", "static ",
    "int ", "String ", "boolean ", "double ", "float ", "new ",
    "for(", "for (", "while(", "while (", "if(", "if (", "==", "+=", "return ",
]

def _eh_bloco_codigo(bloco: str) -> bool:
    tem_estrutura = any(c in bloco for c in ["{", "}", ";", "()"])
    pontos = sum(1 for m in _MARCADORES_CODIGO if m in bloco)
    return tem_estrutura and pontos >= 2

def render_enunciado(texto: str, linguagem: str = "java") -> None:
    if not texto:
        return
    blocos = texto.split("\n\n")
    if len(blocos) == 1:
        linhas = texto.splitlines()
        bloco_codigo, bloco_texto = [], []

        def flush_texto():
            if bloco_texto:
                st.markdown("\n".join(bloco_texto))
                bloco_texto.clear()

        def flush_codigo():
            if bloco_codigo:
                st.code("\n".join(bloco_codigo), language=linguagem)
                bloco_codigo.clear()

        for linha in linhas:
            if _eh_bloco_codigo(linha):
                flush_texto()
                bloco_codigo.append(linha)
            else:
                flush_codigo()
                bloco_texto.append(linha)
        flush_texto()
        flush_codigo()
    else:
        for bloco in blocos:
            bloco = bloco.strip()
            if not bloco:
                continue
            if _eh_bloco_codigo(bloco):
                st.code(bloco, language=linguagem)
            else:
                st.markdown(bloco)

def render_alternativas(alternativas: dict) -> None:
    for letra, texto in alternativas.items():
        st.markdown(
            f'<div class="alt-card">'
            f'<span class="alt-letter">{_esc(letra)}</span>'
            f'<span class="alt-text">{_esc(texto)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

def render_multipla_escolha_codigo(q: dict) -> None:
    label("Enunciado")
    render_enunciado(q.get("enunciado", ""))
    st.write("")
    label("Alternativas")
    render_alternativas(q.get("alternativas", {}))


def render_assercao_razao(q: dict) -> None:
    label("Assertiva I")
    st.markdown(f'<div class="assertion-box">{_esc(q.get("assertiva_I",""))}</div>', unsafe_allow_html=True)
    label("Assertiva II")
    st.markdown(f'<div class="assertion-box">{_esc(q.get("assertiva_II",""))}</div>', unsafe_allow_html=True)
    st.write("")
    label("Alternativas")
    render_alternativas(q.get("alternativas", {}))


def render_discursiva_rubrica(q: dict) -> None:
    cenario = q.get("cenario", "").strip()
    if cenario:
        label("Cenário")
        if _eh_bloco_codigo(cenario):
            st.code(cenario, language="java")
        else:
            st.markdown(cenario)
    label("Questão (aberta)")
    st.markdown(q.get("questao", ""))
    pontos = q.get("pontos_obrigatorios", [])
    if pontos:
        with st.expander("📌 Pontos obrigatórios (referência do avaliador)"):
            for i, p in enumerate(pontos, 1):
                st.markdown(f"{i}. {p}")
    rubrica = q.get("rubrica", {})
    if rubrica:
        with st.expander("🎯 Rubrica (referência do avaliador)"):
            for nome, info in rubrica.items():
                if isinstance(info, dict):
                    st.markdown(f"- **{nome}** (peso {info.get('peso','?')}): {info.get('criterio','')}")


def render_gabarito(q: dict, formato: str) -> None:
    if formato == "multipla_escolha_codigo":
        st.markdown(f"**Resposta correta:** {q.get('resposta_correta','?')}")
        exp = q.get("explicacao", {})
        if isinstance(exp, dict):
            st.markdown(f"**Fundamentação:** {exp.get('fundamentacao','')}")
            for k, v in exp.items():
                if k.startswith("erro_"):
                    st.markdown(f"- Alt. {k[-1].upper()}: {v}")
    elif formato == "assercao_razao":
        st.markdown(f"**Resposta correta:** {q.get('resposta_correta','?')}")
        gc = q.get("gabarito_comentado", {})
        if gc:
            st.markdown(f"**Veredito I:** {gc.get('veredicto_I','')}")
            st.markdown(f"**Veredito II:** {gc.get('veredicto_II','')}")
            st.markdown(f"**Justificativa:** {gc.get('justificativa_final','')}")
    elif formato == "discursiva_rubrica":
        st.markdown(q.get("gabarito_referencia", ""))


RENDERIZADORES = {
    "multipla_escolha_codigo": render_multipla_escolha_codigo,
    "assercao_razao":          render_assercao_razao,
    "discursiva_rubrica":      render_discursiva_rubrica,
}

with st.sidebar:
    st.markdown(f"👤 **{st.session_state.nome}**")
    st.caption(st.session_state.email)

    ja_feitas = contar_avaliacoes(st.session_state.email)
    st.metric("Progresso", f"{ja_feitas}/{total}")
    st.progress(ja_feitas / total if total else 0)

    st.divider()
    ind_manual = st.number_input(
        "Ir para questão nº", min_value=1, max_value=total,
        value=st.session_state.indice_atual + 1, step=1,
    )
    if st.button("Ir", use_container_width=True):
        st.session_state.indice_atual = ind_manual - 1
        st.rerun()

    st.divider()
    if st.button("Sair", use_container_width=True):
        for k in ["logado", "email", "nome", "avaliador_id", "indice_atual"]:
            st.session_state.pop(k, None)
        st.rerun()

q       = questoes[st.session_state.indice_atual]
meta    = q.get("metadados_geracao", {})
formato = meta.get("formato", "")
pagina  = q.get("pagina_origem", meta.get("pagina_origem", "—"))

col_prev, col_info, col_next = st.columns([1, 2, 1])
with col_prev:
    if st.button("⬅️ Anterior", disabled=(st.session_state.indice_atual == 0), use_container_width=True):
        st.session_state.indice_atual -= 1
        st.rerun()
with col_info:
    st.markdown(
        f'<div class="q-counter">'
        f'Questão <b>{st.session_state.indice_atual + 1}</b> de {total}'
        f'{"&nbsp;&nbsp;·&nbsp;&nbsp;p. " + str(pagina) if pagina and pagina != "—" else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )
with col_next:
    if st.button("Próxima ➡️", disabled=(st.session_state.indice_atual >= total - 1), use_container_width=True):
        st.session_state.indice_atual += 1
        st.rerun()

st.divider()

renderizador = RENDERIZADORES.get(formato)
if renderizador:
    renderizador(q)
else:
    st.warning(f"Formato desconhecido: '{formato}'")
    st.json(q)

with st.expander("👁️ Ver gabarito / explicação"):
    render_gabarito(q, formato)

st.divider()

st.subheader("Avaliação")

aval_anterior = obter_avaliacao(st.session_state.email, q["numero"])
if aval_anterior:
    st.markdown(
        f'<div class="prev-eval-banner">✅ Você já avaliou esta questão em {aval_anterior["timestamp"]}. '
        f'Enviar novamente irá <b>atualizar</b> sua avaliação.</div>',
        unsafe_allow_html=True,
    )

_TEM_SEGMENTED = hasattr(st, "segmented_control")

with st.form(key=f"form_{q['numero']}"):
    respostas = {}

    for criterio in CRITERIOS:
        chave  = criterio["chave"]
        opcoes = criterio["opcoes"]
        padrao = aval_anterior.get(chave) if aval_anterior else None
        padrao_idx = opcoes.index(padrao) if (padrao and padrao in opcoes) else 0

        st.markdown(
            f'<div class="criterio-bloco">'
            f'<div class="criterio-titulo">{_esc(criterio["rotulo"])}</div>'
            f'<div class="criterio-ajuda">{_esc(criterio["ajuda"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if _TEM_SEGMENTED:
            val = st.segmented_control(
                label=criterio["rotulo"], options=opcoes,
                default=padrao if padrao else opcoes[0],
                key=f"{chave}_{q['numero']}", label_visibility="collapsed",
            )
        else:
            val = st.radio(
                label=criterio["rotulo"], options=opcoes, index=padrao_idx,
                horizontal=True, key=f"{chave}_{q['numero']}", label_visibility="collapsed",
            )

        respostas[chave] = val if val is not None else opcoes[0]
        st.write("")

    feedback_padrao = aval_anterior.get("feedback_aberto", "") if aval_anterior else ""
    feedback = st.text_area(
        "Comentário (opcional)",
        value=feedback_padrao or "",
        placeholder="Erro técnico detectado, ambiguidade, sugestão de melhoria…",
        height=90,
        key=f"feedback_{q['numero']}",
    )

    enviado = st.form_submit_button("✅ Enviar avaliação e ir para a próxima", use_container_width=True)

    if enviado:
        linha = {
            "avaliador_id":    st.session_state.avaliador_id,
            "email_avaliador": st.session_state.email,
            "numero_global":   q["numero"],
            "documento_origem":meta.get("documento_origem", ""),
            "modelo_llm":      meta.get("modelo_llm", ""),
            "persona":         meta.get("persona", ""),
            "formato":         meta.get("formato", ""),
            "nivel_bloom":     q.get("nivel_bloom", meta.get("nivel_bloom", "")),
            "pagina_origem":   str(pagina),
            **respostas,
            "feedback_aberto": feedback.strip(),
        }
        salvar_avaliacao(linha)
        if st.session_state.indice_atual < total - 1:
            st.session_state.indice_atual += 1
        st.rerun()