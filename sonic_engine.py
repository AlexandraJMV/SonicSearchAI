"""
sonic_engine.py — Motor de búsqueda SonicSearch AI
====================================================
Adaptación del notebook de validación (Google Colab) para VS Code.

Expone dos approaches de búsqueda:
  V1 — Pipeline simple:
       Router LLM (sin Pydantic) → Multi-Query FAISS → RRF
  V2 — Sistema multi-agente (LangGraph):
       Planificador → Ejecutor ↔ ToolNode → Evaluador → Refinadores → Presentador

API pública
-----------
    load_resources()        → carga índices FAISS, modelos y compila el grafo V2
    is_ready()              → bool
    get_status()            → dict con info del motor
    ejecutar_v1(query, k)   → lista de canciones (formato normalizado)
    ejecutar_v2(query, k)   → lista de canciones (formato normalizado)
    normalize_results(raw, mode) → lista con schema común para Flask
"""

# ─── Imports estándar + terceros ───────────────────────────────────────────────
import operator
import json
import os
import re
import traceback
import uuid
from typing import TypedDict, List, Annotated, Dict, Any, Optional
from pydantic import BaseModel, Field
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import faiss

# LangChain / LangGraph
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.messages import (
    HumanMessage, SystemMessage, ToolMessage, AIMessage
)
from langchain_core.tools import tool
from langchain_classic.chains import LLMChain          # langchain >= 0.1 (no langchain_classic)

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# Modelos de embedding
from sentence_transformers import SentenceTransformer
from transformers import ClapModel, ClapProcessor

# ─── Configuración ────────────────────────────────────────────────────────────
OUTPUT_DIR  = "./output"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
NOMIC_MODEL = "nomic-ai/nomic-embed-text-v1.5"
CLAP_MODEL  = "laion/clap-htsat-unfused"
RRF_K       = 60
MAX_ITER    = 3   # máximo de rondas evaluador→refinador en V2

# ─── API Keys (desde variables de entorno o .env) ─────────────────────────────
GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# URL del prompt para V1 (el mismo que el notebook descargaba con wget)
_PROMPT_URL = (
    "https://gist.githubusercontent.com/AlexandraJMV/"
    "da3e4b9afaacd9a2a6808967c8ae4966/raw/"
    "cd01fd2ef05e71699ebe40bc6219c489d16909c9/api_prompt.txt"
)

_PROMPT_FALLBACK = """\
You are a music search query router. Given a natural language description of a song,
produce a JSON that captures WHAT to search (lyrics) and HOW it should sound (audio).

Input: {query}

Rules:
- lyric_positive: 1-3 English phrases (15-30 words) about theme/emotion/imagery in the lyrics.
- lyric_negative: include ONLY if the user explicitly wants to exclude a topic.
- clap_positive: 1-3 English descriptions of how the song should SOUND (genre, tempo, instruments).
- clap_negative: include ONLY if the user explicitly excludes a sound type.
- ALL text must be in English.

Your reply MUST end with:

### JSON
{
  "lyric_positive": ["..."],
  "lyric_negative": [],
  "clap_positive": ["..."],
  "clap_negative": []
}
"""

# ─── Estado global (lazy) ─────────────────────────────────────────────────────
_resources:      dict | None  = None
_llms:           dict | None  = None
_langgraph_app                = None   # grafo V2 compilado
_zero_shot_chain              = None   # chain V1
GLOBAL_METADATA: dict         = {}     # song_id → metadata dict

_ready = False
_error: str | None = None


def is_ready() -> bool:
    return _ready


def get_status() -> dict:
    return {
        "ready":          _ready,
        "error":          _error,
        "songs":          len(GLOBAL_METADATA),
        "lyrics_vectors": (_resources["semantic_index"].ntotal
                           if _resources else 0),
        "audio_vectors":  (_resources["clap_index"].ntotal
                           if _resources else 0),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CARGA DE RECURSOS
# ──────────────────────────────────────────────────────────────────────────────

def load_resources() -> None:
    """
    Carga todos los recursos en memoria:
      - Índices FAISS (lírica + audio)
      - Modelos (Nomic + CLAP)
      - DataFrame de canciones
      - LLMs de Groq
      - Chain V1 (zero-shot prompt)
      - Grafo V2 (LangGraph compilado)
      - GLOBAL_METADATA

    Llamar UNA VEZ al arrancar la app. Es idempotente.
    """
    global _resources, _llms, _langgraph_app, _zero_shot_chain
    global GLOBAL_METADATA, _ready, _error

    if _ready:
        return

    # ── Variables de entorno ──────────────────────────────────────────────────
    groq_key = os.getenv("GROQ_API_KEY", GROQ_API_KEY)
    if not groq_key:
        _error = "GROQ_API_KEY no definida. Añádela en .env o como variable de entorno."
        print(f"[ENGINE] ❌ {_error}")
        return

    os.environ["GROQ_API_KEY"] = groq_key

    ls_key = os.getenv("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
    if ls_key:
        os.environ["LANGSMITH_TRACING"]  = "true"
        os.environ["LANGSMITH_API_KEY"]  = ls_key
        os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"
        os.environ["LANGSMITH_PROJECT"]  = "SonicSearchAI"

    try:
        # ── Modelos de embedding ──────────────────────────────────────────────
        print("[ENGINE] Cargando modelo Nomic…")
        embedder = SentenceTransformer(
            NOMIC_MODEL,
            trust_remote_code=True,
            truncate_dim=256,
        )

        print(f"[ENGINE] Cargando modelo CLAP en {DEVICE}…")
        clap_model = ClapModel.from_pretrained(CLAP_MODEL, local_files_only=True).to(DEVICE)
        clap_model.eval()
        clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL, local_files_only=True)

        # ── Índices FAISS ─────────────────────────────────────────────────────
        print("[ENGINE] Cargando índice FAISS de letras…")
        sem_index = faiss.read_index(os.path.join(OUTPUT_DIR, "faiss_lyrics.index"))
        print(f"  → {sem_index.ntotal} vectores")

        print("[ENGINE] Cargando índice FAISS de audio…")
        clap_index = faiss.read_index(os.path.join(OUTPUT_DIR, "faiss_audio.index"))
        print(f"  → {clap_index.ntotal} vectores")

        # ── DataFrame de canciones ────────────────────────────────────────────
        print("[ENGINE] Cargando datos_alineados.csv…")
        df = pd.read_csv(os.path.join(OUTPUT_DIR, "datos_alineados.csv"))
        df["song_id"] = df["song_id"].astype(int)
        df["lyrics_clean"] = df["lyrics"]

        print("[ENGINE] Cargando song_id_map.json…")
        with open(os.path.join(OUTPUT_DIR, "song_id_map.json"), "r") as f:
            song_id_map = json.load(f)

        _resources = {
            "semantic_index":    sem_index,
            "semantic_embedder": embedder,
            "clap_index":        clap_index,
            "clap_model":        clap_model,
            "clap_proc":         clap_proc,
            "df":                df,
            "song_id_map":       song_id_map,
        }

        # ── GLOBAL_METADATA (song_id → dict) ─────────────────────────────────
        GLOBAL_METADATA.update(df.set_index("song_id").to_dict(orient="index"))
        print(f"[ENGINE] {len(GLOBAL_METADATA)} canciones cargadas en GLOBAL_METADATA")

        # ── LLMs ─────────────────────────────────────────────────────────────
        print("[ENGINE] Inicializando LLMs (Groq)…")
        _llms = _init_llms()

        # ── Chain V1 (zero-shot prompt) ───────────────────────────────────────
        _zero_shot_chain = _build_v1_chain(_llms["v1_base"])

        # ── Grafo V2 (LangGraph) ─────────────────────────────────────────────
        print("[ENGINE] Compilando grafo LangGraph V2…")
        _langgraph_app = _build_v2_graph()

        _ready = True
        print("[ENGINE] ✅ Motor listo")

    except Exception as e:
        _error = str(e)
        print(f"[ENGINE] ❌ Error: {e}")
        traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS DE RECURSOS
# ──────────────────────────────────────────────────────────────────────────────

def _get_resources() -> dict:
    if _resources is None:
        raise RuntimeError("Motor no inicializado. Llamar a load_resources() primero.")
    return _resources


# ──────────────────────────────────────────────────────────────────────────────
# FUNCIONES AUXILIARES COMPARTIDAS (V1 + V2)
# ──────────────────────────────────────────────────────────────────────────────

def _call_llm_structured(llm_estructurado, system_prompt: SystemMessage, payload: dict):
    """Llama a un LLM con with_structured_output y retorna el objeto Pydantic."""
    user_msg = HumanMessage(content=json.dumps(payload, ensure_ascii=False))
    return llm_estructurado.invoke([system_prompt, user_msg])


# ── Búsqueda semántica (usada por V1 y por las herramientas de V2) ────────────

def _build_query_vector(
    positive_text: str,
    negative_texts: list,
    embedder,
    target_dim: int = 256,
    alpha: float = 0.5,
) -> np.ndarray:
    vec = embedder.encode(
        positive_text,
        prompt="search_query: ",
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    if negative_texts:
        neg_matrix = embedder.encode(
            negative_texts,
            prompt="search_query: ",
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=len(negative_texts),
        ).astype(np.float32)
        neg_centroid = neg_matrix.mean(axis=0)
        # Restamos solo la proyección del negativo sobre el positivo
        proyeccion = np.dot(neg_centroid, vec) * vec
        vec = vec - alpha * proyeccion

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _multi_query_search_raw(
    lyric_queries: list,
    lyric_negatives: list,
    top_k: int,
    resources: dict,
) -> list:
    embedder    = resources["semantic_embedder"]
    index       = resources["semantic_index"]
    song_id_map = resources["song_id_map"]
    all_raw     = []

    for i, query_text in enumerate(lyric_queries):
        q_vec = _build_query_vector(
            query_text, lyric_negatives, embedder, target_dim=index.d
        )
        scores, indices = index.search(q_vec[np.newaxis, :], top_k)

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            song_id = int(song_id_map.get(str(idx), -1))
            if song_id == -1:
                continue
            all_raw.append({
                "song_id":      song_id,
                "score":        float(score),
                "query_origin": f"lyric_{i + 1}",
            })
    return all_raw


def _reciprocal_rank_fusion(
    all_raw: list,
    k: int = RRF_K,
) -> list:
    """Fusiona resultados multi-query en un ranking único. Devuelve (song_id, rrf_score)[]."""
    by_query: dict = defaultdict(list)
    for item in all_raw:
        by_query[item["query_origin"]].append(item)

    for q in by_query:
        by_query[q].sort(key=lambda x: x["score"], reverse=True)

    rrf_scores: dict = defaultdict(float)
    for ranked_list in by_query.values():
        for rank, item in enumerate(ranked_list, start=1):
            rrf_scores[item["song_id"]] += 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


# ── Búsqueda acústica CLAP ─────────────────────────────────────────────────────

def _embeddings_texto_clap(textos: List[str], modelo_clap, procesador_clap) -> torch.Tensor:
    textos_fmt = [f"This is a song that sounds like {t}" for t in textos]
    entradas = procesador_clap(
        text=textos_fmt, return_tensors="pt", padding=True
    ).to(DEVICE)

    with torch.no_grad():
        salida = modelo_clap.get_text_features(**entradas)
        if torch.is_tensor(salida):
            caracteristicas = salida
        elif hasattr(salida, "text_embeds"):
            caracteristicas = salida.text_embeds
        elif hasattr(salida, "pooler_output"):
            caracteristicas = salida.pooler_output
        else:
            raise TypeError(f"Salida CLAP inesperada: {type(salida)}")

    norma = caracteristicas.norm(dim=-1, keepdim=True)
    return caracteristicas / norma


def _busqueda_acustica_interna(
    positivos: List[str],
    negativos: List[str] = [],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    resources = _get_resources()
    if not positivos:
        return []

    modelo_clap    = resources["clap_model"]
    procesador_clap = resources["clap_proc"]
    indice_audio   = resources["clap_index"]
    mapa_ids       = resources["song_id_map"]

    car_texto = _embeddings_texto_clap(positivos, modelo_clap, procesador_clap)
    centroide = car_texto.mean(dim=0, keepdim=True)

    if negativos:
        car_neg   = _embeddings_texto_clap(negativos, modelo_clap, procesador_clap)
        centroide = centroide - car_neg.mean(dim=0, keepdim=True)

    centroide  = centroide / centroide.norm(dim=-1, keepdim=True)
    vec_query  = centroide.cpu().numpy().astype(np.float32)

    puntajes, indices_faiss = indice_audio.search(vec_query, top_k)

    resultados = []
    for puntaje, idx in zip(puntajes[0], indices_faiss[0]):
        if idx == -1:
            continue
        id_cancion = int(mapa_ids.get(str(idx), -1))
        if id_cancion == -1:
            continue
        resultados.append({"song_id": id_cancion, "score": float(puntaje)})
    return resultados


# ── Búsqueda semántica completa (usada por la herramienta V2) ─────────────────

def _semantic_search(
    positive: List[str],
    negative: List[str],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    resources = _get_resources()
    positive = [q.strip() for q in positive if len(q.strip()) > 5]
    negative = [n.strip() for n in negative if len(n.strip()) > 5]
    if not positive:
        return []

    all_raw = _multi_query_search_raw(
        lyric_queries=positive,
        lyric_negatives=negative,
        top_k=top_k * 3,
        resources=resources,
    )
    fused = _reciprocal_rank_fusion(all_raw)
    return [{"song_id": int(sid), "score": float(sc)} for sid, sc in fused[:top_k]]


# ── Fusión multimodal (usado por V2) ──────────────────────────────────────────

def _fusionar_candidatos_multimodal(
    resultados_sem:  List[Dict[str, Any]],
    resultados_clap: List[Dict[str, Any]],
    excluded_ids:    List[int],
    k: int = RRF_K,
) -> List[Dict[str, Any]]:
    rrf_scores: dict = defaultdict(float)

    for ranked_list in (resultados_sem, resultados_clap):
        ordenada = sorted(ranked_list, key=lambda x: x.get("score", 0.0), reverse=True)
        for rank, item in enumerate(ordenada, start=1):
            sid = int(item.get("song_id", -1))
            if sid == -1 or sid in excluded_ids:
                continue
            rrf_scores[sid] += 1.0 / (k + rank)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"song_id": sid, "score": float(sc)} for sid, sc in fused]


# ──────────────────────────────────────────────────────────────────────────────
# V1 — PIPELINE SIMPLE
# ──────────────────────────────────────────────────────────────────────────────

def parse_router_output(llm_output: str) -> dict:
    """Extrae el JSON del output del router V1."""
    match = re.search(r"### JSON\s*({.*})", llm_output, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        fallback = re.search(r"({.*})", llm_output, re.DOTALL)
        if fallback:
            json_str = fallback.group(1)
        else:
            return {}
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return {}


def _build_v1_chain(llm_base) -> LLMChain:
    """Descarga el prompt de V1 (o usa fallback) y construye la LLMChain."""
    prompt_text = _PROMPT_FALLBACK
    try:
        import requests
        resp = requests.get(_PROMPT_URL, timeout=10)
        if resp.ok:
            prompt_text = resp.text
            print("[V1] Prompt descargado desde Gist.")
        else:
            print(f"[V1] No se pudo descargar el prompt (status {resp.status_code}). Usando fallback.")
    except Exception as e:
        print(f"[V1] Error descargando prompt: {e}. Usando fallback.")

    zero_shot_prompt = PromptTemplate(
        template=prompt_text,
        input_variables=["query"],
    )
    return LLMChain(llm=llm_base, prompt=zero_shot_prompt)


def _v1_reciprocal_rank_fusion_full(
    all_raw: list,
    k: int = RRF_K,
) -> list:
    """RRF completo para V1: devuelve lista de dicts enriquecidos con score y snippet."""
    by_query: dict = defaultdict(list)
    for item in all_raw:
        by_query[item["query_origin"]].append(item)

    for q in by_query:
        by_query[q].sort(key=lambda x: x["score"], reverse=True)

    rrf_scores: dict = defaultdict(float)
    best_meta:  dict = {}

    for ranked_list in by_query.values():
        for rank, item in enumerate(ranked_list, start=1):
            key = item["song_id"]
            rrf_scores[key] += 1.0 / (k + rank)
            if key not in best_meta or item["score"] > best_meta[key]["score"]:
                best_meta[key] = item

    n_queries = len(by_query)
    fused = []
    for key, rrf_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        meta = best_meta[key]
        appearances = sum(
            1 for ranked_list in by_query.values()
            if any(r["song_id"] == key for r in ranked_list)
        )
        fused.append({
            "song_id":        key,
            "rrf_score":      rrf_score,
            "best_cos_score": meta["score"],
            "appearances":    appearances,
            "n_queries":      n_queries,
        })
    return fused


def _v1_multi_query_raw(
    lyric_queries: list,
    lyric_negatives: list,
    top_k: int,
) -> list:
    """Multi-query FAISS sin snippet (formato simplificado para V1)."""
    resources   = _get_resources()
    embedder    = resources["semantic_embedder"]
    index       = resources["semantic_index"]
    song_id_map = resources["song_id_map"]
    all_raw     = []

    for i, query_text in enumerate(lyric_queries):
        q_vec = _build_query_vector(
            query_text, lyric_negatives, embedder, target_dim=index.d
        )
        scores, indices = index.search(q_vec[np.newaxis, :], top_k)
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            song_id = int(song_id_map.get(str(idx), -1))
            if song_id == -1:
                continue
            all_raw.append({
                "song_id":      song_id,
                "score":        float(score),
                "query_origin": f"lyric_{i + 1}",
            })
    return all_raw


def sonic_search_mqr(user_query: str, top_k: int = 5) -> list:
    """
    V1 — Approach simple:
    Router LLM → lyric_positive / lyric_negative → Multi-Query FAISS → RRF.
    Retorna lista de dicts con song_id + scores de RRF.
    """
    if _zero_shot_chain is None:
        raise RuntimeError("Motor no inicializado.")

    print(f"\n{'='*60}")
    print(f"  [V1] QUERY: {user_query[:100]}")
    print(f"{'='*60}")

    result        = _zero_shot_chain.invoke({"query": user_query})
    router_output = result["text"]
    parsed        = parse_router_output(router_output)

    if not parsed:
        print("⚠️  JSON no parseado — usando query original como fallback.")
        lyric_queries   = [user_query]
        lyric_negatives = []
    else:
        lyric_queries   = [q.strip() for q in parsed.get("lyric_positive", []) if len(q.strip()) > 15]
        lyric_negatives = [n.strip() for n in parsed.get("lyric_negative",  []) if len(n.strip()) > 5]
        if not lyric_queries:
            lyric_queries = [user_query]

    print(f"✅ {len(lyric_queries)} lyric_positive vector(s)")
    if lyric_negatives:
        print(f"🚫 {len(lyric_negatives)} lyric_negative concept(s)")

    all_raw = _v1_multi_query_raw(
        lyric_queries=lyric_queries,
        lyric_negatives=lyric_negatives,
        top_k=top_k * 5,
    )

    ranked = _v1_reciprocal_rank_fusion_full(all_raw)
    return ranked[:top_k], {"lyric_positive": lyric_queries, "lyric_negative": lyric_negatives}


# ──────────────────────────────────────────────────────────────────────────────
# V2 — SISTEMA MULTI-AGENTE (LANGGRAPH)
# ──────────────────────────────────────────────────────────────────────────────

# ── Pydantic (output estructurado de los LLMs) ─────────────────────────────────

class PlanificadorOutput(BaseModel):
    sem_pos:  List[str] = Field(description="Vectores de búsqueda positivos (lírica)")
    sem_neg:  List[str] = Field(default=[], description="Vectores líricos negativos")
    audi_pos: List[str] = Field(description="Descriptores acústicos positivos")
    audi_neg: List[str] = Field(default=[], description="Descriptores acústicos negativos")

class SemanticFeedback(BaseModel):
    dimension:   str = Field(description="Dimensión lírica fallida")
    descripcion: str = Field(description="Qué faltó en la letra")

class AudioFeedback(BaseModel):
    dimension:   str = Field(description="Dimensión acústica fallida")
    descripcion: str = Field(description="Qué faltó en el sonido")

class EvaluadorOutput(BaseModel):
    resultado:         str                        = Field(description="suficiente | insuficiente")
    justificacion:     str                        = Field(description="Explicación del veredicto")
    dimension_fallida: str                        = Field(description="ninguna | letra | sonido | ambos")
    semantic_feedback: Optional[SemanticFeedback] = None
    audio_feedback:    Optional[AudioFeedback]    = None

class RefinadorOutput(BaseModel):
    sem_vector:     List[str] = Field(description="Nuevos vectores líricos positivos")
    sem_vector_neg: List[str] = Field(default=[], description="Vectores líricos negativos")

class RefinadorClapOutput(BaseModel):
    vector_audi:     List[str] = Field(description="Nuevos descriptores acústicos positivos")
    vector_audi_neg: List[str] = Field(default=[], description="Descriptores acústicos negativos")

# ── Estado del grafo ───────────────────────────────────────────────────────────

class EstadoRecomendacionMusical(TypedDict):
    query:                str
    messages:             Annotated[list, operator.add]
    candidates:           list
    excluded_ids:         list
    semantic_feedback:    Annotated[list, operator.add]
    audio_feedback:       Annotated[list, operator.add]
    sem_vector:           list
    sem_vector_neg:       list
    vector_audi:          list
    vector_audi_neg:      list
    current_step:         str
    veredicto:            Annotated[list, operator.add]
    estado_recomendacion: str
    executor_messages:    list
    metadata_filters:     dict


# ── Prompts del sistema V2 ────────────────────────────────────────────────────

_PROMPT_PLANIFICADOR = SystemMessage(content="""
Eres el Planificador de búsqueda de SonicSearch AI.
Tu trabajo es convertir el pedido del usuario en vectores en INGLÉS.

- Genera 1-3 vectores positivos (sem_pos): frases cortas (15-30 palabras) en inglés
  que capturen el tema/imágenes/emoción del pedido.
- Genera vectores negativos (sem_neg) SOLO si el usuario pide excluir algo explícitamente.
- audi_pos: 1-3 descripciones de CÓMO DEBE SONAR (género, instrumentos, tempo, vibra).
  Ejemplos: "slow melancholic acoustic guitar", "fast EDM beats with heavy bass".
- audi_neg: 0-2 descripciones de CÓMO NO DEBE SONAR, SOLO si el usuario lo pide explícitamente.
  Si no menciona nada que evitar a nivel sonoro, deja la lista vacía.
""")

_PROMPT_EJECUTOR = SystemMessage(content="""
Eres el Ejecutor de SonicSearch AI.

Tienes tres herramientas disponibles:
1. busqueda_semantica  — busca por significado/temática lírica
2. busqueda_auditiva   — busca por sonido, instrumentación, tempo, vibra
3. busqueda_metadatos  — filtra por artista, género o rango de años

IMPORTANTE: Si el usuario menciona un artista, género, década o rango de años,
DEBES llamar obligatoriamente a busqueda_metadatos.

Recibes vectores ya listos (sem_vector, vector_audi). No inventes vectores nuevos.
Emite uno o varios tool_calls según lo que el pedido requiera.
""")

_PROMPT_EVALUADOR = SystemMessage(content="""
Eres el Juez de SonicSearch AI.
Evalúa DOS dimensiones POR SEPARADO:
- LETRA: si el tema, emoción o imágenes corresponden al pedido.
- SONIDO: usa el género como pista. Si el campo 'genero' dice "género desconocido",
  evalúa solo con la letra y trata el sonido como no evaluable.

Una canción es "suficiente" si ambas dimensiones encajan razonablemente.
Si es "insuficiente", indica en dimension_fallida EXACTAMENTE cuál falló:
  "letra" | "sonido" | "ambos"

NUNCA evalúes año, fecha ni antigüedad — eso ya fue verificado antes.
""")

_PROMPT_REFINADOR_SEMANTICO = SystemMessage(content="""
Eres el Refinador Semántico de SonicSearch AI.
Recibes el pedido original, el feedback del Juez sobre la LETRA, y los vectores anteriores.

REGLAS:
- Todos los vectores en INGLÉS.
- Genera 2-3 vectores sem concisos (5-15 palabras cada uno), cada uno con un ángulo distinto.
- NUNCA abandones la intención central del usuario.
- NUNCA muevas vectores válidos al sem_vector_neg.
- Si un vector anterior falló, reformúlalo con más detalle y ángulo distinto.
""")

_PROMPT_REFINADOR_CLAP = SystemMessage(content="""
Eres el Refinador CLAP de SonicSearch AI.
Recibes el pedido original, el feedback del Juez sobre el SONIDO, y los descriptores anteriores.

REGLAS:
- Todos los descriptores en INGLÉS.
- El catálogo solo tiene 5 géneros: pop, rock, rb, rap, country.
- Genera 1-3 descriptores ricos (género + tempo + instrumentación + vibra).
- NUNCA repitas descriptores que ya fallaron; cámbialos de ángulo.
- vector_audi_neg solo para excluir sonidos que claramente se alejen del pedido.
""")


# ── LLMs (inicializados dentro de _init_llms) ────────────────────────────────

def _init_llms() -> dict:
    v1_base          = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0)
    planificador_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    evaluador_llm    = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    ejecutor_llm     = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    refinador_sem_llm= ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    refinador_clap_llm=ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    return {
        "v1_base":          v1_base,
        "planificador":     planificador_llm.with_structured_output(PlanificadorOutput),
        "evaluador":        evaluador_llm.with_structured_output(EvaluadorOutput),
        "ejecutor_base":    ejecutor_llm,
        "refinador_sem":    refinador_sem_llm.with_structured_output(RefinadorOutput),
        "refinador_clap":   refinador_clap_llm.with_structured_output(RefinadorClapOutput),
    }


# ── Herramientas LangGraph (tools V2) ────────────────────────────────────────

@tool
def busqueda_semantica(
    positive: List[str],
    negative: List[str] = [],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Busca canciones por significado, temática o contenido lírico.
    Úsala cuando el usuario describe el tema o emoción de la letra.
    """
    return _semantic_search(positive, negative, top_k)


@tool
def busqueda_auditiva(
    positivos: List[str],
    negativos: List[str] = [],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Busca canciones por sonido, instrumentación, tempo, género o vibra acústica (modelo CLAP).
    Úsala cuando el usuario describe CÓMO debe sonar la canción.
    """
    return _busqueda_acustica_interna(positivos, negativos, top_k)


@tool
def busqueda_metadatos(
    artista: Optional[str] = None,
    genero: Optional[str] = None,
    anio_min: Optional[int] = None,
    anio_max: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Filtra canciones por restricciones exactas: artista, género o rango de años.
    USAR cuando el usuario mencione artista específico, género, década o rango de años.
    """
    df = _get_resources()["df"].copy()

    if artista:
        df = df[df["artist"].str.contains(artista, case=False, na=False)]
    if genero:
        df = df[df["tag"].str.lower() == genero.lower()]
    if anio_min:
        df = df[df["year"] >= anio_min]
    if anio_max:
        df = df[df["year"] <= anio_max]

    return [{"song_id": int(row["song_id"]), "score": 1.0}
            for _, row in df.iterrows()]


# ── Nodos del grafo ───────────────────────────────────────────────────────────

def _nodo_planificador(state: EstadoRecomendacionMusical) -> dict:
    resultado = _call_llm_structured(
        _llms["planificador"],
        _PROMPT_PLANIFICADOR,
        {"query": state["query"]},
    )
    return {
        "excluded_ids":         [],
        "sem_vector":           resultado.sem_pos,
        "sem_vector_neg":       resultado.sem_neg,
        "vector_audi":          resultado.audi_pos,
        "vector_audi_neg":      resultado.audi_neg,
        "estado_recomendacion": "buscando",
        "executor_messages":    [],
        "current_step":         "planificado",
        "metadata_filters":     {},
    }


def _nodo_ejecutor(state: EstadoRecomendacionMusical) -> dict:
    exec_msgs    = state.get("executor_messages", [])
    excluded_ids = state.get("excluded_ids", [])

    resultados_sem  = None
    resultados_clap = None
    resultados_meta = None

    for msg in reversed(exec_msgs):
        if isinstance(msg, ToolMessage):
            if msg.name == "busqueda_semantica" and resultados_sem is None:
                try:
                    resultados_sem = json.loads(msg.content) if msg.content else []
                except Exception:
                    resultados_sem = []
            elif msg.name == "busqueda_auditiva" and resultados_clap is None:
                try:
                    resultados_clap = json.loads(msg.content) if msg.content else []
                except Exception:
                    resultados_clap = []
            elif msg.name == "busqueda_metadatos" and resultados_meta is None:
                try:
                    resultados_meta = json.loads(msg.content) if msg.content else []
                except Exception:
                    resultados_meta = []
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            break

    filtro_actualizado = state.get("metadata_filters", {}) or {}
    if resultados_meta is not None:
        ids_validos_meta   = {int(r["song_id"]) for r in resultados_meta}
        filtro_actualizado = {"ids_validos": list(ids_validos_meta)}

    if resultados_sem is not None or resultados_clap is not None:
        candidatos = _fusionar_candidatos_multimodal(
            resultados_sem or [],
            resultados_clap or [],
            excluded_ids,
        )
        ids_validos = filtro_actualizado.get("ids_validos")
        if ids_validos:
            ids_validos = set(ids_validos)
            candidatos  = [c for c in candidatos if int(c["song_id"]) in ids_validos]

        return {
            "candidates":           candidatos,
            "estado_recomendacion": "finalizada",
            "current_step":         "ejecutado",
            "metadata_filters":     filtro_actualizado,
        }

    # Sin resultados de similitud aún → invocar LLM para que decida herramientas
    contexto = {
        "query_original":  state.get("query", ""),
        "sem_vector":      state.get("sem_vector", []),
        "sem_vector_neg":  state.get("sem_vector_neg", []),
        "vector_audi":     state.get("vector_audi", []),
        "vector_audi_neg": state.get("vector_audi_neg", []),
    }
    herramientas = [busqueda_semantica, busqueda_auditiva, busqueda_metadatos]
    llm_tools    = _llms["ejecutor_base"].bind_tools(herramientas)
    mensajes     = [_PROMPT_EJECUTOR, *exec_msgs,
                    HumanMessage(content=json.dumps(contexto, ensure_ascii=False))]
    respuesta    = llm_tools.invoke(mensajes)

    return {
        "executor_messages": exec_msgs + [respuesta],
        "messages":          [respuesta],
        "metadata_filters":  filtro_actualizado,
    }


def _nodo_toolNode(state: EstadoRecomendacionMusical) -> dict:
    herramientas = [busqueda_semantica, busqueda_auditiva, busqueda_metadatos]
    _tool_node   = ToolNode(tools=herramientas)
    exec_msgs    = state.get("executor_messages", [])
    ultimo       = exec_msgs[-1] if exec_msgs else None

    if not (isinstance(ultimo, AIMessage) and getattr(ultimo, "tool_calls", None)):
        return {}

    resultado  = _tool_node.invoke({"messages": [ultimo]})
    tool_msgs  = resultado["messages"]
    return {
        "executor_messages": exec_msgs + tool_msgs,
        "messages":          tool_msgs,
    }


def _nodo_evaluador(state: EstadoRecomendacionMusical) -> dict:
    candidatos = state.get("candidates", [])
    top1       = candidatos[0] if candidatos else {}

    top1_info = {}
    if top1.get("song_id") in GLOBAL_METADATA:
        meta      = GLOBAL_METADATA[top1["song_id"]]
        genero_raw = meta.get("tag", "")
        genero     = (str(genero_raw)
                      if genero_raw and str(genero_raw).strip().lower() not in ("", "nan", "none")
                      else "género desconocido")
        top1_info = {
            "song_id": top1["song_id"],
            "title":   meta.get("title", "?"),
            "artist":  meta.get("artist", "?"),
            "genero":  genero,
            "lyrics":  meta.get("lyrics", "No disponible"),
        }

    resultado     = _call_llm_structured(
        _llms["evaluador"], _PROMPT_EVALUADOR,
        {"query": state["query"], "top1": top1_info},
    )
    excluded_ids  = list(state.get("excluded_ids", []))
    if "song_id" in top1:
        excluded_ids.append(top1["song_id"])

    updates = {
        "veredicto":            [{"resultado":        resultado.resultado,
                                  "justificacion":    resultado.justificacion,
                                  "dimension_fallida":resultado.dimension_fallida}],
        "excluded_ids":         excluded_ids,
        "current_step":         "evaluado",
    }
    if resultado.semantic_feedback:
        updates["semantic_feedback"] = [resultado.semantic_feedback.model_dump()]
    if resultado.audio_feedback:
        updates["audio_feedback"]    = [resultado.audio_feedback.model_dump()]
    return updates


def _nodo_refinador_semantico(state: EstadoRecomendacionMusical) -> dict:
    payload   = {
        "query":                        state["query"],
        "feedback":                     state.get("semantic_feedback", [])[-1:],
        "vectores_liricos_anteriores":  state.get("sem_vector", []),
    }
    resultado = _call_llm_structured(_llms["refinador_sem"], _PROMPT_REFINADOR_SEMANTICO, payload)
    return {"sem_vector": resultado.sem_vector, "sem_vector_neg": resultado.sem_vector_neg}


def _nodo_refinador_clap(state: EstadoRecomendacionMusical) -> dict:
    payload   = {
        "query":                     state["query"],
        "feedback":                  state.get("audio_feedback", [])[-1:],
        "vectores_audio_anteriores": state.get("vector_audi", []),
    }
    resultado = _call_llm_structured(_llms["refinador_clap"], _PROMPT_REFINADOR_CLAP, payload)
    return {"vector_audi": resultado.vector_audi, "vector_audi_neg": resultado.vector_audi_neg}


def _nodo_post_refinamiento(state: EstadoRecomendacionMusical) -> dict:
    """Sincronizador fan-in: resetea estado de control tras refinamiento."""
    return {
        "estado_recomendacion": "buscando",
        "executor_messages":    [],
        "current_step":         "refinado",
    }


def _nodo_presentador(state: EstadoRecomendacionMusical) -> dict:
    """Nodo determinista: formatea la recomendación final sin invocar LLM."""
    candidatos = state.get("candidates", [])
    top1       = candidatos[0] if candidatos else {}

    if not (top1.get("song_id") in GLOBAL_METADATA):
        return {"messages": [AIMessage(content="No se encontró ninguna canción.")],
                "current_step": "presentado"}

    meta       = GLOBAL_METADATA[top1["song_id"]]
    genero_raw = meta.get("tag", "")
    genero     = (str(genero_raw)
                  if genero_raw and str(genero_raw).strip().lower() not in ("", "nan", "none")
                  else "desconocido")

    veredictos      = state.get("veredicto", [])
    fue_suficiente  = bool(veredictos) and veredictos[-1].get("resultado") == "suficiente"
    justificacion   = veredictos[-1].get("justificacion", "") if veredictos else ""
    encabezado      = "✅ RECOMENDACIÓN" if fue_suficiente else "⚠️ MEJOR COINCIDENCIA"

    mensaje = (
        f"{encabezado}\n{'='*55}\n"
        f"🎵 {meta.get('title', '?')}\n"
        f"🎤 {meta.get('artist', '?')}\n"
        f"🎸 {genero}  📅 {meta.get('year', '?')}\n"
        f"{'='*55}\n"
        f"Veredicto: {justificacion}\n"
    )

    excluidas    = set(state.get("excluded_ids", []))
    alternativas = []
    for cand in candidatos[1:]:
        sid = cand.get("song_id")
        if sid in excluidas or sid not in GLOBAL_METADATA:
            continue
        alternativas.append(sid)
        if len(alternativas) == 3:
            break

    if alternativas:
        mensaje += "\n🎧 También podrían gustarte:\n"
        for i, sid in enumerate(alternativas, start=2):
            m = GLOBAL_METADATA[sid]
            mensaje += f"   {i}. {m.get('title','?')} — {m.get('artist','?')}\n"

    return {"messages": [AIMessage(content=mensaje)], "current_step": "presentado"}


# ── Routers condicionales ──────────────────────────────────────────────────────

def _router_ejecutor(state: EstadoRecomendacionMusical):
    if state["estado_recomendacion"] == "finalizada":
        return "juzgar"
    exec_msgs = state.get("executor_messages", [])
    if exec_msgs and isinstance(exec_msgs[-1], AIMessage) and getattr(exec_msgs[-1], "tool_calls", None):
        return "usar_herramienta"
    return "juzgar"


def _router_juez(state: EstadoRecomendacionMusical):
    veredicto = state.get("veredicto", [])
    ultimo    = veredicto[-1] if veredicto else {}

    if ultimo.get("resultado") == "suficiente" or len(veredicto) >= MAX_ITER:
        return "aceptado"

    dimension = ultimo.get("dimension_fallida", "ambos")
    if dimension == "letra":
        return "refina_semantico"
    if dimension == "sonido":
        return "refina_clap"
    return ["refina_semantico", "refina_clap"]


# ── Construcción del grafo ─────────────────────────────────────────────────────

def _build_v2_graph():
    grafo = StateGraph(EstadoRecomendacionMusical)

    grafo.add_node("Planificador",              _nodo_planificador)
    grafo.add_node("Ejecutor",                  _nodo_ejecutor)
    grafo.add_node("Ejecutor de Herramientas",  _nodo_toolNode)
    grafo.add_node("Evaluador",                 _nodo_evaluador)
    grafo.add_node("Refinador Semántico",       _nodo_refinador_semantico)
    grafo.add_node("Refinador CLAP",            _nodo_refinador_clap)
    grafo.add_node("Sincronizador Refinamiento",_nodo_post_refinamiento)
    grafo.add_node("Presentador",               _nodo_presentador)

    grafo.add_edge(START, "Planificador")
    grafo.add_edge("Planificador", "Ejecutor")

    grafo.add_conditional_edges(
        "Ejecutor", _router_ejecutor,
        {"usar_herramienta": "Ejecutor de Herramientas", "juzgar": "Evaluador"},
    )
    grafo.add_edge("Ejecutor de Herramientas", "Ejecutor")

    grafo.add_conditional_edges(
        "Evaluador", _router_juez,
        {"refina_semantico": "Refinador Semántico",
         "refina_clap":      "Refinador CLAP",
         "aceptado":         "Presentador"},
    )

    grafo.add_edge("Refinador Semántico", "Sincronizador Refinamiento")
    grafo.add_edge("Refinador CLAP",      "Sincronizador Refinamiento")
    grafo.add_edge("Sincronizador Refinamiento", "Ejecutor")
    grafo.add_edge("Presentador", END)

    banco_memoria = MemorySaver()
    return grafo.compile(checkpointer=banco_memoria)


# ──────────────────────────────────────────────────────────────────────────────
# API PÚBLICA: ejecutar_v1 / ejecutar_v2
# ──────────────────────────────────────────────────────────────────────────────

def ejecutar_v1(query: str, top_k: int = 5) -> dict:
    """
    Corre el approach V1 y devuelve el resultado normalizado para Flask.
    """
    if not _ready:
        return {"error": f"Motor no listo: {_error}"}
    try:
        raw, plan_meta = sonic_search_mqr(query, top_k=top_k)
        results = _normalize_v1(raw, top_k)
        return {
            "query":        query,
            "mode":         "v1",
            "plan":         plan_meta,
            "results":      results,
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


def ejecutar_v2(query: str, top_k: int = 5) -> dict:
    """
    Corre el approach V2 (LangGraph multiagente) y devuelve el resultado normalizado.
    """
    if not _ready:
        return {"error": f"Motor no listo: {_error}"}
    try:
        thread_id = f"search_{uuid.uuid4().hex[:8]}"
        input_inicial = {
            "query":                query,
            "messages":             [],
            "candidates":           [],
            "excluded_ids":         [],
            "semantic_feedback":    [],
            "audio_feedback":       [],
            "sem_vector":           [],
            "sem_vector_neg":       [],
            "vector_audi":          [],
            "vector_audi_neg":      [],
            "current_step":         "inicio",
            "veredicto":            [],
            "estado_recomendacion": "iniciada",
            "executor_messages":    [],
            "metadata_filters":     {},
        }
        config = {"configurable": {"thread_id": thread_id}}

        for _ in _langgraph_app.stream(input_inicial, config=config, stream_mode="updates"):
            pass

        estado_final = _langgraph_app.get_state(config).values
        candidatos   = estado_final.get("candidates", [])
        veredictos   = estado_final.get("veredicto", [])
        plan_meta    = {
            "sem_vector":    estado_final.get("sem_vector", []),
            "vector_audi":   estado_final.get("vector_audi", []),
            "iteraciones":   len(veredictos),
            "veredicto_final": veredictos[-1] if veredictos else None,
        }

        # Mensaje formateado del nodo Presentador (último AIMessage del estado).
        presentador_msg = None
        for msg in reversed(estado_final.get("messages", [])):
            if isinstance(msg, AIMessage) and getattr(msg, "content", "").strip():
                presentador_msg = msg.content
                break

        results = _normalize_v2(candidatos[:top_k])
        return {
            "query":        query,
            "mode":         "v2",
            "plan":         plan_meta,
            "presentador":  presentador_msg,
            "results":      results,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# ──────────────────────────────────────────────────────────────────────────────
# NORMALIZACIÓN DE RESULTADOS (schema común para la UI)
# ──────────────────────────────────────────────────────────────────────────────

def _lookup_meta(song_id: int) -> dict:
    """Recupera metadatos de GLOBAL_METADATA por song_id."""
    return GLOBAL_METADATA.get(int(song_id), {})


def _normalize_v1(raw: list, top_k: int = 5) -> list:
    results = []
    for item in raw[:top_k]:
        song_id = int(item["song_id"])
        meta    = _lookup_meta(song_id)
        score   = float(item.get("rrf_score", 0.0))
        results.append({
            "song_id":   song_id,
            "title":     meta.get("title",  item.get("title",  "—")),
            "artist":    meta.get("artist", item.get("artist", "—")),
            "tag":       str(meta.get("tag",  "—")),
            "year":      str(meta.get("year", "—")),
            "score":     round(score, 6),
            "score_pct": round(min(score * 500, 100), 1),   # RRF ~0-0.2 → escala visual
            "cos_score": round(float(item.get("best_cos_score", 0.0)), 4),
            "appearances": item.get("appearances", "—"),
        })
    return results


def _normalize_v2(raw: list) -> list:
    results = []
    for i, item in enumerate(raw):
        song_id = int(item["song_id"])
        meta    = _lookup_meta(song_id)
        score   = float(item.get("score", 0.0))
        results.append({
            "song_id":   song_id,
            "title":     meta.get("title",  "—"),
            "artist":    meta.get("artist", "—"),
            "tag":       str(meta.get("tag",  "—")),
            "year":      str(meta.get("year", "—")),
            "score":     round(score, 6),
            "score_pct": round(min(score * 500, 100), 1),
        })
    return results