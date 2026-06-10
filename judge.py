"""
judge.py — SonicSearch AI · Auditor de Restricciones
=====================================================
LLM único con autonomía para decidir si usa la herramienta exclude_song.

Flujo (bucle ReAct):
    Mensaje inicial (system + human con query, vectores, letra)
        → LLM con exclude_song disponible (tool_choice="auto")
        → Si tool_calls → ejecutar → ToolMessage → LLM confirma  (RECHAZADA)
        → Si no tool_calls → texto "APPROVED" / "REJECTED: ..."   (APROBADA)
"""

import os
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")


# ──────────────────────────────────────────────────────────────────────────────
# EXCLUSION POOL
# ──────────────────────────────────────────────────────────────────────────────

class ExclusionPool:
    def __init__(self, total_candidates: int):
        self.excluded: set[int] = set()
        self.total_candidates   = total_candidates
        self.log: list[dict]    = []

    def exclude(self, song_id: int, reason: str) -> int:
        self.excluded.add(song_id)
        self.log.append({"song_id": song_id, "reason": reason})
        return max(0, self.total_candidates - len(self.excluded))

    @property
    def excluded_ids(self) -> set[int]:
        return self.excluded


# ──────────────────────────────────────────────────────────────────────────────
# TOOL
# ──────────────────────────────────────────────────────────────────────────────

_active_pool: ExclusionPool | None = None


tools = [
    {
        "type": "function",
        "name": "exclude_song",
        "description": "Excluye una canción del pool de candidatos de búsqueda. Llama a esta herramienta SOLO cuando decidas rechazar una canción.",
        "parameters": {
            "type": "object",
            "properties": {
                "song_id": {
                    "type": "string",
                    "description": "ID numérico de la canción rechazada.",
                },
                "reason": {
                    "type": "string",
                    "description": "Razón concisa de la exclusión (en inglés, máx. 15 palabras).",
                },
            },
            "required": ["song_id", "reason"],
        },
    }
]

input_list = {
    
}

@tool
def exclude_song(song_id: str, reason: str) -> dict:
    """
    Excluye una canción del pool de candidatos de búsqueda.
    Llama a esta herramienta SOLO cuando decidas rechazar una canción.

    Args:
        song_id: ID numérico de la canción rechazada.
        reason:  Razón concisa de la exclusión (en inglés, máx. 15 palabras).
    """
    global _active_pool
    sid = int(song_id)
    if _active_pool is None:
        return {"error": "No hay pool activo", "excluded_song_id": sid}
    remaining = _active_pool.exclude(sid, reason)
    result = {
        "excluded_song_id":     sid,
        "remaining_candidates": remaining,
        "total_excluded":       len(_active_pool.excluded),
    }
    print(f"[EXCLUDE TOOL] song_id={sid} excluido. Quedan {remaining} candidatos.")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ──────────────────────────────────────────────────────────────────────────────

VERDICT_SYSTEM_PROMPT = """\
You are SonicSearch AI's constraint auditor.
Your job: decide whether a candidate song lyric matches the user's intent.

RULES:
- APPROVE if the lyric reflects the positive concepts AND does not violate the negative ones.
- REJECT if the lyric clearly treats a forbidden topic OR misses the positive concepts entirely.
- Be strict with negatives: a single clear violation is enough to reject.
- Be reasonable with positives: the concept must be present, not the exact words.

HOW TO ACT:
- If you REJECT: call the `exclude_song` tool with the song_id and a concise reason in English.
- If you APPROVE: reply with exactly the word APPROVED and nothing else.

Do NOT explain your reasoning before calling the tool.
Do NOT produce JSON manually.
"""

## Explicitar JSON con parámetros para el tool calll



VERDICT_HUMAN_TEMPLATE = """\
QUERY: {query}

SEARCH VECTORS:
  lyric_positive: {lyric_positive}
  lyric_negative: {lyric_negative}

SONG ID: {song_id}

LYRICS (first 3000 chars):
{lyrics}
"""


# ──────────────────────────────────────────────────────────────────────────────
# SINGLETON — único LLM con herramienta en modo auto
# ──────────────────────────────────────────────────────────────────────────────

_judge_llm = None


def _get_judge_llm():
    """
    LLM único con exclude_song disponible en modo auto.
    El modelo decide por sí mismo si invocarla o no.
    """
    global _judge_llm
    if _judge_llm is None:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise EnvironmentError("GROQ_API_KEY no encontrada.")
        base = ChatGroq(
            model=GROQ_MODEL,
            api_key=groq_api_key,
            temperature=0,
            max_tokens=256,
        )
        # tool_choice no se especifica → "auto": el LLM decide
        _judge_llm = base.bind_tools([exclude_song])
        print(f"[JUDGE] ✅ LLM autónomo con tools listo — {GROQ_MODEL}")
    return _judge_llm


# ──────────────────────────────────────────────────────────────────────────────
# INTERFAZ PÚBLICA
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_song(
    query: str,
    lyrics: str,
    lyric_positive: list[str],
    lyric_negative: list[str],
    song_id: int,
    song_title: str,
    pool: ExclusionPool,
) -> dict:
    """
    Evalúa autónomamente si la letra cumple con la intención del usuario.

    Bucle ReAct de una sola vuelta:
        1. Llamada inicial → el LLM decide aprobar o rechazar.
        2a. APROBADA  → sin tool_calls → devuelve approved=True.
        2b. RECHAZADA → tool_calls presentes → ejecutamos exclude_song en Python
                        → ToolMessage con resultado → LLM emite confirmación final.
    """
    global _active_pool
    _active_pool = pool

    llm = _get_judge_llm()

    # ── 1. Llamada inicial ────────────────────────────────────────────────────
    messages: list = [
        SystemMessage(content=VERDICT_SYSTEM_PROMPT),
        HumanMessage(content=VERDICT_HUMAN_TEMPLATE.format(
            query=query,
            song_id=song_id,
            lyrics=lyrics[:3000],
            lyric_positive=json.dumps(lyric_positive, ensure_ascii=False),
            lyric_negative=json.dumps(lyric_negative, ensure_ascii=False)
                           if lyric_negative else "[]",
        )),
    ]

    try:
        response: AIMessage = llm.invoke(messages)
    except Exception as e:
        print(f"[JUDGE] ⚠ Error en llamada inicial: {e}. Aprobando por defecto.")
        return {"approved": True, "reason": f"Error LLM: {e}"}

    # ── 2a. Sin tool_calls → APROBADA ─────────────────────────────────────────
    if not response.tool_calls:
        reason = (response.content or "APPROVED").strip()
        approved = reason.upper().startswith("APPROVED")
        print(f"[JUDGE] {'✅ APROBADA' if approved else '⚠ TEXTO SIN TOOL (aprobando)'}: {reason}")
        return {"approved": True, "reason": reason}

    # ── 2b. Con tool_calls → RECHAZADA: ejecutar herramienta ──────────────────
    messages.append(response)           # AIMessage con tool_calls al historial

    for tc in response.tool_calls:
        args = tc.get("args", {})
        tid  = tc.get("id", "")

        print(f"[JUDGE] 🔧 LLM invocó exclude_song — args: {args}")

        try:
            tool_result = exclude_song.invoke({
                "song_id": str(args.get("song_id", song_id)),
                "reason":  args.get("reason", "Does not match search intent"),
            })
        except Exception as e:
            tool_result = {"error": str(e), "excluded_song_id": song_id}
            pool.exclude(song_id, str(e))

        messages.append(ToolMessage(
            content=json.dumps(tool_result),
            tool_call_id=tid,
        ))

    # ── 3. Confirmación final del LLM ─────────────────────────────────────────
    try:
        confirmation: AIMessage = llm.invoke(messages)
        final_reason = confirmation.content or "Rejected by auditor"
    except Exception as e:
        print(f"[JUDGE] ⚠ Error en confirmación: {e}.")
        final_reason = args.get("reason", "Rejected by auditor")

    reason_out = args.get("reason", "Does not match search intent")
    print(f"[JUDGE] ❌ RECHAZADA: {reason_out}")
    print(f"[JUDGE] Confirmación LLM: {final_reason}")
    return {"approved": False, "reason": reason_out}


# ──────────────────────────────────────────────────────────────────────────────
# TEST RÁPIDO
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Test directo de judge.py")
    print("=" * 60)

    test_pool = ExclusionPool(total_candidates=10)

    result = evaluate_song(
        query="canciones tristes pero sin amor romántico",
        lyrics="I sit alone in the dark, tears fall like rain. "
               "My heart is broken since you left me, baby I miss your love.",
        lyric_positive=["sadness, loneliness, feeling empty and hopeless"],
        lyric_negative=["romantic love, heartbreak and longing for a person"],
        song_id=42,
        song_title="Dark Rain",
        pool=test_pool,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nPool excluidos: {test_pool.excluded}")
    print(f"Pool log: {test_pool.log}")