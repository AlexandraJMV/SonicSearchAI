"""
debug_console.py — Debug de consola para SonicSearch AI (solo V2)
==================================================================
Reproduce la traza completa del grafo LangGraph nodo por nodo, igual que
en el notebook de Colab: bloques ┌─ NODO ─┐, tool calls, veredictos y la
recomendación final del Presentador.

NO modifica sonic_engine.py: intercepta el stream del grafo desde fuera y
parchea las tools en runtime para recuperar los logs internos de búsqueda.

Uso:
    python debug_console.py
    python debug_console.py "song about a brain of small proportions that is leaving me behind, after year 2000"

Requiere un .env con GROQ_API_KEY (y opcional LANGSMITH_API_KEY).
"""

import sys
import json
import uuid

from dotenv import load_dotenv
load_dotenv(override=True)

import sonic_engine


# ──────────────────────────────────────────────────────────────────────
# Helpers de formato (estilo notebook)
# ──────────────────────────────────────────────────────────────────────

ANCHO = 60


def _short(valor, limite=95):
    """Convierte un valor a string corto de una sola línea para el panel del nodo."""
    s = repr(valor)
    return s if len(s) <= limite else s[:limite] + " …"


def imprimir_nodo(nombre: str, updates: dict) -> None:
    """Imprime el panel ┌─ NODO ─┐ con las claves que el nodo actualizó."""
    print(f"\n┌─ NODO: {nombre}")
    for clave, valor in updates.items():
        # messages/executor_messages son ruidosos; los resumimos
        if clave in ("messages", "executor_messages"):
            print(f"│   state['{clave}']  ←  {_resumir_mensajes(valor)}")
        else:
            print(f"│   state['{clave}']  ←  {_short(valor)}")
    print("└" + "─" * 50)


def _resumir_mensajes(msgs) -> str:
    """Resume una lista de mensajes LangChain a algo legible."""
    if not isinstance(msgs, list):
        return _short(msgs)
    partes = []
    for m in msgs:
        tipo = type(m).__name__
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            tcs = ", ".join(
                f"{tc['name']}(+{len(tc.get('args', {}))} args)" for tc in tool_calls
            )
            partes.append(f"<{tipo}: {tcs}>")
        elif tipo == "ToolMessage":
            nombre = getattr(m, "name", "?")
            cont = str(getattr(m, "content", ""))[:60]
            partes.append(f"<ToolMessage {nombre}: {cont}…>")
        else:
            cont = str(getattr(m, "content", ""))[:50]
            partes.append(f"<{tipo}: {cont}…>")
    return "[" + ", ".join(partes) + "]"


def imprimir_tool_calls(updates: dict) -> None:
    """Si el nodo Ejecutor emitió tool_calls, los imprime en bloque."""
    msgs = updates.get("messages") or updates.get("executor_messages") or []
    if not isinstance(msgs, list):
        return
    for m in msgs:
        tool_calls = getattr(m, "tool_calls", None)
        if not tool_calls:
            continue
        print("\n=== TOOL CALLS GENERADOS ===")
        for tc in tool_calls:
            print(f"Tool: {tc['name']}")
            print(f"Args: {tc.get('args', {})}")
            print("------------------")


# ──────────────────────────────────────────────────────────────────────
# Parche de tools: recupera los logs internos de búsqueda
# (los [TOOL ...], === TOOL METADATOS ===, etc. que vivían dentro de las funciones)
# ──────────────────────────────────────────────────────────────────────

def _parchear_tools_con_logs():
    """
    Envuelve las funciones internas de búsqueda de sonic_engine para imprimir
    los mismos logs que mostraba el notebook, sin editar el archivo del motor.
    """
    _orig_sem  = sonic_engine._semantic_search
    _orig_clap = sonic_engine._busqueda_acustica_interna

    def _sem_log(positive, negative, top_k=10):
        print(f"  [TOOL busqueda_semantica] {len(positive)} positivas, "
              f"{len(negative)} negativas, top_k={top_k}")
        res = _orig_sem(positive, negative, top_k)
        print(f"  [TOOL busqueda_semantica] → {len(res)} candidatos tras RRF")
        return res

    def _clap_log(positivos, negativos=[], top_k=10):
        print(f"  [TOOL busqueda_auditiva] Lanzando búsqueda de {len(positivos)} "
              f"descriptores de audio ({len(negativos)} negativos), top_k={top_k}")
        print(f"  [LOGICA INTERNA] Procesando {len(positivos)} vectores acústicos "
              f"({len(negativos)} negativos)...")
        return _orig_clap(positivos, negativos, top_k)

    sonic_engine._semantic_search = _sem_log
    sonic_engine._busqueda_acustica_interna = _clap_log


# ──────────────────────────────────────────────────────────────────────
# Ejecución V2 con traza completa
# ──────────────────────────────────────────────────────────────────────

def ejecutar_v2_debug(query: str, top_k: int = 5) -> None:
    """Replica ejecutar_v2 pero imprimiendo cada update del stream."""
    app = sonic_engine._langgraph_app
    if app is None:
        print("[FATAL] El grafo V2 no está compilado. ¿Llamaste a load_resources()?")
        return

    print("🎵 Iniciando recomendación musical...\n")
    print(f"Petición: {query}")
    print("=" * ANCHO)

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
    config = {"configurable": {"thread_id": f"debug_{uuid.uuid4().hex[:8]}"}}

    # stream_mode="updates" emite {nombre_nodo: {claves_actualizadas}} por paso
    for evento in app.stream(input_inicial, config=config, stream_mode="updates"):
        for nombre_nodo, updates in evento.items():
            imprimir_nodo(nombre_nodo, updates)
            if nombre_nodo == "Ejecutor":
                imprimir_tool_calls(updates)

    # ── Resultado final desde el estado ───────────────────────────────
    estado = app.get_state(config).values
    print("\n" + "=" * ANCHO)
    print("=== RESULTADO FINAL ===\n")
    msgs = estado.get("messages", [])
    if msgs:
        # El último AIMessage es el del Presentador (ya formateado)
        print(msgs[-1].content)
    else:
        print("(sin mensaje del Presentador)")


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    args  = sys.argv[1:]
    query = args[0] if args else (
        "song about a brain of small proportions that is leaving me behind ,quiero con melodia alegre, after year 2000"
    )

    print("Cargando recursos (índices FAISS, modelos, grafo V2)…\n")
    sonic_engine.load_resources()

    if not sonic_engine.is_ready():
        print(f"[FATAL] Motor no listo: {sonic_engine.get_status()}")
        sys.exit(1)

    _parchear_tools_con_logs()
    ejecutar_v2_debug(query)


if __name__ == "__main__":
    main()