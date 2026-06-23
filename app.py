"""
app.py — SonicSearch AI · Servidor Flask
=========================================
Orquesta los dos approaches de búsqueda:
  V1 — Pipeline simple  (Router LLM → Multi-Query FAISS → RRF)
  V2 — Multi-agente     (LangGraph: Planificador → Ejecutor → Evaluador → Refinadores)

Endpoints
---------
  GET  /             → interfaz de usuario (templates/index.html)
  POST /search       → búsqueda; body JSON: { "query": "...", "mode": "v1"|"v2" }
  GET  /health       → estado del motor

Configuración
-------------
  Crea un archivo .env en la raíz del proyecto con:
    GROQ_API_KEY=gsk_...
    LANGSMITH_API_KEY=...   (opcional)
"""

import traceback
from flask import Flask, render_template, request, jsonify
import sonic_engine
from dotenv import load_dotenv
load_dotenv(override=True)

from flask import Flask, render_template, request, jsonify
import sonic_engine

# ──────────────────────────────────────────────────────────────────────────────
# APP
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search():
    body  = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    mode  = (body.get("mode")  or "v1").strip().lower()

    if not query:
        return jsonify({"error": "El campo 'query' es requerido."}), 400

    if mode not in ("v1", "v2"):
        return jsonify({"error": "El campo 'mode' debe ser 'v1' o 'v2'."}), 400

    try:
        if mode == "v1":
            result = sonic_engine.ejecutar_v1(query)
        else:
            result = sonic_engine.ejecutar_v2(query)

        if "error" in result:
            return jsonify(result), 500

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify(sonic_engine.get_status())


# ──────────────────────────────────────────────────────────────────────────────
# ARRANQUE
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Carga índices, modelos y compila el grafo V2 antes de servir peticiones
    sonic_engine.load_resources()
    app.run(debug=True, port=5000)