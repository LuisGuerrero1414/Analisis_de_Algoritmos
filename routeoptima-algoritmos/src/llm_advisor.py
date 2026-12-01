import json
from typing import Any, Dict
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma2:2b"


def enrich_with_ollama(
    rule_decision: Dict[str, Any],
    instance_info: Dict[str, Any],
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """
    Módulo de IA Generativa (Opcional / Crédito Extra +5%).
    Recibe la decisión YA tomada por el agente basado en reglas y genera una
    explicación ejecutiva en lenguaje natural mediante Ollama (gemma2:2b).
    Incluye modo fallback sin conexión para garantizar disponibilidad del 100%.
    """
    if rule_decision.get("status") != "OK":
        return {
            "mode": "RULE_AGENT_ONLY",
            "model": MODEL_NAME,
            "final_strategy": None,
            "narrative": rule_decision.get("explanation"),
        }

    prompt = (
        "Eres un asistente técnico de análisis de algoritmos. A partir del siguiente JSON con "
        "métricas reales medidas por nuestro sistema y la decisión ya tomada por el agente determinista, "
        "redacta un párrafo breve (máximo 4 líneas) en español claro explicando por qué esa estrategia "
        "es la mejor elección técnica. NO cambies la estrategia elegida ni inventes números.\n\n"
        f"Datos del sistema:\n{json.dumps({'instancia': instance_info, 'decision_reglas': rule_decision}, ensure_ascii=False)}"
    )

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=timeout_sec,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "mode": "OLLAMA_LOCAL_ONLINE",
            "model": MODEL_NAME,
            "license": "Gemma Terms of Use (Google)",
            "final_strategy": rule_decision["strategy"],
            "deterministic_explanation": rule_decision["explanation"],
            "llm_narrative": data.get("response", "").strip(),
        }
    except Exception as exc:
        # Modo sin conexión / Fallback obligatorio según especificación
        return {
            "mode": "OFFLINE_FALLBACK",
            "model": MODEL_NAME,
            "fallback_reason": str(exc),
            "final_strategy": rule_decision["strategy"],
            "narrative": rule_decision["explanation"],
        }