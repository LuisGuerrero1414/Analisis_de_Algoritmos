from typing import Any, Dict


def recommend_strategy(
    n: int,
    m: int,
    priority: str,
    measured_metrics: Dict[str, Dict[str, Any]],
    memory_limit_kb: float = 1024.0,
) -> Dict[str, Any]:
    """
    Módulo de Agente Basado en Reglas (Obligatorio, determinista, sin IA).
    Toma decisiones fundamentadas exclusivamente en métricas reales medidas por el sistema.
    """
    # Regla R1: Validación de integridad de entrada
    if n <= 0 or m < 0 or priority not in ("optimal", "fast", "low_memory"):
        return {
            "status": "ERROR",
            "strategy": None,
            "explanation": (
                f"Entrada inválida detectada (n={n}, m={m}, priority='{priority}'). "
                "Se requiere n > 0, m >= 0 y prioridad en {'optimal', 'fast', 'low_memory'}."
            ),
        }

    dijkstra_m = measured_metrics.get("dijkstra_v2", {})
    dfs_m = measured_metrics.get("dfs_poda", {})
    greedy_m = measured_metrics.get("voraz", {})

    t_dijkstra = dijkstra_m.get("time_ms")
    mem_dijkstra = dijkstra_m.get("memory_kb")
    opt_dijkstra = dijkstra_m.get("optimality_pct", 100.0)

    t_dfs = dfs_m.get("time_ms")
    mem_dfs = dfs_m.get("memory_kb")

    t_greedy = greedy_m.get("time_ms")
    mem_greedy = greedy_m.get("memory_kb")
    opt_greedy = greedy_m.get("optimality_pct")

    # Regla R2: Instancias muy pequeñas (n <= 10) donde DFS con poda es viable y exacto
    if n <= 10 and t_dfs is not None and t_dfs < 5.0 and priority == "low_memory":
        return {
            "status": "OK",
            "strategy": "DFS con Poda (Branch & Bound)",
            "explanation": (
                f"Para una instancia pequeña de n={n} nodos y m={m} aristas con prioridad de baja memoria, "
                f"DFS con Poda resuelve la ruta exacta en {t_dfs:.4f} ms usando {mem_dfs:.2f} KB "
                f"(complejidad espacial O(n)), evitando la sobrecarga del montículo binario."
            ),
        }

    # Regla R3: Restricción severa de memoria o prioridad de velocidad con tolerancia subóptima
    if (
        priority in ("fast", "low_memory")
        and mem_dijkstra is not None
        and mem_dijkstra > memory_limit_kb
        and t_greedy is not None
    ):
        return {
            "status": "OK",
            "strategy": "Heurística Voraz (Vecino Más Cercano)",
            "explanation": (
                f"Dado que Dijkstra v2 requiere {mem_dijkstra:.2f} KB (superando el límite de "
                f"{memory_limit_kb:.2f} KB), se recomienda la Heurística Voraz que ejecuta en "
                f"{t_greedy:.4f} ms con {mem_greedy:.2f} KB y alcanza {opt_greedy:.2f}% de calidad "
                "respecto al óptimo."
            ),
        }

    # Regla R4: Caso general y escalabilidad con optimalidad garantizada (n > 10 o priority == 'optimal')
    if t_dijkstra is not None:
        return {
            "status": "OK",
            "strategy": "Dijkstra v2 (Min-Heap + Parada Temprana)",
            "explanation": (
                f"Con n={n} nodos, m={m} aristas y prioridad '{priority}', las estrategias exhaustivas "
                f"escalan exponencialmente (O(n!)). Según las mediciones reales del sistema, "
                f"Dijkstra v2 obtiene {opt_dijkstra:.2f}% de optimalidad en {t_dijkstra:.4f} ms "
                f"consumiendo {mem_dijkstra:.2f} KB."
            ),
        }

    return {
        "status": "ERROR",
        "strategy": None,
        "explanation": "No hay métricas reales disponibles para emitir una recomendación fundamentada.",
    }