import json
from algorithms import dfs_branch_and_bound, dijkstra_v2_heap, greedy_nearest_neighbor
from benchmark import measure_single_run
from graph import generate_connected_sparse_graph
from llm_advisor import enrich_with_ollama
from rule_agent import recommend_strategy


def evaluate_instance(n: int, priority: str, memory_limit_kb: float = 1024.0, use_ollama: bool = True):
    print("=================================================================")
    print(f"ESCENARIO: n={n}, prioridad='{priority}', limite_memoria={memory_limit_kb} KB")

    if n <= 0:
        decision = recommend_strategy(n=n, m=-1, priority=priority, measured_metrics={})
        print(f"Decisión del Agente: {decision['strategy']} [ESTADO: {decision['status']}]")
        print(f"Explicación: {decision['explanation']}\n")
        return

    graph, m = generate_connected_sparse_graph(n=n, avg_degree=4.5, seed=42)
    start, goal = 0, n - 1
    metrics = {}

    # Medición real en vivo de Dijkstra v2
    t_d2, mem_d2, (cost_d2, _, _) = measure_single_run(dijkstra_v2_heap, graph, start, goal)
    metrics["dijkstra_v2"] = {
        "time_ms": t_d2,
        "memory_kb": mem_d2,
        "optimality_pct": 100.0,
    }

    # Medición real en vivo de Voraz
    t_g, mem_g, (cost_g, _) = measure_single_run(greedy_nearest_neighbor, graph, start, goal)
    opt_g = (cost_d2 / cost_g) * 100.0 if cost_g > 0 and cost_g != float("inf") else 0.0
    metrics["voraz"] = {
        "time_ms": t_g,
        "memory_kb": mem_g,
        "optimality_pct": opt_g,
    }

    # Medición real en vivo de DFS con Poda solo si n <= 15
    if n <= 15:
        t_dfs, mem_dfs, _ = measure_single_run(dfs_branch_and_bound, graph, start, goal, 5.0)
        metrics["dfs_poda"] = {
            "time_ms": t_dfs,
            "memory_kb": mem_dfs,
            "optimality_pct": 100.0,
        }

    decision = recommend_strategy(
        n=n,
        m=m,
        priority=priority,
        measured_metrics=metrics,
        memory_limit_kb=memory_limit_kb,
    )

    print(f"Decisión del Agente: {decision['strategy']} [ESTADO: {decision['status']}]")
    print(f"Explicación Determinista: {decision['explanation']}")

    if use_ollama:
        llm_out = enrich_with_ollama(
            rule_decision=decision,
            instance_info={"n": n, "m": m, "priority": priority},
        )
        print(f"\n[Módulo IA Extra - Modo: {llm_out['mode']} | Modelo: {llm_out['model']}]")
        texto_llm = llm_out.get("llm_narrative") or llm_out.get("narrative")
        print(f"Narrativa LLM: {texto_llm}")
    print()


if __name__ == "__main__":
    # 1. Caso Normal (n=100)
    evaluate_instance(n=100, priority="optimal", use_ollama=True)

    # 2. Caso Límite (n=1000)
    evaluate_instance(n=1000, priority="optimal", use_ollama=True)

    # 3. Caso Límite por Memoria Restringida (n=1000, limite 20 KB)
    evaluate_instance(n=1000, priority="low_memory", memory_limit_kb=20.0, use_ollama=False)

    # 4. Entrada Inválida (n=-5)
    evaluate_instance(n=-5, priority="optimal", use_ollama=False)