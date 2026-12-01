import argparse
import csv
import math
import os
import platform
import statistics
import time
import tracemalloc
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
from codecarbon import EmissionsTracker

from algorithms import (
    TimeoutException,
    brute_force_route,
    dfs_branch_and_bound,
    dijkstra_v1_linear,
    dijkstra_v2_heap,
    greedy_nearest_neighbor,
)
from graph import generate_connected_sparse_graph

RESULTS_DIR = "results"


def measure_single_run(func: Callable, *args) -> Tuple[float, float, Tuple]:
    """Mide tiempo (ms) con perf_counter y pico de memoria (KB) con tracemalloc."""
    tracemalloc.start()
    t0 = time.perf_counter()
    output = func(*args)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed_ms, peak_bytes / 1024.0, output


def run_benchmark_suite(sizes: List[int], repetitions: int = 10, seed: int = 42):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    optimization_rows = []
    carbon_rows = []

    print("=== INFORMACIÓN DE HARDWARE ===")
    print(f"Sistema Operativo: {platform.system()} {platform.release()}")
    print(f"Procesador: {platform.processor()}")
    print(f"Arquitectura: {platform.machine()} | Python: {platform.python_version()}\n")

    for n in sizes:
        graph, m = generate_connected_sparse_graph(n=n, avg_degree=4.5, seed=seed)
        start, goal = 0, n - 1
        print(f"--- Evaluando tamaño n={n}, m={m} ---")

        # 1. Referencia óptima: Dijkstra v2 (Min-Heap)
        d2_times, d2_mems = [], []
        opt_cost, opt_path, extracted_v2 = math.inf, [], 0
        for _ in range(repetitions):
            t_ms, mem_kb, (cost, path, ext) = measure_single_run(dijkstra_v2_heap, graph, start, goal)
            d2_times.append(t_ms)
            d2_mems.append(mem_kb)
            opt_cost, opt_path, extracted_v2 = cost, path, ext

        rows.append({
            "n": n,
            "m": m,
            "estrategia": "Dijkstra v2 (Min-Heap)",
            "tiempo_ms": round(statistics.median(d2_times), 4),
            "memoria_kb": round(statistics.median(d2_mems), 2),
            "costo": opt_cost,
            "optimalidad_pct": 100.0,
            "estado": "OK",
        })

        # 2. Dijkstra v1 (Lineal sin optimizar) para tabla Antes vs Después
        d1_times, d1_mems = [], []
        extracted_v1 = 0
        for _ in range(repetitions):
            t_ms, mem_kb, (_, _, ext1) = measure_single_run(dijkstra_v1_linear, graph, start, goal)
            d1_times.append(t_ms)
            d1_mems.append(mem_kb)
            extracted_v1 = ext1

        optimization_rows.append({
            "n": n,
            "m": m,
            "v1_tiempo_ms": round(statistics.median(d1_times), 4),
            "v2_tiempo_ms": round(statistics.median(d2_times), 4),
            "mejora_tiempo_pct": round(
                (1 - statistics.median(d2_times) / max(statistics.median(d1_times), 1e-9)) * 100, 2
            ),
            "v1_nodos_eval": extracted_v1,
            "v2_nodos_eval": extracted_v2,
            "v1_memoria_kb": round(statistics.median(d1_mems), 2),
            "v2_memoria_kb": round(statistics.median(d2_mems), 2),
        })

        # 3. Heurística Voraz (Vecino Más Cercano)
        g_times, g_mems = [], []
        g_cost = math.inf
        for _ in range(repetitions):
            t_ms, mem_kb, (cost, _) = measure_single_run(greedy_nearest_neighbor, graph, start, goal)
            g_times.append(t_ms)
            g_mems.append(mem_kb)
            g_cost = cost

        g_opt = round((opt_cost / g_cost) * 100.0, 2) if not math.isinf(g_cost) and g_cost > 0 else 0.0
        rows.append({
            "n": n,
            "m": m,
            "estrategia": "Voraz (Vecino + Cercano)",
            "tiempo_ms": round(statistics.median(g_times), 4),
            "memoria_kb": round(statistics.median(g_mems), 2),
            "costo": g_cost if not math.isinf(g_cost) else "Sin ruta",
            "optimalidad_pct": g_opt,
            "estado": "OK" if not math.isinf(g_cost) else "SUBOPTIMO_SIN_RUTA",
        })

        # 4. DFS con Poda (Branch & Bound)
        try:
            dfs_times, dfs_mems = [], []
            dfs_cost = math.inf
            for _ in range(min(repetitions, 3)):
                t_ms, mem_kb, (cost, _) = measure_single_run(
                    dfs_branch_and_bound, graph, start, goal, 15.0
                )
                dfs_times.append(t_ms)
                dfs_mems.append(mem_kb)
                dfs_cost = cost
            rows.append({
                "n": n,
                "m": m,
                "estrategia": "DFS con Poda",
                "tiempo_ms": round(statistics.median(dfs_times), 4),
                "memoria_kb": round(statistics.median(dfs_mems), 2),
                "costo": dfs_cost,
                "optimalidad_pct": 100.0,
                "estado": "OK",
            })
        except TimeoutException:
            tracemalloc.stop()
            rows.append({
                "n": n,
                "m": m,
                "estrategia": "DFS con Poda",
                "tiempo_ms": "> 15000 (Timeout)",
                "memoria_kb": "N/A",
                "costo": "N/A",
                "optimalidad_pct": "N/A",
                "estado": "TIMEOUT",
            })

        # 5. Fuerza Bruta
        try:
            bf_times, bf_mems = [], []
            bf_cost = math.inf
            for _ in range(min(repetitions, 3)):
                t_ms, mem_kb, (cost, _) = measure_single_run(
                    brute_force_route, graph, start, goal, 15.0
                )
                bf_times.append(t_ms)
                bf_mems.append(mem_kb)
                bf_cost = cost
            rows.append({
                "n": n,
                "m": m,
                "estrategia": "Fuerza Bruta",
                "tiempo_ms": round(statistics.median(bf_times), 4),
                "memoria_kb": round(statistics.median(bf_mems), 2),
                "costo": bf_cost,
                "optimalidad_pct": 100.0,
                "estado": "OK",
            })
        except TimeoutException:
            tracemalloc.stop()
            rows.append({
                "n": n,
                "m": m,
                "estrategia": "Fuerza Bruta",
                "tiempo_ms": "> 15000 (Timeout)",
                "memoria_kb": "N/A",
                "costo": "N/A",
                "optimalidad_pct": "N/A",
                "estado": "TIMEOUT",
            })

        # 6. Sostenibilidad con CodeCarbon (Lote de 500 iteraciones para lectura estable)
        batch_iters = 500
        for strat_name, fn in [
            ("Dijkstra v1 (Lineal)", lambda: dijkstra_v1_linear(graph, start, goal)),
            ("Dijkstra v2 (Min-Heap)", lambda: dijkstra_v2_heap(graph, start, goal)),
            ("Voraz (Vecino + Cercano)", lambda: greedy_nearest_neighbor(graph, start, goal)),
        ]:
            tracker = EmissionsTracker(
                project_name=f"{strat_name}_n{n}",
                output_dir=RESULTS_DIR,
                save_to_file=False,
                log_level="error",
            )
            tracker.start()
            t_batch_0 = time.perf_counter()
            for _ in range(batch_iters):
                fn()
            batch_sec = time.perf_counter() - t_batch_0
            emissions_kg = tracker.stop() or 0.0
            energy_kwh = tracker._total_energy.kWh if hasattr(tracker, "_total_energy") else 0.0

            carbon_rows.append({
                "n": n,
                "estrategia": strat_name,
                "iteraciones_lote": batch_iters,
                "tiempo_lote_s": round(batch_sec, 4),
                "energia_kwh": f"{energy_kwh:.8f}",
                "emisiones_g_co2": f"{emissions_kg * 1000.0:.6f}",
            })

    _save_csv(os.path.join(RESULTS_DIR, "benchmark_results.csv"), rows)
    _save_csv(os.path.join(RESULTS_DIR, "optimization_comparison.csv"), optimization_rows)
    _save_csv(os.path.join(RESULTS_DIR, "sustainability_codecarbon.csv"), carbon_rows)
    _generate_plots(rows, sizes)
    print("\nPruebas finalizadas. Archivos CSV y gráficas PNG generados en 'results/'.")


def _save_csv(filepath: str, data: List[Dict]):
    if not data:
        return
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)


def _generate_plots(rows: List[Dict], sizes: List[int]):
    strategies = [
        "Fuerza Bruta",
        "DFS con Poda",
        "Dijkstra v2 (Min-Heap)",
        "Voraz (Vecino + Cercano)",
    ]

    # Gráfica 1: Tiempo vs Tamaño de entrada (Escala logarítmica)
    plt.figure(figsize=(9, 5))
    for strat in strategies:
        xs, ys = [], []
        for r in rows:
            if r["estrategia"] == strat and isinstance(r["tiempo_ms"], (int, float)):
                xs.append(r["n"])
                ys.append(max(r["tiempo_ms"], 1e-4))
        if xs:
            plt.plot(xs, ys, marker="o", linewidth=2, label=strat)

    plt.yscale("log")
    plt.xlabel("Tamaño de entrada (n vértices)")
    plt.ylabel("Tiempo de ejecución medio (ms, escala log)")
    plt.title("Escalabilidad Temporal por Estrategia Algorítmica")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "tiempo_vs_n.png"), dpi=300)
    plt.close()

    # Gráfica 2: Memoria Pico vs Tamaño de entrada
    plt.figure(figsize=(9, 5))
    for strat in strategies:
        xs, ys = [], []
        for r in rows:
            if r["estrategia"] == strat and isinstance(r["memoria_kb"], (int, float)):
                xs.append(r["n"])
                ys.append(r["memoria_kb"])
        if xs:
            plt.plot(xs, ys, marker="s", linewidth=2, label=strat)

    plt.xlabel("Tamaño de entrada (n vértices)")
    plt.ylabel("Consumo pico de memoria (KB)")
    plt.title("Escalabilidad Espacial (tracemalloc) por Estrategia")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "memoria_vs_n.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark RouteOptima")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[10, 50, 100, 500, 1000],
        help="Tamaños de entrada crecientes (mínimo 5)",
    )
    parser.add_argument("--reps", type=int, default=10, help="Repeticiones por instancia")
    args = parser.parse_args()
    run_benchmark_suite(sizes=args.sizes, repetitions=args.reps)