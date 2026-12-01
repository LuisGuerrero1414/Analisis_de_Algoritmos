import heapq
import math
import time
from typing import Dict, List, Set, Tuple

Graph = Dict[int, List[Tuple[int, float]]]


class TimeoutException(Exception):
    pass


def brute_force_route(
    graph: Graph, start: int, goal: int, timeout_sec: float = 30.0
) -> Tuple[float, List[int]]:
    """
    Estrategia Base: Fuerza Bruta (Generación exhaustiva de caminos simples).
    Explora todas las permutaciones sin poda por costo acumulado.
    Complejidad temporal peor caso: O(n!). Espacial: O(n).
    """
    t0 = time.perf_counter()
    best_cost = math.inf
    best_path: List[int] = []

    def dfs_exhaustive(current: int, visited: Set[int], path: List[int], cost: float):
        nonlocal best_cost, best_path
        if time.perf_counter() - t0 > timeout_sec:
            raise TimeoutException("Timeout alcanzado en Fuerza Bruta.")

        if current == goal:
            if cost < best_cost:
                best_cost = cost
                best_path = list(path)
            return

        for neighbor, weight in graph.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                path.append(neighbor)
                dfs_exhaustive(neighbor, visited, path, cost + weight)
                path.pop()
                visited.remove(neighbor)

    dfs_exhaustive(start, {start}, [start], 0.0)
    return best_cost, best_path


def dfs_branch_and_bound(
    graph: Graph, start: int, goal: int, timeout_sec: float = 30.0
) -> Tuple[float, List[int]]:
    """
    Estrategia Unidad 2: DFS con Poda por Cota Superior (Branch & Bound).
    Descarta ramas cuyo costo parcial iguala o supera la mejor solución encontrada.
    Complejidad temporal peor caso: O(b^d) / O(n!). Espacial: O(n).
    """
    t0 = time.perf_counter()
    upper_bound = math.inf
    best_path: List[int] = []

    def dfs_pruned(current: int, visited: Set[int], path: List[int], cost: float):
        nonlocal upper_bound, best_path
        if time.perf_counter() - t0 > timeout_sec:
            raise TimeoutException("Timeout alcanzado en DFS con Poda.")

        # Poda por cota superior
        if cost >= upper_bound:
            return

        if current == goal:
            upper_bound = cost
            best_path = list(path)
            return

        # Ordenar vecinos por peso ascendente favorece encontrar cotas bajas pronto
        neighbors = sorted(graph.get(current, []), key=lambda x: x[1])
        for neighbor, weight in neighbors:
            if neighbor not in visited and (cost + weight) < upper_bound:
                visited.add(neighbor)
                path.append(neighbor)
                dfs_pruned(neighbor, visited, path, cost + weight)
                path.pop()
                visited.remove(neighbor)

    dfs_pruned(start, {start}, [start], 0.0)
    return upper_bound, best_path


def dijkstra_v1_linear(graph: Graph, start: int, goal: int) -> Tuple[float, List[int], int]:
    """
    Versión 1 (Sin optimizar): Dijkstra con búsqueda lineal O(n^2) y sin parada temprana.
    Retorna: (costo_minimo, ruta, nodos_evaluados).
    """
    distances: Dict[int, float] = {node: math.inf for node in graph}
    predecessors: Dict[int, int] = {}
    distances[start] = 0.0
    unvisited: Set[int] = set(graph.keys())
    evaluated_nodes = 0

    while unvisited:
        # Búsqueda lineal O(n)
        u = min(unvisited, key=lambda node: distances[node])
        unvisited.remove(u)
        evaluated_nodes += 1

        if distances[u] == math.inf:
            break

        for v, weight in graph.get(u, []):
            if v in unvisited:
                alt = distances[u] + weight
                if alt < distances[v]:
                    distances[v] = alt
                    predecessors[v] = u

    path = _reconstruct_path(predecessors, start, goal, distances[goal])
    return distances[goal], path, evaluated_nodes


def dijkstra_v2_heap(graph: Graph, start: int, goal: int) -> Tuple[float, List[int], int]:
    """
    Estrategia Unidad 3 (Versión 2 Optimizada): Dijkstra con Min-Heap O((n + m) log n)
    y parada temprana al extraer el nodo destino.
    Retorna: (costo_minimo, ruta, nodos_extraidos).
    """
    distances: Dict[int, float] = {node: math.inf for node in graph}
    predecessors: Dict[int, int] = {}
    distances[start] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, start)]
    visited: Set[int] = set()
    extracted_nodes = 0

    while pq:
        current_dist, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        extracted_nodes += 1

        # Parada temprana (Early Exit)
        if u == goal:
            break

        for v, weight in graph.get(u, []):
            if v not in visited:
                alt = current_dist + weight
                if alt < distances[v]:
                    distances[v] = alt
                    predecessors[v] = u
                    heapq.heappush(pq, (alt, v))

    path = _reconstruct_path(predecessors, start, goal, distances[goal])
    return distances[goal], path, extracted_nodes


def greedy_nearest_neighbor(graph: Graph, start: int, goal: int) -> Tuple[float, List[int]]:
    """
    Estrategia Extra Opcional (Unidad 3): Heurística Voraz del Vecino Más Cercano.
    Avanza siempre por la arista saliente de menor peso hacia un nodo no visitado.
    Complejidad temporal: O(n + m). Espacial: O(n). No garantiza optimalidad global.
    """
    current = start
    visited: Set[int] = {start}
    path: List[int] = [start]
    total_cost = 0.0

    while current != goal:
        neighbors = [(v, w) for v, w in graph.get(current, []) if v not in visited]
        if not neighbors:
            return math.inf, []
        # Si el destino es vecino directo, evaluamos decisión voraz local
        next_node, min_weight = min(neighbors, key=lambda x: x[1])
        visited.add(next_node)
        path.append(next_node)
        total_cost += min_weight
        current = next_node

    return total_cost, path


def _reconstruct_path(
    predecessors: Dict[int, int], start: int, goal: int, final_cost: float
) -> List[int]:
    if math.isinf(final_cost):
        return []
    path = []
    curr = goal
    while curr != start:
        path.append(curr)
        curr = predecessors[curr]
    path.append(start)
    path.reverse()
    return path