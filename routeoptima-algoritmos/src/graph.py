import random
from typing import Dict, List, Tuple

Graph = Dict[int, List[Tuple[int, float]]]


def generate_connected_sparse_graph(n: int, avg_degree: float = 4.5, seed: int = 42) -> Tuple[Graph, int]:
    """
    Genera un grafo dirigido, conexo y disperso con pesos positivos w(e) > 0.
    Garantiza que exista al menos un camino desde el nodo 0 hacia todos los demás.
    """
    if n <= 0:
        raise ValueError("El número de nodos n debe ser mayor a 0.")

    rng = random.Random(seed)
    graph: Graph = {i: [] for i in range(n)}
    edges_set = set()
    edge_count = 0

    # 1. Crear un árbol de expansión aleatorio desde 0 para garantizar conectividad
    nodes = list(range(1, n))
    rng.shuffle(nodes)
    connected = [0]
    for node in nodes:
        parent = rng.choice(connected)
        weight = round(rng.uniform(1.0, 25.0), 2)
        graph[parent].append((node, weight))
        edges_set.add((parent, node))
        edge_count += 1
        connected.append(node)

    # 2. Agregar aristas adicionales hasta alcanzar densidad m ≈ avg_degree * n
    target_edges = min(int(n * avg_degree), n * (n - 1))
    attempts = 0
    max_attempts = target_edges * 10

    while edge_count < target_edges and attempts < max_attempts:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v and (u, v) not in edges_set:
            weight = round(rng.uniform(1.0, 25.0), 2)
            graph[u].append((v, weight))
            edges_set.add((u, v))
            edge_count += 1
        attempts += 1

    return graph, edge_count


def validate_graph(graph: Graph) -> None:
    """Valida que el grafo no esté vacío y que todos los pesos sean estrictamente positivos."""
    if not graph:
        raise ValueError("El grafo no puede estar vacío (n <= 0).")
    for u, neighbors in graph.items():
        for v, w in neighbors:
            if w <= 0:
                raise ValueError(f"Peso inválido w({u},{v})={w}. Se requiere w(e) > 0.")