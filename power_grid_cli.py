#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Power Grid Graph CLI
---------------------------------
Console application to model a power grid as a graph and run classic
N-1 contingency checks, connectivity, alternate routes, and max flow.

IMPORTANT: All internal code, identifiers, and comments are in English.
User-facing text (prints / prompts) is in Spanish as requested.
"""

from collections import deque, defaultdict
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Set, Optional, Iterable

# ------------------------------
# Data structures
# ------------------------------

@dataclass(frozen=True)
class Line:
    """Represents a transmission line between two substations."""
    line_id: str
    u: str
    v: str
    capacity_mw: float
    directed: bool = False

class PowerGridGraph:
    """
    Undirected graph by default (electrical sense). Lines may be flagged directed,
    in which case adjacency is added only one way.
    Multiple parallel lines between the same pair are supported (unique line_id key).
    """
    def __init__(self) -> None:
        self.nodes: Set[str] = set()
        self.edges_by_id: Dict[str, Line] = {}
        # adjacency maps node -> list of (neighbor, line_id)
        self.adjacency: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    # ---- basic ops ----
    def add_substation(self, name: str) -> None:
        self.nodes.add(name)

    def add_line(self, line_id: str, u: str, v: str, capacity_mw: float, directed: bool = False, overwrite: bool = False) -> None:
        if not overwrite and line_id in self.edges_by_id:
            raise ValueError(f"Line id already exists: {line_id}")
        if u not in self.nodes or v not in self.nodes:
            raise ValueError("Both endpoints must be existing substations")
        line = Line(line_id=line_id, u=u, v=v, capacity_mw=float(capacity_mw), directed=directed)
        # if overwriting, cleanup old adjacency for that id
        if overwrite and line_id in self.edges_by_id:
            self._remove_line_from_adjacency(line_id=self.edges_by_id[line_id].line_id,
                                             u=self.edges_by_id[line_id].u,
                                             v=self.edges_by_id[line_id].v,
                                             directed=self.edges_by_id[line_id].directed)
        self.edges_by_id[line_id] = line
        # add to adjacency
        self.adjacency[u].append((v, line_id))
        if not directed:
            self.adjacency[v].append((u, line_id))

    def _remove_line_from_adjacency(self, line_id: str, u: str, v: str, directed: bool) -> None:
        self.adjacency[u] = [(nbr, lid) if lid != line_id else None for (nbr, lid) in self.adjacency[u]]
        self.adjacency[u] = [x for x in self.adjacency[u] if x is not None]
        if not directed:
            self.adjacency[v] = [(nbr, lid) if lid != line_id else None for (nbr, lid) in self.adjacency[v]]
            self.adjacency[v] = [x for x in self.adjacency[v] if x is not None]

    def remove_line(self, line_id: str) -> None:
        if line_id not in self.edges_by_id:
            raise KeyError(f"Line id not found: {line_id}")
        line = self.edges_by_id.pop(line_id)
        self._remove_line_from_adjacency(line_id, line.u, line.v, line.directed)

    def remove_substation(self, name: str) -> None:
        if name not in self.nodes:
            raise KeyError(f"Substation not found: {name}")
        # remove incident lines
        incident_ids = [lid for lid, ln in self.edges_by_id.items() if ln.u == name or ln.v == name]
        for lid in incident_ids:
            self.remove_line(lid)
        # remove node
        self.nodes.remove(name)
        self.adjacency.pop(name, None)
        # cleanup references (just in case of directed links)
        for u in list(self.adjacency.keys()):
            self.adjacency[u] = [(nbr, lid) for (nbr, lid) in self.adjacency[u] if nbr != name]

    def neighbors(self, u: str, exclude_line_id: Optional[str] = None) -> Iterable[Tuple[str, str]]:
        for (v, lid) in self.adjacency.get(u, []):
            if exclude_line_id is None or lid != exclude_line_id:
                yield (v, lid)

    def get_capacity(self, line_id: str) -> float:
        return self.edges_by_id[line_id].capacity_mw

    # ---- connectivity and components ----
    def connected_components(self, exclude_line_id: Optional[str] = None) -> List[Set[str]]:
        """Connected components on the undirected sense, optionally excluding a line id."""
        seen: Set[str] = set()
        comps: List[Set[str]] = []
        for s in self.nodes:
            if s in seen:
                continue
            # BFS
            comp = set()
            dq = deque([s])
            seen.add(s)
            while dq:
                u = dq.popleft()
                comp.add(u)
                for (v, lid) in self.neighbors(u, exclude_line_id=exclude_line_id):
                    if v not in seen:
                        seen.add(v)
                        dq.append(v)
            comps.append(comp)
        return comps

    # ---- bridges and articulation points ----
    def _dfs_bridges(self, u: str, parent: Optional[str], time: int,
                     disc: Dict[str, int], low: Dict[str, int],
                     parent_edge: Dict[str, Optional[str]],
                     bridges: List[str],
                     visited: Set[str],
                     exclude_line_id: Optional[str] = None) -> int:
        visited.add(u)
        disc[u] = low[u] = time
        t = time + 1
        for (v, lid) in self.neighbors(u, exclude_line_id=exclude_line_id):
            if v == parent:
                # allow multi-edges; only skip if this exact lid is parent edge
                continue
            if v not in visited:
                parent_edge[v] = lid
                t = self._dfs_bridges(v, u, t, disc, low, parent_edge, bridges, visited, exclude_line_id)
                low[u] = min(low[u], low[v])
                # bridge if no back-edge
                if low[v] > disc[u]:
                    # parent_edge[v] is the edge id that led to v
                    bridges.append(parent_edge[v])
            else:
                # back-edge
                low[u] = min(low[u], disc[v])
        return t

    def bridges(self, exclude_line_id: Optional[str] = None) -> List[str]:
        """Return line_ids that are bridges (critical edges)."""
        disc: Dict[str, int] = {}
        low: Dict[str, int] = {}
        parent_edge: Dict[str, Optional[str]] = {}
        visited: Set[str] = set()
        bridges: List[str] = []
        t = 0
        for u in self.nodes:
            if u not in visited:
                t = self._dfs_bridges(u, None, t, disc, low, parent_edge, bridges, visited, exclude_line_id)
        # Deduplicate in case of multi-component iteration
        seen = set()
        out = []
        for lid in bridges:
            if lid and lid not in seen:
                out.append(lid)
                seen.add(lid)
        return out

    def articulation_points(self, exclude_line_id: Optional[str] = None) -> Set[str]:
        """Find articulation points using DFS (Tarjan)."""
        time = 0
        disc: Dict[str, int] = {}
        low: Dict[str, int] = {}
        parent: Dict[str, Optional[str]] = {}
        visited: Set[str] = set()
        ap: Set[str] = set()

        def dfs(u: str) -> None:
            nonlocal time
            visited.add(u)
            disc[u] = low[u] = time
            time += 1
            child_count = 0
            for (v, lid) in self.neighbors(u, exclude_line_id=exclude_line_id):
                if v not in visited:
                    parent[v] = u
                    child_count += 1
                    dfs(v)
                    low[u] = min(low[u], low[v])
                    # If u is not root and low[v] >= disc[u], u is articulation
                    if parent.get(u) is not None and low[v] >= disc[u]:
                        ap.add(u)
                elif v != parent.get(u):
                    low[u] = min(low[u], disc[v])
            # If u is root and has more than one child
            if parent.get(u) is None and child_count > 1:
                ap.add(u)

        for u in self.nodes:
            if u not in visited:
                parent[u] = None
                dfs(u)
        return ap

    # ---- path search (alternate routes) ----
    def _dfs_paths(self, src: str, dst: str, exclude_line_id: Optional[str], max_paths: int, max_depth: Optional[int]) -> List[List[str]]:
        """Enumerate up to max_paths simple paths as lists of line_ids (edge sequence)."""
        paths: List[List[str]] = []
        visited_nodes: Set[str] = set([src])

        def dfs(u: str, edge_seq: List[str], depth: int) -> None:
            if u == dst:
                paths.append(edge_seq.copy())
                return
            if max_depth is not None and depth >= max_depth:
                return
            for (v, lid) in self.neighbors(u, exclude_line_id=exclude_line_id):
                if v in visited_nodes:
                    continue
                visited_nodes.add(v)
                edge_seq.append(lid)
                dfs(v, edge_seq, depth + 1)
                edge_seq.pop()
                visited_nodes.remove(v)
                if len(paths) >= max_paths:
                    return

        dfs(src, [], 0)
        return paths

    def path_capacity(self, path_edge_ids: List[str]) -> float:
        """Path capacity is the bottleneck (min) capacity along its edges."""
        if not path_edge_ids:
            return 0.0
        return min(self.get_capacity(lid) for lid in path_edge_ids)

    def alternate_routes(self, a: str, b: str, exclude_line_id: Optional[str] = None, max_paths: int = 5, max_depth: Optional[int] = None) -> List[Tuple[List[str], float]]:
        """Return list of (edge_id_path, path_capacity) sorted by capacity desc then by length asc."""
        paths = self._dfs_paths(a, b, exclude_line_id=exclude_line_id, max_paths=max_paths, max_depth=max_depth)
        routes = [(edge_ids, self.path_capacity(edge_ids)) for edge_ids in paths]
        routes.sort(key=lambda x: (-x[1], len(x[0])))
        return routes

    # ---- max flow (Edmonds-Karp) ----
    def _build_capacity_graph(self, exclude_line_id: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        """Aggregate capacities into adjacency dict usable by max-flow (undirected -> two directed arcs)."""
        cap: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for lid, line in self.edges_by_id.items():
            if exclude_line_id is not None and lid == exclude_line_id:
                continue
            cap[line.u][line.v] += line.capacity_mw
            if not line.directed:
                cap[line.v][line.u] += line.capacity_mw
        return cap

    def max_flow(self, s: str, t: str, exclude_line_id: Optional[str] = None) -> Tuple[float, Dict[Tuple[str, str], float]]:
        """Return (max_flow_value, flow dict). Uses Edmonds-Karp on the directed expansion of the grid."""
        cap = self._build_capacity_graph(exclude_line_id=exclude_line_id)
        flow: Dict[Tuple[str, str], float] = defaultdict(float)

        def bfs_path() -> Tuple[float, Dict[str, str]]:
            parent: Dict[str, Optional[str]] = {s: None}
            parent_edge: Dict[str, Optional[str]] = {}
            q = deque([s])
            while q:
                u = q.popleft()
                for v, residual in cap[u].items():
                    if v not in parent and residual > 1e-12:
                        parent[v] = u
                        parent_edge[v] = (u, v)
                        if v == t:
                            # compute bottleneck
                            bottleneck = float("inf")
                            x = v
                            while parent[x] is not None:
                                pu = parent[x]
                                bottleneck = min(bottleneck, cap[pu][x])
                                x = pu
                            return bottleneck, parent
                        q.append(v)
            return 0.0, parent

        maxval = 0.0
        while True:
            bottleneck, parent = bfs_path()
            if bottleneck <= 1e-12:
                break
            maxval += bottleneck
            # augment
            v = t
            while parent[v] is not None:
                u = parent[v]
                cap[u][v] -= bottleneck
                cap[v][u] += bottleneck
                flow[(u, v)] += bottleneck
                v = u
        return maxval, dict(flow)

    # ---- N-1 utilities ----
    def islands_if_line_fails(self, line_id: str) -> List[Set[str]]:
        if line_id not in self.edges_by_id:
            raise KeyError(f"Line id not found: {line_id}")
        return self.connected_components(exclude_line_id=line_id)

# ------------------------------
# Pretty helpers (Spanish UI)
# ------------------------------

def print_components(components: List[Set[str]]) -> None:
    print("Componentes conectados:")
    for i, comp in enumerate(components, 1):
        nodes_sorted = sorted(comp)
        print(f"  #{i}: {', '.join(nodes_sorted)}")

def print_routes(grid: PowerGridGraph, a: str, b: str, routes: List[Tuple[List[str], float]]) -> None:
    if not routes:
        print(f"No se encontraron rutas alternativas entre {a} y {b}.")
        return
    print(f"Rutas alternativas entre {a} y {b}:")
    for idx, (edge_ids, cap) in enumerate(routes, 1):
        # reconstruct node path for readability
        # start at a, follow edges' endpoints
        nodes_seq = [a]
        curr = a
        for lid in edge_ids:
            line = grid.edges_by_id[lid]
            nxt = line.v if line.u == curr else line.u
            nodes_seq.append(nxt)
            curr = nxt
        print(f"  {idx}. Capacidad {cap:.2f} MW | Nodos: {' -> '.join(nodes_seq)} | Líneas: {', '.join(edge_ids)}")

def print_flow_result(val: float, flow_dict: Dict[Tuple[str, str], float]) -> None:
    print(f"Flujo máximo: {val:.2f} MW")
    if not flow_dict:
        return
    print("Arcos con flujo > 0:")
    for (u, v), f in flow_dict.items():
        if f > 1e-9:
            print(f"  {u} -> {v}: {f:.2f} MW")

def print_n1_summary(grid: PowerGridGraph) -> None:
    bridges = grid.bridges()
    aps = grid.articulation_points()
    print("Detección de cortes (N-1):")
    if bridges:
        # Show line_id plus endpoints for clarity
        items = []
        for lid in bridges:
            ln = grid.edges_by_id[lid]
            items.append(f"{lid} ({ln.u}-{ln.v})")
        print("  Líneas críticas (bridges): " + ", ".join(items))
    else:
        print("  No hay líneas críticas (bridges).")
    if aps:
        print("  Subestaciones críticas (articulaciones): " + ", ".join(sorted(aps)))
    else:
        print("  No hay subestaciones críticas (articulaciones).")

def load_sample_grid() -> PowerGridGraph:
    grid = PowerGridGraph()
    # Sample substations
    for s in ["A", "B", "C", "D", "E", "F"]:
        grid.add_substation(s)
    # Sample lines (undirected) with capacities and ids
    grid.add_line("L1", "A", "B", 100)
    grid.add_line("L2", "B", "C", 80)
    grid.add_line("L3", "C", "D", 60)
    grid.add_line("L4", "B", "D", 70)
    grid.add_line("L5", "D", "E", 50)
    grid.add_line("L6", "E", "F", 40)
    grid.add_line("L7", "B", "E", 30)
    grid.add_line("L8", "A", "C", 20)
    return grid

# ------------------------------
# CLI (Spanish prompts)
# ------------------------------

def main() -> None:
    grid = PowerGridGraph()
    print("=== Red Eléctrica: Grafo y Contingencias N-1 ===")
    while True:
        print("\nSeleccione una opción:")
        print("  1) Agregar subestación")
        print("  2) Agregar línea")
        print("  3) Eliminar línea")
        print("  4) Ver componentes conectados")
        print("  5) Islas si cae una línea (N-1)")
        print("  6) Rutas alternativas de carga entre dos subestaciones")
        print("  7) Flujo máximo entre dos subestaciones")
        print("  8) Detección de cortes (líneas y subestaciones críticas)")
        print("  9) Cargar red de ejemplo")
        print("  0) Salir")
        op = input("> ").strip()

        try:
            if op == "1":
                name = input("Nombre de la subestación: ").strip()
                grid.add_substation(name)
                print(f"Subestación '{name}' agregada.")
            elif op == "2":
                lid = input("ID de la línea (ej. L1): ").strip()
                u = input("Extremo 1 (subestación): ").strip()
                v = input("Extremo 2 (subestación): ").strip()
                # create missing substations if user accepts
                for endpoint in (u, v):
                    if endpoint not in grid.nodes:
                        create = input(f"La subestación '{endpoint}' no existe. Crear? (s/n) [s]: ").strip().lower() or "s"
                        if create.startswith("s"):
                            grid.add_substation(endpoint)
                            print(f"Subestación '{endpoint}' agregada.")
                        else:
                            raise ValueError(f"Subestación '{endpoint}' no existe.")
                cap = float(input("Capacidad (MW): ").strip())
                directed_in = input("¿Dirigida? (s/n) [n]: ").strip().lower() or "n"
                directed = directed_in.startswith("s")
                overwrite_in = input("Sobrescribir si existe ID? (s/n) [n]: ").strip().lower() or "n"
                overwrite = overwrite_in.startswith("s")
                grid.add_line(lid, u, v, cap, directed=directed, overwrite=overwrite)
                print(f"Línea '{lid}' agregada entre {u} y {v} con {cap} MW{' (dirigida)' if directed else ''}.")
            elif op == "3":
                lid = input("ID de la línea a eliminar: ").strip()
                grid.remove_line(lid)
                print(f"Línea '{lid}' eliminada.")
            elif op == "4":
                comps = grid.connected_components()
                print_components(comps)
            elif op == "10":
                # listar subestaciones y líneas con mensajes más útiles si está vacío
                print("Subestaciones:")
                if grid.nodes:
                    print("  " + ", ".join(sorted(grid.nodes)))
                else:
                    print("  (ninguna) — usa la opción 1 para agregar subestaciones o 9 para cargar la red de ejemplo")
                print("Líneas:")
                if grid.edges_by_id:
                    for lid, ln in sorted(grid.edges_by_id.items()):
                        print(f"  {lid}: {ln.u} - {ln.v} | {ln.capacity_mw} MW{' (dirigida)' if ln.directed else ''}")
                else:
                    print("  (ninguna) — usa la opción 2 para agregar líneas o 9 para cargar la red de ejemplo")
            elif op == "11":
                fname = input("Archivo para guardar (ej. grid.json): ").strip() or "grid.json"
                # serialize nodes and edges
                data = {
                    "nodes": sorted(list(grid.nodes)),
                    "edges": [
                        {"line_id": ln.line_id, "u": ln.u, "v": ln.v, "capacity_mw": ln.capacity_mw, "directed": ln.directed}
                        for ln in grid.edges_by_id.values()
                    ]
                }
                with open(fname, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
                print(f"Red guardada en {fname}.")
            elif op == "12":
                fname = input("Archivo para cargar (ej. grid.json): ").strip() or "grid.json"
                with open(fname, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                grid = PowerGridGraph()
                for n in data.get("nodes", []):
                    grid.add_substation(n)
                for e in data.get("edges", []):
                    grid.add_line(e["line_id"], e["u"], e["v"], e["capacity_mw"], directed=e.get("directed", False))
                print(f"Red cargada desde {fname}.")
            elif op == "5":
                lid = input("ID de la línea que cae: ").strip()
                comps = grid.islands_if_line_fails(lid)
                print(f"Si cae la línea {lid}, la red se divide en {len(comps)} componente(s).")
                print_components(comps)
            elif op == "6":
                a = input("Subestación origen: ").strip()
                b = input("Subestación destino: ").strip()
                excl = input("Excluir línea (opcional, enter para ninguna): ").strip()
                excl = excl if excl else None
                k = input("Máximo número de rutas a listar [5]: ").strip()
                k = int(k) if k else 5
                routes = grid.alternate_routes(a, b, exclude_line_id=excl, max_paths=k)
                print_routes(grid, a, b, routes)
            elif op == "7":
                s = input("Subestación origen (suministro): ").strip()
                t = input("Subestación destino (demanda): ").strip()
                excl = input("Excluir línea (opcional, enter para ninguna): ").strip()
                excl = excl if excl else None
                val, flows = grid.max_flow(s, t, exclude_line_id=excl)
                print_flow_result(val, flows)
            elif op == "8":
                print_n1_summary(grid)
            elif op == "9":
                grid = load_sample_grid()
                print("Red de ejemplo cargada. Subestaciones: A, B, C, D, E, F. Líneas: L1..L8")
            elif op == "0":
                print("¡Hasta luego!")
                break
            else:
                print("Opción no reconocida.")
        except (EOFError, KeyboardInterrupt):
            print("\nInterrupción. Saliendo...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
