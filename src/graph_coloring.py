"""
Graph Coloring Module
Implements graph coloring algorithms for VLSI layer assignment and routing.
"""

from typing import Dict, List, Set, Tuple, Optional
from enum import Enum
from dataclasses import dataclass
import heapq

import networkx as nx
import numpy as np


class ColoringAlgorithm(Enum):
    GREEDY = "greedy"
    DSATUR = "dsatur"
    WELSH_POWELL = "welsh_powell"
    BACKTRACKING = "backtracking"


@dataclass
class ColoringResult:
    """Result of graph coloring."""
    coloring: Dict[str, int]  # node -> color
    num_colors: int
    conflicts: List[Tuple[str, str]]  # edges with same color
    valid: bool


class GraphColoring:
    """
    Graph coloring algorithms for VLSI applications.
    Used for:
    - Layer assignment in routing
    - Track assignment
    - Resource allocation
    """
    
    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.coloring: Dict[str, int] = {}
    
    def color(self, 
              algorithm: ColoringAlgorithm = ColoringAlgorithm.DSATUR,
              max_colors: Optional[int] = None) -> ColoringResult:
        """
        Color the graph using specified algorithm.
        
        Args:
            algorithm: Coloring algorithm to use
            max_colors: Maximum number of colors allowed (None = unlimited)
            
        Returns:
            ColoringResult with coloring and validity info
        """
        if algorithm == ColoringAlgorithm.GREEDY:
            coloring = self._greedy_coloring()
        elif algorithm == ColoringAlgorithm.DSATUR:
            coloring = self._dsatur_coloring()
        elif algorithm == ColoringAlgorithm.WELSH_POWELL:
            coloring = self._welsh_powell_coloring()
        elif algorithm == ColoringAlgorithm.BACKTRACKING:
            coloring = self._backtracking_coloring(max_colors or self.graph.number_of_nodes())
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        self.coloring = coloring
        conflicts = self._find_conflicts(coloring)
        num_colors = len(set(coloring.values())) if coloring else 0
        
        valid = len(conflicts) == 0
        if max_colors is not None:
            valid = valid and num_colors <= max_colors
        
        return ColoringResult(
            coloring=coloring,
            num_colors=num_colors,
            conflicts=conflicts,
            valid=valid
        )
    
    def _greedy_coloring(self) -> Dict[str, int]:
        """
        Simple greedy coloring.
        Assigns smallest available color to each node in order.
        """
        coloring = {}
        
        for node in self.graph.nodes():
            # Find colors used by neighbors
            neighbor_colors = set()
            for neighbor in self.graph.neighbors(node):
                if neighbor in coloring:
                    neighbor_colors.add(coloring[neighbor])
            
            # Find smallest available color
            color = 0
            while color in neighbor_colors:
                color += 1
            
            coloring[node] = color
        
        return coloring
    
    def _dsatur_coloring(self) -> Dict[str, int]:
        """
        DSatur (Degree of Saturation) algorithm.
        Prioritizes nodes with most colored neighbors (saturation degree).
        Generally produces better results than greedy.
        """
        coloring = {}
        saturation = {node: 0 for node in self.graph.nodes()}
        neighbor_colors = {node: set() for node in self.graph.nodes()}
        
        # Priority queue: (-saturation, -degree, node)
        # Negative for max-heap behavior
        heap = []
        for node in self.graph.nodes():
            degree = self.graph.degree(node)
            heapq.heappush(heap, (0, -degree, node))
        
        colored = set()
        
        while len(colored) < self.graph.number_of_nodes():
            # Find uncolored node with max saturation (ties broken by degree)
            while heap:
                _, neg_degree, node = heapq.heappop(heap)
                if node not in colored:
                    break
            else:
                break
            
            # Find smallest available color
            used_colors = neighbor_colors[node]
            color = 0
            while color in used_colors:
                color += 1
            
            coloring[node] = color
            colored.add(node)
            
            # Update saturation of uncolored neighbors
            for neighbor in self.graph.neighbors(node):
                if neighbor not in colored:
                    if color not in neighbor_colors[neighbor]:
                        neighbor_colors[neighbor].add(color)
                        saturation[neighbor] += 1
                        # Re-add with updated saturation
                        heapq.heappush(heap, (
                            -saturation[neighbor],
                            -self.graph.degree(neighbor),
                            neighbor
                        ))
        
        return coloring
    
    def _welsh_powell_coloring(self) -> Dict[str, int]:
        """
        Welsh-Powell algorithm.
        Sorts nodes by degree (descending) then colors greedily.
        """
        # Sort nodes by degree (descending)
        nodes_by_degree = sorted(
            self.graph.nodes(),
            key=lambda n: self.graph.degree(n),
            reverse=True
        )
        
        coloring = {}
        
        for node in nodes_by_degree:
            neighbor_colors = set()
            for neighbor in self.graph.neighbors(node):
                if neighbor in coloring:
                    neighbor_colors.add(coloring[neighbor])
            
            color = 0
            while color in neighbor_colors:
                color += 1
            
            coloring[node] = color
        
        return coloring
    
    def _backtracking_coloring(self, max_colors: int) -> Dict[str, int]:
        """
        Backtracking algorithm for k-coloring.
        Finds coloring with exactly k colors if possible.
        """
        nodes = list(self.graph.nodes())
        coloring = {}
        
        def is_safe(node: str, color: int) -> bool:
            for neighbor in self.graph.neighbors(node):
                if neighbor in coloring and coloring[neighbor] == color:
                    return False
            return True
        
        def backtrack(idx: int) -> bool:
            if idx == len(nodes):
                return True
            
            node = nodes[idx]
            for color in range(max_colors):
                if is_safe(node, color):
                    coloring[node] = color
                    if backtrack(idx + 1):
                        return True
                    del coloring[node]
            
            return False
        
        if backtrack(0):
            return coloring
        else:
            # Fall back to DSatur if backtracking fails
            return self._dsatur_coloring()
    
    def _find_conflicts(self, coloring: Dict[str, int]) -> List[Tuple[str, str]]:
        """Find edges where both endpoints have same color."""
        conflicts = []
        for u, v in self.graph.edges():
            if u in coloring and v in coloring:
                if coloring[u] == coloring[v]:
                    conflicts.append((u, v))
        return conflicts
    
    def chromatic_number_upper_bound(self) -> int:
        """Estimate upper bound of chromatic number."""
        # Using DSatur coloring as upper bound
        result = self.color(ColoringAlgorithm.DSATUR)
        return result.num_colors
    
    def get_color_classes(self) -> Dict[int, List[str]]:
        """Group nodes by their color."""
        classes = {}
        for node, color in self.coloring.items():
            if color not in classes:
                classes[color] = []
            classes[color].append(node)
        return classes


class LayerAssignment:
    """
    Layer assignment for multi-layer routing using graph coloring.
    Maps routing segments to metal layers.
    """
    
    def __init__(self, conflict_graph: nx.Graph, num_layers: int):
        """
        Args:
            conflict_graph: Graph where nodes are segments, edges are conflicts
            num_layers: Number of available metal layers
        """
        self.conflict_graph = conflict_graph
        self.num_layers = num_layers
        self.coloring = GraphColoring(conflict_graph)
    
    def assign_layers(self) -> Tuple[Dict[str, int], bool]:
        """
        Assign segments to layers.
        
        Returns:
            (assignment dict, success bool)
        """
        # Try backtracking first for exact solution
        result = self.coloring.color(
            ColoringAlgorithm.BACKTRACKING,
            max_colors=self.num_layers
        )
        
        if result.valid:
            return result.coloring, True
        
        # If not possible, use DSatur and report conflicts
        result = self.coloring.color(ColoringAlgorithm.DSATUR)
        return result.coloring, result.num_colors <= self.num_layers


class TrackAssignment:
    """
    Track assignment within a routing channel using graph coloring.
    """
    
    def __init__(self, segments: List[Tuple[float, float, str]]):
        """
        Args:
            segments: List of (start, end, name) tuples for horizontal segments
        """
        self.segments = segments
        self.conflict_graph = self._build_conflict_graph()
    
    def _build_conflict_graph(self) -> nx.Graph:
        """Build interval conflict graph."""
        G = nx.Graph()
        
        for start, end, name in self.segments:
            G.add_node(name, start=start, end=end)
        
        # Add edge if segments overlap
        for i, (s1, e1, n1) in enumerate(self.segments):
            for j, (s2, e2, n2) in enumerate(self.segments[i+1:], i+1):
                if not (e1 <= s2 or e2 <= s1):  # Overlap check
                    G.add_edge(n1, n2)
        
        return G
    
    def assign_tracks(self) -> Tuple[Dict[str, int], int]:
        """
        Assign segments to tracks.
        
        Returns:
            (track assignment dict, number of tracks needed)
        """
        coloring = GraphColoring(self.conflict_graph)
        result = coloring.color(ColoringAlgorithm.DSATUR)
        return result.coloring, result.num_colors


if __name__ == "__main__":
    # Test graph coloring
    G = nx.petersen_graph()
    coloring = GraphColoring(G)
    
    print("Testing Graph Coloring Algorithms on Petersen Graph:")
    print("-" * 50)
    
    for algo in ColoringAlgorithm:
        result = coloring.color(algo)
        print(f"{algo.value:15} : {result.num_colors} colors, valid={result.valid}")
    
    print("\n" + "-" * 50)
    print("Testing Track Assignment:")
    
    # Sample segments
    segments = [
        (0, 5, 'seg1'),
        (3, 8, 'seg2'),
        (6, 10, 'seg3'),
        (1, 4, 'seg4'),
        (7, 12, 'seg5'),
    ]
    
    track_assigner = TrackAssignment(segments)
    assignment, num_tracks = track_assigner.assign_tracks()
    print(f"Segments: {len(segments)}, Tracks needed: {num_tracks}")
    print(f"Assignment: {assignment}")
