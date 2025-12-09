"""
Graph Parser Module
Parses ISPD/Bookshelf benchmark format and converts to NetworkX graph.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class Cell:
    """Represents a cell/component in the circuit."""
    name: str
    width: float
    height: float
    x: float = 0.0
    y: float = 0.0
    fixed: bool = False


@dataclass
class Net:
    """Represents a net (connection) between cells."""
    name: str
    cells: List[str]
    pins: List[Tuple[str, float, float]]  # (cell_name, pin_x_offset, pin_y_offset)


@dataclass
class CircuitGraph:
    """Container for circuit graph data."""
    cells: Dict[str, Cell]
    nets: Dict[str, Net]
    graph: nx.Graph
    chip_width: float
    chip_height: float
    
    def num_cells(self) -> int:
        return len(self.cells)
    
    def num_nets(self) -> int:
        return len(self.nets)


class BookshelfParser:
    """
    Parser for Bookshelf format (ISPD benchmarks).
    Format includes: .nodes, .nets, .pl, .scl files
    """
    
    def __init__(self, benchmark_dir: str):
        self.benchmark_dir = Path(benchmark_dir)
        self.cells: Dict[str, Cell] = {}
        self.nets: Dict[str, Net] = {}
        self.chip_width = 0.0
        self.chip_height = 0.0
    
    def parse(self) -> CircuitGraph:
        """Parse all benchmark files and create circuit graph."""
        # Find the aux file to get file references
        aux_files = list(self.benchmark_dir.glob("*.aux"))
        if aux_files:
            self._parse_aux(aux_files[0])
        else:
            # Try to parse files directly
            self._parse_nodes()
            self._parse_nets()
            self._parse_pl()
            self._parse_scl()
        
        # Build NetworkX graph
        graph = self._build_graph()
        
        return CircuitGraph(
            cells=self.cells,
            nets=self.nets,
            graph=graph,
            chip_width=self.chip_width,
            chip_height=self.chip_height
        )
    
    def _parse_aux(self, aux_path: Path):
        """Parse .aux file to find other files."""
        with open(aux_path, 'r') as f:
            content = f.read()
        
        # Extract filenames from aux
        files = re.findall(r'(\w+\.\w+)', content)
        
        for filename in files:
            filepath = self.benchmark_dir / filename
            if filepath.suffix == '.nodes':
                self._parse_nodes(filepath)
            elif filepath.suffix == '.nets':
                self._parse_nets(filepath)
            elif filepath.suffix == '.pl':
                self._parse_pl(filepath)
            elif filepath.suffix == '.scl':
                self._parse_scl(filepath)
    
    def _parse_nodes(self, path: Optional[Path] = None):
        """Parse .nodes file for cell information."""
        if path is None:
            paths = list(self.benchmark_dir.glob("*.nodes"))
            if not paths:
                return
            path = paths[0]
        
        with open(path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('UCLA'):
                continue
            if line.startswith('NumNodes') or line.startswith('NumTerminals'):
                continue
            
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0]
                width = float(parts[1])
                height = float(parts[2])
                fixed = 'terminal' in line.lower()
                
                self.cells[name] = Cell(
                    name=name,
                    width=width,
                    height=height,
                    fixed=fixed
                )
    
    def _parse_nets(self, path: Optional[Path] = None):
        """Parse .nets file for connectivity information."""
        if path is None:
            paths = list(self.benchmark_dir.glob("*.nets"))
            if not paths:
                return
            path = paths[0]
        
        with open(path, 'r') as f:
            content = f.read()
        
        # Parse net blocks
        net_pattern = r'NetDegree\s*:\s*(\d+)\s+(\w+)(.*?)(?=NetDegree|$)'
        matches = re.findall(net_pattern, content, re.DOTALL)
        
        for degree, net_name, pins_block in matches:
            cells = []
            pins = []
            
            pin_pattern = r'(\w+)\s+[IOB]\s*:\s*([\d.eE+-]+)\s+([\d.eE+-]+)'
            pin_matches = re.findall(pin_pattern, pins_block)
            
            for cell_name, x_off, y_off in pin_matches:
                cells.append(cell_name)
                pins.append((cell_name, float(x_off), float(y_off)))
            
            if cells:
                self.nets[net_name] = Net(
                    name=net_name,
                    cells=cells,
                    pins=pins
                )
    
    def _parse_pl(self, path: Optional[Path] = None):
        """Parse .pl file for initial placement."""
        if path is None:
            paths = list(self.benchmark_dir.glob("*.pl"))
            if not paths:
                return
            path = paths[0]
        
        with open(path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('UCLA'):
                continue
            
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0]
                x = float(parts[1])
                y = float(parts[2])
                
                if name in self.cells:
                    self.cells[name].x = x
                    self.cells[name].y = y
    
    def _parse_scl(self, path: Optional[Path] = None):
        """Parse .scl file for chip dimensions."""
        if path is None:
            paths = list(self.benchmark_dir.glob("*.scl"))
            if not paths:
                return
            path = paths[0]
        
        with open(path, 'r') as f:
            content = f.read()
        
        # Extract row information
        coord_pattern = r'Coordinate\s*:\s*([\d.]+)'
        height_pattern = r'Height\s*:\s*([\d.]+)'
        subrow_pattern = r'SubrowOrigin\s*:\s*([\d.]+)\s+NumSites\s*:\s*(\d+)'
        site_pattern = r'Sitewidth\s*:\s*([\d.]+)'
        
        coords = [float(m) for m in re.findall(coord_pattern, content)]
        heights = [float(m) for m in re.findall(height_pattern, content)]
        
        if coords and heights:
            self.chip_height = max(coords) + max(heights)
        
        # Calculate width from subrows
        subrows = re.findall(subrow_pattern, content)
        sites = re.findall(site_pattern, content)
        
        if subrows and sites:
            site_width = float(sites[0])
            max_width = 0
            for origin, num_sites in subrows:
                width = float(origin) + int(num_sites) * site_width
                max_width = max(max_width, width)
            self.chip_width = max_width
    
    def _build_graph(self) -> nx.Graph:
        """Build NetworkX graph from parsed data."""
        G = nx.Graph()
        
        # Add nodes (cells)
        for name, cell in self.cells.items():
            G.add_node(name, 
                      width=cell.width,
                      height=cell.height,
                      x=cell.x,
                      y=cell.y,
                      fixed=cell.fixed,
                      area=cell.width * cell.height)
        
        # Add edges (from nets)
        for net_name, net in self.nets.items():
            # Create clique for multi-pin nets or edge for 2-pin nets
            cells = net.cells
            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    if cells[i] in G and cells[j] in G:
                        if G.has_edge(cells[i], cells[j]):
                            # Increment weight for repeated connections
                            G[cells[i]][cells[j]]['weight'] += 1
                            G[cells[i]][cells[j]]['nets'].append(net_name)
                        else:
                            G.add_edge(cells[i], cells[j], 
                                      weight=1, 
                                      nets=[net_name])
        
        return G


def create_sample_circuit() -> CircuitGraph:
    """Create a small sample circuit for testing."""
    cells = {
        'c1': Cell('c1', 10, 10),
        'c2': Cell('c2', 15, 10),
        'c3': Cell('c3', 10, 15),
        'c4': Cell('c4', 20, 10),
        'c5': Cell('c5', 10, 10),
    }
    
    nets = {
        'n1': Net('n1', ['c1', 'c2'], [('c1', 5, 5), ('c2', 0, 5)]),
        'n2': Net('n2', ['c2', 'c3', 'c4'], [('c2', 7, 5), ('c3', 5, 0), ('c4', 0, 5)]),
        'n3': Net('n3', ['c3', 'c5'], [('c3', 5, 7), ('c5', 5, 0)]),
        'n4': Net('n4', ['c1', 'c4', 'c5'], [('c1', 5, 0), ('c4', 10, 5), ('c5', 0, 5)]),
    }
    
    # Build graph
    G = nx.Graph()
    for name, cell in cells.items():
        G.add_node(name, width=cell.width, height=cell.height, 
                   x=cell.x, y=cell.y, fixed=cell.fixed)
    
    for net_name, net in nets.items():
        for i in range(len(net.cells)):
            for j in range(i + 1, len(net.cells)):
                c1, c2 = net.cells[i], net.cells[j]
                if G.has_edge(c1, c2):
                    G[c1][c2]['weight'] += 1
                else:
                    G.add_edge(c1, c2, weight=1, nets=[net_name])
    
    return CircuitGraph(
        cells=cells,
        nets=nets,
        graph=G,
        chip_width=100,
        chip_height=100
    )


if __name__ == "__main__":
    # Test with sample circuit
    circuit = create_sample_circuit()
    print(f"Sample Circuit: {circuit.num_cells()} cells, {circuit.num_nets()} nets")
    print(f"Graph: {circuit.graph.number_of_nodes()} nodes, {circuit.graph.number_of_edges()} edges")
    print(f"Chip size: {circuit.chip_width} x {circuit.chip_height}")
