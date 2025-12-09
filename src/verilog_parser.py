"""
Verilog Parser for OpenROAD Designs
Parses Verilog netlist files and converts to graph representation.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class VerilogModule:
    """Represents a Verilog module."""
    name: str
    ports: List[str] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    wires: List[str] = field(default_factory=list)
    instances: Dict[str, str] = field(default_factory=dict)  # instance_name -> module_type
    connections: List[Tuple[str, str, str]] = field(default_factory=list)  # (instance, port, signal)


@dataclass  
class VerilogCircuit:
    """Container for parsed Verilog circuit."""
    modules: Dict[str, VerilogModule]
    top_module: Optional[str]
    graph: nx.Graph
    
    def num_modules(self) -> int:
        return len(self.modules)
    
    def num_instances(self) -> int:
        if self.top_module and self.top_module in self.modules:
            return len(self.modules[self.top_module].instances)
        return 0


class VerilogParser:
    """
    Parser for synthesized Verilog netlists.
    Extracts module hierarchy and connectivity.
    """
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.modules: Dict[str, VerilogModule] = {}
        self.top_module: Optional[str] = None
    
    def parse(self) -> VerilogCircuit:
        """Parse Verilog file and create circuit graph."""
        with open(self.file_path, 'r') as f:
            content = f.read()
        
        # Remove comments
        content = self._remove_comments(content)
        
        # Parse modules
        self._parse_modules(content)
        
        # Identify top module (first one or largest)
        if self.modules:
            # Top module is usually the first one defined
            self.top_module = list(self.modules.keys())[0]
        
        # Build graph
        graph = self._build_graph()
        
        return VerilogCircuit(
            modules=self.modules,
            top_module=self.top_module,
            graph=graph
        )
    
    def _remove_comments(self, content: str) -> str:
        """Remove Verilog comments."""
        # Remove // comments
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)
        # Remove /* */ comments
        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)
        return content
    
    def _parse_modules(self, content: str):
        """Parse all modules in file."""
        # Find module blocks
        module_pattern = r'module\s+(\w+)\s*\((.*?)\)\s*;(.*?)endmodule'
        matches = re.findall(module_pattern, content, re.DOTALL)
        
        for name, ports_str, body in matches:
            module = VerilogModule(name=name)
            
            # Parse ports
            module.ports = self._parse_port_list(ports_str)
            
            # Parse body
            self._parse_module_body(module, body)
            
            self.modules[name] = module
    
    def _parse_port_list(self, ports_str: str) -> List[str]:
        """Parse port list from module declaration."""
        ports = []
        # Split by comma, handle multi-line
        parts = re.split(r',', ports_str)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            # Extract port name (last word)
            match = re.search(r'(\w+)\s*$', part)
            if match:
                ports.append(match.group(1))
        return ports
    
    def _parse_module_body(self, module: VerilogModule, body: str):
        """Parse module body for declarations and instances."""
        lines = body.split(';')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Input declarations
            if line.startswith('input'):
                signals = self._extract_signals(line, 'input')
                module.inputs.extend(signals)
            
            # Output declarations
            elif line.startswith('output'):
                signals = self._extract_signals(line, 'output')
                module.outputs.extend(signals)
            
            # Wire declarations
            elif line.startswith('wire'):
                signals = self._extract_signals(line, 'wire')
                module.wires.extend(signals)
            
            # Module instantiations
            elif self._is_instance(line):
                inst_name, mod_type, connections = self._parse_instance(line)
                if inst_name and mod_type:
                    module.instances[inst_name] = mod_type
                    module.connections.extend(connections)
    
    def _extract_signals(self, line: str, keyword: str) -> List[str]:
        """Extract signal names from declaration."""
        signals = []
        # Remove keyword and optional reg/wire
        line = re.sub(rf'^{keyword}\s+(reg\s+|wire\s+)?', '', line)
        # Remove bit ranges
        line = re.sub(r'\[\s*\d+\s*:\s*\d+\s*\]', '', line)
        # Split by comma
        parts = line.split(',')
        for part in parts:
            match = re.search(r'(\w+)', part.strip())
            if match:
                signals.append(match.group(1))
        return signals
    
    def _is_instance(self, line: str) -> bool:
        """Check if line is a module instantiation."""
        # Skip common keywords
        keywords = ['input', 'output', 'wire', 'reg', 'assign', 'always', 
                   'localparam', 'parameter', 'if', 'else', 'begin', 'end']
        first_word = line.split()[0] if line.split() else ''
        if first_word in keywords:
            return False
        # Check for pattern: ModuleType InstanceName (
        return bool(re.match(r'\w+\s+\w+\s*\(', line))
    
    def _parse_instance(self, line: str) -> Tuple[Optional[str], Optional[str], List[Tuple[str, str, str]]]:
        """Parse module instantiation."""
        connections = []
        
        # Pattern: ModuleType InstanceName ( .port(signal), ... )
        match = re.match(r'(\w+)\s+(\w+)\s*\((.*)\)', line, re.DOTALL)
        if not match:
            return None, None, []
        
        mod_type = match.group(1)
        inst_name = match.group(2)
        ports_str = match.group(3)
        
        # Parse port connections
        port_pattern = r'\.(\w+)\s*\(\s*([^)]+)\s*\)'
        port_matches = re.findall(port_pattern, ports_str)
        
        for port, signal in port_matches:
            signal = signal.strip()
            connections.append((inst_name, port, signal))
        
        return inst_name, mod_type, connections
    
    def _build_graph(self) -> nx.Graph:
        """Build NetworkX graph from parsed modules."""
        G = nx.Graph()
        
        if not self.top_module or self.top_module not in self.modules:
            return G
        
        top = self.modules[self.top_module]
        
        # Add nodes for each instance
        for inst_name, mod_type in top.instances.items():
            G.add_node(inst_name, 
                      module_type=mod_type,
                      width=10,  # Default size
                      height=10,
                      x=np.random.rand() * 100,
                      y=np.random.rand() * 100,
                      fixed=False,
                      area=100)
        
        # Build signal-to-instances mapping
        signal_to_instances: Dict[str, Set[str]] = {}
        for inst, port, signal in top.connections:
            # Clean signal name (remove bit selects)
            signal_clean = re.sub(r'\[.*\]', '', signal)
            if signal_clean not in signal_to_instances:
                signal_to_instances[signal_clean] = set()
            signal_to_instances[signal_clean].add(inst)
        
        # Add edges between instances connected by same signal
        for signal, instances in signal_to_instances.items():
            instances = list(instances)
            for i in range(len(instances)):
                for j in range(i + 1, len(instances)):
                    if instances[i] in G and instances[j] in G:
                        if G.has_edge(instances[i], instances[j]):
                            G[instances[i]][instances[j]]['weight'] += 1
                        else:
                            G.add_edge(instances[i], instances[j], weight=1, signal=signal)
        
        return G


def parse_openroad_design(design_dir: str) -> VerilogCircuit:
    """
    Parse OpenROAD design directory.
    
    Args:
        design_dir: Path to design directory (e.g., openroad_data/flow/designs/src/gcd)
    
    Returns:
        VerilogCircuit object
    """
    design_path = Path(design_dir)
    
    # Find .v files
    v_files = list(design_path.glob("*.v"))
    
    if not v_files:
        raise FileNotFoundError(f"No Verilog files found in {design_dir}")
    
    # Parse the first/main .v file
    parser = VerilogParser(v_files[0])
    return parser.parse()


def verilog_to_bookshelf(circuit: VerilogCircuit, output_dir: str, name: str = "converted"):
    """
    Convert parsed Verilog to Bookshelf format for compatibility.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not circuit.top_module or circuit.top_module not in circuit.modules:
        raise ValueError("No valid top module found")
    
    top = circuit.modules[circuit.top_module]
    
    # Write .nodes file
    with open(output_path / f"{name}.nodes", 'w') as f:
        f.write("UCLA nodes 1.0\n\n")
        f.write(f"NumNodes : {len(top.instances)}\n")
        f.write(f"NumTerminals : 0\n\n")
        
        for inst_name, mod_type in top.instances.items():
            # Estimate size based on module type
            size = 10  # Default
            f.write(f"{inst_name} {size} {size}\n")
    
    # Write .nets file (from connections)
    signal_to_instances: Dict[str, List[str]] = {}
    for inst, port, signal in top.connections:
        signal_clean = re.sub(r'\[.*\]', '', signal)
        if signal_clean not in signal_to_instances:
            signal_to_instances[signal_clean] = []
        if inst not in signal_to_instances[signal_clean]:
            signal_to_instances[signal_clean].append(inst)
    
    # Filter signals with 2+ connections
    nets = {s: insts for s, insts in signal_to_instances.items() if len(insts) >= 2}
    total_pins = sum(len(insts) for insts in nets.values())
    
    with open(output_path / f"{name}.nets", 'w') as f:
        f.write("UCLA nets 1.0\n\n")
        f.write(f"NumNets : {len(nets)}\n")
        f.write(f"NumPins : {total_pins}\n\n")
        
        for signal, instances in nets.items():
            f.write(f"NetDegree : {len(instances)} {signal}\n")
            for inst in instances:
                f.write(f"  {inst} I : 0.0 0.0\n")
    
    print(f"Converted to Bookshelf format in: {output_path}")
    return output_path


if __name__ == "__main__":
    import sys
    
    # Test with OpenROAD GCD design
    test_path = "./openroad_data/flow/designs/src/gcd/gcd.v"
    
    if Path(test_path).exists():
        print(f"Parsing: {test_path}")
        parser = VerilogParser(test_path)
        circuit = parser.parse()
        
        print(f"\nParsed {circuit.num_modules()} modules")
        print(f"Top module: {circuit.top_module}")
        
        if circuit.top_module:
            top = circuit.modules[circuit.top_module]
            print(f"  Inputs: {len(top.inputs)}")
            print(f"  Outputs: {len(top.outputs)}")
            print(f"  Instances: {len(top.instances)}")
            print(f"  Connections: {len(top.connections)}")
        
        print(f"\nGraph: {circuit.graph.number_of_nodes()} nodes, {circuit.graph.number_of_edges()} edges")
        
        # Convert to Bookshelf
        if circuit.num_instances() > 0:
            verilog_to_bookshelf(circuit, "./benchmarks/gcd_converted", "gcd")
    else:
        print(f"Test file not found: {test_path}")
        print("Run: git clone to get OpenROAD designs first")
