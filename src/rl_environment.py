"""
RL Environment Module
Gymnasium-compatible environment for VLSI placement/routing.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass

import networkx as nx

from .graph_parser import CircuitGraph, create_sample_circuit
from .graph_coloring import GraphColoring, ColoringAlgorithm


@dataclass
class PlacementState:
    """State representation for placement."""
    placed_cells: set
    cell_positions: Dict[str, Tuple[float, float]]
    current_cell: Optional[str]
    step: int


class VLSIPlacementEnv(gym.Env):
    """
    Gym environment for VLSI cell placement.
    
    State: Graph embeddings + placement status
    Action: Grid position for current cell
    Reward: Based on wirelength, overlap, and placement quality
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(self, 
                 circuit: Optional[CircuitGraph] = None,
                 grid_size: int = 10,
                 render_mode: Optional[str] = None):
        super().__init__()
        
        self.circuit = circuit or create_sample_circuit()
        self.grid_size = grid_size
        self.render_mode = render_mode
        
        # Cell list (excluding fixed terminals)
        self.movable_cells = [
            name for name, cell in self.circuit.cells.items() 
            if not cell.fixed
        ]
        self.num_cells = len(self.movable_cells)
        
        # Action space: discrete grid position
        self.action_space = spaces.Discrete(grid_size * grid_size)
        
        # Observation space: flattened graph features + placement status
        num_nodes = len(self.circuit.cells)
        obs_dim = num_nodes * 6 + num_nodes * num_nodes + self.num_cells
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State tracking
        self.state: Optional[PlacementState] = None
        self.cell_order = self.movable_cells.copy()
        
        # Reward components
        self.wirelength_weight = 1.0
        self.overlap_penalty = 10.0
        self.boundary_penalty = 5.0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        
        # Randomize cell order for diversity
        self.np_random.shuffle(self.cell_order)
        
        self.state = PlacementState(
            placed_cells=set(),
            cell_positions={},
            current_cell=self.cell_order[0] if self.cell_order else None,
            step=0
        )
        
        # Place fixed terminals at their original positions
        for name, cell in self.circuit.cells.items():
            if cell.fixed:
                self.state.placed_cells.add(name)
                self.state.cell_positions[name] = (cell.x, cell.y)
        
        obs = self._get_observation()
        info = {"current_cell": self.state.current_cell}
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute placement action.
        
        Args:
            action: Grid position index
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        if self.state is None:
            raise RuntimeError("Environment not reset")
        
        # Convert action to grid position
        grid_x = action % self.grid_size
        grid_y = action // self.grid_size
        
        # Scale to chip coordinates
        x = grid_x * (self.circuit.chip_width / self.grid_size)
        y = grid_y * (self.circuit.chip_height / self.grid_size)
        
        current_cell = self.state.current_cell
        reward = 0.0
        
        if current_cell:
            # Place cell
            self.state.cell_positions[current_cell] = (x, y)
            self.state.placed_cells.add(current_cell)
            
            # Calculate reward
            reward = self._calculate_reward(current_cell, x, y)
            
            # Move to next cell
            self.state.step += 1
            if self.state.step < len(self.cell_order):
                self.state.current_cell = self.cell_order[self.state.step]
            else:
                self.state.current_cell = None
        
        # Check termination
        terminated = self.state.step >= len(self.cell_order)
        truncated = False
        
        # Final reward bonus/penalty
        if terminated:
            total_wirelength = self._calculate_total_wirelength()
            overlap_count = self._count_overlaps()
            reward += -self.wirelength_weight * total_wirelength / 1000
            reward -= self.overlap_penalty * overlap_count
        
        obs = self._get_observation()
        info = {
            "current_cell": self.state.current_cell,
            "placed_count": len(self.state.placed_cells),
            "wirelength": self._calculate_total_wirelength() if terminated else 0
        }
        
        return obs, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Build observation from current state."""
        obs_parts = []
        
        # Node features
        node_features = []
        for name in self.circuit.cells:
            cell = self.circuit.cells[name]
            pos = self.state.cell_positions.get(name, (0, 0))
            features = [
                cell.width / 100,
                cell.height / 100,
                pos[0] / self.circuit.chip_width if self.circuit.chip_width > 0 else 0,
                pos[1] / self.circuit.chip_height if self.circuit.chip_height > 0 else 0,
                1.0 if cell.fixed else 0.0,
                1.0 if name in self.state.placed_cells else 0.0
            ]
            node_features.extend(features)
        obs_parts.append(np.array(node_features))
        
        # Adjacency (flattened)
        adj = nx.to_numpy_array(self.circuit.graph)
        obs_parts.append(adj.flatten())
        
        # Placement status for each movable cell
        placement_status = [
            1.0 if cell in self.state.placed_cells else 0.0
            for cell in self.movable_cells
        ]
        obs_parts.append(np.array(placement_status))
        
        return np.concatenate(obs_parts).astype(np.float32)
    
    def _calculate_reward(self, cell_name: str, x: float, y: float) -> float:
        """Calculate reward for placing a cell."""
        reward = 0.0
        cell = self.circuit.cells[cell_name]
        
        # Boundary check
        if x < 0 or y < 0:
            reward -= self.boundary_penalty
        if x + cell.width > self.circuit.chip_width:
            reward -= self.boundary_penalty
        if y + cell.height > self.circuit.chip_height:
            reward -= self.boundary_penalty
        
        # Check overlap with placed cells
        for other_name in self.state.placed_cells:
            if other_name == cell_name:
                continue
            other = self.circuit.cells[other_name]
            other_pos = self.state.cell_positions.get(other_name, (0, 0))
            
            # AABB overlap check
            if self._check_overlap(
                x, y, cell.width, cell.height,
                other_pos[0], other_pos[1], other.width, other.height
            ):
                reward -= self.overlap_penalty
        
        # Wirelength contribution (HPWL to connected placed cells)
        for neighbor in self.circuit.graph.neighbors(cell_name):
            if neighbor in self.state.placed_cells:
                nx_pos, ny_pos = self.state.cell_positions[neighbor]
                hpwl = abs(x - nx_pos) + abs(y - ny_pos)
                reward -= self.wirelength_weight * hpwl / 1000
        
        return reward
    
    def _check_overlap(self, x1, y1, w1, h1, x2, y2, w2, h2) -> bool:
        """Check if two rectangles overlap."""
        return not (x1 + w1 <= x2 or x2 + w2 <= x1 or 
                   y1 + h1 <= y2 or y2 + h2 <= y1)
    
    def _calculate_total_wirelength(self) -> float:
        """Calculate total HPWL (Half-Perimeter Wire Length)."""
        total = 0.0
        
        for net in self.circuit.nets.values():
            x_coords = []
            y_coords = []
            
            for cell_name in net.cells:
                if cell_name in self.state.cell_positions:
                    pos = self.state.cell_positions[cell_name]
                    cell = self.circuit.cells.get(cell_name)
                    if cell:
                        x_coords.append(pos[0] + cell.width / 2)
                        y_coords.append(pos[1] + cell.height / 2)
            
            if len(x_coords) >= 2:
                hpwl = (max(x_coords) - min(x_coords)) + (max(y_coords) - min(y_coords))
                total += hpwl
        
        return total
    
    def _count_overlaps(self) -> int:
        """Count number of overlapping cell pairs."""
        overlaps = 0
        cells = list(self.state.placed_cells)
        
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                c1, c2 = cells[i], cells[j]
                cell1, cell2 = self.circuit.cells[c1], self.circuit.cells[c2]
                pos1, pos2 = self.state.cell_positions[c1], self.state.cell_positions[c2]
                
                if self._check_overlap(
                    pos1[0], pos1[1], cell1.width, cell1.height,
                    pos2[0], pos2[1], cell2.width, cell2.height
                ):
                    overlaps += 1
        
        return overlaps
    
    def render(self):
        """Render the current placement."""
        if self.render_mode == "human":
            self._render_text()
    
    def _render_text(self):
        """Simple text rendering."""
        print(f"\n=== Step {self.state.step} ===")
        print(f"Placed: {len(self.state.placed_cells)}/{self.num_cells}")
        print(f"Current cell: {self.state.current_cell}")
        for name, pos in self.state.cell_positions.items():
            print(f"  {name}: ({pos[0]:.1f}, {pos[1]:.1f})")


class VLSIRoutingEnv(gym.Env):
    """
    Gym environment for VLSI routing with graph coloring constraints.
    Uses layer assignment as the action space.
    """
    
    def __init__(self,
                 circuit: Optional[CircuitGraph] = None,
                 num_layers: int = 4,
                 render_mode: Optional[str] = None):
        super().__init__()
        
        self.circuit = circuit or create_sample_circuit()
        self.num_layers = num_layers
        self.render_mode = render_mode
        
        # Build routing segments from nets
        self.segments = self._create_routing_segments()
        self.num_segments = len(self.segments)
        
        # Action space: layer assignment for each segment
        self.action_space = spaces.MultiDiscrete([num_layers] * max(1, self.num_segments))
        
        # Observation space
        obs_dim = self.num_segments * (4 + num_layers)  # segment features + layer one-hot
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State
        self.layer_assignment: Dict[str, int] = {}
        self.step_count = 0
    
    def _create_routing_segments(self) -> list:
        """Create routing segments from nets."""
        segments = []
        for net in self.circuit.nets.values():
            if len(net.cells) >= 2:
                # Create segment for each pair
                for i in range(len(net.cells) - 1):
                    c1, c2 = net.cells[i], net.cells[i + 1]
                    if c1 in self.circuit.cells and c2 in self.circuit.cells:
                        segments.append({
                            'name': f"{net.name}_{i}",
                            'net': net.name,
                            'cells': (c1, c2)
                        })
        return segments
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        
        self.layer_assignment = {}
        self.step_count = 0
        
        obs = self._get_observation()
        return obs, {}
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute layer assignment action."""
        # Assign layers
        for i, segment in enumerate(self.segments):
            if i < len(action):
                self.layer_assignment[segment['name']] = int(action[i])
        
        # Calculate reward based on conflicts
        reward = self._calculate_reward()
        
        self.step_count += 1
        terminated = True  # Single-step episode
        truncated = False
        
        obs = self._get_observation()
        info = {
            'conflicts': self._count_conflicts(),
            'layers_used': len(set(self.layer_assignment.values()))
        }
        
        return obs, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Build observation."""
        obs = []
        for segment in self.segments:
            # Segment features
            c1, c2 = segment['cells']
            cell1 = self.circuit.cells.get(c1)
            cell2 = self.circuit.cells.get(c2)
            
            if cell1 and cell2:
                features = [
                    cell1.x / 100,
                    cell1.y / 100,
                    cell2.x / 100,
                    cell2.y / 100
                ]
            else:
                features = [0, 0, 0, 0]
            
            # Layer one-hot
            layer = self.layer_assignment.get(segment['name'], -1)
            layer_onehot = [1.0 if i == layer else 0.0 for i in range(self.num_layers)]
            
            obs.extend(features + layer_onehot)
        
        if not obs:
            obs = [0.0] * (4 + self.num_layers)
        
        return np.array(obs, dtype=np.float32)
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on routing quality."""
        conflicts = self._count_conflicts()
        layers_used = len(set(self.layer_assignment.values()))
        
        # Reward = -conflicts - layer_penalty
        reward = -10 * conflicts - 0.1 * layers_used
        
        # Bonus for conflict-free solution
        if conflicts == 0:
            reward += 100
        
        return reward
    
    def _count_conflicts(self) -> int:
        """Count layer conflicts between overlapping segments."""
        conflicts = 0
        
        # Build conflict graph
        for i in range(len(self.segments)):
            for j in range(i + 1, len(self.segments)):
                seg1, seg2 = self.segments[i], self.segments[j]
                
                # Check if segments share a cell (potential conflict)
                cells1 = set(seg1['cells'])
                cells2 = set(seg2['cells'])
                
                if cells1 & cells2:  # Overlap
                    layer1 = self.layer_assignment.get(seg1['name'], 0)
                    layer2 = self.layer_assignment.get(seg2['name'], 0)
                    
                    if layer1 == layer2:
                        conflicts += 1
        
        return conflicts


# Register environments
gym.register(
    id='VLSIPlacement-v0',
    entry_point='src.rl_environment:VLSIPlacementEnv',
)

gym.register(
    id='VLSIRouting-v0',
    entry_point='src.rl_environment:VLSIRoutingEnv',
)


if __name__ == "__main__":
    # Test placement environment
    print("Testing VLSI Placement Environment...")
    
    env = VLSIPlacementEnv(render_mode="human")
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    
    # Random episode
    total_reward = 0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    
    print(f"Episode finished. Total reward: {total_reward:.2f}")
    print(f"Final wirelength: {info['wirelength']:.2f}")
