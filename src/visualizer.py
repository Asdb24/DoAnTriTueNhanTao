"""
Visualizer Module
Matplotlib-based visualization for circuit placement and routing.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PatchCollection, LineCollection
import numpy as np
from typing import Dict, List, Tuple, Optional
import networkx as nx

from .graph_parser import CircuitGraph
from .graph_coloring import ColoringResult


# Color palettes
LAYER_COLORS = [
    '#FF6B6B',  # Red
    '#4ECDC4',  # Teal
    '#45B7D1',  # Blue
    '#96CEB4',  # Green
    '#FFEAA7',  # Yellow
    '#DDA0DD',  # Plum
    '#98D8C8',  # Mint
    '#F7DC6F',  # Gold
]

CELL_COLORS = {
    'fixed': '#555555',
    'movable': '#3498DB',
    'selected': '#E74C3C',
    'placed': '#2ECC71'
}


class PlacementVisualizer:
    """Visualize cell placement on chip."""
    
    def __init__(self, circuit: CircuitGraph, figsize: Tuple[int, int] = (12, 10)):
        self.circuit = circuit
        self.figsize = figsize
        self.fig = None
        self.ax = None
    
    def plot_placement(self, 
                       positions: Optional[Dict[str, Tuple[float, float]]] = None,
                       show_nets: bool = True,
                       show_labels: bool = True,
                       highlight_cells: Optional[List[str]] = None,
                       title: str = "Cell Placement") -> plt.Figure:
        """
        Plot cell placement.
        
        Args:
            positions: Dict of cell_name -> (x, y), uses circuit positions if None
            show_nets: Whether to draw nets
            show_labels: Whether to show cell labels
            highlight_cells: Cells to highlight
            title: Plot title
            
        Returns:
            matplotlib Figure
        """
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        
        # Draw chip boundary
        chip_rect = patches.Rectangle(
            (0, 0), 
            self.circuit.chip_width, 
            self.circuit.chip_height,
            linewidth=2, 
            edgecolor='black', 
            facecolor='#F5F5F5'
        )
        self.ax.add_patch(chip_rect)
        
        # Draw cells
        cell_patches = []
        colors = []
        
        for name, cell in self.circuit.cells.items():
            if positions and name in positions:
                x, y = positions[name]
            else:
                x, y = cell.x, cell.y
            
            # Determine color
            if highlight_cells and name in highlight_cells:
                color = CELL_COLORS['selected']
            elif cell.fixed:
                color = CELL_COLORS['fixed']
            else:
                color = CELL_COLORS['movable']
            
            rect = patches.Rectangle(
                (x, y), cell.width, cell.height,
                linewidth=1, edgecolor='black', facecolor=color, alpha=0.7
            )
            cell_patches.append(rect)
            self.ax.add_patch(rect)
            
            # Label
            if show_labels:
                self.ax.text(
                    x + cell.width/2, y + cell.height/2, name,
                    ha='center', va='center', fontsize=8,
                    fontweight='bold', color='white'
                )
        
        # Draw nets
        if show_nets:
            self._draw_nets(positions)
        
        # Set axis limits
        margin = max(self.circuit.chip_width, self.circuit.chip_height) * 0.05
        self.ax.set_xlim(-margin, self.circuit.chip_width + margin)
        self.ax.set_ylim(-margin, self.circuit.chip_height + margin)
        self.ax.set_aspect('equal')
        
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_title(title)
        self.ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self.fig
    
    def _draw_nets(self, positions: Optional[Dict[str, Tuple[float, float]]] = None):
        """Draw nets as lines connecting cells."""
        lines = []
        colors = []
        
        for i, (net_name, net) in enumerate(self.circuit.nets.items()):
            color = LAYER_COLORS[i % len(LAYER_COLORS)]
            
            # Get cell centers
            points = []
            for cell_name in net.cells:
                if cell_name in self.circuit.cells:
                    cell = self.circuit.cells[cell_name]
                    if positions and cell_name in positions:
                        x, y = positions[cell_name]
                    else:
                        x, y = cell.x, cell.y
                    points.append((x + cell.width/2, y + cell.height/2))
            
            # Draw star topology (all connected to centroid)
            if len(points) >= 2:
                cx = sum(p[0] for p in points) / len(points)
                cy = sum(p[1] for p in points) / len(points)
                
                for p in points:
                    lines.append([(cx, cy), p])
                    colors.append(color)
        
        if lines:
            lc = LineCollection(lines, colors=colors, linewidths=1, alpha=0.5)
            self.ax.add_collection(lc)
    
    def plot_heatmap(self,
                     positions: Dict[str, Tuple[float, float]],
                     grid_size: int = 20,
                     metric: str = 'density',
                     title: str = "Placement Heatmap") -> plt.Figure:
        """
        Plot placement density/congestion heatmap.
        
        Args:
            positions: Cell positions
            grid_size: Grid resolution
            metric: 'density' or 'congestion'
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create grid
        cell_width = self.circuit.chip_width / grid_size
        cell_height = self.circuit.chip_height / grid_size
        grid = np.zeros((grid_size, grid_size))
        
        if metric == 'density':
            # Count area in each grid cell
            for name, (x, y) in positions.items():
                if name in self.circuit.cells:
                    cell = self.circuit.cells[name]
                    gx = int(x / cell_width)
                    gy = int(y / cell_height)
                    if 0 <= gx < grid_size and 0 <= gy < grid_size:
                        grid[gy, gx] += cell.width * cell.height
        
        elif metric == 'congestion':
            # Count nets crossing each grid cell
            for net in self.circuit.nets.values():
                points = []
                for cell_name in net.cells:
                    if cell_name in positions:
                        points.append(positions[cell_name])
                
                if len(points) >= 2:
                    min_x = min(p[0] for p in points)
                    max_x = max(p[0] for p in points)
                    min_y = min(p[1] for p in points)
                    max_y = max(p[1] for p in points)
                    
                    for gx in range(int(min_x / cell_width), min(int(max_x / cell_width) + 1, grid_size)):
                        for gy in range(int(min_y / cell_height), min(int(max_y / cell_height) + 1, grid_size)):
                            if 0 <= gx < grid_size and 0 <= gy < grid_size:
                                grid[gy, gx] += 1
        
        # Plot heatmap
        im = ax.imshow(grid, cmap='hot', origin='lower',
                       extent=[0, self.circuit.chip_width, 0, self.circuit.chip_height])
        plt.colorbar(im, ax=ax, label=metric.capitalize())
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig
    
    def plot_training_progress(self,
                               rewards: List[float],
                               losses: List[float],
                               wirelengths: List[float],
                               title: str = "Training Progress") -> plt.Figure:
        """Plot training curves."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Rewards
        axes[0].plot(rewards, alpha=0.5, label='Raw')
        if len(rewards) > 10:
            window = min(50, len(rewards) // 5)
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[0].plot(range(window-1, len(rewards)), smoothed, label='Smoothed')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('Episode Rewards')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Losses
        if losses:
            axes[1].plot(losses)
            axes[1].set_xlabel('Training Step')
            axes[1].set_ylabel('Loss')
            axes[1].set_title('Training Loss')
            axes[1].grid(True, alpha=0.3)
        
        # Wirelength
        if wirelengths:
            axes[2].plot(wirelengths)
            axes[2].set_xlabel('Episode')
            axes[2].set_ylabel('Wirelength')
            axes[2].set_title('Total Wirelength')
            axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig


class GraphVisualizer:
    """Visualize circuit graph and coloring."""
    
    def __init__(self, graph: nx.Graph, figsize: Tuple[int, int] = (10, 10)):
        self.graph = graph
        self.figsize = figsize
    
    def plot_graph(self,
                   coloring: Optional[Dict[str, int]] = None,
                   layout: str = 'spring',
                   title: str = "Circuit Graph") -> plt.Figure:
        """
        Plot circuit graph with optional coloring.
        
        Args:
            coloring: Node coloring dict
            layout: Layout algorithm ('spring', 'kamada_kawai', 'circular')
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Compute layout
        if layout == 'spring':
            pos = nx.spring_layout(self.graph, seed=42)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(self.graph)
        elif layout == 'circular':
            pos = nx.circular_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph, seed=42)
        
        # Node colors
        if coloring:
            node_colors = [LAYER_COLORS[coloring.get(n, 0) % len(LAYER_COLORS)] 
                          for n in self.graph.nodes()]
        else:
            node_colors = [CELL_COLORS['movable']] * self.graph.number_of_nodes()
        
        # Draw graph
        nx.draw_networkx_nodes(self.graph, pos, ax=ax, 
                               node_color=node_colors, 
                               node_size=500, alpha=0.8)
        nx.draw_networkx_edges(self.graph, pos, ax=ax, 
                               alpha=0.5, width=1)
        nx.draw_networkx_labels(self.graph, pos, ax=ax, 
                                font_size=8, font_weight='bold')
        
        ax.set_title(title)
        ax.axis('off')
        
        # Legend for coloring
        if coloring:
            num_colors = len(set(coloring.values()))
            legend_patches = [
                patches.Patch(color=LAYER_COLORS[i % len(LAYER_COLORS)], 
                             label=f'Color {i}')
                for i in range(num_colors)
            ]
            ax.legend(handles=legend_patches, loc='upper right')
        
        plt.tight_layout()
        return fig
    
    def plot_coloring_comparison(self,
                                 colorings: Dict[str, Dict[str, int]],
                                 title: str = "Coloring Comparison") -> plt.Figure:
        """Compare different coloring algorithms."""
        n = len(colorings)
        fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
        
        if n == 1:
            axes = [axes]
        
        pos = nx.spring_layout(self.graph, seed=42)
        
        for ax, (algo_name, coloring) in zip(axes, colorings.items()):
            node_colors = [LAYER_COLORS[coloring.get(n, 0) % len(LAYER_COLORS)] 
                          for n in self.graph.nodes()]
            
            nx.draw_networkx_nodes(self.graph, pos, ax=ax, 
                                   node_color=node_colors, 
                                   node_size=300, alpha=0.8)
            nx.draw_networkx_edges(self.graph, pos, ax=ax, alpha=0.3)
            
            num_colors = len(set(coloring.values()))
            ax.set_title(f'{algo_name}\n({num_colors} colors)')
            ax.axis('off')
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig


def save_figure(fig: plt.Figure, path: str, dpi: int = 150):
    """Save figure to file."""
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    from .graph_parser import create_sample_circuit
    from .graph_coloring import GraphColoring, ColoringAlgorithm
    
    # Create sample circuit
    circuit = create_sample_circuit()
    
    # Test placement visualization
    print("Testing Placement Visualizer...")
    viz = PlacementVisualizer(circuit)
    
    # Random positions
    positions = {
        name: (np.random.rand() * 80, np.random.rand() * 80)
        for name in circuit.cells
    }
    
    fig = viz.plot_placement(positions, title="Random Placement")
    plt.show()
    
    # Test graph visualization
    print("Testing Graph Visualizer...")
    graph_viz = GraphVisualizer(circuit.graph)
    
    coloring = GraphColoring(circuit.graph)
    result = coloring.color(ColoringAlgorithm.DSATUR)
    
    fig = graph_viz.plot_graph(result.coloring, title=f"DSatur Coloring ({result.num_colors} colors)")
    plt.show()
    
    print("Visualization tests complete!")
