"""
Graph Neural Network Encoder
Encodes circuit graph into embeddings for RL agent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

import networkx as nx
import numpy as np


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer (GAT).
    Computes attention-weighted aggregation of neighbor features.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 num_heads: int = 4, dropout: float = 0.1,
                 concat: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        
        # Weight matrices for each head
        self.W = nn.Parameter(torch.zeros(num_heads, in_features, out_features))
        nn.init.xavier_uniform_(self.W)
        
        # Attention parameters
        self.a = nn.Parameter(torch.zeros(num_heads, 2 * out_features, 1))
        nn.init.xavier_uniform_(self.a)
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features [batch, num_nodes, in_features]
            adj: Adjacency matrix [batch, num_nodes, num_nodes]
            
        Returns:
            Updated node features [batch, num_nodes, out_features * num_heads]
        """
        batch_size, num_nodes, _ = x.shape
        
        # Linear transformation for each head
        # x: [batch, nodes, in] -> [batch, heads, nodes, out]
        h = torch.einsum('bni,hio->bhno', x, self.W)
        
        # Compute attention coefficients
        # [batch, heads, nodes, 1, out] and [batch, heads, 1, nodes, out]
        h_i = h.unsqueeze(3)  # [batch, heads, nodes, 1, out]
        h_j = h.unsqueeze(2)  # [batch, heads, 1, nodes, out]
        
        # Concatenate and compute attention
        h_cat = torch.cat([
            h_i.expand(-1, -1, -1, num_nodes, -1),
            h_j.expand(-1, -1, num_nodes, -1, -1)
        ], dim=-1)  # [batch, heads, nodes, nodes, 2*out]
        
        e = torch.einsum('bhnmo,hoi->bhnm', h_cat, self.a).squeeze(-1)
        e = self.leaky_relu(e)
        
        # Mask non-adjacent nodes
        mask = (adj == 0).unsqueeze(1)  # [batch, 1, nodes, nodes]
        e = e.masked_fill(mask, float('-inf'))
        
        # Attention weights
        alpha = F.softmax(e, dim=-1)
        alpha = self.dropout(alpha)
        
        # Weighted sum
        out = torch.einsum('bhnm,bhmo->bhno', alpha, h)
        
        if self.concat:
            # Concatenate heads
            out = out.permute(0, 2, 1, 3).contiguous()
            out = out.view(batch_size, num_nodes, -1)
        else:
            # Average heads
            out = out.mean(dim=1)
        
        return out


class GNNEncoder(nn.Module):
    """
    Graph Neural Network encoder for circuit graphs.
    Uses GAT layers to produce node and graph embeddings.
    """
    
    def __init__(self, 
                 node_features: int = 6,
                 hidden_dim: int = 64,
                 output_dim: int = 128,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        
        self.node_features = node_features
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_proj = nn.Linear(node_features, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            self.gat_layers.append(
                GraphAttentionLayer(in_dim, hidden_dim, num_heads, dropout)
            )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim * num_heads, output_dim)
        
        # Graph-level pooling
        self.graph_pool = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
        
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode circuit graph.
        
        Args:
            x: Node features [batch, num_nodes, node_features]
            adj: Adjacency matrix [batch, num_nodes, num_nodes]
            
        Returns:
            node_embeddings: [batch, num_nodes, output_dim]
            graph_embedding: [batch, output_dim]
        """
        # Input projection
        h = self.input_proj(x)
        h = F.relu(h)
        
        # GAT layers with residual connections
        for gat in self.gat_layers:
            h_new = gat(h, adj)
            h_new = F.elu(h_new)
            h_new = self.dropout(h_new)
            
            # Residual connection (with projection if needed)
            if h.shape[-1] != h_new.shape[-1]:
                h = h_new
            else:
                h = h + h_new
        
        # Output projection
        node_embeddings = self.output_proj(h)
        node_embeddings = self.layer_norm(node_embeddings)
        
        # Graph-level embedding (mean pooling)
        graph_embedding = node_embeddings.mean(dim=1)
        graph_embedding = self.graph_pool(graph_embedding)
        
        return node_embeddings, graph_embedding


def nx_to_tensor(graph: nx.Graph, 
                 feature_keys: list = ['width', 'height', 'x', 'y', 'fixed', 'area']
                 ) -> Tuple[torch.Tensor, torch.Tensor, list]:
    """
    Convert NetworkX graph to PyTorch tensors.
    
    Returns:
        features: Node feature tensor
        adj: Adjacency matrix
        node_order: List of node names in order
    """
    nodes = list(graph.nodes())
    n = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Extract features
    features = np.zeros((n, len(feature_keys)))
    for i, node in enumerate(nodes):
        data = graph.nodes[node]
        for j, key in enumerate(feature_keys):
            features[i, j] = data.get(key, 0.0)
    
    # Normalize features
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)
    
    # Adjacency matrix
    adj = np.zeros((n, n))
    for u, v in graph.edges():
        i, j = node_to_idx[u], node_to_idx[v]
        weight = graph[u][v].get('weight', 1)
        adj[i, j] = weight
        adj[j, i] = weight
    
    # Add self-loops
    adj = adj + np.eye(n)
    
    return (
        torch.FloatTensor(features),
        torch.FloatTensor(adj),
        nodes
    )


if __name__ == "__main__":
    # Test GNN encoder
    print("Testing GNN Encoder...")
    
    # Create sample graph
    G = nx.random_geometric_graph(20, 0.3)
    for node in G.nodes():
        G.nodes[node]['width'] = np.random.rand() * 10
        G.nodes[node]['height'] = np.random.rand() * 10
        G.nodes[node]['x'] = np.random.rand() * 100
        G.nodes[node]['y'] = np.random.rand() * 100
        G.nodes[node]['fixed'] = 0
        G.nodes[node]['area'] = G.nodes[node]['width'] * G.nodes[node]['height']
    
    # Convert to tensors
    features, adj, nodes = nx_to_tensor(G)
    features = features.unsqueeze(0)  # Add batch dimension
    adj = adj.unsqueeze(0)
    
    print(f"Input shape: features={features.shape}, adj={adj.shape}")
    
    # Create and run encoder
    encoder = GNNEncoder(node_features=6, hidden_dim=32, output_dim=64)
    node_emb, graph_emb = encoder(features, adj)
    
    print(f"Output shape: node_emb={node_emb.shape}, graph_emb={graph_emb.shape}")
    print("GNN Encoder test passed!")
