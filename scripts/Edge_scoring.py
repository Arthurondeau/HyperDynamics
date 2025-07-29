import os
import hydra
from omegaconf import DictConfig
import networkx as nx
import hypernetx as hnx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, HypergraphConv
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import community as community_louvain  # python-louvain
from xgi.linalg.hypergraph_matrix import incidence_matrix
from src.networks import instantiate_network
from src.dataset_generation import generate_dataset
from src.hypergraph_generation import generate_hypergraph
from tqdm import tqdm
from torch_geometric.utils import from_networkx
from torch_geometric.nn import GCNConv
from itertools import combinations
import xgi
from src.utils.utils import random_walk_P, compute_AUC_U_test, compute_hyperedge_scores, score_walk_matrix

# Hyperedge Prediction Pipeline
"""
Script for the pipeline to generate hypergraph from dataset, perform hyperedge prediction
using random walk based scoring approach on both original hypergraph and hyper clique expansion approaches.
"""

class HyperGCN(nn.Module):
    """
    HyperGCN model using PyTorch Geometric's HypergraphConv layers.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        super(HyperGCN, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build layers using PyTorch Geometric's HypergraphConv
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(HypergraphConv(input_dim, hidden_dim, use_attention=False, heads=1, dropout=dropout))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(HypergraphConv(hidden_dim, hidden_dim, use_attention=False, heads=1, dropout=dropout))
            
        # Output layer
        if num_layers > 1:
            self.layers.append(HypergraphConv(hidden_dim, output_dim, use_attention=False, heads=1, dropout=dropout))
        
        # Batch normalization layers
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim if _ < num_layers - 1 else output_dim))
        
    def forward(self, x, hyperedge_index):
        """
        Forward pass through HypergraphConv layers.
        
        Args:
            x: Node features (N x input_dim)
            hyperedge_index: Hypergraph connectivity in COO format (2 x num_edges)
                           - First row: node indices
                           - Second row: hyperedge indices
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, hyperedge_index)
            x = self.batch_norms[i](x)
            if i < len(self.layers) - 1:  # Don't apply activation to final layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x

class HyperedgePredictionModel(nn.Module):
    """
    Complete model for hyperedge prediction using PyTorch Geometric's HypergraphConv.
    Modified to use multiple parallel predictors for pair processing.
    """
    def __init__(self, input_dim, hidden_dim, embedding_dim, num_layers=2, dropout=0.5, CE=False, num_predictors=4):
        super(HyperedgePredictionModel, self).__init__()
        self.hypergcn = HyperGCN(input_dim, hidden_dim, embedding_dim, num_layers, dropout)
        
        # Multiple parallel predictors instead of single predictor
        self.num_predictors = num_predictors
        self.predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embedding_dim)  # Output embedding instead of single value
            ) for _ in range(num_predictors)
        ])
        
        # Final classifier to convert mean embedding to score
        self.final_classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.CE = CE
        self.max_batch_size = 1000  # Configurable batch size for memory management
             
    def forward(self, x, hyperedge_index, hyperedge_candidates):
        """
        Predict scores for hyperedge candidates.
                 
        Args:
            x: Node features
            hyperedge_index: Hypergraph connectivity in COO format
            hyperedge_candidates: List of hyperedge candidates (each is a list of nodes)
        """
        # Get node embeddings using HypergraphConv
        node_embeddings = self.hypergcn(x, hyperedge_index)
                 
        if self.CE:
            return self._forward_ce_parallel(node_embeddings, hyperedge_candidates)
        else:
            return self._forward_standard(node_embeddings, hyperedge_candidates)
         

    def _forward_ce_parallel(self, node_embeddings, hyperedge_candidates):
        """
        Fully parallelized version of CE computation with multiple parallel predictors.
        """
        
        scores = []
        for hyperedge in hyperedge_candidates:
            # Simple aggregation for standard mode
            if len(hyperedge) == 0:
                scores.append(torch.tensor(0.0, device=node_embeddings.device))
            else:
                hyperedge_embedding = node_embeddings[hyperedge].mean(dim=0)
                pair_scores = []
                for pair in combinations(hyperedge, 2):
                    # Process through multiple predictors and take mean
                    predictor_pair_outputs = []
                    for predictor in self.predictors:
                        pred_pair_embedding = predictor(hyperedge_embedding.unsqueeze(0))
                        predictor_pair_outputs.append(pred_pair_embedding)
                    
                    stacked_outputs = torch.stack(predictor_pair_outputs, dim=1)
                    mean_embedding = stacked_outputs.mean(dim=1)
                    pair_score = self.final_classifier(mean_embedding).squeeze()
                    pair_scores.append(pair_score)
                
                # Keep as tensor, don't convert to float
                final_score = torch.prod(torch.stack(pair_scores))
                scores.append(final_score)  # Keep as tensor
        
        return torch.stack(scores)

    
    def _group_hyperedges_by_size(self, hyperedge_candidates):
        """Group hyperedges by their size for efficient batch processing."""
        hyperedges_by_size = {}
        
        for i, hyperedge in enumerate(hyperedge_candidates):
            size = len(hyperedge)
            if size not in hyperedges_by_size:
                hyperedges_by_size[size] = ([], [])
            hyperedges_by_size[size][0].append(i)  # original indices
            hyperedges_by_size[size][1].append(hyperedge)  # hyperedges
            
        return hyperedges_by_size
    
    def _process_size_2_batch_parallel(self, node_embeddings, hyperedges, device):
        """Process all size-2 hyperedges with parallel predictors."""
        if not hyperedges:
            return torch.empty(0, device=device)
            
        # Stack all hyperedge node indices
        hyperedge_indices = torch.tensor(hyperedges, device=device)  # [batch_size, 2]
        
        # Get embeddings for all hyperedges at once
        batch_embeddings = node_embeddings[hyperedge_indices]  # [batch_size, 2, embedding_dim]
        
        # Compute mean embeddings for all pairs
        pair_embeddings = batch_embeddings.mean(dim=1)  # [batch_size, embedding_dim]
        
        # Process through multiple predictors in parallel
        predictor_outputs = []
        for predictor in self.predictors:
            pred_embeddings = predictor(pair_embeddings)  # [batch_size, embedding_dim]
            predictor_outputs.append(pred_embeddings)
        
        # Stack and compute mean across predictors
        stacked_outputs = torch.stack(predictor_outputs, dim=1)  # [batch_size, num_predictors, embedding_dim]
        mean_embeddings = stacked_outputs.mean(dim=1)  # [batch_size, embedding_dim]
        
        # Final classification
        scores = self.final_classifier(mean_embeddings).squeeze(-1)  # [batch_size]
        
        return scores
    
    def _process_general_size_batch_parallel(self, node_embeddings, hyperedges, indices, device):
        """Process hyperedges of general size with parallel predictors."""
        scores = []
        
        # Process in batches to manage memory
        for batch_start in range(0, len(hyperedges), self.max_batch_size):
            batch_end = min(batch_start + self.max_batch_size, len(hyperedges))
            batch_hyperedges = hyperedges[batch_start:batch_end]
            
            batch_scores = self._process_hyperedge_batch_parallel(node_embeddings, batch_hyperedges, device)
            scores.extend(batch_scores)
        
        return scores
    
    def _process_hyperedge_batch_parallel(self, node_embeddings, hyperedges_batch, device):
        """Process a batch of hyperedges with multiple parallel predictors."""
        batch_scores = []
        
        # Group by number of pairs for efficient processing
        pairs_data = []
        hyperedge_to_pairs_map = []
        
        for hyperedge in hyperedges_batch:
            pairs_idx = list(combinations(range(len(hyperedge)), 2))
            start_idx = len(pairs_data)
            
            for i, j in pairs_idx:
                node_i, node_j = hyperedge[i], hyperedge[j]
                pairs_data.append([node_i, node_j])
            
            hyperedge_to_pairs_map.append((start_idx, len(pairs_data)))
        
        if not pairs_data:
            return [torch.tensor(0.0, device=device) for _ in hyperedges_batch]
        
        # Divide pairs among predictors
        pairs_tensor = torch.tensor(pairs_data, device=device)  # [total_pairs, 2]
        pairs_embeddings = node_embeddings[pairs_tensor]  # [total_pairs, 2, embedding_dim]
        pairs_mean = pairs_embeddings.mean(dim=1)  # [total_pairs, embedding_dim]
        
        # Split pairs_mean into chunks for each predictor
        chunk_size = len(pairs_mean) // len(self.predictors)
        predictor_outputs = []
        
        for i, predictor in enumerate(self.predictors):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < len(self.predictors) - 1 else len(pairs_mean)
            chunk = pairs_mean[start_idx:end_idx]  # Subset of pairs for this predictor
            pred_embeddings = predictor(chunk)  # [chunk_size, embedding_dim]
            predictor_outputs.append(pred_embeddings)
        
        # Stack and compute mean across predictors
        stacked_outputs = torch.stack(predictor_outputs, dim=1)  # [total_pairs, num_predictors, embedding_dim]
        mean_pair_embeddings = stacked_outputs.mean(dim=1)  # [total_pairs, embedding_dim]
        
        # Get final scores for all pairs
        all_pair_scores = self.final_classifier(mean_pair_embeddings).squeeze(-1)  # [total_pairs]
        
        # Compute product for each hyperedge
        for start_idx, end_idx in hyperedge_to_pairs_map:
            if start_idx == end_idx:
                batch_scores.append(torch.tensor(0.0, device=device))
            else:
                hyperedge_pair_scores = all_pair_scores[start_idx:end_idx]
                score = torch.prod(hyperedge_pair_scores)
                batch_scores.append(score)
        
        return batch_scores
    
    def _process_pairs_chunked(self, hyperedge_embeddings, pairs_idx, chunk_size=100):
        """Process pairs in chunks for memory efficiency (fallback method)."""
        all_scores = []
        
        for i in range(0, len(pairs_idx), chunk_size):
            chunk_pairs = pairs_idx[i:i + chunk_size]
            chunk_embeddings = torch.stack([
                hyperedge_embeddings[[pair[0], pair[1]]].mean(dim=0)
                for pair in chunk_pairs
            ])
            
            # Process through multiple predictors and take mean
            predictor_outputs = []
            for predictor in self.predictors:
                pred_embeddings = predictor(chunk_embeddings)
                predictor_outputs.append(pred_embeddings)
            
            stacked_outputs = torch.stack(predictor_outputs, dim=1)
            mean_embeddings = stacked_outputs.mean(dim=1)
            chunk_scores = self.final_classifier(mean_embeddings).squeeze(-1)
            all_scores.append(chunk_scores)
        
        return torch.cat(all_scores)
    
    def _forward_standard(self, node_embeddings, hyperedge_candidates):
        """Standard forward pass for non-CE mode with parallel predictors."""
        scores = []
        for hyperedge in hyperedge_candidates:
            # Simple aggregation for standard mode
            if len(hyperedge) == 0:
                scores.append(torch.tensor(0.0, device=node_embeddings.device))
            else:
                hyperedge_embedding = node_embeddings[hyperedge].mean(dim=0)
                
                # Process through multiple predictors and take mean
                predictor_outputs = []
                for predictor in self.predictors:
                    pred_embedding = predictor(hyperedge_embedding.unsqueeze(0))
                    predictor_outputs.append(pred_embedding)
                stacked_outputs = torch.stack(predictor_outputs, dim=1)
                mean_embedding = stacked_outputs.mean(dim=1)
                score = self.final_classifier(mean_embedding).squeeze()
                scores.append(score)
        return torch.stack(scores)


def create_negative_samples(existing_hyperedges, num_nodes, alpha=0.5, beta=1):
    """
    Create negative hyperedge samples that don't exist in the original hypergraph.
    """
    negative_samples = []
    existing_set = set()
    
    # Convert existing hyperedges to set of frozensets for fast lookup
    for hedge in existing_hyperedges:
        existing_set.add(frozenset(hedge))
    
    num_samples = int(len(existing_hyperedges) * beta)

    while len(negative_samples) < num_samples:
        # Random hyperedge size
        hedge_size = np.random.randint(min_size, max_size + 1)
        # Random nodes
        nodes = np.random.choice(num_nodes, hedge_size, replace=False)
        hedge = frozenset(nodes)
        
        # Check if this hyperedge doesn't exist
        if hedge not in existing_set and len(hedge) >= min_size:
            negative_samples.append(list(nodes))
            
    return negative_samples

def incidence_to_hyperedge_index(incidence_matrix):
    """
    Convert incidence matrix to PyTorch Geometric hyperedge_index format.
    
    Args:
        incidence_matrix: Binary matrix (N x E) where N=nodes, E=hyperedges
        
    Returns:
        hyperedge_index: COO format tensor (2 x num_connections)
                        - First row: node indices
                        - Second row: hyperedge indices
    """
    # Find non-zero entries (node, hyperedge) pairs
    nodes, hyperedges = torch.where(incidence_matrix == 1)
    
    # Stack to create hyperedge_index in COO format
    hyperedge_index = torch.stack([nodes, hyperedges], dim=0)
    return hyperedge_index

def train_hyperedge_prediction(model, train_pos, train_neg, x, hyperedge_index, 
                             epochs=1, lr=0.01):
    """
    Train the hyperedge prediction model using PyTorch Geometric's HypergraphConv.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    
    model.train()
    for epoch in tqdm(range(epochs), desc="Training Progress"):
        optimizer.zero_grad()
        
        # Positive samples
        pos_scores = model(x, hyperedge_index, train_pos)
        pos_labels = torch.ones(len(train_pos))
        
        # Negative samples  
        neg_scores = model(x, hyperedge_index, train_neg)
        neg_labels = torch.zeros(len(train_neg))
        
        # Combine scores and labels
        all_scores = torch.cat([pos_scores.squeeze(), neg_scores.squeeze()])
        all_labels = torch.cat([pos_labels, neg_labels])
        
        # Compute loss
        loss = criterion(all_scores, all_labels)
        loss.backward()
        optimizer.step()
        print(f"Hypergraph Epoch {epoch}, Loss: {loss.item():.4f}")

def evaluate_hyperedge_prediction(model, test_pos, test_neg, x, hyperedge_index):
    """
    Evaluate the hyperedge prediction model using PyTorch Geometric's HypergraphConv.
    """
    model.eval()
    with torch.no_grad():
        # Positive samples
        pos_scores = model(x, hyperedge_index, test_pos)
        pos_labels = torch.ones(len(test_pos))
        
        # Negative samples
        neg_scores = model(x, hyperedge_index, test_neg)  
        neg_labels = torch.zeros(len(test_neg))
        
        # Combine
        all_scores = torch.cat([pos_scores.squeeze(), neg_scores.squeeze()])
        all_labels = torch.cat([pos_labels, neg_labels])
        
        # Compute metrics
        auc = roc_auc_score(all_labels.numpy(), all_scores.numpy())
        ap = average_precision_score(all_labels.numpy(), all_scores.numpy())
        
    return auc, ap



def hypergraph_to_hyper_clique_graph(H,node_dict):
    """
    Convert a hypergraph to its clique expansion.
    Each 2-node combination in a hyperedge becomes a hyperedge in the clique-expanded graph.

    Args:
        H (xgi.Hypergraph): The input hypergraph.
        node_dict (dict): Mapping of original node IDs to new node IDs.
    Returns:
        CE (xgi.Hypergraph): Clique-expanded hypergraph with 2-node edges.
    """
    CE = xgi.Hypergraph()
    matrix_incidence, node_ids, _ = incidence_matrix(H, sparse=False, index=True)

    unique_pairs = set()

    for hedge in matrix_incidence.T:
        node_indices = [i for i, val in enumerate(hedge) if val == 1]
        node_pairs = combinations(node_indices, 2)
        for i, j in node_pairs:
            a = node_ids[i]
            b = node_ids[j]
            pair = tuple(sorted([a, b]))  # consistent ordering
            unique_pairs.add(pair)

    # Add edges to CE
    for a, b in unique_pairs:
        CE.add_edge([a, b])

    print(f"Hyper Clique expansion graph - Nodes: {len(CE.nodes)}, Edges: {len(CE.edges)}")

    # --- Identify missing nodes ---
    original_nodes = set(H.nodes)
    clique_nodes = set(CE.nodes)
    missing_nodes = original_nodes - clique_nodes

    if missing_nodes:
        print(f"\n⚠️  {len(missing_nodes)} nodes are missing in the clique-expanded graph:")
        for node in missing_nodes:
            print(f" - {node}")
    else:
        print(" All nodes from the original hypergraph are included in the clique expansion.")

    return CE



def hypergraph_to_2uniform_hypergraph(H, node_dict):
    """
    Convert hypergraph to 2-uniform hypergraph via clique expansion.
    Each hyperedge becomes multiple 2-uniform hyperedges (one for each pair).
    This maintains the hypergraph formalism while expanding higher-order edges.
    """
    import xgi
    
    H_2uniform = xgi.Hypergraph()
    H_2uniform.add_nodes_from(node_dict.values())
    
    unique_pairs = set()  # Avoid duplicate pairs from different hyperedges
    
    for hedge_id in H.edges:
        nodes = [node_dict[node] for node in H.edges.members(hedge_id)]
        # Create 2-uniform hyperedges for all pairs
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                pair = tuple(sorted([nodes[i], nodes[j]]))
                unique_pairs.add(pair)
    
    # Add all unique pairs as 2-uniform hyperedges
    H_2uniform.add_edges_from(unique_pairs)
    print(f"2-uniform hypergraph with - Nodes: {len(H_2uniform.nodes)}, Edges: {len(H_2uniform.edges)}")
    return H_2uniform

def run_hypergraph_prediction_pipeline(H, train_pos, train_neg, test_pos, test_neg, approach_name):
    """
    Run hyperedge prediction pipeline on a given hypergraph using HyperGCN.
    
    Args:
        H: The hypergraph to run prediction on
        train_pos, train_neg, test_pos, test_neg: Train/test splits
        approach_name: Name for logging purposes
        
    Returns:
        auc, ap: Evaluation metrics
    """
    print(f"\n" + "=" * 60)
    print(f"{approach_name.upper()} APPROACH - PyTorch Geometric HypergraphConv")
    print("=" * 60)
    
    # Get hypergraph properties
    num_nodes = len(H.nodes)
    hyperedges = H.edges
    
    # Create node mapping for consistent indexing
    node_dict = {node: idx for idx, node in enumerate(H.nodes)}
    
    # Get incidence matrix and convert to PyTorch Geometric format
    matrix_incidence, rowdict, coldict = incidence_matrix(H, sparse=False, index=True)
    
    # Convert to tensors and PyTorch Geometric format
    incidence_tensor = torch.FloatTensor(matrix_incidence)
    hyperedge_index = incidence_to_hyperedge_index(incidence_tensor)
    node_features = torch.eye(num_nodes, dtype=torch.float)  # Identity features
    
    print(f"Hyperedge index shape: {hyperedge_index.shape}")
    print(f"Number of node-hyperedge connections: {hyperedge_index.shape[1]}")
    
    if  approach_name == "Hyper Clique Expansion":
        CE = True
        # Initialize HypergraphConv model with parallel predictors
        hypergcn_model = HyperedgePredictionModel(
            input_dim=num_nodes,
            hidden_dim=64,
            embedding_dim=32,
            num_layers=2,
            dropout=0.5,
            CE=CE,
            num_predictors=20  # Number of parallel predictors
        )
    else:
        CE = False
        # Initialize HypergraphConv model with parallel predictors
        hypergcn_model = HyperedgePredictionModel(
            input_dim=num_nodes,
            hidden_dim=64,
            embedding_dim=32,
            num_layers=2,
            dropout=0.5,
            CE=CE,
            num_predictors=1  # Number of parallel predictors
        )
    print(f"\nTraining {approach_name} HypergraphConv model...")
    train_hyperedge_prediction(
        hypergcn_model, train_pos, train_neg, 
        node_features, hyperedge_index, epochs=1
    )
    
    # Evaluate HypergraphConv
    auc, ap = evaluate_hyperedge_prediction(
        hypergcn_model, test_pos, test_neg, node_features, hyperedge_index
    )
    
    print(f"\n{approach_name} HypergraphConv Results:")
    print(f"AUC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    
    return auc, ap

def run_clique_hypergraph_prediction_pipeline(H, train_pos, train_neg, test_pos, test_neg, approach_name="Clique_Hypergraph"):
    """
    Run hyperedge prediction pipeline on a given clique hypergraph using HyperGCN.
    
    Args:
        H: The hypergraph to run prediction on
        train_pos, train_neg, test_pos, test_neg: Train/test splits
        approach_name: Name for logging purposes
        
    Returns:
        auc, ap: Evaluation metrics
    """
    print(f"\n" + "=" * 60)
    print(f"{approach_name.upper()} APPROACH - PyTorch Geometric HypergraphConv")
    print("=" * 60)
    
    # Get hypergraph properties
    num_nodes = len(H.nodes)
    hyperedges = H.edges
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of hyperedges: {len(hyperedges)}")
    
    # Create node mapping for consistent indexing
    node_dict = {node: idx for idx, node in enumerate(H.nodes)}
    
    # Get incidence matrix and convert to PyTorch Geometric format
    matrix_incidence, rowdict, coldict = incidence_matrix(H, sparse=False, index=True)
    print(f"Incidence matrix shape: {matrix_incidence.shape}")
    
    # Convert to tensors and PyTorch Geometric format
    incidence_tensor = torch.FloatTensor(matrix_incidence)
    hyperedge_index = incidence_to_hyperedge_index(incidence_tensor)
    node_features = torch.eye(num_nodes, dtype=torch.float)  # Identity features
    
    print(f"Hyperedge index shape: {hyperedge_index.shape}")
    print(f"Number of node-hyperedge connections: {hyperedge_index.shape[1]}")
    
    
    # Initialize HypergraphConv model with parallel predictors
    hypergcn_model = HyperedgePredictionModel(
        input_dim=num_nodes,
        hidden_dim=64,
        embedding_dim=32,
        num_layers=2,
        dropout=0.5,
        num_predictors=4  # Number of parallel predictors
    )
    
    print(f"\nTraining {approach_name} HypergraphConv model...")
    train_hyperedge_prediction(
        hypergcn_model, train_pos, train_neg, 
        node_features, hyperedge_index, epochs=1
    )
    
    # Evaluate HypergraphConv
    auc, ap = evaluate_hyperedge_prediction(
        hypergcn_model, test_pos, test_neg, node_features, hyperedge_index
    )
    
    print(f"\n{approach_name} HypergraphConv Results:")
    print(f"AUC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    
    return auc, ap

@hydra.main(config_path="../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Complete hyperedge prediction pipeline using HyperGCN on both original hypergraph 
    and hyper clique expansion approaches.
    
    Args:
        cfg (DictConfig): Configuration object loaded by Hydra.
    """
    print("=" * 60)
    print("HYPEREDGE PREDICTION PIPELINE")
    print("=" * 60)
    
    ## Generate the original hypergraph
    H, R, W, cables_entities = generate_hypergraph(cfg)

    ## Compute the transition matrix based on the EDVW Random Walk 
    P = random_walk_P(R,W)
    print(f"Transition matrix P computed with shape: {P.shape}")
    # ===================================================================


    print(f"Hypergraph instantiated from dataset: {cfg.networks.dataset_name}")
    print(f"Original Hypergraph: {H}")
    
    # Get original hypergraph properties
    num_nodes = len(H.nodes)
    hyperedges = H.edges
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of hyperedges: {len(hyperedges)}")
    
    # ===================================================================
    # PREPARE SHARED TRAIN/TEST SPLITS
    # ===================================================================
    print("\n" + "=" * 60)
    print("PREPARING SHARED TRAIN/TEST SPLITS")
    print("=" * 60)
    
    node_dict = {node: idx for idx, node in enumerate(H.nodes)}
    node_dict_reverse = {idx: node for idx, node in enumerate(H.nodes)}


    # Prepare positive samples (existing hyperedges)
    pos_samples = [[node_dict[node] for node in H.edges.members(hedge)] for hedge in hyperedges if len(H.edges.members(hedge)) >= 2]

    # Ratio used for training
    ratio = 0.05
    pos_samples = pos_samples[:int(len(pos_samples) * ratio)]
    neg_samples = create_negative_samples(pos_samples, num_nodes, len(pos_samples))
    
    # Split data ONCE - these splits will be used by both approaches
    train_pos, test_pos = train_test_split(pos_samples, test_size=0.2, random_state=42)
    train_neg, test_neg = train_test_split(neg_samples, test_size=0.2, random_state=42)
    
    print(f"Training positive samples: {len(train_pos)}")
    print(f"Training negative samples: {len(train_neg)}")
    print(f"Test positive samples: {len(test_pos)}")
    print(f"Test negative samples: {len(test_neg)}")
    
    # ===================================================================
    # COMPUTE HYPEREDGE SCORES + AUC EVALUATION
    # ===================================================================
    print("\n" + "=" * 60)
    print("COMPUTING SCORES & AUC USING GENERALIZED JS DIVERGENCE")
    print("=" * 60)

    # Compute Score Matrix S 
    S = score_walk_matrix(P,K=100)

    # Compute scores
    pos_scores = compute_hyperedge_scores(train_pos + test_pos, S)
    neg_scores = compute_hyperedge_scores(train_neg + test_neg, S)

    # Keep only test scores for AUC
    test_pos_scores = pos_scores[len(train_pos):]
    test_neg_scores = neg_scores[len(train_neg):]

    # Compute AUC using Mann–Whitney U Test
    U, _ = compute_AUC_U_test(test_pos_scores, test_neg_scores, alternative='greater')
    auc = U / (len(test_pos_scores) * len(test_neg_scores))

    print(f"\nAUC based on GJS divergence with Hypergraph: {auc:.4f}")
    
    # ===================================================================
    # 2. HYPER CLIQUE EXPANSION APPROACH
    # ===================================================================
    print("\n" + "=" * 60)
    print("CREATING HYPER CLIQUE EXPANSION HYPERGRAPH")
    print("=" * 60)
    
    # Convert original hypergraph to hyper clique expansion hypergraph
    CE = hypergraph_to_hyper_clique_graph(H, node_dict_reverse)
    #H2 = hypergraph_to_2uniform_hypergraph(H, node_dict)
    
    # Run hypergraph prediction on hyper clique expansion
    clique_auc, clique_ap = run_hypergraph_prediction_pipeline(
        CE, train_pos, train_neg, test_pos, test_neg, 
        "Hyper Clique Expansion"
    )
    
    # ===================================================================
    # COMPARISON RESULTS
    # ===================================================================
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(f"Original Hypergraph           - AUC: {original_auc:.4f}, AP: {original_ap:.4f}")
    print(f"Hyper Clique Expansion        - AUC: {clique_auc:.4f}, AP: {clique_ap:.4f}")
    
    improvement_auc = ((original_auc - clique_auc) / clique_auc) * 100 if clique_auc > 0 else 0
    improvement_ap = ((original_ap - clique_ap) / clique_ap) * 100 if clique_ap > 0 else 0
    
    print(f"\nOriginal Hypergraph vs Hyper Clique Expansion:")
    print(f"AUC Improvement: {improvement_auc:+.2f}%")
    print(f"AP Improvement: {improvement_ap:+.2f}%")

# ===================================================================

# Entry point of the script
if __name__ == "__main__":
    main()