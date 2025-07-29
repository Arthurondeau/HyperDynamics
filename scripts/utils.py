import os
import torch
import random
import numpy as np
import xgi
from itertools import combinations
from xgi.linalg.hypergraph_matrix import incidence_matrix
import networkx as nx
import pandas as pd

def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_synthetic_hypergraph(num_nodes: int = 100, num_hyperedges: int = 50, 
                              min_edge_size: int = 2, max_edge_size: int = 5,
                              seed: int = 42) -> xgi.Hypergraph:
    """
    Create a synthetic hypergraph for testing.
    
    Args:
        num_nodes: Number of nodes in the hypergraph
        num_hyperedges: Number of hyperedges to create
        min_edge_size: Minimum size of hyperedges
        max_edge_size: Maximum size of hyperedges
        seed: Random seed for reproducibility
        
    Returns:
        xgi.Hypergraph: Generated hypergraph
    """
    set_seed(seed)
    
    H = xgi.Hypergraph()
    
    # Add nodes
    H.add_nodes_from(range(num_nodes))
    
    # Generate hyperedges
    hyperedges = []
    for _ in range(num_hyperedges):
        edge_size = np.random.randint(min_edge_size, max_edge_size + 1)
        nodes = np.random.choice(num_nodes, edge_size, replace=False)
        hyperedges.append(list(nodes))
    
    # Add hyperedges to the hypergraph
    H.add_edges_from(hyperedges)
    
    return H


def load_real_hypergraph(path_folder: str,dataset_name: str) -> xgi.Hypergraph : 

    """
    Generate a hypergraph from a file.

    Args:
        path_file (str): Path to the folder containing the csv data.
        dataset_name (str): Name of the dataset to be used for creating the hypergraph. 
    Returns:
        xgi.Hypergraph: The generated hypergraph.
    """
    # Find the CSV file in the folder
    csv_files = [f for f in os.listdir(path_folder) if f.endswith('.csv')]
    if len(csv_files) != 1:
        raise ValueError("The folder must contain exactly one CSV file.")
    
    # Load the hypergraph from the file
    file_path = os.path.join(path_folder, csv_files[0])
    dataframe = pd.read_csv(file_path)
    
    if dataset_name == 'WORLDREP':
        countries_groups = []
        # Create a hypergraph where each EventID corresponds to a hyperedge
        for event_id, group in dataframe.groupby("EventID"):
            countries = group[["Country1", "Country2"]].values.flatten()
            countries = [country for country in countries if pd.notna(country)]  # Remove NaN values
            countries_groups.append(countries)

        # Create the hypergraph 
        H = xgi.Hypergraph()
        # add hyperedges (countries) to the hypergraph
        H.add_edges_from(countries_groups)
        print(f"Hypergraph created with {len(countries_groups)} hyperedges.")

    elif dataset_name == 'US_Cables':
        cable_entities = []
        confidential_cable = 0
        unclassified_cable = 0
        for _, cable in dataframe.iterrows():
            # Extract the 'To' column for each cable
            to_column_value = cable['To']
            # Split the 'To' field into entities and strip whitespace
            entities = [entity.strip() for entity in str(cable['To']).split('|')]
            # Ignore Cable with no identified receiver
            if len(entities) != 1:
                cable_entities.append(entities)
        
        ## Create a hypergraph where each country correspond to a node and each cables including those countries correspond to a hyperedge
        H = xgi.Hypergraph()
        # add hyperedges (cables) to the hypergraph
        H.add_edges_from(cable_entities)
        print(f"US Cables Hypergraph created with {len(cable_entities)} hyperedges.")

    return H


def generate_hypergraph_from_config(config):
    """
    Generate hypergraph based on configuration.
    This is a placeholder function that should be adapted based on your specific needs.
    """
    if hasattr(config, 'networks') and hasattr(config.networks, 'dataset_name'):
        dataset_name = config.networks.dataset_name
        return load_real_hypergraph(dataset_name)
    else:
        return create_synthetic_hypergraph()


def hypergraph_statistics(H: xgi.Hypergraph) -> dict:
    """
    Compute basic statistics of a hypergraph.
    
    Args:
        H: Input hypergraph
        
    Returns:
        dict: Dictionary containing hypergraph statistics
    """
    stats = {
        'num_nodes': len(H.nodes),
        'num_hyperedges': len(H.edges),
        'avg_node_degree': np.mean([H.degree(node) for node in H.nodes]) if H.nodes else 0,
        'avg_hyperedge_size': np.mean([len(H.edges.members(edge)) for edge in H.edges]) if H.edges else 0,
        'min_hyperedge_size': min([len(H.edges.members(edge)) for edge in H.edges]) if H.edges else 0,
        'max_hyperedge_size': max([len(H.edges.members(edge)) for edge in H.edges]) if H.edges else 0,
    }
    
    return stats


def print_hypergraph_info(H: xgi.Hypergraph, name: str = "Hypergraph"):
    """
    Print information about a hypergraph.
    """
    stats = hypergraph_statistics(H)
    
    print(f"\n{name} Statistics:")
    print("=" * 50)
    print(f"Number of nodes: {stats['num_nodes']}")
    print(f"Number of hyperedges: {stats['num_hyperedges']}")
    print(f"Average node degree: {stats['avg_node_degree']:.2f}")
    print(f"Average hyperedge size: {stats['avg_hyperedge_size']:.2f}")
    print(f"Min hyperedge size: {stats['min_hyperedge_size']}")
    print(f"Max hyperedge size: {stats['max_hyperedge_size']}")
    print("=" * 50)


def save_model_checkpoint(model, filepath: str):
    """
    Save model checkpoint.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"Model saved to {filepath}")


def load_model_checkpoint(model, filepath: str):
    """
    Load model checkpoint.
    """
    if os.path.exists(filepath):
        model.load_state_dict(torch.load(filepath))
        print(f"Model loaded from {filepath}")
    else:
        print(f"Checkpoint file {filepath} not found.")


def compare_results(results_dict: dict):
    """
    Compare results from different approaches.
    
    Args:
        results_dict: Dictionary containing results from different methods
    """
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    
    for method_name, results in results_dict.items():
        auc = results.get('test_auc', 0)
        ap = results.get('test_ap', 0)
        print(f"{method_name:<30} - AUC: {auc:.4f}, AP: {ap:.4f}")
    
    # Find best performing method
    if len(results_dict) > 1:
        best_auc_method = max(results_dict.keys(), key=lambda x: results_dict[x].get('test_auc', 0))
        best_ap_method = max(results_dict.keys(), key=lambda x: results_dict[x].get('test_ap', 0))
        
        print(f"\nBest AUC: {best_auc_method} ({results_dict[best_auc_method]['test_auc']:.4f})")
        print(f"Best AP:  {best_ap_method} ({results_dict[best_ap_method]['test_ap']:.4f})")


def create_experiment_directory(base_dir: str = "experiments") -> str:
    """
    Create a unique directory for the current experiment.
    """
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"exp_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


class EarlyStopping:
    """
    Early stopping utility class.
    """
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'max':
            if score <= self.best_score + self.min_delta:
                self.counter += 1
            else:
                self.best_score = score
                self.counter = 0
        else:  # mode == 'min'
            if score >= self.best_score - self.min_delta:
                self.counter += 1
            else:
                self.best_score = score
                self.counter = 0
                
        if self.counter >= self.patience:
            self.early_stop = True
            
        return self.early_stop