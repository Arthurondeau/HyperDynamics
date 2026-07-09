import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import train_test_split
from itertools import combinations
import xgi
from xgi.linalg.hypergraph_matrix import incidence_matrix


class HyperedgeDataset(Dataset):
    """
    Dataset for hyperedge prediction.
    """
    def __init__(self, pos_samples, neg_samples, node_features, hyperedge_index):
        self.pos_samples = pos_samples
        self.neg_samples = neg_samples
        self.node_features = node_features
        self.hyperedge_index = hyperedge_index
        
    def __len__(self):
        return 1  # Single batch containing all samples
    
    def __getitem__(self, idx):
        return (
            self.node_features,
            self.hyperedge_index,
            self.pos_samples,
            self.neg_samples
        )


class HypergraphDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for hypergraph data.
    """
    def __init__(
        self,
        hypergraph: xgi.Hypergraph,
        batch_size: int = 1,
        test_split: float = 0.2,
        val_split: float = 0.2,
        ratio: float = 0.05,
        min_hyperedge_size: int = 2,
        max_hyperedge_size: int = 5,
        num_workers: int = 0,
        random_seed: int = 42,
        use_clique_expansion: bool = False
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['hypergraph'])
        
        self.hypergraph = hypergraph
        self.batch_size = batch_size
        self.test_split = test_split
        self.val_split = val_split
        self.ratio = ratio
        self.min_hyperedge_size = min_hyperedge_size
        self.max_hyperedge_size = max_hyperedge_size
        self.num_workers = num_workers
        self.random_seed = random_seed
        self.use_clique_expansion = use_clique_expansion
        
        # Data attributes
        self.num_nodes = None
        self.node_features = None
        self.hyperedge_index = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def setup(self, stage=None):
        """
        Setup data for training, validation, and testing.
        """
        if stage == "fit" or stage is None:
            self._prepare_data()
            self._create_train_val_datasets()
            
        if stage == "test" or stage is None:
            if self.train_dataset is None:
                self._prepare_data()
            self._create_test_dataset()
    
    def _prepare_data(self):
        """
        Prepare the hypergraph data for training.
        """
        H = self.hypergraph
        
        # Convert to clique expansion if needed
        if self.use_clique_expansion:
            H = self._hypergraph_to_clique_expansion(H)
        
        # Get hypergraph properties
        self.num_nodes = len(H.nodes)
        hyperedges = H.edges
        
        # Create node mapping for consistent indexing
        node_dict = {node: idx for idx, node in enumerate(H.nodes)}
        
        # Get incidence matrix and convert to PyTorch Geometric format
        matrix_incidence, _, _ = incidence_matrix(H, sparse=False, index=True)
        
        # Convert to tensors
        incidence_tensor = torch.FloatTensor(matrix_incidence)
        self.hyperedge_index = self._incidence_to_hyperedge_index(incidence_tensor)
        self.node_features = torch.eye(self.num_nodes, dtype=torch.float)  # Identity features
        
        # Prepare positive samples (existing hyperedges)
        pos_samples = [
            [node_dict[node] for node in H.edges.members(hedge)] 
            for hedge in hyperedges 
            if len(H.edges.members(hedge)) >= self.min_hyperedge_size
        ]
        
        # Apply ratio to limit dataset size
        pos_samples = pos_samples[:int(len(pos_samples) * self.ratio)]
        
        # Create negative samples
        neg_samples = self._create_negative_samples(
            pos_samples, self.num_nodes, len(pos_samples)
        )
        
        # Store the full positive and negative samples
        self.all_pos_samples = pos_samples
        self.all_neg_samples = neg_samples
        
    def _create_train_val_datasets(self):
        """
        Create training and validation datasets.
        """
        # Split positive and negative samples
        train_pos, temp_pos = train_test_split(
            self.all_pos_samples, 
            test_size=(self.test_split + self.val_split),
            random_state=self.random_seed
        )
        val_pos, test_pos = train_test_split(
            temp_pos,
            test_size=(self.test_split / (self.test_split + self.val_split)),
            random_state=self.random_seed
        )
        
        train_neg, temp_neg = train_test_split(
            self.all_neg_samples,
            test_size=(self.test_split + self.val_split),
            random_state=self.random_seed
        )
        val_neg, test_neg = train_test_split(
            temp_neg,
            test_size=(self.test_split / (self.test_split + self.val_split)),
            random_state=self.random_seed
        )
        
        # Create datasets
        self.train_dataset = HyperedgeDataset(
            train_pos, train_neg, self.node_features, self.hyperedge_index
        )
        self.val_dataset = HyperedgeDataset(
            val_pos, val_neg, self.node_features, self.hyperedge_index
        )
        self.test_pos = test_pos
        self.test_neg = test_neg
        
    def _create_test_dataset(self):
        """
        Create test dataset.
        """
        self.test_dataset = HyperedgeDataset(
            self.test_pos, self.test_neg, self.node_features, self.hyperedge_index
        )
    
    def _hypergraph_to_clique_expansion(self, H):
        """
        Convert hypergraph to hyper clique expansion graph.
        """
        CE = xgi.Hypergraph()
        matrix_incidence, _, _ = incidence_matrix(H, sparse=False, index=True)
        unique_edges = set()
        
        node_dict_reverse = {idx: node for idx, node in enumerate(H.nodes)}
        
        for idx, hedge in enumerate(matrix_incidence.T):
            nodes = [idx for idx, val in enumerate(hedge) if val == 1]
            # Compute all pair combinations of nodes in the hyperedge
            node_pairs = combinations(nodes, 2)
            for pair in node_pairs:
                unique_edges.add((node_dict_reverse[pair[0]], node_dict_reverse[pair[1]]))
        
        CE.add_edges_from(unique_edges)
        return CE
    
    def _incidence_to_hyperedge_index(self, incidence_matrix):
        """
        Convert incidence matrix to PyTorch Geometric hyperedge_index format.
        """
        # Find non-zero entries (node, hyperedge) pairs
        nodes, hyperedges = torch.where(incidence_matrix == 1)
        
        # Stack to create hyperedge_index in COO format
        hyperedge_index = torch.stack([nodes, hyperedges], dim=0)
        return hyperedge_index
    
    def _create_negative_samples(self, existing_hyperedges, num_nodes, num_samples):
        """
        Create negative hyperedge samples that don't exist in the original hypergraph.
        """
        negative_samples = []
        existing_set = set()
        
        # Convert existing hyperedges to set of frozensets for fast lookup
        for hedge in existing_hyperedges:
            existing_set.add(frozenset(hedge))
        
        while len(negative_samples) < num_samples:
            # Random hyperedge size
            hedge_size = np.random.randint(self.min_hyperedge_size, self.max_hyperedge_size + 1)
            # Random nodes
            nodes = np.random.choice(num_nodes, hedge_size, replace=False)
            hedge = frozenset(nodes)
            
            # Check if this hyperedge doesn't exist
            if hedge not in existing_set and len(hedge) >= self.min_hyperedge_size:
                negative_samples.append(list(nodes))
                
        return negative_samples
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def predict_dataloader(self):
        return self.test_dataloader()
    
    def get_data_info(self):
        """
        Get information about the dataset.
        """
        return {
            'num_nodes': self.num_nodes,
            'num_features': self.num_nodes,  # Identity features
            'num_hyperedges': self.hyperedge_index.shape[1] if self.hyperedge_index is not None else 0
        }