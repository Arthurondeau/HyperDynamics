import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch_geometric.nn import HypergraphConv
from sklearn.metrics import roc_auc_score, average_precision_score
from itertools import combinations
import numpy as np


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
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, hyperedge_index)
            x = self.batch_norms[i](x)
            if i < len(self.layers) - 1:  # Don't apply activation to final layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x


class HyperedgePredictionModule(pl.LightningModule):
    """
    PyTorch Lightning module for hyperedge prediction using HyperGCN.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.5,
        learning_rate: float = 0.01,
        use_clique_expansion: bool = False,
        weight_decay: float = 1e-4
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.hypergcn = HyperGCN(input_dim, hidden_dim, embedding_dim, num_layers, dropout)
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.criterion = nn.BCELoss()
        self.use_clique_expansion = use_clique_expansion
        
        # Metrics storage
        self.validation_step_outputs = []
        self.test_step_outputs = []
        
    def forward(self, x, hyperedge_index, hyperedge_candidates):
        """
        Predict scores for hyperedge candidates.
        """
        # Get node embeddings using HypergraphConv
        node_embeddings = self.hypergcn(x, hyperedge_index)
        
        # Predict hyperedge scores
        scores = []
        if self.use_clique_expansion:
            for hyperedge in hyperedge_candidates:
                # Run across pair of embeddings for clique expansion
                pair_scores = []
                for pair in combinations(hyperedge, 2):
                    pair_embedding = node_embeddings[list(pair)].mean(dim=0)
                    pair_score = self.predictor(pair_embedding)
                    pair_scores.append(pair_score)
                
                if pair_scores:
                    score = torch.prod(torch.stack(pair_scores))
                else:
                    # Handle single node case
                    hyperedge_embedding = node_embeddings[hyperedge].mean(dim=0)
                    score = self.predictor(hyperedge_embedding)
                scores.append(score)
        else:
            for hyperedge in hyperedge_candidates:
                # Aggregate node embeddings for this hyperedge (mean pooling)
                hyperedge_embedding = node_embeddings[hyperedge].mean(dim=0)
                score = self.predictor(hyperedge_embedding)
                scores.append(score)
        
        return torch.stack(scores)
    
    def training_step(self, batch, batch_idx):
        x, hyperedge_index, pos_candidates, neg_candidates = batch
        
        # Positive samples
        pos_scores = self(x, hyperedge_index, pos_candidates)
        pos_labels = torch.ones(len(pos_candidates), device=self.device)
        
        # Negative samples
        neg_scores = self(x, hyperedge_index, neg_candidates)
        neg_labels = torch.zeros(len(neg_candidates), device=self.device)
        
        # Combine scores and labels
        all_scores = torch.cat([pos_scores.squeeze(), neg_scores.squeeze()])
        all_labels = torch.cat([pos_labels, neg_labels])
        
        # Compute loss
        loss = self.criterion(all_scores, all_labels)
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, hyperedge_index, pos_candidates, neg_candidates = batch
        
        # Positive samples
        pos_scores = self(x, hyperedge_index, pos_candidates)
        pos_labels = torch.ones(len(pos_candidates), device=self.device)
        
        # Negative samples
        neg_scores = self(x, hyperedge_index, neg_candidates)
        neg_labels = torch.zeros(len(neg_candidates), device=self.device)
        
        # Combine scores and labels
        all_scores = torch.cat([pos_scores.squeeze(), neg_scores.squeeze()])
        all_labels = torch.cat([pos_labels, neg_labels])
        
        # Compute loss
        loss = self.criterion(all_scores, all_labels)
        
        self.validation_step_outputs.append({
            'val_loss': loss,
            'scores': all_scores.detach().cpu(),
            'labels': all_labels.detach().cpu()
        })
        
        return loss
    
    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            return
            
        avg_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        all_scores = torch.cat([x['scores'] for x in self.validation_step_outputs])
        all_labels = torch.cat([x['labels'] for x in self.validation_step_outputs])
        
        # Calculate metrics
        auc = roc_auc_score(all_labels.numpy(), all_scores.numpy())
        ap = average_precision_score(all_labels.numpy(), all_scores.numpy())
        
        self.log('val_loss', avg_loss, prog_bar=True)
        self.log('val_auc', auc, prog_bar=True)
        self.log('val_ap', ap, prog_bar=True)
        
        self.validation_step_outputs.clear()
    
    def test_step(self, batch, batch_idx):
        x, hyperedge_index, pos_candidates, neg_candidates = batch
        
        # Positive samples
        pos_scores = self(x, hyperedge_index, pos_candidates)
        pos_labels = torch.ones(len(pos_candidates), device=self.device)
        
        # Negative samples
        neg_scores = self(x, hyperedge_index, neg_candidates)
        neg_labels = torch.zeros(len(neg_candidates), device=self.device)
        
        # Combine scores and labels
        all_scores = torch.cat([pos_scores.squeeze(), neg_scores.squeeze()])
        all_labels = torch.cat([pos_labels, neg_labels])
        
        # Compute loss
        loss = self.criterion(all_scores, all_labels)
        
        self.test_step_outputs.append({
            'test_loss': loss,
            'scores': all_scores.detach().cpu(),
            'labels': all_labels.detach().cpu()
        })
        
        return loss
    
    def on_test_epoch_end(self):
        if not self.test_step_outputs:
            return
            
        avg_loss = torch.stack([x['test_loss'] for x in self.test_step_outputs]).mean()
        all_scores = torch.cat([x['scores'] for x in self.test_step_outputs])
        all_labels = torch.cat([x['labels'] for x in self.test_step_outputs])
        
        # Calculate metrics
        auc = roc_auc_score(all_labels.numpy(), all_scores.numpy())
        ap = average_precision_score(all_labels.numpy(), all_scores.numpy())
        
        self.log('test_loss', avg_loss)
        self.log('test_auc', auc)
        self.log('test_ap', ap)
        
        print(f"Test Results - AUC: {auc:.4f}, AP: {ap:.4f}")
        
        self.test_step_outputs.clear()
        
        return {'test_auc': auc, 'test_ap': ap}
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), 
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=10, verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_auc',
                'interval': 'epoch',
                'frequency': 1
            }
        }