import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
import torch
import os
from typing import Optional, Dict, Any

from models import HyperedgePredictionModule
from dataset import HypergraphDataModule
from config import Config
from utils import set_seed, print_hypergraph_info, compare_results


class HypergraphTrainer:
    """
    Trainer class for hypergraph prediction experiments.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.trainer = None
        self.model = None
        self.datamodule = None
        self.results = {}
        
        # Set random seed
        set_seed(config.data.random_seed)
        
    def setup_trainer(self) -> pl.Trainer:
        """
        Setup PyTorch Lightning trainer with callbacks and loggers.
        """
        callbacks = []
        
        # Early stopping callback
        early_stopping = EarlyStopping(
            monitor=self.config.training.monitor,
            mode=self.config.training.mode,
            patience=self.config.training.patience,
            min_delta=self.config.training.min_delta,
            verbose=True
        )
        callbacks.append(early_stopping)
        
        # Model checkpoint callback
        if self.config.training.enable_checkpointing:
            checkpoint_callback = ModelCheckpoint(
                monitor=self.config.training.monitor,
                mode=self.config.training.mode,
                save_top_k=1,
                save_last=True,
                filename='{epoch}-{val_auc:.4f}',
                auto_insert_metric_name=False
            )
            callbacks.append(checkpoint_callback)
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='step')
        callbacks.append(lr_monitor)
        
        # Setup loggers
        loggers = []
        
        # TensorBoard logger
        tb_logger = TensorBoardLogger(
            save_dir=self.config.experiment.log_dir,
            name=self.config.experiment.name,
            version=self.config.experiment.version
        )
        loggers.append(tb_logger)
        
        # CSV logger
        csv_logger = CSVLogger(
            save_dir=self.config.experiment.log_dir,
            name=self.config.experiment.name,
            version=self.config.experiment.version
        )
        loggers.append(csv_logger)
        
        # Determine device settings
        if self.config.use_gpu and torch.cuda.is_available():
            accelerator = "gpu"
            devices = 1
        else:
            accelerator = "cpu"
            devices = 1
        
        # Create trainer
        trainer = pl.Trainer(
            max_epochs=self.config.training.max_epochs,
            callbacks=callbacks,
            logger=loggers,
            accelerator=accelerator,
            devices=devices,
            precision=self.config.precision,
            deterministic=self.config.deterministic,
            benchmark=self.config.benchmark,
            log_every_n_steps=self.config.training.log_every_n_steps,
            check_val_every_n_epoch=self.config.training.check_val_every_n_epoch,
            enable_progress_bar=self.config.training.enable_progress_bar,
            enable_model_summary=self.config.training.enable_model_summary
        )
        
        return trainer
    
    def train_single_approach(self, hypergraph, approach_name: str, 
                            use_clique_expansion: bool = False) -> Dict[str, float]:
        """
        Train a single approach (original or clique expansion).
        
        Args:
            hypergraph: The hypergraph to train on
            approach_name: Name of the approach for logging
            use_clique_expansion: Whether to use clique expansion
            
        Returns:
            Dictionary containing test results
        """
        print(f"\n{'='*60}")
        print(f"TRAINING {approach_name.upper()} APPROACH")
        print(f"{'='*60}")
        
        # Print hypergraph info
        print_hypergraph_info(hypergraph, approach_name)
        
        # Setup data module
        datamodule = HypergraphDataModule(
            hypergraph=hypergraph,
            batch_size=self.config.data.batch_size,
            test_split=self.config.data.test_split,
            val_split=self.config.data.val_split,
            ratio=self.config.data.ratio,
            min_hyperedge_size=self.config.data.min_hyperedge_size,
            max_hyperedge_size=self.config.data.max_hyperedge_size,
            num_workers=self.config.data.num_workers,
            random_seed=self.config.data.random_seed,
            use_clique_expansion=use_clique_expansion
        )
        
        # Setup data
        datamodule.setup("fit")
        data_info = datamodule.get_data_info()
        
        # Create model
        model = HyperedgePredictionModule(
            input_dim=data_info['num_features'],
            hidden_dim=self.config.model.hidden_dim,
            embedding_dim=self.config.model.embedding_dim,
            num_layers=self.config.model.num_layers,
            dropout=self.config.model.dropout,
            learning_rate=self.config.model.learning_rate,
            use_clique_expansion=use_clique_expansion,
            weight_decay=self.config.model.weight_decay
        )
        
        # Setup trainer
        trainer = self.setup_trainer()
        
        # Train model
        print(f"\nStarting training for {approach_name}...")
        trainer.fit(model, datamodule)
        
        # Test model
        print(f"\nTesting {approach_name}...")
        test_results = trainer.test(model, datamodule)
        
        # Extract results
        result_dict = {
            'test_auc': test_results[0]['test_auc'],
            'test_ap': test_results[0]['test_ap'],
            'test_loss': test_results[0]['test_loss']
        }
        
        return result_dict
    
    def run_comparison_experiment(self, hypergraph):
        """
        Run comparison experiment between original and clique expansion approaches.
        
        Args:
            hypergraph: The hypergraph to experiment on
            
        Returns:
            Dictionary containing results from both approaches
        """
        print("="*60)
        print("HYPEREDGE PREDICTION COMPARISON EXPERIMENT")
        print("="*60)
        
        results = {}
        
        # Train original approach
        try:
            original_results = self.train_single_approach(
                hypergraph, "Original Hypergraph", use_clique_expansion=False
            )
            results["Original Hypergraph"] = original_results
        except Exception as e:
            print(f"Error training original approach: {e}")
            results["Original Hypergraph"] = {"test_auc": 0.0, "test_ap": 0.0}
        
        # Train clique expansion approach
        try:
            clique_results = self.train_single_approach(
                hypergraph, "Clique Expansion", use_clique_expansion=True
            )
            results["Clique Expansion"] = clique_results
        except Exception as e:
            print(f"Error training clique expansion approach: {e}")
            results["Clique Expansion"] = {"test_auc": 0.0, "test_ap": 0.0}
        
        # Compare results
        compare_results(results)
        
        # Calculate improvements
        if results["Original Hypergraph"]["test_auc"] > 0 and results["Clique Expansion"]["test_auc"] > 0:
            auc_improvement = (
                (results["Original Hypergraph"]["test_auc"] - results["Clique Expansion"]["test_auc"]) /
                results["Clique Expansion"]["test_auc"] * 100
            )
            ap_improvement = (
                (results["Original Hypergraph"]["test_ap"] - results["Clique Expansion"]["test_ap"]) /
                results["Clique Expansion"]["test_ap"] * 100
            )
            
            print(f"\nOriginal vs Clique Expansion:")
            print(f"AUC Improvement: {auc_improvement:+.2f}%")
            print(f"AP Improvement: {ap_improvement:+.2f}%")
        
        return results
    
    def save_results(self, results: Dict[str, Any], filepath: str):
        """
        Save experiment results to file.
        """
        import json
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Convert any torch tensors to float
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                serializable_results[key] = {
                    k: float(v) if torch.is_tensor(v) else v
                    for k, v in value.items()
                }
            else:
                serializable_results[key] = float(value) if torch.is_tensor(value) else value
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str) -> Dict[str, Any]:
        """
        Load experiment results from file.
        """
        import json
        
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        print(f"Results loaded from {filepath}")
        return results


def create_trainer_from_config(config_path: str) -> HypergraphTrainer:
    """
    Create trainer from configuration file.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        HypergraphTrainer instance
    """
    config = Config.from_yaml(config_path)
    return HypergraphTrainer(config)


def run_quick_experiment():
    """
    Run a quick experiment with default settings for testing.
    """
    # Create default config with reduced settings for quick testing
    config = Config()
    config.training.max_epochs = 5
    config.data.ratio = 0.01  # Use smaller dataset
    config.hypergraph.num_nodes = 50
    config.hypergraph.num_hyperedges = 25
    
    # Create trainer
    trainer = HypergraphTrainer(config)
    
    # Generate synthetic hypergraph
    from utils import create_synthetic_hypergraph
    hypergraph = create_synthetic_hypergraph(
        num_nodes=config.hypergraph.num_nodes,
        num_hyperedges=config.hypergraph.num_hyperedges,
        min_edge_size=config.hypergraph.min_edge_size,
        max_edge_size=config.hypergraph.max_edge_size,
        seed=config.hypergraph.seed
    )
    
    # Run experiment
    results = trainer.run_comparison_experiment(hypergraph)
    
    return results


if __name__ == "__main__":
    # Run quick experiment for testing
    print("Running quick experiment...")
    results = run_quick_experiment()
    print("Quick experiment completed!")