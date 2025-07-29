#!/usr/bin/env python3
"""
Main script for hyperedge prediction experiments using PyTorch Lightning.

This script provides a command-line interface for running hyperedge prediction
experiments with different configurations and approaches.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config, save_example_config
from trainer import HypergraphTrainer
from utils import create_synthetic_hypergraph, load_real_hypergraph, set_seed


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Hyperedge Prediction with PyTorch Lightning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to configuration YAML file"
    )
    
    # Dataset options
    parser.add_argument(
        "--dataset",
        type=str,
        default="US_Cables",
        help="Dataset name (synthetic or specific dataset name)"
    )
        # Dataset options
    parser.add_argument(
        "--path_folder",
        type=str,
        default="/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/datasets/US_Cables",
        help="Path folder to csv (synthetic or specific name)"
    )
    
    parser.add_argument(
        "--synthetic-nodes",
        type=int,
        default=100,
        help="Number of nodes for synthetic hypergraph"
    )
    
    parser.add_argument(
        "--synthetic-edges",
        type=int,
        default=50,
        help="Number of hyperedges for synthetic hypergraph"
    )
    
    # Training options
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs"
    )
    
    parser.add_argument(
        "--learning-rate", "--lr",
        type=float,
        default=0.01,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension size"
    )
    
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=32,
        help="Embedding dimension size"
    )
    
    # Experiment options
    parser.add_argument(
        "--approach",
        type=str,
        choices=["original", "clique", "both"],
        default="both",
        help="Which approach to run"
    )
    
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.05,
        help="Ratio of data to use for training"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Name for the experiment"
    )
    
    # Utility options
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Create example configuration file and exit"
    )
    
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run quick test with minimal settings"
    )
    
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU usage"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    return parser.parse_args()


def create_config_from_args(args) -> Config:
    """Create configuration from command line arguments."""
    config = Config()
    
    # Update configuration with command line arguments
    config.data.dataset_name = args.dataset
    config.data.path_folder = args.path_folder
    config.data.ratio = args.ratio
    config.data.random_seed = args.seed
    
    config.model.hidden_dim = args.hidden_dim
    config.model.embedding_dim = args.embedding_dim
    config.model.learning_rate = args.learning_rate
    
    config.training.max_epochs = args.epochs
    
    config.hypergraph.num_nodes = args.synthetic_nodes
    config.hypergraph.num_hyperedges = args.synthetic_edges
    config.hypergraph.seed = args.seed
    
    config.use_gpu = not args.no_gpu
    
    # Set experiment name
    if args.experiment_name:
        config.experiment.name = args.experiment_name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.experiment.name = f"hyperedge_prediction_{timestamp}"
    
    config.experiment.save_dir = args.output_dir
    
    # Quick test settings
    if args.quick_test:
        config.training.max_epochs = 5
        config.data.ratio = 0.01
        config.hypergraph.num_nodes = 30
        config.hypergraph.num_hyperedges = 15
        config.training.patience = 5
    
    return config


def load_hypergraph(config: Config):
    """Load hypergraph based on configuration."""
    if config.data.dataset_name == "synthetic":
        print(f"Creating synthetic hypergraph with {config.hypergraph.num_nodes} nodes "
              f"and {config.hypergraph.num_hyperedges} hyperedges...")
        
        hypergraph = create_synthetic_hypergraph(
            num_nodes=config.hypergraph.num_nodes,
            num_hyperedges=config.hypergraph.num_hyperedges,
            min_edge_size=config.hypergraph.min_edge_size,
            max_edge_size=config.hypergraph.max_edge_size,
            seed=config.hypergraph.seed
        )
    else:
        print(f"Loading real hypergraph: {config.data.dataset_name}")
        hypergraph = load_real_hypergraph(config.data.path_folder,config.data.dataset_name)
    
    return hypergraph


def main():
    """Main function."""
    args = parse_arguments()
    
    # Create example configuration if requested
    if args.create_config:
        config_path = "config/example.yaml"
        save_example_config(config_path)
        print(f"Example configuration created at {config_path}")
        print("You can now run: python main.py --config config/example.yaml")
        return
    
    # Load or create configuration
    if args.config:
        if not os.path.exists(args.config):
            print(f"Configuration file {args.config} not found!")
            return
        config = Config.from_yaml(args.config)
        print(f"Loaded configuration from {args.config}")
    else:
        config = create_config_from_args(args)
        print("Using configuration from command line arguments")
    
    # Set random seed
    set_seed(config.data.random_seed)
    
    # Create output directory
    os.makedirs(config.experiment.save_dir, exist_ok=True)
    
    # Save configuration
    config_save_path = os.path.join(
        config.experiment.save_dir, 
        config.experiment.name, 
        "config.yaml"
    )
    config.to_yaml(config_save_path)
    
    if args.verbose:
        print(f"Configuration saved to {config_save_path}")
        print(f"Experiment: {config.experiment.name}")
        print(f"Dataset: {config.data.dataset_name}")
        print(f"Max epochs: {config.training.max_epochs}")
        print(f"Learning rate: {config.model.learning_rate}")
        print(f"Hidden dim: {config.model.hidden_dim}")
    
    # Load hypergraph
    try:
        hypergraph = load_hypergraph(config)
    except Exception as e:
        print(f"Error loading hypergraph: {e}")
        return
    
    # Create trainer
    trainer = HypergraphTrainer(config)
    
    # Run experiments based on approach
    try:
        if args.approach == "original":
            print("Running original hypergraph approach only...")
            results = {
                "Original Hypergraph": trainer.train_single_approach(
                    hypergraph, "Original Hypergraph", use_clique_expansion=False
                )
            }
        elif args.approach == "clique":
            print("Running clique expansion approach only...")
            results = {
                "Clique Expansion": trainer.train_single_approach(
                    hypergraph, "Clique Expansion", use_clique_expansion=True
                )
            }
        else:  # both
            print("Running both approaches for comparison...")
            results = trainer.run_comparison_experiment(hypergraph)
        
        # Save results
        results_path = os.path.join(
            config.experiment.save_dir,
            config.experiment.name,
            "results.json"
        )
        trainer.save_results(results, results_path)
        
        print(f"\nExperiment completed successfully!")
        print(f"Results saved to: {results_path}")
        print(f"Logs saved to: {config.experiment.log_dir}/{config.experiment.name}")
        
    except Exception as e:
        print(f"Error during experiment: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return
    
    # Print final summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    for approach, result in results.items():
        print(f"{approach}:")
        print(f"  AUC: {result.get('test_auc', 0):.4f}")
        print(f"  AP:  {result.get('test_ap', 0):.4f}")
        if 'test_loss' in result:
            print(f"  Loss: {result['test_loss']:.4f}")


if __name__ == "__main__":
    main()