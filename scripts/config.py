from dataclasses import dataclass, field
from typing import Optional, List
import yaml
import os


@dataclass
class ModelConfig:
    """Configuration for the hyperedge prediction model."""
    hidden_dim: int = 64
    embedding_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 1e-4


@dataclass
class DataConfig:
    """Configuration for data processing."""
    dataset_name: str = "synthetic"
    batch_size: int = 1
    test_split: float = 0.2
    val_split: float = 0.2
    ratio: float = 0.05
    min_hyperedge_size: int = 2
    max_hyperedge_size: int = 5
    num_workers: int = 0
    random_seed: int = 42


@dataclass
class TrainingConfig:
    """Configuration for training."""
    max_epochs: int = 100
    patience: int = 20
    min_delta: float = 0.001
    monitor: str = "val_auc"
    mode: str = "max"
    log_every_n_steps: int = 10
    check_val_every_n_epoch: int = 1
    enable_checkpointing: bool = True
    enable_progress_bar: bool = True
    enable_model_summary: bool = True


@dataclass
class ExperimentConfig:
    """Configuration for the entire experiment."""
    name: str = "hyperedge_prediction"
    version: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    description: str = ""
    save_dir: str = "experiments"
    log_dir: str = "logs"


@dataclass
class HypergraphConfig:
    """Configuration for synthetic hypergraph generation."""
    num_nodes: int = 100
    num_hyperedges: int = 50
    min_edge_size: int = 2
    max_edge_size: int = 5
    seed: int = 42


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    hypergraph: HypergraphConfig = field(default_factory=HypergraphConfig)
    
    # Additional options
    use_gpu: bool = True
    precision: str = "32"  # 16, 32, or 64
    deterministic: bool = True
    benchmark: bool = False
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            data=DataConfig(**config_dict.get('data', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            experiment=ExperimentConfig(**config_dict.get('experiment', {})),
            hypergraph=HypergraphConfig(**config_dict.get('hypergraph', {})),
            **{k: v for k, v in config_dict.items() 
               if k not in ['model', 'data', 'training', 'experiment', 'hypergraph']}
        )
    
    def to_yaml(self, yaml_path: str):
        """Save configuration to YAML file."""
        config_dict = {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'experiment': self.experiment.__dict__,
            'hypergraph': self.hypergraph.__dict__,
            'use_gpu': self.use_gpu,
            'precision': self.precision,
            'deterministic': self.deterministic,
            'benchmark': self.benchmark
        }
        
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def update(self, **kwargs):
        """Update configuration with keyword arguments."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                # Try to update nested configs
                for config_name in ['model', 'data', 'training', 'experiment', 'hypergraph']:
                    config_obj = getattr(self, config_name)
                    if hasattr(config_obj, key):
                        setattr(config_obj, key, value)
                        break
                else:
                    print(f"Warning: Unknown configuration key '{key}'")


def create_default_config() -> Config:
    """Create default configuration."""
    return Config()


def create_configs_for_comparison() -> dict:
    """Create configurations for comparing different approaches."""
    base_config = create_default_config()
    
    configs = {
        'original': Config(
            model=ModelConfig(use_clique_expansion=False),
            experiment=ExperimentConfig(name="original_hypergraph")
        ),
        'clique_expansion': Config(
            model=ModelConfig(use_clique_expansion=True),
            experiment=ExperimentConfig(name="clique_expansion")
        )
    }
    
    return configs


# Example YAML configuration template
YAML_CONFIG_TEMPLATE = """
model:
  hidden_dim: 64
  embedding_dim: 32
  num_layers: 2
  dropout: 0.5
  learning_rate: 0.01
  weight_decay: 1e-4

data:
  path_folder: "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/datasets/US_Cables"
  dataset_name: US_Cables
  batch_size: 1
  test_split: 0.2
  val_split: 0.2
  ratio: 0.05
  min_hyperedge_size: 2
  max_hyperedge_size: 5
  num_workers: 0
  random_seed: 42

training:
  max_epochs: 100
  patience: 20
  min_delta: 0.001
  monitor: "val_auc"
  mode: "max"
  log_every_n_steps: 10
  check_val_every_n_epoch: 1
  enable_checkpointing: true
  enable_progress_bar: true
  enable_model_summary: true

experiment:
  name: "hyperedge_prediction"
  version: null
  tags: []
  description: ""
  save_dir: "experiments"
  log_dir: "logs"

hypergraph:
  num_nodes: 100
  num_hyperedges: 50
  min_edge_size: 2
  max_edge_size: 5
  seed: 42

use_gpu: true
precision: "32"
deterministic: true
benchmark: false
"""


def save_example_config(path: str = "config/default.yaml"):
    """Save an example configuration file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(YAML_CONFIG_TEMPLATE.strip())
    print(f"Example configuration saved to {path}")


if __name__ == "__main__":
    # Create and save example configuration
    save_example_config()
    
    # Test loading configuration
    config = Config.from_yaml("config/default.yaml")
    print("Configuration loaded successfully!")
    print(f"Model hidden dim: {config.model.hidden_dim}")
    print(f"Data batch size: {config.data.batch_size}")
    print(f"Training max epochs: {config.training.max_epochs}")