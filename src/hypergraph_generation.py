import os
import hydra
from omegaconf import DictConfig
from src.utils.hypergraph_utils import create_hypergraph
import xgi 


@hydra.main(config_path="../conf", config_name="defaults", version_base="1.1")
def generate_hypergraph(cfg: DictConfig) -> xgi.Hypergraph:
    """
    Generate a hypergraph based on a configuration file and save it.

    Args:
        cfg (DictConfig): Configuration object loaded by Hydra.
    """
    # Extract parameters from the configuration
    hypergraph_name = cfg.networks.network_name
    output_dir = cfg.networks.output_dir

    # Generate the hypergraph
    dataset_name = cfg.networks.input_dir,cfg.networks.dataset_name
    hypergraph, R, W, edge_role_mapping, node_map, edge_ID_mapping = create_hypergraph(
        cfg.networks.input_dir, cfg.networks.dataset_name, cfg
    )
    
    print(f"Hypergraph generated with type: {cfg.networks.network_name}")
    
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Handle list of hypergraphs vs single hypergraph
    if isinstance(hypergraph, list):
        print(f"Detected a list of {len(hypergraph)} hypergraphs. Saving individually...")
        
        for i, H in enumerate(hypergraph):
            # Create unique name for each graph in the list: e.g., "email-eu_0.json"
            filename = f"{hypergraph_name}_{i}.json"
            output_file = os.path.join(output_dir, filename)
            
            # CORRECTED: Pass the path string directly
            xgi.write_json(H, output_file)
            print(f"  Saved hypergraph {i} to {output_file}")
            
    else:
        # Single hypergraph case
        output_file = os.path.join(output_dir, hypergraph_name + '.json')
        
        # CORRECTED: Pass the path string directly
        xgi.write_json(hypergraph, output_file)
        print(f"Hypergraph saved to {output_file}")

    return hypergraph, R, W, edge_role_mapping, node_map, edge_ID_mapping