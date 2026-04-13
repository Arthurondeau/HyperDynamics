import urllib.request
import zipfile
import os
import pandas as pd
import numpy as np
import scipy.sparse as sp
import networkx as nx

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Download the Real Academic Dataset (De Domenico et al.)
# ─────────────────────────────────────────────────────────────────────────────
def load_local_london_tube_data(folder_path):
    """
    Loads the empirical London Tube dataset directly from a local directory.
    Enforces strict integer casting to align the bipartite node map.
    """
    print(f"Loading local London Tube dataset from: {folder_path}")
    
    # Target the exact filenames within your folder
    nodes_file = os.path.join(folder_path, "Dataset/london_transport_nodes.txt")
    edges_file = os.path.join(folder_path, "Dataset/london_transport_multiplex.edges")
    
    # 1. Parse files and explicitly overwrite the text headers (header=0)
    df_nodes = pd.read_csv(nodes_file, sep=' ', header=0, 
                           names=['nodeID', 'label', 'lat', 'lon'])
    
    df_edges = pd.read_csv(edges_file, sep=' ', header=0, 
                           names=['layerID', 'node1', 'node2', 'weight'])
    
    # 2. Force strict integer types to prevent string-vs-int KeyErrors
    df_nodes['nodeID'] = df_nodes['nodeID'].astype(int)
    df_edges['node1']  = df_edges['node1'].astype(int)
    df_edges['node2']  = df_edges['node2'].astype(int)
    
    return df_nodes, df_edges

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Build the Physical Hypergraph (R_t, W_t)
# ─────────────────────────────────────────────────────────────────────────────
def build_tube_hypergraph(df_nodes, df_edges):
    """
    Translates the multiplex layers into physical hyperedges.
    """
    print("Parsing physical containers (Tube Lines)...")
    
    node_map = {row['nodeID']: idx for idx, row in df_nodes.iterrows()}
    num_nodes = len(node_map)
    
    # Group stations by the line (layer) they belong to
    lines = df_edges.groupby('layerID').apply(
        lambda x: list(set(x['node1']).union(set(x['node2'])))
    ).to_dict()
    
    canonical_edges = []
    edge_map = {}
    for layer_id, stations in lines.items():
        edge_tuple = tuple(sorted(stations))
        canonical_edges.append(edge_tuple)
        edge_map[edge_tuple] = layer_id
        
    E_t = len(canonical_edges)
    
    row_R, col_R, data_R = [], [], []
    row_W, col_W, data_W = [], [], []
    
    for e_idx, e_nodes in enumerate(canonical_edges):
        e_size = len(e_nodes)
        print('node map',node_map)
        mapped = [node_map[v] for v in e_nodes]
        
        row_R.extend([e_idx] * e_size)
        col_R.extend(mapped)
        data_R.extend([1.0] * e_size)
        
        row_W.extend(mapped)
        col_W.extend([e_idx] * e_size)
        data_W.extend([float(e_size)] * e_size)
        
    R_t = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_t, num_nodes))
    W_t = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_t))
    
    temporal_data = {
        0: {'R_t': R_t, 'W_t': W_t, 'edge_map': edge_map}
    }
    
    return temporal_data, node_map

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Extract Real Trajectories (Train Routes)
# ─────────────────────────────────────────────────────────────────────────────
def extract_train_trajectories(df_edges, node_map, min_length=5):
    """
    Reconstructs the empirical physical paths of the trains by tracing 
    the contiguous track sequences on each layer.
    """
    print("Extracting empirical train trajectories...")
    trajectories = []
    
    for layer_id, group in df_edges.groupby('layerID'):
        # Build a graph for this specific line to trace the route
        G = nx.Graph()
        for _, row in group.iterrows():
            G.add_edge(row['node1'], row['node2'])
            
        # Extract continuous paths (train routes) along the line
        # A simple DFS or longest path extraction per component
        for component in nx.connected_components(G):
            subgraph = G.subgraph(component)
            # Find the physical endpoints of the tube line
            endpoints = [n for n, d in subgraph.degree() if d == 1]
            if not endpoints:
                endpoints = list(subgraph.nodes())[:1] # Loop handling (e.g., Circle line)
                
            start_node = endpoints[0]
            # Traverse the tracks
            path = list(nx.dfs_preorder_nodes(subgraph, start_node))
            
            if len(path) >= min_length:
                trajectories.append({
                    'traj': path,
                    'times': [0] * len(path),
                    'groups': [layer_id] * len(path) # The ground truth container
                })
                
    print(f"Extracted {len(trajectories)} physical train routes.")
    print('trajectories',trajectories)
    return trajectories

