import networkx as nx

def load_weighted_graph_from_file(filepath):
    """
    Load a weighted undirected graph from a text file.
    Each line should have format: i j w (space-separated)
    
    Returns:
        G (networkx.Graph): The constructed graph
    """
    G = nx.Graph()

    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue  # skip malformed lines
            i, j, w = int(parts[0]), int(parts[1]), float(parts[2])
            G.add_edge(i, j, weight=w)

    return G

def main(filepath):
    G = load_weighted_graph_from_file(filepath)
    num_components = nx.number_connected_components(G)

    print(f"Graph loaded with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    print(f"Number of connected components: {num_components}")
    # Find the largest connected component
    largest_cc_nodes = max(nx.connected_components(G), key=len)
    G_largest = G.subgraph(largest_cc_nodes).copy()

    print(f"Largest connected component has {G_largest.number_of_nodes()} nodes and {G_largest.number_of_edges()} edges.")

# Example usage:
main("/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/datasets/coauth-DBLP/coauth-DBLP-full-proj-graph.txt")
