import xgi as xgi
from omegaconf import DictConfig
import numpy as np



def create_synthetic_hypergraph(path_folder: str, dataset_name: str, cfg: DictConfig) -> tuple :
    import xgi # Necessary because of Jobslist

    # Params init
    n = cfg["networks"][dataset_name]["n"]
    min_order  = cfg["networks"][dataset_name]["min_order"]
    max_order  = cfg["networks"][dataset_name]["max_order"]
    order_step = cfg["networks"][dataset_name]["order_step"]        
    k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
    l = cfg["networks"][dataset_name]["l"]# Overlap between edges
    p = cfg["networks"][dataset_name]["p"] # The rewiring probability

    orders_list = np.arange(min_order,max_order+1,step=order_step)

    seed = cfg["networks"][dataset_name]["seed"]
    H_union = xgi.Hypergraph()
    for i, d in enumerate(orders_list):
        H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())

    return H_union
