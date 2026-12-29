import argparse
from pathlib import Path
import numpy as np

def paths():
    p = argparse.ArgumentParser(description="Re-run the historical TSPLIB experiment in a new output directory.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing the original four .tsp files")
    p.add_argument("--output", type=Path, required=True, help="New or empty directory for experimental outputs")
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Use a new or empty output directory; historical data must not be overwritten.")
    a.output.mkdir(parents=True, exist_ok=True)
    return a

def load_matrices(path, names):
    import tsplib95
    matrices = {}
    for name in names:
        problem = tsplib95.load(str(path / f"{name}.tsp"))
        if problem.edge_weight_type != "EUC_2D":
            raise ValueError(f"{name}: expected EUC_2D")
        nodes = list(problem.get_nodes())
        D = np.array([[problem.get_weight(i,j) for j in nodes] for i in nodes], dtype=np.float64)
        assert np.allclose(D, D.T) and np.all(np.diag(D) == 0) and np.all(D >= 0)
        matrices[name] = D
    return matrices
