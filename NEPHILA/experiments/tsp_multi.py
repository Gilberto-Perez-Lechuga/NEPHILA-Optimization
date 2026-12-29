# Portable wrapper of archived TSP notebook cell index 126; only output root adapted.
from nephila.tsp import *
from experiments._tsplib_setup import paths, load_matrices

def main():
    args = paths()
    matrices_tsplib = load_matrices(args.data_dir, ['berlin52', 'kroA100', 'ch150'])
    # ============================================================
    # CELL 114 - TSPLIB MULTIPLE INSTANCES
    # NEPHILA-TSP 2.0 vs GA-2opt
    # 30 runs | Automatic saving and resumption
    # ============================================================

    import time
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from scipy.stats import mannwhitneyu

    INSTANCES = {"berlin52": 7542, "kroA100": 21282, "ch150": 6528}
    N_RUNS = 30
    BASE = args.output
    BASE.mkdir(parents=True, exist_ok=True)

    for name, optimum in INSTANCES.items():

        D = matrices_tsplib[name]
        folder = BASE / name
        folder.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print("INSTANCE:", name, "| OPTIMUM:", optimum)
        print("=" * 60, flush=True)

        for run in range(1, N_RUNS + 1):

            seed = 20261008 + run - 1
            file = folder / f"run_{run:02d}.json"

            if file.exists():
                with open(file) as f:
                    saved = json.load(f)
                if saved.get("completed") and saved.get("seed") == seed:
                    print(f"{name}: run {run:02d} already saved", flush=True)
                    continue

            t0 = time.perf_counter()
            noa = run_noa_tsp_final(
                D=D, seed=seed, max_generations=500,
                population_size=30, n_candidates=3,
                evaluation_budget=15030, eta=5.0
            )
            t_noa = time.perf_counter() - t0

            noa_distance = float(noa["final_best"])
            checks = int(noa["tracker"]["two_opt_checks"])
            evals = int(noa["tracker"]["full_evaluations"])

            t0 = time.perf_counter()
            ga = run_ga_2opt(
                D=D, seed=seed, population_size=30,
                evaluation_budget=15030,
                two_opt_budget=checks
            )
            t_ga = time.perf_counter() - t0

            ga_distance = float(ga["best_distance"])

            data = {
                "completed": True,
                "instance": name,
                "seed": seed,
                "run": run,
                "optimum": optimum,
                "nephila": {
                    "distance": noa_distance,
                    "gap_percent": 100 * (noa_distance / optimum - 1),
                    "runtime_seconds": t_noa,
                    "evaluations": evals,
                    "two_opt_checks": checks
                },
                "ga_2opt": {
                    "distance": ga_distance,
                    "gap_percent": 100 * (ga_distance / optimum - 1),
                    "runtime_seconds": t_ga,
                    "evaluations": int(ga["evaluations"]),
                    "two_opt_checks": int(ga["two_opt_checks"])
                }
            }

            temporary = folder / f"run_{run:02d}.tmp"
            with open(temporary, "w") as f:
                json.dump(data, f, indent=2)
            temporary.replace(file)

            print(
                f"{name} {run:02d}/{N_RUNS} | "
                f"NEPHILA={noa_distance:.0f} | "
                f"GA={ga_distance:.0f}",
                flush=True
            )

        rows = []
        for run in range(1, N_RUNS + 1):
            with open(folder / f"run_{run:02d}.json") as f:
                saved = json.load(f)
            for key, label in [("nephila", "NEPHILA-TSP"),
                               ("ga_2opt", "GA-2opt")]:
                r = saved[key]
                rows.append({
                    "run": run, "seed": saved["seed"],
                    "algorithm": label, **r
                })

        df = pd.DataFrame(rows)
        df.to_csv(folder / "all_runs.csv", index=False)

        summary = df.groupby("algorithm").agg(
            mean_distance=("distance", "mean"),
            std_distance=("distance", "std"),
            best_distance=("distance", "min"),
            worst_distance=("distance", "max"),
            mean_gap_percent=("gap_percent", "mean"),
            mean_runtime=("runtime_seconds", "mean"),
            mean_evaluations=("evaluations", "mean"),
            mean_two_opt_checks=("two_opt_checks", "mean")
        )
        summary.to_csv(folder / "summary.csv")

        a = df.loc[df.algorithm == "NEPHILA-TSP", "distance"]
        b = df.loc[df.algorithm == "GA-2opt", "distance"]
        U, p = mannwhitneyu(a, b, alternative="two-sided")

        with open(folder / "statistics.json", "w") as f:
            json.dump({"U": float(U), "p_value": float(p)}, f, indent=2)

        print("\nFINAL SUMMARY:", name)
        print(summary.to_string())
        print("Mann-Whitney U:", U)
        print("p-value:", p, flush=True)

    print("\nALL EXPERIMENTS COMPLETED")

if __name__ == "__main__":
    main()
