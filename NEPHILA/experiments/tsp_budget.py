# Portable wrapper of archived TSP notebook cell index 127; only output root adapted.
from nephila.tsp import *
from experiments._tsplib_setup import paths, load_matrices

def main():
    args = paths()
    matrices_tsplib = load_matrices(args.data_dir, ['kroA100'])
    # ==========================================================
    # CELL 115 - NEPHILA-TSP 2.0
    # Budget sensitivity analysis: TSPLIB kroA100
    # ==========================================================

    import time
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from scipy.stats import spearmanr

    D = matrices_tsplib["kroA100"]
    OPTIMUM = 21282
    BUDGETS = [15030, 30000, 60000]
    N_RUNS = 30

    BASE = args.output
    BASE.mkdir(parents=True, exist_ok=True)

    # Preserve the original stopping configuration.
    # Larger budgets need a sufficiently large generation cap.
    MAX_GENERATIONS = 2500

    for budget in BUDGETS:

        folder = BASE / f"budget_{budget}"
        folder.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 55)
        print("INSTANCE: kroA100 | BUDGET:", budget)
        print("=" * 55, flush=True)

        for run in range(1, N_RUNS + 1):

            seed = 20261008 + run - 1
            path = folder / f"run_{run:02d}.json"

            if path.exists():
                with open(path) as f:
                    old = json.load(f)
                if (old.get("completed") is True
                        and old.get("seed") == seed
                        and old.get("budget") == budget):
                    print(
                        f"Budget {budget} | "
                        f"Run {run:02d}: saved",
                        flush=True
                    )
                    continue

            start = time.perf_counter()

            result = run_noa_tsp_final(
                D=D,
                seed=seed,
                max_generations=MAX_GENERATIONS,
                population_size=30,
                n_candidates=3,
                evaluation_budget=budget,
                eta=5.0
            )

            elapsed = time.perf_counter() - start

            distance = float(result["final_best"])
            tracker = result["tracker"]

            record = {
                "completed": True,
                "instance": "kroA100",
                "budget": budget,
                "run": run,
                "seed": seed,
                "distance": distance,
                "gap_percent": 100 * (
                    distance / OPTIMUM - 1
                ),
                "runtime_seconds": elapsed,
                "generations": int(
                    result["completed_generations"]
                ),
                "evaluations": int(
                    tracker["full_evaluations"]
                ),
                "two_opt_checks": int(
                    tracker["two_opt_checks"]
                ),
                "stopping_reason": str(
                    result["stopping_reason"]
                )
            }

            temporary = path.with_suffix(".tmp")

            with open(temporary, "w") as f:
                json.dump(record, f, indent=2)

            temporary.replace(path)

            print(
                f"Budget {budget} | "
                f"Run {run:02d}/{N_RUNS} | "
                f"Distance={distance:.0f} | "
                f"Gap={record['gap_percent']:.2f}% | "
                f"Evals={record['evaluations']}",
                flush=True
            )

    # ==========================================================
    # Consolidated statistical summary
    # ==========================================================

    rows = []

    for budget in BUDGETS:
        folder = BASE / f"budget_{budget}"

        for run in range(1, N_RUNS + 1):
            path = folder / f"run_{run:02d}.json"

            with open(path) as f:
                rows.append(json.load(f))

    df = pd.DataFrame(rows)

    df.to_csv(
        BASE / "all_budget_runs.csv",
        index=False
    )

    summary = df.groupby("budget").agg(
        mean_distance=("distance", "mean"),
        std_distance=("distance", "std"),
        best_distance=("distance", "min"),
        worst_distance=("distance", "max"),
        mean_gap=("gap_percent", "mean"),
        mean_runtime=("runtime_seconds", "mean"),
        mean_generations=("generations", "mean"),
        mean_evaluations=("evaluations", "mean"),
        mean_two_opt_checks=("two_opt_checks", "mean")
    )

    summary.to_csv(
        BASE / "budget_summary.csv"
    )

    rho, p_value = spearmanr(
        df["budget"],
        df["distance"]
    )

    print("\n" + "=" * 65)
    print("FINAL BUDGET SENSITIVITY SUMMARY - kroA100")
    print("=" * 65)
    print(summary.to_string())

    print("\nSpearman correlation:")
    print("rho =", rho)
    print("p-value =", p_value)

    print("\nResults saved to:", BASE)
    print("EXPERIMENT COMPLETED")

if __name__ == "__main__":
    main()
