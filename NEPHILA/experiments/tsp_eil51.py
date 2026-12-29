# Portable wrapper of archived TSP notebook cell index 124; only output root adapted.
from nephila.tsp import *
from experiments._tsplib_setup import paths, load_matrices

def main():
    args = paths()
    matrices_tsplib = load_matrices(args.data_dir, ['eil51'])
    # ============================================================
    # CELL 113: NEPHILA-TSP 2.0 vs GA-2opt
    # TSPLIB eil51 | 30 independent runs
    # ============================================================

    import numpy as np
    import pandas as pd
    import time
    from pathlib import Path
    from scipy.stats import mannwhitneyu

    # ------------------------------------------------------------
    # Experimental configuration
    # ------------------------------------------------------------

    D_eil = matrices_tsplib["eil51"]

    OPTIMUM = 426
    N_RUNS = 30
    POP_SIZE = 30
    EVAL_BUDGET = 15030
    GA_TWO_OPT_BUDGET = 132056

    output_dir = args.output

    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    print("=" * 65)
    print("NEPHILA-TSP 2.0 vs GA-2opt")
    print("TSPLIB instance: eil51")
    print("Independent runs:", N_RUNS)
    print("=" * 65)

    # ------------------------------------------------------------
    # Independent experimental runs
    # ------------------------------------------------------------

    for run in range(1, N_RUNS + 1):

        seed = 20261008 + run - 1

        # NEPHILA-TSP 2.0
        start = time.perf_counter()

        nephila = run_noa_tsp_final(
            D=D_eil,
            seed=seed,
            max_generations=500,
            population_size=POP_SIZE,
            n_candidates=3,
            evaluation_budget=EVAL_BUDGET,
            eta=5.0
        )

        nephila_time = time.perf_counter() - start

        nephila_distance = float(nephila["final_best"])

        assert validate_route(
            nephila["best_route"],
            D_eil.shape[0]
        )

        assert np.isclose(
            route_distance(nephila["best_route"], D_eil),
            nephila_distance
        )

        # GA-2opt
        start = time.perf_counter()

        ga = run_ga_2opt(
            D=D_eil,
            seed=seed,
            population_size=POP_SIZE,
            evaluation_budget=EVAL_BUDGET,
            two_opt_budget=GA_TWO_OPT_BUDGET
        )

        ga_time = time.perf_counter() - start

        ga_distance = float(ga["best_distance"])

        assert validate_route(
            ga["best_route"],
            D_eil.shape[0]
        )

        assert np.isclose(
            route_distance(ga["best_route"], D_eil),
            ga_distance
        )

        # Save observations in memory
        records.append({
            "run": run,
            "seed": seed,
            "algorithm": "NEPHILA-TSP",
            "distance": nephila_distance,
            "gap_percent": 100 * (
                nephila_distance / OPTIMUM - 1
            ),
            "runtime_seconds": nephila_time,
            "evaluations": nephila["tracker"]["full_evaluations"],
            "two_opt_checks": nephila["tracker"]["two_opt_checks"]
        })

        records.append({
            "run": run,
            "seed": seed,
            "algorithm": "GA-2opt",
            "distance": ga_distance,
            "gap_percent": 100 * (
                ga_distance / OPTIMUM - 1
            ),
            "runtime_seconds": ga_time,
            "evaluations": ga["evaluations"],
            "two_opt_checks": ga["two_opt_checks"]
        })

        # Save progress after each pair of runs
        df = pd.DataFrame(records)

        df.to_csv(
            output_dir / "eil51_30_runs.csv",
            index=False
        )

        print(
            f"Run {run:02d}/{N_RUNS} | "
            f"NEPHILA = {nephila_distance:.0f} | "
            f"GA-2opt = {ga_distance:.0f}",
            flush=True
        )

    # ------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------

    df = pd.DataFrame(records)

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

    summary.to_csv(
        output_dir / "eil51_summary.csv"
    )

    # ------------------------------------------------------------
    # Statistical comparison
    # ------------------------------------------------------------

    a = df.loc[
        df["algorithm"] == "NEPHILA-TSP",
        "distance"
    ].to_numpy()

    b = df.loc[
        df["algorithm"] == "GA-2opt",
        "distance"
    ].to_numpy()

    statistic, p_value = mannwhitneyu(
        a,
        b,
        alternative="two-sided"
    )

    # ------------------------------------------------------------
    # Final results
    # ------------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL SUMMARY - TSPLIB eil51")
    print("=" * 65)

    print(summary.to_string())

    print("\nSTATISTICAL COMPARISON")
    print("-" * 65)
    print("Mann-Whitney U:", statistic)
    print("p-value:", p_value)

    print("\nRESULTS SAVED TO:")
    print(output_dir)

    print("\nExperiment completed successfully.")

if __name__ == "__main__":
    main()
