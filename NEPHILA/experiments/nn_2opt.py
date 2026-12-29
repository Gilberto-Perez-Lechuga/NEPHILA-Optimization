# Portable wrapper of Untitled13 cell index 65; only data and output roots adapted.
from experiments._tsplib_setup import paths

def main():
    args = paths()

    # ============================================================
    # STEP 91.2 — NEAREST NEIGHBOR + 2-OPT BENCHMARK
    # NEPHILA — Reviewer Request 48
    # ============================================================

    from pathlib import Path
    from datetime import datetime
    import numpy as np
    import pandas as pd
    import time
    import json

    # ------------------------------------------------------------
    # 1. Experimental configuration
    # ------------------------------------------------------------

    ROOT = args.data_dir

    OUT = args.output
    OUT.mkdir(parents=True, exist_ok=True)

    INSTANCES = {
        "eil51":   {"n": 51,  "optimum": 426},
        "berlin52": {"n": 52,  "optimum": 7542},
        "kroA100": {"n": 100, "optimum": 21282},
        "ch150":   {"n": 150, "optimum": 6528}
    }

    N_RUNS = 10
    MASTER_SEED = 20261211

    # Common upper bound for the reference heuristic.
    MAX_2OPT_CHECKS = 132056

    # ------------------------------------------------------------
    # 2. TSPLIB instance reader
    # ------------------------------------------------------------

    def read_tsplib(path, expected_n):

        coords = []
        header = {}
        reading = False

        with open(path, "r") as file:

            for line in file:

                line = line.strip()

                if line == "NODE_COORD_SECTION":
                    reading = True
                    continue

                if line == "EOF":
                    break

                if reading and line:
                    parts = line.split()

                    if len(parts) >= 3:
                        coords.append((
                            int(parts[0]),
                            float(parts[1]),
                            float(parts[2])
                        ))

                elif ":" in line:
                    key, value = line.split(":", 1)
                    header[key.strip()] = value.strip()

        if header.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
            raise ValueError(f"Unsupported distance type: {path}")

        coords.sort(key=lambda x: x[0])

        if len(coords) != expected_n:
            raise ValueError(f"Incorrect dimension: {path}")

        if len({row[0] for row in coords}) != expected_n:
            raise ValueError(f"Duplicate node identifiers: {path}")

        return np.array(
            [[x, y] for _, x, y in coords],
            dtype=float
        )


    def distance_matrix(coords):

        diff = coords[:, None, :] - coords[None, :, :]

        distances = np.sqrt(
            np.sum(diff**2, axis=2)
        )

        # TSPLIB EUC_2D rounding convention
        return np.floor(distances + 0.5).astype(np.int64)


    # ------------------------------------------------------------
    # 3. Nearest Neighbor
    # ------------------------------------------------------------

    def nearest_neighbor(D, start):

        n = len(D)

        unvisited = np.ones(n, dtype=bool)
        unvisited[start] = False

        tour = [start]
        current = start
        nn_checks = 0

        while len(tour) < n:

            candidates = np.flatnonzero(unvisited)

            nn_checks += len(candidates)

            next_city = candidates[
                np.argmin(D[current, candidates])
            ]

            tour.append(int(next_city))
            unvisited[next_city] = False
            current = next_city

        return np.array(tour, dtype=int), nn_checks


    def tour_length(tour, D):

        return int(
            D[tour, np.roll(tour, -1)].sum()
        )


    # ------------------------------------------------------------
    # 4. Budget-controlled 2-opt
    # ------------------------------------------------------------

    def two_opt(tour, D, max_checks):

        tour = tour.copy()
        n = len(tour)

        checks = 0
        accepted_moves = 0
        termination = "local_optimum"

        while True:

            improved = False

            for i in range(n - 1):

                a = tour[i]
                b = tour[i + 1]

                for j in range(i + 2, n):

                    if i == 0 and j == n - 1:
                        continue

                    if checks >= max_checks:

                        termination = "budget_limit"

                        return (
                            tour,
                            checks,
                            accepted_moves,
                            termination
                        )

                    c = tour[j]
                    d = tour[(j + 1) % n]

                    delta = (
                        D[a, c] + D[b, d]
                        - D[a, b] - D[c, d]
                    )

                    checks += 1

                    if delta < 0:

                        tour[i + 1:j + 1] = (
                            tour[i + 1:j + 1][::-1]
                        )

                        accepted_moves += 1
                        improved = True
                        break

                if improved:
                    break

            if not improved:
                break

        return tour, checks, accepted_moves, termination


    # ------------------------------------------------------------
    # 5. Execute only 40 benchmark runs
    # ------------------------------------------------------------

    records = []

    print("=" * 72)
    print("NEPHILA — REVIEWER REQUEST 48")
    print("NEAREST NEIGHBOR + 2-OPT")
    print("=" * 72)

    for instance_id, (name, config) in enumerate(
        INSTANCES.items()
    ):

        coords = read_tsplib(
            ROOT / f"{name}.tsp",
            config["n"]
        )

        D = distance_matrix(coords)

        rng = np.random.default_rng(
            MASTER_SEED + instance_id
        )

        # Ten distinct starting cities
        starts = rng.choice(
            config["n"],
            size=N_RUNS,
            replace=False
        )

        print(f"\nINSTANCE: {name}")

        for run, start in enumerate(starts, 1):

            t0 = time.perf_counter()

            initial_tour, nn_checks = nearest_neighbor(
                D, int(start)
            )

            initial_length = tour_length(
                initial_tour, D
            )

            final_tour, checks, moves, termination = two_opt(
                initial_tour,
                D,
                MAX_2OPT_CHECKS
            )

            final_length = tour_length(final_tour, D)

            runtime = time.perf_counter() - t0

            # Basic correctness checks
            assert np.array_equal(
                np.sort(final_tour),
                np.arange(config["n"])
            )

            assert final_length <= initial_length
            assert checks <= MAX_2OPT_CHECKS
            assert final_length >= config["optimum"]

            gap = 100.0 * (
                final_length - config["optimum"]
            ) / config["optimum"]

            improvement = 100.0 * (
                initial_length - final_length
            ) / initial_length

            records.append({
                "instance": name,
                "dimension": config["n"],
                "run": run,
                "seed": MASTER_SEED + instance_id,
                "start_city_index": int(start),
                "known_optimum": config["optimum"],
                "initial_length": initial_length,
                "final_length": final_length,
                "gap_percent": gap,
                "improvement_percent": improvement,
                "nn_distance_checks": nn_checks,
                "complete_tour_evaluations": 2,
                "two_opt_checks": checks,
                "accepted_moves": moves,
                "termination": termination,
                "runtime_seconds": runtime,
                "final_tour": " ".join(
                    map(str, final_tour.tolist())
                )
            })

            print(
                f"Run {run:02d} | "
                f"NN={initial_length:6d} | "
                f"NN-2opt={final_length:6d} | "
                f"Gap={gap:7.2f}% | "
                f"Checks={checks:7d} | "
                f"Time={runtime:.4f}s"
            )

    # ------------------------------------------------------------
    # 6. Descriptive statistics
    # ------------------------------------------------------------

    results = pd.DataFrame(records)

    summary = results.groupby(
        "instance", sort=False
    ).agg(
        runs=("final_length", "count"),
        optimum=("known_optimum", "first"),
        mean_initial=("initial_length", "mean"),
        mean_final=("final_length", "mean"),
        std_final=("final_length", "std"),
        median_final=("final_length", "median"),
        best=("final_length", "min"),
        worst=("final_length", "max"),
        mean_gap=("gap_percent", "mean"),
        mean_improvement=("improvement_percent", "mean"),
        mean_nn_checks=("nn_distance_checks", "mean"),
        mean_2opt_checks=("two_opt_checks", "mean"),
        mean_runtime=("runtime_seconds", "mean"),
        budget_limit_runs=(
            "termination",
            lambda x: (x == "budget_limit").sum()
        )
    ).reset_index()

    # ------------------------------------------------------------
    # 7. Save reproducible results
    # ------------------------------------------------------------

    results.to_csv(
        OUT / "NN_2opt_Run_Level_Results.csv",
        index=False
    )

    summary.to_csv(
        OUT / "NN_2opt_Summary.csv",
        index=False
    )

    protocol = {
        "step": "91.2",
        "reviewer_request": 48,
        "algorithm": "Nearest Neighbor + first-improvement 2-opt",
        "instances": INSTANCES,
        "runs_per_instance": N_RUNS,
        "total_runs": len(results),
        "master_seed": MASTER_SEED,
        "max_2opt_checks": MAX_2OPT_CHECKS,
        "distance_type": "TSPLIB EUC_2D",
        "starting_city": "sampled without replacement",
        "termination": "local optimum or budget limit",
        "runtime_excludes_distance_matrix": True,
        "timestamp": datetime.now().isoformat()
    }

    with open(OUT / "Experimental_Protocol.json", "w") as file:
        json.dump(protocol, file, indent=4)

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    print(summary.round(4).to_string(index=False))

    print("\nTotal runs:", len(results))
    print("Results saved to:", OUT)

    print("\nSTEP 91.2 COMPLETED")


if __name__ == "__main__":
    main()
