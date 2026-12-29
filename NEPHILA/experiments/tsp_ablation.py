# Portable wrapper of archived TSP notebook cell index 133; only output root adapted.
from nephila.tsp import *
from experiments._tsplib_setup import paths, load_matrices

def main():
    args = paths()
    matrices_tsplib = load_matrices(args.data_dir, ['kroA100'])
    import numpy as np
    import pandas as pd
    import json
    import time
    from pathlib import Path

    BASE = args.output
    BASE.mkdir(parents=True, exist_ok=True)

    MODES = ["no_heavy", "no_relocation", "uniform"]
    ORIGINAL_SAMPLE = SoftmaxPolicy.sample_action
    ORIGINAL_UPDATE = SoftmaxPolicy.update

    def run_ablation(mode, seed):

        def sample(self):
            p = np.asarray(self.probabilities(), dtype=float).copy()

            if mode == "no_heavy":
                p[2] = 0.0
            elif mode == "no_relocation":
                p[3] = 0.0
            elif mode == "uniform":
                p[:] = 0.25

            p /= p.sum()
            action = int(self.rng.choice(4, p=p))
            return action, p.copy()

        def update(self, action, probabilities, reward):
            if mode != "uniform":
                return ORIGINAL_UPDATE(
                    self, action, probabilities, reward
                )

        try:
            SoftmaxPolicy.sample_action = sample
            SoftmaxPolicy.update = update

            start = time.perf_counter()

            result = run_noa_tsp_final(
                D=matrices_tsplib["kroA100"],
                seed=seed,
                max_generations=500,
                population_size=30,
                n_candidates=3,
                evaluation_budget=15030,
                eta=5.0
            )

            elapsed = time.perf_counter() - start

            return {
                "distance": float(result["final_best"]),
                "runtime": elapsed,
                "evaluations": int(
                    result["tracker"]["full_evaluations"]
                ),
                "two_opt_checks": int(
                    result["tracker"]["two_opt_checks"]
                ),
                "generations": int(
                    result["completed_generations"]
                )
            }

        finally:
            SoftmaxPolicy.sample_action = ORIGINAL_SAMPLE
            SoftmaxPolicy.update = ORIGINAL_UPDATE


    try:
        for mode in MODES:

            folder = BASE / mode
            folder.mkdir(parents=True, exist_ok=True)

            print("\n" + "=" * 55)
            print("ABLATION:", mode)
            print("=" * 55, flush=True)

            for run in range(1, 31):

                seed = 20261008 + run - 1
                path = folder / f"run_{run:02d}.json"

                if path.exists():
                    with open(path) as f:
                        saved = json.load(f)

                    if (
                        saved.get("completed") is True
                        and saved.get("seed") == seed
                        and saved.get("mode") == mode
                    ):
                        print(
                            f"{mode} | Run {run:02d}: saved",
                            flush=True
                        )
                        continue

                result = run_ablation(mode, seed)

                record = {
                    "completed": True,
                    "instance": "kroA100",
                    "mode": mode,
                    "run": run,
                    "seed": seed,
                    "budget": 15030,
                    "gap_percent": 100 * (
                        result["distance"] / 21282 - 1
                    ),
                    **result
                }

                temporary = path.with_suffix(".tmp")

                with open(temporary, "w") as f:
                    json.dump(record, f, indent=2)

                temporary.replace(path)

                print(
                    f"{mode} | {run:02d}/30 | "
                    f"Distance={result['distance']:.0f} | "
                    f"Evals={result['evaluations']}",
                    flush=True
                )

    finally:
        SoftmaxPolicy.sample_action = ORIGINAL_SAMPLE
        SoftmaxPolicy.update = ORIGINAL_UPDATE


    # Consolidate completed runs

    rows = []

    for mode in MODES:
        folder = BASE / mode

        for run in range(1, 31):
            path = folder / f"run_{run:02d}.json"

            if path.exists():
                with open(path) as f:
                    record = json.load(f)

                if record.get("completed"):
                    rows.append(record)

    df = pd.DataFrame(rows)

    df.to_csv(BASE / "ablation_runs.csv", index=False)

    summary = df.groupby("mode").agg(
        runs=("distance", "count"),
        mean_distance=("distance", "mean"),
        std_distance=("distance", "std"),
        best_distance=("distance", "min"),
        mean_gap=("gap_percent", "mean"),
        mean_runtime=("runtime", "mean"),
        mean_evaluations=("evaluations", "mean"),
        mean_two_opt_checks=("two_opt_checks", "mean")
    )

    summary.to_csv(BASE / "ablation_summary.csv")

    print("\n" + "=" * 65)
    print("FINAL ABLATION SUMMARY - kroA100")
    print("=" * 65)
    print(summary.to_string())

    print("\nSaved to:", BASE)
    print("EXPERIMENT COMPLETED")

if __name__ == "__main__":
    main()
