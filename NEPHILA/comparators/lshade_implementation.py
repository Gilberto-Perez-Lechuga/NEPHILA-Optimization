import numpy as np
import time
from types import SimpleNamespace

def lshade_optimize(
    f,
    lower,
    upper,
    seed,
    config=None
):

    if config is None:
        config = lshade_config

    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)

    d = int(config["dimension"])
    budget = int(config["max_evaluations"])

    n_initial = int(config["initial_population"])
    n_minimum = int(config["minimum_population"])

    archive_ratio = float(config["archive_ratio"])
    p_rate = float(config["p_best_rate"])
    H = int(config["memory_size"])

    lower = np.broadcast_to(
        np.asarray(lower, dtype=float), (d,)
    ).copy()

    upper = np.broadcast_to(
        np.asarray(upper, dtype=float), (d,)
    ).copy()

    assert np.all(lower < upper)
    assert 4 <= n_minimum <= n_initial <= budget
    assert H >= 1
    assert 0 < p_rate <= 1
    assert archive_ratio >= 0

    evaluations = 0
    best_f = np.inf
    best_x = None

    history = []
    population_history = []
    archive_history = []
    memory_history = []

    # --------------------------------------------------------
    # Strict objective-evaluation accounting
    # --------------------------------------------------------

    def evaluate(x):

        nonlocal evaluations, best_f, best_x

        if evaluations >= budget:
            raise RuntimeError(
                "Evaluation budget exceeded."
            )

        value = float(f(x))

        if not np.isfinite(value):
            raise FloatingPointError(
                "Non-finite objective value."
            )

        evaluations += 1

        if value < best_f:

            best_f = value
            best_x = x.copy()

        history.append(best_f)

        return value

    # --------------------------------------------------------
    # Population initialization
    # --------------------------------------------------------

    X = rng.uniform(
        lower,
        upper,
        size=(n_initial, d)
    )

    fitness = np.array(
        [evaluate(x) for x in X],
        dtype=float
    )

    archive = np.empty((0, d))

    memory_F = np.full(
        H,
        float(config["initial_memory_F"])
    )

    memory_CR = np.full(
        H,
        float(config["initial_memory_CR"])
    )

    memory_position = 0
    generation = 0

    population_history.append(
        (evaluations, len(X))
    )

    archive_history.append(
        (evaluations, len(archive))
    )

    # --------------------------------------------------------
    # Main evolutionary search
    # --------------------------------------------------------

    while evaluations < budget:

        generation += 1

        n = len(X)

        ranking = np.argsort(
            fitness,
            kind="stable"
        )

        p_count = min(
            n,
            max(
                2,
                int(np.floor(p_rate * n + 0.5))
            )
        )

        # Generational rather than sequential replacement

        X_parent = X.copy()
        fitness_parent = fitness.copy()

        X_next = X.copy()
        fitness_next = fitness.copy()

        archive_parent = archive.copy()

        combined = np.vstack(
            (X_parent, archive_parent)
        )

        successful_F = []
        successful_CR = []
        improvements = []
        displaced_parents = []

        active_targets = min(
            n,
            budget - evaluations
        )

        # ----------------------------------------------------
        # Mutation, crossover and selection
        # ----------------------------------------------------

        for i in range(active_targets):

            memory_index = int(
                rng.integers(H)
            )

            mu_F = memory_F[memory_index]
            mu_CR = memory_CR[memory_index]

            # Cauchy sampling of mutation factor F

            F = (
                mu_F
                + 0.1 * rng.standard_cauchy()
            )

            while F <= 0 or not np.isfinite(F):

                F = (
                    mu_F
                    + 0.1 * rng.standard_cauchy()
                )

            F = min(F, 1.0)

            # Gaussian sampling of crossover rate CR
            # -1 is the terminal memory value

            if mu_CR == -1.0:

                CR = 0.0

            else:

                CR = float(
                    np.clip(
                        rng.normal(mu_CR, 0.1),
                        0.0,
                        1.0
                    )
                )

            # Select p-best solution

            pbest_index = int(
                ranking[rng.integers(p_count)]
            )

            # Select r1 from current population

            r1 = int(rng.integers(n))

            while r1 == i:
                r1 = int(rng.integers(n))

            # Select r2 from population and archive

            r2 = int(
                rng.integers(len(combined))
            )

            while r2 == i or r2 == r1:

                r2 = int(
                    rng.integers(len(combined))
                )

            # DE/current-to-pbest/1

            mutant = (
                X_parent[i]
                + F * (
                    X_parent[pbest_index]
                    - X_parent[i]
                )
                + F * (
                    X_parent[r1]
                    - combined[r2]
                )
            )

            # Parent-midpoint boundary correction

            mutant = np.where(
                mutant < lower,
                0.5 * (lower + X_parent[i]),
                mutant
            )

            mutant = np.where(
                mutant > upper,
                0.5 * (upper + X_parent[i]),
                mutant
            )

            # Binomial crossover

            crossover_mask = (
                rng.random(d) < CR
            )

            j_rand = int(rng.integers(d))

            crossover_mask[j_rand] = True

            trial = np.where(
                crossover_mask,
                mutant,
                X_parent[i]
            )

            assert np.all(trial >= lower)
            assert np.all(trial <= upper)

            trial_f = evaluate(trial)

            old_f = fitness_parent[i]

            # Non-worsening replacement

            if trial_f <= old_f:

                X_next[i] = trial
                fitness_next[i] = trial_f

            # Strict improvements update memory and archive

            if trial_f < old_f:

                successful_F.append(F)
                successful_CR.append(CR)

                improvements.append(
                    old_f - trial_f
                )

                displaced_parents.append(
                    X_parent[i].copy()
                )

        # ----------------------------------------------------
        # External archive update
        # ----------------------------------------------------

        if displaced_parents:

            archive = np.vstack(
                (
                    archive,
                    np.asarray(displaced_parents)
                )
            )

        archive_capacity = int(
            np.floor(
                archive_ratio * n + 0.5
            )
        )

        if len(archive) > archive_capacity:

            retained = rng.choice(
                len(archive),
                size=archive_capacity,
                replace=False
            )

            archive = archive[retained]

        # ----------------------------------------------------
        # Success-history memory adaptation
        # Weighted Lehmer means
        # ----------------------------------------------------

        if improvements:

            gains = np.asarray(
                improvements,
                dtype=float
            )

            weights = gains / np.sum(gains)

            SF = np.asarray(
                successful_F,
                dtype=float
            )

            SCR = np.asarray(
                successful_CR,
                dtype=float
            )

            denominator_F = np.sum(
                weights * SF
            )

            memory_F[memory_position] = (
                np.sum(weights * SF**2)
                / denominator_F
            )

            denominator_CR = np.sum(
                weights * SCR
            )

            if (
                memory_CR[memory_position] == -1
                or np.max(SCR) == 0
            ):

                memory_CR[memory_position] = -1.0

            else:

                memory_CR[memory_position] = (
                    np.sum(weights * SCR**2)
                    / denominator_CR
                )

            memory_position = (
                memory_position + 1
            ) % H

        X = X_next
        fitness = fitness_next

        # ----------------------------------------------------
        # Linear population size reduction
        # ----------------------------------------------------

        planned_population = int(
            np.floor(
                n_initial
                + (n_minimum - n_initial)
                * evaluations / budget
                + 0.5
            )
        )

        planned_population = max(
            n_minimum,
            min(len(X), planned_population)
        )

        if planned_population < len(X):

            survivors = np.argsort(
                fitness,
                kind="stable"
            )[:planned_population]

            X = X[survivors]
            fitness = fitness[survivors]

        # Resize archive after population reduction

        archive_capacity = int(
            np.floor(
                archive_ratio * len(X) + 0.5
            )
        )

        if len(archive) > archive_capacity:

            retained = rng.choice(
                len(archive),
                size=archive_capacity,
                replace=False
            )

            archive = archive[retained]

        # ----------------------------------------------------
        # Internal diagnostics
        # ----------------------------------------------------

        assert np.all(memory_F > 0)
        assert np.all(memory_F <= 1.0 + 1e-12)

        assert np.all(
            (memory_CR == -1.0)
            | (
                (memory_CR >= 0)
                & (memory_CR <= 1.0 + 1e-12)
            )
        )

        assert len(archive) <= archive_capacity

        population_history.append(
            (evaluations, len(X))
        )

        archive_history.append(
            (evaluations, len(archive))
        )

        memory_history.append({
            "generation": generation,
            "evaluations": evaluations,
            "population": len(X),
            "archive": len(archive),
            "successful_trials": len(improvements),
            "memory_F": memory_F.tolist(),
            "memory_CR": memory_CR.tolist()
        })

    runtime = time.perf_counter() - start_time

    history = np.asarray(
        history,
        dtype=float
    )

    population_history = np.asarray(
        population_history,
        dtype=int
    )

    archive_history = np.asarray(
        archive_history,
        dtype=int
    )

    assert evaluations == budget
    assert len(history) == budget
    assert np.all(np.diff(history) <= 0)
    assert len(X) == n_minimum

    return SimpleNamespace(
        best_value=float(best_f),
        best_x=best_x.copy(),
        history=history,
        evaluations=evaluations,
        runtime_sec=runtime,
        generations=generation,
        population_history=population_history,
        archive_history=archive_history,
        memory_history=memory_history,
        final_memory_F=memory_F.copy(),
        final_memory_CR=memory_CR.copy()
    )
