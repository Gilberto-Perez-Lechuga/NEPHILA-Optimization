import numpy as np
import time
from types import SimpleNamespace

def icspm_hdp_mutation(x, lower, upper, pm, eta, rng):

    x = np.asarray(x, dtype=float).copy()

    lower = np.broadcast_to(lower, x.shape)
    upper = np.broadcast_to(upper, x.shape)

    span = upper - lower

    mask = rng.random(x.size) <= pm

    indices = np.flatnonzero(mask)

    if indices.size == 0:
        return x

    delta1 = np.clip(
        (x[indices] - lower[indices]) / span[indices],
        0.0, 1.0
    )

    delta2 = np.clip(
        (upper[indices] - x[indices]) / span[indices],
        0.0, 1.0
    )

    r = rng.random(indices.size)

    power = 1.0 / (eta + 1.0)

    delta = np.empty(indices.size)

    left = r <= 0.5
    right = ~left

    delta[left] = (
        (
            2.0 * r[left]
            + (1.0 - 2.0 * r[left])
            * (1.0 - delta1[left]) ** (eta + 1.0)
        ) ** power
        - 1.0
    )

    delta[right] = (
        1.0
        - (
            2.0 * (1.0 - r[right])
            + 2.0 * (r[right] - 0.5)
            * (1.0 - delta2[right]) ** (eta + 1.0)
        ) ** power
    )

    x[indices] += delta * span[indices]

    return np.clip(x, lower, upper)


def icspm_optimize(f, lower, upper, seed, config=None):

    if config is None:
        config = icspm_config

    start = time.perf_counter()

    rng = np.random.default_rng(seed)

    d = int(config["dimension"])
    budget = int(config["max_evaluations"])

    n = int(config["population_size"])
    s = int(config["number_of_islands"])

    mf = int(config["migration_frequency"])
    mr = float(config["migration_rate"])

    pa = float(config["abandonment_rate"])

    pm = float(config["mutation_probability"])
    eta = float(config["distribution_index"])

    assert n % s == 0
    assert s >= 2
    assert budget >= n
    assert mf >= 1
    assert 0.0 <= pm <= 1.0
    assert eta >= 0.0
    assert 0.0 <= pa < 1.0
    assert 0.0 < mr < 1.0

    k = n // s

    # Explicit rounding convention
    nr = int(np.floor(k * mr))
    na = int(np.floor(k * pa))

    assert k >= 2
    assert 1 <= nr < k

    lower = np.broadcast_to(
        np.asarray(lower, dtype=float), (d,)
    ).copy()

    upper = np.broadcast_to(
        np.asarray(upper, dtype=float), (d,)
    ).copy()

    assert np.all(upper > lower)

    evaluations = 0
    best_value = np.inf
    best_x = None

    history = []

    mutation_evaluations = 0
    abandonment_evaluations = 0

    accepted_mutations = 0
    unchanged_mutations = 0

    migration_waves = 0
    migrant_transfers = 0

    completed_sweeps = 0

    migration_history = []

    # --------------------------------------------------------
    # Strict objective evaluation accounting
    # --------------------------------------------------------

    def evaluate(x):

        nonlocal evaluations
        nonlocal best_value
        nonlocal best_x

        if evaluations >= budget:
            raise RuntimeError(
                "Objective evaluation budget exceeded."
            )

        value = float(f(x))

        if not np.isfinite(value):
            raise ValueError(
                "Non-finite objective value."
            )

        evaluations += 1

        if value < best_value:
            best_value = value
            best_x = x.copy()

        history.append(best_value)

        return value

    # --------------------------------------------------------
    # 3. Independent island initialization
    # --------------------------------------------------------

    X = rng.uniform(
        lower,
        upper,
        size=(s, k, d)
    )

    fitness = np.empty((s, k))

    for j in range(s):
        for i in range(k):
            fitness[j, i] = evaluate(X[j, i])

    initialization_evaluations = evaluations

    # --------------------------------------------------------
    # 4. Evolution of the islands
    # --------------------------------------------------------

    while evaluations < budget:

        sweep_completed = True

        island_order = rng.permutation(s)

        for j in island_order:

            if evaluations >= budget:
                sweep_completed = False
                break

            # Random parent selection

            a = int(rng.integers(k))

            parent = X[j, a].copy()

            candidate = icspm_hdp_mutation(
                parent,
                lower,
                upper,
                pm,
                eta,
                rng
            )

            if np.array_equal(candidate, parent):
                unchanged_mutations += 1

            candidate_value = evaluate(candidate)

            mutation_evaluations += 1

            # Random competitive selection

            b = int(rng.integers(k - 1))

            if b >= a:
                b += 1

            if candidate_value < fitness[j, b]:

                X[j, b] = candidate

                fitness[j, b] = candidate_value

                accepted_mutations += 1

            # ------------------------------------------------
            # 5. Abandonment of the worst solutions
            # ------------------------------------------------

            worst_indices = np.argsort(
                fitness[j]
            )[::-1][:na]

            for idx in worst_indices:

                if evaluations >= budget:
                    sweep_completed = False
                    break

                new_solution = rng.uniform(
                    lower,
                    upper
                )

                new_value = evaluate(new_solution)

                abandonment_evaluations += 1

                X[j, idx] = new_solution

                fitness[j, idx] = new_value

            if not sweep_completed:
                break

        if sweep_completed:
            completed_sweeps += 1

        # ----------------------------------------------------
        # 6. Synchronous random-ring migration
        # ----------------------------------------------------

        if (
            sweep_completed
            and completed_sweeps % mf == 0
            and evaluations < budget
        ):

            ring = rng.permutation(s)

            X_snapshot = X.copy()
            fitness_snapshot = fitness.copy()

            for pos in range(s):

                source = int(ring[pos])

                destination = int(
                    ring[(pos + 1) % s]
                )

                best_indices = np.argsort(
                    fitness_snapshot[source]
                )[:nr]

                worst_indices = np.argsort(
                    fitness_snapshot[destination]
                )[::-1][:nr]

                X[destination, worst_indices] = (
                    X_snapshot[source, best_indices]
                )

                fitness[destination, worst_indices] = (
                    fitness_snapshot[source, best_indices]
                )

                migrant_transfers += nr

            migration_waves += 1

            migration_history.append({
                "wave": migration_waves,
                "evaluations": evaluations,
                "completed_sweeps": completed_sweeps,
                "ring": ring.tolist()
            })

    # --------------------------------------------------------
    # 7. Internal consistency checks
    # --------------------------------------------------------

    history = np.asarray(history, dtype=float)

    assert evaluations == budget

    assert len(history) == budget

    assert np.all(np.diff(history) <= 0.0)

    assert np.all(best_x >= lower)
    assert np.all(best_x <= upper)

    assert np.all(X >= lower)
    assert np.all(X <= upper)

    assert history[-1] == best_value

    assert (
        initialization_evaluations
        + mutation_evaluations
        + abandonment_evaluations
        == evaluations
    )

    assert migrant_transfers == migration_waves * s * nr

    return SimpleNamespace(

        best_value=float(best_value),

        best_x=best_x.copy(),

        history=history,

        evaluations=evaluations,

        runtime_sec=time.perf_counter() - start,

        initialization_evaluations=(
            initialization_evaluations
        ),

        mutation_evaluations=mutation_evaluations,

        abandonment_evaluations=(
            abandonment_evaluations
        ),

        accepted_mutations=accepted_mutations,

        unchanged_mutations=unchanged_mutations,

        completed_sweeps=completed_sweeps,

        migration_waves=migration_waves,

        migrant_transfers=migrant_transfers,

        migration_history=migration_history,

        final_population=X.copy(),

        final_fitness=fitness.copy()
    )
