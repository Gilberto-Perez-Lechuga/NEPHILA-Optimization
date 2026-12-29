import numpy as np
import time
from types import SimpleNamespace

def cshdp_mutation(x, lower, upper, pm, eta, rng):

    x = np.asarray(x, dtype=float)

    lower = np.broadcast_to(
        np.asarray(lower, dtype=float), x.shape
    )

    upper = np.broadcast_to(
        np.asarray(upper, dtype=float), x.shape
    )

    span = upper - lower

    if np.any(span <= 0):
        raise ValueError("Invalid bounds")

    if not 0 <= pm <= 1:
        raise ValueError("Invalid mutation probability")

    if not np.isfinite(eta) or eta < 0:
        raise ValueError("Invalid distribution index")

    y = x.copy()
    q = eta + 1.0

    for j in range(len(x)):

        if rng.random() <= pm:

            delta1 = np.clip(
                (x[j] - lower[j]) / span[j],
                0.0, 1.0
            )

            delta2 = np.clip(
                (upper[j] - x[j]) / span[j],
                0.0, 1.0
            )

            r = rng.random()

            if r <= 0.5:

                a = (
                    2*r
                    + (1 - 2*r)*(1 - delta1)**q
                )

                delta = (
                    np.clip(a, 0, 1)**(1/q) - 1
                )

            else:

                a = (
                    2*(1-r)
                    + (2*r-1)*(1-delta2)**q
                )

                delta = (
                    1 - np.clip(a, 0, 1)**(1/q)
                )

            y[j] = x[j] + delta*span[j]

    return np.clip(y, lower, upper)


def cshdp_optimize(f, lower, upper, seed, config=None):

    if config is None:
        config = cshdp_config

    d = int(config["dimension"])
    n = int(config["population_size"])
    budget = int(config["max_evaluations"])

    pa = float(config["abandonment_rate"])
    pm = float(config["mutation_probability"])
    eta = float(config["distribution_index"])

    if d < 1 or n < 2 or budget < n:
        raise ValueError("Invalid configuration")

    if not 0 <= pa < 1:
        raise ValueError("Invalid abandonment rate")

    if not 0 <= pm <= 1:
        raise ValueError("Invalid mutation probability")

    if not np.isfinite(eta) or eta < 0:
        raise ValueError("Invalid distribution index")

    lower = np.broadcast_to(
        np.asarray(lower, dtype=float), (d,)
    ).copy()

    upper = np.broadcast_to(
        np.asarray(upper, dtype=float), (d,)
    ).copy()

    if (
        not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(upper <= lower)
    ):
        raise ValueError("Invalid bounds")

    rng = np.random.default_rng(seed)

    n_abandon = int(np.floor(pa*n))

    evaluations = 0
    initialization_evaluations = 0
    mutation_evaluations = 0
    abandonment_evaluations = 0

    accepted_mutations = 0
    unchanged_mutations = 0
    completed_iterations = 0

    best_value = np.inf
    best_x = None
    history = []

    start_time = time.perf_counter()

    # Strict objective evaluation accounting

    def evaluate(x):

        nonlocal evaluations, best_value, best_x

        if evaluations >= budget:
            raise RuntimeError("FE budget exceeded")

        value = float(f(x))

        evaluations += 1

        if not np.isfinite(value):
            raise FloatingPointError(
                "Non-finite objective value"
            )

        if value < best_value:

            best_value = value
            best_x = np.asarray(x).copy()

        history.append(best_value)

        return value

    # Population initialization

    X = rng.uniform(
        lower, upper, size=(n, d)
    )

    fitness = np.empty(n)

    for i in range(n):

        fitness[i] = evaluate(X[i])

        initialization_evaluations += 1

    # Main optimization loop

    while evaluations < budget:

        i = int(rng.integers(n))

        parent = X[i].copy()

        candidate = cshdp_mutation(
            parent, lower, upper, pm, eta, rng
        )

        if np.array_equal(candidate, parent):
            unchanged_mutations += 1

        candidate_fitness = evaluate(candidate)

        mutation_evaluations += 1

        # Independent competitor selection

        j = int(rng.integers(n))

        if candidate_fitness < fitness[j]:

            X[j] = candidate.copy()

            fitness[j] = candidate_fitness

            accepted_mutations += 1

        # Abandonment of worst individuals

        worst_indices = np.argsort(
            fitness, kind="stable"
        )[::-1][:n_abandon]

        replacements = 0

        for k in worst_indices:

            if evaluations >= budget:
                break

            new_x = rng.uniform(lower, upper)

            new_fitness = evaluate(new_x)

            X[k] = new_x

            fitness[k] = new_fitness

            abandonment_evaluations += 1

            replacements += 1

        if replacements == n_abandon:
            completed_iterations += 1

    runtime_sec = time.perf_counter() - start_time

    history = np.asarray(history, dtype=float)

    # Internal consistency checks

    assert evaluations == budget
    assert len(history) == budget
    assert np.all(np.diff(history) <= 0)
    assert history[-1] == best_value

    assert (
        initialization_evaluations
        + mutation_evaluations
        + abandonment_evaluations
        == evaluations
    )

    assert np.all(best_x >= lower)
    assert np.all(best_x <= upper)
    assert np.all(X >= lower)
    assert np.all(X <= upper)

    return SimpleNamespace(

        best_value=best_value,
        best_x=best_x.copy(),
        history=history,
        evaluations=evaluations,
        runtime_sec=runtime_sec,

        initialization_evaluations=(
            initialization_evaluations
        ),

        mutation_evaluations=mutation_evaluations,

        abandonment_evaluations=(
            abandonment_evaluations
        ),

        accepted_mutations=accepted_mutations,

        unchanged_mutations=unchanged_mutations,

        completed_iterations=completed_iterations,

        final_population=X.copy(),

        final_fitness=fitness.copy()
    )
