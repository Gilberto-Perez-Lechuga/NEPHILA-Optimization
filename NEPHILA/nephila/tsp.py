# Historical definitions extracted using the same recovery rule as cell 116.
# GA-2opt comes from corrected cell 121. Earlier failed cell 120 is archival only.
import numpy as np
import pandas as pd
import time
import json
import os
from pathlib import Path
from dataclasses import dataclass

# Historical runner default was supplied by the Colab session. Use a local output path.
RESULTS_DIR = Path("outputs/synthetic_tsp")

def generate_tsp_cities(
    n_cities,
    seed,
    coordinate_max_km
):
    rng = np.random.default_rng(seed)

    return rng.uniform(
        0.0,
        coordinate_max_km,
        size=(n_cities, 2)
    )

def euclidean_distance_matrix(cities):

    differences = (
        cities[:, None, :] - cities[None, :, :]
    )

    D = np.sqrt(
        np.sum(differences ** 2, axis=2)
    )

    np.fill_diagonal(D, 0.0)

    return D

def validate_route(route, n_cities):

    route = np.asarray(route)

    if route.ndim != 1:
        raise ValueError("Route must be one-dimensional.")

    if len(route) != n_cities:
        raise ValueError("Incorrect number of cities.")

    if not np.issubdtype(route.dtype, np.integer):
        raise ValueError("City indices must be integers.")

    if not np.array_equal(
        np.sort(route),
        np.arange(n_cities)
    ):
        raise ValueError("Invalid city permutation.")

    return True

def route_distance(route, D):

    validate_route(route, D.shape[0])

    next_cities = np.roll(route, -1)

    return float(
        np.sum(D[route, next_cities])
    )

def generate_random_route(n_cities, rng):

    return rng.permutation(n_cities)

def two_opt_move(route, D, i, j):

    route = np.asarray(route, dtype=int)

    n = len(route)

    if not (0 <= i < j < n):
        raise ValueError("Invalid 2-opt indices.")

    # Exclude reversal of the entire cyclic tour
    if i == 0 and j == n - 1:
        raise ValueError("Degenerate 2-opt move.")

    a = route[(i - 1) % n]
    b = route[i]
    c = route[j]
    d = route[(j + 1) % n]

    delta = (
        D[a, c]
        + D[b, d]
        - D[a, b]
        - D[c, d]
    )

    new_route = route.copy()

    new_route[i:j + 1] = (
        new_route[i:j + 1][::-1]
    )

    return new_route, float(delta)

def limited_two_opt(route, D, max_attempts, rng):

    current_route = np.asarray(route, dtype=int).copy()
    current_distance = route_distance(current_route, D)

    n = len(current_route)
    attempts = 0
    accepted = 0

    if max_attempts < 0:
        raise ValueError("max_attempts must be nonnegative.")

    for _ in range(max_attempts):

        i, j = sorted(
            rng.choice(n, size=2, replace=False)
        )

        if i == 0 and j == n - 1:
            continue

        attempts += 1

        candidate, delta = two_opt_move(
            current_route, D, i, j
        )

        if delta < -1e-12:
            current_route = candidate
            current_distance += delta
            accepted += 1

    # Verify the accumulated distance
    verified_distance = route_distance(
        current_route, D
    )

    assert np.isclose(
        current_distance,
        verified_distance,
        atol=1e-8
    )

    return (
        current_route,
        verified_distance,
        attempts,
        accepted
    )

def adaptive_two_opt_budget(
    stagnation,
    k_min=20,
    k_max=100,
    alpha=5
):
    if stagnation < 0:
        raise ValueError(
            "Stagnation must be nonnegative."
        )

    if not (0 <= k_min <= k_max):
        raise ValueError(
            "Invalid 2-opt budget limits."
        )

    if alpha < 0:
        raise ValueError(
            "Alpha must be nonnegative."
        )

    k = k_min + int(np.floor(alpha * stagnation))

    return min(k_max, k)

def local_inversion(route, rng, min_length=2, max_length=8):

    route = np.asarray(route, dtype=int)
    n = len(route)

    if not (2 <= min_length <= max_length <= n - 1):
        raise ValueError("Invalid inversion length limits.")

    length = int(
        rng.integers(min_length, max_length + 1)
    )

    start = int(
        rng.integers(0, n - length + 1)
    )

    end = start + length

    candidate = route.copy()

    candidate[start:end] = candidate[start:end][::-1]

    return candidate, length

def global_heavy_tailed_inversion(
    route,
    rng,
    beta=1.5
):

    route = np.asarray(route, dtype=int)
    n = len(route)

    if n < 3:
        raise ValueError("At least 3 cities are required.")

    if beta <= 0:
        raise ValueError("Beta must be positive.")

    # Possible segment lengths
    lengths = np.arange(2, n)

    # Discrete heavy-tailed distribution
    probabilities = lengths.astype(float) ** (
        -(1.0 + beta)
    )

    probabilities /= probabilities.sum()

    # Sample inversion length
    length = int(
        rng.choice(lengths, p=probabilities)
    )

    # Sample segment position
    start = int(
        rng.integers(0, n - length + 1)
    )

    candidate = route.copy()

    candidate[start:start + length] = (
        candidate[start:start + length][::-1]
    )

    return candidate, length

def segment_relocation(
    route,
    rng,
    min_length=1,
    max_length=5
):

    route = np.asarray(route, dtype=int)
    n = len(route)

    if not (1 <= min_length <= max_length < n):
        raise ValueError(
            "Invalid relocation segment limits."
        )

    # Select segment length
    length = int(
        rng.integers(min_length, max_length + 1)
    )

    # Select segment to relocate
    start = int(
        rng.integers(0, n - length + 1)
    )

    segment = route[start:start + length].copy()

    # Remove selected segment
    remaining = np.concatenate([
        route[:start],
        route[start + length:]
    ])

    # Select a different insertion position
    positions = np.arange(len(remaining) + 1)
    positions = positions[positions != start]

    insert_at = int(
        rng.choice(positions)
    )

    # Construct new permutation
    candidate = np.concatenate([
        remaining[:insert_at],
        segment,
        remaining[insert_at:]
    ])

    return candidate, length

class SoftmaxPolicy:

    ACTION_NAMES = [
        "Local inversion",
        "Limited 2-opt",
        "Heavy-tailed exploration",
        "Segment relocation"
    ]

    def __init__(
        self,
        rng,
        learning_rate=0.03,
        temperature=1.0
    ):

        self.rng = rng
        self.learning_rate = learning_rate
        self.temperature = temperature

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        if learning_rate <= 0:
            raise ValueError(
                "Learning rate must be positive."
            )

        self.logits = np.zeros(4)

        self.baseline = 0.0
        self.baseline_decay = 0.9

    def probabilities(self):

        z = self.logits / self.temperature

        z = z - np.max(z)

        exp_z = np.exp(z)

        return exp_z / np.sum(exp_z)

    def sample_action(self):

        probabilities = self.probabilities()

        action = int(
            self.rng.choice(
                4,
                p=probabilities
            )
        )

        return action, probabilities.copy()

    def update(self, action, probabilities, reward):

        advantage = reward - self.baseline

        gradient = -probabilities.copy()

        gradient[action] += 1.0

        self.logits += (
            self.learning_rate
            * advantage
            * gradient
            / self.temperature
        )

        self.logits = np.clip(
            self.logits,
            -8.0,
            8.0
        )

        self.baseline = (
            self.baseline_decay * self.baseline
            + (1.0 - self.baseline_decay) * reward
        )

class SoftmaxPolicy:

    ACTION_NAMES = [
        "Local inversion",
        "Limited 2-opt",
        "Heavy-tailed exploration",
        "Segment relocation"
    ]

    def __init__(
        self,
        rng,
        learning_rate=0.03,
        temperature=1.0
    ):

        self.rng = rng
        self.learning_rate = learning_rate
        self.temperature = temperature

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        if learning_rate <= 0:
            raise ValueError(
                "Learning rate must be positive."
            )

        self.logits = np.zeros(4)

        self.baseline = 0.0
        self.baseline_decay = 0.9

    def probabilities(self):

        z = self.logits / self.temperature

        z = z - np.max(z)

        exp_z = np.exp(z)

        return exp_z / np.sum(exp_z)

    def sample_action(self):

        probabilities = self.probabilities()

        action = int(
            self.rng.choice(
                4,
                p=probabilities
            )
        )

        return action, probabilities.copy()

    def update(self, action, probabilities, reward):

        advantage = reward - self.baseline

        gradient = -probabilities.copy()

        gradient[action] += 1.0

        self.logits += (
            self.learning_rate
            * advantage
            * gradient
            / self.temperature
        )

        self.logits = np.clip(
            self.logits,
            -8.0,
            8.0
        )

        self.baseline = (
            self.baseline_decay * self.baseline
            + (1.0 - self.baseline_decay) * reward
        )

def compute_operator_reward(
    old_distance,
    new_distance,
    operator_cost,
    cost_weight=0.05,
    reference_cost=100,
    epsilon=1e-12
):

    if not (
        np.isfinite(old_distance)
        and np.isfinite(new_distance)
    ):
        raise ValueError("Distances must be finite.")

    if old_distance <= 0 or new_distance <= 0:
        raise ValueError("Distances must be positive.")

    if operator_cost < 0:
        raise ValueError("Operator cost cannot be negative.")

    if reference_cost <= 0:
        raise ValueError("Reference cost must be positive.")

    if cost_weight < 0:
        raise ValueError("Cost weight must be nonnegative.")

    relative_improvement = max(
        old_distance - new_distance,
        0.0
    ) / max(old_distance, epsilon)

    normalized_cost = (
        operator_cost / reference_cost
    )

    reward = (
        relative_improvement
        - cost_weight * normalized_cost
    )

    reward = float(
        np.clip(reward, -1.0, 1.0)
    )

    return reward

def build_edge_quality_matrix(routes, D):

    routes = np.asarray(routes, dtype=int)
    n = D.shape[0]

    if routes.ndim != 2 or routes.shape[1] != n:
        raise ValueError("Invalid route archive dimensions.")

    if len(routes) == 0:
        raise ValueError("The route archive is empty.")

    distances = np.array([
        route_distance(route, D)
        for route in routes
    ])

    # Robust scale
    median = np.median(distances)

    mad = np.median(
        np.abs(distances - median)
    )

    scale = max(
        1.4826 * mad,
        np.std(distances),
        1e-12
    )

    # Quality weights
    weights = np.exp(
        -(distances - np.min(distances)) / scale
    )

    Q = np.zeros((n, n), dtype=float)

    for route, weight in zip(routes, weights):

        next_cities = np.roll(route, -1)

        for i, j in zip(route, next_cities):
            Q[i, j] += weight
            Q[j, i] += weight

    Q /= np.sum(weights)

    np.fill_diagonal(Q, 0.0)

    return Q

def route_edge_score(route, Q):

    route = np.asarray(route, dtype=int)

    validate_route(route, Q.shape[0])

    next_cities = np.roll(route, -1)

    return float(
        np.mean(Q[route, next_cities])
    )

def select_edge_guided_candidate(
    candidates,
    Q,
    rng,
    eta=5.0
):

    if eta < 0 or not np.isfinite(eta):
        raise ValueError("Eta must be finite and nonnegative.")

    if len(candidates) == 0:
        raise ValueError("No candidate routes provided.")

    scores = np.array([
        route_edge_score(route, Q)
        for route in candidates
    ])

    logits = eta * scores
    logits -= np.max(logits)

    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()

    selected_index = int(
        rng.choice(len(candidates), p=probabilities)
    )

    selected_route = np.asarray(
        candidates[selected_index],
        dtype=int
    ).copy()

    return (
        selected_route,
        selected_index,
        scores,
        probabilities
    )

def generate_noa_tsp_candidate(
    route,
    D,
    Q,
    policy,
    rng,
    stagnation=0,
    n_candidates=3,
    eta=5.0
):

    if n_candidates < 1:
        raise ValueError(
            "n_candidates must be positive."
        )

    validate_route(route, D.shape[0])

    # Select one of the four adaptive actions
    action, action_probs = policy.sample_action()

    candidates = []
    operator_cost = 0

    for _ in range(n_candidates):

        if action == 0:

            candidate, _ = local_inversion(
                route, rng
            )

            operator_cost += 1

        elif action == 1:

            k = adaptive_two_opt_budget(
                stagnation
            )

            candidate, _, attempts, _ = limited_two_opt(
                route, D, k, rng
            )

            operator_cost += attempts

        elif action == 2:

            candidate, _ = global_heavy_tailed_inversion(
                route, rng
            )

            operator_cost += 1

        elif action == 3:

            candidate, _ = segment_relocation(
                route, rng
            )

            operator_cost += 1

        else:
            raise ValueError("Unknown action.")

        validate_route(candidate, D.shape[0])

        candidates.append(candidate)

    # Select a candidate using learned edge quality
    selected_route, selected_index, scores, probabilities = (
        select_edge_guided_candidate(
            candidates,
            Q,
            rng,
            eta=eta
        )
    )

    return {
        "route": selected_route,
        "action": action,
        "action_probabilities": action_probs,
        "operator_cost": operator_cost,
        "candidate_index": selected_index,
        "edge_scores": scores,
        "selection_probabilities": probabilities
    }

def accept_and_learn(
    current_route,
    candidate_result,
    D,
    policy,
    tolerance=1e-12
):

    current_route = np.asarray(
        current_route, dtype=int
    )

    candidate_route = np.asarray(
        candidate_result["route"], dtype=int
    )

    validate_route(current_route, D.shape[0])
    validate_route(candidate_route, D.shape[0])

    old_distance = route_distance(
        current_route, D
    )

    new_distance = route_distance(
        candidate_route, D
    )

    # Strict improvement acceptance
    accepted = (
        new_distance < old_distance - tolerance
    )

    if accepted:
        updated_route = candidate_route.copy()
        updated_distance = new_distance
    else:
        updated_route = current_route.copy()
        updated_distance = old_distance

    # Reward includes improvement and operator cost
    reward = compute_operator_reward(
        old_distance=old_distance,
        new_distance=new_distance,
        operator_cost=candidate_result["operator_cost"]
    )

    # Update Softmax policy
    policy.update(
        action=candidate_result["action"],
        probabilities=candidate_result["action_probabilities"],
        reward=reward
    )

    return {
        "route": updated_route,
        "distance": updated_distance,
        "accepted": accepted,
        "reward": reward,
        "old_distance": old_distance,
        "candidate_distance": new_distance
    }

def canonical_tour(route):
    """Canonical representation of a symmetric TSP tour."""

    route = np.asarray(route, dtype=int)

    validate_route(route, len(route))

    # Rotate so that city 0 appears first
    pos = int(np.where(route == 0)[0][0])
    forward = np.roll(route, -pos)

    # Reverse orientation, keeping city 0 first
    backward = np.concatenate((
        forward[:1],
        forward[:0:-1]
    ))

    return min(
        tuple(forward),
        tuple(backward)
    )

class EliteRouteArchive:

    def __init__(self, D, capacity=30):

        if capacity < 1:
            raise ValueError("Capacity must be positive.")

        self.D = D
        self.capacity = capacity
        self.routes = {}

    def add(self, route):

        validate_route(route, self.D.shape[0])

        key = canonical_tour(route)
        distance = route_distance(route, self.D)

        if key not in self.routes:
            self.routes[key] = distance

        # Retain the shortest distinct tours
        if len(self.routes) > self.capacity:

            ordered = sorted(
                self.routes.items(),
                key=lambda item: item[1]
            )

            self.routes = dict(
                ordered[:self.capacity]
            )

    def get_routes(self):

        return [
            np.array(key, dtype=int)
            for key in self.routes
        ]

    def best_distance(self):

        if not self.routes:
            return float("inf")

        return min(self.routes.values())

    def edge_quality_matrix(self):

        if not self.routes:
            raise ValueError("Archive is empty.")

        return build_edge_quality_matrix(
            self.get_routes(),
            self.D
        )

class NOATSPState:

    def __init__(self, initial_route, D):

        validate_route(initial_route, D.shape[0])

        self.D = D

        self.best_route = np.asarray(
            initial_route, dtype=int
        ).copy()

        self.best_distance = route_distance(
            self.best_route, D
        )

        self.stagnation = 0
        self.iteration = 0

        self.best_history = [
            self.best_distance
        ]

    def update(self, route, tolerance=1e-12):

        validate_route(route, self.D.shape[0])

        distance = route_distance(
            route, self.D
        )

        improved = (
            distance < self.best_distance - tolerance
        )

        if improved:

            self.best_route = np.asarray(
                route, dtype=int
            ).copy()

            self.best_distance = distance

            self.stagnation = 0

        else:

            self.stagnation += 1

        self.iteration += 1

        self.best_history.append(
            self.best_distance
        )

        return improved

def initialize_noa_tsp_population(
    D,
    population_size,
    rng,
    archive_capacity=30
):

    if population_size < 1:
        raise ValueError(
            "Population size must be positive."
        )

    n_cities = D.shape[0]

    population = [
        generate_random_route(n_cities, rng)
        for _ in range(population_size)
    ]

    distances = np.array([
        route_distance(route, D)
        for route in population
    ])

    best_index = int(np.argmin(distances))

    state = NOATSPState(
        population[best_index],
        D
    )

    archive = EliteRouteArchive(
        D,
        capacity=archive_capacity
    )

    for route in population:
        archive.add(route)

    Q = archive.edge_quality_matrix()

    return {
        "population": population,
        "distances": distances,
        "state": state,
        "archive": archive,
        "Q": Q
    }

def noa_tsp_iteration(
    population,
    D,
    state,
    archive,
    policy,
    rng,
    n_candidates=3,
    eta=5.0
):

    # Freeze learned edge information for this iteration
    Q = archive.edge_quality_matrix()

    new_population = []
    accepted_moves = 0
    total_operator_cost = 0
    rewards = []

    # Global stagnation is fixed during the generation
    current_stagnation = state.stagnation

    for route in population:

        candidate_result = generate_noa_tsp_candidate(
            route=route,
            D=D,
            Q=Q,
            policy=policy,
            rng=rng,
            stagnation=current_stagnation,
            n_candidates=n_candidates,
            eta=eta
        )

        result = accept_and_learn(
            current_route=route,
            candidate_result=candidate_result,
            D=D,
            policy=policy
        )

        new_route = result["route"]

        new_population.append(new_route)

        if result["accepted"]:
            accepted_moves += 1

        total_operator_cost += (
            candidate_result["operator_cost"]
        )

        rewards.append(result["reward"])

        # Archive only evaluated, accepted solutions
        archive.add(new_route)

    # Update global best only once per generation
    generation_best = min(
        new_population,
        key=lambda r: route_distance(r, D)
    )

    global_improved = state.update(
        generation_best
    )

    # Refresh learned edge-quality information
    Q_updated = archive.edge_quality_matrix()

    return {
        "population": new_population,
        "accepted_moves": accepted_moves,
        "total_operator_cost": total_operator_cost,
        "mean_reward": float(np.mean(rewards)),
        "global_improved": global_improved,
        "best_distance": state.best_distance,
        "stagnation": state.stagnation,
        "Q": Q_updated
    }

class ComputationalTracker:

    def __init__(self, evaluation_budget=15030):

        if evaluation_budget < 1:
            raise ValueError(
                "Evaluation budget must be positive."
            )

        self.evaluation_budget = int(evaluation_budget)

        self.full_evaluations = 0
        self.two_opt_checks = 0
        self.candidates_generated = 0

        self.elapsed_seconds = 0.0
        self._start_time = None

    def start(self):

        if self._start_time is not None:
            raise RuntimeError(
                "Timer is already running."
            )

        self._start_time = time.perf_counter()

    def stop(self):

        if self._start_time is None:
            raise RuntimeError(
                "Timer has not been started."
            )

        self.elapsed_seconds += (
            time.perf_counter() - self._start_time
        )

        self._start_time = None

    def evaluate(self, route, D):

        if self.full_evaluations >= self.evaluation_budget:
            raise RuntimeError(
                "Full evaluation budget exhausted."
            )

        distance = route_distance(route, D)

        self.full_evaluations += 1

        return distance

    def record_two_opt(self, checks=1):

        if not isinstance(checks, (int, np.integer)):
            raise ValueError(
                "Checks must be an integer."
            )

        if checks < 0:
            raise ValueError(
                "Checks cannot be negative."
            )

        self.two_opt_checks += int(checks)

    def record_candidates(self, count=1):

        if not isinstance(count, (int, np.integer)):
            raise ValueError(
                "Candidate count must be an integer."
            )

        if count < 0:
            raise ValueError(
                "Candidate count cannot be negative."
            )

        self.candidates_generated += int(count)

    def remaining_evaluations(self):

        return (
            self.evaluation_budget
            - self.full_evaluations
        )

    def summary(self):

        elapsed = self.elapsed_seconds

        if self._start_time is not None:
            elapsed += (
                time.perf_counter() - self._start_time
            )

        return {
            "full_evaluations": self.full_evaluations,
            "two_opt_checks": self.two_opt_checks,
            "candidates_generated": self.candidates_generated,
            "elapsed_seconds": elapsed,
            "remaining_evaluations":
                self.remaining_evaluations()
        }

def limited_two_opt_tracked(
    route,
    D,
    max_attempts,
    rng,
    tracker,
    initial_distance=None
):

    validate_route(route, D.shape[0])

    if not isinstance(max_attempts, (int, np.integer)):
        raise ValueError("max_attempts must be an integer.")

    if max_attempts < 0:
        raise ValueError("max_attempts cannot be negative.")

    current_route = np.asarray(
        route, dtype=int
    ).copy()

    if initial_distance is None:
        current_distance = tracker.evaluate(
            current_route, D
        )
    else:
        current_distance = float(initial_distance)

        if not np.isfinite(current_distance) or current_distance <= 0:
            raise ValueError("Invalid initial distance.")

    n = len(current_route)

    attempts = 0
    accepted = 0

    for _ in range(max_attempts):

        i, j = sorted(
            rng.choice(n, size=2, replace=False)
        )

        # Reversing the entire cyclic tour changes
        # orientation but not its objective value.
        if i == 0 and j == n - 1:
            continue

        attempts += 1
        tracker.record_two_opt(1)

        candidate, delta = two_opt_move(
            current_route, D, i, j
        )

        if delta < -1e-12:

            current_route = candidate
            current_distance += delta
            accepted += 1

    return (
        current_route,
        float(current_distance),
        attempts,
        accepted
    )

def local_inversion_tracked(route, D, rng, tracker):

    candidate, segment_length = local_inversion(
        route, rng
    )

    tracker.record_candidates(1)

    distance = tracker.evaluate(candidate, D)

    return candidate, distance, segment_length

def heavy_tailed_inversion_tracked(
    route, D, rng, tracker, beta=1.5
):

    candidate, segment_length = (
        global_heavy_tailed_inversion(
            route, rng, beta=beta
        )
    )

    tracker.record_candidates(1)

    distance = tracker.evaluate(candidate, D)

    return candidate, distance, segment_length

def segment_relocation_tracked(
    route, D, rng, tracker
):

    candidate, segment_length = segment_relocation(
        route, rng
    )

    tracker.record_candidates(1)

    distance = tracker.evaluate(candidate, D)

    return candidate, distance, segment_length

def generate_noa_tsp_candidate_tracked(
    route, current_distance, D, Q,
    policy, rng, tracker,
    stagnation=0, n_candidates=3, eta=5.0
):

    validate_route(route, D.shape[0])

    if n_candidates < 1:
        raise ValueError("n_candidates must be positive.")

    if not np.isfinite(current_distance) or current_distance <= 0:
        raise ValueError("Invalid current distance.")

    action, action_probs = policy.sample_action()

    candidates = []
    candidate_distances = []

    operator_cost = 0

    for _ in range(n_candidates):

        if action == 0:

            candidate, distance, _ = (
                local_inversion_tracked(
                    route, D, rng, tracker
                )
            )
            operator_cost += 1

        elif action == 1:

            k = adaptive_two_opt_budget(stagnation)

            candidate, distance, attempts, _ = (
                limited_two_opt_tracked(
                    route, D, k, rng, tracker,
                    initial_distance=current_distance
                )
            )

            # Record one generated candidate per 2-opt call
            tracker.record_candidates(1)

            operator_cost += attempts

        elif action == 2:

            candidate, distance, _ = (
                heavy_tailed_inversion_tracked(
                    route, D, rng, tracker
                )
            )
            operator_cost += 1

        elif action == 3:

            candidate, distance, _ = (
                segment_relocation_tracked(
                    route, D, rng, tracker
                )
            )
            operator_cost += 1

        else:
            raise ValueError("Unknown action.")

        candidates.append(candidate)
        candidate_distances.append(distance)

    selected_route, selected_index, scores, probabilities = (
        select_edge_guided_candidate(
            candidates, Q, rng, eta=eta
        )
    )

    return {
        "route": selected_route,
        "distance": float(
            candidate_distances[selected_index]
        ),
        "action": action,
        "action_probabilities": action_probs,
        "operator_cost": operator_cost,
        "candidate_index": selected_index,
        "edge_scores": scores,
        "selection_probabilities": probabilities
    }

def accept_and_learn_tracked(
    current_route,
    current_distance,
    candidate_result,
    policy,
    tolerance=1e-12
):

    current_route = np.asarray(
        current_route, dtype=int
    )

    candidate_route = np.asarray(
        candidate_result["route"], dtype=int
    )

    validate_route(
        current_route, len(current_route)
    )

    validate_route(
        candidate_route, len(current_route)
    )

    old_distance = float(current_distance)

    new_distance = float(
        candidate_result["distance"]
    )

    if not (
        np.isfinite(old_distance)
        and np.isfinite(new_distance)
        and old_distance > 0
        and new_distance > 0
    ):
        raise ValueError("Invalid route distances.")

    accepted = (
        new_distance < old_distance - tolerance
    )

    if accepted:
        updated_route = candidate_route.copy()
        updated_distance = new_distance
    else:
        updated_route = current_route.copy()
        updated_distance = old_distance

    reward = compute_operator_reward(
        old_distance=old_distance,
        new_distance=new_distance,
        operator_cost=candidate_result["operator_cost"]
    )

    policy.update(
        action=candidate_result["action"],
        probabilities=candidate_result["action_probabilities"],
        reward=reward
    )

    return {
        "route": updated_route,
        "distance": updated_distance,
        "accepted": accepted,
        "reward": reward,
        "old_distance": old_distance,
        "candidate_distance": new_distance
    }

def noa_tsp_iteration_tracked(
    population,
    distances,
    D,
    state,
    archive,
    policy,
    rng,
    tracker,
    n_candidates=3,
    eta=5.0
):

    if len(population) != len(distances):
        raise ValueError("Population-distance mismatch.")

    if n_candidates < 1:
        raise ValueError("Invalid candidate count.")

    # Conservative reservation:
    # each individual may require n_candidates
    # full objective evaluations.
    required = len(population) * n_candidates

    if tracker.remaining_evaluations() < required:
        raise RuntimeError(
            "Insufficient budget for a full generation."
        )

    Q = archive.edge_quality_matrix()

    new_population = []
    new_distances = []

    accepted_moves = 0
    total_operator_cost = 0
    rewards = []

    current_stagnation = state.stagnation

    for route, distance in zip(population, distances):

        candidate = generate_noa_tsp_candidate_tracked(
            route=route,
            current_distance=float(distance),
            D=D,
            Q=Q,
            policy=policy,
            rng=rng,
            tracker=tracker,
            stagnation=current_stagnation,
            n_candidates=n_candidates,
            eta=eta
        )

        result = accept_and_learn_tracked(
            current_route=route,
            current_distance=float(distance),
            candidate_result=candidate,
            policy=policy
        )

        new_population.append(result["route"])
        new_distances.append(result["distance"])

        accepted_moves += int(result["accepted"])
        total_operator_cost += candidate["operator_cost"]
        rewards.append(result["reward"])

        # The route has already been evaluated.
        archive.add(result["route"])

    new_distances = np.asarray(
        new_distances, dtype=float
    )

    best_index = int(np.argmin(new_distances))

    # State update occurs exactly once per generation.
    # Note: state.update performs an independent
    # objective calculation not counted by tracker.
    global_improved = state.update(
        new_population[best_index]
    )

    Q_updated = archive.edge_quality_matrix()

    return {
        "population": new_population,
        "distances": new_distances,
        "accepted_moves": accepted_moves,
        "total_operator_cost": total_operator_cost,
        "mean_reward": float(np.mean(rewards)),
        "global_improved": global_improved,
        "best_distance": state.best_distance,
        "stagnation": state.stagnation,
        "Q": Q_updated
    }

def update_state_with_distance(
    state,
    route,
    distance,
    tolerance=1e-12
):

    validate_route(route, state.D.shape[0])

    distance = float(distance)

    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid distance.")

    improved = (
        distance < state.best_distance - tolerance
    )

    if improved:
        state.best_route = np.asarray(
            route, dtype=int
        ).copy()

        state.best_distance = distance
        state.stagnation = 0

    else:
        state.stagnation += 1

    state.iteration += 1
    state.best_history.append(
        state.best_distance
    )

    return improved

def archive_add_with_distance(
    archive,
    route,
    distance
):

    validate_route(route, archive.D.shape[0])

    distance = float(distance)

    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid distance.")

    key = canonical_tour(route)

    if key not in archive.routes:
        archive.routes[key] = distance

    if len(archive.routes) > archive.capacity:

        ordered = sorted(
            archive.routes.items(),
            key=lambda item: item[1]
        )

        archive.routes = dict(
            ordered[:archive.capacity]
        )

def initialize_noa_tsp_tracked(
    D,
    population_size,
    rng,
    tracker,
    archive_capacity=30
):

    if population_size < 1:
        raise ValueError("Population size must be positive.")

    if tracker.remaining_evaluations() < population_size:
        raise RuntimeError(
            "Insufficient budget for initialization."
        )

    n_cities = D.shape[0]

    population = []
    distances = []

    archive = EliteRouteArchive(
        D,
        capacity=archive_capacity
    )

    for _ in range(population_size):

        route = generate_random_route(
            n_cities, rng
        )

        tracker.record_candidates(1)

        distance = tracker.evaluate(route, D)

        population.append(route)
        distances.append(distance)

        archive_add_with_distance(
            archive,
            route,
            distance
        )

    distances = np.asarray(distances, dtype=float)

    best_index = int(np.argmin(distances))

    # The original constructor recalculates distance.
    # This initialization is outside the tracker and
    # will be replaced by the known evaluated value.
    state = NOATSPState(
        population[best_index],
        D
    )

    state.best_distance = float(
        distances[best_index]
    )

    # Construct Q directly from stored distances
    # to avoid calling route_distance again.
    stored_routes = archive.get_routes()

    stored_distances = np.array([
        archive.routes[canonical_tour(route)]
        for route in stored_routes
    ])

    median = np.median(stored_distances)

    mad = np.median(
        np.abs(stored_distances - median)
    )

    scale = max(
        1.4826 * mad,
        np.std(stored_distances),
        1e-12
    )

    weights = np.exp(
        -(stored_distances - np.min(stored_distances))
        / scale
    )

    Q = np.zeros_like(D, dtype=float)

    for route, weight in zip(stored_routes, weights):

        next_cities = np.roll(route, -1)

        for i, j in zip(route, next_cities):
            Q[i, j] += weight
            Q[j, i] += weight

    Q /= weights.sum()
    np.fill_diagonal(Q, 0.0)

    return {
        "population": population,
        "distances": distances,
        "state": state,
        "archive": archive,
        "Q": Q
    }

def initialize_noa_tsp_tracked(
    D,
    population_size,
    rng,
    tracker,
    archive_capacity=30
):

    if population_size < 1:
        raise ValueError("Population size must be positive.")

    if tracker.remaining_evaluations() < population_size:
        raise RuntimeError(
            "Insufficient budget for initialization."
        )

    n_cities = D.shape[0]

    population = []
    distances = []

    archive = EliteRouteArchive(
        D,
        capacity=archive_capacity
    )

    for _ in range(population_size):

        route = generate_random_route(
            n_cities, rng
        )

        tracker.record_candidates(1)

        distance = tracker.evaluate(route, D)

        population.append(route)
        distances.append(distance)

        archive_add_with_distance(
            archive,
            route,
            distance
        )

    distances = np.asarray(distances, dtype=float)

    best_index = int(np.argmin(distances))

    # The original constructor recalculates distance.
    # This initialization is outside the tracker and
    # will be replaced by the known evaluated value.
    state = NOATSPState(
        population[best_index],
        D
    )

    state.best_distance = float(
        distances[best_index]
    )

    # Construct Q directly from stored distances
    # to avoid calling route_distance again.
    stored_routes = archive.get_routes()

    stored_distances = np.array([
        archive.routes[canonical_tour(route)]
        for route in stored_routes
    ])

    median = np.median(stored_distances)

    mad = np.median(
        np.abs(stored_distances - median)
    )

    scale = max(
        1.4826 * mad,
        np.std(stored_distances),
        1e-12
    )

    weights = np.exp(
        -(stored_distances - np.min(stored_distances))
        / scale
    )

    Q = np.zeros_like(D, dtype=float)

    for route, weight in zip(stored_routes, weights):

        next_cities = np.roll(route, -1)

        for i, j in zip(route, next_cities):
            Q[i, j] += weight
            Q[j, i] += weight

    Q /= weights.sum()
    np.fill_diagonal(Q, 0.0)

    return {
        "population": population,
        "distances": distances,
        "state": state,
        "archive": archive,
        "Q": Q
    }

def create_state_from_evaluated_route(route, distance, D):

    validate_route(route, D.shape[0])

    distance = float(distance)

    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid distance.")

    state = NOATSPState.__new__(NOATSPState)

    state.D = D
    state.best_route = np.asarray(
        route, dtype=int
    ).copy()

    state.best_distance = distance
    state.stagnation = 0
    state.iteration = 0
    state.best_history = [distance]

    return state

def edge_quality_from_archive_tracked(archive):

    if not archive.routes:
        raise ValueError("Archive is empty.")

    n = archive.D.shape[0]

    routes = [
        np.asarray(key, dtype=int)
        for key in archive.routes
    ]

    distances = np.asarray(
        list(archive.routes.values()),
        dtype=float
    )

    median = np.median(distances)

    mad = np.median(
        np.abs(distances - median)
    )

    scale = max(
        1.4826 * mad,
        np.std(distances),
        1e-12
    )

    weights = np.exp(
        -(distances - np.min(distances)) / scale
    )

    Q = np.zeros((n, n), dtype=float)

    for route, weight in zip(routes, weights):

        next_cities = np.roll(route, -1)

        for i, j in zip(route, next_cities):
            Q[i, j] += weight
            Q[j, i] += weight

    Q /= np.sum(weights)

    np.fill_diagonal(Q, 0.0)

    return Q

def noa_tsp_iteration_budgeted(
    population,
    distances,
    D,
    state,
    archive,
    policy,
    rng,
    tracker,
    n_candidates=3,
    eta=5.0
):

    n_population = len(population)

    if n_population == 0:
        raise ValueError("Population cannot be empty.")

    if len(distances) != n_population:
        raise ValueError("Population-distance mismatch.")

    if not isinstance(n_candidates, (int, np.integer)):
        raise ValueError("n_candidates must be an integer.")

    if n_candidates < 1:
        raise ValueError("n_candidates must be positive.")

    # Reserve enough evaluations for the worst case:
    # every candidate requires one full evaluation.
    required = n_population * n_candidates

    if tracker.remaining_evaluations() < required:
        raise RuntimeError(
            "Insufficient evaluation budget for this generation."
        )

    # Fixed edge-quality information during generation
    Q = edge_quality_from_archive_tracked(archive)

    new_population = []
    new_distances = []

    accepted_moves = 0
    total_operator_cost = 0
    rewards = []

    current_stagnation = state.stagnation

    for route, distance in zip(population, distances):

        candidate = generate_noa_tsp_candidate_tracked(
            route=route,
            current_distance=float(distance),
            D=D,
            Q=Q,
            policy=policy,
            rng=rng,
            tracker=tracker,
            stagnation=current_stagnation,
            n_candidates=n_candidates,
            eta=eta
        )

        result = accept_and_learn_tracked(
            current_route=route,
            current_distance=float(distance),
            candidate_result=candidate,
            policy=policy
        )

        new_population.append(result["route"])
        new_distances.append(result["distance"])

        accepted_moves += int(result["accepted"])
        total_operator_cost += candidate["operator_cost"]
        rewards.append(result["reward"])

        archive_add_with_distance(
            archive,
            result["route"],
            result["distance"]
        )

    new_distances = np.asarray(
        new_distances, dtype=float
    )

    best_index = int(np.argmin(new_distances))

    global_improved = update_state_with_distance(
        state,
        new_population[best_index],
        new_distances[best_index]
    )

    Q_updated = edge_quality_from_archive_tracked(
        archive
    )

    return {
        "population": new_population,
        "distances": new_distances,
        "accepted_moves": accepted_moves,
        "total_operator_cost": total_operator_cost,
        "mean_reward": float(np.mean(rewards)),
        "global_improved": global_improved,
        "best_distance": state.best_distance,
        "stagnation": state.stagnation,
        "Q": Q_updated
    }

def initialize_noa_tsp_final(
    D,
    population_size,
    rng,
    tracker,
    archive_capacity=30
):

    if tracker.remaining_evaluations() < population_size:
        raise RuntimeError(
            "Insufficient initialization budget."
        )

    population = []
    distances = []

    archive = EliteRouteArchive(
        D,
        capacity=archive_capacity
    )

    for _ in range(population_size):

        route = generate_random_route(
            D.shape[0], rng
        )

        tracker.record_candidates(1)

        distance = tracker.evaluate(
            route, D
        )

        population.append(route)
        distances.append(distance)

        archive_add_with_distance(
            archive, route, distance
        )

    distances = np.asarray(
        distances, dtype=float
    )

    best_index = int(np.argmin(distances))

    state = create_state_from_evaluated_route(
        population[best_index],
        distances[best_index],
        D
    )

    Q = edge_quality_from_archive_tracked(
        archive
    )

    return {
        "population": population,
        "distances": distances,
        "state": state,
        "archive": archive,
        "Q": Q
    }

def run_noa_tsp_short_test(
    D,
    seed=20261008,
    generations=10,
    population_size=30,
    n_candidates=3,
    evaluation_budget=15030
):

    rng = np.random.default_rng(seed)

    tracker = ComputationalTracker(
        evaluation_budget=evaluation_budget
    )

    tracker.start()

    initialization = initialize_noa_tsp_final(
        D=D,
        population_size=population_size,
        rng=rng,
        tracker=tracker,
        archive_capacity=population_size
    )

    policy = SoftmaxPolicy(rng=rng)

    population = initialization["population"]
    distances = initialization["distances"]
    state = initialization["state"]
    archive = initialization["archive"]

    initial_best = state.best_distance

    generation_records = []

    for generation in range(1, generations + 1):

        result = noa_tsp_iteration_budgeted(
            population=population,
            distances=distances,
            D=D,
            state=state,
            archive=archive,
            policy=policy,
            rng=rng,
            tracker=tracker,
            n_candidates=n_candidates,
            eta=5.0
        )

        population = result["population"]
        distances = result["distances"]

        generation_records.append({
            "generation": generation,
            "best_distance": state.best_distance,
            "accepted_moves": result["accepted_moves"],
            "stagnation": state.stagnation,
            "full_evaluations": tracker.full_evaluations,
            "two_opt_checks": tracker.two_opt_checks
        })

    tracker.stop()

    return {
        "initial_best": initial_best,
        "final_best": state.best_distance,
        "best_route": state.best_route.copy(),
        "history": pd.DataFrame(generation_records),
        "tracker": tracker.summary(),
        "policy_probabilities": policy.probabilities(),
        "state": state
    }

def audit_noa_tsp_result(result, D, evaluation_budget):

    history = result["history"].copy()
    tracker = result["tracker"]
    state = result["state"]

    best_route = np.asarray(
        result["best_route"], dtype=int
    )

    # --------------------------------------------------------
    # 1. Route integrity
    # --------------------------------------------------------

    validate_route(best_route, D.shape[0])

    verified_distance = route_distance(
        best_route, D
    )

    stored_distance = float(
        result["final_best"]
    )

    distance_error = abs(
        verified_distance - stored_distance
    )

    assert np.isclose(
        verified_distance,
        stored_distance,
        rtol=1e-10,
        atol=1e-8
    )

    # --------------------------------------------------------
    # 2. Global elitism
    # --------------------------------------------------------

    best_values = history[
        "best_distance"
    ].to_numpy()

    assert np.all(
        np.diff(best_values) <= 1e-8
    )

    assert np.isclose(
        best_values[-1],
        stored_distance
    )

    assert np.isclose(
        state.best_distance,
        stored_distance
    )

    assert len(state.best_history) == (
        len(history) + 1
    )

    # --------------------------------------------------------
    # 3. Evaluation budget
    # --------------------------------------------------------

    full_evaluations = int(
        tracker["full_evaluations"]
    )

    remaining = int(
        tracker["remaining_evaluations"]
    )

    assert full_evaluations <= evaluation_budget

    assert (
        full_evaluations + remaining
        == evaluation_budget
    )

    evaluation_history = history[
        "full_evaluations"
    ].to_numpy()

    assert np.all(
        np.diff(evaluation_history) >= 0
    )

    assert evaluation_history[-1] == full_evaluations

    # --------------------------------------------------------
    # 4. 2-opt checks
    # --------------------------------------------------------

    checks_history = history[
        "two_opt_checks"
    ].to_numpy()

    assert np.all(
        np.diff(checks_history) >= 0
    )

    assert checks_history[-1] == (
        tracker["two_opt_checks"]
    )

    # --------------------------------------------------------
    # 5. Generation consistency
    # --------------------------------------------------------

    assert np.array_equal(
        history["generation"].to_numpy(),
        np.arange(1, len(history) + 1)
    )

    assert state.iteration == len(history)

    assert np.all(
        history["accepted_moves"].to_numpy() >= 0
    )

    # --------------------------------------------------------
    # Audit report
    # --------------------------------------------------------

    print("NEPHILA-TSP 2.0 AUDIT")
    print("=" * 55)

    print("Route integrity: PASSED")
    print("Global elitism: PASSED")
    print("Recorded evaluation budget: PASSED")
    print("2-opt tracking consistency: PASSED")
    print("Generation history: PASSED")

    print("-" * 55)

    print(
        "Verified best distance:",
        round(verified_distance, 6),
        "km"
    )

    print(
        "Stored best distance:",
        round(stored_distance, 6),
        "km"
    )

    print(
        "Absolute distance error:",
        f"{distance_error:.12f}"
    )

    print(
        "Initial best distance:",
        round(result["initial_best"], 6),
        "km"
    )

    improvement_percent = (
        100.0
        * (
            result["initial_best"]
            - stored_distance
        )
        / result["initial_best"]
    )

    print(
        "Relative improvement:",
        round(improvement_percent, 4),
        "%"
    )

    print(
        "Full evaluations:",
        full_evaluations
    )

    print(
        "2-opt checks:",
        tracker["two_opt_checks"]
    )

    print(
        "Candidates generated:",
        tracker["candidates_generated"]
    )

    print(
        "Remaining budget:",
        remaining
    )

    print(
        "Completed generations:",
        len(history)
    )

    print("=" * 55)
    print("Cell 30 completed successfully.")

    return {
        "distance_error": distance_error,
        "improvement_percent": improvement_percent,
        "recorded_budget_valid": True,
        "history_valid": True
    }

def check_noa_tsp_stopping(
    completed_generations,
    tracker,
    max_generations=500,
    population_size=30,
    n_candidates=3
):

    parameters = (
        completed_generations,
        max_generations,
        population_size,
        n_candidates
    )

    if not all(
        isinstance(x, (int, np.integer))
        for x in parameters
    ):
        raise ValueError("Parameters must be integers.")

    if completed_generations < 0:
        raise ValueError("Invalid generation count.")

    if max_generations < 1:
        raise ValueError("Invalid maximum generations.")

    if population_size < 1 or n_candidates < 1:
        raise ValueError("Invalid population configuration.")

    required_evaluations = (
        population_size * n_candidates
    )

    remaining = tracker.remaining_evaluations()

    if completed_generations >= max_generations:

        return {
            "stop": True,
            "reason": "Maximum generations reached",
            "remaining": remaining,
            "required": required_evaluations
        }

    if remaining < required_evaluations:

        return {
            "stop": True,
            "reason": "Insufficient evaluation budget",
            "remaining": remaining,
            "required": required_evaluations
        }

    return {
        "stop": False,
        "reason": "Continue optimization",
        "remaining": remaining,
        "required": required_evaluations
    }

def run_noa_tsp_final(
    D,
    seed=20261008,
    max_generations=500,
    population_size=30,
    n_candidates=3,
    evaluation_budget=15030,
    eta=5.0
):

    rng = np.random.default_rng(seed)

    tracker = ComputationalTracker(
        evaluation_budget=evaluation_budget
    )

    tracker.start()

    initialization = initialize_noa_tsp_final(
        D=D,
        population_size=population_size,
        rng=rng,
        tracker=tracker,
        archive_capacity=population_size
    )

    population = initialization["population"]
    distances = initialization["distances"]
    state = initialization["state"]
    archive = initialization["archive"]

    policy = SoftmaxPolicy(rng=rng)

    initial_best = float(state.best_distance)

    records = []
    completed_generations = 0

    while True:

        decision = check_noa_tsp_stopping(
            completed_generations=completed_generations,
            tracker=tracker,
            max_generations=max_generations,
            population_size=population_size,
            n_candidates=n_candidates
        )

        if decision["stop"]:
            stopping_reason = decision["reason"]
            break

        result = noa_tsp_iteration_budgeted(
            population=population,
            distances=distances,
            D=D,
            state=state,
            archive=archive,
            policy=policy,
            rng=rng,
            tracker=tracker,
            n_candidates=n_candidates,
            eta=eta
        )

        population = result["population"]
        distances = result["distances"]

        completed_generations += 1

        records.append({
            "generation": completed_generations,
            "best_distance": float(state.best_distance),
            "accepted_moves": result["accepted_moves"],
            "stagnation": state.stagnation,
            "full_evaluations": tracker.full_evaluations,
            "two_opt_checks": tracker.two_opt_checks,
            "candidates_generated": tracker.candidates_generated
        })

    tracker.stop()

    return {
        "initial_best": initial_best,
        "final_best": float(state.best_distance),
        "best_route": state.best_route.copy(),
        "history": pd.DataFrame(records),
        "tracker": tracker.summary(),
        "policy_probabilities": policy.probabilities(),
        "state": state,
        "completed_generations": completed_generations,
        "stopping_reason": stopping_reason,
        "seed": seed
    }

def audited_route_distance(route, D):

    global actual_evaluations

    actual_evaluations += 1

    return original_route_distance(route, D)

def audited_route_distance(route, D):

    global actual_evaluations

    actual_evaluations += 1

    return original_route_distance(route, D)

def run_noa_tsp_experiments(
    D,
    seeds,
    results_dir=RESULTS_DIR,
    max_generations=500,
    population_size=30,
    n_candidates=3,
    evaluation_budget=15030,
    eta=5.0
):

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "NOA_TSP_summary.csv"

    for run_id, seed in enumerate(seeds, start=1):

        run_path = results_dir / (
            f"NOA_TSP_run_{run_id:02d}_seed_{seed}.json"
        )

        if run_path.exists():
            print(
                f"Run {run_id:02d}: existing checkpoint; skipped."
            )
            continue

        print(
            f"Running experiment {run_id}/{len(seeds)} "
            f"(seed={seed})..."
        )

        result = run_noa_tsp_final(
            D=D,
            seed=seed,
            max_generations=max_generations,
            population_size=population_size,
            n_candidates=n_candidates,
            evaluation_budget=evaluation_budget,
            eta=eta
        )

        verified_distance = route_distance(
            result["best_route"], D
        )

        assert np.isclose(
            verified_distance,
            result["final_best"],
            rtol=1e-10,
            atol=1e-8
        )

        record = {
            "run": run_id,
            "seed": seed,
            "initial_best": result["initial_best"],
            "final_best": result["final_best"],
            "completed_generations": result[
                "completed_generations"
            ],
            "stopping_reason": result["stopping_reason"],
            "full_evaluations": result[
                "tracker"
            ]["full_evaluations"],
            "two_opt_checks": result[
                "tracker"
            ]["two_opt_checks"],
            "candidates_generated": result[
                "tracker"
            ]["candidates_generated"],
            "elapsed_seconds": result[
                "tracker"
            ]["elapsed_seconds"],
            "best_route": [
                int(x) for x in result["best_route"]
            ],
            "history": result[
                "history"
            ].to_dict(orient="records")
        }

        temporary_path = run_path.with_suffix(".tmp")

        with open(
            temporary_path, "w", encoding="utf-8"
        ) as file:
            json.dump(record, file, indent=2)

        os.replace(temporary_path, run_path)

        # Rebuild summary from completed checkpoints
        completed_records = []

        for saved_file in sorted(
            results_dir.glob("NOA_TSP_run_*.json")
        ):

            with open(
                saved_file, "r", encoding="utf-8"
            ) as file:
                saved = json.load(file)

            completed_records.append({
                key: value
                for key, value in saved.items()
                if key not in ("best_route", "history")
            })

        pd.DataFrame(
            completed_records
        ).sort_values("run").to_csv(
            summary_path,
            index=False
        )

        print(
            f"Run {run_id:02d} saved. "
            f"Best distance: {result['final_best']:.4f} km"
        )

    print("Experimental batch finished.")

def run_ga_2opt(
    D,
    seed=20261008,
    population_size=30,
    evaluation_budget=15030,
    two_opt_budget=132056,
    mutation_rate=0.20
):
    rng = np.random.default_rng(seed)
    n = D.shape[0]

    evaluations = 0
    two_opt_checks = 0

    def evaluate(route):
        nonlocal evaluations
        if evaluations >= evaluation_budget:
            return None
        evaluations += 1
        return route_distance(route, D)

    def crossover(p1, p2):
        """Order crossover (OX)."""
        a, b = sorted(rng.choice(n, 2, replace=False))

        child = np.full(n, -1, dtype=int)
        child[a:b] = p1[a:b]

        remaining = p2[~np.isin(p2, child[a:b])]
        positions = np.r_[np.arange(b, n), np.arange(0, a)]
        child[positions] = remaining

        return child

    def mutate(route):
        child = route.copy()

        if rng.random() < mutation_rate:
            i, j = sorted(rng.choice(n, 2, replace=False))
            child[i:j+1] = child[i:j+1][::-1]

        return child

    def improve(route, distance, max_checks=100):
        nonlocal two_opt_checks

        route = route.copy()

        for _ in range(max_checks):
            if two_opt_checks >= two_opt_budget:
                break

            i, j = sorted(rng.choice(n, 2, replace=False))

            if i == 0 and j == n - 1:
                continue

            a = route[(i-1) % n]
            b = route[i]
            c = route[j]
            d = route[(j+1) % n]

            delta = D[a,c] + D[b,d] - D[a,b] - D[c,d]
            two_opt_checks += 1

            if delta < -1e-12:
                route[i:j+1] = route[i:j+1][::-1]
                distance += delta

        return route, float(distance)

    # Initial population
    population = [
        rng.permutation(n) for _ in range(population_size)
    ]

    fitness = [evaluate(p) for p in population]

    best_index = int(np.argmin(fitness))
    best_route = population[best_index].copy()
    best_distance = fitness[best_index]

    def tournament():
        indices = rng.choice(population_size, 3, replace=False)
        return population[min(indices, key=lambda i: fitness[i])]

    generations = 0

    while evaluations < evaluation_budget:

        new_population = [best_route.copy()]
        new_fitness = [best_distance]

        while len(new_population) < population_size:
            if evaluations >= evaluation_budget:
                break

            p1 = tournament()
            p2 = tournament()

            child = crossover(p1, p2)
            child = mutate(child)

            distance = evaluate(child)

            if distance is None:
                break

            child, distance = improve(child, distance)

            if distance < best_distance:
                best_distance = distance
                best_route = child.copy()

            new_population.append(child)
            new_fitness.append(distance)

        if len(new_population) < population_size:
            break

        population = new_population
        fitness = new_fitness
        generations += 1

    return {
        "best_route": best_route,
        "best_distance": float(best_distance),
        "evaluations": evaluations,
        "two_opt_checks": two_opt_checks,
        "generations": generations
    }
