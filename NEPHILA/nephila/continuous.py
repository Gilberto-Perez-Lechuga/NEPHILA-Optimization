# Importable selection of 51 AST nodes used in the archived restoration protocol.
# Source algorithm bodies unchanged; no top-level historic experiments.

"""
NEPHILA Optimization Algorithm (NOA) - reproducible reference implementation
===========================================================================

This script reconstructs a complete, auditable implementation consistent with the
current mathematical description of the manuscript. It does NOT hard-code any
reported paper result. All tables and convergence curves are generated from fresh
runs.

Main features
-------------
* Six benchmark functions: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel.
* Full NOA with:
  - Brownian local exploration;
  - Mantegna Levy-flight exploration with exponential decay;
  - adaptive active-region pruning;
  - reinforcement-guided adaptation through a discrete stochastic policy;
  - machine-learning prey-field estimation using Gaussian RBF kernel regression;
  - elitist memory and best-so-far convergence history.
* Ablations: noB, noL, noP, noRL, noML.
* Baselines: PSO, DE, GWO, FA, BA, and continuous ACO (ACOR).
* Reproducible independent runs with controlled seeds.
* CSV outputs for raw runs, summary statistics, ablations, and convergence curves.
* PDF/PNG convergence figures for Rastrigin and Ackley.

Important methodological note
-----------------------------
The simplified Python previously available did not contain the full RL, ML, pruning,
or prey-field mechanisms. This file therefore defines those mechanisms explicitly.
The manuscript should be synchronized with THIS implementation before submission.

Usage examples
--------------
Quick validation:
    python nephila_full_experiments.py --quick

Full paper experiment:
    python nephila_full_experiments.py --runs 30 --iterations 500 --population 30 --dim 30

Only NOA + ablation study:
    python nephila_full_experiments.py --mode ablation --runs 30
"""

from __future__ import annotations

import argparse

import csv

import json

import math

import os

import time

from dataclasses import dataclass, asdict

from pathlib import Path

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

Array = np.ndarray

Objective = Callable[[Array], float]

def sphere(x: Array) -> float:
    return float(np.sum(x ** 2))

def rosenbrock(x: Array) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))

def rastrigin(x: Array) -> float:
    d = x.size
    return float(10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))

def ackley(x: Array) -> float:
    d = x.size
    return float(
        -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
        - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / d)
        + 20.0
        + np.e
    )

def griewank(x: Array) -> float:
    d = x.size
    return float(
        1.0
        + np.sum(x ** 2) / 4000.0
        - np.prod(np.cos(x / np.sqrt(np.arange(1, d + 1))))
    )

def schwefel(x: Array) -> float:
    d = x.size
    return float(418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x)))))

BENCHMARKS: Dict[str, Tuple[Objective, float, float, float]] = {
    "Sphere": (sphere, -100.0, 100.0, 0.0),
    "Rosenbrock": (rosenbrock, -30.0, 30.0, 0.0),
    "Rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "Ackley": (ackley, -32.0, 32.0, 0.0),
    "Griewank": (griewank, -600.0, 600.0, 0.0),
    "Schwefel": (schwefel, -500.0, 500.0, 0.0),
}

def clip_domain(x: Array, lower: float, upper: float) -> Array:
    return np.clip(x, lower, upper)

def safe_scale(values: Array, eps: float = 1e-12) -> float:
    """Robust positive scale for objective-value normalization."""
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    std = np.std(values)
    return float(max(1.4826 * mad, std, eps))

def quality_from_fitness(values: Array, best: float, scale: float) -> Array:
    """
    Convert minimization objective values to [0,1] quality weights.

    q=1 at the current best value and decays exponentially for worse values.
    This is the explicit f -> prey-density bridge used by the implementation.
    """
    z = np.maximum((np.asarray(values) - best) / max(scale, 1e-12), 0.0)
    return np.exp(-z)

def sample_std(values: Array) -> float:
    values = np.asarray(values, dtype=float)
    if values.size <= 1:
        return 0.0
    return float(np.std(values, ddof=1))

def levy_flight(beta: float, size: int, rng: np.random.Generator) -> Array:
    """Symmetric Levy-stable step via Mantegna's algorithm."""
    if not (0.0 < beta < 2.0):
        raise ValueError("beta must satisfy 0 < beta < 2")
    sigma_u = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (
            math.gamma((1.0 + beta) / 2.0)
            * beta
            * 2.0 ** ((beta - 1.0) / 2.0)
        )
    ) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=size)
    v = rng.normal(0.0, 1.0, size=size)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)

@dataclass
class RunResult:
    best_value: float
    best_x: Array
    history: Array
    runtime_sec: float
    evaluations: int

class RBFPreyField:
    """
    Gaussian RBF kernel regressor used as the learned prey-density field.

    The model is non-parametric: candidate positions are training samples and their
    normalized optimization quality is the target.  The gradient is analytic, so the
    optimizer can use +lambda_M * grad(P_hat) as spatial guidance.
    """

    def __init__(self, lower: float, upper: float, bandwidth_fraction: float = 0.15,
                 archive_size: int = 240):
        self.lower = float(lower)
        self.upper = float(upper)
        self.bandwidth_fraction = float(bandwidth_fraction)
        self.archive_size = int(archive_size)
        self.X: Optional[Array] = None
        self.y: Optional[Array] = None
        self.h: float = max((upper - lower) * bandwidth_fraction, 1e-12)

    def fit(self, X: Array, fitness: Array) -> None:
        X = np.asarray(X, dtype=float)
        fitness = np.asarray(fitness, dtype=float)
        # Retain the best archive_size samples to keep the field focused and bounded.
        order = np.argsort(fitness)
        order = order[: min(self.archive_size, len(order))]
        Xs = X[order].copy()
        fs = fitness[order].copy()
        best = float(np.min(fs))
        scale = safe_scale(fs)
        ys = quality_from_fitness(fs, best, scale)
        self.X = Xs
        self.y = ys

    def _weights(self, x: Array) -> Tuple[Array, Array]:
        if self.X is None or self.y is None or len(self.X) == 0:
            return np.empty(0), np.empty((0, x.size))
        diffs = x[None, :] - self.X
        sq = np.sum(diffs ** 2, axis=1)
        w = np.exp(-0.5 * sq / (self.h ** 2))
        return w, diffs

    def predict(self, x: Array) -> float:
        w, _ = self._weights(np.asarray(x, dtype=float))
        if w.size == 0 or self.y is None:
            return 0.0
        denom = float(np.sum(w) + 1e-12)
        return float(np.sum(w * self.y) / denom)

    def gradient(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        w, diffs = self._weights(x)
        if w.size == 0 or self.y is None:
            return np.zeros_like(x)
        denom = float(np.sum(w) + 1e-12)
        num = float(np.sum(w * self.y))
        # grad w_i = -(x-X_i)/h^2 * w_i
        grad_w = -(diffs / (self.h ** 2)) * w[:, None]
        grad_num = np.sum(grad_w * self.y[:, None], axis=0)
        grad_den = np.sum(grad_w, axis=0)
        grad = (grad_num * denom - num * grad_den) / (denom ** 2)
        # Normalize to avoid dimension/scale explosion.
        norm = np.linalg.norm(grad)
        if norm > 1.0:
            grad = grad / norm
        return grad

class SoftmaxPolicy:
    """
    Minimal policy-gradient controller over four exploration actions.

    Actions scale Brownian, Levy, and ML guidance components:
      0 = exploit/local
      1 = balanced
      2 = global/Levy
      3 = ML-guided

    This makes the RL component explicit and auditable rather than rhetorical.
    """

    ACTION_MULTIPLIERS = np.array([
        [1.35, 0.55, 0.80],  # local refinement
        [1.00, 1.00, 1.00],  # balanced
        [0.65, 1.45, 0.75],  # global exploration
        [0.85, 0.75, 1.50],  # ML-guided
    ], dtype=float)

    def __init__(self, rng: np.random.Generator, lr: float = 0.03,
                 temperature: float = 1.0):
        self.rng = rng
        self.lr = float(lr)
        self.temperature = float(max(temperature, 1e-6))
        self.logits = np.zeros(4, dtype=float)
        self.baseline = 0.0
        self.baseline_decay = 0.9

    def probabilities(self) -> Array:
        z = self.logits / self.temperature
        z = z - np.max(z)
        p = np.exp(z)
        return p / np.sum(p)

    def sample(self) -> Tuple[int, Array]:
        probs = self.probabilities()
        action = int(self.rng.choice(len(probs), p=probs))
        return action, probs

    def update(self, action: int, probs: Array, reward: float) -> None:
        # REINFORCE with moving-average baseline.
        advantage = float(reward - self.baseline)
        grad = -probs
        grad[action] += 1.0
        self.logits += self.lr * advantage * grad / self.temperature
        self.logits = np.clip(self.logits, -8.0, 8.0)
        self.baseline = self.baseline_decay * self.baseline + (1.0 - self.baseline_decay) * reward

@dataclass
class NOAConfig:
    d: int = 30
    n: int = 30
    iterations: int = 500
    sigma_b0: float = 0.05
    sigma_b_min: float = 0.01
    sigma_b_max: float = 0.10
    sigma_l0: float = 0.30
    kappa: float = 0.01
    beta: float = 1.5
    gamma_r: float = 0.12
    lambda_m: float = 0.20
    prune_quantile_start: float = 0.15
    prune_quantile_end: float = 0.45
    elite_fraction: float = 0.20
    policy_lr: float = 0.03
    ml_bandwidth_fraction: float = 0.15
    archive_size: int = 240
    reward_improvement_weight: float = 1.0
    reward_step_cost_weight: float = 0.05
    reward_time_weight: float = 0.0  # hardware-independent default

@dataclass
class Ablation:
    brownian: bool = True
    levy: bool = True
    pruning: bool = True
    rl: bool = True
    ml: bool = True

ABLATIONS: Dict[str, Ablation] = {
    "NOA-full": Ablation(True, True, True, True, True),
    "NOA-noB": Ablation(False, True, True, True, True),
    "NOA-noL": Ablation(True, False, True, True, True),
    "NOA-noP": Ablation(True, True, False, True, True),
    "NOA-noRL": Ablation(True, True, True, False, True),
    "NOA-noML": Ablation(True, True, True, True, False),
}

def noa_optimize(
    f: Objective,
    lower: float,
    upper: float,
    config: NOAConfig,
    seed: int = 0,
    ablation: Ablation = Ablation(),
) -> RunResult:
    rng = np.random.default_rng(seed)
    d, n, T = config.d, config.n, config.iterations
    domain_span = upper - lower

    start = time.perf_counter()
    X = rng.uniform(lower, upper, size=(n, d))
    fitness = np.array([f(x) for x in X], dtype=float)
    evaluations = n

    best_idx = int(np.argmin(fitness))
    best_x = X[best_idx].copy()
    best_f = float(fitness[best_idx])
    history = np.empty(T + 1, dtype=float)
    history[0] = best_f

    # Explicit ML prey-field model.
    prey_model = RBFPreyField(
        lower, upper,
        bandwidth_fraction=config.ml_bandwidth_fraction,
        archive_size=config.archive_size,
    )

    archive_X: List[Array] = [X.copy()]
    archive_f: List[Array] = [fitness.copy()]

    # Explicit RL policy.
    policy = SoftmaxPolicy(rng, lr=config.policy_lr)
    prev_reward = 0.0

    for t in range(T):
        # Learn/update prey field from accumulated samples once per iteration.
        if ablation.ml:
            AX = np.vstack(archive_X)
            Af = np.concatenate(archive_f)
            prey_model.fit(AX, Af)

        # Causal adaptation: reward at t-1 sets Brownian intensity for iteration t.
        sigma_b_t = np.clip(
            config.sigma_b0 * (1.0 + config.gamma_r * prev_reward),
            config.sigma_b_min,
            config.sigma_b_max,
        )
        sigma_l_t = config.sigma_l0 * np.exp(-config.kappa * t)

        # Adaptive pruning threshold based on current fitness-derived utility.
        scale = safe_scale(fitness)
        quality = quality_from_fitness(fitness, float(np.min(fitness)), scale)
        q = config.prune_quantile_start + (
            config.prune_quantile_end - config.prune_quantile_start
        ) * (t / max(T - 1, 1))
        threshold = float(np.quantile(quality, q))
        active = quality >= threshold if ablation.pruning else np.ones(n, dtype=bool)

        # Always retain elite configurations, even if pruning is aggressive.
        elite_count = max(1, int(math.ceil(config.elite_fraction * n)))
        elite_idx = np.argsort(fitness)[:elite_count]
        active[elite_idx] = True

        new_points: List[Array] = []
        new_vals: List[float] = []
        rewards: List[float] = []

        # Freeze current best during generation for cleaner generational semantics.
        iter_best_x = best_x.copy()
        iter_best_f = best_f

        for i in range(n):
            if not active[i]:
                # Pruned candidate: reinitialize near an elite member with a small perturbation.
                anchor = X[int(rng.choice(elite_idx))]
                candidate = anchor + 0.02 * domain_span * rng.normal(size=d)
                candidate = clip_domain(candidate, lower, upper)
            else:
                if ablation.rl:
                    action, probs = policy.sample()
                    mult_b, mult_l, mult_m = policy.ACTION_MULTIPLIERS[action]
                else:
                    action, probs = 1, np.array([0.0, 1.0, 0.0, 0.0])
                    mult_b = mult_l = mult_m = 1.0

                brownian = rng.normal(0.0, 1.0, size=d) if ablation.brownian else np.zeros(d)
                levy = levy_flight(config.beta, d, rng) if ablation.levy else np.zeros(d)
                ml_grad = prey_model.gradient(X[i]) if ablation.ml else np.zeros(d)

                # Scale stochastic displacements relative to domain size; this makes the
                # nominal sigma values portable across benchmark ranges.
                local_step = mult_b * sigma_b_t * 0.02 * domain_span * brownian
                global_step = mult_l * sigma_l_t * 0.01 * domain_span * levy
                ml_step = mult_m * config.lambda_m * 0.02 * domain_span * ml_grad

                # Mild elitist interception guidance. This is not a replacement for ML/RL;
                # it stabilizes continuous minimization and is disabled only by neither ablation.
                attraction = 0.10 * rng.random() * (iter_best_x - X[i])
                candidate = X[i] + local_step + global_step + ml_step + attraction
                candidate = clip_domain(candidate, lower, upper)

            candidate_f = float(f(candidate))
            evaluations += 1
            old_f = float(fitness[i])
            old_x = X[i].copy()

            # Greedy candidate acceptance; best-so-far elitism remains explicit.
            if candidate_f < old_f:
                X[i] = candidate
                fitness[i] = candidate_f

            if candidate_f < best_f:
                best_f = candidate_f
                best_x = candidate.copy()

            # Reward: normalized objective improvement - normalized step cost.
            improvement = max(old_f - candidate_f, 0.0) / max(abs(old_f), scale, 1e-12)
            step_cost = float(np.linalg.norm(candidate - old_x) / (math.sqrt(d) * domain_span + 1e-12))
            reward = (
                config.reward_improvement_weight * improvement
                - config.reward_step_cost_weight * step_cost
            )
            reward = float(np.clip(reward, -1.0, 1.0))
            rewards.append(reward)

            if active[i] and ablation.rl:
                policy.update(action, probs, reward)

            new_points.append(candidate.copy())
            new_vals.append(candidate_f)

        archive_X.append(np.asarray(new_points))
        archive_f.append(np.asarray(new_vals))
        # Bound archive memory by keeping recent batches. The ML model also selects best samples.
        max_batches = max(2, math.ceil(config.archive_size / n) + 2)
        if len(archive_X) > max_batches:
            archive_X = archive_X[-max_batches:]
            archive_f = archive_f[-max_batches:]

        prev_reward = float(np.mean(rewards)) if rewards else 0.0
        history[t + 1] = best_f

    runtime = time.perf_counter() - start
    return RunResult(best_f, best_x, history, runtime, evaluations)

def pso_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                 iterations: int, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    span = upper - lower
    X = rng.uniform(lower, upper, size=(n, d))
    V = rng.uniform(-0.1 * span, 0.1 * span, size=(n, d))
    pbest = X.copy()
    pval = np.array([f(x) for x in X])
    evaluations = n
    idx = int(np.argmin(pval))
    gbest, gval = pbest[idx].copy(), float(pval[idx])
    history = np.empty(iterations + 1)
    history[0] = gval
    w, c1, c2 = 0.7, 1.5, 1.5
    for t in range(iterations):
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X = clip_domain(X + V, lower, upper)
        vals = np.array([f(x) for x in X])
        evaluations += n
        improved = vals < pval
        pbest[improved], pval[improved] = X[improved], vals[improved]
        idx = int(np.argmin(pval))
        if pval[idx] < gval:
            gval, gbest = float(pval[idx]), pbest[idx].copy()
        history[t + 1] = gval
    return RunResult(gval, gbest, history, time.perf_counter() - start, evaluations)

def de_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                iterations: int, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    X = rng.uniform(lower, upper, size=(n, d))
    fitness = np.array([f(x) for x in X])
    evaluations = n
    F, CR = 0.5, 0.9
    best_idx = int(np.argmin(fitness))
    best_x, best_f = X[best_idx].copy(), float(fitness[best_idx])
    history = np.empty(iterations + 1)
    history[0] = best_f
    for t in range(iterations):
        for i in range(n):
            idxs = np.delete(np.arange(n), i)
            a, b, c = X[rng.choice(idxs, 3, replace=False)]
            mutant = clip_domain(a + F * (b - c), lower, upper)
            cross = rng.random(d) < CR
            cross[rng.integers(0, d)] = True
            trial = np.where(cross, mutant, X[i])
            val = float(f(trial)); evaluations += 1
            if val < fitness[i]:
                X[i], fitness[i] = trial, val
                if val < best_f:
                    best_f, best_x = val, trial.copy()
        history[t + 1] = best_f
    return RunResult(best_f, best_x, history, time.perf_counter() - start, evaluations)

def gwo_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                 iterations: int, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    X = rng.uniform(lower, upper, size=(n, d))
    fitness = np.array([f(x) for x in X]); evaluations = n
    history = np.empty(iterations + 1)
    for t in range(iterations + 1):
        order = np.argsort(fitness)
        alpha, beta_w, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
        best_f = float(fitness[order[0]])
        history[t] = best_f
        if t == iterations:
            break
        a = 2.0 - 2.0 * t / max(iterations - 1, 1)
        Xnew = np.empty_like(X)
        for i in range(n):
            candidates = []
            for leader in (alpha, beta_w, delta):
                r1, r2 = rng.random(d), rng.random(d)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                D = np.abs(C * leader - X[i])
                candidates.append(leader - A * D)
            Xnew[i] = np.mean(candidates, axis=0)
        X = clip_domain(Xnew, lower, upper)
        fitness = np.array([f(x) for x in X]); evaluations += n
    best_idx = int(np.argmin(fitness))
    return RunResult(float(fitness[best_idx]), X[best_idx].copy(), history,
                     time.perf_counter() - start, evaluations)

def fa_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                iterations: int, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    start = time.perf_counter(); span = upper - lower
    X = rng.uniform(lower, upper, size=(n, d))
    fit = np.array([f(x) for x in X]); evaluations = n
    alpha0, beta0, gamma = 0.25, 1.0, 1.0 / max(span ** 2, 1e-12)
    history = np.empty(iterations + 1)
    history[0] = float(np.min(fit))
    for t in range(iterations):
        alpha = alpha0 * (0.97 ** t)
        for i in range(n):
            for j in range(n):
                if fit[j] < fit[i]:
                    r2 = float(np.sum((X[i] - X[j]) ** 2))
                    beta_attr = beta0 * np.exp(-gamma * r2)
                    cand = X[i] + beta_attr * (X[j] - X[i]) + alpha * span * 0.01 * rng.normal(size=d)
                    cand = clip_domain(cand, lower, upper)
                    val = float(f(cand)); evaluations += 1
                    if val < fit[i]:
                        X[i], fit[i] = cand, val
        history[t + 1] = float(np.min(fit))
    idx = int(np.argmin(fit))
    return RunResult(float(fit[idx]), X[idx].copy(), history, time.perf_counter() - start, evaluations)

def ba_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                iterations: int, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    start = time.perf_counter(); span = upper - lower
    X = rng.uniform(lower, upper, size=(n, d)); V = np.zeros((n, d))
    fit = np.array([f(x) for x in X]); evaluations = n
    idx = int(np.argmin(fit)); best_x, best_f = X[idx].copy(), float(fit[idx])
    loudness = np.full(n, 0.9); pulse = np.full(n, 0.5)
    history = np.empty(iterations + 1); history[0] = best_f
    fmin, fmax = 0.0, 2.0
    for t in range(iterations):
        for i in range(n):
            freq = fmin + (fmax - fmin) * rng.random()
            V[i] += (X[i] - best_x) * freq
            cand = X[i] + V[i]
            if rng.random() > pulse[i]:
                cand = best_x + 0.01 * span * rng.normal(size=d)
            cand = clip_domain(cand, lower, upper)
            val = float(f(cand)); evaluations += 1
            if val <= fit[i] and rng.random() < loudness[i]:
                X[i], fit[i] = cand, val
                loudness[i] *= 0.95
                pulse[i] = 0.5 * (1.0 - np.exp(-0.05 * (t + 1)))
            if val < best_f:
                best_f, best_x = val, cand.copy()
        history[t + 1] = best_f
    return RunResult(best_f, best_x, history, time.perf_counter() - start, evaluations)

def acor_optimize(f: Objective, lower: float, upper: float, d: int, n: int,
                  iterations: int, seed: int) -> RunResult:
    """Continuous Ant Colony Optimization (ACOR), used as the ACO comparator."""
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    X = rng.uniform(lower, upper, size=(n, d))
    fit = np.array([f(x) for x in X]); evaluations = n
    q, xi = 0.5, 0.85
    history = np.empty(iterations + 1)
    for t in range(iterations + 1):
        order = np.argsort(fit); X, fit = X[order], fit[order]
        history[t] = float(fit[0])
        if t == iterations:
            break
        ranks = np.arange(n)
        weights = np.exp(-(ranks ** 2) / (2.0 * (q * n) ** 2))
        weights /= np.sum(weights)
        new = np.empty_like(X)
        for k in range(n):
            idx = int(rng.choice(n, p=weights))
            mu = X[idx]
            sigma = xi * np.mean(np.abs(X - mu), axis=0) + 1e-12
            new[k] = clip_domain(rng.normal(mu, sigma), lower, upper)
        new_fit = np.array([f(x) for x in new]); evaluations += n
        X = np.vstack([X, new]); fit = np.concatenate([fit, new_fit])
        order = np.argsort(fit)[:n]; X, fit = X[order], fit[order]
    return RunResult(float(fit[0]), X[0].copy(), history, time.perf_counter() - start, evaluations)

ALGORITHM_NAMES = ["PSO", "ACO", "FA", "BA", "GWO", "DE", "NOA"]

def run_algorithm(name: str, f: Objective, lower: float, upper: float,
                  cfg: NOAConfig, seed: int, ablation: Optional[Ablation] = None) -> RunResult:
    if name == "NOA":
        return noa_optimize(f, lower, upper, cfg, seed, ablation or ABLATIONS["NOA-full"])
    kwargs = dict(f=f, lower=lower, upper=upper, d=cfg.d, n=cfg.n,
                  iterations=cfg.iterations, seed=seed)
    if name == "PSO": return pso_optimize(**kwargs)
    if name == "ACO": return acor_optimize(**kwargs)
    if name == "FA": return fa_optimize(**kwargs)
    if name == "BA": return ba_optimize(**kwargs)
    if name == "GWO": return gwo_optimize(**kwargs)
    if name == "DE": return de_optimize(**kwargs)
    raise ValueError(f"Unknown algorithm: {name}")

def write_csv(path: Path, fieldnames: List[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)

def full_benchmark_experiment(cfg: NOAConfig, runs: int, outdir: Path,
                              algorithms: List[str]) -> None:
    raw_rows: List[dict] = []
    histories: Dict[Tuple[str, str], List[Array]] = {}

    for bench_name, (func, lower, upper, optimum) in BENCHMARKS.items():
        print(f"\n=== {bench_name} ===", flush=True)
        for alg in algorithms:
            vals = []
            histories[(bench_name, alg)] = []
            for r in range(runs):
                seed = 100000 + 1000 * list(BENCHMARKS).index(bench_name) + 37 * r
                res = run_algorithm(alg, func, lower, upper, cfg, seed)
                err = abs(res.best_value - optimum)
                vals.append(err)
                histories[(bench_name, alg)].append(res.history)
                raw_rows.append({
                    "benchmark": bench_name,
                    "algorithm": alg,
                    "run": r + 1,
                    "seed": seed,
                    "best_value": res.best_value,
                    "absolute_error": err,
                    "runtime_sec": res.runtime_sec,
                    "evaluations": res.evaluations,
                })
            print(f"{alg:>5s}: mean error={np.mean(vals):.6g}", flush=True)

    write_csv(outdir / "benchmark_raw_runs.csv",
              ["benchmark","algorithm","run","seed","best_value","absolute_error","runtime_sec","evaluations"], raw_rows)

    summary_rows = []
    for bench in BENCHMARKS:
        for alg in algorithms:
            subset = [r for r in raw_rows if r["benchmark"] == bench and r["algorithm"] == alg]
            errs = np.array([r["absolute_error"] for r in subset], float)
            bests = np.array([r["best_value"] for r in subset], float)
            times = np.array([r["runtime_sec"] for r in subset], float)
            summary_rows.append({
                "benchmark": bench,
                "algorithm": alg,
                "mean_error": float(np.mean(errs)),
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
                "std_best": sample_std(bests),
                "median_error": float(np.median(errs)),
                "best_error": float(np.min(errs)),
                "worst_error": float(np.max(errs)),
                "mean_runtime_sec": float(np.mean(times)),
            })
    write_csv(outdir / "benchmark_summary.csv",
              ["benchmark","algorithm","mean_error","rmse","std_best","median_error","best_error","worst_error","mean_runtime_sec"], summary_rows)

    # Save mean convergence trajectories for every algorithm and benchmark.
    conv_rows = []
    for bench in BENCHMARKS:
        for alg in algorithms:
            H = np.vstack(histories[(bench, alg)])
            mean = np.mean(H, axis=0)
            std = np.std(H, axis=0, ddof=1) if H.shape[0] > 1 else np.zeros(H.shape[1])
            for t, (m, s) in enumerate(zip(mean, std)):
                conv_rows.append({"benchmark":bench,"algorithm":alg,"iteration":t,
                                  "mean_best_so_far":float(m),"std_best_so_far":float(s)})
    write_csv(outdir / "convergence_history.csv",
              ["benchmark","algorithm","iteration","mean_best_so_far","std_best_so_far"], conv_rows)

    plot_convergence(histories, runs, outdir)

def ablation_experiment(cfg: NOAConfig, runs: int, outdir: Path) -> None:
    selected = ["Sphere", "Rosenbrock", "Rastrigin",
            "Ackley", "Griewank", "Schwefel"]
    raw = []
    for bench in selected:
        func, lower, upper, optimum = BENCHMARKS[bench]
        print(f"\n=== Ablation: {bench} ===", flush=True)
        for variant, ab in ABLATIONS.items():
            errs = []
            for r in range(runs):
                seed = 700000 + 1000 * selected.index(bench) + 41 * r
                res = noa_optimize(func, lower, upper, cfg, seed, ab)
                err = abs(res.best_value - optimum)
                errs.append(err)
                raw.append({"benchmark":bench,"variant":variant,"run":r+1,"seed":seed,
                            "best_value":res.best_value,"absolute_error":err,
                            "runtime_sec":res.runtime_sec,"evaluations":res.evaluations})
            print(f"{variant:>8s}: mean error={np.mean(errs):.6g}", flush=True)

    write_csv(outdir / "ablation_raw_runs.csv",
              ["benchmark","variant","run","seed","best_value","absolute_error","runtime_sec","evaluations"], raw)
    summary = []
    for bench in selected:
        for variant in ABLATIONS:
            subset = [r for r in raw if r["benchmark"] == bench and r["variant"] == variant]
            errs = np.array([r["absolute_error"] for r in subset], float)
            times = np.array([r["runtime_sec"] for r in subset], float)
            summary.append({"benchmark":bench,"variant":variant,
                            "mean_error":float(np.mean(errs)),"rmse":float(np.sqrt(np.mean(errs**2))),
                            "std_error":sample_std(errs),"mean_runtime_sec":float(np.mean(times))})
    write_csv(outdir / "ablation_summary.csv",
              ["benchmark","variant","mean_error","rmse","std_error","mean_runtime_sec"], summary)

def plot_convergence(histories: Dict[Tuple[str,str], List[Array]], runs: int, outdir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plots: matplotlib unavailable ({exc})")
        return

    for bench in ["Rastrigin", "Ackley"]:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for alg in ALGORITHM_NAMES:
            key = (bench, alg)
            if key not in histories:
                continue
            H = np.vstack(histories[key])
            mean = np.mean(H, axis=0)
            std = np.std(H, axis=0, ddof=1) if H.shape[0] > 1 else np.zeros(H.shape[1])
            x = np.arange(mean.size)
            ax.plot(x, mean, label=alg, linewidth=1.8)
            if runs > 1:
                ax.fill_between(x, np.maximum(mean - std, 1e-300), mean + std, alpha=0.08)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean best-so-far objective value")
        ax.set_title(f"{bench} convergence over {runs} independent runs")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=2, fontsize=8)
        # Log scale is helpful for nonnegative benchmark values spanning orders of magnitude.
        ax.set_yscale("log")
        fig.tight_layout()
        fig.savefig(outdir / f"convergence_{bench.lower()}.pdf", bbox_inches="tight")
        fig.savefig(outdir / f"convergence_{bench.lower()}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible NEPHILA/NOA experiment suite")
    parser.add_argument("--mode", choices=["all","benchmarks","ablation"], default="all")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--dim", type=int, default=30)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--outdir", type=str, default="nephila_results")
    parser.add_argument("--quick", action="store_true", help="Small smoke test: 2 runs, d=10, N=12, T=30")
    parser.add_argument("--algorithms", nargs="*", default=ALGORITHM_NAMES,
                        choices=ALGORITHM_NAMES)
    args, unknown = parser.parse_known_args()

    if args.quick:
        args.runs, args.dim, args.population, args.iterations = 2, 10, 12, 30

    cfg = NOAConfig(d=args.dim, n=args.population, iterations=args.iterations)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with (outdir / "experiment_config.json").open("w", encoding="utf-8") as fh:
        json.dump({"noa_config":asdict(cfg),"runs":args.runs,"algorithms":args.algorithms,
                   "benchmarks":list(BENCHMARKS.keys())}, fh, indent=2)

    print("NEPHILA/NOA reproducible experiment suite")
    print(json.dumps({"runs":args.runs,"d":cfg.d,"N":cfg.n,"T":cfg.iterations,
                      "mode":args.mode,"outdir":str(outdir)}, indent=2))

    if args.mode in ("all", "benchmarks"):
        full_benchmark_experiment(cfg, args.runs, outdir, args.algorithms)
    if args.mode in ("all", "ablation"):
        ablation_experiment(cfg, args.runs, outdir)

    print(f"\nDone. Results written to: {outdir.resolve()}")

class ObjectiveCounter:

    def __init__(self, objective):

        self.objective = objective
        self.calls = 0
        self.best_value = np.inf
        self.history = []

    def __call__(self, x):

        value = float(self.objective(x))

        self.calls += 1

        self.best_value = min(
            self.best_value, value
        )

        self.history.append(
            self.best_value
        )

        return value

def gwo_optimize_corrected(
    f: Objective,
    lower: float,
    upper: float,
    d: int,
    n: int,
    iterations: int,
    seed: int
) -> RunResult:

    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    X = rng.uniform(
        lower, upper, size=(n, d)
    )

    fitness = np.array([f(x) for x in X])
    evaluations = n

    history = np.empty(iterations + 1)

    # Historical best initialization
    best_idx = int(np.argmin(fitness))

    best_f = float(fitness[best_idx])
    best_x = X[best_idx].copy()

    for t in range(iterations + 1):

        order = np.argsort(fitness)

        alpha = X[order[0]].copy()
        beta_w = X[order[1]].copy()
        delta = X[order[2]].copy()

        # Historical best update
        current_best = float(
            fitness[order[0]]
        )

        if current_best < best_f:

            best_f = current_best
            best_x = X[order[0]].copy()

        history[t] = best_f

        if t == iterations:
            break

        a = 2.0 - 2.0 * t / max(
            iterations - 1, 1
        )

        Xnew = np.empty_like(X)

        for i in range(n):

            candidates = []

            for leader in (
                alpha, beta_w, delta
            ):

                r1 = rng.random(d)
                r2 = rng.random(d)

                A = 2.0 * a * r1 - a
                C = 2.0 * r2

                D = np.abs(
                    C * leader - X[i]
                )

                candidates.append(
                    leader - A * D
                )

            Xnew[i] = np.mean(
                candidates, axis=0
            )

        X = clip_domain(
            Xnew, lower, upper
        )

        fitness = np.array([
            f(x) for x in X
        ])

        evaluations += n

    return RunResult(
        best_f,
        best_x,
        history,
        time.perf_counter() - start,
        evaluations
    )

def fa_optimize_corrected(
    f: Objective,
    lower: float,
    upper: float,
    d: int,
    n: int,
    iterations: int,
    seed: int
) -> RunResult:

    if n < 2 or iterations < 1:
        raise ValueError(
            "FA requires n >= 2 and iterations >= 1."
        )

    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    span = upper - lower

    budget = n * (iterations + 1)

    X = rng.uniform(
        lower, upper, size=(n, d)
    )

    fit = np.array([
        f(x) for x in X
    ])

    evaluations = n

    alpha0 = 0.25
    beta0 = 1.0
    gamma = 1.0 / max(span ** 2, 1e-12)

    idx = int(np.argmin(fit))

    best_f = float(fit[idx])
    best_x = X[idx].copy()

    history = [best_f]

    while evaluations < budget:

        previous_evaluations = evaluations

        for i in range(n):

            if evaluations >= budget:
                break

            for j in range(n):

                if evaluations >= budget:
                    break

                if fit[j] < fit[i]:

                    effective_iteration = (
                        iterations *
                        (evaluations - n) /
                        (budget - n)
                    )

                    alpha = alpha0 * (
                        0.97 ** effective_iteration
                    )

                    r2 = float(
                        np.sum(
                            (X[i] - X[j]) ** 2
                        )
                    )

                    beta_attr = beta0 * np.exp(
                        -gamma * r2
                    )

                    cand = (
                        X[i]
                        + beta_attr * (X[j] - X[i])
                        + alpha * span * 0.01
                        * rng.normal(size=d)
                    )

                    cand = clip_domain(
                        cand, lower, upper
                    )

                    val = float(f(cand))
                    evaluations += 1

                    if val < fit[i]:

                        X[i] = cand
                        fit[i] = val

                    if val < best_f:

                        best_f = val
                        best_x = cand.copy()

                    history.append(best_f)

        # Prevent an infinite loop if all
        # individuals have identical fitness.

        if evaluations == previous_evaluations:

            raise RuntimeError(
                "FA stagnated without generating "
                "new objective evaluations."
            )

    return RunResult(
        best_f,
        best_x,
        np.asarray(history),
        time.perf_counter() - start,
        evaluations
    )

def run_algorithm_corrected(
    name, f, lower, upper,
    cfg, seed, ablation=None
):

    kwargs = dict(
        f=f,
        lower=lower,
        upper=upper,
        d=cfg.d,
        n=cfg.n,
        iterations=cfg.iterations,
        seed=seed
    )

    if name == "FA":

        return fa_optimize_corrected(
            **kwargs
        )

    if name == "GWO":

        return gwo_optimize_corrected(
            **kwargs
        )

    if name == "NOA-adaptive":

        cfg_adaptive = replace(
            cfg,
            sigma_b_min=0.0001
        )

        return noa_optimize_adaptive(
            f,
            lower,
            upper,
            cfg_adaptive,
            seed=seed,
            ablation=(
                ablation or ABLATIONS["NOA-full"]
            ),
            brownian_power=2.0,
            stagnation_window=20,
            stagnation_threshold=0.05,
            reactivation=0.50
        )

    return run_algorithm(
        name,
        f,
        lower,
        upper,
        cfg,
        seed,
        ablation
    )

class SoftmaxPolicyCalibrated(SoftmaxPolicy):

    def __init__(
        self,
        rng,
        lr=0.03,
        temperature=1.0,
        baseline_decay=0.90,
        logit_clip=8.0
    ):

        if not np.isfinite(lr) or lr < 0:
            raise ValueError(
                "Learning rate must be nonnegative."
            )

        if (
            not np.isfinite(temperature)
            or temperature < 1e-6
        ):
            raise ValueError(
                "Invalid temperature."
            )

        if not 0 <= baseline_decay < 1:
            raise ValueError(
                "Invalid baseline decay."
            )

        if (
            not np.isfinite(logit_clip)
            or logit_clip <= 0
        ):
            raise ValueError(
                "Invalid logit clipping."
            )

        super().__init__(
            rng=rng,
            lr=lr,
            temperature=temperature
        )

        self.baseline_decay = float(
            baseline_decay
        )

        self.logit_clip = float(
            logit_clip
        )

    def update(
        self,
        action,
        probs,
        reward
    ):

        advantage = float(
            reward - self.baseline
        )

        grad = -probs

        grad[action] += 1.0

        self.logits += (
            self.lr
            * advantage
            * grad
            / self.temperature
        )

        self.logits = np.clip(
            self.logits,
            -self.logit_clip,
            self.logit_clip
        )

        self.baseline = (
            self.baseline_decay
            * self.baseline
            +
            (1.0 - self.baseline_decay)
            * reward
        )

# Frozen calibrated optimizer, verbatim from the certified archive.
def noa_optimize_calibrated(
    f: Objective,
    lower: float,
    upper: float,
    config: NOAConfig,
    seed: int = 0,
    ablation: Ablation = Ablation(),
    brownian_power: float = 2.0,
    stagnation_window: int = 20,
    stagnation_threshold: float = 0.01,
    reactivation: float = 1.0,
    policy_temperature: float = 1.0,
    policy_baseline_decay: float = 0.90,
    policy_logit_clip: float = 8.0,
) -> RunResult:
    rng = np.random.default_rng(seed)
    d, n, T = config.d, config.n, config.iterations
    domain_span = upper - lower

    start = time.perf_counter()
    X = rng.uniform(lower, upper, size=(n, d))
    fitness = np.array([f(x) for x in X], dtype=float)
    evaluations = n

    best_idx = int(np.argmin(fitness))
    best_x = X[best_idx].copy()
    best_f = float(fitness[best_idx])
    history = np.empty(T + 1, dtype=float)
    history[0] = best_f

    # Explicit ML prey-field model.
    prey_model = RBFPreyField(
        lower, upper,
        bandwidth_fraction=config.ml_bandwidth_fraction,
        archive_size=config.archive_size,
    )

    archive_X: List[Array] = [X.copy()]
    archive_f: List[Array] = [fitness.copy()]

    # Explicit RL policy.
    policy = SoftmaxPolicyCalibrated(
        rng=rng,
        lr=config.policy_lr,
        temperature=policy_temperature,
        baseline_decay=policy_baseline_decay,
        logit_clip=policy_logit_clip
    )
    prev_reward = 0.0

    for t in range(T):
        # Learn/update prey field from accumulated samples once per iteration.
        if ablation.ml:
            AX = np.vstack(archive_X)
            Af = np.concatenate(archive_f)
            prey_model.fit(AX, Af)

        # Causal adaptation: reward at t-1 sets Brownian intensity for iteration t.

        # Causal stagnation indicator
        stagnation = 0.0

        if t >= stagnation_window:

            previous_best = history[t - stagnation_window]
            current_best = history[t]

            relative_progress = max(
                previous_best - current_best, 0.0
            ) / max(
                abs(previous_best),
                abs(current_best),
                1e-12
            )

            stagnation = float(np.clip(
                1.0 - relative_progress / stagnation_threshold,
                0.0, 1.0
            ))

        stagnation *= reactivation

        temporal_decay = (
            1.0 - t / max(T, 1)
        ) ** brownian_power

        brownian_factor = (
            (1.0 - stagnation) * temporal_decay
            + stagnation
        )

        sigma_b_t = np.clip(
            config.sigma_b0 * brownian_factor * (1.0 + config.gamma_r * prev_reward),
            config.sigma_b_min,
            config.sigma_b_max,
        )
        sigma_l_t = config.sigma_l0 * np.exp(-config.kappa * t)

        # Adaptive pruning threshold based on current fitness-derived utility.
        scale = safe_scale(fitness)
        quality = quality_from_fitness(fitness, float(np.min(fitness)), scale)
        q = config.prune_quantile_start + (
            config.prune_quantile_end - config.prune_quantile_start
        ) * (t / max(T - 1, 1))
        threshold = float(np.quantile(quality, q))
        active = quality >= threshold if ablation.pruning else np.ones(n, dtype=bool)

        # Always retain elite configurations, even if pruning is aggressive.
        elite_count = max(1, int(math.ceil(config.elite_fraction * n)))
        elite_idx = np.argsort(fitness)[:elite_count]
        active[elite_idx] = True

        new_points: List[Array] = []
        new_vals: List[float] = []
        rewards: List[float] = []

        # Freeze current best during generation for cleaner generational semantics.
        iter_best_x = best_x.copy()
        iter_best_f = best_f

        for i in range(n):
            if not active[i]:
                # Pruned candidate: reinitialize near an elite member with a small perturbation.
                anchor = X[int(rng.choice(elite_idx))]
                candidate = anchor + 0.02 * domain_span * rng.normal(size=d)
                candidate = clip_domain(candidate, lower, upper)
            else:
                if ablation.rl:
                    action, probs = policy.sample()
                    mult_b, mult_l, mult_m = policy.ACTION_MULTIPLIERS[action]
                else:
                    action, probs = 1, np.array([0.0, 1.0, 0.0, 0.0])
                    mult_b = mult_l = mult_m = 1.0

                brownian = rng.normal(0.0, 1.0, size=d) if ablation.brownian else np.zeros(d)
                levy = levy_flight(config.beta, d, rng) if ablation.levy else np.zeros(d)
                ml_grad = prey_model.gradient(X[i]) if ablation.ml else np.zeros(d)

                # Scale stochastic displacements relative to domain size; this makes the
                # nominal sigma values portable across benchmark ranges.
                local_step = mult_b * sigma_b_t * 0.02 * domain_span * brownian
                global_step = mult_l * sigma_l_t * 0.01 * domain_span * levy
                ml_step = mult_m * config.lambda_m * 0.02 * domain_span * ml_grad

                # Mild elitist interception guidance. This is not a replacement for ML/RL;
                # it stabilizes continuous minimization and is disabled only by neither ablation.
                attraction = 0.10 * rng.random() * (iter_best_x - X[i])
                candidate = X[i] + local_step + global_step + ml_step + attraction
                candidate = clip_domain(candidate, lower, upper)

            candidate_f = float(f(candidate))
            evaluations += 1
            old_f = float(fitness[i])
            old_x = X[i].copy()

            # Greedy candidate acceptance; best-so-far elitism remains explicit.
            if candidate_f < old_f:
                X[i] = candidate
                fitness[i] = candidate_f

            if candidate_f < best_f:
                best_f = candidate_f
                best_x = candidate.copy()

            # Reward: normalized objective improvement - normalized step cost.
            improvement = max(old_f - candidate_f, 0.0) / max(abs(old_f), scale, 1e-12)
            step_cost = float(np.linalg.norm(candidate - old_x) / (math.sqrt(d) * domain_span + 1e-12))
            reward = (
                config.reward_improvement_weight * improvement
                - config.reward_step_cost_weight * step_cost
            )
            reward = float(np.clip(reward, -1.0, 1.0))
            rewards.append(reward)

            if active[i] and ablation.rl:
                policy.update(action, probs, reward)

            new_points.append(candidate.copy())
            new_vals.append(candidate_f)

        archive_X.append(np.asarray(new_points))
        archive_f.append(np.asarray(new_vals))
        # Bound archive memory by keeping recent batches. The ML model also selects best samples.
        max_batches = max(2, math.ceil(config.archive_size / n) + 2)
        if len(archive_X) > max_batches:
            archive_X = archive_X[-max_batches:]
            archive_f = archive_f[-max_batches:]

        prev_reward = float(np.mean(rewards)) if rewards else 0.0
        history[t + 1] = best_f

    runtime = time.perf_counter() - start
    return RunResult(best_f, best_x, history, runtime, evaluations)
