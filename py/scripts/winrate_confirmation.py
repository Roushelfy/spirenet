"""Statistics for the frozen Ironclad A10 fixed-policy confirmation."""
from __future__ import annotations

from itertools import count, product
from math import ceil, sqrt

import numpy as np
from scipy.special import bdtr
from scipy.stats import binom, binomtest, norm

ALPHA = 0.025
BOOTSTRAP_STUDIES = 100_000
POWER_STUDIES = 20_000


def joint_patterns(wins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Represent each game by its entire outcome vector, challenger first."""
    matrix = np.asarray(wins)
    if matrix.ndim != 2 or matrix.shape[1] not in (2, 3) or not len(matrix):
        raise ValueError("expected games by challenger and one or two distinct references")
    if not ((matrix == 0) | (matrix == 1)).all():
        raise ValueError("outcomes must be binary, with invalid and cap games encoded as failures")
    width = matrix.shape[1]
    binary = 2 ** np.arange(width-1, -1, -1, dtype=np.int64)
    patterns = np.array(list(product((0, 1), repeat=width)), dtype=np.int8)
    counts = np.bincount(matrix.astype(np.int64) @ binary, minlength=len(patterns))
    return patterns, counts


def alternative(patterns: np.ndarray, counts: np.ndarray, gain: float) -> np.ndarray:
    """Move challenger mass within each reference cell, preserving the full reference joint distribution."""
    if not 0 < gain < 1:
        raise ValueError("planning gain must be strictly between zero and one")
    probabilities = counts.astype(np.float64) / counts.sum()
    rates = probabilities @ patterns
    target = rates[1:].max() + gain
    if target >= 1.0:
        raise ValueError("the registered alternative exceeds the binary win-rate range")
    change = target - rates[0]
    half = len(counts) // 2
    losses = probabilities[:half]
    wins = probabilities[half:]
    if change >= 0:
        flipped = losses * (change / losses.sum()) if change else np.zeros_like(losses)
    else:
        flipped = wins * (change / wins.sum())
    adjusted = np.concatenate([losses - flipped, wins + flipped])
    if not np.allclose(adjusted[:half] + adjusted[half:], losses + wins):
        raise RuntimeError("reference dependence changed under the alternative")
    return adjusted


def paired_confirmation(wins: np.ndarray, *, seed: int, resamples: int = BOOTSTRAP_STUDIES) -> dict:
    """The registered percentile rule and its absolute-rate and exact-paired sensitivity summaries."""
    if resamples < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    patterns, counts = joint_patterns(wins)
    contrasts = patterns[:, :1] - patterns[:, 1:]
    draws = np.random.default_rng(seed).multinomial(len(wins), counts/len(wins), size=resamples)
    sampled = (draws @ contrasts) / len(wins)
    bounds = np.quantile(sampled, [ALPHA, 1-ALPHA], axis=0, method="inverted_cdf")
    details = []
    for j, diff in enumerate(contrasts.T):
        up, down = int(counts[diff > 0].sum()), int(counts[diff < 0].sum())
        details.append({
            "games":len(wins), "challenger_only":up, "reference_only":down,
            "difference":(up-down)/len(wins), "one_sided_975_lower":float(bounds[0, j]),
            "two_sided_95_ci":bounds[:,j].tolist(), "passes":bool(bounds[0,j] > 0),
            "mcnemar_exact_two_sided":binomtest(up, up+down).pvalue if up+down else 1.0,
            "exact_one_sided_greater":binomtest(up, up+down, alternative="greater").pvalue if up+down else 1.0,
        })
    return {
        "absolute_win_rates":(counts @ patterns / len(wins)).tolist(),
        "joint_counts":{"".join(map(str, pattern)):int(count) for pattern,count in zip(patterns,counts,strict=True)},
        "comparisons":details,"passes_all":all(detail["passes"] for detail in details),
        "bootstrap":{"replicates":resamples,"rng_seed":seed,"quantile":"inverted_cdf"},
    }


def wilson_bound(k: int, n: int, z: float) -> float:
    rate = k/n
    return (rate + z*z/(2*n) + z*sqrt((rate*(1-rate)+z*z/(4*n))/n)) / (1+z*z/n)


def bootstrap_nonpositive(n: int, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """Compute the nonpositive mass of a paired percentile bootstrap without simulating its draws.

    Conditional on the number of discordant draws, the sign count is binomial. Discard only the
    outer at most 2e-12 binomial tail mass for numerical efficiency.
    """
    cases, inverse = np.unique(np.column_stack((positive, negative)), axis=0, return_inverse=True)
    probabilities = np.empty(len(cases), dtype=np.float64)
    for lo in range(0, len(cases), 128):
        hi = min(lo+128, len(cases))
        ups, downs = cases[lo:hi].T
        discordance = (ups + downs) / n
        signs = np.divide(ups, ups + downs, out=np.zeros_like(discordance), where=(ups + downs) > 0)
        lower = np.maximum(0, binom.ppf(1e-12, n, discordance)).astype(np.int64)
        upper = np.minimum(n, binom.isf(1e-12, n, discordance)).astype(np.int64)
        k = np.arange(lower.min(), upper.max()+1)
        mass = binom.pmf(k, n, discordance[:, None])
        conditional = bdtr(k//2, k, signs[:, None])
        probabilities[lo:hi] = (mass * conditional).sum(axis=1)
    return probabilities[inverse]


def plan_power(wins: np.ndarray, *, rng_seed: int, pool_size: int | None, gain: float = 0.01,
               studies: int = POWER_STUDIES, minimum: int = 4000, block: int = 256,
               desired_power: float = 0.8) -> dict:
    """Exercise the two joint percentile decisions under a frozen development-based alternative."""
    if (studies < 100 or minimum < 1 or block < 1 or (pool_size is not None and pool_size < block)
            or not 0 < desired_power < 1):
        raise ValueError("invalid simulation count, block size, pool size or target power")
    patterns, counts = joint_patterns(wins)
    probability = alternative(patterns, counts, gain)
    delta = patterns[:, :1] - patterns[:,1:]
    discordant = counts @ np.abs(delta)
    upper = [wilson_bound(int(k), len(wins), norm.ppf(0.95)) for k in discordant]
    approximated = [ceil((norm.ppf(0.975)+norm.ppf(0.8))**2 * q / gain**2) for q in upper]
    proposed = block * ceil(max(minimum, *approximated) / block)
    examined = []
    selected = None
    sizes = count(proposed, block) if pool_size is None else range(proposed, pool_size+1, block)
    for n in sizes:
        rng = np.random.default_rng(np.random.SeedSequence([rng_seed,n]))
        bootstrap_source = rng.multinomial(n, probability, size=studies)
        all_pass = np.ones(studies, dtype=np.bool_)
        for contrast in delta.T:
            eligible = np.flatnonzero(all_pass)
            if not len(eligible):
                break
            positive = bootstrap_source[eligible][:, contrast > 0].sum(axis=1)
            negative = bootstrap_source[eligible][:, contrast < 0].sum(axis=1)
            all_pass[eligible] = bootstrap_nonpositive(n,positive,negative) < ALPHA
        passed = int(all_pass.sum())
        confidence = [wilson_bound(passed,studies,sign*norm.ppf(0.975)) for sign in (-1,1)]
        examined.append({"games":n,"passed_studies":passed,"power":passed/studies,"mc_wilson95":confidence})
        if confidence[0] >= desired_power:
            selected = n
            break
    return {
        "development_games":len(wins), "discordant":discordant.tolist(), "discordance_wilson95_one_sided":upper,
        "analytic_n":approximated,"initial_rounded_n":proposed,"fixed_n":selected,"gain":gain,
        "study_count_each_n":studies,"power_rng_seed":rng_seed,"target_joint_power":desired_power,
        "power_acceptance":"The lower two-sided 95% Monte Carlo Wilson bound must meet the power target.",
        "percentile_planning":"The exact conditional-bootstrap mass at or below zero must be below 0.025 for each comparison.",
        "alternative_pattern_probabilities":{"".join(map(str, pattern)):float(p)
                                             for pattern,p in zip(patterns,probability,strict=True)},
        "examined":examined,
    }
