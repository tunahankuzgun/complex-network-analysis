"""
Phase 7 - Assortativity & robustness (stretch goals).

1. Assortativity: quantifies two things seen qualitatively in Phase 4/6 -
   (a) do high-degree songs tend to connect to other high-degree songs?
   (b) do same-genre songs preferentially connect to each other? (this
       directly quantifies the "genre mixing" seen in Phase 6)
2. Robustness/percolation: simulates removing songs from the network
   either randomly (simulates "random failure") or by removing the
   highest-degree song first each time (simulates a "targeted attack" on
   hub songs), and tracks how the giant connected component shrinks.
   Classic complex-network resilience analysis.
"""

import pickle
import sys
from collections import namedtuple
from pathlib import Path

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# A percolation curve. `diam_fracs` holds the giant component's diameter as a
# fraction of its original diameter (1.0 at the start); it is None when
# diameter tracking was switched off.
PercolationResult = namedtuple(
    "PercolationResult", ["removed_fracs", "giant_fracs", "diam_fracs"]
)

# Simulation parameters. These are also part of the cache key, so changing any
# of them triggers a fresh run instead of reusing an old result.
CHECKPOINT_STEP = 25
MAX_FRACTION = 0.9
N_TRIALS = 10
SEED = 6

# Diameter tracking is slow, so by default we approximate it and only measure
# it every DIAMETER_STEP removals. Set TRACK_DIAMETER = False to skip the
# diameter column entirely.
TRACK_DIAMETER = True
USE_APPROX_DIAMETER = True
# Set this to a multiple of CHECKPOINT_STEP for evenly spaced diameter samples;
# unmeasured checkpoints are stored as NaN.
DIAMETER_STEP = 100

# The simulations are expensive, so each result is pickled to disk and reused
# on later runs. Delete the cache folder (or pass --force) to recompute.
CACHE_DIR = Path("data/cache")
FORCE_RECOMPUTE = "--force" in sys.argv


def load_graph(path: str = "data/song_network.gexf") -> nx.Graph:
    return nx.read_gexf(path)


def _cache_path(name: str, G: nx.Graph, **params) -> Path:
    """Build a cache filename that changes when the graph or params change."""
    parts = [name, f"n{G.number_of_nodes()}", f"m{G.number_of_edges()}"]
    parts += [f"{k}={v}" for k, v in sorted(params.items())]
    return CACHE_DIR / ("_".join(parts) + ".pkl")


def cached_percolation(name: str, G: nx.Graph, compute, **params):
    """Return a pickled PercolationResult, computing and saving it on first use."""
    path = _cache_path(name, G, **params)
    if path.exists() and not FORCE_RECOMPUTE:
        print(f"Loading cached {name} result from {path}")
        with path.open("rb") as fh:
            return PercolationResult(**pickle.load(fh))

    print(f"Running {name} simulation (this may take a while)...")
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store a plain dict of builtins/arrays so the cache does not depend on the
    # namedtuple being importable under the same module name.
    with path.open("wb") as fh:
        pickle.dump(result._asdict(), fh)
    print(f"Cached {name} result to {path}")
    return result


def assortativity_report(G: nx.Graph) -> dict:
    degree_assort = nx.degree_assortativity_coefficient(G)
    genre_assort = nx.attribute_assortativity_coefficient(G, "playlist_genre")
    return {
        "degree_assortativity": degree_assort,
        "genre_assortativity": genre_assort,
    }


def _diameter_value(G: nx.Graph, approximate: bool, seed: int):
    """Exact diameter, or a 2-sweep lower-bound approximation."""
    if approximate:
        return nx.approximation.diameter(G, seed=seed)
    return nx.diameter(G)


def _initial_diameter(G: nx.Graph, approximate: bool = USE_APPROX_DIAMETER, seed: int = SEED):
    """Diameter of the giant component of the intact graph (None if trivial)."""
    if G.number_of_nodes() < 2:
        return None
    giant = G.subgraph(max(nx.connected_components(G), key=len))
    if giant.number_of_nodes() <= 1:
        return None
    return _diameter_value(giant, approximate, seed)


def _checkpoint_stats(
    H: nx.Graph, n: int, track_diameter: bool, d0,
    measure_diameter: bool = True, approximate: bool = USE_APPROX_DIAMETER,
    seed: int = SEED,
):
    """Giant-component size fraction, plus diameter fraction when sampled."""
    giant_nodes = max(nx.connected_components(H), key=len, default=[])
    giant_size = len(giant_nodes)
    diam_frac = None
    if track_diameter and d0:
        if measure_diameter:
            sub = H.subgraph(giant_nodes)
            diam = _diameter_value(sub, approximate, seed) if sub.number_of_nodes() > 1 else 0
            diam_frac = diam / d0
    return giant_size / n, diam_frac


def targeted_attack(
    G: nx.Graph, checkpoint_step: int = CHECKPOINT_STEP,
    max_fraction: float = MAX_FRACTION, track_diameter: bool = False,
    diameter_step: int = DIAMETER_STEP,
    approximate_diameter: bool = USE_APPROX_DIAMETER, seed: int = SEED,
):
    """Repeatedly remove the current highest-degree node; recompute degree each time (adaptive attack)."""
    H = G.copy()
    n = G.number_of_nodes()
    max_removals = int(max_fraction * n)
    d0 = _initial_diameter(G, approximate_diameter, seed) if track_diameter else None

    removed_fracs = [0.0]
    giant_fracs = [1.0]
    diam_fracs = [1.0] if track_diameter else None
    removed = 0
    while removed < max_removals and H.number_of_nodes() > 0:
        degrees = dict(H.degree())
        target = max(degrees, key=degrees.get)
        H.remove_node(target)
        removed += 1
        if removed % checkpoint_step == 0:
            measure = track_diameter and removed % diameter_step == 0
            giant_frac, diam_frac = _checkpoint_stats(
                H, n, track_diameter, d0, measure,
                approximate_diameter, seed,
            )
            removed_fracs.append(removed / n)
            giant_fracs.append(giant_frac)
            if track_diameter:
                if measure:
                    diam_fracs.append(diam_frac if diam_frac is not None else 0.0)
                else:
                    diam_fracs.append(np.nan)
    return PercolationResult(removed_fracs, giant_fracs, diam_fracs)


def random_failure(
    G: nx.Graph, checkpoint_step: int = CHECKPOINT_STEP,
    max_fraction: float = MAX_FRACTION, n_trials: int = N_TRIALS,
    seed: int = SEED, track_diameter: bool = False,
    diameter_step: int = DIAMETER_STEP,
    approximate_diameter: bool = USE_APPROX_DIAMETER,
):
    """Remove nodes in random order, averaged over several trials."""
    n = G.number_of_nodes()
    max_removals = int(max_fraction * n)
    rng = np.random.default_rng(seed)
    d0 = _initial_diameter(G, approximate_diameter, seed) if track_diameter else None

    all_giant_fracs = []
    all_diam_fracs = []
    removed_fracs_ref = None
    for trial in range(n_trials):
        H = G.copy()
        order = rng.permutation(list(G.nodes()))
        removed_fracs = [0.0]
        giant_fracs = [1.0]
        diam_fracs = [1.0] if track_diameter else None
        removed = 0
        for node in order[:max_removals]:
            H.remove_node(node)
            removed += 1
            if removed % checkpoint_step == 0:
                measure = track_diameter and removed % diameter_step == 0
                giant_frac, diam_frac = _checkpoint_stats(
                    H, n, track_diameter, d0, measure,
                    approximate_diameter, seed,
                )
                removed_fracs.append(removed / n)
                giant_fracs.append(giant_frac)
                if track_diameter:
                    if measure:
                        diam_fracs.append(diam_frac if diam_frac is not None else 0.0)
                    else:
                        diam_fracs.append(np.nan)
        all_giant_fracs.append(giant_fracs)
        if track_diameter:
            all_diam_fracs.append(diam_fracs)
        removed_fracs_ref = removed_fracs

    avg_giant_fracs = np.mean(all_giant_fracs, axis=0)
    avg_diam_fracs = None
    if track_diameter:
        diam_arr = np.asarray(all_diam_fracs, dtype=float)
        # Average only the sampled checkpoints; leave the NaN gaps alone.
        avg_diam_fracs = np.full(diam_arr.shape[1], np.nan)
        measured = np.isfinite(diam_arr).any(axis=0)
        if measured.any():
            avg_diam_fracs[measured] = np.nanmean(diam_arr[:, measured], axis=0)
    return PercolationResult(removed_fracs_ref, avg_giant_fracs, avg_diam_fracs)


def critical_fraction(removed_fracs, curve, threshold: float = 0.5):
    """
    Critical fraction fc: the removed-node fraction at which `curve` first
    falls to `threshold`.

    `curve` is any normalized quantity (giant-component size as a fraction of
    N, or giant diameter as a fraction of its original value). Note the attack
    simulations remove *nodes*, so fc is a fraction of NODES removed. The
    crossing is linearly interpolated between the two surrounding checkpoints.
    Returns fc in [0, 1], or None if the threshold is never met in range.
    """
    x = np.asarray(removed_fracs, dtype=float)
    y = np.asarray(curve, dtype=float)
    # Diameter is only sampled every few checkpoints; drop the NaN gaps so the
    # crossing is interpolated between the two nearest measured points.
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size == 0:
        return None
    below = np.where(y <= threshold)[0]
    if below.size == 0:
        return None
    i = below[0]
    if i == 0:
        return float(x[0])
    x0, x1 = x[i - 1], x[i]
    y0, y1 = y[i - 1], y[i]
    if y0 == y1:
        return float(x1)
    # Fraction of the way from (x0, y0) to (x1, y1) where y == threshold.
    t = (y0 - threshold) / (y0 - y1)
    return float(x0 + t * (x1 - x0))


def _fmt_fc(fc):
    return "not reached" if fc is None else f"{fc:.3f}  ({fc * 100:5.1f}%)"


def report_critical_fractions(random_result, targeted_result, n: int):
    """
    Print fc for each attack type under several "destroyed" definitions.

    Attack simulations remove nodes, so all fc values are fractions of NODES
    removed. Three destruction criteria are reported side by side:
      - giant size <= 1% of N   (effectively gone)
      - giant size <= 50% of N  (lost half its connected core)
      - giant diameter <= 50% of its original value
    """
    attacks = [
        ("Random failure ", random_result),
        ("Targeted attack", targeted_result),
    ]

    print("\n=== Critical fraction fc, several definitions (N = %d nodes) ===" % n)
    print("Attacks remove NODES, so fc = fraction of nodes removed.")
    if USE_APPROX_DIAMETER and TRACK_DIAMETER:
        print(f"Diameter = approximate 2-sweep lower bound, sampled every "
              f"{DIAMETER_STEP} removals.\n")
    else:
        print()

    header = f"{'Attack':<17}{'giant<=1% N':>16}{'giant<=50% N':>16}{'diam<=50%':>16}"
    print(header)
    print("-" * len(header))
    for name, res in attacks:
        fc_size_1 = critical_fraction(res.removed_fracs, res.giant_fracs, 0.01)
        fc_size_50 = critical_fraction(res.removed_fracs, res.giant_fracs, 0.50)
        if res.diam_fracs is None:
            fc_diam = None
            diam_str = "  (not tracked)"
        else:
            fc_diam = critical_fraction(res.removed_fracs, res.diam_fracs, 0.50)
            diam_str = _fmt_fc(fc_diam)
        print(
            f"{name:<17}{_fmt_fc(fc_size_1):>16}{_fmt_fc(fc_size_50):>16}{diam_str:>16}"
        )


def plot_robustness(random_result, targeted_result, path: str = "figures/robustness.png"):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(random_result.removed_fracs, random_result.giant_fracs,
            label="Random failure (avg of 10 trials)", color="steelblue")
    ax.plot(targeted_result.removed_fracs, targeted_result.giant_fracs,
            label="Targeted attack (remove highest-degree first)", color="firebrick")
    ax.set_xlabel("Fraction of nodes removed")
    ax.set_ylabel("Giant component size (fraction of original N)")
    ax.set_title("Network robustness: random failure vs. targeted attack")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    G = load_graph()

    print("=== Assortativity ===")
    assort = assortativity_report(G)
    for k, v in assort.items():
        print(f"{k}: {v:.4f}")

    targeted_params = dict(
        checkpoint_step=CHECKPOINT_STEP, max_fraction=MAX_FRACTION,
        track_diameter=TRACK_DIAMETER, diameter_step=DIAMETER_STEP,
        approximate_diameter=USE_APPROX_DIAMETER, seed=SEED,
    )
    print("\nRunning targeted attack simulation...")
    targeted_result = cached_percolation(
        "targeted_attack", G,
        lambda: targeted_attack(G, **targeted_params),
        **targeted_params,
    )

    random_params = dict(
        checkpoint_step=CHECKPOINT_STEP, max_fraction=MAX_FRACTION,
        n_trials=N_TRIALS, seed=SEED, track_diameter=TRACK_DIAMETER,
        diameter_step=DIAMETER_STEP, approximate_diameter=USE_APPROX_DIAMETER,
    )
    print("Running random failure simulation (10 trials)...")
    random_result = cached_percolation(
        "random_failure", G,
        lambda: random_failure(G, **random_params),
        **random_params,
    )

    
    print("Running fc detection")
    report_critical_fractions(random_result, targeted_result, G.number_of_nodes())

    print("PLotting robustness")
    plot_robustness(random_result, targeted_result)
