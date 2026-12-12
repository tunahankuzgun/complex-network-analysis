"""
Phase 4 - Descriptive network statistics.

Characterizes the basic structure of the song-similarity network: size,
degree distribution, clustering, connectivity, and small-world-ness.

Note on isolates: songs with no mutual top-k match stay in the graph.
They're included in degree/clustering statistics (degree=0, clustering=0),
but excluded from metrics that require connectivity (average shortest path
length, diameter, small-world comparison). Those are computed on the giant
connected component only.
"""

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import powerlaw
import pandas as pd

FIGURES_DIR = "figures"


def load_graph(path: str = "data/song_network.gexf") -> nx.Graph:
    return nx.read_gexf(path)


def basic_stats(G: nx.Graph) -> dict:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    giant = G.subgraph(components[0]).copy()

    stats = {
        "n_nodes": n,
        "n_edges": m,
        "density": density,
        "n_components": len(components),
        "giant_component_size": len(components[0]),
        "giant_component_fraction": len(components[0]) / n,
        "average_clustering_full": nx.average_clustering(G),
        "transitivity_full": nx.transitivity(G),
    }
    return stats, giant

"""
def degree_distribution_plot(G: nx.Graph, path: str = f"{FIGURES_DIR}/degree_distribution.png"):
    degrees = [d for _, d in G.degree()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].hist(degrees, bins=range(0, max(degrees) + 2), color="steelblue", edgecolor="black")
    axes[0].set_xlabel("Degree")
    axes[0].set_ylabel("Number of songs")
    axes[0].set_title("Degree distribution")

    degree_counts = {}
    for d in degrees:
        degree_counts[d] = degree_counts.get(d, 0) + 1
    xs = sorted(d for d in degree_counts if d > 0)
    ys = [degree_counts[d] for d in xs]
    axes[1].scatter(xs, ys, color="firebrick")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Degree (log)")
    axes[1].set_ylabel("Count (log)")
    axes[1].set_title("Degree distribution (log-log)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

"""

def degree_distribution_fit(
    G: nx.Graph,
    path: str = f"{FIGURES_DIR}/degree_distribution_fit.png",
) -> dict:
    """
    Test whether the degree distribution is better described by a power law
    or an exponential, following Clauset, Shalizi & Newman (2009).

    - Degree-0 isolates are dropped: they are not part of the connectivity
      distribution and the power-law MLE requires k >= 1.
    - The discrete power law's xmin is chosen by KS minimisation.
    - The two models are compared with a log-likelihood-ratio (Vuong) test.

    R = logL(power law) - logL(exponential):
      R > 0 -> power law wins, R < 0 -> exponential wins.
      p < 0.05 -> the winner is statistically significant.
    """
    degrees = np.array([d for _, d in G.degree() if d > 0])

    fit = powerlaw.Fit(degrees, discrete=True, verbose=False)
    R, p = fit.distribution_compare("power_law", "exponential")

    result = {
        "n_positive_degree_nodes": int(degrees.size),
        "alpha": float(fit.alpha),
        "xmin": float(fit.xmin),
        "n_tail": int((degrees >= fit.xmin).sum()),
        "ks_distance": float(fit.sigma),
        "exponential_lambda": float(fit.exponential.parameter1),
        "loglik_ratio_R": float(R),
        "loglik_ratio_p": float(p),
        "preferred_model": "power_law" if R > 0 else "exponential",
    }

    # CCDF on log-log axes is the standard way to inspect a heavy tail.
    fig, ax = plt.subplots(figsize=(8, 5))
    fit.plot_ccdf(ax=ax, color="black", marker="o", linestyle="none", label="empirical")
    fit.power_law.plot_ccdf(
        ax=ax, color="firebrick", linestyle="--",
        label=f"power law (alpha={fit.alpha:.2f}, xmin={fit.xmin:g})",
    )
    fit.exponential.plot_ccdf(
        ax=ax, color="steelblue", linestyle="-",
        label=f"exponential (lambda={fit.exponential.parameter1:.3f})",
    )
    ax.set_xlabel("Degree k")
    ax.set_ylabel("P(K >= k)")
    ax.set_title("Degree distribution: power law vs exponential")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

    return result


def print_degree_fit_report(
    fit_stats: dict,
    G: nx.Graph = None,
    k_cap: int = 10,
) -> None:
    """
    Print the degree-distribution fit statistics plus a plain-language
    explanation of *why* they came out the way they did.

    Parameters
    ----------
    fit_stats : dict
        Output of degree_distribution_fit().
    G : nx.Graph, optional
        The graph itself. Only used to describe the observed degree support
        (range, mode, isolates). Skip it if you only have the stats dict.
    k_cap : int
        The k used to build the mutual kNN graph (phase3's K). Degree cannot
        exceed this value, which is the main reason a power-law/exponential
        fit is hard to interpret on this network.

    The commentary is deliberately descriptive, not a verdict: with a bounded
    degree distribution the likelihood-ratio test is weak evidence either way.
    """
    alpha = fit_stats["alpha"]
    xmin = fit_stats["xmin"]
    n_tail = fit_stats["n_tail"]
    n_used = fit_stats["n_positive_degree_nodes"]
    R = fit_stats["loglik_ratio_R"]
    p = fit_stats["loglik_ratio_p"]

    print("\n=== Degree-distribution fit: power law vs exponential ===")
    print(f"Positive-degree nodes used : {n_used}")
    print(f"Power-law alpha            : {alpha:.4f}")
    print(f"Power-law xmin             : {xmin:g}")
    print(f"Nodes in tail (k >= xmin)  : {n_tail}")
    print(f"KS distance                : {fit_stats['ks_distance']:.4f}")
    print(f"Exponential lambda         : {fit_stats['exponential_lambda']:.4f}")
    print(f"Log-likelihood ratio R     : {R:+.4f}")
    print(f"LR p-value                 : {p:.4f}")
    print(f"Preferred model            : {fit_stats['preferred_model']}")

    print("\n--- Why this result? ---")

    # 1. What the exponent itself means.
    if 2.0 <= alpha <= 3.0:
        print(
            f"* alpha = {alpha:.2f} sits in the 2-3 band often reported for\n"
            "  heavy-tailed real networks, where the mean is finite but the\n"
            "  variance may not be. Taken alone this looks power-law-ish."
        )
    elif alpha > 3.0:
        print(
            f"* alpha = {alpha:.2f} > 3: the fitted tail decays quickly, so it\n"
            "  behaves more like an exponential/lognormal than a classic\n"
            "  scale-free power law. A power law is not compelling here."
        )
    else:
        print(
            f"* alpha = {alpha:.2f} < 2: this is the infinite-variance regime,\n"
            "  which is unusual and often a sign of too few points or a\n"
            "  finite-size artifact rather than a real scale-free network."
        )

    # 2. How much data actually supports the tail fit.
    tail_fraction = n_tail / n_used if n_used else 0.0
    if n_tail < 50 or tail_fraction < 0.10:
        print(
            f"* Only {n_tail} of {n_used} nodes ({tail_fraction:.0%}) lie above\n"
            f"  xmin = {xmin:g}. The fit is driven by very few distinct degree\n"
            "  values, so alpha and the LR test are statistically fragile."
        )
    else:
        print(
            f"* {n_tail} of {n_used} nodes ({tail_fraction:.0%}) lie above\n"
            f"  xmin = {xmin:g}, so the tail has a workable sample size."
        )

    # 3. What the likelihood-ratio test says, and whether it is conclusive.
    if p < 0.05:
        winner = "power law" if R > 0 else "exponential"
        print(
            f"* p = {p:.4f} < 0.05, so the {winner} is significantly preferred\n"
            f"  (R = {R:+.3f}; sign gives the direction, p gives significance)."
        )
    else:
        print(
            f"* p = {p:.4f} >= 0.05, so the likelihood-ratio test cannot\n"
            "  separate the two models. The data are compatible with both;\n"
            "  do not claim one is the winner from this test alone."
        )

    # 4. Why the data look like this: bounded, peaked degree support.
    if G is not None:
        all_degrees = np.array([d for _, d in G.degree()])
        n_isolates = int((all_degrees == 0).sum())
        pos = all_degrees[all_degrees > 0]
        if pos.size:
            max_deg = int(pos.max())
            counts = np.bincount(pos)
            support = np.flatnonzero(counts)
            mode = int(np.argmax(counts))
            print(
                f"* Observed positive-degree support is {support.min()}-{max_deg}\n"
                f"  with mode {mode} and {n_isolates} isolates (degree 0)."
            )
            if max_deg <= k_cap:
                print(
                    f"* The graph is a mutual kNN graph, so degree cannot exceed\n"
                    f"  k = {k_cap} (max observed = {max_deg}). Both the power law\n"
                    "  and the exponential assume an unbounded, monotonically\n"
                    "  decaying tail. Here the distribution is truncated and\n"
                    "  peaked, so both models are structurally misspecified: the\n"
                    "  KS routine pushes xmin upward and compares only the last\n"
                    "  few degree values."
                )
            if mode > support.min():
                print(
                    f"* The histogram rises to a mode at k = {mode} and then falls.\n"
                    "  Exponential and power-law densities are both monotone\n"
                    "  decreasing, so this peaked shape is further evidence that\n"
                    "  neither is the true generating process."
                )

    print(
        "\nBottom line: treat the LR result as descriptive evidence only. On this\n"
        "network the degree is capped by construction, so a 'power law vs\n"
        "exponential' verdict is weak; report the bound and the peaked shape\n"
        "next to alpha, R and p rather than declaring a winner."
    )


"""
# 1. Prepare the degrees
degrees = [d for n, d in G.degree() if d > 0]

fit = pl.Fit(degrees, discrete=True)

# Compare Power Law vs. Log-Normal
R, p_value = fit.distribution_compare('power_law', 'lognormal')
print(f"R value: {round(R, 3)}, p value: {round(p_value, 3)}")

if R > 0 and p_value < 0.05:
    print("Power Law is a better fit.")
else:
    print("Log-Normal or Truncated Power Law is likely a better fit.")

# 2. Setup the Histogram data
# density=True is mandatory to compare with PDF lines
plt.figure(figsize=(10, 6))
count, bins, ignored = plt.hist(degrees, bins=50, density=True, 
                               alpha=0.4, color='gray', label='Empirical Degree')

# 3. Define the X-range for the lines
x = np.linspace(min(degrees), max(degrees), 200)

# 4. Plot Normal Distribution Line
mu, std = np.mean(degrees), np.std(degrees)
p_normal = norm.pdf(x, mu, std)
plt.plot(x, p_normal, 'r-', lw=2, label=f'Normal Dist (μ={mu:.1f})')

# 5. Plot Truncated Power Law Line
# We use xmin=min(degrees) so the line starts where your data starts
fit = pl.Fit(degrees, discrete=True, xmin=min(degrees))

# To match your histogram's density scale, we calculate the PDF manually 
# using the fitted parameters: alpha (scaling) and lambda (cutoff)
alpha = fit.truncated_power_law.alpha
lmbda = fit.truncated_power_law.parameter2

# Formula: P(k) ~ k^-alpha * exp(-lambda * k)
p_truncated = [k**(-alpha) * np.exp(-lmbda * k) for k in x]

# Normalize the truncated line to match the density scale of the plot
p_truncated = np.array(p_truncated) * (max(p_normal) / max(p_truncated)) 
plt.plot(x, p_truncated, 'b--', lw=2, label=f'Truncated PL (α={alpha:.1f})')

# 6. Formatting
plt.title("Degree Distribution Comparison: Infectious Dataset")
plt.xlabel("Degree")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(axis='y', alpha=0.3)

# If you want to see the "right-skew" better, you can uncomment these:
# plt.xscale('log')
# plt.yscale('log')
print(f"--- Fitted Parameters ---")
print(f"Truncated PL Alpha (scaling): {fit.truncated_power_law.alpha:.4f}")
print(f"Truncated PL Lambda (cutoff): {fit.truncated_power_law.parameter2:.4f}")
print(f"Normal Mean (mu): {mu:.4f}")
print(f"Normal Std Dev: {std:.4f}")


plt.show()

"""

def giant_component_path_stats(giant: nx.Graph) -> dict:
    avg_path_length = nx.average_shortest_path_length(giant, weight=None)
    diameter = nx.diameter(giant)
    avg_clustering = nx.average_clustering(giant)
    return {
        "giant_avg_path_length": avg_path_length,
        "giant_diameter": diameter,
        "giant_avg_clustering": avg_clustering,
    }


def small_world_comparison(giant: nx.Graph, n_random: int = 10) -> dict:
    """
    Compare the giant component against equivalent random graphs (same n,
    same number of edges) to compute the small-world coefficient sigma:

        sigma = (C / C_rand) / (L / L_rand)

    sigma >> 1 indicates small-world structure (high clustering relative to
    a random graph, without a correspondingly large increase in path length).

    Uses an Erdos-Renyi G(n, m) random graph with the same n and number of
    edges, averaged over n_random trials to get stable estimates of
    C_rand and L_rand. Only connected random graphs are used for L_rand
    (giant component of the random graph, like for our real network).
    """
    n = giant.number_of_nodes()
    m = giant.number_of_edges()

    C_rands, L_rands = [], []
    for seed in range(n_random):
        R = nx.gnm_random_graph(n, m, seed=seed)
        R_components = sorted(nx.connected_components(R), key=len, reverse=True)
        R_giant = R.subgraph(R_components[0]).copy()
        C_rands.append(nx.average_clustering(R))
        L_rands.append(nx.average_shortest_path_length(R_giant))

    C_rand = np.mean(C_rands)
    L_rand = np.mean(L_rands)

    C = nx.average_clustering(giant)
    L = nx.average_shortest_path_length(giant)

    sigma = (C / C_rand) / (L / L_rand)

    return {
        "C_real": C,
        "L_real": L,
        "C_random": C_rand,
        "L_random": L_rand,
        "sigma": sigma,
    }


def plot_er_metric_comparison(sw_stats: dict, path: str = f"{FIGURES_DIR}/er_comparison_metrics.png"):
    """Bar chart of clustering and path length against an Erdős–Rényi graph."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = ["Our network", "Erdős–Rényi"]
    colors = ["steelblue", "darkorange"]

    c_vals = [sw_stats["C_real"], sw_stats["C_random"]]
    l_vals = [sw_stats["L_real"], sw_stats["L_random"]]
    axes[0].bar(labels, c_vals, color=colors)
    axes[0].set_ylabel("Average clustering coefficient")
    axes[0].set_title("Clustering")
    for x, val in enumerate(c_vals):
        axes[0].text(x, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(labels, l_vals, color=colors)
    axes[1].set_ylabel("Average path length")
    axes[1].set_title("Path length")
    for x, val in enumerate(l_vals):
        axes[1].text(x, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(c_vals) * 1.18)
    axes[1].set_ylim(0, max(l_vals) * 1.18)

    fig.suptitle(
        f"Giant component vs Erdős–Rényi G(n, m)   |   small-world σ = {sw_stats['sigma']:.1f}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def plot_er_degree_overlay(
    G: nx.Graph, path: str = f"{FIGURES_DIR}/er_degree_distribution.png", n_random: int = 20, seed: int = 6
):
    """
    Overlay our degree distribution on Erdős–Rényi graphs with the same
    number of nodes and edges. The ER curve is the mean over n_random draws.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    real = np.bincount([d for _, d in G.degree()])

    er_counts = []
    max_deg = len(real) - 1
    for i in range(n_random):
        R = nx.gnm_random_graph(n, m, seed=seed + i)
        counts = np.bincount([d for _, d in R.degree()])
        max_deg = max(max_deg, len(counts) - 1)
        er_counts.append(counts)

    real = np.pad(real, (0, max_deg + 1 - len(real)))
    er_mat = np.vstack([np.pad(c, (0, max_deg + 1 - len(c))) for c in er_counts])
    er_mean = er_mat.mean(axis=0)

    xs = np.arange(max_deg + 1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(xs, real, color="steelblue", alpha=0.75, label="Our network")
    ax.plot(xs, er_mean, color="darkorange", marker="o", linewidth=2, label=f"Erdős–Rényi mean (n={n_random})")
    ax.set_xlabel("Degree")
    ax.set_ylabel("Number of songs")
    ax.set_title("Degree distribution: our network vs Erdős–Rényi G(n, m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def _robust_size_scaler(
    values, smin: float = 6.0, smax: float = 90.0, gamma: float = 0.5, pct=(2, 98)
):
    """
    Map degree centralities to marker areas, matching phase 5: clip to the
    2nd-98th percentile so a few hubs don't flatten everyone else, and use
    gamma < 1 so small values stay visible.
    """
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanpercentile(v, pct)

    def scale(x):
        x = np.asarray(x, dtype=float)
        if not np.isfinite(hi) or hi <= lo:
            return np.full_like(x, (smin + smax) / 2.0)
        t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        return smin + (smax - smin) * t**gamma

    return scale


def plot_er_graph_comparison(
    G: nx.Graph,
    path: str = f"{FIGURES_DIR}/er_graph_comparison.png",
    seed: int = 6,
):
    """
    Side-by-side node-link drawings of our network and an Erdős–Rényi G(n, m)
    graph with the same number of nodes and edges.

    Node colour = degree centrality on the ``turbo`` colour map, and node size
    = degree centrality too. Like phase 5, colour and size are scaled to the
    2nd-98th percentile (shared by both panels) so the full turbo range is used
    and a few hubs do not crush everything else to one colour.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    R = nx.gnm_random_graph(n, m, seed=seed)

    cent_real = nx.degree_centrality(G)
    cent_rand = nx.degree_centrality(R)

    # Shared, percentile-clipped scales so the two panels are comparable.
    combined = np.concatenate([list(cent_real.values()), list(cent_rand.values())])
    vmin, vmax = np.percentile(combined, [2, 98])
    if vmax <= vmin:
        vmin, vmax = float(combined.min()), float(combined.max())
    cmap = plt.cm.turbo
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    size_scale = _robust_size_scaler(combined, smin=1.5, smax=20.0, gamma=0.5)

    # Same layout parameters for a fair visual comparison.
    pos_real = nx.kamada_kawai_layout(G)
    pos_rand = nx.kamada_kawai_layout(R)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    panels = [
        (axes[0], G, cent_real, pos_real, f"Our song network\n(n={n}, m={m})"),
        (axes[1], R, cent_rand, pos_rand, f"Erdős–Rényi G(n, m)\n(n={n}, m={m})"),
    ]
    for ax, graph, cent, pos, title in panels:
        nx.draw_networkx_edges(
            graph, pos, ax=ax, edge_color="grey", width=0.3, alpha=0.45
        )
        nodes = list(graph.nodes())
        values = [cent[node] for node in nodes]
        nx.draw_networkx_nodes(
            graph, pos, ax=ax, nodelist=nodes,
            node_color=values,
            cmap=cmap, vmin=vmin, vmax=vmax,
            node_size=size_scale(values),
            linewidths=0, alpha=0.9,
        )
        ax.set_title(title, fontsize=16)
        ax.axis("off")

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_label("degree centrality (2nd-98th pct.)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        "Our network vs Erdős–Rényi: node colour & size = degree centrality (turbo)",
        fontsize=18,
    )
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    G = load_graph()
    # stats, giant = basic_stats(G)
    # print("=== Basic stats (full graph) ===")
    # for k, v in stats.items():
    #     print(f"{k}: {v}")

    # fit_stats = degree_distribution_fit(G)
    # print_degree_fit_report(fit_stats, G)
    # pd.DataFrame([fit_stats]).to_csv("data/degree_fit_results.csv", index=False)

    # print("\n=== Path-based stats (giant component only) ===")
    # path_stats = giant_component_path_stats(giant)
    # for k, v in path_stats.items():
    #     print(f"{k}: {v}")

    # print("\n=== Small-world comparison (giant component vs random graphs) ===")
    # sw_stats = small_world_comparison(giant)
    # for k, v in sw_stats.items():
    #     print(f"{k}: {v:.4f}")

    # plot_er_metric_comparison(sw_stats)
    # plot_er_degree_overlay(G)
    plot_er_graph_comparison(G)
