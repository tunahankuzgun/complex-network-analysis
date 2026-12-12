"""
Phase 5 - Centrality analysis.

Computes standard centrality measures to find:
  (a) which songs are most "central" in the similarity network, and what
      that means here (NOT popularity - centrality is purely structural)
  (b) whether structural centrality correlates with track_popularity (a
      real-world, non-network metric) - are "typical/generic-sounding"
      songs more popular, or are outliers?

Note on weights: edges carry two attributes, 'weight' (similarity, higher =
more alike) and 'distance' (euclidean distance, lower = more alike).
  - For path-based measures (betweenness, closeness), lower cost should
    mean "closer", so 'distance' is used as the edge cost.
  - For measures based on strength of connection (eigenvector, PageRank),
    higher should mean "more strongly connected", so 'weight' is used.
"""

import sys

import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Force UTF-8 console output when stdout is a normal TextIOWrapper. IDEs such
# as Spyder expose a TTYOutStream that has no reconfigure(), so guard it.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Same genre palette as phase4b/phase6, so every figure in the project matches.
GENRE_COLORS = {
    "pop": "#e41a1c",
    "rap": "#377eb8",
    "rock": "#4daf4a",
    "latin": "#984ea3",
    "r&b": "#ff7f00",
    "edm": "#a65628",
}

# Marker per genre, for the "shape = genre" encoding.
GENRE_MARKERS = {
    "pop": "o",
    "rap": "s",
    "rock": "^",
    "latin": "D",
    "r&b": "v",
    "edm": "P",
}

CENTRALITY_CMAP = plt.cm.turbo
DPI = 300


def load_graph(path: str = "data/song_network.gexf") -> nx.Graph:
    return nx.read_gexf(path)


def compute_centralities(G: nx.Graph) -> pd.DataFrame:
    degree_c = nx.degree_centrality(G)
    print("degree cent calcualted")
    strength = dict(G.degree(weight="weight"))  # weighted degree ("strength")
    print("strength calcualted")
    betweenness_c = nx.betweenness_centrality(G, weight="distance", normalized=True)
    print("betweennes cent calcualted")
    closeness_c = nx.closeness_centrality(G, distance="distance")
    print("closeness cent calcualted")
    eigenvector_c = nx.eigenvector_centrality(G, weight="weight", max_iter=1000)
    print("eigenvector calcualted")
    pagerank_c = nx.pagerank(G, weight="weight")
    print("pagerank calcualted")
    
    rows = []
    for n in G.nodes():
        data = G.nodes[n]
        rows.append(
            {
                "track_id": n,
                "track_name": data.get("track_name"),
                "track_artist": data.get("track_artist"),
                "playlist_genre": data.get("playlist_genre"),
                "track_popularity": float(data.get("track_popularity")),
                "degree_centrality": degree_c[n],
                "strength": strength[n],
                "betweenness_centrality": betweenness_c[n],
                "closeness_centrality": closeness_c[n],
                "eigenvector_centrality": eigenvector_c[n],
                "pagerank": pagerank_c[n],
            }
        )
    return pd.DataFrame(rows)


def print_top_n(df: pd.DataFrame, metric: str, n: int = 10):
    print(f"\n--- Top {n} by {metric} ---")
    top = df.sort_values(metric, ascending=False).head(n)
    for _, row in top.iterrows():
        print(
            f"{row[metric]:.4f}  {row['track_name']} - {row['track_artist']} "
            f"[{row['playlist_genre']}] (popularity={row['track_popularity']})"
        )


def correlation_with_popularity(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        pear_r, pear_p = pearsonr(df[metric], df["track_popularity"])
        spear_r, spear_p = spearmanr(df[metric], df["track_popularity"])
        rows.append(
            {
                "metric": metric,
                "pearson_r": pear_r,
                "pearson_p": pear_p,
                "spearman_r": spear_r,
                "spearman_p": spear_p,
            }
        )
    return pd.DataFrame(rows)


def plot_centrality_vs_popularity(df: pd.DataFrame, metric: str, path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df[metric], df["track_popularity"], alpha=0.35, s=15, color="teal")
    ax.set_xlabel(metric)
    ax.set_ylabel("track_popularity")
    ax.set_title(f"{metric} vs. track_popularity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def plot_all_centrality_figures(df: pd.DataFrame, metrics: list):
    """Histogram of every centrality, and each one against track_popularity."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes.ravel(), metrics):
        ax.hist(df[metric], bins=40, color="steelblue", edgecolor="white")
        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("Songs")
    fig.suptitle("Centrality distributions")
    fig.tight_layout()
    fig.savefig("figures/centrality_histograms.png", dpi=150)
    print("Saved figures/centrality_histograms.png")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes.ravel(), metrics):
        ax.scatter(df[metric], df["track_popularity"], alpha=0.3, s=10, color="teal")
        ax.set_xlabel(metric.replace("_", " "))
        ax.set_ylabel("track popularity")
    fig.suptitle("Every centrality vs track popularity")
    fig.tight_layout()
    fig.savefig("figures/centrality_vs_popularity.png", dpi=150)
    print("Saved figures/centrality_vs_popularity.png")


def _skew_transform(values):
    """
    Symlog-compress a centrality that spans many orders of magnitude.

    Betweenness and eigenvector centrality are extremely right-skewed (some
    songs sit at ~0, hubs sit orders of magnitude higher). Plotted raw, every
    box/violin collapses onto the axis. This returns (transformed_values,
    linthresh) where linthresh is the half-width of the linear region around
    zero, or (values, None) when the metric is already well-behaved.

    Symlog is monotonic, so it preserves the ordering we care about ("which
    genre scores higher") while making the spread visible. It is applied to the
    *data* (not just the axis) so seaborn's violin KDE is computed correctly.
    """
    v = np.asarray(values, dtype=float)
    pos = v[v > 0]
    if v.size == 0 or pos.size == 0:
        return v, None
    ratio = v.max() / pos.min()
    if ratio < 1e3:
        return v, None
    # A cluster of numerical near-zeros (eigenvector on disconnected pieces)
    # would blow up a pure log scale; anchor the linear region near the
    # smallest meaningful positive value instead.
    tiny = pos.min()
    linthresh = tiny if tiny >= 1e-12 else float(np.percentile(pos, 5))
    linthresh = max(linthresh, np.finfo(float).tiny)
    transformed = np.sign(v) * np.log10(1.0 + np.abs(v) / linthresh)
    return transformed, linthresh


def _plot_centrality_by_genre(df: pd.DataFrame, metrics: list, kind: str, path: str):
    """Shared driver for the by-genre box/violin grids."""
    genres = df["playlist_genre"]
    order = [g for g in GENRE_COLORS if g in set(genres)]
    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.3 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, metric in zip(axes, metrics):
        y, linthresh = _skew_transform(df[metric].values)
        common = dict(
            x=genres, y=y, order=order, hue=genres,
            palette=GENRE_COLORS, legend=False, ax=ax,
        )
        if kind == "box":
            sns.boxplot(**common, showfliers=False, width=0.65)
        else:
            sns.violinplot(**common, cut=0, inner="quart", linewidth=0.8)

        title = metric.replace("_", " ").title()
        ax.set_title(title + ("  (symlog)" if linthresh is not None else ""), fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel(metric.replace("_", " ") if linthresh is None else "symlog scale")
        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

    for ax in axes[len(metrics):]:
        ax.axis("off")

    fig.suptitle(f"Centrality by genre ({kind} plot)", fontsize=17)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def plot_centrality_by_genre_box(
    df: pd.DataFrame, metrics: list,
    path: str = "figures/centrality_by_genre_box.png",
):
    """One box per genre for every centrality (seaborn)."""
    _plot_centrality_by_genre(df, metrics, kind="box", path=path)


def plot_centrality_by_genre_violin(
    df: pd.DataFrame, metrics: list,
    path: str = "figures/centrality_by_genre_violin.png",
):
    """One violin per genre for every centrality (seaborn)."""
    _plot_centrality_by_genre(df, metrics, kind="violin", path=path)


def _giant_component(G: nx.Graph) -> nx.Graph:
    """Kamada-Kawai needs a connected graph, so drop isolates/small components."""
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def _kamada_kawai_pos(G: nx.Graph, eps: float = 1e-3) -> dict:
    """
    Kamada-Kawai positions using the edge 'distance' as the path length.

    Some songs are exact audio-feature duplicates, so a handful of edges have
    distance == 0. NetworkX builds the KK cost function from
    1 / shortest_path_length; a zero-length path between two distinct nodes
    divides by zero there, and the optimizer then never leaves its circular
    initialisation - the "layout" comes out as a perfect ring. Clipping every
    edge length to a small strictly-positive value avoids that.
    """
    H = G.copy()
    for _, _, data in H.edges(data=True):
        data["_layout_distance"] = max(float(data.get("distance", 1.0)), eps)
    return nx.kamada_kawai_layout(H, weight="_layout_distance")


def _size_scaler(values, smin: float = 12.0, smax: float = 220.0, gamma: float = 0.5, pct=(2, 98)):
    """
    Map skewed centralities to marker areas in a readable range.

    Percentile clipping stops a few hubs from flattening everything else, and
    gamma < 1 lifts the many small values so they are still visible. Returns a
    function so the same mapping can be reused for a size legend.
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


def _centrality_values(df: pd.DataFrame, giant: nx.Graph, metric: str):
    value_map = dict(zip(df["track_id"], df[metric]))
    nodes = list(giant.nodes())
    values = np.array([value_map.get(n, 0.0) for n in nodes], dtype=float)
    return nodes, np.nan_to_num(values, nan=0.0)


def plot_centrality_layout(
    df: pd.DataFrame,
    giant: nx.Graph,
    metric: str,
    pos: dict = None,
    genre_mode: str = "outline",
    path: str = None,
):
    """
    Kamada-Kawai layout with node colour = centrality.

    Genre is categorical and would fight the continuous colour scale, so it is
    encoded on a second channel:
      - genre_mode="outline" (default): genre = node border colour
      - genre_mode="shape":             genre = marker shape

    Node size is also driven by the centrality (robustly scaled), so the most
    central nodes read as both dark and large.
    """
    if genre_mode not in ("outline", "shape"):
        raise ValueError("genre_mode must be 'outline' or 'shape'")
    if pos is None:
        # pos = _kamada_kawai_pos(giant)
        pos = nx.kamada_kawai_layout(giant)
    if path is None:
        path = f"figures/centrality_layout_{metric}.png"

    nodes, cent = _centrality_values(df, giant, metric)
    sizes = _size_scaler(cent)(cent)

    vmin, vmax = np.percentile(cent, [2, 98])
    if vmax <= vmin:
        vmin, vmax = float(cent.min()), float(cent.max())
    if vmax <= vmin:
        vmax = vmin + 1e-12
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(16, 16))
    nx.draw_networkx_edges(giant, pos, ax=ax, edge_color="black", width=0.25, alpha=0.45)

    if genre_mode == "outline":
        genre_edge = [
            GENRE_COLORS.get(giant.nodes[n].get("playlist_genre"), "grey") for n in nodes
        ]
        nx.draw_networkx_nodes(
            giant, pos, ax=ax, nodelist=nodes,
            node_color=cent, cmap=CENTRALITY_CMAP, vmin=vmin, vmax=vmax,
            node_size=sizes, edgecolors=genre_edge, linewidths=1.2, alpha=0.95,
        )
        handles = [
            Line2D([], [], marker="o", linestyle="None", markersize=10,
                   markerfacecolor="lightgrey", markeredgecolor=c,
                   markeredgewidth=2.2, label=g)
            for g, c in GENRE_COLORS.items()
        ]
        legend_title = "Genre (node outline)"
    else:
        idx = {n: i for i, n in enumerate(nodes)}
        for genre, marker in GENRE_MARKERS.items():
            subset = [n for n in nodes if giant.nodes[n].get("playlist_genre") == genre]
            if not subset:
                continue
            keep = [idx[n] for n in subset]
            nx.draw_networkx_nodes(
                giant, pos, ax=ax, nodelist=subset,
                node_color=cent[keep], cmap=CENTRALITY_CMAP, vmin=vmin, vmax=vmax,
                node_size=sizes[keep], node_shape=marker, alpha=0.9,
                linewidths=0.4, edgecolors="white",
            )
        handles = [
            Line2D([], [], marker=m, linestyle="None", markersize=10,
                   markerfacecolor="lightgrey", markeredgecolor="grey", label=g)
            for g, m in GENRE_MARKERS.items()
        ]
        legend_title = "Genre (node shape)"

    ax.legend(handles=handles, title=legend_title, loc="best", fontsize=12, title_fontsize=13)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=CENTRALITY_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(f"{metric} (2nd-98th pct.)", fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    channel = "outline" if genre_mode == "outline" else "shape"
    ax.set_title(
        f"{metric.replace('_', ' ').title()} - Kamada-Kawai layout\n"
        f"colour = centrality, size = centrality, {channel} = genre",
        fontsize=18,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    print(f"Saved {path}")


def plot_genre_centrality_layout(
    df: pd.DataFrame,
    giant: nx.Graph,
    metric: str,
    pos: dict = None,
    path: str = None,
):
    """
    Alternative encoding: colour = genre, size = centrality.

    This is the most direct answer to "which genre are the central nodes?" -
    the biggest bubbles are the hubs and their colour names the genre.
    """
    if pos is None:
        # pos = _kamada_kawai_pos(giant)
        pos = nx.kamada_kawai_layout(giant)

    if path is None:
        path = f"figures/centrality_layout_genre_{metric}.png"

    nodes, cent = _centrality_values(df, giant, metric)
    scale = _size_scaler(cent)
    sizes = scale(cent)
    genre_face = [GENRE_COLORS.get(giant.nodes[n].get("playlist_genre"), "grey") for n in nodes]

    fig, ax = plt.subplots(figsize=(16, 16))
    nx.draw_networkx_edges(giant, pos, ax=ax, edge_color="black", width=0.25, alpha=0.45)
    nx.draw_networkx_nodes(
        giant, pos, ax=ax, nodelist=nodes, node_color=genre_face,
        node_size=sizes, alpha=0.9, linewidths=0.3, edgecolors="grey",
    )

    genre_handles = [mpatches.Patch(color=c, label=g) for g, c in GENRE_COLORS.items()]
    genre_legend = ax.legend(
        handles=genre_handles, title="Genre", loc="upper right",
        fontsize=12, title_fontsize=13,
    )
    ax.add_artist(genre_legend)

    positive = cent[cent > 0]
    ref = np.percentile(positive, [50, 90, 99]) if positive.size else np.array([0.0])
    size_handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor="#777777",
               markeredgecolor="none", markersize=np.sqrt(scale([v])[0]),
               label=f"{v:.3g}")
        for v in ref
    ]
    ax.legend(
        handles=size_handles, title=f"{metric} (size)", loc="lower right",
        fontsize=11, title_fontsize=12,
    )

    ax.set_title(
        f"{metric.replace('_', ' ').title()} - Kamada-Kawai layout\n"
        "colour = genre, size = centrality",
        fontsize=18,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    print(f"Saved {path}")


def _heatmap(matrix: pd.DataFrame, path: str, title: str):
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace("_", "\n") for c in matrix.columns]
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.columns)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def correlation_tables(df: pd.DataFrame, metrics: list):
    """
    Numeric correlations among centralities and popularity, plus a
    genre breakdown (genre is a label, so it is a table of means and of
    within-genre correlations, not a column in the Pearson matrix).
    """
    cols = metrics + ["track_popularity"]
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")

    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")
    pearson.to_csv("data/centrality_correlation_pearson.csv")
    spearman.to_csv("data/centrality_correlation_spearman.csv")
    print("\n=== Pearson correlation (centralities + popularity) ===")
    print(pearson.round(3).to_string())
    print("\n=== Spearman correlation (centralities + popularity) ===")
    print(spearman.round(3).to_string())
    _heatmap(pearson, "figures/centrality_correlation_pearson.png", "Pearson correlation")
    _heatmap(spearman, "figures/centrality_correlation_spearman.png", "Spearman correlation")

    by_genre = df.groupby("playlist_genre")[cols].mean().sort_index()
    by_genre.to_csv("data/centrality_by_genre.csv")
    print("\n=== Mean centrality by genre ===")
    print(by_genre.round(4).to_string())

    # Within-genre correlation with popularity. Same question as the global
    # correlation, asked separately inside each genre.
    rows = []
    for genre, sub in df.groupby("playlist_genre"):
        row = {"playlist_genre": genre, "n": len(sub)}
        for metric in metrics:
            r, p = pearsonr(sub[metric], sub["track_popularity"])
            row[f"{metric}_r"] = r
            row[f"{metric}_p"] = p
        rows.append(row)
    genre_corr = pd.DataFrame(rows).sort_values("playlist_genre")
    genre_corr.to_csv("data/centrality_popularity_corr_by_genre.csv", index=False)
    print("\n=== Pearson r with track_popularity, by genre ===")
    r_cols = ["playlist_genre", "n"] + [c for c in genre_corr.columns if c.endswith("_r")]
    print(genre_corr[r_cols].round(3).to_string(index=False))


METRICS = [
    "degree_centrality",
    "strength",
    "betweenness_centrality",
    "closeness_centrality",
    "eigenvector_centrality",
    "pagerank",
]


if __name__ == "__main__":
    G = load_graph()
    df = compute_centralities(G)
    df.to_csv("data/centrality_scores.csv", index=False)
    """
    for metric in METRICS:
        print_top_n(df, metric, n=10)

    print("\n=== Correlation with track_popularity ===")
    corr_df = correlation_with_popularity(df, METRICS)
    print(corr_df.to_string(index=False))

    best_metric = corr_df.iloc[corr_df["pearson_r"].abs().idxmax()]["metric"]
    plot_centrality_vs_popularity(df, best_metric, f"figures/{best_metric}_vs_popularity.png")
    plot_all_centrality_figures(df, METRICS)
    """
    print("\n=== Kamada-Kawai centrality layouts ===")
    giant = _giant_component(G)
    # One layout, reused for every metric so the panels are comparable.
    # kk_pos = _kamada_kawai_pos(giant)
    kk_pos = nx.kamada_kawai_layout(giant)


    # Colour = centrality, outline = genre (recommended default).
    for metric in METRICS:
        print("plotting centalities")
        plot_centrality_layout(df, giant, metric, pos=kk_pos, genre_mode="shape")
        # plot_centrality_layout(df, giant, metric, pos=kk_pos, genre_mode="outline")

    # Which genre scores higher on each centrality? Box + violin grids.
    plot_centrality_by_genre_box(df, METRICS)
    plot_centrality_by_genre_violin(df, METRICS)

    """
    # Same idea with marker shape for genre, shown for one metric as an example.
    plot_centrality_layout(
        df, giant, "betweenness_centrality", pos=kk_pos, genre_mode="shape",
        path="figures/centrality_layout_shape_betweenness.png",
    )

    # Alternative: colour = genre, size = centrality (best for "which genre
    # are the central nodes?").
    plot_genre_centrality_layout(
        df, giant, "betweenness_centrality", pos=kk_pos,
        path="figures/centrality_layout_genre_betweenness.png",
    )
    """
    # correlation_tables(df, METRICS)
