"""
Phase 6 - Community detection.

Detects communities in the network purely from its structure (the
algorithm doesn't know genre labels), then checks how well those
communities line up with the real playlist_genre labels. If they align
well, audio-feature similarity alone recovers genre structure; if not,
that's evidence genres aren't purely defined by these 9 features.
"""

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from networkx.algorithms.community import louvain_communities, modularity
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
)

GENRE_COLORS = {
    "pop": "#e41a1c",
    "rap": "#377eb8",
    "rock": "#4daf4a",
    "latin": "#984ea3",
    "r&b": "#ff7f00",
    "edm": "#a65628",
}


def load_graph(path: str = "data/song_network.gexf") -> nx.Graph:
    return nx.read_gexf(path)


def detect_communities(G: nx.Graph, seed: int = 6):
    communities = louvain_communities(G, weight="weight", seed=seed)
    communities = sorted(communities, key=len, reverse=True)
    mod = modularity(G, communities, weight="weight")
    return communities, mod


def merge_small_communities(G: nx.Graph, communities, min_size: int = 3, weight: str = "weight"):
    """
    Fold communities of <= min_size nodes into a larger community.

    Small communities that sit inside the giant component are merged into the
    large community they share the most edge weight with (greedy but
    deterministic). Small disconnected pieces (isolated songs, tiny separate
    components) have no large neighbour to join, so they are pooled into one
    "misc" community instead of being left as meaningless singletons.

    Returns communities sorted largest-first. Their order defines the label
    ids, so the numbering is contiguous after merging.
    """
    comms = [set(c) for c in communities]
    big = [c for c in comms if len(c) > min_size]
    small = [c for c in comms if 0 < len(c) <= min_size]
    if not big:
        pooled = set().union(*comms) if comms else set()
        return [pooled] if pooled else []

    node_to_big = {}
    for idx, c in enumerate(big):
        for n in c:
            node_to_big[n] = idx

    leftovers = []
    for c in small:
        weight_to = {}
        for node in c:
            for nbr, edata in G[node].items():
                b = node_to_big.get(nbr)
                if b is not None:
                    weight_to[b] = weight_to.get(b, 0.0) + edata.get(weight, 1.0)
        if weight_to:
            best = max(weight_to, key=weight_to.get)
            big[best] |= c
            for n in c:  # let later small communities attach through these nodes
                node_to_big[n] = best
        else:
            leftovers.append(c)

    merged = list(big)
    if leftovers:
        merged.append(set().union(*leftovers))
    return sorted(merged, key=len, reverse=True)


def assign_labels(G: nx.Graph, communities) -> pd.DataFrame:
    node_to_community = {}
    for idx, comm in enumerate(communities):
        for node in comm:
            node_to_community[node] = idx

    rows = []
    for n in G.nodes():
        rows.append(
            {
                "track_id": n,
                "track_name": G.nodes[n].get("track_name"),
                "track_artist": G.nodes[n].get("track_artist"),
                "playlist_genre": G.nodes[n].get("playlist_genre"),
                "playlist_subgenre": G.nodes[n].get("playlist_subgenre"),
                "community": node_to_community[n],
            }
        )
    return pd.DataFrame(rows)


def evaluate_against_genre(df: pd.DataFrame) -> dict:
    """
    Compare structural communities (prediction) with true genres (labels).

    Communities and genres do NOT have to be a one-to-one match, so this
    reports several complementary views:

    Chance-corrected agreement (the honest headline numbers):
      - NMI  : mutual information, normalized to [0, 1]. 0 = independent.
      - AMI  : NMI corrected for chance.
      - ARI  : pairwise agreement corrected for chance. ~0 = random.
    Partition-shape scores:
      - homogeneity : each community contains a single genre.
      - completeness: each genre lives in a single community.
      - v_measure   : harmonic mean of the two.
    Label-recovery scores (the "confusion matrix / FP-FN" view):
      - purity              : sum over communities of the majority-genre
                              count / N. Equivalent to the accuracy of the
                              best many-to-one community->genre mapping.
      - assignment_accuracy : best ONE-to-one genre<->community matching
                              (Hungarian algorithm). Stricter than purity.
    Since FP = FN = N - correct, minimising false positives + false negatives
    is exactly maximising the correct count (i.e. purity or assignment
    accuracy). Both are reported with their FP/FN counts.
    """
    y_true = df["playlist_genre"]
    y_pred = df["community"]
    n = len(df)

    contingency = pd.crosstab(y_pred, y_true)

    nmi = normalized_mutual_info_score(y_true, y_pred)
    ami = adjusted_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(y_true, y_pred)

    # Many-to-one: give every community its own majority genre.
    correct_many = int(contingency.max(axis=1).sum())
    purity = correct_many / n

    # Chance-style baseline: always predict the most common genre. Normalized
    # purity rescales purity above that baseline to a 0-1 "lift" scale.
    majority_baseline = float(y_true.value_counts(normalize=True).max())
    if majority_baseline < 1.0:
        normalized_purity = (purity - majority_baseline) / (1.0 - majority_baseline)
    else:
        normalized_purity = 0.0

    # One-to-one: each genre may be claimed by at most one community.
    cost = contingency.values
    rows, cols = linear_sum_assignment(-cost)
    correct_one = int(cost[rows, cols].sum())
    assignment_accuracy = correct_one / n

    def fp_fn(correct):
        # Every wrong prediction is simultaneously a false positive for the
        # predicted genre and a false negative for the true genre.
        errors = n - correct
        return errors, errors  # (FP, FN)

    fp_many, fn_many = fp_fn(correct_many)
    fp_one, fn_one = fp_fn(correct_one)

    return {
        "nmi": nmi,
        "ami": ami,
        "ari": ari,
        "homogeneity": homogeneity,
        "completeness": completeness,
        "v_measure": v_measure,
        "purity": purity,
        "majority_baseline": majority_baseline,
        "normalized_purity": normalized_purity,
        "assignment_accuracy": assignment_accuracy,
        "n": n,
        "correct_many_to_one": correct_many,
        "correct_one_to_one": correct_one,
        "fp_many_to_one": fp_many,
        "fn_many_to_one": fn_many,
        "fp_one_to_one": fp_one,
        "fn_one_to_one": fn_one,
        "contingency": contingency,
    }


def print_evaluation(results: dict):
    """Pretty-print the metrics returned by evaluate_against_genre."""
    n = results["n"]
    print("\n=== Communities vs. genres: how well do they match? ===")
    print(f"Nodes (songs): {n}")
    print("\nChance-corrected agreement (0 = no better than random):")
    print(f"  NMI            : {results['nmi']:.4f}")
    print(f"  AMI (chance)   : {results['ami']:.4f}")
    print(f"  ARI (chance)   : {results['ari']:.4f}")
    print("\nPartition shape:")
    print(f"  Homogeneity    : {results['homogeneity']:.4f}  (communities are genre-pure)")
    print(f"  Completeness   : {results['completeness']:.4f}  (genres stay in one community)")
    print(f"  V-measure      : {results['v_measure']:.4f}")
    print("\nLabel recovery / confusion view (FP = FN = N - correct):")
    print(
        f"  Purity (many-to-one)       : {results['purity']:.4f}  "
        f"(FP={results['fp_many_to_one']}, FN={results['fn_many_to_one']})"
    )
    print(
        f"  Normalized purity          : {results['normalized_purity']:.4f}  "
        f"(vs. majority baseline {results['majority_baseline']:.4f})"
    )
    print(
        f"  Assignment acc. (one-to-one): {results['assignment_accuracy']:.4f}  "
        f"(FP={results['fp_one_to_one']}, FN={results['fn_one_to_one']})"
    )


def plot_contingency_heatmap(contingency: pd.DataFrame, path: str = "figures/community_genre_contingency.png"):
    """Row-normalized community x genre contingency matrix (the confusion matrix)."""
    row_totals = contingency.sum(axis=1)
    row_norm = contingency.div(row_totals, axis=0)

    fig_h = max(4.0, 0.32 * len(row_norm))
    fig, ax = plt.subplots(figsize=(8, fig_h))
    im = ax.imshow(row_norm.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(row_norm.columns)))
    ax.set_xticklabels(row_norm.columns)
    ax.set_yticks(range(len(row_norm.index)))
    ax.set_yticklabels(
        [f"C{c} (n={int(row_totals[c])})" for c in row_norm.index]
    )
    ax.set_xlabel("genre")
    ax.set_ylabel("community")
    ax.set_title("Community x genre contingency (row-normalized)")
    for i in range(row_norm.shape[0]):
        for j in range(row_norm.shape[1]):
            v = row_norm.values[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of community")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def draw_comparison(G: nx.Graph, df: pd.DataFrame, path: str = "figures/community_vs_genre.png"):
    pos = nx.kamada_kawai_layout(G)

    node_order = list(G.nodes())
    community_of = dict(zip(df["track_id"], df["community"]))
    genre_of = dict(zip(df["track_id"], df["playlist_genre"]))

    n_communities = df["community"].nunique()
    cmap = plt.get_cmap("tab20", n_communities)
    community_colors = [cmap(community_of[n]) for n in node_order]
    genre_colors = [GENRE_COLORS.get(genre_of[n], "grey") for n in node_order]

    fig, axes = plt.subplots(1, 2, figsize=(20, 11))

    nx.draw_networkx_edges(G, pos, ax=axes[0], alpha=0.4, width=0.2, edge_color="black")
    nx.draw_networkx_nodes(G, pos, ax=axes[0], node_size=20, node_color=community_colors, linewidths=0)
    axes[0].set_title(f"Detected communities (Louvain, {n_communities} communities)")
    axes[0].axis("off")

    nx.draw_networkx_edges(G, pos, ax=axes[1], alpha=0.4, width=0.2, edge_color="black")
    nx.draw_networkx_nodes(G, pos, ax=axes[1], node_size=20, node_color=genre_colors, linewidths=0)
    legend_handles = [mpatches.Patch(color=c, label=g) for g, c in GENRE_COLORS.items()]
    axes[1].legend(handles=legend_handles, title="Genre", loc="upper right")
    axes[1].set_title("True genre labels")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def genre_confusion_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse communities to genres and build a 6x6 confusion matrix.

    Each community is labelled with its majority genre (the optimal
    many-to-one mapping), then rows = true genre and columns = predicted
    genre. This is the multiclass confusion matrix you described; its
    off-diagonal cells are exactly the false positives / false negatives.
    """
    genres = sorted(df["playlist_genre"].unique())
    majority = df.groupby("community")["playlist_genre"].agg(
        lambda s: s.value_counts().idxmax()
    )
    predicted = df["community"].map(majority)
    cm = pd.crosstab(df["playlist_genre"], predicted)
    return cm.reindex(index=genres, columns=genres, fill_value=0)


def print_genre_confusion(cm: pd.DataFrame):
    """Print the 6x6 confusion matrix plus per-genre precision/recall and FP/FN."""
    print("\n=== Multiclass confusion matrix (rows=true, cols=predicted) ===")
    print("Predicted genre = majority genre of the song's community.")
    print(cm.to_string())

    values = cm.values
    tp = np.diag(values)
    fp = values.sum(axis=0) - tp  # predicted this, actually another
    fn = values.sum(axis=1) - tp  # actually this, predicted another
    total = values.sum()

    print("\nPer-genre view:")
    print(
        f"  {'genre':6s} {'precision':>9s} {'recall':>7s} {'F1':>7s} "
        f"{'TP':>5s} {'FP':>5s} {'FN':>5s}"
    )
    precisions, recalls, f1s = [], [], []
    for i, genre in enumerate(cm.index):
        col_total = values[:, i].sum()
        row_total = values[i, :].sum()
        precision = tp[i] / col_total if col_total else 0.0
        recall = tp[i] / row_total if row_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        print(
            f"  {genre:6s} {precision:9.3f} {recall:7.3f} {f1:7.3f} "
            f"{tp[i]:5d} {fp[i]:5d} {fn[i]:5d}"
        )
    print(
        f"  {'macro':6s} {np.mean(precisions):9.3f} {np.mean(recalls):7.3f} "
        f"{np.mean(f1s):7.3f}"
    )
    print(
        f"\n  Correct = {tp.sum()} / {total}  "
        f"(accuracy {tp.sum() / total:.4f});  total FP = {fp.sum()}, total FN = {fn.sum()}"
    )


if __name__ == "__main__":
    G = load_graph()
    communities, mod = detect_communities(G)
    print(f"Number of communities detected (before merging): {len(communities)}")
    print(f"Modularity (before merging): {mod:.4f}")
    print("Community sizes (before):", [len(c) for c in communities])

    # Fold the many tiny communities (isolates / tiny components) into their
    # best-connected neighbour, or a pooled "misc" group if disconnected.
    communities = merge_small_communities(G, communities, min_size=3)
    mod_merged = modularity(G, communities, weight="weight")
    print(f"\nNumber of communities after merging <=3-node ones: {len(communities)}")
    print(f"Modularity (after merging): {mod_merged:.4f}")
    print("Community sizes (after):", [len(c) for c in communities])

    df = assign_labels(G, communities)
    df.to_csv("data/community_assignments.csv", index=False)

    results = evaluate_against_genre(df)
    print_evaluation(results)

    confusion = genre_confusion_matrix(df)
    print_genre_confusion(confusion)

    print("\n=== Contingency table (rows=community, columns=genre) ===")
    print(results["contingency"])

    print("\n=== Dominant genre per community ===")
    for comm_id in sorted(df["community"].unique()):
        sub = df[df["community"] == comm_id]
        top_genre = sub["playlist_genre"].value_counts().idxmax()
        top_share = sub["playlist_genre"].value_counts(normalize=True).max()
        print(f"Community {comm_id} (n={len(sub)}): dominant genre = {top_genre} ({top_share:.1%})")

    plot_contingency_heatmap(results["contingency"])
    draw_comparison(G, df)
