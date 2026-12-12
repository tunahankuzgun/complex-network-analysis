"""
Phase 4 (addendum) - Network visualization.

Draws the song network with:
  - edges colored by similarity weight (darker/warmer = more alike)
  - a slightly more spread-out spring layout, so nodes sit less on top of
    each other
  - the same graph under four layouts, so the picture is not an artifact
    of one algorithm
"""

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

GENRE_COLORS = {
    "pop": "#e41a1c",
    "rap": "#377eb8",
    "rock": "#4daf4a",
    "latin": "#984ea3",
    "r&b": "#ff7f00",
    "edm": "#a65628",
}

SEED = 6
DPI = 300
EDGE_CMAP = plt.cm.magma_r
# Edge similarities are concentrated in a narrow band (p2-p98 ~ 0.30-0.65),
# so the raw min/max colour scale puts almost every edge in the pale end of
# magma_r. Clip the scale to these percentiles so the colours actually differ.
EDGE_VMIN_PCT = 2
EDGE_VMAX_PCT = 98


def load_graph(path: str = "data/song_network.gexf") -> nx.Graph:
    return nx.read_gexf(path)


def giant_component(G: nx.Graph) -> nx.Graph:
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()


def edge_weights(G: nx.Graph) -> np.ndarray:
    return np.array([float(data.get("weight", 0.0)) for _, _, data in G.edges(data=True)])


def draw_on_ax(
    G: nx.Graph,
    pos,
    ax,
    title: str,
    node_scale: float = 1.5,
    node_min: float = 10.0,
    edge_width: float = 1.2,
):
    weights = edge_weights(G)
    degrees = dict(G.degree())
    # node_min/node_scale are fallback defaults only: draw_network and
    # draw_layouts pass their own values, which override these. node_size is an
    # area in points^2, so halving it shrinks the radius by ~sqrt(1/2).
    node_sizes = [node_min + node_scale * degrees[n] for n in G.nodes()]
    node_colors = [GENRE_COLORS.get(G.nodes[n].get("playlist_genre"), "grey") for n in G.nodes()]

    # Clip the colour range to the percentile band so the bulk of the edges
    # uses the full magma_r range instead of hugging its pale end. The few
    # extreme edges saturate at the two ends.
    
    vmin = float(np.percentile(weights, EDGE_VMIN_PCT)) if weights.size else 0.0
    vmax = float(np.percentile(weights, EDGE_VMAX_PCT)) if weights.size else 1.0

    collection = nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color=weights,
        edge_cmap=EDGE_CMAP,
        edge_vmin=vmin,
        edge_vmax=vmax,
        alpha=0.85,
        width=edge_width,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.95,
        linewidths=0.4,
        edgecolors="white",
    )
    ax.set_title(title, fontsize=18)
    ax.axis("off")
    return collection


def layout_positions(G: nx.Graph) -> dict:
    """
    Four layouts. Kamada–Kawai and spectral want a connected graph, so this
    is meant to be called on the giant component.
    """
    return {
        "Spring (spread)": nx.spring_layout(G, seed=SEED, k=0.62, iterations=70),
        "Kamada–Kawai": nx.kamada_kawai_layout(G),
        "Spectral": nx.spectral_layout(G),
        "Circular": nx.circular_layout(G),
    }


def draw_network(G: nx.Graph, path: str = "figures/network_overview.png"):
    # Kamada-Kawai gives a readable global layout for the full graph.
    pos = nx.kamada_kawai_layout(G)

    fig, ax = plt.subplots(figsize=(18, 18))
    collection = draw_on_ax(
        G,
        pos,
        ax,
        f"Song similarity network (n={G.number_of_nodes()}, m={G.number_of_edges()})\n"
        "node size = degree, node color = genre, edge color = similarity",
        # NOTE: node_size is in points^2 (area) and is degree-scaled here, so
        # shrink these two numbers (not the defaults in draw_on_ax) to resize.
        node_scale=16.0,
        node_min=9.0,
        edge_width=1.5,
    )
    legend_handles = [mpatches.Patch(color=c, label=g) for g, c in GENRE_COLORS.items()]
    ax.legend(
        handles=legend_handles, title="Genre", loc="upper right",
        fontsize=14, title_fontsize=15,
    )
    if collection is not None:
        cbar = fig.colorbar(collection, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Edge similarity (2nd-98th pct.)", fontsize=14)
        cbar.ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    print(f"Saved {path}")


def draw_layouts(G: nx.Graph, path: str = "figures/layout_comparison.png"):
    giant = giant_component(G)
    positions = layout_positions(giant)

    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    collections = []
    for ax, (name, pos) in zip(axes.ravel(), positions.items()):
        collections.append(
            draw_on_ax(giant, pos, ax, name, node_scale=8.0, node_min=5.0, edge_width=1.1)
        )

    legend_handles = [mpatches.Patch(color=c, label=g) for g, c in GENRE_COLORS.items()]
    fig.legend(
        handles=legend_handles, title="Genre", loc="upper right",
        fontsize=14, title_fontsize=15,
    )
    fig.suptitle(
        f"Same giant component, four layouts (n={giant.number_of_nodes()})\n"
        "edge color = similarity weight",
        fontsize=20,
    )
    # One colorbar is enough; every panel uses the same weight range.
    if collections[0] is not None:
        cbar = fig.colorbar(
            collections[0], ax=axes.ravel().tolist(), fraction=0.025, pad=0.02
        )
        cbar.set_label("Edge similarity (2nd-98th pct.)", fontsize=14)
        cbar.ax.tick_params(labelsize=12)
    fig.subplots_adjust(top=0.94)
    fig.savefig(path, dpi=DPI)
    print(f"Saved {path}")


if __name__ == "__main__":
    G = load_graph()
    draw_network(G)
    # draw_layouts(G)
