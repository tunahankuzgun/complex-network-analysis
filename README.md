# Does Sound Define Genre? A Song-Similarity Network of Spotify Tracks

Complex Network Analysis course project. We model 2,500 Spotify songs as a
network in which **songs are nodes and two songs are linked when they sound
alike**, then study how this "sonic landscape" relates to human-assigned genres,
to popularity, and to a random network of the same size.

## Research questions

- **RQ1:** Do songs that sound alike form communities, and do those communities
  match human-assigned genres?
- **RQ2:** Is being a "typical-sounding" song (central in the network) related
  to popularity?
- **RQ3:** How does the structure of the song network differ from a random
  network of the same size, and how resilient is it: does its connectivity
  depend on a few hub songs?

## Data

[TidyTuesday Spotify Songs dataset](https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-01-21/readme.md),
collected with the [`spotifyr`](https://www.rcharlie.com/spotifyr/) package
(`data/spotify_songs.csv`; data dictionary in `data/readme.md`).

- 32,833 rows (one per song–playlist pair) → 28,356 unique tracks after cleaning
- 6 genres (EDM, latin, pop, r&b, rap, rock), 24 subgenres, 471 playlists
- A 2,500-track sample, stratified by genre (random seed 6), is used to build
  the network

## Method

Each song is a point in the space of 9 z-scored audio features (danceability,
energy, loudness, speechiness, acousticness, instrumentalness, liveness,
valence, tempo). Two songs are linked if each is among the other's 10 nearest
neighbours by Euclidean distance (mutual kNN, k = 10). Every edge stores a
similarity weight `1 / (1 + d)` and the distance `d`.

| Script | What it does |
|---|---|
| `src/phase1_load_and_clean.py` | Load the CSV, keep one row per track (its most common genre), select the 9 audio features |
| `src/phase2_sample.py` | Draw the 2,500-song sample, stratified by genre |
| `src/phase3_build_network.py` | Standardise the features and build the weighted mutual kNN graph |
| `src/phase4_descriptive_stats.py` | Basic statistics, degree-distribution fit (power law vs exponential), path lengths, small-world coefficient, Erdős–Rényi comparison |
| `src/phase4b_visualize_network.py` | Drawing of the whole network |
| `src/phase5_centrality.py` | Six centrality measures, their correlation with popularity (overall and per genre), genre comparisons, layouts coloured by centrality |
| `src/phase6_community_detection.py` | Louvain communities compared with genres (NMI, AMI, ARI, homogeneity, completeness, purity, confusion matrix) |
| `src/phase7_assortativity_robustness.py` | Degree and genre assortativity; random failure vs targeted attack; critical fractions |
| `src/phase8_k_sensitivity.py` | Basic statistics for k = 5, 8, 10, 12, 15 and community detection for k = 5, 10, 15 |

The reasoning behind each design choice is documented in the docstrings of
each script.

## Running it

Requires Python 3.10+. From the repository root:

```bash
pip install -r requirements.txt
python -m src.phase1_load_and_clean
python -m src.phase2_sample
python -m src.phase3_build_network
python -m src.phase4_descriptive_stats
python -m src.phase4b_visualize_network
python -m src.phase5_centrality
python -m src.phase6_community_detection
python -m src.phase7_assortativity_robustness
python -m src.phase8_k_sensitivity
```

The scripts import each other as `src.phaseN_...`, so they must be run as
modules (`-m`) from the repository root. Each script reads the previous step's
output from `data/`, writes its tables to `data/` and its figures to `figures/`.

Phase 1 only prints a summary; Phase 2 writes `data/sampled_tracks.csv` and
Phase 3 writes the graph to `data/song_network.gexf`. The slowest steps are the
betweenness centrality and the Kamada–Kawai layouts in Phase 5 and the attack
simulations in Phase 7, each taking a few minutes. Phase 7 caches its
simulation results in `data/cache/`; pass `--force` to recompute them.

## Outputs

**Tables (`data/`)**

| File | Contents |
|---|---|
| `sampled_tracks.csv` | The 2,500 sampled songs with their audio features |
| `song_network.gexf` | The network (also opens in Gephi) |
| `degree_fit_results.csv` | Power-law / exponential fit statistics |
| `centrality_scores.csv` | All six centralities and popularity for every song |
| `centrality_correlation_pearson.csv`, `centrality_correlation_spearman.csv` | Correlation matrices of centralities and popularity |
| `centrality_by_genre.csv` | Mean centrality and popularity per genre |
| `centrality_popularity_corr_by_genre.csv` | Centrality–popularity correlations within each genre |
| `community_assignments.csv` | Louvain community of every song |
| `k_comparison_stats.csv` | Basic statistics for each k |
| `k_community_summary.csv` | Communities, modularity, NMI and ARI for k = 5, 10, 15 |
| `within_community_stats.csv` | Size, density, clustering and genre mix of every large community |

**Figures (`figures/`)**

| Figure | What it shows |
|---|---|
| `network_overview.png` | The whole network; node colour = genre, edge colour = similarity |
| `degree_distribution_fit.png` | Degree CCDF with power-law and exponential fits |
| `er_comparison_metrics.png` | Clustering and path length vs an Erdős–Rényi graph |
| `er_degree_distribution.png` | Degree distribution vs Erdős–Rényi graphs |
| `er_graph_comparison.png` | Our network and an Erdős–Rényi graph side by side, coloured by degree |
| `centrality_histograms.png` | Distribution of every centrality |
| `centrality_vs_popularity.png` | Every centrality against popularity |
| `closeness_centrality_vs_popularity.png` | The centrality most correlated with popularity |
| `centrality_correlation_pearson.png`, `centrality_correlation_spearman.png` | Correlation heatmaps |
| `centrality_by_genre_box.png`, `centrality_by_genre_violin.png` | Centrality distributions per genre |
| `centrality_layout_<measure>.png` | The giant component coloured and sized by each centrality |
| `community_vs_genre.png` | Detected communities next to the true genres |
| `community_genre_contingency.png` | Community × genre heatmap |
| `robustness.png` | Giant-component size under random failure and targeted attack |
| `k_comparison_stats.png` | Basic statistics as a function of k |
| `k_community_networks.png` | Networks for k = 5, 10, 15 coloured by community |
| `within_community_stats.png` | Internal density of the largest communities |

## Main findings

- **Structure.** The network has 2,500 nodes and 7,229 edges; 97.4% of songs
  are in one giant component. Degree is capped at k = 10 by construction, so
  the network is not scale-free.
- **RQ1.** Songs that sound alike form strong communities (modularity 0.80),
  but these only weakly match genres (AMI 0.10, ARI 0.06, genre assortativity
  0.22). EDM and rap are recovered best; latin and pop worst.
- **RQ2.** None of the six centrality measures correlates with popularity
  above 0.10, overall or within any genre.
- **RQ3.** The network is a small world: about 130 times more clustered than an
  Erdős–Rényi graph of the same size, with paths only 1.7 times longer
  (σ ≈ 76), and it is assortative by degree (r = 0.40). Its giant component
  survives random removal until about 82% of songs are gone, but targeted
  removal of the highest-degree songs destroys it after 44%.
- These conclusions hold for every k between 5 and 15.
