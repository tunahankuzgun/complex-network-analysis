# Changelog — Assistant

Code I added or changed. Hand-tuning and follow-up edits made in the working
tree are recorded separately in `CHANGELOG-user.md`.

## 2026-12-12

### Added — `src/phase5_centrality.py`

Kamada-Kawai centrality-layout visualisations:

- Added `numpy`, `matplotlib.patches`, and `matplotlib.lines.Line2D` imports.
- Added display constants `GENRE_COLORS`, `GENRE_MARKERS`, `CENTRALITY_CMAP`,
  and `DPI` (palette matched to phase4b/phase6).
- `_giant_component()`: restrict the layout to the connected giant component,
  which Kamada-Kawai requires.
- `_size_scaler()`: robust 2nd-98th percentile + gamma scaling for skewed
  centralities; returns a reusable scaler for size legends.
- `_centrality_values()`: map centrality values from the scores DataFrame onto
  the layout nodes.
- `plot_centrality_layout()`: node colour = centrality, node size =
  centrality, genre encoded as node outline (`genre_mode="outline"`) or marker
  shape (`genre_mode="shape"`); includes a centrality colorbar and genre legend.
- `plot_genre_centrality_layout()`: alternative encoding with node colour =
  genre and node size = centrality, plus a centrality size legend.
- `__main__` wiring: one shared Kamada-Kawai layout, per-metric plots, a shape
  example, and a genre-colour example.

### Fixed — `src/phase5_centrality.py` (Kamada-Kawai ring)

- Added `_kamada_kawai_pos()`: copies the graph and clips every edge `distance`
  to a small positive floor (`eps=1e-3`) before running KK. A handful of
  exact-duplicate songs have `distance == 0`; NetworkX builds the KK cost from
  `1 / shortest_path_length`, so a zero-length path between distinct nodes
  divides by zero and the optimiser never leaves its circular initialisation
  (the layout came out as a perfect unit ring). Routed the layout call sites
  through this helper. (The call sites are currently reverted/commented out in
  the working tree — see `CHANGELOG-user.md`.)

### Added — `src/phase5_centrality.py` (genre comparison, seaborn)

- Added `import seaborn as sns`.
- `_skew_transform()`: symlog-compresses a centrality that spans many orders of
  magnitude (betweenness, eigenvector, closeness) **before** plotting, so
  seaborn's violin KDE is computed correctly and boxes do not collapse onto the
  axis.
- `_plot_centrality_by_genre()`: shared 2x3 grid driver (one panel per
  centrality, x = genre, `GENRE_COLORS` palette).
- `plot_centrality_by_genre_box()` and `plot_centrality_by_genre_violin()`:
  public wrappers for the box and violin grids.
- Wired both grids into `__main__`; outputs
  `figures/centrality_by_genre_box.png` and
  `figures/centrality_by_genre_violin.png`.

### Changed — `src/phase4b_visualize_network.py`

- Shrank markers at the two call sites (the `draw_on_ax()` defaults are
  fallback-only and were being overridden): `draw_network()` `node_scale`
  26 -> 16 and `node_min` 14 -> 9; `draw_layouts()` `node_scale` 13 -> 8 and
  `node_min` 8 -> 5.
- Added comments noting `node_size` is an area in points^2 and that the call
  sites override the function defaults.

### Added — `src/phase4_descriptive_stats.py` (ER graph comparison)

- `plot_er_graph_comparison()`: side-by-side node-link drawings of our network
  and an Erdős–Rényi `G(n, m)` graph with the same `n` and `m`; node colour =
  degree centrality on a shared `turbo` colour scale (single colorbar for both
  panels). Colour and node size both scale with degree centrality using the
  2nd–98th percentile (shared across panels), matching the phase-5 convention
  so the full turbo range is used. Wired into `__main__`; output
  `figures/er_graph_comparison.png`.
- `_robust_size_scaler()`: percentile-clipped, gamma-compressed mapping from
  centrality values to marker areas (gamma < 1 keeps low values visible).

### Added — `src/phase7_assortativity_robustness.py`

- `PercolationResult` namedtuple (`removed_fracs`, `giant_fracs`,
  `diam_fracs`).
- `TRACK_DIAMETER` switch; `_initial_diameter()` and `_checkpoint_stats()`.
- `targeted_attack()` / `random_failure()` gained `track_diameter` and now
  return a `PercolationResult` that also carries a giant-diameter curve
  (diameter as a fraction of the original).
- `critical_fraction()`, `_fmt_fc()`, and `report_critical_fractions()`:
  interpolate and print `fc` per attack type under several "destroyed"
  definitions (giant <= 1% of N, giant <= 50% of N, diameter <= 50%).
- `plot_robustness()` now reads namedtuple attributes; the critical-fraction
  report is wired into `__main__`.
- (Caching and the approximate/throttled diameter were added by the assistant in
  a later pass — see the later-session entry below.)

### Added — `src/phase6_community_detection.py`

- Imports: `numpy`, `scipy.optimize.linear_sum_assignment`,
  `adjusted_mutual_info_score`, `homogeneity_completeness_v_measure`.
- `merge_small_communities()`: fold communities of <= `min_size` nodes into the
  large community they share the most edge weight with; pool disconnected
  leftovers (isolates / tiny components) into one misc community.
- `evaluate_against_genre()`: returns a dict with NMI, AMI, ARI,
  homogeneity/completeness/V-measure, purity, normalized purity (vs the
  majority-class baseline), one-to-one Hungarian assignment accuracy, and
  FP/FN counts.
- `print_evaluation()`: pretty-prints the above.
- `plot_contingency_heatmap()`: row-normalised community x genre heatmap
  (`figures/community_genre_contingency.png`).
- `genre_confusion_matrix()` + `print_genre_confusion()`: map each community to
  its majority genre, build the 6x6 confusion matrix, and report per-genre
  precision/recall/F1/TP/FP/FN plus macro averages.
- `__main__`: detect -> merge -> assign -> evaluate -> confusion matrix ->
  heatmap -> comparison.

### Later session — Phase 7 performance, caching, and report

Follow-up work requested after the initial Phase 7 implementation.

#### Changed — `src/phase7_assortativity_robustness.py`

- Added pickle caching so the slow percolation simulations only run once:
  `CACHE_DIR = Path("data/cache")`, `FORCE_RECOMPUTE`, `_cache_path()`, and
  `cached_percolation()`. Cache keys include node/edge counts plus every
  simulation parameter, so a rebuilt graph or a changed setting invalidates the
  cache automatically. Cached payloads are plain dicts, rebuilt into
  `PercolationResult`, so they do not depend on the module being importable
  under the same name.
- Added `--force` to bypass the cache and recompute.
- Added an approximate, throttled diameter: `USE_APPROX_DIAMETER = True`,
  `DIAMETER_STEP = 100`, and `_diameter_value()` (2-sweep lower bound via
  `nx.approximation.diameter`); extended `_initial_diameter()` and
  `_checkpoint_stats()` to use them. Diameter is sampled every 100 removals
  while giant-component size is still recorded at every checkpoint.
- Stored unsampled diameter checkpoints as `NaN` and taught
  `critical_fraction()` to ignore non-finite points.
  `random_failure()` now averages only the sampled columns (finite mask) so the
  NaN padding does not trigger NumPy's "mean of empty slice".
- Promoted simulation settings to module constants (`CHECKPOINT_STEP`,
  `MAX_FRACTION`, `N_TRIALS`, `SEED`) and refactored `__main__` to pass one
  parameter dict to both the computation and the cache key.
- Result: the full Phase 7 run dropped from tens of minutes to about 6 seconds;
  reruns are instant.

#### Changed — `README.md`

- Documented the Phase 7 cache, `--force`, and the
  `TRACK_DIAMETER` / `USE_APPROX_DIAMETER` / `DIAMETER_STEP` switches.

#### Changed — `.gitignore`

- Ignore `data/cache/` (a regenerable simulation cache).

#### Added — `report.tex`

- Full project report in LaTeX: abstract, data and methodology, network
  structure, centrality, communities, assortativity/robustness, k-sensitivity,
  discussion, limitations, reproducibility manifest, and an appendix of terminal
  outputs.
- Embeds 16 figures from `figures/` and 17 tables derived from the `data/` CSVs,
  plus a `thebibliography` block.

#### Regenerated — figures

- Rebuilt the centrality plots that can be produced from the existing
  `data/centrality_scores.csv`: `centrality_histograms.png`,
  `centrality_vs_popularity.png`, `closeness_centrality_vs_popularity.png`,
  `centrality_correlation_pearson.png`, and
  `centrality_correlation_spearman.png`.
- Rebuilt `robustness.png` by running the updated Phase 7 script.

#### Generated — `data/cache/`

- `data/cache/targeted_attack_*.pkl`
- `data/cache/random_failure_*.pkl`

## 2026-12-09

### Added — `src/phase4_descriptive_stats.py`

- `degree_distribution_fit()` (implementation proposed here and applied to the
  file): fits a discrete power law with KS-selected `xmin`, compares it with an
  exponential via a log-likelihood-ratio test, writes a CCDF figure, and returns
  a stats dict.
- `print_degree_fit_report()`: prints the fit statistics plus a plain-language
  explanation of the result (alpha regime, tail size, LR sign/significance,
  degree cap from the mutual kNN construction, and the peaked/bounded degree
  support).
- Wired both into `__main__`; results saved to `data/degree_fit_results.csv`.

### Changed — `src/phase4b_visualize_network.py`

Improved node/edge visibility and output resolution:

- Added `DPI = 300`, `EDGE_CMAP = plt.cm.magma_r`, `EDGE_VMIN_PCT = 2`, and
  `EDGE_VMAX_PCT = 98`.
- `draw_on_ax()`: added `node_min` and `edge_width` arguments; node size is now
  `node_min + node_scale * degree`; node alpha raised to 0.95 with thin white
  outlines; larger title font.
- Edge colour normalisation now clips to the 2nd-98th percentile instead of raw
  min/max, so the bulk of similarities spans the `magma_r` range instead of
  collapsing into its pale end; edge alpha raised to 0.85.
- `draw_network()`: reduced the in-session 64x64 canvas to 18x18 inches, added
  proper colorbar fraction/label, larger legend fonts, output at `DPI`.
- `draw_layouts()`: reduced the in-session 64x64 canvas to 20x20 inches, fixed
  colorbar layout, larger legend/suptitle fonts, output at `DPI`.

### Fixed — `src/phase5_centrality.py`

- Guarded `sys.stdout.reconfigure(...)` with
  `hasattr(sys.stdout, "reconfigure")` so Spyder's `TTYOutStream` no longer
  raises `AttributeError: 'TTYOutStream' object has no attribute 'reconfigure'`.

## Notes

- `requirements.txt` was not modified; the fit functions require the `powerlaw`
  package to be installed.
- `CENTRALITY_CMAP` was originally `viridis`; it was later changed to `turbo`
  by hand (see `CHANGELOG-user.md`).
