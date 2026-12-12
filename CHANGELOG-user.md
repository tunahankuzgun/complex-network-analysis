# Changelog — User

Changes I made in the working tree since the last commit
(`58df5aa feat: add new plots and rebuild the network`), excluding the
assistant's code (see `CHANGELOG-assistant.md`). Includes project/IDE setup and
regenerated outputs as well as code.

## 2026-12-12

### Pipeline / imports

- `src/phase2_sample.py`, `src/phase3_build_network.py`: switched to
  `import src.phase1_load_and_clean as clean_module`.
- `src/phase8_k_sensitivity.py`: switched to
  `import src.phase3_build_network as net`; community-network panels now use
  Kamada-Kawai instead of spring layout.

### `src/phase4_descriptive_stats.py`

- Commented out `degree_distribution_plot()` with a triple-quoted block (its
  `figures/degree_distribution.png` output was removed).
- Added a commented experimental degree-distribution comparison block:
  power-law vs log-normal comparison, a truncated power-law fit, and a normal
  reference curve (uses `pl.Fit`, `norm`, and manual PDF normalisation). The
  title still says "Infectious Dataset" and the block is inert.

### `src/phase4b_visualize_network.py`

- `draw_network()` now uses Kamada-Kawai for the full-graph overview.
- Tried to shrink the nodes by editing the `draw_on_ax()` defaults
  (`node_scale` / `node_min`). That had no effect because both callers pass
  explicit values; the real fix (clip the call-site sizes) was made by the
  assistant — see `CHANGELOG-assistant.md`.
- Commented out the `draw_layouts(G)` call in `__main__`.

### `src/phase5_centrality.py`

- Changed `CENTRALITY_CMAP` from `viridis` to `turbo`.
- Added progress `print()` statements inside `compute_centralities()`
  (e.g. "degree cent calcualted" ...).
- Reorganised `__main__`: the analytical/top-N/correlation section is commented
  out; the layout loop now uses `genre_mode="shape"`; the shape and
  genre-colour example calls are commented out; the `_kamada_kawai_pos()` call
  is commented out (falls back to default-weight KK).
- (The seaborn box/violin grid and the `_kamada_kawai_pos()` helper themselves
  are the assistant's code — see `CHANGELOG-assistant.md`.)

### `src/phase6_community_detection.py`

- `draw_comparison()` now uses Kamada-Kawai instead of spring layout.
- (The merge/small-community handling and the whole genre-agreement metric
  suite are the assistant's code — see `CHANGELOG-assistant.md`.)

### `src/phase7_assortativity_robustness.py`

- No user source edits. The pickle cache, `--force`, and the approximate,
  throttled diameter were implemented by the assistant in a later session; see
  `CHANGELOG-assistant.md`.
- The critical-fraction report itself was part of the earlier assistant pass.
  The updated script was run during the assistant's later session to produce
  the cached results; see `CHANGELOG-assistant.md`.

### Docs / project setup

- Added `.spyproject/` Spyder project/IDE configuration files.
- Created `CHANGELOG-assistant.md` and `CHANGELOG-user.md` to keep the
  assistant's code changes separate from the user's working-tree changes.

### Generated / removed artifacts

- Added `data/degree_fit_results.csv`; regenerated centrality and community
  CSVs and rebuilt `data/song_network.gexf`.
- Added `figures/centrality_by_genre_box.png`,
  `figures/centrality_by_genre_violin.png`, and
  `figures/community_genre_contingency.png` (outputs of the assistant's new
  plotting/evaluation code, generated when the scripts were run).
- Added `figures/centrality_layout_*.png` and
  `figures/degree_distribution_fit.png`.
- Removed stale `figures/degree_distribution.png` and
  `figures/layout_comparison.png`.
- Regenerated `network_overview.png`, `community_vs_genre.png`, and the
  k-sensitivity figures. The assistant's later pass rebuilt the centrality
  correlation/histogram/vs-popularity figures and `robustness.png`; see
  `CHANGELOG-assistant.md`.
