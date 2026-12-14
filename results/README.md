# Results (camera-ready, after rebuttal)

All numbers are means over seeds 42–51 unless stated otherwise.

## Paper tables (`camera_ready/`)

| File | Content |
|------|---------|
| `table1_main.tex` | Table 1: main results at 1−α = 0.90 |
| `table_app_results_full.tex` | Appendix: full results at 1−α = 0.90, mean ± std |
| `table_app_runtime.tex` | Appendix: runtime per seed |
| `table_cp_matched_coverage.tex` | Rebuttal: comparison at matched coverage |
| `table_nongrid.tex` | Rebuttal: non-grid label graphs (triangular lattice, king graph) |
| `table_gaze_coverage_control.tex` | Rebuttal: GAZE coverage, driver-wise split vs. random re-splits |

## Paper figures (`camera_ready/final_figures/`)

`plot_ps_vs_conf*.pdf` (main figure), `plot_appendix_ps.pdf`, `plot_appendix_gaisl.pdf`,
`diag_fuzzy_score_3d*.pdf`, plus the scripts that drew the figure variants.

## Raw results

| Path | Content |
|------|---------|
| `camera_ready/{dataset}_{method}_results.json` / `.tex` | per dataset × method, all α, per-seed trials |
| `camera_ready/matched_coverage_{dataset}.json` | matched-coverage sweeps |
| `camera_ready/nongrid_results.json`, `_nongrid/` | non-grid experiments (per seed) |
| `camera_ready/gaze_coverage_control.json` | GAZE coverage control |
| `camera_ready/runtime_clean.json` | runtime measurements |
| `camera_ready/SCORES/{dataset}/{method}/seed_*.npz` | calibration scores (cal_scores, q_hat) |
| `runtime/SCORES/` | calibration scores of the runtime runs |

Datasets: `2d_bimodal`, `gaze`, `wine`, `runway`.
Methods: `lac`, `aps`, `oaps` (base), `*_hull` (post-hoc convex hull), `fuzzy_*` (SCCP closure, ours; SCCP (LAC/APS/O-APS) in the paper).
