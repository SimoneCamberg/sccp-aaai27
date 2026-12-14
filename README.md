# SCCP — Structure-Aware Conformal Prediction for Graph-Structured Label Spaces
## Code, results and visualisation for the AAAI 2027 paper (camera-ready)

Simone Camberg, Eyke Hüllermeier

**Paper (extended version with appendix):** [`paper/SCCP_AAAI2027_extended.pdf`](paper/SCCP_AAAI2027_extended.pdf)

## Goal of the paper

In many applications the labels of a classification task are not independent
categories but carry structure: driver gaze zones are neighbours in the cabin,
quality scores are ordered, and clothing fit and rating form a grid. A useful
uncertainty estimate for such tasks has to be **statistically valid** (cover the
true label with probability at least 1−α) and also **structurally coherent**: a
prediction set should be one contiguous region of the label space, without gaps.
Standard conformal prediction scores such as LAC or APS ignore the structure and
often return fragmented sets. Repairing them afterwards with a convex hull keeps
the sets contiguous, but breaks the calibration, so coverage and set size grow.

<p align="center"><img src="paper/fig1_graph_on_cabin.svg" alt="Driver gaze zones as a graph on the vehicle cabin" width="760"></p>

*Figure 1 of the paper: driver gaze zones v1–v8 as a label graph on the vehicle
cabin, with predicted probabilities. Set 1 and Set 2 are separate high-probability
regions, so their union is not convex; Set 3 also contains the labels in between
and is geodesically convex.*

The paper models the label space as a graph and asks for coverage validity,
geodesic convexity, nestedness and efficiency at the same time. It shows that
all threshold sets of a score are geodesically convex exactly when the score is
geodesically quasi-concave. It therefore calibrates the **geodesic quasi-concave
closure** of a base score (LAC, APS or O-APS), its smallest structurally coherent
majorant, computed by an iterative graph operator T; in the paper these methods
are called SCCP (LAC), SCCP (APS) and SCCP (O-APS). Its superlevel sets are the geodesic hulls of the
base score's superlevel sets, so calibrating the closure means *hulling before
calibration* within standard split conformal prediction. In the experiments the
SCCP sets stay close to nominal coverage and are always geodesically
convex, whereas hulling after calibration over-covers and inflates the sets.

This repository holds the **camera-ready state after the rebuttal**. All
commands are run from the repository root (scripts change into it themselves).

---

## Repository layout

```
sccp-aaai27/
├── README.md · requirements.txt
├── paper/
│   ├── SCCP_AAAI2027_extended.pdf     # extended version (main paper + appendix)
│   └── fig1_graph_on_cabin.svg        # Figure 1 (gaze graph on the vehicle cabin)
│
├── sccp/                              # core library
│   ├── graph_utils_source.py          # label graphs (grid, ordinal chain, gaze zones), geodesic hull
│   ├── non_conformity_scores_source.py# LAC, APS, fuzzy path scores
│   ├── oaps_score.py                  # O-APS (connected by construction)
│   ├── closure_scores.py              # SCCP: closure T of the base score (our method)
│   ├── datasets_source.py             # dataset loaders / generators
│   └── run_cp_all.py                  # CP core: calibration, prediction sets, metrics
│
├── scripts/
│   ├── 1_train/train_mlp_all.py               # train MLPs → nn_output/
│   ├── 2_experiments/
│   │   ├── run_camera_ready.py                # main results: 9 methods × 4 datasets × 7 α
│   │   ├── run_matched_coverage.py            # rebuttal: matched-coverage comparison
│   │   ├── run_nongrid.py                     # rebuttal: non-grid graphs (king, triangular)
│   │   ├── make_gaze_control.py               # rebuttal: GAZE coverage control
│   │   └── measure_runtime.py                 # runtime measurements
│   └── 3_tables_figures/
│       ├── make_cr_tables.py                  # LaTeX tables
│       ├── make_table1_v2.py                  # Table 1 variant
│       └── plot_camera_ready.py               # figures
│
├── visualisation/                     # interactive viewer of real prediction sets
│   ├── index.html                     # open in a browser (self-contained)
│   ├── export_examples.py             # regenerates examples.json + index.html
│   ├── template.html · examples.json
│   └── assets/gaze_cabin.jpg          # cabin background for the GAZE view
│
├── data/                              # WINE included; GAZE + RUNWAY not included (see data/*/README.md)
├── nn_output/                         # MLP outputs, 4 datasets × seeds 42–51 (GAZE: probabilities + labels only)
└── results/
    ├── README.md                      # which file belongs to which table / figure in the paper
    ├── camera_ready/                  # all camera-ready results, tables, figures
    └── runtime/                       # calibration scores of the runtime runs
```

---

## Visualisation

Open `visualisation/index.html` in any browser (no server needed). For each
dataset it shows six real test points (seed 42) and the prediction sets of the
base score, the base score with a post-hoc convex hull, and the SCCP
closure, for LAC / APS / OAPS and 1−α ∈ {0.80, 0.90, 0.95}, next to the
camera-ready results table. Regenerate with `python visualisation/export_examples.py`.

---

## Requirements

Python 3.11, then `pip install -r requirements.txt`.

---

## Reproducing the results

`nn_output/` already contains the trained MLP outputs, so step 1 is optional.

```bash
# 1  train MLP classifiers (optional; needs data/GAZE and data/RUNWAY)
python scripts/1_train/train_mlp_all.py

# 2  CP experiments → results/camera_ready/
python scripts/2_experiments/run_camera_ready.py        # resumable; --worker k --workers K
python scripts/2_experiments/run_matched_coverage.py
python scripts/2_experiments/run_nongrid.py
python scripts/2_experiments/make_gaze_control.py
python scripts/2_experiments/measure_runtime.py

# 3  tables and figures → results/camera_ready/
python scripts/3_tables_figures/make_cr_tables.py
python scripts/3_tables_figures/plot_camera_ready.py
```

Note: `make_cr_tables.py` also rewrites `table_app_runtime.tex` in an older,
shorter format; the version in the repository is the one used in the paper.

---

## Methods

| Key in code   | Paper name      | Description |
|---------------|-----------------|-------------|
| `lac`         | LAC             | Least Ambiguous Classifier (1−p(y)) |
| `aps`         | APS             | Adaptive Prediction Sets |
| `oaps`        | O-APS           | Greedy graph-expansion score (connected by construction) |
| `*_hull`      | + Hull          | Base score + post-hoc geodesic convex hull |
| `fuzzy_*`     | SCCP (·)        | Geodesic quasi-concave closure of the base score, calibrated directly (our method, `closure_scores.py`) |

O-APS (`oaps_score.py`) expands the prediction set greedily from the highest-probability
label along graph edges, always adding the highest-probability neighbour on the current
boundary.  The resulting sets are **connected by construction** — unlike post-hoc hull
repair, connectivity is intrinsic to the score.  O-APS does *not* guarantee geodesic
convexity (only connectivity).

To run a subset of methods or datasets:
```bash
python sccp/run_cp_all.py --methods lac aps fuzzy_aps --datasets gaze wine
```

---

## Datasets

| Dataset    | Classes | Graph type   | Source |
|------------|---------|--------------|--------|
| 2D Bimodal | 100     | 10×10 Grid   | Synthetic (generated on the fly) |
| GAZE       | 8       | Custom graph | `data/GAZE/` |
| Wine Quality | 6     | Ordinal path | `data/WINE/` |
| Runway     | 15      | 3×5 Flat Grid| `data/RUNWAY/` |

---

## Dataset Details

### 2D Bimodal (Synthetic)

**Input features**: 2 continuous features — noisy (σ=1.2) versions of the label's
grid coordinates (row, column).

**Label space**: 100 classes arranged on a **10×10 grid** (row ∈ {0,…,9},
col ∈ {0,…,9}).

**Generative process**: The true label is drawn from a bimodal distribution with
two modes at grid positions (3, 3) and (6, 7) with equal weight.  Within each mode,
the probability of label *n* is proportional to
$\exp(-0.8 \cdot d_\text{Manhattan}(\text{mode}, n))$.

**Graph**: `GridGraph(10, 10)` — 4-connected grid (up/down/left/right).
Geodesic convexity = bounding-box fill.

**Splits**: 50 % train / 25 % calib / 25 % test; n = 3 000 samples.

---

### GAZE (Driver Gaze Direction)

**Input features**: Calibrated eye-tracking signals from an in-vehicle
driving experiment (`data/GAZE/gazedataset.csv`).
Features have been extracted from images and pre-processed. Features are z-score normalised and contain information on head pose and eye landmarks in 2D; dimensionality = 80 features, 8 455 total samples.

**Label space**: 8 gaze zones:

| Class | Zone |
|-------|------|
| 0 | Right shoulder |
| 1 | Right mirror |
| 2 | Inner (rear-view) mirror |
| 3 | Left mirror |
| 4 | Left shoulder |
| 5 | Front / road |
| 6 | Center console |
| 7 | Speedometer |

**Labels** are derived deterministically from the first two principal axes
(quantile binning into a 3×3 grid, clipped to 8 zones).

**Graph**: `GazeGraph` — 8 nodes, 11 edges reflecting physical adjacency and
natural gaze transitions:

```
(0,1),(1,2),(1,6),(2,6),(2,5),(6,5),(7,6),(7,5),(4,5),(4,7),(3,4)
```

**Splits**: GroupShuffleSplit by participant group (4 groups); n ≤ 300.

---

### Wine Quality (UCI Red Wine)

**Input features**: 11 physicochemical properties from
`data/WINE/winequality-red.csv` (UCI ML Repository):
fixed acidity, volatile acidity, citric acid, residual sugar, chlorides,
free SO₂, total SO₂, density, pH, sulphates, alcohol.
Features are z-score normalised.

**Label space**: 6 ordinal quality classes (originally rated 3–8 by human
tasters, LabelEncoded to {0, 1, 2, 3, 4, 5}).

**Graph**: `OrdinalGraph(6)` — 1D path graph:
$0 - 1 - 2 - 3 - 4 - 5$.
Geodesic convexity = contiguous interval.

**Splits**: 50 % train / 25 % calib / 25 % test; n ≤ 300.

---

### Runway (RentTheRunway)

**Input features**: 5 user body-measurement features extracted from
`data/RUNWAY/renttherunway_final_data.json`:
height (inches), weight (lbs), age, clothing size, bust size.
Features are z-score normalised.

**Label space**: 15 classes = **3 fit levels × 5 rating levels**:

|           | Rating 2 | Rating 4 | Rating 6 | Rating 8 | Rating 10 |
|-----------|----------|----------|----------|----------|-----------|
| Small (0) | 0        | 1        | 2        | 3        | 4         |
| Fit   (1) | 5        | 6        | 7        | 8        | 9         |
| Large (2) | 10       | 11       | 12       | 13       | 14        |

**Graph**: `FlatGridGraph(3, 5)` — 4-connected 3-row × 5-column grid
(flat integer node IDs 0–14). Adjacency encodes that fit levels and ratings
are independently ordinal.

**Splits**: GroupShuffleSplit by user ID; n ≤ 3 000.

---

## Pre-generated outputs

`results/camera_ready/` contains the reference outputs of the paper; see
`results/README.md` for the mapping to tables and figures. Re-running the
pipeline overwrites them with numerically identical values (same seeds).
