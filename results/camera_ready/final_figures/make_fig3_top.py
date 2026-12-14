import numpy as np, subprocess
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["font.size"] = 9

n = 25
r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
# U-shaped ridge (horseshoe) opening towards high r: arms at c = cx +- a, base arc around (r0, cx)
cx, r0, a, top = 12.0, 8.0, 7.0, 22.0
def ridge_dist_and_s(rr, cc):
    # distance to horseshoe curve and arc-length position s (0 at base centre)
    dx = cc - cx
    if rr <= r0:                       # base semicircle (below r0)
        ang = np.arctan2(dx, r0 - rr)  # 0 at bottom centre
        d = abs(np.hypot(dx, r0 - rr) - a)
        s = a * abs(ang)
    else:                              # straight arms
        d = abs(abs(dx) - a) if rr <= top else np.hypot(abs(dx) - a, rr - top)
        s = a * np.pi / 2 + (min(rr, top) - r0)
    return d, s
D = np.zeros((n, n)); S = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        D[i, j], S[i, j] = ridge_dist_and_s(r[i, j], c[i, j])
p = np.exp(-D**2 / (2 * 2.5**2)) * np.exp(-0.06 * S)
p = p / p.sum()

def closure_grid(p):
    def pm(a, ax, rev):
        b = np.flip(a, ax) if rev else a
        b = np.maximum.accumulate(b, axis=ax)
        return np.flip(b, ax) if rev else b
    NW = pm(pm(p, 0, False), 1, False); SE = pm(pm(p, 0, True), 1, True)
    NE = pm(pm(p, 0, False), 1, True);  SW = pm(pm(p, 0, True), 1, False)
    return np.maximum(np.minimum(NW, SE), np.minimum(NE, SW))
ps = closure_grid(p)

# sanity checks
def local_maxima(q):
    cnt = 0
    for i in range(n):
        for j in range(n):
            nb = [q[x, y] for x, y in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0 <= x < n and 0 <= y < n]
            cnt += all(q[i, j] > v for v in nb)
    return cnt
def is_bbox(mask):
    rows, cols = np.where(mask)
    return mask[rows.min():rows.max()+1, cols.min():cols.max()+1].all()
tau = 0.45 * p.max()
print("local maxima of p:", local_maxima(p))
print("L_tau(p) convex (=box)?", is_bbox(p >= tau), " L_tau(p*) convex?", is_bbox(ps >= tau))
print("closure idempotent:", np.allclose(closure_grid(ps), ps), " p*>=p:", (ps >= p - 1e-15).all())
print("all levels of p* are boxes:", all(is_bbox(ps >= t) for t in np.unique(ps)))


# figure: top row only (3D surfaces)
blues = LinearSegmentedColormap.from_list("seq", ["#eaf2fc", "#9cc3f0", "#257de0", "#0b3d7a"])
INK = "#333333"
plt.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})
SC = 1e3
P, PS = p * SC, ps * SC
zmax = P.max() * 1.05
TICKS = [0, 12, 24]
fig = plt.figure(figsize=(7.0, 2.75))
titles = [r"Base membership $p(\cdot\,|\,x)$", r"Closure $m^\star$"]
zlabels = [r"$p(y|x)$ $(\times 10^{-3})$", r"$m^\star(y)$ $(\times 10^{-3})$"]
for k, q in enumerate([P, PS]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.plot_surface(c, r, q, cmap=blues, vmin=0, vmax=zmax, rstride=1, cstride=1,
                    linewidth=0.15, edgecolor="#5a7fa8", antialiased=True, rasterized=True)
    ax.set_zlim(0, zmax); ax.set_xlim(0, n - 1); ax.set_ylim(0, n - 1)
    ax.view_init(elev=30, azim=-58)
    ax.set_box_aspect((1, 1, 0.55), zoom=1.0)
    ax.set_xticks(TICKS); ax.set_yticks(TICKS); ax.set_zticks([0, 2, 4, 6])
    ax.tick_params(axis="both", pad=-2)
    ax.tick_params(axis="z", pad=0)
    ax.set_xlabel("column", labelpad=-6); ax.set_ylabel("row", labelpad=-1)
    ax.set_zlabel(zlabels[k], labelpad=-3)
    ax.set_title(titles[k], color=INK, pad=-6, fontsize=9)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((1, 1, 1, 0)); pane.set_edgecolor("#cccccc")
    ax.grid(False)
fig.subplots_adjust(left=0.02, right=0.95, top=0.93, bottom=0.04, wspace=0.12)
out = Path(__file__).resolve().parent; out.mkdir(parents=True, exist_ok=True)
svg = out / "diag_fuzzy_score_3d.svg"
fig.savefig(svg, dpi=300, bbox_inches="tight", pad_inches=0.03)
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(out / "diag_fuzzy_score_3d.pdf"), str(svg)], check=True)
subprocess.run(["rsvg-convert", "-f", "png", "-z", "2", "-o", str(Path(__file__).resolve().parent / "preview.png"), str(svg)], check=True)
svg.unlink()
print("saved")
