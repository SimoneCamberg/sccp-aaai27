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

# figure
blues = LinearSegmentedColormap.from_list("seq", ["#eaf2fc", "#9cc3f0", "#257de0", "#0b3d7a"])
ORANGE, INK = "#f47230", "#333333"
plt.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})
SC = 1e3                                   # display membership in units of 1e-3
P, PS = p * SC, ps * SC
zmax = P.max() * 1.05
TICKS = [0, 12, 24]
fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.18, wspace=0.12)
titles = [r"Base membership $p(\cdot\,|\,x)$", r"Closure $p^\star(\cdot\,|\,x)$"]
zlabels = [r"$p(y|x)$ $(\times 10^{-3})$", r"$p^\star(y|x)$ $(\times 10^{-3})$"]
for k, q in enumerate([P, PS]):
    ax = fig.add_subplot(gs[0, k], projection="3d")
    ax.plot_surface(c, r, q, cmap=blues, vmin=0, vmax=zmax, rstride=1, cstride=1,
                    linewidth=0.15, edgecolor="#5a7fa8", antialiased=True, rasterized=True)
    ax.set_zlim(0, zmax); ax.set_xlim(0, n - 1); ax.set_ylim(0, n - 1)
    ax.view_init(elev=30, azim=-58)
    ax.set_box_aspect((1, 1, 0.55), zoom=1.05)
    ax.set_xticks(TICKS); ax.set_yticks(TICKS); ax.set_zticks([0, 2, 4, 6])
    ax.tick_params(axis="both", pad=-2)
    ax.tick_params(axis="z", pad=0)
    ax.set_xlabel("column", labelpad=-6); ax.set_ylabel("row", labelpad=-6)
    ax.set_zlabel(zlabels[k], labelpad=-3)
    ax.set_title(titles[k], color=INK, pad=-2, fontsize=9)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((1, 1, 1, 0)); pane.set_edgecolor("#cccccc")
    ax.grid(False)
    ax2 = fig.add_subplot(gs[1, k])
    im = ax2.imshow(q, origin="lower", cmap=blues, vmin=0, vmax=zmax, interpolation="nearest", rasterized=True)
    f = 20  # outline along cell edges: upsample the mask, pad with zeros, contour at 0.5
    m = np.pad(np.kron((q >= tau * SC).astype(float), np.ones((f, f))), 1)
    xs = (np.arange(m.shape[1]) - 1 + 0.5) / f - 0.5
    ax2.contour(xs, xs, m, levels=[0.5], colors=[ORANGE], linewidths=1.8)
    ax2.set_xlim(-0.5, n - 0.5); ax2.set_ylim(-0.5, n - 0.5)
    ax2.set_xticks(TICKS); ax2.set_yticks(TICKS)
    ax2.set_xlabel("column")
    if k == 0: ax2.set_ylabel("row")
    for sp in ax2.spines.values(): sp.set_color("#999999")
    ax2.set_title(r"$L_\tau(p^\star)$: convex" if k else r"$L_\tau(p)$: not convex", color=INK, fontsize=8, pad=3)
fig.subplots_adjust(left=0.06, right=0.93, top=0.95, bottom=0.17)
fig.canvas.draw()
pos = ax2.get_position()
cax = fig.add_axes([pos.x1 + 0.02, pos.y0, 0.015, pos.height])
cb = fig.colorbar(im, cax=cax)
cb.set_label(r"membership $(\times 10^{-3})$", fontsize=8, color=INK)
cb.ax.tick_params(labelsize=7, colors=INK); cb.outline.set_edgecolor("#999999")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=ORANGE, lw=1.8, label=r"superlevel set $L_\tau$, $\tau = 0.45\,\max_y p(y|x)$")],
           loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8)
out = Path(__file__).resolve().parent; out.mkdir(parents=True, exist_ok=True)
svg = out / "diag_fuzzy_score_3d.svg"
fig.savefig(svg, dpi=300)
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(out / "diag_fuzzy_score_3d.pdf"), str(svg)], check=True)
svg.unlink()
print("saved")
