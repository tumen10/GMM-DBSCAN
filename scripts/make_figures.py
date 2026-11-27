"""Draw the README figures into assets/ (light and dark versions of each).

    PYTHONPATH=. python scripts/make_figures.py

hero         EM vs HDBSCAN vs LocMom on 2-D data with 15 % uniform outliers (computed here)
robustness   ARI and outlier-F1 vs outlier share          (results/synthetic.csv)
scaling      wall time and parameter error vs n           (results/scaling.csv)
orbit        Section 6 of the paper, 200 random samples    (computed here)
"""

from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.metrics import adjusted_rand_score, f1_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

from bench.common import make_mixture  # noqa: E402
from locmom.baselines import run_hdbscan  # noqa: E402
from locmom.orbit import cyclic_shift_group, fit_orbit, orbit_distance  # noqa: E402
from locmom.paper import N, SEC6_CENTERS, SEC6_WIDTHS, SIGMA, THETA  # noqa: E402
from locmom.pipeline import LocalizedMomentsClustering  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "assets"

# Validated categorical palette (8-slot reference palette, slots used in fixed order; see
# dataviz validator: light + dark both pass lightness, chroma, CVD and normal-vision checks).
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#9a9890", grid="#e6e5e0",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#76756e", grid="#33332f",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9"]),
}
# colour and marker follow the method everywhere (never its rank)
METHODS = [  # (display name, csv names, marker)
    ("LocMom (ours, auto k)", ["LocMom (auto k)"], "o"),
    ("EM (true k)", ["EM (oracle k)", "EM n_init=3 (oracle k)"], "s"),
    ("EM + BIC (auto k)", ["EM+BIC (auto k<=12)"], "D"),
    ("EM + noise (true k)", ["NoiseEM (oracle k)"], "^"),
    ("HDBSCAN → EM (true k)", ["HDBSCAN+EM (oracle k)"], "v"),
    ("TCLUST (true k)", ["TCLUST a=.1 (oracle k)"], "P"),
    ("Compressive GMM (true k)", ["CompressiveGMM/pycle (oracle k)", "CompressiveGMM (oracle k)"], "X"),
]


def style(ax, th, grid_axis="y"):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["grid"])
    ax.tick_params(colors=th["ink2"], labelsize=9, length=0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=th["grid"], lw=0.8)
        ax.set_axisbelow(True)
    ax.xaxis.label.set_color(th["ink2"])
    ax.yaxis.label.set_color(th["ink2"])
    ax.title.set_color(th["ink"])


def new_fig(th, *a, **k):
    plt.rcParams.update({"text.color": th["ink"], "axes.titlecolor": th["ink"],
                         "axes.labelcolor": th["ink2"], "xtick.color": th["ink2"], "ytick.color": th["ink2"]})
    fig, axes = plt.subplots(*a, **k)
    fig.patch.set_facecolor(th["surface"])
    return fig, axes


def save(fig, name, mode):
    os.makedirs(OUT, exist_ok=True)
    suffix = "" if mode == "light" else "_dark"
    fig.savefig(f"{OUT}/{name}{suffix}.png", dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# hero: one dataset, three methods
# ---------------------------------------------------------------------------

def match_to_truth(y, lab):
    """Relabel predicted clusters so colour = matched true component (outliers stay -1)."""
    t_ids = [c for c in np.unique(y) if c != -1]
    p_ids = [c for c in np.unique(lab) if c != -1]
    C = np.array([[np.sum((lab == p) & (y == t)) for t in t_ids] for p in p_ids])
    r, c = linear_sum_assignment(-C)
    m = {p_ids[i]: t_ids[j] for i, j in zip(r, c)}
    extra = iter(range(len(t_ids), 99))
    return np.array([-1 if v == -1 else m.get(v) if v in m else next(extra) for v in lab]), m


def hero_data():
    X, y, mu, _ = make_mixture(n=3000, k=4, d=2, eps=0.15, overlap_pairs=1, seed=1)
    em = GaussianMixture(4, n_init=10, random_state=0).fit(X)
    hd, _, _ = run_hdbscan(X)
    lm = LocalizedMomentsClustering(random_state=0).fit(X)
    runs = [("EM, true k = 4", em.predict(X), em.means_, em.covariances_),
            ("HDBSCAN", hd, None, None),
            ("LocMom (ours), k found = %d" % lm.n_components_, lm.predict(X), lm.means_, lm.covariances_)]
    return X, y, runs


def draw_hero(data, th, mode):
    X, y, runs = data
    fig, axes = new_fig(th, 1, 3, figsize=(13.5, 4.6))
    cols = th["series"]
    for ax, (title, lab, means, covs) in zip(axes, runs):
        style(ax, th, grid_axis=None)
        rel, mapping = match_to_truth(y, lab)
        out = rel == -1
        ax.scatter(X[out, 0], X[out, 1], s=7, marker="x", lw=0.7, color=th["muted"], zorder=1)
        for c in np.unique(rel[~out]):
            m = rel == c
            ax.scatter(X[m, 0], X[m, 1], s=6, color=cols[int(c) % len(cols)], alpha=0.75, lw=0, zorder=2)
        if means is not None:
            for j, (mu, C) in enumerate(zip(means, covs)):
                ev, U = np.linalg.eigh(C)
                ang = np.degrees(np.arctan2(U[1, -1], U[0, -1]))
                ax.add_patch(Ellipse(mu, 2 * 2 * np.sqrt(ev[-1]), 2 * 2 * np.sqrt(ev[0]), angle=ang,
                                     fill=False, lw=1.6, color=th["ink"], zorder=3))
        inl = y != -1
        ari = adjusted_rand_score(y[inl], lab[inl])
        f1 = f1_score(y == -1, lab == -1, zero_division=0.0)
        ax.set_title(title, fontsize=12, loc="left", pad=22, fontweight="bold")
        ax.text(0, 1.02, f"ARI on inliers {ari:.2f}  ·  outlier F1 {f1:.2f}", transform=ax.transAxes,
                fontsize=9.5, color=th["ink2"])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
    fig.text(0.01, -0.02, "3 000 points: four anisotropic Gaussians (two overlapping) + 15 % uniform outliers. "
             "Grey × = flagged as outlier; ellipses = fitted components (2 sd).",
             fontsize=9, color=th["ink2"])
    fig.tight_layout()
    save(fig, "hero", mode)


# ---------------------------------------------------------------------------
# robustness and scaling: lines per method
# ---------------------------------------------------------------------------

def method_lines(ax, df, x, yv, th, keep):
    """Plot one line per method; return end-of-line labels to place after the axes are final."""
    labels = []
    for i, (name, csv_names, marker) in enumerate(METHODS):
        if name not in keep:
            continue
        d = df[df.method.isin(csv_names)].groupby(x)[yv].mean().dropna()
        if d.empty:
            continue
        col = th["series"][i]
        lw = 2.6 if i == 0 else 1.8
        ax.plot(d.index, d.values, color=col, lw=lw, marker=marker, ms=7, mec=th["surface"], mew=1.5,
                label=name, zorder=5 if i == 0 else 4)
        labels.append((d.index[-1], d.values[-1], name.split(" (")[0]))
    return labels


def place_labels(ax, labels, th, gap_pt=11):
    """Direct labels at line ends, pushed apart vertically so they never overlap.
    Labels at (almost) the same point are merged into one ("EM, EM + BIC")."""
    fig = ax.figure
    px = gap_pt * fig.dpi / 72
    pts = []
    for x, y, text in labels:
        xd, yd = ax.transData.transform((x, y))
        for q in pts:
            if abs(q[1] - xd) < 2 and abs(q[2] - yd) < 2:
                q[3] += ", " + text
                break
        else:
            pts.append([x, xd, yd, text, y])
    pts.sort(key=lambda q: q[2])
    adj = []
    for q in pts:
        adj.append(max(q[2], adj[-1] + px) if adj else q[2])
    # re-centre the stack so labels stay as close to their lines as possible
    shift = np.mean([a - q[2] for a, q in zip(adj, pts)]) if pts else 0.0
    adj = [a - shift for a in adj]
    for i in range(1, len(adj)):
        adj[i] = max(adj[i], adj[i - 1] + px)
    for q, a in zip(pts, adj):
        ax.annotate(q[3], (q[0], q[4]), xytext=(8, (a - q[2]) * 72 / fig.dpi), textcoords="offset points",
                    va="center", fontsize=8.5, color=th["ink2"], annotation_clip=False, zorder=10,
                    bbox=dict(boxstyle="round,pad=0.15", fc=th["surface"], ec="none", alpha=0.9))


def draw_robustness(th, mode):
    df = pd.read_csv("results/synthetic.csv")
    df = df[df.scenario.str.startswith("d2_k4")].copy()
    df["share"] = df.scenario.str.extract(r"eps(\d+)").astype(float)[0]
    keep = {m[0] for m in METHODS[:6]}
    pending = []
    fig, axes = new_fig(th, 1, 2, figsize=(12, 4.4))
    for ax, (col, title) in zip(axes, [("ARI_all", "Clustering accuracy (ARI, all points)"),
                                       ("out_F1", "Outlier detection (F1)")]):
        style(ax, th)
        d = df if col == "ARI_all" else df[df.share > 0]
        pending.append((ax, method_lines(ax, d, "share", col, th, keep)))
        ax.set_title(title, fontsize=11.5, loc="left", fontweight="bold")
        ax.set_xlabel("uniform outliers in the data (%)")
        ax.set_xticks(sorted(d.share.unique()))
        ax.margins(x=0.28)
    axes[1].text(0.02, 0.06, "EM and EM + BIC have no outlier model", transform=axes[1].transAxes,
                 fontsize=8.5, color=th["ink2"])
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=th["ink2"], loc="lower left")
    fig.text(0.01, -0.03, "d = 2, four components (two overlapping), n = 5 000, mean of 5 seeds. "
             "Methods marked 'true k' are given the number of components; LocMom chooses it.",
             fontsize=9, color=th["ink2"])
    fig.tight_layout()
    for ax, labels in pending:
        place_labels(ax, labels, th)
    save(fig, "robustness", mode)


def draw_scaling(th, mode):
    df = pd.read_csv("results/scaling.csv")
    keep = {"LocMom (ours, auto k)", "EM (true k)", "EM + BIC (auto k)", "EM + noise (true k)",
            "HDBSCAN → EM (true k)", "Compressive GMM (true k)"}
    pending = []
    fig, axes = new_fig(th, 1, 2, figsize=(12, 4.4))
    for ax, (col, title, ylab) in zip(axes, [("time", "Wall time", "seconds"),
                                             ("mean_err", "Error of the fitted means", "mean distance to true means")]):
        style(ax, th)
        pending.append((ax, method_lines(ax, df, "n", col, th, keep)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11.5, loc="left", fontweight="bold")
        ax.set_xlabel("number of points n")
        ax.set_ylabel(ylab)
        ax.margins(x=0.45)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=th["ink2"], loc="upper left")
    fig.text(0.01, -0.03, "d = 4, four components, 5 % outliers, one seed, on a laptop CPU. "
             "Lines that stop early: method skipped at larger n (too slow).", fontsize=9, color=th["ink2"])
    fig.tight_layout()
    for ax, labels in pending:
        place_labels(ax, labels, th)
    save(fig, "scaling", mode)


# ---------------------------------------------------------------------------
# orbit recovery, Section 6 of the paper
# ---------------------------------------------------------------------------

def orbit_data(n_runs=200):
    G = cyclic_shift_group(4)
    res = []
    for seed in range(n_runs):
        rng = np.random.default_rng(seed)
        Y = (G.mats[G.sample(N, rng)] @ THETA) + SIGMA * rng.normal(size=(N, 4))
        fit = fit_orbit(Y, SIGMA, G, centers=SEC6_CENTERS, widths=SEC6_WIDTHS, n_starts=10, rng=seed)
        res.append((orbit_distance(fit.x1, THETA, G), orbit_distance(fit.x2, THETA, G)))
    return np.array(res)


def draw_orbit(res, th, mode):
    d1, d2 = res[:, 0], res[:, 1]
    fig, ax = new_fig(th, 1, 1, figsize=(5.6, 5.0))
    style(ax, th, grid_axis="both")
    lo, hi = min(d1.min(), d2.min()) * 0.7, max(d1.max(), d2.max()) * 1.4
    ax.plot([lo, hi], [lo, hi], color=th["muted"], lw=1, ls="--", zorder=1)
    ax.scatter(d1, d2, s=22, color=th["series"][0], alpha=0.8, edgecolor=th["surface"], lw=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("orbit error, identity weight  W = I")
    ax.set_ylabel("orbit error, two-step weight  W₂")
    ax.set_title("Two-step weighting halves the orbit error", fontsize=11.5, loc="left",
                 fontweight="bold", pad=24)
    ax.text(0, 1.025, f"{len(res)} samples · mean {d1.mean():.3f} → {d2.mean():.3f} · "
            f"better in {np.mean(d2 < d1) * 100:.0f} %", transform=ax.transAxes, fontsize=9, color=th["ink2"])
    ax.text(hi / 1.15, hi / 1.6, "equal", color=th["muted"], fontsize=8.5, ha="right", rotation=45)
    fig.text(0.01, -0.03, "Paper §6: cyclic shifts of θ = (3, 1, 0, 0), σ = 0.5, n = 2 000, J = 9 windows.",
             fontsize=9, color=th["ink2"])
    fig.tight_layout()
    save(fig, "orbit", mode)


if __name__ == "__main__":
    hero = hero_data()
    orbit = orbit_data()
    for mode, th in THEMES.items():
        draw_hero(hero, th, mode)
        draw_robustness(th, mode)
        draw_scaling(th, mode)
        draw_orbit(orbit, th, mode)
    print("wrote", sorted(os.listdir(OUT)))
