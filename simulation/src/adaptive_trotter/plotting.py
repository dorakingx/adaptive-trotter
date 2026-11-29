"""Figures (English labels; saved as PDF and PNG in simulation/figures/).

Every function takes the ``data`` dict of the corresponding experiment (as stored in
simulation/results/<run_id>/data.json) and returns a matplotlib Figure.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .runlog import figures_dir

# categorical palette (fixed order, colour-vision-deficiency validated), neutral inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]       # light -> dark = weak -> strong noise
ORDER_STYLE = {1: (BLUE, "o", "-"), 2: (ORANGE, "s", "--"), 4: (AQUA, "^", "-.")}
ORDER_NAME = {1: "1st order (Lie-Trotter)", 2: "2nd order (Suzuki)", 4: "4th order (Suzuki)"}


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    })


def save(fig, name: str, out_dir: Optional[str] = None) -> List[str]:
    out_dir = out_dir or figures_dir()
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path)
        paths.append(path)
    return paths


def _panel(ax, letter: str) -> None:
    ax.text(-0.16, 1.05, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def _g(x: float) -> str:
    return f"{x:g}"


# ============================================================================= Figure 1
def fig1_method() -> plt.Figure:
    """Schematic of the noise-adaptive Trotterization workflow."""
    set_style()
    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, title, body, color, fc="#ffffff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", lw=1.4, ec=color, fc=fc))
        ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontweight="bold", fontsize=8.2, color=INK)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=7.0, color=INK2, linespacing=1.35)

    def arrow(p, q, color=INK2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=1.2, color=color, linestyle=ls,
                                     shrinkA=2, shrinkB=2))

    box(0.5, 23, 20, 17, "Problem", "H = −J ΣZZ − h ΣX,  time t\ninitial product state\nobservables ⟨Z⟩, ⟨ZZ⟩\ncandidates (p, r)\nshot budget", INK2, "#f9f9f7")
    box(25, 28, 22, 12, "1. Classical pilot", "exact vs Trotter on a small\nchain (N = 6)  →  ε_T(p, r)", BLUE)
    box(25, 13, 22, 12, "2. Device pilot", "5 depth-matched mirror\ncircuits U U†  →  f(L)", ORANGE)
    box(25, 0.8, 22, 9.5, "(optional) calibration only", "gate errors + light cone\n→ bound on f(L)", MUTED)
    box(52, 15, 21, 21, "3. Error predictor", "E² = ε_T² + bias² + var/shots\n\nfor every (p, r) and mitigation:\nnone · mirror rescaling ·\nZNE linear · ZNE exp", AQUA)
    box(78, 25, 21.5, 11, "4. Select & run", "arg min E → (p*, r*, mit.*)\nrun with remaining shots", VIOLET)
    box(78, 6, 21.5, 14, "Evaluation only", "exact solution of the target\nscores every method;\nOracle = best setting\nin hindsight", RED, "#fdf3f2")
    arrow((20.8, 34), (24.7, 34)); arrow((20.8, 29), (24.7, 20))
    arrow((47.3, 34), (51.7, 30)); arrow((47.3, 19), (51.7, 24)); arrow((47.3, 5.5), (51.7, 17), MUTED, ls=":")
    arrow((73.3, 28), (77.7, 30.5)); arrow((88.7, 24.7), (88.7, 20.3), RED, ls="--")
    ax.text(50, 41.6, "Noise-Adaptive Trotterization (NAT): choose order p, steps r and mitigation from pilots, never from the answer",
            ha="center", fontsize=9.2, fontweight="bold")
    ax.text(62.5, 9.5, "selection data ≠ scoring data", ha="center", fontsize=7.6, color=RED, style="italic")
    return fig


# ============================================================================= Figure 2
def fig2_trotter_error(data: Dict[str, Any], n: Optional[int] = None) -> plt.Figure:
    """Trotter steps vs simulation error (noiseless)."""
    set_style()
    rows = data["rows"]
    ns = sorted({r["n"] for r in rows})
    n = n or max(x for x in ns if x <= 12)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    specs = [("infidelity", "State infidelity  1 − F", "a"), ("rmse_Z", r"RMSE of $\langle Z_i\rangle$", "b"),
             ("rmse_X", r"RMSE of $\langle X_i\rangle$", "c")]
    for ax, (key, label, letter) in zip(axes, specs):
        for order in (1, 2, 4):
            sub = sorted([r for r in rows if r["n"] == n and r["order"] == order], key=lambda r: r["r"])
            x = np.array([r["r"] for r in sub]); y = np.array([r[key] for r in sub])
            ok = y > 1e-13
            c, m, ls = ORDER_STYLE[order]
            ax.loglog(x[ok], y[ok], marker=m, ls=ls, color=c, label=ORDER_NAME[order], mfc="white" if order == 2 else c)
        ax.set_xlabel("Trotter steps r"); ax.set_ylabel(label); ax.set_xscale("log", base=2)
        _panel(ax, letter)
    xs = np.array([8.0, 64.0])
    for p, c in ((2, BLUE), (4, ORANGE), (8, AQUA)):
        y0 = {2: 3e-2, 4: 2e-4, 8: 3e-9}[p]
        axes[0].loglog(xs, y0 * (xs / 8) ** (-p), color=MUTED, lw=0.8, ls=":")
        axes[0].text(70, y0 * 8 ** (-p), f"$r^{{-{p}}}$", fontsize=7.5, color=MUTED, va="center")
    axes[0].legend(loc="lower left")
    axes[1].set_title("Z-basis state, Z observable:\n1st order coincides with 2nd order", fontsize=8, color=INK2)
    axes[2].set_title("Generic observable: formal orders", fontsize=8, color=INK2)
    fig.suptitle(f"Noiseless Trotter error, TFIM N = {n}, J = h = 1, t = {data['rows'][0]['dt'] * data['rows'][0]['r']:g}", y=1.04, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= Figure 3
def fig3_noise_optimum(data: Dict[str, Any], t: Optional[float] = None) -> plt.Figure:
    """Noise strength vs optimal parameters."""
    set_style()
    rows, fits = data["rows"], data["fits"]
    ts = sorted({r["t"] for r in rows})
    t = t if t is not None else ts[len(ts) // 2]
    p2s = sorted({r["p2"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    ax = axes[0]
    cols = [MUTED] + SEQ_BLUE[-(len(p2s) - 1):]
    for p2, c in zip(p2s, cols):
        sub = sorted([r for r in rows if r["t"] == t and r["order"] == 2 and r["p2"] == p2], key=lambda r: r["r"])
        x = [r["r"] for r in sub]; y = [r["loss_all"] for r in sub]
        ax.loglog(x, y, marker="o", color=c, ls="--" if p2 == 0 else "-", label="noiseless" if p2 == 0 else f"ε = {_g(p2)}")
        if p2 > 0:
            i = int(np.argmin(y))
            ax.plot(x[i], y[i], marker="*", ms=11, color=c, mec=INK, mew=0.6, zorder=5)
    ax.set_xscale("log", base=2); ax.set_xlabel("Trotter steps r"); ax.set_ylabel("Total error (RMSE)")
    ax.set_title(f"2nd order, t = {t:g}:  ★ = optimum", fontsize=8.5, color=INK2); ax.legend(loc="lower left", ncol=2)
    _panel(ax, "a")

    ax = axes[1]
    for order in (1, 2, 4):
        sub = sorted([f for f in fits if f["t"] == t and f["order"] == order], key=lambda f: f["p2"])
        c, m, ls = ORDER_STYLE[order]
        ax.loglog([f["p2"] for f in sub], [f["r_opt_observed"] for f in sub], marker=m, ls="none", color=c,
                  mfc="white" if order == 2 else c, label=f"p = {order} observed")
        xs = np.array([f["p2"] for f in sub]); ym = np.array([f["r_opt_model"] for f in sub], dtype=float)
        ok = np.isfinite(ym)
        if ok.any():
            ax.loglog(xs[ok], ym[ok], color=c, ls=ls, lw=1.2, label=f"p = {order} model")
    ax.set_yscale("log", base=2); ax.set_xlabel("Two-qubit depolarizing strength ε"); ax.set_ylabel("Optimal number of steps r*")
    ax.set_title(r"Model: $r^* = (pA_pt^{p+1}/B_p\varepsilon)^{1/(p+1)}$", fontsize=8.5, color=INK2)
    ax.set_ylim(top=ax.get_ylim()[1] * 3.0); ax.legend(ncol=3, loc="upper right", fontsize=6.3, columnspacing=0.8, handlelength=1.6); _panel(ax, "b")

    ax = axes[2]
    for order in (1, 2, 4):
        sub = sorted([f for f in fits if f["t"] == t and f["order"] == order], key=lambda f: f["p2"])
        c, m, ls = ORDER_STYLE[order]
        ax.loglog([f["p2"] for f in sub], [f["loss_opt_observed"] for f in sub], marker=m, ls=ls, color=c,
                  mfc="white" if order == 2 else c, label=ORDER_NAME[order])
    ax.set_xlabel("Two-qubit depolarizing strength ε"); ax.set_ylabel("Error at the optimal r*")
    ax.set_title("Best achievable error per order", fontsize=8.5, color=INK2); ax.legend(loc="upper left"); _panel(ax, "c")
    fig.suptitle(f"Trotter error vs noise: optimal step number, TFIM N = {data.get('n', '')}, t = {t:g} (infinite shots)", y=1.04, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= Figure 4
METHOD_ORDER = ["Fixed LT1 (dt=0.2)", "Fixed ST2 (dt=0.2)", "Fixed ST4 (dt=0.5)", "Noise-oblivious (converged)",
                "NAT, single pilot (ablation)", "NAT, quadrature (ablation)",
                "NAT-cal (0 pilot circuits)", "NAT (mirror pilot)", "Oracle, sign-agnostic", "Oracle", "Fixed ST2 + ZNE", "NAT + EM", "Oracle + EM"]
METHOD_COLOR = {"Fixed LT1 (dt=0.2)": MUTED, "Fixed ST2 (dt=0.2)": MUTED, "Fixed ST4 (dt=0.5)": MUTED,
                "Noise-oblivious (converged)": MUTED, "NAT, single pilot (ablation)": "#cde2fb", "NAT, quadrature (ablation)": "#b7d3f6",
                "Oracle, sign-agnostic": INK2, "NAT-cal (0 pilot circuits)": "#86b6ef", "NAT (mirror pilot)": BLUE,
                "Oracle": INK2, "Fixed ST2 + ZNE": "#f2a98a", "NAT + EM": ORANGE, "Oracle + EM": INK2}


def adaptive_summary(data: Dict[str, Any], group: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """Aggregate over conditions: geometric-mean loss, ratio to the oracle, win rate vs best fixed rule."""
    conds = [c for c in data["conditions"] if group is None or c["condition"]["group"] == group]
    out = {}
    fixed = [m for m in METHOD_ORDER if m.startswith("Fixed") and "ZNE" not in m] + ["Noise-oblivious (converged)"]
    for m in METHOD_ORDER:
        if m not in conds[0]["summary"]:
            continue
        vals = np.array([c["summary"][m]["mean"] for c in conds])
        ref = np.array([c["summary"]["Oracle + EM" if ("EM" in m or "ZNE" in m) else "Oracle"]["mean"] for c in conds])
        best_fixed = np.array([min(c["summary"][f]["mean"] for f in fixed) for c in conds])
        worst_fixed = np.array([max(c["summary"][f]["mean"] for f in fixed) for c in conds])
        lt1 = np.array([c["summary"]["Fixed LT1 (dt=0.2)"]["mean"] for c in conds])
        out[m] = {"gmean_loss": float(np.exp(np.mean(np.log(vals)))), "mean_loss": float(vals.mean()),
                  "gmean_ratio_to_oracle": float(np.exp(np.mean(np.log(vals / ref)))),
                  "gmean_ratio_to_best_fixed": float(np.exp(np.mean(np.log(vals / best_fixed)))),
                  "gmean_ratio_to_tutorial_rule": float(np.exp(np.mean(np.log(vals / lt1)))),
                  "win_rate_vs_best_fixed": float(np.mean(vals < best_fixed)),
                  "win_rate_vs_worst_fixed": float(np.mean(vals < worst_fixed)),
                  "win_rate_vs_tutorial_rule": float(np.mean(vals < lt1)),
                  "win_rate_vs_zne_recipe": float(np.mean(vals < np.array([c["summary"]["Fixed ST2 + ZNE"]["mean"] for c in conds]))),
                  "n_conditions": len(conds)}
    return out


def fig4_baselines(data: Dict[str, Any], group: str = "depolarizing+readout") -> plt.Figure:
    """Performance comparison with all baselines."""
    set_style()
    conds = [c for c in data["conditions"] if c["condition"]["group"] == group]
    summ = adaptive_summary(data, group)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    names = [m for m in METHOD_ORDER[::-1] if m in summ]
    vals = [summ[m]["gmean_loss"] for m in names]
    bars = ax.barh(range(len(names)), vals, color=[METHOD_COLOR[m] for m in names], height=0.62)
    for i, m in enumerate(names):
        if m.startswith("Oracle"):
            bars[i].set_hatch("///"); bars[i].set_facecolor("white"); bars[i].set_edgecolor(INK2)
        ax.text(vals[i] * 1.03, i, f"{vals[i]:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.8)
    ax.set_xlabel(f"Geometric-mean error over {len(conds)} conditions"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.axhline(2.5, color=AXIS, lw=0.8); ax.text(max(vals) * 1.16, 2.38, "with error mitigation ↓", ha="right", va="top", fontsize=7, color=MUTED)
    _panel(ax, "a")

    p2s = sorted({c["condition"]["noise"]["p2"] for c in conds})
    for ax, sel, letter, title in ((axes[1], ["Fixed LT1 (dt=0.2)", "Fixed ST4 (dt=0.5)", "NAT (mirror pilot)", "Oracle"], "b", "without error mitigation"),
                                   (axes[2], ["Fixed ST2 + ZNE", "NAT + EM", "Oracle + EM"], "c", "with error mitigation")):
        sty = {"Fixed LT1 (dt=0.2)": (MUTED, "o", "-"), "Fixed ST4 (dt=0.5)": (MUTED, "^", ":"), "NAT (mirror pilot)": (BLUE, "s", "-"),
               "Oracle": (INK, "x", "--"), "Fixed ST2 + ZNE": (MUTED, "o", "-"), "NAT + EM": (ORANGE, "s", "-"), "Oracle + EM": (INK, "x", "--")}
        for m in sel:
            y = [np.exp(np.mean([np.log(c["summary"][m]["mean"]) for c in conds if c["condition"]["noise"]["p2"] == p2])) for p2 in p2s]
            c_, mk, ls = sty[m]
            ax.loglog(p2s, y, marker=mk, ls=ls, color=c_, label=m)
        ax.set_xlabel("Two-qubit depolarizing strength ε"); ax.set_ylabel("Geometric-mean error")
        ax.set_title(title, fontsize=8.5, color=INK2); ax.legend(loc="upper left"); _panel(ax, letter)
    n = conds[0]["condition"]["n"]
    fig.suptitle(f"Fixed rules vs noise-adaptive selection vs oracle (TFIM N = {n}, {data['common']['budget']} shots per method, "
                 f"{data['common']['n_seeds']} seeds)", y=1.03, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= Figure 5
def fig5_floquet(data: Dict[str, Any]) -> plt.Figure:
    """Kicked-Ising (Floquet) dynamics with error mitigation and large-N cross-checks."""
    set_style()
    nz, big, sw = data["noisy"], data["large"], data["theta_sweep"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    k = np.array(nz["periods"])
    ax = axes[0, 0]
    ax.plot(k, nz["Mz_exact"], color=INK, lw=1.8, label="exact")
    for m, c, mk, lab in (("raw", MUTED, "o", "raw"), ("zne_exp", AQUA, "^", "ZNE (exp)"), ("adaptive", ORANGE, "s", "adaptive mitigation")):
        mean, std = np.array(nz["Mz_mean"][m]), np.array(nz["Mz_std"][m])
        ax.errorbar(k, mean, yerr=std, color=c, marker=mk, ms=3.5, lw=1.0, elinewidth=0.7, capsize=1.5, label=lab, mfc="white" if m == "raw" else c)
    ax.set_xlabel("Floquet periods n"); ax.set_ylabel(r"Magnetization $M_z(n)$")
    ax.set_title(f"N = {nz['n']}, {nz['noise']}, {nz['shots']} shots", fontsize=8.5, color=INK2); ax.legend(ncol=2); _panel(ax, "a")

    ax = axes[0, 1]
    for m, c, mk, ls, lab in (("raw", MUTED, "o", "-", "raw"), ("readout", YELLOW, "v", "-", "readout mitigation"),
                              ("rescale", BLUE, "D", "-", "mirror rescaling"), ("zne_linear", MAGENTA, "<", "-", "ZNE (linear)"),
                              ("zne_exp", AQUA, "^", "-", "ZNE (exp)"), ("adaptive", ORANGE, "s", "--", "adaptive choice")):
        ax.semilogy(k[1:], np.array(nz["loss_mean"][m])[1:], color=c, marker=mk, ms=3.3, ls=ls, lw=1.1 if m != "adaptive" else 1.8, label=lab,
                    mfc="white" if m == "raw" else c)
    ax.set_xlabel("Floquet periods n"); ax.set_ylabel("RMSE of local observables")
    ax.set_title(f"Mitigation settings ({nz['cz_per_period']} CZ per period)", fontsize=8.5, color=INK2); ax.legend(ncol=2, loc="lower right"); _panel(ax, "b")

    ax = axes[1, 0]
    th = np.array([r["theta_h"] for r in sw["rows"]])
    ax.plot(th, [r["Mz_exact"] for r in sw["rows"]], color=INK, lw=1.8, label="exact")
    ax.plot(th, [r["Mz_raw"] for r in sw["rows"]], color=MUTED, marker="o", mfc="white", label="raw")
    ax.plot(th, [r["Mz_zne"] for r in sw["rows"]], color=ORANGE, marker="s", label="readout mit. + ZNE (exp)")
    ax.axvline(0, color=GREEN, lw=0.8, ls=":"); ax.axvline(np.pi / 2, color=GREEN, lw=0.8, ls=":")
    ax.text(0.02, 0.06, "Clifford\npoint", transform=ax.transAxes, fontsize=7, color=GREEN)
    ax.text(0.98, 0.5, "Clifford\npoint", transform=ax.transAxes, fontsize=7, color=GREEN, ha="right")
    ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2]); ax.set_xticklabels(["0", "π/8", "π/4", "3π/8", "π/2"])
    ax.set_xlabel(r"Kick angle $\theta_h = 2h\tau_x$"); ax.set_ylabel(rf"$M_z$ after {sw['periods']} periods")
    ax.set_title("Limiting cases with known answers", fontsize=8.5, color=INK2); ax.legend(loc="upper right"); _panel(ax, "c")

    ax = axes[1, 1]
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    for (nn, d), c in zip(sorted(big["free_fermion"].items(), key=lambda kv: int(kv[0])), cols):
        ax.plot(range(len(d["Czz"])), d["Czz"], color=c, lw=1.3, label=f"free fermions, N = {nn}")
    svd = big["statevector"]
    ax.plot(range(len(svd["Czz"])), svd["Czz"], ls="none", marker="o", ms=3.5, mfc="white", color=INK, label=f"state vector, N = {svd['n']}")
    mps = big["mps"]
    if mps["rows"]:
        for row, mk in zip(mps["rows"], ["x", "+", "1", "2", "3"]):
            ax.plot(row["periods"], row["Czz"], ls="none", marker=mk, ms=6, color=RED if row is not mps["rows"][-1] else GREEN,
                    label=f"MPS χ = {row['chi']}, N = {mps['n']}")
    ax.set_xlabel("Floquet periods n"); ax.set_ylabel(r"Nearest-neighbour correlation $\langle Z_iZ_{i+1}\rangle$")
    ax.set_title("Noiseless references beyond exact diagonalization", fontsize=8.5, color=INK2); ax.legend(ncol=2, fontsize=6.6); _panel(ax, "d")
    fig.suptitle("Kicked-Ising (Floquet) dynamics: the circuit is the model, so only hardware noise limits accuracy", y=1.01, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= Figure 6
def fig6_scaling(data: Dict[str, Any]) -> plt.Figure:
    """System-size scaling of accuracy."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))
    ax = axes[0]
    setts = sorted({(r["order"], r["r"]) for r in data["trotter"]})
    for (order, r) in setts:
        c, m, ls = ORDER_STYLE[order]
        sub = sorted([x for x in data["trotter"] if (x["order"], x["r"]) == (order, r)], key=lambda x: x["n"])
        ax.semilogy([x["n"] for x in sub], [x["rmse_X"] for x in sub], marker=m, ls="none", color=c, mfc="white")
        sub = sorted([x for x in data["free_fermion"] if (x["order"], x["r"]) == (order, r)], key=lambda x: x["n"])
        ax.semilogy([x["n"] for x in sub], [x["rmse_X"] for x in sub], ls=ls, color=c, label=f"p = {order}, r = {r}")
    ax.set_xscale("log", base=2); ax.set_xlabel("Chain length N"); ax.set_ylabel(r"Trotter RMSE of $\langle X_i\rangle$")
    ax.set_title("Noiseless: markers = state vector,\nlines = free fermions (exact)", fontsize=8, color=INK2); ax.legend(loc="lower left"); _panel(ax, "a")

    ax = axes[1]
    p2s = sorted({x["p2"] for x in data["noisy"]})
    for p2, c in zip(p2s, [BLUE, ORANGE, AQUA]):
        sub = sorted([x for x in data["noisy"] if x["p2"] == p2 and not x.get("trajectory")], key=lambda x: x["n"])
        ns = [x["n"] for x in sub]
        ax.semilogy(ns, [x["loss_fixed"] for x in sub], color=c, marker="o", mfc="white", ls=":", label=f"fixed {sub[0]['fixed']}, ε = {_g(p2)}")
        ax.semilogy(ns, [x["loss_nat"] for x in sub], color=c, marker="s", ls="-", label=f"NAT, ε = {_g(p2)}")
        ax.semilogy(ns, [x["loss_oracle"] for x in sub], color=c, marker="x", ls="--", lw=0.9, label=f"oracle, ε = {_g(p2)}")
        tr = sorted([x for x in data["noisy"] if x["p2"] == p2 and x.get("trajectory")], key=lambda x: x["n"])
        if tr:
            ax.semilogy([x["n"] for x in tr], [x["loss_fixed"] for x in tr], color=c, marker="o", ls="none", ms=6, mew=1.2, mfc=c, alpha=0.55)
    ax.set_xlabel("Chain length N"); ax.set_ylabel("Total error (RMSE)")
    ax.set_title("Noisy: density matrix (N ≤ 10),\nfilled = trajectories (finite shots)", fontsize=8, color=INK2); ax.legend(fontsize=6.3, ncol=1); _panel(ax, "b")

    ax = axes[2]
    groups: Dict[str, List] = {}
    for x in data["runtime"]:
        key = x["method"].split(" (")[0]
        groups.setdefault(key, []).append((x["n"], x["seconds"]))
    for (key, pts), c, mk in zip(groups.items(), [BLUE, AQUA, ORANGE, VIOLET], ["o", "^", "s", "D"]):
        agg: Dict[int, float] = {}
        for n_, s_ in pts:
            agg[n_] = max(agg.get(n_, 0.0), s_)
        xs = sorted(agg)
        ax.loglog(xs, [max(agg[v], 1e-4) for v in xs], marker=mk, color=c, label=key)
    ax.set_xscale("log", base=2); ax.set_xlabel("Chain length N"); ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Classical cost of the references", fontsize=8, color=INK2); ax.legend(); _panel(ax, "c")
    fig.suptitle("System-size scaling (TFIM, t = 2): local-observable errors do not grow with N, the classical cost of references does", y=1.04, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= Figure 7
def fig7_cost_accuracy(orders: Dict[str, Any], sweep: Dict[str, Any], t: Optional[float] = None) -> plt.Figure:
    """Circuit cost vs accuracy."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))
    n = sweep.get("n", 8)
    ax = axes[0]
    for order in (1, 2, 4):
        c, m, ls = ORDER_STYLE[order]
        sub = sorted([r for r in orders["rows"] if r["n"] == n and r["order"] == order], key=lambda r: r["cz"])
        y = np.array([r["infidelity"] for r in sub]); ok = y > 1e-13
        ax.loglog(np.array([r["cz"] for r in sub])[ok], y[ok], marker=m, ls=ls, color=c, mfc="white" if order == 2 else c, label=ORDER_NAME[order])
    ax.set_xlabel("CZ gates"); ax.set_ylabel("State infidelity (noiseless)"); ax.legend(loc="lower left")
    ax.set_title(f"N = {n}: higher order wins at high accuracy", fontsize=8.5, color=INK2); _panel(ax, "a")

    rows = sweep["rows"]
    ts = sorted({r["t"] for r in rows}); t = t if t is not None else ts[len(ts) // 2]
    p2s = [p for p in sorted({r["p2"] for r in rows}) if p > 0]
    show = [p2s[len(p2s) // 2 - 1 if len(p2s) > 2 else 0], p2s[-1]] if len(p2s) > 1 else p2s
    for ax, p2, letter in zip(axes[1:], show, "bc"):
        for order in (1, 2, 4):
            c, m, ls = ORDER_STYLE[order]
            sub = sorted([r for r in rows if r["t"] == t and r["p2"] == p2 and r["order"] == order], key=lambda r: r["cz"])
            ax.loglog([r["cz"] for r in sub], [r["loss_all"] for r in sub], marker=m, ls=ls, color=c, mfc="white" if order == 2 else c, label=f"p = {order}")
            sub0 = sorted([r for r in rows if r["t"] == t and r["p2"] == 0.0 and r["order"] == order], key=lambda r: r["cz"])
            ax.loglog([r["cz"] for r in sub0], [max(r["loss_all"], 1e-6) for r in sub0], ls=":", color=c, lw=0.8)
        best = min([r for r in rows if r["t"] == t and r["p2"] == p2], key=lambda r: r["loss_all"])
        ax.plot(best["cz"], best["loss_all"], marker="*", ms=13, color=YELLOW, mec=INK, mew=0.7, zorder=6, label="global optimum")
        ax.set_ylim(bottom=max(1e-4, best["loss_all"] / 6)); ax.set_xlabel("CZ gates"); ax.set_ylabel("Total error (RMSE)")
        ax.set_title(f"ε = {_g(p2)}, t = {t:g}  (dotted: noiseless)", fontsize=8.5, color=INK2); ax.legend(loc="lower left"); _panel(ax, letter)
    fig.suptitle("Circuit cost vs accuracy: noise turns the monotone Trotter curve into a U-shaped trade-off", y=1.04, fontsize=10)
    fig.tight_layout()
    return fig


# ============================================================================= supplementary figures
def figS_attenuation(data: Dict[str, Any]) -> plt.Figure:
    """Mirror-circuit prediction of the noise-induced bias vs the true bias."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    noises = sorted({r["noise"] for r in data["rows"]})
    for ax, key, title in ((axes[0], "bias_mirror", "depth-matched mirror circuits (5 circuits)"),
                           (axes[1], "bias_bound", "calibration-only light-cone bound (0 circuits)")):
        for nz, c, mk in zip(noises, [BLUE, ORANGE, AQUA, VIOLET, MAGENTA], ["o", "s", "^", "D", "v"]):
            sub = [r for r in data["rows"] if r["noise"] == nz]
            ax.loglog([r["bias_true"] for r in sub], [r[key] for r in sub], ls="none", marker=mk, color=c, alpha=0.8, mfc="white", label=nz)
        lim = [2e-3, 1.0]
        ax.plot(lim, lim, color=INK, lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("True noise-induced bias (RMSE)"); ax.set_ylabel("Predicted bias"); ax.set_title(title, fontsize=8.5, color=INK2)
    axes[0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Validation of the attenuation model (no exact reference is used by the predictor)", y=1.03, fontsize=10)
    fig.tight_layout()
    return fig


def figS_symmetry(data: Dict[str, Any]) -> plt.Figure:
    """Symmetry verification: error reduction and acceptance."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    rows = sorted(data["rows"], key=lambda r: r["cz"] * r["p2"])
    x = np.array([r["cz"] * r["p2"] for r in rows])
    axes[0].loglog(x, [r["rmse_X_raw"] for r in rows], ls="none", marker="o", color=MUTED, mfc="white", label="raw")
    axes[0].loglog(x, [r["rmse_X_sv"] for r in rows], ls="none", marker="s", color=ORANGE, label="parity post-selected")
    axes[0].set_xlabel("Expected number of faults  ε × (CZ count)"); axes[0].set_ylabel(r"RMSE of $\langle X_i\rangle$"); axes[0].legend()
    axes[1].semilogx(x, [r["acceptance"] for r in rows], ls="none", marker="s", color=ORANGE)
    axes[1].axhline(0.5, color=MUTED, lw=0.8, ls=":"); axes[1].text(x.min(), 0.515, "fully depolarized limit", fontsize=7, color=MUTED)
    axes[1].set_xlabel("Expected number of faults  ε × (CZ count)"); axes[1].set_ylabel("Acceptance rate (kept shots)")
    fig.suptitle(f"Symmetry verification with P = ∏X_i  (|+…+⟩ initial state, X-basis readout, N = {data['n']})", y=1.03, fontsize=10)
    fig.tight_layout()
    return fig


def fig_official_correlations(data: Dict[str, Any]) -> plt.Figure:
    """Light-cone spreading of connected correlations (official beginner task)."""
    set_style()
    cor = data["correlations"]
    n = cor["n"]; times = np.array(cor["times"]); Cc = np.array(cor["connected_from_centre"])
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    vmax = np.max(np.abs(Cc))
    im = axes[0].pcolormesh(np.arange(n) - n // 2, times, Cc, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest")
    axes[0].plot([-2 * t_ for t_ in times], times, color=INK, lw=0.8, ls="--"); axes[0].plot([2 * t_ for t_ in times], times, color=INK, lw=0.8, ls="--")
    axes[0].set_xlim(-n // 2 - 0.5, n - n // 2 - 0.5); axes[0].grid(False)
    axes[0].set_xlabel(f"Distance j − {n // 2} from the centre"); axes[0].set_ylabel("Time t")
    axes[0].set_title(r"Connected correlation $\langle Z_cZ_j\rangle_c$ (dashed: v = 2J)", fontsize=8.5, color=INK2)
    fig.colorbar(im, ax=axes[0], pad=0.02)
    axes[1].plot(times, cor["Mz"], color=BLUE, label=r"$M_z(t)$"); axes[1].plot(times, cor["entropy_bits"], color=ORANGE, ls="--", label="half-chain entropy (bits)")
    axes[1].set_xlabel("Time t"); axes[1].legend(); axes[1].set_title(f"Exact dynamics, N = {n}", fontsize=8.5, color=INK2)
    fig.tight_layout()
    return fig


def fig_recover_curve(data: Dict[str, Any]) -> plt.Figure:
    """Magnetisation curve under device-like noise: raw tutorial rule vs mitigated vs NAT + EM."""
    set_style()
    rows = sorted(data["rows"], key=lambda r: r["t"])
    t = np.array([0.0] + [r["t"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axes[0]
    ax.plot(t, [1.0] + [r["Mz_exact"] for r in rows], color=INK, lw=1.8, label="exact")
    sty = {data["methods"][0]: (MUTED, "o", "white"), data["methods"][1]: (AQUA, "^", AQUA), data["methods"][2]: (ORANGE, "s", ORANGE)}
    for m, (c, mk, mfc) in sty.items():
        ax.errorbar(t[1:], [r["Mz_mean"][m] for r in rows], yerr=[r["Mz_std"][m] for r in rows], color=c, marker=mk, mfc=mfc, ms=3.8,
                    lw=1.0, elinewidth=0.7, capsize=1.5, label=m)
    ax.set_xlabel("Time t"); ax.set_ylabel(r"Magnetization $M_z(t)$"); ax.legend(); _panel(ax, "a")
    ax = axes[1]
    for m, (c, mk, mfc) in sty.items():
        ax.semilogy(t[1:], [r["loss_mean"][m] for r in rows], color=c, marker=mk, mfc=mfc, ms=3.8, lw=1.1, label=m)
    ax.set_xlabel("Time t"); ax.set_ylabel(r"RMSE of $\langle Z_i\rangle$, $\langle Z_iZ_{i+1}\rangle$"); _panel(ax, "b")
    fig.suptitle(f"Recovering TFIM dynamics under noise (N = {data['n']}, {data['noise']}, {data['budget']} shots per point)", y=1.03, fontsize=10)
    fig.tight_layout()
    return fig
