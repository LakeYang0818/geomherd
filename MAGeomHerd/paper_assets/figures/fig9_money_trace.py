"""Fig 9 — Money-trace exemplar on a single CWS supercritical seed.

§4.2 illustrative figure. Four panels in a $2\\times 2$ grid sharing the
time axis (a,b top; c,d bottom):
  (a) per-agent action heatmap, $N$ rows $\\times$ $T$ columns,
      colour $\\in \\{-1, 0, +1\\}$ (sell / hold / buy);
  (b) asset price $P(t)$;
  (c) headline geometric scalar $\\bar\\kappa_{OR}^{+}(t)$ with the
      one-sided CUSUM alarm $\\tau_{\\mathrm{sing}}$ marked;
  (d) order parameter $V_a(t)$ with the herding event $\\tau^\\star$
      marked at the $\\theta_{\\mathrm{event}}$ crossing.

Vertical guides for $\\tau_{\\mathrm{sing}}$ and $\\tau^\\star$ run
through every panel so the reader can read the lead time $\\Delta =
\\tau^\\star - \\tau_{\\mathrm{sing}}$ off the figure directly.

Data hook (optional, for REALIZED badge):
    MAGeomHerd/paper_assets/data/fig9_money_trace.json
schema:
    {
      "source": "computed",
      "seed": <int>,
      "kappa_over_kc": <float>,
      "actions": [[a_{i,t}, ...], ...],     # shape (N, T), values in {-1, 0, 1}
      "price":   [P_0, P_1, ...],           # length T+1
      "kappa_pos_mean":  [k_0, k_1, ...],   # length T (NaN allowed pre-baseline)
      "v_a":            [v_0, v_1, ...],    # length T
      "tau_sing": <int>,                    # alarm step
      "tau_star": <int>,                    # event step
      "theta_geom": <float>,
      "theta_event": <float>
    }
When the file is absent the script renders a schematic version that
matches the dynamics described in §3 and §4.2 (binding badge).

Output: paper/figures/fig9_money_trace.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    PAPER_ASSETS_DATA,
    REPO_ROOT,
    render_status_badge,
    save_figure,
    setup_mpl,
    status_badges_enabled,
)


# ---------------------------------------------------------------------------
# Data: optional real-trajectory load, otherwise schematic
# ---------------------------------------------------------------------------

def _load_optional_trace():
    path = PAPER_ASSETS_DATA / "fig9_money_trace.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if data.get("source") != "computed":
        return None
    needed = ("actions", "price", "kappa_pos_mean", "v_a",
              "tau_sing", "tau_star")
    if not all(k in data for k in needed):
        return None
    return data


def _dense_kappa_from_snaps(snap_times, kappa_snap, T: int):
    import numpy as np

    kd = np.full(int(T), np.nan, dtype=np.float64)
    st = snap_times.astype(int)
    for i in range(len(st)):
        if 0 <= st[i] < T:
            kd[st[i]] = float(kappa_snap[i])
    last = np.nan
    for i in range(T):
        if np.isfinite(kd[i]):
            last = kd[i]
        elif np.isfinite(last):
            kd[i] = last
    finite_idx = np.where(np.isfinite(kd))[0]
    if len(finite_idx) and finite_idx[0] > 0:
        kd[: int(finite_idx[0])] = kd[int(finite_idx[0])]
    if len(finite_idx) == 0:
        kd[:] = 0.0
    return kd


def _try_load_v34d_trace_npz():
    """Prefer ``v34d_traces_cache`` NPZ + ``E1_v34d_cws_binary/raw_results.json``."""
    import numpy as np

    v34d = REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary"
    cache = REPO_ROOT / "MAGeomHerd/results/v34d_traces_cache"
    raw_path = v34d / "raw_results.json"
    if not (raw_path.exists() and cache.is_dir()):
        return None
    try:
        raw = json.loads(raw_path.read_text())
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, list):
        return None

    for row in raw:
        if not isinstance(row, dict) or not row.get("ok", True):
            continue
        if str(row.get("substrate", "")).lower() != "cws":
            continue
        sv = float(row.get("sweep_value", 0.0))
        if sv < 1.0:
            continue
        seed = int(row.get("seed", -1))
        et = int(row.get("event_t", -1) or -1)
        if seed < 0 or et < 0:
            continue
        npz_path = cache / f"seed_{seed:03d}_sweep_{sv:.2f}.npz"
        if not npz_path.exists():
            continue
        try:
            z = np.load(npz_path)
            actions = np.asarray(z["actions"], dtype=np.int8)
            prices = np.asarray(z["prices"], dtype=np.float64)
            kappa_snap = np.asarray(z["kappa_pos_mean"], dtype=np.float64)
            snap_times = np.asarray(z["snap_times"], dtype=np.int32)
        except Exception:
            continue
        if actions.ndim != 2:
            continue
        T, N = actions.shape
        if prices.shape[0] != T + 1:
            continue
        diags = row.get("diags") or row.get("diagnostics") or {}
        gkb = diags.get("geomherd_kappa_bar") or {}
        alarm_t = gkb.get("alarm_t")
        if alarm_t is None:
            continue
        tau_sing = int(alarm_t)
        tau_star = int(et)
        if not (0 <= tau_sing < T and 0 <= tau_star < T):
            continue
        kappa_dense = _dense_kappa_from_snaps(snap_times, kappa_snap, T)
        pos_frac = (actions == 1).sum(axis=1) / float(N)
        neg_frac = (actions == -1).sum(axis=1) / float(N)
        v_a = np.maximum(pos_frac, neg_frac)
        actions_nt = actions.T.copy()
        return {
            "source": "computed",
            "seed": seed,
            "kappa_over_kc": sv,
            "actions": actions_nt,
            "price": prices[:, 0].astype(float),
            "kappa_pos_mean": kappa_dense.astype(float),
            "v_a": v_a.astype(float),
            "tau_sing": tau_sing,
            "tau_star": tau_star,
            "theta_geom": 0.30,
            "theta_event": 0.50,
        }
    return None


def _schematic_trace(rng, N=66, T=1200,
                     baseline_T=350, tau_sing=428, tau_star=700,
                     theta_geom=0.30, theta_event=0.50):
    """Build an illustrative single-trajectory trace whose dynamics
    match the §4.2 narrative: V_a stable ~0.05 through baseline, then
    the agent-graph CUSUM fires at tau_sing while V_a is still flat,
    then V_a accelerates past theta_event at tau_star.
    """
    import numpy as np

    t = np.arange(T)

    # Order parameter V_a(t): logistic ramp centred at tau_star
    width = 60.0
    v_signal = 1.0 / (1.0 + np.exp(-(t - tau_star) / width))
    v_a = 0.05 + (0.92 - 0.05) * v_signal
    v_a += rng.normal(0, 0.01, size=T)
    v_a = np.clip(v_a, 0.0, 1.0)

    # κ̄⁺_OR(t): rises slightly earlier than V_a, more gradually,
    # with ~ tau_sing - tau_star_geom_lead lead.
    kappa_lead = (tau_star - tau_sing) + 100  # κ̄⁺ starts rising before alarm
    kappa_signal = 1.0 / (1.0 + np.exp(-(t - (tau_star - kappa_lead)) / 90.0))
    kappa = 0.02 + (0.42 - 0.02) * kappa_signal
    kappa += rng.normal(0, 0.014, size=T)
    # Pre-baseline window has too few edges for a stable mean; mark NaN
    kappa_full = kappa.copy()
    kappa_full[:baseline_T // 2] = np.nan

    # Asset price P(t): geometric Brownian motion with herding-driven drift
    drift = 0.00005 + 0.0015 * v_signal
    sigma_price = 0.012 * (1.0 + 1.8 * v_signal)  # vol clustering
    eps = rng.normal(0, 1.0, size=T)
    log_returns = drift + sigma_price * eps
    price = 100.0 * np.exp(np.cumsum(log_returns))
    price = np.concatenate(([100.0], price))  # length T+1

    # Per-agent actions in {-1, 0, +1}: drift toward the dominant action
    # following V_a; agents at baseline are uncorrelated.
    p_align = v_a  # probability of aligning with the dominant direction
    dominant = np.where(t > tau_star - width, +1, +1)  # buy-side cascade
    agent_actions = np.zeros((N, T), dtype=np.int8)
    for i in range(N):
        roll = rng.random(T)
        # baseline: ~33% buy, ~33% sell, ~33% hold per agent (independent)
        baseline = rng.choice([-1, 0, +1], size=T, p=[0.33, 0.34, 0.33])
        # cascade: aligned with dominant
        aligned = dominant
        agent_actions[i] = np.where(roll < p_align, aligned, baseline)

    return {
        "actions": agent_actions,
        "price": price,
        "kappa_pos_mean": kappa_full,
        "v_a": v_a,
        "tau_sing": int(tau_sing),
        "tau_star": int(tau_star),
        "theta_geom": float(theta_geom),
        "theta_event": float(theta_event),
        "kappa_over_kc": 1.8,  # supercritical
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def main() -> int:
    plt = setup_mpl()
    import numpy as np
    from matplotlib.colors import ListedColormap, BoundaryNorm

    # ---- Data ------------------------------------------------------------
    loaded = _load_optional_trace()
    if loaded is None:
        loaded = _try_load_v34d_trace_npz()
    if loaded is not None:
        actions = np.asarray(loaded["actions"], dtype=np.int8)
        price = np.asarray(loaded["price"], dtype=float)
        kappa = np.asarray(loaded["kappa_pos_mean"], dtype=float)
        v_a = np.asarray(loaded["v_a"], dtype=float)
        tau_sing = int(loaded["tau_sing"])
        tau_star = int(loaded["tau_star"])
        theta_geom = float(loaded.get("theta_geom", 0.30))
        theta_event = float(loaded.get("theta_event", 0.50))
        seed = loaded.get("seed", "?")
        kappa_over_kc = loaded.get("kappa_over_kc", "?")
        status = "realized"
    else:
        rng = np.random.default_rng(20260505)
        d = _schematic_trace(rng)
        actions = d["actions"]
        price = d["price"]
        kappa = d["kappa_pos_mean"]
        v_a = d["v_a"]
        tau_sing = d["tau_sing"]
        tau_star = d["tau_star"]
        theta_geom = d["theta_geom"]
        theta_event = d["theta_event"]
        seed = "schematic"
        kappa_over_kc = d["kappa_over_kc"]
        status = "binding"

    N, T = actions.shape
    t_axis = np.arange(T)
    delta = tau_star - tau_sing

    # ---- Figure layout (2×2: halves stacked height vs. 4×1) --------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.6, 4.65),
        sharex=True,
        gridspec_kw={"height_ratios": [1.45, 1.0], "width_ratios": [1.12, 1.0]},
    )
    ax_h, ax_p = axes[0, 0], axes[0, 1]
    ax_k, ax_v = axes[1, 0], axes[1, 1]
    axes_flat = axes.ravel()

    # (a) Per-agent action heatmap ---------------------------------------
    cmap_act = ListedColormap(["#c62828", "#eceff1", "#1565c0"])  # sell, hold, buy
    norm_act = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap_act.N)
    ax_h.imshow(
        actions, aspect="auto", origin="lower",
        cmap=cmap_act, norm=norm_act, interpolation="nearest",
        extent=(0, T, 0, N),
    )
    ax_h.set_ylabel(r"agent $i$")
    ax_h.set_yticks([0, N // 2, N])
    ax_h.set_title(
        rf"(a) Per-agent action stream  ($N = {N}$ agents, "
        rf"$\kappa/\kappa_c = {kappa_over_kc}$)", loc="left", fontsize=9,
    )
    # Inline legend strip in the lower-left of the heatmap, on a translucent
    # background so it doesn't fight the title or the event guides.
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#c62828", ec="none"),
        plt.Rectangle((0, 0), 1, 1, fc="#eceff1", ec="#90a4ae", lw=0.4),
        plt.Rectangle((0, 0), 1, 1, fc="#1565c0", ec="none"),
    ]
    ax_h.legend(legend_handles, ["sell", "hold", "buy"],
                loc="lower left", fontsize=7, ncol=3,
                frameon=True, framealpha=0.85, edgecolor="#cfd8dc",
                bbox_to_anchor=(0.0, 0.0))

    # (b) Asset price ----------------------------------------------------
    ax_p.plot(np.arange(len(price)), price, color="#37474f", lw=1.0)
    ax_p.set_ylabel(r"$P(t)$")
    ax_p.set_title(r"(b) Asset price", loc="left", fontsize=9)
    ax_h.tick_params(labelbottom=False)
    ax_p.tick_params(labelbottom=False)

    # (c) κ̄⁺_OR with alarm ----------------------------------------------
    ax_k.plot(t_axis, kappa, color="#1565c0", lw=1.2)
    ax_k.axhline(theta_geom, color="#b71c1c", lw=0.7, ls="--", alpha=0.7)
    ax_k.text(T - 5, theta_geom, rf"$\theta_{{\rm geom}}={theta_geom}$",
              ha="right", va="bottom", fontsize=7, color="#b71c1c")
    ax_k.set_ylabel(r"$\bar\kappa_{OR}^{+}(t)$")
    ax_k.set_title(r"(c) Headline geometric scalar with CUSUM alarm",
                   loc="left", fontsize=9)
    finite = np.isfinite(kappa)
    if finite.any():
        ymax = float(np.nanmax(kappa))
        ax_k.set_ylim(-0.05, ymax * 1.15 + 0.05)

    # (d) Order parameter V_a --------------------------------------------
    ax_v.plot(t_axis, v_a, color="#2e7d32", lw=1.2)
    ax_v.axhline(theta_event, color="#b71c1c", lw=0.7, ls="--", alpha=0.7)
    ax_v.text(T - 5, theta_event, rf"$\theta_{{\rm event}}={theta_event}$",
              ha="right", va="bottom", fontsize=7, color="#b71c1c")
    ax_v.set_ylabel(r"$V_a(t)$")
    ax_v.set_title(r"(d) Order parameter (herding event at threshold cross)",
                   loc="left", fontsize=9)
    ax_v.set_ylim(0.0, 1.0)
    ax_k.set_xlabel(r"simulator step $t$")

    # ---- Vertical event guides through every panel ---------------------
    for ax in axes_flat:
        ax.axvline(tau_sing, color="#1565c0", lw=1.0, ls="-", alpha=0.85)
        ax.axvline(tau_star, color="#b71c1c", lw=1.0, ls="-", alpha=0.85)

    # Event labels next to their vertical guides on the V_a panel.
    ax_v.text(tau_sing - 8, 0.92,
              rf"$\tau_{{\rm sing}} = {tau_sing}$",
              ha="right", va="top", fontsize=7, color="#1565c0",
              bbox=dict(boxstyle="round,pad=0.18", fc="#fafafa",
                        ec="#cfd8dc", lw=0.6))
    ax_v.text(tau_star + 8, 0.92,
              rf"$\tau^\star = {tau_star}$",
              ha="left", va="top", fontsize=7, color="#b71c1c",
              bbox=dict(boxstyle="round,pad=0.18", fc="#fafafa",
                        ec="#cfd8dc", lw=0.6))

    # Lead-time annotation arrow on V_a panel
    ax_v.annotate(
        "", xy=(tau_star, 0.18), xytext=(tau_sing, 0.18),
        arrowprops=dict(arrowstyle="<->", color="#424242", lw=0.8),
    )
    ax_v.text((tau_sing + tau_star) / 2, 0.24,
              rf"$\Delta = {delta}$ steps",
              ha="center", va="bottom", fontsize=7,
              color="#424242", weight="bold",
              bbox=dict(boxstyle="round,pad=0.18", fc="#fafafa", ec="#cfd8dc",
                        lw=0.6))

    fig.suptitle(
        r"Money trace: agent-graph alarm fires before the order parameter crosses",
        fontsize=10, y=0.995,
    )
    if status_badges_enabled():
        fig.text(
            0.01,
            0.005,
            f"seed: {seed}",
            fontsize=6,
            color="#666666",
            style="italic",
        )

    render_status_badge(ax_h, status, loc="upper right")

    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    save_figure(fig, "fig9_money_trace")
    plt.close(fig)
    print(f"  fig9_money_trace.png ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
