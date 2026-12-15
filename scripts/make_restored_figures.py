#!/usr/bin/env python3
"""Data and drawings for the figures of the submission that had no generating script.

The submitted Figure 3 (effective vocabulary; Vicsek) and the two appendix figures
(agent-graph snapshots; the trace of one run) were drawn without a script in the
code package. This script recomputes each of them from the released pipeline, so
every plotted value has a result file:

veff      The all-edge mean kappa_bar(t) (d = w, the headline statistic) over the whole
          run and the effective action vocabulary V_eff(t) = exp H(p_t), p_t the pooled
          histogram of the actions in the same window (Section 2.4), on the 96 held-out
          runs with an event whose pre-event geometry is cached for the matched-FAR
          analysis (results_camera_ready/geometry/lead). Per-run series go to
          results_camera_ready/restored/veff/.
vicsek    The Vicsek protocol of the submitted appendix, run through the released
          substrate (experiments/E13_vicsek_transfer/config_submitted_protocol.yaml):
          N = 600, eta in {0.5, 1.0, 1.6, 2.0, 2.5} rad, 20 seeds, T = 1000, a k-NN
          (k = 10) binary agreement graph on windows of 50 steps, one snapshot every
          50 steps. The event is the first step after a 50-step warm-up at which the
          polarisation V_a exceeds 0.5 for three consecutive steps; a run is scored by
          kappa_bar on the last snapshot at or before its event, and a run without an
          event at the median event time of the runs that have one.
summarise Writes results_camera_ready/veff_xcorr.csv, vicsek_protocol.csv and
          restored_summary.json.
figures   Draws figures/fig3_restored.pdf, figures/figA_snapshots.pdf and
          figures/figA_trace.pdf (Figure 1 is scripts/make_fig_trace.py).

    python scripts/make_restored_figures.py veff --workers 2      # ~10 min
    python scripts/make_restored_figures.py vicsek --workers 2    # ~3 min
    python scripts/make_restored_figures.py summarise
    python scripts/make_restored_figures.py figures
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph  # noqa: E402
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, simulate  # noqa: E402
from geomherd.signals.veff import veff_actions_trajectory  # noqa: E402

CWS_CFG = ROOT / "experiments/E02_lead_time_cws_recall/config_submission.yaml"
VIC_CFG = ROOT / "experiments/E13_vicsek_transfer/config_submitted_protocol.yaml"
LEAD_DIR = ROOT / "results_camera_ready/geometry/lead"
OUT = ROOT / "results_camera_ready"   # --out overrides (e.g. a writable copy)
LAGS = np.arange(-8, 9)            # snapshots; one snapshot = 10 steps on CWS
N_BOOT = 10_000
ETA_RAD = (0.5, 1.0, 1.6, 2.0, 2.5)
WARMUP, CONSEC = 50, 3

_S: dict = {}


def _graph_tools(cfg):
    a = cfg.alarm_rule
    ag = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    orc = OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,
                                 sinkhorn_reg=a.curvature.sinkhorn_reg,
                                 sinkhorn_max_iter=a.curvature.sinkhorn_max_iter)
    return a, ag, orc


def kappa_bar(orc, W) -> tuple[float, int]:
    K = orc.compute(W)
    v = K[np.triu_indices(W.shape[0], 1)]
    v = v[np.isfinite(v)]
    return (float(v.mean()) if v.size else float("nan")), int(v.size)


# ------------------------------------------------------------------ V_eff (CWS)
def veff_run(job):
    sv, seed, path = job
    if "cws" not in _S:
        _S["cws"] = ExperimentConfig.load(CWS_CFG)
    cfg = _S["cws"]
    a, ag, orc = _graph_tools(cfg)
    out = simulate(cfg, sv, seed)
    A = out.actions
    times = np.arange(ag.window, A.shape[0] + 1, a.snap_every)
    kb = np.array([kappa_bar(orc, build_agent_graph(A[t - ag.window:t], ag))[0] for t in times])
    ve = veff_actions_trajectory(A, window=ag.window, step=a.snap_every,
                                 null_action=ag.null_action)
    assert np.array_equal(ve["snap_times"], times)
    np.savez(path, times=times, kappa_bar=kb, veff=ve["veff"],
             event_t=int(out.event_time(cfg.substrate.theta_event)))
    return path


def lead_runs() -> list[tuple[float, int]]:
    runs = []
    for f in sorted(LEAD_DIR.glob("*.npz")):
        sv, seed = float(f.stem.split("_")[0][1:]), int(f.stem.split("_s")[1])
        runs.append((sv, seed))
    return runs


def xcorr(k: np.ndarray, v: np.ndarray, lags=LAGS) -> np.ndarray:
    """r(l) = corr(k_t, v_{t+l}); l > 0 means kappa_bar moves first."""
    r = np.full(lags.size, np.nan)
    n = k.size
    for i, l in enumerate(lags):
        if l >= 0:
            x, y = k[:n - l], v[l:]
        else:
            x, y = k[-l:], v[:n + l]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 3 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            r[i] = float(np.corrcoef(x[ok], y[ok])[0, 1])
    return r


def summarise_veff(step: int = 10) -> tuple[pd.DataFrame, dict]:
    d = OUT / "restored/veff"
    files = sorted(d.glob("*.npz"))
    R = {"level": [], "diff": []}
    for f in files:
        z = np.load(f)
        k, v = z["kappa_bar"], z["veff"]
        R["level"].append(xcorr(k, v))
        R["diff"].append(xcorr(np.diff(k), np.diff(v)))
    rows, info = [], {"n_runs": len(files)}
    rng = np.random.default_rng(0)
    for kind, mats in R.items():
        M = np.vstack(mats)
        m = np.nanmean(M, axis=0)
        idx = rng.integers(0, M.shape[0], size=(N_BOOT, M.shape[0]))
        boot = np.nanmean(M[idx], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for l, mm, a_, b_ in zip(LAGS, m, lo, hi):
            rows.append({"series": kind, "lag_steps": int(l * step), "mean_r": mm,
                         "ci_lo": a_, "ci_hi": b_, "n_runs": M.shape[0]})
        j = int(np.nanargmax(np.abs(m)))
        info[kind] = {"r_lag0": float(m[LAGS == 0][0]),
                      "r_lag0_ci": [float(lo[LAGS == 0][0]), float(hi[LAGS == 0][0])],
                      "peak_lag_steps": int(LAGS[j] * step), "peak_r": float(m[j]),
                      "frac_runs_negative_lag0": float(np.mean(M[:, LAGS == 0][:, 0] < 0))}
    return pd.DataFrame(rows), info


# ----------------------------------------------------------------- Vicsek
def vicsek_event(V: np.ndarray, theta: float) -> int:
    above = np.asarray(V) > theta
    for t in range(WARMUP, above.size - CONSEC + 1):
        if above[t:t + CONSEC].all():
            return t
    return -1


def vicsek_run(job):
    sv, seed, path = job
    if "vic" not in _S:
        _S["vic"] = ExperimentConfig.load(VIC_CFG)
    cfg = _S["vic"]
    a, ag, orc = _graph_tools(cfg)
    out = simulate(cfg, sv, seed)
    V = np.asarray(out.order_parameter, dtype=float)
    ev = vicsek_event(V, cfg.substrate.theta_event)
    times = np.arange(ag.window, out.actions.shape[0] + 1, a.snap_every)
    # every snapshot, so a run without an event can be scored at any pseudo-event time
    kb, ne = [], []
    for t in times:
        k, n = kappa_bar(orc, build_agent_graph(out.actions[t - ag.window:t], ag))
        kb.append(k)
        ne.append(n)
    np.savez(path, times=times, kappa_bar=np.asarray(kb), n_edges=np.asarray(ne),
             event_t=ev, order_parameter=V)
    return path


def summarise_vicsek() -> tuple[pd.DataFrame, dict]:
    d = OUT / "restored/vicsek"
    recs = []
    for f in sorted(d.glob("*.npz")):
        z = np.load(f)
        sv, seed = float(f.stem.split("_")[0][1:]), int(f.stem.split("_s")[1])
        recs.append((sv, seed, z))
    evs = [int(z["event_t"]) for *_, z in recs if int(z["event_t"]) >= 0]
    pseudo = int(np.median(evs)) if evs else -1
    rows = []
    for sv, seed, z in recs:
        ev = int(z["event_t"])
        t_score = ev if ev >= 0 else pseudo
        times = z["times"]
        j = np.flatnonzero(times <= t_score)
        j = int(j[-1]) if j.size else 0
        rows.append({"eta_rad": round(sv * 2 * np.pi, 3), "eta_ratio": sv, "seed": seed,
                     "event_t": ev, "has_event": ev >= 0, "score_t": int(times[j]),
                     "kappa_bar": float(z["kappa_bar"][j]), "n_edges": int(z["n_edges"][j]),
                     "Va_final": float(z["order_parameter"][-1])})
    df = pd.DataFrame(rows).sort_values(["eta_rad", "seed"])
    rng = np.random.default_rng(0)
    per = []
    for e, g in df.groupby("eta_rad"):
        x = g.kappa_bar.to_numpy()
        b = np.median(rng.choice(x, size=(N_BOOT, x.size)), axis=1)
        per.append({"eta_rad": e, "median": float(np.median(x)),
                    "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                    "event_share": float(g.has_event.mean()), "n": int(len(g))})
    from scipy.stats import spearmanr
    rho = float(spearmanr(df.eta_rad, df.kappa_bar).correlation)
    perm = np.array([spearmanr(df.eta_rad, rng.permutation(df.kappa_bar.to_numpy())).correlation
                     for _ in range(10_000)])
    p = float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (perm.size + 1))
    meds = [q["median"] for q in per]
    info = {"pseudo_event_t": pseudo, "per_eta": per, "spearman_rho": rho,
            "spearman_perm_p": p, "n_perm": int(perm.size),
            "monotone_decreasing": bool(np.all(np.diff(meds) < 0)),
            "eta_c_code_rad": round(0.38 * 2 * np.pi, 2), "n_runs": int(len(df))}
    return df, info


# ------------------------------------------------------------------ drivers
def _pool(fn, jobs, workers):
    jobs = [j for j in jobs if not Path(j[-1]).exists()]
    print(f"{len(jobs)} runs to compute", flush=True)
    if not jobs:
        return
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            fn(j)
            print(f"{i}/{len(jobs)}", flush=True)
        return
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            if i % 5 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)


def cmd_veff(workers):
    d = OUT / "restored/veff"
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(sv, seed, str(d / f"k{sv:g}_s{seed:03d}.npz")) for sv, seed in lead_runs()]
    _pool(veff_run, jobs, workers)


def cmd_vicsek(workers):
    d = OUT / "restored/vicsek"
    d.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig.load(VIC_CFG)
    jobs = [(float(sv), int(seed), str(d / f"e{sv:g}_s{seed:03d}.npz"))
            for sv in cfg.substrate.sweep_values for seed in range(cfg.substrate.n_seeds)]
    _pool(vicsek_run, jobs, workers)


def cmd_summarise():
    xc, xi = summarise_veff()
    xc.to_csv(OUT / "veff_xcorr.csv", index=False)
    vd, vi = summarise_vicsek()
    vd.to_csv(OUT / "vicsek_protocol.csv", index=False)
    info = {"veff_xcorr": xi, "vicsek": vi}
    (OUT / "restored_summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ----------------------------------------------------------------- drawing
TRACE = (1.8, 76)          # the run of Figure 1 (lead equal to the rerun's median lead)
NEG, POS = "#b2182b", "#2166ac"


def _style():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mft", ROOT / "scripts/make_fig_trace.py")
    mft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mft)
    return mft


def trace_run():
    """The Figure 1 run: simulator output, snapshot times, kappa_bar, CUSUM alarm and event."""
    from geomherd.detectors.cusum import OneSidedCUSUM
    cfg = ExperimentConfig.load(CWS_CFG)
    a, ag, orc = _graph_tools(cfg)
    out = simulate(cfg, *TRACE)
    z = np.load(ROOT / "results_camera_ready/fig1_trace.npz")
    times, kb = z["times"], z["kappa_bar"]
    det = OneSidedCUSUM(direction="up", baseline_window=10, k_sigma=0.5, h_sigma=2.0)
    res = det.detect(kb)
    alarm = int(times[res.alarm_idx]) if res.fired else None
    tau = int(out.event_time(cfg.substrate.theta_event))
    return dict(cfg=cfg, a=a, ag=ag, orc=orc, out=out, times=times, kb=kb, res=res,
                det=det, alarm=alarm, tau=tau)


def curvature_graph(tr, t):
    """(W, K) of the agent graph on the window ending at step t."""
    ag, orc = tr["ag"], tr["orc"]
    W = build_agent_graph(tr["out"].actions[t - ag.window:t], ag)
    return W, orc.compute(W)


def draw_graph(ax, W, K, pos=None, vmax=0.5, node_size=3, lw=0.25, seed=1):
    import networkx as nx
    from matplotlib import cm, colors
    n = W.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu = np.argwhere(np.triu(W > 0, 1))
    G.add_edges_from(map(tuple, iu))
    if pos is None:
        pos = nx.spring_layout(G, seed=seed, weight=None, k=1.2 / np.sqrt(n), iterations=200)
    else:
        pos = nx.spring_layout(G, pos=pos, seed=seed, weight=None, k=1.2 / np.sqrt(n),
                               iterations=60)
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    import matplotlib
    cmap = matplotlib.colormaps["RdBu"]
    kv = np.array([K[i, j] for i, j in iu])
    order = np.argsort(np.abs(kv))           # strongest curvature drawn last
    for e in order:
        i, j = iu[e]
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color=cmap(norm(np.clip(kv[e], -vmax, vmax))), lw=lw,
                solid_capstyle="round", zorder=1)
    xy = np.array([pos[i] for i in range(n)])
    ax.scatter(xy[:, 0], xy[:, 1], s=node_size, c="#333333", lw=0, zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")
    return pos, norm, cmap


def fig_restored(out_dir: Path, fig_dir: Path):
    """Figure 3: (a) V_eff vs kappa_bar cross-correlation on CWS; (b) Vicsek."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mft = _style()
    plt.rcParams.update(mft.PLAIN_STYLE)
    xcall = pd.read_csv(out_dir / "veff_xcorr.csv")
    vd = pd.read_csv(out_dir / "vicsek_protocol.csv")
    info = json.loads((out_dir / "restored_summary.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(3.12, 1.45), gridspec_kw={"wspace": 0.62})
    fig.subplots_adjust(left=0.13, right=0.99, top=0.84, bottom=0.27)
    # (a)
    a0 = ax[0]
    for kind, col, lab, ylab in (("level", POS, "levels", -0.8), ("diff", "#e08214", "changes", -0.44)):
        xc = xcall[xcall.series == kind]
        from matplotlib.colors import to_rgb
        band = tuple(0.75 + 0.25 * c for c in to_rgb(col))   # 25% tint, no transparency
        a0.fill_between(xc.lag_steps, xc.ci_lo, xc.ci_hi, color=band, lw=0)
        a0.plot(xc.lag_steps, xc.mean_r, color=col, lw=0.9)
        a0.text(0, ylab, lab, color=col, ha="center", va="center",
                fontsize=plt.rcParams["legend.fontsize"])
    a0.axhline(0, color="#999999", lw=0.5)
    a0.axvline(0, color="#999999", lw=0.5, ls=":", ymax=0.55)
    a0.set_xlabel(r"lag $\ell$ (steps)", labelpad=1)
    a0.set_ylabel(r"corr$(\bar\kappa_t, V_{\mathrm{eff},t+\ell})$", labelpad=1)
    a0.set_title("CWS: vocabulary")
    a0.set_xticks([-80, 0, 80])
    a0.set_ylim(-1.0, 0.05)
    # (b)
    a1 = ax[1]
    rng = np.random.default_rng(0)
    etas = sorted(vd.eta_rad.unique())
    for e in etas:
        g = vd[vd.eta_rad == e]
        a1.scatter(e + rng.uniform(-0.06, 0.06, len(g)), g.kappa_bar, s=2, c="#bbbbbb", lw=0,
                   zorder=1)
    per = info["vicsek"]["per_eta"]
    x = [q["eta_rad"] for q in per]
    m = [q["median"] for q in per]
    lo = [q["median"] - q["ci"][0] for q in per]
    hi = [q["ci"][1] - q["median"] for q in per]
    a1.errorbar(x, m, yerr=[lo, hi], color=POS, lw=0.9, marker="o", ms=2.5, capsize=1.5,
                zorder=3)
    a1.axvline(info["vicsek"]["eta_c_code_rad"], color="#999999", lw=0.6, ls="--")
    a1.set_xlabel(r"noise $\eta$ (rad)", labelpad=1)
    a1.set_ylabel(r"$\bar\kappa_{OR}$ at event", labelpad=1)
    a1.set_title("Vicsek")
    a1.set_xticks([0.5, 1.5, 2.5])
    for a_, letter in zip(ax, "ab"):
        p = a_.get_position()
        fig.text(p.x0 - 0.12, p.y1 + 0.05, letter, fontweight="bold",
                 fontsize=plt.rcParams["font.size"] + 1, ha="left", va="bottom")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig3_restored.pdf", facecolor="white")
    plt.close(fig)


def fig_snapshots(fig_dir: Path, tr=None):
    """Appendix: the agent graph of the Figure 1 run at four times, edges coloured by kappa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mft = _style()
    plt.rcParams.update(mft.PLAIN_STYLE)
    tr = tr or trace_run()
    times = tr["times"]
    t_tau = int(times[times <= tr["tau"]][-1])
    stamps = [(int(times[0]), "first window"), (int(times[9]), "end of baseline"),
              (tr["alarm"], "CUSUM alarm"), (t_tau, r"last window before $\tau^\star$")]
    fig, ax = plt.subplots(2, 2, figsize=(5.6, 4.6))
    fig.subplots_adjust(left=0.02, right=0.84, top=0.91, bottom=0.03, wspace=0.08, hspace=0.22)
    pos = None
    for a_, (t, label) in zip(ax.ravel(), stamps):
        W, K = curvature_graph(tr, t)
        pos, norm, cmap = draw_graph(a_, W, K, pos=pos, vmax=0.5, node_size=6, lw=0.3)
        kv = K[np.triu_indices(W.shape[0], 1)]
        kv = kv[np.isfinite(kv)]
        a_.set_title(f"$t={t}$, {label}\n{kv.size} edges, " + r"$\bar\kappa_{OR}$" +
                     f" = {kv.mean():.2f}", fontsize=7, loc="center")
    from matplotlib.cm import ScalarMappable
    cax = fig.add_axes([0.88, 0.25, 0.02, 0.5])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
    cb.set_label(r"$\kappa_{OR}(i,j;t)$")
    fig.savefig(fig_dir / "figA_snapshots.pdf", facecolor="white")
    plt.close(fig)


def fig_trace(fig_dir: Path, tr=None):
    """Appendix: the Figure 1 run in full -- actions, prices, kappa_bar with the alarm, V_a."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    mft = _style()
    plt.rcParams.update(mft.PLAIN_STYLE)
    tr = tr or trace_run()
    out, times, kb, res = tr["out"], tr["times"], tr["kb"], tr["res"]
    A = np.asarray(out.actions)
    T, N = A.shape
    codes = np.unique(A)
    idx = np.searchsorted(codes, A)
    pal = ["#67001f", "#b2182b", "#d6604d", "#f4a582", "#92c5de", "#4393c3", "#2166ac", "#053061"]
    fig, ax = plt.subplots(2, 2, figsize=(5.6, 3.3), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.12, wspace=0.28, hspace=0.38)
    ax[0, 0].imshow(idx.T, aspect="auto", interpolation="nearest",
                    cmap=ListedColormap(pal[:codes.size]), extent=[0, T, 0, N])
    ax[0, 0].set_ylabel("agent $i$")
    ax[0, 0].set_title(f"(a) Actions of the {N} agents ({codes.size} codes)")
    P = np.asarray(out.prices, dtype=float)
    for j in range(P.shape[1]):
        ax[0, 1].plot(np.arange(T), P[:, j], lw=0.6)
    ax[0, 1].set_ylabel("price")
    ax[0, 1].set_title(f"(b) Prices of the {P.shape[1]} assets")
    ax[1, 0].plot(times, kb, color=mft.ALARM, lw=0.9)
    ax[1, 0].axvspan(times[0], times[9], color="#e6e6e6", zorder=0)
    ax[1, 0].set_ylabel(r"$\bar\kappa_{OR}(t)$")
    ax[1, 0].set_title("(c) Mean edge statistic")
    V = np.asarray(out.order_parameter, dtype=float)
    ax[1, 1].plot(np.arange(T), V, color="#2e7d32", lw=0.8)
    ax[1, 1].axhline(tr["cfg"].substrate.theta_event, color=mft.EVENT, lw=0.6, ls="--")
    ax[1, 1].set_ylabel("$V_a(t)$")
    ax[1, 1].set_title("(d) Order parameter")
    for a_ in ax.ravel():
        if tr["alarm"] is not None:
            a_.axvline(tr["alarm"], color=mft.ALARM, lw=0.8)
        a_.axvline(tr["tau"], color=mft.EVENT, lw=0.8, ls=(0, (4, 2)))
        a_.set_xlim(0, T)
        a_.title.set_fontsize(7)
    for a_ in ax[1]:
        a_.set_xlabel("step $t$")
    if tr["alarm"] is not None:
        y = 0.28
        ax[1, 1].annotate("", xy=(tr["tau"], y), xytext=(tr["alarm"], y),
                          arrowprops=dict(arrowstyle="<->", lw=0.6, color="#333333",
                                          shrinkA=0, shrinkB=0))
        ax[1, 1].text(tr["tau"] + 25, y, f"{tr['tau'] - tr['alarm']} steps", ha="left",
                      va="center", fontsize=7)
    fig.savefig(fig_dir / "figA_trace.pdf", facecolor="white")
    plt.close(fig)


def draw_all(out_dir: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_restored(out_dir, fig_dir)
    tr = trace_run()
    fig_snapshots(fig_dir, tr)
    fig_trace(fig_dir, tr)
    print(f"wrote fig3_restored.pdf, figA_snapshots.pdf, figA_trace.pdf to {fig_dir}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["veff", "vicsek", "summarise", "figures"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="results root (default results_camera_ready)")
    ap.add_argument("--figdir", default=None, help="figure folder (default figures)")
    a = ap.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    figdir = Path(a.figdir) if a.figdir else ROOT / "figures"
    if a.part == "veff":
        cmd_veff(a.workers)
    elif a.part == "vicsek":
        cmd_vicsek(a.workers)
    elif a.part == "summarise":
        cmd_summarise()
    else:
        draw_all(OUT, figdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
