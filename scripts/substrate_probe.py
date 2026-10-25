
"""Can this substrate support a geometry claim at all? Answered before paying for one.

    python scripts/substrate_probe.py
    python scripts/substrate_probe.py --topology block --p-in 0.35 --p-out 0.02
    python scripts/substrate_probe.py --sweep-topology

Ollivier-Ricci curvature is the most expensive operation in the project, so the
question of whether the graph contains anything for it to find should be settled
with statistics that cost nothing. This script builds the action-agreement graph
directly from the substrate output and reports three numbers per configuration.

**1. Density against the order parameter (within trajectory).** The event label
is a global scalar, ``||mean sigma|| > theta``. Graph density is a monotone
function of pairwise opinion similarity, whose population mean is essentially
that same scalar squared. If the rank correlation is near 1, density is a
near-sufficient statistic for the label, every other graph functional is a
noisier transform of the same quantity, and no amount of transport can
systematically beat it. Measured on the shipped mean-field CWS config: median
Spearman 0.87 to 0.92 in the supercritical arms. That is the single number
that explains A7 and A14.

**2. Transitivity minus density.** For an Erdos-Renyi graph these are equal, so
the excess measures departure from an unstructured null. Do not over-read it:
ANY threshold graph on a latent similarity is clustered, so a large excess is
the generic signature of a geometric random graph rather than evidence of
mesoscale structure. Measured excess is +0.25 to +0.45 at every topology tried,
mean field included, which is why "add a coupling network" is not on its own a
fix.

**3. Event rate and eligibility.** A topology that decouples the population
stops producing global alignment, so the eligible set collapses and the runway
grid has nothing to grade. High modularity buys structure and spends events;
this prints the exchange rate before the compute is spent.

Cheap: no curvature, no cache, no config file.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from geomherd.substrates.cws import CwsParams, CwsSimulator, _normalise


def agreement_matrix(A: np.ndarray, null_action: int = 0) -> np.ndarray:
    """Share of the window each pair spent taking the identical action."""
    T, n = A.shape
    vals = np.unique(A)
    vals = vals[vals != null_action]
    W = np.zeros((n, n), dtype=float)
    for v in vals:
        ind = (A == v).astype(float)
        W += ind.T @ ind
    W /= max(T, 1)
    np.fill_diagonal(W, 0.0)
    return W


def graph_stats(W: np.ndarray, threshold: float = 0.25) -> dict:
    B = (W >= threshold).astype(float)
    np.fill_diagonal(B, 0.0)
    n = B.shape[0]
    iu = np.triu_indices(n, 1)
    q = float(B[iu].mean())
    tri = float(np.trace(B @ B @ B))
    deg = B.sum(axis=1)
    paths = float((deg * (deg - 1)).sum())
    trans = tri / paths if paths > 0 else float("nan")
    lc = _largest_component_frac(B)
    return {"density": q, "transitivity": trans, "transitivity_excess": trans - q,
            "largest_component_frac": lc, "mean_degree": float(deg.mean())}


def _largest_component_frac(B: np.ndarray) -> float:
    n = B.shape[0]
    seen = np.zeros(n, dtype=bool)
    best = 0
    for s in range(n):
        if seen[s]:
            continue
        stack, size = [s], 0
        seen[s] = True
        while stack:
            u = stack.pop()
            size += 1
            for v in np.flatnonzero(B[u] > 0):
                if not seen[v]:
                    seen[v] = True
                    stack.append(int(v))
        best = max(best, size)
    return best / n if n else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    def rk(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(v.size, dtype=float)
        r[o] = np.arange(1, v.size + 1, dtype=float)
        return r
    x, y = rk(a[m]), rk(b[m])
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))


def probe(params_kw: dict, sweep_values, n_seeds: int = 4, window: int = 100,
          snap_every: int = 20, threshold: float = 0.25,
          theta_event: float = 0.5) -> dict:
    rho, exc, dens, lcf, ev, nrun = [], [], [], [], 0, 0
    for kr in sweep_values:
        for s in range(n_seeds):
            p = CwsParams(kappa_ratio=float(kr), seed=1000 + s, **params_kw)
            o = CwsSimulator(p).simulate()
            nrun += 1
            ev += int(o.event_time(theta_event) >= 0)
            ts = np.arange(window, p.horizon + 1, snap_every)
            d, op = [], []
            for t in ts:
                st = graph_stats(agreement_matrix(o.actions[t - window:t]), threshold)
                d.append(st["density"])
                exc.append(st["transitivity_excess"])
                lcf.append(st["largest_component_frac"])
                op.append(float(o.order_parameter[t - window:t].mean()))
            d = np.asarray(d)
            dens.append(float(np.nanmean(d)))
            rho.append(_spearman(d, np.asarray(op)))
    return {
        "n_runs": nrun,
        "event_rate": ev / nrun if nrun else float("nan"),
        "spearman_density_vs_order_median": float(np.nanmedian(rho)),
        "spearman_density_vs_order_q10": float(np.nanpercentile(rho, 10)),
        "mean_density": float(np.nanmean(dens)),
        "transitivity_excess_median": float(np.nanmedian(exc)),
        "largest_component_frac_median": float(np.nanmedian(lcf)),
    }


def _fmt(tag: str, r: dict) -> str:
    return (f"{tag:30s} events {r['event_rate']:5.2f}  "
            f"rho(density,order) {r['spearman_density_vs_order_median']:+.3f} "
            f"(q10 {r['spearman_density_vs_order_q10']:+.3f})  "
            f"density {r['mean_density']:.3f}  "
            f"trans-excess {r['transitivity_excess_median']:+.3f}  "
            f"lcf {r['largest_component_frac_median']:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topology", default="meanfield",
                    choices=["meanfield", "block", "ring", "ws"])
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--p-in", type=float, default=0.35)
    ap.add_argument("--p-out", type=float, default=0.02)
    ap.add_argument("--ring-k", type=int, default=8)
    ap.add_argument("--ws-rewire", type=float, default=0.10)
    ap.add_argument("--n-agents", type=int, default=66)
    ap.add_argument("--n-assets", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=1200)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--snap-every", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--theta-event", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--sweep", type=float, nargs="*",
                    default=[0.6, 0.8, 1.2, 1.8, 2.4])
    ap.add_argument("--sweep-topology", action="store_true",
                    help="probe a modularity ladder instead of one config")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    base = dict(n_noise=a.n_agents, n_assets=a.n_assets, horizon=a.horizon,
                n_fund=max(1, a.n_agents // 11))
    common = dict(sweep_values=a.sweep, n_seeds=a.seeds, window=a.window,
                  snap_every=a.snap_every, threshold=a.threshold,
                  theta_event=a.theta_event)

    print("=" * 108)
    print("SUBSTRATE PROBE -- can the graph carry anything the order parameter "
          "does not already carry?")
    print("=" * 108)
    print("  rho(density,order) near 1 means density is a near-sufficient "
          "statistic for the label. Curvature is then a noisier transform of\n"
          "  the same quantity and cannot systematically beat it, whatever the "
          "detector. That is the WO-4..WO-7 result, explained.\n")

    results = {}
    if a.sweep_topology:
        grid = [("meanfield", {}),
                ("block p_out=0.20", dict(topology="block", n_blocks=a.n_blocks,
                                          p_in=a.p_in, p_out=0.20)),
                ("block p_out=0.08", dict(topology="block", n_blocks=a.n_blocks,
                                          p_in=a.p_in, p_out=0.08)),
                ("block p_out=0.02", dict(topology="block", n_blocks=a.n_blocks,
                                          p_in=a.p_in, p_out=0.02)),
                ("ring k=8", dict(topology="ring", ring_k=a.ring_k)),
                ("ws k=8 r=0.1", dict(topology="ws", ring_k=a.ring_k,
                                      ws_rewire=a.ws_rewire))]
    else:
        kw = {"topology": a.topology}
        if a.topology == "block":
            kw.update(n_blocks=a.n_blocks, p_in=a.p_in, p_out=a.p_out)
        elif a.topology in ("ring", "ws"):
            kw.update(ring_k=a.ring_k, ws_rewire=a.ws_rewire)
        grid = [(a.topology, kw if a.topology != "meanfield" else {})]

    for tag, kw in grid:
        r = probe({**base, **kw}, **common)
        results[tag] = r
        print(_fmt(tag, r))

    print("\n  Reading it:")
    print("   - rho above ~0.85: density is near-sufficient. A detection claim "
          "for curvature is not winnable on this target.")
    print("   - transitivity excess is large at EVERY topology, mean field "
          "included. It is the generic clustering of a")
    print("     threshold graph on a latent similarity, not evidence of "
          "mesoscale structure. Do not report it as such.")
    print("   - event rate falling as modularity rises is the exchange rate: "
          "structure is bought with eligible trajectories.")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


