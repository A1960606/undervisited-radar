#!/usr/bin/env python3
"""Roblox "Undervisited Radar" breakout ranker (make.fun).

For each eligible game (visits < 25000) estimate P(final 30-day total >=
100000), rank by probability, and pick a defensible list length by
maximizing expected DCG-like score under a drift-conditioned prior over the
number of breakouts. Deterministic, standard library only.

I/O: read snapshot JSON from each *.in in the input dir (argv[1] or
/input), write {"ranked": [...]} to the same-named .out in the output dir
(argv[2] or /output), creating the output dir if needed.

Run: python3 main.py [input_dir] [output_dir]
"""
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _mean(xs):
    """Arithmetic mean of a non-empty list."""
    return sum(xs) / len(xs)


def _ols_slope(ys, x0=0):
    """Ordinary least-squares slope of ys vs the integer index sequence."""
    xs = list(range(x0, x0 + len(ys)))
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _norm_cdf(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / 1.4142135623730951))


# ---------------------------------------------------------------------------
# Feature extraction per game and platform drift
# ---------------------------------------------------------------------------

def _daily(g):
    """Daily-visit series as floats, oldest first (any length >= 1)."""
    return [float(v) for v in (g.get("daily_visits") or [])]


def _features(g):
    """Compute the feature dict used by the model for one game."""
    dv = _daily(g)
    n = len(dv)
    visits = float(g.get("visits", 0))
    # active window: ignore leading zero (pre-release) days
    start = 0
    while start < n and dv[start] <= 0:
        start += 1
    act = dv[start:] if start < n else [0.0]
    # robust recent level: capped 3-day mean of last 3 days
    tail = [v for v in (dv[-7:] if n >= 7 else dv) if v > 0]
    med7 = sorted(tail)[len(tail) // 2] if tail else 0.0
    if med7 > 0:
        cap = 1.8 * med7
        l3 = _mean([min(v, cap) for v in dv[-3:]]) if dv else 0.0
    else:
        l3 = _mean(dv[-3:]) if dv else 0.0
    ys = [math.log(v + 1.0) for v in act]
    slope = _ols_slope(ys)
    rslope = _ols_slope(ys[-5:]) if len(ys) >= 5 else slope
    mx = max(dv) if dv else 0.0
    return {
        "id": str(g.get("id")),
        "visits": visits,
        "l3": l3,
        "med7": med7,
        "slope": slope,
        "rslope": rslope,
        "spike": mx / max(1.0, med7),
        "fshare": g.get("favorites", 0) / max(1.0, visits),
        "sess": float(g.get("avg_session_min", 0)),
        "age": max(1, int(g.get("days_since_release", 1))),
        "nact": len(act),
        "g7": (_mean(act[-3:]) / max(1.0, _mean(act[-7:-3]))
               if len(act) >= 7 else 1.0),
        "n": n,
    }


def _drift(games):
    """Platform drift: trimmed mean log-slope of established (ineligible)
    games. Negative => quiet/no-breakout week, positive => viral week."""
    sl = []
    for g in games:
        if g.get("visits", 0) < 25000:
            continue
        dv = _daily(g)
        if len(dv) < 3:
            continue
        sl.append(_ols_slope([math.log(v + 1.0) for v in dv]))
    if not sl:
        return 0.0
    sl.sort()
    k = max(1, len(sl) // 5)
    return _mean(sl[k:len(sl) - k] if len(sl) >= 5 else sl)


# ---------------------------------------------------------------------------
# Group definitions and fitted characteristics
#
# The model predicts P(breakout) = P(log(mult) >= log(need)) where
#   mult = (future 30-day visits) / (30 * l3)   is the realized multiplier
#   need = (100000 - visits) / (30 * l3)        is the multiplier needed
# log(mult) is modelled as a ridge regression on the features below, fitted
# per age-group (L1/launch, L2/teen, E/established) on the 12 practice
# snapshots. sd is the per-group residual standard deviation. The beta and
# sd constants below are the fitted values inlined from the analysis.
# ---------------------------------------------------------------------------

# Groups by number of active (non-zero) days.
def _group_of(f):
    if f["nact"] <= 1:
        return "L1"
    if f["nact"] <= 4:
        return "L2"
    return "E"


# Feature-value map (matches the analysis feature extractor exactly).
def _featv(f, name):
    log_l3 = math.log(max(f["l3"], 0.5))
    if name == "one":
        return 1.0
    if name == "log_l3":
        return log_l3
    if name == "slope":
        return f["slope"]
    if name == "rslope":
        return f["rslope"]
    if name == "fshare":
        return f["fshare"]
    if name == "sess":
        return f["sess"] / 10.0
    if name == "log_age":
        return math.log(f["age"])
    if name == "drift":
        return f["drift"] * 100.0
    if name == "spike_hi":
        return max(0.0, f["spike"] - 2.0)
    if name == "slp2":
        return f["slope"] * f["slope"] * 10.0
    if name == "old":
        return 1.0 if f["age"] > 40 else 0.0
    if name == "g7_log":
        return math.log(max(f["g7"], 0.2))
    if name == "g7":
        return min(f["g7"], 5.0)
    if name == "young":
        return 1.0 if f["age"] <= 5 else 0.0
    if name == "log_visits":
        return math.log(max(f["visits"], 1.0))
    if name == "lv":
        return log_l3 * log_l3
    if name == "spike":
        return min(f["spike"], 8.0)
    if name == "log_med7":
        return math.log(max(f["med7"], 0.5))
    if name == "fshare_x_logl3":
        return f["fshare"] * log_l3
    if name == "rslope_x_logl3":
        return f["rslope"] * log_l3
    if name == "nact":
        return f["nact"]
    raise KeyError(name)


# Feature lists and fitted constants per group:
#   (L1, [(name, beta), ...] + sd)
_L1_FEATS = ["one", "log_l3", "fshare", "sess", "drift", "g7_log",
             "young", "log_visits", "spike", "nact"]
_L1_BETA = [0.360002, -0.298213, 2.294781, 0.601915, 0.293637, 0.0,
            0.360002, 0.09729, 0.360002, 0.360002]
_L1_SD = 0.792640

_L2_FEATS = ["one", "log_l3", "rslope", "fshare", "sess", "drift",
             "spike_hi", "g7_log", "young", "log_visits", "lv", "slope"]
_L2_BETA = [-0.213592, 0.885634, 0.835998, 1.905912, 0.270347, 0.104323,
            -0.178288, 0.0, -0.213592, -0.450142, -0.057161, 0.835998]
_L2_SD = 0.872719

_E_FEATS = ["one", "slope", "rslope", "log_l3", "fshare", "sess", "log_age",
            "drift", "spike_hi", "slp2", "old", "g7_log", "young",
            "log_visits", "lv", "spike", "log_med7", "fshare_x_logl3",
            "rslope_x_logl3", "nact"]
_E_BETA = [-0.212797, 4.790003, -0.651497, 0.17646, -1.474289, 0.043691,
           -0.107855, 0.059784, 0.011418, -0.878383, 0.071794, -0.207852,
           0.244577, -0.03525, -0.023331, -0.181786, -0.014907, 0.806507,
           0.405591, 0.063886]
_E_SD = 0.588975

_GROUPS = {
    "L1": (_L1_FEATS, _L1_BETA, _L1_SD),
    "L2": (_L2_FEATS, _L2_BETA, _L2_SD),
    "E": (_E_FEATS, _E_BETA, _E_SD),
}


def _breakout_prob(f):
    """Estimated P(final 30-day total >= 100000) for an eligible game."""
    feats, beta, sd = _GROUPS[_group_of(f)]
    mu = sum(b * _featv(f, nm) for b, nm in zip(beta, feats))
    need = (100000.0 - f["visits"]) / 30.0 / max(f["l3"], 0.5)
    if need <= 0:
        return 1.0
    return _norm_cdf((mu - math.log(need)) / sd)


# ---------------------------------------------------------------------------
# Selection: drift-conditioned prior over the breakout count and the
# expected-score list-length rule.
# ---------------------------------------------------------------------------

def _m_prior(drift, ncand):
    """Prior distribution over the number of breakouts m given platform
    drift (continuous) and the number of eligible candidates ncand.
    Returns a list of (m, prob) for m = 0..min(18, ncand).

    The platform drift prior describes how many games break out across a
    full ~200-game cohort. A snapshot can have at most one breakout per
    eligible candidate, so the prior is capped at m <= min(18, ncand): if
    the platform expects more breakouts than there are candidates, the
    surplus breakout probability is folded onto the largest feasible count
    (there is still "a breakout to find" in the snapshot, concentrated
    among the few candidates). This keeps a tiny snapshot's list length
    honest and stops the platform prior from overwhelming the one or two
    real candidates."""

    p0 = 1.0 / (1.0 + math.exp((drift + 0.0155) / 0.0022))
    p0 = min(0.98, max(0.02, p0))
    if drift <= -0.0155:
        em = 0.0
    else:
        em = math.exp(1.45 + 34.0 * drift)
        em = min(18.0, max(1.0, em))
    mass = 1.0 - p0
    out = [(0, p0)] + [(m, 0.0) for m in range(1, 19)]
    centers = sorted({max(1, min(18, int(round(em * f))))
                      for f in (0.5, 0.75, 1.0, 1.25, 1.5)})
    w = {c: math.exp(-0.5 * ((c - em) / max(2.0, 0.35 * em)) ** 2)
         for c in centers}
    sw = sum(w.values())
    for c, ww in w.items():
        out[c] = (c, mass * ww / sw)

    # Feasibility cap: at most one breakout per eligible candidate. Fold any
    # mass placed on counts above mcap onto mcap so total breakout
    # probability is conserved and remains a proper distribution.
    mcap = max(1, min(18, ncand))
    if mcap < 18:
        base = dict(out)
        overflow = sum(v for k, v in base.items() if k > mcap)
        folded = [(0, base[0])] + [
            (m, base[m] + (overflow if m == mcap else 0.0))
            for m in range(1, mcap + 1)
        ]
        out = folded
    return out


def _choose_list(scored, drift, ncand, max_k=10):
    """scored: list of (p, id) sorted best-first. Pick the list length k
    maximizing expected score, self-bounding so a pick is added only while
    it raises expected score; empty list when that is best."""
    prior = _m_prior(drift, ncand)
    probs = [p for p, _ in scored[:max_k]]
    ids = [i for _, i in scored[:max_k]]
    best_k = 0
    best_e = prior[0][1]  # expected score of the empty list is P(m == 0)
    for k in range(1, len(probs) + 1):
        # numerator gain for the first k picks (DCG of hits)
        s = sum(probs[i] / math.log2(i + 2) for i in range(k))
        e = 0.0
        for m, pr in prior:
            if m == 0:
                continue
            e += pr * s / max(k, min(m, 10))
        if e > best_e + 1e-12:
            best_e = e
            best_k = k
    if best_k == 0:
        return []
    return ids[:best_k]


# ---------------------------------------------------------------------------
# Per-snapshot pipeline and file I/O
# ---------------------------------------------------------------------------

def _rank_snapshot(snap):
    """Return the ranked list (ids, surest first) for one snapshot dict."""
    games = snap.get("games") or []
    drift = _drift(games)
    # eligible games in this snapshot
    candidates = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        f = _features(g)
        f["drift"] = drift
        candidates.append(f)
    scored = [(_breakout_prob(f), f["id"]) for f in candidates]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return _choose_list(scored, drift, len(candidates))


def _process_one(in_path, out_path):
    """Read one snapshot, write its ranked output. Returns the ranked list."""
    with open(in_path) as f:
        snap = json.load(f)
    ranked = _rank_snapshot(snap)
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)
    return ranked


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(p for p in os.listdir(in_dir) if p.endswith(".in"))
    for name in names:
        _process_one(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
