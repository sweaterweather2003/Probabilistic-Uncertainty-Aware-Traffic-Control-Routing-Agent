"""RQ1: does a small-prefix calibrator break after a handoff? RQ3: does handoff-awareness fix it?
Cross-validated by problem, so no problem is in both fit and score."""
import argparse, json
import numpy as np
from sklearn.model_selection import GroupKFold
import core

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--sound", type=float, default=0.75, help="min prefix_value for subset")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    R = [json.loads(l) for f in a.records for l in open(f)]
    ids = np.array([r["id"] for r in R]); src = np.array([r["source"] for r in R])
    F = [r["feats"] for r in R]; y = np.array([r["label"] for r in R])
    pred = {k: np.zeros(len(R)) for k in ("small_only", "base_mixed", "handoff_aware")}
    for tr, te in GroupKFold(5).split(y, groups=ids):
        for name in pred:
            rows = [i for i in tr if name != "small_only" or src[i] == "small"] or list(tr)
            cal = core.Calibrator(name == "handoff_aware").fit([F[i] for i in rows], y[rows])
            pred[name][te] = cal.predict([F[i] for i in te])
    for name, p in pred.items():
        for s in sorted(set(src)):
            m = src == s
            print(f"{name:14s} {s:9s} n={m.sum():4d} acc={y[m].mean():.3f} conf={p[m].mean():.3f}",
                  {k: round(v, 3) for k, v in core.metrics(p[m], y[m]).items()})
    if {"small", "frontier"} <= set(src):
        rng = np.random.default_rng(0)
        for title, keep in (("all pairs", None), ("both prefixes sound", a.sound)):
            by = {}
            for i, r in enumerate(R):
                by.setdefault(r["id"], {})[r["source"]] = i
            pairs = [(v["small"], v["frontier"]) for v in by.values()
                     if {"small", "frontier"} <= v.keys() and
                     (keep is None or min(R[v[s]]["prefix_value"] for s in ("small", "frontier")) >= keep)]
            if len(pairs) < 10:
                print(f"{title}: only {len(pairs)} pairs, too few"); continue
            p = pred["small_only"]
            d = np.array([(p[f] - y[f]) - (p[s] - y[s]) for s, f in pairs])   # over-confidence shift
            bs = [rng.choice(d, len(d)).mean() for _ in range(a.boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"KILL TEST ({title}, n={len(d)}): confidence bias shift after handoff "
                  f"{d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    for name, hand in (("cal_base.pkl", False), ("cal_handoff.pkl", True)):
        core.save(core.Calibrator(hand).fit(F, y), name)
    print("saved cal_base.pkl, cal_handoff.pkl")

if __name__ == "__main__":
    main()
