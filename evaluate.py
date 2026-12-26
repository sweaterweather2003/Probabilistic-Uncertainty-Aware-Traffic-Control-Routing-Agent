"""RQ2: accuracy against dollars for each routing policy, on held-out problems."""
import argparse, csv, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import core, data
from llm import load_models

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    test = data.load(cfg, "test", a.n, a.offset)
    base, hand = core.load_pickle("cal_base.pkl"), core.load_pickle("cal_handoff.pkl")
    runs = [("small", "small", None), ("frontier", "frontier", None)]
    runs += [("random", f"random:{p}", None) for p in (.1, .25, .5, .75)]
    runs += [("entropy", f"entropy:{t}", None) for t in (.1, .2, .35, .5)]
    for tau in (.3, .5, .7, .85, .95):
        runs += [("base_calib", f"calib:{tau}", base), ("handoff_calib", f"calib:{tau}", hand)]
    rows, per_item = [], {}
    for name, policy, cal in runs:
        small, frontier = load_models(cfg)
        router = core.Router(cfg, small, frontier, policy, cal)
        res = [(router.solve(x["question"], x["answer"]), x) for x in test]
        ok = [data.correct(r["steps"], x["answer"]) for r, x in res]
        au = [w for r, _ in res for w in r["authors"]]
        per_item[(name, policy)] = ok
        rows.append({"method": name, "policy": policy, "accuracy": float(np.mean(ok)),
                     "usd_per_problem": float(np.mean([r["cost"] for r, _ in res])),
                     "escalation_rate": sum(w != "S" for w in au) / len(au)})
        print(rows[-1])
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    with open("per_item.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "policy"] + [x["id"] for x in test])
        w.writerows([[*k, *map(int, v)] for k, v in per_item.items()])
    for name in dict.fromkeys(r["method"] for r in rows):
        pts = sorted((r["usd_per_problem"], r["accuracy"]) for r in rows if r["method"] == name)
        plt.plot(*zip(*pts), marker="o", label=name)
    plt.xlabel("USD per problem"); plt.ylabel("accuracy"); plt.legend()
    plt.title("SIMULATED (mock)" if cfg["mock"] else cfg["data"]["name"])
    plt.savefig("pareto.png", dpi=150)

if __name__ == "__main__":
    main()
