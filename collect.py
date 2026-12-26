"""Matched-prefix data: same problem, same depth k, prefix by small vs frontier.
--source matched  : the controlled experiment
--source policy   : prefixes produced by your current router (for recalibration)"""
import argparse, json, random, yaml
import core, data
from llm import load_models

def rollout(model, q, steps, max_steps, temperature):
    steps, cost = list(steps), 0.0
    while len(steps) < max_steps and not (steps and "Answer:" in steps[-1]):
        g = model.step(q, steps, temperature)
        steps.append(g.text); cost += g.cost
    return steps, cost

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--m", type=int, default=8, help="continuations per label")
    ap.add_argument("--source", choices=["matched", "policy"], default="matched")
    ap.add_argument("--calibrator")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--out", default="records.jsonl")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    small, frontier = load_models(cfg)
    rng, T, total = random.Random(cfg["seed"]), cfg["data"]["max_steps"], 0.0
    router = None
    if a.source == "policy":
        cfg["human"]["mode"] = "off"
        router = core.Router(cfg, small, frontier, f"calib:{a.tau}",
                             core.load_pickle(a.calibrator))
    with open(a.out, "w") as out:
        for ex in data.load(cfg, a.split, a.n, a.offset):
            q = ex["question"]
            if router:
                r = router.solve(q); total += r["cost"]
                sources = {"policy": (r["steps"], r["authors"])}
            else:
                sources = {}
                for name, model, tag in (("small", small, "S"), ("frontier", frontier, "F")):
                    s, c = rollout(model, q, [], T, 0.0); total += c
                    sources[name] = (s, [tag] * len(s))
            # cut points must exist in every source and must precede the final answer
            limit = min(len(s) - 1 for s, _ in sources.values())
            if limit < 1:
                continue
            k = rng.randint(1, limit)
            for name, (steps, authors) in sources.items():
                prefix, auth = steps[:k], authors[:k]
                g = small.step(q, prefix); total += g.cost
                wins = 0
                for _ in range(a.m):
                    full, c = rollout(small, q, prefix + [g.text], T, 0.7); total += c
                    wins += data.correct(full, ex["answer"])
                pv = 0                      # prefix soundness, judged by the frontier model
                for _ in range(a.m if not router else 0):
                    full, c = rollout(frontier, q, prefix, T, 0.7); total += c
                    pv += data.correct(full, ex["answer"])
                out.write(json.dumps({
                    "id": ex["id"], "source": name, "k": k, "feats": core.features(g, auth),
                    "label": wins / a.m,
                    "prefix_value": pv / a.m if not router else None}) + "\n")
            out.flush()
    print(f"wrote {a.out}; estimated spend ${total:.4f}")

if __name__ == "__main__":
    main()
