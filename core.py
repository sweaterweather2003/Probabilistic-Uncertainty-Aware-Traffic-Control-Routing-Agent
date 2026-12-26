"""Features, calibrator, metrics and the routing loop."""
import pickle, random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = ["mean_lp", "min_lp", "mean_ent", "max_ent", "log_len", "depth"]
HANDOFF = ["last_frontier", "frac_frontier", "since_handoff", "n_handoffs"]

def features(gen, authors):
    """authors: who wrote each prefix step, 'S', 'F' or 'H'. Human counts as not-small."""
    lp, ent = gen.logprobs or [0.0], gen.entropies or [0.0]
    other = [a != "S" for a in authors]
    since = next((i for i, o in enumerate(reversed(other)) if o), len(other))
    return {"mean_lp": float(np.mean(lp)), "min_lp": float(np.min(lp)),
            "mean_ent": float(np.mean(ent)), "max_ent": float(np.max(ent)),
            "log_len": float(np.log1p(len(lp))), "depth": len(authors),
            "last_frontier": float(bool(other) and other[-1]),
            "frac_frontier": float(np.mean(other)) if other else 0.0,
            "since_handoff": since,
            "n_handoffs": sum(a != b for a, b in zip(other, other[1:]))}

class Calibrator:
    """P(correct finish | step). Labels are Monte Carlo success rates in [0,1]."""
    def __init__(self, handoff):
        self.cols = BASE + (HANDOFF if handoff else [])
        if handoff:   # let the signal's meaning differ after a handoff
            self.cols += ["x_mean_lp", "x_min_lp", "x_mean_ent"]
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    def _X(self, feats):
        rows = []
        for f in feats:
            f = dict(f, **{f"x_{k}": f[k] * f["last_frontier"]
                           for k in ("mean_lp", "min_lp", "mean_ent")})
            rows.append([f[c] for c in self.cols])
        return np.array(rows)

    def fit(self, feats, y):
        X, y = self._X(feats), np.asarray(y, float)
        XX = np.vstack([X, X])
        yy = np.r_[np.ones(len(y)), np.zeros(len(y))]
        w = np.r_[y, 1 - y]
        if w[yy == 1].sum() == 0 or w[yy == 0].sum() == 0:
            raise ValueError("all labels identical: collect more or harder data")
        self.model.fit(XX, yy, logisticregression__sample_weight=w)
        return self

    def predict(self, feats):
        return self.model.predict_proba(self._X(feats))[:, 1]

def metrics(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y, float)
    chunks = np.array_split(np.argsort(p), min(bins, len(p)))   # equal-mass bins
    ece = sum(len(c) / len(p) * abs(p[c].mean() - y[c].mean()) for c in chunks)
    hard = (y >= 0.5).astype(int)
    auc = roc_auc_score(hard, p) if 0 < hard.sum() < len(hard) else float("nan")
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "auroc": float(auc)}

def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):   # only load files you created yourself
    with open(path, "rb") as f:
        return pickle.load(f)

class Router:
    """policy: small | frontier | random:p | entropy:t | calib:tau"""
    def __init__(self, cfg, small, frontier, policy, cal=None, high_risk=None, gold=None):
        self.cfg, self.small, self.frontier, self.cal = cfg, small, frontier, cal
        self.kind, _, arg = policy.partition(":")
        self.arg = float(arg or 0)
        self.high_risk = high_risk or (lambda question, step: False)
        self.human_left = cfg["human"]["budget"]
        self.rng = random.Random(cfg["seed"])

    def _escalate(self, gen, authors):
        if self.kind == "small": return False, None
        if self.kind == "frontier": return True, None
        if self.kind == "random": return self.rng.random() < self.arg, None
        if self.kind == "entropy":
            return float(np.mean(gen.entropies or [0])) > self.arg, None
        p = float(self.cal.predict([features(gen, authors)])[0])
        return p < self.arg, p

    def _human(self, question, steps, proposal, gold):
        mode = self.cfg["human"]["mode"]
        if mode == "cli":
            print("\nQUESTION:", question, "\nSO FAR:", steps, "\nPROPOSED:", proposal)
            return input("Enter a corrected step, or press Enter to accept: ").strip() or proposal
        return f"Answer: {gold}" if proposal.startswith("Answer:") else proposal  # oracle_sim

    def solve(self, question, gold=None):
        steps, authors, log, cost = [], [], [], 0.0
        for _ in range(self.cfg["data"]["max_steps"]):
            p = None
            if self.kind == "frontier":
                gen, who = self.frontier.step(question, steps), "F"
                cost += gen.cost
                text = gen.text
            else:
                gen = self.small.step(question, steps)
                cost += gen.cost          # the signal is paid for even when we escalate
                up, p = self._escalate(gen, authors)
                text, who = gen.text, "S"
                risky = self.high_risk(question, text)
                if up or risky:
                    fg = self.frontier.step(question, steps)
                    cost += fg.cost
                    text, who = fg.text, "F"
                if risky and self.human_left > 0 and self.cfg["human"]["mode"] != "off":
                    self.human_left -= 1
                    cost += self.cfg["human"]["cost"]
                    text, who = self._human(question, steps, text, gold), "H"
            log.append({"author": who, "p": p})
            steps.append(text); authors.append(who)
            if "Answer:" in text:
                break
        return {"steps": steps, "authors": authors, "cost": cost, "log": log}
