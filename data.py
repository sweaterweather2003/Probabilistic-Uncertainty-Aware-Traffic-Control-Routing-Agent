import random, re
from fractions import Fraction

def load(cfg, split, n, offset=0):
    """Returns [{id, question, answer}]. Use split='train' to calibrate, 'test' to evaluate."""
    if cfg["mock"]:
        rng = random.Random({"train": 1, "test": 2}[split])
        rows = []
        for i in range(offset + n):
            nums = [rng.randint(1, 99) for _ in range(rng.randint(3, 6))]
            rows.append({"id": f"{split}-{i}", "question": "Add: " + ", ".join(map(str, nums)),
                         "answer": str(sum(nums))})
        return rows[offset:]
    from datasets import load_dataset
    name = cfg["data"]["name"]
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        get = lambda r: (r["question"], r["answer"].split("####")[-1])
    elif name == "math500":          # one split only: offset must separate calib and eval
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        get = lambda r: (r["problem"], r["answer"])
    else:
        raise ValueError(name)
    rows = []
    for i in range(offset, min(offset + n, len(ds))):
        q, a = get(ds[i])
        rows.append({"id": f"{split}-{i}", "question": q, "answer": a.strip()})
    return rows

def _norm(s):
    s = s.strip().rstrip(".").replace("$", "").replace(",", "").replace("\\%", "").replace("%", "")
    m = re.fullmatch(r"\\boxed\{(.*)\}", s)
    s = (m.group(1) if m else s).replace(" ", "").replace("\\dfrac", "\\frac")
    s = re.sub(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    try:
        return str(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return s

def correct(steps, gold):
    for text in reversed(steps):
        m = re.search(r"Answer:\s*\**\s*(.+?)\**\s*$", text, re.M)
        if m:
            return _norm(m.group(1)) == _norm(gold)
    return False
