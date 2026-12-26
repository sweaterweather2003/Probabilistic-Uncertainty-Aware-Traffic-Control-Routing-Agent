"""Model backends. A 'step' is one paragraph of reasoning."""
import math, os, random, re
from dataclasses import dataclass, field

SYSTEM = ("Solve the problem step by step. Separate steps with a blank line. "
          "The last step must be exactly 'Answer: <number or expression>'.")

@dataclass
class Gen:
    text: str
    logprobs: list = field(default_factory=list)
    entropies: list = field(default_factory=list)   # truncated to top-5 tokens
    tok_in: int = 0
    tok_out: int = 0
    cost: float = 0.0

class APIModel:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg["base_url"],
                             api_key=os.environ.get(cfg["api_key_env"], "EMPTY"),
                             max_retries=5)

    def step(self, question, prefix, temperature=0.0):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        extra = {}
        if prefix and self.cfg["prefill"]:
            msgs.append({"role": "assistant", "content": "\n\n".join(prefix) + "\n\n"})
            extra = {"continue_final_message": True, "add_generation_prompt": False}
        elif prefix:
            msgs[1]["content"] += ("\n\nReasoning so far:\n" + "\n\n".join(prefix) +
                                   "\n\nWrite ONLY the next step.")
        kw = dict(model=self.cfg["model"], messages=msgs, temperature=temperature,
                  max_tokens=400, stop=["\n\n"], extra_body=extra)
        if self.cfg["logprobs"]:
            kw.update(logprobs=True, top_logprobs=5)
        r = self.client.chat.completions.create(**kw)
        ch, u = r.choices[0], r.usage
        g = Gen((ch.message.content or "").strip(), tok_in=u.prompt_tokens,
                tok_out=u.completion_tokens)
        if self.cfg["logprobs"] and ch.logprobs and ch.logprobs.content:
            for t in ch.logprobs.content:
                g.logprobs.append(t.logprob)
                p = [math.exp(a.logprob) for a in t.top_logprobs]
                s = sum(p) or 1.0
                g.entropies.append(-sum(x / s * math.log(x / s) for x in p if x > 0))
        g.cost = (g.tok_in * self.cfg["price_in"] + g.tok_out * self.cfg["price_out"]) / 1e6
        return g

class MockModel:
    """Adds numbers one per step, with errors. Only for testing the plumbing."""
    def __init__(self, cfg, skill, seed):
        self.cfg, self.skill, self.rng = cfg, skill, random.Random(seed)

    def step(self, question, prefix, temperature=0.0):
        nums = [int(x) for x in re.findall(r"\d+", question)]
        i = len(prefix)
        total = int(re.findall(r"-?\d+", prefix[-1])[-1]) if prefix else 0
        if i >= len(nums):
            text, ok = f"Answer: {total}", True
        else:
            hard = nums[i] > 70
            ok = self.rng.random() < (self.skill - (0.25 if hard else 0.0))
            val = total + nums[i] + (0 if ok else self.rng.choice([-10, -1, 1, 10]))
            text = f"Adding {nums[i]} gives {val}"
        base = (-0.08 if ok else -0.45) - (0.15 if i < len(nums) and nums[i] > 70 else 0)
        lp = [min(0.0, self.rng.gauss(base, 0.12)) for _ in range(8)]
        g = Gen(text, lp, [abs(x) * 1.5 for x in lp], 100 + 10 * i, 12)
        g.cost = (g.tok_in * self.cfg["price_in"] + g.tok_out * self.cfg["price_out"]) / 1e6
        return g

def load_models(cfg):
    if cfg["mock"]:
        return (MockModel(cfg["small"], 0.85, cfg["seed"]),
                MockModel(cfg["frontier"], 0.98, cfg["seed"] + 1))
    return APIModel(cfg["small"]), APIModel(cfg["frontier"])
