# Handoff-aware step routing

## 1. Offline check (mock: true)
    pip install -r requirements.txt
    python collect.py --n 200 --out records.jsonl
    python calibrate.py records.jsonl
    python evaluate.py --n 200
Mock numbers only show that the code runs. Never report them.

## 2. Real kill test
1. Serve the small model: `vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000`
2. In config.yaml set `mock: false`, the frontier model, endpoint and real prices; export FRONTIER_API_KEY.
3. Smoke test with `--n 5 --m 2`, read the printed spend, then scale up.
4. `python collect.py --n 300 --m 8 --out records.jsonl && python calibrate.py records.jsonl`

Decide the pass mark BEFORE looking. The 'both prefixes sound' line matters most.
Collect on 'train', evaluate on 'test'.

## 3. Policy-trace recalibration (run after step 2)
    python collect.py --source policy --calibrator cal_handoff.pkl --tau 0.6 --offset 300 --n 300 --out policy1.jsonl
    python calibrate.py records.jsonl policy1.jsonl
Repeat with a new offset until the chosen actions stop changing much.
After merging, the source-wise table includes 'policy' rows.

## 4. Evaluation
    python evaluate.py --n 500
Writes results.csv, per_item.csv (for paired tests) and pareto.png.

## Human tier
Pass `high_risk=lambda question, step: ...` to core.Router and set human.mode / budget.
`oracle_sim` only corrects final answers and is a simulation, so label it as one.

## Limits to fix or state in a paper
- Matched prefixes differ in content as well as author. 'Sound prefix' filtering reduces,
  but does not remove, this confound. A paraphrase control would help.
- `prefix_value` uses the frontier model as judge of soundness.
- Entropy uses only the top-5 tokens.
- STEER and rescue-minus-harm baselines are NOT implemented; use the authors' methods.
- evaluate.py sweeps thresholds on test. For headline numbers, pick tau on a dev set first.
- Only GSM8K and MATH-500 loaders; agent/tool benchmarks need a new loader and step format.
- MATH answer matching is simple; check mismatches by hand or plug in a symbolic grader.
