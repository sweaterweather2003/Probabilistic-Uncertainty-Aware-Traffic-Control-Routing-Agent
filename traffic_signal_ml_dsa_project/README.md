# ML + DSA Intelligent Traffic Signal Optimization

Traffic simulation with FIFO lane queues, adaptive signal controllers, temporal forecasting, spillback-aware routing, configurable intersection grids, and an optional shared-policy PPO experiment.

## Install

```powershell
pip install -r requirements.txt
```

## Render: streamed Pygame routing lab

The interactive network game can run in a Render Docker web service and be
controlled in a browser through a noVNC stream. Render shows the game map first
and stacks route estimates, Dijkstra/A*/ML-guided A* timings, and traffic
statistics below it; the local Python window retains its side-by-side layout.
The web page also provides buttons to start/pause, step, add a vehicle, toggle
arrivals, create or clear crashes, and reset the simulation. The ML-guided
method learns cost-to-go estimates from exact routes observed during play and
uses them only to break A* ties, so it preserves shortest-path optimality.
Timings include each method's search setup and ML inference, but exclude the
shared live edge-cost setup and cached topology preprocessing.

1. Create a Render Blueprint from this repository and select `render.yaml`.
2. Open the deployed service URL; the browser connects to the game automatically.

The stream is public and shared: anyone with the URL can send keyboard and
mouse input to the same game and consume service resources. The free Render
plan may sleep when idle and has ephemeral storage; game state and learned state
can reset after a restart. Choose an always-on plan if the service must remain
continuously available.

## Interactive animation

Start the single-intersection simulator:

```powershell
python main.py --animate
```

To keep the existing OSM network game and open a separate window that tunes
the project's Random Forest metaheuristics on PEMS04, then scores their
forecasts against values observed in that running game:

```powershell
python main.py --network --animate --data data/PEMS04.npz --model random_forest --osm data/osm/sample_map.osm
```

The separate dashboard compares GA, DE, PSO, ABC, GWO, and WOA while each
searches Random Forest hyperparameters on the existing traffic datasets. Once
the game has supplied enough queue observations, each tuned model is also
trained on past game queue values and scored prequentially against the next
observed network queue. The graphs show historical validation MAE, live total
queue-prediction MAE, and live peak-link occupancy MAE. The live comparison
includes the six tuned predictors and an untuned baseline Random Forest, all
scored against the same game observations. Training runs in a separate process;
it does not change the network game's window or simulation behavior.
By default all supported datasets in `data/` are discovered. Pass `--data`
to select another supported dataset or folder. Use `--metaheuristic-budget`
and `--metaheuristic-seeds` to adjust the historical search.
When the game and dashboard close, the terminal prints each optimizer's
historical PEMS validation and held-out test MAE, plus its live prequential
queue MAE/RMSE/R2, congestion confusion matrix, macro/per-class F1, and
high-congestion Gini when enough observations were collected. The game also
shows these final scores in a scrollable window before exiting; press Enter or
Esc (or close that window) to finish. The summary explicitly names the
strongest and weakest optimizer for historical validation, held-out test, and
live queue MAE when those scores are available. For MAE, lower is better.
Live predictions
are scored before their targets update the models; this is an online
prequential test, not a fixed offline train/test split. The single- and
network-game learners also print their own per-game prequential summary on
exit, including same-window persistence and five-observation moving-average
queue baselines. Positive MAE skill means the learner beats that baseline.
The network viewer continues from `models_saved/interactive_network_queue_sgd.joblib`
by default; pass `--fresh-online-learner` to ignore that checkpoint and train a
fresh learner, saved separately at
`models_saved/interactive_network_queue_sgd_fresh.joblib`. The report labels
which training mode was used so fresh and continued-learning results are not
confused. Confusion matrices and F1 are for low/medium/high local link occupancy
(below 50%, 50%-90%, and at least 90% of that queue's capacity). Here Gini is the
high-congestion ROC Gini, not Random Forest split impurity. The online learner
does not report a misleading in-sample training score. Historical PEMS MAE is
in per-dataset training-standardized units; live queue MAE/RMSE are in vehicles.
The optimizer selection models fit on train, validation selects settings, the
selected configuration is refit on train plus validation, and the untouched
test split is used for the reported held-out test MAE.

After a fresh run, use `--continue-fresh-online-learner` to resume that separate
checkpoint. The exit summary reports the last scored prediction, actual queue,
and absolute miss, plus recent per-run active/candidate MAEs and their change
from the previous run. A lower MAE is better, but improvement is not guaranteed;
compare runs under the same demand, controller, topology, and seed. The live
activity panel shows each step's forecast, observed queue, and miss. In the
network viewer, **RUN HISTORY** opens a scrollable page with all completed runs,
their baseline comparisons, and candidate/active MAE changes from the preceding
run. MAE changes are only shown when both runs use the same feature version.

The interactive queue learner predicts the next queue as a change from the
current queue, and reports the learned-model candidate separately from the
predictor actually used. It starts with persistence and selects among the
candidate model, persistence, and a five-observation moving average using only
previous scored predictions. Selection uses the latest 100 comparable
prequential errors and requires at least 32 before enabling a learned
predictor; the candidate continues to be scored even while a baseline is
active. Peak-link congestion prediction uses the same prequential approach,
comparing the classifier's macro F1 with a persistence classifier. A saved
checkpoint with older feature semantics or unstable parameters is reset for
stable retraining, while completed-run history is retained. The learner
compresses large queue ratios with a signed logarithm and scales the feature
vector by its dimension before SGD updates. Queue capacity is used as a target
scale, not a hard prediction ceiling, because simulated queues can exceed
nominal link storage.

For a repeatable live congestion evaluation, start the network game with
background demand enabled and set a controlled arrival rate, for example:

```powershell
python main.py --network --animate --data data/PEMS04.npz `
  --steps 600 --network-arrivals-per-step 2 --background-demand
```

For a fresh, controlled online-learning run, compare the printed model MAE
against its same-window baselines:

```powershell
python main.py --network --animate --steps 600 --network-arrivals-per-step 8 `
  --background-demand --fresh-online-learner
```

Omit `--fresh-online-learner` to measure continued learning from the saved
checkpoint. Keep topology, controller, demand, crash scenario, and seed fixed
when comparing these modes. For repeated matched-seed controller comparisons,
use the research runner rather than comparing separate interactive games:

```powershell
python main.py --network --research-experiment --steps 300 `
  --research-seeds 30 --research-topologies grid_2x2 grid_2x3 grid_3x3 `
  --research-output-dir results/research
```

CSV training inputs with malformed rows produce a warning with the number of
skipped records. Repair or exclude the affected file before using it for
research training; the loader does not modify source CSV files.

The viewer starts paused; press **Space** to run. `--network-arrivals-per-step`
is the mean number of network-wide arrivals spawned each simulation step.
During play, **Shift+Up/Down** raises or lowers that rate, and **M** toggles
background arrivals. Compare runs at multiple rates (for example 1 and 2)
with the same network/controller settings. In the four-intersection base
configuration, a 600-step deterministic check at a mean rate of 2
arrivals/step produced low, medium, and high peak-link occupancy samples.
The 6×6 interactive network can produce different occupancy levels, so tune
arrivals for that topology rather than treating the older check as a guarantee.
This is a useful stress starting point, not a claim that those settings model
typical demand.

The interactive built-in network is a fixed 6×6 grid with 36 intersections
and 60 connecting road segments. Its shape stays the same regardless of
demand, traffic state, or random seed. Non-interactive runs and research
experiments continue to use their configured topologies; OSM or other supplied
street coordinates determine their own map geometry.

Congestion classification now uses a separate online predictor for the
**maximum incoming-link queue occupancy anywhere in the network** (local queue
divided by that queue's capacity). Thus a saturated road is not hidden by
unused capacity elsewhere in the network. The six-optimizer monitor reports
both total-network queue regression and peak incoming-link occupancy regression,
with low/medium/high occupancy confusion matrices and F1/Gini calculated from
the latter. Low/medium/high are defined as below 50%, from 50% to below 90%,
and at least 90% of local capacity. The live game learner follows the same
split: its queue regressor
predicts total queue, while an auxiliary learner predicts peak local occupancy
for congestion metrics. Medium/high classes only appear if the simulation
actually reaches those occupancy levels; if they remain absent, raise demand
or introduce a controlled road closure and rerun.

Optionally initialize forecasts using historical traffic data:

```powershell
python main.py --animate --data data/PEMS04.npz --model random_forest
```

The single-intersection view opens paused with a live coach. Drag vehicles between approaches, use **N** to simulate one step, or press **Space** to let the selected controller run. Arrivals vary randomly around the configured mean. Each completed step is appended to `data/simulation_log.csv`; an online queue forecaster learns from each observed state transition, saves to `models_saved/interactive_queue_sgd.joblib`, and reports its forecast error in the coach panel. It warms up on eight transitions and continues learning across resets and launches. This forecast is advisory; it does not replace the selected signal controller.

For the interactive built-in grid network:

```powershell
python main.py --network --animate --controller spillback
python main.py --network --animate --data data/PEMS04.npz --model random_forest --controller forecast
python main.py --network --compare-live --controller spillback --steps 300 --data data/PEMS04.npz
```

With `--network --animate --data ...`, the requested network game opens as
usual; a separate window runs dataset tuning and live queue-evaluation graphs.
This also works with `--osm`, so the monitor accompanies that exact OSM game.
Alternatively, `--network --compare-live` opens the same monitor with the
network viewer even when `--animate` is omitted. The
monitor receives each queue value after the simulation advances. The network
view starts paused in manual traffic mode. Click a node to set a trip start,
Shift-click another node to set a destination, and press **V** to release a
car onto its graph route. Cars travel along links for multiple one-second
simulation steps and wait at junctions for their signal phase. Press **I**
and click a road to create a two-minute closure; queued traffic builds
upstream, route advice avoids the closed road, and **C** clears incidents.
Press **M** to toggle background demand. These are discrete
car-following/queue dynamics for instruction and controller evaluation, not
calibrated vehicle physics or real-world ETA predictions.
When the network game closes, the six-optimizer historical and live scores
are printed in the same terminal as the game's online learner report. The
monitor drains queued final observations before producing that report.
After the learner readings, the terminal also compares GA, DE, PSO, ABC, GWO,
and WOA on the saved `data/simulation_log.csv` using three seeds and an equal
12-evaluation budget. It prints mean validation and held-out test MAE for
Random Forest hyperparameter tuning and lag-feature selection; lower is better.
The detailed runs and report are saved under `results/metaheuristic_comparison/`.

For historical-data-guided game learning, start the network view with `--data data/PEMS04.npz`. The shared forecasting model is trained from all supported datasets in `data/`, including the available PEMS `.npz` sensor tensors, sample traffic, and queue histories from simulation logs. The requested file selects the input scale/profile used at runtime; it no longer limits training to PEMS04. Each simulated game step is scored against its observed next network queue before an online SGD queue model updates. Its prequential MAE measures predictions on game-generated data, not the offline held-out score. The online game model persists separately at `models_saved/interactive_network_queue_sgd.joblib`; the per-step game records are saved to `data/network_simulation_log_v2.csv`. If Windows temporarily locks or denies the checkpoint file, the simulator retries the save and reports a visible warning rather than terminating the run.

The `--train-ml` report includes regression and congestion-classification metrics, the datasets and sample counts used, and per-dataset train/validation/test scores. Each independent simulation run is kept as a separate sequence and split chronologically (70% train, 15% validation, 15% test); dataset-specific scaling is learned from the training portion only. The final model is refit on train plus validation, while the test tail remains held out. Fit diagnostics compare validation error with training error and a persistence baseline to flag possible overfitting or a model that does not beat a simple baseline. These diagnostics are checks, not guarantees. Supported traffic datasets are discovered in the requested file's folder, or in `data/` when `--data` is omitted; road-edge CSVs and non-time-series reports are excluded. In the interactive game, a separate online learner reports a rolling 500-prediction confusion matrix for peak incoming-lane occupancy using the thresholds documented above, and continues training the total-queue regressor from observed values. The congestion classifier is trained from the same observed states, rather than from Gini; Gini is unavailable until the evaluation window contains both high- and non-high-congestion samples.

The route buddy ranks open paths using current and one-step-ahead predicted road queues, link travel time, capacity and signal delay. For the interactive network game, a GA-tuned Random Forest learns queue forecasts from `data/network_simulation_log_v2.csv`; new observations are scored online against a persistence baseline and appended to that log. The model retunes periodically as new simulation samples arrive, and the next launch trains from the saved history. The candidate model affects route costs only when its chronological validation MAE beats persistence; otherwise, routes use persistence while the candidate remains scored in shadow. The live panel distinguishes candidate, baseline, and active-route MAE. This is a simulation-time estimate, not a real-world ETA or a guarantee of better routes, so evaluate actual travel-time outcomes over matched simulation scenarios.

The network display shows connected intersections, signal phases and clearance intervals, queues, network throughput, completed trips, wait/travel-time metrics, spillback and incident blockages. Each car follows a shortest open route and has a per-link travel time; a signal or road closure can hold it at a junction and cause an upstream queue. If a crash blocks the road ahead, a car that has not passed the wreck turns back to the previous intersection and takes an available detour; cars already past the wreck can continue. Labels above visible cars show their remaining route in gray and turn green after a reroute. Click a car to see its remaining route, distance (when map data provides scale), and live estimated time, which responds to queues, signals, and crash detours. Each reroute is recorded in `data/vehicle_detour_report_v2.csv` with UTC date/time, vehicle ID, blocked road, initial path, roads reached before the reroute, and the new route. The previous `vehicle_detour_report.csv` is preserved unchanged.

The network panel's **LIVE LEARNING + ROUTE ACTIVITY** box appears below the car detour report. While the simulation runs, it shows the online queue forecast and prequential MAE/RMSE/R², baseline MAE and skill, peak-link congestion scores, and the route-queue forecaster's online MAE versus persistence. Short updates explain the latest queue prediction and route estimate; the route-queue score is the predictor used to price route options, while the network-wide queue score is a separate diagnostic.

Each single-intersection step is appended to `data/simulation_log.csv`. Network animation runs append one row per intersection per step to `data/network_simulation_log_v2.csv`. Both logs include run IDs and timestamps, preserve previous runs, and leave `data/sample_traffic.csv` untouched.

### Keyboard controls

- **Space**: pause or resume
- **N**: advance one step while paused
- **R**: reset; start a new log run
- Single intersection: drag vehicles between approaches while paused; **WASD** or right-drag pans the street view
- Single intersection **1–4**: fixed-time, longest-queue, max-pressure, or forecast-informed controller
- Network **1–5**: fixed-time, longest-queue, max-pressure, forecast-aware, or spillback-aware controller
- Network **6**: choose PPO when a trained policy has been loaded
- Network **8**: experimental finite-scenario distributionally robust MPC
- Network **L** or **EDIT TRIP**: type start and finish addresses or coordinates, then load their OSM driving route
- Network map: use **+ / -** or the mouse wheel to zoom; right-drag to pan; **FIT** recenters and fits the full map
- Network: click a node to choose the trip start; **Shift-click** another node to choose the destination and compare congestion-aware paths
- Network **V**: release one car on the selected route; **M** toggles background traffic
- Network **T/Y**: start/pause; **N**: advance one step
- Network **X**: crash the first road on the selected route; **I** then click a road for a timed closure; **P** then click a road for a persistent closure
- Network: click a car to view its remaining route, distance, and live estimated time
- Network **I** then click a road: create a timed accident closure; **C** clears all accidents
- **Up/Down**: increase or decrease vehicle arrivals
- **Esc**: quit

PEMS `.npz` files contain aggregated sensor measurements, not individual car trajectories; the matching `.csv` files contain directed road edges and costs and are not training histories. `--train-ml` and `--data` use all supported time-series files from the data folder, including PEMS `.npz` tensors and queue histories from generated simulation logs. These sensor measurements cannot identify individual cars or their exact paths. In the abstract grid network simulator, the trained temporal model predicts aggregate sensor-flow trends and uses the bounded trend as a multiplier on recent simulated arrival forecasts. Without `--data`, forecasts are moving averages of arrivals generated in the simulation. Even with 36 intersections, the built-in grid remains an abstract queue-based demonstration, not a simulation of the full 307-sensor PEMS road network.

## Other commands

### Probabilistic forecast router

The optional `TrafficForecastRouter` learns when a cheap lane-arrival forecast
should be trusted. It is trained on JSONL records with this shape:

```json
{"features": {"prediction": 4.2, "uncertainty": 1.1, "history_mean": 3.8}, "label": 0.8}
```

`label` is the probability that the cheap forecast succeeded. It can be a
binary `0`/`1` label or a Monte Carlo success rate in `[0, 1]`.

Train the router:

```powershell
python -m tools.train_uncertainty_router --input router_records.jsonl `
  --output models_saved/traffic_forecast_router.joblib --tau 0.6
```

Create router records from the network simulation log:

```powershell
python -m tools.collect_uncertainty_router_records `
  --input data/network_simulation_log_v2.csv `
  --output router_records.jsonl `
  --tolerance 2.0 `
  --history-window 5
```

The collector aligns each step's cheap forecast with the next step's observed
direction queue. It labels a record successful when the absolute error is at
most `--tolerance`. Existing logs do not store conformal lower/upper intervals,
so the collector derives interval-like features from the forecast history.
Use newly collected data from a controlled experiment when a precise reference
forecast and calibrated success label are required.

Run a saved lane forecaster with the router and an optional reference
forecaster:

```powershell
python main.py --network --steps 300 --controller uncertainty_spillback `
  --lane-forecast-model results/research/approach_arrival_random_forest.joblib `
  --forecast-router-model models_saved/traffic_forecast_router.joblib `
  --reference-lane-forecast-model results/research/reference_forecaster.joblib `
  --forecast-router-tau 0.6
```

The router escalates when its learned success probability is below `tau`.
Without a reference forecaster it uses the recent arrival-history mean as a
conservative fallback. Dijkstra, FPCA/signal control, and the Random Forest
forecaster remain separate components.

### Separate real-time comparison dashboard

The dashboard is a standalone browser screen. It can launch separate native
Pygame windows through the one-terminal orchestrator.

Start the dashboard server:

```powershell
python -m tools.router_dashboard `
  --rf-events results/router_dashboard/rf.jsonl `
  --agentic-events results/router_dashboard/agentic.jsonl `
  --open-browser
```

In separate terminals, run the RF-only and agentic pipelines:

```powershell
python main.py --network --steps 300 --controller uncertainty_spillback `
  --lane-forecast-model results/router_smoke/approach_arrival_random_forest.joblib `
  --decision-trace results/router_dashboard/rf.jsonl `
  --decision-trace-pipeline rf
```

```powershell
python main.py --network --steps 300 --controller uncertainty_spillback `
  --lane-forecast-model results/router_smoke/approach_arrival_random_forest.joblib `
  --forecast-router-model models_saved/traffic_forecast_router.joblib `
  --forecast-router-tau 0.6 `
  --decision-trace results/router_dashboard/agentic.jsonl `
  --decision-trace-pipeline agentic
```

The dashboard shows:

- Random Forest prediction and uncertainty
- learned router probability and threshold
- escalation/use-cheap decision
- reference/fallback prediction
- selected prediction
- actual arrival and forecast error
- mean error and escalation rate for both pipelines

### Run both pipelines and the dashboard in one terminal

The orchestrator starts the dashboard server and launches both simulations
concurrently:

```powershell
python -m tools.run_router_dashboard_pipeline --steps 300 --tau 0.6
```

The browser opens automatically at `http://127.0.0.1:8765`. Use
`--no-browser` when opening the URL manually.

The command uses the existing PEMS-trained Random Forest and the trained
router model. It clears the batch and active Pygame trace files before
starting. Press Ctrl+C to stop both simulations, both Pygame windows, and
the dashboard server.

The dashboard contains one live Pygame preview. Click the preview or
`Open Pygame window` to launch the native game. The game is one shared
simulation state. At each decision, the dashboard receives both an RF-only
evaluation and an agentic router evaluation from the same cheap prediction
and the same actual outcome. The active Pygame trace is separate from the
batch traces, so the dashboard compares the active game without mixing batch
and interactive measurements.

Click `Open agent conversation` to open a separate browser window. It uses
an OpenAI-compatible LLM to create a real colloquial conversation from the
active Pygame RF/router decisions:

- Random Forest says what it predicted and how uncertain it is.
- Router says how likely it thinks the cheap forecast is to succeed.
- Router says whether it will use the cheap forecast or escalate.
- Reference/fallback says whether it was called.
- Simulation result says the actual arrival and the selected forecast error.

The LLM narrates the exact trace values. It does not make or change the
traffic routing decision. Add your API key to the repository-root `.env` file
before running:

```text
OPENAI_API_KEY=your-key
```

The dashboard loads that `.env` file automatically. Alternatively, set the key
in the same PowerShell window that starts the dashboard:

```powershell
$env:OPENAI_API_KEY = "your-key"
```

For an OpenAI-compatible provider or local endpoint:

```powershell
python -m tools.run_router_dashboard_pipeline --steps 300 `
  --conversation-model "YOUR_MODEL" `
  --conversation-base-url "https://YOUR_PROVIDER/v1" `
  --conversation-api-key-env "FRONTIER_API_KEY" `
  --conversation-every 16
```

`--conversation-every 16` means the LLM narrates one agentic event for every
16 agentic trace events. Lower values create more conversations and more API
calls.

```powershell
python tools/generate_sample_data.py
python main.py --train-ml --model random_forest
python main.py --train-ml --data data/PEMS04.npz --model random_forest
python main.py --network --animate --data data/PEMS04.npz --model random_forest --controller forecast
python main.py --network --robustness --steps 300 --seeds 3 --data data/PEMS04.npz
python main.py --train-ml --data data/sample_traffic.csv --model random_forest
python main.py --compare --data data/sample_traffic.csv --model random_forest
python main.py --run-fpac --data data/sample_traffic.csv --model random_forest
python main.py --network --steps 300 --controller spillback
python main.py --network --robustness --steps 300 --seeds 3
python main.py --network --animate
```

### Reproducible research experiment

Run the matched-seed controller study and its ablations:

```powershell
python main.py --network --research-experiment --steps 300 `
  --research-seeds 30 --research-sample-limit 50000 `
  --research-topologies grid_2x2 grid_2x3 grid_3x3 `
  --research-output-dir results/research
```

By default, the forecaster trains on the available `PEMS*.npz` datasets in
`data/`. Pass `--data data/PEMS04.npz` to use one PEMS dataset, or point
`--data` at a directory containing PEMS `.npz` files. Each sensor series is
split chronologically into 70% training, 15% validation, and 15% conformal
initial calibration. Simulation-generated samples are reserved for evaluation:
each outcome is scored after its forecast is issued and then may update the
online interval calibrator, but it never fits or selects the point forecasting
model. The model predicts
standardized next-step PEMS flow from five previous PEMS flow values. At
simulation time, the lags and forecast interval are mapped to approach-arrival
units using the configured expected demand (not observed test labels). Since
PEMS sensor flow and simulated arrivals have different units and temporal
scales, report this as cross-domain online-adaptive simulation evaluation, not
as frozen zero-shot interval calibration or real-world validation.
`research_metadata.json` records dataset names, split
sizes, the validation error, PEMS calibration radius, and this scale assumption.

After training, run the saved model in the interactive/network simulator or in
the matched robustness runner:

```powershell
python main.py --network --steps 300 --controller uncertainty_spillback `
  --lane-forecast-model results/research/approach_arrival_random_forest.joblib
python main.py --network --robustness --steps 300 --seeds 5 `
  --lane-forecast-model results/research/approach_arrival_random_forest.joblib
```

The lane-level artifact is mutually exclusive with `--data`, which is reserved
for the existing aggregate historical-flow model. Robustness mode adds the
confidence, storage, no-Random-Forest, and full uncertainty-spillback variants
when a lane-level model is supplied.

The research forecaster is trained and validated on the PEMS sensor datasets,
calibrates its prediction interval on a chronologically held-out PEMS split,
and is tested only on the subsequent simulated approach-arrival values. This
tests transfer from PEMS sensor-flow patterns to this simulator; it does not
mean the simulator is the full PEMS network or that results are field-validated.
The PEMS point model is fit on the training portion to measure validation
error, then refit on train plus validation before interval calibration on the
held-out calibration portion.

Every scenario/seed uses the same configuration across all controllers. The
study includes fixed-time, longest-queue, max-pressure, forecast, and existing
spillback baselines; confidence-only and storage-only ablations; the complete
uncertainty-aware spillback controller; and the same controller without the
learned Random Forest. It also includes the experimental finite-scenario
`dr_cc_mpc` controller and a `routing_feedback` scenario with stochastic
signal-cost-sensitive route updates. PEMS sampling and evaluation seeds are recorded in the
metadata file; evaluation seeds are `seed` through
`seed + --research-seeds - 1`. The default evaluation uses 30 matched seeds
across 2x2, 2x3, and 3x3 grid layouts. With ten scenarios and ten
controllers, that is 9,000 simulator runs; reduce `--research-seeds` and
select fewer `--research-topologies` for a smoke test, but do not present a
small smoke test as conclusive evidence.
The scenarios cover low/peak demand, noisy/missing sensors, a capacity
incident, combined stress, stochastic routing feedback, and a temporary
incident/recovery case. The latter reduces a selected road to 25% capacity at
25% of the run and restores it after another 25%. Gridlock propagation is
measured as the run-average fraction of directed internal links in the longest
contiguous chain of links at least 90% full. The resilience index is one minus
normalized queue excess above the pre-incident baseline over the post-onset
period, clipped to [0, 1]. Recovery time is the first point after restoration
at which total queue remains within baseline + max(1 vehicle, 10% of baseline)
for five consecutive steps; it is null if the simulation ends before that.
These are project-defined simulation metrics, not universal safety or
infrastructure standards. For networks other than the built-in grid, the
incident scenario uses the first configured road edge.

`research_protocol.json` is written before fitting or evaluating and records
the planned claim, primary outcomes/scenarios, seeds, topologies, controllers,
and statistical analysis. Runs are paired by topology, scenario, and seed.
The analysis reports paired two-sided Wilcoxon signed-rank tests, Student-t
95% confidence intervals for paired mean differences, Cohen's dz, and
per-metric Holm-adjusted p-values for controller comparisons against
spillback. The preplanned primary comparison is the complete
`uncertainty_spillback` controller versus `spillback` for average wait and
average queue under nominal and combined stress. Summary-level means and
standard deviations describe the observed runs; the summary's ordinary
per-controller confidence intervals use a normal approximation and are
distinct from the paired-difference Student-t intervals used for inference.

The proposed controller scores each signal phase greedily. It combines
normalized queue, forecast arrival, and normalized wait; forecast influence is
attenuated by the ratio of the forecast to forecast-plus-uncertainty; then the
score is multiplied by estimated downstream storage available to vehicles
waiting for that phase. Signal clearance and green-time constraints continue to
be enforced by the simulator. Dynamic Dijkstra routing estimates nonnegative
edge cost from link travel time, configured-to-current road-capacity ratio,
current downstream queue/capacity, and signal delay. It is simulation-time
routing—not a consumer navigation service or a field-validated ETA.
When `dynamic_route_choice` is enabled, vehicles periodically evaluate up to
eight loop-free routes with a seeded softmax choice over these changing costs.
This couples signal choices back into route demand for controlled experiments;
it is a stochastic logit response, not a converged Stochastic User Equilibrium
or a claim that a Stackelberg equilibrium has been solved. The `routing_feedback`
scenario records route changes so their relationship to queue and throughput
metrics can be studied.

The experimental `dr_cc_mpc` controller (CLI `--controller dr_cc_mpc`, or
network-viewer key **8**) adds a short receding-horizon optimizer. It enumerates
two-phase plans over three decision blocks, maximizes empirical served flow
minus an upper-CVaR spillback penalty, and checks a chance constraint against a
finite support of aligned PEMS-calibration and delayed simulator residual
scenarios. Its Wasserstein-1 ambiguity set redistributes probability mass only
among those finite scenario atoms; the current per-intersection queue rollout
uses noisy queue/storage observations and fixed minimum-green blocks. The
experiment logs worst-case violation probability, CVaR spillback, and the
fraction of MPC decisions satisfying the configured chance threshold.
This is a prototype with a restricted scenario support and simplified local
rollout—not a proof of safety under arbitrary OOD traffic or coupled
network-wide routing. It is exploratory and is not yet the study's
preregistered primary controller.

The research Random Forest is fitted on **next-step PEMS sensor flow**, using
five preceding flow values standardized per sensor. Its initial interval is
calibrated on the chronologically held-out PEMS calibration split. During
simulation, an online adaptive miscoverage level updates after each
corresponding arrival target is observed; each approach maintains separate
calibration state, reset for each run. At simulator inference,
the five observed approach-arrival lags are normalized using an expected
per-approach rate derived from configured demand, and the forecast and interval
are converted to simulated-arrival units. Forecast MAE/RMSE and interval
coverage are then measured against accepted synthetic external arrivals per
approach (arrivals rejected by full external queues are excluded). This is a
cross-domain evaluation: the PEMS-trained point model is not refit using
simulator data, while simulator arrivals are sequentially scored and then used
as delayed feedback for interval adaptation. Time dependence and domain shift
mean PEMS conformal coverage is not guaranteed to carry over; report measured
simulation coverage, mean interval width, and final adaptive
miscoverage level separately. The adaptive method uses previous simulator
residuals only after scoring their forecasts and does not claim distribution-free
coverage under arbitrary temporal dependence or domain shift. Sensor noise and
missingness are applied to controller observations during stressed evaluation
runs.

`research_runs.csv` contains one row per scenario/seed/controller.
`research_summary.csv` reports means, standard deviations, normal-approximation
95% confidence intervals, and matched-seed deltas and inference versus the
original spillback controller. It includes completed-vehicle mean and 95th-percentile
wait/travel time, queue, throughput, spillback blocks, one-step forecast MAE
and RMSE, empirical prediction-interval coverage, controller decision time,
and simulation wall time. Tail and average wait/travel metrics cover completed
trips only; they are blank (not zero) when no trip completes. Throughput and
demand should be reported alongside them. Paired confidence intervals and
tests use only seeds with valid values for both controllers; report the paired
sample count. Do not select test settings based on test results.

`research_metadata.json` records seeds, configurations, feature/target
definitions, model and calibration settings, software version, and the
PEMS-to-simulator domain-shift limitation. The saved `.joblib` file is a research artifact,
not a production model. The internal study evaluates generated grid layouts
in this project's abstract simulator. The separate SUMO workflow below adds
an external-simulator comparison, but neither workflow constitutes field
validation or supports general external-validity claims.

### External SUMO validation

Install the optional pinned SUMO runtime and TraCI-compatible in-process API:

```powershell
python -m pip install -r requirements-sumo.txt
```

The runner uses the public Monaco SUMO Traffic (MoST) scenario at a fixed
upstream commit. Keep its GPL-3.0 data outside the repository:

```powershell
$sumoData = Join-Path $env:LOCALAPPDATA "traffic-signal-research\MoSTScenario"
git clone https://github.com/lcodeca/MoSTScenario.git $sumoData
git -C $sumoData checkout --detach b29b2f65f1096a9c69a601ec62a724815cb4a43f
```

First run a bounded smoke evaluation:

```powershell
python -m simulation.sumo_research `
  --scenario-config "$sumoData\scenario\most.traci.sumocfg" `
  --data data\PEMS04.npz --output-dir results\sumo_smoke `
  --begin 18000 --duration 1800 --seeds 2 --sample-limit 1000 `
  --forecast-trees 8 --scenarios nominal `
  --controllers actuated fixed spillback uncertainty_spillback
```

The experiment writes its protocol before fitting, then trains/validates and
calibrates the forecaster only on PEMS. SUMO arrivals on signal approach lanes
are aggregated in five-minute windows to match PEMS's sampling cadence; five
simulated history windows warm up each run before the held-out SUMO forecast
scores begin. Prediction intervals are initialized from PEMS block-calibration
residuals and adapt after each matching SUMO outcome is observed; calibration
state resets by lane and run. The report includes empirical coverage, mean
interval width, and final adaptive miscoverage level. This is empirical online
adaptation, not a distribution-free guarantee under arbitrary domain shift.
It compares the SUMO actuated program, fixed-time, longest queue,
max-pressure, forecast, spillback, confidence/storage ablations, and the full
uncertainty-spillback controller. The protocol, raw runs, paired statistical
summary, PEMS-trained model, trip-info reports, and simulator/scenario metadata
are written under the output directory.
Each run also records SUMO teleport-start, teleport-end, and colliding-vehicle
event counts. Treat these as traffic-quality diagnostics alongside wait,
throughput, and queue metrics; colliding-vehicle counts count vehicle IDs, so
one multi-vehicle collision can contribute more than one.

The full defaults use 30 seeds, ten controllers, four scenarios, and four
simulated hours per run. This is a large campaign; use the bounded command
above first, then explicitly choose the full duration/seeds after checking
that the scenario and output metrics are appropriate for the study. The main
scenario stress tests demand scaling, noisy observations, and a deterministic
road-speed incident. Matched inference reports Wilcoxon tests, paired Student-t
intervals, Cohen's dz, and Holm-adjusted p-values.

**Important scope limitation:** the pinned MoST repository was tested upstream
with SUMO 1.14, while this workflow uses SUMO 1.28. Its adapted demand subset
contains commercial, special, and highway vehicle routes; it excludes upstream
bus, train, and pedestrian files and does not provide a general private-car
commuter demand set. Treat this as a reproducible external-simulator feasibility
test—not a calibrated passenger-traffic validation. The generated summary and
metadata disclose the SUMO version, network/demand source, selected route
files, forecast calibration, and coverage results. A paper making stronger
claims still needs a validated passenger-traffic SUMO scenario and documented
demand calibration or independent field validation.

Click **EDIT TRIP** in the network game (or press **L**) and type a start and finish address; matching Photon suggestions appear as you type. Select a suggestion or enter `latitude, longitude`, then choose **LOAD ROUTE**. Address-based routing downloads the surrounding drivable OpenStreetMap network and highlights the fastest route using OSM speed tags, with road-class defaults where speed tags are missing. If Overpass is unavailable or disconnected, the app falls back to OSRM for a driving route and ETA, and labels the map as selected-route-only because surrounding streets were not downloaded. The ETA is separate from simulated queue and signal delay and is not live-traffic data. Address lookup needs internet access for Photon, Nominatim, Overpass, and the OSRM fallback. The existing `--osm` option remains available for local XML extracts.

The printed `congestion_confusion_matrix` follows the order in `congestion_classes`; rows are actual classes and columns are predicted classes. For example, with `['low', 'medium', 'high']`, cell `[2][1]` counts truly high-flow samples predicted as medium. `high_congestion_gini` measures ranking quality for the high class; 1 is perfect, 0 is no better than random ranking, and negative values are worse than random.

The robustness suite compares fixed-time, longest-queue, forecast-aware, and spillback-aware controllers on matched seeds under nominal and within-run demand-shift conditions, low/peak demand, noisy/missing sensors, a reduced-capacity road incident, and combined stress. The within-run shift increases demand to 1.75 times base at 30% of the run and reduces it to 0.55 times base at 65%. The suite reports average wait, average queue, completed-trip travel time, throughput, and spillback, with across-seed standard deviation and an approximate 95% confidence interval. Detailed per-seed measurements are written to `results/network_robustness.csv`.

## Shared-policy PPO (optional)

Install the reinforcement-learning dependencies:

```powershell
pip install -r requirements-rl.txt
```

Train forecast-enabled PPO and a matched current-state-only ablation:

```powershell
python main.py --network --train-ppo --timesteps 50000
python main.py --network --train-ppo-current-only --timesteps 50000
python main.py --network --controller ppo --steps 300
python main.py --network --controller ppo --current-only --steps 300
python main.py --network --controller ppo --robustness --steps 300 --seeds 3
python main.py --network --controller ppo --current-only --robustness --steps 300 --seeds 3
```

One policy is shared across intersections and emits one phase action per intersection. Minimum green duration and an all-red clearance interval are enforced by the simulator. PPO reward accounts for vehicles served, network queues, and blocked movements. Compare the forecast-enabled and current-state-only models using matched seeds and scenarios; measure results rather than assuming forecasts improve performance.

The CLI defaults to 5,000 PPO steps for a shorter initial run; use a larger `--timesteps` value for research training. Training reports progress periodically. If you press Ctrl+C, the current partial model is saved and the program exits cleanly; evaluate it only as an intermediate checkpoint, not as a converged policy.

The two PPO robustness commands save their per-seed results separately (`network_robustness.csv` and `network_robustness_current_only.csv`) so the ablation outputs are easy to compare.

## Random Forest metaheuristic benchmark

Compare GA, DE, PSO, ABC, GWO, and WOA on both RF hyperparameter tuning and
selection of traffic-flow lags:

```powershell
python -m ml.metaheuristic_benchmark --data data/PEMS04.npz
```

Each optimizer receives the same number of objective evaluations. The report
ranks algorithms by mean validation MAE (lower is better), with the default RF
baseline shown for context. Data is split chronologically into 70% train, 15%
validation, and 15% test; validation selects the best optimizer solutions, and
the test tail is reserved for final comparison. Feature-selection candidates
use the default RF and optimize a binary mask over the previous flow lags.
Their objective includes a small sparsity penalty, while the displayed ranking
uses validation MAE and reports the selected lag count separately.

Open `results/metaheuristic_benchmark/index.html` for the comparison charts.
The run-level scores and configurations are in `runs.csv`, the convergence
history is in `convergence.csv`, and `summary.json` names the weakest optimizer
for each task. “Weakest” means the highest mean validation MAE on this dataset,
search space, seed set, and evaluation budget; it is not a universal ranking.
The default 2 seeds and 12 evaluations require 288 candidate fits, plus final
test fits and baselines. Increase the budget and seed count for a more thorough
comparison (`--seeds 3 --budget 24` requires 864 candidate fits).

### Metaheuristic self-tuning and signal-control evaluation

To connect optimizer comparison to the traffic controller, run:

```powershell
python main.py --network --metaheuristic-control-experiment `
  --data data/PEMS04.npz --steps 300 `
  --metaheuristic-optimizer-budget 24 `
  --metaheuristic-optimizer-seeds 3 `
  --metaheuristic-tuning-candidates 8 `
  --metaheuristic-tuning-budget 12 `
  --metaheuristic-tuning-repeats 2 `
  --research-seeds 10 `
  --research-topologies grid_2x2 grid_2x3 grid_3x3 `
  --metaheuristic-control-scenarios demand_shift combined_stress `
  --research-output-dir results/metaheuristic_control
```

This workflow first runs the six Random Forest hyperparameter searches with
matched RF-fit budgets and repeated search seeds. It defines the weakest
optimizer as the method with the highest mean best validation MAE, then uses
random search over that method's algorithm-specific parameters
(GA crossover/mutation, DE differential weight/crossover, PSO inertia and
attraction weights, ABC perturbation/abandonment, GWO convergence schedule, or
WOA convergence/spiral/exploration settings). Candidate settings are compared
using repeated validation searches only. The chronological PEMS data are partitioned into train (60%), validation
(15%), calibration (10%), and untouched test (15%) segments. The test split
reports final forecast MAE and never selects the weak optimizer, Random Forest
parameters, or optimizer parameters; the separate calibration split initializes
prediction intervals.

The selected RF configuration from each optimizer, the internally tuned
weakest method, the default RF, and a moving-average forecast are evaluated
under forecast, spillback, and uncertainty-spillback signal policies. Fixed-
time, longest-queue, and max-pressure policies provide no-forecast control
baselines. Every topology, scenario, and seed uses matched simulation settings.
This matrix tests forecast-source effects within forecast-dependent policies
and controller effects against longest-queue control; it does not claim that
the metaheuristics themselves control signals. The lowest- or highest-scoring
optimizer is dataset-, search-space-, seed-, and budget-specific, not
universally best or weakest. Internal-parameter tuning is bounded random
search, not proof of globally optimal optimizer settings.

The experiment includes a `demand_shift` case that raises demand to 1.75 times
its configured base at 30% of the run and lowers it to 0.55 times base at 65%.
It also compares four online sources under uncertainty-spillback control: an
online default Random Forest, a single offline-best optimizer, a six-optimizer
selector using rolling validation MAE, and the full selector using recent
prequential MAE. All four start with persistence forecasts, score each
simulated approach-arrival prediction before receiving its target, and then add
the observed sample to a bounded recent-data window. After the configured
warm-up, each optimizer retunes at a fixed observation interval using the same
rolling chronological train/validation split and per-optimizer RF-fit budget.
The online portfolio selects the optimizer with the lowest recent
prequential MAE for its current model generation; lifetime prequential MAE is
also reported per optimizer. Each online run records actual RF fit count and
retuning wall time, so portfolio gains can be judged against extra computation.
Paired `control_comparisons.csv` rows compare the full online portfolio against
each online ablation on the same scenario and seed. Train/validation splits keep
all approach samples from a simulation timestep together. Selection is global
across approaches, not a separate optimizer per intersection. These online
models learn from generated simulator arrivals, not PEMS test data.
`online_adaptation.csv` records each retuning event, chosen optimizer,
validation scores, RF settings, RF fit count, and retuning time.
`control_runs.csv` also records online tuning counts, selection counts, and
per-optimizer prequential MAE. Use `--online-minimum-samples`,
`--online-retune-interval`,
`--online-window-size`, and `--online-optimizer-budget` to control warm-up,
update frequency, memory, and computation. Runtime grows with the number of
retunes and the number of optimizer fits at each update. The online optimizer
budget must be at least nine because eight fits initialize the shared optimizer
population; additional fits execute optimizer-specific search steps.

Outputs include the prewritten `protocol.json`, per-search `optimizer_runs.csv`,
candidate-level `optimizer_self_tuning.csv`, held-out forecast comparison
`tuned_vs_untuned_forecast.csv`, matched signal-control runs
`control_runs.csv`, grouped `control_summary.csv`, paired comparisons against
the moving-average forecast and longest-queue controller in
`control_comparisons.csv`, paired tuned-versus-untuned controller outcomes
`tuned_vs_untuned_control.csv`, online update history in
`online_adaptation.csv` when at least one retune occurs, and `metadata.json`.
Control metrics include
wait and travel time for completed trips, queue, throughput, spillback,
forecast MAE/coverage, RF fit count, retuning time, and simulation runtime.
PEMS-to-simulator transfer remains cross-domain simulation evaluation, not
field validation. Each topology, scenario, and seed runs three no-forecast
baselines, nine fixed forecast sources under three forecast-dependent policies,
and four online forecast sources under uncertainty-spillback control.

## Project structure

- `models/`: vehicles, lanes, and intersections
- `simulation/`: single and multi-intersection engines, PPO environment, robustness scenarios, CSV logs, and Pygame viewers
- `algorithms/`: signal control and routing
- `ml/`: traffic-flow data, forecasting, and model training
- `data/`: sample and PEMS traffic datasets
