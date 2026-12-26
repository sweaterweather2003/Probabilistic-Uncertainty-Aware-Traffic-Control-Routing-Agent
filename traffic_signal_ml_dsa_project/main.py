import argparse
from dataclasses import replace as dataclass_replace
from pathlib import Path

from config import SimulationConfig
from simulation.traffic_simulator import TrafficSimulator
from utils.display import comparison


def _should_open_live_metaheuristic_monitor(args):
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--train-ml", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--compare-live",
        action="store_true",
        help="Open a separate GA/DE/PSO/ABC/GWO/WOA training and live-test graphs window",
    )
    parser.add_argument(
        "--metaheuristic-budget",
        type=int,
        default=8,
        help="Random Forest fits per optimizer during live historical-data tuning (minimum 8)",
    )
    parser.add_argument(
        "--metaheuristic-seeds",
        type=int,
        default=1,
        help="Search seeds per optimizer in the live training dashboard",
    )
    parser.add_argument("--run-fpac", action="store_true")
    parser.add_argument("--animate", action="store_true", help="Open the interactive Pygame simulation")
    parser.add_argument("--network", action="store_true", help="Run the multi-intersection network simulator")
    parser.add_argument("--train-ppo", action="store_true", help="Train shared-policy PPO for the network")
    parser.add_argument(
        "--train-ppo-current-only",
        action="store_true",
        help="Train a matched PPO ablation without forecast features",
    )
    parser.add_argument("--robustness", action="store_true", help="Evaluate network controllers under changed conditions")
    parser.add_argument(
        "--research-experiment",
        action="store_true",
        help="Run matched-seed controller, ablation, and sensor-stress experiments",
    )
    parser.add_argument(
        "--metaheuristic-control-experiment",
        action="store_true",
        help=(
            "Compare six RF-tuning optimizers, tune the validation-weakest "
            "optimizer, and compare fixed and online forecasts in matched "
            "signal-control runs"
        ),
    )
    parser.add_argument(
        "--metaheuristic-optimizer-budget",
        type=int,
        default=24,
        help="Random Forest validation fits per optimizer search seed",
    )
    parser.add_argument(
        "--metaheuristic-optimizer-seeds",
        type=int,
        default=3,
        help="Repeated search seeds used to rank the six optimizers",
    )
    parser.add_argument(
        "--metaheuristic-tuning-candidates",
        type=int,
        default=8,
        help="Optimizer-internal parameter settings tested for the weakest method",
    )
    parser.add_argument(
        "--metaheuristic-tuning-budget",
        type=int,
        default=12,
        help="Random Forest fits per internal-parameter candidate and repeat",
    )
    parser.add_argument(
        "--metaheuristic-tuning-repeats",
        type=int,
        default=2,
        help="Repeated validation searches per optimizer-parameter candidate",
    )
    parser.add_argument(
        "--online-minimum-samples",
        type=int,
        default=256,
        help="Past simulated approach-arrival samples required before online RF fitting",
    )
    parser.add_argument(
        "--online-retune-interval",
        type=int,
        default=1024,
        help="New simulator observations between online optimizer retunes",
    )
    parser.add_argument(
        "--online-window-size",
        type=int,
        default=2048,
        help="Maximum recent approach-arrival samples retained for online fitting",
    )
    parser.add_argument(
        "--online-optimizer-budget",
        type=int,
        default=12,
        help="Random Forest fits per optimizer at each online retune",
    )
    parser.add_argument(
        "--metaheuristic-control-scenarios",
        nargs="+",
        choices=[
            "nominal",
            "demand_shift",
            "low_demand",
            "peak_demand",
            "noisy_sensors",
            "missing_sensors",
            "incident_A_B",
            "incident_recovery",
            "combined_stress",
            "routing_feedback",
        ],
        default=["nominal", "demand_shift", "combined_stress"],
        help="Matched internal-simulator scenarios for forecast-to-control evaluation",
    )
    parser.add_argument(
        "--research-sample-limit",
        type=int,
        default=50_000,
        help="Maximum PEMS samples per dataset and split used in the network research experiment",
    )
    parser.add_argument(
        "--research-seeds",
        type=int,
        default=30,
        help="Independent matched evaluation seeds for the research experiment (minimum 2)",
    )
    parser.add_argument(
        "--research-topologies",
        nargs="+",
        choices=["grid_2x2", "grid_2x3", "grid_3x3"],
        default=["grid_2x2", "grid_2x3", "grid_3x3"],
        help="Grid layouts included in the preplanned research evaluation",
    )
    parser.add_argument(
        "--research-output-dir",
        default="results/research",
        help="Directory for research model, raw results, summaries, and metadata",
    )
    parser.add_argument(
        "--current-only",
        action="store_true",
        help="Hide forecasts from network controller observations",
    )
    parser.add_argument(
        "--controller",
        choices=[
            "fixed",
            "longest_queue",
            "max_pressure",
            "forecast",
            "spillback",
            "confidence_forecast",
            "storage_forecast",
            "uncertainty_spillback",
            "ppo",
        ],
        default="spillback",
    )
    parser.add_argument("--timesteps", type=int, default=5_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", help="Optional CSV path for robustness results")
    parser.add_argument(
        "--data",
        help=(
            "Traffic dataset to forecast from; --train-ml also discovers other "
            "supported datasets in the same folder. For --research-experiment, "
            "use a PEMS .npz file or directory of PEMS .npz files (default: data/)"
        ),
    )
    parser.add_argument(
        "--lane-forecast-model",
        help="Saved approach-arrival Random Forest from a research experiment",
    )
    parser.add_argument(
        "--forecast-router-model",
        help="Saved TrafficForecastRouter artifact",
    )
    parser.add_argument(
        "--reference-lane-forecast-model",
        help="Saved reference approach-arrival forecaster used after escalation",
    )
    parser.add_argument(
        "--forecast-router-tau",
        type=float,
        default=0.6,
        help="Escalate when P(cheap forecast succeeds) is below this value",
    )
    parser.add_argument(
        "--decision-trace",
        help="Write real-time routing decisions to this JSONL file",
    )
    parser.add_argument(
        "--decision-trace-pipeline",
        choices=["rf", "agentic", "active"],
        help="Pipeline label written to the decision trace",
    )
    parser.add_argument(
        "--pygame-preview-image",
        help="Write periodic Pygame preview frames to this PNG path",
    )
    parser.add_argument(
        "--osm",
        help="Path to an OSM XML extract for a real street network (for network mode only).",
    )
    parser.add_argument(
        "--start-location",
        help="Starting address or place name for an online OSM driving route.",
    )
    parser.add_argument(
        "--end-location",
        help="Destination address or place name for an online OSM driving route.",
    )
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=["historical_average", "random_forest", "xgboost"],
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument(
        "--network-arrivals-per-step",
        type=float,
        help=(
            "Mean background vehicles spawned per network simulation step; "
            "increase to create repeatable congestion stress"
        ),
    )
    parser.add_argument(
        "--background-demand",
        action="store_true",
        help="Start the interactive network game with background arrivals enabled",
    )
    parser.add_argument(
        "--fresh-online-learner",
        action="store_true",
        help=(
            "Start a fresh interactive network queue learner and save it "
            "separately from the continued-learning checkpoint"
        ),
    )
    parser.add_argument(
        "--continue-fresh-online-learner",
        action="store_true",
        help=(
            "Continue the checkpoint created by --fresh-online-learner "
            "and compare performance with prior runs"
        ),
    )
    args = parser.parse_args()
    cfg = SimulationConfig(steps=args.steps)
    live_metaheuristics = _should_open_live_metaheuristic_monitor(args)

    if bool(args.start_location) != bool(args.end_location):
        parser.error("--start-location and --end-location must be supplied together.")
    if args.start_location and not args.network:
        parser.error("Address-based OSM routing requires --network.")
    if args.start_location and args.osm:
        parser.error("Use either --osm or address locations, not both.")
    if args.network_arrivals_per_step is not None and args.network_arrivals_per_step < 0:
        parser.error("--network-arrivals-per-step must not be negative.")
    if args.background_demand and not args.network:
        parser.error("--background-demand requires --network.")
    if args.background_demand and not (args.animate or args.compare_live):
        parser.error(
            "--background-demand requires the interactive network viewer."
        )
    if args.fresh_online_learner and not (
        args.network and (args.animate or args.compare_live)
    ):
        parser.error(
            "--fresh-online-learner requires the interactive network viewer."
        )
    if args.fresh_online_learner and args.continue_fresh_online_learner:
        parser.error(
            "Choose either --fresh-online-learner or "
            "--continue-fresh-online-learner, not both."
        )
    if args.continue_fresh_online_learner and not (
        args.network and (args.animate or args.compare_live)
    ):
        parser.error(
            "--continue-fresh-online-learner requires the interactive network viewer."
        )
    fresh_checkpoint = (
        Path(__file__).resolve().parent
        / "models_saved"
        / "interactive_network_queue_sgd_fresh.joblib"
    )
    if args.continue_fresh_online_learner and not fresh_checkpoint.exists():
        parser.error(
            "No fresh learner checkpoint exists yet. Run once with "
            "--fresh-online-learner first."
        )
    if args.compare_live and not args.network:
        parser.error("--compare-live requires --network.")
    if live_metaheuristics and args.metaheuristic_budget < 8:
        parser.error("--metaheuristic-budget must be at least 8.")
    if live_metaheuristics and args.metaheuristic_seeds < 1:
        parser.error("--metaheuristic-seeds must be at least 1.")
    if args.compare_live and (
        args.train_ppo
        or args.train_ppo_current_only
        or args.robustness
        or args.research_experiment
    ):
        parser.error("--compare-live cannot be combined with training or batch evaluation modes.")
    if args.start_location and (
        args.train_ppo or args.train_ppo_current_only or args.controller == "ppo"
    ):
        parser.error("PPO currently requires the fixed-size built-in traffic networks.")
    if args.research_experiment and (
        args.train_ppo or args.train_ppo_current_only or args.robustness or args.controller == "ppo"
    ):
        parser.error(
            "--research-experiment runs its own matched controller suite; "
            "do not combine it with PPO training, PPO evaluation, or --robustness."
        )
    if args.research_experiment and args.metaheuristic_control_experiment:
        parser.error(
            "Choose either --research-experiment or "
            "--metaheuristic-control-experiment."
        )
    if args.metaheuristic_control_experiment and not args.network:
        parser.error("--metaheuristic-control-experiment requires --network.")
    if args.metaheuristic_control_experiment and (
        args.animate
        or args.osm
        or args.start_location
        or args.train_ppo
        or args.train_ppo_current_only
        or args.robustness
        or args.lane_forecast_model
        or args.controller == "ppo"
        or args.current_only
    ):
        parser.error(
            "--metaheuristic-control-experiment runs its own matched "
            "controller matrix on built-in grid layouts; do not combine it with "
            "animation, OSM routing, PPO, robustness, current-only, or a saved "
            "lane forecaster."
        )
    if args.research_experiment and args.lane_forecast_model:
        parser.error(
            "--research-experiment trains its own lane-arrival forecast model; "
            "do not pass --lane-forecast-model."
        )
    if args.data and args.lane_forecast_model:
        parser.error(
            "Choose either aggregate historical --data or a lane-level "
            "--lane-forecast-model, not both."
        )
    if not 0 <= args.forecast_router_tau <= 1:
        parser.error("--forecast-router-tau must be in [0, 1].")
    if args.forecast_router_model and not args.lane_forecast_model:
        parser.error(
            "--forecast-router-model requires --lane-forecast-model."
        )
    if args.reference_lane_forecast_model and not args.forecast_router_model:
        parser.error(
            "--reference-lane-forecast-model requires --forecast-router-model."
        )

    if args.train_ml:
        from ml.forecasting import train

        _, metrics, path = train(args.data, args.model, args.lookback)
        print("ML metrics:", metrics)
        print("Saved:", path)
        return

    if args.train_ppo and args.train_ppo_current_only:
        parser.error("Choose only one PPO training mode.")
    if (args.train_ppo or args.train_ppo_current_only) and not args.network:
        parser.error("PPO training requires --network")
    if args.train_ppo and args.current_only:
        parser.error("Use --train-ppo-current-only to train without forecast features.")

    if args.network:
        from simulation.network_simulator import (
            NetworkSimulationConfig,
            NetworkTrafficSimulator,
            rectangular_grid_topology,
        )
        network_arrivals_per_step = (
            args.network_arrivals_per_step
            if args.network_arrivals_per_step is not None
            else cfg.arrivals_per_step / 2
        )

        if args.start_location:
            from simulation.city_network import load_city_route_network

            network_cfg = load_city_route_network(
                args.start_location,
                args.end_location,
                seed=cfg.seed,
                steps=args.steps,
                arrivals_per_step=network_arrivals_per_step,
                lane_capacity=cfg.lane_capacity,
                road_capacity=12,
                min_green_steps=cfg.min_green_steps,
                max_green_steps=cfg.max_green_steps,
                forecast_observation=not args.current_only,
            )
        elif args.osm:
            from simulation.osm_map import load_osm_network

            network_cfg = load_osm_network(
                args.osm,
                seed=cfg.seed,
                steps=args.steps,
                arrivals_per_step=network_arrivals_per_step,
                lane_capacity=cfg.lane_capacity,
                road_capacity=12,
                min_green_steps=cfg.min_green_steps,
                max_green_steps=cfg.max_green_steps,
                forecast_observation=not args.current_only,
            )
        else:
            network_cfg = NetworkSimulationConfig(
                seed=cfg.seed,
                steps=args.steps,
                arrivals_per_step=network_arrivals_per_step,
                lane_capacity=cfg.lane_capacity,
                road_capacity=12,
                min_green_steps=cfg.min_green_steps,
                max_green_steps=cfg.max_green_steps,
                forecast_observation=not args.current_only,
            )
            if args.animate or args.compare_live:
                nodes, edges, coordinates = rectangular_grid_topology(6, 6)
                network_cfg = dataclass_replace(
                    network_cfg,
                    nodes=nodes,
                    edges=edges,
                    coordinates=coordinates,
                )

        if network_cfg.baseline_drive_minutes is not None:
            print(
                f"OSM driving estimate: {network_cfg.baseline_drive_minutes:.1f} minutes "
                "(road-speed estimate, before simulated delays)."
            )

        if args.train_ppo or args.train_ppo_current_only:
            from simulation.ppo_controller import (
                CURRENT_ONLY_MODEL_PATH,
                MODEL_PATH,
                train_ppo,
            )

            train_forecast_model = args.train_ppo
            training_config = network_cfg
            model_path = MODEL_PATH
            if args.train_ppo_current_only:
                from dataclasses import replace

                training_config = replace(network_cfg, forecast_observation=False)
                model_path = CURRENT_ONLY_MODEL_PATH
                train_forecast_model = False
            try:
                model_path = train_ppo(training_config, args.timesteps, model_path)
            except KeyboardInterrupt:
                print(
                    "\nPPO training interrupted. A partial checkpoint was saved to "
                    f"{model_path}. It can be evaluated, but train longer before "
                    "drawing research conclusions."
                )
                return
            if train_forecast_model:
                print("Trained PPO with forecast features enabled.")
            else:
                print("Trained current-state-only PPO ablation.")
            print(f"Saved shared-policy PPO model: {model_path}")
            return

        forecaster = None
        sensor_profile = None
        lane_forecaster = None
        forecast_router = None
        reference_lane_forecaster = None
        decision_trace = None
        if args.lane_forecast_model:
            import joblib

            lane_forecaster = joblib.load(args.lane_forecast_model)
            if not callable(getattr(lane_forecaster, "predict_intervals", None)):
                parser.error(
                    "--lane-forecast-model must contain a fitted approach-arrival "
                    "Random Forest artifact."
                )
        if args.forecast_router_model:
            from ml.uncertainty_router import TrafficForecastRouter

            forecast_router = TrafficForecastRouter.load(
                args.forecast_router_model
            ).set_threshold(args.forecast_router_tau)
        if args.reference_lane_forecast_model:
            import joblib

            reference_lane_forecaster = joblib.load(
                args.reference_lane_forecast_model
            )
            if not callable(
                getattr(reference_lane_forecaster, "predict_intervals", None)
            ):
                parser.error(
                    "--reference-lane-forecast-model must contain a fitted "
                    "approach-arrival forecaster."
                )
        if args.decision_trace:
            from ml.decision_trace import DecisionTrace

            pipeline = args.decision_trace_pipeline or (
                "agentic" if forecast_router is not None else "rf"
            )
            decision_trace = DecisionTrace(
                args.decision_trace,
                pipeline=pipeline,
            )
        if args.data and not (
            args.train_ppo
            or args.train_ppo_current_only
            or args.research_experiment
            or args.metaheuristic_control_experiment
        ):
            from ml.dataset import aggregate_flow, load_flow_csv
            from ml.forecasting import load_or_train

            forecaster = load_or_train(args.data, args.model, args.lookback)
            sensor_profile = aggregate_flow(load_flow_csv(args.data))

        if args.metaheuristic_control_experiment:
            if args.research_sample_limit < 1:
                parser.error("--research-sample-limit must be positive.")
            if args.research_seeds < 2:
                parser.error("--research-seeds must be at least 2.")
            if args.metaheuristic_optimizer_budget < 4:
                parser.error("--metaheuristic-optimizer-budget must be at least 4.")
            if args.metaheuristic_optimizer_seeds < 2:
                parser.error("--metaheuristic-optimizer-seeds must be at least 2.")
            if args.metaheuristic_tuning_candidates < 2:
                parser.error("--metaheuristic-tuning-candidates must be at least 2.")
            if args.metaheuristic_tuning_budget < 4:
                parser.error("--metaheuristic-tuning-budget must be at least 4.")
            if args.metaheuristic_tuning_repeats < 1:
                parser.error("--metaheuristic-tuning-repeats must be positive.")
            if args.online_minimum_samples < 10:
                parser.error("--online-minimum-samples must be at least 10.")
            if args.online_retune_interval < 1:
                parser.error("--online-retune-interval must be positive.")
            if args.online_window_size < args.online_minimum_samples:
                parser.error(
                    "--online-window-size must be at least --online-minimum-samples."
                )
            if args.online_optimizer_budget < 9:
                parser.error("--online-optimizer-budget must be at least 9.")
            from simulation.metaheuristic_control_experiment import (
                run_metaheuristic_control_experiment,
            )

            result = run_metaheuristic_control_experiment(
                network_cfg,
                data_path=args.data,
                output_dir=args.research_output_dir,
                max_samples_per_dataset=args.research_sample_limit,
                optimizer_budget=args.metaheuristic_optimizer_budget,
                optimizer_seeds=args.metaheuristic_optimizer_seeds,
                tuning_candidates=args.metaheuristic_tuning_candidates,
                tuning_budget=args.metaheuristic_tuning_budget,
                tuning_repeats=args.metaheuristic_tuning_repeats,
                control_seeds=args.research_seeds,
                topologies=args.research_topologies,
                scenarios=args.metaheuristic_control_scenarios,
                online_minimum_samples=args.online_minimum_samples,
                online_retune_interval_samples=args.online_retune_interval,
                online_window_size=args.online_window_size,
                online_optimizer_budget=args.online_optimizer_budget,
            )
            metadata = result[-1]
            print(
                "Weakest optimizer by mean validation MAE: "
                f"{metadata['weakest_optimizer_before_tuning']}"
            )
            print(
                "Weakest method after tuning (validation ranking): "
                f"{metadata['weakest_optimizer_after_tuning_validation']}"
            )
            print(f"Optimizer runs: {args.research_output_dir}\\optimizer_runs.csv")
            print(
                "Internal tuning: "
                f"{args.research_output_dir}\\optimizer_self_tuning.csv"
            )
            print(f"Control runs: {args.research_output_dir}\\control_runs.csv")
            print(
                "Control summary: "
                f"{args.research_output_dir}\\control_summary.csv"
            )
            print(
                "Control comparisons: "
                f"{args.research_output_dir}\\control_comparisons.csv"
            )
            if "online_adaptation.csv" in metadata["output_files"]:
                print(
                    "Online adaptation: "
                    f"{args.research_output_dir}\\online_adaptation.csv"
                )
            print(f"Metadata: {args.research_output_dir}\\metadata.json")
            return

        if args.research_experiment:
            if args.animate:
                parser.error("--research-experiment cannot be combined with --animate.")
            if args.research_sample_limit < 1:
                parser.error("--research-sample-limit must be positive.")
            if args.research_seeds < 2:
                parser.error("--research-seeds must be at least 2 for paired inference.")
            from simulation.research_experiments import run_research_experiment

            rows, summaries, metadata = run_research_experiment(
                network_cfg,
                seeds=args.research_seeds,
                data_path=args.data,
                output_dir=args.research_output_dir,
                max_samples_per_dataset=args.research_sample_limit,
                topologies=args.research_topologies,
            )
            print(
                f"Completed {len(rows)} matched research runs across "
                f"{metadata['experiment']['scenario_count']} scenarios."
            )
            print(f"Raw runs: {args.research_output_dir}\\research_runs.csv")
            print(f"Summary: {args.research_output_dir}\\research_summary.csv")
            print(f"Metadata: {args.research_output_dir}\\research_metadata.json")
            print(f"Analysis plan: {args.research_output_dir}\\research_protocol.json")
            print("topology   scenario             controller                    avg wait   p95 wait  avg queue  throughput  spillback  paired delta wait vs spillback  Holm-p")
            for row in summaries:
                average_wait = row["average_wait_steps_mean"]
                p95_wait = row["p95_wait_steps_mean"]
                paired_wait_delta = row[
                    "average_wait_steps_delta_vs_spillback_paired_mean"
                ]
                average_wait_text = (
                    f"{average_wait:.2f}" if average_wait is not None else "n/a"
                )
                p95_wait_text = (
                    f"{p95_wait:.2f}" if p95_wait is not None else "n/a"
                )
                paired_wait_delta_text = (
                    f"{paired_wait_delta:.2f}"
                    if paired_wait_delta is not None
                    else "n/a"
                )
                wilcoxon_p = row[
                    "average_wait_steps_delta_vs_spillback_holm_p"
                ]
                wilcoxon_text = f"{wilcoxon_p:.4g}" if wilcoxon_p is not None else "n/a"
                print(
                    f"{row['topology']:<11}"
                    f"{row['scenario']:<21}"
                    f"{row['controller']:<30}"
                    f"{average_wait_text:>9}"
                    f"{p95_wait_text:>11}"
                    f"{row['average_queue_mean']:>11.2f}"
                    f"{row['throughput_mean']:>12.1f}"
                    f"{row['spillback_blocked_mean']:>11.1f}"
                    f"{paired_wait_delta_text:>25}"
                    f"{wilcoxon_text:>14}"
                )
            return

        if args.robustness:
            from simulation.robustness import run_robustness_suite, summarize_robustness

            ppo_policy = None
            if args.controller == "ppo":
                from simulation.ppo_controller import (
                    CURRENT_ONLY_MODEL_PATH,
                    MODEL_PATH,
                    load_ppo,
                )

                ppo_policy = load_ppo(
                    CURRENT_ONLY_MODEL_PATH if args.current_only else MODEL_PATH
                )
            output_path = args.output or (
                "results/network_robustness_current_only.csv"
                if args.current_only
                else "results/network_robustness.csv"
            )
            rows = run_robustness_suite(
                network_cfg,
                args.seeds,
                output_path,
                ppo_policy,
                forecaster,
                sensor_profile,
                lane_forecaster,
            )
            print(f"Completed {len(rows)} matched scenario runs.")
            print(f"Detailed results saved to: {output_path}")
            print("scenario             controller       wait mean    std   95% CI   avg queue   trip sec   throughput   blocked")
            for row in summarize_robustness(rows):
                wait_ci = row["average_wait_steps_ci95"]
                ci_margin = (wait_ci[1] - wait_ci[0]) / 2 if wait_ci is not None else None
                deviation = row["average_wait_steps_std"]
                deviation_text = f"{deviation:.2f}" if deviation is not None else "n/a"
                ci_text = f"{ci_margin:.2f}" if ci_margin is not None else "n/a"
                print(
                    f"{row['scenario']:<21}{row['controller']:<17}"
                    f"{row['average_wait_steps_mean']:>9.2f}"
                    f"{deviation_text:>8}{ci_text:>9}"
                    f"{row['average_queue_mean']:>12.2f}"
                    f"{row['average_travel_time_steps_mean']:>11.2f}"
                    f"{row['throughput_mean']:>13.1f}"
                    f"{row['spillback_blocked_mean']:>10.1f}"
                )
            return

        route_queue_forecaster = None

        simulator = NetworkTrafficSimulator(
            network_cfg,
            forecaster,
            sensor_profile,
            lane_forecaster,
            route_queue_forecaster,
            forecast_router,
            reference_lane_forecaster,
            decision_trace,
        )
        policy = None
        if args.controller == "ppo":
            from simulation.ppo_controller import (
                CURRENT_ONLY_MODEL_PATH,
                MODEL_PATH,
                load_ppo,
            )

            policy = load_ppo(CURRENT_ONLY_MODEL_PATH if args.current_only else MODEL_PATH)
        if args.animate or args.compare_live:
            from simulation.network_pygame_viewer import run_network_viewer

            try:
                run_network_viewer(
                    simulator,
                    args.controller,
                    policy,
                    live_metaheuristics=live_metaheuristics,
                    training_data_path=args.data,
                    training_lookback=args.lookback,
                    training_budget=args.metaheuristic_budget,
                    training_seeds=args.metaheuristic_seeds,
                    background_demand=args.background_demand,
                    fresh_online_learner=args.fresh_online_learner,
                    continue_fresh_online_learner=(
                        args.continue_fresh_online_learner
                    ),
                    preview_image=args.pygame_preview_image,
                )
            except KeyboardInterrupt:
                print("\nNetwork simulation stopped.")
            return
        result = simulator.run(args.controller, policy)
        print(result.summary())
        return

    forecaster = None
    if args.data:
        from ml.forecasting import load_or_train

        forecaster = load_or_train(args.data, args.model, args.lookback)
    if args.animate:
        from simulation.pygame_viewer import run_viewer

        run_viewer(TrafficSimulator(cfg, forecaster))
        return

    if args.compare:
        results = [
            TrafficSimulator(cfg, forecaster).run(controller)
            for controller in ("fixed", "longest_queue", "max_pressure", "fpac")
        ]
        comparison(results)
        return

    result = TrafficSimulator(cfg, forecaster).run(
        "fpac" if args.run_fpac else "longest_queue"
    )
    print(result.summary())


if __name__ == "__main__":
    main()
