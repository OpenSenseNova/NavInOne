"""Run NavInOne on LHPR-VLN-114 or MultiON 2.0."""

import argparse
import json
import os
import sys
from pathlib import Path

from navinone.paths import configure_caches, work_dir

BENCHMARKS = ("lhpr_vln_114", "multion_2_0")


def new_runner(benchmark, setting, args):
    from navinone._runtime.core.render_platforms import EGLPlatform
    from navinone._runtime.evaluation.parallel_runner import ParallelRunner
    from navinone._runtime.simulators.habitat_sim.v0_3_0.simulator import HabitatSimulatorV030
    from navinone._runtime.simulators.subprocess_runner import SubprocessRunner
    from navinone._runtime.tasks.lhpr_vln.task import LHPRVLNTask
    from navinone._runtime.tasks.multion.task import MultiONTask

    path = Path("configs/eval") / f"{benchmark}.json"
    settings = json.loads(path.read_text())["settings"]
    if setting not in settings:
        raise ValueError(f"Choose a {benchmark} setting from: {', '.join(settings)}")

    class BenchmarkRunner(ParallelRunner):
        def _create_task(self):
            task = LHPRVLNTask if benchmark == "lhpr_vln_114" else MultiONTask
            overrides = settings[setting]
            max_steps = getattr(args, "max_steps", None)
            if max_steps is not None:
                overrides = {**overrides, "max_steps": max_steps,
                             "simulator_configs": {**overrides["simulator_configs"], "max_steps": max_steps}}
            return task(split_yaml_path=path, data_dir="data", config_overrides=overrides)

        def _setup_render_platform(self, backend=None):
            return EGLPlatform()

        def _prepare_simulator_environment(self, simulator_key, *, task=None):
            from importlib.metadata import PackageNotFoundError, version
            try:
                installed = version("habitat-sim")
            except PackageNotFoundError:
                import habitat_sim
                installed = habitat_sim.__version__
            if installed != "0.3.0":
                raise RuntimeError(f"The paper used Habitat-Sim 0.3.0; found {installed}.")

        def _create_simulator(self, simulator_key, task=None, label="bridge", worker_id=0):
            cfg = dict(task.simulator_kwargs)
            visible = args.sim_gpus[worker_id % len(args.sim_gpus)]
            cfg["_assigned_gpu_id"] = visible
            runner = SubprocessRunner(
                python_executable=sys.executable,
                bridge_script_path=task.get_bridge_script_path(),
                render_platform=EGLPlatform(),
                extra_args=["--data-dir", "data", "--simulator-kwargs", json.dumps(cfg)],
                command_timeout=float(task.simulator_configs.get("command_timeout", 900)),
                startup_timeout=float(task.simulator_configs.get("startup_timeout", 300)),
                label=label,
            )
            runner.launch()
            sim = HabitatSimulatorV030()
            sim.set_runner(runner)
            return sim, runner

    return BenchmarkRunner(
        task_name=setting, agent_type="vlnagent", model=args.model_name, backend="vllm",
        llm_base_url=args.llm_url, llm_kwargs_raw='{"skip_special_tokens": false}',
        data_dir="data",
        output_dir=work_dir(args.output), episodes=args.episodes,
        num_parallel=args.workers, sim_gpus=args.sim_gpus, render_platform="egl",
        allow_gpu_overlap=True, run_name=args.run_name,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--setting", help="MultiON: 3ON_CYL, 3ON_NAT, 5ON_CYL or 5ON_NAT")
    parser.add_argument("--lhpr-adapter", type=Path, help="Repository-relative directory of the LHPR-VLN adapter")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8000/v1",
                        help="OpenAI-compatible endpoint. Set NAVINONE_API_KEY if it requires authentication.")
    parser.add_argument("--model-name", default="navinone")
    parser.add_argument("--workers", default=16, type=int)
    parser.add_argument("--sim-gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--episodes", help="Episode IDs or index ranges; e.g. :1 for the first episode")
    parser.add_argument("--max-steps", type=int, help="Override the episode step limit for a short run")
    parser.add_argument("--output", default="outputs/eval")
    parser.add_argument("--run-name")
    parser.add_argument("--check-data", action="store_true", help="Load all episode definitions without starting inference")
    args = parser.parse_args()
    if not args.llm_url.strip():
        parser.error("--llm-url cannot be empty")
    if args.workers < 1 or any(i < 0 for i in args.sim_gpus):
        parser.error("workers must be positive; GPU indices must be non-negative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.lhpr_adapter is not None:
        if args.benchmark != "lhpr_vln_114":
            parser.error("--lhpr-adapter is only used by LHPR-VLN evaluation.")
        if args.lhpr_adapter.is_absolute():
            parser.error("--lhpr-adapter must be relative to the repository root.")
        modules = ("metrics.py", "scene_config.py", "scene_simulator.py")
        missing = [name for name in modules if not (args.lhpr_adapter / name).is_file()]
        if missing:
            parser.error(f"Missing files in LHPR-VLN adapter {args.lhpr_adapter}: {', '.join(missing)}")
        os.environ["NAVINONE_LHPR_ADAPTER"] = str(args.lhpr_adapter)
    configure_caches()
    os.environ["PYTHONPATH"] = str(Path("src").resolve())
    setting = args.setting or args.benchmark
    runner = new_runner(args.benchmark, setting, args)
    task = runner._create_task()
    loaded = task.load_episodes()
    expected = 114 if args.benchmark == "lhpr_vln_114" else 1050
    if len(loaded) != expected:
        parser.error(f"{setting}: expected {expected} episodes, got {len(loaded)}")
    if args.check_data:
        print(f"{setting}: validated {len(loaded)} episode definitions")
        return
    if (runner.output_dir / runner.task_name / runner.run_id).exists():
        parser.error("An evaluation with that name already exists; choose a fresh --run-name")
    runner.run()
    summary = runner.summary
    if summary is None:
        raise SystemExit(f"{setting}: no evaluation summary was produced")
    if not summary["expected_episodes"]:
        raise SystemExit(f"{setting}: no episodes selected")
    failed = summary["failed_episodes"]
    missing = summary["missing_episodes"]
    metrics = summary["metrics"]
    if failed or missing or "aggregation_error" in metrics:
        message = f"{setting}: incomplete evaluation ({failed} failed, {missing} missing)"
        if "aggregation_error" in metrics:
            message += f", aggregation failed: {metrics['aggregation_error']}"
        raise SystemExit(f"{message}. See {runner.run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
