"""Simulate traffic, train signal controllers, and compare their performance."""
import argparse
import os
from pathlib import Path
import sys

import yaml

from utils.config_loader import ROOT, load_config, scenario_names

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    modes = result.add_subparsers(dest="mode", required=True)
    for name in ("simulate", "panel", "train", "evaluate", "playback", "compare", "dashboard"):
        p = modes.add_parser(name)
        p.add_argument("--config", metavar="YAML", help="Overlay the default configuration.")
        p.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE",
                       help="Override any YAML setting. Named flags take precedence.")
        p.add_argument("--output-dir", "--log-dir", dest="output_dir")
        if name != "dashboard":
            p.add_argument("--seed", type=int)
            p.add_argument("--max-steps", type=int)
            p.add_argument("--device", choices=["cpu"])
        if name in ("train", "simulate", "playback", "panel"):
            p.add_argument("--simulation-speed", type=float)
            p.add_argument("--fps", type=int)
        if name in ("train", "simulate"):
            display = p.add_mutually_exclusive_group()
            display.add_argument("--render", dest="render", action="store_true")
            display.add_argument("--no-render", dest="render", action="store_false")
            p.set_defaults(render=name == "simulate")
        if name in ("simulate", "evaluate", "playback", "compare"):
            p.add_argument("--scenario", help="A rate profile or dynamic; reports default to all.")
        if name == "panel":
            p.add_argument("--pygame", action="store_true", help="Open the desktop Pygame panel instead of the browser")
        if name == "simulate":
            p.add_argument("--controller", choices=["fixed", "queue", "random"], default="fixed")
        if name == "train":
            p.add_argument("--checkpoint-dir", help="Save checkpoints under a separate root, per run.")
            p.add_argument("--resume", metavar="CHECKPOINT")
            p.add_argument("--training-scenario", help="Train on one named scenario, overriding training_mix.")
            for key in ("epochs episodes_per_epoch batch_size replay_size warmup_steps learn_every "
                        "target_interval epsilon_decay_steps checkpoint_interval eval_episodes eval_seed").split():
                p.add_argument("--" + key.replace("_", "-"), type=int)
            for key in ("learning_rate", "gamma", "epsilon_start", "epsilon_end"):
                p.add_argument("--" + key.replace("_", "-"), type=float)
        if name in ("simulate", "train", "evaluate", "compare", "playback"):
            for key in ("cells_per_segment", "min_green", "max_green", "yellow", "all_red", "fixed_green"):
                p.add_argument("--" + key.replace("_", "-"), type=int)
        if name in ("evaluate", "compare"):
            p.add_argument("--episodes", type=int, help="Episodes per scenario.")
        if name in ("evaluate", "playback"):
            p.add_argument("--checkpoint", required=True)
        if name == "compare":
            p.add_argument("--checkpoint", nargs="+", action="append", default=[], metavar="FILE",
                           help="One or more checkpoints. Omit for a baseline-only comparison.")
        if name == "dashboard":
            p.add_argument("--run-dir", type=Path, help="Default: newest training run with episode metrics.")
            p.add_argument("--save", type=Path, help="Save the figure to this file.")
            p.add_argument("--moving-average", type=int)
    return result


def dispatch(args):
    a = vars(args)
    mode = args.mode
    resume = a.get("resume")
    paths = [p for group in a["checkpoint"] for p in group] if mode == "compare" else []
    source = resume or (paths[0] if paths else None)
    if mode in ("evaluate", "playback"):
        source = args.checkpoint
    base = None
    if source:
        from training.checkpoint_manager import load
        base = load(source)["config"]
    selection_keys = {"settings", "pygame", "mode", "config", "resume", "checkpoint", "episodes", "controller", "scenario",
                      "render", "run_dir", "save", "training_scenario"}
    overrides = {k: v for k, v in a.items() if k not in selection_keys and v is not None}
    if mode in ("evaluate", "compare", "playback"):
        overrides.pop("seed", None)
    if a.get("training_scenario"):
        overrides["training_mix"] = {a["training_scenario"]: 1}
    generic = {}
    for item in args.settings:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError("--set expects KEY=VALUE")
        generic[key] = yaml.safe_load(value)
    generic.update(overrides)
    if mode == "panel":
        base = load_config(ROOT / "configs" / "busy_live.yaml")
    cfg = load_config(args.config, base, generic)
    names = scenario_names(cfg)
    scenario = a.get("scenario")
    if scenario is not None and scenario not in names:
        raise ValueError("Choose a scenario from: " + ", ".join(names))
    if mode == "panel":
        if args.pygame:
            from visualization.panel import open_panel
        else:
            from visualization.web.server import open_panel
        return open_panel(cfg)
    if mode == "simulate":
        from evaluation.workflows import simulate
        return simulate(cfg, scenario or "balanced", cfg["seed"], args.controller, args.render)
    if mode == "train":
        if args.render:
            from visualization.live import live_training
            return live_training(cfg, resume)
        from training.trainer import run_training
        return run_training(cfg, resume)
    if mode == "dashboard":
        from visualization.dashboard import show_dashboard
        run = args.run_dir
        if run is None:
            logs = list(Path(cfg["output_dir"]).glob("train_*/training_metrics.csv"))
            if logs:
                run = max(logs, key=lambda p: p.stat().st_mtime).parent
        if run is None or not (run / "training_metrics.csv").is_file():
            raise ValueError("No episode metrics found. Use --run-dir for an existing training run.")
        return show_dashboard(run, cfg["moving_average"], args.save)
    import torch
    torch.set_num_threads(1)
    seed = args.seed if args.seed is not None else cfg["eval_seed"]
    if mode == "playback":
        from evaluation.workflows import playback
        if not 0 <= seed < 2 ** 31:
            raise ValueError("Playback seeds must be in [0, 2**31).")
        return playback(cfg, args.checkpoint, scenario or "balanced", seed)
    from evaluation.workflows import report
    count = args.episodes if args.episodes is not None else cfg["eval_episodes"]
    return report(cfg, paths if mode == "compare" else [args.checkpoint],
                  [scenario] if scenario else names, count, seed, mode == "compare")


def main(argv=None):
    cli = parser()
    argv = sys.argv[1:] if argv is None else argv
    try:
        return dispatch(cli.parse_args(argv or ["simulate"]))
    except (ValueError, FileNotFoundError, yaml.YAMLError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
