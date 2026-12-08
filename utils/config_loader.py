"""Read the three defaults followed by a YAML overlay and explicit CLI values."""
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED_SPLIT = 2 ** 31


def scenario_names(cfg):
    return list(cfg["rates"]) + ["dynamic"]


def load_config(overlay=None, base=None, overrides=None):
    cfg = {}
    for name in ("default", "simulation", "training"):
        with (ROOT / "configs" / (name + ".yaml")).open(encoding="utf8") as stream:
            cfg.update(yaml.safe_load(stream))
    layers = [base or {}]
    if overlay:
        with Path(overlay).open(encoding="utf8") as stream:
            layers.append(yaml.safe_load(stream) or {})
    layers.append(overrides or {})
    for values in layers:
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a YAML mapping.")
        unknown = set(values) - set(cfg)
        if unknown:
            raise ValueError("Unknown settings: " + ", ".join(sorted(unknown)))
        cfg.update(values)
    validate(cfg)
    return cfg


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(cfg):
    if cfg["algorithm"] not in ("shared_double", "joint"):
        raise ValueError("algorithm must be shared_double or joint")
    widths = cfg["hidden_sizes"]
    if (not isinstance(widths, list) or not 1 <= len(widths) <= 4 or
            any(type(n) is not int or not 1 <= n <= 512 for n in widths)):
        raise ValueError("Choose 1 to 4 hidden widths from 1 to 512.")
    integer_keys = ("epochs episodes_per_epoch max_steps batch_size replay_size warmup_steps "
                    "learn_every target_interval epsilon_decay_steps checkpoint_interval "
                    "eval_episodes cells_per_segment min_green max_green yellow all_red "
                    "fixed_green fps moving_average").split()
    for key in integer_keys:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key + " must be a positive integer")
    for key in ("simulation_speed", "queue_scale", "wait_scale", "learning_rate"):
        if not finite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + " must be positive and finite")
    for key in ("epsilon_start", "epsilon_end", "gamma"):
        if not finite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError(key + " must be in [0, 1]")
    if cfg["device"] != "cpu" or cfg["epsilon_start"] < cfg["epsilon_end"]:
        raise ValueError("Use CPU and a non-increasing epsilon schedule.")
    if cfg["batch_size"] > cfg["replay_size"] or cfg["min_green"] > cfg["max_green"]:
        raise ValueError("Check buffer/batch size and min/max green durations.")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2 ** 32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if (type(cfg["eval_seed"]) is not int or cfg["eval_seed"] < 0 or
            cfg["eval_seed"] + cfg["eval_episodes"] > SEED_SPLIT):
        raise ValueError("Evaluation seeds must be in [0, 2**31).")
    if not isinstance(cfg["output_dir"], str) or not cfg["output_dir"]:
        raise ValueError("output_dir must be a nonempty path string")
    if cfg["checkpoint_dir"] is not None and not isinstance(cfg["checkpoint_dir"], str):
        raise ValueError("checkpoint_dir must be a path or null")
    rates = cfg["rates"]
    if not isinstance(rates, dict) or not {"balanced", "horizontal", "vertical"} <= set(rates) or "dynamic" in rates:
        raise ValueError("Supply the three base rate profiles. The dynamic name is reserved.")
    for name, values in rates.items():
        if (not isinstance(name, str) or not isinstance(values, list) or len(values) != 4 or
                not all(finite(v) and v >= 0 for v in values)):
            raise ValueError("Each rates profile requires four nonnegative finite rates.")
    previous = 0
    for end, name in cfg["dynamic_schedule"]:
        if not finite(end) or not previous < end <= 1 or name not in rates:
            raise ValueError("Invalid dynamic scenario stage.")
        previous = end
    if previous != 1:
        raise ValueError("Dynamic schedule must end at 1.0.")
    mix = cfg["training_mix"]
    if (not isinstance(mix, dict) or not mix or not set(mix) <= set(scenario_names(cfg)) or
            not all(finite(v) and v >= 0 for v in mix.values()) or sum(mix.values()) <= 0):
        raise ValueError("Invalid training scenario weights.")
