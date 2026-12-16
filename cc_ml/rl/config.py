"""rl.toml of a module: defaults plus the module's file (modules/<module>/rl.toml)."""
import copy
import tomllib
from pathlib import Path
from typing import Any

from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------------------------------------------------------
# Default value of every option of rl.toml. A module's rl.toml only sets what differs (see load), and an older
# run's config.json is completed with these values (see complete), so a new option must default to the previous
# behaviour. What each option means: wiki/rl-training.md (Configuration) and the comments in
# modules/rl_general/rl.toml.
DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "init": "scratch",
    "policy": {"log_std_init": -1.5, "log_std_min": -4.0, "critic_context": True},
    "env": {
        "decisions": 400, "bottleneck_gbps": [20.0, 100.0], "link_delay_us": [0.5, 5.0], "kmin_kb": [20.0, 100.0],
        "kmax_factor": [2.0, 5.0], "pmax": [0.1, 0.5], "init_rate_frac": [0.3, 1.5], "window_pkts": 64,
        "senders": 1, "start_gap_us": [0.0, 0.0],
        "capacity_change_prob": 0.0, "capacity_changes": [1, 2],
        "scenario_share": 0.0, "max_steps_per_episode": 2048, "segment": 256,
    },
    "scenarios": {"train": [], "held_out": [], "link_delays_us": [0.5, 1.0, 2.0, 5.0],
                  "held_out_link_delays_us": [10.0], "init_rate_frac": [1.0, 1.0]},
    "reward": {"kind": "capacity", "throughput": 1.0, "latency": 0.18, "loss": 0.67, "ecn": 0.0, "fairness": 0.0,
               "latency_cap": 20.0, "floor": 2.0 ** -10},
    "ppo": {
        "rounds": 500, "steps_per_round": 8192, "gamma": 0.99, "lam": 0.95, "clip": 0.2, "entropy": 0.01,
        "value_coef": 0.5, "epochs": 4, "minibatch": 2048, "lr": 1e-3, "critic_lr": 1e-3, "max_grad_norm": 0.5,
        "target_kl": 0.05, "critic_warmup_rounds": 0,
    },
    "run": {"jobs": 0, "checkpoint_every": 10, "eval_every": 25, "obs_buffer": 200000},
    "qat": {"rounds": 30, "lr": 1e-4, "target_kl": 0.02, "critic_warmup_rounds": 0, "log_std": "run",
            "checkpoint_every": 5, "eval_every": 10},
    "eval": {"cases": [], "scenarios": []},
}


# ------------------------------------------------------------------------------------------------------------------
# Loading, overriding and checking a configuration
# ------------------------------------------------------------------------------------------------------------------
def load(module: Module, path: Path | None = None) -> dict[str, Any]:
    """Reads a module's RL configuration: the defaults with the module's rl.toml merged over them.

    Every section of DEFAULTS is merged key by key, so rl.toml only needs the values that differ. [[eval.cases]] and
    [[eval.scenarios]] replace the (empty) default lists as a whole. An unknown key is an error, so a typo in rl.toml
    cannot be silently ignored.

    Args:
        module: the module whose modules/<name>/rl.toml is read.
        path: another rl.toml to read instead (ccml rl --config).

    Returns:
        The merged configuration as nested dicts, plus "_path": the file that was read.

    Raises:
        SystemExit: if the file does not exist or contains an unknown key.
    """
    path = path or module.dir / "rl.toml"
    if not path.is_file():
        raise SystemExit(f"{path} missing: reinforcement learning needs the module's rl.toml")
    cfg = _merge(DEFAULTS, tomllib.loads(path.read_text()), path.name)
    cfg["eval"].setdefault("cases", [])
    cfg["eval"].setdefault("scenarios", [])
    cfg["_path"] = str(path)
    return cfg


def override(cfg: dict[str, Any], items: list[str]) -> dict[str, Any]:
    """Applies --set overrides to a configuration, in place.

    Each item is "section.key=value" (deeper sections with more dots). The value is parsed as TOML, so numbers,
    booleans, quoted strings and lists all work: ppo.lr=3e-4, env.senders=4, env.start_gap_us=[0.0, 500.0],
    reward.kind="utility" (in a shell, quote the whole argument). Only existing keys can be overridden.

    Args:
        cfg: the configuration (from load, or a run's config.json); changed in place.
        items: the --set arguments, applied in order.

    Returns:
        cfg, for chaining.

    Raises:
        SystemExit: if an item has no "=", names a missing section or an unknown key.
    """
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set {item}: expected section.key=value")
        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                raise SystemExit(f"--set {item}: no section '{p}'")
            node = node[p]
        if parts[-1] not in node:
            raise SystemExit(f"--set {item}: unknown key '{parts[-1]}'")
        node[parts[-1]] = tomllib.loads(f"v = {value}")["v"]
    return cfg


def complete(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fills in the keys that an older run's config.json lacks, with today's defaults, in place.

    A run folder keeps the configuration it started with. When options are added later (e.g. the scenario mixture),
    resuming such a run (--resume) or fine-tuning it (ccml rl-qat) would fail on the missing keys. complete adds them
    with their default values, which reproduce the old behaviour (scenario_share 0, reward.kind capacity, ...).
    Values that are present are never changed.

    Args:
        cfg: a configuration as read from a run's config.json.

    Returns:
        cfg, completed.
    """
    def fill(base: dict[str, Any], node: dict[str, Any]) -> None:
        """Copies every key of base that node lacks into node, recursing into sections except eval."""
        for k, v in base.items():
            if k not in node:
                node[k] = copy.deepcopy(v)
            elif isinstance(v, dict) and isinstance(node[k], dict) and k != "eval":
                fill(v, node[k])
    fill(DEFAULTS, cfg)
    cfg["eval"].setdefault("scenarios", [])
    return cfg


def check(cfg: dict[str, Any]) -> None:
    """Rejects configurations whose options contradict each other, before any simulation runs.

    Checked:
      - reward.kind = capacity needs one fixed, known bottleneck, so it cannot be combined with rdma_cc scenarios
        (env.scenario_share > 0) or with capacity changes (env.capacity_change_prob > 0);
      - env.scenario_share > 0 needs scenarios in [scenarios].train;
      - no scenario and no link delay may be both trained on and held out (the held-out evaluation would then
        measure training data).

    Args:
        cfg: a complete configuration.

    Raises:
        SystemExit: naming the first contradiction found.
    """
    env, sc, w = cfg["env"], cfg["scenarios"], cfg["reward"]
    mixing = float(env["scenario_share"]) > 0 and sc["train"]
    if w["kind"] == "capacity" and (mixing or float(env["capacity_change_prob"]) > 0):
        raise SystemExit("reward.kind = capacity needs one fixed, known bottleneck: with scenarios or capacity "
                         "changes use reward.kind = utility")
    if float(env["scenario_share"]) > 0 and not sc["train"]:
        raise SystemExit("env.scenario_share > 0 but [scenarios].train is empty")
    leak = set(sc["train"]) & set(sc["held_out"])
    if leak:
        raise SystemExit(f"[scenarios]: {sorted(leak)} both trained on and held out")
    leak_d = set(map(float, sc["link_delays_us"])) & set(map(float, sc["held_out_link_delays_us"]))
    if leak_d:
        raise SystemExit(f"[scenarios]: link delays {sorted(leak_d)} us both trained on and held out")


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _merge(base: dict[str, Any], over: dict[str, Any], where: str) -> dict[str, Any]:
    """Returns a copy of base with the values of over merged in, section by section.

    Sections (dicts) are merged key by key, recursively, except "eval", whose lists of cases replace the default as a
    whole. Every other value of over replaces the one of base.

    Args:
        base: the defaults (not modified).
        over: the values read from rl.toml.
        where: the position for error messages, e.g. "rl.toml.ppo".

    Returns:
        The merged copy.

    Raises:
        SystemExit: if over has a key that base does not know.
    """
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise SystemExit(f"{where}: unknown key '{k}' (known: {', '.join(base)})")
        if isinstance(base[k], dict) and k != "eval":
            out[k] = _merge(base[k], v, f"{where}.{k}")
        else:
            out[k] = v
    return out
