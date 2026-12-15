"""ccml rl <module>: PPO in ns-3, and ccml rl-qat <module>: its quantization-aware fine-tuning. See
wiki/rl-training.md.

    out/<module>/rl/<run>/
      config.json            the merged configuration of the run (rl.toml plus --set)
      log.csv                one row per round: rewards, reward terms, PPO statistics, times
      eval.csv               deterministic evaluation of the [eval] cases every eval_every rounds
      policy.mlp             the latest policy (the file ns-3 reads), policy_<round>.mlp at checkpoints
      checkpoint.pt          policy, critic, optimizers, round, random state: --resume continues from it
      obs_buffer.npy         the newest states seen in rollouts (ccml rl-export distills on them)
      failures.jsonl         episodes that failed (exit status, last lines of output)
      tb/                    TensorBoard logs, if tensorboard is installed

A round: write the policy file, run episodes_per_round episodes with sampled actions in parallel (one ns-3 process
each), compute rewards and advantages, update policy and critic. --toy replaces ns-3 by a small Python link model
(cc_ml/rl/toy.py) to test the loop.

ccml rl-qat continues a run with the module's quantized actor as the policy's mean (the actor that ccml rl-export
distilled from the run's float policy), the run's critic and σ, in out/<module>/rl/<run>/qat/ (same files, plus
actor.pt). ns-3 evaluates the actor with its fixed-point formats (MLP file version 2), so the rollouts run the
network that becomes firmware, and PPO's gradients pass through Brevitas' quantizers (straight-through). At the end
the actor is installed where ccml convert reads it (out/<module>/train/model.pt).
"""
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from cc_ml.module import Module
from cc_ml.rl import config as rl_config
from cc_ml.rl import env as rl_env
from cc_ml.rl import ppo, rollout
from cc_ml.rl.policy import GaussianPolicy, QuantPolicy, write_mlp, write_qmlp


class CsvLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.keys: list[str] | None = None
        if path.is_file():
            with open(path) as fh:
                header = fh.readline().strip()
            self.keys = header.split(",") if header else None

    def write(self, row: dict[str, Any]) -> None:
        if self.keys is None:
            self.keys = list(row)
            with open(self.path, "w", newline="") as fh:
                csv.writer(fh).writerow(self.keys)
        with open(self.path, "a", newline="") as fh:
            csv.writer(fh).writerow([_fmt(row.get(k, "")) for k in self.keys])


def _fmt(v: Any) -> Any:
    return f"{v:.6g}" if isinstance(v, float) else v


def _tensorboard(folder: Path) -> Any:
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(folder))
    except Exception:          # tensorboard not installed
        return None


def init_policy(module: Module, cfg: dict[str, Any], net: Any) -> GaussianPolicy:
    policy = net.build_policy(float(cfg["policy"]["log_std_init"]))
    if cfg["init"] == "bc":
        from cc_ml.rl.policy import copy_actor_into
        weights = module.out / "train" / "model.pt"
        if not weights.is_file():
            raise SystemExit(f"init = bc: {weights} missing (behaviour cloning: ccml train {module.name})")
        metrics = module.out / "train" / "metrics.json"
        if metrics.is_file() and "source" in json.loads(metrics.read_text()):
            raise SystemExit(f"init = bc: {weights} is an RL policy (ccml rl-export or rl-qat), not behaviour "
                             f"cloning: rerun ccml train {module.name}, or continue that run with --resume")
        actor = net.build_export_model()
        actor.load_state_dict(torch.load(weights))
        copy_actor_into(policy, actor)
        print(f"policy initialized from the behaviour-cloned actor {weights}")
    elif cfg["init"] != "scratch":
        raise SystemExit(f"init = {cfg['init']}: expected scratch or bc")
    return policy


def evaluate(module: Module, cfg: dict[str, Any], policy_file: Path, folder: Path, jobs: int) -> list[dict]:
    from cc_ml.rl.evaluate import run_cases, run_scenarios
    ctrl = rl_env.Controller("policy", module.name, policy_file, sample=False)
    return (run_cases(module, cfg, [ctrl], folder / "cases", jobs, keep=False)
            + run_scenarios(cfg, [ctrl], folder / "scenarios", jobs, keep=False))


def _eval_line(r: dict[str, Any]) -> str:
    if r.get("status") != "ok":
        return f"{r['case']} {r.get('status')}"
    if "fct_slowdown_p99" in r:
        return f"{r['case']} slowdown p50 {r['fct_slowdown_p50']:.2f} p99 {r['fct_slowdown_p99']:.2f}"
    return f"{r['case']} util {r['utilization']:.2f} q {r['queue_delay_us']:.1f}us"


def _prepare_folder(folder: Path, resume: bool, force: bool) -> bool:
    """Creates the run folder. Returns True when resuming from a checkpoint."""
    ckpt = folder / "checkpoint.pt"
    if folder.exists() and not resume and any(folder.iterdir()):
        if not force:
            raise SystemExit(f"{folder} exists: --resume to continue it, --force to start over, --run <name> "
                             "for a new run")
        import shutil
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return resume and ckpt.is_file()


def _restore(folder: Path, policy: torch.nn.Module, critic: torch.nn.Module, opt_pi: torch.optim.Optimizer,
             opt_v: torch.optim.Optimizer, rng: np.random.Generator, gen: torch.Generator) -> int:
    ck = torch.load(folder / "checkpoint.pt", weights_only=False)
    policy.load_state_dict(ck["policy"])
    critic.load_state_dict(ck["critic"])
    opt_pi.load_state_dict(ck["opt_pi"])
    opt_v.load_state_dict(ck["opt_v"])
    rng.bit_generator.state = ck["rng"]
    gen.set_state(ck["gen"])
    print(f"resuming {folder} at round {int(ck['round']) + 1}")
    return int(ck["round"]) + 1


def _loop(module: Module, cfg: dict[str, Any], folder: Path, policy: Any, critic: torch.nn.Module,
          opt_pi: torch.optim.Optimizer, opt_v: torch.optim.Optimizer, rng: np.random.Generator,
          gen: torch.Generator, start: int, obs_buf: np.ndarray, write_policy: Callable[[Any, Path], None],
          on_checkpoint: Callable[[int], None], args: Any, title: str) -> np.ndarray:
    """The rounds start .. ppo.rounds - 1 of a run; returns the observation buffer"""
    pcfg, ecfg = cfg["ppo"], cfg["env"]
    use_ctx = bool(cfg["policy"]["critic_context"])
    toy = bool(getattr(args, "toy", False))
    scen = None if toy else cfg["scenarios"]          # the toy model has one link only
    jobs = args.jobs or int(cfg["run"]["jobs"])
    if not toy and not args.no_build:
        rl_env.build(scenarios=rl_env.scenarios_of(cfg))
    n_eps = rl_env.episodes_per_round(int(pcfg["steps_per_round"]), ecfg, scen)
    log = CsvLog(folder / "log.csv")
    tb = _tensorboard(folder / "tb")
    policy_file = folder / "policy.mlp"
    ckpt_path = folder / "checkpoint.pt"
    print(f"{title}: {folder}, rounds {start}..{pcfg['rounds'] - 1}, {n_eps} episodes per round"
          f"{' (toy model)' if toy else ''}", flush=True)

    for rnd_i in range(start, int(pcfg["rounds"])):
        t0 = time.time()
        log_std = float(policy.log_std.item())
        write_policy(policy, policy_file)
        specs = [rl_env.sample_spec(module, ecfg, rng, scen) for _ in range(n_eps)]
        if toy:
            from cc_ml.rl import toy as toy_env
            rnd = toy_env.run_round(policy, specs, int(ecfg["decisions"]), module.action_min, module.action_max,
                                    cfg["reward"], rng)
        else:
            ctrl = rl_env.Controller("train", module.name, policy_file, sample=True)
            rnd = rollout.run_round(folder / "rollouts" / f"round_{rnd_i:05d}", specs, ctrl, cfg["reward"], jobs,
                                    keep=args.keep_rollouts, env=ecfg)
            rollout.write_failures(folder / "failures.jsonl", rnd)
        t_roll = time.time() - t0
        if not rnd.episodes:
            raise SystemExit(f"round {rnd_i}: every episode failed, see {folder / 'failures.jsonl'}")
        batch = ppo.build_batch(rnd, critic, log_std, pcfg, use_ctx)
        critic_only = rnd_i < int(pcfg["critic_warmup_rounds"])
        stats = ppo.update(policy, critic, opt_pi, opt_v, batch, pcfg, float(cfg["policy"]["log_std_min"]),
                           critic_only, gen)
        row = {"round": rnd_i, **rollout.summary(rnd), **stats, "critic_only": int(critic_only),
               "t_rollout_s": t_roll, "t_total_s": time.time() - t0}
        log.write(row)
        if tb is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and k != "round":
                    tb.add_scalar(k, v, rnd_i)
        obs_buf = np.concatenate([obs_buf, batch.obs.numpy()])[-int(cfg["run"]["obs_buffer"]):]
        print(f"round {rnd_i:4d}  reward {row['reward']:+.4f}  thr {row['throughput']:.3f}  lat {row['latency']:.3f}"
              f"  ecn {row['ecn']:.3f}  y {row['action_mean']:+.3f}±{row['action_std']:.3f}  sigma "
              f"{np.exp(stats['log_std']):.3f}  kl {stats['approx_kl']:.4f}  ev {stats['explained_variance']:+.2f}"
              f"  {row['steps']} steps ({row['scenario_episodes']}/{row['episodes']} scen.) {row['failed']} failed"
              f"  {row['t_total_s']:.1f}s", flush=True)

        last = rnd_i == int(pcfg["rounds"]) - 1
        if last or (rnd_i + 1) % int(cfg["run"]["checkpoint_every"]) == 0:
            write_policy(policy, policy_file)
            write_policy(policy, folder / f"policy_{rnd_i:05d}.mlp")
            np.save(folder / "obs_buffer.npy", obs_buf)
            torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "opt_pi": opt_pi.state_dict(),
                        "opt_v": opt_v.state_dict(), "rng": rng.bit_generator.state, "gen": gen.get_state(),
                        "round": rnd_i}, ckpt_path)
            on_checkpoint(rnd_i)
        ev_every = int(cfg["run"]["eval_every"])
        has_eval = bool(cfg["eval"]["cases"] or cfg["eval"]["scenarios"])
        if not toy and has_eval and ev_every and ((rnd_i + 1) % ev_every == 0 or last):
            write_policy(policy, policy_file)
            res = evaluate(module, cfg, policy_file, folder / "eval_tmp", jobs)
            elog, slog = CsvLog(folder / "eval.csv"), CsvLog(folder / "eval_scenarios.csv")
            for r in res:
                (slog if r.get("kind") == "scenario" else elog).write({"round": rnd_i, **r})
            print("  eval: " + "  ".join(_eval_line(r) for r in res), flush=True)
    write_policy(policy, policy_file)
    rollouts = folder / "rollouts"
    if rollouts.is_dir() and not any(rollouts.iterdir()):
        rollouts.rmdir()
    return obs_buf


def run(module: Module, args: Any) -> None:
    """ccml rl: PPO with a float policy"""
    cfg = rl_config.override(rl_config.load(module, args.config), args.set)
    if args.init:
        cfg["init"] = args.init
    if args.rounds:
        cfg["ppo"]["rounds"] = args.rounds
    folder = module.out / "rl" / (args.run or ("toy" if args.toy else "main"))
    resuming = _prepare_folder(folder, args.resume, args.force)
    if resuming:
        cfg = rl_config.complete(json.loads((folder / "config.json").read_text()))
        if args.rounds:
            cfg["ppo"]["rounds"] = args.rounds
    rl_config.check(cfg)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    net = module.load_py("network")
    pcfg = cfg["ppo"]
    n_feat = int(net.N_FEATURES)
    policy = init_policy(module, cfg, net)
    if not resuming:
        write_mlp(policy, folder / "policy_init.mlp")      # the starting policy, kept with the run
    critic = net.build_critic(n_feat + (2 if cfg["policy"]["critic_context"] else 0))
    opt_pi = torch.optim.Adam(policy.parameters(), lr=float(pcfg["lr"]))
    opt_v = torch.optim.Adam(critic.parameters(), lr=float(pcfg["critic_lr"]))
    rng = np.random.default_rng(int(cfg["seed"]))
    gen = torch.Generator().manual_seed(int(cfg["seed"]))
    torch.manual_seed(int(cfg["seed"]))
    start = 0
    obs_buf = np.zeros((0, n_feat), dtype=np.float32)
    if resuming:
        start = _restore(folder, policy, critic, opt_pi, opt_v, rng, gen)
        if (folder / "obs_buffer.npy").is_file():
            obs_buf = np.load(folder / "obs_buffer.npy")
    _loop(module, cfg, folder, policy, critic, opt_pi, opt_v, rng, gen, start, obs_buf, write_mlp,
          lambda _r: None, args, f"rl {module.name} (float policy, init {cfg['init']})")
    print(f"done: {folder / 'policy.mlp'}; next: ccml rl-export {module.name} --run {folder.name}, then "
          f"ccml rl-qat {module.name} --run {folder.name}")


def install_actor(module: Module, actor: torch.nn.Module, obs: np.ndarray, info: dict[str, Any]) -> None:
    """The actor where ccml convert reads it: out/<module>/train/model.pt, convert_inputs.npy, metrics.json"""
    net = module.load_py("network")
    out = module.out / "train"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.to_export(actor).state_dict(), out / "model.pt")
    x = np.unique(obs, axis=0)
    np.random.default_rng(0).shuffle(x)
    np.save(out / "convert_inputs.npy", x[:20000])
    (out / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")


def run_qat(module: Module, args: Any) -> None:
    """ccml rl-qat: PPO fine-tuning of the quantized actor, continuing a float run"""
    src = module.out / "rl" / (args.run or "main")
    for f in ("config.json", "checkpoint.pt", "obs_buffer.npy"):
        if not (src / f).is_file():
            raise SystemExit(f"{src / f} missing: rl-qat continues a ccml rl run that has a checkpoint")
    exported = module.out / "train" / "metrics.json"
    info = json.loads(exported.read_text()) if exported.is_file() else {}
    if args.actor is None and Path(info.get("source", "/")).parent != src.resolve():
        raise SystemExit(f"out/{module.name}/train/ does not hold an export of run {src.name} "
                         f"(source: {info.get('source', 'behaviour cloning or none')}): run "
                         f"ccml rl-export {module.name} --run {src.name} first, or give --actor")

    folder = src / "qat"
    resuming = _prepare_folder(folder, args.resume, args.force)
    if resuming:
        cfg = rl_config.complete(json.loads((folder / "config.json").read_text()))
    else:
        cfg = rl_config.complete(json.loads((src / "config.json").read_text()))
        cfg["qat"] = rl_config.load(module, args.config)["qat"]
        cfg = rl_config.override(cfg, args.set)
        q = cfg["qat"]
        cfg["ppo"].update({"rounds": int(q["rounds"]), "lr": float(q["lr"]), "target_kl": float(q["target_kl"]),
                           "critic_warmup_rounds": int(q["critic_warmup_rounds"])})
        cfg["run"]["eval_every"] = int(q["eval_every"])
        cfg["run"]["checkpoint_every"] = int(q["checkpoint_every"])
    if args.rounds:
        cfg["ppo"]["rounds"] = args.rounds
    rl_config.check(cfg)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    net = module.load_py("network")
    pcfg = cfg["ppo"]
    n_feat = int(net.N_FEATURES)
    src_ck = torch.load(src / "checkpoint.pt", weights_only=False)
    actor = net.build_export_model()
    actor_file = args.actor or module.out / "train" / "model.pt"
    actor.load_state_dict(torch.load(actor_file))
    log_std = cfg["qat"]["log_std"]
    if log_std is None or log_std == "run":
        log_std = float(src_ck["policy"]["log_std"])
    policy = QuantPolicy(actor, float(log_std))
    critic = net.build_critic(n_feat + (2 if cfg["policy"]["critic_context"] else 0))
    critic.load_state_dict(src_ck["critic"])        # the float run's critic: no warm-up from scratch
    opt_pi = torch.optim.Adam(policy.parameters(), lr=float(pcfg["lr"]))
    opt_v = torch.optim.Adam(critic.parameters(), lr=float(pcfg["critic_lr"]))
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    gen = torch.Generator().manual_seed(int(cfg["seed"]) + 1)
    start = 0
    obs_buf = np.load(src / "obs_buffer.npy")
    if resuming:
        start = _restore(folder, policy, critic, opt_pi, opt_v, rng, gen)
        obs_buf = np.load(folder / "obs_buffer.npy")
    else:
        write_qmlp(policy, folder / "policy_init.mlp")     # the distilled actor before fine-tuning

    def checkpoint(_r: int) -> None:
        torch.save(net.to_export(policy.actor).state_dict(), folder / "actor.pt")

    obs_buf = _loop(module, cfg, folder, policy, critic, opt_pi, opt_v, rng, gen, start, obs_buf, write_qmlp,
                    checkpoint, args, f"rl-qat {module.name} (quantized actor, from run {src.name})")
    checkpoint(int(pcfg["rounds"]) - 1)
    if args.no_install:
        print(f"done: {folder / 'actor.pt'} (not installed)")
        return
    install_actor(module, policy.actor, obs_buf, {"source": str((folder / "actor.pt").resolve()), "stage": "rl-qat",
                                                  "run": src.name, "rounds": int(pcfg["rounds"])})
    print(f"done: {folder / 'actor.pt'}, installed as out/{module.name}/train/model.pt; next: "
          f"ccml convert {module.name}")
