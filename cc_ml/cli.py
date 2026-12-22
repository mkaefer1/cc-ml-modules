"""ccml: the command line of cc-ml-modules.

    ccml list                                          modules and their state
    ccml sweep sweeps/dcqcn_base.toml                  ns-3 sweep -> out/ns3/<sweep>/
    ccml dataset <module> out/ns3/<sweep>              dataset of the module's feature set -> out/datasets/<set>/<sweep>/
    ccml train <module>                                supervised training -> out/<module>/train/
    ccml plots <module>                                redraw the plots of the last training run
    ccml convert <module>                              hls4ml -> modules/<module>/firmware/
    ccml check-model <module>                          module C++ model vs PyTorch, bit for bit
    ccml check-hls <module>                            g++ build + testbenches of the shared headers and the module
    ccml rl <module>                                   reinforcement learning (PPO) in ns-3 -> out/<module>/rl/<run>/
    ccml rl-eval <module>                              policy vs network vs DCQCN on rl.toml's cases
    ccml rl-plots <module>                             training-history plots of an RL run -> <run>/plots/
    ccml rl-export <module>                            trained policy -> the module's quantized actor
    ccml rl-qat <module>                               PPO fine-tuning of that quantized actor (then convert)
    ccml sim [module ...]                              ns-3 build setup of the modules (default all) -> out/sim/
    ccml deploy <module>                               copy into Coyote (hls/cc_ext/<module>/), check registration

Commands that build against Coyote take --coyote <checkout>, or the environment variable CCML_COYOTE.
Heavy dependencies (torch, hls4ml) are imported only by the commands that need them.
"""
import argparse
import os
import sys
from pathlib import Path


# ------------------------------------------------------------------------------------------------------------------
# ccml: dispatching a command
# ------------------------------------------------------------------------------------------------------------------
def main() -> None:
    """Entry point of the ccml command (pyproject.toml's [project.scripts]): parses the command line and runs the
    command.

    Each command's code is imported only when that command runs, so `ccml list` or `ccml sweep` do not pay for
    importing torch, Brevitas or hls4ml. list, sweep and sim work without a module argument; every other command first
    loads the module (module.load, which exits on an unknown module or an invalid module.toml) and hands it to the
    command's run().

    Raises:
        SystemExit: from argparse on invalid options, or from the command (check-hls exits with its testbenches'
            exit code).
    """
    args = _parser().parse_args()
    cmd = args.command
    if cmd == "list":
        _list()
        return
    if cmd == "sweep":
        from cc_ml.datagen import sweep
        sweep.run(args)
        return
    if cmd == "sim":
        from cc_ml.coyote import sim
        from cc_ml.module import all_names, load
        sim.run([load(n) for n in (args.modules or all_names())], args.coyote, args.out, args.set,
                not args.no_ack_ecn)
        return

    from cc_ml.module import load
    module = load(args.module)
    if cmd == "dataset":
        from cc_ml.dataset import build
        build.run(module, args)
    elif cmd == "train":
        from cc_ml.train import supervised
        supervised.run(module, args.config)
    elif cmd == "rl":
        from cc_ml.rl import train as rl_train
        rl_train.run(module, args)
    elif cmd == "rl-eval":
        from cc_ml.rl import evaluate as rl_evaluate
        rl_evaluate.run(module, args)
    elif cmd == "rl-plots":
        from cc_ml.rl import plots as rl_plots
        rl_plots.run(module, args)
    elif cmd == "rl-qat":
        from cc_ml.rl import train as rl_train
        rl_train.run_qat(module, args)
    elif cmd == "rl-export":
        from cc_ml.rl import export as rl_export
        rl_export.run(module, args)
    elif cmd == "plots":
        from cc_ml.train import plots
        plots.run(module)
    elif cmd == "convert":
        from cc_ml.train import convert
        convert.run(module, install=not args.no_install, synth=args.synth)
    elif cmd == "check-model":
        from cc_ml.train import check_model
        check_model.run(module, args.coyote)
    elif cmd == "check-hls":
        from cc_ml.coyote import check_hls
        sys.exit(check_hls.run(module, args.coyote))
    elif cmd == "deploy":
        from cc_ml.coyote import deploy
        deploy.run(module, args.coyote)


# ------------------------------------------------------------------------------------------------------------------
# Command-line options
# ------------------------------------------------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    """Builds the argument parser: one subcommand per ccml command with its options.

    The epilog is the command table of this file's docstring, so `ccml --help` lists every command. The defaults
    shown in each option's help are applied here or, where they depend on the module (rl.toml, train.toml), by the
    command itself.

    Returns:
        The parser; parse_args() leaves the subcommand's name in args.command.
    """
    parser = argparse.ArgumentParser(prog="ccml", description="ML congestion-control modules for Coyote",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split("\n\n")[1])
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    sub.add_parser("list", help="list the modules")

    p = sub.add_parser("sweep", help="run an ns-3 sweep and store the logs as Parquet")
    p.add_argument("sweep", type=Path, help="sweep file (TOML), e.g. sweeps/dcqcn_base.toml")
    p.add_argument("--jobs", type=int, help="parallel simulations (default: from the sweep file)")
    p.add_argument("--filter", default="", help="only runs whose id contains this text")
    p.add_argument("--limit", type=int, help="only the first N runs (after --filter)")
    p.add_argument("--force", action="store_true", help="rerun runs that already finished")
    p.add_argument("--no-build", action="store_true", help="skip building the scenarios")
    p.add_argument("--dry-run", action="store_true", help="list the runs and exit")

    p = sub.add_parser("dataset", help="build the dataset of a module's feature set from a sweep")
    _module_arg(p)
    p.add_argument("sweep", type=Path, help="sweep output folder, e.g. out/ns3/dcqcn_base")
    _coyote_arg(p)
    p.add_argument("--jobs", type=int, help="parallel replays (default: number of CPU cores)")
    p.add_argument("--filter", default="", help="only runs whose id contains this text")
    p.add_argument("--limit", type=int, help="only the first N runs (after --filter)")

    p = sub.add_parser("train", help="supervised training of the module's network")
    _module_arg(p)
    p.add_argument("--config", type=Path, help="training configuration (default: modules/<module>/train.toml)")

    p = sub.add_parser("rl", help="reinforcement learning (PPO) of the module's policy in ns-3")
    _module_arg(p)
    p.add_argument("--config", type=Path, help="configuration (default: modules/<module>/rl.toml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a value of rl.toml, e.g. ppo.lr=3e-4 or env.senders=4 (TOML syntax)")
    p.add_argument("--run", help="run name: out/<module>/rl/<run>/ (default: main, toy with --toy)")
    p.add_argument("--rounds", type=int, help="number of rounds (default: ppo.rounds)")
    p.add_argument("--init", choices=["scratch", "bc"], help="starting policy (default: init of rl.toml)")
    p.add_argument("--resume", action="store_true", help="continue the run from its checkpoint")
    p.add_argument("--force", action="store_true", help="delete an existing run and start over")
    p.add_argument("--jobs", type=int, help="parallel simulations (default: run.jobs, 0 = CPU cores)")
    p.add_argument("--toy", action="store_true", help="a small Python link model instead of ns-3 (tests the loop)")
    p.add_argument("--keep-rollouts", action="store_true", help="keep the simulations' outputs")
    p.add_argument("--no-build", action="store_true", help="skip building ns-3")

    p = sub.add_parser("rl-eval", help="evaluate a policy, the module's network and DCQCN in ns-3")
    _module_arg(p)
    p.add_argument("--config", type=Path, help="configuration with [[eval.cases]] (default: modules/<module>/rl.toml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a value of rl.toml")
    p.add_argument("--cc", default="dcqcn,network,policy",
                   help="controllers: dcqcn, network, policy, qat, module:<name> (default: dcqcn,network,policy)")
    p.add_argument("--policy", type=Path, help="policy file (default: out/<module>/rl/<run>/policy.mlp)")
    p.add_argument("--run", help="run whose policy to evaluate (default: main)")
    p.add_argument("--case", default="", help="only cases whose name contains this text")
    p.add_argument("--name", help="output folder out/<module>/rl_eval/<name>/ (default: latest)")
    p.add_argument("--only", choices=["cases", "scenarios"], help="only the [[eval.cases]] or the [[eval.scenarios]]")
    p.add_argument("--warmup-us", type=float, default=500.0, help="metrics start after this time (default 500)")
    p.add_argument("--jobs", type=int, default=0, help="parallel simulations (default: CPU cores)")
    p.add_argument("--keep-runs", action="store_true", help="keep the simulations' outputs")
    p.add_argument("--no-build", action="store_true", help="skip building ns-3")

    p = sub.add_parser("rl-plots", help="plot an RL run's training history (reward, PPO, evaluations)")
    _module_arg(p)
    p.add_argument("--run", help="run: out/<module>/rl/<run>/ (default: main)")
    p.add_argument("--qat", action="store_true", help="the run's quantization-aware fine-tuning (<run>/qat/)")

    p = sub.add_parser("rl-export", help="distill the trained policy into the module's quantized actor")
    _module_arg(p)
    p.add_argument("--run", help="run (default: main)")
    p.add_argument("--policy", type=Path, help="policy file (default: the run's policy.mlp)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-3)

    p = sub.add_parser("rl-qat", help="quantization-aware PPO fine-tuning of the exported actor")
    _module_arg(p)
    p.add_argument("--run", help="float run to continue: out/<module>/rl/<run>/ (default: main) -> <run>/qat/")
    p.add_argument("--config", type=Path, help="rl.toml whose [qat] section to use (default: the module's)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a value, e.g. qat.lr=3e-5 or qat.rounds=50 (TOML syntax)")
    p.add_argument("--rounds", type=int, help="number of rounds (default: qat.rounds)")
    p.add_argument("--actor", type=Path, help="actor weights to start from (default: out/<module>/train/model.pt, "
                   "which must be ccml rl-export's export of the run)")
    p.add_argument("--resume", action="store_true", help="continue the fine-tuning from its checkpoint")
    p.add_argument("--force", action="store_true", help="delete an existing fine-tuning and start over")
    p.add_argument("--jobs", type=int, help="parallel simulations (default: run.jobs, 0 = CPU cores)")
    p.add_argument("--keep-rollouts", action="store_true", help="keep the simulations' outputs")
    p.add_argument("--no-build", action="store_true", help="skip building ns-3")
    p.add_argument("--no-install", action="store_true", help="keep the actor in the run folder only")

    p = sub.add_parser("plots", help="redraw the plots of the last training run")
    _module_arg(p)

    p = sub.add_parser("convert", help="convert the trained network to HLS C++ (hls4ml), checked bit-exactly")
    _module_arg(p)
    p.add_argument("--no-install", action="store_true", help="keep the network in out/<module>/hls_prj/ only")
    p.add_argument("--synth", action="store_true", help="also run Vitis HLS synthesis (needs Vitis HLS)")

    p = sub.add_parser("check-model", help="compare the module's C++ model with PyTorch, bit for bit")
    _module_arg(p)
    _coyote_arg(p)

    p = sub.add_parser("check-hls", help="compile the module with g++ and run the testbenches")
    _module_arg(p)
    _coyote_arg(p)

    p = sub.add_parser("sim", help="build setup for compiling modules into ns-3")
    p.add_argument("modules", nargs="*", help="modules to compile in (default: all)")
    _coyote_arg(p)
    p.add_argument("--out", type=Path, help="output folder (default: out/sim)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a Coyote build value in rocev2_config.hpp, e.g. ROCE_STACK_MAX_QPS=1000")
    p.add_argument("--no-ack-ecn", action="store_true", help="build as without EN_ACK_ECN")

    p = sub.add_parser("deploy", help="copy the module into a Coyote checkout")
    _module_arg(p)
    _coyote_arg(p)
    return parser


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def _coyote_arg(p: argparse.ArgumentParser) -> None:
    """Adds --coyote, the path of the Coyote checkout, to a command that builds against Coyote.

    The default is the environment variable CCML_COYOTE; without it the option is required.

    Args:
        p: the subcommand's parser.
    """
    env = os.environ.get("CCML_COYOTE")
    p.add_argument("--coyote", type=Path, default=Path(env) if env else None, required=env is None,
                   help="path to the Coyote checkout (default: $CCML_COYOTE)")


def _module_arg(p: argparse.ArgumentParser) -> None:
    """Adds the positional module argument: a folder name under modules/, e.g. ml_general.

    Args:
        p: the subcommand's parser.
    """
    p.add_argument("module", help="module folder under modules/, e.g. ml_general")


def _list() -> None:
    """ccml list: prints one line per module: Coyote name, module ID, feature set, action range and whether it has a
    converted network (firmware/).

    Raises:
        SystemExit: if a module.toml is invalid (see module.load).
    """
    from cc_ml.module import all_names, load

    print(f"{'module':16s} {'coyote':20s} {'id':>3s}  {'features':12s} {'action':14s} network")
    for name in all_names():
        m = load(name)
        print(f"{m.name:16s} {m.coyote:20s} {m.id:3d}  {m.features:12s} [{m.action_min:g}, {m.action_max:g}]"
              f"{'':5s} {'yes' if m.has_network else 'no'}")


if __name__ == "__main__":
    main()
