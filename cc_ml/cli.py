"""ccml: the command line of cc-ml-modules.

    ccml list                                          modules and their state
    ccml sweep sweeps/dcqcn_base.toml                  ns-3 sweep -> out/ns3/<sweep>/
    ccml dataset <module> out/ns3/<sweep>              dataset of the module's feature set -> out/datasets/<set>/<sweep>/
    ccml train <module>                                supervised training -> out/<module>/train/
    ccml plots <module>                                redraw the plots of the last training run
    ccml convert <module>                              hls4ml -> modules/<module>/firmware/
    ccml check-model <module>                          module C++ model vs PyTorch, bit for bit
    ccml check-hls <module>                            g++ build + testbenches of the shared headers and the module
    ccml sim <module>                                  ns-3 build setup -> out/<module>/sim/
    ccml deploy <module>                               copy into Coyote (hls/cc_ext/<module>/), check registration

Commands that build against Coyote take --coyote <checkout>, or the environment variable CCML_COYOTE.
Heavy dependencies (torch, hls4ml) are imported only by the commands that need them.
"""
import argparse
import os
import sys
from pathlib import Path


def _coyote_arg(p: argparse.ArgumentParser) -> None:
    env = os.environ.get("CCML_COYOTE")
    p.add_argument("--coyote", type=Path, default=Path(env) if env else None, required=env is None,
                   help="path to the Coyote checkout (default: $CCML_COYOTE)")


def _module_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("module", help="module folder under modules/, e.g. ml_general")


def _parser() -> argparse.ArgumentParser:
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

    p = sub.add_parser("sim", help="export the module's build setup for ns-3")
    _module_arg(p)
    _coyote_arg(p)
    p.add_argument("--out", type=Path, help="output folder (default: out/<module>/sim)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a Coyote build value in rocev2_config.hpp, e.g. ROCE_STACK_MAX_QPS=1000")
    p.add_argument("--no-ack-ecn", action="store_true", help="build as without EN_ACK_ECN")

    p = sub.add_parser("deploy", help="copy the module into a Coyote checkout")
    _module_arg(p)
    _coyote_arg(p)
    return parser


def _list() -> None:
    from cc_ml.module import all_names, load

    print(f"{'module':16s} {'coyote':20s} {'id':>3s}  {'features':12s} {'action':14s} network")
    for name in all_names():
        m = load(name)
        print(f"{m.name:16s} {m.coyote:20s} {m.id:3d}  {m.features:12s} [{m.action_min:g}, {m.action_max:g}]"
              f"{'':5s} {'yes' if m.has_network else 'no'}")


def main() -> None:
    args = _parser().parse_args()
    cmd = args.command
    if cmd == "list":
        _list()
        return
    if cmd == "sweep":
        from cc_ml.datagen import sweep
        sweep.run(args)
        return

    from cc_ml.module import load
    module = load(args.module)
    if cmd == "dataset":
        from cc_ml.dataset import build
        build.run(module, args)
    elif cmd == "train":
        from cc_ml.train import supervised
        supervised.run(module, args.config)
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
    elif cmd == "sim":
        from cc_ml.coyote import sim
        sim.run(module, args.coyote, args.out, args.set, not args.no_ack_ecn)
    elif cmd == "deploy":
        from cc_ml.coyote import deploy
        deploy.run(module, args.coyote)


if __name__ == "__main__":
    main()
