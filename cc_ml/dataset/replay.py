"""Running a feature set over ns-3 events: compiles include/cc_ml/replay_main.hpp for a feature set with g++ and
exchanges events and inference points with it through binary files."""
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cc_ml.coyote.hls_env import make_env
from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# Event format
# ------------------------------------------------------------------------------------------------------------------
# Event kinds as the replay expects them (enum replay::Kind), by the packet log's event name.
KIND: dict[str, int] = {"DATA_TX": 0, "ACK": 1, "NACK": 2}
EVENT_DTYPE = np.dtype([("time_ns", "<i8"), ("flow", "<u8"), ("kind", "<i4"), ("ece", "<i4"),
                        ("rtt_ns", "<i8"), ("rate_bps", "<i8")])                    # struct replay::Event


# ------------------------------------------------------------------------------------------------------------------
# The replay binary
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Replay:
    """A compiled replay of one feature set: replay_main.hpp built with g++ for that set.

    The program reads a run's sender-side events from a binary file, runs the feature set over them, exactly the C++
    that runs on the FPGA, and writes the feature vector at every inference point to another binary file.

    Attributes:
        exe: the executable.
        info: what `replay --info` reports: n_features, inference_interval_cycles, point_bytes (size of one
            inference point) and features (the names).
    """

    exe: Path
    info: dict[str, Any]        # n_features, inference_interval_cycles, point_bytes, features

    @property
    def features(self) -> list[str]:
        """The feature names, in the order of the feature vector."""
        return list(self.info["features"])

    def point_dtype(self) -> np.dtype:
        """The numpy dtype of one inference point, struct replay::Point with the C++ struct's padding.

            flow       the flow (ns-3's flow number)
            time_ns    time of the inference point
            rate_bps   the expert's rate at this point
            x          the features as raw int16 (value x 2^15)

        Returns:
            The dtype; its size is info["point_bytes"].
        """
        n = int(self.info["n_features"])
        return np.dtype({"names": ["flow", "time_ns", "rate_bps", "x"],
                         "formats": ["<u8", "<i8", "<i8", ("<i2", (n,))],
                         "offsets": [0, 8, 16, 24], "itemsize": int(self.info["point_bytes"])})

    def run(self, events: np.ndarray, work: Path, name: str) -> np.ndarray:
        """Replays a run's events and returns its inference points.

        The events are written to <work>/<name>.events.bin, the program writes <work>/<name>.points.bin, and both files
        are deleted afterwards.

        Args:
            events: the run's events as EVENT_DTYPE, in time order.
            work: folder for the temporary files.
            name: base name of the temporary files (unique per run, since runs are replayed in parallel).

        Returns:
            The inference points as point_dtype(), in event order.

        Raises:
            RuntimeError: with the program's error output if it fails.
        """
        events_bin = work / f"{name}.events.bin"
        points_bin = work / f"{name}.points.bin"
        events.tofile(events_bin)
        r = subprocess.run([str(self.exe), str(events_bin), str(points_bin)], capture_output=True, text=True)
        events_bin.unlink()
        if r.returncode != 0:
            points_bin.unlink(missing_ok=True)
            raise RuntimeError(r.stderr.strip())
        pts = np.fromfile(points_bin, dtype=self.point_dtype())
        points_bin.unlink()
        return pts


# ------------------------------------------------------------------------------------------------------------------
# Compiling the replay
# ------------------------------------------------------------------------------------------------------------------
def compile_replay(module: Module, coyote: Path, build: Path) -> Replay:
    """Compiles the replay of the module's feature set with g++ (-O2, without the module's network).

    Generates replay.cpp (includes the feature set's header and replay_main.hpp with CC_ML_FEATURES set to the
    feature set's namespace), compiles it in the module's build environment (hls_env.make_env) and asks the program
    for its feature names and sizes (--info).

    Args:
        module: the module; its feature set is replayed.
        coyote: the Coyote checkout (its CC interface defines the event type the feature set reads).
        build: build folder; created if missing.

    Returns:
        The Replay.

    Raises:
        SystemExit: if compiling fails (the compiler output is printed).
        FileNotFoundError, ValueError: see hls_env.make_env.
    """
    env = make_env(module, coyote, build / "include")
    src = build / "replay.cpp"
    src.write_text(
        f"// Generated by ccml dataset: replay of feature set {module.features}\n"
        f'#include "cc_ml/features/{module.features}.hpp"\n'
        f"#define CC_ML_FEATURES cc_ml::{module.features}\n"
        f'#include "cc_ml/replay_main.hpp"\n'
    )
    exe = build / "replay"
    r = env.compile([src], exe, opt="-O2", with_firmware=False)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit("compiling the replay failed")
    info = json.loads(subprocess.run([str(exe), "--info"], capture_output=True, text=True, check=True).stdout)
    return Replay(exe=exe, info=info)
