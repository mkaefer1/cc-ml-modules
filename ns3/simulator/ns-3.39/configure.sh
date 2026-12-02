#!/usr/bin/env bash
# Configure ns-3 for the RDMA CC scenarios (optimized build, examples, no tests).
#
# ./ns3 is run with the cc-ml-modules Python environment (Python 3.11): ns-3.39's wrapper script does not
# work with Python 3.14+ (positional store_true arguments). --project points uv at the repository root;
# inside this folder uv would otherwise pick up ns-3's own pyproject.toml (Python bindings packaging) and
# create a separate environment. For every other ./ns3 call, run it from the repository root:
#   uv run python ns3/simulator/ns-3.39/ns3 build
#   uv run python ns3/simulator/ns-3.39/ns3 run rdma_many_to_one
#
# No Python bindings: the scenarios are C++, and bindings would need cppyy in the Python environment.
set -euo pipefail
cd "$(dirname "$0")"
REPO="$(cd ../../.. && pwd)"

CXXFLAGS=-w uv run --project "$REPO" python ./ns3 configure \
    --build-profile=optimized \
    --enable-examples \
    --disable-tests \
    --disable-werror \
    --disable-warnings
