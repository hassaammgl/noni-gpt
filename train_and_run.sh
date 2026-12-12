#!/usr/bin/env bash
# Compatibility shim: the prepare -> train -> sample pipeline now lives in
# the noni binary as `noni all`. This script forwards to it, building first
# if needed, so existing invocations keep working.
#
#   ./train_and_run.sh                                  # quick smoke run + sample
#   ./train_and_run.sh --preset small --tokenizer cl100k
#   ./train_and_run.sh --resume                         # continue from last save
#   ./train_and_run.sh --fresh                          # start over
#   ./train_and_run.sh --chat                           # REPL after sampling
#   ./train_and_run.sh --rebuild ...                    # rebuild first
#
# Run `./build/noni all --help` for every option. The checkpoint is written
# as <corpus-stem>_<tokenizer>[_modern][_fast]_final.bin.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

REBUILD=0
ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--rebuild" ]]; then
        REBUILD=1
    else
        ARGS+=("$arg")
    fi
done

if [[ $REBUILD -eq 1 || ! -x build/noni ]]; then
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$ROOT/build" -j "${JOBS:-$(nproc)}"
fi

exec "$ROOT/build/noni" all "${ARGS[@]}"
