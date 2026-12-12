#!/usr/bin/env bash
# Long-running training container entrypoint.
#
# Runs `noni all` for the configured corpus/preset/encoding, resumes from the
# latest saved state after a crash or reboot, and stops doing work once
# <prefix>_final.bin exists. A completed container stays up (idling) so the
# `unless-stopped` restart policy does not start the run over.
#
# Configure through compose/environment:
#   GRAD_CORPUS      file, directory, or "auto"     (default auto)
#                    auto: every *.txt under data/; one file is used as-is,
#                    several are concatenated into runs/corpus-<hash>.txt
#   GRAD_PRESET      fast|small|medium|modern    (default small)
#   GRAD_TOKENIZER   cl100k|o200k                (default cl100k)
#   GRAD_STEPS       optimizer steps, 0=preset   (default 0)
#   GRAD_EXTRA_ARGS  extra `noni all` flags      (default empty)
#   GRAD_IGNORE_DONE 1 = train even if a final checkpoint exists
set -uo pipefail

CORPUS_SPEC="${GRAD_CORPUS:-auto}"
PRESET="${GRAD_PRESET:-small}"
TOKENIZER="${GRAD_TOKENIZER:-cl100k}"
STEPS="${GRAD_STEPS:-0}"
EXTRA_ARGS="${GRAD_EXTRA_ARGS:-}"
OUT="${GRAD_OUT_DIR:-/app/runs}"
IGNORE_DONE="${GRAD_IGNORE_DONE:-0}"

# Resolve GRAD_CORPUS. A regular file is used directly; "auto" (or a
# directory) collects every *.txt file beneath data/ (or that directory) in
# sorted order. Several files are concatenated into a content-addressed
# corpus, so adding, removing or editing a file starts a new lineage instead
# of silently reusing tokenized data from a different corpus.
resolve_corpus() {
    local spec="$1"
    local dir=""
    if [[ -f "$spec" ]]; then
        CORPUS="$spec"
        return 0
    fi
    if [[ "$spec" == "auto" ]]; then
        dir="data"
    elif [[ -d "$spec" ]]; then
        dir="$spec"
    else
        echo "ERROR: corpus '$spec' is not a file or directory" >&2
        return 1
    fi

    local -a files=()
    while IFS= read -r -d '' path; do
        files+=("$path")
    done < <(find "$dir" -type f -iname '*.txt' -print0 | LC_ALL=C sort -z)

    if [[ "${#files[@]}" -eq 0 ]]; then
        echo "ERROR: no .txt files found under $dir" >&2
        return 1
    fi
    if [[ "${#files[@]}" -eq 1 ]]; then
        CORPUS="${files[0]}"
        echo "corpus: ${CORPUS}"
        return 0
    fi

    local stamp
    stamp="$(for path in "${files[@]}"; do stat -c '%n %s %Y' "$path"; done \
             | sha256sum | cut -c1-16)"
    local combined="${OUT}/corpus-${stamp}.txt"
    if [[ ! -f "$combined" ]]; then
        echo "combining ${#files[@]} .txt files -> $combined"
        local tmp="${combined}.tmp.$$"
        if ! : > "$tmp"; then
            echo "ERROR: cannot write $combined" >&2
            return 1
        fi
        for path in "${files[@]}"; do
            cat "$path" >> "$tmp" || { rm -f "$tmp"; return 1; }
            printf '\n' >> "$tmp"
        done
        mv "$tmp" "$combined"
    fi
    CORPUS="$combined"
    echo "corpus: ${#files[@]} .txt files -> $CORPUS"
    return 0
}

if ! resolve_corpus "$CORPUS_SPEC"; then
    exit 1
fi

# Same derivation as noni.sh / train_supervised.sh: <stem>_<encoding>
# [_modern][_fast]_final.bin.
stem="$(basename "$CORPUS")"
stem="${stem%.*}"
prefix="${stem}_${TOKENIZER}"
case "$PRESET" in
    modern|fast-modern) prefix="${prefix}_modern" ;;
esac
case "$PRESET" in
    fast*) prefix="${prefix}_fast" ;;
esac
final="${OUT}/${prefix}_final.bin"

# The vocabularies are fixed files, fetched once. This is a no-op when they
# are already in the mounted data/tiktoken directory.
if ! ./tools/fetch_tiktoken_vocab.sh; then
    echo "ERROR: tiktoken vocabularies are missing and could not be fetched." >&2
    echo "       Put cl100k_base.tiktoken and o200k_base.tiktoken in data/tiktoken/." >&2
    exit 1
fi

args=(all "$CORPUS" --preset "$PRESET" --tokenizer "$TOKENIZER" --save-every 50)
if [[ "$STEPS" != "0" ]]; then
    args+=(--steps "$STEPS")
fi
if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a extra <<< "$EXTRA_ARGS"
    args+=("${extra[@]}")
fi

child=""
idle_forever() {
    # Keep this shell as PID 1 so the TERM trap keeps working. PID 1 ignores
    # TERM by default, and `exec sleep infinity` would do exactly that. The
    # one-second sleep bounds how long a stop waits for the trap.
    while true; do
        sleep 1
    done
}

on_signal() {
    trap - TERM INT
    echo "stop requested: forwarding SIGTERM so the run saves its resume state"
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    exit 0
}
trap on_signal TERM INT

echo "noni container: corpus=$CORPUS preset=$PRESET tokenizer=$TOKENIZER steps=$STEPS"
echo "artifacts: $OUT"

while true; do
    if [[ "$IGNORE_DONE" != "1" && -f "$final" ]]; then
        echo "already complete: $final"
        echo "idling so the restart policy does not overwrite the finished run"
        idle_forever
    fi

    echo "starting: ./build/noni ${args[*]}"
    ./build/noni "${args[@]}" &
    child=$!
    wait "$child"
    rc=$?
    child=""

    if [[ "$IGNORE_DONE" != "1" && -f "$final" ]]; then
        echo "training complete: $final"
        echo "idling so the restart policy does not overwrite the finished run"
        idle_forever
    fi

    if [[ "$rc" -eq 0 ]]; then
        echo "noni exited without a final checkpoint; resuming in 30s"
    else
        echo "noni exited with status $rc; resuming in 30s"
    fi
    sleep 30
done
