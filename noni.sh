#!/usr/bin/env bash
# noni.sh - an interactive menu for the noni-gpt CLI.
#
# Run it, pick a number, and it builds/prepares/trains/samples with the
# options you select. Nothing else to type. It is a thin front end: every
# action prints and runs the equivalent `build/noni ...` command, so the
# underlying CLI stays the source of truth.
#
#   ./noni.sh
#
# Environment overrides for the starting settings:
#   CORPUS, PRESET, TOKENIZER, SAVE_EVERY, DEVICE, SEED, MAX_TOKENS, PROMPT,
#   GRAD_TIKTOKEN_DIR
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
BIN="$ROOT/build/noni"
OUT="${GRAD_OUT_DIR:-$ROOT/runs}"
export GRAD_OUT_DIR="$OUT"
export GRAD_TIKTOKEN_DIR="${GRAD_TIKTOKEN_DIR:-$ROOT/data/tiktoken}"

# ---------------------------------------------------------------- settings
CORPUS="${CORPUS:-data/shakespeare.txt}"
PRESET="${PRESET:-fast}"
TOKENIZER="${TOKENIZER:-}"          # resolved below if empty
SAVE_EVERY="${SAVE_EVERY:-50}"
STEPS="${STEPS:-0}"                 # 0 = the preset's number of optimizer steps
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-}"
MAX_TOKENS="${MAX_TOKENS:-120}"
PROMPT="${PROMPT:-}"
FRESH="${FRESH:-0}"          # 1 = ignore saved state and start over

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
noni.sh - interactive menu for noni-gpt

Run ./noni.sh with no arguments and pick a number:
  Train + sample, Train only, Resume, Generate, Chat, Evaluate, Prepare,
  Settings, Build, Tests, Show presets, Clean / fresh test.

The Clean option deletes generated artifacts (runs/ + legacy *.bin/*.tok/
*.cache/metrics/resume) so a test can start from scratch. It confirms first
and never touches source files or build/.

You can preset the starting options with environment variables:
  CORPUS=data/tinystories.txt PRESET=medium TOKENIZER=cl100k ./noni.sh

Options: CORPUS PRESET TOKENIZER SAVE_EVERY STEPS DEVICE SEED MAX_TOKENS PROMPT
         FRESH GRAD_TIKTOKEN_DIR
EOF
    exit 0
fi

# ---------------------------------------------------------------- helpers
hr() { printf '%s\n' "------------------------------------------------------------"; }

say() { printf '%s\n' "$*"; }

pause() {
    printf '\nPress Enter to continue...'
    read -r _ || exit 0
}

ask() { # prompt default outvar
    local prompt=$1 default=$2 __out=$3 input
    read -r -p "  $prompt [$default]: " input || exit 0
    printf -v "$__out" '%s' "${input:-$default}"
}

ask_optional() { # prompt default outvar (empty is allowed)
    local prompt=$1 default=$2 __out=$3 input
    read -r -p "  $prompt${default:+ [$default]}: " input || exit 0
    printf -v "$__out" '%s' "${input:-$default}"
}

confirm() { # prompt -> 0 yes, 1 no
    local prompt=$1 input
    read -r -p "$prompt [Y/n]: " input || exit 0
    [[ -z "$input" || "$input" =~ ^[Yy] ]]
}

menu() { # title option...
    local title=$1
    shift
    local -a options=("$@")
    local i
    echo
    say "── $title ──"
    i=1
    for opt in "${options[@]}"; do
        printf '  %2d) %s\n' "$i" "$opt"
        i=$((i + 1))
    done
    printf '   0) back\n'
    while :; do
        local choice
        read -r -p "Choose> " choice || exit 0
        if [[ "$choice" =~ ^[0-9]+$ ]] && ((choice >= 0 && choice <= ${#options[@]})); then
            MENU_CHOICE=$choice
            return 0
        fi
        say "  ? invalid choice"
    done
}

run_grad() {
    echo
    printf '+ '
    printf '%q ' "$@"
    echo
    hr
    "$@"
    local rc=$?
    hr
    if [[ $rc -eq 0 ]]; then
        say "✓ done"
    elif [[ $rc -eq 130 ]]; then
        say "! interrupted - training state was saved; choose Resume next time"
    else
        say "! failed (exit $rc)"
    fi
    return $rc
}

trap 'echo; echo "Interrupted. Returning to the menu (training state, if any, is saved)."' INT

# ---------------------------------------------------------------- setup
choose_default_tokenizer() {
    # cl100k (GPT-4) is the default; o200k (GPT-4o) is opt-in.
    [[ -n "$TOKENIZER" ]] && return
    TOKENIZER=cl100k
}

ensure_build() {
    if [[ -x "$BIN" ]]; then return 0; fi
    say "==> build/noni is missing; building first"
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON || return 1
    cmake --build "$ROOT/build" -j"$(nproc)" || return 1
}

ensure_vocab() {
    local file=""
    case "$TOKENIZER" in
        cl100k) file=cl100k_base.tiktoken ;;
        o200k) file=o200k_base.tiktoken ;;
        *) return 0 ;;
    esac
    if [[ -s "$GRAD_TIKTOKEN_DIR/$file" ]]; then return 0; fi
    say "tiktoken vocabulary missing: $GRAD_TIKTOKEN_DIR/$file"
    if confirm "Fetch it now (~5 MB)?"; then
        "$ROOT/tools/fetch_tiktoken_vocab.sh" || return 1
    else
        return 1
    fi
}

presets_lines() {
    if command -v python3 >/dev/null 2>&1; then
        "$BIN" presets --json 2>/dev/null | python3 -c '
import json, sys
for entry in json.load(sys.stdin):
    print(entry["name"], entry["vocab_size"], entry["num_steps"])' && return 0
    fi
    printf '%s\n' "fast 500 50" "fast-modern 500 50" "small 5000 8000" \
        "medium 16000 40000" "modern 16000 40000"
}

choose_preset() {
    local -a labels=()
    local name vocab steps
    while read -r name vocab steps; do
        labels+=("$(printf '%-12s %s steps' "$name" "$steps")")
    done < <(presets_lines)
    menu "Preset" "${labels[@]}"
    ((MENU_CHOICE == 0)) && return 0
    PRESET=$(printf '%s\n' "${labels[MENU_CHOICE - 1]}" | awk '{print $1}')
    say "preset = $PRESET"
}

choose_tokenizer() {
    menu "Tokenizer" \
        "cl100k  - OpenAI GPT-4 (official vocabulary, 100,277 ids)" \
        "o200k   - OpenAI GPT-4o (official vocabulary, 200,019 ids)"
    case $MENU_CHOICE in
        1) TOKENIZER=cl100k ;;
        2) TOKENIZER=o200k ;;
        *) return 0 ;;
    esac
    say "tokenizer = $TOKENIZER"
}

choose_device() {
    menu "Device" "cpu  - portable" "metal - Apple GPU (macOS only)"
    case $MENU_CHOICE in
        1) DEVICE=cpu ;;
        2) DEVICE=metal ;;
        *) return 0 ;;
    esac
    say "device = $DEVICE"
}

choose_corpus() {
    local value
    ask "corpus path" "$CORPUS" value
    if [[ ! -f "$value" ]]; then
        say "  ! not found: $value"
        return 0
    fi
    CORPUS=$value
    say "corpus = $CORPUS"
}

choose_checkpoint() {
    local -a files=()
    local f
    while IFS= read -r f; do files+=("$f"); done < <(
        { find "$OUT" -maxdepth 1 -type f -name '*.bin' 2>/dev/null
          find . -maxdepth 1 -type f -name '*.bin' 2>/dev/null
        } | grep -Ev '(_resume_model|_resume_state|_step_[0-9]+)\.bin$' | sort -u
    )
    if ((${#files[@]} == 0)); then
        say "No checkpoints (*.bin) in $ROOT."
        local value
        ask "checkpoint path" "" value
        [[ -f "$value" ]] || { say "  ! not found: $value"; return 1; }
        CKPT=$value
        return 0
    fi
    menu "Checkpoint" "${files[@]}"
    ((MENU_CHOICE == 0)) && return 1
    CKPT=${files[MENU_CHOICE - 1]}
    CKPT=${CKPT#./}
    say "checkpoint = $CKPT"
}

print_settings() {
    say "corpus      $CORPUS"
    say "preset      $PRESET"
    say "tokenizer   $TOKENIZER"
    say "save-every  $SAVE_EVERY steps"
    if [[ "$STEPS" == 0 ]]; then
        say "steps       preset default"
    else
        say "steps       $STEPS"
    fi
    say "device      $DEVICE"
    say "seed        ${SEED:-default (42)}"
    say "max tokens  $MAX_TOKENS"
    say "prompt      ${PROMPT:-<held-out / interactive>}"
    if [[ "$FRESH" == 1 ]]; then
        say "fresh start yes (ignore saved state)"
    else
        say "fresh start no (auto-resume if state exists)"
    fi
    say "vocab dir   $GRAD_TIKTOKEN_DIR"
    say "output dir  $OUT"
}

settings_menu() {
    while :; do
        hr
        say "Settings"
        print_settings
        hr
        menu "Edit" "corpus" "preset" "tokenizer" "save-every" "steps" "device" "seed" \
            "max tokens" "prompt" "fresh start next run"
        case $MENU_CHOICE in
            0) return 0 ;;
            1) choose_corpus ;;
            2) choose_preset ;;
            3) choose_tokenizer ;;
            4) ask "save every N steps (0 = off)" "$SAVE_EVERY" SAVE_EVERY ;;
            5) ask "total steps (0 = preset default)" "$STEPS" STEPS ;;
            6) choose_device ;;
            7) ask_optional "seed" "$SEED" SEED ;;
            8) ask "tokens to sample" "$MAX_TOKENS" MAX_TOKENS ;;
            9) ask_optional "prompt (empty = held-out)" "$PROMPT" PROMPT ;;
            10) if [[ "$FRESH" == 1 ]]; then FRESH=0; else FRESH=1; fi
                say "fresh start = $FRESH" ;;
        esac
    done
}

# ---------------------------------------------------------------- actions
train_args() { # fills CMD
    CMD=("$BIN" all "$CORPUS" --preset "$PRESET" --tokenizer "$TOKENIZER"
         --save-every "$SAVE_EVERY" --device "$DEVICE" --max-tokens "$MAX_TOKENS")
    [[ "$STEPS" != 0 ]] && CMD+=(--steps "$STEPS")
    [[ -n "$SEED" ]] && CMD+=(--seed "$SEED")
    [[ -n "$PROMPT" ]] && CMD+=(--prompt "$PROMPT")
    [[ "$FRESH" == 1 ]] && CMD+=(--fresh)
}

action_train_and_sample() {
    ensure_vocab || return 0
    train_args
    run_grad "${CMD[@]}"
}

action_train_only() {
    ensure_vocab || return 0
    train_args
    CMD+=(--no-generate)
    run_grad "${CMD[@]}"
}

action_resume() {
    ensure_vocab || return 0
    if ! compgen -G "*_resume_state.bin" >/dev/null; then
        say "No *_resume_state.bin found in $ROOT."
        say "Use 'Train + sample' for a new run."
        return 0
    fi
    train_args
    CMD+=(--resume)
    run_grad "${CMD[@]}"
}

action_generate() {
    choose_checkpoint || return 0
    local -a cmd=("$BIN" generate "$CKPT" --corpus "$CORPUS" --max-tokens "$MAX_TOKENS")
    [[ -n "$PROMPT" ]] && cmd+=(--prompt "$PROMPT")
    run_grad "${cmd[@]}"
}

action_chat() {
    choose_checkpoint || return 0
    local -a cmd=("$BIN" chat "$CKPT" --corpus "$CORPUS" --max-tokens "$MAX_TOKENS")
    run_grad "${cmd[@]}"
}

action_eval() {
    choose_checkpoint || return 0
    local batches
    ask "batches of 8 windows (0 = whole val split)" "0" batches
    run_grad "$BIN" eval "$CKPT" "$CORPUS" --batches "$batches"
}

action_prepare() {
    ensure_vocab || return 0
    run_grad "$BIN" prepare "$CORPUS" --tokenizer "$TOKENIZER"
}

action_build() {
    say "==> configuring and building"
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON &&
        cmake --build "$ROOT/build" -j"$(nproc)"
    local rc=$?
    [[ $rc -eq 0 ]] && say "✓ build complete"
    return $rc
}

action_tests() {
    ensure_build || return 0
    say "==> running ctest"
    ctest --test-dir "$ROOT/build" --output-on-failure
}

action_presets() {
    "$BIN" presets
    pause
}

# ---------------------------------------------------------------- clean
resolve_path() {
    local path=$1
    if command -v realpath >/dev/null 2>&1; then
        realpath -m "$path" 2>/dev/null && return 0
    fi
    case "$path" in
        /*) printf '%s\n' "$path" ;;
        *) printf '%s/%s\n' "$ROOT" "$path" ;;
    esac
}

do_clean() { # $1 = 1 also removes the downloaded tiktoken vocabularies
    local include_vocab=$1
    local out_abs root_abs
    out_abs=$(resolve_path "$OUT")
    root_abs=$(resolve_path "$ROOT")

    # Never delete the repo, the user's home, or a parent of the repo.
    if [[ -z "$out_abs" || "$out_abs" == "/" || "$out_abs" == "$HOME" \
          || "$out_abs" == "$root_abs" || "$root_abs" == "$out_abs"/* ]]; then
        say "refusing to clean unsafe output path: '$OUT'"
        return 1
    fi

    say "Will delete:"
    if [[ -e "$OUT" ]]; then
        say "  $out_abs  ($(du -sh "$OUT" 2>/dev/null | cut -f1))"
    else
        say "  $out_abs  (does not exist yet)"
    fi
    say "  legacy *.bin/*.tok/*.cache/metrics/resume in $ROOT and data/"
    if [[ $include_vocab -eq 1 ]]; then
        say "  downloaded vocab: $ROOT/data/tiktoken"
    fi
    if ! confirm "Delete these generated files?"; then
        say "cancelled"
        return 1
    fi

    rm -rf "$OUT"
    find "$ROOT" -maxdepth 1 -type f \( \
        -name '*.bin' -o -name '*.tok' -o -name '*.cache' \
        -o -name '*_metrics.csv' -o -name '*_resume_*' -o -name '*_step_*' \
        -o -name '*_supervisor.log' \) -delete 2>/dev/null
    if [[ -d "$ROOT/data" ]]; then
        find "$ROOT/data" -maxdepth 1 -type f \( \
            -name '*.tokenizer_*.cache' -o -name '*.bytebpe_*.tok' \
            -o -name '*.cl100k.tok' -o -name '*.o200k.tok' \
            -o -name '*.v2.*.bin' -o -name '*.cl100k.*.bin' -o -name '*.o200k.*.bin' \
            -o -name '*.[0-9]*.train.bin' -o -name '*.[0-9]*.val.bin' \) -delete 2>/dev/null
    fi
    if [[ $include_vocab -eq 1 ]]; then
        rm -rf "$ROOT/data/tiktoken"
    fi
    say "Clean complete. The next run regenerates artifacts in $OUT."
    return 0
}

clean_menu() {
    while :; do
        menu "Clean / fresh test" \
            "Clean run artifacts (keep downloaded vocab)" \
            "Clean everything generated (including downloaded vocab)" \
            "Clean + train + sample (fresh test)"
        case $MENU_CHOICE in
            0) return 0 ;;
            1) do_clean 0; pause ;;
            2) do_clean 1; pause ;;
            3) if do_clean 0; then action_train_and_sample; fi; pause ;;
        esac
    done
}

# ---------------------------------------------------------------- main
ensure_build || { say "Build failed; exiting."; exit 1; }
choose_default_tokenizer

trap 'echo; echo "Bye."; exit 0' EXIT

while :; do
    clear 2>/dev/null || true
    echo "╔══════════════════════════════════════════════════════════╗"
    echo "║                    noni-gpt  menu                       ║"
    echo "╚══════════════════════════════════════════════════════════╝"
    print_settings
    hr
    menu "Main" \
        "Train + sample        (prepare -> train -> generate)" \
        "Train only            (prepare -> train; no sampling)" \
        "Resume interrupted run" \
        "Generate text from a checkpoint" \
        "Chat (interactive REPL)" \
        "Evaluate a checkpoint" \
        "Prepare corpus only   (tokenize, no training)" \
        "Settings" \
        "Build / rebuild" \
        "Run tests" \
        "Show presets" \
        "Clean / fresh test"
    case $MENU_CHOICE in
        0) exit 0 ;;
        1) action_train_and_sample; pause ;;
        2) action_train_only; pause ;;
        3) action_resume; pause ;;
        4) action_generate; pause ;;
        5) action_chat ;;
        6) action_eval; pause ;;
        7) action_prepare; pause ;;
        8) settings_menu ;;
        9) action_build; pause ;;
        10) action_tests; pause ;;
        11) action_presets ;;
        12) clean_menu ;;
    esac
done
