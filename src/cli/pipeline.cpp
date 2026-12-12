// noni all: the one-command pipeline - prepare, train, then sample - built
// from the same subcommands (noni prepare / train / generate / chat) so the
// behavior and messages cannot drift from the individual commands.
//
// This is the CLI form of train_and_run.sh. It does not download the
// tiktoken vocabularies: if a tiktoken encoding is requested and its file is
// missing, prepare fails with the exact curl/fetch command to run.

#include "cli/args.h"
#include "cli/commands.h"
#include "cli/common.h"
#include "cli/presets.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace grad::cli {

namespace {

// Runs one of the other subcommands with synthesized arguments. The strings
// outlive the call, so the string_views in Invocation stay valid.
int dispatch(int (*run)(const Invocation&), const Invocation& parent, std::string_view command,
             const std::vector<std::string>& args) {
    std::vector<std::string_view> tokens;
    tokens.reserve(args.size());
    for (const std::string& arg : args) tokens.push_back(arg);
    const Invocation invocation{
        parent.program, command, {}, std::span<const std::string_view>(tokens)};
    return run(invocation);
}

// The final checkpoint of the run that just finished. `kind` is known for a
// fresh run with an explicit (or auto-selected) tokenizer; for a resume or a
// warm start it is not, so accept whichever lineage exists and, if more than
// one does, the most recently written one.
std::optional<std::string> find_final_checkpoint(const std::string& corpus_path,
                                                 const Preset& preset,
                                                 std::optional<TokenizerKind> kind) {
    const auto exists = [](const std::string& path) { return std::ifstream(path).good(); };
    if (kind) {
        std::string path = checkpoint_prefix(corpus_path, preset, *kind) + "_final.bin";
        if (exists(path)) return path;
        return std::nullopt;
    }

    constexpr std::array kKinds{
        TokenizerKind::TiktokenCl100k,
        TokenizerKind::TiktokenO200k,
    };
    std::vector<std::string> found;
    for (const TokenizerKind candidate : kKinds) {
        std::string path = checkpoint_prefix(corpus_path, preset, candidate) + "_final.bin";
        if (exists(path)) found.push_back(std::move(path));
    }
    if (found.empty()) return std::nullopt;
    if (found.size() == 1) return found.front();

    std::string newest = found.front();
    std::filesystem::file_time_type newest_time{};
    bool have_time = false;
    for (const std::string& path : found) {
        std::error_code error;
        const auto time = std::filesystem::last_write_time(path, error);
        if (!error && (!have_time || time > newest_time)) {
            newest = path;
            newest_time = time;
            have_time = true;
        }
    }
    return newest;
}

// Whether the run this corpus/preset/lineage would resume has state on disk.
// With an unknown lineage (a resume or warm start without --tokenizer), any
// lineage's state counts; train resolves it or reports the ambiguity.
bool resume_state_exists(const std::string& corpus_path, const Preset& preset,
                         std::optional<TokenizerKind> kind) {
    const auto exists = [](const std::string& path) { return std::ifstream(path).good(); };
    if (kind) {
        return exists(checkpoint_prefix(corpus_path, preset, *kind) + "_resume_state.bin");
    }
    constexpr std::array kKinds{
        TokenizerKind::TiktokenCl100k,
        TokenizerKind::TiktokenO200k,
    };
    for (const TokenizerKind candidate : kKinds) {
        if (exists(checkpoint_prefix(corpus_path, preset, candidate) + "_resume_state.bin")) {
            return true;
        }
    }
    return false;
}

}  // namespace

int run_all(const Invocation& invocation) {
    std::string corpus = kDefaultCorpus;
    std::string preset_name = "fast";
    std::optional<std::string> tokenizer_flag;
    std::optional<std::string> device;
    std::optional<std::uint32_t> seed;
    std::string init;
    bool resume = false;
    bool fresh = false;
    bool skip_prepare = false;
    bool no_generate = false;
    bool chat = false;
    std::string prompt;
    int max_tokens = 120;
    int save_every = 50;
    int steps = 0;  // 0 = the preset's num_steps

    Command cmd(invocation.usage_name(), std::string(invocation.summary));
    cmd.describe(
        "Runs noni prepare, noni train (or train-fast for --preset fast), and noni generate "
        "in one command, then optionally noni chat. Artifacts go to runs/ (override with "
        "GRAD_OUT_DIR); the checkpoint is runs/<corpus-stem>_<tokenizer>[_modern][_fast]"
        "_final.bin. --tokenizer defaults to cl100k (GPT-4); o200k (GPT-4o) is opt-in. "
        "Both are fixed OpenAI vocabularies, fetched once with tools/fetch_tiktoken_vocab.sh. "
        "Training saves its resume pair every --save-every steps (default 50) and on Ctrl-C; "
        "re-running without --fresh continues from the latest save automatically.");
    cmd.optional("corpus", corpus, "plain-text corpus").metavar("CORPUS");
    cmd.optional("preset", preset_name, "fast, fast-modern, small, medium or modern")
        .metavar("PRESET");
    add_tokenizer_option(cmd, tokenizer_flag,
                         "cl100k (GPT-4; the default) or o200k (GPT-4o); fixed OpenAI "
                         "vocabularies, downloaded once");
    add_device_option(cmd, device);
    cmd.option("--seed", seed, "run seed; pass the same one to --resume");
    cmd.option("--init", init, "warm-start from a checkpoint (fresh optimizer)").metavar("CKPT");
    cmd.flag("--resume", resume, "continue an interrupted run explicitly");
    cmd.flag("--fresh", fresh, "ignore existing resume state and start a new run");
    cmd.option("--save-every", save_every, "write the resume pair every N steps (0 = off)")
        .at_least(0)
        .metavar("N");
    cmd.option("--steps", steps, "total optimizer steps (0 = the preset's value)")
        .at_least(0)
        .metavar("N");
    cmd.option("--prompt", prompt, "text to continue; empty picks a held-out window")
        .metavar("TEXT");
    cmd.option("--max-tokens", max_tokens, "tokens to sample per continuation")
        .at_least(1)
        .metavar("N");
    cmd.flag("--skip-prepare", skip_prepare, "reuse existing token files");
    cmd.flag("--no-generate", no_generate, "stop after training");
    cmd.flag("--chat", chat, "open the interactive chat after sampling");
    if (cmd.parse(invocation.args) == ParseResult::HelpShown) return 0;

    const Preset* preset = find_preset(preset_name);
    if (preset == nullptr) {
        throw UsageError("unknown preset '" + preset_name + "' (see noni presets)");
    }
    if (resume && !init.empty()) {
        throw UsageError("--resume and --init are mutually exclusive");
    }
    ensure_output_dir();

    // Resolve the tokenizer: an explicit flag wins. Before auto-selecting
    // anything, look for a previous run: if it left resume state, continue
    // from the latest save (unless --fresh), so the auto-default cannot
    // switch the lineage out from under it.
    std::optional<TokenizerKind> kind;
    std::string tokenizer_arg;
    if (tokenizer_flag) {
        kind = parse_tokenizer_flag(tokenizer_flag);
        tokenizer_arg = *tokenizer_flag;
    }

    if (!resume && !fresh && init.empty() && resume_state_exists(corpus, *preset, kind)) {
        resume = true;
        std::cout << "Found resume state for this run; continuing from the latest save "
                     "(pass --fresh to start over)"
                  << std::endl;
    }

    // The default is cl100k (GPT-4) for a new run; o200k is opt-in. The
    // tiktoken vocabularies are fixed, so there is no per-corpus training.

    // 1. prepare
    if (!resume && !skip_prepare) {
        std::vector<std::string> prepare_args{corpus};
        if (!tokenizer_arg.empty()) {
            prepare_args.push_back("--tokenizer");
            prepare_args.push_back(tokenizer_arg);
        }
        if (dispatch(run_prepare, invocation, "prepare", prepare_args) != 0) return 1;
    }

    // 2. train
    std::vector<std::string> train_args{corpus};
    if (preset_name != "fast") train_args.push_back(preset_name);
    if (resume) {
        train_args.push_back("--init");
        train_args.push_back("resume");
    } else if (!init.empty()) {
        train_args.push_back("--init");
        train_args.push_back(init);
    }
    if (!tokenizer_arg.empty()) {
        train_args.push_back("--tokenizer");
        train_args.push_back(tokenizer_arg);
    }
    if (device) {
        train_args.push_back("--device");
        train_args.push_back(*device);
    }
    if (seed) {
        train_args.push_back("--seed");
        train_args.push_back(std::to_string(*seed));
    }
    if (save_every > 0) {
        train_args.push_back("--save-every");
        train_args.push_back(std::to_string(save_every));
    }
    if (steps > 0) {
        train_args.push_back("--steps");
        train_args.push_back(std::to_string(steps));
    }
    const int train_status = preset_name == "fast"
                                 ? dispatch(run_train_fast, invocation, "train-fast", train_args)
                                 : dispatch(run_train, invocation, "train", train_args);
    if (train_status != 0) return train_status;

    // 3. sample
    const std::optional<std::string> final = find_final_checkpoint(corpus, *preset, kind);
    if (!final) {
        std::cout << "\nTraining stopped before completion (no _final.bin). Resume with:\n"
                  << "  " << invocation.program << " all --resume";
        if (!tokenizer_arg.empty()) std::cout << " --tokenizer " << tokenizer_arg;
        std::cout << " --preset " << preset_name << " --corpus " << corpus << "\n";
        return 0;
    }

    if (no_generate) {
        std::cout << "\nDone. Checkpoint: " << *final << std::endl;
        return 0;
    }

    std::cout << "\n=== Sampling from " << *final << " ===" << std::endl;
    std::vector<std::string> generate_args{*final, "--corpus", corpus, "--max-tokens",
                                           std::to_string(max_tokens)};
    if (!prompt.empty()) {
        generate_args.push_back("--prompt");
        generate_args.push_back(prompt);
    }
    if (!tokenizer_arg.empty()) {
        generate_args.push_back("--tokenizer");
        generate_args.push_back(tokenizer_arg);
    }
    if (dispatch(run_generate, invocation, "generate", generate_args) != 0) return 1;

    if (chat) {
        std::cout << "\n=== Interactive chat (Ctrl-D or 'exit' to quit) ===" << std::endl;
        std::vector<std::string> chat_args{*final, "--corpus", corpus, "--max-tokens",
                                           std::to_string(max_tokens)};
        if (!tokenizer_arg.empty()) {
            chat_args.push_back("--tokenizer");
            chat_args.push_back(tokenizer_arg);
        }
        if (dispatch(run_chat, invocation, "chat", chat_args) != 0) return 1;
    }

    std::cout << "\nDone. Checkpoint: " << *final << "\n"
              << "  generate: " << invocation.program << " generate " << *final << " --corpus "
              << corpus << "\n"
              << "  chat:     " << invocation.program << " chat " << *final << " --corpus "
              << corpus << "\n"
              << "  evaluate: " << invocation.program << " eval " << *final << " " << corpus
              << std::endl;
    return 0;
}

}  // namespace grad::cli
