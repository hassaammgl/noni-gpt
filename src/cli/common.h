#pragma once

// Helpers shared by more than one grad command: corpus-derived file names,
// choosing and loading the tokenizer (the two tiktoken encodings), prompt
// selection, and checkpoint loading for inference.

#include "cli/args.h"
#include "cli/presets.h"
#include "grad/data/dataset.h"
#include "grad/tokenizer/tokenizer.h"
#include "grad/transformer/gpt_model.h"

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace grad::cli {

inline constexpr const char* kDefaultCorpus = "data/shakespeare.txt";

[[nodiscard]] bool is_default_corpus(const std::string& corpus_path);

// The directory generated artifacts go to: the tokenizer cache, the
// .bin token files, checkpoints, metrics and resume state. GRAD_OUT_DIR
// overrides it; the default is "runs". Created on demand.
[[nodiscard]] std::string output_dir();
void ensure_output_dir();

// The checkpoint prefix a run on this corpus, preset and tokenizer writes:
// <output_dir>/<corpus-stem> plus the tokenizer and architecture suffixes,
// e.g. data/shakespeare.txt + small + cl100k -> "runs/shakespeare_cl100k".
[[nodiscard]] std::string checkpoint_prefix(const std::string& corpus_path, const Preset& preset,
                                            TokenizerKind kind);

// Tokenizer artifacts for a corpus live in output_dir() with the corpus
// stem: <stem>.cl100k.tok, <stem>.o200k.tok, and the token files
// <stem>.cl100k.<vocab>.{train,val}.bin (or o200k).
[[nodiscard]] std::string tokenizer_path(const std::string& corpus_path, TokenizerKind kind);
[[nodiscard]] std::string token_bin_path(const std::string& corpus_path, int vocab_size,
                                         const std::string& split, TokenizerKind kind);
// Both of a corpus's token files (train and val) exist for this kind.
[[nodiscard]] bool is_prepared(const std::string& corpus_path, int vocab_size, TokenizerKind kind);

// --tokenizer help for the commands that load a checkpoint.
inline constexpr const char* kInferenceTokenizerHelp =
    "cl100k (GPT-4) or o200k (GPT-4o); by default the one the checkpoint records. A checkpoint "
    "that records none needs an explicit --tokenizer.";

// Declares --device cpu|metal on cmd, for the commands that train or score
// a model.
void add_device_option(Command& cmd, std::optional<std::string>& flag);
// Switches the process to the device --device names, else the one
// GRAD_DEVICE names, else the CPU; call it before any tensor is allocated.
// Throws UsageError for an unknown name and std::runtime_error when Metal
// is requested but unavailable.
void apply_device(const std::optional<std::string>& flag);

// Declares --tokenizer cl100k|o200k on cmd.
void add_tokenizer_option(Command& cmd, std::optional<std::string>& flag, const std::string& help);
// The kind a --tokenizer value names; throws UsageError for anything but
// "cl100k" and "o200k" (the *_base spellings are accepted too).
[[nodiscard]] std::optional<TokenizerKind> parse_tokenizer_flag(
    const std::optional<std::string>& flag);

// The vocabulary size a tokenizer of this kind has: fixed for both tiktoken
// encodings. `fallback` is kept for the call sites that still pass a preset
// size; it is not used.
[[nodiscard]] int resolved_vocab_size(TokenizerKind kind, int fallback);

// Which tokenizer a command uses:
//  1. the kind recorded in the checkpoint (an explicit --tokenizer that
//     contradicts it is an error);
//  2. an explicit --tokenizer;
//  3. cl100k for a new run, if neither applies. A checkpoint that records
//     no tokenizer requires an explicit --tokenizer.
[[nodiscard]] TokenizerKind choose_tokenizer(const std::string& corpus_path, int vocab_size,
                                             std::optional<TokenizerKind> requested,
                                             const GPTModel* checkpoint);

// Loads the corpus's tokenizer of this kind: the native GTKT file if it
// exists, else the official vocabulary (saving the native file beside it).
// `training_text` is unused and kept for call-site compatibility.
[[nodiscard]] std::unique_ptr<Tokenizer> load_or_train_tokenizer(const std::string& corpus_path,
                                                                 int vocab_size, TokenizerKind kind,
                                                                 std::string_view training_text);
// Loads the corpus's tokenizer file of this kind, which must exist.
[[nodiscard]] std::unique_ptr<Tokenizer> load_existing_tokenizer(const std::string& corpus_path,
                                                                 int vocab_size,
                                                                 TokenizerKind kind);

// Refuses a tokenizer whose fingerprint differs from the one the
// checkpoint records, and warns when the checkpoint records none.
void check_tokenizer_matches(const GPTModel& model, const Tokenizer& tokenizer,
                             const std::string& checkpoint_path);

// Milliseconds since construction, for the progress lines.
class Stopwatch {
public:
    [[nodiscard]] long long ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - start_)
            .count();
    }

private:
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// Reads a whole file, reporting its size and read time.
[[nodiscard]] std::string read_text_file(const std::string& path);

// A generation prompt as both display text and token ids. Held-out prompts
// keep the ids they were drawn with: a window can start mid-word and BPE
// re-splits on context, so decode-then-encode need not give back the same
// tokens.
struct Prompt {
    std::string text;
    std::vector<int> tokens;
};

[[nodiscard]] Prompt prompt_from_text(const Tokenizer& tokenizer, const std::string& text);

// Prompts for end-of-run samples and for `generate` without a prompt.
// Shakespeare keeps its speaker tags, which the model learns to continue in
// character. Any other corpus has no known structure, so the prompts are the
// opening tokens of `count` held-out windows spread evenly across the val
// split: text the model has not trained on, in the corpus's own style. Each
// prompt starts at the next document boundary after its window when there is
// one nearby (the encoding's EOS token), so it opens a document (a story, for
// TinyStories) rather than cutting into one.
[[nodiscard]] std::vector<Prompt> sample_prompts(const std::string& corpus_path,
                                                 const Tokenizer& tokenizer, const Dataset& val,
                                                 size_t count = 3);

// Decoding settings for generate and chat, as TextGen takes them.
struct SamplingOptions {
    int max_tokens = 0;
    float temperature = 0.8f;
    int top_k = 0;       // 0 = no top-k cut
    float top_p = 1.0f;  // 1 = no nucleus cut
    float repetition_penalty = 1.2f;
    bool greedy = false;
};

// Declares --max-tokens, --temperature, --top-k, --top-p,
// --repetition-penalty and --greedy on cmd, bound to options; the current
// values are the defaults.
void add_sampling_options(Command& cmd, SamplingOptions& options, const std::string& greedy_help);

// A checkpoint and the tokenizer it was trained with, for generate/chat.
struct InferenceModel {
    GPTModel model;
    std::unique_ptr<Tokenizer> tokenizer;
};

// Loads a checkpoint and, for generate/chat, its corpus's tokenizer. The
// vocab is the one the user gave, else the checkpoint's own; a mismatch
// with the checkpoint is an error before any tokenizer is loaded, since a
// missing cache for a wrong vocab would otherwise start BPE training on
// the corpus.
[[nodiscard]] GPTModel load_checkpoint(const std::string& checkpoint_path,
                                       std::optional<int> requested_vocab);
[[nodiscard]] InferenceModel load_for_inference(const std::string& checkpoint_path,
                                                const std::string& corpus_path,
                                                std::optional<int> requested_vocab,
                                                std::optional<TokenizerKind> requested_tokenizer);

}  // namespace grad::cli
