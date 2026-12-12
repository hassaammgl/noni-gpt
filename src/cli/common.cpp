#include "common.h"

#include "grad/transformer/device.h"
#include "grad/data/token_file.h"
#include "grad/tokenizer/tiktoken.h"
#include "grad/utils/env.h"
#include "grad/utils/metrics.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <system_error>

namespace grad::cli {

namespace {

bool file_exists(const std::string& path) {
    return std::ifstream(path).good();
}

std::string vocab_args(const std::string& corpus_path, int vocab_size, TokenizerKind kind) {
    return corpus_path + " " + std::to_string(vocab_size) + " --tokenizer "
           + tokenizer_kind_flag(kind);
}

// Inference-time tokenizer loading: the native tokenizer file if prepare
// wrote one, else the official vocabulary (loaded without touching the
// corpus). No corpus text is read just to build the tokenizer.
std::unique_ptr<Tokenizer> load_tokenizer_for_inference(const std::string& corpus_path,
                                                        int vocab_size, TokenizerKind kind) {
    if (file_exists(tokenizer_path(corpus_path, kind))) {
        return load_existing_tokenizer(corpus_path, vocab_size, kind);
    }
    return load_or_train_tokenizer(corpus_path, vocab_size, kind, {});
}

void require_matching_vocab(const Tokenizer& tokenizer, const GPTModel& model) {
    if (tokenizer.vocab_size() != model.getVocabSize()) {
        throw std::runtime_error("tokenizer has " + std::to_string(tokenizer.vocab_size())
                                 + " tokens but the checkpoint expects "
                                 + std::to_string(model.getVocabSize())
                                 + "; the cache was built for a different vocab or corpus");
    }
}

// The first `count` tokens of the text after the first `boundary` token at
// or after window `index` (whitespace-only tokens right after the boundary
// are skipped, so the prompt starts at the text), scanning at most `limit`
// tokens; empty if there is none. Assumes non-overlapping windows (stride =
// window length), which is how every caller builds its val split, so
// consecutive windows are consecutive text.
std::vector<int> tokens_after_boundary(const Tokenizer& tokenizer, const Dataset& val, size_t index,
                                       int boundary, size_t count, size_t limit) {
    const auto whitespace = [&](int token) {
        const std::string text = tokenizer.decode(std::span<const int>(&token, 1));
        return std::all_of(text.begin(), text.end(),
                           [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; });
    };
    std::vector<int> out;
    bool found = false;
    size_t scanned = 0;
    for (size_t w = index; w < val.size() && scanned < limit; w++) {
        for (const int token : val.get_item(w).first) {
            scanned++;
            if (!found) {
                found = token == boundary;
            } else if (!out.empty() || !whitespace(token)) {
                out.push_back(token);
                if (out.size() == count) return out;
            }
        }
    }
    return {};
}

}  // namespace

bool is_default_corpus(const std::string& corpus_path) {
    return corpus_path == kDefaultCorpus;
}

std::string output_dir() {
    const char* configured = env::lookup("GRAD_OUT_DIR", "");
    std::string dir = (configured != nullptr && configured[0] != '\0') ? configured : "runs";
    // Normalize a trailing slash so joining does not produce "runs//foo".
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    return dir;
}

void ensure_output_dir() {
    const std::string dir = output_dir();
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) {
        throw std::runtime_error("Cannot create output directory " + dir + ": " + error.message());
    }
}

namespace {

// Checkpoint prefix from the corpus filename: data/tinystories.txt ->
// "tinystories" (data/shakespeare.txt keeps its historical "shakespeare").
// train_supervised.sh and grad.sh derive the same prefix; keep them in step.
std::string checkpoint_stem(const std::string& corpus_path) {
    const size_t slash = corpus_path.find_last_of('/');
    const std::string base =
        (slash == std::string::npos) ? corpus_path : corpus_path.substr(slash + 1);
    const size_t dot = base.find_last_of('.');
    return (dot == std::string::npos) ? base : base.substr(0, dot);
}

// <output_dir>/<corpus-stem>: the shared prefix of every artifact for a corpus.
std::string artifact_prefix(const std::string& corpus_path) {
    return output_dir() + "/" + checkpoint_stem(corpus_path);
}

}  // namespace

std::string checkpoint_prefix(const std::string& corpus_path, const Preset& preset,
                              TokenizerKind kind) {
    std::string suffix;
    switch (kind) {
        case TokenizerKind::TiktokenCl100k:
            suffix = "_cl100k";
            break;
        case TokenizerKind::TiktokenO200k:
            suffix = "_o200k";
            break;
    }
    return artifact_prefix(corpus_path) + suffix + (preset.modern ? "_modern" : "")
           + (preset.is_smoke_test() ? "_fast" : "");
}

std::string tokenizer_path(const std::string& corpus_path, TokenizerKind kind) {
    const std::string base = artifact_prefix(corpus_path);
    switch (kind) {
        case TokenizerKind::TiktokenCl100k:
            return base + ".cl100k.tok";
        case TokenizerKind::TiktokenO200k:
            return base + ".o200k.tok";
    }
    throw std::runtime_error("unknown tokenizer kind");
}

std::string token_bin_path(const std::string& corpus_path, int vocab_size, const std::string& split,
                           TokenizerKind kind) {
    std::string tag;
    switch (kind) {
        case TokenizerKind::TiktokenCl100k:
            tag = ".cl100k.";
            break;
        case TokenizerKind::TiktokenO200k:
            tag = ".o200k.";
            break;
    }
    return artifact_prefix(corpus_path) + tag + std::to_string(vocab_size) + "." + split + ".bin";
}

bool is_prepared(const std::string& corpus_path, int vocab_size, TokenizerKind kind) {
    return tokenfile::exists(token_bin_path(corpus_path, vocab_size, "train", kind))
           && tokenfile::exists(token_bin_path(corpus_path, vocab_size, "val", kind));
}

void add_device_option(Command& cmd, std::optional<std::string>& flag) {
    cmd.option("--device", flag,
               "cpu or metal; metal runs the whole step on the GPU (default: GRAD_DEVICE, "
               "else cpu)")
        .metavar("cpu|metal");
}

void apply_device(const std::optional<std::string>& flag) {
    Device device = Device::CPU;
    if (flag) {
        const auto parsed = parse_device(*flag);
        if (!parsed) throw UsageError("--device: expected cpu or metal, got '" + *flag + "'");
        device = *parsed;
    } else {
        device = device_from_env();
    }
    set_device(device);
    if (device == Device::Metal) std::cout << "Device: metal (resident GPU execution)" << std::endl;
}

void add_tokenizer_option(Command& cmd, std::optional<std::string>& flag, const std::string& help) {
    cmd.option("--tokenizer", flag, help).metavar("cl100k|o200k");
}

std::optional<TokenizerKind> parse_tokenizer_flag(const std::optional<std::string>& flag) {
    if (!flag) return std::nullopt;
    if (const std::optional<TiktokenEncoding> encoding = parse_tiktoken_encoding(*flag)) {
        return tiktoken_kind(*encoding);
    }
    throw UsageError("--tokenizer: expected cl100k or o200k, got '" + *flag + "'");
}

int resolved_vocab_size(TokenizerKind kind, int fallback) {
    (void)fallback;
    switch (kind) {
        case TokenizerKind::TiktokenCl100k:
            return tiktoken_vocab_size(TiktokenEncoding::Cl100kBase);
        case TokenizerKind::TiktokenO200k:
            return tiktoken_vocab_size(TiktokenEncoding::O200kBase);
    }
    return 0;
}

TokenizerKind choose_tokenizer(const std::string& corpus_path, int vocab_size,
                               std::optional<TokenizerKind> requested, const GPTModel* checkpoint) {
    (void)corpus_path;
    (void)vocab_size;
    const std::optional<TokenizerFingerprint> recorded_fingerprint =
        checkpoint ? checkpoint->getTokenizerFingerprint() : std::nullopt;
    if (recorded_fingerprint) {
        const TokenizerFingerprint& recorded = *recorded_fingerprint;
        if (requested && *requested != recorded.kind) {
            throw std::runtime_error(std::string("--tokenizer ") + tokenizer_kind_flag(*requested)
                                     + " does not match the checkpoint, which was trained with "
                                     + "tokenizer " + to_string(recorded));
        }
        return recorded.kind;
    }
    if (requested) return *requested;
    if (checkpoint) {
        throw std::runtime_error(
            "the checkpoint records no tokenizer; pass --tokenizer cl100k or --tokenizer o200k "
            "to match the text it was trained on");
    }
    // A new run defaults to cl100k (GPT-4); o200k is opt-in.
    return TokenizerKind::TiktokenCl100k;
}

std::unique_ptr<Tokenizer> load_or_train_tokenizer(const std::string& corpus_path, int vocab_size,
                                                   TokenizerKind kind,
                                                   std::string_view training_text) {
    (void)training_text;
    ensure_output_dir();
    const std::string path = tokenizer_path(corpus_path, kind);
    if (file_exists(path)) {
        std::cout << "Loading " << tokenizer_kind_flag(kind) << " tokenizer from " << path << "..."
                  << std::flush;
        const Stopwatch timer;
        std::unique_ptr<Tokenizer> tokenizer =
            load_existing_tokenizer(corpus_path, vocab_size, kind);
        std::cout << " done (" << timer.ms() << "ms)" << std::endl;
        return tokenizer;
    }

    const TiktokenEncoding encoding = kind == TokenizerKind::TiktokenCl100k
                                          ? TiktokenEncoding::Cl100kBase
                                          : TiktokenEncoding::O200kBase;
    std::cout << "Loading official tiktoken " << tiktoken_encoding_name(encoding)
              << " vocabulary..." << std::flush;
    const Stopwatch timer;
    std::unique_ptr<Tokenizer> tokenizer =
        std::make_unique<Tiktoken>(Tiktoken::load_default(encoding));
    std::cout << " done (" << timer.ms() << "ms)" << std::endl;
    tokenizer->save(path);
    std::cout << "Cached to " << path << std::endl;
    std::cout << "Vocab size: " << tokenizer->vocab_size() << std::endl;
    return tokenizer;
}

std::unique_ptr<Tokenizer> load_existing_tokenizer(const std::string& corpus_path, int vocab_size,
                                                   TokenizerKind kind) {
    const std::string path = tokenizer_path(corpus_path, kind);
    if (!file_exists(path)) {
        throw std::runtime_error("No " + std::string(tokenizer_kind_flag(kind)) + " tokenizer "
                                 + path + "; run: ./build/grad prepare "
                                 + vocab_args(corpus_path, vocab_size, kind));
    }
    std::unique_ptr<Tokenizer> tokenizer = load_tokenizer(path);
    if (tokenizer->kind() != kind) {
        throw std::runtime_error(path + " holds a " + tokenizer_kind_flag(tokenizer->kind())
                                 + " tokenizer, not " + tokenizer_kind_flag(kind));
    }
    std::cout << "Tokenizer: " << path << " (" << tokenizer_kind_flag(kind) << ", vocab "
              << tokenizer->vocab_size() << ")" << std::endl;
    return tokenizer;
}

void check_tokenizer_matches(const GPTModel& model, const Tokenizer& tokenizer,
                             const std::string& checkpoint_path) {
    const std::optional<TokenizerFingerprint>& recorded = model.getTokenizerFingerprint();
    if (!recorded) {
        std::cerr << "Warning: " << checkpoint_path
                  << " records no tokenizer fingerprint; using the "
                  << tokenizer_kind_flag(tokenizer.kind()) << " tokenizer unverified" << std::endl;
        return;
    }
    if (*recorded != tokenizer.identity()) {
        throw std::runtime_error("tokenizer " + to_string(tokenizer.identity()) + " is not the one "
                                 + checkpoint_path + " was trained with (" + to_string(*recorded)
                                 + "); its token ids would mean different text");
    }
}

std::string read_text_file(const std::string& path) {
    std::cout << "Reading " << path << "..." << std::flush;
    const Stopwatch timer;
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open " + path);
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::cout << " " << (text.size() / 1024) << "KB (" << timer.ms() << "ms)" << std::endl;
    return text;
}

Prompt prompt_from_text(const Tokenizer& tokenizer, const std::string& text) {
    return {text, tokenizer.encode(text)};
}

std::vector<Prompt> sample_prompts(const std::string& corpus_path, const Tokenizer& tokenizer,
                                   const Dataset& val, size_t count) {
    if (is_default_corpus(corpus_path)) {
        return {prompt_from_text(tokenizer, "ROMEO:\n"), prompt_from_text(tokenizer, "JULIET:\n"),
                prompt_from_text(tokenizer, "First Citizen:\n")};
    }
    constexpr size_t kPromptTokens = 6;
    constexpr size_t kBoundaryScanTokens = 4096;
    // Start prompts at an <|endoftext|> boundary when the held-out window
    // has one, so the prompt begins at a story boundary.
    const std::optional<int> boundary = tokenizer.eos_id();
    std::vector<Prompt> prompts;
    const size_t windows = val.size();
    for (size_t k = 0; k < count && windows > 0; k++) {
        // Midpoints of `count` equal slices of the split.
        const size_t index = windows * (2 * k + 1) / (2 * count);
        std::vector<int> ids;
        if (boundary) {
            ids = tokens_after_boundary(tokenizer, val, index, *boundary, kPromptTokens,
                                        kBoundaryScanTokens);
        }
        if (ids.empty()) {
            ids = val.get_item(index).first;
            ids.resize(std::min(ids.size(), kPromptTokens));
        }
        prompts.push_back({tokenizer.decode(ids), ids});
    }
    return prompts;
}

void add_sampling_options(Command& cmd, SamplingOptions& options, const std::string& greedy_help) {
    cmd.option("--max-tokens", options.max_tokens, "tokens to generate per continuation")
        .at_least(1);
    cmd.option("--temperature", options.temperature,
               "sampling temperature; lower is more conservative")
        .positive();
    cmd.option("--top-k", options.top_k, "sample from the k most likely tokens only; 0 is off")
        .at_least(0);
    cmd.option("--top-p", options.top_p,
               "sample from the smallest set of tokens whose probability reaches p; 1 is off")
        .positive()
        .at_most(1);
    cmd.option("--repetition-penalty", options.repetition_penalty,
               "divides the logits of the last 50 tokens; 1 is off")
        .positive();
    cmd.flag("--greedy", options.greedy, greedy_help);
}

GPTModel load_checkpoint(const std::string& checkpoint_path, std::optional<int> requested_vocab) {
    utils::print_section("Loading Model");
    GPTModel model = GPTModel::load(checkpoint_path);
    if (requested_vocab && *requested_vocab != model.getVocabSize()) {
        throw std::runtime_error("vocab " + std::to_string(*requested_vocab)
                                 + " does not match the checkpoint's vocab of "
                                 + std::to_string(model.getVocabSize())
                                 + " (omit it to use the checkpoint's)");
    }
    return model;
}

InferenceModel load_for_inference(const std::string& checkpoint_path,
                                  const std::string& corpus_path,
                                  std::optional<int> requested_vocab,
                                  std::optional<TokenizerKind> requested_tokenizer) {
    GPTModel model = load_checkpoint(checkpoint_path, requested_vocab);
    const TokenizerKind kind =
        choose_tokenizer(corpus_path, model.getVocabSize(), requested_tokenizer, &model);
    std::unique_ptr<Tokenizer> tokenizer =
        load_tokenizer_for_inference(corpus_path, model.getVocabSize(), kind);
    require_matching_vocab(*tokenizer, model);
    check_tokenizer_matches(model, *tokenizer, checkpoint_path);
    return {std::move(model), std::move(tokenizer)};
}

}  // namespace grad::cli
