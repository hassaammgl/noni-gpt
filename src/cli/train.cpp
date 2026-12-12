// grad train / grad train-fast: train a preset on a corpus, from scratch,
// from a resume pair, or warm-started from a checkpoint.

#include "cli/args.h"
#include "commands.h"
#include "common.h"
#include "presets.h"

#include "grad/data/dataloader.h"
#include "grad/data/dataset.h"
#include "grad/data/token_file.h"
#include "grad/training/trainer.h"
#include "grad/transformer/activations.h"
#include "grad/transformer/tensor.h"
#include "grad/transformer/text_gen.h"
#include "grad/utils/metrics.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace grad::cli {

namespace {

// Which tokenizer lineage `resume` continues when --tokenizer is not given:
// the one that left resume state behind. More than one existing is ambiguous.
TokenizerKind resumable_kind(const std::string& corpus_path, const Preset& preset) {
    const auto has_state = [&](TokenizerKind kind) {
        return training::peek_resume_step(checkpoint_prefix(corpus_path, preset, kind)
                                          + "_resume_state.bin")
            .has_value();
    };
    constexpr std::array kKinds{
        TokenizerKind::TiktokenCl100k,
        TokenizerKind::TiktokenO200k,
    };
    std::vector<TokenizerKind> found;
    for (const TokenizerKind kind : kKinds) {
        if (has_state(kind)) found.push_back(kind);
    }
    if (found.size() > 1) {
        std::string names;
        for (const TokenizerKind kind : found) {
            if (!names.empty()) names += ", ";
            names += tokenizer_kind_flag(kind);
        }
        throw std::runtime_error("More than one run has resume state for this corpus and preset ("
                                 + names + "); pass --tokenizer to choose one");
    }
    if (found.empty()) {
        throw std::runtime_error(
            "No resume state found ("
            + checkpoint_prefix(corpus_path, preset, TokenizerKind::TiktokenCl100k)
            + "_resume_state.bin or the o200k equivalent); start a run first");
    }
    return found.front();
}

struct TrainingData {
    std::unique_ptr<Tokenizer> tokenizer;
    std::shared_ptr<Dataset> train;
    std::shared_ptr<Dataset> val;
};

// Memory-maps the corpus's prepared token files, whose tokenizer file
// must also exist. The corpus text is never loaded and nothing is
// re-encoded, so startup cost and memory use are independent of corpus
// size.
TrainingData map_prepared(const std::string& corpus_path, int vocab_size, int seq_length,
                          TokenizerKind kind) {
    utils::print_section("Loading Data (pre-tokenized)");
    const std::string cache_file = tokenizer_path(corpus_path, kind);
    if (!std::ifstream(cache_file).good()) {
        throw std::runtime_error("Found token files but no tokenizer file (" + cache_file
                                 + "); run: ./build/grad prepare " + corpus_path + " --tokenizer "
                                 + tokenizer_kind_flag(kind));
    }
    std::unique_ptr<Tokenizer> tokenizer = load_existing_tokenizer(corpus_path, vocab_size, kind);

    const std::string train_bin = token_bin_path(corpus_path, vocab_size, "train", kind);
    auto train = std::make_shared<MappedTokenDataset>(train_bin, seq_length);
    auto val = std::make_shared<MappedTokenDataset>(
        token_bin_path(corpus_path, vocab_size, "val", kind), seq_length, seq_length);
    if (train->vocabSize() != tokenizer->vocab_size()) {
        throw std::runtime_error("Token file vocab does not match tokenizer cache; re-run prepare");
    }
    std::cout << "Mapped " << train->tokenCount() << " train / " << val->tokenCount()
              << " val tokens from " << train_bin << std::endl;
    return {std::move(tokenizer), train, val};
}

// Reads and encodes the corpus now. Fine for small corpora; for anything
// large, run `prepare` first.
TrainingData encode_in_memory(const std::string& corpus_path, int vocab_size, int seq_length,
                              TokenizerKind kind) {
    utils::print_section("Loading Data");
    const std::string text = read_text_file(corpus_path);
    std::unique_ptr<Tokenizer> tokenizer =
        load_or_train_tokenizer(corpus_path, vocab_size, kind, {});

    std::cout << "Encoding text..." << std::flush;
    const Stopwatch timer;
    const std::vector<int> tokens = tokenizer->encode(text);
    std::cout << " " << tokens.size() << " tokens (" << timer.ms() << "ms)" << std::endl;

    // Hold out the last 5% of the corpus for validation. The split is
    // contiguous, so no training window ever overlaps validation text -
    // val perplexity measures generalization, not memorization.
    const std::span<const int> all(tokens);
    const size_t split = all.size() * 95 / 100;
    const std::vector<int> train_tokens(all.first(split).begin(), all.first(split).end());
    const std::vector<int> val_tokens(all.subspan(split).begin(), all.subspan(split).end());
    // Non-overlapping val windows: evaluation covers the whole held-out
    // slice once, deterministically.
    return {std::move(tokenizer), std::make_shared<TextDataset>(train_tokens, seq_length),
            std::make_shared<TextDataset>(val_tokens, seq_length, seq_length)};
}

training::TrainingConfig make_config(const Preset& preset, int vocab_size, std::string prefix,
                                     int save_every, int steps) {
    training::TrainingConfig config;
    config.vocab_size = vocab_size;
    config.d_model = preset.d_model;
    config.num_layers = preset.num_layers;
    config.num_heads = preset.num_heads;
    config.max_len = preset.max_len;
    config.seq_length = preset.seq_length;
    config.batch_size = preset.batch_size;
    config.grad_accum = preset.grad_accum;
    config.learning_rate = preset.learning_rate;
    config.dropout = preset.dropout;
    config.warmup_steps = preset.warmup_steps;
    config.num_steps = steps > 0 ? steps : preset.num_steps;
    config.checkpoint_interval = preset.checkpoint_interval;
    config.checkpoint_prefix = std::move(prefix);
    config.eval_interval = preset.eval_interval;
    config.max_eval_batches = preset.max_eval_batches;
    config.resume_interval = save_every;
    return config;
}

void generate_samples(GPTModel& model, const Tokenizer& tokenizer,
                      const std::vector<Prompt>& prompts) {
    utils::print_section("Generating Samples");

    TextGen generator(model, &tokenizer);

    std::cout << "\n--- Greedy Decoding ---\n" << std::endl;
    for (const auto& prompt : prompts) {
        std::cout << "Prompt: \"" << prompt.text << "\"" << std::endl;
        std::cout << generator.generate_greedy(prompt.tokens, 150) << std::endl;
        std::cout << std::string(40, '-') << "\n" << std::endl;
    }

    std::cout << "\n--- Sampling (temp=0.8) ---\n" << std::endl;
    for (const auto& prompt : prompts) {
        std::cout << "Prompt: \"" << prompt.text << "\"" << std::endl;
        std::cout << generator.generate_sample(prompt.tokens, 0.8f, 150) << std::endl;
        std::cout << std::string(40, '-') << "\n" << std::endl;
    }
}

// One --seed drives every random stream of a run. Each stream's seed is
// its historical value XOR (seed ^ kDefaultSeed), so the default seed
// reproduces runs made before --seed existed bit for bit and any other
// seed moves all of them.
constexpr std::uint32_t kDefaultSeed = 42;

struct RunSeeds {
    std::uint32_t init;    // weight initialization (Tensor::set_init_seed)
    std::uint32_t loader;  // training-window sampling and dropout masks
};

// FNV-1a, so a path hashes the same under every standard library.
std::uint32_t fnv1a(std::string_view text) {
    std::uint32_t h = 2166136261u;
    for (const char c : text) h = (h ^ static_cast<unsigned char>(c)) * 16777619u;
    return h;
}

// The training loader samples windows with replacement, so any run that
// starts from existing weights must not repeat the seed those weights were
// trained with - it would replay the exact batch sequence the checkpoint
// already saw. Resumes perturb the seed by their step position, warm
// starts by the checkpoint path. Dropout masks follow the loader seed for
// the same reason.
RunSeeds derive_seeds(std::uint32_t seed, std::optional<int> resume_step,
                      const std::string& warm_start_path) {
    const std::uint32_t delta = seed ^ kDefaultSeed;
    std::uint32_t loader = seed;
    if (resume_step) {
        loader = seed + static_cast<std::uint32_t>(*resume_step);
    } else if (!warm_start_path.empty()) {
        loader = fnv1a(warm_start_path) ^ delta;
    }
    // Before --seed the init stream was never reseeded, so its historical
    // seed is std::mt19937's default.
    const auto init = static_cast<std::uint32_t>(std::mt19937::default_seed) ^ delta;
    return {.init = init, .loader = loader};
}

struct TrainRequest {
    const Preset& preset;
    std::string corpus_path;
    // "" trains from scratch; "resume" continues an interrupted run from
    // <prefix>_resume_model.bin / _resume_state.bin (optimizer state and
    // schedule position included); any other value is a checkpoint path to
    // warm-start from - weights only, fresh optimizer and schedule.
    std::string init;
    std::uint32_t seed;
    std::optional<TokenizerKind> tokenizer;  // --tokenizer, if given
    int save_every = 0;                      // --save-every: resume-state interval (0 = preset)
    int steps = 0;                           // --steps: total optimizer steps (0 = preset)
    bool via_train_fast;                     // which command the resume hint should name
};

int train(const TrainRequest& request) {
    const Preset& preset = request.preset;
    const std::string& corpus_path = request.corpus_path;
    std::cout << "\ngrad.cpp Training (" << preset.name << ")\n" << std::endl;

    const bool resume = (request.init == "resume");
    const std::string warm_start_path = resume ? "" : request.init;

    // A resume knows its lineage (and so its prefix) up front; a new run
    // learns it once the tokenizer is chosen below.
    std::optional<TokenizerKind> requested = request.tokenizer;
    std::string prefix;
    std::optional<int> resume_next_step;
    if (resume) {
        if (!requested) requested = resumable_kind(corpus_path, preset);
        prefix = checkpoint_prefix(corpus_path, preset, *requested);
        resume_next_step = training::peek_resume_step(prefix + "_resume_state.bin");
        if (!resume_next_step) {
            throw std::runtime_error("No resume state found (" + prefix
                                     + "_resume_state.bin); start a run first");
        }
        if (*resume_next_step >= preset.num_steps) {
            std::cout << "Run already completed all " << preset.num_steps
                      << " steps; nothing to resume." << std::endl;
            return 0;
        }
    }

    const RunSeeds seeds = derive_seeds(request.seed, resume_next_step, warm_start_path);
    Tensor::set_init_seed(seeds.init);

    // A resumed or warm-started model is loaded first: the tokenizer it
    // records decides which tokenizer and token files this run uses.
    const Stopwatch timer;
    std::optional<GPTModel> start;
    if (resume) {
        start.emplace(GPTModel::load(prefix + "_resume_model.bin"));
    } else if (!warm_start_path.empty()) {
        std::cout << "Warm start from " << warm_start_path << " (weights only, fresh optimizer)"
                  << std::endl;
        start.emplace(GPTModel::load(warm_start_path));
    }
    const long long load_ms = timer.ms();
    const std::string start_path = resume ? prefix + "_resume_model.bin" : warm_start_path;

    const TokenizerKind kind =
        choose_tokenizer(corpus_path, preset.vocab_size, requested, start ? &*start : nullptr);
    const int vocab_size = resolved_vocab_size(kind, preset.vocab_size);
    if (!resume) prefix = checkpoint_prefix(corpus_path, preset, kind);
    TrainingData data = is_prepared(corpus_path, vocab_size, kind)
                            ? map_prepared(corpus_path, vocab_size, preset.seq_length, kind)
                            : encode_in_memory(corpus_path, vocab_size, preset.seq_length, kind);
    const Tokenizer& tokenizer = *data.tokenizer;
    if (start) check_tokenizer_matches(*start, tokenizer, start_path);

    utils::print_section("Initializing Model");
    const training::TrainingConfig config =
        make_config(preset, tokenizer.vocab_size(), prefix, request.save_every, request.steps);

    const Stopwatch init_timer;
    GPTModel model =
        start ? std::move(*start)
              : GPTModel(config.vocab_size, config.d_model, config.num_layers, config.num_heads,
                         config.max_len, config.dropout, preset.arch());
    const long long init_ms = start ? load_ms : init_timer.ms();

    if (model.getVocabSize() != config.vocab_size || model.getDModel() != config.d_model
        || model.getNumLayers() != config.num_layers || model.getNumHeads() != config.num_heads
        || model.getArch() != preset.arch()) {
        throw std::runtime_error("Checkpoint architecture does not match preset '"
                                 + std::string(preset.name) + "'");
    }
    // Every checkpoint of this run records its tokenizer.
    model.setTokenizerFingerprint(tokenizer.identity());

    size_t total_params = 0;
    for (const auto& p : model.getAllParameters()) total_params += p->getData().numel();

    std::cout << "Model initialized (" << init_ms << "ms)" << std::endl;
    std::cout << "Parameters: " << std::fixed << std::setprecision(1)
              << (static_cast<double>(total_params) / 1e6) << "M" << std::defaultfloat << std::endl;

    set_dropout_seed(seeds.loader);
    DataLoader loader(data.train, config.batch_size, true, seeds.loader);
    DataLoader val_loader(data.val, config.batch_size, false);

    std::cout << "Dataset: " << data.train->size() << " train / " << data.val->size()
              << " val sequences\n"
              << std::endl;

    training::Trainer trainer(config, model, loader, &val_loader);
    if (resume && !trainer.load_resume_state()) {
        throw std::runtime_error("Failed to load resume state (" + prefix + "_resume_state.bin)");
    }

    // An interrupted run (SIGINT/SIGTERM) has saved its resume pair; it
    // exits 0 like a finished one. train_supervised.sh relies on that and
    // tells the two apart by whether <prefix>_final.bin exists.
    if (!trainer.train()) {
        std::cout << "\nResume with: ./build/grad "
                  << (request.via_train_fast
                          ? "train-fast " + corpus_path
                          : "train " + corpus_path + " " + std::string(preset.name))
                  << " resume"
                  << (request.seed != kDefaultSeed ? " --seed " + std::to_string(request.seed) : "")
                  << (request.tokenizer
                          ? std::string(" --tokenizer ") + tokenizer_kind_flag(*request.tokenizer)
                          : "")
                  << "\n"
                  << std::endl;
        return 0;
    }

    generate_samples(model, tokenizer, sample_prompts(corpus_path, tokenizer, *data.val));

    std::cout << "\nTraining Complete!\n" << std::endl;
    return 0;
}

// Presets `grad train` accepts: all but "fast", which is train-fast's.
std::string train_preset_names() {
    std::string names;
    for (const Preset& preset : presets()) {
        if (preset.name == "fast") continue;
        if (!names.empty()) names += ", ";
        names += preset.name;
    }
    return names;
}

constexpr const char* kSeedHelp =
    "run seed for weight init, window sampling and dropout; pass the same seed to resume";

constexpr const char* kTokenizerHelp =
    "cl100k (GPT-4) or o200k (GPT-4o); by default the one a resumed or warm-start checkpoint "
    "records, else cl100k for a new run";

constexpr const char* kInitHelp =
    "'resume' continues an interrupted run from its resume pair; a checkpoint path "
    "warm-starts from those weights with a fresh optimizer and schedule";

constexpr const char* kSaveEveryHelp =
    "write the resume pair every N steps (0 = only at eval/checkpoint intervals and on "
    "interruption); Ctrl-C always saves the current step";

constexpr const char* kStepsHelp =
    "total optimizer steps (overrides the preset; 0 = the preset's value); tokens seen = "
    "steps * batch_size * grad_accum * seq_length";

}  // namespace

int run_train(const Invocation& invocation) {
    std::string corpus = kDefaultCorpus;
    std::string preset_name = "small";
    std::string init;
    std::uint32_t seed = kDefaultSeed;
    int save_every = 0;
    int steps = 0;
    std::optional<std::string> tokenizer;
    std::optional<std::string> device;

    Command cmd(invocation.usage_name(), std::string(invocation.summary));
    cmd.describe(
        "Uses the corpus's prepared .bin token files when they exist (see prepare), "
        "else encodes it in memory. Ctrl-C, or SIGTERM, stops at the next step and "
        "saves <prefix>_resume_model.bin and _resume_state.bin, which are also "
        "refreshed at every eval interval and every --save-every steps.");
    cmd.optional("corpus", corpus, "plain-text corpus");
    cmd.optional("preset", preset_name, "one of " + train_preset_names() + "; see grad presets");
    cmd.optional("init", init, kInitHelp).metavar("CKPT|resume");
    cmd.option("--seed", seed, kSeedHelp);
    cmd.option("--save-every", save_every, kSaveEveryHelp).at_least(1).metavar("N");
    cmd.option("--steps", steps, kStepsHelp).at_least(1).metavar("N");
    add_tokenizer_option(cmd, tokenizer, kTokenizerHelp);
    add_device_option(cmd, device);
    if (cmd.parse(invocation.args) == ParseResult::HelpShown) return 0;

    const Preset* preset = find_preset(preset_name);
    if (!preset || preset->name == "fast") {
        throw UsageError("unknown preset '" + preset_name + "' (available: " + train_preset_names()
                         + ")");
    }
    const std::optional<TokenizerKind> kind = parse_tokenizer_flag(tokenizer);
    apply_device(device);
    ensure_output_dir();
    return train({.preset = *preset,
                  .corpus_path = corpus,
                  .init = init,
                  .seed = seed,
                  .tokenizer = kind,
                  .save_every = save_every,
                  .steps = steps,
                  .via_train_fast = false});
}

int run_train_fast(const Invocation& invocation) {
    std::string corpus = kDefaultCorpus;
    std::string init;
    std::uint32_t seed = kDefaultSeed;
    int save_every = 0;
    int steps = 0;
    std::optional<std::string> tokenizer;
    std::optional<std::string> device;

    Command cmd(invocation.usage_name(), std::string(invocation.summary));
    cmd.describe(
        "Runs train with the 'fast' preset: a 2-layer model for 50 steps, about a minute. "
        "Checkpoints are prefixed <corpus>_fast so they never overwrite a real run.");
    cmd.optional("corpus", corpus, "plain-text corpus");
    cmd.optional("init", init, kInitHelp).metavar("CKPT|resume");
    cmd.option("--seed", seed, kSeedHelp);
    cmd.option("--save-every", save_every, kSaveEveryHelp).at_least(1).metavar("N");
    cmd.option("--steps", steps, kStepsHelp).at_least(1).metavar("N");
    add_tokenizer_option(cmd, tokenizer, kTokenizerHelp);
    add_device_option(cmd, device);
    if (cmd.parse(invocation.args) == ParseResult::HelpShown) return 0;

    const std::optional<TokenizerKind> kind = parse_tokenizer_flag(tokenizer);
    apply_device(device);
    ensure_output_dir();
    return train({.preset = *find_preset("fast"),
                  .corpus_path = corpus,
                  .init = init,
                  .seed = seed,
                  .tokenizer = kind,
                  .save_every = save_every,
                  .steps = steps,
                  .via_train_fast = true});
}

}  // namespace grad::cli
