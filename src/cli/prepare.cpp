// grad prepare: pre-tokenize a corpus once with one of the tiktoken
// encodings, then write 95/5 train/val token files. Training memory-maps
// them instead of re-encoding the corpus on every run.

#include "cli/args.h"
#include "commands.h"
#include "common.h"

#include "grad/data/token_file.h"
#include "grad/tokenizer/tiktoken.h"
#include "grad/utils/metrics.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace grad::cli {

namespace {

void prepare(const std::string& corpus_path, TokenizerKind kind) {
    std::cout << "\ngrad.cpp Prepare (tokenizer " << tokenizer_kind_flag(kind) << ")\n"
              << std::endl;

    utils::print_section("Tokenizing corpus");
    std::string text = read_text_file(corpus_path);
    // The tiktoken vocabularies are fixed: load the native cache if prepare
    // ran before, else the official file.
    const std::unique_ptr<Tokenizer> tokenizer =
        load_or_train_tokenizer(corpus_path, resolved_vocab_size(kind, 0), kind, {});

    std::cout << "Encoding text..." << std::flush;
    const Stopwatch timer;
    const std::vector<int> tokens = tokenizer->encode(text);
    const long long ms = timer.ms();
    std::cout << " " << tokens.size() << " tokens (" << ms << "ms, " << std::fixed
              << std::setprecision(1)
              << static_cast<double>(text.size()) / 1e3 / static_cast<double>(std::max(ms, 1LL))
              << " MB/s, "
              << static_cast<double>(text.size())
                     / static_cast<double>(std::max<size_t>(tokens.size(), 1))
              << " bytes/token)" << std::defaultfloat << std::endl;

    // Release the raw text before writing; the token ids are all that
    // remain live, and the split writes directly from ranges of them.
    text.clear();
    text.shrink_to_fit();

    const size_t split = tokens.size() * 95 / 100;
    const int vocab = tokenizer->vocab_size();
    const std::string train_bin = token_bin_path(corpus_path, vocab, "train", kind);
    const std::string val_bin = token_bin_path(corpus_path, vocab, "val", kind);
    tokenfile::write(train_bin, tokens.data(), split, vocab);
    tokenfile::write(val_bin, tokens.data() + split, tokens.size() - split, vocab);

    std::cout << "\nWrote " << train_bin << " (" << split << " tokens)"
              << "\nWrote " << val_bin << " (" << (tokens.size() - split) << " tokens)"
              << "\n\nTrain with: ./build/grad train " << corpus_path << " --tokenizer "
              << tokenizer_kind_flag(kind) << std::endl;
}

}  // namespace

int run_prepare(const Invocation& invocation) {
    std::string corpus;
    std::optional<std::string> tokenizer_flag;

    Command cmd(invocation.usage_name(), std::string(invocation.summary));
    cmd.describe(
        "Tokenizes the corpus with one of OpenAI's tiktoken encodings and writes a 95/5 "
        "train/val split that train, eval and generate memory-map instead of re-encoding "
        "the text. Everything goes to runs/ (or GRAD_OUT_DIR): runs/<stem>.cl100k.tok and "
        "runs/<stem>.cl100k.<vocab>.{train,val}.bin (or o200k). cl100k is GPT-4's encoding "
        "(100,277 ids), o200k is GPT-4o's (200,019 ids). The vocabularies are fixed and "
        "downloaded once: put cl100k_base.tiktoken / o200k_base.tiktoken in data/tiktoken, "
        "the working directory, or GRAD_TIKTOKEN_DIR (or run "
        "tools/fetch_tiktoken_vocab.sh).");
    cmd.positional("corpus", corpus, "plain-text corpus");
    add_tokenizer_option(cmd, tokenizer_flag,
                         "cl100k (GPT-4, the default) or o200k (GPT-4o); fixed vocabularies, "
                         "no training from the corpus");
    if (cmd.parse(invocation.args) == ParseResult::HelpShown) return 0;

    ensure_output_dir();
    prepare(corpus, parse_tokenizer_flag(tokenizer_flag).value_or(TokenizerKind::TiktokenCl100k));
    return 0;
}

}  // namespace grad::cli
