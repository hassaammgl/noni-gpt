#pragma once

// What a checkpoint records about the tokenizer its embedding rows belong
// to. Kept apart from tokenizer.h so gpt_model.h can carry it without
// pulling in the tokenizers.

#include <cstdint>
#include <string>

namespace grad {

// Tokenizer families. The values are stored in checkpoints and tokenizer
// fingerprints: never renumber them. This build keeps only the two official
// tiktoken encodings; the v1/v2 kinds were removed.
enum class TokenizerKind : std::uint32_t {
    TiktokenCl100k = 3,  // OpenAI cl100k_base, loaded from the official vocabulary
    TiktokenO200k = 4,   // OpenAI o200k_base, loaded from the official vocabulary
};

// "cl100k" / "o200k", as --tokenizer spells them.
[[nodiscard]] const char* tokenizer_kind_flag(TokenizerKind kind);

struct TokenizerFingerprint {
    TokenizerKind kind = TokenizerKind::TiktokenCl100k;
    std::uint64_t hash = 0;

    friend bool operator==(const TokenizerFingerprint&, const TokenizerFingerprint&) = default;
};

// "cl100k:0123456789abcdef", for messages.
[[nodiscard]] std::string to_string(const TokenizerFingerprint& fingerprint);

}  // namespace grad
