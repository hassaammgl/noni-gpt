#pragma once

// Tiktoken: OpenAI's byte-level BPE encodings, loaded from an official
// `.tiktoken` vocabulary file (the format tiktoken's `load_tiktoken_bpe`
// reads: one base64-encoded token and its rank per line).
//
// Two encodings are supported:
//   cl100k_base  GPT-4 / GPT-3.5  (100,277 ids incl. specials)
//   o200k_base   GPT-4o, latest   (200,019 ids incl. specials)
//
// Encoding text with a Tiktoken whose vocabulary is the official file is
// byte-for-byte identical to tiktoken's `Encoding.encode` for that encoding:
// same pre-tokenization regex, same rank-priority BPE, same special-token
// ids (see tiktoken.cpp for the pattern and the pinned Unicode version).
// Unlike a merge-order vocabulary, ids are the ranks from the file; they are
// not assigned in merge order, and decode is a plain id -> bytes table
// lookup.
//
// `prepare` copies a loaded vocabulary into the corpus's tokenizer file (a
// GTKT file), so later `train`/`generate`/`eval` runs need neither the
// official file nor a download.

#include "grad/tokenizer/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace grad {

// The official encodings. The values are stored in GTKT files and in
// checkpoints (through TokenizerKind); never renumber them.
enum class TiktokenEncoding : std::uint32_t {
    Cl100kBase = 1,
    O200kBase = 2,
};

// "cl100k_base" / "o200k_base".
[[nodiscard]] const char* tiktoken_encoding_name(TiktokenEncoding encoding);
// "cl100k" / "o200k", as --tokenizer spells them.
[[nodiscard]] const char* tiktoken_encoding_flag(TiktokenEncoding encoding);
[[nodiscard]] std::optional<TiktokenEncoding> parse_tiktoken_encoding(std::string_view flag);

namespace tiktoken_detail {

// Heterogeneous hashing so the BPE loop can look tokens up with a
// string_view into the pre-token, without allocating a std::string per
// candidate pair.
struct SvHash {
    using is_transparent = void;
    [[nodiscard]] std::size_t operator()(std::string_view s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct SvEq {
    using is_transparent = void;
    [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

}  // namespace tiktoken_detail

// The TokenizerKind a Tiktoken is reported as.
[[nodiscard]] TokenizerKind tiktoken_kind(TiktokenEncoding encoding);
// Whether kind names one of the tiktoken encodings.
[[nodiscard]] bool is_tiktoken_kind(TokenizerKind kind);

// n_vocab: mergeable tokens plus specials. Independent of any corpus.
[[nodiscard]] int tiktoken_vocab_size(TiktokenEncoding encoding);

// The file name of an official vocabulary ("cl100k_base.tiktoken").
[[nodiscard]] const char* tiktoken_vocab_filename(TiktokenEncoding encoding);

// Where the official vocabulary would be found (GRAD_TIKTOKEN_CL100K/_O200K,
// GRAD_TIKTOKEN_DIR, data/tiktoken, or the working directory), or empty if it
// is not installed. Does not parse the file.
[[nodiscard]] std::optional<std::string> tiktoken_vocab_path(TiktokenEncoding encoding);
[[nodiscard]] bool tiktoken_vocab_available(TiktokenEncoding encoding);

class Tiktoken final : public Tokenizer {
public:
    static constexpr std::string_view kFileMagic = "GTKT";
    static constexpr std::uint32_t kFileVersion = 1;

    // Parses an official .tiktoken file. Throws std::runtime_error on a
    // missing, truncated, malformed or inconsistent file.
    [[nodiscard]] static Tiktoken load_official(TiktokenEncoding encoding,
                                                const std::string& vocab_path);

    // Looks for the official file in GRAD_TIKTOKEN_CL100K / _O200K (full
    // path), then GRAD_TIKTOKEN_DIR, data/tiktoken and the working
    // directory. Throws with the download URL when it is nowhere.
    [[nodiscard]] static Tiktoken load_default(TiktokenEncoding encoding);

    // Reads a native GTKT file (see save()).
    [[nodiscard]] static Tiktoken load(const std::string& path);

    [[nodiscard]] TiktokenEncoding encoding() const noexcept { return encoding_; }
    [[nodiscard]] TokenizerKind kind() const override { return tiktoken_kind(encoding_); }

    // Recognizes special tokens in the text (like the Python tiktoken API
    // with allowed_special).
    [[nodiscard]] std::vector<int> encode(std::string_view text) const override;
    // Encodes everything, including special-token text, as ordinary bytes.
    [[nodiscard]] std::vector<int> encode_ordinary(std::string_view text) const;

    [[nodiscard]] std::string decode(std::span<const int> ids) const override;
    [[nodiscard]] int vocab_size() const override { return static_cast<int>(token_bytes_.size()); }
    [[nodiscard]] std::optional<int> eos_id() const override { return special_id("<|endoftext|>"); }
    [[nodiscard]] std::optional<int> special_id(std::string_view token) const override;
    [[nodiscard]] std::uint64_t fingerprint() const override { return fingerprint_; }
    void save(const std::string& path) const override;

    // The bytes id decodes to, or an empty string for an unused id in the
    // vocabulary's gaps. Throws std::out_of_range outside the vocabulary.
    [[nodiscard]] const std::string& token_bytes(int id) const;
    // Special tokens, in id order.
    [[nodiscard]] const std::vector<std::pair<std::string, int>>& specials() const {
        return specials_;
    }

private:
    Tiktoken(
        TiktokenEncoding encoding,
        std::unordered_map<std::string, int, tiktoken_detail::SvHash, tiktoken_detail::SvEq> ranks,
        std::unordered_map<std::string, int, tiktoken_detail::SvHash, tiktoken_detail::SvEq>
            special_ranks);

    void rebuild();
    void encode_ordinary_into(std::string_view text, std::vector<int>& out) const;
    void encode_piece(std::string_view piece, std::vector<int>& out) const;

    TiktokenEncoding encoding_;
    std::unordered_map<std::string, int, tiktoken_detail::SvHash, tiktoken_detail::SvEq>
        ranks_;  // token bytes -> id
    std::unordered_map<std::string, int, tiktoken_detail::SvHash, tiktoken_detail::SvEq>
        special_ranks_;
    std::vector<std::string> token_bytes_;               // id -> bytes (empty for unused ids)
    std::vector<std::pair<std::string, int>> specials_;  // (text, id), id order
    std::uint64_t fingerprint_ = 0;
};

}  // namespace grad
