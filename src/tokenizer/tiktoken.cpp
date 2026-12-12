// Tiktoken encodings: official `.tiktoken` vocabularies, tiktoken's
// pre-tokenization patterns, rank-priority BPE, and a native GTKT cache
// format. See tiktoken.h.
//
// Exactness notes:
//   - The pre-tokenizers below are hand-written matchers for the patterns
//     tiktoken 0.14 pins for cl100k_base and o200k_base (see kCl100kPattern
//     and kO200kPattern). Possessive quantifiers in the cl100k pattern are
//     deterministic leftmost alternatives here, so they need no backtracking
//     machinery.
//   - Unicode classes come from unicode_tables.h, generated from Unicode
//     16.0.0 (the version tiktoken's regex data is on). Their version is
//     part of the tokenizer fingerprint through kPreTokenizerVersion.
//   - The BPE is tiktoken's: from the bytes of a pre-token, repeatedly merge
//     the adjacent pair whose concatenation has the smallest rank.

#include "grad/tokenizer/tiktoken.h"

#include "grad/tokenizer/tokenizer.h"
#include "grad/utils/env.h"
#include "unicode_tables.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "byte_io.h"

namespace grad {

namespace {

using tiktoken_detail::SvEq;
using tiktoken_detail::SvHash;
using RankMap = std::unordered_map<std::string, int, SvHash, SvEq>;

// Any change to the pre-tokenizers or the Unicode tables must bump this;
// it is hashed into the tokenizer fingerprint so a stale token file cannot
// silently pair with a different split.
constexpr std::uint32_t kPreTokenizerVersion = 1;

// ---------------------------------------------------------------------
// Unicode decoding and classes
// ---------------------------------------------------------------------

bool is_continuation(unsigned char b) {
    return (b & 0xC0) == 0x80;
}

// White_Space property: ASCII's \t \n \v \f \r and space, plus the Unicode
// code points Python's `regex` \s covers. 0x1C-0x1F are intentionally not
// White_Space (tiktoken's regex excludes them).
bool is_white_space(std::uint32_t cp) {
    if (cp < 0x80) {
        return cp == 0x09 || (cp >= 0x0A && cp <= 0x0D) || cp == 0x20;
    }
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A)
           || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

template <std::size_t N>
bool in_ranges(const unicode::CodepointRange (&ranges)[N], std::uint32_t cp) {
    const auto it = std::lower_bound(
        std::begin(ranges), std::end(ranges), cp,
        [](const unicode::CodepointRange& r, std::uint32_t value) { return r.hi < value; });
    return it != std::end(ranges) && it->lo <= cp;
}

bool is_letter(std::uint32_t cp) {
    return in_ranges(unicode::kLetterRanges, cp);
}
bool is_number(std::uint32_t cp) {
    return in_ranges(unicode::kNumberRanges, cp);
}
bool is_mark(std::uint32_t cp) {
    return in_ranges(unicode::kMarkRanges, cp);
}

// \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}: the o200k pattern's first word class.
bool is_upperish(std::uint32_t cp) {
    return in_ranges(unicode::kUpperRanges, cp) || in_ranges(unicode::kTitleRanges, cp)
           || in_ranges(unicode::kModifierLetterRanges, cp)
           || in_ranges(unicode::kOtherLetterRanges, cp) || is_mark(cp);
}

// \p{Ll}\p{Lm}\p{Lo}\p{M}: the o200k pattern's second word class.
bool is_lowerish(std::uint32_t cp) {
    return in_ranges(unicode::kLowerRanges, cp) || in_ranges(unicode::kModifierLetterRanges, cp)
           || in_ranges(unicode::kOtherLetterRanges, cp) || is_mark(cp);
}

bool is_newline(std::uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

// [^\s\p{L}\p{N}]: punctuation, symbols and other non-space non-alnum.
bool is_punct(std::uint32_t cp) {
    return !is_white_space(cp) && !is_letter(cp) && !is_number(cp);
}

// [^\r\n\p{L}\p{N}]: the optional leading character of a word.
bool is_prefix(std::uint32_t cp) {
    return !is_newline(cp) && !is_letter(cp) && !is_number(cp);
}

struct Codepoint {
    std::uint32_t value;
    std::size_t length;
};

// Strict RFC 3629; an invalid byte decodes as itself with length 1 (class
// Other), matching tiktoken's byte-level handling.
Codepoint decode_cp(std::string_view text, std::size_t pos) {
    const auto byte = [&](std::size_t k) { return static_cast<unsigned char>(text[pos + k]); };
    const unsigned char b0 = byte(0);
    if (b0 < 0x80) return {b0, 1};

    std::size_t length = 0;
    unsigned char lo = 0x80;
    unsigned char hi = 0xBF;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        length = 2;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
        length = 3;
        if (b0 == 0xE0) lo = 0xA0;
        if (b0 == 0xED) hi = 0x9F;
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
        length = 4;
        if (b0 == 0xF0) lo = 0x90;
        if (b0 == 0xF4) hi = 0x8F;
    } else {
        return {b0, 1};
    }
    if (text.size() - pos < length) return {b0, 1};
    const unsigned char b1 = byte(1);
    if (b1 < lo || b1 > hi) return {b0, 1};
    std::uint32_t cp = b0 & (0xFFu >> (length + 1));
    cp = (cp << 6) | (b1 & 0x3Fu);
    for (std::size_t k = 2; k < length; k++) {
        const unsigned char b = byte(k);
        if (!is_continuation(b)) return {b0, 1};
        cp = (cp << 6) | (b & 0x3Fu);
    }
    return {cp, length};
}

// ---------------------------------------------------------------------
// Pre-tokenizers
// ---------------------------------------------------------------------

// cl100k_base (tiktoken 0.14):
//   '(?i:[sdmt]|ll|ve|re)
//   |[^\r\n\p{L}\p{N}]?+\p{L}++
//   |\p{N}{1,3}+
//   | ?[^\s\p{L}\p{N}]++[\r\n]*+
//   |\s++$
//   |\s*[\r\n]
//   |\s+(?!\S)
//   |\s
std::size_t next_cl100k(std::string_view text, std::size_t pos) {
    const std::size_t n = text.size();
    const Codepoint c = decode_cp(text, pos);

    // 1. Case-insensitive contraction suffix.
    if (c.value == '\'' && pos + 1 < n) {
        const auto lower = [](char ch) { return static_cast<char>(ch | 0x20); };
        const char a = lower(text[pos + 1]);
        if (a == 's' || a == 't' || a == 'd' || a == 'm') return pos + 2;
        if (pos + 2 < n) {
            const char b = lower(text[pos + 2]);
            if ((a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e')) {
                return pos + 3;
            }
        }
    }

    // 2. Optional non-newline/non-alnum character, then a letter run.
    {
        std::size_t letters = 0;
        bool matched = false;
        if (is_letter(c.value)) {
            letters = pos;
            matched = true;
        } else if (is_prefix(c.value)) {
            const std::size_t after = pos + c.length;
            if (after < n && is_letter(decode_cp(text, after).value)) {
                letters = after;
                matched = true;
            }
        }
        if (matched) {
            std::size_t end = letters;
            while (end < n) {
                const Codepoint d = decode_cp(text, end);
                if (!is_letter(d.value)) break;
                end += d.length;
            }
            return end;
        }
    }

    // 3. One to three digits, greedy.
    if (is_number(c.value)) {
        std::size_t end = pos;
        int count = 0;
        while (end < n && count < 3) {
            const Codepoint d = decode_cp(text, end);
            if (!is_number(d.value)) break;
            end += d.length;
            count++;
        }
        return end;
    }

    // 4. Optional space, a punctuation run, then trailing newlines.
    {
        std::size_t start = 0;
        bool matched = false;
        if (c.value == ' ' && pos + 1 < n) {
            if (is_punct(decode_cp(text, pos + 1).value)) {
                start = pos + 1;
                matched = true;
            }
        } else if (is_punct(c.value)) {
            start = pos;
            matched = true;
        }
        if (matched) {
            std::size_t end = start;
            while (end < n) {
                const Codepoint d = decode_cp(text, end);
                if (!is_punct(d.value)) break;
                end += d.length;
            }
            while (end < n && (text[end] == '\r' || text[end] == '\n')) end++;
            return end;
        }
    }

    // 5. A whitespace run to the end of the text.
    {
        std::size_t end = pos;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_white_space(d.value)) break;
            end += d.length;
        }
        if (end == n) return n;
    }

    // 6. A whitespace run through its last newline.
    {
        std::size_t end = pos;
        std::size_t last_newline = 0;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_white_space(d.value)) break;
            if (is_newline(d.value)) last_newline = end + d.length;
            end += d.length;
        }
        if (last_newline != 0) return last_newline;
    }

    // 7. A whitespace run followed by non-whitespace: leave its last code
    //    point for the next token. A single whitespace character cannot, so
    //    the final alternative takes it.
    if (is_white_space(c.value)) {
        std::size_t end = pos;
        std::size_t last = pos;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_white_space(d.value)) break;
            last = end;
            end += d.length;
        }
        if (end == n) return n;
        if (last == pos) return pos + c.length;
        return last;
    }

    // 8. Any single whitespace character.
    return pos + c.length;
}

// Case-insensitive contraction suffix of tiktoken's o200k pattern; returns
// the end after it, or pos when there is none.
std::size_t maybe_contraction(std::string_view text, std::size_t pos) {
    const std::size_t n = text.size();
    if (pos >= n || text[pos] != '\'') return pos;
    if (pos + 1 < n) {
        const auto lower = [](char ch) { return static_cast<char>(ch | 0x20); };
        const char a = lower(text[pos + 1]);
        if (a == 's' || a == 't' || a == 'd' || a == 'm') return pos + 2;
        if (pos + 2 < n) {
            const char b = lower(text[pos + 2]);
            if ((a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e')) {
                return pos + 3;
            }
        }
    }
    return pos;
}

// o200k_base word starting exactly at `start` (no optional prefix):
//   [upper/mark]* [lower/mark]+   (first_form)
//   [upper/mark]+ [lower/mark]*   (otherwise)
// followed by an optional contraction. Returns the end, or 0 on no match.
std::size_t match_o200k_word_at(std::string_view text, std::size_t start, bool first_form) {
    const std::size_t n = text.size();
    if (start >= n) return 0;

    if (first_form) {
        // Greedy [upper/mark]*, then [lower/mark]+. Both classes share the
        // modifier-letter, other-letter and mark code points, so backtrack
        // the first run one code point at a time until the second matches.
        std::vector<std::size_t> boundaries;
        boundaries.push_back(start);
        std::size_t end = start;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_upperish(d.value)) break;
            end += d.length;
            boundaries.push_back(end);
        }
        for (std::size_t t = boundaries.size(); t-- > 0;) {
            std::size_t second = boundaries[t];
            std::size_t consumed = 0;
            while (second < n) {
                const Codepoint d = decode_cp(text, second);
                if (!is_lowerish(d.value)) break;
                second += d.length;
                consumed++;
            }
            if (consumed != 0) return maybe_contraction(text, second);
        }
        return 0;
    }

    // [upper/mark]+ then [lower/mark]*.
    std::size_t end = start;
    std::size_t first = 0;
    while (end < n) {
        const Codepoint d = decode_cp(text, end);
        if (!is_upperish(d.value)) break;
        end += d.length;
        first++;
    }
    if (first == 0) return 0;
    while (end < n) {
        const Codepoint d = decode_cp(text, end);
        if (!is_lowerish(d.value)) break;
        end += d.length;
    }
    return maybe_contraction(text, end);
}

// The pattern's optional `[^\r\n\p{L}\p{N}]?` prefix is greedy but can
// match empty. A combining mark is both a valid prefix and a valid word
// start, so when consuming it as a prefix leaves no word, retry without.
std::size_t match_o200k_word(std::string_view text, std::size_t pos, bool first_form) {
    const Codepoint c = decode_cp(text, pos);
    if (is_prefix(c.value)) {
        if (const std::size_t with = match_o200k_word_at(text, pos + c.length, first_form);
            with != 0) {
            return with;
        }
    }
    return match_o200k_word_at(text, pos, first_form);
}

// o200k_base (tiktoken 0.14):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   |\p{N}{1,3}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
std::size_t next_o200k(std::string_view text, std::size_t pos) {
    const std::size_t n = text.size();
    const Codepoint c = decode_cp(text, pos);

    if (const std::size_t end = match_o200k_word(text, pos, true); end != 0) return end;
    if (const std::size_t end = match_o200k_word(text, pos, false); end != 0) return end;

    if (is_number(c.value)) {
        std::size_t end = pos;
        int count = 0;
        while (end < n && count < 3) {
            const Codepoint d = decode_cp(text, end);
            if (!is_number(d.value)) break;
            end += d.length;
            count++;
        }
        return end;
    }

    {
        std::size_t start = 0;
        bool matched = false;
        if (c.value == ' ' && pos + 1 < n) {
            if (is_punct(decode_cp(text, pos + 1).value)) {
                start = pos + 1;
                matched = true;
            }
        } else if (is_punct(c.value)) {
            start = pos;
            matched = true;
        }
        if (matched) {
            std::size_t end = start;
            while (end < n) {
                const Codepoint d = decode_cp(text, end);
                if (!is_punct(d.value)) break;
                end += d.length;
            }
            while (end < n && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) end++;
            return end;
        }
    }

    // \s*[\r\n]+: through the last newline of the leading whitespace run.
    {
        std::size_t end = pos;
        std::size_t last_newline = 0;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_white_space(d.value)) break;
            if (is_newline(d.value)) last_newline = end + d.length;
            end += d.length;
        }
        if (last_newline != 0) return last_newline;
    }

    // \s+(?!\S)
    if (is_white_space(c.value)) {
        std::size_t end = pos;
        std::size_t last = pos;
        while (end < n) {
            const Codepoint d = decode_cp(text, end);
            if (!is_white_space(d.value)) break;
            last = end;
            end += d.length;
        }
        if (end == n) return n;
        if (last == pos) return pos + c.length;
        return last;
    }

    return pos + c.length;
}

std::size_t next_boundary(TiktokenEncoding encoding, std::string_view text, std::size_t pos) {
    return encoding == TiktokenEncoding::Cl100kBase ? next_cl100k(text, pos)
                                                    : next_o200k(text, pos);
}

// ---------------------------------------------------------------------
// Base64 (the .tiktoken vocabulary's token encoding)
// ---------------------------------------------------------------------

std::string base64_decode(std::string_view in, const std::string& path) {
    auto value = [](char ch) -> int {
        if (ch >= 'A' && ch <= 'Z') return ch - 'A';
        if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9') return ch - '0' + 52;
        if (ch == '+') return 62;
        if (ch == '/') return 63;
        return -1;
    };
    std::string out;
    out.reserve(in.size() * 3 / 4);
    std::uint32_t buffer = 0;
    int bits = 0;
    for (const char ch : in) {
        if (ch == '=') break;
        const int v = value(ch);
        if (v < 0) {
            throw std::runtime_error("Tiktoken vocabulary " + path
                                     + ": invalid base64 in a token field");
        }
        buffer = (buffer << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buffer >> bits) & 0xFFu));
        }
    }
    return out;
}

// ---------------------------------------------------------------------
// Encodings
// ---------------------------------------------------------------------

struct Special {
    const char* text;
    int id;
};

std::span<const Special> specials_for(TiktokenEncoding encoding) {
    static constexpr Special kCl100k[] = {
        {"<|endoftext|>", 100257},  {"<|fim_prefix|>", 100258},  {"<|fim_middle|>", 100259},
        {"<|fim_suffix|>", 100260}, {"<|endofprompt|>", 100276},
    };
    static constexpr Special kO200k[] = {
        {"<|endoftext|>", 199999},
        {"<|endofprompt|>", 200018},
    };
    return encoding == TiktokenEncoding::Cl100kBase ? std::span<const Special>(kCl100k)
                                                    : std::span<const Special>(kO200k);
}

const char* download_url(TiktokenEncoding encoding) {
    return encoding == TiktokenEncoding::Cl100kBase
               ? "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
               : "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken";
}

bool file_exists(const std::string& path) {
    return std::ifstream(path).good();
}

}  // namespace

// ---------------------------------------------------------------------
// Public encoding metadata
// ---------------------------------------------------------------------

const char* tiktoken_encoding_name(TiktokenEncoding encoding) {
    switch (encoding) {
        case TiktokenEncoding::Cl100kBase:
            return "cl100k_base";
        case TiktokenEncoding::O200kBase:
            return "o200k_base";
    }
    return "unknown";
}

const char* tiktoken_encoding_flag(TiktokenEncoding encoding) {
    switch (encoding) {
        case TiktokenEncoding::Cl100kBase:
            return "cl100k";
        case TiktokenEncoding::O200kBase:
            return "o200k";
    }
    return "unknown";
}

std::optional<TiktokenEncoding> parse_tiktoken_encoding(std::string_view flag) {
    if (flag == "cl100k" || flag == "cl100k_base") return TiktokenEncoding::Cl100kBase;
    if (flag == "o200k" || flag == "o200k_base") return TiktokenEncoding::O200kBase;
    return std::nullopt;
}

TokenizerKind tiktoken_kind(TiktokenEncoding encoding) {
    return encoding == TiktokenEncoding::Cl100kBase ? TokenizerKind::TiktokenCl100k
                                                    : TokenizerKind::TiktokenO200k;
}

bool is_tiktoken_kind(TokenizerKind kind) {
    return kind == TokenizerKind::TiktokenCl100k || kind == TokenizerKind::TiktokenO200k;
}

int tiktoken_vocab_size(TiktokenEncoding encoding) {
    switch (encoding) {
        case TiktokenEncoding::Cl100kBase:
            return 100277;
        case TiktokenEncoding::O200kBase:
            return 200019;
    }
    return 0;
}

const char* tiktoken_vocab_filename(TiktokenEncoding encoding) {
    return encoding == TiktokenEncoding::Cl100kBase ? "cl100k_base.tiktoken"
                                                    : "o200k_base.tiktoken";
}

// ---------------------------------------------------------------------
// Load / save
// ---------------------------------------------------------------------

Tiktoken::Tiktoken(TiktokenEncoding encoding, RankMap ranks, RankMap special_ranks)
    : encoding_(encoding), ranks_(std::move(ranks)), special_ranks_(std::move(special_ranks)) {
    rebuild();
}

Tiktoken Tiktoken::load_official(TiktokenEncoding encoding, const std::string& vocab_path) {
    std::ifstream file(vocab_path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Tiktoken vocabulary not found: " + vocab_path);
    }

    RankMap ranks;
    ranks.reserve(1u << 17);
    std::string line;
    long long line_number = 0;
    while (std::getline(file, line)) {
        line_number++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::size_t space = line.rfind(' ');
        if (space == std::string::npos) {
            throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": line "
                                     + std::to_string(line_number) + " has no rank");
        }
        const std::string_view b64(line.data(), space);
        const std::string_view rank_text(line.data() + space + 1, line.size() - space - 1);
        long long rank = 0;
        if (rank_text.empty()) {
            throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": line "
                                     + std::to_string(line_number) + " has an empty rank");
        }
        for (const char ch : rank_text) {
            if (ch < '0' || ch > '9') {
                throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": line "
                                         + std::to_string(line_number) + " has a non-numeric rank");
            }
            rank = rank * 10 + (ch - '0');
            if (rank > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": rank too large");
            }
        }
        std::string bytes = base64_decode(b64, vocab_path);
        if (bytes.empty()) {
            throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": line "
                                     + std::to_string(line_number) + " decodes to an empty token");
        }
        auto [it, inserted] = ranks.emplace(std::move(bytes), static_cast<int>(rank));
        if (!inserted) {
            throw std::runtime_error("Tiktoken vocabulary " + vocab_path
                                     + ": duplicate token bytes at line "
                                     + std::to_string(line_number));
        }
    }
    if (ranks.empty()) {
        throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": no tokens");
    }

    RankMap special_ranks;
    for (const Special& special : specials_for(encoding)) {
        special_ranks.emplace(special.text, special.id);
    }
    Tiktoken tokenizer(encoding, std::move(ranks), std::move(special_ranks));
    if (tokenizer.vocab_size() != tiktoken_vocab_size(encoding)) {
        throw std::runtime_error("Tiktoken vocabulary " + vocab_path + ": expected "
                                 + std::to_string(tiktoken_vocab_size(encoding)) + " ids for "
                                 + tiktoken_encoding_name(encoding) + ", found "
                                 + std::to_string(tokenizer.vocab_size())
                                 + "; is this the right file?");
    }
    return tokenizer;
}

std::optional<std::string> tiktoken_vocab_path(TiktokenEncoding encoding) {
    const char* override_path = encoding == TiktokenEncoding::Cl100kBase
                                    ? env::lookup("GRAD_TIKTOKEN_CL100K", "")
                                    : env::lookup("GRAD_TIKTOKEN_O200K", "");
    if (override_path != nullptr && override_path[0] != '\0') {
        if (file_exists(override_path)) return std::string(override_path);
        return std::nullopt;
    }

    std::vector<std::string> directories;
    if (const char* dir = env::lookup("GRAD_TIKTOKEN_DIR", ""); dir != nullptr && dir[0] != '\0') {
        directories.emplace_back(dir);
    }
    directories.emplace_back("data/tiktoken");
    directories.emplace_back(".");

    const std::string filename = tiktoken_vocab_filename(encoding);
    for (const std::string& directory : directories) {
        std::string path = directory;
        if (!path.empty() && path.back() != '/') path.push_back('/');
        path += filename;
        if (file_exists(path)) return path;
    }
    return std::nullopt;
}

bool tiktoken_vocab_available(TiktokenEncoding encoding) {
    return tiktoken_vocab_path(encoding).has_value();
}

Tiktoken Tiktoken::load_default(TiktokenEncoding encoding) {
    if (const std::optional<std::string> path = tiktoken_vocab_path(encoding)) {
        return load_official(encoding, *path);
    }
    throw std::runtime_error(
        "Could not find " + std::string(tiktoken_vocab_filename(encoding)) + " for --tokenizer "
        + tiktoken_encoding_flag(encoding) + ". Download it with:\n  curl -L -o "
        + tiktoken_vocab_filename(encoding) + " " + download_url(encoding)
        + "\nand put it in data/tiktoken/, the working directory, or set GRAD_TIKTOKEN_DIR"
          " (or GRAD_TIKTOKEN_CL100K / GRAD_TIKTOKEN_O200K to a full path).");
}

Tiktoken Tiktoken::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open tokenizer file: " + path);
    std::string image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    byte_io::Reader reader(image, path);

    const std::string_view magic = reader.bytes(4, "magic");
    if (magic != kFileMagic) reader.fail("not a GTKT file");
    const std::uint32_t version = reader.u32("version");
    if (version != kFileVersion) reader.fail("unsupported version");
    const std::uint32_t encoding_value = reader.u32("encoding");
    if (encoding_value != static_cast<std::uint32_t>(TiktokenEncoding::Cl100kBase)
        && encoding_value != static_cast<std::uint32_t>(TiktokenEncoding::O200kBase)) {
        reader.fail("unknown encoding");
    }
    const auto encoding = static_cast<TiktokenEncoding>(encoding_value);
    const std::uint32_t count = reader.u32("token count");

    RankMap ranks;
    RankMap special_ranks;
    for (std::uint32_t i = 0; i < count; i++) {
        const std::uint32_t id = reader.u32("token id");
        const std::uint32_t length = reader.u32("token length");
        const std::string_view bytes = reader.bytes(length, "token bytes");
        const std::uint32_t is_special = reader.u32("token kind");
        if (id > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            reader.fail("token id too large");
        }
        auto& target = is_special != 0 ? special_ranks : ranks;
        if (!target.emplace(std::string(bytes), static_cast<int>(id)).second) {
            reader.fail("duplicate token");
        }
    }
    if (!reader.at_end()) reader.fail("trailing bytes");
    return Tiktoken(encoding, std::move(ranks), std::move(special_ranks));
}

void Tiktoken::save(const std::string& path) const {
    struct Entry {
        int id;
        bool special;
        const std::string* bytes;
    };
    std::vector<Entry> entries;
    entries.reserve(token_bytes_.size());
    std::vector<bool> special(static_cast<std::size_t>(vocab_size()), false);
    for (const auto& [text, id] : specials_) special[static_cast<std::size_t>(id)] = true;
    for (int id = 0; id < vocab_size(); id++) {
        if (!token_bytes_[static_cast<std::size_t>(id)].empty()) {
            entries.push_back({id, special[static_cast<std::size_t>(id)],
                               &token_bytes_[static_cast<std::size_t>(id)]});
        }
    }

    std::string out;
    out.reserve(static_cast<std::size_t>(vocab_size()) * 8);
    out += kFileMagic;
    byte_io::put_u32(out, kFileVersion);
    byte_io::put_u32(out, static_cast<std::uint32_t>(encoding_));
    byte_io::put_u32(out, static_cast<std::uint32_t>(entries.size()));
    for (const Entry& entry : entries) {
        byte_io::put_u32(out, static_cast<std::uint32_t>(entry.id));
        byte_io::put_u32(out, static_cast<std::uint32_t>(entry.bytes->size()));
        out += *entry.bytes;
        byte_io::put_u32(out, entry.special ? 1u : 0u);
    }

    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open tokenizer file for writing: " + path);
    file.write(out.data(), static_cast<std::streamsize>(out.size()));
    if (!file) throw std::runtime_error("Failed to write tokenizer file: " + path);
}

void Tiktoken::rebuild() {
    int max_id = -1;
    for (const auto& [bytes, id] : ranks_) max_id = std::max(max_id, id);
    for (const auto& [text, id] : special_ranks_) max_id = std::max(max_id, id);
    if (max_id < 0) throw std::runtime_error("Tiktoken: empty vocabulary");

    token_bytes_.assign(static_cast<std::size_t>(max_id) + 1, std::string());
    auto place = [&](int id, const std::string& text) {
        if (id < 0 || id >= static_cast<int>(token_bytes_.size())) {
            throw std::runtime_error("Tiktoken: token id out of range");
        }
        std::string& slot = token_bytes_[static_cast<std::size_t>(id)];
        if (!slot.empty()) throw std::runtime_error("Tiktoken: duplicate token id");
        slot = text;
    };
    for (const auto& [bytes, id] : ranks_) place(id, bytes);

    specials_.clear();
    for (const auto& [text, id] : special_ranks_) specials_.emplace_back(text, id);
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });
    for (const auto& [text, id] : specials_) place(id, text);

    // The BPE below starts from single bytes; a byte-level vocabulary must
    // have all 256. This also catches a wrong (e.g. text-only) .tiktoken.
    for (int byte = 0; byte < 256; byte++) {
        const std::string one(1, static_cast<char>(byte));
        if (ranks_.find(one) == ranks_.end()) {
            throw std::runtime_error("Tiktoken: vocabulary is missing single-byte token "
                                     + std::to_string(byte));
        }
    }

    std::vector<bool> is_special(token_bytes_.size(), false);
    for (const auto& [text, id] : specials_) is_special[static_cast<std::size_t>(id)] = true;

    byte_io::Fnv1a64 hash;
    hash.bytes(kFileMagic);
    hash.u32(kPreTokenizerVersion);
    hash.u32(static_cast<std::uint32_t>(encoding_));
    hash.u32(static_cast<std::uint32_t>(token_bytes_.size()));
    for (int id = 0; id < static_cast<int>(token_bytes_.size()); id++) {
        const std::string& bytes = token_bytes_[static_cast<std::size_t>(id)];
        if (bytes.empty()) continue;
        hash.u32(static_cast<std::uint32_t>(id));
        hash.u32(is_special[static_cast<std::size_t>(id)] ? 1u : 0u);
        hash.str(bytes);
    }
    hash.u32(static_cast<std::uint32_t>(specials_.size()));
    fingerprint_ = hash.value();
}

// ---------------------------------------------------------------------
// Encode / decode
// ---------------------------------------------------------------------

void Tiktoken::encode_piece(std::string_view piece, std::vector<int>& out) const {
    const std::size_t n = piece.size();
    if (n == 0) return;

    // tiktoken's BPE: start from the single bytes and repeatedly merge the
    // adjacent pair whose concatenation has the smallest rank. A doubly
    // linked list of part boundaries plus a min-heap of pair ranks gives
    // O(n log n); the naive "rescan every pair per merge" is quadratic and
    // stalls on a long unbroken run (a base64 blob, a 100k-char token).
    thread_local std::vector<int> prev;
    thread_local std::vector<int> next;
    thread_local std::vector<std::pair<int, std::size_t>> heap;
    prev.assign(n + 1, -1);
    next.assign(n + 1, -1);
    heap.clear();
    for (std::size_t i = 0; i <= n; i++) {
        prev[i] = i == 0 ? -1 : static_cast<int>(i - 1);
        next[i] = i == n ? -1 : static_cast<int>(i + 1);
    }

    // The rank of the pair formed by the part starting at `start` and the
    // one after it, or INT_MAX when there is no such pair in the vocabulary.
    const auto pair_rank = [&](std::size_t start) -> int {
        const int mid = next[start];
        if (mid < 0) return std::numeric_limits<int>::max();
        const int end = next[static_cast<std::size_t>(mid)];
        if (end < 0) return std::numeric_limits<int>::max();
        const auto it = ranks_.find(piece.substr(start, static_cast<std::size_t>(end) - start));
        return it == ranks_.end() ? std::numeric_limits<int>::max() : it->second;
    };
    const auto greater = [](const auto& a, const auto& b) {
        // Min-heap by (rank, start): on equal ranks the leftmost pair wins,
        // which is the order tiktoken's scan uses and is what makes runs of
        // repeated tokens (newlines, spaces) merge into the same pieces.
        return a.first != b.first ? a.first > b.first : a.second > b.second;
    };
    const auto push = [&](int rank, std::size_t start) {
        if (rank == std::numeric_limits<int>::max()) return;
        heap.emplace_back(rank, start);
        std::push_heap(heap.begin(), heap.end(), greater);
    };

    for (std::size_t i = 0; i + 2 <= n; i++) push(pair_rank(i), i);

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), greater);
        const auto [rank, start] = heap.back();
        heap.pop_back();
        if (next[start] < 0) continue;
        const int mid = next[start];
        if (next[static_cast<std::size_t>(mid)] < 0) continue;
        if (pair_rank(start) != rank) continue;  // stale heap entry

        // Merge across `mid`: link `start` directly to the boundary after it.
        const int end = next[static_cast<std::size_t>(mid)];
        next[start] = end;
        prev[static_cast<std::size_t>(end)] = static_cast<int>(start);
        // Retire the removed boundary so a stale heap entry for it can never
        // merge across a segment that no longer exists.
        next[static_cast<std::size_t>(mid)] = -1;
        prev[static_cast<std::size_t>(mid)] = -1;

        push(pair_rank(start), start);
        if (prev[start] >= 0) {
            const auto before = static_cast<std::size_t>(prev[start]);
            push(pair_rank(before), before);
        }
    }

    for (int boundary = 0; next[static_cast<std::size_t>(boundary)] >= 0;) {
        const auto start = static_cast<std::size_t>(boundary);
        const std::size_t end = static_cast<std::size_t>(next[static_cast<std::size_t>(boundary)]);
        const auto it = ranks_.find(piece.substr(start, end - start));
        if (it == ranks_.end()) {
            throw std::runtime_error("Tiktoken: internal error, part is not a token");
        }
        out.push_back(it->second);
        boundary = static_cast<int>(end);
    }
}

void Tiktoken::encode_ordinary_into(std::string_view text, std::vector<int>& out) const {
    for (std::size_t pos = 0; pos < text.size();) {
        std::size_t end = next_boundary(encoding_, text, pos);
        if (end <= pos) end = pos + 1;  // never loop; matchers always advance
        encode_piece(text.substr(pos, end - pos), out);
        pos = end;
    }
}

std::vector<int> Tiktoken::encode_ordinary(std::string_view text) const {
    std::vector<int> out;
    out.reserve(text.size() / 3 + 1);
    encode_ordinary_into(text, out);
    return out;
}

std::vector<int> Tiktoken::encode(std::string_view text) const {
    std::vector<int> out;
    if (special_ranks_.empty()) {
        out.reserve(text.size() / 3 + 1);
        encode_ordinary_into(text, out);
        return out;
    }

    std::size_t ordinary_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        // Find the earliest special token. All begin with '<', so only
        // those positions are candidates.
        std::size_t match = std::string_view::npos;
        std::size_t match_length = 0;
        int match_id = -1;
        if (text[pos] == '<') {
            for (const auto& [token, id] : specials_) {
                if (text.substr(pos, token.size()) == token && token.size() > match_length) {
                    match = pos;
                    match_length = token.size();
                    match_id = id;
                }
            }
        }
        if (match == std::string_view::npos) {
            pos++;
            continue;
        }
        encode_ordinary_into(text.substr(ordinary_start, match - ordinary_start), out);
        out.push_back(match_id);
        pos = match + match_length;
        ordinary_start = pos;
    }
    encode_ordinary_into(text.substr(ordinary_start), out);
    return out;
}

std::string Tiktoken::decode(std::span<const int> ids) const {
    std::string out;
    for (const int id : ids) {
        if (id < 0 || id >= static_cast<int>(token_bytes_.size())) {
            throw std::out_of_range("Tiktoken: unknown token id " + std::to_string(id));
        }
        // The official vocabularies leave holes between the mergeable ranks
        // and the special tokens (e.g. o200k's 199998 and 200000..200017).
        // A model can sample one of those ids; it contributes no bytes.
        out += token_bytes_[static_cast<std::size_t>(id)];
    }
    return out;
}

std::optional<int> Tiktoken::special_id(std::string_view token) const {
    const auto it = special_ranks_.find(token);
    if (it == special_ranks_.end()) return std::nullopt;
    return it->second;
}

const std::string& Tiktoken::token_bytes(int id) const {
    if (id < 0 || id >= static_cast<int>(token_bytes_.size())) {
        throw std::out_of_range("Tiktoken: unknown token id " + std::to_string(id));
    }
    return token_bytes_[static_cast<std::size_t>(id)];
}

}  // namespace grad
