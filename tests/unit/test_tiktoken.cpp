// Tiktoken tests.
//
//   test_tiktoken        always: a synthetic GTKT vocabulary checks the
//                        rank-priority BPE, special tokens, the file format
//                        and the fingerprint. If the official vocabularies
//                        are present (GRAD_TIKTOKEN_DIR, data/tiktoken, or
//                        the working directory), also checks encode()
//                        against ids recorded from tiktoken 0.14 for
//                        cl100k_base and o200k_base.
//
// The parity vectors below were produced with:
//   tiktoken.get_encoding(name).encode(text, allowed_special="all",
//                                     disallowed_special=())

#include "grad/tokenizer/tiktoken.h"
#include "grad/tokenizer/tokenizer.h"

#include "../test_util.h"

#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using grad::Tiktoken;
using grad::TiktokenEncoding;
using grad::TokenizerKind;

namespace {

void put_u32(std::string& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xFFu));
    }
}

// A small GTKT file: all 256 single bytes, the merges "ab" and "abc", and
// one special token.
std::string synthetic_gtkt() {
    struct Entry {
        std::uint32_t id;
        std::string bytes;
        std::uint32_t special;
    };
    std::vector<Entry> entries;
    for (int byte = 0; byte < 256; byte++) {
        entries.push_back(
            {static_cast<std::uint32_t>(byte), std::string(1, static_cast<char>(byte)), 0});
    }
    entries.push_back({256, "ab", 0});
    entries.push_back({257, "abc", 0});
    entries.push_back({258, "<|endoftext|>", 1});

    std::string out = "GTKT";
    put_u32(out, Tiktoken::kFileVersion);
    put_u32(out, static_cast<std::uint32_t>(TiktokenEncoding::Cl100kBase));
    put_u32(out, static_cast<std::uint32_t>(entries.size()));
    for (const Entry& entry : entries) {
        put_u32(out, entry.id);
        put_u32(out, static_cast<std::uint32_t>(entry.bytes.size()));
        out += entry.bytes;
        put_u32(out, entry.special);
    }
    return out;
}

std::string locate_vocab(TiktokenEncoding encoding) {
    std::vector<std::string> directories;
    if (const char* dir = std::getenv("GRAD_TIKTOKEN_DIR"); dir != nullptr && dir[0] != '\0') {
        directories.emplace_back(dir);
    }
#ifdef GRAD_SOURCE_DIR
    directories.emplace_back(std::string(GRAD_SOURCE_DIR) + "/data/tiktoken");
#endif
    directories.emplace_back("data/tiktoken");
    directories.emplace_back(".");
    for (const std::string& directory : directories) {
        std::string path = directory;
        if (!path.empty() && path.back() != '/') path.push_back('/');
        path += grad::tiktoken_vocab_filename(encoding);
        if (std::ifstream(path).good()) return path;
    }
    return {};
}

void test_synthetic(const std::filesystem::path& dir) {
    const std::filesystem::path path = dir / "synthetic.gtkt";
    {
        const std::string bytes = synthetic_gtkt();
        std::ofstream file(path, std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    const Tiktoken tokenizer = Tiktoken::load(path.string());
    CHECK(tokenizer.kind() == TokenizerKind::TiktokenCl100k);
    CHECK(tokenizer.encoding() == TiktokenEncoding::Cl100kBase);
    CHECK(tokenizer.vocab_size() == 259);
    CHECK(tokenizer.eos_id() == std::optional<int>(258));
    CHECK(tokenizer.special_id("<|endoftext|>") == std::optional<int>(258));
    CHECK(!tokenizer.special_id("<|nope|>").has_value());

    // Rank-priority BPE: "ab" beats "bc" (absent) and "abc" beats "ab"+"c".
    CHECK(tokenizer.encode("a") == std::vector<int>({97}));
    CHECK(tokenizer.encode("ab") == std::vector<int>({256}));
    CHECK(tokenizer.encode("abc") == std::vector<int>({257}));
    CHECK(tokenizer.encode("abcd") == std::vector<int>({257, 100}));

    // Specials are recognized by encode() and ignored by encode_ordinary().
    CHECK(tokenizer.encode("<|endoftext|>") == std::vector<int>({258}));
    CHECK(tokenizer.encode("a<|endoftext|>b") == std::vector<int>({97, 258, 98}));
    CHECK(tokenizer.encode_ordinary("<|endoftext|>").size() > 1);

    // decode is a plain id -> bytes lookup.
    const std::vector<int> ids = tokenizer.encode("abc abc");
    CHECK(tokenizer.decode(ids) == "abc abc");

    // save/load round trip preserves identity.
    const std::filesystem::path again = dir / "synthetic_again.gtkt";
    tokenizer.save(again.string());
    const Tiktoken reloaded = Tiktoken::load(again.string());
    CHECK(reloaded.fingerprint() == tokenizer.fingerprint());
    CHECK(reloaded.identity() == tokenizer.identity());
    CHECK(reloaded.encode("abcd") == std::vector<int>({257, 100}));
}

void test_official_parity(TiktokenEncoding encoding, const std::string& vocab_path) {
    if (vocab_path.empty()) {
        std::cout << "note: " << grad::tiktoken_encoding_name(encoding)
                  << " vocabulary not found; skipping parity vectors" << std::endl;
        return;
    }
    const Tiktoken tokenizer = Tiktoken::load_official(encoding, vocab_path);
    CHECK(tokenizer.vocab_size() == grad::tiktoken_vocab_size(encoding));

    struct Case {
        const char* text;
        std::vector<int> ids;
    };

    static const std::vector<Case> cl100k = {
        {"hello", {15339}},
        {"Hello, world!", {9906, 11, 1917, 0}},
        {"Once upon a time", {12805, 5304, 264, 892}},
        {"don't", {15357, 956}},
        {"DON'T", {85741, 17773}},
        {"123456", {4513, 10961}},
        {"  leading", {220, 6522}},
        {"a\nb", {64, 198, 65}},
        {"café", {936, 59958}},
        {"日本語", {9080, 22656, 45918, 252}},
        {"😀😁", {76460, 222, 76460, 223}},
        {" <|endoftext|> ", {220, 100257, 220}},
        {"'s", {596}},
        {"  \n\t ", {2355, 3762}},
        {"(w", {3706}},
        {"MiXeD", {42987, 55, 68, 35}},
        {"  ", {256}},
        {"\n\n", {271}},
        {"a  b", {64, 220, 293}},
        {"http://x.y/z", {1277, 1129, 87, 2441, 32182}},
    };
    static const std::vector<Case> o200k = {
        {"hello", {24912}},
        {"Hello, world!", {13225, 11, 2375, 0}},
        {"Once upon a time", {18049, 7557, 261, 1058}},
        {"don't", {91418}},
        {"DON'T", {134882, 51532}},
        {"123456", {7633, 19354}},
        {"  leading", {220, 8117}},
        {"a\nb", {64, 198, 65}},
        {"café", {66, 103112}},
        {"日本語", {9048, 40909}},
        {"😀😁", {84083, 156437}},
        {" <|endoftext|> ", {220, 199999, 220}},
        {"'s", {885}},
        {"  \n\t ", {4066, 7758}},
        {"(w", {7420}},
        {"MiXeD", {28716, 148218, 35}},
        {"  ", {256}},
        {"\n\n", {279}},
        {"a  b", {64, 220, 287}},
        {"http://x.y/z", {2903, 1684, 87, 4486, 61176}},
    };

    const std::vector<Case>& cases = encoding == TiktokenEncoding::Cl100kBase ? cl100k : o200k;
    for (const Case& item : cases) {
        const std::vector<int> got = tokenizer.encode(item.text);
        CHECK(got == item.ids);
        if (got != item.ids) {
            std::cerr << "  input " << item.text << " ->";
            for (const int id : got) std::cerr << " " << id;
            std::cerr << " (expected";
            for (const int id : item.ids) std::cerr << " " << id;
            std::cerr << ")" << std::endl;
        }
        CHECK(tokenizer.decode(got) == item.text);
    }

    // Ids between the last mergeable rank and a special token are unused in
    // the official files. A model can still sample one, so decoding it must
    // yield nothing rather than throw.
    const int hole = encoding == TiktokenEncoding::Cl100kBase ? 100256 : 199998;
    CHECK(tokenizer.decode(std::vector<int>{hole}).empty());
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "grad_test_tiktoken";
    std::filesystem::create_directories(dir);

    test_synthetic(dir);
    test_official_parity(TiktokenEncoding::Cl100kBase, locate_vocab(TiktokenEncoding::Cl100kBase));
    test_official_parity(TiktokenEncoding::O200kBase, locate_vocab(TiktokenEncoding::O200kBase));

    std::filesystem::remove_all(dir);
    return test_util::exit_code();
}
