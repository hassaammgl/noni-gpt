#include "grad/tokenizer/tokenizer.h"

#include "grad/tokenizer/tiktoken.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace grad {

const char* tokenizer_kind_flag(TokenizerKind kind) {
    switch (kind) {
        case TokenizerKind::TiktokenCl100k:
            return "cl100k";
        case TokenizerKind::TiktokenO200k:
            return "o200k";
    }
    return "unknown";
}

std::string to_string(const TokenizerFingerprint& fingerprint) {
    std::array<char, 17> hex{};
    std::snprintf(hex.data(), hex.size(), "%016llx",
                  static_cast<unsigned long long>(fingerprint.hash));
    return std::string(tokenizer_kind_flag(fingerprint.kind)) + ":" + hex.data();
}

TokenizerKind detect_tokenizer_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open tokenizer file: " + path);
    std::array<char, 4> magic{};
    file.read(magic.data(), magic.size());
    if (file.gcount() != 4 || std::string_view(magic.data(), 4) != Tiktoken::kFileMagic) {
        throw std::runtime_error("Tokenizer file " + path
                                 + " is not a GTKT file; the v1/v2 tokenizers were removed, so "
                                   "re-run `noni prepare --tokenizer cl100k|o200k`");
    }
    std::array<unsigned char, 8> header{};
    file.read(reinterpret_cast<char*>(header.data()), header.size());
    if (file.gcount() != 8) {
        throw std::runtime_error("Tokenizer file " + path + ": truncated GTKT header");
    }
    const std::uint32_t encoding = static_cast<std::uint32_t>(header[4])
                                   | (static_cast<std::uint32_t>(header[5]) << 8)
                                   | (static_cast<std::uint32_t>(header[6]) << 16)
                                   | (static_cast<std::uint32_t>(header[7]) << 24);
    if (encoding == static_cast<std::uint32_t>(TiktokenEncoding::Cl100kBase)) {
        return TokenizerKind::TiktokenCl100k;
    }
    if (encoding == static_cast<std::uint32_t>(TiktokenEncoding::O200kBase)) {
        return TokenizerKind::TiktokenO200k;
    }
    throw std::runtime_error("Tokenizer file " + path + ": unknown Tiktoken encoding");
}

std::unique_ptr<Tokenizer> load_tokenizer(const std::string& path) {
    return std::make_unique<Tiktoken>(Tiktoken::load(path));
}

}  // namespace grad
