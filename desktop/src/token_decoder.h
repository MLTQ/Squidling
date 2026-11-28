#pragma once

#include <QString>

#include <cstdint>
#include <string>
#include <vector>

// Fast zero-dependency ByteLevel BPE token decoder for Inkling-2-Mini tokenizer.json.
// Scans only `added_tokens` and `model.vocab` (~15ms load) so live ITAP/ITOK token IDs
// render directly to clean UTF-8 text without blocking the Qt UI thread.
class TokenDecoder {
public:
    bool loadFile(const QString &path);
    bool isLoaded() const { return !m_tokens.empty(); }
    std::size_t vocabSize() const { return m_tokens.size(); }

    // Decodes a single token ID into display text, carrying partial multi-byte UTF-8 sequences in `pendingBytes`.
    QString decodeToken(std::int32_t tokenId, std::string &pendingBytes, bool *isSpecial = nullptr) const;

private:
    std::vector<std::string> m_tokens;
    std::vector<std::uint8_t> m_special;
};
