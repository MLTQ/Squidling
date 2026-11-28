#include "token_decoder.h"

#include <QFile>

#include <array>
#include <cctype>
#include <unordered_map>

namespace {

// Exact inverse of HuggingFace/GPT-2 ByteLevel bytes_to_unicode().
std::unordered_map<char32_t, std::uint8_t> buildByteLevelInverse() {
    std::unordered_map<char32_t, std::uint8_t> inv;
    inv.reserve(256);
    std::array<bool, 256> direct{};
    auto mark = [&](int lo, int hi) {
        for (int b = lo; b <= hi; ++b) {
            direct[static_cast<std::size_t>(b)] = true;
            inv[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
        }
    };
    mark(33, 126);
    mark(161, 172);
    mark(174, 255);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!direct[static_cast<std::size_t>(b)]) {
            inv[static_cast<char32_t>(256 + n)] = static_cast<std::uint8_t>(b);
            ++n;
        }
    }
    return inv;
}

inline void appendUtf8(std::string &out, char32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline int hexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool parseHex4(const std::string &s, std::size_t pos, std::uint16_t &out) {
    if (pos + 4 > s.size()) return false;
    std::uint16_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const int h = hexVal(s[pos + static_cast<std::size_t>(i)]);
        if (h < 0) return false;
        v = static_cast<std::uint16_t>((v << 4) | h);
    }
    out = v;
    return true;
}

inline void skipWs(const std::string &s, std::size_t &p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

bool parseJsonString(const std::string &s, std::size_t &p, std::string &out) {
    skipWs(s, p);
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        const char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            const char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint16_t u1 = 0;
                    if (!parseHex4(s, p, u1)) return false;
                    p += 4;
                    char32_t cp = u1;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                        std::uint16_t u2 = 0;
                        if (parseHex4(s, p + 2, u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            p += 6;
                            cp = 0x10000u + ((char32_t(u1 - 0xD800u) << 10) | char32_t(u2 - 0xDC00u));
                        }
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parseJsonInt(const std::string &s, std::size_t &p, int &out) {
    skipWs(s, p);
    if (p >= s.size()) return false;
    bool neg = false;
    if (s[p] == '-') {
        neg = true;
        ++p;
    }
    if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) return false;
    int v = 0;
    while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
        v = v * 10 + (s[p++] - '0');
    }
    out = neg ? -v : v;
    return true;
}

std::string decodeByteLevelString(const std::string &utf8Token,
                                  const std::unordered_map<char32_t, std::uint8_t> &inv) {
    std::string raw;
    raw.reserve(utf8Token.size());
    std::size_t i = 0;
    while (i < utf8Token.size()) {
        const auto c0 = static_cast<std::uint8_t>(utf8Token[i]);
        char32_t cp = 0;
        std::size_t len = 1;
        if ((c0 & 0x80u) == 0) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < utf8Token.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<std::uint8_t>(utf8Token[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < utf8Token.size()) {
            cp = ((c0 & 0x0Fu) << 12) | ((static_cast<std::uint8_t>(utf8Token[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<std::uint8_t>(utf8Token[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < utf8Token.size()) {
            cp = ((c0 & 0x07u) << 18) | ((static_cast<std::uint8_t>(utf8Token[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<std::uint8_t>(utf8Token[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<std::uint8_t>(utf8Token[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            raw.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        auto it = inv.find(cp);
        if (it != inv.end()) {
            raw.push_back(static_cast<char>(it->second));
        } else {
            raw.append(utf8Token, i, len);
        }
        i += len;
    }
    return raw;
}

// Returns the byte length of the longest complete valid UTF-8 prefix of `buf`.
std::size_t completeUtf8Prefix(const std::string &buf) {
    const std::size_t n = buf.size();
    std::size_t i = 0;
    while (i < n) {
        const auto b = static_cast<std::uint8_t>(buf[i]);
        std::size_t need = 1;
        if ((b & 0x80u) == 0) need = 1;
        else if ((b & 0xE0u) == 0xC0u) need = 2;
        else if ((b & 0xF0u) == 0xE0u) need = 3;
        else if ((b & 0xF8u) == 0xF0u) need = 4;
        else {
            // Invalid leading byte: emit it immediately so stream never stalls
            ++i;
            continue;
        }
        if (i + need > n) break;
        i += need;
    }
    return i;
}

}  // namespace

bool TokenDecoder::loadFile(const QString &path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return false;
    const QByteArray bytes = f.readAll();
    const std::string data(bytes.constData(), static_cast<std::size_t>(bytes.size()));
    const auto inv = buildByteLevelInverse();

    std::vector<std::string> toks;
    std::vector<std::uint8_t> spec;
    toks.reserve(201000);
    spec.reserve(201000);

    auto put = [&](int id, std::string val, bool isSpec) {
        if (id < 0 || id > 500000) return;
        const auto uid = static_cast<std::size_t>(id);
        if (uid >= toks.size()) {
            toks.resize(uid + 1);
            spec.resize(uid + 1, 0);
        }
        toks[uid] = std::move(val);
        spec[uid] = isSpec ? 1 : 0;
    };

    // 1. Parse `"vocab": { "token": id, ... }` inside `"model"`
    const std::size_t vKey = data.find("\"vocab\"");
    if (vKey != std::string::npos) {
        std::size_t p = data.find('{', vKey + 7);
        if (p != std::string::npos) {
            ++p;
            std::string key;
            while (p < data.size()) {
                skipWs(data, p);
                if (p >= data.size() || data[p] == '}') break;
                if (data[p] == ',') {
                    ++p;
                    continue;
                }
                if (!parseJsonString(data, p, key)) break;
                skipWs(data, p);
                if (p >= data.size() || data[p] != ':') break;
                ++p;
                int id = -1;
                if (!parseJsonInt(data, p, id)) break;
                put(id, decodeByteLevelString(key, inv), false);
            }
        }
    }

    // 2. Parse `"added_tokens": [ { "id": ..., "content": ... }, ... ]`
    const std::size_t aKey = data.find("\"added_tokens\"");
    if (aKey != std::string::npos) {
        std::size_t p = data.find('[', aKey + 14);
        if (p != std::string::npos) {
            ++p;
            std::string field, sval;
            while (p < data.size()) {
                skipWs(data, p);
                if (p >= data.size() || data[p] == ']') break;
                if (data[p] == ',') {
                    ++p;
                    continue;
                }
                if (data[p] != '{') break;
                ++p;
                int id = -1;
                std::string content;
                while (p < data.size()) {
                    skipWs(data, p);
                    if (p >= data.size() || data[p] == '}') {
                        if (p < data.size()) ++p;
                        break;
                    }
                    if (data[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (!parseJsonString(data, p, field)) break;
                    skipWs(data, p);
                    if (p >= data.size() || data[p] != ':') break;
                    ++p;
                    skipWs(data, p);
                    if (field == "id") {
                        parseJsonInt(data, p, id);
                    } else if (field == "content") {
                        parseJsonString(data, p, content);
                    } else if (p < data.size() && data[p] == '"') {
                        parseJsonString(data, p, sval);
                    } else {
                        while (p < data.size() && data[p] != ',' && data[p] != '}') ++p;
                    }
                }
                if (id >= 0 && !content.empty())
                    put(id, std::move(content), true);
            }
        }
    }

    if (toks.empty())
        return false;
    m_tokens = std::move(toks);
    m_special = std::move(spec);
    return true;
}

QString TokenDecoder::decodeToken(std::int32_t tokenId, std::string &pendingBytes, bool *isSpecial) const {
    if (isSpecial) *isSpecial = false;
    if (tokenId < 0 || static_cast<std::size_t>(tokenId) >= m_tokens.size())
        return {};
    const auto uid = static_cast<std::size_t>(tokenId);
    const std::string &tok = m_tokens[uid];
    if (m_special[uid]) {
        if (isSpecial) *isSpecial = true;
        QString out;
        if (!pendingBytes.empty()) {
            out = QString::fromUtf8(pendingBytes.data(), static_cast<qsizetype>(pendingBytes.size()));
            pendingBytes.clear();
        }
        if (tok == "<|content_thinking|>") return out + "\n[THINK] ";
        if (tok == "<|content_text|>") return out + "\n[OUT] ";
        if (tok == "<|content_invoke_tool_json|>" || tok == "<|content_invoke_tool_text|>") return out + "\n[TOOL_CALL] ";
        if (tok == "<|message_user|>") return out + "\n[USER] ";
        if (tok == "<|message_model|>") return out + "\n[MODEL] ";
        if (tok == "<|message_tool|>") return out + "\n[TOOL] ";
        if (tok == "<|content_tool_error|>") return out + "\n[TOOL_ERR] ";
        if (tok == "<|content_model_end_sampling|>" || tok == "<|end_message|>" ||
            tok == "<|endoftext|>" || tok == "<|begin_of_text|>") {
            return out;
        }
        return out;
    }

    pendingBytes.append(tok);
    const std::size_t ready = completeUtf8Prefix(pendingBytes);
    if (ready == 0)
        return {};
    QString out = QString::fromUtf8(pendingBytes.data(), static_cast<qsizetype>(ready));
    pendingBytes.erase(0, ready);
    return out;
}
