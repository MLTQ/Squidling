// Canned-output generator (mirror of engine/ingine/server.py FakeGenerator) for tests and `ingine-serve --fake`.
#pragma once

#include "ingine/generator.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace ingine::text {
class Tokenizer;
}

namespace ingine::engine {

// Replays canned token ids, honouring max_new_tokens, stop_ids and cancellation. responder(prompt_ids) returns
// the full output as token ids or as text (encoded with added tokens recognised); the default echoes the last
// user message as thinking + answer, or as a tool call when it reads `call NAME {json args}`. calls() records
// every request and how it ended.
class FakeGenerator final : public model::Generator {
 public:
  using Output = std::variant<std::vector<int32_t>, std::string>;
  using Responder = std::function<Output(std::span<const int32_t>)>;

  struct Call {
    std::vector<int32_t> prompt_ids;
    int max_new_tokens = 0;
    model::Sampling sampling;
    int images = 0, image_tokens = 0;  // of the prompt
    int yielded = 0;
    bool cancelled = false;
    bool done = false;
  };

  explicit FakeGenerator(const text::Tokenizer& tokenizer, std::string model_id = "Inkling-2-Mini-fake",
                         int max_model_len = 1 << 20, Responder responder = {}, double token_delay = 0.0,
                         bool start_unloaded = false);

  std::string model_id() const override { return model_id_; }
  int max_model_len() const override { return max_model_len_; }
  model::GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens,
                                const model::Sampling& sampling, std::span<const int32_t> stop_ids,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return generate(model::Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  // Images are recorded, not looked at (their tokens are negative ids, which echo() skips).
  model::GenerateStats generate(const model::Prompt& prompt, int max_new_tokens, const model::Sampling& sampling,
                                std::span<const int32_t> stop_ids,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens) override;
  bool supports_images() const override { return true; }
  bool supports_bus() const override { return true; }
  model::BusCaptureResult capture_bus(const model::BusCaptureRequest& req) override;
  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }
  void load() override;
  void unload() override;

  // Test hooks & counters for load/unload lifecycle tests.
  void set_load_hook(std::function<void()> hook);
  void set_unload_hook(std::function<void()> hook);
  int load_count() const;
  int unload_count() const;

  std::string echo(std::span<const int32_t> prompt_ids) const;
  std::vector<Call> calls() const;

 private:
  const text::Tokenizer& tokenizer_;
  std::string model_id_;
  int max_model_len_;
  Responder responder_;
  double token_delay_;
  std::atomic<bool> loaded_{true};
  mutable std::mutex mutex_;
  std::function<void()> load_hook_;
  std::function<void()> unload_hook_;
  int load_count_ = 0;
  int unload_count_ = 0;
  std::vector<Call> calls_;
};

}  // namespace ingine::engine
