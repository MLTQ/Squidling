// Request scheduler (mirror of engine/ingine/server.py Scheduler/Job): one worker thread runs jobs strictly one at
// a time in FIFO order from a bounded waiting list. The worker only pulls token ids from Generator::generate and
// pushes them to the job's output; detokenisation, parsing and HTTP writes happen on the request thread, so the
// decode loop never waits on the client. Cancellation (client gone, stop string, shutdown) is checked between
// the tokens the generator emits.
#pragma once

#include "ingine/generator.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <variant>
#include <vector>

namespace ingine::engine {

using Clock = std::chrono::steady_clock;

// Output drained from a job: token ids in order, then a failure message and/or the end of generation.
struct JobBatch {
  std::vector<int32_t> tokens;
  std::optional<std::string> failure;
  bool end = false;
  bool empty() const { return tokens.empty() && !failure && !end; }
};

class Job {
 public:
  Job(std::vector<int32_t> prompt_ids, int max_new_tokens, model::Sampling sampling,
      std::vector<model::PromptImage> images = {}, bool auto_load = false, bool unload_after = false,
      std::vector<model::PromptPatch> patches = {});

  const std::string id;  // "chatcmpl-" + 32 hex digits
  const std::vector<int32_t> prompt_ids;
  const std::vector<model::PromptImage> images;   // the prompt's images, by position (see model::Prompt)
  const std::vector<model::PromptPatch> patches;  // mid-layer latent bus injections, by position
  const int max_new_tokens;
  const model::Sampling sampling;
  const bool auto_load;
  const bool unload_after;
  const Clock::time_point t_submit;

  void cancel() { cancel_.store(true, std::memory_order_release); }
  bool cancelled() const { return cancel_.load(std::memory_order_acquire); }
  std::optional<Clock::time_point> t_start() const;

  // Waits up to `timeout` for output, then returns everything available (empty on timeout).
  JobBatch take(Clock::duration timeout);
  // Blocks until the scheduler worker has finished running this job (including any post-request unload).
  void wait_done();

 private:
  friend class Scheduler;
  void started();
  void push(const std::vector<int32_t>& tokens);
  void fail(std::string message);
  void finish();

  std::atomic<bool> cancel_{false};
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<int32_t> tokens_;
  std::optional<std::string> failure_;
  bool end_ = false;
  bool done_ = false;
  std::optional<Clock::time_point> t_start_;
};

enum class ModelState {
  Loaded,
  Unloaded,
  Loading,
  Unloading,
};

inline const char* to_string(ModelState s) {
  switch (s) {
    case ModelState::Loaded: return "loaded";
    case ModelState::Unloaded: return "unloaded";
    case ModelState::Loading: return "loading";
    case ModelState::Unloading: return "unloading";
  }
  return "unknown";
}

struct SchedulerStats {
  int waiting = 0;
  bool running = false;
  int max_queue = 0;
  ModelState state = ModelState::Loaded;
};

enum class SubmitStatus {
  Accepted,
  Busy,
  Unloaded,
};

struct ControlResult {
  bool ok = false;
  bool loaded = false;
  bool already = false;
  double duration_ms = 0.0;
  std::string error;
};

class Scheduler {
 public:
  Scheduler(model::Generator& generator, std::vector<int32_t> stop_ids, int max_queue);
  ~Scheduler();
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  // Submits a job; distinguishes queue-full/closed (Busy) from model-unloaded (Unloaded).
  SubmitStatus submit_checked(std::shared_ptr<Job> job);
  // False when closed, unloaded (without auto_load), or when max_queue jobs already wait.
  bool submit(std::shared_ptr<Job> job);
  // Cancels the job and drops it from the waiting list if it has not started.
  void withdraw(const std::shared_ptr<Job>& job);
  // Loads the model onto the GPU on the scheduler worker (idempotent; blocks until ready).
  ControlResult load();
  // Evicts the model from the GPU on the scheduler worker (idempotent; force cancels active/queued jobs).
  ControlResult unload(bool force = false);
  // Executes an arbitrary callback exclusively on the scheduler worker thread (serialized with jobs & load/unload).
  bool run_exclusive(std::function<void()> fn);
  SchedulerStats stats() const;
  model::Generator& generator() { return generator_; }
  const model::Generator& generator() const { return generator_; }
  // Fails waiting jobs ("server shutting down"), cancels the running one and joins the worker.
  void close();

 private:
  struct ControlOp {
    enum class Kind { Load, Unload, Custom } kind;
    bool force = false;
    std::function<void()> task;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    ControlResult result;
  };
  using QueueItem = std::variant<std::shared_ptr<Job>, std::shared_ptr<ControlOp>>;

  static void complete_control(ControlOp& op, ControlResult result);
  int waiting_jobs_locked() const;
  bool projected_loaded_locked() const;
  void loop();
  void run(Job& job);
  void run_control(ControlOp& op);

  model::Generator& generator_;
  const std::vector<int32_t> stop_list_;
  const std::unordered_set<int32_t> stop_ids_;
  const int max_queue_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<QueueItem> queue_;
  std::shared_ptr<Job> active_;
  ModelState state_ = ModelState::Loaded;
  bool closed_ = false;
  std::thread thread_;
};

}  // namespace ingine::engine
