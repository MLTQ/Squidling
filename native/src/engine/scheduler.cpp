#include "engine/scheduler.h"

#include "engine/log.h"

#include <cxxabi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <span>
#include <typeinfo>
#include <utility>

namespace ingine::engine {
namespace {

// uuid.uuid4().hex: 32 random hex digits.
std::string random_hex32() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (uint64_t(std::random_device{}()) << 32)};
  char buf[33];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng()));
  return buf;
}

std::string type_name(const std::exception& e) {
  int status = 0;
  char* name = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
  std::string out = status == 0 && name ? name : typeid(e).name();
  std::free(name);
  return out;
}

}  // namespace

Job::Job(std::vector<int32_t> prompt_ids_, int max_new_tokens_, model::Sampling sampling_,
         std::vector<model::PromptImage> images_, bool auto_load_, bool unload_after_,
         std::vector<model::PromptPatch> patches_)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_)),
      images(std::move(images_)),
      patches(std::move(patches_)),
      max_new_tokens(max_new_tokens_),
      sampling(sampling_),
      auto_load(auto_load_),
      unload_after(unload_after_),
      t_submit(Clock::now()) {}

std::optional<Clock::time_point> Job::t_start() const {
  std::lock_guard lock(mutex_);
  return t_start_;
}

JobBatch Job::take(Clock::duration timeout) {
  std::unique_lock lock(mutex_);
  cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_ || end_; });
  JobBatch batch;
  batch.tokens.assign(tokens_.begin(), tokens_.end());
  tokens_.clear();
  // The failure and the end are reported once, after every token pushed before them.
  batch.failure = std::exchange(failure_, std::nullopt);
  batch.end = std::exchange(end_, false);
  return batch;
}

void Job::wait_done() {
  std::unique_lock lock(mutex_);
  cv_.wait(lock, [&] { return done_; });
}

void Job::started() {
  std::lock_guard lock(mutex_);
  t_start_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return;
  {
    std::lock_guard lock(mutex_);
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  }
  cv_.notify_all();
}

void Job::fail(std::string message) {
  {
    std::lock_guard lock(mutex_);
    failure_ = std::move(message);
  }
  cv_.notify_all();
}

void Job::finish() {
  {
    std::lock_guard lock(mutex_);
    end_ = true;
    done_ = true;
  }
  cv_.notify_all();
}

Scheduler::Scheduler(model::Generator& generator, std::vector<int32_t> stop_ids, int max_queue)
    : generator_(generator),
      stop_list_(std::move(stop_ids)),
      stop_ids_(stop_list_.begin(), stop_list_.end()),
      max_queue_(max_queue),
      state_(generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded),
      thread_([this] { loop(); }) {}

Scheduler::~Scheduler() { close(); }

void Scheduler::complete_control(ControlOp& op, ControlResult result) {
  {
    std::lock_guard lock(op.mu);
    op.result = std::move(result);
    op.done = true;
  }
  op.cv.notify_all();
}

int Scheduler::waiting_jobs_locked() const {
  int n = 0;
  for (const auto& item : queue_) {
    if (std::holds_alternative<std::shared_ptr<Job>>(item)) ++n;
  }
  return n;
}

bool Scheduler::projected_loaded_locked() const {
  bool loaded = (state_ == ModelState::Loaded || state_ == ModelState::Loading);
  if (active_ && active_->unload_after) loaded = false;
  for (const auto& item : queue_) {
    if (const auto* j = std::get_if<std::shared_ptr<Job>>(&item)) {
      if ((*j)->auto_load) loaded = true;
      if ((*j)->unload_after) loaded = false;
    } else {
      const auto& op = std::get<std::shared_ptr<ControlOp>>(item);
      if (op->kind == ControlOp::Kind::Load) loaded = true;
      else if (op->kind == ControlOp::Kind::Unload) loaded = false;
    }
  }
  return loaded;
}

SubmitStatus Scheduler::submit_checked(std::shared_ptr<Job> job) {
  {
    std::lock_guard lock(mutex_);
    if (closed_ || waiting_jobs_locked() + (active_ != nullptr) > max_queue_) return SubmitStatus::Busy;
    if (!job->auto_load && !projected_loaded_locked()) return SubmitStatus::Unloaded;
    queue_.push_back(std::move(job));
  }
  cv_.notify_all();
  return SubmitStatus::Accepted;
}

bool Scheduler::submit(std::shared_ptr<Job> job) { return submit_checked(std::move(job)) == SubmitStatus::Accepted; }

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
  job->cancel();
  std::lock_guard lock(mutex_);
  for (auto it = queue_.begin(); it != queue_.end(); ++it) {
    if (const auto* j = std::get_if<std::shared_ptr<Job>>(&*it); j && *j == job) {
      queue_.erase(it);
      break;
    }
  }
}

ControlResult Scheduler::load() {
  auto op = std::make_shared<ControlOp>();
  op->kind = ControlOp::Kind::Load;
  {
    std::lock_guard lock(mutex_);
    if (closed_) return ControlResult{false, false, false, 0.0, "server shutting down"};
    if (state_ == ModelState::Loaded && queue_.empty() && (!active_ || !active_->unload_after)) {
      return ControlResult{true, true, true, 0.0, ""};
    }
    queue_.push_back(op);
  }
  cv_.notify_all();
  std::unique_lock op_lock(op->mu);
  op->cv.wait(op_lock, [&] { return op->done; });
  return op->result;
}

ControlResult Scheduler::unload(bool force) {
  auto op = std::make_shared<ControlOp>();
  op->kind = ControlOp::Kind::Unload;
  op->force = force;
  {
    std::lock_guard lock(mutex_);
    if (closed_) return ControlResult{false, false, false, 0.0, "server shutting down"};
    if (state_ == ModelState::Unloaded && queue_.empty() && !active_) {
      return ControlResult{true, false, true, 0.0, ""};
    }
    if (force) {
      std::deque<QueueItem> kept;
      for (auto& item : queue_) {
        if (auto* j = std::get_if<std::shared_ptr<Job>>(&item)) {
          (*j)->cancel();
          (*j)->fail("model unloaded");
          (*j)->finish();
        } else {
          auto& cop = std::get<std::shared_ptr<ControlOp>>(item);
          if (cop->kind == ControlOp::Kind::Load) {
            complete_control(*cop, ControlResult{false, false, false, 0.0, "cancelled by force unload"});
          } else {
            kept.push_back(std::move(item));
          }
        }
      }
      queue_ = std::move(kept);
      if (active_) active_->cancel();
    }
    queue_.push_back(op);
  }
  cv_.notify_all();
  std::unique_lock op_lock(op->mu);
  op->cv.wait(op_lock, [&] { return op->done; });
  return op->result;
}

SchedulerStats Scheduler::stats() const {
  std::lock_guard lock(mutex_);
  return {waiting_jobs_locked(), active_ != nullptr, max_queue_, state_};
}

bool Scheduler::run_exclusive(std::function<void()> fn) {
  auto op = std::make_shared<ControlOp>();
  op->kind = ControlOp::Kind::Custom;
  op->task = std::move(fn);
  {
    std::lock_guard lock(mutex_);
    if (closed_) return false;
    queue_.push_back(op);
  }
  cv_.notify_all();
  std::unique_lock op_lock(op->mu);
  op->cv.wait(op_lock, [&] { return op->done; });
  return op->result.ok;
}

void Scheduler::close() {
  {
    std::lock_guard lock(mutex_);
    closed_ = true;
    for (auto& item : queue_) {
      if (auto* j = std::get_if<std::shared_ptr<Job>>(&item)) {
        (*j)->cancel();
        (*j)->fail("server shutting down");
        (*j)->finish();
      } else {
        auto& cop = std::get<std::shared_ptr<ControlOp>>(item);
        complete_control(*cop, ControlResult{false, false, false, 0.0, "server shutting down"});
      }
    }
    queue_.clear();
    if (active_) active_->cancel();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Scheduler::loop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !queue_.empty() || closed_; });
      if (closed_) return;
      item = std::move(queue_.front());
      queue_.pop_front();
      if (auto* j = std::get_if<std::shared_ptr<Job>>(&item)) active_ = *j;
    }
    if (auto* j = std::get_if<std::shared_ptr<Job>>(&item)) {
      run(**j);
      (*j)->finish();
      std::lock_guard lock(mutex_);
      active_ = nullptr;
    } else {
      run_control(*std::get<std::shared_ptr<ControlOp>>(item));
    }
  }
}

void Scheduler::run_control(ControlOp& op) {
  if (op.kind == ControlOp::Kind::Custom) {
    try {
      if (op.task) op.task();
      complete_control(op, ControlResult{true, generator_.is_loaded(), false, 0.0, ""});
    } catch (const std::exception& e) {
      complete_control(op, ControlResult{false, generator_.is_loaded(), false, 0.0, e.what()});
    } catch (...) {
      complete_control(op, ControlResult{false, generator_.is_loaded(), false, 0.0, "unknown exception"});
    }
    return;
  }
  if (op.kind == ControlOp::Kind::Load) {
    if (generator_.is_loaded()) {
      {
        std::lock_guard lock(mutex_);
        state_ = ModelState::Loaded;
      }
      complete_control(op, ControlResult{true, true, true, 0.0, ""});
      return;
    }
    {
      std::lock_guard lock(mutex_);
      state_ = ModelState::Loading;
    }
    const auto t0 = Clock::now();
    try {
      generator_.load();
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      server_log().info("model loaded in {:.1f} ms", ms);
      {
        std::lock_guard lock(mutex_);
        state_ = ModelState::Loaded;
      }
      complete_control(op, ControlResult{true, true, false, ms, ""});
    } catch (const std::exception& e) {
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      const std::string err = type_name(e) + ": " + e.what();
      server_log().error("model load failed: {}", err);
      {
        std::lock_guard lock(mutex_);
        state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
      }
      complete_control(op, ControlResult{false, generator_.is_loaded(), false, ms, err});
    } catch (...) {
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      server_log().error("model load failed: unknown exception");
      {
        std::lock_guard lock(mutex_);
        state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
      }
      complete_control(op, ControlResult{false, generator_.is_loaded(), false, ms, "unknown exception"});
    }
    return;
  }

  // Unload
  if (!generator_.is_loaded()) {
    {
      std::lock_guard lock(mutex_);
      state_ = ModelState::Unloaded;
    }
    complete_control(op, ControlResult{true, false, true, 0.0, ""});
    return;
  }
  {
    std::lock_guard lock(mutex_);
    state_ = ModelState::Unloading;
  }
  const auto t0 = Clock::now();
  try {
    generator_.unload();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    server_log().info("model unloaded in {:.1f} ms", ms);
    {
      std::lock_guard lock(mutex_);
      state_ = ModelState::Unloaded;
    }
    complete_control(op, ControlResult{true, false, false, ms, ""});
  } catch (const std::exception& e) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const std::string err = type_name(e) + ": " + e.what();
    server_log().error("model unload failed: {}", err);
    {
      std::lock_guard lock(mutex_);
      state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
    }
    complete_control(op, ControlResult{false, generator_.is_loaded(), false, ms, err});
  } catch (...) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    server_log().error("model unload failed: unknown exception");
    {
      std::lock_guard lock(mutex_);
      state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
    }
    complete_control(op, ControlResult{false, generator_.is_loaded(), false, ms, "unknown exception"});
  }
}

void Scheduler::run(Job& job) {
  if (job.cancelled()) return;
  job.started();
  if (!generator_.is_loaded()) {
    if (!job.auto_load) {
      job.fail("model is unloaded; POST /v1/load or pass \"load\": true");
      return;
    }
    {
      std::lock_guard lock(mutex_);
      state_ = ModelState::Loading;
    }
    const auto t0 = Clock::now();
    try {
      generator_.load();
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      server_log().info("{}: model loaded in {:.1f} ms (auto-load)", job.id, ms);
      std::lock_guard lock(mutex_);
      state_ = ModelState::Loaded;
    } catch (const std::exception& e) {
      const std::string err = "model load failed: " + type_name(e) + ": " + e.what();
      server_log().error("{}: {}", job.id, err);
      {
        std::lock_guard lock(mutex_);
        state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
      }
      job.fail(err);
      return;
    } catch (...) {
      server_log().error("{}: model load failed: unknown exception", job.id);
      {
        std::lock_guard lock(mutex_);
        state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
      }
      job.fail("model load failed: unknown exception");
      return;
    }
  }
  int n = 0;
  std::vector<int32_t> out;
  const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
    out.clear();
    bool more = true;
    for (int32_t tok : tokens) {
      if (job.cancelled()) {
        more = false;
        break;
      }
      out.push_back(tok);
      ++n;
      if (stop_ids_.contains(tok) || n >= job.max_new_tokens || job.cancelled()) {
        more = false;
        break;
      }
    }
    job.push(out);
    return more;
  };
  try {
    const model::GenerateStats st = generator_.generate(model::Prompt{job.prompt_ids, job.images, job.patches},
                                                        job.max_new_tokens, job.sampling, stop_list_, on_tokens);
    // prefix reuse of the prompt: the path, the tokens reused and prefilled, the prefill time
    server_log().info("{}: reuse={} reused={} prefilled={} prefill={:.3f}s", job.id, model::to_string(st.reuse),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.prefill_seconds);
    if (!job.images.empty()) {  // images: all of the prompt, those the vision tower encoded now, its time
      server_log().info("{}: images={} image_tokens={} encoded={} vit={:.3f}s", job.id, job.images.size(),
                        st.image_tokens, st.images_encoded, st.vision_seconds);
    }
  } catch (const std::exception& e) {  // report to the client instead of killing the worker
    server_log().error("generator failed: {}: {}", type_name(e), e.what());
    job.fail("generation failed: " + type_name(e) + ": " + e.what());
  } catch (...) {
    server_log().error("generator failed: unknown exception");
    job.fail("generation failed: unknown exception");
  }

  if (job.unload_after) {
    bool should_unload = false;
    {
      std::lock_guard lock(mutex_);
      if (!closed_ && generator_.is_loaded()) {
        state_ = ModelState::Unloading;
        should_unload = true;
      }
    }
    if (should_unload) {
      const auto t0 = Clock::now();
      try {
        generator_.unload();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        server_log().info("{}: model unloaded in {:.1f} ms (post-request)", job.id, ms);
      } catch (const std::exception& e) {
        server_log().error("{}: post-request unload failed: {}: {}", job.id, type_name(e), e.what());
      } catch (...) {
        server_log().error("{}: post-request unload failed: unknown exception", job.id);
      }
      std::lock_guard lock(mutex_);
      state_ = generator_.is_loaded() ? ModelState::Loaded : ModelState::Unloaded;
    }
  }
}

}  // namespace ingine::engine
