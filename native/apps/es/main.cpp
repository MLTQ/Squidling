// squidling-es: persistent JSON-lines GPU worker for Evolution Strategies (arXiv:2509.24372 + EGGROLL)
// RLVR self-evolution directly on Squidling's live CUDA-graphed GPU weights.
#include "ingine/generator.h"
#include "kernels/sidecar/sidecar.h"
#include "model/es_engine.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string default_model_dir() {
  if (const char* env = std::getenv("INGINE_MODEL_DIR")) return env;
  return std::string(INGINE_REPO_DIR) + "/models/Inkling-2-Mini";
}

ingine::model::EsTargetMask parse_targets(const std::string& spec) {
  ingine::model::EsTargetMask m{false, false, false, false, false};
  std::stringstream ss(spec);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok == "routers") m.routers = true;
    else if (tok == "gates") m.gates = true;
    else if (tok == "wo" || tok == "attn_wo") m.attn_wo = true;
    else if (tok == "wo_top" || tok == "attn_wo_top") m.attn_wo_top = true;
    else if (tok == "wproj" || tok == "attn_wproj") m.attn_wproj = true;
    else if (tok == "all") m = {true, true, true, false, true};
    else if (!tok.empty()) throw std::invalid_argument("unknown --es-targets item: " + tok);
  }
  if (!m.routers && !m.gates && !m.attn_wo && !m.attn_wo_top && !m.attn_wproj) {
    throw std::invalid_argument("--es-targets must enable at least one of routers,gates,wo,wo_top,wproj");
  }
  return m;
}

ingine::text::RenderedPrompt render_chat(const ingine::text::ChatFormat& fmt, const std::string& user_prompt,
                                         const std::string& system_prompt, const std::string& effort,
                                         bool enable_thinking) {
  nlohmann::ordered_json messages = nlohmann::ordered_json::array();
  if (!system_prompt.empty()) {
    messages.push_back({{"role", "system"}, {"content", system_prompt}});
  }
  messages.push_back({{"role", "user"}, {"content", user_prompt}});
  ingine::text::ChatOptions chat;
  chat.enable_thinking = enable_thinking;
  if (!effort.empty()) chat.reasoning_effort = effort;
  return fmt.render(messages, nlohmann::ordered_json(), chat);
}

void write_json_line(const nlohmann::json& j) {
  std::cout << j.dump() << '\n' << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = default_model_dir(), ablation, es_weights, experts_quant, es_targets = "routers,gates",
              es_mode_str = "eggroll";
  int max_ctx = 8192, prefill_chunk = 1024, draft_ctx = 4096, experts_fp4 = 0, es_rank = 8, loop_passes = 3;
  bool dense_fp8 = true, kv_fp8 = false, kv_tq4 = false, kv_loopdelta = false, kv_sidecar = false, embed_cpu = false,
       spec = false, spec_tree = false, no_dense_fp8 = false;
  double spec_threshold = 0.65;

  ingine::serve::ArgParser ap(
      "squidling-es",
      "Persistent JSON-lines GPU worker for Evolution Strategies (arXiv:2509.24372 + EGGROLL) RLVR fine-tuning.");
  ap.option("--model-dir", "", "checkpoint dir", &model_dir);
  ap.option("--ablation", "", "ablation safetensors", &ablation);
  ap.option("--es-weights", "", "initial evolved ES weights overlay (.safetensors)", &es_weights);
  ap.option("--es-targets", "", "comma-separated subset of routers,gates,wo,wproj,all (default: routers,gates)",
            &es_targets);
  ap.option("--es-mode", "{gaussian,eggroll}", "perturbation mode (default: eggroll)", &es_mode_str,
            {"gaussian", "eggroll"});
  ap.option("--es-rank", "", "EGGROLL low-rank factor rank r (default: 8)", &es_rank);
  ap.option("--loop-passes", "", "mid-stack loop passes for L6..17 (3 default, 4 or 5)", &loop_passes);
  ap.option("--max-ctx", "", "max context positions (default: 8192)", &max_ctx);
  ap.option("--prefill-chunk", "", "tokens per prefill chunk (default: 1024)", &prefill_chunk);
  ap.option("--draft-ctx", "", "drafter ring slots (default: 4096)", &draft_ctx);
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections (default on)", &dense_fp8);
  ap.flag("--no-dense-fp8", "disable FP8 dense projections (BF16)", &no_dense_fp8);
  ap.flag("--kv-fp8", "FP8 full-attention KV caches", &kv_fp8);
  ap.flag("--kv-tq4", "TurboQuant 4-bit KV caches", &kv_tq4);
  ap.flag("--kv-loopdelta", "LoopDelta-TQ KV caches", &kv_loopdelta);
  ap.flag("--kv-sidecar", "secondary GPU KV sidecar", &kv_sidecar);
  ap.flag("--embed-cpu", "keep embed.weight in pinned CPU RAM", &embed_cpu);
  ap.option("--experts-fp4", "", "requantize N of L20..23 MXFP8 experts to NVFP4 (0..4)", &experts_fp4);
  ap.option("--experts-quant", "", "compressed MoE experts pack (.safetensors with VQ2/OQ3/NVFP4)", &experts_quant);
  ap.flag("--spec", "DSpark speculative decoding", &spec);
  ap.flag("--spec-tree", "Adaptive best-first Markov tree speculation", &spec_tree);
  ap.option("--spec-threshold", "", "speculative verify threshold", &spec_threshold);
  ap.parse(argc, argv);

  if (no_dense_fp8) dense_fp8 = false;

  try {
    using Clock = std::chrono::steady_clock;
    if (kv_sidecar) ingine::kernels::sidecar::select_primary_device();
    cudaFree(nullptr);
    std::size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    const auto t0 = Clock::now();

    ingine::model::RuntimeOptions opt;
    opt.model_dir = model_dir;
    opt.ablation = ablation;
    opt.es_weights = es_weights;
    opt.loop_passes = loop_passes;
    opt.max_ctx = max_ctx;
    opt.prefill_chunk = prefill_chunk;
    opt.draft_ctx = draft_ctx;
    opt.dense_fp8 = dense_fp8;
    opt.kv_fp8 = kv_fp8;
    opt.kv_tq4 = kv_tq4;
    opt.kv_loopdelta = kv_loopdelta;
    opt.kv_sidecar = kv_sidecar;
    opt.embed_cpu = embed_cpu;
    opt.experts_fp4 = experts_fp4;
    opt.experts_quant = experts_quant;
    opt.spec = spec;
    opt.spec_tree = spec_tree;
    opt.spec_threshold = float(spec_threshold);
    opt.park_mb = 0;
    opt.vision = false;

    const ingine::model::EsTargetMask mask = parse_targets(es_targets);
    const ingine::model::EsMode mode =
        (es_mode_str == "gaussian") ? ingine::model::EsMode::Gaussian : ingine::model::EsMode::Eggroll;

    auto session = ingine::model::make_es_session(opt, mask, mode, es_rank);
    const auto fmt = ingine::text::ChatFormat::load(model_dir);
    const auto& tok = fmt.tokenizer();
    const std::vector<std::int32_t> stop_ids = fmt.stop_ids();

    const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::size_t free1 = 0;
    cudaMemGetInfo(&free1, &total);
    const double gpu_gb = double(free0 > free1 ? free0 - free1 : 0) / 1e9;
    const ingine::model::EsStats st = session->stats();

    std::fprintf(stderr,
                 "[squidling-es] ready in %.1fs | GPU %.2f GB (free %.2f GB) | mode=%s(r=%d) targets=%s | "
                 "%zu tensors (%.2fM params, %.1f MB FP32 master)\n",
                 load_s, gpu_gb, double(free1) / 1e9, es_mode_str.c_str(), es_rank, es_targets.c_str(),
                 st.num_tensors, double(st.num_params) / 1e6, double(st.master_bytes) / 1e6);

    write_json_line({{"ok", true},
                     {"event", "ready"},
                     {"tensors", st.num_tensors},
                     {"params", st.num_params},
                     {"master_mb", double(st.master_bytes) / 1e6},
                     {"mode", es_mode_str},
                     {"rank", es_rank},
                     {"targets", es_targets},
                     {"load_s", load_s},
                     {"gpu_gb", gpu_gb},
                     {"gpu_free_gb", double(free1) / 1e9}});

    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      try {
        const nlohmann::json req = nlohmann::json::parse(line);
        const std::string cmd = req.at("cmd").get<std::string>();

        if (cmd == "quit") {
          write_json_line({{"ok", true}, {"event", "bye"}});
          break;
        } else if (cmd == "info") {
          std::size_t f = 0, tot = 0;
          cudaMemGetInfo(&f, &tot);
          write_json_line({{"ok", true},
                           {"tensors", st.num_tensors},
                           {"params", st.num_params},
                           {"master_mb", double(st.master_bytes) / 1e6},
                           {"gpu_free_gb", double(f) / 1e9}});
        } else if (cmd == "perturb") {
          const std::uint64_t seed = req.value("seed", 0ull);
          const float sigma = req.value("sigma", 0.001f);
          const float sign = req.value("sign", 1.0f);
          const auto tp0 = Clock::now();
          session->perturb(seed, sigma, sign);
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
          write_json_line({{"ok", true}, {"ms", ms}});
        } else if (cmd == "generate") {
          const auto& prompts = req.at("prompts");
          const std::string system_prompt = req.value("system", std::string());
          const int max_tokens = req.value("max_tokens", 512);
          const float temperature = req.value("temperature", 0.0f);
          const float top_p = req.value("top_p", 1.0f);
          const int top_k = req.value("top_k", 0);
          const std::string effort = req.value("effort", std::string("minimal"));
          const bool enable_thinking = req.value("enable_thinking", true);
          const std::uint64_t base_seed = req.value("seed", 42ull);

          nlohmann::json results = nlohmann::json::array();
          int total_tokens = 0;
          double total_decode_s = 0.0, total_prefill_s = 0.0;

          for (std::size_t i = 0; i < prompts.size(); ++i) {
            std::string prompt_str;
            std::string item_sys = system_prompt;
            if (prompts[i].is_object()) {
              prompt_str = prompts[i].at("prompt").get<std::string>();
              item_sys = prompts[i].value("system", system_prompt);
            } else {
              prompt_str = prompts[i].get<std::string>();
            }
            const auto rendered = render_chat(fmt, prompt_str, item_sys, effort, enable_thinking);
            ingine::model::Sampling samp;
            samp.temperature = temperature;
            samp.top_p = top_p;
            samp.top_k = top_k;
            samp.seed = base_seed + i;

            std::vector<std::int32_t> out_ids;
            const auto gst = session->generator().generate(
                rendered.ids, max_tokens, samp, stop_ids, [&](std::span<const std::int32_t> chunk) {
                  out_ids.insert(out_ids.end(), chunk.begin(), chunk.end());
                  return true;
                });
            const auto comp = fmt.parse(out_ids, rendered.prefill_ids);
            total_tokens += gst.generated_tokens;
            total_decode_s += gst.decode_seconds;
            total_prefill_s += gst.prefill_seconds;
            results.push_back({{"content", comp.content},
                               {"reasoning", comp.reasoning_content},
                               {"tokens", gst.generated_tokens},
                               {"prefill_s", gst.prefill_seconds},
                               {"decode_s", gst.decode_seconds},
                               {"finish", comp.finish_reason.value_or("length")}});
          }
          write_json_line({{"ok", true},
                           {"results", results},
                           {"total_tokens", total_tokens},
                           {"total_prefill_s", total_prefill_s},
                           {"total_decode_s", total_decode_s}});
        } else if (cmd == "score_nll") {
          const auto& items = req.at("items");
          const std::string default_sys = req.value("system", std::string());
          const std::string default_effort = req.value("effort", std::string("minimal"));
          const bool default_think = req.value("enable_thinking", true);

          nlohmann::json nlls = nlohmann::json::array();
          double sum = 0.0;
          for (const auto& it : items) {
            const std::string prompt_str = it.at("prompt").get<std::string>();
            const std::string sys = it.value("system", default_sys);
            const std::string eff = it.value("effort", default_effort);
            const bool think = it.value("enable_thinking", default_think);
            const auto rendered = render_chat(fmt, prompt_str, sys, eff, think);

            std::string tgt_text;
            if (it.contains("target")) {
              tgt_text = it.at("target").get<std::string>();
            } else {
              const std::string r = it.value("reasoning", std::string());
              const std::string c = it.value("content", std::string());
              if (!r.empty()) {
                tgt_text += r + "<|end_message|><|message_model|><|content_text|>" + c +
                            "<|end_message|><|content_model_end_sampling|>";
              } else {
                tgt_text += c + "<|end_message|><|content_model_end_sampling|>";
              }
            }
            const std::vector<std::int32_t> tgt_ids = tok.encode(tgt_text, /*special=*/true);
            const double nll = session->score_nll(rendered.ids, tgt_ids);
            nlls.push_back(nll);
            sum += nll;
          }
          write_json_line({{"ok", true}, {"nlls", nlls}, {"mean_nll", items.empty() ? 0.0 : sum / double(items.size())}});
        } else if (cmd == "anchor_set") {
          const auto& prompts = req.at("prompts");
          const std::string sys = req.value("system", std::string());
          const std::string eff = req.value("effort", std::string("minimal"));
          const bool think = req.value("enable_thinking", true);
          std::vector<std::vector<std::int32_t>> ids_list;
          for (const auto& p : prompts) {
            ids_list.push_back(render_chat(fmt, p.get<std::string>(), sys, eff, think).ids);
          }
          const int rows = session->set_kl_anchors(ids_list);
          write_json_line({{"ok", true}, {"anchor_rows", rows}});
        } else if (cmd == "anchor_kl") {
          const double kl = session->eval_kl_anchors();
          write_json_line({{"ok", true}, {"kl", kl}});
        } else if (cmd == "update") {
          std::vector<ingine::model::EsWeightedSeed> ups;
          for (const auto& u : req.at("updates")) {
            ups.push_back({u.at("seed").get<std::uint64_t>(), u.at("weight").get<float>()});
          }
          const auto tu0 = Clock::now();
          const double l2 = session->update(ups);
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tu0).count();
          write_json_line({{"ok", true}, {"delta_l2", l2}, {"ms", ms}});
        } else if (cmd == "save") {
          const std::string path = req.at("path").get<std::string>();
          session->save_safetensors(path);
          write_json_line({{"ok", true}, {"path", path}});
        } else if (cmd == "load") {
          const std::string path = req.at("path").get<std::string>();
          session->load_safetensors(path);
          write_json_line({{"ok", true}, {"path", path}});
        } else if (cmd == "snapshot_ram") {
          session->snapshot_ram();
          write_json_line({{"ok", true}});
        } else if (cmd == "restore_ram") {
          session->restore_ram();
          write_json_line({{"ok", true}});
        } else if (cmd == "set_loop_passes") {
          const int passes = req.at("passes").get<int>();
          session->set_loop_passes(passes);
          write_json_line({{"ok", true}, {"loop_passes", session->loop_passes()}});
        } else if (cmd == "fit_unembed_skill") {
          const std::string default_sys = req.value("system", std::string());
          const std::string default_effort = req.value("effort", std::string("none"));
          const bool default_think = req.value("enable_thinking", false);
          const int steps = req.value("steps", 120);
          const float lr = req.value("lr", 0.02f);
          const float kl_beta = req.value("kl_beta", 4.0f);
          const float l2_reg = req.value("l2_reg", 0.02f);

          std::vector<ingine::model::EsSession::ReadoutItem> items;
          for (const auto& it : req.at("items")) {
            const std::string prompt_str = it.at("prompt").get<std::string>();
            const std::string sys = it.value("system", default_sys);
            const std::string eff = it.value("effort", default_effort);
            const bool think = it.value("enable_thinking", default_think);
            const auto rendered = render_chat(fmt, prompt_str, sys, eff, think);
            std::string tgt_text;
            if (it.contains("target")) {
              tgt_text = it.at("target").get<std::string>();
            } else {
              const std::string c = it.value("content", std::string());
              tgt_text = c + "<|end_message|><|content_model_end_sampling|>";
            }
            ingine::model::EsSession::ReadoutItem ri;
            ri.prompt_ids = rendered.ids;
            ri.target_ids = tok.encode(tgt_text, /*special=*/true);
            ri.weight = it.value("weight", 1.0f);
            items.push_back(std::move(ri));
          }
          std::vector<std::vector<std::int32_t>> anchors;
          if (req.contains("anchors")) {
            for (const auto& p : req.at("anchors")) {
              if (p.is_object()) {
                const std::string pr = p.at("prompt").get<std::string>();
                const std::string sy = p.value("system", default_sys);
                const std::string ct = p.value("content", std::string());
                auto ids = render_chat(fmt, pr, sy, default_effort, default_think).ids;
                if (!ct.empty()) {
                  const auto c_ids = tok.encode(ct + "<|end_message|><|content_model_end_sampling|>", /*special=*/true);
                  ids.insert(ids.end(), c_ids.begin(), c_ids.end());
                }
                anchors.push_back(std::move(ids));
              } else {
                anchors.push_back(render_chat(fmt, p.get<std::string>(), default_sys, default_effort, default_think).ids);
              }
            }
          }
          std::vector<std::int32_t> allowed_ids;
          if (req.contains("skill_tokens")) {
            for (const auto& s_tok : req.at("skill_tokens")) {
              const std::vector<std::int32_t> enc = tok.encode(s_tok.get<std::string>(), /*special=*/false);
              allowed_ids.insert(allowed_ids.end(), enc.begin(), enc.end());
            }
          }
          if (req.contains("allowed_token_ids")) {
            for (const auto& tid : req.at("allowed_token_ids")) allowed_ids.push_back(tid.get<std::int32_t>());
          }
          const auto t_fit = Clock::now();
          const auto r = session->fit_unembed_skill(items, anchors, allowed_ids, steps, lr, kl_beta, l2_reg);
          const double sec = std::chrono::duration<double>(Clock::now() - t_fit).count();
          write_json_line({{"ok", true},
                           {"num_skill_tokens", r.num_skill_tokens},
                           {"num_train_positions", r.num_train_positions},
                           {"num_anchor_positions", r.num_anchor_positions},
                           {"init_nll", r.init_nll},
                           {"final_nll", r.final_nll},
                           {"final_anchor_kl", r.final_anchor_kl},
                           {"delta_l2", r.delta_l2},
                           {"sec", sec}});
        } else if (cmd == "fp_solve_loop") {
          const std::string sys = req.value("system", std::string());
          const std::string eff = req.value("effort", std::string("none"));
          const bool think = req.value("enable_thinking", false);
          const float lam_keep = req.value("lam_keep", 4.0f);
          const float ridge_frac = req.value("ridge_frac", 0.06f);
          const float max_rel = req.value("max_rel", 0.25f);
          const int layer_lo = req.value("layer_lo", 6);
          const int layer_hi = req.value("layer_hi", 18);
          std::vector<std::vector<std::int32_t>> cal;
          for (const auto& p : req.at("prompts")) {
            cal.push_back(render_chat(fmt, p.get<std::string>(), sys, eff, think).ids);
          }
          const auto st_fp = session->fp_solve_loop(cal, lam_keep, ridge_frac, max_rel, layer_lo, layer_hi);
          write_json_line({{"ok", true},
                           {"n_matrices", st_fp.n_matrices},
                           {"mean_rel", st_fp.mean_rel},
                           {"max_rel", st_fp.max_rel},
                           {"sec", st_fp.sec}});
        } else if (cmd == "fp_distill_context") {
          const std::string teacher_sys = req.at("teacher_system").get<std::string>();
          const std::string student_sys = req.value("student_system", std::string());
          const std::string eff = req.value("effort", std::string("none"));
          const bool think = req.value("enable_thinking", false);
          const float lam_keep = req.value("lam_keep", 6.0f);
          const float ridge_frac = req.value("ridge_frac", 0.08f);
          const float max_rel = req.value("max_rel", 0.18f);
          const int layer_lo = req.value("layer_lo", 6);
          const int layer_hi = req.value("layer_hi", 24);

          std::vector<ingine::model::EsSession::ContextDistillPair> pairs;
          for (const auto& it : req.at("items")) {
            const std::string user_p = it.at("prompt").get<std::string>();
            const std::string content = it.value("content", std::string());
            const auto t_ren = render_chat(fmt, user_p, teacher_sys, eff, think);
            const auto s_ren = render_chat(fmt, user_p, student_sys, eff, think);
            std::vector<std::int32_t> tgt_ids;
            if (!content.empty()) {
              tgt_ids = tok.encode(content + "<|end_message|><|content_model_end_sampling|>", /*special=*/true);
            }
            // Compute exact aligned tail length: common suffix of (t_ren.ids, s_ren.ids) + tgt_ids!
            int common_prompt_tail = 0;
            while (common_prompt_tail < int(t_ren.ids.size()) && common_prompt_tail < int(s_ren.ids.size()) &&
                   t_ren.ids[t_ren.ids.size() - 1 - common_prompt_tail] ==
                       s_ren.ids[s_ren.ids.size() - 1 - common_prompt_tail]) {
              ++common_prompt_tail;
            }
            ingine::model::EsSession::ContextDistillPair pair;
            pair.teacher_ids = t_ren.ids;
            pair.teacher_ids.insert(pair.teacher_ids.end(), tgt_ids.begin(), tgt_ids.end());
            pair.student_ids = s_ren.ids;
            pair.student_ids.insert(pair.student_ids.end(), tgt_ids.begin(), tgt_ids.end());
            pair.tail_tokens = common_prompt_tail + int(tgt_ids.size());
            pairs.push_back(std::move(pair));
          }
          std::vector<std::vector<std::int32_t>> keep;
          for (const auto& kp : req.at("keep_prompts")) {
            keep.push_back(render_chat(fmt, kp.get<std::string>(), student_sys, eff, think).ids);
          }
          const auto st_fp = session->fp_distill_context(pairs, keep, lam_keep, ridge_frac, max_rel, layer_lo, layer_hi);
          write_json_line({{"ok", true},
                           {"n_matrices", st_fp.n_matrices},
                           {"mean_rel", st_fp.mean_rel},
                           {"max_rel", st_fp.max_rel},
                           {"sec", st_fp.sec}});
        } else if (cmd == "fp_distill_pass4_to_3") {
          const std::string sys = req.value("system", std::string());
          const std::string eff = req.value("effort", std::string("none"));
          const bool think = req.value("enable_thinking", false);
          const float lam_keep = req.value("lam_keep", 6.0f);
          const float ridge_frac = req.value("ridge_frac", 0.08f);
          const float max_rel = req.value("max_rel", 0.15f);
          const int layer_lo = req.value("layer_lo", 6);
          const int layer_hi = req.value("layer_hi", 24);
          std::vector<std::vector<std::int32_t>> seqs;
          for (const auto& it : req.at("items")) {
            auto ids = render_chat(fmt, it.at("prompt").get<std::string>(), sys, eff, think).ids;
            const std::string r = it.value("reasoning", std::string());
            const std::string c = it.value("content", std::string());
            std::string tgt;
            if (!r.empty()) {
              tgt = r + "<|end_message|><|message_model|><|content_text|>" + c +
                    "<|end_message|><|content_model_end_sampling|>";
            } else if (!c.empty()) {
              tgt = c + "<|end_message|><|content_model_end_sampling|>";
            }
            if (!tgt.empty()) {
              const auto tids = tok.encode(tgt, /*special=*/true);
              ids.insert(ids.end(), tids.begin(), tids.end());
            }
            seqs.push_back(std::move(ids));
          }
          std::vector<std::vector<std::int32_t>> keep;
          for (const auto& kp : req.at("keep_prompts")) {
            keep.push_back(render_chat(fmt, kp.get<std::string>(), sys, eff, think).ids);
          }
          const auto st_fp =
              session->fp_distill_pass4_to_3(seqs, keep, lam_keep, ridge_frac, max_rel, layer_lo, layer_hi);
          write_json_line({{"ok", true},
                           {"n_matrices", st_fp.n_matrices},
                           {"mean_rel", st_fp.mean_rel},
                           {"max_rel", st_fp.max_rel},
                           {"sec", st_fp.sec}});
        } else if (cmd == "capture_visits") {
          const std::string sys = req.value("system", std::string());
          const std::string eff = req.value("effort", std::string("none"));
          const bool think = req.value("enable_thinking", false);
          const std::string out_bin = req.at("out_bin").get<std::string>();
          std::vector<ingine::model::EsSession::VisitCaptureItem> items;
          for (const auto& it : req.at("items")) {
            const std::string pr = it.at("prompt").get<std::string>();
            const std::string item_sys = it.value("system", sys);
            const std::string c = it.value("content", std::string());
            auto ids = render_chat(fmt, pr, item_sys, eff, think).ids;
            const int p_len = int(ids.size());
            if (!c.empty()) {
              const auto cids = tok.encode(c, /*special=*/false);
              ids.insert(ids.end(), cids.begin(), cids.end());
            }
            ingine::model::EsSession::VisitCaptureItem ci;
            ci.ids = std::move(ids);
            // Pool across all assistant response tokens (or last prompt token if no content)
            ci.start_pos = std::max(0, p_len - 1);
            items.push_back(std::move(ci));
          }
          const auto cap = session->capture_visit_means(items);
          std::ofstream fout(out_bin, std::ios::binary | std::ios::trunc);
          if (!fout) throw std::runtime_error("cannot open out_bin: " + out_bin);
          fout.write(reinterpret_cast<const char*>(cap.means.data()),
                     std::streamsize(cap.means.size() * sizeof(float)));
          fout.close();
          write_json_line({{"ok", true},
                           {"num_items", cap.num_items},
                           {"num_visits", cap.num_visits},
                           {"hidden_dim", cap.hidden_dim},
                           {"out_bin", out_bin},
                           {"sec", cap.sec}});
        } else if (cmd == "set_steering") {
          ingine::model::SteeringConfig sc;
          if (!req.value("clear", false) && req.contains("layers") && req.at("layers").is_array()) {
            for (const auto& it : req.at("layers")) {
              ingine::model::SteeringLayerSpec sp;
              sp.path = it.value("path", std::string());
              sp.strength = it.value("strength", 0.0f);
              sp.mode = it.value("mode", std::string("both"));
              sp.top_k = it.value("top_k", 512);
              sp.visit_min = it.value("visit_min", 0);
              sp.visit_max = it.value("visit_max", 71);
              if (!sp.path.empty() && std::abs(sp.strength) > 1e-6f) sc.layers.push_back(std::move(sp));
            }
          }
          session->generator().set_steering(sc);
          write_json_line({{"ok", true}, {"active_layers", sc.layers.size()}});
        } else {
          write_json_line({{"ok", false}, {"error", "unknown cmd: " + cmd}});
        }
      } catch (const std::exception& e) {
        write_json_line({{"ok", false}, {"error", e.what()}});
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "squidling-es: fatal: %s\n", e.what());
    write_json_line({{"ok", false}, {"error", e.what()}});
    return 1;
  }
}
