export interface GpuInfo {
  index: number;
  name: string;
  pci_bus_id: string;
  vram_used_mib: number;
  vram_total_mib: number;
  vram_free_mib: number;
  util_pct: number;
  temp_c: number;
  power_w: number;
  power_limit_w: number;
}

export interface VramEstimate {
  primary_gb: number;
  primary_kv_gb: number;
  sidecar_gb: number;
  kv_kib_per_tok: number;
  sidecar_active: boolean;
}

export interface ServeConfig {
  model_dir: string;
  ablation: string;
  es_weights: string;
  host: string;
  port: number;
  loop_passes: number;
  kv_mode: 'loopdelta' | 'tq4' | 'fp8' | 'bf16';
  kv_sidecar: boolean;
  dense_fp8: boolean;
  embed_cpu: boolean;
  experts_fp4: number;
  prefill_chunk: number;
  draft_ctx: number;
  max_ctx: number;
  spec: boolean;
  no_vision: boolean;
  tap_socket: string;
  cuda_visible_devices: string;
  extra_args: string;
}

export interface PresetItem {
  id: string;
  name: string;
  badge: string;
  description: string;
  config: ServeConfig;
}

export interface TapFrame {
  connected: boolean;
  phase: 'prefill' | 'decode' | 'idle';
  seq: number;
  token_id: number;
  pos: number;
  spec_accepted: number;
  spec_width: number;
  spec_ratio: number;
  tok_s: number;
  depth_rms: number[];
  depth_cos: number[];
  loop_drift: number;
  latent_velocity: number;
  latent_dir: [number, number, number];
  spectrum: number[];
  ts: number;
}

export interface TokenSample {
  text: string;
  novelty: number;
  channel?: 'thinking' | 'content';
  logprob?: number;
  entropy?: number;
  latent_dir?: [number, number, number];
  latent_velocity?: number;
  loop_drift?: number;
  spec_accepted?: number;
  spec_width?: number;
}

export type TokenStreamEvent =
  | { kind: 'started'; generation_id: string; source: string; ts: number }
  | { kind: 'samples'; generation_id: string; source: string; samples: TokenSample[] }
  | { kind: 'finished'; generation_id: string; source: string; outcome: string; ts: number };

export interface OverlayItem {
  id: string;
  name: string;
  run_name: string;
  filename: string;
  path: string;
  rel_path: string;
  size_mb: number;
  mtime: number;
  is_best: boolean;
  dense_tensors?: number;
  total_params?: number;
  sparse_unembed_rows?: number;
  target_groups?: string[];
  report?: any;
  history?: any[];
}

export interface SkillItem {
  id: string;
  name: string;
  binary: string;
  description: string;
  path: string;
  rel_path: string;
  skill_tokens: string[];
  num_distill_traces: number;
  num_train_scenarios: number;
  num_eval_scenarios: number;
}

export interface DeckStatus {
  repo_dir: string;
  gpus: GpuInfo[];
  serve: {
    managed_running: boolean;
    pid: number | null;
    started_at: number | null;
    exit_code: number | null;
    healthy: boolean;
    url: string;
    models: string[];
    config: ServeConfig;
    vram_estimate: VramEstimate;
    cli_preview: string;
  };
  rsi: {
    running: boolean;
    pid: number | null;
    started_at: number | null;
    exit_code: number | null;
    config: Record<string, any>;
    metrics: any[];
  };
  tap: TapFrame;
}

export interface LogLine {
  ts: number;
  stream: string;
  line: string;
}
