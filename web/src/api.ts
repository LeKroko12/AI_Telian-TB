export async function api<T = any>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: options?.body instanceof FormData ? undefined : { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || data.error || msg;
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json();
}

export function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}${path}`;
}

export interface Checkpoint {
  id: string;
  name: string;
  stage: string;
  preset: string;
  path: string;
  tokenizer_path: string;
  parent_id: string | null;
  param_count: number;
  step: number;
  train_loss: number | null;
  val_loss: number | null;
  created_at: string;
}

export interface DatasetItem {
  id: string;
  name: string;
  kind: string;
  source_path: string;
  stored_path: string;
  file_count: number;
  byte_size: number;
  char_count: number;
  token_count: number;
  tags: string[];
  created_at: string;
}

export interface TrainingMetric {
  step: number;
  train_loss: number | null;
  val_loss: number | null;
  perplexity: number | null;
  lr: number | null;
  tokens_per_sec: number | null;
  vram_gb: number | null;
}
