export const DATASETS = ["FD001", "FD002", "FD003", "FD004"] as const;
export const MODELS = { bilstm: "BiLSTM", cnn_lstm: "CNN-LSTM" } as const;

export type Dataset = (typeof DATASETS)[number];
export type Model = keyof typeof MODELS;
export type Status = "healthy" | "warning" | "critical";
export type Selection = { dataset: Dataset; model: Model };

export type EngineSummary = {
  engine_id: number;
  cycle: number;
  rul: number;
  rul_true: number;
  status: Status;
};

export type LeaderboardRow = { name: string; rmse_mean: number; rmse_std: number | null };

export type Overview = {
  model_info: {
    parameters: number;
    window_size: number;
    max_rul: number;
    seed: number;
    trained_at: string;
    interval: number;
    error_band: number;
  };
  predictions_age_seconds: number;
  outdated: boolean;
  average_rul: number;
  counts: Record<Status, number>;
  metrics: { rmse: number; mae: number; r2: number; nasa: number };
  leaderboard: LeaderboardRow[];
  engines: EngineSummary[];
};

export type EnginePoint = {
  cycle: number;
  rul: number;
  low: number;
  high: number;
  rul_true: number;
  health_index: number;
};

export type Sensor = { name: string; label: string; unit: string; value: number; drift: number };

export type EngineDetail = {
  engine_id: number;
  points: EnginePoint[];
  sensors: Sensor[];
  stationarity: { adf_p: number; kpss_p: number; verdict: string } | null;
};

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const KEY_STORAGE = "rul-api-key";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/**
 * Keep the API key for this browser tab only. It must not come from a VITE_
 * variable, because those are built into the public JavaScript files.
 */
export function saveApiKey(key: string): void {
  window.sessionStorage.setItem(KEY_STORAGE, key.trim());
}

export function hasApiKey(): boolean {
  return Boolean(window.sessionStorage.getItem(KEY_STORAGE));
}

async function request(path: string, selection?: Selection, signal?: AbortSignal) {
  const query = selection ? `?${new URLSearchParams(selection)}` : "";
  const response = await fetch(`${BASE_URL}${path}${query}`, {
    headers: { "X-API-Key": window.sessionStorage.getItem(KEY_STORAGE) ?? "" },
    signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Error ${response.status}`;
    throw new ApiError(response.status, detail);
  }
  return response;
}

export async function fetchHealth(signal: AbortSignal): Promise<{ status: string }> {
  return (await request("/health", undefined, signal)).json();
}

export async function fetchOverview(selection: Selection, signal: AbortSignal): Promise<Overview> {
  return (await request("/fleet", selection, signal)).json();
}

export async function fetchEngine(
  selection: Selection,
  engineId: number,
  signal: AbortSignal,
): Promise<EngineDetail> {
  return (await request(`/fleet/${engineId}`, selection, signal)).json();
}

/** Download through fetch, because a plain link cannot send the API key. */
export async function downloadEngineCsv(selection: Selection, engineId: number): Promise<void> {
  const response = await request(`/fleet/${engineId}/export.csv`, selection);
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `${selection.model}_${selection.dataset}_engine_${engineId}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}
