export type DashboardKPI = {
  label: string;
  value: number | null;
  sub: string;
  color: string;
};

export type FleetBuckets = {
  healthy: number;
  warning: number;
  critical: number;
};

export type EngineCard = {
  id: string;
  engine_id: number;
  rul: number;
  status: "healthy" | "warning" | "critical";
  trend: number | null;
};

export type SensorCard = {
  name: string;
  label: string;
  value: number;
  unit: string;
  trend: "up" | "down";
  health: "good" | "warn" | "crit";
  gauge: number;
};

export type RulSeriesPoint = {
  cycle: number;
  ciHigh: number | null;
  ciLow: number | null;
  [engineLabel: string]: number | null;
};

export type MetricCard = {
  label: string;
  value: number | null;
  trend: number[];
  color: string;
};

export type Stationarity = {
  adf_pvalue: number | null;
  kpss_pvalue: number | null;
  adf_status: "stationary" | "non-stationary" | null;
  kpss_status: "stationary" | "non-stationary" | "borderline" | null;
  acf_lag: number | null;
  pacf_lag: number | null;
};

export type ModelStats = {
  trained_on: string | null;
  split: string | null;
  params: number | null;
};

export type ComparisonItem = {
  name: string;
  rmse: number;
};

export type ResidualPoint = {
  cycle: number;
  residual: number;
};

export type HealthIndexPoint = {
  cycle: number;
  pc1: number;
  pc2: number;
  pc3: number;
};

export type RulDistribution = {
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
};

export type DashboardOverview = {
  timestamp: string;
  dataset: string;
  active_model: string;
  available_models: string[];
  refresh_seconds: number;
  predictions_age_seconds: number;
  kpis: DashboardKPI[];
  fleet_health_score: number;
  fleet_buckets: FleetBuckets;
  engines: EngineCard[];
  critical_engines: EngineCard[];
  rul_distribution: RulDistribution;
  rul_series: RulSeriesPoint[];
  sensor_health: SensorCard[];
  model_metrics: MetricCard[];
  model_stats: ModelStats;
  model_comparison: ComparisonItem[];
  stationarity: Stationarity;
  residuals: ResidualPoint[];
  health_index: HealthIndexPoint[];
};

export type SingleEnginePoint = {
  cycle: number;
  rul: number;
  ciHigh: number;
  ciLow: number;
};

export type SingleEngineResponse = {
  dataset: string;
  model: string;
  engine_id: number;
  engine_label: string;
  points: SingleEnginePoint[];
};

export type ModelComparisonResponse = {
  dataset: string;
  items: ComparisonItem[];
};

export type ResidualsResponse = {
  dataset: string;
  model: string;
  engine_id: number;
  residuals: ResidualPoint[];
};

export type HealthIndexResponse = {
  dataset: string;
  engine_id: number;
  points: HealthIndexPoint[];
};

export type ExportKind = "single_engine" | "residuals" | "health_index" | "model_comparison";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

const API_KEY_STORAGE = "rul-api-key";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * Keep the API key for this browser tab only. It is typed in by the user and
 * must not come from a VITE_ variable, because those are built into the
 * public JavaScript bundle.
 */
export function setApiKey(key: string): void {
  window.sessionStorage.setItem(API_KEY_STORAGE, key.trim());
}

type QueryValue = string | number | undefined;

async function request(
  path: string,
  query: Record<string, QueryValue>,
  signal?: AbortSignal,
): Promise<Response> {
  const search = new URLSearchParams();
  for (const [name, value] of Object.entries(query)) {
    if (value) search.set(name, String(value));
  }

  const response = await fetch(`${API_BASE_URL}${path}?${search.toString()}`, {
    headers: { "X-API-Key": window.sessionStorage.getItem(API_KEY_STORAGE) ?? "" },
    signal,
  });
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    const detail =
      body && typeof body === "object" && "detail" in body && typeof body.detail === "string"
        ? body.detail
        : `Request failed with status ${response.status}`;
    throw new ApiError(response.status, detail);
  }
  return response;
}

async function getJson<T>(
  path: string,
  query: Record<string, QueryValue>,
  signal?: AbortSignal,
): Promise<T> {
  return (await (await request(path, query, signal)).json()) as T;
}

type EngineQuery = {
  dataset: string;
  model?: string;
  engineId?: number;
  limit?: number;
  signal?: AbortSignal;
};

function engineQuery({ dataset, model, engineId, limit }: EngineQuery): Record<string, QueryValue> {
  return { dataset, model, engine_id: engineId, limit };
}

export function fetchDashboardOverview(params: {
  dataset: string;
  model?: string;
  signal?: AbortSignal;
}): Promise<DashboardOverview> {
  return getJson(
    "/dashboard/overview",
    { dataset: params.dataset, model: params.model },
    params.signal,
  );
}

export function fetchSingleEngine(params: EngineQuery): Promise<SingleEngineResponse> {
  return getJson("/dashboard/single-engine", engineQuery(params), params.signal);
}

export function fetchModelComparison(params: {
  dataset: string;
  limit?: number;
  signal?: AbortSignal;
}): Promise<ModelComparisonResponse> {
  return getJson(
    "/dashboard/model-comparison",
    { dataset: params.dataset, limit: params.limit },
    params.signal,
  );
}

export function fetchResiduals(params: EngineQuery): Promise<ResidualsResponse> {
  return getJson("/dashboard/residuals", engineQuery(params), params.signal);
}

export function fetchHealthIndex(params: EngineQuery): Promise<HealthIndexResponse> {
  return getJson("/dashboard/health-index", engineQuery(params), params.signal);
}

/** Download a CSV export. A plain link cannot be used because it cannot send the API key. */
export async function downloadDashboardCsv(
  params: EngineQuery & { kind: ExportKind },
): Promise<void> {
  const response = await request(
    "/dashboard/export.csv",
    { kind: params.kind, ...engineQuery(params) },
    params.signal,
  );
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `dashboard_${params.kind}_${params.dataset}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}
