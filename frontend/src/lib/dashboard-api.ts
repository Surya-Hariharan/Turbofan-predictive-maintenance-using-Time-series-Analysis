export type DashboardKPI = {
  label: string;
  value: number;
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
  trend: number;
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
  ciHigh: number;
  ciLow: number;
  [engineLabel: string]: number;
};

export type MetricCard = {
  label: string;
  value: number;
  trend: number[];
  color: string;
};

export type Stationarity = {
  adf_pvalue: number;
  kpss_pvalue: number;
  adf_status: "stationary" | "non-stationary";
  kpss_status: "stationary" | "non-stationary" | "borderline";
  acf_lag: number;
  pacf_lag: number;
};

export type ModelStats = {
  trained_on: string;
  split: string;
  params: number;
};

export type ComparisonItem = {
  name: string;
  rmse: number;
  trend: number[];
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
  last_refresh_age_seconds: number;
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

export async function fetchDashboardOverview(params: {
  dataset: string;
  model?: string;
  signal?: AbortSignal;
}): Promise<DashboardOverview> {
  const query = new URLSearchParams();
  query.set("dataset", params.dataset);
  if (params.model && params.model.trim().length > 0) {
    query.set("model", params.model);
  }

  const response = await fetch(`${API_BASE_URL}/dashboard/overview?${query.toString()}`, {
    method: "GET",
    headers: {
      Accept: "application/json",
    },
    signal: params.signal,
  });

  if (!response.ok) {
    throw new Error(`Dashboard API error: ${response.status}`);
  }

  return (await response.json()) as DashboardOverview;
}

export async function fetchSingleEngine(params: {
  dataset: string;
  model?: string;
  engineId?: number;
  limit?: number;
  signal?: AbortSignal;
}): Promise<SingleEngineResponse> {
  const query = new URLSearchParams();
  query.set("dataset", params.dataset);
  if (params.model) query.set("model", params.model);
  if (params.engineId) query.set("engine_id", String(params.engineId));
  if (params.limit) query.set("limit", String(params.limit));

  const response = await fetch(`${API_BASE_URL}/dashboard/single-engine?${query.toString()}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: params.signal,
  });

  if (!response.ok) {
    throw new Error(`Single-engine API error: ${response.status}`);
  }

  return (await response.json()) as SingleEngineResponse;
}

export async function fetchModelComparison(params: {
  dataset: string;
  limit?: number;
  signal?: AbortSignal;
}): Promise<ModelComparisonResponse> {
  const query = new URLSearchParams();
  query.set("dataset", params.dataset);
  if (params.limit) query.set("limit", String(params.limit));

  const response = await fetch(`${API_BASE_URL}/dashboard/model-comparison?${query.toString()}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: params.signal,
  });

  if (!response.ok) {
    throw new Error(`Model-comparison API error: ${response.status}`);
  }

  return (await response.json()) as ModelComparisonResponse;
}

export async function fetchResiduals(params: {
  dataset: string;
  model?: string;
  engineId?: number;
  limit?: number;
  signal?: AbortSignal;
}): Promise<ResidualsResponse> {
  const query = new URLSearchParams();
  query.set("dataset", params.dataset);
  if (params.model) query.set("model", params.model);
  if (params.engineId) query.set("engine_id", String(params.engineId));
  if (params.limit) query.set("limit", String(params.limit));

  const response = await fetch(`${API_BASE_URL}/dashboard/residuals?${query.toString()}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: params.signal,
  });

  if (!response.ok) {
    throw new Error(`Residuals API error: ${response.status}`);
  }

  return (await response.json()) as ResidualsResponse;
}

export async function fetchHealthIndex(params: {
  dataset: string;
  model?: string;
  engineId?: number;
  limit?: number;
  signal?: AbortSignal;
}): Promise<HealthIndexResponse> {
  const query = new URLSearchParams();
  query.set("dataset", params.dataset);
  if (params.model) query.set("model", params.model);
  if (params.engineId) query.set("engine_id", String(params.engineId));
  if (params.limit) query.set("limit", String(params.limit));

  const response = await fetch(`${API_BASE_URL}/dashboard/health-index?${query.toString()}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: params.signal,
  });

  if (!response.ok) {
    throw new Error(`Health-index API error: ${response.status}`);
  }

  return (await response.json()) as HealthIndexResponse;
}

export function buildDashboardExportCsvUrl(params: {
  kind: ExportKind;
  dataset: string;
  model?: string;
  engineId?: number;
  limit?: number;
}): string {
  const query = new URLSearchParams();
  query.set("kind", params.kind);
  query.set("dataset", params.dataset);
  if (params.model) query.set("model", params.model);
  if (params.engineId) query.set("engine_id", String(params.engineId));
  if (params.limit) query.set("limit", String(params.limit));
  return `${API_BASE_URL}/dashboard/export.csv?${query.toString()}`;
}
