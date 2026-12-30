import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Download,
  Gauge,
  Plane,
  Power,
  Settings2,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
  Waves,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  ApiError,
  downloadDashboardCsv,
  fetchDashboardOverview,
  fetchHealthIndex,
  fetchModelComparison,
  fetchResiduals,
  fetchSingleEngine,
  setApiKey,
  type DashboardOverview,
  type ComparisonItem,
  type ExportKind,
  type RulSeriesPoint,
} from "@/lib/dashboard-api";

const TABS = ["Single Engine", "Model Comparison", "Residuals", "Health Index"] as const;
type Tab = (typeof TABS)[number];

const ENGINE_COLORS = ["var(--danger)", "var(--warning)", "var(--purple)", "var(--emerald)", "var(--cyan)"];
const ENGINE_COLOR_CLASSES = [
  "text-[var(--danger)]",
  "text-[var(--warning)]",
  "text-[var(--purple)]",
  "text-[var(--emerald)]",
  "text-[var(--cyan)]",
] as const;

const KPI_TONES: Record<string, string> = {
  "Total Engines": "tone-cyan",
  Critical: "tone-danger",
  "Avg RUL": "tone-emerald",
  Inference: "tone-warning",
};

const METRIC_TONES: Record<string, string> = {
  RMSE: "tone-cyan",
  MAE: "tone-purple",
  "R²": "tone-emerald",
  NASA: "tone-warning",
};

const TONE_TEXT: Record<string, string> = {
  danger: "text-[var(--danger)]",
  warning: "text-[var(--warning)]",
  emerald: "text-[var(--emerald)]",
  cyan: "text-[var(--cyan)]",
  purple: "text-[var(--purple)]",
};

const delayClass = (ms: number) => `[animation-delay:${ms}ms]`;

const statusColor = (s: string) =>
  s === "critical"
    ? "text-[var(--danger)]"
    : s === "warning"
      ? "text-[var(--warning)]"
      : "text-[var(--emerald)]";

const statusBg = (s: string) =>
  s === "critical"
    ? "bg-[var(--danger)]/15 border-[var(--danger)]/40"
    : s === "warning"
      ? "bg-[var(--warning)]/15 border-[var(--warning)]/40"
      : "bg-[var(--emerald)]/15 border-[var(--emerald)]/40";

const healthBg = (h: string) =>
  h === "crit"
    ? "bg-[var(--danger)]/10 border-[var(--danger)]/30"
    : h === "warn"
      ? "bg-[var(--warning)]/10 border-[var(--warning)]/30"
      : "bg-[var(--emerald)]/10 border-[var(--emerald)]/30";

function ChartTooltip({ active, payload, label }: { active?: boolean; payload?: Array<{ name?: string; value?: number | string }>; label?: string | number }) {
  if (!active || !payload?.length) {
    return null;
  }

  return (
    <div className="chart-tooltip">
      <div className="text-[10px] uppercase tracking-wider text-muted-foreground mb-2 mono">{label}</div>
      <div className="space-y-1.5 text-xs mono">
        {payload.map((entry) => (
          <div key={`${entry.name ?? "value"}`} className="flex items-center justify-between gap-4">
            <span className="text-muted-foreground">{entry.name}</span>
            <span className="font-semibold text-foreground">{entry.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function FleetHealthRing({ score }: { score: number }) {
  const r = 78;
  const c = 2 * Math.PI * r;
  const offset = c - (score / 100) * c;
  return (
    <div className="relative flex items-center justify-center">
      <svg width="200" height="200" className="-rotate-90">
        <defs>
          <linearGradient id="healthGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="oklch(0.66 0.24 22)" />
            <stop offset="50%" stopColor="oklch(0.82 0.16 85)" />
            <stop offset="100%" stopColor="oklch(0.72 0.17 162)" />
          </linearGradient>
        </defs>
        <circle cx="100" cy="100" r={r} stroke="rgba(255,255,255,0.06)" strokeWidth="14" fill="none" />
        <circle
          cx="100"
          cy="100"
          r={r}
          stroke="url(#healthGrad)"
          strokeWidth="14"
          fill="none"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={offset}
          className="health-ring"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <div className="text-5xl font-bold mono text-gradient">{score}</div>
        <div className="text-xs uppercase tracking-widest text-muted-foreground mt-1">Fleet Health</div>
      </div>
    </div>
  );
}

function Sparkline({ data, color }: { data: number[]; color: string }) {
  if (data.length === 0) {
    return <div className="w-full h-8" />;
  }

  const min = Math.min(...data);
  const max = Math.max(...data);
  const pts = data
    .map((v, i) => {
      const x = (i / Math.max(1, data.length - 1)) * 100;
      const y = 100 - ((v - min) / (max - min || 1)) * 100;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-8">
      <polyline points={pts} fill="none" stroke={color} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function MiniGauge({ value, max = 100, color }: { value: number; max?: number; color: string }) {
  const pct = Math.min(100, Math.max(0, (value / max) * 100));
  return (
    <svg viewBox="0 0 100 6" preserveAspectRatio="none" className="h-1.5 w-full overflow-hidden rounded-full bg-white/5">
      <rect x="0" y="0" width="100" height="6" rx="3" fill="rgba(255,255,255,0.06)" />
      <rect x="0" y="0" width={pct} height="6" rx="3" fill={color} className="gauge-fill" />
    </svg>
  );
}

function StatusBadge({ status }: { status: string }) {
  const dotColor =
    status === "critical"
      ? "bg-[var(--danger)]"
      : status === "warning"
        ? "bg-[var(--warning)]"
        : "bg-[var(--emerald)]";
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] uppercase tracking-wider border ${statusBg(status)}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${dotColor} pulse-dot`} />
      <span className={statusColor(status)}>{status}</span>
    </span>
  );
}

function formatNumber(value: number | null, digits: number): string {
  return value === null ? "–" : value.toFixed(digits);
}

function formatAge(seconds: number): string {
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return `${Math.round(seconds / 86400)}d ago`;
}

function ApiKeyForm({ onSubmit }: { onSubmit: (key: string) => void }) {
  const [key, setKey] = useState("");
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (key.trim()) onSubmit(key);
      }}
      className="flex gap-2"
    >
      <input
        type="password"
        value={key}
        onChange={(event) => setKey(event.target.value)}
        placeholder="API key"
        aria-label="API key"
        autoComplete="off"
        className="flex-1 min-w-0 px-3 py-2 rounded-lg glass mono text-sm"
      />
      <button
        type="submit"
        className="px-4 py-2 rounded-lg bg-[var(--cyan)]/20 border border-[var(--cyan)]/50 text-[var(--cyan)]"
      >
        Connect
      </button>
    </form>
  );
}

function formatKpiValue(label: string, value: number | null): string {
  if (value === null) {
    return "–";
  }
  if (label === "Inference") {
    return `${Math.round(value)}ms`;
  }
  if (label === "Avg RUL") {
    return `${Math.round(value)}`;
  }
  return `${Math.round(value)}`;
}

function getEngineLabels(data: RulSeriesPoint[]): string[] {
  if (data.length === 0) {
    return [];
  }
  return Object.keys(data[0]).filter((k) => k !== "cycle" && k !== "ciHigh" && k !== "ciLow");
}

function sliceByRange(points: RulSeriesPoint[], range: string): RulSeriesPoint[] {
  if (range === "All") {
    return points;
  }
  if (range === "7d") {
    return points.slice(-35);
  }
  return points.slice(-120);
}

export default function Dashboard() {
  const [now, setNow] = useState(new Date());
  const [tab, setTab] = useState<Tab>("Single Engine");
  const [range, setRange] = useState("30d");
  const [dataset] = useState("FD001");
  const [model, setModel] = useState("");
  const [dashboard, setDashboard] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [tabError, setTabError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const [activeEngines, setActiveEngines] = useState<Record<string, boolean>>({});
  const [tabLoading, setTabLoading] = useState(false);
  const [singleEngineSeries, setSingleEngineSeries] = useState<Array<{ cycle: number; rul: number; ciHigh: number; ciLow: number }>>([]);
  const [comparisonItems, setComparisonItems] = useState<ComparisonItem[]>([]);
  const [residualSeries, setResidualSeries] = useState<Array<{ cycle: number; residual: number }>>([]);
  const [healthSeries, setHealthSeries] = useState<Array<{ cycle: number; PC1: number; PC2: number; PC3: number }>>([]);
  const tabRequestId = useRef(0);

  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    const load = async () => {
      try {
        setLoading(true);
        setError(null);
        const payload = await fetchDashboardOverview({
          dataset,
          model: model || undefined,
          signal: controller.signal,
        });
        if (cancelled) {
          return;
        }
        setDashboard(payload);
        if (!model) {
          setModel(payload.active_model);
        }

        const labels = getEngineLabels(payload.rul_series);
        setActiveEngines((prev) => {
          if (Object.keys(prev).length > 0) {
            return prev;
          }
          return labels.reduce<Record<string, boolean>>((acc, label, index) => {
            acc[label] = index < 4;
            return acc;
          }, {});
        });
      } catch (e) {
        if (!cancelled) {
          // Clear the old data so one model's numbers never stay under another's name.
          setDashboard(null);
          setError(e instanceof Error ? e : new Error("Failed to load dashboard data"));
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    void load();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [dataset, model, reloadToken]);

  useEffect(() => {
    if (!dashboard) {
      return;
    }

    const refreshMs = Math.max(5, dashboard.refresh_seconds) * 1000;
    const timer = setInterval(() => {
      void fetchDashboardOverview({ dataset, model: model || undefined })
        .then((payload) => {
          setDashboard(payload);
        })
        .catch(() => {
          // Keep last successful payload on transient failures.
        });
    }, refreshMs);

    return () => clearInterval(timer);
  }, [dashboard, dataset, model]);

  const rulSeries = useMemo(
    () => sliceByRange(dashboard?.rul_series ?? [], range),
    [dashboard?.rul_series, range],
  );

  const engineLabels = useMemo(() => getEngineLabels(rulSeries), [rulSeries]);

  const primaryEngine = useMemo(
    () => engineLabels.find((label) => activeEngines[label]) ?? engineLabels[0],
    [activeEngines, engineLabels],
  );

  const selectedEngineId = useMemo(() => {
    if (!dashboard || !primaryEngine) {
      return undefined;
    }
    return dashboard.engines.find((engine) => engine.id === primaryEngine)?.engine_id;
  }, [dashboard, primaryEngine]);

  useEffect(() => {
    if (!dashboard) {
      return;
    }

    const controller = new AbortController();
    const requestId = ++tabRequestId.current;
    setTabLoading(true);
    setTabError(null);
    setSingleEngineSeries([]);
    setComparisonItems([]);
    setResidualSeries([]);
    setHealthSeries([]);

    const isCurrentRequest = () => requestId === tabRequestId.current && !controller.signal.aborted;
    const finishRequest = () => {
      if (isCurrentRequest()) {
        setTabLoading(false);
      }
    };
    const failRequest = (e: unknown) => {
      if (isCurrentRequest()) {
        setTabError(e instanceof Error ? e.message : "Failed to load this tab");
      }
    };

    if (tab === "Single Engine") {
      void fetchSingleEngine({
        dataset,
        model: model || undefined,
        engineId: selectedEngineId,
        limit: 220,
        signal: controller.signal,
      })
        .then((payload) => {
          if (isCurrentRequest()) {
            setSingleEngineSeries(payload.points);
          }
        })
        .catch(failRequest)
        .finally(finishRequest);
    } else if (tab === "Model Comparison") {
      void fetchModelComparison({ dataset, limit: 3, signal: controller.signal })
        .then((payload) => {
          if (isCurrentRequest()) {
            setComparisonItems(payload.items);
          }
        })
        .catch(failRequest)
        .finally(finishRequest);
    } else if (tab === "Residuals") {
      void fetchResiduals({
        dataset,
        model: model || undefined,
        engineId: selectedEngineId,
        limit: 220,
        signal: controller.signal,
      })
        .then((payload) => {
          if (isCurrentRequest()) {
            setResidualSeries(payload.residuals.map((point) => ({ cycle: point.cycle, residual: point.residual })));
          }
        })
        .catch(failRequest)
        .finally(finishRequest);
    } else {
      void fetchHealthIndex({
        dataset,
        model: model || undefined,
        engineId: selectedEngineId,
        limit: 220,
        signal: controller.signal,
      })
        .then((payload) => {
          if (isCurrentRequest()) {
            setHealthSeries(payload.points.map((point) => ({ cycle: point.cycle, PC1: point.pc1, PC2: point.pc2, PC3: point.pc3 })));
          }
        })
        .catch(failRequest)
        .finally(finishRequest);
    }

    return () => {
      controller.abort();
    };
  }, [dashboard, dataset, model, selectedEngineId, tab]);

  const exportKind: ExportKind =
    tab === "Single Engine"
      ? "single_engine"
      : tab === "Model Comparison"
        ? "model_comparison"
        : tab === "Residuals"
          ? "residuals"
          : "health_index";

  const exportCsv = () => {
    setTabError(null);
    downloadDashboardCsv({
      kind: exportKind,
      dataset,
      model: model || undefined,
      engineId: selectedEngineId,
      limit: 220,
    }).catch((e: unknown) => setTabError(e instanceof Error ? e.message : "Export failed"));
  };

  if (loading && !dashboard) {
    return (
      <div className="min-h-screen grid-bg flex items-center justify-center">
        <div className="glass-strong rounded-2xl p-8 text-center">
          <div className="text-sm uppercase tracking-widest text-muted-foreground mb-2">Loading Live Dashboard</div>
          <div className="mono text-lg">Connecting to backend API...</div>
        </div>
      </div>
    );
  }

  if (error && !dashboard) {
    const needsKey = error instanceof ApiError && error.status === 401;
    return (
      <div className="min-h-screen grid-bg flex items-center justify-center p-6">
        <div className="glass-strong rounded-2xl p-8 max-w-lg w-full text-center">
          <div className="text-sm uppercase tracking-widest text-[var(--danger)] mb-2">
            {needsKey ? "API Key Required" : "No Dashboard Data"}
          </div>
          <p className="text-sm text-muted-foreground mb-4">{error.message}</p>
          {needsKey ? (
            <ApiKeyForm
              onSubmit={(key) => {
                setApiKey(key);
                setReloadToken((v) => v + 1);
              }}
            />
          ) : (
            <button
              onClick={() => {
                setModel("");
                setReloadToken((v) => v + 1);
              }}
              className="px-4 py-2 rounded-lg bg-[var(--cyan)]/20 border border-[var(--cyan)]/50 text-[var(--cyan)]"
            >
              Retry
            </button>
          )}
        </div>
      </div>
    );
  }

  if (!dashboard) {
    return null;
  }

  const critical = dashboard.critical_engines;
  const stationarity = dashboard.stationarity;

  return (
    <div className="min-h-screen grid-bg">
      <header className="sticky top-0 z-50 glass-strong border-b border-white/5">
        <div className="max-w-[1600px] mx-auto px-6 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="relative w-10 h-10 rounded-xl bg-gradient-to-br from-[var(--cyan)] to-[var(--purple)] flex items-center justify-center glow-cyan">
              <Plane className="w-5 h-5 text-[#0a0e27]" />
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight">Turbofan Predictive Maintenance</h1>
              <p className="text-[11px] text-muted-foreground mono">NASA CMAPSS · {dashboard.active_model}</p>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-6">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-full glass">
              <span className="relative flex w-2 h-2">
                <span className="absolute inline-flex h-full w-full rounded-full bg-[var(--emerald)] opacity-60 animate-ping" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-[var(--emerald)]" />
              </span>
              <span className="text-xs uppercase tracking-wider">System Online</span>
            </div>
            <div className="text-right mono">
              <div className="text-sm">{now.toLocaleTimeString()}</div>
              <div className="text-[10px] text-muted-foreground">
                Predictions saved {formatAge(dashboard.predictions_age_seconds)}
              </div>
            </div>
            <button className="w-9 h-9 rounded-lg glass hover-lift flex items-center justify-center" aria-label="Settings">
              <Settings2 className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1600px] mx-auto p-6 space-y-6">
        <section className="grid grid-cols-2 md:grid-cols-4 gap-4 animate-fade-up">
          {dashboard.kpis.map((k, i) => {
            const iconMap: Record<string, typeof Plane> = {
              "Total Engines": Plane,
              Critical: AlertTriangle,
              "Avg RUL": Activity,
              Inference: Zap,
            };
            const Icon = iconMap[k.label] ?? Gauge;
            return (
              <div key={k.label} className={`glass rounded-2xl p-4 hover-lift ${delayClass(i * 60)}`}>
                <div className="flex items-start justify-between mb-3">
                  <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${KPI_TONES[k.label] ?? "tone-cyan"}`}>
                    <Icon className="w-4 h-4 text-current" />
                  </div>
                  <span className="text-[10px] uppercase tracking-widest text-muted-foreground">{k.label}</span>
                </div>
                <div className="flex items-end justify-between">
                  <div className="text-3xl font-bold mono">{formatKpiValue(k.label, k.value)}</div>
                  <div className="text-[11px] text-muted-foreground">{k.sub}</div>
                </div>
              </div>
            );
          })}
        </section>

        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-3 space-y-6">
            <div className="glass rounded-2xl p-6 animate-fade-up">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold uppercase tracking-wider">Fleet Health</h2>
                <ShieldCheck className="w-4 h-4 text-[var(--emerald)]" />
              </div>
              <FleetHealthRing score={dashboard.fleet_health_score} />
              <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                {[
                  { l: "Healthy", v: dashboard.fleet_buckets.healthy, tone: "emerald" },
                  { l: "Warning", v: dashboard.fleet_buckets.warning, tone: "warning" },
                  { l: "Critical", v: dashboard.fleet_buckets.critical, tone: "danger" },
                ].map((s) => (
                  <div key={s.l} className="rounded-lg py-2 glass">
                    <div className={`mono font-bold ${TONE_TEXT[s.tone]}`}>{s.v}</div>
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">{s.l}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className={`glass rounded-2xl p-6 animate-fade-up ${delayClass(80)}`}>
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold uppercase tracking-wider">Critical Engines</h2>
                <span className="px-2 py-0.5 rounded-full bg-[var(--danger)]/20 border border-[var(--danger)]/40 text-[10px] mono text-[var(--danger)]">
                  {critical.length} ALERTS
                </span>
              </div>
              <div className="space-y-2.5">
                {critical.slice(0, 3).map((e) => (
                  <div key={e.id} className={`group rounded-xl p-3 border ${statusBg(e.status)} hover-lift cursor-pointer`}>
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-sm font-semibold mono">{e.id}</div>
                        <div className="text-[10px] text-muted-foreground uppercase tracking-wider">RUL · {Math.round(e.rul)} cycles</div>
                      </div>
                      <div className="text-right">
                        <div className="flex items-center gap-1 text-[var(--danger)] text-xs mono">
                          <TrendingDown className="w-3 h-3" />
                          {formatNumber(e.trend, 2)}/cyc
                        </div>
                        <StatusBadge status={e.status} />
                      </div>
                    </div>
                    <MiniGauge value={e.rul} max={300} color="var(--danger)" />
                  </div>
                ))}
              </div>
            </div>

            <div className={`glass rounded-2xl p-6 animate-fade-up ${delayClass(160)}`}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">RUL Distribution</h2>
              <div className="space-y-3 mono text-xs">
                {[
                  { l: "Min", v: dashboard.rul_distribution.min, c: "var(--danger)" },
                  { l: "Q1", v: dashboard.rul_distribution.q1, c: "var(--warning)" },
                  { l: "Median", v: dashboard.rul_distribution.median, c: "var(--cyan)" },
                  { l: "Q3", v: dashboard.rul_distribution.q3, c: "var(--emerald)" },
                  { l: "Max", v: dashboard.rul_distribution.max, c: "var(--purple)" },
                ].map((s) => (
                  <div key={s.l} className="flex items-center gap-3">
                    <span className="w-14 text-muted-foreground uppercase text-[10px] tracking-wider">{s.l}</span>
                    <MiniGauge value={s.v} max={350} color={s.c} />
                    <span className="w-10 text-right font-bold">{Math.round(s.v)}</span>
                  </div>
                ))}
                <div className="pt-2 mt-2 border-t border-white/5 flex justify-between text-[10px] text-muted-foreground uppercase tracking-wider">
                  <span>Critical Threshold</span>
                  <span className="text-[var(--danger)] mono">&lt; 40 cycles</span>
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 space-y-6">
            <div className="glass-strong rounded-2xl p-6 animate-fade-up">
              <div className="flex items-center justify-between mb-5 flex-wrap gap-3">
                <div>
                  <h2 className="text-base font-bold flex items-center gap-2">
                    <Waves className="w-4 h-4 text-[var(--cyan)]" />
                    RUL Prediction · Time-Series
                  </h2>
                  <p className="text-xs text-muted-foreground mt-0.5">Operating cycles vs Remaining Useful Life</p>
                </div>
                <div className="flex items-center gap-1 p-1 rounded-lg glass">
                  {["7d", "30d", "All"].map((r) => (
                    <button
                      key={r}
                      onClick={() => setRange(r)}
                      className={`px-3 py-1 text-[11px] rounded-md uppercase tracking-wider transition ${
                        range === r ? "bg-[var(--cyan)]/20 text-[var(--cyan)]" : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {r}
                    </button>
                  ))}
                </div>
              </div>

              <div className="h-72">
                <ResponsiveContainer>
                  <AreaChart data={rulSeries} margin={{ top: 5, right: 10, left: -10, bottom: 0 }}>
                    <defs>
                      <linearGradient id="ci" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="oklch(0.82 0.17 215)" stopOpacity={0.25} />
                        <stop offset="100%" stopColor="oklch(0.82 0.17 215)" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10, fontFamily: "monospace" }} />
                    <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10, fontFamily: "monospace" }} />
                    <Tooltip content={<ChartTooltip />} />
                    <ReferenceLine
                      y={40}
                      stroke="oklch(0.66 0.24 22)"
                      strokeDasharray="4 4"
                      label={{ value: "Critical", fill: "oklch(0.66 0.24 22)", fontSize: 10, position: "right" }}
                    />
                    <Area type="monotone" dataKey="ciHigh" stroke="none" fill="url(#ci)" />
                    <Area type="monotone" dataKey="ciLow" stroke="none" fill="rgba(10,14,39,1)" />
                    {engineLabels.map((engine, index) =>
                      activeEngines[engine] ? (
                        <Line
                          key={engine}
                          type="monotone"
                          dataKey={engine}
                          stroke={ENGINE_COLORS[index % ENGINE_COLORS.length]}
                          strokeWidth={2.2}
                          dot={false}
                        />
                      ) : null,
                    )}
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="flex flex-wrap gap-2 mt-3">
                {engineLabels.map((id, index) => (
                  <button
                    key={id}
                    onClick={() => setActiveEngines((p) => ({ ...p, [id]: !p[id] }))}
                    className={`flex items-center gap-2 px-3 py-1.5 rounded-full glass text-xs mono transition ${
                      activeEngines[id] ? "opacity-100" : "opacity-40"
                    }`}
                  >
                      <span className={`w-2 h-2 rounded-full bg-current engine-dot-shadow ${ENGINE_COLOR_CLASSES[index % ENGINE_COLOR_CLASSES.length]}`} />
                    {id}
                  </button>
                ))}
              </div>
            </div>

            <div className={`glass rounded-2xl p-6 animate-fade-up ${delayClass(100)}`}>
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold uppercase tracking-wider flex items-center gap-2">
                  <Gauge className="w-4 h-4 text-[var(--purple)]" />
                  Sensor Health
                </h2>
                <span className="text-[10px] text-muted-foreground mono">{dashboard.sensor_health.length} sensors from live stream</span>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {dashboard.sensor_health.map((s) => (
                  <div key={s.name} className={`rounded-xl p-3 border ${healthBg(s.health)} hover-lift`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[11px] mono font-bold">{s.name}</span>
                      {s.trend === "up" ? (
                        <TrendingUp className="w-3 h-3 text-[var(--emerald)]" />
                      ) : (
                        <TrendingDown className="w-3 h-3 text-[var(--warning)]" />
                      )}
                    </div>
                    <div className="text-[9px] text-muted-foreground uppercase tracking-wider truncate">{s.label}</div>
                    <div className="mt-2 flex items-baseline gap-1">
                      <span className="mono text-sm font-bold">{s.value.toFixed(2)}</span>
                      <span className="text-[9px] text-muted-foreground">{s.unit}</span>
                    </div>
                    <MiniGauge
                      value={s.gauge}
                      color={s.health === "crit" ? "var(--danger)" : s.health === "warn" ? "var(--warning)" : "var(--emerald)"}
                    />
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="lg:col-span-3 space-y-6">
            <div className="glass rounded-2xl p-6 animate-fade-up">
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">Model Performance</h2>
              <div className="grid grid-cols-2 gap-3">
                {dashboard.model_metrics.map((m) => (
                  <div key={m.label} className="rounded-xl p-3 glass hover-lift">
                    <div className="text-[10px] uppercase tracking-widest text-muted-foreground mb-1">{m.label}</div>
                    <div className={`mono text-xl font-bold ${METRIC_TONES[m.label] ?? "tone-cyan"}`}>
                      {formatNumber(m.value, m.label === "R²" ? 3 : 2)}
                    </div>
                    <Sparkline data={m.trend} color={m.color} />
                  </div>
                ))}
              </div>
            </div>

            <div className={`glass rounded-2xl p-6 animate-fade-up ${delayClass(80)}`}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">Stationarity</h2>
              <div className="space-y-3">
                <div className="flex items-center justify-between p-3 rounded-xl glass">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-muted-foreground">ADF Test</div>
                    <div className="mono text-sm">p = {formatNumber(stationarity.adf_pvalue, 3)}</div>
                  </div>
                  <span
                    className={`px-2 py-1 text-[10px] uppercase tracking-wider rounded-full border ${
                      stationarity.adf_status === null
                        ? "glass text-muted-foreground"
                        : stationarity.adf_status === "stationary"
                        ? "bg-[var(--emerald)]/15 border-[var(--emerald)]/40 text-[var(--emerald)]"
                        : "bg-[var(--danger)]/15 border-[var(--danger)]/40 text-[var(--danger)]"
                    }`}
                  >
                    {stationarity.adf_status ?? "no data"}
                  </span>
                </div>
                <div className="flex items-center justify-between p-3 rounded-xl glass">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-muted-foreground">KPSS Test</div>
                    <div className="mono text-sm">p = {formatNumber(stationarity.kpss_pvalue, 3)}</div>
                  </div>
                  <span
                    className={`px-2 py-1 text-[10px] uppercase tracking-wider rounded-full border ${
                      stationarity.kpss_status === null
                        ? "glass text-muted-foreground"
                        : stationarity.kpss_status === "stationary"
                        ? "bg-[var(--emerald)]/15 border-[var(--emerald)]/40 text-[var(--emerald)]"
                        : stationarity.kpss_status === "borderline"
                          ? "bg-[var(--warning)]/15 border-[var(--warning)]/40 text-[var(--warning)]"
                          : "bg-[var(--danger)]/15 border-[var(--danger)]/40 text-[var(--danger)]"
                    }`}
                  >
                    {stationarity.kpss_status ?? "no data"}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 pt-2">
                  <div className="text-center p-2 rounded-lg glass">
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">ACF Lag</div>
                    <div className="mono text-sm">{stationarity.acf_lag ?? "–"}</div>
                  </div>
                  <div className="text-center p-2 rounded-lg glass">
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">PACF Lag</div>
                    <div className="mono text-sm">{stationarity.pacf_lag ?? "–"}</div>
                  </div>
                </div>
              </div>
            </div>

            <div className={`glass rounded-2xl p-6 animate-fade-up ${delayClass(160)}`}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4 flex items-center gap-2">
                <Cpu className="w-4 h-4 text-[var(--cyan)]" /> Active Model
              </h2>
              <div className="space-y-2 mb-4">
                {dashboard.available_models.map((m) => (
                  <button
                    key={m}
                    onClick={() => setModel(m)}
                    className={`w-full text-left p-2.5 rounded-lg border text-xs transition ${
                      model === m
                        ? "bg-[var(--cyan)]/15 border-[var(--cyan)]/50 text-[var(--cyan)] glow-cyan"
                        : "glass hover:border-white/20"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold">{m}</span>
                      {model === m && <span className="w-1.5 h-1.5 rounded-full bg-[var(--cyan)] pulse-dot" />}
                    </div>
                  </button>
                ))}
              </div>
              <div className="text-[10px] text-muted-foreground space-y-1 mono mb-4">
                <div className="flex justify-between"><span>Trained On</span><span>{dashboard.model_stats.trained_on ?? "–"}</span></div>
                <div className="flex justify-between"><span>Split</span><span>{dashboard.model_stats.split ?? "–"}</span></div>
                <div className="flex justify-between"><span>Params</span><span>{dashboard.model_stats.params?.toLocaleString() ?? "–"}</span></div>
              </div>
              <button className="w-full py-2.5 rounded-xl bg-gradient-to-r from-[var(--cyan)] to-[var(--purple)] text-[#0a0e27] font-semibold text-sm flex items-center justify-center gap-2 hover-lift glow-cyan">
                <Power className="w-4 h-4" /> Run Inference
              </button>
            </div>
          </div>
        </section>

        <section className="glass-strong rounded-2xl p-6 animate-fade-up">
          <div className="flex items-center justify-between mb-5 flex-wrap gap-3">
            <div className="flex gap-1 p-1 rounded-xl glass overflow-x-auto">
              {TABS.map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={`px-4 py-2 text-xs uppercase tracking-wider rounded-lg whitespace-nowrap transition ${
                    tab === t ? "bg-[var(--purple)]/20 text-[var(--purple)]" : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
            <button
              onClick={exportCsv}
              className="flex items-center gap-2 px-4 py-2 rounded-xl glass hover-lift text-xs uppercase tracking-wider"
            >
              <Download className="w-3.5 h-3.5" /> Export CSV
            </button>
          </div>

          <div className="h-64">
            {tabLoading && <div className="text-xs text-muted-foreground mono mb-2">Loading {tab} data...</div>}
            {tabError && <div role="alert" className="text-xs text-[var(--danger)] mono mb-2">{tabError}</div>}
            {tab === "Single Engine" && (
              primaryEngine ? (
                singleEngineSeries.length > 0 ? (
                  <ResponsiveContainer>
                    <LineChart data={singleEngineSeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                      <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                      <Tooltip content={<ChartTooltip />} />
                      <Line type="monotone" dataKey="rul" stroke="oklch(0.82 0.17 215)" strokeWidth={2.5} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center rounded-xl glass border border-dashed border-white/10 text-center px-6">
                    <div>
                      <div className="text-sm font-semibold mb-1">No single-engine series available</div>
                      <p className="text-xs text-muted-foreground">The backend returned no points for the selected engine.</p>
                    </div>
                  </div>
                )
              ) : (
                <div className="h-full flex items-center justify-center rounded-xl glass border border-dashed border-white/10 text-center px-6">
                  <div>
                    <div className="text-sm font-semibold mb-1">No engine selected</div>
                    <p className="text-xs text-muted-foreground">Choose a visible engine on the fleet chart to load the drilldown.</p>
                  </div>
                </div>
              )
            )}

            {tab === "Model Comparison" && (
              comparisonItems.length > 0 ? (
                <div className="grid grid-cols-3 gap-4 h-full">
                  {comparisonItems.map((m) => (
                    <div key={m.name} className="glass rounded-xl p-4 flex flex-col justify-between">
                      <div>
                        <div className="text-xs uppercase tracking-wider text-muted-foreground">{m.name}</div>
                        <div className="mono text-3xl font-bold mt-2 text-gradient">{m.rmse.toFixed(2)}</div>
                        <div className="text-[10px] text-muted-foreground">RMSE</div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="h-full flex items-center justify-center rounded-xl glass border border-dashed border-white/10 text-center px-6">
                  <div>
                    <div className="text-sm font-semibold mb-1">No comparison data available</div>
                    <p className="text-xs text-muted-foreground">The backend did not return any model rows for this dataset.</p>
                  </div>
                </div>
              )
            )}

            {tab === "Residuals" && (
              residualSeries.length > 0 ? (
                <ResponsiveContainer>
                  <AreaChart data={residualSeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                    <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                    <ReferenceLine y={0} stroke="rgba(255,255,255,0.2)" />
                    <Area type="monotone" dataKey="residual" stroke="oklch(0.65 0.22 295)" fill="oklch(0.65 0.22 295 / 0.2)" />
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center rounded-xl glass border border-dashed border-white/10 text-center px-6">
                  <div>
                    <div className="text-sm font-semibold mb-1">No residual data available</div>
                    <p className="text-xs text-muted-foreground">This model/engine combination returned an empty residual series.</p>
                  </div>
                </div>
              )
            )}

            {tab === "Health Index" && (
              healthSeries.length > 0 ? (
                <ResponsiveContainer>
                  <LineChart data={healthSeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                    <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                    <Tooltip content={<ChartTooltip />} />
                    <Line type="monotone" dataKey="PC1" stroke="oklch(0.72 0.17 162)" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="PC2" stroke="oklch(0.82 0.16 85)" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="PC3" stroke="oklch(0.65 0.22 295)" strokeWidth={2} dot={false} />
                    <Legend />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center rounded-xl glass border border-dashed border-white/10 text-center px-6">
                  <div>
                    <div className="text-sm font-semibold mb-1">No health-index data available</div>
                    <p className="text-xs text-muted-foreground">The backend returned no PCA health points for the selected engine.</p>
                  </div>
                </div>
              )
            )}
          </div>
        </section>

        <footer className="text-center text-[10px] text-muted-foreground py-4 mono uppercase tracking-widest">
          NASA CMAPSS · Predictive Maintenance Engine · Live Backend Mode
        </footer>
      </main>
    </div>
  );
}
