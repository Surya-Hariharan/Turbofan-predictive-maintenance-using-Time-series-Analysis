import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Download, OctagonAlert, Plane } from "lucide-react";
import { useState, type FormEvent, type ReactNode } from "react";

import {
  ApiError,
  DATASETS,
  MODELS,
  downloadEngineCsv,
  fetchEngine,
  fetchHealth,
  fetchOverview,
  hasApiKey,
  saveApiKey,
  type EngineSummary,
  type Overview,
  type Selection,
  type Sensor,
  type Status,
} from "./api";
import { CRITICAL_RUL, HealthIndexChart, Leaderboard, RulChart } from "./charts";

const REFRESH_MS = 60_000;
const STATUS = {
  critical: { icon: OctagonAlert, color: "text-critical" },
  warning: { icon: AlertTriangle, color: "text-warning" },
  healthy: { icon: CheckCircle2, color: "text-healthy" },
} as const;

function formatAge(seconds: number): string {
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} days ago`;
}

function Panel({
  title,
  note,
  action,
  children,
}: {
  title: string;
  note?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          <h2 className="font-semibold">{title}</h2>
          {note && <p className="text-xs text-muted">{note}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function Tile({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="panel">
      <div className="text-sm text-muted">{label}</div>
      <div className="text-3xl font-semibold">{value}</div>
      <div className="text-xs text-muted">{note}</div>
    </div>
  );
}

function StatusLabel({ status }: { status: Status }) {
  const { icon: Icon, color } = STATUS[status];
  return (
    <span className="inline-flex items-center gap-1.5 capitalize">
      <Icon aria-hidden className={`size-4 ${color}`} />
      {status}
    </span>
  );
}

function ApiKeyForm({ onSaved }: { onSaved: () => void }) {
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    saveApiKey(String(new FormData(event.currentTarget).get("key")));
    onSaved();
  };
  return (
    <form onSubmit={submit} className="mt-4 flex gap-2">
      <input
        name="key"
        type="password"
        required
        autoComplete="off"
        aria-label="API key"
        placeholder="API key"
        className="control flex-1"
      />
      <button className="control">Connect</button>
    </form>
  );
}

function Problem({ error, onRetry }: { error: Error; onRetry: () => void }) {
  const needsKey = error instanceof ApiError && error.status === 401;
  const offline = !(error instanceof ApiError);
  return (
    <section role="alert" className="panel mx-auto mt-16 max-w-md">
      <h2 className="font-semibold">
        {needsKey ? "Enter your API key" : offline ? "The API is not reachable" : "No data to show"}
      </h2>
      <p className="mt-1 text-sm text-muted">
        {needsKey
          ? `${hasApiKey() ? "That key was not accepted. " : ""}It is the value of RUL_API_KEY in the server's .env file.`
          : offline
            ? "Start it with: uvicorn src.api.main:app"
            : error.message}
      </p>
      {needsKey ? (
        <ApiKeyForm onSaved={onRetry} />
      ) : (
        <button onClick={onRetry} className="control mt-4">
          Try again
        </button>
      )}
    </section>
  );
}

function EngineList({
  engines,
  selected,
  onSelect,
}: {
  engines: EngineSummary[];
  selected: number;
  onSelect: (id: number) => void;
}) {
  const [filter, setFilter] = useState<Status | "all">("all");
  const shown = engines.filter((engine) => filter === "all" || engine.status === filter);
  return (
    <Panel
      title="Engines"
      note="At the last recorded cycle, lowest predicted RUL first"
      action={
        <select
          aria-label="Filter by status"
          value={filter}
          onChange={(event) => setFilter(event.target.value as Status | "all")}
          className="control"
        >
          <option value="all">All</option>
          <option value="critical">Critical</option>
          <option value="warning">Warning</option>
          <option value="healthy">Healthy</option>
        </select>
      }
    >
      <div className="max-h-[44rem] overflow-y-auto">
        <table className="w-full text-sm tabular-nums">
          <thead className="sticky top-0 bg-[#161b36] text-left text-xs text-muted">
            <tr>
              <th className="p-2 font-normal">Engine</th>
              <th className="p-2 font-normal">Status</th>
              <th className="p-2 text-right font-normal">Predicted</th>
              <th className="p-2 text-right font-normal">True</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((engine) => (
              <tr
                key={engine.engine_id}
                onClick={() => onSelect(engine.engine_id)}
                className={`cursor-pointer border-t border-line hover:bg-white/5 ${
                  engine.engine_id === selected ? "bg-white/10" : ""
                }`}
              >
                <td className="p-2">
                  <button aria-pressed={engine.engine_id === selected}>#{engine.engine_id}</button>
                </td>
                <td className="p-2">
                  <StatusLabel status={engine.status} />
                </td>
                <td className="p-2 text-right">{engine.rul.toFixed(0)}</td>
                <td className="p-2 text-right text-muted">{engine.rul_true.toFixed(0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {shown.length === 0 && <p className="p-4 text-sm text-muted">No engine has this status.</p>}
      </div>
    </Panel>
  );
}

function SensorTable({ sensors }: { sensors: Sensor[] }) {
  return (
    <table className="w-full text-sm tabular-nums">
      <thead className="text-left text-xs text-muted">
        <tr>
          <th className="p-2 font-normal">Sensor</th>
          <th className="p-2 text-right font-normal">Latest</th>
          <th className="p-2 text-right font-normal">Shift</th>
        </tr>
      </thead>
      <tbody>
        {sensors.map((sensor) => (
          <tr key={sensor.name} className="border-t border-line">
            <td className="p-2">
              {sensor.label} <span className="text-muted">{sensor.name}</span>
            </td>
            <td className="p-2 text-right whitespace-nowrap">
              {sensor.value.toLocaleString("en", { maximumFractionDigits: 2 })} {sensor.unit}
            </td>
            <td className="p-2 text-right whitespace-nowrap">
              {sensor.drift >= 0 ? "+" : "−"}
              {Math.abs(sensor.drift).toFixed(1)} SD
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function EngineView({
  selection,
  overview,
  engine,
}: {
  selection: Selection;
  overview: Overview;
  engine: EngineSummary;
}) {
  const [exportError, setExportError] = useState<string | null>(null);
  const detail = useQuery({
    queryKey: ["engine", selection, engine.engine_id],
    queryFn: ({ signal }) => fetchEngine(selection, engine.engine_id, signal),
  });
  const { max_rul: maxRul, interval } = overview.model_info;
  const exportCsv = () => {
    setExportError(null);
    downloadEngineCsv(selection, engine.engine_id).catch((error: Error) =>
      setExportError(error.message),
    );
  };

  if (detail.isError) return <Problem error={detail.error} onRetry={() => void detail.refetch()} />;
  if (!detail.data) return <div className="panel text-sm text-muted">Loading engine…</div>;
  const { points, sensors, stationarity } = detail.data;
  return (
    <div className="space-y-6">
      <Panel
        title={`Engine #${engine.engine_id}`}
        note={
          <>
            {engine.cycle} cycles recorded · <StatusLabel status={engine.status} />
          </>
        }
        action={
          <button onClick={exportCsv} className="control flex items-center gap-2">
            <Download aria-hidden className="size-4" /> CSV
          </button>
        }
      >
        {exportError && (
          <p role="alert" className="mb-2 text-sm">
            Export failed: {exportError}
          </p>
        )}
        <RulChart points={points} maxRul={maxRul} interval={interval} />
      </Panel>
      <div className="grid gap-6 xl:grid-cols-2">
        <Panel title="Health index" note="About 1 when new and about 0 at failure">
          <HealthIndexChart points={points} />
          <p className="mt-2 text-xs text-muted">
            {stationarity
              ? `Trend tests: ${stationarity.verdict} (ADF p = ${stationarity.adf_p.toFixed(3)}, KPSS p = ${stationarity.kpss_p.toFixed(3)})`
              : "Too few cycles for trend tests."}
          </p>
        </Panel>
        <Panel
          title="Sensors"
          note="Shift from this engine's first cycles, in standard deviations of the training data"
        >
          <SensorTable sensors={sensors} />
        </Panel>
      </div>
    </div>
  );
}

function Fleet({ selection, overview }: { selection: Selection; overview: Overview }) {
  const [engineId, setEngineId] = useState<number | null>(null);
  const engine =
    overview.engines.find((item) => item.engine_id === engineId) ?? overview.engines[0];
  const { metrics, counts, model_info: info } = overview;
  return (
    <>
      {overview.outdated && (
        <p role="status" className="panel text-sm">
          The model was retrained after these predictions were made. Run scripts/predict.py to
          update them.
        </p>
      )}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Tile
          label="Test engines"
          value={String(overview.engines.length)}
          note={`${counts.healthy} healthy`}
        />
        <Tile
          label="Critical"
          value={String(counts.critical)}
          note={`below ${CRITICAL_RUL} cycles, ${counts.warning} more in warning`}
        />
        <Tile label="Average predicted RUL" value={overview.average_rul.toFixed(0)} note="cycles" />
        <Tile
          label="Test RMSE"
          value={metrics.rmse.toFixed(1)}
          note={`cycles · MAE ${metrics.mae.toFixed(1)} · R² ${metrics.r2.toFixed(2)} · NASA ${metrics.nasa.toFixed(0)}`}
        />
      </div>
      <div className="grid gap-6 lg:grid-cols-[24rem_1fr]">
        <EngineList engines={overview.engines} selected={engine.engine_id} onSelect={setEngineId} />
        <EngineView selection={selection} overview={overview} engine={engine} />
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <Panel
          title="Model comparison"
          note="Test RMSE in cycles, mean ± SD over the benchmark seeds. Lower is better."
        >
          {overview.leaderboard.length > 0 ? (
            <Leaderboard rows={overview.leaderboard} current={selection.model} />
          ) : (
            <p className="text-sm text-muted">Run scripts/benchmark.py to fill this in.</p>
          )}
        </Panel>
        <Panel title="Selected model">
          <dl className="grid grid-cols-2 gap-y-2 text-sm">
            <dt className="text-muted">Trained</dt>
            <dd>{new Date(info.trained_at).toLocaleString()}</dd>
            <dt className="text-muted">Seed</dt>
            <dd>{info.seed}</dd>
            <dt className="text-muted">Parameters</dt>
            <dd>{info.parameters.toLocaleString("en")}</dd>
            <dt className="text-muted">Input window</dt>
            <dd>{info.window_size} cycles</dd>
            <dt className="text-muted">Error range</dt>
            <dd>
              ± {info.error_band.toFixed(1)} cycles ({Math.round(info.interval * 100)}% of
              validation errors)
            </dd>
          </dl>
        </Panel>
      </div>
    </>
  );
}

export function Dashboard() {
  const queryClient = useQueryClient();
  const [selection, setSelection] = useState<Selection>({ dataset: "FD001", model: "bilstm" });
  const health = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    refetchInterval: 15_000,
  });
  const overview = useQuery({
    queryKey: ["fleet", selection],
    queryFn: ({ signal }) => fetchOverview(selection, signal),
    refetchInterval: REFRESH_MS,
  });
  const connection = health.isPending
    ? "Connecting"
    : health.isError
      ? "API offline"
      : "API online";
  const data = overview.data;

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center gap-3">
        <Plane aria-hidden className="size-6 text-predicted" />
        <div className="mr-auto">
          <h1 className="text-lg font-semibold">Turbofan remaining useful life</h1>
          <p role="status" className="text-xs text-muted">
            {connection}
            {data && ` · predictions saved ${formatAge(data.predictions_age_seconds)}`}
          </p>
        </div>
        <select
          aria-label="Dataset"
          value={selection.dataset}
          onChange={(event) =>
            setSelection({ ...selection, dataset: event.target.value as Selection["dataset"] })
          }
          className="control"
        >
          {DATASETS.map((dataset) => (
            <option key={dataset}>{dataset}</option>
          ))}
        </select>
        <select
          aria-label="Model"
          value={selection.model}
          onChange={(event) =>
            setSelection({ ...selection, model: event.target.value as Selection["model"] })
          }
          className="control"
        >
          {Object.entries(MODELS).map(([value, name]) => (
            <option key={value} value={value}>
              {name}
            </option>
          ))}
        </select>
      </header>
      {overview.isError ? (
        <Problem error={overview.error} onRetry={() => void queryClient.invalidateQueries()} />
      ) : data ? (
        <Fleet
          key={`${selection.dataset}-${selection.model}`}
          selection={selection}
          overview={data}
        />
      ) : (
        <p className="panel text-sm text-muted">Loading predictions…</p>
      )}
    </div>
  );
}
