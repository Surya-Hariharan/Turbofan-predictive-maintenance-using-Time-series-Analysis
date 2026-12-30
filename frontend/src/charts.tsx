import type { ReactNode } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { EnginePoint, LeaderboardRow } from "./api";

export const CRITICAL_RUL = 40;
const AXIS = {
  stroke: "var(--color-line)",
  tick: { fill: "var(--color-muted)", fontSize: 12 },
  tickLine: false,
} as const;
const GRID = <CartesianGrid stroke="var(--color-line)" vertical={false} />;
const CYCLE_AXIS = (
  <XAxis
    dataKey="cycle"
    type="number"
    domain={["dataMin", "dataMax"]}
    label={{
      value: "Cycle",
      position: "bottom",
      offset: 0,
      fill: "var(--color-muted)",
      fontSize: 12,
    }}
    {...AXIS}
  />
);
const CHART_MARGIN = { top: 8, right: 12, left: -12, bottom: 16 };
const LINE = { strokeWidth: 2, dot: false, isAnimationActive: false } as const;
const TOOLTIP_STYLE = {
  background: "#161b36",
  border: "1px solid var(--color-line)",
  borderRadius: 8,
  fontSize: 13,
};

function LegendKey({
  color,
  band,
  children,
}: {
  color: string;
  band?: boolean;
  children: ReactNode;
}) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        aria-hidden
        className={band ? "h-3 w-4 rounded-sm opacity-25" : "h-0.5 w-4"}
        style={{ background: color }}
      />
      {children}
    </span>
  );
}

function formatRange(value: unknown): string {
  return (Array.isArray(value) ? value : [value])
    .map((item) => Number(item).toFixed(0))
    .join(" – ");
}

const cycleLabel = (cycle: ReactNode) => `Cycle ${cycle}`;

export function RulChart(props: { points: EnginePoint[]; maxRul: number; interval: number }) {
  const { points, maxRul, interval } = props;
  const data = points.map((point) => ({
    cycle: point.cycle,
    band: [point.low, point.high],
    predicted: point.rul,
    actual: Math.min(point.rul_true, maxRul),
  }));
  const bandName = `Range holding ${Math.round(interval * 100)}% of validation errors`;
  const actualName = `True RUL, capped at ${maxRul}`;
  return (
    <figure>
      <figcaption className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <LegendKey color="var(--color-predicted)">Predicted RUL</LegendKey>
        <LegendKey color="var(--color-actual)">{actualName}</LegendKey>
        <LegendKey color="var(--color-predicted)" band>
          {bandName}
        </LegendKey>
      </figcaption>
      <div className="h-72">
        <ResponsiveContainer>
          <ComposedChart data={data} margin={CHART_MARGIN}>
            {GRID}
            {CYCLE_AXIS}
            <YAxis domain={[0, "auto"]} {...AXIS} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              formatter={formatRange}
              labelFormatter={cycleLabel}
            />
            <Area
              dataKey="band"
              name={bandName}
              fill="var(--color-predicted)"
              fillOpacity={0.14}
              stroke="none"
              activeDot={false}
              isAnimationActive={false}
            />
            <ReferenceLine
              y={CRITICAL_RUL}
              stroke="var(--color-muted)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
              label={{
                value: `Critical below ${CRITICAL_RUL}`,
                position: "insideBottomLeft",
                fill: "var(--color-muted)",
                fontSize: 12,
              }}
            />
            <Line dataKey="actual" name={actualName} stroke="var(--color-actual)" {...LINE} />
            <Line
              dataKey="predicted"
              name="Predicted RUL"
              stroke="var(--color-predicted)"
              {...LINE}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}

export function HealthIndexChart({ points }: { points: EnginePoint[] }) {
  const values = points.map((point) => point.health_index);
  const bottom = Math.floor(Math.min(0, ...values) * 2);
  const top = Math.ceil(Math.max(1, ...values) * 2);
  const ticks = Array.from({ length: top - bottom + 1 }, (_, step) => (bottom + step) / 2);
  return (
    <div className="h-48">
      <ResponsiveContainer>
        <ComposedChart data={points} margin={CHART_MARGIN}>
          {GRID}
          {CYCLE_AXIS}
          <YAxis
            domain={[ticks[0], ticks[ticks.length - 1]]}
            ticks={ticks}
            tickFormatter={(value: number) => value.toFixed(1)}
            {...AXIS}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(value) => Number(value).toFixed(2)}
            labelFormatter={cycleLabel}
          />
          <Line
            dataKey="health_index"
            name="Health index"
            stroke="var(--color-predicted)"
            {...LINE}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

const NAMES: Record<string, string> = {
  bilstm: "BiLSTM",
  cnn_lstm: "CNN-LSTM",
  ridge: "Ridge regression",
  mean: "Constant guess",
};

/** Horizontal bars. The numbers beside them make a separate table unnecessary. */
export function Leaderboard({ rows, current }: { rows: LeaderboardRow[]; current: string }) {
  const longest = Math.max(...rows.map((row) => row.rmse_mean));
  return (
    <table className="w-full text-sm">
      <tbody>
        {rows.map((row) => (
          <tr key={row.name}>
            <th
              scope="row"
              className={`w-36 py-1.5 text-left ${row.name === current ? "" : "font-normal"}`}
            >
              {NAMES[row.name] ?? row.name}
            </th>
            <td>
              <div
                className="h-3 rounded-r bg-predicted"
                style={{
                  width: `${(row.rmse_mean / longest) * 100}%`,
                  opacity: row.name === current ? 1 : 0.5,
                }}
              />
            </td>
            <td className="w-28 pl-3 text-right whitespace-nowrap tabular-nums">
              {row.rmse_mean.toFixed(1)}
              {row.rmse_std !== null && (
                <span className="text-muted"> ± {row.rmse_std.toFixed(1)}</span>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
