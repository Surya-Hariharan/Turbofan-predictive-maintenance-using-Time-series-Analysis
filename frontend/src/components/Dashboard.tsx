import { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertTriangle, Cpu, Download, Gauge, Plane, Power,
  Settings2, ShieldCheck, TrendingDown, TrendingUp, Waves, Zap,
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

// ─── Mock data ────────────────────────────────────────────────────────────────
const ENGINES = [
  { id: "FD-001", rul: 18, status: "critical", trend: -2.1 },
  { id: "FD-014", rul: 27, status: "critical", trend: -1.4 },
  { id: "FD-022", rul: 41, status: "warning",  trend: -0.9 },
  { id: "FD-008", rul: 96, status: "healthy",  trend: -0.3 },
  { id: "FD-031", rul: 142, status: "healthy", trend: -0.2 },
  { id: "FD-045", rul: 168, status: "healthy", trend: -0.1 },
];

const SENSORS = [
  { name: "T2",   label: "Fan Inlet Temp",   value: 518.67, unit: "°R", trend: "up",   health: "good"  },
  { name: "T24",  label: "LPC Outlet Temp",  value: 642.71, unit: "°R", trend: "up",   health: "warn"  },
  { name: "T30",  label: "HPC Outlet Temp",  value: 1592.3, unit: "°R", trend: "down", health: "good"  },
  { name: "T50",  label: "LPT Outlet Temp",  value: 1408.9, unit: "°R", trend: "up",   health: "crit"  },
  { name: "P2",   label: "Fan Inlet Press",  value: 14.62,  unit: "psi", trend: "down", health: "good" },
  { name: "P15",  label: "Bypass Press",     value: 21.61,  unit: "psi", trend: "up",   health: "good" },
  { name: "Nf",   label: "Fan Speed",        value: 2388.0, unit: "rpm", trend: "down", health: "warn" },
  { name: "Nc",   label: "Core Speed",       value: 9046.2, unit: "rpm", trend: "up",   health: "good" },
];

function buildSeries() {
  const points = 60;
  return Array.from({ length: points }, (_, i) => {
    const cycle = i * 5;
    const fd001 = Math.max(0, 220 - cycle * 3.4 - Math.sin(i / 4) * 8);
    const fd014 = Math.max(0, 240 - cycle * 3.1 - Math.cos(i / 5) * 6);
    const fd022 = Math.max(0, 260 - cycle * 2.6 - Math.sin(i / 3) * 5);
    const fd008 = Math.max(0, 290 - cycle * 1.6 - Math.cos(i / 6) * 4);
    return {
      cycle,
      "FD-001": +fd001.toFixed(1),
      "FD-014": +fd014.toFixed(1),
      "FD-022": +fd022.toFixed(1),
      "FD-008": +fd008.toFixed(1),
      ciHigh: +fd001.toFixed(1) + 14,
      ciLow:  Math.max(0, +fd001.toFixed(1) - 14),
    };
  });
}

const RUL_SERIES = buildSeries();

const MODEL_METRICS = [
  { label: "RMSE", value: "11.42", trend: [13.1, 12.6, 12.0, 11.8, 11.5, 11.42], color: "var(--cyan)" },
  { label: "MAE",  value: "8.31",  trend: [10.2, 9.6, 9.1, 8.7, 8.5, 8.31], color: "var(--purple)" },
  { label: "R²",   value: "0.94",  trend: [0.86, 0.88, 0.91, 0.92, 0.93, 0.94], color: "var(--emerald)" },
  { label: "NASA", value: "287",   trend: [410, 380, 340, 310, 295, 287], color: "var(--warning)" },
];

const TABS = ["Single Engine", "Model Comparison", "Residuals", "Health Index"] as const;
type Tab = typeof TABS[number];

// ─── Helpers ──────────────────────────────────────────────────────────────────
const statusColor = (s: string) =>
  s === "critical" ? "text-[var(--danger)]" :
  s === "warning"  ? "text-[var(--warning)]" : "text-[var(--emerald)]";

const statusBg = (s: string) =>
  s === "critical" ? "bg-[var(--danger)]/15 border-[var(--danger)]/40" :
  s === "warning"  ? "bg-[var(--warning)]/15 border-[var(--warning)]/40" :
                     "bg-[var(--emerald)]/15 border-[var(--emerald)]/40";

const healthBg = (h: string) =>
  h === "crit" ? "bg-[var(--danger)]/10 border-[var(--danger)]/30" :
  h === "warn" ? "bg-[var(--warning)]/10 border-[var(--warning)]/30" :
                 "bg-[var(--emerald)]/10 border-[var(--emerald)]/30";

// ─── Subcomponents ────────────────────────────────────────────────────────────
function FleetHealthRing({ score }: { score: number }) {
  const r = 78, c = 2 * Math.PI * r;
  const offset = c - (score / 100) * c;
  return (
    <div className="relative flex items-center justify-center">
      <svg width="200" height="200" className="-rotate-90">
        <defs>
          <linearGradient id="healthGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%"  stopColor="oklch(0.66 0.24 22)" />
            <stop offset="50%" stopColor="oklch(0.82 0.16 85)" />
            <stop offset="100%" stopColor="oklch(0.72 0.17 162)" />
          </linearGradient>
        </defs>
        <circle cx="100" cy="100" r={r} stroke="rgba(255,255,255,0.06)" strokeWidth="14" fill="none" />
        <circle
          cx="100" cy="100" r={r}
          stroke="url(#healthGrad)" strokeWidth="14" fill="none"
          strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 1.2s cubic-bezier(0.4,0,0.2,1)", filter: "drop-shadow(0 0 10px oklch(0.72 0.17 162 / 0.5))" }}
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
  const min = Math.min(...data), max = Math.max(...data);
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * 100;
    const y = 100 - ((v - min) / (max - min || 1)) * 100;
    return `${x},${y}`;
  }).join(" ");
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-8">
      <polyline points={pts} fill="none" stroke={color} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function MiniGauge({ value, max = 100, color }: { value: number; max?: number; color: string }) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div className="h-1.5 w-full rounded-full bg-white/5 overflow-hidden">
      <div className="h-full rounded-full transition-all duration-700"
        style={{ width: `${pct}%`, background: color, boxShadow: `0 0 8px ${color}` }} />
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const dotColor = status === "critical" ? "bg-[var(--danger)]" :
                   status === "warning" ? "bg-[var(--warning)]" : "bg-[var(--emerald)]";
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] uppercase tracking-wider border ${statusBg(status)}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${dotColor} pulse-dot`} />
      <span className={statusColor(status)}>{status}</span>
    </span>
  );
}

// ─── Main ─────────────────────────────────────────────────────────────────────
export default function Dashboard() {
  const [now, setNow] = useState(new Date());
  const [tab, setTab] = useState<Tab>("Single Engine");
  const [activeEngines, setActiveEngines] = useState<Record<string, boolean>>({
    "FD-001": true, "FD-014": true, "FD-022": true, "FD-008": true,
  });
  const [model, setModel] = useState("BiLSTM");
  const [range, setRange] = useState("30d");

  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  const fleetScore = 78;
  const critical = ENGINES.filter(e => e.status === "critical");

  const data = useMemo(() => RUL_SERIES, []);

  return (
    <div className="min-h-screen grid-bg">
      {/* Header */}
      <header className="sticky top-0 z-50 glass-strong border-b border-white/5">
        <div className="max-w-[1600px] mx-auto px-6 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="relative w-10 h-10 rounded-xl bg-gradient-to-br from-[var(--cyan)] to-[var(--purple)] flex items-center justify-center glow-cyan">
              <Plane className="w-5 h-5 text-[#0a0e27]" />
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight">Turbofan Predictive Maintenance</h1>
              <p className="text-[11px] text-muted-foreground mono">NASA CMAPSS · BiLSTM Engine</p>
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
              <div className="text-[10px] text-muted-foreground">Refreshed {Math.floor(Math.random() * 5) + 1}s ago</div>
            </div>
            <button className="w-9 h-9 rounded-lg glass hover-lift flex items-center justify-center" aria-label="Settings">
              <Settings2 className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1600px] mx-auto p-6 space-y-6">
        {/* Top KPI strip */}
        <section className="grid grid-cols-2 md:grid-cols-4 gap-4 animate-fade-up">
          {[
            { icon: Plane, label: "Total Engines", value: "247", sub: "fleet active", color: "var(--cyan)" },
            { icon: AlertTriangle, label: "Critical", value: "8", sub: "needs attention", color: "var(--danger)" },
            { icon: Activity, label: "Avg RUL", value: "124", sub: "cycles", color: "var(--emerald)" },
            { icon: Zap, label: "Inference", value: "42ms", sub: "avg latency", color: "var(--purple)" },
          ].map((k, i) => (
            <div key={k.label} className="glass rounded-2xl p-4 hover-lift" style={{ animationDelay: `${i * 60}ms` }}>
              <div className="flex items-start justify-between mb-3">
                <div className="w-9 h-9 rounded-lg flex items-center justify-center"
                  style={{ background: `color-mix(in oklab, ${k.color} 15%, transparent)`, border: `1px solid color-mix(in oklab, ${k.color} 40%, transparent)` }}>
                  <k.icon className="w-4 h-4" style={{ color: k.color }} />
                </div>
                <span className="text-[10px] uppercase tracking-widest text-muted-foreground">{k.label}</span>
              </div>
              <div className="flex items-end justify-between">
                <div className="text-3xl font-bold mono">{k.value}</div>
                <div className="text-[11px] text-muted-foreground">{k.sub}</div>
              </div>
            </div>
          ))}
        </section>

        {/* Main 3-col grid */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* LEFT */}
          <div className="lg:col-span-3 space-y-6">
            <div className="glass rounded-2xl p-6 animate-fade-up">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold uppercase tracking-wider">Fleet Health</h2>
                <ShieldCheck className="w-4 h-4 text-[var(--emerald)]" />
              </div>
              <FleetHealthRing score={fleetScore} />
              <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                {[
                  { l: "Healthy", v: 218, c: "var(--emerald)" },
                  { l: "Warning", v: 21, c: "var(--warning)" },
                  { l: "Critical", v: 8, c: "var(--danger)" },
                ].map(s => (
                  <div key={s.l} className="rounded-lg py-2 glass">
                    <div className="mono font-bold" style={{ color: s.c }}>{s.v}</div>
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">{s.l}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="glass rounded-2xl p-6 animate-fade-up" style={{ animationDelay: "80ms" }}>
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
                        <div className="text-[10px] text-muted-foreground uppercase tracking-wider">RUL · {e.rul} cycles</div>
                      </div>
                      <div className="text-right">
                        <div className="flex items-center gap-1 text-[var(--danger)] text-xs mono">
                          <TrendingDown className="w-3 h-3" />{e.trend}/cyc
                        </div>
                        <StatusBadge status={e.status} />
                      </div>
                    </div>
                    <MiniGauge value={e.rul} max={200} color="var(--danger)" />
                  </div>
                ))}
              </div>
            </div>

            <div className="glass rounded-2xl p-6 animate-fade-up" style={{ animationDelay: "160ms" }}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">RUL Distribution</h2>
              <div className="space-y-3 mono text-xs">
                {[
                  { l: "Min", v: 18, c: "var(--danger)" },
                  { l: "Q1",  v: 64, c: "var(--warning)" },
                  { l: "Median", v: 124, c: "var(--cyan)" },
                  { l: "Q3", v: 198, c: "var(--emerald)" },
                  { l: "Max", v: 287, c: "var(--purple)" },
                ].map(s => (
                  <div key={s.l} className="flex items-center gap-3">
                    <span className="w-14 text-muted-foreground uppercase text-[10px] tracking-wider">{s.l}</span>
                    <MiniGauge value={s.v} max={300} color={s.c} />
                    <span className="w-10 text-right font-bold">{s.v}</span>
                  </div>
                ))}
                <div className="pt-2 mt-2 border-t border-white/5 flex justify-between text-[10px] text-muted-foreground uppercase tracking-wider">
                  <span>Critical Threshold</span>
                  <span className="text-[var(--danger)] mono">&lt; 30 cycles</span>
                </div>
              </div>
            </div>
          </div>

          {/* CENTER */}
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
                  {["7d", "30d", "All"].map(r => (
                    <button key={r} onClick={() => setRange(r)}
                      className={`px-3 py-1 text-[11px] rounded-md uppercase tracking-wider transition ${
                        range === r ? "bg-[var(--cyan)]/20 text-[var(--cyan)]" : "text-muted-foreground hover:text-foreground"
                      }`}>{r}</button>
                  ))}
                </div>
              </div>

              <div className="h-72">
                <ResponsiveContainer>
                  <AreaChart data={data} margin={{ top: 5, right: 10, left: -10, bottom: 0 }}>
                    <defs>
                      <linearGradient id="ci" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="oklch(0.82 0.17 215)" stopOpacity={0.25} />
                        <stop offset="100%" stopColor="oklch(0.82 0.17 215)" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10, fontFamily: "monospace" }} />
                    <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10, fontFamily: "monospace" }} />
                    <Tooltip
                      contentStyle={{
                        background: "rgba(20,25,50,0.95)", border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: 12, backdropFilter: "blur(20px)", fontSize: 12,
                      }}
                    />
                    <ReferenceLine y={30} stroke="oklch(0.66 0.24 22)" strokeDasharray="4 4" label={{ value: "Critical", fill: "oklch(0.66 0.24 22)", fontSize: 10, position: "right" }} />
                    <Area type="monotone" dataKey="ciHigh" stroke="none" fill="url(#ci)" />
                    <Area type="monotone" dataKey="ciLow" stroke="none" fill="rgba(10,14,39,1)" />
                    {activeEngines["FD-001"] && <Line type="monotone" dataKey="FD-001" stroke="oklch(0.66 0.24 22)" strokeWidth={2.5} dot={false} />}
                    {activeEngines["FD-014"] && <Line type="monotone" dataKey="FD-014" stroke="oklch(0.82 0.16 85)" strokeWidth={2} dot={false} />}
                    {activeEngines["FD-022"] && <Line type="monotone" dataKey="FD-022" stroke="oklch(0.65 0.22 295)" strokeWidth={2} dot={false} />}
                    {activeEngines["FD-008"] && <Line type="monotone" dataKey="FD-008" stroke="oklch(0.72 0.17 162)" strokeWidth={2} dot={false} />}
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="flex flex-wrap gap-2 mt-3">
                {Object.keys(activeEngines).map(id => {
                  const colors: Record<string, string> = {
                    "FD-001": "oklch(0.66 0.24 22)", "FD-014": "oklch(0.82 0.16 85)",
                    "FD-022": "oklch(0.65 0.22 295)", "FD-008": "oklch(0.72 0.17 162)",
                  };
                  return (
                    <button key={id} onClick={() => setActiveEngines(p => ({ ...p, [id]: !p[id] }))}
                      className={`flex items-center gap-2 px-3 py-1.5 rounded-full glass text-xs mono transition ${
                        activeEngines[id] ? "opacity-100" : "opacity-40"
                      }`}>
                      <span className="w-2 h-2 rounded-full" style={{ background: colors[id], boxShadow: `0 0 8px ${colors[id]}` }} />
                      {id}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="glass rounded-2xl p-6 animate-fade-up" style={{ animationDelay: "100ms" }}>
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold uppercase tracking-wider flex items-center gap-2">
                  <Gauge className="w-4 h-4 text-[var(--purple)]" />
                  Sensor Health
                </h2>
                <span className="text-[10px] text-muted-foreground mono">8 of 21 active sensors</span>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {SENSORS.map(s => (
                  <div key={s.name} className={`rounded-xl p-3 border ${healthBg(s.health)} hover-lift`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[11px] mono font-bold">{s.name}</span>
                      {s.trend === "up"
                        ? <TrendingUp className="w-3 h-3 text-[var(--emerald)]" />
                        : <TrendingDown className="w-3 h-3 text-[var(--warning)]" />}
                    </div>
                    <div className="text-[9px] text-muted-foreground uppercase tracking-wider truncate">{s.label}</div>
                    <div className="mt-2 flex items-baseline gap-1">
                      <span className="mono text-sm font-bold">{s.value}</span>
                      <span className="text-[9px] text-muted-foreground">{s.unit}</span>
                    </div>
                    <MiniGauge value={Math.random() * 70 + 30} color={
                      s.health === "crit" ? "var(--danger)" : s.health === "warn" ? "var(--warning)" : "var(--emerald)"
                    } />
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* RIGHT */}
          <div className="lg:col-span-3 space-y-6">
            <div className="glass rounded-2xl p-6 animate-fade-up">
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">Model Performance</h2>
              <div className="grid grid-cols-2 gap-3">
                {MODEL_METRICS.map(m => (
                  <div key={m.label} className="rounded-xl p-3 glass hover-lift">
                    <div className="text-[10px] uppercase tracking-widest text-muted-foreground mb-1">{m.label}</div>
                    <div className="mono text-xl font-bold" style={{ color: m.color }}>{m.value}</div>
                    <Sparkline data={m.trend} color={m.color} />
                  </div>
                ))}
              </div>
            </div>

            <div className="glass rounded-2xl p-6 animate-fade-up" style={{ animationDelay: "80ms" }}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4">Stationarity</h2>
              <div className="space-y-3">
                <div className="flex items-center justify-between p-3 rounded-xl glass">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-muted-foreground">ADF Test</div>
                    <div className="mono text-sm">p = 0.013</div>
                  </div>
                  <span className="px-2 py-1 text-[10px] uppercase tracking-wider rounded-full bg-[var(--emerald)]/15 border border-[var(--emerald)]/40 text-[var(--emerald)]">Stationary</span>
                </div>
                <div className="flex items-center justify-between p-3 rounded-xl glass">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-muted-foreground">KPSS Test</div>
                    <div className="mono text-sm">p = 0.087</div>
                  </div>
                  <span className="px-2 py-1 text-[10px] uppercase tracking-wider rounded-full bg-[var(--warning)]/15 border border-[var(--warning)]/40 text-[var(--warning)]">Borderline</span>
                </div>
                <div className="grid grid-cols-2 gap-2 pt-2">
                  <div className="text-center p-2 rounded-lg glass">
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">ACF Lag</div>
                    <div className="mono text-sm">12</div>
                  </div>
                  <div className="text-center p-2 rounded-lg glass">
                    <div className="text-[9px] uppercase text-muted-foreground tracking-wider">PACF Lag</div>
                    <div className="mono text-sm">3</div>
                  </div>
                </div>
              </div>
            </div>

            <div className="glass rounded-2xl p-6 animate-fade-up" style={{ animationDelay: "160ms" }}>
              <h2 className="text-sm font-semibold uppercase tracking-wider mb-4 flex items-center gap-2">
                <Cpu className="w-4 h-4 text-[var(--cyan)]" /> Active Model
              </h2>
              <div className="space-y-2 mb-4">
                {["BiLSTM", "CNN-LSTM", "Transfer"].map(m => (
                  <button key={m} onClick={() => setModel(m)}
                    className={`w-full text-left p-2.5 rounded-lg border text-xs transition ${
                      model === m
                        ? "bg-[var(--cyan)]/15 border-[var(--cyan)]/50 text-[var(--cyan)] glow-cyan"
                        : "glass hover:border-white/20"
                    }`}>
                    <div className="flex items-center justify-between">
                      <span className="font-semibold">{m}</span>
                      {model === m && <span className="w-1.5 h-1.5 rounded-full bg-[var(--cyan)] pulse-dot" />}
                    </div>
                  </button>
                ))}
              </div>
              <div className="text-[10px] text-muted-foreground space-y-1 mono mb-4">
                <div className="flex justify-between"><span>Trained</span><span>2026-04-18</span></div>
                <div className="flex justify-between"><span>Split</span><span>80/10/10</span></div>
                <div className="flex justify-between"><span>Params</span><span>2.4M</span></div>
              </div>
              <button className="w-full py-2.5 rounded-xl bg-gradient-to-r from-[var(--cyan)] to-[var(--purple)] text-[#0a0e27] font-semibold text-sm flex items-center justify-center gap-2 hover-lift glow-cyan">
                <Power className="w-4 h-4" /> Run Inference
              </button>
            </div>
          </div>
        </section>

        {/* Bottom tabs */}
        <section className="glass-strong rounded-2xl p-6 animate-fade-up">
          <div className="flex items-center justify-between mb-5 flex-wrap gap-3">
            <div className="flex gap-1 p-1 rounded-xl glass overflow-x-auto">
              {TABS.map(t => (
                <button key={t} onClick={() => setTab(t)}
                  className={`px-4 py-2 text-xs uppercase tracking-wider rounded-lg whitespace-nowrap transition ${
                    tab === t ? "bg-[var(--purple)]/20 text-[var(--purple)]" : "text-muted-foreground hover:text-foreground"
                  }`}>{t}</button>
              ))}
            </div>
            <button className="flex items-center gap-2 px-4 py-2 rounded-xl glass hover-lift text-xs uppercase tracking-wider">
              <Download className="w-3.5 h-3.5" /> Export CSV
            </button>
          </div>

          <div className="h-64">
            {tab === "Single Engine" && (
              <ResponsiveContainer>
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: "rgba(20,25,50,0.95)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                  <Line type="monotone" dataKey="FD-001" stroke="oklch(0.82 0.17 215)" strokeWidth={2.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
            {tab === "Model Comparison" && (
              <div className="grid grid-cols-3 gap-4 h-full">
                {["BiLSTM", "CNN-LSTM", "Transfer"].map((m, i) => (
                  <div key={m} className="glass rounded-xl p-4 flex flex-col justify-between">
                    <div>
                      <div className="text-xs uppercase tracking-wider text-muted-foreground">{m}</div>
                      <div className="mono text-3xl font-bold mt-2 text-gradient">{[11.42, 13.08, 12.31][i]}</div>
                      <div className="text-[10px] text-muted-foreground">RMSE</div>
                    </div>
                    <Sparkline data={[15, 14, 13.2, 12.5, 12, [11.42, 13.08, 12.31][i]]} color="var(--cyan)" />
                  </div>
                ))}
              </div>
            )}
            {tab === "Residuals" && (
              <ResponsiveContainer>
                <AreaChart data={data.map((d, i) => ({ cycle: d.cycle, residual: Math.sin(i / 3) * 8 + Math.random() * 4 - 2 }))}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <ReferenceLine y={0} stroke="rgba(255,255,255,0.2)" />
                  <Area type="monotone" dataKey="residual" stroke="oklch(0.65 0.22 295)" fill="oklch(0.65 0.22 295 / 0.2)" />
                </AreaChart>
              </ResponsiveContainer>
            )}
            {tab === "Health Index" && (
              <ResponsiveContainer>
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="cycle" stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <YAxis stroke="rgba(255,255,255,0.4)" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: "rgba(20,25,50,0.95)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12 }} />
                  <Line type="monotone" dataKey="FD-001" stroke="oklch(0.72 0.17 162)" strokeWidth={2} dot={false} name="PC1" />
                  <Line type="monotone" dataKey="FD-014" stroke="oklch(0.82 0.16 85)" strokeWidth={2} dot={false} name="PC2" />
                  <Line type="monotone" dataKey="FD-022" stroke="oklch(0.65 0.22 295)" strokeWidth={2} dot={false} name="PC3" />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        <footer className="text-center text-[10px] text-muted-foreground py-4 mono uppercase tracking-widest">
          NASA CMAPSS · Predictive Maintenance Engine v2.4 · © 2026
        </footer>
      </main>
    </div>
  );
}
