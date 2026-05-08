import { createFileRoute } from "@tanstack/react-router";
import Dashboard from "@/components/Dashboard";

export const Route = createFileRoute("/")({
  component: Dashboard,
  head: () => ({
    meta: [
      { title: "Turbofan Predictive Maintenance Dashboard" },
      { name: "description", content: "Real-time RUL prediction and time-series diagnostics for aircraft engines using BiLSTM on NASA CMAPSS data." },
    ],
  }),
});
