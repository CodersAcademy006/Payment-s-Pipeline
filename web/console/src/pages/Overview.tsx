import { motion } from "motion/react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { CountUp } from "@/components/CountUp";
import { ApiDown, PageHeader } from "@/components/Page";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { Skeleton } from "@/components/ui/skeleton";
import { useSystem } from "@/lib/api";
import roadmap from "@/data/roadmap.json";

const config = {
  closed: { label: "Closed", color: "var(--chart-1)" },
  open: { label: "Open", color: "var(--chart-2)" },
} satisfies ChartConfig;

const data = roadmap.releases.map((r) => ({
  ...r,
  short: r.name.split(" ")[0],
}));
const total = data.reduce((a, r) => a + r.open + r.closed, 0);
const done = data.reduce((a, r) => a + r.closed, 0);

function Stat({
  label,
  value,
  hint,
}: {
  label: string;
  value: string | number | undefined;
  hint: string;
}) {
  return (
    <Card
      className="spot h-full gap-1 py-4"
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        e.currentTarget.style.setProperty("--sx", `${e.clientX - r.left}px`);
        e.currentTarget.style.setProperty("--sy", `${e.clientY - r.top}px`);
      }}
    >
      <CardHeader className="px-4 pb-0">
        <CardDescription>{label}</CardDescription>
      </CardHeader>
      <CardContent className="px-4">
        {value === undefined ? (
          <Skeleton className="mt-1 h-8 w-20" />
        ) : (
          <motion.div
            className="num text-3xl font-semibold"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            {typeof value === "number" ? <CountUp value={value} /> : value}
          </motion.div>
        )}
        <p className="mt-1 text-xs text-muted-foreground">{hint}</p>
      </CardContent>
    </Card>
  );
}

export default function Overview() {
  const { data: sys, isError } = useSystem();
  const c = sys?.counts;
  return (
    <>
      <PageHeader
        title="Overview"
        sub="Live state of the sandbox payments pipeline. Everything here is read from the running API or from this repository."
        right={<Badge variant="outline">Test mode</Badge>}
      />
      {isError && (
        <div className="mb-6">
          <ApiDown />
        </div>
      )}
      <motion.div
        className="grid grid-cols-2 gap-3 lg:grid-cols-4"
        initial="hidden"
        animate="show"
        variants={{ show: { transition: { staggerChildren: 0.05 } } }}
      >
        {[
          {
            label: "Payments",
            value: c ? c.transactions : sys ? "n/a" : undefined,
            hint:
              c && c.transactions === 0
                ? "None yet. Processing is disabled until R3."
                : c
                  ? "Rows in transactions"
                  : "Counts need the migrations",
          },
          {
            label: "Users",
            value: c ? c.users : sys ? "n/a" : undefined,
            hint: c ? "Registered accounts" : "Counts need the migrations",
          },
          {
            label: "Schema revision",
            value: sys?.schema.current ?? (sys ? "none" : undefined),
            hint: sys ? `Head is ${sys.schema.head}` : "Migration state",
          },
          {
            label: "Currencies",
            value: sys?.currencies.length,
            hint: "Minor-unit exponent per row",
          },
        ].map((s) => (
          <motion.div
            key={s.label}
            className="h-full"
            variants={{
              hidden: { opacity: 0, y: 8 },
              show: { opacity: 1, y: 0 },
            }}
          >
            <Stat {...s} value={isError ? "-" : s.value} />
          </motion.div>
        ))}
      </motion.div>

      <Card className="mt-6">
        <CardHeader>
          <CardTitle>Roadmap progress</CardTitle>
          <CardDescription>
            <span className="num">{done}</span> of{" "}
            <span className="num">{total}</span> issues closed across releases
            R0 to R7. Snapshot of{" "}
            {new Date(roadmap.generatedAt).toLocaleDateString("en-GB", {
              dateStyle: "medium",
            })}
            .
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ChartContainer config={config} className="h-64 w-full">
            <BarChart
              data={data}
              layout="vertical"
              margin={{ left: 8, right: 8 }}
            >
              <CartesianGrid horizontal={false} />
              <YAxis
                dataKey="short"
                type="category"
                tickLine={false}
                axisLine={false}
                width={32}
              />
              <XAxis type="number" hide />
              <ChartTooltip cursor={false} content={<ChartTooltipContent />} />
              <ChartLegend content={<ChartLegendContent />} />
              <Bar
                dataKey="closed"
                stackId="a"
                fill="var(--color-closed)"
                radius={[4, 0, 0, 4]}
              />
              <Bar
                dataKey="open"
                stackId="a"
                fill="var(--color-open)"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ChartContainer>
        </CardContent>
      </Card>
    </>
  );
}
