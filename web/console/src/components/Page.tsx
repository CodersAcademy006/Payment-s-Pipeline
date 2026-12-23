import type { ReactNode } from "react";

export function PageHeader({
  title,
  sub,
  right,
}: {
  title: string;
  sub: string;
  right?: ReactNode;
}) {
  return (
    <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-3xl font-semibold md:text-4xl">{title}</h1>
        <p className="mt-2 max-w-xl text-sm text-muted-foreground">{sub}</p>
      </div>
      {right}
    </header>
  );
}

export function ApiDown() {
  return (
    <div className="rounded-xl border border-dashed p-6 text-sm text-muted-foreground">
      The API is not reachable. Start it with{" "}
      <code className="rounded bg-muted px-1.5 py-0.5">docker compose up</code>{" "}
      or run Flask on port 8000, then this page fills in on its own.
    </div>
  );
}
