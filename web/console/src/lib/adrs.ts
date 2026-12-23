// ADRs are the repo's own markdown, read at build time. Nothing is retyped here.
const files = import.meta.glob("../../../../docs/decisions/0*.md", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

export type Adr = {
  id: string;
  title: string;
  status: string;
  sections: { h: string; body: string }[];
};

export const adrs: Adr[] = Object.entries(files)
  .map(([path, raw]) => {
    const id = path.match(/(\d{4})-/)![1];
    const title = raw.match(/^# (.+)$/m)?.[1].replace(/^ADR \d+: /, "") ?? id;
    const status = raw.match(/^Status: (.+)$/m)?.[1] ?? "Unknown";
    const sections = raw
      .split(/^## /m)
      .slice(1)
      .map((s) => {
        const [h, ...rest] = s.split("\n");
        return { h, body: rest.join("\n").trim() };
      });
    return { id, title, status, sections };
  })
  .sort((a, b) => a.id.localeCompare(b.id));
