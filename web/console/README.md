# Payments Console

Vite, React, TypeScript, Tailwind v4, shadcn/ui, Motion, TanStack Query, Recharts. Real data only:
the API (`/api/v1/system`), the ADRs in `docs/decisions` (read at build time) and a dated roadmap
snapshot.

```
npm install
npm run dev          # http://localhost:5173, proxies /api to Flask on :8000
npm run snapshot     # refresh src/data/roadmap.json from GitHub (needs gh and jq)
npm run build
```

The payments list stays locked until sign-in exists (R2); no row-level data is served unauthenticated.
