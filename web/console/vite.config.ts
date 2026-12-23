import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  // The Flask API runs on 8000 (docker compose up, or flask run).
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ready": "http://127.0.0.1:8000",
    },
    fs: { allow: ["../.."] }, // ADRs are read from docs/decisions at the repo root
  },
});
