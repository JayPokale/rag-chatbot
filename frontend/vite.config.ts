import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

// Dev server proxies API calls to the FastAPI backend on :8000 so the SPA and
// the API share an origin (no CORS). Build output (dist/) is served by FastAPI.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  server: {
    port: 5173,
    proxy: {
      "/query": "http://localhost:8000",
      "/health": "http://localhost:8000",
      "/feedback": "http://localhost:8000",
      "/document": "http://localhost:8000",
      "/section": "http://localhost:8000",
    },
  },
  build: { outDir: "dist" },
});
