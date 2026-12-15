import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: run `FILMSIM_TOKEN=dev uv run filmsim gui --no-browser` and `npm run dev`.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
