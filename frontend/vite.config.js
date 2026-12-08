import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    watch: { usePolling: true, interval: 300 },
    proxy: {
      "/api": process.env.JARVIS_API_URL || "http://127.0.0.1:5055",
    },
  },
});
