import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "0.0.0.0",
    port: Number(process.env.PORT ?? 5173),
    allowedHosts: [process.env.RAILWAY_PUBLIC_DOMAIN].filter(
      (h): h is string => Boolean(h),
    ),
    // Same-origin API in dev: set VITE_API_BASE_URL=/api/v1 to use this.
    proxy: {
      "/api": process.env.VITE_PROXY_TARGET ?? "http://127.0.0.1:8000",
    },
  },
});
