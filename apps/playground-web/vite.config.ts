import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiTarget = env.VITE_PLAY_API_TARGET || "http://127.0.0.1:8011";

  return {
    server: {
      host: "127.0.0.1",
      port: 4173,
      proxy: {
        "/games": {
          target: apiTarget,
          changeOrigin: true,
        },
        "/sessions": {
          target: apiTarget,
          changeOrigin: true,
        },
        "/health": {
          target: apiTarget,
          changeOrigin: true,
        },
      },
    },
    preview: {
      host: "127.0.0.1",
      port: 4173,
    },
  };
});
