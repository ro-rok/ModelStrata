import { defineConfig, devices } from '@playwright/test';

// Starts its own API (database held in memory) and its own frontend on ports the normal dev setup does not use.
const API = 8010;
const WEB = 5199;
const PYTHON = process.env.E2E_PYTHON ?? '.venv/bin/python';

export default defineConfig({
  testDir: 'e2e',
  timeout: 120_000,
  workers: 1,
  reporter: [['list']],
  outputDir: 'node_modules/.tmp/playwright',
  use: { ...devices['Desktop Chrome'], viewport: { width: 1360, height: 860 }, baseURL: `http://localhost:${WEB}` },
  webServer: [
    {
      command: `${PYTHON} -m scripts.dev_memory --port ${API} --origin http://localhost:${WEB}`,
      cwd: '../automl-ai-backend',
      url: `http://127.0.0.1:${API}/ping`,
      reuseExistingServer: false,
      stderr: 'ignore',
    },
    {
      command: `npx vite --port ${WEB} --strictPort`,
      url: `http://localhost:${WEB}`,
      env: { VITE_API_BASE_URL: `http://127.0.0.1:${API}` },
      reuseExistingServer: false,
      stderr: 'ignore',
    },
  ],
});
