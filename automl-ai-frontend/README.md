# ModelStrata: frontend

React 19 and TypeScript, built with Vite. A homepage and a workbench: Workspace, Dataset, Pipeline, Training,
Evaluation, Prediction Studio, Recipes and Assistant.

```bash
npm ci
```

```bash
npm run dev
```

The app expects the backend at `http://localhost:8000`. To use another address set `VITE_API_BASE_URL`, for example in
`.env.local`.

| Command | What it does |
| --- | --- |
| `npm run dev` | Development server |
| `npm run build` | Type check and production build |
| `npm run lint` | ESLint |
| `npm test` | Component, state and API client tests (Vitest) |
| `npm run e2e` | Browser flows (Playwright, Chromium). Starts its own backend and dev server |

```text
src/
  site/       homepage
  workbench/  workbench screens, layout and motion
  app/        logic and parts the screens share: upload, step editor, assistant chat
  api/        the typed server contract and client
  state/      session and assistant stores
  data/       recipe helpers, formatting, upload checks
  ui/         charts, dialog, icons, theme
  styles/     tokens and base styles
```

The server does all data preparation and scoring shown in the workbench. The table engine in `data/frame.ts` only draws
the homepage illustration and chart bins.
