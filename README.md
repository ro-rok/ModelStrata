# ModelStrata

A no-code ML pipeline workbench for two-class tables: upload a file, build the preparation step by step, train and
compare eight classifiers, and score new data with exactly the fitted steps.

Live site: <https://modelstrata.vercel.app/> (deployed from `main`)

![ModelStrata pipeline screen: the data is split first, and the selected scaling step shows the rows before and after](docs/media/pipeline.webp)

## One run, start to finish

![Animation of the workflow: open a sample file, add pipeline steps, train eight models, compare them and score the held-out rows](docs/media/workflow.gif)

## What it does

| | |
| --- | --- |
| **Upload and inspect** | CSV or XLSX. Column types, missing values, distributions, correlation. The uploaded file is never changed |
| **Sequential pipeline** | Ordered steps you can edit, move, remove and undo, each with a before and after view of the rows it changes |
| **Data transformation** | Drop columns or rows, fill gaps, encode text, reduce skew, scale, balance classes |
| **Training and comparison** | Eight classifiers on one stratified split with a chosen seed: accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix |
| **Prediction Studio** | Score a new CSV with the fitted steps and model, with a reason for every row that cannot be scored |
| **Leakage audit** | A recipe that prepares or balances before the split is drawn, explained and refused, with a one-click correction |
| **Case studies** | A recorded, reproducible benchmark that opens in the workbench |
| **Recipes** | Export and import the pipeline as a small JSON file, without data or learned values; download prepared data and a PDF report |
| **LLM explanations** | Optional, through Groq. It is sent summaries, never rows, and you can read exactly what is sent before asking |

| | |
| --- | --- |
| ![Workspace showing the open table as layers, one for each pipeline step](docs/media/workspace.webp) | ![Training screen: training rows on the left, test rows kept aside on the right](docs/media/training.webp) |
| ![Evaluation screen ranking the trained models by ROC-AUC](docs/media/evaluation.webp) | ![Prediction Studio with scored rows and their probabilities](docs/media/prediction-studio.webp) |

## Case study: the 99% illusion

[The 99% Accuracy Illusion](docs/case-studies/stroke/README.md) is a worked example inside the app: a stroke prediction
notebook that balanced the classes before splitting, rebuilt as two pipelines you can open in the workbench.

![The case study, the leaking pipeline, the correction and the results side by side](docs/media/case-study.gif)

| Random Forest, mean of 10 splits | Contaminated, as reported | Faulty order, real unseen rows | Corrected |
| --- | --- | --- | --- |
| ROC-AUC | 0.993 | 0.792 | 0.785 |
| PR-AUC | 0.994 | 0.145 | 0.132 |

The first column is measured on a test set containing synthetic rows and is not a result. Only the last two are
measured on the same rows. It is not a medical tool.

| | |
| --- | --- |
| ![Case study page with the three headline figures](docs/media/case-study.webp) | ![Workbench showing the leakage audit on the faulty pipeline](docs/media/case-study-leak.webp) |

## Leakage in the earlier version

The earlier version of this project prepared and oversampled the whole table before splitting it, so information from
the test rows reached the models and the reported scores were not what the same models did on new rows. The workbench
now splits first and fits every step on the training rows only.

A recorded experiment on the sample stroke file (5,110 rows, 10 seeds) sets 20% of rows aside before either workflow
sees them. ROC-AUC, mean over the seeds:

| Model | Earlier order: reported | Earlier order: unseen rows | Split first: reported | Split first: unseen rows |
| --- | --- | --- | --- | --- |
| XGBoost | 0.993 | 0.770 | 0.776 | 0.774 |
| Random Forest | 0.981 | 0.789 | 0.791 | 0.779 |
| K-Nearest Neighbors | 0.965 | 0.660 | 0.658 | 0.638 |
| Logistic Regression | 0.853 | 0.827 | 0.829 | 0.825 |

The corrected models are not better; their reported scores are honest. These figures were recorded in December 2026
and were not re-run for this release. The earlier order is a reimplementation, not the old code itself. All models, the
method and its caveats: [experiment results](docs/EXPERIMENT-RESULTS.md).

## Built with

React 19, TypeScript, Vite, Zustand, three.js · FastAPI, scikit-learn, XGBoost, LightGBM, imbalanced-learn, pandas ·
MongoDB · Vitest, Playwright, pytest · Vercel and Render

## How it fits together

```mermaid
flowchart LR
  B[React workbench] -- JSON over HTTPS --> A[FastAPI, one process]
  A --> M[(MongoDB: session, uploaded file, last scores)]
  A --> S[Process memory: tables, fitted models, jobs]
  A -. optional summary and question .-> G[Groq]
  X[AniExplorer, a separate product] -- /aniexplorer --> A
```

The backend also serves the API of [AniExplorer](https://github.com/ro-rok/AniExplorer), an independent anime
discovery app with no functional link to ModelStrata. It shares this deployment only so that one server is hosted
instead of two. It is an add-on in `app/addons/aniexplorer`, and `ANIEXPLORER_ENABLED=0` leaves it out.

## Run it

Backend, with Python 3.11 (on macOS, LightGBM and XGBoost also need `brew install libomp`):

```bash
cd automl-ai-backend && python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

Without a database (data is held in memory and lost on exit):

```bash
cd automl-ai-backend && .venv/bin/python -m scripts.dev_memory --port 8000 --origin http://localhost:5173
```

With MongoDB, copy `.env.example` to `.env`, fill it in, then run `.venv/bin/uvicorn app.main:app --reload`.

Frontend, with Node 22:

```bash
cd automl-ai-frontend && npm ci && npm run dev
```

## Test it

```bash
cd automl-ai-backend && .venv/bin/python -m pytest
```

```bash
cd automl-ai-frontend && npm test && npm run lint && npm run build
```

```bash
cd automl-ai-frontend && npx playwright install chromium && npm run e2e
```

## Engineering notes

- **Fit once, apply everywhere.** One function learns from data; test rows and new files go through the same scoring
  path and nothing is refitted.
- **No stored model files.** Fitted models live in memory for 45 minutes. No serialised model can be uploaded or loaded.
- **Heavy libraries load on first use.** scikit-learn, XGBoost and LightGBM are not imported at start-up, which more than
  halved start time and idle memory in local measurements.
- **The add-on stays out of the way.** A test checks that AniExplorer requests load no training libraries and that
  workbench requests never read its model.
- **Bounded by design.** Limits on file size, rows, cells, cached tables, models and jobs; exported CSV is protected
  against spreadsheet formulas.

## Known limitations

Two-class targets only; one stratified split, with no cross-validation, tuning or calibration; one server process, and a
restart or sleep forgets fitted models; no accounts. Memory under the worst case has not been shown to fit a 512 MB
host. Full list: [known limitations](docs/KNOWN-LIMITATIONS.md).

## Documents

[Architecture](docs/ARCHITECTURE.md) · [Methodology](docs/ML-PIPELINE-METHODOLOGY.md) ·
[Model capabilities](docs/MODEL-CAPABILITY-MATRIX.md) · [API](docs/API-CONTRACTS.md) ·
[Experiment](docs/EXPERIMENT-RESULTS.md) · [Case study](docs/case-studies/stroke/README.md) · [Test report](docs/TEST-REPORT.md) ·
[Security and privacy](docs/SECURITY-AND-PRIVACY.md) · [Deployment](docs/DEPLOYMENT-GUIDE.md) ·
[Limitations](docs/KNOWN-LIMITATIONS.md)

## Licence

MIT, see [LICENSE](LICENSE).
