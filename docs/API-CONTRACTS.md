# API contracts

JSON over HTTPS. TypeScript shapes: `automl-ai-frontend/src/api/types.ts`; keep them in step with the routes.

**Access.** `POST /upload/file` returns `session_id` and `session_token`. Every other session endpoint needs
`?session_id=` and the header `X-Session-Token`. Unknown, expired and wrong token all answer `404 SESSION_NOT_FOUND`.

**Errors.** `{"detail": {"error": CODE, "message": "...", "step_id"?: "...", "suggested_action"?: "..."}}`

## Endpoints

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /ping` | | liveness |
| `POST /upload/file` | multipart `file` (CSV, XLSX; 15 MB) | session, token, schema, suggested target |
| `GET /session/state` | | dataset and recipe |
| `PUT /session/target` | `{target_column}` | new revision, models removed |
| `POST /session/extend` | `{days: 1..7}` | new expiry |
| `POST /session/clear` | | deletes everything of the session |
| `GET /data/rows?offset&limit` | | page of uploaded rows |
| `GET /eda/summary` | | summaries, histograms, correlation |
| `GET /recipe` | | recipe, revision, hash, report |
| `POST /recipe/validate` | `{recipe}` | report, without saving |
| `PUT /recipe` | `{recipe, expected_revision?}` | saved view; `409 STALE_REVISION` |
| `POST /recipe/inspect` | `{recipe?, step_index, offset, limit, changed_only}` | before/after |
| `GET /recipe/export?models=` | | recipe file |
| `POST /recipe/import` | `{document}` | saved view and its model list |
| `GET /recipe/data.csv` | | prepared table |
| `GET /train/models` | | model list and limits (no session) |
| `POST /train` | `{models, test_size?, random_state?, positive_class?}` | `{job_id}` |
| `GET /train/jobs/{id}` | | progress, results |
| `GET /train/results` | | last metrics, `stale` flag |
| `GET /predict/models` | | fitted models, inputs, expiry, limits |
| `POST /predict/{model_id}?id_column=` | multipart `file` (CSV; 5 MB, 10,000 rows) | rows, summary, `csv` |
| `GET /predict/{model_id}/holdout.csv` | | the test rows as uploaded |
| `DELETE /predict/{model_id}` | | removes the model |
| `POST /export/pdf` | `{include_sections}` | PDF |
| `GET /groq/context?page&column` | | what would be sent, `configured` |
| `POST /groq/suggest` | `{prompt, context: {currentStep, column?}}` | server-sent text; `503` if not configured |
| `GET /case-studies` | | list (no session) |
| `GET /case-studies/{slug}` | | recorded benchmark; nothing is trained |
| `GET /case-studies/{slug}/recipes/{incorrect or corrected}` | | recipe file |
| `POST /case-studies/audit` | `{recipe}` | `{passed, findings, checks, scope, has_balancing}` |
| `POST /case-studies/{slug}/live` | `{seed?: 0..9999}` | one model trained both ways; nothing stored; `429` when busy |
| `/aniexplorer/*` | | the AniExplorer project's routes; `503` without `MAL_CLIENT_ID` |

## Recipe file, version 1

```json
{
  "format": "automatedml-recipe",
  "recipe_version": 1,
  "target": "churn",
  "positive_class": "yes",
  "split": {"test_size": 0.2, "seed": 42},
  "steps": [
    {"id": "a", "op": "impute", "method": "median", "columns": ["spend"]},
    {"id": "b", "op": "encode", "method": "onehot", "columns": ["city"]},
    {"id": "c", "op": "resample", "method": "smote"}
  ],
  "required_columns": [{"name": "spend", "kind": "numeric"}, {"name": "city", "kind": "text"}],
  "models": ["logistic"]
}
```

Unknown fields, operations and versions are refused, as is a file over 64 KB or one that does not fit the table
(`INCOMPATIBLE_DATASET`). It holds no rows, learned values, ids or credentials. It does hold column names, the class
label and any fixed fill value you typed; check those before sharing it.

A step may also have `"before_split": true`. It marks preparation run on the whole table. `validate` reports it under
`leakage`; saving, importing and training it are refused with `LEAKAGE_BALANCE_BEFORE_SPLIT` or
`LEAKAGE_FIT_BEFORE_SPLIT`. Versions of the server from before this field refuse a file that has it.

## Main error codes

| Code | Meaning |
| --- | --- |
| `SESSION_NOT_FOUND`, `RAW_DATA_UNAVAILABLE` | upload again |
| `INVALID_FILE_FORMAT`, `EMPTY_FILE`, `UNREADABLE_FILE`, `INVALID_CSV`, `DUPLICATE_COLUMNS`, `FILE_TOO_LARGE`, `TOO_MANY_ROWS`, `TOO_MANY_COLUMNS` | the file |
| `INVALID_RECIPE`, `UNSUPPORTED_RECIPE_VERSION`, `INCOMPATIBLE_DATASET`, `STEP_ORDER`, `STEP_TARGET`, `UNKNOWN_COLUMN`, `NOT_NUMERIC`, `MISSING_VALUES`, `TARGET_NOT_BINARY`, `TOO_FEW_ROWS`, `TOO_LARGE`, `TOO_MANY_CATEGORIES` | the recipe or target |
| `LEAKAGE_BALANCE_BEFORE_SPLIT`, `LEAKAGE_FIT_BEFORE_SPLIT` | preparation before the split |
| `CASE_STUDY_NOT_FOUND` | no such case study or pipeline |
| `MISSING_COLUMNS`, `WRONG_TYPE` | the file to score |
| `MODEL_EXPIRED`, `MODEL_INVALIDATED`, `MODEL_REPLACED`, `MODEL_EVICTED`, `MODEL_DELETED` (410), `MODEL_NOT_FOUND` (404) | train again |
| `ALREADY_TRAINING`, `BUSY`, `RATE_LIMIT_EXCEEDED`, `REQUEST_TIMEOUT` | wait, then retry |

## Changes that break old clients

Removed: `/clean/*`, `/transform/*`, `/pipeline/*`, `/graph/*`, `/user/*`, notebook export. Sessions from earlier
versions cannot be opened. Frontend and backend have to be released together.
