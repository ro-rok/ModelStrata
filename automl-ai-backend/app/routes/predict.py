"""Prediction on new rows with a model trained in this session."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response

from app import config, sessions, store
from app.ml import inference
from app.ml.values import records
from app.utils.csv_safety import to_csv

router = APIRouter()


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _describe(item: store.StoredModel) -> dict:
    pipeline = item.pipeline
    return {
        "model_id": item.model_id,
        "model_type": pipeline.model_type,
        "model_name": item.result["model_name"],
        "score_type": pipeline.score_type,
        "target": pipeline.target,
        "positive_class": pipeline.positive,
        "negative_class": pipeline.negative,
        "metrics": item.result["metrics"],
        "inputs": [{"name": n, "kind": k} for n, k in pipeline.inputs],
        "steps": [{"op": s.step.op, "method": getattr(s.step, "method", None),
                   "columns": getattr(s.step, "columns", [])} for s in pipeline.steps],
        "recipe_hash": pipeline.recipe_hash,
        "created_at": _iso(item.created),
        "expires_at": _iso(item.expires),
        "seconds_left": max(0, int(item.expires - store.models.clock())),
    }


@router.get("/models")
def list_models(session: store.Session = Depends(sessions.require_session)):
    return {
        "models": [_describe(m) for m in store.models.list(session.session_id)],
        "limits": {"rows": config.MAX_PREDICT_ROWS, "bytes": config.MAX_PREDICT_BYTES,
                   "model_ttl_seconds": config.MODEL_TTL_SECONDS},
    }


@router.post("/{model_id}")
def predict(model_id: str, file: UploadFile = File(...), id_column: str | None = Query(None, max_length=200),
            session: store.Session = Depends(sessions.require_session)):
    item = store.models.get(session.session_id, model_id)
    if not (file.filename or "").lower().endswith(".csv"):
        raise sessions.error(415, "INVALID_FILE_FORMAT", "Predictions take a CSV file.")
    contents = file.file.read(config.MAX_PREDICT_BYTES + 1)
    if len(contents) > config.MAX_PREDICT_BYTES:
        raise sessions.error(413, "FILE_TOO_LARGE",
                             f"The file is larger than {config.MAX_PREDICT_BYTES // (1024 * 1024)} MB.")
    with sessions.compute_slot():
        result = inference.predict(item.pipeline, contents, id_column)
    session.last_prediction = {"model_name": item.result["model_name"],
                               **{k: v for k, v in result["summary"].items() if k != "ignored_columns"}}
    return {"model_id": model_id, "model_name": item.result["model_name"], **result}


@router.delete("/{model_id}")
def delete_model(model_id: str, session: store.Session = Depends(sessions.require_session)):
    store.models.delete(session.session_id, model_id)
    return {"success": True}


@router.get("/{model_id}/holdout.csv")
def holdout(model_id: str, session: store.Session = Depends(sessions.require_session)):
    """The test rows as uploaded, to try the model on rows it did not learn from."""
    item = store.models.get(session.session_id, model_id)
    frame = item.holdout.iloc[: config.MAX_PREDICT_ROWS]
    columns = list(frame.columns)
    body = to_csv(["source_row_id", *columns],
                  ([int(i), *(r[c] for c in columns)] for i, r in zip(frame.index, records(frame))))
    return Response(body, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="held-out-rows.csv"'})
