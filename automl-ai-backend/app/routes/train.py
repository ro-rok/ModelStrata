"""Training runs on a single background worker. Scores are saved; fitted models stay in memory."""
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Union

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from app import config, sessions, store
from app.ml.errors import PipelineError
from app.ml.models import SPECS, capability_list
from app.ml.recipe import Recipe, parse_recipe, recipe_hash
from app.ml.training import train as run_training
from app.utils import mongodb_client as db
from app.utils.logger import job_id_var, log

router = APIRouter()

_jobs: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()
_worker = ThreadPoolExecutor(max_workers=config.MAX_CONCURRENT_TRAINING_JOBS, thread_name_prefix="train")
ACTIVE = ("pending", "running")
JOB_TTL_SECONDS = 3600


class ModelChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    id: str | None = None
    name: str | None = None
    enabled: bool = True


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[Union[str, ModelChoice]] = Field(min_length=1, max_length=16)
    test_size: float | None = None
    random_state: int | None = None
    positive_class: str | None = None


def _prune() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    for job_id, job in list(_jobs.items()):
        if job["status"] not in ACTIVE and job["created"] < cutoff:
            del _jobs[job_id]


def _run(job_id: str, session: store.Session, recipe: Recipe, keys: list[str]) -> None:
    job_id_var.set(job_id)
    job = _jobs[job_id]
    digest = recipe_hash(recipe)

    def progress(index: int, key: str) -> None:
        job.update(status="running", current_model=SPECS[key].name, current_iteration=index + 1,
                   progress=int(index / len(keys) * 100))

    try:
        job["status"] = "running"
        run = run_training(session.df, recipe, keys, progress)
        with session.lock:
            if db.find_session(session.session_id) is None:
                raise PipelineError("The session was cleared while training.", "SESSION_CLEARED")
            if recipe_hash(session.recipe) != digest:
                raise PipelineError("The recipe changed while training. Start the run again.", "RECIPE_CHANGED")
            trained = [(run.pipelines[r["model_type"]], r) for r in run.results if r["model_type"] in run.pipelines]
            # A run in which nothing trained leaves the earlier models in place.
            kept = store.models.replace(session.session_id, trained, run.holdout) if trained else {}
            for result in run.results:
                stored = kept.get(result["model_type"])
                if isinstance(stored, str):
                    result["not_kept"] = stored
                elif stored is not None:
                    result["fitted_model_id"] = stored.model_id
            payload = {"results": run.results, "evaluation": run.evaluation, "recipe_hash": digest,
                       "trained_at": datetime.now(timezone.utc).isoformat()}
            session.last_prediction = None
            try:
                db.save_results(session.session_id, payload, session.expires_at)
            except Exception as exc:
                log.warning("Could not save scores", error=type(exc).__name__)
        job.update(results=run.results, evaluation=run.evaluation, progress=100, recipe_hash=digest)
        if run.pipelines:
            job["status"] = "completed"
        else:
            reasons = "; ".join(f"{r['model_name']}: {r['error']}" for r in run.results[:3])
            job.update(status="failed", error={"code": "ALL_MODELS_FAILED", "message": f"No model could be trained. {reasons}",
                                               "suggested_action": "Change the recipe or the model choice"})
    except PipelineError as exc:
        job.update(status="failed", error={"code": exc.code, "message": exc.message,
                                           "suggested_action": "Change the recipe and try again"})
    except MemoryError:
        job.update(status="failed", error={"code": "OUT_OF_MEMORY", "message": "The server ran out of memory.",
                                           "suggested_action": "Use fewer rows or fewer models"})
    except Exception as exc:
        log.error("Training job failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        job.update(status="failed", error={"code": "TRAINING_FAILED", "message": "Training stopped unexpectedly.",
                                           "suggested_action": "Try again with fewer models"})


@router.post("")
def start(request: TrainRequest, session: store.Session = Depends(sessions.require_session)):
    keys = list(dict.fromkeys(m if isinstance(m, str) else m.type
                              for m in request.models if isinstance(m, str) or m.enabled))
    if not keys:
        raise sessions.error(422, "NO_MODELS", "Choose at least one model.")
    unknown = [k for k in keys if k not in SPECS]
    if unknown:
        raise sessions.error(422, "UNSUPPORTED_MODEL", f"Unsupported model: {', '.join(unknown)[:100]}.")

    with session.lock:
        data = session.recipe.model_dump(mode="json")
        if request.test_size is not None:
            data["split"]["test_size"] = request.test_size
        if request.random_state is not None:
            data["split"]["seed"] = request.random_state
        if request.positive_class is not None:
            data["positive_class"] = request.positive_class
        recipe = parse_recipe(data)
        report = sessions.require_valid(session, recipe)
        if not report["trainable"]:
            first = report["blockers"][0]
            raise PipelineError(first["message"], first.get("code", "NOT_TRAINABLE"), first.get("step_id"))
        sessions.save_recipe(session, recipe)

    with _lock:
        _prune()
        active = [j for j in _jobs.values() if j["status"] in ACTIVE]
        if any(j["session_id"] == session.session_id for j in active):
            raise sessions.error(409, "ALREADY_TRAINING", "This session already has a training run in progress.")
        if len(active) >= config.MAX_QUEUED_TRAINING_JOBS:
            raise sessions.error(429, "BUSY", "The server is busy training. Try again in a minute.")
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {
            "job_id": job_id, "session_id": session.session_id, "status": "pending", "progress": 0,
            "current_model": None, "current_iteration": 0, "total_iterations": len(keys), "results": [],
            "evaluation": None, "error": None, "created": time.time(), "recipe_hash": recipe_hash(recipe),
        }
    _worker.submit(_run, job_id, session, recipe, keys)
    return {"job_id": job_id, "status": "pending", "recipe_revision": session.revision}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, session: store.Session = Depends(sessions.require_session)):
    job = _jobs.get(job_id)
    if not job or job["session_id"] != session.session_id:
        raise sessions.error(404, "JOB_NOT_FOUND", "This training run is not on the server any more.")
    return {k: v for k, v in job.items() if k not in ("session_id", "created")}


@router.get("/results")
def results(session: store.Session = Depends(sessions.require_session)):
    payload = db.load_results(session.session_id)
    if not payload:
        raise sessions.error(404, "NO_RESULTS", "No models have been trained yet.")
    alive = {m.model_id for m in store.models.list(session.session_id)}
    for result in payload["results"]:
        result["available_for_prediction"] = result.get("fitted_model_id") in alive
    return {**payload, "stale": payload.get("recipe_hash") != recipe_hash(session.recipe)}


@router.get("/models")
def catalog():
    """Which classifiers exist and what each supports."""
    return {"models": capability_list(),
            "limits": {"train_rows": config.MAX_TRAIN_ROWS, "svm_rows": config.MAX_SVM_ROWS,
                       "features": config.MAX_FEATURES}}
