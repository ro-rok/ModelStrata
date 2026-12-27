from datetime import timedelta

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app import sessions, store
from app.ml.recipe import recipe_hash
from app.utils import mongodb_client as db

router = APIRouter()


class TargetRequest(BaseModel):
    target_column: str = Field(max_length=500)


class ExtendRequest(BaseModel):
    days: int = Field(7, ge=1, le=7)


@router.get("/state")
def get_state(session: store.Session = Depends(sessions.require_session)):
    return {
        "session_id": session.session_id,
        "expires_at": session.expires_at.isoformat() + "Z",
        "recoverable": session.recoverable,
        "dataset": {
            "filename": session.filename,
            "row_count": len(session.df),
            "column_count": len(session.df.columns),
            "schema": session.schema,
            "target_column": session.recipe.target,
        },
        "recipe": session.recipe.model_dump(mode="json"),
        "recipe_revision": session.revision,
        "recipe_hash": recipe_hash(session.recipe),
    }


@router.put("/target")
def set_target(request: TargetRequest, session: store.Session = Depends(sessions.require_session)):
    if request.target_column not in session.df.columns:
        raise sessions.error(422, "UNKNOWN_COLUMN", "That column is not in the file.")
    with session.lock:
        recipe = session.recipe.model_copy(update={"target": request.target_column, "positive_class": None})
        sessions.require_valid(session, recipe)
        removed = sessions.save_recipe(session, recipe)
    return {"success": True, "target_column": request.target_column, "recipe_revision": session.revision,
            "models_removed": removed}


@router.post("/extend")
def extend(request: ExtendRequest, session: store.Session = Depends(sessions.require_session)):
    expires_at = db.now() + timedelta(days=request.days)
    db.extend_session(session.session_id, expires_at)
    session.expires_at = expires_at
    return {"success": True, "expires_at": expires_at.isoformat() + "Z"}


@router.post("/clear")
def clear(session: store.Session = Depends(sessions.require_session)):
    """Delete the file, the recipe, the scores and any models belonging to this session."""
    db.delete_session(session.session_id)
    store.sessions.drop(session.session_id)
    store.models.forget_session(session.session_id)
    return {"success": True}
