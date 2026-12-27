"""The ordered preparation recipe: read, check, save, inspect step by step, export and import."""
import json
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app import sessions, store
from app.ml import inspect as recipe_inspect
from app.ml.errors import PipelineError
from app.ml.pipeline import required_columns
from app.ml.recipe import MODEL_KEYS, RECIPE_VERSION, RecipeDocument, parse_document, parse_recipe, recipe_hash
from app.ml.training import prepare
from app.ml.values import kind_of, records
from app.utils.csv_safety import to_csv

router = APIRouter()


class RecipeBody(BaseModel):
    recipe: dict[str, Any]
    expected_revision: int | None = None


class InspectBody(BaseModel):
    recipe: dict[str, Any] | None = None
    step_index: int = Field(ge=0)
    offset: int = Field(0, ge=0)
    limit: int = Field(20, ge=1, le=100)
    changed_only: bool = True


class ImportBody(BaseModel):
    document: dict[str, Any]


def _view(session: store.Session, report: dict, **extra) -> dict:
    return {
        "recipe": session.recipe.model_dump(mode="json"),
        "revision": session.revision,
        "hash": recipe_hash(session.recipe),
        "report": report,
        **extra,
    }


@router.get("")
def read(session: store.Session = Depends(sessions.require_session)):
    return _view(session, sessions.check_recipe(session, session.recipe))


@router.post("/validate")
def validate(body: RecipeBody, session: store.Session = Depends(sessions.require_session)):
    """Check a recipe that has not been saved."""
    return sessions.check_recipe(session, parse_recipe(body.recipe))


@router.put("")
def save(body: RecipeBody, session: store.Session = Depends(sessions.require_session)):
    """Replace the recipe. One that fails on this table is refused and the saved one stays."""
    recipe = parse_recipe(body.recipe)
    with session.lock:
        if body.expected_revision is not None and body.expected_revision != session.revision:
            raise sessions.error(409, "STALE_REVISION", "The recipe was changed elsewhere. Reload it and try again.")
        report = sessions.require_valid(session, recipe)
        removed = sessions.save_recipe(session, recipe)
    return _view(session, report, models_removed=removed)


@router.post("/inspect")
def inspect(body: InspectBody, session: store.Session = Depends(sessions.require_session)):
    """Before and after one step, fitted on the training rows as training does it."""
    recipe = session.recipe if body.recipe is None else parse_recipe(body.recipe)
    with sessions.compute_slot():
        return recipe_inspect.inspect_step(session.df, recipe, body.step_index, body.offset, body.limit,
                                           body.changed_only)


@router.get("/export")
def export(models: str = Query("", max_length=200), session: store.Session = Depends(sessions.require_session)):
    """A recipe file: steps and settings, with column names and kinds. No values from the table."""
    recipe = session.recipe
    needed = required_columns(list(session.df.columns), recipe.target, recipe.steps)
    document = RecipeDocument(
        format="automatedml-recipe", recipe_version=RECIPE_VERSION, target=recipe.target,
        positive_class=recipe.positive_class, split=recipe.split, steps=recipe.steps,
        required_columns=[{"name": c, "kind": kind_of(session.df[c])} for c in needed],
        models=[m for m in models.split(",") if m in MODEL_KEYS])
    return Response(json.dumps(document.model_dump(mode="json"), indent=2), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="recipe.json"'})


@router.post("/import")
def import_recipe(body: ImportBody, session: store.Session = Depends(sessions.require_session)):
    """Load a recipe file into this session, after checking it fits this table."""
    document = parse_document(body.document)
    df = session.df
    problems = []
    if document.target and document.target not in df.columns:
        problems.append(f'the target "{document.target}" is missing')
    for column in document.required_columns:
        if column.name not in df.columns:
            problems.append(f'"{column.name}" is missing')
        elif kind_of(df[column.name]) != column.kind:
            problems.append(f'"{column.name}" holds {kind_of(df[column.name])} values, not {column.kind}')
    if problems:
        raise PipelineError("This recipe does not fit this table: " + "; ".join(problems[:8]) + ".",
                            "INCOMPATIBLE_DATASET")
    recipe = document.recipe()
    with session.lock:
        report = sessions.require_valid(session, recipe)
        removed = sessions.save_recipe(session, recipe)
    return _view(session, report, models_removed=removed, models=document.models)


@router.get("/data.csv")
def prepared_data(session: store.Session = Depends(sessions.require_session)):
    """
    The table after the recipe, with preparation fitted on the training rows. Balancing rows are not added.
    """
    with sessions.compute_slot():
        done = prepare(session.df, session.recipe)
    parts = [("all", done.train)] if done.mode == "all_rows" else [("train", done.train), ("test", done.test)]
    columns = list(done.train.columns)

    def stream():
        yield to_csv(["row_id", "split", *columns], [])
        for name, frame in parts:
            frame = frame.sort_index()
            for start in range(0, len(frame), 2000):
                chunk = frame.iloc[start: start + 2000]
                body = to_csv(["h"], ([int(i), name, *(r[c] for c in columns)]
                                      for i, r in zip(chunk.index, records(chunk))))
                yield body.split("\n", 1)[1]

    return StreamingResponse(stream(), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="prepared.csv"'})
