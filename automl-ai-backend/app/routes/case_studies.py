"""
Case studies: a recorded benchmark served as it is, a leakage audit of any recipe, and one bounded live run.
None of these open a session or keep a model.
"""
import json
from typing import Any

from fastapi import APIRouter
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from app import case_studies, sessions
from app.ml.audit import audit
from app.ml.recipe import parse_recipe

router = APIRouter()


class AuditBody(BaseModel):
    recipe: dict[str, Any]


class LiveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(42, ge=0, le=9999)


def _known(slug: str) -> None:
    if slug not in case_studies.CATALOG:
        raise sessions.error(404, "CASE_STUDY_NOT_FOUND", "There is no case study by that name.")


@router.get("")
def catalog():
    return {"case_studies": [
        {"slug": slug, "title": item["title"], "summary": item["summary"],
         "benchmark_version": case_studies.benchmark(slug)["benchmark_version"]}
        for slug, item in case_studies.CATALOG.items()]}


@router.post("/audit")
def check(body: AuditBody):
    """Audit any recipe's step order. Reads no data."""
    return audit(parse_recipe(body.recipe))


@router.get("/{slug}")
def recorded(slug: str):
    """The benchmark as recorded. Nothing is trained to answer this."""
    _known(slug)
    return case_studies.benchmark(slug)


@router.get("/{slug}/recipes/{name}")
def recipe_file(slug: str, name: str):
    _known(slug)
    if name not in case_studies.PIPELINES:
        raise sessions.error(404, "CASE_STUDY_NOT_FOUND", "There is no pipeline by that name.")
    filename = f"{slug}-{name}{'-educational-only' if name == 'incorrect' else ''}.recipe.json"
    return Response(json.dumps(case_studies.recipe_document(slug, name), indent=2), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.post("/{slug}/live")
def live(slug: str, body: LiveBody):
    """Train one model both ways, now. Takes a compute slot like any other training."""
    _known(slug)
    from app.case_studies.stroke import experiment

    with sessions.compute_slot():
        return experiment.live(body.seed)
