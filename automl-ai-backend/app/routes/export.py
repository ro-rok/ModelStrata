from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel

from app import sessions, store
from app.ml.recipe import recipe_hash
from app.utils import mongodb_client as db

router = APIRouter()


class ExportRequest(BaseModel):
    include_sections: dict[str, bool] = {}


@router.post("/pdf")
def export_pdf(payload: ExportRequest, session: store.Session = Depends(sessions.require_session)):
    saved = db.load_results(session.session_id)
    stale = bool(saved) and saved.get("recipe_hash") != recipe_hash(session.recipe)
    with sessions.compute_slot():
        from app.utils.export_utils import generate_pdf

        body = generate_pdf(session.filename, session.df, session.recipe, saved, stale, payload.include_sections)
    if len(body) > 10 * 1024 * 1024:
        raise sessions.error(413, "REPORT_TOO_LARGE", "The report is over 10 MB. Leave some sections out.")
    return Response(body, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="modelstrata-report.pdf"'})
