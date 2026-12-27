"""Pages of the uploaded table."""
from fastapi import APIRouter, Depends, Query

from app import sessions, store
from app.ml.values import records

router = APIRouter()


@router.get("/rows")
def rows(offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
         session: store.Session = Depends(sessions.require_session)):
    page = session.df.iloc[offset: offset + limit]
    return {
        "total": len(session.df),
        "offset": offset,
        "columns": list(session.df.columns),
        "rows": [{"row": int(i), "values": v} for i, v in zip(page.index, records(page))],
    }
