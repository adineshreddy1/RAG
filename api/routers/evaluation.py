import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import require_key
from api.schemas import EvalRequest
from rag import store
from rag.evaluation import compare_modes, generate_eval_set, run_eval

router = APIRouter(prefix="/evaluate", tags=["evaluation"], dependencies=[Depends(require_key)])


def _df(req: EvalRequest) -> pd.DataFrame:
    if store.get_collection().count() == 0:
        raise HTTPException(409, "No documents indexed.")
    return pd.DataFrame([i.model_dump() for i in req.items])


@router.post("/generate")
def generate(n: int = Query(20, ge=1, le=100)):
    """Auto-generate test questions from random chunks."""
    if store.get_collection().count() == 0:
        raise HTTPException(409, "No documents indexed.")
    df = generate_eval_set(n)
    return {"items": df.to_dict(orient="records")}


@router.post("")
def evaluate(req: EvalRequest):
    metrics, detail = run_eval(_df(req), req.retrieval.model_dump())
    return {"metrics": metrics, "details": detail.to_dict(orient="records")}


@router.post("/compare")
def compare(req: EvalRequest):
    table = compare_modes(_df(req), req.retrieval.model_dump())
    return {"modes": table.to_dict(orient="index")}
