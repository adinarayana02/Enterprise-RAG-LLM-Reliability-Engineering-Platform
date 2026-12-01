"""
routes/eval.py
--------------
Endpoints for real-time RAG evaluation and benchmark management in FastAPI:
  - Evaluation summary & quality metrics
  - Real-time audit logs of evaluated user queries
  - Retrieval configuration preset management (Baseline, Balanced, Advanced)
  - Scenario benchmark runner
  - results.csv export
"""

import os
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, FileResponse

from config import Config
from services.evaluation_service import evaluator_service
from services.benchmark_runner import benchmark_runner
from services.retriever import get_active_retrieval_config, set_active_retrieval_config
from utils.helpers import success_response, error_response
from utils.decorators import login_required
from utils.logger import get_logger

logger = get_logger(__name__)

eval_router = APIRouter(prefix="/api/eval", tags=["Evaluation"])
eval_bp = eval_router  # Backwards compatibility alias


@eval_router.get("/stats")
@login_required
async def get_eval_stats(request: Request):
    """Returns aggregated real-time production RAG evaluation metrics."""
    metrics = evaluator_service.get_summary_metrics()
    active_cfg = get_active_retrieval_config()
    return success_response(data={
        "metrics": metrics,
        "active_retrieval_config": active_cfg,
    })


@eval_router.get("/recent")
@login_required
async def get_recent_evaluations(request: Request, limit: int = 20):
    """Returns recent evaluated query turns with claim-by-claim verification."""
    recent = evaluator_service.get_recent_evaluations(limit=limit)
    return success_response(data=recent)


@eval_router.get("/configs")
@login_required
async def list_configs(request: Request):
    """List available retrieval configuration presets and the active one."""
    active = get_active_retrieval_config()
    return success_response(data={
        "active": active,
        "available": Config.RETRIEVAL_CONFIGS,
    })


@eval_router.post("/configs")
@login_required
async def switch_config(request: Request):
    """Set the active retrieval configuration preset (baseline | balanced | advanced)."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    preset_name = payload.get("preset", "").strip().lower()
    try:
        new_cfg = set_active_retrieval_config(preset_name)
        return success_response(data=new_cfg, message=f"Retrieval preset set to {new_cfg['name']}")
    except ValueError as e:
        return JSONResponse(error_response(str(e), "INVALID_CONFIG"), status_code=400)


@eval_router.post("/benchmark/run")
@login_required
async def run_benchmark(request: Request):
    """
    Execute a controlled benchmark scenario:
    'Steady Load' | 'Burst Load' | 'Sustained Overload' | 'Reduced RPM' | 'Daily Budget Exhaustion'
    """
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    scenario = payload.get("scenario", "Steady Load")
    retrieval_setting = payload.get("retrieval_setting", "Balanced")
    request_count = int(payload.get("request_count", 10))
    async_run = payload.get("async", True)

    valid_scenarios = [
        "Steady Load",
        "Burst Load",
        "Sustained Overload",
        "Reduced RPM",
        "Daily Budget Exhaustion",
    ]
    if scenario not in valid_scenarios:
        return JSONResponse(
            error_response(f"Invalid scenario. Must be one of: {valid_scenarios}", "BAD_SCENARIO"),
            status_code=400,
        )

    try:
        result = benchmark_runner.run_scenario(
            scenario_name=scenario,
            retrieval_setting=retrieval_setting,
            request_count=request_count,
            async_run=async_run,
        )
        return success_response(data=result, message=f"Scenario '{scenario}' initiated")
    except RuntimeError as e:
        return JSONResponse(error_response(str(e), "BENCHMARK_BUSY"), status_code=409)
    except Exception as e:
        logger.exception("Benchmark run error")
        return JSONResponse(error_response(str(e), "SERVER_ERROR"), status_code=500)


@eval_router.get("/benchmark/status")
@login_required
async def benchmark_status(request: Request):
    """Get live progress and results of ongoing/latest benchmark."""
    status = benchmark_runner.get_status()
    return success_response(data=status)


@eval_router.get("/benchmark/export")
@login_required
async def export_results_csv(request: Request):
    """Download results.csv containing raw request-level measurements."""
    csv_path = Config.RESULTS_CSV_PATH
    if not os.path.exists(csv_path):
        return JSONResponse(error_response("results.csv has not been generated yet.", "FILE_NOT_FOUND"), status_code=404)

    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename="results.csv",
    )
