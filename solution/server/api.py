import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from engine.diagnostics import trace
from starlette.background import BackgroundTask
from fastapi.responses import FileResponse, JSONResponse

from engine.process_worker import ProcessWorker
from server.limits import RequestSizeLimit
from engine.scheduler import Scheduler, TierScheduler
from engine.worker import TrainingUnavailable, Worker
from server.jobs import JobRegistry, NoTrainingCapacity
from server.schemas import JobRequest, JobStatus, Receipt


def create_app(worker: Worker | None = None, scheduler_factory: Callable[[], Scheduler] = TierScheduler) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with TemporaryDirectory(prefix="sorpa-") as directory:
            root = Path(directory)
            workers = worker
            if workers is None and (model_path := os.environ.get("SORPA_MODEL_PATH")):
                count = int(os.environ.get("SORPA_GPU_COUNT", "2"))
                if count not in (1, 2):
                    raise ValueError("expected one or two GPU workers")
                workers = [ProcessWorker(i, model_path, root) for i in range(count)]
            jobs = JobRegistry(root, scheduler_factory(), workers if workers is not None else TrainingUnavailable())
            app.state.jobs = jobs
            jobs.start()
            try:
                yield
            finally:
                jobs.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    app.add_middleware(RequestSizeLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid_job(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid job"}, status_code=400)

    @app.post("/v1/jobs")
    def submit(spec: JobRequest) -> Receipt:
        try:
            return app.state.jobs.submit(spec)
        except NoTrainingCapacity:
            raise HTTPException(503, "Training workers unavailable") from None

    def private_status(job_id: str, request: Request) -> JobStatus:
        headers = request.headers.getlist("authorization")
        auth = headers[0] if len(headers) == 1 else ""
        state = app.state.jobs.lookup(job_id, auth)
        if state is None:
            raise HTTPException(404, "Not found")
        return state

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str, request: Request) -> JobStatus:
        return private_status(job_id, request)

    @app.get("/v1/jobs/{job_id}/adapter")
    def adapter(job_id: str, request: Request) -> FileResponse:
        if private_status(job_id, request).status != "done":
            raise HTTPException(409, "Adapter not ready")
        return FileResponse(app.state.jobs.root / f"{job_id}.tar", media_type="application/x-tar",
                            background=BackgroundTask(trace, job_id, "download_sent"))

    @app.get("/v1/stats")
    def stats() -> dict[str, int]:
        if not app.state.jobs.ready:
            raise HTTPException(503, "Training workers unavailable")
        return app.state.jobs.stats()

    return app


app = create_app()
