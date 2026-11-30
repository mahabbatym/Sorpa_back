from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from engine.scheduler import Scheduler, TierScheduler
from engine.worker import TrainingUnavailable, Worker
from server.jobs import JobRegistry
from server.schemas import JobRequest, JobStatus, Receipt


def create_app(worker: Worker | None = None, scheduler_factory: Callable[[], Scheduler] = TierScheduler) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with TemporaryDirectory(prefix="sorpa-") as directory:
            jobs = JobRegistry(Path(directory), scheduler_factory(), worker if worker is not None else TrainingUnavailable())
            app.state.jobs = jobs
            jobs.start()
            try:
                yield
            finally:
                jobs.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_job(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid job"}, status_code=400)

    @app.post("/v1/jobs")
    def submit(spec: JobRequest) -> Receipt:
        return app.state.jobs.submit(spec)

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
        return FileResponse(app.state.jobs.root / f"{job_id}.tar", media_type="application/x-tar")

    @app.get("/v1/stats")
    def stats() -> dict[str, int]:
        return app.state.jobs.stats()

    return app


app = create_app()
