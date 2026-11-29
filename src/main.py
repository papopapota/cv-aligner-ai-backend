import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.composition import build_file_storage, build_orchestrator
from src.domain.errors import (
    CVFailedError,
    CVNotFoundError,
    CVNotReadyError,
    InterviewGenerationError,
    InvalidJobUrlError,
    InvalidUploadError,
    JobDescriptionFetchError,
    StorageError,
)
from src.infrastructure.adapters.inbound.api.domain_error_handler import (
    handle_cv_failed,
    handle_cv_not_found,
    handle_cv_not_ready,
    handle_interview_generation,
    handle_invalid_job_url,
    handle_invalid_upload,
    handle_job_description_fetch,
    handle_storage_error,
)
from src.infrastructure.adapters.inbound.api.request_id_middleware import (
    RequestIdMiddleware,
)
from src.infrastructure.adapters.inbound.api.routers.application_router import (
    router as application_router,
)
from src.infrastructure.adapters.inbound.api.routers.auth_router import router as auth_router
from src.infrastructure.adapters.inbound.api.routers.cv_router import (
    router as cvs_router,
)
from src.infrastructure.adapters.inbound.api.routers.job_description_router import (
    router as job_description_router,
)
from src.infrastructure.config import CORSSettings
from src.infrastructure.database import dispose_engine
from src.infrastructure.logging import configure_logging

configure_logging()
logger = logging.getLogger(__name__)

API_V1_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    build_orchestrator()
    try:
        await build_file_storage().ensure_bucket()
    except StorageError:
        logger.warning("Could not ensure the CV storage bucket exists.")
    yield
    await dispose_engine()


app = FastAPI(
    title="CV Aligner AI Backend",
    description="Hexagonal Architecture Multi-Agent CV Optimizer",
    version="0.1.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORSSettings().allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIdMiddleware)


app.add_exception_handler(InvalidUploadError, handle_invalid_upload)
app.add_exception_handler(InvalidJobUrlError, handle_invalid_job_url)
app.add_exception_handler(JobDescriptionFetchError, handle_job_description_fetch)
app.add_exception_handler(CVNotFoundError, handle_cv_not_found)
app.add_exception_handler(CVNotReadyError, handle_cv_not_ready)
app.add_exception_handler(CVFailedError, handle_cv_failed)
app.add_exception_handler(InterviewGenerationError, handle_interview_generation)
app.add_exception_handler(StorageError, handle_storage_error)
app.include_router(cvs_router, prefix=API_V1_PREFIX)
app.include_router(auth_router, prefix=API_V1_PREFIX)
app.include_router(application_router, prefix=API_V1_PREFIX)
app.include_router(job_description_router, prefix=API_V1_PREFIX)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
