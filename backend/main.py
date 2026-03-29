from fastapi import FastAPI

from backend.api.routes import router as api_router
from backend.config import settings

app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
)

app.include_router(api_router, prefix="/api")
