"""
FastAPI application entry point.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agent.tools import set_repository
from src.api.deps import get_repository
from src.api.routes import index as index_router
from src.api.routes import query as query_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="Codebase RAG API",
    description="AI-powered code search and generation for microservices",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(index_router.router)
app.include_router(query_router.router)


@app.on_event("startup")
async def startup_event():
    """Khởi tạo repository và inject vào agent tools."""
    repo = await get_repository()
    set_repository(repo)
    logging.getLogger(__name__).info("RAG API started. Repository initialized.")


@app.get("/health")
async def health():
    return {"status": "ok"}
