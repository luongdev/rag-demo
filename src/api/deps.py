"""
FastAPI dependencies: database session, repository, pipeline.
"""

from functools import lru_cache
from typing import AsyncGenerator

from fastapi import Depends

from src.config import settings
from src.indexer.pipeline import IndexingPipeline
from src.storage.repository import CodeChunkRepository, create_engine_and_session

# Global engine và session factory
_engine = None
_session_factory = None


def get_session_factory():
    global _engine, _session_factory
    if _session_factory is None:
        _engine, _session_factory = create_engine_and_session()
    return _session_factory


async def get_repository() -> CodeChunkRepository:
    """FastAPI dependency: lấy repository instance."""
    session_factory = get_session_factory()
    return CodeChunkRepository(session_factory)


async def get_pipeline(repo: CodeChunkRepository = Depends(get_repository)) -> IndexingPipeline:
    """FastAPI dependency: lấy pipeline instance."""
    return IndexingPipeline(repository=repo)
