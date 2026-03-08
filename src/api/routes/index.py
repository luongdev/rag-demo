"""
API routes cho indexing operations.
POST /api/index     - Index toàn bộ một service
POST /api/reindex   - Re-index các files cụ thể (dùng bởi git hook)
DELETE /api/service - Xóa toàn bộ service khỏi index
GET  /api/stats     - Thống kê số chunks
"""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.indexer.pipeline import IndexingPipeline, IndexResult
from src.storage.repository import CodeChunkRepository
from src.api.deps import get_pipeline, get_repository

router = APIRouter(prefix="/api", tags=["indexing"])


class IndexServiceRequest(BaseModel):
    repo_path: str
    """Absolute path đến repo cần index"""

    service_name: str
    """Tên service (ví dụ: 'fsextension')"""

    git_branch: Optional[str] = None
    git_commit: Optional[str] = None


class ReindexRequest(BaseModel):
    service_name: str
    """Tên service"""

    changed_files: list[str]
    """Danh sách file paths (relative từ repo root) cần re-index"""

    repo_path: str
    """Absolute path đến repo"""

    git_branch: Optional[str] = None
    git_commit: Optional[str] = None


class IndexResultResponse(BaseModel):
    service: str
    total_files: int
    indexed_files: int
    total_chunks: int
    skipped_files: int
    error_count: int


@router.post("/index", response_model=IndexResultResponse)
async def index_service(
    request: IndexServiceRequest,
    pipeline: IndexingPipeline = Depends(get_pipeline),
):
    """
    Index toàn bộ một service repo.
    Sẽ xóa tất cả chunks cũ của service và index lại từ đầu.
    """
    repo_path = Path(request.repo_path)
    if not repo_path.exists():
        raise HTTPException(status_code=400, detail=f"Repo path not found: {request.repo_path}")

    # Xóa data cũ trước khi full re-index
    repo: CodeChunkRepository = await get_repository()
    await repo.delete_service(request.service_name)

    result: IndexResult = await pipeline.index_service(
        repo_path=repo_path,
        service_name=request.service_name,
        git_branch=request.git_branch,
        git_commit=request.git_commit,
    )

    return IndexResultResponse(
        service=result.service,
        total_files=result.total_files,
        indexed_files=result.indexed_files,
        total_chunks=result.total_chunks,
        skipped_files=result.skipped_files,
        error_count=len(result.errors),
    )


@router.post("/reindex", response_model=IndexResultResponse)
async def reindex_files(
    request: ReindexRequest,
    pipeline: IndexingPipeline = Depends(get_pipeline),
):
    """
    Re-index chỉ các files đã thay đổi (gọi bởi git post-commit hook).
    """
    result: IndexResult = await pipeline.index_service(
        repo_path=Path(request.repo_path),
        service_name=request.service_name,
        git_branch=request.git_branch,
        git_commit=request.git_commit,
        changed_files=request.changed_files,
    )

    return IndexResultResponse(
        service=result.service,
        total_files=result.total_files,
        indexed_files=result.indexed_files,
        total_chunks=result.total_chunks,
        skipped_files=result.skipped_files,
        error_count=len(result.errors),
    )


@router.delete("/service/{service_name}")
async def delete_service_index(service_name: str, repo: CodeChunkRepository = Depends(get_repository)):
    """Xóa toàn bộ index của một service."""
    deleted = await repo.delete_service(service_name)
    return {"service": service_name, "deleted_chunks": deleted}


@router.get("/stats")
async def get_stats(repo: CodeChunkRepository = Depends(get_repository)):
    """Thống kê số chunks theo service/language."""
    return await repo.get_stats()
