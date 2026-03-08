"""
API routes cho query/search operations.

POST /api/query           - Chat với AI agent về code
POST /api/search          - Direct semantic search (không qua LLM)
GET  /api/file            - Lấy tất cả chunks của một file
GET  /api/class           - Lấy tất cả methods của một class
GET  /api/implementations - Tìm implementations của một interface
GET  /api/usages          - Tìm nơi function/class được dùng
"""

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.agent.graph import chat
from src.indexer.embedder import get_embedder
from src.storage.repository import CodeChunkRepository
from src.api.deps import get_repository

router = APIRouter(prefix="/api", tags=["query"])


# ─── Models ───────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []


class ChatResponse(BaseModel):
    answer: str


class SearchRequest(BaseModel):
    query: str
    service: Optional[str] = None
    language: Optional[str] = None
    chunk_type: Optional[str] = None
    limit: int = 10
    min_similarity: float = 0.35


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.post("/query", response_model=ChatResponse)
async def query_codebase(request: ChatRequest):
    """Chat với AI agent về codebase. Agent tự tìm kiếm code liên quan và trả lời."""
    history = [{"role": m.role, "content": m.content} for m in request.history]
    answer = await chat(request.message, history=history if history else None)
    return ChatResponse(answer=answer)


@router.post("/search")
async def search_code(
    request: SearchRequest,
    repo: CodeChunkRepository = Depends(get_repository),
):
    """Direct semantic search không qua LLM. Trả về raw chunks theo similarity."""
    embedder = get_embedder()
    embedding = embedder.embed_single(request.query)

    results = await repo.search_similar(
        embedding=embedding,
        service=request.service,
        language=request.language,
        chunk_type=request.chunk_type,
        limit=request.limit,
        min_similarity=request.min_similarity,
    )

    # Deduplicate
    seen: set[tuple] = set()
    deduped = []
    for r in results:
        key = (r["name"], r["class_name"], r["file_path"])
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    return {
        "query": request.query,
        "total": len(deduped),
        "results": [
            {
                "similarity": r["similarity"],
                "service": r["service"],
                "file": r["file_path"],
                "language": r["language"],
                "type": r["chunk_type"],
                "name": r["name"],
                "class": r["class_name"],
                "signature": r["signature"],
                "lines": f"{r['line_start']}-{r['line_end']}",
                "content": r["content"],
            }
            for r in deduped
        ],
    }


@router.get("/file")
async def get_file_chunks(
    service: str,
    path: str,
    repo: CodeChunkRepository = Depends(get_repository),
):
    """Lấy tất cả code chunks của một file cụ thể."""
    chunks = await repo.get_by_file(service, path)
    return {
        "service": service,
        "file": path,
        "total": len(chunks),
        "chunks": [
            {
                "type": c["chunk_type"],
                "name": c["name"],
                "signature": c["signature"],
                "lines": f"{c['line_start']}-{c['line_end']}",
                "annotations": c["annotations"],
                "docstring": c["docstring"],
                "content": c["content"],
            }
            for c in chunks
        ],
    }


@router.get("/class")
async def get_class_methods(
    service: str,
    class_name: str,
    repo: CodeChunkRepository = Depends(get_repository),
):
    """Lấy tất cả methods/members của một class, struct, hoặc interface."""
    chunks = await repo.get_by_class(service, class_name)
    return {
        "service": service,
        "class": class_name,
        "total": len(chunks),
        "members": [
            {
                "type": c["chunk_type"],
                "name": c["name"],
                "signature": c["signature"],
                "lines": f"{c['line_start']}-{c['line_end']}",
                "annotations": c["annotations"],
                "docstring": c["docstring"],
                "content": c["content"],
            }
            for c in chunks
        ],
    }


@router.get("/implementations")
async def find_implementations(
    interface_name: str,
    service: Optional[str] = None,
    repo: CodeChunkRepository = Depends(get_repository),
):
    """Tìm tất cả class implement một interface hoặc extend abstract class."""
    chunks = await repo.find_implementations(interface_name, service)
    return {
        "interface": interface_name,
        "total": len(chunks),
        "implementations": [
            {
                "service": c["service"],
                "class": c["name"],
                "file": c["file_path"],
                "signature": c.get("signature", ""),
                "package": c.get("package_name", ""),
            }
            for c in chunks
        ],
    }


@router.get("/usages")
async def find_usages(
    name: str,
    service: Optional[str] = None,
    limit: int = 20,
    repo: CodeChunkRepository = Depends(get_repository),
):
    """Tìm nơi một function/class được gọi hoặc sử dụng."""
    chunks = await repo.find_usages(name, service, limit=limit)
    return {
        "name": name,
        "total": len(chunks),
        "usages": [
            {
                "service": c["service"],
                "file": c["file_path"],
                "caller": c["name"],
                "class": c["class_name"],
                "lines": f"{c['line_start']}-{c['line_end']}",
                "content": c["content"][:500],
            }
            for c in chunks
        ],
    }
