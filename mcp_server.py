#!/usr/bin/env python3
"""
MCP Server cho Codebase RAG — thin HTTP client.

Server này chỉ là proxy đến FastAPI đang chạy (Docker hoặc local).
Không cần torch, pgvector, hay source code của RAG system.
Chỉ cần: pip install mcp httpx

─── Yêu cầu ──────────────────────────────────────────────────────────────────
FastAPI server phải đang chạy:
  Local:  poetry run uvicorn src.api.main:app --port 8000
  Docker: docker compose up -d

─── Cài đặt MCP vào Claude Code ─────────────────────────────────────────────
  claude mcp add codebase-rag --scope user \
    -e RAG_API_URL=http://localhost:8000 \
    -- python /Users/luong/workspace/dev/RAG/mcp_server.py

  # Hoặc nếu dùng poetry venv:
  claude mcp add codebase-rag --scope user \
    -e RAG_API_URL=http://localhost:8000 \
    -- /Users/luong/Library/Caches/pypoetry/virtualenvs/codebase-rag-P84159sQ-py3.14/bin/python \
       /Users/luong/workspace/dev/RAG/mcp_server.py

─── Tools ────────────────────────────────────────────────────────────────────
  search_code          — Semantic search theo mô tả tự nhiên
  get_file_chunks      — Xem toàn bộ code của một file
  get_class_methods    — Xem tất cả methods của một class
  find_implementations — Tìm class implement interface
  find_usages          — Tìm nơi function/class được gọi
  get_stats            — Thống kê dữ liệu đã index
"""

import os
import sys
from typing import Optional

import httpx
from mcp.server.fastmcp import FastMCP

# ─── Config ───────────────────────────────────────────────────────────────────
API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")

# ─── HTTP client (sync wrapper vì FastMCP tools có thể là sync) ───────────────
_client: Optional[httpx.AsyncClient] = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=API_URL, timeout=30.0)
    return _client


# ─── MCP Server ───────────────────────────────────────────────────────────────
mcp = FastMCP(
    name="Codebase RAG",
    instructions=f"""
Bạn có thể search code trong codebase đã được index.
API server: {API_URL}

Services có sẵn thường là: web-frontend (Angular/TypeScript), web-backend (C#), fsextension (Java)

Khi cần tìm code:
- search_code()          → tìm kiếm ngữ nghĩa bất kỳ
- get_class_methods()    → khi biết tên class
- get_file_chunks()      → khi biết đường dẫn file
- find_implementations() → tìm class implement interface
- find_usages()          → tìm nơi function được gọi
- get_stats()            → xem services nào đang có trong DB
""",
)


@mcp.tool()
async def search_code(
    query: str,
    service: Optional[str] = None,
    language: Optional[str] = None,
    chunk_type: Optional[str] = None,
    limit: int = 8,
) -> str:
    """
    Tìm kiếm code bằng ngữ nghĩa trong toàn bộ codebase đã index.

    Args:
        query: Mô tả chức năng cần tìm (tiếng Việt hoặc English)
        service: Filter service — 'web-frontend', 'web-backend', 'fsextension'. None = tất cả
        language: Filter ngôn ngữ — 'typescript', 'csharp', 'java', 'go', 'python', 'html'
        chunk_type: Filter loại — 'method', 'function', 'class', 'interface', 'template'
        limit: Số kết quả tối đa (1-20)
    """
    client = _get_client()
    try:
        resp = await client.post("/api/search", json={
            "query": query,
            "service": service,
            "language": language,
            "chunk_type": chunk_type,
            "limit": min(limit, 20),
        })
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}.\nHãy chạy: docker compose up -d"
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code} — {e.response.text}"

    data = resp.json()
    results = data.get("results", [])
    if not results:
        return f"Không tìm thấy code nào phù hợp với query: '{query}'"

    parts = []
    for r in results:
        name_part = f"{r['class']}.{r['name']}" if r.get("class") else r.get("name") or "(anonymous)"
        header = f"[{r['similarity']:.2f}] {r['service']} | {r['language']} | {r['type']} | {name_part}"
        header += f"\nFile: {r['file']}:{r['lines'].split('-')[0]}"
        if r.get("signature"):
            header += f"\nSignature: {r['signature']}"
        parts.append(f"{header}\n```\n{r['content']}\n```")

    return f"Tìm thấy {len(results)} kết quả:\n\n" + "\n\n---\n\n".join(parts)


@mcp.tool()
async def get_file_chunks(file_path: str, service: str) -> str:
    """
    Lấy toàn bộ code của một file cụ thể.

    Args:
        file_path: Relative path từ repo root.
                   Ví dụ: 'src/app/main/services/contacts/contact.component.ts'
                          'src/CrmCloud.Admin.Application/Services/Contacts/ContactAppService.cs'
        service: Tên service — 'web-frontend', 'web-backend', 'fsextension'
    """
    client = _get_client()
    try:
        resp = await client.get("/api/file", params={"service": service, "path": file_path})
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}."
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code}"

    data = resp.json()
    chunks = data.get("chunks", [])
    if not chunks:
        return f"Không tìm thấy file '{file_path}' trong service '{service}'.\nGợi ý: Dùng search_code() để tìm file theo tên."

    lines = [f"File: {file_path} | {service} | {len(chunks)} chunks\n"]
    for c in chunks:
        header = f"--- {c['type']}: {c['name'] or '(anonymous)'}"
        if c.get("signature"):
            header += f" | {c['signature']}"
        header += f" (line {c['lines']}) ---"
        lines.append(f"\n{header}\n```\n{c['content']}\n```")

    return "\n".join(lines)


@mcp.tool()
async def get_class_methods(class_name: str, service: str) -> str:
    """
    Lấy tất cả methods, properties, members của một class/interface/struct.

    Args:
        class_name: Tên class. Ví dụ: 'ContactAppService', 'ContactServiceProxy', 'JsonCdrProcessor'
        service: Tên service — 'web-frontend', 'web-backend', 'fsextension'
    """
    client = _get_client()
    try:
        resp = await client.get("/api/class", params={"service": service, "class_name": class_name})
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}."
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code}"

    data = resp.json()
    members = data.get("members", [])
    if not members:
        return f"Không tìm thấy class '{class_name}' trong service '{service}'."

    lines = [f"Class: {class_name} | {service} | {len(members)} members\n"]
    for c in members:
        sig = c.get("signature") or c["name"] or "(anonymous)"
        header = f"\n--- {c['type']}: {sig} (line {c['lines']}) ---"
        if c.get("annotations"):
            header += f"\nAnnotations: {', '.join(c['annotations'])}"
        if c.get("docstring"):
            header += f"\n// {c['docstring'][:150].strip()}"
        lines.append(f"{header}\n```\n{c['content']}\n```")

    return "\n".join(lines)


@mcp.tool()
async def find_implementations(interface_name: str, service: Optional[str] = None) -> str:
    """
    Tìm tất cả class implement một interface hoặc extend abstract class.

    Args:
        interface_name: Tên interface/abstract class. Ví dụ: 'IContactRepository', 'BaseParser'
        service: Filter theo service (optional, None = tất cả)
    """
    client = _get_client()
    params = {"interface_name": interface_name}
    if service:
        params["service"] = service
    try:
        resp = await client.get("/api/implementations", params=params)
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}."
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code}"

    data = resp.json()
    impls = data.get("implementations", [])
    if not impls:
        return f"Không tìm thấy implementation nào của '{interface_name}'."

    lines = [f"Implementations of '{interface_name}' ({len(impls)} found):\n"]
    for c in impls:
        lines.append(
            f"  - [{c['service']}] {c['class']}\n"
            f"    File: {c['file']}\n"
            f"    {c.get('signature', '')}"
        )
    return "\n".join(lines)


@mcp.tool()
async def find_usages(function_or_class_name: str, service: Optional[str] = None) -> str:
    """
    Tìm nơi một function/method/class được gọi hoặc sử dụng.

    Args:
        function_or_class_name: Tên cần tìm. Ví dụ: 'CreateContact', 'newCreateContact', 'ContactServiceProxy'
        service: Filter theo service (optional)
    """
    client = _get_client()
    params = {"name": function_or_class_name}
    if service:
        params["service"] = service
    try:
        resp = await client.get("/api/usages", params=params)
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}."
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code}"

    data = resp.json()
    usages = data.get("usages", [])
    if not usages:
        return f"Không tìm thấy nơi nào dùng '{function_or_class_name}'."

    lines = [f"Usages of '{function_or_class_name}' ({len(usages)} found):\n"]
    for c in usages:
        caller = c.get("caller") or "(anonymous)"
        class_info = f" in {c['class']}" if c.get("class") else ""
        lines.append(
            f"\n  [{c['service']}] {caller}{class_info}\n"
            f"  File: {c['file']}:{c['lines'].split('-')[0]}\n"
            f"```\n{c['content']}\n```"
        )
    return "\n".join(lines)


@mcp.tool()
async def get_stats() -> str:
    """
    Xem thống kê số chunks đã index theo service và ngôn ngữ.
    Dùng để biết dữ liệu nào đang có sẵn để search.
    """
    client = _get_client()
    try:
        resp = await client.get("/api/stats")
        resp.raise_for_status()
    except httpx.ConnectError:
        return f"❌ Không kết nối được tới RAG API tại {API_URL}.\nHãy chạy: docker compose up -d"
    except httpx.HTTPStatusError as e:
        return f"❌ API lỗi: {e.response.status_code}"

    stats = resp.json()
    if not stats:
        return "Database trống. Chưa có dữ liệu nào được index."

    lines = [f"=== Codebase RAG Stats (API: {API_URL}) ===\n"]
    total = 0
    for service, data in stats.items():
        if isinstance(data, dict):
            count = data.get("total", 0)
            total += count
            lines.append(f"  {service}: {count:,} chunks")
            for lang, cnt in data.get("by_language", {}).items():
                lines.append(f"    └─ {lang}: {cnt:,}")
        else:
            total += int(data)
            lines.append(f"  {service}: {data:,} chunks")

    lines.append(f"\nTotal: {total:,} chunks")
    return "\n".join(lines)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mcp.run(transport="stdio")
