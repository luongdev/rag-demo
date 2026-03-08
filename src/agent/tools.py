"""
LangChain Tools cho Code RAG Agent.
Các tools này được LangGraph agent dùng để tìm kiếm code.
"""

from typing import Annotated, Optional

from langchain_core.tools import tool

from src.indexer.embedder import get_embedder
from src.storage.repository import CodeChunkRepository

# Repository sẽ được inject khi khởi tạo agent
_repository: Optional[CodeChunkRepository] = None


def set_repository(repo: CodeChunkRepository) -> None:
    global _repository
    _repository = repo


def get_repository() -> CodeChunkRepository:
    if _repository is None:
        raise RuntimeError("Repository not initialized. Call set_repository() first.")
    return _repository


@tool
async def search_code(
    query: Annotated[str, "Mô tả tự nhiên về code bạn muốn tìm"],
    service: Annotated[Optional[str], "Tên service để filter (ví dụ: 'fsextension', 'omicx-cc'). None = tất cả"] = None,
    language: Annotated[Optional[str], "Ngôn ngữ để filter: java, go, typescript, python, csharp"] = None,
    chunk_type: Annotated[Optional[str], "Loại chunk: method, function, class, interface, struct"] = None,
    limit: Annotated[int, "Số kết quả tối đa (1-20)"] = 8,
) -> list[dict]:
    """
    Tìm kiếm code chunks trong codebase theo ngữ nghĩa (semantic search).
    Dùng khi cần tìm implementation của một chức năng, pattern code, hoặc hiểu cách hoạt động của một phần code.
    """
    embedder = get_embedder()
    query_embedding = embedder.embed_single(query)
    repo = get_repository()

    results = await repo.search_similar(
        embedding=query_embedding,
        service=service,
        language=language,
        chunk_type=chunk_type,
        limit=min(limit, 20),
    )

    # Trả về kết quả đã format (bỏ embedding để tiết kiệm token)
    return [
        {
            "similarity": r["similarity"],
            "service": r["service"],
            "file": r["file_path"],
            "language": r["language"],
            "type": r["chunk_type"],
            "name": r["name"],
            "class": r["class_name"],
            "package": r["package_name"],
            "signature": r["signature"],
            "docstring": r["docstring"],
            "content": r["content"],
            "lines": f"{r['line_start']}-{r['line_end']}",
        }
        for r in results
    ]


@tool
async def get_file_chunks(
    file_path: Annotated[str, "Relative path của file từ repo root (ví dụ: 'src/main/java/com/.../JsonCdrProcessor.java')"],
    service: Annotated[str, "Tên service chứa file này"],
) -> list[dict]:
    """
    Lấy tất cả code chunks của một file cụ thể.
    Dùng khi muốn xem toàn bộ nội dung một file.
    """
    repo = get_repository()
    chunks = await repo.get_by_file(service, file_path)
    return [
        {
            "type": c["chunk_type"],
            "name": c["name"],
            "signature": c["signature"],
            "lines": f"{c['line_start']}-{c['line_end']}",
            "content": c["content"],
        }
        for c in chunks
    ]


@tool
async def get_class_methods(
    class_name: Annotated[str, "Tên class/struct/interface (ví dụ: 'JsonCdrProcessor')"],
    service: Annotated[str, "Tên service chứa class này"],
) -> list[dict]:
    """
    Lấy tất cả methods/members của một class.
    Dùng khi muốn hiểu toàn bộ interface của một class trước khi implement thêm.
    """
    repo = get_repository()
    chunks = await repo.get_by_class(service, class_name)
    return [
        {
            "type": c["chunk_type"],
            "name": c["name"],
            "signature": c["signature"],
            "annotations": c["annotations"],
            "docstring": c["docstring"],
            "lines": f"{c['line_start']}-{c['line_end']}",
            "content": c["content"],
        }
        for c in chunks
    ]


@tool
async def find_implementations(
    interface_name: Annotated[str, "Tên interface/abstract class cần tìm implementations"],
    service: Annotated[Optional[str], "Filter theo service (optional)"] = None,
) -> list[dict]:
    """
    Tìm tất cả classes implement một interface hoặc extend một abstract class.
    Dùng để hiểu pattern được dùng trong project và follow cùng convention.
    """
    repo = get_repository()
    chunks = await repo.find_implementations(interface_name, service)
    return [
        {
            "service": c["service"],
            "class": c["name"],
            "file": c["file_path"],
            "signature": c["signature"],
            "package": c["package_name"],
        }
        for c in chunks
    ]


@tool
async def find_usages(
    function_or_class_name: Annotated[str, "Tên function, class, hoặc method cần tìm nơi được sử dụng"],
    service: Annotated[Optional[str], "Filter theo service (optional)"] = None,
) -> list[dict]:
    """
    Tìm nơi một function hoặc class được gọi/sử dụng trong codebase.
    Dùng để hiểu impact khi thay đổi một function, hoặc tìm ví dụ sử dụng.
    """
    repo = get_repository()
    chunks = await repo.find_usages(function_or_class_name, service)
    return [
        {
            "service": c["service"],
            "file": c["file_path"],
            "caller": c["name"],
            "class": c["class_name"],
            "lines": f"{c['line_start']}-{c['line_end']}",
            "content": c["content"][:500] + "..." if len(c.get("content", "")) > 500 else c.get("content", ""),
        }
        for c in chunks
    ]


# Danh sách tất cả tools
ALL_TOOLS = [search_code, get_file_chunks, get_class_methods, find_implementations, find_usages]
