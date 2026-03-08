"""
Repository: CRUD operations cho code_chunks table.
Dùng SQLAlchemy async + pgvector.
"""

import logging
from typing import Optional
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.storage.models import CodeChunk

logger = logging.getLogger(__name__)


def create_engine_and_session():
    """Tạo async engine và session factory."""
    engine = create_async_engine(
        settings.database_url,
        pool_size=10,
        max_overflow=20,
        echo=False,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return engine, session_factory


class CodeChunkRepository:
    """Repository cho code_chunks table."""

    def __init__(self, session_factory: async_sessionmaker):
        self.session_factory = session_factory

    async def bulk_insert(self, records: list[dict]) -> int:
        """
        Bulk insert nhiều chunks cùng lúc.

        Args:
            records: Danh sách dicts, mỗi dict chứa đầy đủ fields của CodeChunk

        Returns:
            Số lượng records đã insert
        """
        if not records:
            return 0

        chunks = [CodeChunk(**r) for r in records]
        async with self.session_factory() as session:
            session.add_all(chunks)
            await session.commit()
        return len(chunks)

    async def delete_by_files(self, service: str, file_paths: list[str]) -> int:
        """
        Xóa tất cả chunks của các files cụ thể trong một service.
        Dùng khi re-index sau git commit.
        """
        if not file_paths:
            return 0
        async with self.session_factory() as session:
            result = await session.execute(
                delete(CodeChunk).where(
                    CodeChunk.service == service,
                    CodeChunk.file_path.in_(file_paths),
                )
            )
            await session.commit()
            return result.rowcount

    async def delete_service(self, service: str) -> int:
        """Xóa toàn bộ chunks của một service (dùng khi full re-index)."""
        async with self.session_factory() as session:
            result = await session.execute(
                delete(CodeChunk).where(CodeChunk.service == service)
            )
            await session.commit()
            return result.rowcount

    async def search_similar(
        self,
        embedding: list[float],
        service: Optional[str] = None,
        language: Optional[str] = None,
        chunk_type: Optional[str] = None,
        class_name: Optional[str] = None,
        limit: int = 10,
        min_similarity: float = 0.3,
    ) -> list[dict]:
        """
        Tìm kiếm chunks tương tự dựa trên vector embedding (cosine similarity).

        Args:
            embedding: Query embedding vector (768 dims)
            service: Filter theo service name (optional)
            language: Filter theo language (optional)
            chunk_type: Filter theo loại chunk (optional)
            class_name: Filter theo class (optional)
            limit: Số kết quả tối đa
            min_similarity: Ngưỡng similarity tối thiểu (0-1)

        Returns:
            Danh sách chunks với similarity score, sắp xếp theo similarity giảm dần
        """
        async with self.session_factory() as session:
            # Build query với pgvector cosine distance
            # cosine_distance = 1 - cosine_similarity
            # Nên min_similarity = 0.3 → max_distance = 0.7
            max_distance = 1 - min_similarity

            query = select(
                CodeChunk,
                (1 - CodeChunk.embedding.cosine_distance(embedding)).label("similarity"),
            ).where(
                CodeChunk.embedding.cosine_distance(embedding) < max_distance
            )

            # Apply filters
            if service:
                query = query.where(CodeChunk.service == service)
            if language:
                query = query.where(CodeChunk.language == language)
            if chunk_type:
                query = query.where(CodeChunk.chunk_type == chunk_type)
            if class_name:
                query = query.where(CodeChunk.class_name == class_name)

            query = query.order_by(
                CodeChunk.embedding.cosine_distance(embedding)
            ).limit(limit)

            result = await session.execute(query)
            rows = result.all()

            return [
                {
                    **self._chunk_to_dict(chunk),
                    "similarity": float(similarity),
                }
                for chunk, similarity in rows
            ]

    async def get_by_file(self, service: str, file_path: str) -> list[dict]:
        """Lấy tất cả chunks của một file."""
        async with self.session_factory() as session:
            result = await session.execute(
                select(CodeChunk)
                .where(CodeChunk.service == service, CodeChunk.file_path == file_path)
                .order_by(CodeChunk.line_start)
            )
            return [self._chunk_to_dict(row) for row in result.scalars()]

    async def get_by_class(self, service: str, class_name: str) -> list[dict]:
        """Lấy tất cả methods/members của một class."""
        async with self.session_factory() as session:
            result = await session.execute(
                select(CodeChunk)
                .where(CodeChunk.service == service, CodeChunk.class_name == class_name)
                .order_by(CodeChunk.line_start)
            )
            return [self._chunk_to_dict(row) for row in result.scalars()]

    async def find_implementations(self, interface_name: str, service: Optional[str] = None) -> list[dict]:
        """
        Tìm classes implement một interface.
        Heuristic: tìm chunks có signature chứa interface name.
        """
        async with self.session_factory() as session:
            query = select(CodeChunk).where(
                CodeChunk.chunk_type.in_(["class", "struct"]),
                CodeChunk.signature.ilike(f"%{interface_name}%"),
            )
            if service:
                query = query.where(CodeChunk.service == service)
            result = await session.execute(query)
            return [self._chunk_to_dict(row) for row in result.scalars()]

    async def find_usages(self, function_name: str, service: Optional[str] = None, limit: int = 20) -> list[dict]:
        """
        Tìm nơi một function được gọi (text search trong content).
        """
        async with self.session_factory() as session:
            query = select(CodeChunk).where(
                CodeChunk.content.ilike(f"%{function_name}%"),
                CodeChunk.name != function_name,  # Không trả về definition
            )
            if service:
                query = query.where(CodeChunk.service == service)
            result = await session.execute(query.limit(limit))
            return [self._chunk_to_dict(row) for row in result.scalars()]

    async def get_stats(self) -> dict:
        """Lấy thống kê về số chunks theo service/language."""
        async with self.session_factory() as session:
            result = await session.execute(
                text("""
                    SELECT service, language, chunk_type, COUNT(*) as count
                    FROM code_chunks
                    GROUP BY service, language, chunk_type
                    ORDER BY service, language, count DESC
                """)
            )
            rows = result.all()
            return {
                "total": sum(r.count for r in rows),
                "by_service": {},
                "breakdown": [
                    {"service": r.service, "language": r.language, "chunk_type": r.chunk_type, "count": r.count}
                    for r in rows
                ],
            }

    async def create_vector_index(self) -> None:
        """
        Tạo IVFFlat index cho pgvector sau khi có đủ data.
        Cần chạy sau khi index xong lần đầu (>= 1000 rows).
        """
        async with self.session_factory() as session:
            await session.execute(text(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_code_chunks_embedding "
                "ON code_chunks USING ivfflat (embedding vector_cosine_ops) "
                "WITH (lists = 100)"
            ))
            await session.commit()
            logger.info("Vector index created")

    @staticmethod
    def _chunk_to_dict(chunk: CodeChunk) -> dict:
        return {
            "id": str(chunk.id),
            "service": chunk.service,
            "file_path": chunk.file_path,
            "language": chunk.language,
            "chunk_type": chunk.chunk_type,
            "name": chunk.name,
            "signature": chunk.signature,
            "class_name": chunk.class_name,
            "package_name": chunk.package_name,
            "annotations": chunk.annotations,
            "imports": chunk.imports,
            "docstring": chunk.docstring,
            "line_start": chunk.line_start,
            "line_end": chunk.line_end,
            "content": chunk.content,
            "git_branch": chunk.git_branch,
            "git_commit": chunk.git_commit,
            "indexed_at": chunk.indexed_at.isoformat() if chunk.indexed_at else None,
        }
