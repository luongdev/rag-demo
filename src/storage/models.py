from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    DateTime,
    Index,
    Integer,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class CodeChunk(Base):
    """Mỗi row = 1 function/method/class/struct được index từ codebase."""

    __tablename__ = "code_chunks"

    # Primary key
    id: Mapped[UUID] = mapped_column(PgUUID(as_uuid=True), primary_key=True, default=uuid4)

    # --- Identity ---
    service: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    # Tên service, ví dụ: "fsextension", "omicx-cc"

    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    # Relative path từ repo root, ví dụ: "src/main/java/com/.../JsonCdrProcessor.java"

    language: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    # java | go | typescript | python | csharp

    # --- Code Structure ---
    chunk_type: Mapped[str] = mapped_column(Text, nullable=False)
    # method | function | class | interface | struct | enum | constant_block | config_section

    name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Tên hàm/method/class, ví dụ: "processJsonCdr"

    signature: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Full signature, ví dụ: "public CallHistory processJsonCdr(JsonCdr cdr) throws Exception"

    class_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Parent class/struct/interface, ví dụ: "JsonCdrProcessor"

    package_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Package/namespace/module, ví dụ: "com.metechvn.fsextension.domain.processors"

    # --- Context ---
    annotations: Mapped[Optional[list[str]]] = mapped_column(ARRAY(Text), nullable=True)
    # Java: ["@Service", "@Transactional"], Go: ["//go:generate"], etc.

    imports: Mapped[Optional[list[str]]] = mapped_column(ARRAY(Text), nullable=True)
    # Import statements liên quan đến chunk này

    docstring: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Javadoc, godoc, jsdoc, Python docstring, XML doc comment

    # --- Location ---
    line_start: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    line_end: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- Content ---
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Actual code của chunk (method body, class definition, etc.)

    context: Mapped[str] = mapped_column(Text, nullable=False)
    # Enriched content dùng để embed:
    # = imports (top 20) + class header + docstring + content

    # --- Git Tracking ---
    git_branch: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    git_commit: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Embedding ---
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(768), nullable=True)
    # jina-embeddings-v2-base-code output, 768 dimensions

    # --- Timestamps ---
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        # Vector similarity index (IVFFlat for cosine distance)
        # Cần tạo sau khi load data đủ nhiều: CREATE INDEX CONCURRENTLY ...
        Index("ix_code_chunks_service_language", "service", "language"),
        Index("ix_code_chunks_file_service", "file_path", "service"),
        Index("ix_code_chunks_class_service", "class_name", "service"),
    )

    def __repr__(self) -> str:
        return f"<CodeChunk {self.service}/{self.file_path}:{self.name}>"
