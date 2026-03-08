"""Initial schema: code_chunks table with pgvector

Revision ID: 001
Revises:
Create Date: 2026-03-07
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import ARRAY, UUID

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Bật pgvector extension
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")  # for text search

    op.create_table(
        "code_chunks",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        # Identity
        sa.Column("service", sa.Text, nullable=False),
        sa.Column("file_path", sa.Text, nullable=False),
        sa.Column("language", sa.Text, nullable=False),
        # Code structure
        sa.Column("chunk_type", sa.Text, nullable=False),
        sa.Column("name", sa.Text, nullable=True),
        sa.Column("signature", sa.Text, nullable=True),
        sa.Column("class_name", sa.Text, nullable=True),
        sa.Column("package_name", sa.Text, nullable=True),
        # Context
        sa.Column("annotations", ARRAY(sa.Text), nullable=True),
        sa.Column("imports", ARRAY(sa.Text), nullable=True),
        sa.Column("docstring", sa.Text, nullable=True),
        # Location
        sa.Column("line_start", sa.Integer, nullable=True),
        sa.Column("line_end", sa.Integer, nullable=True),
        # Content
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("context", sa.Text, nullable=False),
        # Git tracking
        sa.Column("git_branch", sa.Text, nullable=True),
        sa.Column("git_commit", sa.Text, nullable=True),
        # Embedding (jina-embeddings-v2-base-code: 768 dims)
        sa.Column("embedding", Vector(768), nullable=True),
        # Timestamps
        sa.Column(
            "indexed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("NOW()"),
            nullable=False,
        ),
    )

    # Composite indexes cho filtering
    op.create_index("ix_code_chunks_service_language", "code_chunks", ["service", "language"])
    op.create_index("ix_code_chunks_file_service", "code_chunks", ["file_path", "service"])
    op.create_index("ix_code_chunks_class_service", "code_chunks", ["class_name", "service"])
    op.create_index("ix_code_chunks_service", "code_chunks", ["service"])

    # Vector index sẽ được tạo sau khi có đủ data (tối thiểu vài trăm rows)
    # Chạy thủ công: CREATE INDEX CONCURRENTLY ix_code_chunks_embedding
    #                ON code_chunks USING ivfflat (embedding vector_cosine_ops)
    #                WITH (lists = 100);


def downgrade() -> None:
    op.drop_table("code_chunks")
    op.execute("DROP EXTENSION IF EXISTS vector")
