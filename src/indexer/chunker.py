"""
Chunker: Nhận CodeChunkData từ parser và chuẩn bị để embed.

Strategy mới:
- method/function/template/config_section: KHÔNG bao giờ split.
  Giữ nguyên toàn bộ hàm, jina-embeddings-v2-base-code tự truncate tại 8192 tokens (~32K chars).
- class/interface/struct/enum: chỉ split tại block boundaries (dòng trống),
  không bao giờ cắt giữa logic.
- Không giới hạn số imports.
"""

from dataclasses import dataclass
from typing import Optional

from src.indexer.parsers.base import CodeChunkData

# jina-embeddings-v2-base-code max = 8192 tokens ≈ 4 chars/token
JINA_MAX_CHARS = 32_000

# Ngưỡng để split class/interface (lớn hơn mới split)
LARGE_CHUNK_CHARS = 10_000

# Các chunk type không bao giờ split dù có bao nhiêu dòng
NO_SPLIT_TYPES = {"method", "function", "template", "config_section"}


@dataclass
class PreparedChunk:
    """Chunk đã được chuẩn bị để đưa vào embedder + storage."""

    # Content
    content: str
    context: str        # Enriched string dùng để tạo embedding
    chunk_index: int    # 0-based, nếu class lớn và được chia

    # Metadata
    chunk_type: str
    name: Optional[str]
    signature: Optional[str]
    class_name: Optional[str]
    package_name: Optional[str]
    annotations: list[str]
    imports: list[str]
    docstring: Optional[str]
    line_start: Optional[int]
    line_end: Optional[int]


class Chunker:
    """
    Nhận CodeChunkData từ parser, build context, và tách chỉ khi thực sự cần.
    """

    def prepare(self, chunk: CodeChunkData) -> list[PreparedChunk]:
        """
        Nhận 1 CodeChunkData, trả về 1+ PreparedChunk.

        - method/function/template: KHÔNG split. Nếu vượt JINA_MAX_CHARS,
          truncate phần header chứ không bao giờ cắt content chính.
        - class/interface: split tại block boundaries (blank lines) nếu lớn.
        """
        context = chunk.build_context()

        # Các chunk type quan trọng: KHÔNG split
        if chunk.chunk_type in NO_SPLIT_TYPES:
            if len(context) > JINA_MAX_CHARS:
                context = self._truncate_keeping_content(chunk, context)
            return [self._make(chunk, context, chunk.content, 0)]

        # Chunk nhỏ: không cần split
        if len(context) <= LARGE_CHUNK_CHARS:
            return [self._make(chunk, context, chunk.content, 0)]

        # Chunk lớn (class, enum, ...): split tại block boundaries
        return self._split_by_blocks(chunk)

    def _truncate_keeping_content(
        self, chunk: CodeChunkData, full_context: str
    ) -> str:
        """
        Khi context > JINA_MAX_CHARS, ưu tiên giữ content code chính.
        Rút ngắn phần header (imports, docstring) trước.
        """
        content = chunk.content
        if len(content) >= JINA_MAX_CHARS:
            # Content quá lớn, truncate content nhưng giữ đến cuối hàm (best effort)
            return content[:JINA_MAX_CHARS]

        # Ngân sách còn lại cho header
        header_budget = JINA_MAX_CHARS - len(content) - 4  # "\n\n" separator

        # Build header tối giản
        header_parts = []
        if chunk.package_name:
            header_parts.append(f"// Package/Namespace: {chunk.package_name}")
        if chunk.class_name:
            header_parts.append(f"// In class: {chunk.class_name}")
        if chunk.annotations:
            header_parts.append("\n".join(chunk.annotations))

        # Thêm imports cho đến khi hết budget
        if chunk.imports:
            import_block = "\n".join(chunk.imports)
            # Dành tối đa 40% budget cho imports
            import_budget = header_budget * 4 // 10
            if len(import_block) > import_budget:
                import_block = import_block[:import_budget]
            header_parts.insert(1, import_block)  # sau package

        if chunk.docstring:
            doc = chunk.docstring[:500]  # giới hạn docstring
            header_parts.append(doc)

        header = "\n\n".join(filter(None, header_parts))
        if len(header) > header_budget:
            header = header[:header_budget]

        return header + "\n\n" + content

    def _split_by_blocks(self, chunk: CodeChunkData) -> list[PreparedChunk]:
        """
        Split class/interface/enum lớn tại block boundaries (blank lines).
        Không bao giờ cắt giữa một đoạn liền.
        """
        header = self._build_minimal_header(chunk)
        lines = chunk.content.split("\n")
        parts: list[PreparedChunk] = []
        current_block: list[str] = []
        current_len = len(header)
        chunk_idx = 0
        budget = LARGE_CHUNK_CHARS - len(header) - 4

        for i, line in enumerate(lines):
            line_len = len(line) + 1

            # Tại boundary (dòng trống) và đã đủ lớn → flush
            if line.strip() == "" and current_len > budget // 2 and current_block:
                if current_len + line_len > budget:
                    content_part = "\n".join(current_block)
                    context_part = header + "\n\n" + content_part if header else content_part
                    parts.append(self._make(chunk, context_part, content_part, chunk_idx))
                    chunk_idx += 1
                    current_block = []
                    current_len = len(header)
                    continue

            current_block.append(line)
            current_len += line_len

        # Flush phần còn lại
        if current_block:
            content_part = "\n".join(current_block)
            context_part = header + "\n\n" + content_part if header else content_part
            parts.append(self._make(chunk, context_part, content_part, chunk_idx))

        return parts if parts else [self._make(chunk, chunk.build_context(), chunk.content, 0)]

    def _build_minimal_header(self, chunk: CodeChunkData) -> str:
        """Header tối giản cho split chunks: package + class info (không imports vì quá lớn)."""
        parts = []
        if chunk.package_name:
            parts.append(f"// Package/Namespace: {chunk.package_name}")
        if chunk.class_name:
            parts.append(f"// In class: {chunk.class_name}")
        if chunk.annotations:
            parts.append("\n".join(chunk.annotations))
        return "\n\n".join(filter(None, parts))

    def _make(
        self,
        chunk: CodeChunkData,
        context: str,
        content: str,
        chunk_index: int,
    ) -> PreparedChunk:
        return PreparedChunk(
            content=content,
            context=context,
            chunk_index=chunk_index,
            chunk_type=chunk.chunk_type,
            name=chunk.name,
            signature=chunk.signature,
            class_name=chunk.class_name,
            package_name=chunk.package_name,
            annotations=chunk.annotations,
            imports=chunk.imports,
            docstring=chunk.docstring,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
        )


def prepare_chunks(
    raw_chunks: list[CodeChunkData],
    max_tokens: int = 512,       # giữ param để tương thích, không dùng nữa
    overlap_tokens: int = 50,    # giữ param để tương thích, không dùng nữa
) -> list[PreparedChunk]:
    """Convenience function: prepare tất cả chunks từ một file."""
    chunker = Chunker()
    result = []
    for raw in raw_chunks:
        result.extend(chunker.prepare(raw))
    return result
