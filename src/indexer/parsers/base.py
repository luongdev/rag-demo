from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CodeChunkData:
    """Dữ liệu một chunk code được extract từ AST parser."""

    # Nội dung code
    content: str
    """Actual code của chunk (method body, class definition, etc.)"""

    # Identity
    chunk_type: str
    """method | function | class | interface | struct | enum | constant_block | config_section"""

    name: Optional[str] = None
    """Tên hàm/method/class"""

    signature: Optional[str] = None
    """Full signature bao gồm return type + params"""

    class_name: Optional[str] = None
    """Parent class/struct/interface"""

    package_name: Optional[str] = None
    """Package/namespace/module"""

    # Context
    annotations: list[str] = field(default_factory=list)
    """Java: @Service, @Transactional, Go: //go:generate, etc."""

    imports: list[str] = field(default_factory=list)
    """Import statements liên quan"""

    docstring: Optional[str] = None
    """Javadoc, godoc, jsdoc, Python docstring, XML doc comment"""

    # Location
    line_start: Optional[int] = None
    line_end: Optional[int] = None

    def build_context(self) -> str:
        """
        Tạo enriched context để embed.
        Bao gồm: package + imports + class header + docstring + content
        """
        parts: list[str] = []

        if self.package_name:
            parts.append(f"// Package/Namespace: {self.package_name}")

        if self.imports:
            parts.append("\n".join(self.imports))

        if self.class_name:
            parts.append(f"// In class: {self.class_name}")

        if self.annotations:
            parts.append("\n".join(self.annotations))

        if self.docstring:
            parts.append(self.docstring)

        parts.append(self.content)

        return "\n\n".join(filter(None, parts))


class BaseParser(ABC):
    """Abstract base class cho tất cả language parsers."""

    @property
    @abstractmethod
    def language(self) -> str:
        """Tên ngôn ngữ: java, go, typescript, python, csharp"""
        ...

    @abstractmethod
    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        """
        Parse một file source code và trả về danh sách chunks.

        Args:
            file_path: Đường dẫn đến file
            source_code: Nội dung file dưới dạng string

        Returns:
            Danh sách CodeChunkData, mỗi item là 1 chunk có thể index
        """
        ...

    def parse_file_path(self, file_path: Path) -> list[CodeChunkData]:
        """Đọc file và parse."""
        try:
            source_code = file_path.read_text(encoding="utf-8", errors="replace")
            return self.parse_file(file_path, source_code)
        except Exception as e:
            print(f"[{self.language}] Error parsing {file_path}: {e}")
            return []

    @staticmethod
    def _extract_text(node, source: bytes) -> str:
        """Helper: lấy text của một AST node."""
        return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _get_node_text(node, source: bytes) -> str:
        """Alias cho _extract_text."""
        return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
