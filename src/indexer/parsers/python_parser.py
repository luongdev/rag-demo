"""
Python parser dùng tree-sitter-python.
Extract: functions, async functions, classes, methods, decorators.
"""

from pathlib import Path
from typing import Optional

import tree_sitter_python as tspy
from tree_sitter import Language, Node, Parser

from src.indexer.parsers.base import BaseParser, CodeChunkData

PY_LANGUAGE = Language(tspy.language())


class PythonParser(BaseParser):
    """Parser cho Python source code."""

    def __init__(self):
        self._parser = Parser(PY_LANGUAGE)

    @property
    def language(self) -> str:
        return "python"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        source_bytes = source_code.encode("utf-8")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        chunks: list[CodeChunkData] = []
        imports = self._extract_imports(root, source_bytes)
        module_name = file_path.stem

        self._walk_node(root, source_bytes, imports, chunks, class_name=None, module=module_name)
        return chunks

    def _extract_imports(self, root: Node, source: bytes) -> list[str]:
        imports = []
        for child in root.children:
            if child.type in ("import_statement", "import_from_statement"):
                imports.append(self._extract_text(child, source).strip())
        return imports

    def _walk_node(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
        module: str,
    ) -> None:
        for child in node.children:
            if child.type in ("function_definition", "async_function_definition"):
                self._extract_function(child, source, imports, chunks, class_name, module)

            elif child.type == "class_definition":
                self._extract_class(child, source, imports, chunks, module)

            else:
                self._walk_node(child, source, imports, chunks, class_name, module)

    def _extract_function(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
        module: str,
    ) -> None:
        name = self._get_name(node, source)
        signature = self._get_signature(node, source)
        docstring = self._get_docstring(node, source)
        decorators = self._get_decorators(node, source)
        content = self._extract_text(node, source)
        is_async = node.type == "async_function_definition"

        if is_async and signature:
            signature = "async " + signature

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="method" if class_name else "function",
                name=name,
                signature=signature,
                class_name=class_name,
                package_name=module,
                annotations=decorators,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    def _extract_class(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        module: str,
    ) -> None:
        class_name = self._get_name(node, source)
        docstring = self._get_docstring(node, source)
        decorators = self._get_decorators(node, source)
        class_header = self._get_class_header(node, source)

        chunks.append(
            CodeChunkData(
                content=class_header,
                chunk_type="class",
                name=class_name,
                signature=class_header.split(":")[0].strip(),
                package_name=module,
                annotations=decorators,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

        # Extract methods
        body = next((c for c in node.children if c.type == "block"), None)
        if body:
            for child in body.children:
                if child.type in ("function_definition", "async_function_definition"):
                    self._extract_function(child, source, imports, chunks, class_name, module)

    # ─────────────────────────── Helpers ──────────────────────────────────

    def _get_name(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type == "identifier":
                return self._extract_text(child, source)
        return None

    def _get_signature(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        colon_idx = full_text.find(":")
        if colon_idx == -1:
            return full_text[:200].strip()
        return "def " + full_text.split("def ", 1)[-1].split(":")[0].strip() if "def " in full_text else full_text[:200]

    def _get_class_header(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        # Chỉ lấy class header + docstring
        lines = full_text.split("\n")
        header_lines = [lines[0]]
        for line in lines[1:]:
            stripped = line.strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                header_lines.append(line)
                if stripped.count('"""') >= 2 or stripped.count("'''") >= 2:
                    break
            elif header_lines[-1].strip().endswith('"""') or header_lines[-1].strip().endswith("'''"):
                break
            elif stripped and not stripped.startswith("#"):
                break
            else:
                header_lines.append(line)
        header_lines.append("    ...")
        return "\n".join(header_lines)

    def _get_docstring(self, node: Node, source: bytes) -> Optional[str]:
        """Python docstring là string literal đầu tiên trong body."""
        body = next((c for c in node.children if c.type == "block"), None)
        if not body:
            return None
        for child in body.children:
            if child.type == "expression_statement":
                for sub in child.children:
                    if sub.type == "string":
                        return self._extract_text(sub, source).strip()
            elif child.type not in ("", "\n"):
                break
        return None

    def _get_decorators(self, node: Node, source: bytes) -> list[str]:
        decorators = []
        parent = node.parent
        if not parent:
            return decorators
        for child in parent.children:
            if child.type == "decorator":
                decorators.append(self._extract_text(child, source).strip())
            elif child.id == node.id:
                break
        return decorators
