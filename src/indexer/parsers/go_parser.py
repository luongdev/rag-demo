"""
Go parser dùng tree-sitter.
Extract: functions, methods (receiver functions), structs, interfaces, types, constants.
"""

import re
from pathlib import Path
from typing import Optional

import tree_sitter_go as tsgo
from tree_sitter import Language, Node, Parser

from src.indexer.parsers.base import BaseParser, CodeChunkData

GO_LANGUAGE = Language(tsgo.language())


class GoParser(BaseParser):
    """Parser cho Go source code."""

    def __init__(self):
        self._parser = Parser(GO_LANGUAGE)

    @property
    def language(self) -> str:
        return "go"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        source_bytes = source_code.encode("utf-8")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        chunks: list[CodeChunkData] = []

        # 1. Extract package name
        package_name = self._extract_package(root, source_bytes)

        # 2. Extract imports
        imports = self._extract_imports(root, source_bytes)

        # 3. Walk top-level declarations
        for child in root.children:
            if child.type == "function_declaration":
                self._extract_function(child, source_bytes, package_name, imports, chunks)

            elif child.type == "method_declaration":
                self._extract_method(child, source_bytes, package_name, imports, chunks)

            elif child.type == "type_declaration":
                self._extract_type_decl(child, source_bytes, package_name, imports, chunks)

            elif child.type == "const_declaration":
                self._extract_const(child, source_bytes, package_name, chunks)

        return chunks

    # ─────────────────────────── Extractors ───────────────────────────────

    def _extract_package(self, root: Node, source: bytes) -> Optional[str]:
        for child in root.children:
            if child.type == "package_clause":
                text = self._extract_text(child, source)
                match = re.search(r"package\s+(\w+)", text)
                return match.group(1) if match else None
        return None

    def _extract_imports(self, root: Node, source: bytes) -> list[str]:
        imports = []
        for child in root.children:
            if child.type == "import_declaration":
                text = self._extract_text(child, source).strip()
                imports.append(text)
        return imports

    def _extract_function(
        self,
        node: Node,
        source: bytes,
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        name = self._get_identifier(node, source)
        signature = self._get_function_signature(node, source)
        docstring = self._get_preceding_comment(node, source)
        content = self._extract_text(node, source)
        # Go build tags và directives
        annotations = self._get_go_directives(node, source)

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="function",
                name=name,
                signature=signature,
                class_name=None,
                package_name=package_name,
                annotations=annotations,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    def _extract_method(
        self,
        node: Node,
        source: bytes,
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        """Go method = function với receiver type."""
        name = None
        receiver_type = None
        signature = self._get_function_signature(node, source)
        docstring = self._get_preceding_comment(node, source)
        content = self._extract_text(node, source)

        # Extract receiver và method name
        for child in node.children:
            if child.type == "parameter_list" and not receiver_type:
                # First parameter_list = receiver
                receiver_text = self._extract_text(child, source)
                # "(r *SomeStruct)" → "SomeStruct"
                match = re.search(r"\*?(\w+)", receiver_text.strip("()").strip())
                if match:
                    receiver_type = match.group(1)
            elif child.type == "identifier" and name is None:
                name = self._extract_text(child, source)

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="method",
                name=name,
                signature=signature,
                class_name=receiver_type,
                package_name=package_name,
                annotations=[],
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    def _extract_type_decl(
        self,
        node: Node,
        source: bytes,
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        """Go type declarations: struct, interface, type alias."""
        docstring = self._get_preceding_comment(node, source)
        content = self._extract_text(node, source)

        for spec in node.children:
            if spec.type == "type_spec":
                name = None
                chunk_type = "struct"

                for child in spec.children:
                    if child.type == "identifier" and name is None:
                        name = self._extract_text(child, source)
                    elif child.type == "struct_type":
                        chunk_type = "struct"
                    elif child.type == "interface_type":
                        chunk_type = "interface"

                chunks.append(
                    CodeChunkData(
                        content=content.strip(),
                        chunk_type=chunk_type,
                        name=name,
                        signature=content.split("{")[0].strip() if "{" in content else content[:200],
                        class_name=None,
                        package_name=package_name,
                        annotations=[],
                        imports=imports,
                        docstring=docstring,
                        line_start=node.start_point[0] + 1,
                        line_end=node.end_point[0] + 1,
                    )
                )

    def _extract_const(
        self,
        node: Node,
        source: bytes,
        package_name: Optional[str],
        chunks: list[CodeChunkData],
    ) -> None:
        content = self._extract_text(node, source)
        docstring = self._get_preceding_comment(node, source)

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="constant_block",
                name=None,
                package_name=package_name,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    # ─────────────────────────── Helpers ──────────────────────────────────

    def _get_identifier(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type == "identifier":
                return self._extract_text(child, source)
        return None

    def _get_function_signature(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text.strip()
        return full_text[:brace_idx].strip()

    def _get_preceding_comment(self, node: Node, source: bytes) -> Optional[str]:
        """Lấy Go doc comment (// hoặc /* */) ngay trước node."""
        parent = node.parent
        if not parent:
            return None

        siblings = list(parent.children)
        try:
            idx = next(i for i, c in enumerate(siblings) if c.id == node.id)
        except StopIteration:
            return None

        # Tìm comment ngay trước (bỏ qua whitespace)
        for i in range(idx - 1, -1, -1):
            sibling = siblings[i]
            if sibling.type == "comment":
                return self._extract_text(sibling, source).strip()
            elif sibling.type not in ("\n", ""):
                break
        return None

    def _get_go_directives(self, node: Node, source: bytes) -> list[str]:
        """Tìm //go:generate, //go:build, etc."""
        directives = []
        comment = self._get_preceding_comment(node, source)
        if comment:
            for line in comment.split("\n"):
                if line.strip().startswith("//go:"):
                    directives.append(line.strip())
        return directives
