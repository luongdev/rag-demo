"""
Java/Kotlin parser dùng tree-sitter.
Extract: classes, interfaces, methods, enums, constants.
"""

import re
from pathlib import Path
from typing import Optional

import tree_sitter_java as tsjava
from tree_sitter import Language, Node, Parser

from src.indexer.parsers.base import BaseParser, CodeChunkData

JAVA_LANGUAGE = Language(tsjava.language())


class JavaParser(BaseParser):
    """Parser cho Java và Kotlin (Kotlin dùng Java parser gần đúng)."""

    def __init__(self):
        self._parser = Parser(JAVA_LANGUAGE)

    @property
    def language(self) -> str:
        return "java"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        source_bytes = source_code.encode("utf-8")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        chunks: list[CodeChunkData] = []

        # 1. Extract package declaration
        package_name = self._extract_package(root, source_bytes)

        # 2. Extract all imports
        imports = self._extract_imports(root, source_bytes)

        # 3. Walk class/interface/enum declarations
        self._walk_type_declarations(root, source_bytes, package_name, imports, chunks)

        return chunks

    # ─────────────────────────── Extractors ───────────────────────────────

    def _extract_package(self, root: Node, source: bytes) -> Optional[str]:
        for child in root.children:
            if child.type == "package_declaration":
                # "package com.example.service;" → "com.example.service"
                text = self._extract_text(child, source)
                match = re.search(r"package\s+([\w.]+)", text)
                return match.group(1) if match else None
        return None

    def _extract_imports(self, root: Node, source: bytes) -> list[str]:
        imports = []
        for child in root.children:
            if child.type == "import_declaration":
                text = self._extract_text(child, source).strip()
                imports.append(text)
        return imports

    def _walk_type_declarations(
        self,
        node: Node,
        source: bytes,
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
        parent_class: Optional[str] = None,
    ) -> None:
        """Duyệt AST, tìm class/interface/enum declarations."""

        type_kinds = {
            "class_declaration": "class",
            "interface_declaration": "interface",
            "enum_declaration": "enum",
            "annotation_type_declaration": "annotation",
            "record_declaration": "class",
        }

        for child in node.children:
            if child.type in type_kinds:
                kind = type_kinds[child.type]
                class_name = self._get_type_name(child, source)
                annotations = self._get_annotations(child, source)
                docstring = self._get_preceding_comment(child, source)

                # Index class/interface header (không có method bodies)
                class_header = self._get_type_header(child, source)
                chunks.append(
                    CodeChunkData(
                        content=class_header,
                        chunk_type=kind,
                        name=class_name,
                        signature=class_header.split("{")[0].strip() if "{" in class_header else class_header,
                        class_name=parent_class,
                        package_name=package_name,
                        annotations=annotations,
                        imports=imports,
                        docstring=docstring,
                        line_start=child.start_point[0] + 1,
                        line_end=child.end_point[0] + 1,
                    )
                )

                # Index methods/fields trong class
                self._extract_members(
                    child, source, class_name, package_name, imports, chunks
                )

                # Nested classes
                self._walk_type_declarations(
                    child, source, package_name, imports, chunks, class_name
                )
            else:
                self._walk_type_declarations(
                    child, source, package_name, imports, chunks, parent_class
                )

    def _extract_members(
        self,
        class_node: Node,
        source: bytes,
        class_name: Optional[str],
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        """Extract methods, constructors, fields từ class body."""
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break
        if not body:
            return

        for member in body.children:
            if member.type in ("method_declaration", "constructor_declaration"):
                self._extract_method(
                    member, source, class_name, package_name, imports, chunks
                )
            elif member.type == "field_declaration":
                # Chỉ index field nếu là constant (static final)
                text = self._extract_text(member, source)
                if "static" in text and "final" in text:
                    docstring = self._get_preceding_comment(member, source)
                    annotations = self._get_annotations(member, source)
                    chunks.append(
                        CodeChunkData(
                            content=text.strip(),
                            chunk_type="constant_block",
                            name=self._extract_field_name(member, source),
                            class_name=class_name,
                            package_name=package_name,
                            annotations=annotations,
                            imports=[],
                            docstring=docstring,
                            line_start=member.start_point[0] + 1,
                            line_end=member.end_point[0] + 1,
                        )
                    )

    def _extract_method(
        self,
        node: Node,
        source: bytes,
        class_name: Optional[str],
        package_name: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        name = self._get_method_name(node, source)
        signature = self._get_method_signature(node, source)
        annotations = self._get_annotations(node, source)
        docstring = self._get_preceding_comment(node, source)
        content = self._extract_text(node, source)

        # Signature với annotations
        full_signature = "\n".join(annotations) + "\n" + signature if annotations else signature

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="method",
                name=name,
                signature=full_signature.strip(),
                class_name=class_name,
                package_name=package_name,
                annotations=annotations,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    # ─────────────────────────── Helpers ──────────────────────────────────

    def _get_type_name(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type == "identifier":
                return self._extract_text(child, source)
        return None

    def _get_type_header(self, node: Node, source: bytes) -> str:
        """Lấy class header (không có body chi tiết, chỉ khai báo)."""
        full_text = self._extract_text(node, source)
        # Tìm vị trí '{' đầu tiên
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text[:300]
        return full_text[: brace_idx + 1] + "\n    // ... (body omitted)\n}"

    def _get_method_name(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type == "identifier":
                return self._extract_text(child, source)
        return None

    def _get_method_signature(self, node: Node, source: bytes) -> str:
        """Lấy method signature (không có body)."""
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text.strip()
        return full_text[:brace_idx].strip()

    def _get_annotations(self, node: Node, source: bytes) -> list[str]:
        """Lấy annotations (@Override, @Service, etc.) của một node."""
        annotations = []
        for child in node.children:
            if child.type in ("marker_annotation", "annotation"):
                annotations.append(self._extract_text(child, source))
        return annotations

    def _get_preceding_comment(self, node: Node, source: bytes) -> Optional[str]:
        """
        Lấy Javadoc comment ngay trước node.
        tree-sitter không link comment với node, nên cần tìm trong prev siblings.
        """
        parent = node.parent
        if not parent:
            return None

        found_node = False
        for child in reversed(parent.children):
            if child.id == node.id:
                found_node = True
                continue
            if not found_node:
                continue
            if child.type in ("block_comment", "line_comment"):
                text = self._extract_text(child, source).strip()
                if text.startswith("/**"):
                    return text
                break
            elif child.type not in ("", "\n", " "):
                break
        return None

    def _extract_field_name(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type == "variable_declarator":
                for sub in child.children:
                    if sub.type == "identifier":
                        return self._extract_text(sub, source)
        return None
