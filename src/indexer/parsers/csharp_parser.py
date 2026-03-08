"""
C# parser dùng tree-sitter-c-sharp.
Extract: classes, interfaces, methods, properties, enums, structs.
"""

import re
from pathlib import Path
from typing import Optional

import tree_sitter_c_sharp as tscs
from tree_sitter import Language, Node, Parser

from src.indexer.parsers.base import BaseParser, CodeChunkData

CS_LANGUAGE = Language(tscs.language())


class CSharpParser(BaseParser):
    """Parser cho C# source code."""

    def __init__(self):
        self._parser = Parser(CS_LANGUAGE)

    @property
    def language(self) -> str:
        return "csharp"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        source_bytes = source_code.encode("utf-8")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        chunks: list[CodeChunkData] = []
        namespace = self._extract_namespace(root, source_bytes)
        imports = self._extract_usings(root, source_bytes)

        self._walk_node(root, source_bytes, namespace, imports, chunks, class_name=None)
        return chunks

    def _extract_namespace(self, root: Node, source: bytes) -> Optional[str]:
        for child in root.children:
            if child.type in ("namespace_declaration", "file_scoped_namespace_declaration"):
                for sub in child.children:
                    if sub.type in ("qualified_name", "identifier"):
                        return self._extract_text(sub, source)
        return None

    def _extract_usings(self, root: Node, source: bytes) -> list[str]:
        usings = []
        for child in root.children:
            if child.type == "using_directive":
                usings.append(self._extract_text(child, source).strip())
        return usings

    def _walk_node(
        self,
        node: Node,
        source: bytes,
        namespace: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
    ) -> None:
        type_map = {
            "class_declaration": "class",
            "interface_declaration": "interface",
            "struct_declaration": "struct",
            "record_declaration": "class",
            "enum_declaration": "enum",
        }

        for child in node.children:
            ctype = child.type

            if ctype in type_map:
                kind = type_map[ctype]
                name = self._get_identifier(child, source)
                attrs = self._get_attributes(child, source)
                docstring = self._get_xml_doc(child, source)
                header = self._get_type_header(child, source)

                chunks.append(
                    CodeChunkData(
                        content=header,
                        chunk_type=kind,
                        name=name,
                        signature=header.split("{")[0].strip(),
                        class_name=class_name,
                        package_name=namespace,
                        annotations=attrs,
                        imports=imports,
                        docstring=docstring,
                        line_start=child.start_point[0] + 1,
                        line_end=child.end_point[0] + 1,
                    )
                )

                # Extract members
                self._extract_members(child, source, name, namespace, imports, chunks)
                # Nested types
                self._walk_node(child, source, namespace, imports, chunks, name)

            elif ctype in ("method_declaration", "constructor_declaration", "local_function_statement"):
                self._extract_method(child, source, namespace, imports, chunks, class_name)

            else:
                self._walk_node(child, source, namespace, imports, chunks, class_name)

    def _extract_members(
        self,
        class_node: Node,
        source: bytes,
        class_name: Optional[str],
        namespace: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
    ) -> None:
        body = next(
            (c for c in class_node.children if c.type == "declaration_list"),
            None,
        )
        if not body:
            return

        for member in body.children:
            if member.type in ("method_declaration", "constructor_declaration"):
                self._extract_method(member, source, namespace, imports, chunks, class_name)

    def _extract_method(
        self,
        node: Node,
        source: bytes,
        namespace: Optional[str],
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
    ) -> None:
        name = self._get_identifier(node, source)
        signature = self._get_method_signature(node, source)
        attrs = self._get_attributes(node, source)
        docstring = self._get_xml_doc(node, source)
        content = self._extract_text(node, source)

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="method",
                name=name,
                signature=signature,
                class_name=class_name,
                package_name=namespace,
                annotations=attrs,
                imports=imports,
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

    def _get_type_header(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text[:300]
        return full_text[:brace_idx + 1] + "\n    // ... (members omitted)\n}"

    def _get_method_signature(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text.strip()
        return full_text[:brace_idx].strip()

    def _get_attributes(self, node: Node, source: bytes) -> list[str]:
        """C# attributes: [HttpGet], [Authorize], etc."""
        attrs = []
        parent = node.parent
        if not parent:
            return attrs
        for child in parent.children:
            if child.type == "attribute_list":
                attrs.append(self._extract_text(child, source).strip())
            elif child.id == node.id:
                break
        return attrs

    def _get_xml_doc(self, node: Node, source: bytes) -> Optional[str]:
        """C# XML documentation comment: /// <summary>...</summary>"""
        parent = node.parent
        if not parent:
            return None
        siblings = list(parent.children)
        try:
            idx = next(i for i, c in enumerate(siblings) if c.id == node.id)
        except StopIteration:
            return None

        doc_lines = []
        for i in range(idx - 1, -1, -1):
            sibling = siblings[i]
            if sibling.type == "single_line_documentation_comment":
                doc_lines.insert(0, self._extract_text(sibling, source).strip())
            elif sibling.type not in ("\n", ""):
                break
        return "\n".join(doc_lines) if doc_lines else None
