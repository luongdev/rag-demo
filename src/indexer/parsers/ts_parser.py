"""
TypeScript/JavaScript parser dùng tree-sitter.
Extract: functions, arrow functions, classes, methods, interfaces, type aliases.
"""

import re
from pathlib import Path
from typing import Optional

import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser

from src.indexer.parsers.base import BaseParser, CodeChunkData

TS_LANGUAGE = Language(tsts.language_typescript())
TSX_LANGUAGE = Language(tsts.language_tsx())


class TypeScriptParser(BaseParser):
    """Parser cho TypeScript và JavaScript."""

    def __init__(self):
        self._ts_parser = Parser(TS_LANGUAGE)
        self._tsx_parser = Parser(TSX_LANGUAGE)

    @property
    def language(self) -> str:
        return "typescript"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        source_bytes = source_code.encode("utf-8")
        # TSX parser cho .tsx/.jsx files
        parser = self._tsx_parser if file_path.suffix in (".tsx", ".jsx") else self._ts_parser
        tree = parser.parse(source_bytes)
        root = tree.root_node

        chunks: list[CodeChunkData] = []
        imports = self._extract_imports(root, source_bytes)

        self._walk_node(root, source_bytes, imports, chunks, class_name=None)
        return chunks

    def _extract_imports(self, root: Node, source: bytes) -> list[str]:
        imports = []
        for child in root.children:
            if child.type == "import_statement":
                imports.append(self._extract_text(child, source).strip())
        return imports

    def _walk_node(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
    ) -> None:
        for child in node.children:
            ctype = child.type

            if ctype in ("function_declaration", "function"):
                self._extract_function(child, source, imports, chunks, class_name)

            elif ctype == "lexical_declaration":
                # const/let arrow functions: const foo = async () => {}
                self._extract_arrow_functions(child, source, imports, chunks, class_name)

            elif ctype in ("class_declaration", "class"):
                self._extract_class(child, source, imports, chunks)

            elif ctype in ("interface_declaration", "type_alias_declaration"):
                self._extract_type_def(child, source, imports, chunks, ctype)

            else:
                self._walk_node(child, source, imports, chunks, class_name)

    def _extract_function(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
    ) -> None:
        name = self._get_name(node, source)
        signature = self._get_signature(node, source)
        docstring = self._get_jsdoc(node, source)
        content = self._extract_text(node, source)
        decorators = self._get_decorators(node, source)

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type="method" if class_name else "function",
                name=name,
                signature=signature,
                class_name=class_name,
                annotations=decorators,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    def _extract_arrow_functions(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        class_name: Optional[str],
    ) -> None:
        """const foo = () => {} → extract as function."""
        for child in node.children:
            if child.type == "variable_declarator":
                name = None
                arrow_fn = None
                for sub in child.children:
                    if sub.type == "identifier" and name is None:
                        name = self._extract_text(sub, source)
                    elif sub.type == "arrow_function":
                        arrow_fn = sub

                if arrow_fn and name:
                    content = self._extract_text(node, source)
                    signature = f"const {name} = {self._get_signature(arrow_fn, source)}"
                    docstring = self._get_jsdoc(node, source)

                    chunks.append(
                        CodeChunkData(
                            content=content.strip(),
                            chunk_type="function",
                            name=name,
                            signature=signature,
                            class_name=class_name,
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
    ) -> None:
        class_name = self._get_name(node, source)
        decorators = self._get_decorators(node, source)
        docstring = self._get_jsdoc(node, source)

        # Index class header
        class_header = self._get_class_header(node, source)
        chunks.append(
            CodeChunkData(
                content=class_header,
                chunk_type="class",
                name=class_name,
                signature=class_header.split("{")[0].strip(),
                annotations=decorators,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

        # Extract methods
        body = next((c for c in node.children if c.type == "class_body"), None)
        if body:
            for member in body.children:
                if member.type == "method_definition":
                    self._extract_function(member, source, imports, chunks, class_name)

    def _extract_type_def(
        self,
        node: Node,
        source: bytes,
        imports: list[str],
        chunks: list[CodeChunkData],
        node_type: str,
    ) -> None:
        name = self._get_name(node, source)
        content = self._extract_text(node, source)
        docstring = self._get_jsdoc(node, source)
        chunk_type = "interface" if "interface" in node_type else "class"

        chunks.append(
            CodeChunkData(
                content=content.strip(),
                chunk_type=chunk_type,
                name=name,
                imports=imports,
                docstring=docstring,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
            )
        )

    # ─────────────────────────── Helpers ──────────────────────────────────

    def _get_name(self, node: Node, source: bytes) -> Optional[str]:
        for child in node.children:
            if child.type in ("identifier", "property_identifier"):
                return self._extract_text(child, source)
        return None

    def _get_signature(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text[:200].strip()
        return full_text[:brace_idx].strip()

    def _get_class_header(self, node: Node, source: bytes) -> str:
        full_text = self._extract_text(node, source)
        brace_idx = full_text.find("{")
        if brace_idx == -1:
            return full_text
        return full_text[:brace_idx + 1] + "\n  // ... (members omitted)\n}"

    def _get_decorators(self, node: Node, source: bytes) -> list[str]:
        """NestJS/Angular decorators: @Injectable(), @Controller(), etc."""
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

    def _get_jsdoc(self, node: Node, source: bytes) -> Optional[str]:
        """Lấy JSDoc comment /** ... */ ngay trước node."""
        parent = node.parent
        if not parent:
            return None
        siblings = list(parent.children)
        try:
            idx = next(i for i, c in enumerate(siblings) if c.id == node.id)
        except StopIteration:
            return None

        for i in range(idx - 1, -1, -1):
            sibling = siblings[i]
            if sibling.type == "comment":
                text = self._extract_text(sibling, source).strip()
                if text.startswith("/**"):
                    return text
                break
            elif sibling.type not in ("\n", ""):
                break
        return None
