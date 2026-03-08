"""
HTML Parser: Parse Angular template files (.html).

Strategy:
- Mỗi component template được index như 1 chunk với chunk_type="template".
- Extract: component selector, Angular directives, bindings, event handlers.
- Không dùng tree-sitter vì HTML structure phức tạp hơn với Angular syntax.
  Dùng regex-based extraction để lấy metadata quan trọng.
"""

import re
from pathlib import Path

from src.indexer.parsers.base import BaseParser, CodeChunkData


class HtmlParser(BaseParser):
    """Parser cho Angular template files (.html)."""

    @property
    def language(self) -> str:
        return "html"

    def parse_file(self, file_path: Path, source_code: str) -> list[CodeChunkData]:
        """
        Parse một Angular HTML template file.
        Trả về 1 chunk chứa toàn bộ template (chunk_type="template"),
        cộng thêm các sub-chunks cho các component/directive lớn nếu file dài.
        """
        if not source_code.strip():
            return []

        chunks: list[CodeChunkData] = []

        # Extract component name từ file path
        component_name = self._infer_component_name(file_path)

        # Extract Angular-specific metadata
        directives = self._extract_directives(source_code)
        bindings = self._extract_bindings(source_code)
        event_handlers = self._extract_event_handlers(source_code)
        router_links = self._extract_router_links(source_code)
        pipes = self._extract_pipes(source_code)
        custom_components = self._extract_custom_components(source_code)

        # Build annotations từ Angular features được dùng
        annotations = []
        if directives:
            annotations.append(f"// Directives: {', '.join(sorted(set(directives))[:20])}")
        if event_handlers:
            annotations.append(f"// Events: {', '.join(sorted(set(event_handlers))[:20])}")
        if router_links:
            annotations.append(f"// RouterLinks: {', '.join(sorted(set(router_links))[:10])}")
        if pipes:
            annotations.append(f"// Pipes: {', '.join(sorted(set(pipes))[:10])}")
        if custom_components:
            annotations.append(f"// Components: {', '.join(sorted(set(custom_components))[:20])}")

        # Build signature mô tả template
        sig_parts = []
        if bindings:
            sig_parts.append(f"binds: [{', '.join(sorted(set(bindings))[:10])}]")
        signature = f"template {component_name}({', '.join(sig_parts)})" if sig_parts else f"template {component_name}"

        # Toàn bộ file = 1 chunk template (không split ở đây, chunker.py xử lý)
        chunk = CodeChunkData(
            content=source_code,
            chunk_type="template",
            name=component_name,
            signature=signature,
            class_name=None,
            package_name=self._infer_module_path(file_path),
            annotations=annotations,
            imports=[],   # HTML không có imports
            docstring=None,
            line_start=1,
            line_end=source_code.count("\n") + 1,
        )
        chunks.append(chunk)

        return chunks

    def _infer_component_name(self, file_path: Path) -> str:
        """Suy ra tên component từ tên file. vd: user-list.component.html → UserListComponent."""
        stem = file_path.stem
        # Bỏ .component, .page, .dialog, .modal nếu có
        for suffix in [".component", ".page", ".dialog", ".modal", ".template"]:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        # kebab-case → PascalCase
        parts = stem.replace("-", "_").replace(".", "_").split("_")
        return "".join(p.capitalize() for p in parts if p)

    def _infer_module_path(self, file_path: Path) -> str:
        """Infer module path từ thư mục chứa file."""
        parts = file_path.parts
        # Tìm src/ làm root
        try:
            src_idx = next(i for i, p in enumerate(parts) if p in ("src", "app"))
            return "/".join(parts[src_idx:-1])
        except StopIteration:
            return str(file_path.parent)

    def _extract_directives(self, source: str) -> list[str]:
        """Extract Angular structural directives: *ngIf, *ngFor, *ngSwitch, etc."""
        pattern = r'\*(\w+(?:\.\w+)?)'
        matches = re.findall(pattern, source)
        # Lọc các Angular built-in directives
        angular_directives = {
            "ngIf", "ngFor", "ngSwitch", "ngSwitchCase", "ngSwitchDefault",
            "ngTemplateOutlet", "ngComponentOutlet", "ngClass", "ngStyle",
            "ngModel", "ngForm", "ngSubmit",
        }
        return [m for m in matches if any(d.lower() in m.lower() for d in angular_directives) or m.startswith("ng")]

    def _extract_bindings(self, source: str) -> list[str]:
        """Extract property bindings [property] và two-way [(ngModel)]."""
        # Property binding: [property]="value"
        prop_pattern = r'\[([a-zA-Z][a-zA-Z0-9.]*)\]'
        # Two-way: [(ngModel)]
        twoway_pattern = r'\[\(([a-zA-Z][a-zA-Z0-9.]*)\)\]'

        props = re.findall(prop_pattern, source)
        twoways = re.findall(twoway_pattern, source)

        # Lọc Angular-relevant bindings
        skip = {"class", "style", "attr", "id", "src", "href", "alt", "disabled",
                "placeholder", "value", "checked", "type", "name", "readonly"}
        relevant = [p for p in props if p not in skip and not p.startswith("attr.")]
        return relevant + twoways

    def _extract_event_handlers(self, source: str) -> list[str]:
        """Extract event bindings (click)="handler()", (change)="...", etc."""
        pattern = r'\(([a-zA-Z][a-zA-Z0-9.]*)\)\s*='
        events = re.findall(pattern, source)
        return events

    def _extract_router_links(self, source: str) -> list[str]:
        """Extract routerLink values để biết navigation flow."""
        pattern = r'routerLink\s*=\s*["\']([^"\']+)["\']|\[routerLink\]\s*=\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, source)
        return [m[0] or m[1] for m in matches if m[0] or m[1]]

    def _extract_pipes(self, source: str) -> list[str]:
        """Extract Angular pipes: {{ value | pipe }}."""
        pattern = r'\|\s*([a-zA-Z][a-zA-Z0-9]*)'
        pipes = re.findall(pattern, source)
        # Lọc các Angular built-in pipes
        known_pipes = {
            "date", "currency", "decimal", "percent", "async", "json",
            "slice", "uppercase", "lowercase", "titlecase", "keyvalue",
            "translate", "number",
        }
        return [p for p in pipes if p in known_pipes or not p[0].isupper()]

    def _extract_custom_components(self, source: str) -> list[str]:
        """Extract custom Angular component selectors (kebab-case tags)."""
        # Custom components có dấu gạch ngang: <app-header>, <mat-button>, etc.
        pattern = r'<([a-z][a-z0-9]*(?:-[a-z0-9]+)+)[\s>]'
        tags = re.findall(pattern, source)
        # Lọc HTML5 tags thông thường
        html5_tags = {
            "accept-charset", "http-equiv", "accept-language",
        }
        return [t for t in tags if t not in html5_tags]
