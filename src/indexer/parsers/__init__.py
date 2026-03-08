from src.indexer.parsers.base import CodeChunkData, BaseParser
from src.indexer.parsers.java_parser import JavaParser
from src.indexer.parsers.go_parser import GoParser
from src.indexer.parsers.ts_parser import TypeScriptParser
from src.indexer.parsers.python_parser import PythonParser
from src.indexer.parsers.csharp_parser import CSharpParser
from src.indexer.parsers.html_parser import HtmlParser

PARSERS: dict[str, type[BaseParser]] = {
    "java": JavaParser,
    "go": GoParser,
    "typescript": TypeScriptParser,
    "javascript": TypeScriptParser,
    "python": PythonParser,
    "csharp": CSharpParser,
    "html": HtmlParser,
}

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".java": "java",
    ".kt": "java",       # Kotlin dùng Java parser (cấu trúc tương tự)
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".py": "python",
    ".cs": "csharp",
    ".html": "html",
}


def get_parser(language: str) -> BaseParser | None:
    parser_class = PARSERS.get(language)
    if parser_class:
        return parser_class()
    return None


def get_parser_for_file(file_path: str) -> tuple[str, BaseParser] | None:
    import os
    ext = os.path.splitext(file_path)[1].lower()
    language = EXTENSION_TO_LANGUAGE.get(ext)
    if not language:
        return None
    parser = get_parser(language)
    if not parser:
        return None
    return language, parser


__all__ = [
    "CodeChunkData",
    "BaseParser",
    "JavaParser",
    "GoParser",
    "TypeScriptParser",
    "PythonParser",
    "CSharpParser",
    "HtmlParser",
    "PARSERS",
    "EXTENSION_TO_LANGUAGE",
    "get_parser",
    "get_parser_for_file",
]
