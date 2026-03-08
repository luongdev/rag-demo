"""
Indexing Pipeline: Orchestrate toàn bộ quá trình từ source code → pgvector.

Flow:
  repo_path → scan files → parse (AST) → chunk → embed → upsert pgvector
"""

import asyncio
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from src.indexer.chunker import PreparedChunk, prepare_chunks
from src.indexer.embedder import get_embedder
from src.indexer.parsers import EXTENSION_TO_LANGUAGE, get_parser_for_file
from src.storage.repository import CodeChunkRepository

logger = logging.getLogger(__name__)
console = Console()

# Files/dirs để bỏ qua khi scan
SKIP_DIRS = {
    ".git", ".github", "node_modules", "__pycache__", ".pytest_cache",
    "target", "build", "dist", "out", ".idea", ".vscode",
    "vendor", "bin", "obj", ".gradle", "gradle",
    "venv", ".venv", "env", "Env", "site-packages",
}

SKIP_FILES = {
    ".DS_Store", "*.min.js", "*.min.css", "*.lock", "package-lock.json",
    "yarn.lock", "poetry.lock", "go.sum",
}


@dataclass
class IndexResult:
    service: str
    total_files: int
    indexed_files: int
    total_chunks: int
    skipped_files: int
    errors: list[str]


class IndexingPipeline:
    """
    Main pipeline: scan repo → parse → chunk → embed → store.
    """

    def __init__(self, repository: CodeChunkRepository, embed_batch_size: int = 32):
        self.repo = repository
        self.embed_batch_size = embed_batch_size
        self.embedder = get_embedder()

    async def index_service(
        self,
        repo_path: Path,
        service_name: str,
        git_branch: Optional[str] = None,
        git_commit: Optional[str] = None,
        changed_files: Optional[list[str]] = None,
    ) -> IndexResult:
        """
        Index toàn bộ một service repo vào pgvector.

        Args:
            repo_path: Absolute path đến repo
            service_name: Tên service (ví dụ: "fsextension")
            git_branch: Git branch hiện tại
            git_commit: Git commit hash
            changed_files: Nếu có, chỉ index các files này (incremental update)
        """
        repo_path = Path(repo_path).resolve()
        if not repo_path.exists():
            raise ValueError(f"Repo path does not exist: {repo_path}")

        # Lấy git info nếu chưa có
        if not git_branch or not git_commit:
            git_branch, git_commit = self._get_git_info(repo_path)

        console.print(f"\n[bold green]Indexing service:[/] {service_name}")
        console.print(f"  Repo: {repo_path}")
        console.print(f"  Branch: {git_branch} @ {git_commit[:8] if git_commit else 'unknown'}")

        # Scan files
        if changed_files:
            files = [repo_path / f for f in changed_files if (repo_path / f).exists()]
            console.print(f"  Mode: incremental ({len(files)} changed files)")
        else:
            files = self._scan_files(repo_path)
            console.print(f"  Mode: full index ({len(files)} files found)")

        result = IndexResult(
            service=service_name,
            total_files=len(files),
            indexed_files=0,
            total_chunks=0,
            skipped_files=0,
            errors=[],
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            parse_task = progress.add_task("[cyan]Parsing...", total=len(files))

            # 1. Parse tất cả files
            all_chunks: list[tuple[PreparedChunk, str]] = []  # (chunk, file_path)

            for file_path in files:
                result_pair = get_parser_for_file(str(file_path))
                if not result_pair:
                    result.skipped_files += 1
                    progress.advance(parse_task)
                    continue

                language, parser = result_pair
                rel_path = str(file_path.relative_to(repo_path))

                try:
                    raw_chunks = parser.parse_file_path(file_path)
                    prepared = prepare_chunks(raw_chunks)
                    for chunk in prepared:
                        all_chunks.append((chunk, rel_path))
                    result.indexed_files += 1
                except Exception as e:
                    error_msg = f"Error parsing {rel_path}: {e}"
                    result.errors.append(error_msg)
                    logger.error(error_msg)

                progress.advance(parse_task)

            if not all_chunks:
                console.print("[yellow]No chunks to index.[/]")
                return result

            # 2. Xóa chunks cũ cho các file sẽ được re-index
            file_paths_to_update = list({fp for _, fp in all_chunks})
            if changed_files:
                await self.repo.delete_by_files(service_name, file_paths_to_update)
                console.print(f"  Deleted old chunks for {len(file_paths_to_update)} files")

            # 3. Embed theo batch
            embed_task = progress.add_task(
                "[yellow]Embedding...", total=len(all_chunks)
            )

            batch_size = self.embed_batch_size
            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i : i + batch_size]
                contexts = [chunk.context for chunk, _ in batch]

                # Tạo embeddings
                embeddings = self.embedder.embed(contexts)

                # 4. Lưu vào DB
                records = []
                for (chunk, rel_path), embedding in zip(batch, embeddings):
                    records.append({
                        "service": service_name,
                        "file_path": rel_path,
                        "language": self._detect_language(rel_path),
                        "chunk_type": chunk.chunk_type,
                        "name": chunk.name,
                        "signature": chunk.signature,
                        "class_name": chunk.class_name,
                        "package_name": chunk.package_name,
                        "annotations": chunk.annotations or [],
                        "imports": chunk.imports or [],
                        "docstring": chunk.docstring,
                        "line_start": chunk.line_start,
                        "line_end": chunk.line_end,
                        "content": chunk.content,
                        "context": chunk.context,
                        "git_branch": git_branch,
                        "git_commit": git_commit,
                        "embedding": embedding,
                    })

                await self.repo.bulk_insert(records)
                result.total_chunks += len(records)
                progress.advance(embed_task, len(batch))

        console.print(f"\n[bold green]Done![/] {result.indexed_files} files, {result.total_chunks} chunks indexed")
        if result.errors:
            console.print(f"[yellow]Warnings:[/] {len(result.errors)} parse errors")

        return result

    # ─────────────────────────── Helpers ──────────────────────────────────

    def _scan_files(self, repo_path: Path) -> list[Path]:
        """Scan tất cả source files trong repo."""
        supported_exts = set(EXTENSION_TO_LANGUAGE.keys())
        files = []

        for path in repo_path.rglob("*"):
            if not path.is_file():
                continue
            # Skip hidden dirs và build dirs
            parts = set(path.parts)
            if parts & SKIP_DIRS:
                continue
            if any(path.name.startswith(p) for p in SKIP_DIRS):
                continue
            if path.suffix.lower() in supported_exts:
                files.append(path)

        return sorted(files)

    def _detect_language(self, file_path: str) -> str:
        from pathlib import Path as P
        ext = P(file_path).suffix.lower()
        return EXTENSION_TO_LANGUAGE.get(ext, "unknown")

    def _get_git_info(self, repo_path: Path) -> tuple[Optional[str], Optional[str]]:
        """Lấy current branch và commit hash từ git."""
        try:
            branch = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=repo_path, text=True, stderr=subprocess.DEVNULL
            ).strip()
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_path, text=True, stderr=subprocess.DEVNULL
            ).strip()
            return branch, commit
        except Exception:
            return None, None
