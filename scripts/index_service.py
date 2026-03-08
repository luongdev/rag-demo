#!/usr/bin/env python3
"""
CLI để index một service repo vào pgvector.

Usage:
  python scripts/index_service.py /path/to/fsextension --service fsextension
  python scripts/index_service.py /path/to/omicx-cc --service omicx-cc
  python scripts/index_service.py /path/to/repo --service my-service --delete-existing
"""

import asyncio
import sys
from pathlib import Path

# Thêm project root vào Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.panel import Panel

from src.config import settings
from src.indexer.pipeline import IndexingPipeline
from src.storage.repository import CodeChunkRepository, create_engine_and_session

app = typer.Typer(help="Code Embedding RAG - Indexing CLI")
console = Console()


@app.command()
def index(
    repo_path: str = typer.Argument(..., help="Absolute path đến repo cần index"),
    service: str = typer.Option(..., "--service", "-s", help="Tên service (ví dụ: fsextension)"),
    delete_existing: bool = typer.Option(
        False, "--delete-existing", "-d", help="Xóa toàn bộ chunks cũ trước khi index"
    ),
    create_vector_index: bool = typer.Option(
        False, "--create-index", help="Tạo IVFFlat vector index sau khi index xong (cần >= 1000 chunks)"
    ),
):
    """Index toàn bộ một service repo."""
    asyncio.run(
        _run_index(
            repo_path=repo_path,
            service=service,
            delete_existing=delete_existing,
            create_vector_index=create_vector_index,
        )
    )


@app.command()
def stats():
    """Xem thống kê số chunks trong DB."""
    asyncio.run(_run_stats())


@app.command()
def delete(
    service: str = typer.Argument(..., help="Tên service cần xóa khỏi index"),
):
    """Xóa toàn bộ index của một service."""
    asyncio.run(_run_delete(service))


async def _run_index(
    repo_path: str,
    service: str,
    delete_existing: bool,
    create_vector_index: bool,
) -> None:
    console.print(Panel(f"[bold]Code RAG Indexer[/]\nDB: {settings.database_url_sync}", style="blue"))

    engine, session_factory = create_engine_and_session()
    repo = CodeChunkRepository(session_factory)
    pipeline = IndexingPipeline(repository=repo)

    try:
        if delete_existing:
            console.print(f"[yellow]Deleting existing chunks for service '{service}'...[/]")
            deleted = await repo.delete_service(service)
            console.print(f"[yellow]Deleted {deleted} chunks[/]")

        result = await pipeline.index_service(
            repo_path=Path(repo_path),
            service_name=service,
        )

        console.print(f"\n[bold green]✓ Indexing complete![/]")
        console.print(f"  Files: {result.indexed_files}/{result.total_files}")
        console.print(f"  Chunks: {result.total_chunks}")
        console.print(f"  Skipped: {result.skipped_files}")
        if result.errors:
            console.print(f"  [yellow]Errors: {len(result.errors)}[/]")
            for err in result.errors[:5]:
                console.print(f"    - {err}")

        if create_vector_index and result.total_chunks >= 1000:
            console.print("\n[cyan]Creating vector index...[/]")
            await repo.create_vector_index()
            console.print("[green]✓ Vector index created[/]")

    finally:
        await engine.dispose()


async def _run_stats() -> None:
    engine, session_factory = create_engine_and_session()
    repo = CodeChunkRepository(session_factory)

    try:
        stats = await repo.get_stats()
        console.print(f"\n[bold]Total chunks:[/] {stats['total']}\n")
        for item in stats["breakdown"]:
            console.print(
                f"  {item['service']:20} {item['language']:12} {item['chunk_type']:20} {item['count']}"
            )
    finally:
        await engine.dispose()


async def _run_delete(service: str) -> None:
    engine, session_factory = create_engine_and_session()
    repo = CodeChunkRepository(session_factory)

    try:
        deleted = await repo.delete_service(service)
        console.print(f"[green]✓ Deleted {deleted} chunks for service '{service}'[/]")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    app()
