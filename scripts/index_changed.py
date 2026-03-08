#!/usr/bin/env python3
"""
Script dùng bởi git post-commit hook để re-index chỉ các files đã thay đổi.

Usage (từ git hook):
  echo "src/main/java/com/example/Service.java" | python /path/to/rag/scripts/index_changed.py \
      --service fsextension \
      --commit abc123def456 \
      --repo-path /path/to/repo
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer

app = typer.Typer()


@app.command()
def main(
    service: str = typer.Option(..., "--service", "-s"),
    commit: str = typer.Option("", "--commit"),
    repo_path: str = typer.Option("", "--repo-path"),
    branch: str = typer.Option("", "--branch"),
):
    """Re-index changed files từ git commit."""
    # Đọc danh sách files từ stdin
    changed_files = [line.strip() for line in sys.stdin.readlines() if line.strip()]

    if not changed_files:
        print("No changed files to index.")
        return

    # Filter chỉ lấy source code files
    from src.indexer.parsers import EXTENSION_TO_LANGUAGE
    supported_files = [
        f for f in changed_files
        if any(f.endswith(ext) for ext in EXTENSION_TO_LANGUAGE.keys())
    ]

    if not supported_files:
        print(f"No supported source files in {len(changed_files)} changed files.")
        return

    print(f"Re-indexing {len(supported_files)} changed files for service '{service}'...")
    asyncio.run(
        _reindex(
            service=service,
            changed_files=supported_files,
            repo_path=repo_path or ".",
            commit=commit,
            branch=branch,
        )
    )


async def _reindex(
    service: str,
    changed_files: list[str],
    repo_path: str,
    commit: str,
    branch: str,
) -> None:
    from src.indexer.pipeline import IndexingPipeline
    from src.storage.repository import CodeChunkRepository, create_engine_and_session

    engine, session_factory = create_engine_and_session()
    repo = CodeChunkRepository(session_factory)
    pipeline = IndexingPipeline(repository=repo)

    try:
        result = await pipeline.index_service(
            repo_path=Path(repo_path).resolve(),
            service_name=service,
            git_branch=branch or None,
            git_commit=commit or None,
            changed_files=changed_files,
        )
        print(f"✓ Re-indexed {result.total_chunks} chunks from {result.indexed_files} files")
    except Exception as e:
        print(f"Error during re-indexing: {e}")
        sys.exit(1)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    app()
