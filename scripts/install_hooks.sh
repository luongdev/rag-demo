#!/bin/bash
# Cài git post-commit hook vào một hoặc nhiều microservice repos.
#
# Usage:
#   ./scripts/install_hooks.sh /path/to/fsextension
#   ./scripts/install_hooks.sh /path/to/fsextension /path/to/omicx-cc
#
# Hoặc set service name tùy chỉnh:
#   RAG_SERVICE_NAME=my-service ./scripts/install_hooks.sh /path/to/repo

set -e

RAG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HOOK_SOURCE="$RAG_DIR/src/hooks/post-commit"

if [ $# -eq 0 ]; then
    echo "Usage: $0 /path/to/repo1 [/path/to/repo2 ...]"
    exit 1
fi

for REPO_PATH in "$@"; do
    if [ ! -d "$REPO_PATH/.git" ]; then
        echo "❌ Not a git repo: $REPO_PATH"
        continue
    fi

    HOOKS_DIR="$REPO_PATH/.git/hooks"
    HOOK_DEST="$HOOKS_DIR/post-commit"

    # Backup nếu hook đã tồn tại
    if [ -f "$HOOK_DEST" ] && [ ! -L "$HOOK_DEST" ]; then
        echo "  Backing up existing hook to $HOOK_DEST.bak"
        mv "$HOOK_DEST" "$HOOK_DEST.bak"
    fi

    ln -sf "$HOOK_SOURCE" "$HOOK_DEST"
    chmod +x "$HOOK_SOURCE"

    SERVICE_NAME=$(basename "$REPO_PATH")
    echo "✅ Installed hook for '$SERVICE_NAME' at $REPO_PATH"
    echo "   To set custom service name, add to your shell profile:"
    echo "   export RAG_SERVICE_NAME=your-service-name"
done

echo ""
echo "Done! The hook will auto-index changed files on every commit."
echo ""
echo "Environment variables you can set:"
echo "  RAG_DIR          = $RAG_DIR (path to RAG project)"
echo "  RAG_PYTHON       = path to python (default: \$RAG_DIR/.venv/bin/python)"
echo "  RAG_SERVICE_NAME = custom service name (default: repo folder name)"
