#!/bin/bash
# Setup script: Cài đặt toàn bộ hệ thống từ đầu.
#
# Usage:
#   chmod +x scripts/setup.sh
#   ./scripts/setup.sh

set -e

RAG_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$RAG_DIR"

echo "═══════════════════════════════════════════════════"
echo "  Codebase RAG System - Setup"
echo "═══════════════════════════════════════════════════"
echo ""

# ─── 1. Check prerequisites ────────────────────────────
echo "1️⃣  Checking prerequisites..."

check_cmd() {
    if ! command -v "$1" &> /dev/null; then
        echo "❌ '$1' not found. Please install it first."
        exit 1
    fi
    echo "   ✅ $1 found"
}

check_cmd docker
check_cmd docker-compose || check_cmd "docker compose"
check_cmd python3
check_cmd poetry

echo ""

# ─── 2. Create .env if not exists ──────────────────────
echo "2️⃣  Setting up environment..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "   ✅ Created .env from .env.example"
else
    echo "   ✅ .env already exists"
fi

# ─── 3. Start Docker services ──────────────────────────
echo ""
echo "3️⃣  Starting Docker services (PostgreSQL + pgvector, Ollama)..."
docker compose up -d postgres ollama
echo "   Waiting for PostgreSQL to be ready..."
sleep 5

# Wait for postgres
for i in {1..30}; do
    if docker compose exec -T postgres pg_isready -U rag_user -d codebase_rag &>/dev/null; then
        echo "   ✅ PostgreSQL ready"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "   ❌ PostgreSQL not ready after 30s"
        exit 1
    fi
    sleep 1
done

# ─── 4. Install Python dependencies ────────────────────
echo ""
echo "4️⃣  Installing Python dependencies..."
poetry install
echo "   ✅ Dependencies installed"

# ─── 5. Run DB migrations ──────────────────────────────
echo ""
echo "5️⃣  Running database migrations..."
poetry run alembic upgrade head
echo "   ✅ Migrations applied"

# ─── 6. Download embedding model ───────────────────────
echo ""
echo "6️⃣  Downloading embedding model (jina-embeddings-v2-base-code)..."
echo "   This may take a while (~550MB)..."
poetry run python -c "
from transformers import AutoModel, AutoTokenizer
model_id = 'jinaai/jina-embeddings-v2-base-code'
print('   Downloading tokenizer...')
AutoTokenizer.from_pretrained(model_id)
print('   Downloading model...')
AutoModel.from_pretrained(model_id, trust_remote_code=True)
print('   ✅ Embedding model downloaded')
"

# ─── 7. Pull Ollama model ──────────────────────────────
echo ""
echo "7️⃣  Pulling Qwen2.5-Coder 32B model via Ollama..."
echo "   ⚠️  This will download ~20GB. Press Ctrl+C to skip and do it later."
echo "   Command: docker exec rag_ollama ollama pull qwen2.5-coder:32b"
read -p "   Pull now? [y/N] " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    docker exec rag_ollama ollama pull qwen2.5-coder:32b
    echo "   ✅ Qwen2.5-Coder 32B pulled"
else
    echo "   ⏭️  Skipped. Run later: docker exec rag_ollama ollama pull qwen2.5-coder:32b"
fi

# ─── 8. Summary ────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════"
echo "  ✅ Setup complete!"
echo "═══════════════════════════════════════════════════"
echo ""
echo "Next steps:"
echo ""
echo "  1. Index your first service:"
echo "     poetry run python scripts/index_service.py /path/to/fsextension --service fsextension --delete-existing"
echo ""
echo "  2. Start the API server:"
echo "     poetry run uvicorn src.api.main:app --reload --port 8000"
echo ""
echo "  3. Install git hooks (optional):"
echo "     ./scripts/install_hooks.sh /path/to/fsextension /path/to/omicx-cc"
echo ""
echo "  4. Test the search:"
echo "     curl -X POST http://localhost:8000/api/search \\"
echo "       -H 'Content-Type: application/json' \\"
echo "       -d '{\"query\": \"kafka consumer CDR processing\", \"service\": \"fsextension\"}'"
echo ""
