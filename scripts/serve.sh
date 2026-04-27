#!/bin/bash
# Start the local image generation server.
# Accessible from Docker at http://host.docker.internal:18790
#
# Usage:
#   ./scripts/serve.sh                  # lazy-load models on first request
#   ./scripts/serve.sh --preload        # load both models immediately at startup
#   ./scripts/serve.sh --port 18791     # use a different port

set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m image_bench.serve "$@"
