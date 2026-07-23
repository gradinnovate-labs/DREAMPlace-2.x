#!/bin/bash
# Start dreamplace2:cuda container and launch the XML-RPC evaluation server.
# Usage: ./start_container.sh [port] [container_name]
set -e

PORT="${1:-9090}"
NAME="${2:-dreamplace2}"

# Remove any previous container with the same name (idempotent restart).
docker rm -f "$NAME" >/dev/null 2>&1 || true

# Run detached with GPU + port mapping, mount repo at /DREAMPlace.
docker run --name "$NAME" \
    --gpus 1 \
    -p "${PORT}:${PORT}" \
    -d \
    -v "$(pwd):/DREAMPlace" \
    -w /DREAMPlace \
    dreamplace2:cuda sleep infinity

# Launch the XML-RPC server inside the container on the mapped port.
docker exec -d "$NAME" bash -c \
    "cd /DREAMPlace && python dreamplace_xmlrpc_server.py --host 0.0.0.0 --port ${PORT} > /DREAMPlace/tmp/xmlrpc_server.log 2>&1"

echo "Container '$NAME' up on port $PORT. Logs: tmp/xmlrpc_server.log"
echo "Smoke test: python3 test_xmlrpc_client.py"
