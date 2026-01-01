#!/bin/bash
# Check if evaluation server is running

SERVER_PORT=${SERVER_PORT:-8000}

echo "Checking evaluation server..."
echo ""

echo "1. Server (port ${SERVER_PORT}):"
if lsof -i :${SERVER_PORT} > /dev/null 2>&1; then
    echo "   [OK] Port ${SERVER_PORT} is in use"
    lsof -i :${SERVER_PORT} | grep LISTEN

    # Try health endpoint
    HEALTH=$(curl -s "http://127.0.0.1:${SERVER_PORT}/health" 2>/dev/null)
    if [ $? -eq 0 ]; then
        echo "   [OK] Health check passed"
        echo "   $HEALTH" | python -m json.tool 2>/dev/null || echo "   $HEALTH"
    else
        echo "   [WARN] Port in use but health check failed"
    fi
else
    echo "   [FAIL] Port ${SERVER_PORT} is NOT in use (server not running)"
    echo ""
    echo "Start with: ./scripts/start_services.sh"
    echo "Or: VLM_DEVICES=0,1 IMAGE_GEN_DEVICES=2,3 uvicorn scenic_eval.server:app --port ${SERVER_PORT}"
    exit 1
fi

echo ""
echo "Server is running."
