#!/bin/bash
# Script to check if evaluation services are running

echo "Checking evaluation services..."
echo ""

# Check Evaluation Server (port 18123)
echo "1. Evaluation Server (port 18123):"
if lsof -i :18123 > /dev/null 2>&1; then
    echo "   ✓ Port 18123 is in use"
    lsof -i :18123 | grep LISTEN
    # Try to connect
    if curl -s http://127.0.0.1:18123/docs > /dev/null 2>&1; then
        echo "   ✓ Service is responding (FastAPI docs available)"
    else
        echo "   ⚠ Port is in use but service may not be responding"
    fi
else
    echo "   ✗ Port 18123 is NOT in use (service not running)"
fi
echo ""

# Check VLM Service (port 38201)
echo "2. VLM Service (port 38201):"
if lsof -i :38201 > /dev/null 2>&1; then
    echo "   ✓ Port 38201 is in use"
    lsof -i :38201 | grep LISTEN
    # Try to connect
    if curl -s http://127.0.0.1:38201/infer > /dev/null 2>&1; then
        echo "   ✓ Service is responding"
    else
        echo "   ⚠ Port is in use but service may not be responding"
    fi
else
    echo "   ✗ Port 38201 is NOT in use (service not running)"
fi
echo ""

# Check processes
echo "3. Running processes:"
if pgrep -f "uvicorn.*server:app" > /dev/null; then
    echo "   ✓ Evaluation server process found:"
    ps aux | grep "uvicorn.*server:app" | grep -v grep
else
    echo "   ✗ Evaluation server process NOT found"
fi

if pgrep -f "uvicorn.*vlm_service" > /dev/null; then
    echo "   ✓ VLM service process found:"
    ps aux | grep "uvicorn.*vlm_service" | grep -v grep
else
    echo "   ✗ VLM service process NOT found"
fi
echo ""

# Summary
echo "Summary:"
EVAL_RUNNING=$(lsof -i :18123 > /dev/null 2>&1 && echo "yes" || echo "no")
VLM_RUNNING=$(lsof -i :38201 > /dev/null 2>&1 && echo "yes" || echo "no")

if [ "$EVAL_RUNNING" = "yes" ] && [ "$VLM_RUNNING" = "yes" ]; then
    echo "✓ Both services are running!"
    exit 0
elif [ "$EVAL_RUNNING" = "yes" ] || [ "$VLM_RUNNING" = "yes" ]; then
    echo "⚠ Only one service is running"
    exit 1
else
    echo "✗ Services are NOT running. Start them with: ./start_services.sh"
    exit 1
fi
