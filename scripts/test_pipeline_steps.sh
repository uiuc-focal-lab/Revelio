#!/bin/bash
# Test each step of the pipeline individually

export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd):${PYTHONPATH}"

echo "=========================================="
echo "Testing Pipeline Steps"
echo "=========================================="
echo ""

# Test 1: Check services
echo "1. Checking services..."
./scripts/check_services.sh
SERVICES_OK=$?
echo ""

# Test 2: Test image generation
echo "2. Testing image generation..."
python3 -c "
from pathlib import Path
from scenic_eval.image_generator import ImageGeneratorManager

try:
    manager = ImageGeneratorManager()
    gen = manager.load('placeholder')
    output = Path('test_pipeline_image.png')
    print(f'   Generating test image...')
    gen.generate('A brown wood table with a red jar and blue cup', output)
    if output.exists():
        print(f'   [OK] Image generated: {output} ({output.stat().st_size} bytes)')
    else:
        print(f'   [FAIL] Image file not found!')
        exit(1)
except Exception as e:
    print(f'   [FAIL] Image generation failed: {e}')
    exit(1)
"
IMAGE_OK=$?
echo ""

# Test 3: Test VLM pool (requires server running)
echo "3. Testing VLM via server health endpoint..."
HEALTH=$(curl -s "http://127.0.0.1:${SERVER_PORT:-8000}/health" 2>/dev/null)
if [ $? -eq 0 ]; then
    echo "   [OK] Server health check passed"
    VLM_OK=0
else
    echo "   [FAIL] Server not responding"
    VLM_OK=1
fi
echo ""

# Summary
echo "=========================================="
echo "Summary:"
echo "  Services: $([ $SERVICES_OK -eq 0 ] && echo '[OK]' || echo '[FAIL]')"
echo "  Image Gen: $([ $IMAGE_OK -eq 0 ] && echo '[OK]' || echo '[FAIL]')"
echo "  VLM: $([ $VLM_OK -eq 0 ] && echo '[OK]' || echo '[FAIL]')"
echo "=========================================="

if [ $SERVICES_OK -eq 0 ] && [ $IMAGE_OK -eq 0 ] && [ $VLM_OK -eq 0 ]; then
    echo "All steps working."
    exit 0
else
    echo "Some steps failed. Fix these before running pipeline."
    exit 1
fi
