# How to Run the Tabletop Pipeline

This guide explains how to run the tabletop evaluation pipeline with the new image generator functionality.

## Prerequisites

1. **Python environment** with required packages
2. **VLM service** - For vision-language model inference
3. **Evaluation server** - For handling evaluation requests

## Step 1: Start the Services

You need to start two services:

### Option A: Use the startup script (recommended)

```bash
./start_services.sh
```

This script:
- Starts the VLM service on `http://127.0.0.1:38201`
- Starts the evaluation server on `http://0.0.0.0:18123`
- Sets `VLM_SERVICE_URL` environment variable

### Option B: Start services manually

**Terminal 1 - VLM Service:**
```bash
export VLM_SERVICE_URL="http://127.0.0.1:38201/infer"
python -m uvicorn scenic_eval.vlm_service:app --host 127.0.0.1 --port 38201
```

**Terminal 2 - Evaluation Server:**
```bash
export VLM_SERVICE_URL="http://127.0.0.1:38201/infer"
uvicorn scenic_eval.server:app --host 0.0.0.0 --port 18123
```

## Step 2: Run the Tabletop Demo

### Basic Command (Placeholder Image Generator)

```bash
python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator placeholder \
    --vlm-gpu 0
```

### With DALL-E 3 (requires OpenAI API key)

```bash
export OPENAI_API_KEY=your_api_key_here

python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator dalle3 \
    --vlm-gpu 0
```

### With Stable Diffusion (requires diffusers and torch)

```bash
python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator stable-diffusion \
    --image-generator-device 0 \
    --image-generator-model runwayml/stable-diffusion-v1-5 \
    --vlm-gpu 0
```

### With Flux (requires diffusers and torch)

```bash
python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator flux \
    --image-generator-device 0 \
    --vlm-gpu 0
```

## Step 3: Run with Beam Search

To use beam search for scene generation:

```bash
python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator placeholder \
    --vlm-gpu 0 \
    --beam-width 3 \
    --beam-depth 3
```

## Command-Line Options

### Required Options
- `--tabletop`: Enable tabletop mode (required)
- `--eval-endpoint`: URL of the evaluation server (e.g., `http://localhost:18123/run_scenic_eval`)

### Image Generator Options
- `--image-generator`: Type of generator
  - `placeholder` (default) - Text-on-image, no dependencies
  - `dalle3` - OpenAI DALL-E 3 (requires `openai` package and `OPENAI_API_KEY`)
  - `stable-diffusion` - Stable Diffusion (requires `diffusers` and `torch`)
  - `flux` - Black Forest Labs Flux (requires `diffusers` and `torch`)
- `--image-generator-device`: CUDA device for local generators (default: 0)
- `--image-generator-model`: Optional model ID override

### VLM Options
- `--llm-name`: VLM model identifier (default: `hf:google/gemma-3-4b-it`)
- `--vlm-gpu`: CUDA device for VLM inference (default: 0)

### Beam Search Options
- `--beam-width`: Width of beam search (default: 3)
- `--beam-depth`: Maximum depth of beam search (default: 3)
- `--no-beam`: Disable beam search (just emit scenes)

### Other Options
- `--num-examples`: Number of examples to generate per scene (default: 1)

## Environment Variables

You can also set options via environment variables:

```bash
export SCENIC_EVAL_ENDPOINT="http://localhost:18123/run_scenic_eval"
export SCENIC_EVAL_LLM="hf:google/gemma-3-4b-it"
export IMAGE_GENERATOR="placeholder"  # or "dalle3", "stable-diffusion", "flux"
export IMAGE_GENERATOR_DEVICE="0"
export IMAGE_GENERATOR_MODEL=""  # Optional
export VLM_SERVICE_URL="http://127.0.0.1:38201/infer"
```

## Example: Complete Workflow

```bash
# Terminal 1: Start services
./start_services.sh

# Terminal 2: Run tabletop pipeline
python -m scenic_builder.demo \
    --tabletop \
    --eval-endpoint http://localhost:18123/run_scenic_eval \
    --llm-name hf:google/gemma-3-4b-it \
    --image-generator placeholder \
    --vlm-gpu 0 \
    --beam-width 3 \
    --beam-depth 2 \
    --num-examples 1
```

## Output

The pipeline will:
1. Generate tabletop scenes using beam search
2. Convert scenes to text descriptions
3. Generate images from descriptions (using selected generator)
4. Send images + prompts to VLM
5. Evaluate VLM responses
6. Print results and save to `runs/tabletop_<timestamp>/`

## Troubleshooting

### "VLM service unreachable"
- Make sure the VLM service is running on port 38201
- Check `VLM_SERVICE_URL` environment variable

### "Image generation failed"
- For DALL-E 3: Check `OPENAI_API_KEY` is set
- For Stable Diffusion/Flux: Ensure `diffusers` and `torch` are installed
- Falls back to placeholder if generation fails

### "Import errors"
- Install missing packages:
  - DALL-E 3: `pip install openai`
  - Stable Diffusion/Flux: `pip install diffusers torch`

### "CUDA out of memory"
- Reduce `--image-generator-device` or `--vlm-gpu` to use CPU
- Use smaller models or reduce batch size


