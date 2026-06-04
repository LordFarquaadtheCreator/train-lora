# LoRA Training Pipeline

SFT LoRA training → GGUF for LM Studio.

## Environment

Conda env `train-lora` with all deps installed.

```bash
conda activate train-lora
```

## Quick Start

```bash
conda activate train-lora
python train.py --model <model_id>
```

## Known Issues & Solutions

### Gemma 4 GGUF Conversion

**Problem:** llama.cpp fails to convert Gemma 4 models with error:
```
ValueError: Can not map tensor 'model.embed_tokens.biases'
```

**Root cause:** 
- mlx-lm's direct GGUF export (`--export-gguf`) does not support Gemma 4
- llama.cpp expects `Gemma4UnifiedForConditionalGeneration` architecture, but mlx-lm fuses as `Gemma4ForConditionalGeneration`
- Quantized base models (4-bit) have bias tensors that llama.cpp can't map

**Solution:**
1. Fuse with `--dequantize` flag to remove bias tensors
2. Edit `fused-model/config.json`: change `"architectures"` from `["Gemma4ForConditionalGeneration"]` to `["Gemma4UnifiedForConditionalGeneration"]`
3. Run llama.cpp conversion manually:
   ```bash
   python llama.cpp/convert_hf_to_gguf.py fused-model --outfile model.gguf --outtype bf16
   llama.cpp/build/bin/llama-quantize model.gguf model-q4_k_m.gguf Q4_K_M
   ```

### Torch Version Compatibility

**Problem:** torchvision 0.25.0 requires torch==2.10.0, but newer torch versions break Gemma 4 config loading.

**Solution:** Pin torch to 2.10.0:
```bash
pip install torch==2.10.0
```

### llama.cpp Build

**Problem:** llama.cpp not built or missing `llama-quantize` binary.

**Solution:**
```bash
cd llama.cpp
cmake -B build && cmake --build build --config Release -j
```

## Full Workflow for Gemma 4

```bash
# 1. Train
conda activate train-lora
python train.py --model mlx-community/gemma-4-e4b-it-4bit

# 2. Fuse with dequantization
python -m mlx_lm fuse \
  --model mlx-community/gemma-4-e4b-it-4bit \
  --adapter-path lora-adapter \
  --save-path fused-model \
  --dequantize

# 3. Fix config for llama.cpp
sed -i '' 's/Gemma4ForConditionalGeneration/Gemma4UnifiedForConditionalGeneration/' fused-model/config.json

# 4. Convert to GGUF
python llama.cpp/convert_hf_to_gguf.py fused-model --outfile model.gguf --outtype bf16

# 5. Quantize
llama.cpp/build/bin/llama-quantize model.gguf model-q4_k_m.gguf Q4_K_M

# 6. Copy to LM Studio
mkdir -p ~/Library/Application\ Support/LM\ Studio/models/local/gemma-4-e4b-crybaby
cp model-q4_k_m.gguf ~/Library/Application\ Support/LM\ Studio/models/local/gemma-4-e4b-crybaby/
```

## Modified train.py

The `train.py` script has been updated to:
- Use CLI for fuse instead of Python API (more stable)
- Add error logging for subprocess calls
- Support `--direct-gguf` flag (not working for Gemma 4)
- Fixed torch compatibility issues

## Details

See README.md for full usage, flags, and requirements.
