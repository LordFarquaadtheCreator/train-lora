"""
train.py — SFT LoRA training pipeline for Gemma 4 on Apple Silicon (MLX)

Workflow:
  1. Load Gemma 4 via mlx-lm (handles VLM processor automatically)
  2. Train a LoRA adapter using mlx-lm's training loop
  3. Fuse the adapter back into the base weights
  4. Convert the fused model to GGUF via llama.cpp
  5. Quantize the GGUF

Usage:
  python train.py --help

Requirements:
  pip install mlx-lm transformers datasets

llama.cpp must be cloned and built separately. Pass its path via --llamacpp-dir.
This script requires Apple Silicon (M-series). MLX does not run on Linux/Windows.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    # --- Model source ---
    model_name: str  # HF model ID or local path, e.g. "google/gemma-4-9b-it"

    # --- Dataset ---
    dataset_path: str = "dataset.jsonl"
    dataset_format: str = "sharegpt"  # "sharegpt" | "alpaca" | "raw"
    text_field: str = "text"  # only used when dataset_format == "raw"

    # --- LoRA ---
    lora_layers: int = 16        # number of layers to apply LoRA to (from the top)
    lora_rank: int = 8           # LoRA rank (r); higher = more capacity, more memory
    lora_scale: float = 20.0     # LoRA alpha/scale; mlx-lm uses scale not alpha directly
    lora_dropout: float = 0.0

    # --- Training ---
    max_seq_length: int = 2048
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_iterations: int = 600    # mlx-lm trains by iterations, not epochs
    learning_rate: float = 2e-4
    warmup_steps: int = 50
    val_batches: int = 0         # set >0 to use a validation split
    save_every: int = 100        # save adapter checkpoint every N iterations

    # --- Output paths ---
    adapter_dir: str = "lora-adapter"      # where mlx-lm saves adapter weights
    fused_dir: str = "fused-model"         # merged model (MLX safetensors format)
    gguf_path: str = "model.gguf"
    quantized_path: str = "model-q4_k_m.gguf"
    quant_type: str = "Q4_K_M"

    # --- llama.cpp ---
    llamacpp_dir: str = "llama.cpp"
    direct_gguf: bool = False  # use mlx-lm's direct GGUF export


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_from_cwd(path: str) -> str:
    expanded = Path(path).expanduser()
    return str(expanded if expanded.is_absolute() else Path.cwd() / expanded)


def _default_dataset_path() -> str:
    cwd = Path.cwd()
    preferred = cwd / "dataset.jsonl"
    if preferred.exists():
        return str(preferred)
    candidates = sorted(cwd.glob("*.jsonl"))
    if len(candidates) == 1:
        return str(candidates[0])
    if not candidates:
        return str(preferred)
    names = ", ".join(p.name for p in candidates)
    raise ValueError(
        "Multiple JSONL files found. Pass --dataset explicitly. "
        f"Found: {names}"
    )


def _get_tokenizer(model_name: str):
    """
    Load the tokenizer for Gemma 4.
    Gemma 4 is a VLM — its AutoProcessor wraps a tokenizer.
    We unwrap it so we can apply a chat template for text-only training.
    """
    from transformers import AutoProcessor, AutoTokenizer

    log.info("Loading tokenizer for %s", model_name)
    try:
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        # Unwrap VLM processor to get the plain tokenizer
        if hasattr(processor, "tokenizer"):
            log.info("VLM processor detected — unwrapping inner tokenizer")
            return processor.tokenizer
        return processor
    except Exception:
        # Fall back to plain tokenizer if processor load fails
        log.info("Falling back to AutoTokenizer")
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


# ---------------------------------------------------------------------------
# Step 1 — Prepare dataset
# ---------------------------------------------------------------------------


def prepare_dataset(cfg: PipelineConfig) -> Path:
    """
    Load and format the dataset, then write it into the directory structure
    mlx-lm expects:

        <data_dir>/
            train.jsonl     ← required
            valid.jsonl     ← optional; mlx-lm skips validation if absent

    Each row is {"text": "..."}.
    Returns the data directory path.
    """
    from datasets import load_dataset

    dataset_path = Path(cfg.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'. "
            "Place a .jsonl file in the current directory or pass --dataset."
        )
    if dataset_path.suffix.lower() != ".jsonl":
        raise ValueError(f"Dataset must be a .jsonl file. Got: {dataset_path}")

    log.info("Loading dataset from %s (format=%s)", dataset_path, cfg.dataset_format)
    raw = load_dataset("json", data_files=str(dataset_path))["train"]

    if cfg.dataset_format == "raw":
        if cfg.text_field not in raw.column_names:
            raise ValueError(
                f"Raw format expects a '{cfg.text_field}' column. "
                f"Found: {raw.column_names}"
            )
        prepared = raw
    else:
        tokenizer = _get_tokenizer(cfg.model_name)
        if cfg.dataset_format == "sharegpt":
            prepared = _format_sharegpt(raw, tokenizer)
        elif cfg.dataset_format == "alpaca":
            prepared = _format_alpaca(raw, tokenizer)
        else:
            raise ValueError(f"Unknown dataset_format: '{cfg.dataset_format}'")

    # mlx-lm reads from a directory containing train.jsonl (and optionally valid.jsonl).
    data_dir = Path(cfg.adapter_dir).parent / "mlx_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.jsonl"
    with open(train_path, "w") as f:
        for row in prepared:
            f.write(json.dumps({"text": row["text"]}) + "\n")

    log.info("Prepared %d examples → %s", len(prepared), train_path)
    return data_dir


def _apply_chat_template(messages: list[dict], tokenizer) -> str:
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    # Fallback plain format
    parts = []
    for m in messages:
        role = m["role"].capitalize()
        parts.append(f"{role}: {m['content']}")
    return "\n".join(parts)


def _format_sharegpt(dataset, tokenizer):
    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
    }

    def to_text(row):
        conversations = row.get("conversations")
        if not isinstance(conversations, list) or not conversations:
            raise ValueError("ShareGPT rows must have a non-empty 'conversations' list.")
        messages = []
        for i, turn in enumerate(conversations):
            if not isinstance(turn, dict) or "from" not in turn or "value" not in turn:
                raise ValueError(
                    f"Turn {i} must have 'from' and 'value' keys. Got: {turn}"
                )
            role = role_map.get(turn["from"])
            if role is None:
                raise ValueError(
                    f"Unknown role '{turn['from']}'. "
                    f"Expected one of: {', '.join(sorted(role_map))}"
                )
            messages.append({"role": role, "content": str(turn["value"])})
        return {"text": _apply_chat_template(messages, tokenizer)}

    return dataset.map(to_text, remove_columns=dataset.column_names)


def _format_alpaca(dataset, tokenizer):
    def to_text(row):
        if "instruction" not in row or "output" not in row:
            raise ValueError("Alpaca rows must have 'instruction' and 'output' keys.")
        user_content = row["instruction"]
        if row.get("input", "").strip():
            user_content += f"\n\n{row['input']}"
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": row["output"]},
        ]
        return {"text": _apply_chat_template(messages, tokenizer)}

    return dataset.map(to_text, remove_columns=dataset.column_names)


# ---------------------------------------------------------------------------
# Step 2 — Train with mlx-lm
# ---------------------------------------------------------------------------


def train(cfg: PipelineConfig, data_dir: Path):
    """
    Run mlx-lm LoRA training by shelling out to `python -m mlx_lm lora`.

    The mlx_lm.lora Python API is unstable and has changed signature several
    times across minor versions. The CLI is the stable interface.
    LoRA hyperparameters (rank/scale/dropout) are passed via a YAML config
    file since they have no CLI flags in 0.31.x.
    Output is streamed live so training loss prints in real time.
    """
    adapter_dir = Path(cfg.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 50)
    log.info("Starting MLX LoRA training")
    log.info("  Model        : %s", cfg.model_name)
    log.info("  Data dir     : %s", data_dir)
    log.info("  Adapter dir  : %s", adapter_dir)
    log.info("  Iterations   : %d  |  batch: %d  |  lr: %s",
             cfg.num_iterations, cfg.batch_size, cfg.learning_rate)
    log.info("  LoRA rank    : %d  |  layers: %d  |  scale: %.1f",
             cfg.lora_rank, cfg.lora_layers, cfg.lora_scale)
    log.info("=" * 50)

    # --rank, --scale, --dropout are not CLI flags in 0.31.x — they must be
    # passed via a YAML config file. We write one into the adapter dir.
    import yaml
    lora_config = {
        "lora_parameters": {
            "rank": cfg.lora_rank,
            "scale": cfg.lora_scale,
            "dropout": cfg.lora_dropout,
        }
    }
    config_path = adapter_dir / "lora_config.yaml"
    config_path.write_text(yaml.dump(lora_config))
    log.info("Wrote LoRA config → %s", config_path)

    # --val-batches 0 is invalid; -1 means "no validation" in mlx-lm 0.31.x
    val_batches_arg = "-1" if cfg.val_batches == 0 else str(cfg.val_batches)

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",   # space not dot — 0.31.x
        "--train",
        "--model",                   cfg.model_name,
        "--data",                    str(data_dir),
        "--adapter-path",            str(adapter_dir),
        "--num-layers",              str(cfg.lora_layers),
        "--batch-size",              str(cfg.batch_size),
        "--iters",                   str(cfg.num_iterations),
        "--learning-rate",           str(cfg.learning_rate),
        "--steps-per-report",        "10",
        "--save-every",              str(cfg.save_every),
        "--max-seq-length",          str(cfg.max_seq_length),
        "--grad-accumulation-steps", str(cfg.gradient_accumulation_steps),
        "--val-batches",             val_batches_arg,
        "--grad-checkpoint",
        "--config",                  str(config_path),
    ]

    log.info("Running: %s", " ".join(cmd))

    # Stream stdout+stderr live — critical so loss numbers print as they happen
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # merge stderr so nothing is swallowed
        text=True,
        bufsize=1,                 # line-buffered
    )
    for line in process.stdout:
        print(line, end="", flush=True)

    process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)

    log.info("Training complete. Adapter saved to '%s'", adapter_dir)


# ---------------------------------------------------------------------------
# Step 3 — Fuse adapter into base weights
# ---------------------------------------------------------------------------


def fuse_adapter(cfg: PipelineConfig):
    """
    Fuse the LoRA adapter back into the base model weights using mlx-lm's
    fuse CLI. Produces a full-weight model in MLX safetensors format,
    which llama.cpp can then convert to GGUF directly.
    """
    fused_dir = Path(cfg.fused_dir)
    fused_dir.mkdir(parents=True, exist_ok=True)

    log.info("Fusing adapter into base model...")
    log.info("  Base model  : %s", cfg.model_name)
    log.info("  Adapter     : %s", cfg.adapter_dir)
    log.info("  Output      : %s", fused_dir)

    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", cfg.model_name,
        "--adapter-path", cfg.adapter_dir,
        "--save-path", str(fused_dir),
        "--dequantize",  # dequantize to avoid bias tensor issues
    ]

    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout.strip():
        log.info(result.stdout.strip())
    if result.stderr.strip():
        log.error(result.stderr.strip())
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)

    log.info("Fuse complete. Fused model at '%s'", fused_dir)


# ---------------------------------------------------------------------------
# Step 4 — Convert to GGUF
# ---------------------------------------------------------------------------


def convert_to_gguf(cfg: PipelineConfig):
    llamacpp = Path(cfg.llamacpp_dir)
    convert_script = llamacpp / "convert_hf_to_gguf.py"

    if not convert_script.exists():
        raise FileNotFoundError(
            f"llama.cpp convert script not found at '{convert_script}'. "
            "Clone llama.cpp: git clone https://github.com/ggerganov/llama.cpp"
        )

    log.info("Converting fused model to GGUF...")
    log.info("  Input  : %s", cfg.fused_dir)
    log.info("  Output : %s", cfg.gguf_path)

    result = subprocess.run(
        [
            sys.executable,
            str(convert_script),
            cfg.fused_dir,
            "--outfile", cfg.gguf_path,
            "--outtype", "bf16",   # convert to bf16; quantize separately after
        ],
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        log.info(result.stdout.strip())
    if result.stderr.strip():
        log.error(result.stderr.strip())
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, result.args)
    log.info("GGUF conversion complete: %s", cfg.gguf_path)


# ---------------------------------------------------------------------------
# Step 5 — Quantize
# ---------------------------------------------------------------------------


def quantize_gguf(cfg: PipelineConfig):
    llamacpp = Path(cfg.llamacpp_dir)

    quantize_bin = None
    for candidate in (
        "llama-quantize",
        "quantize",
        "build/bin/llama-quantize",
        "build/bin/quantize",
        "build/bin/Release/llama-quantize",
        "build/bin/Release/quantize",
    ):
        path = llamacpp / candidate
        if path.exists() and path.is_file():
            quantize_bin = path
            break

    if quantize_bin is None:
        raise FileNotFoundError(
            f"llama-quantize binary not found under '{llamacpp}'. "
            "Build llama.cpp first:\n"
            "  cd llama.cpp && cmake -B build && cmake --build build --config Release -j"
        )

    log.info(
        "Quantizing %s → %s (type=%s)",
        cfg.gguf_path, cfg.quantized_path, cfg.quant_type,
    )

    result = subprocess.run(
        [str(quantize_bin), cfg.gguf_path, cfg.quantized_path, cfg.quant_type],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        log.info(result.stdout.strip())
    log.info("Quantization complete: %s", cfg.quantized_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SFT LoRA training pipeline for Gemma 4 (MLX) → GGUF for LM Studio",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Model")
    g.add_argument(
        "--model", required=True, dest="model_name",
        help="HuggingFace model ID or local path (e.g. google/gemma-4-9b-it)",
    )
    g.add_argument("--max-seq-length", type=int, default=2048)

    g = p.add_argument_group("Dataset")
    g.add_argument(
        "--dataset", default=None, dest="dataset_path",
        help="Path to .jsonl dataset. Defaults to dataset.jsonl or the only *.jsonl in cwd.",
    )
    g.add_argument(
        "--dataset-format", choices=["sharegpt", "alpaca", "raw"], default="sharegpt",
    )
    g.add_argument(
        "--text-field", default="text",
        help="Column name for text (only used with --dataset-format=raw)",
    )

    g = p.add_argument_group("LoRA")
    g.add_argument(
        "--lora-layers", type=int, default=16,
        help="Number of layers (from top) to apply LoRA to",
    )
    g.add_argument("--lora-rank", type=int, default=8, help="LoRA rank (r)")
    g.add_argument(
        "--lora-scale", type=float, default=20.0,
        help="LoRA scale (equivalent to alpha in other frameworks)",
    )
    g.add_argument("--lora-dropout", type=float, default=0.0)

    g = p.add_argument_group("Training")
    g.add_argument(
        "--iters", type=int, default=600, dest="num_iterations",
        help="Number of training iterations (mlx-lm trains by iteration, not epoch)",
    )
    g.add_argument("--lr", type=float, default=2e-4, dest="learning_rate")
    g.add_argument("--batch-size", type=int, default=2)
    g.add_argument("--grad-accum", type=int, default=4, dest="gradient_accumulation_steps")
    g.add_argument("--warmup-steps", type=int, default=50)
    g.add_argument(
        "--save-every", type=int, default=100,
        help="Save an adapter checkpoint every N iterations",
    )

    g = p.add_argument_group("Output paths")
    g.add_argument("--adapter-dir", default="lora-adapter")
    g.add_argument("--fused-dir", default="fused-model")
    g.add_argument("--gguf-path", default="model.gguf")
    g.add_argument("--quantized-path", default="model-q4_k_m.gguf")
    g.add_argument(
        "--quant-type", default="Q4_K_M",
        choices=["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"],
    )

    g = p.add_argument_group("llama.cpp")
    g.add_argument("--llamacpp-dir", default="llama.cpp")

    g = p.add_argument_group("Pipeline control")
    g.add_argument("--skip-train", action="store_true", help="Skip training (adapter must already exist)")
    g.add_argument("--skip-fuse", action="store_true", help="Skip fusing (fused model must already exist)")
    g.add_argument("--skip-convert", action="store_true", help="Skip GGUF conversion")
    g.add_argument("--skip-quantize", action="store_true", help="Skip quantization")
    g.add_argument("--direct-gguf", action="store_true", help="Use mlx-lm's direct GGUF export (skips llama.cpp conversion)")

    return p


def args_to_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        model_name=args.model_name,
        dataset_path=(
            _resolve_from_cwd(args.dataset_path)
            if args.dataset_path
            else _default_dataset_path()
        ),
        dataset_format=args.dataset_format,
        text_field=args.text_field,
        lora_layers=args.lora_layers,
        lora_rank=args.lora_rank,
        lora_scale=args.lora_scale,
        lora_dropout=args.lora_dropout,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_iterations=args.num_iterations,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        save_every=args.save_every,
        adapter_dir=_resolve_from_cwd(args.adapter_dir),
        fused_dir=_resolve_from_cwd(args.fused_dir),
        gguf_path=_resolve_from_cwd(args.gguf_path),
        quantized_path=_resolve_from_cwd(args.quantized_path),
        quant_type=args.quant_type,
        llamacpp_dir=_resolve_from_cwd(args.llamacpp_dir),
        direct_gguf=args.direct_gguf,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = args_to_config(args)

    log.info("=" * 60)
    log.info("Gemma 4 MLX LoRA SFT Pipeline")
    log.info("=" * 60)
    log.info("Model         : %s", cfg.model_name)
    log.info("Dataset       : %s", cfg.dataset_path)
    log.info("Format        : %s", cfg.dataset_format)
    log.info("LoRA rank     : %d  |  layers: %d  |  scale: %.1f",
             cfg.lora_rank, cfg.lora_layers, cfg.lora_scale)
    log.info("Iterations    : %d  |  batch: %d  |  lr: %s",
             cfg.num_iterations, cfg.batch_size, cfg.learning_rate)
    log.info("Quant type    : %s", cfg.quant_type)
    log.info("=" * 60)

    if not args.skip_train:
        data_dir = prepare_dataset(cfg)
        train(cfg, data_dir)
    else:
        log.info("Skipping training.")

    if not args.skip_fuse:
        fuse_adapter(cfg)
    else:
        log.info("Skipping fuse.")

    if not args.skip_convert:
        convert_to_gguf(cfg)
    else:
        log.info("Skipping GGUF conversion.")

    if not args.skip_quantize:
        quantize_gguf(cfg)
    else:
        log.info("Skipping quantization.")

    log.info("=" * 60)
    log.info("Pipeline complete.")
    log.info("Final model : %s", cfg.quantized_path)
    log.info("Drop this file into your LM Studio models folder.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()