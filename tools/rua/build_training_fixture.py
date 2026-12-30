"""Build a CPU-only random test network with a real local Qwen3.5 processor.

No base-model weights are loaded. Run in the alpha_agent environment.
"""

from __future__ import annotations

import argparse
import os
from importlib import import_module
from pathlib import Path


def build(processor_root: Path, output: Path):
    torch = import_module("torch")
    hf = import_module("transformers")
    processor_root = processor_root.resolve(strict=True)
    output = output.resolve()
    if output == processor_root or processor_root in output.parents:
        raise ValueError("Use an output directory outside the processor")
    processor = hf.AutoProcessor.from_pretrained(processor_root, local_files_only=True)
    base = hf.AutoConfig.from_pretrained(processor_root, local_files_only=True)
    if base.model_type != "qwen3_5":
        raise ValueError("Expected a Qwen3.5 processor directory with its config.json")
    tok, vision = processor.tokenizer, base.vision_config
    probe = '{"tool":"locate","args":{"query":"蓝碗 0.047"}}'
    if tok.decode(tok.encode(probe, add_special_tokens=False), skip_special_tokens=False) != probe:
        raise ValueError("The processor must preserve structured tool arguments")
    # Retain the token IDs, camera patch layout and chat template. Only the
    # network dimensions are synthetic. The logits need the full vocabulary.
    config = hf.Qwen3_5Config(
        text_config=dict(
            vocab_size=base.text_config.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            max_position_embeddings=32768,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            tie_word_embeddings=True,
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=vision.patch_size,
            spatial_merge_size=vision.spatial_merge_size,
            temporal_patch_size=vision.temporal_patch_size,
        ),
        tie_word_embeddings=True,
        image_token_id=base.image_token_id,
        video_token_id=base.video_token_id,
        vision_start_token_id=base.vision_start_token_id,
        vision_end_token_id=base.vision_end_token_id,
    )
    torch.manual_seed(7)
    model = hf.Qwen3_5ForConditionalGeneration(config)
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    processor.save_pretrained(output)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processor_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.processor_root, args.output)
