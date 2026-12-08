"""Shared by train.py, evaluate.py and export_gguf.py: the base model, the prompt format and 4-bit loading."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "MBZUAI-Paris/Atlas-Chat-2B"          # base model (Gemma-2 2B, trained on Darija)
DATA_DIR = Path(__file__).parent / "data"         # sft_train.jsonl, sft_val.jsonl, sft_test.jsonl
RUNS_DIR = Path(__file__).parent / "runs"


def to_text(messages):
    """Chat messages -> Gemma turns, the same text Ollama builds (the system message is its own user turn)."""
    text = ""
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        text += f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n"
    return text.rstrip("\n")


def to_prompt_completion(messages):
    """Prompt = everything before the last answer, completion = the answer (the loss is on the answer only)."""
    text = to_text(messages)
    cut = text.rfind("<start_of_turn>model\n") + len("<start_of_turn>model\n")
    return {"prompt": text[:cut], "completion": text[cut:]}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_4bit_model():
    """QLoRA loading: 4-bit weights (~2.3 GB instead of 5.2 GB in fp16), fits a 4 GB GPU."""
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float32)   # fp32 math: 4x faster than fp16 on a GTX 1650
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, dtype=torch.float16, device_map={"": 0},
        attn_implementation="eager")                                   # Gemma-2 needs eager attention to train
