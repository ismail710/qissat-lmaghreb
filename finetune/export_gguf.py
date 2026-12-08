"""Merges the LoRA adapter into the base model and converts it to GGUF Q8_0 for Ollama: python export_gguf.py [adapter_dir]

Runs on the CPU (~6 GB of RAM). Then:  ollama create atlas-chat-2b-darija:v9 -f Modelfile
"""
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID

HERE = Path(__file__).parent
adapter = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "adapter"
merged_dir, gguf = HERE / "merged", HERE / "atlas-chat-2b-darija-v9-Q8_0.gguf"

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map={"": "cpu"})
merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()     # LoRA folded into the weights
merged.config.use_cache = True
merged.save_pretrained(merged_dir)
AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained(merged_dir)

llama = HERE / "llama.cpp"                                                    # its converter writes the GGUF
if not llama.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama)], check=True)
subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "q8_0",
                "--outfile", str(gguf)], check=True)
print("written", gguf)
