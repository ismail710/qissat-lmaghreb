# atlas-chat-2b-darija v9 (LoRA adapter)

LoRA adapter (r=8, alpha=16, all attention and MLP projections) for [MBZUAI-Paris/Atlas-Chat-2B](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-2B),
trained to answer Moroccan history questions in Darija **from the given passages only**, and to refuse when they don't hold the answer.

- Load it with PEFT: `PeftModel.from_pretrained(base_model, "finetune/adapter")`
- For Ollama: `python finetune/export_gguf.py`, then `ollama create atlas-chat-2b-darija:v9 -f finetune/Modelfile`
- Scores and training details: see the main README.
