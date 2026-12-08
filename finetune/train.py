"""LoRA fine-tuning of Atlas-Chat-2B on a 4 GB GPU (GTX 1650): python train.py   (~6 h for 1,600 examples)

Settings (environment variables): RUN_NAME (v9), TRAIN_SUBSET (1600), NUM_EPOCHS (1), MAX_TOKENS (1536).
Output: runs/<RUN_NAME>/final (the LoRA adapter) and log_history.json. Resumes from the last checkpoint.
"""
import json
import os

os.environ["USE_HUB_KERNELS"] = "NO"            # no optional hub kernels (must be set before transformers)
import torch
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import DATA_DIR, MODEL_ID, RUNS_DIR, load_4bit_model, read_jsonl, to_prompt_completion

RUN_NAME = os.environ.get("RUN_NAME", "v9")
TRAIN_SUBSET = int(os.environ.get("TRAIN_SUBSET", "1600"))
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "1"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1536"))      # longer examples don't fit in 4 GB
RARE_TYPES = {"multi_part", "partial"}                      # always kept: the random sample would lose them
out_dir = RUNS_DIR / RUN_NAME

if os.name == "nt":                                         # keep Windows awake during the run
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
torch.cuda.set_per_process_memory_fraction(0.9)             # a clear "out of memory" instead of a driver reset

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
fits = lambda row: len(tokenizer(row["prompt"] + row["completion"])["input_ids"]) <= MAX_TOKENS

# training set: every multi_part/partial example + a random sample of the other types (same seed every run)
train = Dataset.from_list([{**to_prompt_completion(r["messages"]), "type": r["type"]}
                           for r in read_jsonl(DATA_DIR / "sft_train.jsonl")]).filter(fits).shuffle(seed=42)
rare = train.filter(lambda r: r["type"] in RARE_TYPES)
rest = train.filter(lambda r: r["type"] not in RARE_TYPES)
train = concatenate_datasets([rare, rest.select(range(TRAIN_SUBSET - len(rare)))]).shuffle(seed=42).remove_columns("type")
val = Dataset.from_list([to_prompt_completion(r["messages"]) for r in read_jsonl(DATA_DIR / "sft_val.jsonl")])
val = val.filter(fits).shuffle(seed=42).select(range(50))   # 50 examples: one evaluation takes ~3 min

model = load_4bit_model()
# embeddings stay fp16 (fp32 would not fit), everything after them runs in fp32
model.get_input_embeddings().register_forward_hook(lambda module, inputs, output: output.float())
model.lm_head.register_forward_pre_hook(lambda module, args: (args[0].to(module.weight.dtype),))
for name, p in model.named_parameters():
    if "norm" in name:
        p.data = p.data.float()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()


class AnswerOnlyLossTrainer(SFTTrainer):
    """Loss on the answer tokens only, scored in chunks of 64 tokens: Gemma's 256k-word scores for a whole
    example need several GB; this way a step peaks at ~3.2 GB with the same loss value."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]                                # -100 on the prompt
        start = int((labels[0] != -100).nonzero()[0])            # first answer token (batch size 1)
        lm = model.get_base_model()
        hidden = lm.model(input_ids=inputs["input_ids"],
                          attention_mask=inputs.get("attention_mask")).last_hidden_state[:, start - 1:-1]
        labels = labels[:, start:]
        cap = lm.config.final_logit_softcapping                  # Gemma-2 squashes its scores into [-30, 30]

        def chunk_loss(h, y):
            logits = lm.lm_head(h).float()
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                                     ignore_index=-100, reduction="sum")

        total = sum(torch.utils.checkpoint.checkpoint(chunk_loss, hidden[:, i:i + 64], labels[:, i:i + 64],
                                                      use_reentrant=False)       # scores recomputed in backward
                    for i in range(0, labels.shape[1], 64))
        loss = total / (labels != -100).sum()
        return (loss, {"loss": loss}) if return_outputs else loss


trainer = AnswerOnlyLossTrainer(
    model=model, train_dataset=train, eval_dataset=val, processing_class=tokenizer,
    args=SFTConfig(
        output_dir=str(out_dir), num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.03,
        save_steps=25, eval_strategy="steps", eval_steps=25, per_device_eval_batch_size=1,
        load_best_model_at_end=True, prediction_loss_only=True, save_total_limit=2, logging_steps=10,
        torch_empty_cache_steps=1, fp16=False, max_length=2048,
        packing=False,             # packed examples would see each other's passages (bad for RAG)
        use_liger_kernel=False, report_to="none"))
for p in trainer.model.parameters():                        # LoRA weights in fp32 (this GPU is slow in bf16)
    if p.requires_grad:
        p.data = p.data.float()

last = max(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), default=None)
trainer.train(resume_from_checkpoint=str(last) if last else None)
trainer.save_model(str(out_dir / "final"))
(out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
