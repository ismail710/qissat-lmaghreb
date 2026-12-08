"""Scores the fine-tuned model and the base model on the same 110 test questions: python evaluate.py [adapter_dir]

adapter_dir defaults to ./adapter (the published v9 adapter). The base model is the same 4-bit weights with the
adapter switched off, so both are measured in the same conditions. Output: runs/eval.json + a score table.
"""
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from common import DATA_DIR, MODEL_ID, RUNS_DIR, load_4bit_model, read_jsonl, to_prompt_completion

EVAL_PER_TYPE = {"single": 60, "unanswerable": 30, "multi_part": 10, "followup": 10}
REFUSAL_RE = re.compile(r"ما كايناش فالداتا|ما لقيتش|ما كايناش فالسياق|ما كاينش فالسياق|ما عنديش (?:هاد )?(?:ال)?معلوم")
MSA_RE = re.compile(r"(?<!\S)(?:ماذا|متى|أين|لماذا|هل|الذي|التي|هذه|هذا|ذلك|كيف)(?!\S)")   # MSA instead of Darija


def words(text):
    """One alef form, no tatweel, no diacritics, no punctuation."""
    text = re.sub(r"[إأآٱ]", "ا", text).replace("ى", "ي").replace("ـ", "")
    text = re.sub(r"[ً-ْٰ]", "", text)
    return re.sub(r"[^\w\s]", " ", text).split()


def f1(pred, gold):
    """Word-overlap F1 between the answer and the reference answer."""
    p, g = words(pred), words(gold)
    common = sum((Counter(p) & Counter(g)).values())
    return 0.0 if not common else 2 * common / (len(p) + len(g))


def grounding(pred, context):
    """Share of the answer's words found in the passages."""
    ws, ctx = [w for w in words(pred) if len(w) > 2], " ".join(words(context))
    return sum(w in ctx for w in ws) / len(ws) if ws else 0.0


adapter = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "adapter"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = PeftModel.from_pretrained(load_4bit_model(), str(adapter)).eval()
end_ids = [tokenizer.convert_tokens_to_ids("<end_of_turn>"), tokenizer.eos_token_id]

test = read_jsonl(DATA_DIR / "sft_test.jsonl")
rows = [r for kind, n in EVAL_PER_TYPE.items()                      # fixed seed: the same questions every run
        for r in random.Random(0).sample([t for t in test if t["type"] == kind], n)]


def answer(messages):
    inputs = tokenizer(to_prompt_completion(messages)["prompt"], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=320, do_sample=False, eos_token_id=end_ids)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def evaluate(label):
    t0, results = time.time(), []
    for r in rows:
        pred, gold = answer(r["messages"]), r["messages"][-1]["content"]
        context = r["messages"][-2]["content"].split("\n\nالسؤال: ")[0]
        results.append({"type": r["type"], "f1": f1(pred, gold), "grounding": grounding(pred, context),
                        "refused": bool(REFUSAL_RE.search(pred)), "msa": bool(MSA_RE.search(pred))})
    ok = [x for x in results if x["type"] != "unanswerable"]
    no = [x for x in results if x["type"] == "unanswerable"]
    mean = lambda xs: round(sum(xs) / len(xs), 4)
    s = {"answer_f1": mean([x["f1"] for x in ok]),
         "single_f1": mean([x["f1"] for x in ok if x["type"] == "single"]),
         "grounding": mean([x["grounding"] for x in ok]),
         "refusal_acc": mean([x["refused"] for x in no]),          # says "not in the data" when it isn't
         "false_refusal": mean([x["refused"] for x in ok]),        # refuses although the answer is there
         "msa_rate": mean([x["msa"] for x in results])}
    s["overall"] = round((s["answer_f1"] + s["refusal_acc"] + 1 - s["false_refusal"]) / 3, 4)
    print(f"{label}: {len(results)} answers in {time.time() - t0:.0f} s")
    return s


with model.disable_adapter():
    base = evaluate("base")
tuned = evaluate("fine-tuned")
RUNS_DIR.mkdir(exist_ok=True)
(RUNS_DIR / "eval.json").write_text(json.dumps({"base": base, "fine_tuned": tuned}, indent=1), encoding="utf-8")
print(f"{'score':15s} {'base':>8s} {'tuned':>8s}")
for k in tuned:
    print(f"{k:15s} {base[k]:8.3f} {tuned[k]:8.3f}")
