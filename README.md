# Qissat lmaghreb (قصة لمغريب): the story of Morocco

**Ask questions about Moroccan history in Darija** and get answers taken from the Moroccan Darija Wikipedia, with their sources.
Everything runs locally: a fine-tuned 2B model in Ollama, a Qdrant vector index, and a FastAPI backend. No paid APIs.

```
question (Darija) ──► bge-m3 embedding ──► Qdrant (55,535 passages) ──► best passages
                                                                           │
answer + sources ◄── atlas-chat-2b-darija:v9 (fine-tuned, Ollama) ◄────────┘
```

## Results

### Fine-tuned answer model (110 test questions, base model vs. v9)

| Metric | Base Atlas-Chat-2B | **Fine-tuned v9** |
|---|---|---|
| Overall score | 0.508 | **0.930** |
| Answer F1 (vs. reference answers) | 0.525 | **0.856** |
| Answer F1, single questions | 0.579 | **0.875** |
| Grounding (answer words found in the passages) | 0.974 | **0.998** |
| Correct refusals (answer not in the passages) | 0.000 | **0.933** |
| False refusals (answer was there) | 0.000 | **0.000** |
| Answers in Modern Standard Arabic instead of Darija | 0.000 | **0.000** |

*Overall = (answer F1 + correct refusals + (1 − false refusals)) / 3.*
*The 2 missed refusals are labelling errors in the test set, not model errors.*

Progress over the training runs: v6 0.859 → v7 0.855 → v8 0.918 → **v9 0.930** (stopped: refusals at their ceiling, smaller gains from more data).

### Full RAG system (RAGAS, judged by a local Qwen3-4B)

| Metric | Score |
|---|---|
| Context recall | **0.86** |
| Answer correctness | 0.69 |
| Faithfulness | 0.67 |
| False refusals | 2.4% |

### Training and serving

| | |
|---|---|
| Dataset | 7,974 examples (6,971 train / 637 val / 366 test): 3,786 rule-based Q&A pairs and 1,740 assisted with Claude (AI assistant), all checked by the dataset rules |
| v9 run | 1,600 training examples, 1 epoch, QLoRA (4-bit, LoRA r=8), ~6 h |
| Hardware | NVIDIA GTX 1650, **4 GB**: 3.29 GB peak, best eval loss 0.188 |
| Model in Ollama | GGUF Q8_0, ~2.6 GB |
| Knowledge | 23,540 Darija Wikipedia articles → 55,535 passages |
| Answer time | 3–15 s on a laptop (the first answer after start ~50 s while the model loads) |

## Repository

```
rag/
  darija_rag.py        the agent: chunks, retrieval (vector search + filters), answer, chat with follow-ups
  darija_text.py       Darija text helpers (normalization, question types)
  build_index.py       embeds every passage with bge-m3 into Qdrant (run once)
  data/                the Darija Wikipedia articles (one JSON per line)
backend/               FastAPI: /api/chat, /api/chat/stream (token streaming), sessions, Docker, tests
finetune/
  train.py             LoRA fine-tuning on a 4 GB GPU
  evaluate.py          the scores above (base vs. fine-tuned, same questions)
  export_gguf.py       merge LoRA + convert to GGUF for Ollama
  adapter/             the v9 LoRA adapter (40 MB)
  Modelfile            Ollama model definition
```

## Run it

Needs [Ollama](https://ollama.com), [Docker](https://www.docker.com) and Python 3.12.

```bash
# 1. models: the embedding model, and the fine-tuned answer model built from the adapter
ollama pull bge-m3
pip install -r finetune/requirements.txt
python finetune/export_gguf.py                       # merge + convert (CPU, ~6 GB RAM)
cd finetune && ollama create atlas-chat-2b-darija:v9 -f Modelfile && cd ..

# 2. the vector index
docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
pip install -r rag/requirements.txt
cd rag && python build_index.py && cd ..             # once, ~1 h on a small GPU

# 3. the API (http://127.0.0.1:8000/docs)
cd backend && docker compose up -d --build           # or: pip install -r requirements.txt && python run.py
```

Quick test in the terminal: `cd rag && python darija_rag.py`, then ask «شكون هو ابن بطوطة؟» ("Who is Ibn Battuta?").

```bash
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
     -d '{"question": "شكون هو يوسف بن تاشفين؟"}'      # "Who is Yusuf ibn Tashfin?"
```

Tests: `cd backend && pip install -r requirements-dev.txt && python -m pytest` (no GPU needed; set `DARRAG_INTEGRATION=1` to also test the real agent).

## Resources

- **Base model:** [Atlas-Chat-2B](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-2B) by MBZUAI-Paris (built on Gemma 2: the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) apply to the fine-tuned model)
- **Knowledge:** [Moroccan Darija Wikipedia](https://ary.wikipedia.org) (dump of 2026-11-01), text under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Embeddings:** [bge-m3](https://huggingface.co/BAAI/bge-m3) (BAAI) · **Vector database:** [Qdrant](https://qdrant.tech)
- **Fine-tuning:** Hugging Face Transformers, PEFT, TRL, bitsandbytes · **Evaluation:** [RAGAS](https://docs.ragas.io), Qwen3-4B as a local judge
- **Serving:** Ollama, llama.cpp, FastAPI, Docker
