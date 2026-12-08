"""Builds the Qdrant collection the agent searches: python build_index.py   (~1 h on a GTX 1650, safe to re-run)

Every chunk of darija_rag.chunks is embedded with bge-m3 (Ollama) and stored with its title, places, kinds and years.
Chunks already stored with the same text are skipped, so a second run only adds what is missing.
"""
import time
from itertools import islice

from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from darija_rag import COLLECTION_NAME, EMBED_CTX, EMBED_MODEL, OLLAMA_URL, QDRANT_URL, chunks

BATCH_SIZE = 32          # small batches: Ollama opens one connection per text
PAYLOAD_KEYS = ("record_id", "title", "chunk_index", "places", "kinds", "years", "text")

embed_model = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL, num_gpu=-1, num_ctx=EMBED_CTX, keep_alive=600)
qdrant = QdrantClient(url=QDRANT_URL, timeout=120)


def create_collection():
    """float16 vectors on disk + an int8 copy in RAM (searched first, then rescored), HNSW index, payload indexes."""
    if qdrant.collection_exists(COLLECTION_NAME):
        return
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=len(embed_model.embed_query("test")), distance=models.Distance.COSINE,
                                           datatype=models.Datatype.FLOAT16, on_disk=True),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200, full_scan_threshold=1000),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000),
        quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
        on_disk_payload=True,
    )
    # payload indexes used by the filters of retr(): article, place, type, year, title, lead chunk, words
    for field, schema in (("record_id", models.PayloadSchemaType.INTEGER), ("places", models.PayloadSchemaType.KEYWORD),
                          ("kinds", models.PayloadSchemaType.KEYWORD), ("years", models.PayloadSchemaType.INTEGER),
                          ("title", models.PayloadSchemaType.KEYWORD), ("chunk_index", models.PayloadSchemaType.INTEGER)):
        qdrant.create_payload_index(COLLECTION_NAME, field, schema)
    qdrant.create_payload_index(COLLECTION_NAME, "text", models.TextIndexParams(
        type="text", tokenizer=models.TokenizerType.MULTILINGUAL, lowercase=True))


def embed_with_retry(texts, retries=5):
    """Ollama's runner sometimes refuses a connection for a moment: wait and retry."""
    for attempt in range(1, retries + 1):
        try:
            return embed_model.embed_documents(texts)
        except (ResponseError, ConnectionError):
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def batched(items, n):
    it = iter(items)
    while batch := list(islice(it, n)):
        yield batch


if __name__ == "__main__":
    create_collection()
    for batch in tqdm(list(batched(chunks, BATCH_SIZE)), desc="Embedding chunks"):
        stored = qdrant.retrieve(COLLECTION_NAME, [c["id"] for c in batch], with_payload=["text"], with_vectors=False)
        stored_text = {p.id: (p.payload or {}).get("text") for p in stored}
        pending = [c for c in batch if stored_text.get(c["id"]) != c["text"]]     # new or changed chunks only
        if pending:
            vectors = embed_with_retry([c["text"] for c in pending])
            qdrant.upsert(COLLECTION_NAME, wait=True, points=[
                models.PointStruct(id=c["id"], vector=v, payload={k: c[k] for k in PAYLOAD_KEYS})
                for c, v in zip(pending, vectors, strict=True)])
    info = qdrant.get_collection(COLLECTION_NAME)
    print(f"{COLLECTION_NAME}: {info.points_count} points, status {info.status}")
