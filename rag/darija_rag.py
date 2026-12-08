"""Qissat lmaghreb: the Darija RAG agent (Moroccan history questions answered from Darija Wikipedia).

ask(question) -> answer in Darija, from the passages found in Qdrant, or a refusal when they don't hold it.
Needs: Ollama (answer model + bge-m3) and a Qdrant collection built with build_index.py.
Settings come from environment variables: OLLAMA_URL, QDRANT_URL, ANSWER_MODEL, DATASET_PATH.
"""
import json
import math
import os
import re
import statistics
import time
from collections import Counter, deque
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import requests
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient, models

from darija_text import classify_question, definition_subject, normalize, strip_markup, title_variants

# ---------------------------------------------------------------- settings
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
EMBED_MODEL = "bge-m3"
CHAT_MODEL_Answer = os.environ.get("ANSWER_MODEL", "atlas-chat-2b-darija:v9")   # the fine-tuned model (see finetune/)
DATASET_PATH = os.environ.get("DATASET_PATH", str(Path(__file__).parent / "data" / "moroccan_darija_wikipedia_text.jsonl"))
COLLECTION_NAME = "darija_chunks_f16"
EMBED_CTX = 256      # tokens of each chunk given to bge-m3

# ---------------------------------------------------------------- data: one Wikipedia article per line
with open(DATASET_PATH, encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

# ---------------------------------------------------------------- chunks

CHUNK_SIZE = 600  # Characters in the body, before adding the title
CHUNK_OVERLAP = 80
CHUNK_SEPARATORS = ("\n\n", "\n", ".", "؟", "!", "،", " ", "")


def merge_pieces(pieces):
    """Pack complete pieces and retain up to CHUNK_OVERLAP characters at a boundary."""
    window = deque()
    length = 0
    for piece in pieces:
        if length + len(piece) > CHUNK_SIZE:
            chunk = "".join(window).strip()
            if chunk:
                yield chunk
            while window and (length > CHUNK_OVERLAP or length + len(piece) > CHUNK_SIZE):
                length -= len(window.popleft())
        window.append(piece)
        length += len(piece)
    chunk = "".join(window).strip()
    if chunk:
        yield chunk


def split_body(text, separators=CHUNK_SEPARATORS):
    """Keep the existing chunk boundaries and IDs without importing model libraries."""
    index, separator = next((i, sep) for i, sep in enumerate(separators) if sep in text)
    if not separator:
        return list(merge_pieces(text))

    offsets = [0, *(match.start() for match in re.finditer(re.escape(separator), text)), len(text)]
    chunks, pending = [], []
    for begin, end in pairwise(offsets):
        if begin == end:
            continue
        piece = text[begin:end]
        if len(piece) < CHUNK_SIZE:
            pending.append(piece)
        else:
            chunks.extend(merge_pieces(pending))
            pending.clear()
            chunks.extend(split_body(piece, separators[index + 1:]))
    chunks.extend(merge_pieces(pending))
    return chunks


def clean_text(text):
    """Remove wiki leftovers (sources and category lines) and extra spaces."""
    text = re.split(r"\s*(?:مصادر\s+)?تصنيف:", text)[0]   # cut from the categories to the end
    text = strip_markup(text)  # drop "تصغير|يسار|250 px|<P ...>" image markup
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# read metadata from the 'تصنيف:' lines BEFORE clean_text removes them.
def extract_categories(raw_text):  # shared by places and kinds
    return [c.strip() for c in re.findall(r"تصنيف:\s*(.+?)(?=\s*تصنيف:|\n|$)", raw_text)]


PLACE_RE = re.compile(r"((?:إقليم|جهة|عمالة)\s+.+)$")   # "إقليم طانطان", "جهة ݣلميم واد نون"


def extract_places(raw_text):
    """Return the sorted region/province names found in a raw record's categories."""
    places = set()
    for cat in extract_categories(raw_text):
        m = PLACE_RE.search(cat)
        if m:
            places.add(m.group(1).strip())
    return sorted(places)


# article type. Key = type label, value = category text that marks it.
# Built from the most frequent categories in the dataset; an article can have several types.
KIND_RULES = {
    "جماعة قروية": ["جماعة قروية"],
    "جماعة حضرية": ["جماعة حضرية", "بلدية"],
    "مدينة": ["مدون د", "مدينة"],
    "بلاصة": ["بلايص مسكونين"],
    "إقليم": ["أقاليم"],
    "شخص": ["بيوغرافيا", "ناس تزادو", "ناس حيين", "ناس توفاو", "سياسي", "مغني"],
    "نهار": ["نهارات د لعام"],
    "بلاد": ["بلدان د", "دولة"],
    "رياضة": ["فراقي", "بوطولا", "كورة"],
    "علوم": ["عنصر كيماوي", "شيمي", "لفيزيك", "لبيولوجيا", "رياضيات"],
    "لغة": ["لوغات", "لغة"],
    "تاريخ": ["تاريخ"],
}


def extract_kinds(raw_text):
    """Return the sorted article types whose category text appears in the record."""
    cats = extract_categories(raw_text)
    return sorted({k for c in cats for k, pats in KIND_RULES.items() if any(p in c for p in pats)})


# 4-digit years 1000-2029. Skips decimals (2014,5), percentages and
# population counts ("1250 واحد"), but keeps a year at the end of a sentence ("2014.").
YEAR_RE = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-2][0-9])(?!\d|%|[,.]\d)(?!\s*واحد)")


def extract_years(text):
    return sorted({int(y) for y in YEAR_RE.findall(text)})


def chunk_record(record_idx, record):
    """Split one record into chunks, with the title at the start of each chunk."""
    places = extract_places(record.get("text", ""))   # from the raw text, before cleaning
    kinds = extract_kinds(record.get("text", ""))     # article type(s), before cleaning
    text = clean_text(record.get("text", ""))
    if not text:
        return []
    title, _, body = text.partition("\n")    # the first line of each record is the title
    pieces = split_body(body) if body.strip() else [title]
    return [
        {
            "id": record_idx * 1000 + chunk_idx,   # stable ID, so resume works
            "record_id": record_idx + 1,           # article number (matches the eval dataset)
            "title": title,
            "chunk_index": chunk_idx,
            "places": places,                      # province/region filter (per article)
            "kinds": kinds,                        # article-type filter (per article)
            "years": extract_years(f"{title} {piece}"),   # years in THIS chunk (title included)
            "text": f"{title}\n{piece}",           # the title gives every chunk its subject
        }
        for chunk_idx, piece in enumerate(pieces)
    ]


# Index only the first N records. Set to None to index all 23,540.
# Raising it later and re-running only embeds the new chunks.
INDEX_LIMIT = None
source = records[:INDEX_LIMIT] if INDEX_LIMIT else records
chunks = [c for i, r in enumerate(source) for c in chunk_record(i, r)]

# all known place names, longest first, used by detect_places() in retr()
ALL_PLACES = sorted({p for c in chunks for p in c["places"]}, key=len, reverse=True)

# Check the result before embedding (~0.5 s per chunk).
kind_counts = Counter(k for c in chunks if c["chunk_index"] == 0 for k in c["kinds"])


# ---------------------------------------------------------------- services (read-only: build_index.py writes the collection)
# questions are embedded on the CPU, so the answer model keeps the GPU
query_embed_model = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL, num_gpu=0, num_ctx=EMBED_CTX, keep_alive=1800)
qdrant = QdrantClient(url=QDRANT_URL, timeout=60)


# ---------------------------------------------------------------- retrieval
# hnsw_ef = how many candidates HNSW explores per search: higher = better recall, slower.
HNSW_EF = 128
# searches use the int8 copy (hot), fetch OVERSAMPLING x more candidates, then
# rescore them with the full float16 vectors (cold), so accuracy stays ~the same as float32.
QUANT_OVERSAMPLING = 2.0  # raise to 3.0 if evaluation scores drop
# was 0.45. bge-m3 gives Darija questions low cosine scores: the right article often scores
# 0.33-0.45 (e.g. "فين تنفى محمد الخامس" -> its article at 0.343), so 0.45 returned NO context and the
MIN_SCORE = 0.30
# detected filters are kept only if their best match scores at most this much below
# the best unfiltered match. Protects against wrong detections (e.g. "عين مديونة" -> إقليم مديونة).
AUTO_FILTER_MARGIN = 0.05
# TITLE MENTIONS. An article whose title is named in the question ("السعديين", "السويسي",
# "وليلي") gets its first chunk added with this score bonus. The vector search alone often misses them
MENTION_BOOST = 0.08
MENTION_MAX_SHARE = 0.01  # one-word titles found in more than 1% of chunks (e.g. "لمغريب") are too common to count

# question words that point to an article type (checked against the question text).
# Only clear words are listed, so normal questions are not narrowed by mistake.
KIND_HINTS = {
    "جماعة قروية": ["قروية", "جماعات قروية"],
    "جماعة حضرية": ["حضرية", "بلدية"],
    "مدينة": ["مدينة", "لمدينة", "مدن"],
    "شخص": ["تزاد", "توفى", "توفا", "بيوغرافيا"],
    "بلاد": ["بلاد", "دولة", "بلدان"],
    "رياضة": ["فريق", "فرقة", "بطولة", "كورة"],
    "علوم": ["عنصر كيماوي", "كيمياء", "فيزيك"],
    "لغة": ["لغة", "لوغة", "لهجة"],
}


def detect_places(question):  # returns a LIST of places
    """Return every known place whose name (without 'إقليم'/'جهة'/'عمالة') is a word in the question."""
    found = []
    for place in ALL_PLACES:  # longest names first
        name = place.split(maxsplit=1)[1]  # "إقليم طانطان" -> "طانطان"
        # whole word only, allowing a Darija prefix (ف/ل/ب/و): "فطانطان", "لطانطان"
        if re.search(rf"(?:^|\s)[فلبو]?{re.escape(name)}(?=$|\s|[؟?.,،!])", question):
            found.append(place)
    return found


def detect_kinds(question):
    """Return the article types hinted at by words in the question."""
    return [kind for kind, words in KIND_HINTS.items() if any(w in question for w in words)]


def detect_years(question):
    """Return (year_from, year_to) from years or a century ('القرن 19') in the question, else (None, None)."""
    century = re.search(r"(?:ال|ل)?قرن\s*(\d{1,2})", question)
    if century:  # القرن 19 -> 1800..1899
        n = int(century.group(1))
        return (n - 1) * 100, n * 100 - 1
    years = [int(y) for y in YEAR_RE.findall(question)]  # same pattern as the chunks
    return (min(years), max(years)) if years else (None, None)


def build_filter(places=None, kinds=None, year_from=None, year_to=None,  # places/kinds lists, years
                 title=None, keyword=None, record_id=None, lead_only=False):
    """Combine optional payload conditions into one Qdrant filter (all must match)."""
    must = []
    if places:  # chunk is in ANY of these provinces/regions, OR is the article named after one
        names = [p.split(maxsplit=1)[1] for p in places]  # "عمالة فاس" -> "فاس" (keeps the city article itself)
        must.append(models.Filter(should=[  # should = at least one must match
            models.FieldCondition(key="places", match=models.MatchAny(any=list(places))),
            models.FieldCondition(key="title", match=models.MatchAny(any=names)),
        ]))
    if kinds:  # article has ANY of these types
        must.append(models.FieldCondition(key="kinds", match=models.MatchAny(any=list(kinds))))
    if year_from is not None or year_to is not None:  # chunk mentions a year in the range
        must.append(models.FieldCondition(key="years", range=models.Range(gte=year_from, lte=year_to)))
    if title:  # only this article
        must.append(models.FieldCondition(key="title", match=models.MatchValue(value=title)))
    if keyword:  # chunk text must contain this word
        must.append(models.FieldCondition(key="text", match=models.MatchText(text=keyword)))
    if record_id:  # only this article number
        must.append(models.FieldCondition(key="record_id", match=models.MatchValue(value=record_id)))
    if lead_only:  # only the first chunk of each article
        must.append(models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)))
    return models.Filter(must=must) if must else None


# TITLE RULE ------------------------------------------------------------------
# "عطيني معلومات على X" / "شكون هو X" / "شنو هي X": if an article is titled exactly X,
TITLE_FIRST = True  # False = old behaviour
TITLE_INDEX = {}  # normalized title -> exact title
for _c in chunks:  # same chunks as the index
    if _c["chunk_index"] == 0:
        TITLE_INDEX.setdefault(normalize(_c["title"]), _c["title"])


def find_title(question):
    """Exact article title for an 'info about X' question, or None."""
    # also the X of "واش X كاينة ف ...؟" (classify_question gives it as the subject)
    subject = definition_subject(question) or classify_question(question)["subject"]
    if not subject:
        return None
    return next((TITLE_INDEX[v] for v in title_variants(subject) if v in TITLE_INDEX), None)
# ---- END TITLE RULE --------------------------------------------------------------------


# TITLE MENTIONS ----------------------------------------------------------------
# BASE_TITLES: normalized title WITHOUT its "(...)" part -> exact titles. "وليلي" -> ["وليلي (مدينة قديمة)",
BASE_TITLES = {}
for _c in chunks:
    if _c["chunk_index"] == 0:
        _base = normalize(re.sub(r"\s*\(.*?\)\s*", " ", _c["title"]))
        if len(_base) >= 3 and _c["title"] not in BASE_TITLES.setdefault(_base, []):
            BASE_TITLES[_base].append(_c["title"])
# how many chunks contain each word -> one-word titles that are everyday words ("لمغريب", "تاريخ") are skipped
_WORD_CHUNKS = Counter(w for _c in chunks for w in set(normalize(_c["text"]).split()))
_COMMON = MENTION_MAX_SHARE * len(chunks)
_RARE = 0.002 * len(chunks)
# names of 2-3 words also match titles that START with them, if at most 3 do:
# "محمد الخامس" -> "محمد الخامس بن يوسف" (but not "مطار محمد الخامس", which does not start with it).
TITLE_PREFIXES = {}  # first 2 / 3 title words -> titles
for _base, _titles in BASE_TITLES.items():
    _w = _base.split()
    for _n in (2, 3):
        if len(_w) > _n:
            TITLE_PREFIXES.setdefault(" ".join(_w[:_n]), []).extend(_titles)   # a word inside a longer title must be really rare (<= 0.2% of chunks)
# a rare word INSIDE a longer title also counts: "العلويين" -> "سلالة لعلويين لفيلاليين لحاكمة".
# Only words that appear in at most 3 titles, so "محمد" (hundreds of titles) does not match.
TITLE_WORDS = {}  # word -> titles that contain it
for _titles in BASE_TITLES.values():
    for _t in _titles:
        for _w in set(normalize(_t).split()):
            if len(_w) >= 4 and _t not in TITLE_WORDS.setdefault(_w, []):
                TITLE_WORDS[_w].append(_t)
Q_WORD_SET = {normalize(w) for w in ("شكون شنو شنا أشنو اشنو فاش فوقاش إمتى امتى فين منين علاش كيفاش شحال واش "
                                     "أشمن اشمن هو هي هوما ديال اللي لي على ف من عطيني معلومات").split()}


def mentioned_titles(question, max_titles=3):
    """Exact titles of articles named in the question, longest names first (3, 2, then 1 word)."""
    words = [w for w in normalize(question).split()]
    found, used = [], set()
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            if used & set(range(i, i + n)):
                continue  # part of a longer name already found
            gram = words[i:i + n]
            if n == 1 and (gram[0] in Q_WORD_SET or len(gram[0]) < 3):
                continue
            phrase = " ".join(gram)
            # Darija prefixes (the article al-/l- and the prepositions f-, l-, b-, w- glued to the word): "السعديين" -> "سعديين", "لمرينيين" -> "المرينيين", "فمراكش" -> "مراكش"
            for v in dict.fromkeys([phrase, *title_variants(phrase), *title_variants(re.sub(r"^[فبو](?=\S{3})", "", phrase))]):
                titles = BASE_TITLES.get(v)
                if (not titles and n == 1 and len(TITLE_WORDS.get(v, [])) <= 3  # word inside a title
                        and len(gram[0]) >= 4 and _WORD_CHUNKS[v] <= _RARE):  # stricter: "العاصمة" or "ربح" must not count
                    titles = TITLE_WORDS.get(v)
                if not titles and n > 1 and 0 < len(TITLE_PREFIXES.get(v, [])) <= 3:  # start of a longer title
                    titles = TITLE_PREFIXES[v]
                if titles and (n > 1 or _WORD_CHUNKS[v] <= _COMMON):
                    found.append(titles)
                    used |= set(range(i, i + n))
                    break
    return found[:max_titles]
# ---- END TITLE MENTIONS --------------------------------------------------------------------


# LEXICAL CHUNK PICK -----------------------------------------------------------------
# Vector search finds the right ARTICLE well (hit rate 0.96) but inside a long article it often picks the
LEXICAL_PICK = "add"
# put the passage that contains the question's rare words best FIRST in the context (a 2B model
# reads the start of the context most carefully). Not for definition questions: there the title rule keeps
LEXICAL_FIRST = False
CHUNKS_BY_ARTICLE = {}  # record_id -> its chunk texts, in order
for _c in chunks:
    CHUNKS_BY_ARTICLE.setdefault(_c["record_id"], []).append(_c["text"])
PREFIX_RE = re.compile(r"^(?:و|ف|ب|ك)?(?:ال|لل|ل)?(?=\S{3})")   # Darija/Arabic prefixes: و ف ب ك + ال/ل


def stems(text):
    """Normalized words without their prefixes: "والمرابطين" -> "مرابطين"."""
    return [PREFIX_RE.sub("", w) for w in normalize(text).split()]


_STEM_CHUNKS = Counter(s for _c in chunks for s in set(stems(_c["text"])))   # document frequency
_STOP_STEMS = {PREFIX_RE.sub("", w) for w in Q_WORD_SET} | {"كان", "كانت", "كانو", "واحد", "بزاف", "حتى", "مع", "بين"}


def lexical_score(question_stems, text):
    """Sum of IDF of the question stems found in the text (a word matches if it starts with the stem minus
    up to 2 final letters, min 3 letters: "بايعات" matches "بايعاتو", "تسجل" matches "تسجلات")."""
    text_stems = set(stems(text))
    score = 0.0
    for s in question_stems:
        head = s[:max(3, len(s) - 2)]
        if any(t.startswith(head) for t in text_stems):
            score += math.log(len(chunks) / (1 + _STEM_CHUNKS.get(s, 0)))
    return score
# ---- END LEXICAL CHUNK PICK ---------------------------------------------------------------------


# in-memory cache of question embeddings. Asking the same question again
# (re-running examples or the evaluation) reuses the vector instead of calling Ollama.
@lru_cache(maxsize=1024)
def embed_question(question):
    return tuple(query_embed_model.embed_query(question))  # CPU model (cell 8), keeps the GPU for the answer model


# RERANKING ------------------------------------------------------------------
# Qdrant finds candidates by vector similarity (fast but rough). A reranker (cross-encoder)
RERANK_ENABLED = False
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"   # multilingual (incl. Arabic), pairs with bge-m3
RERANK_CANDIDATES = 5  # articles fetched before reranking (was 15; fewer = faster on CPU)
RERANK_MAX_LEN = 256  # question + chunk tokens (was 512; 256 is ~2x faster on CPU)
RERANK_BATCH = 8  # pairs scored at once (CPU memory)
RERANK_MIN_SCORE = None  # e.g. 0.1 = drop chunks the reranker finds irrelevant (0..1)

_reranker = None  # (tokenizer, model) once loaded, False if loading failed


def get_reranker():  # load once, on first use
    global _reranker
    if _reranker is None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
            # float32 again (was bfloat16). This CPU (Ryzen 5 4650G, Zen 2) has no bfloat16
            # instructions: 10 pairs took 76.8 s in bfloat16 vs 12.5 s in float32. float32 needs ~2.3 GB RAM.
            model = AutoModelForSequenceClassification.from_pretrained(
                RERANK_MODEL, torch_dtype=torch.float32, low_cpu_mem_usage=True,
            ).eval()
            _reranker = (tok, model)
        except Exception as e:  # no disk/internet/package -> no rerank
            print(f"Reranker not available ({type(e).__name__}: {e}). Using vector order.")
            _reranker = False
    return _reranker or None


def rerank_scores(question, texts):  # one score (0..1) per chunk
    import torch
    tok, model = get_reranker()
    scores = []
    for i in range(0, len(texts), RERANK_BATCH):
        batch = texts[i:i + RERANK_BATCH]
        enc = tok([question] * len(batch), batch, padding=True, truncation=True,
                  max_length=RERANK_MAX_LEN, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**enc).logits.view(-1).float()  # .float() back from bfloat16
            scores += torch.sigmoid(logits).tolist()  # sigmoid -> 0..1, higher = more relevant
    return scores
# ---- END RERANKING ---------------------------------------------------------------------


def retr(
    question, limit=5, per_article=2, auto_filters=True, min_score=None,
    rerank=RERANK_ENABLED, candidates=RERANK_CANDIDATES, include_record_ids=False,
    title_first=TITLE_FIRST, **filters,
):  # rerank, candidates, title_first
    """Return the best chunks from `limit` different articles (at most `per_article` each).

    filters: places=[...], kinds=[...], year_from=, year_to=, title=, keyword=, record_id=, lead_only=
    auto_filters: detect places, article types and years from the question. Filters you
                  pass yourself always apply. Detected filters are used only when their best
                  match is within AUTO_FILTER_MARGIN of the best match without them.
    rerank:       fetch `candidates` articles, rerank their chunks with the cross-encoder,
                  keep the best `limit` articles. rerank=False = plain vector order (old behaviour).
    title_first:  for 'info about X' questions, put the lead chunk of the article titled X first.
    """
    auto = {}  # what was detected automatically
    # in a yes/no question ("واش X كاينة ف إقليم P؟") the place and year are CLAIMS to
    # check, not search filters: filtering on P would hide X's own article when the claim is false.
    claim = classify_question(question)["type"] == "yes_no"
    if auto_filters:
        if "places" not in filters and not claim and (p := detect_places(question)):
            auto["places"] = p
        if "kinds" not in filters and (k := detect_kinds(question)):
            auto["kinds"] = k
        if "year_from" not in filters and "year_to" not in filters and not claim:
            y_from, y_to = detect_years(question)
            if y_from is not None:
                auto["year_from"], auto["year_to"] = y_from, y_to

    if limit < 1 or per_article < 1:
        return []
    if min_score is None:
        min_score = MIN_SCORE
    query_vector = list(embed_question(question))
    use_rerank = rerank and get_reranker() is not None
    n_articles = max(limit, candidates) if use_rerank else limit  # wider net for the reranker

    def search(payload_filters, no_threshold=False):  # no_threshold for the title lookup
        res = qdrant.query_points_groups(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            group_by="record_id",       # group chunks by their article
            limit=n_articles,  # number of different articles (more when reranking)
            group_size=per_article,  # best chunks per article
            query_filter=build_filter(**payload_filters),  # payload filter (None = no filter)
            score_threshold=None if no_threshold else min_score,  # drop weak matches
            with_payload=True,
            search_params=models.SearchParams(
                hnsw_ef=HNSW_EF,
                quantization=models.QuantizationSearchParams(
                    rescore=True,  # re-check top candidates with float16 vectors
                    oversampling=QUANT_OVERSAMPLING,  # int8 search fetches 2x candidates first
                ),
            ),
        )
        # also return each chunk's score, so results of several searches can be merged
        return [(group.id, hit.payload["text"], hit.score) for group in res.groups for hit in group.hits]

    # MERGE instead of REPLACE. Before, when detected filters were accepted, their results
    # REPLACED the plain search: "فوقاش دخلو السعديين لمراكش" -> filter on Marrakech -> only the article
    scored = {}  # (article, text) -> best score

    def add(hits, bonus=0.0):
        for rid, text, score in hits:
            scored[(rid, text)] = max(scored.get((rid, text), -1.0), score + bonus)

    add(search(filters))  # your own filters only
    if auto:  # detected filters = bonus, not a hard cut
        add(search({**filters, **auto}), AUTO_FILTER_MARGIN)
    if "title" not in filters:                               # articles named in the question
        for titles in mentioned_titles(question):
            mention_filter = models.Filter(must=[
                models.FieldCondition(key="title", match=models.MatchAny(any=titles)),
                models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)),
            ])
            res = qdrant.query_points_groups(COLLECTION_NAME, query=query_vector, group_by="record_id",
                                             limit=1, group_size=1, query_filter=mention_filter, with_payload=True)
            add([(g.id, h.payload["text"], h.score) for g in res.groups for h in g.hits], MENTION_BOOST)
    ranked_hits = sorted(scored.items(), key=lambda kv: -kv[1])
    docs = [key for key, _ in ranked_hits]  # (article id, text), best first

    if use_rerank and docs:  # reorder chunks by reranker score
        scores = rerank_scores(question, [text for _, text in docs])
        ranked = sorted(zip(scores, docs), key=lambda x: -x[0])
        if RERANK_MIN_SCORE is not None:  # optional relevance cut
            ranked = [(sc, d) for sc, d in ranked if sc >= RERANK_MIN_SCORE]
        docs = [d for _, d in ranked]

    # title rule. Runs after reranking so the definition chunk stays first.
    lead_title = find_title(question) if title_first and "title" not in filters else None
    if lead_title:
        lead_docs = [(rid, text) for rid, text, _ in search({"title": lead_title, "lead_only": True}, no_threshold=True)]
        docs = lead_docs[:1] + [d for d in docs if d not in lead_docs[:1]]

    # keep chunks from the first `limit` articles (in the new order)
    kept_articles, out = [], []
    per_article_count = Counter()  # merged searches can bring >2 chunks per article
    for rid, text in docs:
        if rid not in kept_articles:
            if len(kept_articles) == limit:
                continue
            kept_articles.append(rid)
        if per_article_count[rid] >= per_article:
            continue
        per_article_count[rid] += 1
        out.append((rid, text))

    # lexical chunk pick (see LEXICAL_PICK above)
    q_stems = {s for s in stems(question) if len(s) >= 3 and s not in _STOP_STEMS}
    if LEXICAL_PICK:
        for rid in kept_articles:
            have = [t for r, t in out if r == rid]
            best = max(CHUNKS_BY_ARTICLE.get(rid, []), key=lambda t: lexical_score(q_stems, t), default=None)
            if best is None or best in have:
                continue
            if lexical_score(q_stems, best) <= max(lexical_score(q_stems, t) for t in have):
                continue  # no better coverage than what we have
            pos = max(i for i, (r, _) in enumerate(out) if r == rid)  # the article's last chunk
            if LEXICAL_PICK == "replace" and len(have) >= 2:
                out[pos] = (rid, best)
            else:
                out.insert(pos + 1, (rid, best))
    # best-covering passage first (see LEXICAL_FIRST above)
    if LEXICAL_FIRST and len(out) > 1 and classify_question(question)["type"] != "definition":
        lex = [lexical_score(q_stems, text) for _, text in out]
        best_i = max(range(len(out)), key=lex.__getitem__)
        if lex[best_i] > lex[0]:
            out.insert(0, out.pop(best_i))
    return out if include_record_ids else [text for _, text in out]


# usage examples (ask() keeps calling retr(question) unchanged)
# retr("شحال ديال السكان ف جماعات إقليم طانطان؟")                    # auto: places=[إقليم طانطان]


# ---------------------------------------------------------------- answer
NO_CONTEXT_ANSWER = "ما لقيتش سياق مناسب فالداتا."

# QUESTION TYPES ----------------------------------------------------------------
# classify_question() (darija_text.py) finds the type; ask() then (1) searches in the way that type
TYPE_INSTRUCTIONS = {
    "yes_no": "سؤال ديال إيه/لا: بدا الجواب بـ «إيه» ولا «لا». قارن داكشي اللي فالسؤال مع السياق؛ "
              "إلا السياق كيقول شي حاجة خرا، جاوب بـ «لا» وعطي المعلومة الصحيحة من السياق.",
    "choice": "السؤال كيقارن بين «{a}» و «{b}»: عطي المعلومة ديال كل واحد فيهم من السياق بوحدو، "
              "ومن بعد قول شكون فيهم هو الجواب.",
    "definition": "السؤال كيطلب تعريف: بدا بجملة كتعرّف الموضوع من المقال ديالو بالضبط، "
                  "وما تخلطش مع مقالات على ناس ولا حوايج عندهم سمية قريبة.",
    "when": "جاوب بالتاريخ ولا العام كيف ما جا فالسياق.",
    "how_many": "جاوب بالعدد كيف ما جا فالسياق (مع العام ديال الإحصاء إلا كان).",
    "where": "جاوب بالبلاصة (المدينة، الإقليم، الجهة) كيف ما جات فالسياق.",
    "who": "جاوب بسمية الشخص من السياق.",
    "why": "عطي السبب كيف ما جا فالسياق.",
    "how": "شرح الطريقة ولا المراحل كيف ما جات فالسياق.",
}


def type_block(question, parts):
    """System-prompt lines that tell the model how to answer each part, by question type."""
    info = classify_question(question)
    if info["type"] == "choice":
        a, b = info["options"]
        lines = [TYPE_INSTRUCTIONS["choice"].format(a=a, b=b)]
    else:
        lines = []
        for i, part in enumerate(parts, 1):
            for t in classify_question(part)["types"]:
                if t in TYPE_INSTRUCTIONS:
                    lines.append((f"({i}) " if len(parts) > 1 else "") + TYPE_INSTRUCTIONS[t])
    return ("\nتعليمات حسب نوع السؤال:\n" + "\n".join(lines)) if lines else ""
CHAT_RETRIES = 3  # attempts per Ollama answer
# how many articles go into the context (was fixed in the code: 5 / 3). Fewer articles = shorter
# prompt = faster answer (prompt reading is ~85% of the answer time) and less text for the 2B model to sort.
ARTICLES_SINGLE = 5  # one-part question
ARTICLES_MULTI = 3  # per part of a multi-part or comparison question


# split multi-part questions on ؟/? and on "و" + Darija question word,
# so each part gets its own search (own vector + own auto-filters).
Q_WORDS = r"(?:شكون|شنو|شنا|أشنو|اشنو|فاش|إمتى|امتى|فين|منين|علاش|كيفاش|شحال|واش|أشمن|اشمن)"
SPLIT_RE = re.compile(rf"\s*[؟?]+\s*|\s+و\s*(?={Q_WORDS}(?:\s|$))")


LATIN_SHORT_QUESTIONS = {"fin", "fayn", "kifach", "3lach", "fach", "chkoun", "chno", "ch7al", "wach", "imta", "mnin"}


def is_short_question(part):
    return bool(re.fullmatch(Q_WORDS, part) or part.casefold() in LATIN_SHORT_QUESTIONS)


def split_question(question, max_parts=3):
    """'شكون هو محمد الخامس و فاش تزادت فاس؟' -> ['شكون هو محمد الخامس', 'فاش تزادت فاس']"""
    parts = [p.strip(" ،,.") for p in SPLIT_RE.split(question)]
    parts = [re.sub(rf"^و\s*(?={Q_WORDS})", "", p) for p in parts]          # "وفين" -> "فين"
    parts = [p for p in parts if len(p.split()) >= 2 or is_short_question(p)]
    return parts[:max_parts] or [question]


# FOCUSED RETRY. The judge's lowest scores were refusals although the answer WAS in the context:
# "فاش تسجل آيت بن حدو فالتراث العالمي؟" -> the 1987 passage came first, but next to look-alike articles (the
FOCUS_RETRY = True
FOCUS_CHUNKS = 2  # passages in the retry (one-part question; +1 per extra part)
# retry only when the best vector match is strong, i.e. the question's subject clearly exists in the
# corpus. Without this gate the model "answered" a made-up battle (سهل أزغار, top score 0.42) with a passage on
FOCUS_MIN_SCORE = 0.52
REFUSAL_RE = re.compile(r"ما كايناش فالداتا|ما لقيتش|ما كايناش فالسياق|ما كاينش فالسياق|ما عنديش (?:هاد )?(?:ال)?معلوم")


def post_chat(payload):  # was inline in ask()
    """Send one chat request to Ollama, retrying when its runner fails to start."""
    # retry when Ollama's runner fails to start (seen once: "CUDA error: shared
    # object initialization failed" -> HTTP 500). The next load usually works.
    for attempt in range(1, CHAT_RETRIES + 1):
        response = requests.post(f"{OLLAMA_URL.rstrip('/')}/api/chat", json=payload, timeout=300)
        if response.status_code < 500 or attempt == CHAT_RETRIES:
            break
        print(f"Ollama error {response.status_code}; retrying in {10 * attempt}s [{attempt}/{CHAT_RETRIES}]")
        time.sleep(10 * attempt)
    response.raise_for_status()
    return response.json()["message"]["content"]


def top_score(question):
    """Score of the best chunk for the question (plain vector search, no bonus or filter)."""
    res = qdrant.query_points(COLLECTION_NAME, query=list(embed_question(question)), limit=1)
    return res.points[0].score if res.points else 0.0


def focus_docs(question, docs, n):
    """The top passage + the passages with the most rare question words (lexical_score, section 4)."""
    q_stems = {s for s in stems(question) if len(s) >= 3 and s not in _STOP_STEMS}
    by_words = sorted(docs, key=lambda d: -lexical_score(q_stems, d))
    return list(dict.fromkeys([docs[0]] + by_words))[:n]


def ask(question, return_context=False):
    """Answer a question from retrieved text; optionally return the context too."""
    info = classify_question(question)  # question type
    if info["type"] == "choice":
        # one search per option, phrased as "info about X" so the title rule brings
        # each option's lead chunk (where facts like population or birth date usually are)
        parts = [f"عطيني معلومات على {option}" for option in info["options"]]
    else:
        parts = split_question(question)
    per_part = ARTICLES_SINGLE if len(parts) == 1 else ARTICLES_MULTI  # settings above (was 5 / 3)
    sections, docs = [], []
    previous_part = ""
    for i, part in enumerate(parts, 1):
        if previous_part and is_short_question(part):
            query = f"{previous_part} {part}"
        else:
            query = part
            previous_part = part
        part_docs = [doc for doc in retr(query, limit=per_part) if doc not in docs]
        docs += part_docs
        if part_docs:
            sections.append(f"### {i}. {part}\n" + "\n\n".join(part_docs))
    context = "\n\n".join(sections)                                          # clean text, labelled per part
    if not docs:
        answer = NO_CONTEXT_ANSWER
    else:
        payload = {
            "model": CHAT_MODEL_Answer,
            "stream": False,
            "options": {                       # Ollama defaults, temperature 0.8)
                "temperature": 0.2,            # less random -> sticks closer to the context
                "repeat_penalty": 1.15,        # discourages loops like "كلام: كلام: كلام:"
                "num_predict": 400,            # max answer length in tokens, so a loop can't run on
                # num_gpu=99 = ALL layers on the GPU. Ollama's own estimate put 42% of the model on
                # the CPU (3.8 GB planned), but it really needs 3.1 GB of the 4 GB and fits: prompt reading
                "num_gpu": 99,
                "num_ctx": 4096,
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "\u0646\u062a\u0627 \u0645\u0633\u0627\u0639\u062f \u0643\u064a\u062c\u0627\u0648\u0628 \u0628\u0627\u0644\u062f\u0627\u0631\u062c\u0629 \u0627\u0644\u0645\u063a\u0631\u0628\u064a\u0629. \u062c\u0627\u0648\u0628 \u063a\u064a\u0631 \u0627\u0639\u062a\u0645\u0627\u062f\u0627\u064b \u0639\u0644\u0649 "
                        "\u0627\u0644\u0633\u064a\u0627\u0642 \u0627\u0644\u0644\u064a \u0639\u0637\u0627\u0648\u0643. \u0625\u0644\u0627 \u0645\u0627 \u0643\u0627\u0646\u0634 \u0627\u0644\u062c\u0648\u0627\u0628 \u0641\u0627\u0644\u0633\u064a\u0627\u0642\u060c \u0642\u0648\u0644 \u0628\u0635\u0631\u0627\u062d\u0629 "
                        "\u0628\u0627\u0644\u0644\u064a \u0647\u0627\u062f \u0627\u0644\u0645\u0639\u0644\u0648\u0645\u0629 \u0645\u0627 \u0643\u0627\u064a\u0646\u0627\u0634 \u0641\u0627\u0644\u062f\u0627\u062a\u0627. \u0645\u0627 \u062a\u062e\u062a\u0631\u0639\u0634 \u0627\u0644\u062a\u0648\u0627\u0631\u064a\u062e \u0648\u0644\u0627 \u0627\u0644\u0648\u0642\u0627\u0626\u0639."
                        " إلا كان السؤال فيه بزاف د لأسئلة، جاوب على كل واحد بوحدو بالترتيب (1، 2، ...)."
                        " بدا الجواب بجملة وحدة قصيرة كتجاوب نيشان، ولا كتعرّف الموضوع (X هو/هي ...)،"   # definition first
                        " وخود الكلمات من السياق كيف ما هوما. من بعد زيد غير التفاصيل المهمة، وخلّي الجواب قصير."   # short, close to the source
                    ) + type_block(question, parts),  # per-type instructions
                },
                {
                    "role": "user",
                    "content": f"\u0627\u0644\u0633\u064a\u0627\u0642:\n{context}\n\n\u0627\u0644\u0633\u0624\u0627\u0644: {question}",   # was {docs} (a Python list)
                },
            ],
        }
        answer = post_chat(payload)  # helper above
        # focused retry (see FOCUS_RETRY above). Not for comparisons: they need both options' passages.
        if (FOCUS_RETRY and REFUSAL_RE.search(answer) and len(docs) > 1 and info["type"] != "choice"
                and top_score(question) >= FOCUS_MIN_SCORE):  # gate (see above)
            focus = focus_docs(question, docs, FOCUS_CHUNKS + len(parts) - 1)
            payload["messages"][1]["content"] = "السياق:\n" + "\n\n".join(focus) + f"\n\nالسؤال: {question}"
            retry = post_chat(payload)
            if not REFUSAL_RE.search(retry):
                answer, docs = retry, focus  # the passages really used

    if return_context:
        return answer, docs
    print(f"[نوع السؤال: {', '.join(info['types']) or info['type']}]")         # show the detected type
    print(answer)
    return answer


# ---------------------------------------------------------------- chat (follow-up questions keep the subject)
# MOROCCAN HISTORY ASSISTANT -----------------------------------------------------------
# A chat loop on top of ask() (section 5). Only the search query changes for follow-up questions:
FOLLOW_UP_WORDS = {"هو", "هي", "هوما", "ديالو", "ديالها", "ديالهم", "ديالهوم", "فيه", "فيها", "منو", "منها",
                   "عليه", "عليها", "معاه", "معاها", "ولدو", "باه", "مراتو", "حكمو", "مات", "توفى", "تزاد"}
FOLLOW_UP_MAX_WORDS = 6  # longer questions are treated as new questions
PRONOUN_ENDINGS = ("ها", "هم", "هوم")   # "ربحها" (won it), "حكمهم" (ruled them) point back too


def chat_subject(question):
    """The subject a later follow-up can refer to: the user's own words without the question words.
    was the first article title found in the question. Tested: "شكون هو المولى إسماعيل؟" gave the
    village "المولى (أيت وادوز العزابة)", so "شنو هي العاصمة ديالو؟" was searched with a village."""
    words = question.strip(" ؟?!.").split()
    while words and normalize(words[0]) in Q_WORD_SET:  # drop "شكون هو", "شنو هي", ...
        words = words[1:]
    return " ".join(words) or find_title(question) or classify_question(question)["subject"]


def is_follow_up(question):
    """Short question that points back to something said before."""
    words = normalize(question).split()
    if len(words) > FOLLOW_UP_MAX_WORDS:
        return False
    content = [w for w in words if w not in Q_WORD_SET]
    if len(content) <= 1:  # "فين تنفى؟", "شكون ربحها؟": no subject of its own
        return True
    if mentioned_titles(question) or find_title(question):
        return False  # names an article: a new question
    return (question.strip().startswith("و") or any(w in FOLLOW_UP_WORDS for w in words)
            or any(len(w) >= 4 and w.endswith(PRONOUN_ENDINGS) for w in words))  # pronoun endings


def answer_sources(answer, docs, n=3):
    """Titles of the passages the answer was taken from: the ones sharing the most rare words with the ANSWER.
    The first passages retrieved are not always those: "فين تنفى؟" listed "ڤيني ڤيدي ڤيتشي" (vector match on
    "فين") although the answer (Madagascar) came from the article on Mohammed V."""
    a_stems = {s for s in stems(answer) if len(s) >= 3 and s not in _STOP_STEMS}
    scored = sorted(((lexical_score(a_stems, d), d) for d in docs), key=lambda x: -x[0])
    return list(dict.fromkeys(d.split("\n", 1)[0] for s, d in scored if s > 0))[:n]


def history_assistant():
    """Ask questions one after the other; an empty line ends the chat."""
    print("مرحبا! سولني على تاريخ لمغريب بالدارجة (خلي السطر خاوي باش تخرج).")
    subject = None  # subject of the conversation so far
    while True:
        question = input("\nنتا: ").strip()
        if not question:
            print("بسلامة!")
            break
        # follow-up: add the previous subject to the question, so the search finds the right article
        if subject and is_follow_up(question):
            asked = f"{question} ({subject})"
        else:
            asked = question
            subject = chat_subject(question) or subject
        start = time.time()
        answer, docs = ask(asked, return_context=True)
        sources = answer_sources(answer, docs)  # was the titles of the first 3 passages
        print(f"المساعد: {answer}")
        if docs and not REFUSAL_RE.search(answer):  # REFUSAL_RE: section 5
            print(f"   المصادر: {'، '.join(sources)}  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    history_assistant()      # a chat in the terminal
