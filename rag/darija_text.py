"""Darija text helpers used by darRAG.ipynb: wiki-markup cleaning and title matching."""

import re
import unicodedata


CORPUS_SPELLINGS = {"كندا": "كانادا"}

# Wiki image/layout markup left in the dump, e.g. "تصغير|يسار|250 px|<P ALIGN=center>".
# Removes the markup tokens and HTML tags (an image caption, if any, stays as plain text).
WIKI_MARKUP = re.compile(r"(?:تصغير|ملف|صورة|يسار|يمين|وسط|\d+\s*px)\s*\||<[^>]{1,40}>")

# "info about X" questions. Group 1/2/3 = the subject X.
DEFINITION_QUESTION = re.compile(
    r"^\s*(?:عطيني|عطني|بغيت)\s+(?:شي\s+)?(?:معلومات|معلومة|نبذة)\s+(?:على|عن|حول)\s+(.+?)\s*[؟?!.]*\s*$"
    r"|^\s*(?:شكون|شنو|شنا|اشنو|أشنو)\s+(?:هو|هي|هوّا|هيّا|هوا|هيا|كان|كانت)\s+(.+?)\s*[؟?!.]*\s*$"
    r"|^\s*(?:عرفني|عرّفني|عرفنا)\s+(?:على|عن|ب)\s*(.+?)\s*[؟?!.]*\s*$"
    # "explain to me who (or what) X is": "شرح ليا شكون (ولا شنو) هو X"
    r"|^\s*شرح\s+(?:ليا|لي|لينا)\s+(?:شكون|شنو)(?:\s+ولا\s+(?:شكون|شنو))?\s+(?:هو|هي|كان|كانت)\s+(.+?)\s*[؟?!.]*\s*$"
    # "I want to know (something) about X(, what is it)": "بغيت نعرف (شي حاجة) على X(، شنو هو)"
    r"|^\s*بغيت\s+نعرف\s+(?:شي\s+حاجة\s+)?(?:على|عن)\s+(.+?)(?:[،,]\s*شنو\s+(?:هو|هي))?\s*[؟?!.]*\s*$"
    # "what do you know about X": "شنو كتعرف على X"
    r"|^\s*شنو\s+كتعرف\s+(?:على|عن)\s+(.+?)\s*[؟?!.]*\s*$"
    # keyword style, "information (about) X": "معلومات (على) X" / "X معلومات"
    r"|^\s*معلومات\s+(?:على\s+|عن\s+)?(.+?)\s*[؟?!.]*\s*$"
    r"|^\s*(.+?)\s+معلومات\s*[؟?!.]*\s*$"
)

# ---- Question types -----------------------------------------------------------------------
# "شمن جماعة فيها سكان كثر، A ولا B؟" -> choose between A and B (the comma before A is required)
CHOICE_QUESTION = re.compile(r"^\s*(?:أ|ا)?(?:شمن|شكون|شنو)(?=\s)[^،,]*[،,]\s*(.+?)\s+ولا\s+(.+?)\s*[؟?!.]*\s*$")
# "واش X كاينة ف P؟" / "واش X هو ...؟" -> yes/no; X is the subject, the rest is a claim to check
YES_NO_QUESTION = re.compile(r"^\s*واش(?=\s)")
YES_NO_SUBJECT = re.compile(
    r"^\s*واش\s+(.+?)\s+(?:كاين|كاينة|كاينين|كاينا|هو|هي|هوّا|هيّا|كان|كانت|تزاد|تزادت|تولد|تولدات)(?=\s|$|[؟?])"
)
# Question words, in priority order. A question can have several (e.g. "فوقاش ؤ فين تزاد X؟").
QUESTION_WORDS = {
    "when": r"فوقاش|إمتى|امتى|إيمتا|فاش|(?:أ|ا)?شمن\s+عام",
    "how_many": r"شحال|(?:أ|ا)?شمن\s+عدد",
    # "منين" is left out: it also means "from what" / "since when" ("منين كتكوّن ...؟")
    "where": r"فين|(?:أ|ا)?شمن\s+(?:إقليم|جهة|مدينة|بلاد|بلاصة|عمالة)",
    "who": r"شكون",
    "why": r"علاش",
    "how": r"كيفاش|كفاش",
    "what": r"شنو|أشنو|اشنو|شنا|(?:أ|ا)?شمن",
}
_WORD_RE = {t: re.compile(rf"(?:^|\s)[وؤف]?(?:{w})(?=$|\s|[؟?،,.!])") for t, w in QUESTION_WORDS.items()}


def strip_markup(text):
    """Remove wiki image/layout markup and collapse the spaces it leaves."""
    return re.sub(r"[ \t]{2,}", " ", WIKI_MARKUP.sub(" ", text)).strip()


def normalize(text):
    """Casefold, unify Arabic letter variants, drop diacritics and punctuation."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("أإآٱى", "ااااي", "ـ"))
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return " ".join(CORPUS_SPELLINGS.get(word, word) for word in words)


def definition_subject(question):
    """'عطيني معلومات على كيسان؟' -> 'كيسان' (normalized); None for other question types."""
    match = DEFINITION_QUESTION.match(question)
    if not match:
        return None
    subject = next(group for group in match.groups() if group)
    return normalize(subject) or None


def classify_question(question):
    """Return the question type and what it is about.

    {"type": main type, "types": every type found, "subject": normalized X or None,
     "options": [A, B] for a choice question, else None}
    Types: choice, yes_no, definition, when, how_many, where, who, why, how, what, other.
    """
    info = {"type": "other", "types": [], "subject": None, "options": None}
    if m := CHOICE_QUESTION.match(question):
        info.update(type="choice", types=["choice"], options=[m.group(1).strip(), m.group(2).strip()])
        return info
    if YES_NO_QUESTION.match(question):
        m = YES_NO_SUBJECT.match(question)
        info.update(type="yes_no", types=["yes_no"], subject=normalize(m.group(1)) if m else None)
        return info
    subject = definition_subject(question)
    # "شنو كان الهدف ديال X" asks about an attribute OF X, not what X is -> not a definition
    if subject and " ديال " not in f" {subject} ":
        info.update(type="definition", types=["definition"], subject=subject)
        return info
    info["types"] = [t for t, rx in _WORD_RE.items() if rx.search(question)]
    if info["types"]:
        info["type"] = info["types"][0]
    return info


def title_variants(subject):
    """Spellings to try against article titles: as written, without/with the article 'ال'/'ل'."""
    bare = re.sub(r"^(?:ال|ل)(?=\S{2})", "", subject)
    return [subject, bare, f"ال{bare}", f"ل{bare}"]
