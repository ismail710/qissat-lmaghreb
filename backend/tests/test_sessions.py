"""SessionStore: creation, expiry (TTL), size limit (LRU) and history."""
from app.sessions import HISTORY_LIMIT, SessionStore


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_new_session_gets_random_id():
    store = SessionStore()
    a, b = store.get_or_create(None), store.get_or_create(None)
    assert a.id != b.id and len(a.id) == 32 and len(store) == 2


def test_client_chosen_id_is_kept_and_reused():
    store = SessionStore()
    assert store.get_or_create("abc").id == "abc"
    assert store.get_or_create("abc") is store.get("abc")


def test_record_turn_saves_subject_and_history():
    store = SessionStore()
    s = store.get_or_create(None)
    store.record_turn(s, "شكون هو يوسف بن تاشفين؟", {"subject": "يوسف بن تاشفين", "answer": "...", "sources": ["x"], "refused": False})
    assert s.subject == "يوسف بن تاشفين"
    assert s.turns == [{"question": "شكون هو يوسف بن تاشفين؟", "answer": "...", "sources": ["x"], "refused": False}]


def test_history_is_capped():
    store = SessionStore()
    s = store.get_or_create(None)
    for i in range(HISTORY_LIMIT + 5):
        store.record_turn(s, f"q{i}", {"answer": "a", "sources": [], "refused": False})
    assert len(s.turns) == HISTORY_LIMIT and s.turns[0]["question"] == "q5"


def test_sessions_expire_after_ttl():
    clock = Clock()
    store = SessionStore(ttl_seconds=60, clock=clock)
    s = store.get_or_create(None)
    clock.now += 59
    assert store.get(s.id) is not None
    clock.now += 2                                   # 61 s without use
    assert store.get(s.id) is None and len(store) == 0


def test_using_a_session_keeps_it_alive():
    clock = Clock()
    store = SessionStore(ttl_seconds=60, clock=clock)
    s = store.get_or_create(None)
    clock.now += 50
    store.record_turn(s, "q", {"answer": "a", "sources": [], "refused": False})
    clock.now += 50                                  # 100 s after creation, 50 s after last use
    assert store.get(s.id) is not None


def test_oldest_session_dropped_beyond_max():
    clock = Clock()
    store = SessionStore(max_sessions=2, clock=clock)
    a = store.get_or_create("a")
    store.get_or_create("b")
    clock.now += 1
    store.record_turn(a, "q", {"answer": "", "sources": [], "refused": False})   # a is now the most recent
    store.get_or_create("c")
    assert store.get("b") is None and store.get("a") is not None and store.get("c") is not None


def test_delete():
    store = SessionStore()
    store.get_or_create("x")
    assert store.delete("x") is True and store.delete("x") is False
