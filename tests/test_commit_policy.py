from low_latency_streaming_asr.commit import (
    CommitPolicy,
    Token,
    flicker_events,
    tokens_to_words,
)


def _tok(text, frame):
    return Token(text=text, frame=frame, time_sec=frame * 0.08)


def test_tokens_group_on_word_boundary():
    tokens = [
        _tok("▁yellow", 2),
        _tok("▁lamps", 5),
        _tok("▁would", 7),
    ]
    words = tokens_to_words(tokens)
    assert [w.text for w in words] == ["yellow", "lamps", "would"]
    assert abs(words[0].end_sec - 0.24) < 1e-9


def test_last_word_stays_partial_until_closed():
    policy = CommitPolicy()
    words = tokens_to_words([_tok("▁hello", 1), _tok("▁wor", 3)])
    snap = policy.update(words, close_open_word=False)
    assert snap.committed_text == "hello"
    assert snap.partial_text == "wor"
    assert [w.text for w in snap.newly_committed] == ["hello"]

    words = tokens_to_words([_tok("▁hello", 1), _tok("▁world", 3)])
    snap = policy.update(words, close_open_word=False)
    assert snap.committed_text == "hello"
    assert snap.partial_text == "world"
    assert snap.newly_committed == []

    snap = policy.update(words, close_open_word=True)
    assert snap.committed_text == "hello world"
    assert snap.partial_text == ""
    assert [w.text for w in snap.newly_committed] == ["world"]


def test_committed_words_are_append_only():
    policy = CommitPolicy()
    policy.update(tokens_to_words([_tok("▁a", 0), _tok("▁b", 1)]), close_open_word=False)
    snap = policy.update(
        tokens_to_words([_tok("▁a", 0), _tok("▁b", 1), _tok("▁c", 2)]),
        close_open_word=False,
    )
    assert snap.committed_text == "a b"
    assert snap.partial_text == "c"


def test_flicker_counts_rewrites_not_growth():
    assert flicker_events(["", "y", "ye", "yel", "yellow"]) == 0
    assert flicker_events(["yellow", "yell", "yellow"]) == 1
    assert flicker_events(["a", "b"]) == 1
