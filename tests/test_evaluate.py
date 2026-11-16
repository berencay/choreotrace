"""Evaluation on a tiny hand-made gallery. Run: python -m tests.test_evaluate"""
import numpy as np

from src.evaluate import evaluate

# gallery: (name, genre, dancer, choreo)
G = [("a", "gBR", "d01", "ch01"),     # same dancer as the query -> must be ignored
     ("b", "gBR", "d02", "ch01"),     # positive
     ("c", "gBR", "d02", "ch02"),     # same-genre negative
     ("d", "gBR", "d03", "ch01"),     # positive
     ("e", "gHO", "d20", "ch01")]     # other genre, same code -> negative
Q = [("q", "gBR", "d01", "ch01")]


def test_own_dancer_ignored_and_metrics():
    # similarity order among kept items: c (0.9), b (0.8), e (0.7), d (0.6); a would win but is ignored
    s = np.array([[1.0, 0.8, 0.9, 0.6, 0.7]])
    r = evaluate(s, Q, G)
    assert r["hit1"][0] == 0.0, "top kept item is c, a negative"
    assert r["hit5"][0] == 1.0
    # positives at ranks 2 (b) and 4 (d): AP = (1/2 + 2/4) / 2 = 0.5
    assert np.isclose(r["ap"][0], 0.5)
    assert np.isclose(r["floor_random"][0], 2 / 4)     # 2 positives among 4 kept items
    assert np.isclose(r["floor_genre"][0], 2 / 3)      # 2 positives among 3 kept gBR items


def test_same_code_other_genre_is_negative():
    s = np.array([[0.0, 0.1, 0.1, 0.1, 0.9]])          # e (gHO ch01) ranked first
    assert evaluate(s, Q, G)["hit1"][0] == 0.0


def test_ties_broken_by_name():
    s = np.array([[0.0, 0.5, 0.5, 0.1, 0.1]])          # b and c tie; "b" < "c" -> b first
    assert evaluate(s, Q, G)["hit1"][0] == 1.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
