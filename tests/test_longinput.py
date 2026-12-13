"""Tests for scripts/longinput.py (long inputs, HotpotQA distractor), on synthetic data."""
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tests", "scripts/exploratory", "scripts"):
    sys.path.insert(0, str(ROOT / p))

import longinput as LI  # noqa: E402


def stops(fn, *a, **k):
    try:
        fn(*a, **k)
    except SystemExit:
        return True
    return False


def row(i, answer="Paris", n=10):
    return {"id": f"q{i}", "question": f"Where is item {i}?", "answer": answer, "type": "bridge", "level": "easy",
            "supporting_facts": {"title": ["T0", "T3"], "sent_id": [0, 1]},
            "context": {"title": [f"T{j}" for j in range(n)], "sentences": [[f" Sentence {j} one.", " Paris is here."] for j in range(n)]}}


def test_yes_no_filter_counts_and_case():
    rows = [row(0), row(1, "yes"), row(2, " No "), row(3, "Yesterday")]
    keep, dropped = LI.candidates(rows)
    assert dropped == 2 and [r["id"] for r in keep] == ["q0", "q3"]


def test_draw_is_reproducible_sorted_and_fails_when_short():
    elig = [row(i) for i in range(50)]
    a, b = LI.draw(elig, 20), LI.draw(elig, 20)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    idx = [int(r["id"][1:]) for r in a]
    assert idx == sorted(idx) and len(set(idx)) == 20
    assert stops(LI.draw, elig, 51)


def test_prompt_format_titles_and_blank_lines():
    ps = LI.paragraphs(row(0, n=2))
    units = [LI.unit(p["title"], p["text"]) for p in ps]
    assert units[0] == "T0: Sentence 0 one. Paris is here."
    ctx = LI.context(units)
    assert ctx == "T0: Sentence 0 one. Paris is here.\n\nT1: Sentence 1 one. Paris is here."
    from idea86.generate import squad_prompt
    assert LI.prompt(units, "Q?") == squad_prompt(ctx, "Q?")


def test_usable_rule_needs_all_renderings_and_the_gold_answer():
    q = {"pos": 4, "answers": ["Paris"], "paragraphs": [{"title": "A", "text": "x"}, {"title": "B", "text": "y"}]}
    ok = {"paragraph:4:0:A": {"ok": True, "text": "He be in Paris."}, "paragraph:4:1:A": {"ok": True, "text": "It done."},
          "question:4:A": {"ok": True, "text": "Where he at?"}}
    u = LI.usable(q, ok)
    assert u == (["A: He be in Paris.", "B: It done."], "Where he at?")
    assert LI.usable(q, {**ok, "paragraph:4:1:A": {"ok": False, "text": None}}) is None
    assert LI.usable(q, {**ok, "question:4:A": {"ok": False, "text": None}}) is None
    assert LI.usable(q, {**ok, "paragraph:4:0:A": {"ok": True, "text": "He be in Rome."}}) is None


def test_data_file_fails_on_wrong_revision_or_missing_file():
    assert stops(LI.data_file, "0" * 40)
    fake = types.ModuleType("huggingface_hub")

    def missing(*a, **k):
        raise FileNotFoundError("not cached")
    fake.hf_hub_download = missing
    old = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake
    try:
        assert stops(LI.data_file)
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "snapshots" / ("f" * 40) / "x.parquet"
            other.parent.mkdir(parents=True)
            other.write_text("x")
            fake.hf_hub_download = lambda *a, **k: str(other)
            assert stops(LI.data_file)                      # a file from another revision
            right = Path(d) / "snapshots" / LI.DATA["revision"] / "x.parquet"
            right.parent.mkdir(parents=True)
            right.write_text("x")
            fake.hf_hub_download = lambda *a, **k: str(right)
            assert LI.data_file() == right
    finally:
        if old is None:
            del sys.modules["huggingface_hub"]
        else:
            sys.modules["huggingface_hub"] = old


def test_render_jobs_unique_seeds_and_titles_not_rendered():
    items = {"questions": [{"pos": i, "question": "Q?", "paragraphs": LI.paragraphs(row(i))} for i in range(3)]}
    jobs = LI.render_jobs(items, {"render": {"dialects": {"A": "AfricanAmericanVernacular"}}})
    ks = [j["k"] for j in jobs]
    assert len(ks) == len(set(ks)) == 3 * 11
    assert all(not j["text"].startswith("T") for j in jobs if j["kind"] == "passage")


def test_keep_rates_per_compressor():
    conds = {c: {r for s in LI.SETS.values() for cc, r in s if cc == c} for s in LI.SETS.values() for c, _ in s}
    for c in ("SC", "RSC", "L1", "RL1", "L2", "R"):
        assert conds[c] == {0.75, 0.5, 0.33}, c
    for c in ("LL", "RLL", "RE", "RW", "RS"):
        assert conds[c] == {0.5}, c
    assert LI.SETS["s1"] == [("SC", 0.5), ("RSC", 0.5)]


def test_survival_split_by_gold_paragraph():
    sae = ["A: she was here", "B: he is there"]
    aave = ["A: she were here", "B: he is there"]
    # nothing is deleted on either side, so every difference is 0, and only paragraph A has a replaced span
    out = LI.survival_split(sae, aave, LI.context(sae), LI.context(aave), {0})
    assert out["distractor"] is None or out["distractor"] == 0.0
    assert out["gold"] == out["all"]


def test_chat_tokens_counts_tokens_not_keys():
    class Tok:   # returns a dict from tokenize=True, as some transformers versions do
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            text = "<user> " + msgs[0]["content"] + " <assistant>"
            return {"input_ids": [1] * 9, "attention_mask": [1] * 9} if tokenize else text

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": s.split()}
    assert LI.chat_tokens(Tok(), "one two three four five six seven eight") == 10
