import pytest

from sentiment.preprocess.normalize import Normalizer
from sentiment.preprocess.teencode import normalize_teencode


def test_context_and_ambiguity():
    norm = Normalizer(["thầy có tâm", "thầy cô giáo", "dạy tốt", "đây rồi"])
    assert norm("thay co tam!") == "thầy có tâm!"
    assert norm("thay co giao") == "thầy cô giáo"
    assert norm("co xyz") == "co xyz"
    assert norm("thay co, giao") != "thầy cô, giáo"
    assert norm("thay cô tam") == "thay cô tam"


def test_switches_and_protected_text():
    norm = Normalizer(["giảng viên dạy tốt"])
    assert norm("gv day tot!!! ❤️") == "giảng viên dạy tốt!!! ❤️"
    assert norm("gv day tot", accents=False) == "giảng viên day tot"
    assert norm("gv day tot", teencode=False) == "gv dạy tốt"
    assert norm("hayyyyy", repeated=False) == "hayyyyy"
    assert norm("hayyyyy https://gv.vn/ko gv@abc.vn") == "hay https://gv.vn/ko gv@abc.vn"
    assert norm("thầy dạy tốt") == "thầy dạy tốt"
    assert norm("  ") == ""


def test_teencode():
    assert normalize_teencode("gv ko hỉu j") == "giảng viên không hiểu gì"
    assert normalize_teencode("abcgv bt vs") == "abcgv bt vs"
    assert normalize_teencode("làm bt") == "làm bài tập"


def test_only_train_allowed(tmp_path):
    source = tmp_path / "train.csv"
    source.write_text("id,split,text,label_id\na,test,không tốt,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        Normalizer.from_train(source)
