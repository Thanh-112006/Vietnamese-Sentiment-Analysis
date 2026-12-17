import csv
import json

import pytest

from scripts.prepare_absa import duplicates, prepare, summarize
from sentiment.data.absa import Opinion, read_split


def test_visfd_preserves_others_and_multiline_comment(tmp_path):
    path = tmp_path / "Train.csv"
    path.write_text('index,comment,label\n0,"Pin lâu,\n  ảnh mờ",{BATTERY#Positive};{CAMERA#Negative};{OTHERS};\n'
                    '1,Đã mua,{OTHERS};\n', encoding="utf-8-sig")
    rows = read_split(path, "smartphone", "train")
    assert rows[0].text == "Pin lâu, ảnh mờ"
    assert rows[0].opinions == [Opinion("BATTERY", "positive"), Opinion("CAMERA", "negative")]
    assert rows[1].opinions == [] and rows[1].others
    stats = summarize(rows)
    assert stats["others"] == 2 and stats["only_others"] == 1
    assert stats["neutral"] == 0 and stats["mixed_sentiment"] == 1


@pytest.mark.parametrize("domain,aspect", [("restaurant", "FOOD#QUALITY"), ("hotel", "ROOMS#COMFORT")])
def test_vlsp_prepare_without_test(tmp_path, domain, aspect):
    raw = tmp_path / "raw"
    base = raw / "VLSP2018" / domain
    base.mkdir(parents=True)
    for split, polarity in [("train", "positive"), ("dev", "neutral")]:
        (base / f"VLSP2018-SA-{domain}-{split}.txt").write_text(
            f"#1\nKhá tốt,\n   phục vụ chậm.\n{{{aspect}, {polarity}}}, {{SERVICE#GENERAL, negative}}\n",
            encoding="utf-8-sig",
        )
    out, reports = tmp_path / "out", tmp_path / "reports"
    prepare(domain, raw, out, reports)
    assert json.loads((out / domain / "manifest.json").read_text())["missing_splits"] == ["test"]
    assert not (out / domain / "test.jsonl").exists()
    with (reports / domain / "duplicates.csv").open(encoding="utf-8") as stream:
        dup, = csv.DictReader(stream)
    assert dup["cross_split"] == dup["different_labels"] == "True"
    assert (reports / domain / "eda.png").is_file()


def test_unlabeled_is_not_neutral(tmp_path):
    path = tmp_path / "test.txt"
    path.write_text("#1\nRất ổn.\n\n#2\nrất ổn.\n", encoding="utf-8")
    rows = read_split(path, "hotel", "test")
    assert summarize(rows)["pairs"] is None
    assert list(duplicates(rows))[0]["different_labels"] is None
    with pytest.raises(ValueError):
        read_split(path, "hotel", "dev")


@pytest.mark.parametrize("body", [
    "#1\nTốt\n{SERVICE#GENERAL, positive}\n#1\nỔn\n{SERVICE#GENERAL, neutral}",
    "#1\nTốt\n{SERVICE#GENERAL, positive}\n#2\nỔn",
    "#1\nTốt\n{SERVICE#GENERAL, unknown}",
    "#1\nTốt\n{SERVICE#GENERAL, positive}, broken",
])
def test_reject_inconsistent_input(tmp_path, body):
    path = tmp_path / "test.txt"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        read_split(path, "restaurant", "test")
