"""Chuẩn hóa một hoặc nhiều miền ABSA, kiểm tra dữ liệu và tạo báo cáo."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from sentiment.data.absa import DOMAINS, POLARITIES, SPLITS, VISFD_COUNTS, read_split
from sentiment.data.artifacts import publish_dataset, sha256_file


def find_inputs(root, domain):
    if domain == "smartphone":
        return {s: root / "UIT-ViSFD" / f"{s.title()}.csv" for s in SPLITS}
    folder = root / "VLSP2018"
    files = {}
    for path in sorted(folder.rglob("*.txt")):
        relative = path.relative_to(folder).as_posix().lower()
        if domain not in relative:
            continue
        match = re.search(r"(?:^|[-_. /])(train|dev|test)(?=[-_. /]|$)", relative)
        if match:
            split = match[1]
            if split in files:
                raise ValueError(f"Nhiều file {domain}/{split}: {files[split]}, {path}")
            files[split] = path
    return files


def duplicates(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.text.casefold()].append(row)
    for group in groups.values():
        if len(group) < 2:
            continue
        cross = len({r.split for r in group}) > 1
        exact = len({r.text for r in group}) == 1
        labels = {(frozenset(r.opinions), r.others) for r in group if r.opinions is not None}
        conflict = len(labels) > 1 if all(r.opinions is not None for r in group) else None
        yield {"ids": "|".join(r.id for r in group), "cross_split": cross,
               "same_case": exact, "different_labels": conflict}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    counts = Counter(o.sentiment for r in rows for o in r.opinions or [])
    labeled = rows[0].opinions is not None
    result = dict(split=rows[0].split, reviews=len(rows), labeled=labeled)
    result.update(pairs=counts.total(), **{p: counts[p] for p in POLARITIES},
                  others=sum(r.others for r in rows),
                  only_others=sum(r.others and not r.opinions for r in rows),
                  multi_aspect=sum(len({o.aspect for o in r.opinions or []}) > 1 for r in rows),
                  mixed_sentiment=sum(len({o.sentiment for o in r.opinions or []}) > 1 for r in rows))
    if not labeled:
        return {k: result[k] if k in ("split", "reviews", "labeled") else None for k in result}
    return result


def report(domain, splits, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [r for split in splits.values() for r in split]
    summary = [summarize(data) for data in splits.values()]
    write_csv(folder / "splits.csv", summary[0].keys(), summary)
    dup = list(duplicates(rows))
    write_csv(folder / "duplicates.csv", ["ids", "cross_split", "same_case", "different_labels"], dup)
    by_split = {}
    totals = defaultdict(Counter)
    for split, data in splits.items():
        if data[0].opinions is None:
            continue
        counts = defaultdict(Counter)
        for row in data:
            for op in row.opinions:
                counts[op.aspect][op.sentiment] += 1
                totals[op.aspect][op.sentiment] += 1
        by_split[split] = counts
    aspects = sorted(totals, key=lambda a: (-totals[a].total(), a))
    write_csv(folder / "aspects.csv", ["split", "aspect", *POLARITIES, "pairs"], (
        dict(split=s, aspect=a, **{p: counts[a][p] for p in POLARITIES}, pairs=counts[a].total())
        for s, counts in by_split.items() for a in aspects
    ))
    plot(folder, domain, totals, aspects, summary)
    cross = sum(d["cross_split"] for d in dup)
    print(f"{domain}: {len(rows)} reviews, {len(dup)} duplicate groups ({cross} across splits)")
    print(*summary, sep="\n")


def plot(folder, domain, totals, aspects, summary):
    from matplotlib.figure import Figure

    names = {"smartphone": "Điện thoại", "restaurant": "Nhà hàng", "hotel": "Khách sạn"}
    colors = ["#C14743", "#827C70", "#087C75"]
    labels = ["Tiêu cực", "Trung tính", "Tích cực"]
    fig = Figure(figsize=(11, 3.6 + 0.44 * len(aspects)), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2, len(aspects) * 0.46])
    ax, sentiments, bars = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    n = sum(x["reviews"] for x in summary)
    pairs = sum(c.total() for c in totals.values())
    fig.suptitle(f"{names[domain]}   /   {n:,} bình luận   ·   {pairs:,} cặp có cảm xúc",
                 fontsize=16, fontweight="bold", color="#183450")
    for axis in (ax, sentiments, bars):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=5)
        axis.set_xticks([])
        axis.invert_yaxis()
        axis.margins(x=0.22)
    ax.set_title("Bình luận theo tập", loc="left")
    ax.bar_label(ax.barh([r["split"] for r in summary], [r["reviews"] for r in summary],
                         color="#345F92", height=0.6), padding=5)
    sentiments.set_title("Số cặp theo cảm xúc", loc="left")
    sentiments.bar_label(sentiments.barh(labels, [sum(c[p] for c in totals.values()) for p in POLARITIES],
                                         color=colors, height=0.6), padding=5)
    bars.set_title("Số cặp theo khía cạnh và cảm xúc", loc="left")
    left = [0] * len(aspects)
    for p, color, label in zip(POLARITIES, colors, labels, strict=True):
        widths = [totals[a][p] for a in aspects]
        bars.barh(aspects, widths, left=left, color=color, label=label, height=0.64)
        left = [a + b for a, b in zip(left, widths, strict=True)]
    for i, total in enumerate(left):
        bars.annotate(f"{total:,}", (total, i), xytext=(6, 0), textcoords="offset points", va="center")
    bars.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    fig.savefig(folder / "eda.png", dpi=160)


def prepare(domain, raw, output, reports):
    paths = find_inputs(raw, domain)
    required = SPLITS if domain == "smartphone" else ("train", "dev")
    for split in required:
        if split not in paths or not paths[split].is_file():
            raise FileNotFoundError(f"Thiếu {domain}/{split} trong {raw}")
    splits = {s: read_split(paths[s], domain, s) for s in SPLITS if s in paths}
    counts = {s: len(rows) for s, rows in splits.items()}
    if domain == "smartphone" and counts != VISFD_COUNTS:
        raise ValueError(f"Số mẫu UIT-ViSFD khác bản gốc: {counts}")
    if "test" not in splits:
        print(f"{domain}: thiếu test, chỉ xuất train/dev")
    manifest = {"domain": domain, "missing_splits": [s for s in SPLITS if s not in splits],
                "normalization": "NFC + single whitespace", "splits": {}}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for split, rows in splits.items():
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
            manifest["splits"][split] = {
                "source": paths[split].relative_to(raw).as_posix(), "source_sha256": sha256_file(paths[split]),
                "sha256": sha256_file(path), "reviews": len(rows), "labeled": rows[0].opinions is not None,
            }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        publish_dataset(stage, output / domain)
    report(domain, splits, reports / domain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=["smartphone"],
                        help="Mặc định chỉ xử lý UIT-ViSFD (smartphone).")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/absa"))
    parser.add_argument("--reports", type=Path, default=Path("reports/absa"))
    args = parser.parse_args()
    for domain in args.domains:
        prepare(domain, args.raw, args.output, args.reports)
