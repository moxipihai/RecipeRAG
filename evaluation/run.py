"""Offline replay by default. --live sends only the original 12 test questions."""

import argparse
import json
from pathlib import Path
from src.config import ROOT, MODEL, local_key
from src.retrieval import build
from src.query import route, client, retrieve, names
from src.aliases import normalize


def metrics(ranks):
    return [
        sum(r == 1 for r in ranks),
        sum(0 < r <= 3 for r in ranks),
        round(sum(1 / r if r else 0 for r in ranks) / len(ranks), 3),
    ]


def run(live=False):
    folder = Path(__file__).parent
    base = json.loads((folder / "cases.json").read_text("utf8"))
    extra = json.loads((folder / "extra.json").read_text("utf8"))
    if live and not local_key():
        raise SystemExit("请设置 DEEPSEEK_API_KEY")
    llm = client(local_key(), MODEL) if live else None
    data, search = build()
    titles = set(names(data.documents))
    out = []

    def record(case, stage, text, aliases):
        target = case["target"]
        assert target in titles, target
        seq = names(retrieve(data, search, text, aliases=aliases)[1])
        out.append(
            dict(
                group=case.get("group", "extra"),
                stage=stage,
                question=case["question"],
                query=normalize(data, text) if aliases else text,
                target=target,
                results=seq,
                rank=seq.index(target) + 1 if target in seq else 0,
            )
        )

    for case in base:
        rewrite = route(llm, case["question"])[1] if live else case["rewrite"]
        record(case, "raw", case["question"], False)
        record(case, "rewrite", rewrite, False)
        record(case, "rewrite+alias", rewrite, True)
    for case in extra:
        record(case, "offline", case["question"], True)
    for group, stage in dict.fromkeys((r["group"], r["stage"]) for r in out):
        ranks = [r["rank"] for r in out if (r["group"], r["stage"]) == (group, stage)]
        print(group, stage, len(ranks), metrics(ranks))
    dest = ROOT / "outputs"
    dest.mkdir(exist_ok=True)
    (dest / ("live.json" if live else "replay.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", "utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", action="store_true", help="12 paid DeepSeek rewrite requests"
    )
    run(parser.parse_args().live)
