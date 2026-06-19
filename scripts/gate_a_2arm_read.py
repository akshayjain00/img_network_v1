#!/usr/bin/env python3
"""Gate-A A0 exploratory read — 2-arm engine-vs-random (model-free, stdlib only).

The A0 entropy "surprise" multiplier is constant (1.0) for every 2-member bridge,
so the engine arm is provably identical to the naive arm (verified: the 15 engine
cards reproduce the 15 connections exactly). "Engine beats naive" is therefore
vacuous at A0, so this read compares engine vs a seeded random cross-folder arm.

Pre-registered BEFORE ratings (see docs / SDD ledger):
  - A "theme" = connected component of engine cards under the rule:
    two engine cards are the same theme if they SHARE AN IMAGE or have the SAME
    capture month-pair. This yields a fixed partition of the 15 engine cards.
  - distinct-valuable = number of those fixed themes that contain >=1 engine card
    rated "valuable" (spec 3.3: near-variant connections of one theme count once).

Exploratory thresholds (handoff step 3; directional only):
  - PASS-like : engine distinct-valuable >= 3 AND engine valuable >= random valuable + 2
  - KILL-like : engine distinct-valuable < 2 OR engine does NOT beat random by +2
  - else      : BORDERLINE / TUNE
Always reported as formally INCONCLUSIVE-by-floor (196 < the pre-registered ~250
corpus floor). compute_gate_a_verdict is intentionally NOT used (it requires the
naive arm, which is degenerate-equal to engine at A0).

Usage:  python scripts/gate_a_2arm_read.py <ratings.csv>
        ratings.csv columns: anonymized_card_id,rating   (rating in obvious|valuable|wrong)
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RATINGS = {"obvious", "valuable", "wrong"}


def load_card_images(html_path: Path) -> dict[str, list[str]]:
    """card_id -> [image_id, image_id], parsed from the rendered instrument."""
    html = html_path.read_text()
    cards: list[str] = []
    for m in re.finditer(r"card_(\d{4})", html):
        cid = "card_" + m.group(1)
        if cid not in cards:
            cards.append(cid)
    thumbs = re.findall(r"thumbs/(img_[0-9a-f]+_[0-9a-f]+)\.jpg", html)
    if len(thumbs) != 2 * len(cards):
        raise ValueError(f"expected 2 thumbs/card, got {len(thumbs)} for {len(cards)} cards")
    return {cards[i]: thumbs[2 * i : 2 * i + 2] for i in range(len(cards))}


def load_image_month(meta_path: Path) -> dict[str, str]:
    """image_id -> capture-month folder (prefix of relative_path)."""
    out: dict[str, str] = {}
    with meta_path.open() as fh:
        for line in fh:
            r = json.loads(line)
            out[r["image_id"]] = r["relative_path"].split("/")[0]
    return out


def load_key(key_path: Path) -> dict[str, str]:
    """anonymized_card_id -> arm (engine|random)."""
    data = json.loads(key_path.read_text())
    return {k["anonymized_card_id"]: k["arm"] for k in data["key"]}


def assign_themes(engine: list[str], imgs: dict[str, list[str]], month: dict[str, str]) -> dict[str, int]:
    """Fixed partition of engine cards into themes (share-image OR same month-pair)."""
    mp = {c: tuple(sorted(month[i] for i in imgs[c])) for c in engine}
    parent = {c: c for c in engine}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(engine)):
        for j in range(i + 1, len(engine)):
            a, b = engine[i], engine[j]
            if set(imgs[a]) & set(imgs[b]) or mp[a] == mp[b]:
                parent[find(a)] = find(b)
    roots = sorted({find(c) for c in engine})
    root_id = {r: n for n, r in enumerate(roots)}
    return {c: root_id[find(c)] for c in engine}, mp


def parse_ratings(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or len(row) < 2:
                continue
            cid, rating = row[0].strip(), row[1].strip().lower()
            if cid.lower() in {"anonymized_card_id", "card_id", "card"}:
                continue  # header
            if rating not in RATINGS:
                raise ValueError(f"{cid}: bad rating {rating!r} (allowed: {sorted(RATINGS)})")
            out[cid] = rating
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    imgs = load_card_images(REPO / "viz/rating.html")
    month = load_image_month(REPO / "data/metadata.jsonl")
    key = load_key(REPO / "data/rating_key.json")
    engine = [c for c in imgs if key[c] == "engine"]
    random_ = [c for c in imgs if key[c] == "random"]
    theme, mp = assign_themes(engine, imgs, month)
    n_themes = len(set(theme.values()))

    ratings = parse_ratings(Path(sys.argv[1]))
    missing = sorted(set(key) - set(ratings))
    extra = sorted(set(ratings) - set(key))
    if missing or extra:
        raise ValueError(f"rating/key mismatch — missing={missing} extra={extra}")

    def tally(cards: list[str]) -> dict[str, int]:
        c = collections.Counter(ratings[x] for x in cards)
        return {"obvious": c["obvious"], "valuable": c["valuable"], "wrong": c["wrong"], "n": len(cards)}

    et, rt = tally(engine), tally(random_)
    valuable_themes = sorted({theme[c] for c in engine if ratings[c] == "valuable"})
    distinct_valuable = len(valuable_themes)
    margin = et["valuable"] - rt["valuable"]

    pass_like = distinct_valuable >= 3 and margin >= 2
    kill_like = distinct_valuable < 2 or margin < 2
    read = "PASS-like" if pass_like else ("KILL-like" if kill_like else "BORDERLINE/TUNE")

    print("=" * 64)
    print("Gate-A A0 exploratory read — 2-arm engine vs random")
    print("=" * 64)
    print(f"engine arm : {et}")
    print(f"random arm : {rt}")
    print(f"raw valuable  engine={et['valuable']}  random={rt['valuable']}  margin={margin:+d}")
    print(f"fixed engine themes (pre-registered): {n_themes}")
    print(f"distinct-valuable (themes with >=1 valuable engine card): {distinct_valuable} {valuable_themes}")
    print("-" * 64)
    print(f"EXPLORATORY READ : {read}")
    print("    rule: PASS-like iff distinct-valuable>=3 AND margin>=+2;")
    print("          KILL-like iff distinct-valuable<2 OR margin<+2; else BORDERLINE/TUNE")
    print("FORMAL VERDICT  : INCONCLUSIVE (196 photos < ~250 pre-registered floor) — directional only")
    print("=" * 64)
    print("\njoined rows (anonymized_card_id,arm,rating) for the log:")
    for c in sorted(key):
        print(f"  {c},{key[c]},{ratings[c]}")

    summary = {
        "mode": "2arm-engine-vs-random",
        "n_photos": len(month),
        "engine": et,
        "random": rt,
        "raw_valuable_margin": margin,
        "fixed_engine_themes": n_themes,
        "distinct_valuable": distinct_valuable,
        "valuable_theme_ids": valuable_themes,
        "exploratory_read": read,
        "formal_verdict": "INCONCLUSIVE_BY_FLOOR",
    }
    print("\nJSON_SUMMARY=" + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
