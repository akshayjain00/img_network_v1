#!/usr/bin/env python3
"""Re-blind the Gate-A rating instrument after an accidental key leak.

Keeps the rendered UI (card_ids, radios, Export-CSV JS) byte-identical and swaps
ONLY the per-card image content, under a NEW seed, enforcing a derangement so every
card slot shows a different image-pair than before. Rewrites data/rating_key.json
to match where each arm's pair lands. Prints ONLY aggregate stats — never the
card->arm mapping (that would re-leak the blinding).

Usage:  python scripts/reblind_rating.py
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HTML = REPO / "viz/rating.html"
KEY = REPO / "data/rating_key.json"
NEW_SEED = 419  # fresh seed (old instrument used seed 7)

IMG = re.compile(r"thumbs/(img_[0-9a-f]+_[0-9a-f]+)\.jpg")


def main() -> int:
    html = HTML.read_text()
    ids = IMG.findall(html)
    if len(ids) != 60:
        raise SystemExit(f"expected 60 image refs (30 cards x 2), found {len(ids)}")
    cur_pairs = [ids[2 * j : 2 * j + 2] for j in range(30)]

    key = json.loads(KEY.read_text())["key"]
    arm_of = {k["anonymized_card_id"]: k["arm"] for k in key}
    cur_arms = [arm_of[f"card_{j:04d}"] for j in range(30)]

    # derangement permutation under the new seed: slot j inherits old slot perm[j]
    rng = random.Random(NEW_SEED)
    perm = list(range(30))
    while True:
        rng.shuffle(perm)
        if all(perm[j] != j for j in range(30)):
            break
    new_pairs = [cur_pairs[perm[j]] for j in range(30)]
    new_arms = [cur_arms[perm[j]] for j in range(30)]

    # every slot must actually show a different pair than before
    unchanged = sum(set(new_pairs[j]) == set(cur_pairs[j]) for j in range(30))
    if unchanged:
        raise SystemExit(f"re-blind failed: {unchanged} slots retained their image-pair")

    # ordered substitution of the 60 image refs
    flat = [img for pair in new_pairs for img in pair]
    box = {"i": 0}

    def repl(_m: re.Match[str]) -> str:
        s = f"thumbs/{flat[box['i']]}.jpg"
        box["i"] += 1
        return s

    new_html = IMG.sub(repl, html)
    if box["i"] != 60:
        raise SystemExit(f"substitution count {box['i']} != 60")
    HTML.write_text(new_html, encoding="utf-8")

    new_key = {
        "seed": NEW_SEED,
        "mode": "2arm-engine-vs-random",
        "reblinded": True,
        "key": [{"anonymized_card_id": f"card_{j:04d}", "arm": new_arms[j]} for j in range(30)],
    }
    KEY.write_text(json.dumps(new_key, indent=2) + "\n", encoding="utf-8")

    n_eng = sum(a == "engine" for a in new_arms)
    n_rand = sum(a == "random" for a in new_arms)
    # aggregate stats ONLY — no per-card arm mapping
    print(json.dumps({
        "reblinded": True,
        "new_seed": NEW_SEED,
        "cards": 30,
        "engine": n_eng,
        "random": n_rand,
        "fixed_points": sum(perm[j] == j for j in range(30)),
        "slots_retaining_old_pair": unchanged,
        "img_refs_rewritten": box["i"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
