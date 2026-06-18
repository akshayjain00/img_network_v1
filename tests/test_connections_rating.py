from src.connections.rating import build_rating_cards, render_rating_html
from src.connections.types import Connection, Evidence, Metrics


def _c(cid, ids):
    return Connection(
        id=cid,
        type="bridge",
        label="LEAKY",
        member_image_ids=ids,
        representative_image_ids=ids,
        score=0.9,
        evidence=Evidence("r", Metrics(0.9, 1.0, 2, None)),
    )


def _arm(prefix, n):
    return [_c(f"{prefix}{k}", [f"{prefix}{k}a", f"{prefix}{k}b"]) for k in range(n)]


def test_cards_expose_only_id_and_thumbs():
    pub, key = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)
    assert len(pub) == 45 and len(key) == 45
    for card in pub:
        assert set(card.keys()) == {
            "anonymized_card_id",
            "thumbnail_paths",
        }  # no arm/label/score/id leak


def test_card_ids_single_namespace_no_arm_structure():
    pub, key = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)
    ids = [c["anonymized_card_id"] for c in pub]
    assert len(set(ids)) == 45  # unique
    assert all(i.startswith("card_") for i in ids)  # single namespace, no e/n/r prefix
    arms = [k["arm"] for k in key]
    assert not (arms == sorted(arms))  # shuffled, not arm-blocked


def test_deterministic_under_seed():
    a = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)[0]
    b = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)[0]
    assert [c["anonymized_card_id"] for c in a] == [c["anonymized_card_id"] for c in b]


def test_render_html_has_no_arm_or_score_leak(tmp_path):
    pub, _key = build_rating_cards(_arm("e", 15), _arm("n", 15), _arm("r", 15), seed=7)
    out = tmp_path / "viz" / "rating.html"
    render_rating_html(pub, out)
    html = out.read_text()
    assert out.exists() and "card_" in html
    for leak in ("naive", "random", "engine", "LEAKY", "score", '"arm"'):
        assert leak not in html
    assert "thumbs/" in html and "viz/thumbs/" not in html  # rewritten relative to viz/rating.html
