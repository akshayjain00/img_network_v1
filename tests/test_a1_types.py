from src.connections.a1_types import Bridge, Card, Comparison, ScoredBridge


def _sb():
    b = Bridge(
        entity="red mug",
        df=3,
        image_ids=("a", "b", "c"),
        cluster_ids=(0, 2, 5),
        identity_meaningful=True,
    )
    return ScoredBridge(
        bridge=b,
        rarity=2.0,
        rarity_norm=0.4,
        context_distance=1.0,
        dist_norm=0.5,
        surprise=0.2,
        provenance="generic",
        pass_eligible=True,
    )


def test_card_public_view_exposes_only_id_and_thumbs():
    c = Card("card_0001", ("viz/thumbs/a.jpg",), ("a",), display_label="mug")
    assert set(c.public().keys()) == {"anonymized_card_id", "thumbnail_paths"}


def test_comparison_public_view_has_no_image_ids_label_or_arm_keys():
    c0 = Card("card_0001", ("viz/thumbs/a.jpg",), ("a",), display_label="mug")
    c1 = Card("card_0002", ("viz/thumbs/b.jpg",), ("b",), display_label="mug")
    pub = Comparison("cmp_0001", False, (c0, c1)).public()
    assert set(pub.keys()) == {"comparison_id", "gold_trial", "cards"}
    for card in pub["cards"]:
        assert set(card.keys()) == {"anonymized_card_id", "thumbnail_paths"}


def test_scored_bridge_to_dict_locks_full_payload_key_set():
    d = _sb().to_dict()
    assert set(d.keys()) == {
        "label",
        "df",
        "rarity",
        "rarity_norm",
        "context_distance",
        "dist_norm",
        "surprise",
        "provenance",
        "cluster_ids",
        "image_ids",
        "identity_meaningful",
        "pass_eligible",
    }
    assert d["label"] == "red mug" and d["surprise"] == 0.2 and d["cluster_ids"] == [0, 2, 5]
