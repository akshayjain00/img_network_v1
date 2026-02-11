import unittest

import numpy as np

from src.build_graph import build_cooccur_edges, build_similarity_edges


class GraphTests(unittest.TestCase):
    def test_similarity_edges_respect_top_k_and_threshold(self) -> None:
        image_ids = ["i1", "i2", "i3"]
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

        edges = build_similarity_edges(
            image_ids=image_ids,
            embeddings=embeddings,
            top_k=1,
            threshold=0.2,
        )

        self.assertGreaterEqual(len(edges), 1)
        self.assertLessEqual(len(edges), len(image_ids) * 1)

        for source, target, weight in edges:
            self.assertNotEqual(source, target)
            self.assertGreaterEqual(weight, 0.2)

    def test_cooccur_threshold_is_applied(self) -> None:
        object_sets = [
            {"person", "laptop", "phone"},
            {"person", "laptop"},
            {"person", "laptop", "chair"},
            {"dog", "ball"},
        ]

        edges = build_cooccur_edges(object_sets_per_image=object_sets, threshold=3)
        edge_pairs = {(a, b): w for a, b, w in edges}

        self.assertIn(("laptop", "person"), edge_pairs)
        self.assertEqual(edge_pairs[("laptop", "person")], 3)
        self.assertNotIn(("dog", "ball"), edge_pairs)


if __name__ == "__main__":
    unittest.main()
