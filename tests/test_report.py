import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.report import generate_status_report


class ReportTests(unittest.TestCase):
    def test_generate_status_report_contains_expected_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input_images").mkdir()
            (root / "data").mkdir()
            (root / "viz").mkdir()

            (root / "input_images" / "a.png").write_bytes(b"\x89PNG\r\n")

            with (root / "data" / "processed.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "schema_version": "1.0",
                        "images": {
                            "img_1": {
                                "status": "complete",
                                "deleted": False,
                            }
                        },
                    },
                    f,
                )

            with (root / "data" / "metadata.jsonl").open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "image_id": "img_1",
                            "objects": [{"class": "laptop"}],
                        }
                    )
                    + "\n"
                )

            np.save(root / "data" / "embeddings.npy", np.zeros((1, 512), dtype=np.float32))

            with (root / "data" / "graph_data.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "nodes": [{"id": "img_1", "type": "image"}],
                        "links": [],
                    },
                    f,
                )

            (root / "data" / "embedding_index.json").write_text("{}\n", encoding="utf-8")
            (root / "data" / "failures.jsonl").write_text("", encoding="utf-8")
            (root / "data" / "graph.pkl").write_bytes(b"x")
            (root / "data" / "pipeline.log").write_text("", encoding="utf-8")
            (root / "viz" / "index.html").write_text("", encoding="utf-8")
            (root / "viz" / "index_search.html").write_text("", encoding="utf-8")

            config = {
                "paths": {
                    "input_folder": "input_images",
                    "data_folder": "data",
                    "viz_folder": "viz",
                },
                "processing": {
                    "image_formats": [".png"],
                },
            }

            report = generate_status_report(config, root)

            self.assertIn("input", report)
            self.assertIn("state", report)
            self.assertIn("artifacts", report)
            self.assertIn("graph", report)
            self.assertEqual(report["state"]["status_counts"].get("complete"), 1)
            self.assertEqual(report["embeddings"]["shape"], [1, 512])


if __name__ == "__main__":
    unittest.main()
