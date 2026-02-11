import tempfile
import unittest
from pathlib import Path

from src.schemas import ImageFile
from src.state import compute_image_hash, diff_state_vs_disk, make_image_id


class StateTests(unittest.TestCase):
    def test_compute_image_hash_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jpg"
            path.write_bytes(b"abc123")
            h1 = compute_image_hash(path)
            h2 = compute_image_hash(path)
            self.assertEqual(h1, h2)

    def test_diff_classifies_new_changed_deleted_unchanged(self) -> None:
        unchanged_hash = "0" * 64
        changed_old_hash = "1" * 64
        changed_new_hash = "2" * 64

        unchanged_id = make_image_id(unchanged_hash, "u.jpg")
        changed_old_id = make_image_id(changed_old_hash, "c.jpg")
        deleted_id = make_image_id("3" * 64, "d.jpg")

        state = {
            "schema_version": "1.0",
            "images": {
                unchanged_id: {
                    "relative_path": "u.jpg",
                    "hash_sha256": unchanged_hash,
                    "status": "complete",
                    "deleted": False,
                },
                changed_old_id: {
                    "relative_path": "c.jpg",
                    "hash_sha256": changed_old_hash,
                    "status": "complete",
                    "deleted": False,
                },
                deleted_id: {
                    "relative_path": "d.jpg",
                    "hash_sha256": "3" * 64,
                    "status": "complete",
                    "deleted": False,
                },
            },
        }

        scanned = [
            ImageFile(
                path=Path("/tmp/u.jpg"),
                relative_path="u.jpg",
                filename="u.jpg",
                hash_sha256=unchanged_hash,
                image_id=unchanged_id,
            ),
            ImageFile(
                path=Path("/tmp/c.jpg"),
                relative_path="c.jpg",
                filename="c.jpg",
                hash_sha256=changed_new_hash,
                image_id=make_image_id(changed_new_hash, "c.jpg"),
            ),
            ImageFile(
                path=Path("/tmp/n.jpg"),
                relative_path="n.jpg",
                filename="n.jpg",
                hash_sha256="4" * 64,
                image_id=make_image_id("4" * 64, "n.jpg"),
            ),
        ]

        diff = diff_state_vs_disk(state, scanned)
        self.assertEqual(len(diff.unchanged), 1)
        self.assertEqual(len(diff.changed), 1)
        self.assertEqual(len(diff.new), 1)
        self.assertEqual(diff.deleted_ids, [deleted_id])


if __name__ == "__main__":
    unittest.main()
