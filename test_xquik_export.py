import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "app"))

from xquik_export import normalize_xquik_rows


class XquikExportTest(unittest.TestCase):
    def test_normalizes_text_and_metadata(self):
        rows = [
            {
                "full_text": "I love the new API workflow.",
                "tweet_id": 456,
                "username": "customer",
                "created_at": "2026-07-04T12:30:00Z",
            },
            {"tweet_text": ""},
            {"body": "This feature needs better docs.", "author_username": "builder"},
        ]

        normalized = normalize_xquik_rows(rows)

        self.assertEqual(
            normalized,
            [
                {
                    "text": "I love the new API workflow.",
                    "tweet_id": "456",
                    "author": "customer",
                    "created_at": "2026-07-04T12:30:00Z",
                },
                {
                    "text": "This feature needs better docs.",
                    "tweet_id": "",
                    "author": "builder",
                    "created_at": "",
                },
            ],
        )

    def test_skips_rows_without_text(self):
        self.assertEqual(normalize_xquik_rows([{"id": "1"}, {"content": "  "}]), [])


if __name__ == "__main__":
    unittest.main()
