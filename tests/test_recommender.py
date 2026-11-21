"""
test_recommender.py
-------------------
Unit tests for the emotion-aware music recommender.
Can be run via `python tests/test_recommender.py` or `python -m unittest tests/test_recommender.py`.
"""

import sys
from pathlib import Path
import unittest
import pandas as pd

# Add repo root to sys.path so 'src' can be imported
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recommender import recommend


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog_path = ROOT / "data" / "music_catalog.csv"
        cls.catalog = pd.read_csv(cls.catalog_path)

    def test_negative_match(self):
        """Rule 1: negative + match -> valence < 0.4 and energy matching preference."""
        # Calm preference
        recs_calm = recommend("negative", "calm", "match", self.catalog, n=5)
        self.assertIsInstance(recs_calm, pd.DataFrame)
        self.assertGreater(len(recs_calm), 0)
        self.assertTrue((recs_calm["valence"] < 0.4).all(), "All tracks must have valence < 0.4")
        self.assertTrue((recs_calm["energy"] <= 0.45).all(), "Calm tracks must have energy <= 0.45")

        # Energetic preference
        recs_eng = recommend("negative", "energetic", "match", self.catalog, n=5)
        self.assertIsInstance(recs_eng, pd.DataFrame)
        self.assertGreater(len(recs_eng), 0)
        self.assertTrue((recs_eng["valence"] < 0.4).all(), "All tracks must have valence < 0.4")
        self.assertTrue((recs_eng["energy"] >= 0.65).all(), "Energetic tracks must have energy >= 0.65")

    def test_negative_improve(self):
        """Rule 2: negative + improve -> valence 0.55-0.8 and moderate energy (0.35-0.75)."""
        recs = recommend("negative", "medium", "improve", self.catalog, n=5)
        self.assertIsInstance(recs, pd.DataFrame)
        self.assertGreater(len(recs), 0)
        self.assertTrue(
            (recs["valence"] >= 0.55).all() and (recs["valence"] <= 0.80).all(),
            "Valence must be in [0.55, 0.80]",
        )
        self.assertTrue(
            (recs["energy"] >= 0.35).all() and (recs["energy"] <= 0.75).all(),
            "Energy must be moderate [0.35, 0.75]",
        )

    def test_positive(self):
        """Rule 3: positive -> valence > 0.6 with energy filter."""
        recs = recommend("positive", "energetic", "match", self.catalog, n=5)
        self.assertIsInstance(recs, pd.DataFrame)
        self.assertGreater(len(recs), 0)
        self.assertTrue((recs["valence"] > 0.60).all(), "All tracks must have valence > 0.60")
        self.assertTrue((recs["energy"] >= 0.65).all(), "Energetic tracks must have energy >= 0.65")

    def test_uncertain(self):
        """Rule 4: uncertain -> neutral options (valence 0.4-0.6) and prompt message."""
        recs = recommend("uncertain", "medium", "match", self.catalog, n=5)
        self.assertIsInstance(recs, pd.DataFrame)
        self.assertGreater(len(recs), 0)
        self.assertTrue(
            (recs["valence"] >= 0.40).all() and (recs["valence"] <= 0.60).all(),
            "Valence must be in [0.40, 0.60]",
        )
        self.assertIn("message", recs.attrs)
        self.assertTrue(len(recs.attrs["message"]) > 0, "Message must not be empty")
        self.assertIn("uncertain", recs.attrs["message"].lower())

        # Also test return_message=True
        recs2, msg = recommend("uncertain", "medium", "match", self.catalog, n=5, return_message=True)
        self.assertIsInstance(recs2, pd.DataFrame)
        self.assertIn("uncertain", msg.lower())
        self.assertIn("mood", msg.lower())

    def test_case_insensitivity_and_filepath_catalog(self):
        """Recommender should accept uppercase/mixed case and catalog filepath."""
        recs = recommend("NEGATIVE", "CALM", "MATCH", self.catalog_path, n=3)
        self.assertIsInstance(recs, pd.DataFrame)
        self.assertLessEqual(len(recs), 3)
        self.assertTrue((recs["valence"] < 0.4).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
