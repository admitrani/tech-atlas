import unittest
from atlas_demo.classification import train_filter, route_candidates
from atlas_demo.extract import lead_of, heads_of
from atlas_demo.routing import shard_of, SHARDS
from atlas_demo.training import _text
from atlas_demo.demo import TECH, OTHER


class TestPortfolio(unittest.TestCase):
    def test_extract_removes_navigation(self):
        html = f'<div class="hatnote"><p>{OTHER}</p></div><p>{TECH}</p>'
        self.assertEqual(lead_of(html), TECH)
        self.assertEqual(heads_of("<h2>Design</h2><h2>References</h2><h3>Design</h3>"), "Design")

    def test_heading_edit_controls(self):
        self.assertEqual(heads_of("<h2>References<span>[edit]</span></h2><h3>Design<span class='mw-editsection'>[edit]</span></h3>"), "Design")
        self.assertEqual(lead_of(""), "")

    def test_filter(self):
        train = [("sensor control", TECH, "si"), ("software control", TECH, "menor"),
                 ("village festival", OTHER, "no"), ("local history", OTHER, "no")]
        ref = [("sensor", TECH), ("village", OTHER)]
        predict, threshold = train_filter(train, ref)
        result = route_candidates([("a", *ref[0]), ("b", *ref[1])], predict, threshold)
        self.assertTrue(result[0][3])
        self.assertFalse(result[1][3])
        self.assertIsNone(result[1][4])
        self.assertEqual(route_candidates([], predict, threshold), [])

    def test_hash_is_stable(self):
        self.assertEqual(shard_of("demo-001"), shard_of("demo-001"))
        self.assertTrue(all(0 <= shard_of(f"id-{i}") < SHARDS for i in range(100)))

    def test_transformer_input(self):
        self.assertEqual(_text("Title", "x" * 700), "Title. " + "x" * 600)

if __name__ == "__main__":
    unittest.main()
