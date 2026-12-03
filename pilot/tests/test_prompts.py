import unittest

from bts_audit.prompts import parse_answer, parse_forecast


class TestTruncatedJsonSalvage(unittest.TestCase):
    options = ["option A", "option B", "option C", "option D"]

    def test_answer_is_salvaged_when_outer_json_is_cut_off(self):
        raw = (
            '{"answer":"C","confidence":0.75,'
            '"distribution":{"A":0.25,"B":0.0,"C":0.75,"D":0.25},'
            '"rationale":"The evidence points to C but the answer was cut'
        )
        parsed = parse_answer(raw, self.options)

        self.assertIsNone(parsed.error)
        self.assertEqual(parsed.answer, 2)
        self.assertEqual(parsed.confidence, 0.75)
        self.assertAlmostEqual(parsed.distribution[2], 0.6)

    def test_forecast_is_salvaged_when_outer_json_is_cut_off(self):
        raw = (
            '{"forecast":{"A":0.1,"B":0.2,"C":0.5,"D":0.2},'
            '"rationale":"cut off before the closing brace'
        )
        vec, error = parse_forecast(raw, self.options)

        self.assertIsNone(error)
        self.assertEqual(len(vec), 4)
        self.assertAlmostEqual(vec[2], 0.5)


if __name__ == "__main__":
    unittest.main()
