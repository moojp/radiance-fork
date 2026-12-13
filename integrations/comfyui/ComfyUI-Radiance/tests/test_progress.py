import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import Pace, fmt_secs, leading, progress_line


class TestLeading(unittest.TestCase):
    def test_counts_the_connected_inputs_at_the_front(self):
        self.assertEqual(leading(["a", "b", None, None], "image"), 2)
        self.assertEqual(leading(["a", "b"], "image"), 2)
        self.assertEqual(leading([None, None], "image"), 0)

    def test_gap_is_refused_and_names_both_inputs(self):
        with self.assertRaises(ValueError) as cm:
            leading(["a", None, "c"], "image")
        self.assertIn("image_3 is connected but image_2 is not", str(cm.exception))


class TestFmtSecs(unittest.TestCase):
    def test_whole_seconds_below_ninety(self):
        self.assertEqual(fmt_secs(0), "0s")
        self.assertEqual(fmt_secs(89.4), "89s")

    def test_minutes_and_seconds_from_ninety(self):
        self.assertEqual(fmt_secs(90), "1m 30s")
        self.assertEqual(fmt_secs(125.6), "2m 06s")

    def test_negative_is_zero(self):
        self.assertEqual(fmt_secs(-3), "0s")


class TestPace(unittest.TestCase):
    def test_no_rate_until_two_steps_after_the_first(self):
        p = Pace()
        self.assertIsNone(p.update({"steps_done": 0}, 0.0))   # encoders: not a step yet
        self.assertIsNone(p.update({"steps_done": 1}, 10.0))  # the clock starts here
        self.assertIsNone(p.update({"steps_done": 2}, 14.0))  # one step is not enough

    def test_rate_over_two_steps_then_smoothed(self):
        p = Pace()
        p.update({"steps_done": 1}, 10.0)
        self.assertAlmostEqual(p.update({"steps_done": 3}, 18.0), 4.0)  # 8 s over 2 steps
        self.assertAlmostEqual(p.update({"steps_done": 5}, 22.0), 0.4 * 2.0 + 0.6 * 4.0)

    def test_job_without_step_count_keeps_the_last_rate(self):
        p = Pace()
        p.update({"steps_done": 1}, 0.0)
        p.update({"steps_done": 3}, 6.0)
        self.assertAlmostEqual(p.update({"status": "in_progress"}, 9.0), 3.0)


class TestProgressLine(unittest.TestCase):
    def test_queued(self):
        self.assertEqual(progress_line({"status": "queued"}, 12, None), "queued, elapsed 12s")

    def test_running_with_steps_pace_and_eta(self):
        job = {"status": "in_progress", "progress": 40, "steps_done": 10, "steps_total": 25}
        self.assertEqual(progress_line(job, 95, 4.0),
                         "40%, step 10/25, 4.0 s/step, eta ~60s and the decode, elapsed 1m 35s")

    def test_all_steps_done_is_decoding(self):
        job = {"status": "in_progress", "progress": 96, "steps_done": 25, "steps_total": 25}
        self.assertEqual(progress_line(job, 100, 4.0),
                         "96%, step 25/25, 4.0 s/step, decoding, elapsed 1m 40s")

    def test_job_without_progress_or_steps(self):
        self.assertEqual(progress_line({"status": "in_progress"}, 5, None), "0%, elapsed 5s")


if __name__ == "__main__":
    unittest.main()
