import unittest

from benchmarks.analyze_results import analyze, percentile


class AnalysisTests(unittest.TestCase):
    def test_percentile_interpolates_and_handles_empty(self):
        self.assertEqual(percentile([], 0.5), None)
        self.assertEqual(percentile([1.0, 3.0], 0.5), 2.0)

    def test_summary_excludes_warmups_and_uses_measured_gpu_window(self):
        records = [
            {"record_type": "manifest", "run_id": "r1"},
            {"record_type": "request", "case_id": "c", "concurrency": 2, "warmup": True,
             "status_code": 200, "error": None, "started_elapsed_seconds": 0.0,
             "ended_elapsed_seconds": 0.5, "ttft_seconds": 0.2, "tpot_seconds": 0.1,
             "end_to_end_seconds": 0.5, "output_tokens": 4},
            {"record_type": "request", "case_id": "c", "concurrency": 2, "warmup": False,
             "status_code": 200, "error": None, "started_elapsed_seconds": 1.0,
             "ended_elapsed_seconds": 3.0, "ttft_seconds": 0.5, "tpot_seconds": 0.2,
             "end_to_end_seconds": 2.0, "output_tokens": 10},
            {"record_type": "request", "case_id": "c", "concurrency": 2, "warmup": False,
             "status_code": 200, "error": None, "started_elapsed_seconds": 1.1,
             "ended_elapsed_seconds": 4.1, "ttft_seconds": 1.0, "tpot_seconds": 0.3,
             "end_to_end_seconds": 3.0, "output_tokens": 20},
            {"record_type": "request", "case_id": "c", "concurrency": 2, "warmup": False,
             "status_code": 500, "error": "HTTPError", "started_elapsed_seconds": 1.5,
             "ended_elapsed_seconds": 2.0, "ttft_seconds": None, "tpot_seconds": None,
             "end_to_end_seconds": 0.5, "output_tokens": None},
            {"record_type": "gpu_sample", "elapsed_seconds": 1.5,
             "gpu_utilization_percent": 50.0, "gpu_memory_used_mib": 500.0},
            {"record_type": "gpu_sample", "elapsed_seconds": 3.5,
             "gpu_utilization_percent": 75.0, "gpu_memory_used_mib": 600.0},
        ]
        _, rows = analyze(records)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["requests_total"], 3)
        self.assertEqual(row["requests_successful"], 2)
        self.assertAlmostEqual(row["error_rate"], 1 / 3)
        self.assertEqual(row["e2e_p50_seconds"], 2.5)
        self.assertAlmostEqual(row["request_throughput_rps"], 2 / 3.1)
        self.assertAlmostEqual(row["output_tokens_per_second"], 30 / 3.1)
        self.assertEqual(row["gpu_utilization_mean_percent"], 62.5)
        self.assertEqual(row["gpu_memory_peak_mib"], 600.0)


if __name__ == "__main__":
    unittest.main()
