#!/usr/bin/env python3

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import predict_residue_pool_gate as pred


def make_candidate(
    gallery_pos,
    label,
    cluster,
    distance2,
    filter_status,
    threshold_limit=float("inf"),
    threshold_tier="",
    judge=0.5,
    hmm=0.5,
    threshold_confidence="confident(n=0)",
):
    return {
        "rank": gallery_pos + 1,
        "gallery_pos": gallery_pos,
        "id": f"prototype_of_{label}",
        "label": label,
        "cluster": cluster,
        "rep": f"rep_{label}",
        "distance2": distance2,
        "confidence": 0.4,
        "filter_status": filter_status,
        "threshold_limit": threshold_limit,
        "threshold_confidence": threshold_confidence,
        "threshold_tier": threshold_tier,
        "ads_function": f"function_{label}",
        "hmm_score": hmm,
        "hmm_rank": 1,
        "proto_rank": gallery_pos + 1,
        "judge_score": judge,
    }


class PredictAlignmentTests(unittest.TestCase):
    def test_load_thresholds_dictreader_and_required_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "family_thresholds.tsv"
            path.write_text(
                "family_id\tsample_count\tthreshold_strict\tthreshold_moderate\tthreshold_loose\t"
                "strict_confidence\tmoderate_confidence\tloose_confidence\tthreshold_tier\n"
                "cluster_0\t12\t0.1\t0.2\t0.3\tstrict\tmoderate\tloose\tsmall_sample_guarded\n",
                encoding="utf-8",
            )
            loaded = pred.load_thresholds(str(path), require_table=True)
            self.assertEqual(loaded["cluster_0"]["strict"], 0.1)
            self.assertEqual(loaded["cluster_0"]["moderate"], 0.2)
            self.assertEqual(loaded["cluster_0"]["loose"], 0.3)
            self.assertEqual(loaded["cluster_0"]["threshold_tier"], "small_sample_guarded")
            self.assertEqual(loaded["cluster_0"]["strict_confidence"], "strict")

            missing = Path(tmp) / "missing.tsv"
            self.assertEqual(pred.load_thresholds(str(missing)), {})
            with self.assertRaises(FileNotFoundError):
                pred.load_thresholds(str(missing), require_table=True)

            corrupt = Path(tmp) / "corrupt.tsv"
            corrupt.write_text(
                "family_id\tthreshold_strict\tthreshold_moderate\ncluster_0\t0.1\t0.2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pred.load_thresholds(str(corrupt), require_table=True)

            bad_value = Path(tmp) / "bad_value.tsv"
            bad_value.write_text(
                "family_id\tthreshold_strict\tthreshold_moderate\tthreshold_loose\n"
                "cluster_0\t0.1\tnot_a_number\t0.3\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pred.load_thresholds(str(bad_value), require_table=True)

    def test_load_ads_detection_threshold_metadata_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_path = Path(tmp) / "old.tsv"
            old_path.write_text(
                "score_field\tthreshold\tsource\njudge_score\t0.4\tsource_a\n",
                encoding="utf-8",
            )
            old = pred.load_ads_detection_threshold(str(old_path))
            self.assertEqual(old["threshold"], 0.4)
            self.assertEqual(old["score_kind"], "")
            self.assertEqual(old["score_version"], "")

            new_path = Path(tmp) / "new.tsv"
            new_path.write_text(
                "score_field\tscore_kind\tscore_version\tthreshold\tsource\n"
                "judge_score\theuristic_judge\tv2\t0.5\tsource_b\n",
                encoding="utf-8",
            )
            new = pred.load_ads_detection_threshold(str(new_path))
            self.assertEqual(new["score_kind"], "heuristic_judge")
            self.assertEqual(new["score_version"], "v2")

            bad_path = Path(tmp) / "bad.tsv"
            bad_path.write_text(
                "score_field\tscore_kind\tthreshold\njudge_score\tlegacy_unknown\t0.5\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pred.load_ads_detection_threshold(str(bad_path))

            score_only_path = Path(tmp) / "score_only.tsv"
            score_only_path.write_text(
                "score_field\tscore_kind\tscore_version\tdecision_rule\tthreshold\tsource\n"
                "judge_score\theuristic_judge\tfinal_candidate_v1\tscore_only\t0.36\tsource_c\n",
                encoding="utf-8",
            )
            score_only = pred.load_ads_detection_threshold(str(score_only_path))
            self.assertEqual(score_only["decision_rule"], "score_only")
            self.assertEqual(score_only["threshold"], 0.36)

            bad_rule_path = Path(tmp) / "bad_rule.tsv"
            bad_rule_path.write_text(
                "score_field\tscore_kind\tdecision_rule\tthreshold\n"
                "judge_score\theuristic_judge\tpass_gated\t0.36\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                pred.load_ads_detection_threshold(str(bad_rule_path))

    def test_judge_rerank_and_no_reselection_use_single_selected_candidate(self):
        d2 = np.asarray([0.1, 0.2, 0.5], dtype=np.float64)
        probs = np.asarray([0.6, 0.3, 0.1], dtype=np.float64)
        proto_ranks = pred.rank_asc(d2)
        hmm_values = np.asarray([0.0, 0.95, 0.1], dtype=np.float64)
        hmm_ranks = pred.rank_desc(hmm_values)
        hmm_top = int(np.argmax(hmm_values))

        selected_pos = pred.select_best_gallery_pos(
            prototype_top1_gallery_pos=0,
            candidate_positions=[0, 1, 2],
            proto_distances=d2,
            proto_probs=probs,
            proto_ranks=proto_ranks,
            hmm_values=hmm_values,
            hmm_ranks=hmm_ranks,
            hmm_top_pos=hmm_top,
            judge_mode="heuristic",
        )
        self.assertEqual(selected_pos, 1)
        self.assertEqual(
            pred.select_best_gallery_pos(
                prototype_top1_gallery_pos=0,
                candidate_positions=[0, 1, 2],
                proto_distances=d2,
                proto_probs=probs,
                proto_ranks=proto_ranks,
                hmm_values=hmm_values,
                hmm_ranks=hmm_ranks,
                hmm_top_pos=hmm_top,
                judge_mode="off",
            ),
            0,
        )

        candidate_zero = make_candidate(0, 10, "cluster_10", 0.1, "Pass", 0.5, "empirical_n_ge_10", judge=0.61, hmm=0.0)
        candidate_one = make_candidate(1, 11, "cluster_11", 0.2, "Pass", 0.5, "empirical_n_ge_10", judge=0.72, hmm=0.95)
        candidates = [candidate_zero, candidate_one]

        no_reselection = pred.select_final_candidate(candidates, 0, "moderate")
        self.assertEqual(no_reselection["gallery_pos"], 0)
        self.assertEqual(pred.selected_candidate_fields(no_reselection)["cluster"], "cluster_10")

        reranked = pred.select_final_candidate(candidates, selected_pos, "moderate")
        final = pred.selected_candidate_fields(reranked)
        self.assertEqual(reranked["gallery_pos"], 1)
        self.assertEqual(final["label"], 11)
        self.assertEqual(final["cluster"], "cluster_11")
        self.assertEqual(final["judge_score"], candidate_one["judge_score"])
        self.assertNotEqual(final["judge_score"], candidate_zero["judge_score"])
        self.assertEqual(final["hmm_score"], 0.95)

    def test_filter_fallback_only_uses_pass_candidates(self):
        failed = make_candidate(0, 10, "cluster_10", 0.05, "Fail", 0.01)
        no_threshold_lower = make_candidate(1, 11, "cluster_11", 0.01, "NoThreshold")
        pass_far = make_candidate(2, 12, "cluster_12", 0.20, "Pass", 0.5)
        pass_closer = make_candidate(3, 13, "cluster_13", 0.15, "Pass", 0.5)
        selected = pred.select_final_candidate(
            [failed, no_threshold_lower, pass_far, pass_closer], 0, "moderate"
        )
        self.assertEqual(selected["gallery_pos"], 3)
        self.assertEqual(selected["filter_status"], "Pass")
        self.assertEqual(pred.selected_candidate_fields(selected)["cluster"], "cluster_13")

    def test_no_pass_candidate_does_not_fallback_to_no_threshold(self):
        failed = make_candidate(0, 10, "cluster_10", 0.05, "Fail", 0.01)
        no_threshold = make_candidate(1, 11, "cluster_11", 0.01, "NoThreshold")
        selected = pred.select_final_candidate([failed, no_threshold], 0, "moderate")
        self.assertEqual(selected["gallery_pos"], 0)
        self.assertEqual(selected["filter_status"], "Fail")

    def test_ads_detection_candidate_is_frozen_before_family_fallback(self):
        pass_lower = make_candidate(0, 10, "cluster_10", 0.02, "Pass", 0.05, "empirical_n_ge_10", judge=0.45)
        high_fail = make_candidate(1, 11, "cluster_11", 0.30, "Fail", 0.05, "empirical_n_ge_10", judge=0.80)
        candidates = [pass_lower, high_fail]

        detection = pred.select_ads_detection_candidate(candidates, 1)
        self.assertEqual(detection["gallery_pos"], 1)
        self.assertEqual(detection["cluster"], "cluster_11")
        self.assertEqual(detection["judge_score"], 0.80)

        final = pred.select_final_candidate(candidates, 1, "moderate")
        self.assertEqual(final["gallery_pos"], 0)
        fields = pred.selected_candidate_fields(final)
        self.assertEqual(fields["cluster"], "cluster_10")
        self.assertEqual(fields["filter_status"], "Pass")

    def test_reliability_dual_axis_grades(self):
        base = dict(
            ads_detection_score=2.0,
            ads_detection_threshold=1.0,
            ads_detection_status="ADS_candidate",
            filter_status="Pass",
            pred_distance2=0.1,
            threshold_limit=0.2,
            confidence=0.5,
            hmm_score=0.9,
            nearest_label=3,
            pred_label=3,
            gallery_size=100,
        )
        self.assertEqual(
            pred.prediction_reliability_level(
                **base, threshold_tier="empirical_n_ge_10", filter_mode="moderate"
            ),
            "A_high",
        )
        for tier in ("small_sample_guarded", "singleton_guarded", "unknown_tier", ""):
            self.assertEqual(
                pred.prediction_reliability_level(
                    **base, threshold_tier=tier, filter_mode="moderate"
                ),
                "B_moderate",
            )
        self.assertEqual(
            pred.prediction_reliability_level(
                **base, threshold_tier="empirical_n_ge_10", filter_mode="none"
            ),
            "B_moderate",
        )
        no_threshold = dict(base)
        no_threshold.update(
            filter_status="NoThreshold",
            pred_distance2=0.1,
            threshold_limit=float("inf"),
        )
        self.assertEqual(
            pred.prediction_reliability_level(
                **no_threshold, threshold_tier="empirical_n_ge_10", filter_mode="moderate"
            ),
            "B_moderate",
        )
        family_fail = dict(base)
        family_fail.update(filter_status="Fail", pred_distance2=0.5)
        self.assertEqual(
            pred.prediction_reliability_level(
                **family_fail, threshold_tier="empirical_n_ge_10", filter_mode="moderate"
            ),
            "C_low",
        )
        for status in ("Unknown_or_non_ADS", "NotCalibrated"):
            non_ads = dict(base)
            non_ads.update(ads_detection_status=status)
            self.assertEqual(
                pred.prediction_reliability_level(
                    **non_ads, threshold_tier="empirical_n_ge_10", filter_mode="moderate"
                ),
                "D_very_low",
            )

    def test_filter_output_results_dual_axis_policies(self):
        def make_result(qid, ads_status, filter_status):
            return {
                "query_id": qid,
                "ads_detection_status": ads_status,
                "filter_status": filter_status,
            }

        results = [
            make_result("q_high_fail", "ADS_candidate", "Fail"),
            make_result("q_high_pass", "ADS_candidate", "Pass"),
            make_result("q_low_pass", "Unknown_or_non_ADS", "Pass"),
            make_result("q_uncalibrated", "NotCalibrated", "Pass"),
        ]
        self.assertEqual(
            [r["query_id"] for r in pred.filter_output_results(results, "moderate")],
            ["q_high_fail", "q_high_pass"],
        )
        self.assertEqual(
            [r["query_id"] for r in pred.filter_output_results(results, "moderate", "ads_candidate")],
            ["q_high_fail", "q_high_pass"],
        )
        self.assertEqual(
            [r["query_id"] for r in pred.filter_output_results(results, "moderate", "family_supported")],
            ["q_high_pass"],
        )
        with self.assertRaises(ValueError):
            pred.filter_output_results(results, "moderate", "bogus")

    def test_all_results_tsv_is_complete_full_precision_and_consistent_with_selected_candidate(self):
        candidate = make_candidate(
            2,
            21,
            "cluster_21",
            0.12345678901234566,
            "Pass",
            0.9876543210987654,
            "empirical_n_ge_10",
            judge=0.5123456789012345,
            hmm=0.8765432109876543,
        )
        selected = pred.select_final_candidate([candidate], 2, "moderate")
        final = pred.selected_candidate_fields(selected)
        result_pass = {
            "query_id": "q_pass",
            "mode": "prototype",
            "closest_member": "instance_1",
            "pred_id": final["id"],
            "pred_label": final["label"],
            "pred_cluster": final["cluster"],
            "pred_cluster_rep": final["rep"],
            "pred_distance2": final["distance2"],
            "confidence": final["confidence"],
            "filter_mode": "moderate",
            "threshold_confidence": final["threshold_confidence"],
            "filter_status": final["filter_status"],
            "threshold_limit": final["threshold_limit"],
            "threshold_tier": final["threshold_tier"],
            "nearest_sequence_id": "instance_1",
            "nearest_sequence_label": 21,
            "nearest_sequence_distance2": 0.1111111111111111,
            "nearest_sequence_function_summary": "summary",
            "pred_ads_function": final["ads_function"],
            "hmm_gate": 0.9,
            "esm_gate": 0.8,
            "hmm_score": final["hmm_score"],
            "judge_score": final["judge_score"],
            "prototype_source": "prototype",
            "ads_detection_score": final["judge_score"],
            "ads_detection_threshold": 0.36294882971887543,
            "ads_detection_status": "ADS_candidate",
            "ads_detection_threshold_source": "calibration",
            "ads_detection_threshold_mode": "global",
            "ads_detection_threshold_rule": "global_threshold",
            "ads_detection_threshold_cluster": final["cluster"],
            "prediction_reliability": "A_high",
            "cluster_func_values": {"note": "audit"},
            "topk": [selected],
        }
        result_fail = dict(result_pass)
        result_fail.update(
            query_id="q_fail",
            pred_cluster="cluster_99",
            filter_status="Fail",
            ads_detection_status="Unknown_or_non_ADS",
            prediction_reliability="D_very_low",
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all_results.tsv"
            pred.write_all_results_tsv(str(path), [result_pass, result_fail], ["note"])
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                rows = list(reader)
                fieldnames = reader.fieldnames

        required_columns = {
            "query_id", "pred_cluster", "pred_label", "pred_distance2", "filter_status",
            "threshold_tier", "ads_detection_score", "ads_detection_threshold",
            "ads_detection_status", "ads_detection_threshold_mode",
            "ads_detection_threshold_rule", "ads_detection_threshold_cluster",
            "prediction_reliability", "cluster_func_note",
        }
        self.assertTrue(required_columns.issubset(set(fieldnames)))
        self.assertEqual([row["query_id"] for row in rows], ["q_pass", "q_fail"])
        row = rows[0]
        self.assertEqual(row["pred_cluster"], final["cluster"])
        self.assertEqual(int(row["pred_label"]), final["label"])
        self.assertEqual(row["pred_distance2"], repr(float(final["distance2"])))
        self.assertNotEqual(row["pred_distance2"], f"{final['distance2']:.6f}")
        self.assertEqual(float(row["pred_distance2"]), final["distance2"])
        self.assertEqual(row["threshold_tier"], final["threshold_tier"])
        self.assertEqual(row["ads_detection_score"], repr(float(final["judge_score"])))
        self.assertEqual(float(row["ads_detection_threshold"]), result_pass["ads_detection_threshold"])
        self.assertEqual(row["ads_detection_status"], "ADS_candidate")
        self.assertEqual(row["ads_detection_threshold_mode"], "global")
        self.assertEqual(row["ads_detection_threshold_rule"], "global_threshold")
        self.assertEqual(row["ads_detection_threshold_cluster"], final["cluster"])
        self.assertEqual(row["prediction_reliability"], "A_high")
        self.assertEqual(row["cluster_func_note"], "audit")

        filtered = pred.filter_output_results([result_pass, result_fail], "moderate")
        self.assertEqual([item["query_id"] for item in filtered], ["q_pass"])


if __name__ == "__main__":
    unittest.main()
