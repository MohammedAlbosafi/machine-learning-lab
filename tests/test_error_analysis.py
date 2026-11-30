from digit_recognition.error_analysis import analyze_errors, summarize_errors


def test_confusion_orientation_and_counts():
    report = summarize_errors([0, 1, 1, 2], [0, 2, 2, 1])
    assert report["confusion_matrix"][1][2] == 2
    assert report["error_count"] == 3
    assert report["common_confusions"][0] == {
        "actual": 1, "predicted": 2, "count": 2
    }
    assert report["metrics"]["1"]["recall"] == 0


def test_analysis_covers_training_partition():
    report = analyze_errors()
    assert report["sample_count"] == 1437
    assert sum(map(sum, report["confusion_matrix"])) == 1437
    assert len(report["labels"]) == 10
    assert sum(item["count"] for item in report["common_confusions"]) == report["error_count"]
