import csv
import json
from pathlib import Path

import pytest

from mythos_light.application.summarize_human_evaluation import (
    SummarizeHumanEvaluation,
)
from mythos_light.domain.models import HumanEvaluationSummaryConfig
from mythos_light.infrastructure.human_evaluation_summary import (
    SCORE_FIELDS,
    CsvHumanEvaluationSummaryEngine,
    HumanRating,
    inter_rater_agreement,
    summarize_rating_group,
)


def _evaluation_artifacts(root: Path) -> tuple[Path, Path]:
    mapping = root / "review-mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "mapping": [
                    {
                        "review_id": "review-00001",
                        "regression_id": "R000002",
                        "task": "remove",
                    },
                    {
                        "review_id": "review-00002",
                        "regression_id": "R000001",
                        "task": "inpaint",
                    },
                ]
            }
        )
    )
    results = root / "regression-results.json"
    results.write_text(
        json.dumps(
            {
                "suite_fingerprint": "suite-123",
                "checkpoint_sha256": "checkpoint-456",
                "items": [
                    {"regression_id": "R000001", "task": "inpaint", "class": "none"},
                    {"regression_id": "R000002", "task": "remove", "class": "shirt"},
                ],
            }
        )
    )
    return mapping, results


def _scores(
    path: Path,
    reviewer: str,
    first_score: int,
    second_score: int,
    first_flags: str = "",
) -> Path:
    fields = ["review_id", *SCORE_FIELDS, "failure_flags", "reviewer_id", "comments"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for review_id, score, flags in (
            ("review-00001", first_score, first_flags),
            ("review-00002", second_score, ""),
        ):
            writer.writerow(
                {
                    "review_id": review_id,
                    **{field: score for field in SCORE_FIELDS},
                    "failure_flags": flags,
                    "reviewer_id": reviewer,
                    "comments": "",
                }
            )
    return path


def test_summary_combines_reviewers_by_item_and_reports_agreement(tmp_path: Path) -> None:
    mapping, results = _evaluation_artifacts(tmp_path)
    first = _scores(tmp_path / "reviewer-a.csv", "reviewer-a", 2, 4, "boundary")
    second = _scores(tmp_path / "reviewer-b.csv", "reviewer-b", 3, 4)

    result = SummarizeHumanEvaluation(CsvHumanEvaluationSummaryEngine()).execute(
        HumanEvaluationSummaryConfig(
            scores_paths=(first, second),
            review_mapping_path=mapping,
            regression_results_path=results,
            output_directory=tmp_path / "summary",
            bootstrap_resamples=200,
            seed=7,
        )
    )

    payload = json.loads(result.summary_path.read_text())
    assert result.items == 2
    assert result.reviewers == 2
    assert result.ratings == 4
    assert result.overall_score == pytest.approx(3.25)
    assert payload["coverage"]["complete"] is True
    assert payload["overall"]["failure_flags"] == {"boundary": 1}
    assert set(payload["per_task"]) == {"inpaint", "remove"}
    assert set(payload["per_class"]) == {"inpaint:none", "remove:shirt"}
    assert payload["inter_rater_agreement"]["overall"]["within_one_point"] == 1.0
    assert payload["sources"]["scores"][0]["sha256"]


def test_incomplete_or_unknown_scores_are_rejected(tmp_path: Path) -> None:
    mapping, results = _evaluation_artifacts(tmp_path)
    scores = _scores(tmp_path / "scores.csv", "reviewer", 3, 4, "invented_flag")
    config = HumanEvaluationSummaryConfig(
        scores_paths=(scores,),
        review_mapping_path=mapping,
        regression_results_path=results,
        output_directory=tmp_path / "summary",
        bootstrap_resamples=100,
    )

    with pytest.raises(ValueError, match="failure_flags desconocidos"):
        SummarizeHumanEvaluation(CsvHumanEvaluationSummaryEngine()).execute(config)

    with scores.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = rows[:1]
    rows[0]["failure_flags"] = ""
    with scores.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="faltan 1 casos"):
        SummarizeHumanEvaluation(CsvHumanEvaluationSummaryEngine()).execute(config)


def test_group_summary_clusters_repeated_reviews_by_item() -> None:
    ratings = [
        HumanRating("a", "R1", "one", "remove", "shirt", {field: 1 for field in SCORE_FIELDS}, ()),
        HumanRating("a", "R1", "two", "remove", "shirt", {field: 5 for field in SCORE_FIELDS}, ()),
        HumanRating("b", "R2", "one", "remove", "shirt", {field: 5 for field in SCORE_FIELDS}, ()),
        HumanRating("b", "R2", "two", "remove", "shirt", {field: 5 for field in SCORE_FIELDS}, ()),
    ]

    summary = summarize_rating_group(ratings, seed=2, resamples=100)
    agreement = inter_rater_agreement(ratings)

    assert summary["composite"]["items"] == 2
    assert summary["composite"]["ratings"] == 4
    assert summary["composite"]["mean"] == 4.0
    assert agreement["overall"]["exact"] == 0.5


def test_summary_use_case_requires_unique_existing_score_files(tmp_path: Path) -> None:
    mapping, results = _evaluation_artifacts(tmp_path)
    scores = _scores(tmp_path / "scores.csv", "reviewer", 3, 4)

    with pytest.raises(ValueError, match="dos veces"):
        SummarizeHumanEvaluation(CsvHumanEvaluationSummaryEngine()).execute(
            HumanEvaluationSummaryConfig(
                scores_paths=(scores, scores),
                review_mapping_path=mapping,
                regression_results_path=results,
                output_directory=tmp_path / "summary",
            )
        )
