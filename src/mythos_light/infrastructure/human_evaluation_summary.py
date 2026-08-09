from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, cast

from mythos_light.domain.models import (
    HumanEvaluationSummaryConfig,
    HumanEvaluationSummaryResult,
)
from mythos_light.domain.runtime import HumanEvaluationSummaryEngine
from mythos_light.infrastructure.visual_regression_suite import sha256_file

SCORE_FIELDS = (
    "realism_1_5",
    "task_success_1_5",
    "boundary_continuity_1_5",
    "semantic_consistency_1_5",
    "pose_preservation_1_5",
)
ALLOWED_FAILURE_FLAGS = frozenset(
    {
        "deformation",
        "boundary",
        "texture",
        "wrong_object",
        "residual_object",
        "pose",
        "anatomy",
        "artifact",
    }
)


@dataclass(frozen=True, slots=True)
class HumanRating:
    review_id: str
    regression_id: str
    reviewer_id: str
    task: str
    item_class: str
    scores: dict[str, int]
    failure_flags: tuple[str, ...]

    @property
    def composite(self) -> float:
        return sum(self.scores.values()) / len(self.scores)


def _bootstrap_mean_ci(
    values: list[float], seed: int, resamples: int
) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], values[0]
    generator = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    )
    lower = means[round(0.025 * (resamples - 1))]
    upper = means[round(0.975 * (resamples - 1))]
    return lower, upper


def _score_summary(
    ratings: list[HumanRating],
    score_field: str | None,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    by_item: dict[str, list[float]] = defaultdict(list)
    raw: list[float] = []
    for rating in ratings:
        value = (
            rating.composite
            if score_field is None
            else float(rating.scores[score_field])
        )
        by_item[rating.regression_id].append(value)
        raw.append(value)
    item_means = [sum(values) / len(values) for values in by_item.values()]
    lower, upper = _bootstrap_mean_ci(item_means, seed, resamples)
    result: dict[str, Any] = {
        "items": len(item_means),
        "ratings": len(raw),
        "mean": sum(item_means) / len(item_means),
        "ci95": [lower, upper],
    }
    if score_field is not None:
        counts = Counter(int(value) for value in raw)
        result["distribution"] = {str(score): counts[score] for score in range(1, 6)}
    return result


def summarize_rating_group(
    ratings: list[HumanRating], seed: int, resamples: int
) -> dict[str, Any]:
    if not ratings:
        raise ValueError("No se puede resumir un grupo vacío.")
    scores = {
        field: _score_summary(ratings, field, seed + index, resamples)
        for index, field in enumerate(SCORE_FIELDS)
    }
    flags = Counter(flag for rating in ratings for flag in rating.failure_flags)
    return {
        "composite": _score_summary(ratings, None, seed + 100, resamples),
        "scores": scores,
        "failure_flags": dict(sorted(flags.items())),
    }


def inter_rater_agreement(ratings: list[HumanRating]) -> dict[str, Any]:
    reviewers = {rating.reviewer_id for rating in ratings}
    if len(reviewers) < 2:
        return {
            "available": False,
            "reason": "Se necesitan al menos dos evaluadores.",
        }
    by_item: dict[str, list[HumanRating]] = defaultdict(list)
    for rating in ratings:
        by_item[rating.regression_id].append(rating)
    result: dict[str, Any] = {"available": True, "dimensions": {}}
    all_pairs: list[tuple[int, int]] = []
    for field in SCORE_FIELDS:
        pairs = [
            (first.scores[field], second.scores[field])
            for item_ratings in by_item.values()
            for first, second in combinations(item_ratings, 2)
        ]
        all_pairs.extend(pairs)
        result["dimensions"][field] = _pair_agreement(pairs)
    result["overall"] = _pair_agreement(all_pairs)
    return result


def _pair_agreement(pairs: list[tuple[int, int]]) -> dict[str, float | int]:
    if not pairs:
        return {"comparisons": 0, "exact": 0.0, "within_one_point": 0.0}
    return {
        "comparisons": len(pairs),
        "exact": sum(first == second for first, second in pairs) / len(pairs),
        "within_one_point": sum(abs(first - second) <= 1 for first, second in pairs)
        / len(pairs),
    }


class CsvHumanEvaluationSummaryEngine(HumanEvaluationSummaryEngine):
    """Valida planillas ciegas y revela su identidad sólo para agregarlas."""

    def summarize(
        self, config: HumanEvaluationSummaryConfig
    ) -> HumanEvaluationSummaryResult:
        if config.output_directory.exists():
            raise ValueError(
                f"El output_directory ya existe: {config.output_directory}. "
                "Usa un directorio de resumen nuevo."
            )
        mapping_payload = cast(
            dict[str, Any],
            json.loads(config.review_mapping_path.read_text(encoding="utf-8")),
        )
        regression_payload = cast(
            dict[str, Any],
            json.loads(config.regression_results_path.read_text(encoding="utf-8")),
        )
        identities = self._identities(mapping_payload, regression_payload)
        ratings = self._load_all_scores(config.scores_paths, identities)
        overall = summarize_rating_group(
            ratings, config.seed, config.bootstrap_resamples
        )
        per_task = self._group_summaries(
            ratings,
            key=lambda rating: rating.task,
            seed=config.seed + 1_000,
            resamples=config.bootstrap_resamples,
        )
        per_class = self._group_summaries(
            ratings,
            key=lambda rating: f"{rating.task}:{rating.item_class}",
            seed=config.seed + 2_000,
            resamples=config.bootstrap_resamples,
        )
        per_reviewer = self._group_summaries(
            ratings,
            key=lambda rating: rating.reviewer_id,
            seed=config.seed + 3_000,
            resamples=config.bootstrap_resamples,
        )
        reviewers = sorted({rating.reviewer_id for rating in ratings})
        summary_payload = {
            "schema_version": 1,
            "purpose": "development human evaluation; not an inference contract",
            "suite_fingerprint": regression_payload.get("suite_fingerprint"),
            "checkpoint_sha256": regression_payload.get("checkpoint_sha256"),
            "sources": {
                "review_mapping": {
                    "path": str(config.review_mapping_path),
                    "sha256": sha256_file(config.review_mapping_path),
                },
                "regression_results": {
                    "path": str(config.regression_results_path),
                    "sha256": sha256_file(config.regression_results_path),
                },
                "scores": [
                    {"path": str(path), "sha256": sha256_file(path)}
                    for path in config.scores_paths
                ],
            },
            "coverage": {
                "items": len(identities),
                "reviewers": len(reviewers),
                "ratings": len(ratings),
                "ratings_expected": len(identities) * len(reviewers),
                "complete": len(ratings) == len(identities) * len(reviewers),
            },
            "bootstrap": {
                "unit": "item after averaging reviewers",
                "resamples": config.bootstrap_resamples,
                "seed": config.seed,
            },
            "overall": overall,
            "per_task": per_task,
            "per_class": per_class,
            "per_reviewer": per_reviewer,
            "inter_rater_agreement": inter_rater_agreement(ratings),
        }
        config.output_directory.mkdir(parents=True)
        summary_path = config.output_directory / "human-evaluation-summary.json"
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return HumanEvaluationSummaryResult(
            summary_path=summary_path,
            items=len(identities),
            reviewers=len(reviewers),
            ratings=len(ratings),
            overall_score=float(overall["composite"]["mean"]),
        )

    @staticmethod
    def _identities(
        mapping_payload: dict[str, Any], regression_payload: dict[str, Any]
    ) -> dict[str, dict[str, str]]:
        mapping_records = cast(list[dict[str, Any]], mapping_payload.get("mapping", []))
        result_records = cast(list[dict[str, Any]], regression_payload.get("items", []))
        results = {str(record["regression_id"]): record for record in result_records}
        if not mapping_records or not results:
            raise ValueError("El mapa o los resultados de regresión están vacíos.")
        if len(results) != len(result_records):
            raise ValueError("Los resultados contienen regression_id duplicados.")
        if not regression_payload.get("suite_fingerprint") or not regression_payload.get(
            "checkpoint_sha256"
        ):
            raise ValueError("Los resultados no identifican suite y checkpoint.")
        identities: dict[str, dict[str, str]] = {}
        regression_ids: set[str] = set()
        for record in mapping_records:
            review_id = str(record["review_id"])
            regression_id = str(record["regression_id"])
            if review_id in identities or regression_id in regression_ids:
                raise ValueError("El mapa ciego contiene identificadores duplicados.")
            if regression_id not in results:
                raise ValueError(f"Falta {regression_id} en regression-results.json.")
            result = results[regression_id]
            task = str(result["task"])
            if str(record.get("task", task)) != task:
                raise ValueError(f"La tarea de {regression_id} no coincide entre artefactos.")
            identities[review_id] = {
                "regression_id": regression_id,
                "task": task,
                "class": str(result.get("class", "unknown")),
            }
            regression_ids.add(regression_id)
        if regression_ids != set(results):
            raise ValueError("El mapa ciego no cubre todos los resultados de regresión.")
        return identities

    @classmethod
    def _load_all_scores(
        cls,
        paths: tuple[Path, ...],
        identities: dict[str, dict[str, str]],
    ) -> list[HumanRating]:
        ratings: list[HumanRating] = []
        reviewer_sources: dict[str, Path] = {}
        for path in paths:
            file_ratings = cls._load_score_file(path, identities)
            reviewers = {rating.reviewer_id for rating in file_ratings}
            if len(reviewers) != 1:
                raise ValueError(f"{path}: cada planilla debe pertenecer a un evaluador.")
            reviewer = next(iter(reviewers))
            if reviewer in reviewer_sources:
                raise ValueError(
                    f"El reviewer_id {reviewer!r} aparece en {reviewer_sources[reviewer]} "
                    f"y {path}."
                )
            reviewer_sources[reviewer] = path
            ratings.extend(file_ratings)
        return ratings

    @staticmethod
    def _load_score_file(
        path: Path, identities: dict[str, dict[str, str]]
    ) -> list[HumanRating]:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"review_id", "reviewer_id", "failure_flags", *SCORE_FIELDS}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                missing = sorted(required - set(reader.fieldnames or ()))
                raise ValueError(f"{path}: faltan columnas: {', '.join(missing)}")
            ratings: list[HumanRating] = []
            seen: set[str] = set()
            for line, row in enumerate(reader, start=2):
                review_id = str(row.get("review_id") or "").strip()
                if not review_id and not any(str(value or "").strip() for value in row.values()):
                    continue
                if review_id not in identities:
                    raise ValueError(f"{path}:{line}: review_id desconocido: {review_id}")
                if review_id in seen:
                    raise ValueError(f"{path}:{line}: review_id duplicado: {review_id}")
                reviewer_id = str(row.get("reviewer_id") or "").strip()
                if not reviewer_id:
                    raise ValueError(f"{path}:{line}: reviewer_id es obligatorio.")
                scores = {
                    field: _parse_score(path, line, field, row.get(field))
                    for field in SCORE_FIELDS
                }
                flags = _parse_flags(path, line, row.get("failure_flags"))
                identity = identities[review_id]
                ratings.append(
                    HumanRating(
                        review_id=review_id,
                        regression_id=identity["regression_id"],
                        reviewer_id=reviewer_id,
                        task=identity["task"],
                        item_class=identity["class"],
                        scores=scores,
                        failure_flags=flags,
                    )
                )
                seen.add(review_id)
        missing_ids = sorted(set(identities) - seen)
        if missing_ids:
            preview = ", ".join(missing_ids[:5])
            raise ValueError(
                f"{path}: faltan {len(missing_ids)} casos; primeros: {preview}."
            )
        return ratings

    @staticmethod
    def _group_summaries(
        ratings: list[HumanRating],
        key: Callable[[HumanRating], str],
        seed: int,
        resamples: int,
    ) -> dict[str, Any]:
        groups: dict[str, list[HumanRating]] = defaultdict(list)
        for rating in ratings:
            groups[str(key(rating))].append(rating)
        return {
            name: summarize_rating_group(values, seed + index, resamples)
            for index, (name, values) in enumerate(sorted(groups.items()))
        }


def _parse_score(path: Path, line: int, field: str, raw: Any) -> int:
    value = str(raw or "").strip()
    try:
        score = int(value)
    except ValueError as exc:
        raise ValueError(f"{path}:{line}: {field} debe ser un entero de 1 a 5.") from exc
    if not 1 <= score <= 5:
        raise ValueError(f"{path}:{line}: {field} debe estar entre 1 y 5.")
    return score


def _parse_flags(path: Path, line: int, raw: Any) -> tuple[str, ...]:
    values = tuple(
        value.strip().lower() for value in str(raw or "").split(";") if value.strip()
    )
    unknown = sorted(set(values) - ALLOWED_FAILURE_FLAGS)
    if unknown:
        raise ValueError(
            f"{path}:{line}: failure_flags desconocidos: {', '.join(unknown)}"
        )
    return tuple(dict.fromkeys(values))
