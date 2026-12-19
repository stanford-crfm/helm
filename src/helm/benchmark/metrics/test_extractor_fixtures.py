"""Extractor conformance fixtures for https://github.com/stanford-crfm/helm/issues/4398 (fixture set version 1).

Each line of extractor_fixtures/<class>.jsonl is one published instance from the public HELM outputs
(gs://crfm-helm-public) whose output states an answer in a form that the scenario's metric does not score as
stated. The test passes the published output and the reference to HELM's own metric function and compares the
score with the answer the output states. extractor_fixtures/README.md describes the classes and the fields.

The classes in OPEN_CLASSES are scored differently today, so their cases are marked xfail(strict=True). When a
metric change makes a case score as stated, pytest reports it as XPASS(strict) and the run fails: that is the
signal to remove the class from OPEN_CLASSES. If a form is out of scope by design, delete its class file instead.
"""

import json
import os
from typing import Any, Callable, Dict, List, Set, Tuple

import pytest

from helm.benchmark.metrics.evaluate_reference_metrics import (
    exact_match,
    final_number_exact_match,
    quasi_exact_match,
)
from helm.benchmark.metrics.gpqa_chain_of_thought_metric import extract_answer

FIXTURES_DIR: str = os.path.join(os.path.dirname(__file__), "extractor_fixtures")
ISSUE: str = "https://github.com/stanford-crfm/helm/issues/4398"
FIELDS: Set[str] = {
    "case",
    "leaderboard",
    "release",
    "suite",
    "run",
    "instance_id",
    "train_trial_index",
    "metric",
    "reference",
    "output",
    "output_cut",
    "published_score",
    "stated_answer",
    "score_as_stated",
}


def chain_of_thought_correctness(gold: str, pred: str) -> float:
    """The score GPQAChainOfThoughtMetric gives: 1 if the extracted letter is the correct option, else 0."""
    return 1 if extract_answer(pred) == gold else 0


METRICS: Dict[str, Callable[[str, str], float]] = {
    "chain_of_thought_correctness": chain_of_thought_correctness,
    "exact_match": exact_match,
    "final_number_exact_match": final_number_exact_match,
    "quasi_exact_match": quasi_exact_match,
}

# Classes whose cases the current metrics do not score as stated, with the form each one covers.
OPEN_CLASSES: Dict[str, str] = {
    "answer_colon": "MMLU-Pro: 'Answer: X' is not extracted",
    "answer_is_variants": "MMLU-Pro: 'the answer is' followed by a colon, a line break or bold markup is not extracted",
    "answer_then_continues": "GSM8K: 'The answer is N.' is followed by more text and the last number of that text is read",
    "boxed_letter": "MMLU-Pro: \\boxed{X} is not extracted",
    "comma_read_as_number": "GSM8K: a lone comma is read as the final number",
    "label_then_explanation": "LegalBench: the label is followed by a mark and an explanation",
    "label_then_line_break": "SEA-HELM: the label is followed by a line break and more text",
    "last_vs_first_statement": "MMLU-Pro: the first 'answer is X' is read, not the final statement",
    "trailing_punctuation": "Classic and SEA-HELM: the option letter or label is followed by a mark",
    "trailing_zero_number": "GSM8K: the final number has trailing zeros ('57.00' for 57)",
}


def class_names() -> List[str]:
    return sorted(name[: -len(".jsonl")] for name in os.listdir(FIXTURES_DIR) if name.endswith(".jsonl"))


def load_class(name: str) -> List[Dict[str, Any]]:
    with open(os.path.join(FIXTURES_DIR, name + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def all_cases() -> List[Any]:
    params: List[Any] = []
    for name in class_names():
        marks = []
        if name in OPEN_CLASSES:
            marks.append(pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{ISSUE}: {OPEN_CLASSES[name]}"))
        for case in load_class(name):
            params.append(pytest.param(case, id=case["case"], marks=marks))
    return params


def test_fixture_files_are_well_formed():
    names = class_names()
    assert names
    assert set(OPEN_CLASSES) <= set(names)
    seen: Set[Tuple[str, str, str, int]] = set()
    for name in names:
        for number, case in enumerate(load_class(name), start=1):
            assert set(case) == FIELDS, case.get("case")
            assert case["case"] == f"{name}-{number:04d}"
            assert case["metric"] in METRICS
            assert case["published_score"] in (0, 1)
            assert case["score_as_stated"] in (0, 1)
            assert case["published_score"] != case["score_as_stated"]
            key = (case["leaderboard"], case["run"], case["instance_id"], case["train_trial_index"])
            assert key not in seen, key
            seen.add(key)


@pytest.mark.parametrize("case", all_cases())
def test_stated_answer_is_scored(case: Dict[str, Any]):
    metric = METRICS[case["metric"]]
    where = f"{case['leaderboard']} {case['suite']} {case['run']} {case['instance_id']}"
    assert metric(case["reference"], case["output"]) == case["score_as_stated"], where
