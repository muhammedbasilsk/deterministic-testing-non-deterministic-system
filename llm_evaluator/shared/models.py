"""
Core domain models for the LLM evaluation framework.
Following SOLID principles with clear separation of concerns.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum


class EvaluationCriterion(Enum):
    """Evaluation criteria for LLM-as-a-judge."""
    RELEVANCE = "relevance"
    COHERENCE = "coherence"
    CORRECTNESS = "correctness"
    COMPLETENESS = "completeness"
    FLUENCY = "fluency"


@dataclass
class TestCase:
    """
    Represents a single test case for LLM evaluation.
    Follows Single Responsibility Principle - only holds test case data.
    """
    id: str
    name: str
    input_prompt: str
    expected_output: str
    evaluation_criteria: List[EvaluationCriterion] = field(
        default_factory=lambda: list(EvaluationCriterion)
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate test case data."""
        if not self.input_prompt:
            raise ValueError("input_prompt cannot be empty")
        if not self.expected_output:
            raise ValueError("expected_output cannot be empty")


@dataclass
class ModelOutput:
    """
    Represents the output from an LLM model.
    """
    model_name: str
    output_text: str
    latency_ms: float
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationScore:
    """
    Represents a score for a specific evaluation criterion.
    """
    criterion: EvaluationCriterion
    score: float  # 0.0 to 10.0
    reasoning: str

    def __post_init__(self):
        """Validate score range."""
        if not 0.0 <= self.score <= 10.0:
            raise ValueError(f"Score must be between 0.0 and 10.0, got {self.score}")


@dataclass
class EvaluationResult:
    """
    Complete evaluation result for a model's output on a test case.
    """
    test_case_id: str
    model_name: str
    model_output: str
    expected_output: str
    scores: List[EvaluationScore]
    overall_score: float
    judge_model: str
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def average_score(self) -> float:
        """Calculate average score across all criteria."""
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)

    def get_score_by_criterion(self, criterion: EvaluationCriterion) -> Optional[EvaluationScore]:
        """Get score for a specific criterion."""
        for score in self.scores:
            if score.criterion == criterion:
                return score
        return None


@dataclass
class TestRunResult:
    """
    Aggregated results for a complete test run across multiple models and test cases.
    """
    run_id: str
    test_cases: List[TestCase]
    models_tested: List[str]
    results: List[EvaluationResult]
    start_time: datetime
    end_time: Optional[datetime] = None

    @property
    def duration_seconds(self) -> Optional[float]:
        """Calculate total duration of test run."""
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def get_results_for_model(self, model_name: str) -> List[EvaluationResult]:
        """Get all results for a specific model."""
        return [r for r in self.results if r.model_name == model_name]

    def get_results_for_test_case(self, test_case_id: str) -> List[EvaluationResult]:
        """Get all results for a specific test case."""
        return [r for r in self.results if r.test_case_id == test_case_id]

    def get_model_average_score(self, model_name: str) -> float:
        """Get average score for a model across all test cases."""
        model_results = self.get_results_for_model(model_name)
        if not model_results:
            return 0.0
        return sum(r.overall_score for r in model_results) / len(model_results)
