"""
Result formatters for displaying and exporting test results.
Follows Single Responsibility Principle - handles formatting only.
"""

import json
import csv
from typing import List, Dict, Any
from io import StringIO
from ..shared.models import TestRunResult, EvaluationResult, EvaluationCriterion


class ResultFormatter:
    """Base class for result formatters."""

    def format(self, test_run: TestRunResult) -> str:
        """Format test run results."""
        raise NotImplementedError


class ConsoleFormatter(ResultFormatter):
    """
    Formats results for console display.
    Provides a clean, readable summary of test results.
    """

    def format(self, test_run: TestRunResult) -> str:
        """
        Format test results for console display.

        Args:
            test_run: Test run results

        Returns:
            Formatted string for console output
        """
        output = []

        # Header
        output.append("\n" + "="*80)
        output.append("LLM EVALUATION RESULTS")
        output.append("="*80)
        output.append(f"Run ID: {test_run.run_id}")
        output.append(f"Duration: {test_run.duration_seconds:.2f}s")
        output.append(f"Test Cases: {len(test_run.test_cases)}")
        output.append(f"Models Tested: {len(test_run.models_tested)}")
        output.append("")

        # Model Rankings
        output.append("-"*80)
        output.append("MODEL RANKINGS (by average score)")
        output.append("-"*80)

        model_scores = []
        for model_name in test_run.models_tested:
            avg_score = test_run.get_model_average_score(model_name)
            model_scores.append((model_name, avg_score))

        model_scores.sort(key=lambda x: x[1], reverse=True)

        for rank, (model_name, avg_score) in enumerate(model_scores, 1):
            bar = self._create_bar(avg_score, max_value=10, width=30)
            output.append(f"{rank}. {model_name:30} {avg_score:5.2f}/10  {bar}")

        output.append("")

        # Detailed Results by Test Case
        output.append("-"*80)
        output.append("DETAILED RESULTS BY TEST CASE")
        output.append("-"*80)

        for test_case in test_run.test_cases:
            output.append(f"\n📝 Test Case: {test_case.name}")
            output.append(f"   ID: {test_case.id}")
            output.append(f"   Input: {test_case.input_prompt[:100]}...")
            output.append("")

            # Get results for this test case
            case_results = test_run.get_results_for_test_case(test_case.id)
            case_results.sort(key=lambda x: x.overall_score, reverse=True)

            for result in case_results:
                output.append(f"   🤖 {result.model_name}")
                output.append(f"      Overall Score: {result.overall_score:.2f}/10")
                output.append(f"      Output: {result.model_output[:150]}...")
                output.append("")

                # Show criterion scores
                for score in result.scores:
                    output.append(f"      • {score.criterion.value.capitalize()}: {score.score:.1f}/10")
                    output.append(f"        {score.reasoning[:100]}...")

                output.append("")

        # Summary Statistics
        output.append("-"*80)
        output.append("SUMMARY STATISTICS")
        output.append("-"*80)

        for test_case in test_run.test_cases:
            case_results = test_run.get_results_for_test_case(test_case.id)
            if case_results:
                avg_score = sum(r.overall_score for r in case_results) / len(case_results)
                output.append(f"Test '{test_case.name}': Average score across all models: {avg_score:.2f}/10")

        output.append("")
        output.append("="*80)

        return "\n".join(output)

    def _create_bar(self, value: float, max_value: float, width: int) -> str:
        """Create a visual bar chart."""
        filled = int((value / max_value) * width)
        return "█" * filled + "░" * (width - filled)


class JSONFormatter(ResultFormatter):
    """
    Formats results as JSON for programmatic consumption.
    """

    def format(self, test_run: TestRunResult) -> str:
        """
        Format test results as JSON.

        Args:
            test_run: Test run results

        Returns:
            JSON string
        """
        data = {
            "run_id": test_run.run_id,
            "start_time": test_run.start_time.isoformat(),
            "end_time": test_run.end_time.isoformat() if test_run.end_time else None,
            "duration_seconds": test_run.duration_seconds,
            "models_tested": test_run.models_tested,
            "test_cases": [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "input_prompt": tc.input_prompt,
                    "expected_output": tc.expected_output,
                    "criteria": [c.value for c in tc.evaluation_criteria]
                }
                for tc in test_run.test_cases
            ],
            "results": [
                {
                    "test_case_id": r.test_case_id,
                    "model_name": r.model_name,
                    "model_output": r.model_output,
                    "expected_output": r.expected_output,
                    "overall_score": r.overall_score,
                    "scores": [
                        {
                            "criterion": s.criterion.value,
                            "score": s.score,
                            "reasoning": s.reasoning
                        }
                        for s in r.scores
                    ],
                    "judge_model": r.judge_model,
                    "timestamp": r.timestamp.isoformat()
                }
                for r in test_run.results
            ],
            "summary": {
                "model_rankings": [
                    {
                        "model": model,
                        "average_score": test_run.get_model_average_score(model)
                    }
                    for model in sorted(
                        test_run.models_tested,
                        key=lambda m: test_run.get_model_average_score(m),
                        reverse=True
                    )
                ]
            }
        }

        return json.dumps(data, indent=2)


class CSVFormatter(ResultFormatter):
    """
    Formats results as CSV for spreadsheet analysis.
    """

    def format(self, test_run: TestRunResult) -> str:
        """
        Format test results as CSV.

        Args:
            test_run: Test run results

        Returns:
            CSV string
        """
        output = StringIO()
        writer = csv.writer(output)

        # Write header
        writer.writerow([
            "Test Case ID",
            "Test Case Name",
            "Model Name",
            "Overall Score",
            "Relevance Score",
            "Coherence Score",
            "Correctness Score",
            "Completeness Score",
            "Fluency Score",
            "Model Output",
            "Expected Output",
            "Judge Model"
        ])

        # Write data rows
        for result in test_run.results:
            test_case = next(
                (tc for tc in test_run.test_cases if tc.id == result.test_case_id),
                None
            )

            # Extract scores by criterion
            scores_dict = {
                s.criterion: s.score for s in result.scores
            }

            writer.writerow([
                result.test_case_id,
                test_case.name if test_case else "",
                result.model_name,
                result.overall_score,
                scores_dict.get(EvaluationCriterion.RELEVANCE, ""),
                scores_dict.get(EvaluationCriterion.COHERENCE, ""),
                scores_dict.get(EvaluationCriterion.CORRECTNESS, ""),
                scores_dict.get(EvaluationCriterion.COMPLETENESS, ""),
                scores_dict.get(EvaluationCriterion.FLUENCY, ""),
                result.model_output,
                result.expected_output,
                result.judge_model
            ])

        return output.getvalue()


class Reporter:
    """
    Main reporter class that can output results in multiple formats.
    """

    def __init__(self):
        """Initialize reporter with available formatters."""
        self.formatters = {
            "console": ConsoleFormatter(),
            "json": JSONFormatter(),
            "csv": CSVFormatter()
        }

    def generate_report(
        self,
        test_run: TestRunResult,
        format_type: str = "console"
    ) -> str:
        """
        Generate a report in the specified format.

        Args:
            test_run: Test run results
            format_type: Output format ('console', 'json', 'csv')

        Returns:
            Formatted report string
        """
        formatter = self.formatters.get(format_type)
        if not formatter:
            raise ValueError(
                f"Unknown format: {format_type}. "
                f"Available formats: {list(self.formatters.keys())}"
            )

        return formatter.format(test_run)

    def save_report(
        self,
        test_run: TestRunResult,
        filepath: str,
        format_type: str = "json"
    ):
        """
        Save report to a file.

        Args:
            test_run: Test run results
            filepath: Path to save the report
            format_type: Output format
        """
        report = self.generate_report(test_run, format_type)

        with open(filepath, 'w') as f:
            f.write(report)

    def print_report(self, test_run: TestRunResult):
        """
        Print report to console.

        Args:
            test_run: Test run results
        """
        report = self.generate_report(test_run, "console")
        print(report)
