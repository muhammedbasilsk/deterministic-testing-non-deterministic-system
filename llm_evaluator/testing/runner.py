"""
Test runner for orchestrating LLM evaluation tests.
Follows Single Responsibility Principle - handles test execution only.
"""

import time
import uuid
from datetime import datetime
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models.base import LLMProvider
from ..evaluation.judge import LLMJudge
from ..shared.models import (
    TestCase,
    ModelOutput,
    EvaluationResult,
    TestRunResult
)
from ..shared.exceptions import ModelProviderError, EvaluationError


class TestRunner:
    """
    Orchestrates test execution across multiple LLM models.

    Follows SOLID principles:
    - Single Responsibility: Only handles test orchestration
    - Open/Closed: Can be extended with new features without modification
    - Dependency Inversion: Depends on LLMProvider abstraction
    """

    def __init__(
        self,
        models_to_test: List[LLMProvider],
        judge: LLMJudge,
        parallel: bool = True,
        max_workers: int = 4
    ):
        """
        Initialize the test runner.

        Args:
            models_to_test: List of LLM providers to test
            judge: LLM judge for evaluation
            parallel: Whether to run tests in parallel
            max_workers: Maximum number of parallel workers
        """
        self.models_to_test = models_to_test
        self.judge = judge
        self.parallel = parallel
        self.max_workers = max_workers

    def run_tests(
        self,
        test_cases: List[TestCase],
        verbose: bool = True
    ) -> TestRunResult:
        """
        Run all test cases against all models.

        Args:
            test_cases: List of test cases to run
            verbose: Whether to print progress information

        Returns:
            Aggregated test run results
        """
        run_id = str(uuid.uuid4())
        start_time = datetime.now()

        if verbose:
            print(f"\n{'='*70}")
            print(f"Starting Test Run: {run_id}")
            print(f"{'='*70}")
            print(f"Models to test: {len(self.models_to_test)}")
            print(f"Test cases: {len(test_cases)}")
            print(f"Judge model: {self.judge.judge_model.get_model_name()}")
            print(f"{'='*70}\n")

        # Validate all models are available
        self._validate_models(verbose)

        # Run tests
        results = []
        total_tests = len(test_cases) * len(self.models_to_test)
        completed = 0

        for test_case in test_cases:
            if verbose:
                print(f"\n📝 Test Case: {test_case.name} (ID: {test_case.id})")
                print(f"   Input: {test_case.input_prompt[:100]}...")
                print()

            # Run test case against all models
            test_results = self._run_test_case(test_case, verbose)
            results.extend(test_results)

            completed += len(self.models_to_test)
            if verbose:
                print(f"\n   Progress: {completed}/{total_tests} tests completed")

        end_time = datetime.now()

        test_run_result = TestRunResult(
            run_id=run_id,
            test_cases=test_cases,
            models_tested=[m.get_model_name() for m in self.models_to_test],
            results=results,
            start_time=start_time,
            end_time=end_time
        )

        if verbose:
            print(f"\n{'='*70}")
            print(f"Test Run Completed!")
            print(f"Duration: {test_run_result.duration_seconds:.2f} seconds")
            print(f"{'='*70}\n")

        return test_run_result

    def _validate_models(self, verbose: bool = True):
        """
        Validate that all models are available.

        Args:
            verbose: Whether to print validation info

        Raises:
            ModelProviderError: If any model is not available
        """
        if verbose:
            print("🔍 Validating models...")

        for model in self.models_to_test:
            if not model.is_available():
                raise ModelProviderError(
                    f"Model '{model.get_model_name()}' is not available. "
                    f"Please ensure it is properly configured."
                )
            if verbose:
                print(f"   ✓ {model.get_model_name()} is available")

        # Validate judge model
        if not self.judge.judge_model.is_available():
            raise ModelProviderError(
                f"Judge model '{self.judge.judge_model.get_model_name()}' is not available."
            )
        if verbose:
            print(f"   ✓ Judge model {self.judge.judge_model.get_model_name()} is available")

    def _run_test_case(
        self,
        test_case: TestCase,
        verbose: bool
    ) -> List[EvaluationResult]:
        """
        Run a single test case against all models.

        Args:
            test_case: Test case to run
            verbose: Whether to print progress

        Returns:
            List of evaluation results for each model
        """
        if self.parallel:
            return self._run_test_case_parallel(test_case, verbose)
        else:
            return self._run_test_case_sequential(test_case, verbose)

    def _run_test_case_sequential(
        self,
        test_case: TestCase,
        verbose: bool
    ) -> List[EvaluationResult]:
        """Run test case sequentially across all models."""
        results = []
        for model in self.models_to_test:
            result = self._test_single_model(test_case, model, verbose)
            results.append(result)
        return results

    def _run_test_case_parallel(
        self,
        test_case: TestCase,
        verbose: bool
    ) -> List[EvaluationResult]:
        """Run test case in parallel across all models."""
        results = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_model = {
                executor.submit(self._test_single_model, test_case, model, verbose): model
                for model in self.models_to_test
            }

            for future in as_completed(future_to_model):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    model = future_to_model[future]
                    if verbose:
                        print(f"   ✗ {model.get_model_name()} failed: {str(e)}")

        return results

    def _test_single_model(
        self,
        test_case: TestCase,
        model: LLMProvider,
        verbose: bool
    ) -> EvaluationResult:
        """
        Test a single model on a test case.

        Args:
            test_case: Test case to run
            model: Model to test
            verbose: Whether to print progress

        Returns:
            Evaluation result
        """
        model_name = model.get_model_name()

        try:
            # Generate output from model
            if verbose:
                print(f"   🤖 Running {model_name}...", end=" ", flush=True)

            start_time = time.time()
            model_output = model.generate(
                prompt=test_case.input_prompt,
                temperature=0.7,
                max_tokens=1000
            )
            latency_ms = (time.time() - start_time) * 1000

            if verbose:
                print(f"✓ ({latency_ms:.0f}ms)")

            # Evaluate output using judge
            if verbose:
                print(f"      Evaluating with judge...", end=" ", flush=True)

            scores = self.judge.evaluate(
                input_prompt=test_case.input_prompt,
                expected_output=test_case.expected_output,
                model_output=model_output,
                criteria=test_case.evaluation_criteria
            )

            # Calculate overall score (average of all criteria)
            overall_score = sum(s.score for s in scores) / len(scores) if scores else 0.0

            if verbose:
                print(f"✓ (Score: {overall_score:.1f}/10)")

            return EvaluationResult(
                test_case_id=test_case.id,
                model_name=model_name,
                model_output=model_output,
                expected_output=test_case.expected_output,
                scores=scores,
                overall_score=overall_score,
                judge_model=self.judge.judge_model.get_model_name()
            )

        except ModelProviderError as e:
            if verbose:
                print(f"✗")
                print(f"      Error: {str(e)}")
            raise

        except EvaluationError as e:
            if verbose:
                print(f"✗")
                print(f"      Evaluation Error: {str(e)}")
            raise

        except Exception as e:
            if verbose:
                print(f"✗")
                print(f"      Unexpected Error: {str(e)}")
            raise
