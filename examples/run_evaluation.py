#!/usr/bin/env python3
"""
Example script demonstrating how to use the LLM Evaluator framework.

This example uses Ollama with local models (qwen and gemma3).
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import llm_evaluator
sys.path.insert(0, str(Path(__file__).parent.parent))

from llm_evaluator.models.ollama_adapter import OllamaAdapter
from llm_evaluator.evaluation.judge import LLMJudge
from llm_evaluator.testing.runner import TestRunner
from llm_evaluator.reporting.formatter import Reporter
from llm_evaluator.shared.config_loader import ConfigLoader


def main():
    """Run LLM evaluation tests."""

    print("🚀 LLM Evaluator - Example Run")
    print("=" * 70)
    print()

    # 1. Load test cases from configuration
    print("📋 Loading test cases from configuration...")
    config_path = Path(__file__).parent / "test_cases.yaml"
    test_cases = ConfigLoader.load_test_cases(str(config_path))
    print(f"   Loaded {len(test_cases)} test cases")
    print()

    # 2. Set up models to test
    print("🤖 Setting up LLM models...")

    # Models to evaluate
    models_to_test = [
        OllamaAdapter(model_name="qwen2.5:latest"),
        OllamaAdapter(model_name="gemma2:2b"),
    ]

    # Judge model (used for evaluation)
    # Using qwen as judge, but you can use any model
    judge_model = OllamaAdapter(model_name="qwen2.5:latest")

    print(f"   Models to test: {[m.get_model_name() for m in models_to_test]}")
    print(f"   Judge model: {judge_model.get_model_name()}")
    print()

    # 3. Create judge and test runner
    print("⚙️  Initializing test runner...")
    judge = LLMJudge(judge_model=judge_model, temperature=0.3)

    runner = TestRunner(
        models_to_test=models_to_test,
        judge=judge,
        parallel=True,  # Run tests in parallel for speed
        max_workers=2
    )
    print()

    # 4. Run the tests
    test_run_result = runner.run_tests(test_cases, verbose=True)

    # 5. Generate and display report
    print("\n📊 Generating report...")
    reporter = Reporter()

    # Print console report
    reporter.print_report(test_run_result)

    # Save JSON report
    json_output = Path(__file__).parent / "results" / "test_results.json"
    json_output.parent.mkdir(exist_ok=True)
    reporter.save_report(test_run_result, str(json_output), format_type="json")
    print(f"\n💾 JSON report saved to: {json_output}")

    # Save CSV report
    csv_output = Path(__file__).parent / "results" / "test_results.csv"
    reporter.save_report(test_run_result, str(csv_output), format_type="csv")
    print(f"💾 CSV report saved to: {csv_output}")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
