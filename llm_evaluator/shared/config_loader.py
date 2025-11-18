"""
Configuration loader for test cases and model configurations.
Follows Single Responsibility Principle - handles configuration loading only.
"""

import yaml
import json
from pathlib import Path
from typing import List, Dict, Any
from .models import TestCase, EvaluationCriterion
from .exceptions import ConfigurationError


class ConfigLoader:
    """
    Loads configuration from YAML or JSON files.
    """

    @staticmethod
    def load_test_cases(filepath: str) -> List[TestCase]:
        """
        Load test cases from a YAML or JSON file.

        Args:
            filepath: Path to configuration file

        Returns:
            List of test cases

        Raises:
            ConfigurationError: If loading fails
        """
        try:
            path = Path(filepath)

            if not path.exists():
                raise ConfigurationError(f"Configuration file not found: {filepath}")

            # Load file based on extension
            with open(path, 'r') as f:
                if path.suffix in ['.yaml', '.yml']:
                    data = yaml.safe_load(f)
                elif path.suffix == '.json':
                    data = json.load(f)
                else:
                    raise ConfigurationError(
                        f"Unsupported file format: {path.suffix}. Use .yaml, .yml, or .json"
                    )

            # Parse test cases
            if "test_cases" not in data:
                raise ConfigurationError("Configuration must contain 'test_cases' key")

            test_cases = []
            for tc_data in data["test_cases"]:
                test_case = ConfigLoader._parse_test_case(tc_data)
                test_cases.append(test_case)

            return test_cases

        except ConfigurationError:
            raise
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration: {str(e)}")

    @staticmethod
    def _parse_test_case(data: Dict[str, Any]) -> TestCase:
        """
        Parse a single test case from configuration data.

        Args:
            data: Test case data dictionary

        Returns:
            TestCase object
        """
        # Validate required fields
        required_fields = ["id", "name", "input_prompt", "expected_output"]
        for field in required_fields:
            if field not in data:
                raise ConfigurationError(f"Test case missing required field: {field}")

        # Parse evaluation criteria
        criteria_data = data.get("evaluation_criteria", [])
        criteria = []

        for criterion_name in criteria_data:
            try:
                criterion = EvaluationCriterion(criterion_name.lower())
                criteria.append(criterion)
            except ValueError:
                raise ConfigurationError(
                    f"Invalid evaluation criterion: {criterion_name}. "
                    f"Valid options: {[c.value for c in EvaluationCriterion]}"
                )

        # Use all criteria if none specified
        if not criteria:
            criteria = list(EvaluationCriterion)

        return TestCase(
            id=data["id"],
            name=data["name"],
            input_prompt=data["input_prompt"],
            expected_output=data["expected_output"],
            evaluation_criteria=criteria,
            metadata=data.get("metadata", {})
        )

    @staticmethod
    def create_example_config(filepath: str, format: str = "yaml"):
        """
        Create an example configuration file.

        Args:
            filepath: Where to save the example
            format: 'yaml' or 'json'
        """
        example_data = {
            "test_cases": [
                {
                    "id": "test_001",
                    "name": "Basic Math Question",
                    "input_prompt": "What is 15 * 23?",
                    "expected_output": "15 * 23 = 345",
                    "evaluation_criteria": ["correctness", "coherence"],
                    "metadata": {
                        "category": "math",
                        "difficulty": "easy"
                    }
                },
                {
                    "id": "test_002",
                    "name": "Code Explanation",
                    "input_prompt": "Explain what this Python code does: for i in range(10): print(i**2)",
                    "expected_output": "This code loops through numbers 0 to 9 and prints the square of each number.",
                    "evaluation_criteria": ["correctness", "completeness", "clarity"],
                    "metadata": {
                        "category": "programming",
                        "difficulty": "medium"
                    }
                }
            ]
        }

        path = Path(filepath)
        with open(path, 'w') as f:
            if format == "yaml":
                yaml.dump(example_data, f, default_flow_style=False, sort_keys=False)
            else:
                json.dump(example_data, f, indent=2)
