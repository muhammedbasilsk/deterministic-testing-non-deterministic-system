# LLM Evaluator Framework

A comprehensive testing framework for evaluating Large Language Models (LLMs) using LLM-as-a-judge methodology. This framework enables systematic comparison of multiple LLM models using automated evaluation with configurable test cases.

## Features

- **LLM-as-a-Judge Evaluation**: Uses G-Eval methodology for sophisticated, criterion-based evaluation
- **Adapter Pattern for LLMs**: Easily plug in any LLM provider (Ollama, OpenAI, Claude, etc.)
- **Vertical Slice Architecture**: Clean separation of concerns with feature-based organization
- **SOLID Principles**: Well-designed, maintainable, and extensible codebase
- **Multiple Evaluation Criteria**: Relevance, Coherence, Correctness, Completeness, Fluency
- **Parallel Execution**: Run tests in parallel for faster results
- **Multiple Output Formats**: Console, JSON, and CSV reports
- **Configuration-Based Testing**: Define test cases in YAML or JSON

## Architecture

The framework follows **Vertical Slice Architecture** and **SOLID principles**:

```
llm_evaluator/
├── evaluation/          # LLM-as-a-judge evaluation logic
│   └── judge.py        # G-Eval implementation
├── models/             # LLM provider adapters (Adapter Pattern)
│   ├── base.py         # Abstract LLMProvider interface
│   ├── ollama_adapter.py
│   └── openai_adapter.py
├── testing/            # Test orchestration and execution
│   └── runner.py       # TestRunner for parallel execution
├── reporting/          # Result formatting and visualization
│   └── formatter.py    # Console, JSON, CSV formatters
└── shared/             # Shared models and utilities
    ├── models.py       # Domain models (TestCase, EvaluationResult, etc.)
    ├── exceptions.py   # Custom exceptions
    └── config_loader.py # Configuration loading
```

### Design Patterns Used

1. **Adapter Pattern**: `LLMProvider` interface with adapters for different LLM backends
2. **Strategy Pattern**: Different evaluation strategies via `LLMJudge`
3. **Template Method**: Formatters with different output formats
4. **Dependency Inversion**: All components depend on abstractions, not concrete implementations

## Installation

### Prerequisites

- Python 3.9 or higher
- [Ollama](https://ollama.ai/) installed and running (for local models)

### Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd deterministic-testing-non-deterministic-system
```

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Install Ollama models** (if using Ollama):
```bash
# Pull the models you want to test
ollama pull qwen2.5:latest
ollama pull gemma2:2b

# Verify models are available
ollama list
```

## Quick Start

### 1. Using the Example Script

The fastest way to get started is using the provided example:

```bash
# Ensure Ollama is running
ollama serve

# Run the example evaluation
python examples/run_evaluation.py
```

This will:
- Load test cases from `examples/test_cases.yaml`
- Run tests against configured models (qwen and gemma3)
- Evaluate outputs using LLM-as-a-judge
- Display results in the console
- Save results to `examples/results/`

### 2. Programmatic Usage

```python
from llm_evaluator.models.ollama_adapter import OllamaAdapter
from llm_evaluator.evaluation.judge import LLMJudge
from llm_evaluator.testing.runner import TestRunner
from llm_evaluator.reporting.formatter import Reporter
from llm_evaluator.shared.config_loader import ConfigLoader

# Load test cases
test_cases = ConfigLoader.load_test_cases("examples/test_cases.yaml")

# Set up models to test
models = [
    OllamaAdapter(model_name="qwen2.5:latest"),
    OllamaAdapter(model_name="gemma2:2b"),
]

# Set up judge
judge_model = OllamaAdapter(model_name="qwen2.5:latest")
judge = LLMJudge(judge_model=judge_model)

# Create and run tests
runner = TestRunner(models_to_test=models, judge=judge)
results = runner.run_tests(test_cases)

# Generate report
reporter = Reporter()
reporter.print_report(results)
reporter.save_report(results, "results.json", format_type="json")
```

## Configuration

### Test Cases

Define test cases in YAML or JSON format:

```yaml
test_cases:
  - id: test_001
    name: Simple Math
    input_prompt: "What is 25 + 17?"
    expected_output: "25 + 17 = 42"
    evaluation_criteria:
      - correctness
      - coherence
    metadata:
      category: math
      difficulty: easy
```

### Evaluation Criteria

Available criteria:
- `relevance`: How relevant is the output to the input?
- `coherence`: Is the output well-structured and logical?
- `correctness`: Is the output factually accurate?
- `completeness`: Does the output cover all necessary points?
- `fluency`: Is the language natural and grammatically correct?

## Adding New LLM Providers

The framework uses the **Adapter Pattern** to make adding new providers easy:

```python
from llm_evaluator.models.base import LLMProvider
from llm_evaluator.shared.exceptions import ModelProviderError

class MyCustomAdapter(LLMProvider):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        # Your initialization code

    def generate(self, prompt: str, temperature: float = 0.7,
                 max_tokens: int = None, **kwargs) -> str:
        # Your generation logic
        pass

    def is_available(self) -> bool:
        # Check if your provider is available
        pass
```

### Example: OpenAI Adapter

```python
from llm_evaluator.models.openai_adapter import OpenAIAdapter

model = OpenAIAdapter(
    model_name="gpt-4",
    api_key="your-api-key"  # or set OPENAI_API_KEY env variable
)
```

## Output Formats

### Console Output
```
==================================================
MODEL RANKINGS (by average score)
==================================================
1. qwen2.5:latest              8.5/10  ████████████████████████████░░
2. gemma2:2b                   7.2/10  █████████████████████░░░░░░░░░
```

### JSON Output
```json
{
  "run_id": "uuid",
  "models_tested": ["qwen2.5:latest", "gemma2:2b"],
  "results": [
    {
      "test_case_id": "test_001",
      "model_name": "qwen2.5:latest",
      "overall_score": 8.5,
      "scores": [...]
    }
  ]
}
```

### CSV Output
Suitable for analysis in Excel or data science tools.

## LLM-as-a-Judge Methodology

This framework implements the **G-Eval** approach:

1. **Chain-of-Thought Evaluation**: The judge model provides detailed reasoning for each score
2. **Criterion-Specific Prompts**: Each criterion has a specialized evaluation prompt
3. **Structured Output**: Scores are returned in a structured JSON format
4. **Consistency**: Lower temperature (0.3) for more consistent evaluations

### How It Works

1. For each test case and model:
   - Generate output from the model being tested
   - For each evaluation criterion:
     - Send a specialized prompt to the judge model
     - Judge compares actual output with expected output
     - Judge returns score (0-10) with reasoning
2. Aggregate scores across all criteria
3. Generate comparative reports

## Project Structure

```
.
├── llm_evaluator/           # Main package
│   ├── evaluation/          # Evaluation logic
│   ├── models/              # LLM adapters
│   ├── testing/             # Test runner
│   ├── reporting/           # Report formatters
│   └── shared/              # Shared models
├── examples/                # Example scripts and configs
│   ├── run_evaluation.py   # Example runner
│   ├── test_cases.yaml     # Example test cases
│   └── results/            # Generated results
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## SOLID Principles in Action

- **Single Responsibility**: Each class has one reason to change
  - `LLMJudge`: Only evaluates outputs
  - `TestRunner`: Only orchestrates tests
  - `Reporter`: Only formats results

- **Open/Closed**: Open for extension, closed for modification
  - Add new LLM providers without changing existing code
  - Add new formatters without changing Reporter

- **Liskov Substitution**: All `LLMProvider` implementations are interchangeable
  - Swap Ollama for OpenAI without changing test code

- **Interface Segregation**: Minimal, focused interfaces
  - `LLMProvider` has only essential methods

- **Dependency Inversion**: Depend on abstractions
  - `TestRunner` depends on `LLMProvider` interface, not concrete implementations

## Advanced Usage

### Custom Evaluation Criteria

Extend the framework with custom criteria:

```python
from llm_evaluator.shared.models import EvaluationCriterion
from enum import Enum

class CustomCriterion(Enum):
    CREATIVITY = "creativity"
    SAFETY = "safety"
```

### Batch Testing

Test multiple configurations:

```python
for config in test_configs:
    test_cases = ConfigLoader.load_test_cases(config)
    results = runner.run_tests(test_cases)
    reporter.save_report(results, f"results_{config}.json")
```

### Integration with CI/CD

```bash
#!/bin/bash
# ci-test-llms.sh
python examples/run_evaluation.py
python -c "
import json
with open('examples/results/test_results.json') as f:
    results = json.load(f)
    avg_score = sum(r['overall_score'] for r in results['results']) / len(results['results'])
    if avg_score < 7.0:
        exit(1)
"
```

## Troubleshooting

### Ollama Connection Error
```
Error: Could not connect to Ollama at http://localhost:11434
```
**Solution**: Make sure Ollama is running: `ollama serve`

### Model Not Found
```
Error: Model 'qwen2.5:latest' is not available
```
**Solution**: Pull the model: `ollama pull qwen2.5:latest`

### Timeout Errors
**Solution**: Increase timeout in adapter:
```python
OllamaAdapter(model_name="qwen2.5:latest", timeout=300)
```

## Contributing

Contributions are welcome! The framework is designed to be extensible:

1. **Add new LLM providers**: Implement `LLMProvider` interface
2. **Add new evaluation criteria**: Extend `EvaluationCriterion` and add prompts
3. **Add new output formats**: Implement `ResultFormatter` interface
4. **Improve evaluation prompts**: Enhance the G-Eval prompts in `judge.py`

## License

MIT License

## Acknowledgments

- Inspired by [G-Eval](https://arxiv.org/abs/2303.16634) methodology
- Built with [Ollama](https://ollama.ai/) for local LLM support
- Architecture based on SOLID principles and Clean Architecture

## Future Enhancements

- [ ] Support for more LLM providers (Anthropic Claude, Google Gemini)
- [ ] Web UI for test configuration and result visualization
- [ ] Statistical analysis of score distributions
- [ ] A/B testing between model versions
- [ ] Cost tracking for API-based models
- [ ] Integration with MLflow for experiment tracking
- [ ] Prompt optimization using evaluation feedback
