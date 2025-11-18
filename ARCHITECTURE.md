# LLM Evaluator - Architecture Documentation

## Overview

This document describes the architecture of the LLM Evaluator framework, explaining the design decisions, patterns used, and how components interact.

## Architectural Style: Vertical Slice Architecture

Unlike traditional layered architecture (Controller → Service → Repository), this framework uses **Vertical Slice Architecture** where code is organized by features/capabilities:

```
llm_evaluator/
├── evaluation/     # Everything related to evaluating outputs
├── models/         # Everything related to LLM providers
├── testing/        # Everything related to test execution
├── reporting/      # Everything related to result formatting
└── shared/         # Shared domain models and utilities
```

### Benefits:
- **High cohesion**: Related code is grouped together
- **Low coupling**: Each slice is independent
- **Easy to navigate**: Find all code for a feature in one place
- **Easy to extend**: Add new features without touching existing code

## Design Patterns

### 1. Adapter Pattern (Primary Pattern)

**Purpose**: Allow different LLM providers to be used interchangeably

**Implementation**:
```
┌─────────────────┐
│  LLMProvider    │  (Abstract Interface)
│  - generate()   │
│  - is_available()│
└────────┬────────┘
         │
         ├─── OllamaAdapter
         ├─── OpenAIAdapter
         ├─── ClaudeAdapter (future)
         └─── GeminiAdapter (future)
```

**Benefits**:
- Add new LLM providers without changing existing code
- All providers are interchangeable (Liskov Substitution Principle)
- Easy to test with mock providers

### 2. Strategy Pattern

**Purpose**: Allow different evaluation strategies

**Implementation**:
```
LLMJudge uses different evaluation strategies:
- G-Eval with chain-of-thought reasoning
- Custom criteria evaluation
- Future: Statistical comparison, human-in-the-loop
```

### 3. Template Method Pattern

**Purpose**: Define the structure of report generation while allowing variations

**Implementation**:
```
ResultFormatter (base)
├── ConsoleFormatter
├── JSONFormatter
└── CSVFormatter
```

### 4. Dependency Inversion Principle

**All components depend on abstractions, not concretions**:

```
TestRunner
    ↓ (depends on)
LLMProvider (interface)
    ↑ (implemented by)
OllamaAdapter, OpenAIAdapter, etc.
```

## Component Details

### 1. Shared Domain Models

**Location**: `llm_evaluator/shared/models.py`

**Key Models**:
- `TestCase`: Represents a test with input, expected output, and criteria
- `EvaluationResult`: Result of evaluating one model on one test case
- `EvaluationScore`: Score for a specific criterion
- `TestRunResult`: Aggregated results for entire test run

**Design Principles**:
- Immutable data classes (using `@dataclass`)
- Clear separation of data and behavior
- Rich domain models with computed properties

### 2. LLM Provider Abstraction

**Location**: `llm_evaluator/models/`

**Architecture**:
```python
class LLMProvider(ABC):
    @abstractmethod
    def generate(prompt, temperature, max_tokens) -> str

    @abstractmethod
    def is_available() -> bool
```

**Adapters**:
- `OllamaAdapter`: Local models via Ollama
- `OpenAIAdapter`: Cloud models via OpenAI API
- Easy to add: Anthropic, Google, Azure, etc.

**Design Principles**:
- Interface Segregation: Minimal required methods
- Open/Closed: Open for extension, closed for modification
- Single Responsibility: Only handles LLM inference

### 3. Evaluation System (LLM-as-a-Judge)

**Location**: `llm_evaluator/evaluation/judge.py`

**Architecture**:
```
LLMJudge
    ├── Criterion-specific prompts
    ├── Chain-of-thought reasoning
    ├── Structured JSON output parsing
    └── Score validation
```

**G-Eval Implementation**:
1. Each criterion has a specialized evaluation prompt
2. Judge model generates score (0-10) with reasoning
3. Structured output ensures consistency
4. Lower temperature (0.3) for reliable evaluation

**Design Principles**:
- Single Responsibility: Only evaluates outputs
- Open for extension: Easy to add new criteria
- Fail-fast: Validates all inputs and outputs

### 4. Test Runner

**Location**: `llm_evaluator/testing/runner.py`

**Flow**:
```
TestRunner.run_tests()
    ├── Validate all models are available
    ├── For each test case:
    │   ├── Run against all models (parallel or sequential)
    │   ├── For each model:
    │   │   ├── Generate output
    │   │   ├── Evaluate with judge
    │   │   └── Collect results
    │   └── Aggregate results
    └── Return TestRunResult
```

**Features**:
- Parallel execution using ThreadPoolExecutor
- Progress tracking and verbose logging
- Error handling and recovery
- Model availability checking

**Design Principles**:
- Single Responsibility: Only orchestrates tests
- Configurable: Parallel/sequential, workers, etc.
- Observable: Verbose mode for debugging

### 5. Reporting System

**Location**: `llm_evaluator/reporting/formatter.py`

**Architecture**:
```
Reporter
    ├── ConsoleFormatter (human-readable)
    ├── JSONFormatter (programmatic)
    └── CSVFormatter (analysis)
```

**Features**:
- Model rankings
- Detailed per-test results
- Criterion-level scores
- Summary statistics
- Visual progress bars (console)

## Data Flow

### Complete Evaluation Flow:

```
1. Load Configuration
   ↓
2. ConfigLoader.load_test_cases()
   ↓
3. Create LLM Adapters (OllamaAdapter, etc.)
   ↓
4. Create Judge (LLMJudge)
   ↓
5. Create TestRunner
   ↓
6. TestRunner.run_tests()
   ├── For each TestCase:
   │   ├── For each Model:
   │   │   ├── Model.generate() → output
   │   │   ├── Judge.evaluate() → scores
   │   │   └── Create EvaluationResult
   │   └── Aggregate results
   └── Return TestRunResult
   ↓
7. Reporter.generate_report()
   ↓
8. Save/Display Results
```

## SOLID Principles in Practice

### Single Responsibility Principle (SRP)
- `LLMJudge`: Only evaluates outputs
- `TestRunner`: Only orchestrates tests
- `Reporter`: Only formats results
- `OllamaAdapter`: Only handles Ollama communication

### Open/Closed Principle (OCP)
- Add new LLM providers by extending `LLMProvider`
- Add new formatters by extending `ResultFormatter`
- Add new criteria by extending `EvaluationCriterion`
- **No need to modify existing code**

### Liskov Substitution Principle (LSP)
- All `LLMProvider` implementations are interchangeable
- You can swap `OllamaAdapter` for `OpenAIAdapter` without changing `TestRunner`

### Interface Segregation Principle (ISP)
- `LLMProvider` has only essential methods (generate, is_available)
- No forced implementation of unused methods
- Clients depend only on methods they use

### Dependency Inversion Principle (DIP)
- `TestRunner` depends on `LLMProvider` interface, not concrete implementations
- `Judge` depends on `LLMProvider` interface
- High-level modules don't depend on low-level modules

## Extensibility Points

### Adding a New LLM Provider

1. Create adapter class inheriting from `LLMProvider`
2. Implement `generate()` and `is_available()`
3. Done! Use it like any other provider

```python
class AnthropicAdapter(LLMProvider):
    def generate(self, prompt, temperature, max_tokens, **kwargs):
        # Call Anthropic API
        pass

    def is_available(self):
        # Check API key
        pass
```

### Adding New Evaluation Criteria

1. Add to `EvaluationCriterion` enum
2. Add prompt template to `LLMJudge.CRITERION_PROMPTS`
3. Done! Use it in test cases

### Adding New Output Formats

1. Create class inheriting from `ResultFormatter`
2. Implement `format()` method
3. Register in `Reporter.formatters`

## Error Handling Strategy

### Custom Exception Hierarchy:
```
LLMEvaluatorError (base)
├── ModelProviderError (LLM communication issues)
├── EvaluationError (judge failures)
├── ConfigurationError (config issues)
└── TestCaseError (test case validation)
```

### Error Handling:
- **Fail-fast validation**: Check inputs early
- **Graceful degradation**: Continue other tests if one fails
- **Detailed error messages**: Help users debug issues
- **Logging**: Verbose mode for debugging

## Performance Considerations

### Parallel Execution:
- ThreadPoolExecutor for I/O-bound operations
- Configurable worker count
- Parallel model testing per test case

### Optimization Opportunities:
- Cache judge model responses for identical evaluations
- Batch API calls where supported
- Async/await for truly concurrent execution
- Result streaming for long test runs

## Testing Strategy

### Unit Tests:
- Test each component in isolation
- Mock LLM providers for consistent testing
- Test edge cases and error conditions

### Integration Tests:
- Test full evaluation flow
- Test with actual LLM providers (in CI)
- Test different configurations

### Test Coverage:
- Domain models (validation logic)
- Adapters (API communication)
- Judge (evaluation logic)
- Runner (orchestration)
- Formatters (output generation)

## Future Architecture Enhancements

### Planned Improvements:
1. **Event System**: Publish events for test progress, results
2. **Plugin System**: Load adapters dynamically
3. **Caching Layer**: Cache evaluation results
4. **Async/Await**: True concurrent execution
5. **Streaming**: Stream results as they complete
6. **Database Backend**: Store historical results
7. **Web API**: REST API for remote execution
8. **Web UI**: Visual test configuration and results

### Scalability Considerations:
- Horizontal scaling: Distribute tests across machines
- Queue-based execution: RabbitMQ/Celery for job distribution
- Cloud deployment: Containerize for Kubernetes
- Cost optimization: Track and optimize API costs

## Conclusion

The LLM Evaluator framework demonstrates:
- **Clean Architecture**: Clear separation of concerns
- **SOLID Principles**: Maintainable, extensible design
- **Design Patterns**: Proven solutions to common problems
- **Vertical Slices**: Feature-based organization
- **Testability**: Easy to test each component
- **Extensibility**: Easy to add new capabilities

This architecture provides a solid foundation for comprehensive LLM evaluation while remaining flexible and maintainable.
