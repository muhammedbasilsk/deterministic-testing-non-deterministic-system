"""Custom exceptions for the LLM evaluator framework."""


class LLMEvaluatorError(Exception):
    """Base exception for all LLM evaluator errors."""
    pass


class ModelProviderError(LLMEvaluatorError):
    """Raised when there's an error with an LLM provider."""
    pass


class EvaluationError(LLMEvaluatorError):
    """Raised when there's an error during evaluation."""
    pass


class ConfigurationError(LLMEvaluatorError):
    """Raised when there's a configuration error."""
    pass


class TestCaseError(LLMEvaluatorError):
    """Raised when there's an error with a test case."""
    pass
