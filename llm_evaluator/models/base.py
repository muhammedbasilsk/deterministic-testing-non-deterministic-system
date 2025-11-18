"""
Base interface for LLM providers.
Follows Interface Segregation Principle and Dependency Inversion Principle.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class LLMProvider(ABC):
    """
    Abstract base class for all LLM providers.
    Implements the Strategy pattern for different LLM backends.

    Following SOLID principles:
    - Single Responsibility: Only handles LLM inference
    - Open/Closed: Open for extension (new providers), closed for modification
    - Liskov Substitution: All providers can be used interchangeably
    - Interface Segregation: Minimal interface with only essential methods
    - Dependency Inversion: Depend on abstraction, not concrete implementations
    """

    def __init__(self, model_name: str, **kwargs):
        """
        Initialize the LLM provider.

        Args:
            model_name: Name of the model to use
            **kwargs: Provider-specific configuration options
        """
        self.model_name = model_name
        self.config = kwargs

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text from the LLM.

        Args:
            prompt: Input prompt for the LLM
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters

        Returns:
            Generated text from the LLM

        Raises:
            ModelProviderError: If generation fails
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the provider is available and configured correctly.

        Returns:
            True if the provider is ready to use, False otherwise
        """
        pass

    def get_model_name(self) -> str:
        """Get the name of the model."""
        return self.model_name

    def __repr__(self) -> str:
        """String representation of the provider."""
        return f"{self.__class__.__name__}(model_name='{self.model_name}')"
