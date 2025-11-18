"""
OpenAI adapter for cloud-based LLM models.
Demonstrates the extensibility of the Adapter pattern.
"""

from typing import Optional
from .base import LLMProvider
from ..shared.exceptions import ModelProviderError


class OpenAIAdapter(LLMProvider):
    """
    Adapter for OpenAI API (GPT models).
    Demonstrates how easily new providers can be added.

    Note: This is a placeholder implementation. To use it, install openai package:
    pip install openai
    """

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize OpenAI adapter.

        Args:
            model_name: OpenAI model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
            api_key: OpenAI API key (or set OPENAI_API_KEY env variable)
            **kwargs: Additional configuration
        """
        super().__init__(model_name, **kwargs)
        self.api_key = api_key

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text using OpenAI API.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional OpenAI-specific parameters

        Returns:
            Generated text

        Raises:
            ModelProviderError: If generation fails or openai package not installed
        """
        try:
            import openai
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)

            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )

            return response.choices[0].message.content.strip()

        except ImportError:
            raise ModelProviderError(
                "OpenAI package not installed. Install it with: pip install openai"
            )
        except Exception as e:
            raise ModelProviderError(
                f"Error calling OpenAI API: {str(e)}"
            )

    def is_available(self) -> bool:
        """
        Check if OpenAI API is available.

        Returns:
            True if openai package is installed and API key is configured
        """
        try:
            import openai
            return self.api_key is not None or openai.api_key is not None
        except ImportError:
            return False
