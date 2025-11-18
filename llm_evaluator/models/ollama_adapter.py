"""
Ollama adapter for local LLM models.
Implements the Adapter pattern to integrate Ollama with our framework.
"""

import time
import requests
from typing import Optional, Dict, Any
from .base import LLMProvider
from ..shared.exceptions import ModelProviderError


class OllamaAdapter(LLMProvider):
    """
    Adapter for Ollama local LLM provider.
    Follows the Adapter pattern to make Ollama compatible with our LLMProvider interface.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
        **kwargs
    ):
        """
        Initialize Ollama adapter.

        Args:
            model_name: Name of the Ollama model (e.g., 'qwen', 'gemma3')
            base_url: Ollama server URL
            timeout: Request timeout in seconds
            **kwargs: Additional configuration options
        """
        super().__init__(model_name, **kwargs)
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.api_endpoint = f"{self.base_url}/api/generate"

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate text using Ollama.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional Ollama-specific parameters

        Returns:
            Generated text

        Raises:
            ModelProviderError: If generation fails
        """
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                }
            }

            # Add max_tokens if specified
            if max_tokens:
                payload["options"]["num_predict"] = max_tokens

            # Add any additional options
            if kwargs:
                payload["options"].update(kwargs)

            response = requests.post(
                self.api_endpoint,
                json=payload,
                timeout=self.timeout
            )

            if response.status_code != 200:
                raise ModelProviderError(
                    f"Ollama API returned status {response.status_code}: {response.text}"
                )

            result = response.json()

            if "response" not in result:
                raise ModelProviderError(
                    f"Unexpected response format from Ollama: {result}"
                )

            return result["response"].strip()

        except requests.exceptions.Timeout:
            raise ModelProviderError(
                f"Timeout while calling Ollama model '{self.model_name}'"
            )
        except requests.exceptions.ConnectionError:
            raise ModelProviderError(
                f"Could not connect to Ollama at {self.base_url}. "
                f"Make sure Ollama is running."
            )
        except requests.exceptions.RequestException as e:
            raise ModelProviderError(
                f"Error calling Ollama: {str(e)}"
            )
        except Exception as e:
            raise ModelProviderError(
                f"Unexpected error with Ollama provider: {str(e)}"
            )

    def is_available(self) -> bool:
        """
        Check if Ollama is available and the model is accessible.

        Returns:
            True if Ollama is running and model is available
        """
        try:
            # Check if Ollama server is running
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )

            if response.status_code != 200:
                return False

            # Check if the specific model is available
            models_data = response.json()
            available_models = [
                model["name"] for model in models_data.get("models", [])
            ]

            # Ollama model names can have tags like "qwen:latest"
            model_available = any(
                self.model_name in model or model.startswith(self.model_name + ":")
                for model in available_models
            )

            return model_available

        except Exception:
            return False

    def list_available_models(self) -> list[str]:
        """
        List all available models in Ollama.

        Returns:
            List of available model names

        Raises:
            ModelProviderError: If unable to fetch models
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )

            if response.status_code != 200:
                raise ModelProviderError(
                    f"Failed to fetch Ollama models: {response.text}"
                )

            models_data = response.json()
            return [model["name"] for model in models_data.get("models", [])]

        except requests.exceptions.RequestException as e:
            raise ModelProviderError(
                f"Error fetching Ollama models: {str(e)}"
            )
