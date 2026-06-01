"""LLM client for document analysis."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import time

import requests


class BaseLLMClient(ABC):
    """Base class for LLM clients."""
    
    def __init__(self, model: str, temperature: float = 0.3, timeout: int = 120):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text from prompt.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            
        Returns:
            Generated text.
        """
        pass
    
    def generate_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Generate JSON from prompt.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            
        Returns:
            Parsed JSON dictionary.
        """
        response = self.generate(prompt, system_prompt)
        
        # Try to extract JSON from response
        # Look for JSON in code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            response = json_match.group(1)
        
        # Try to find JSON object directly
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON object
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            # Return as text
            return {"text": response}


class OllamaClient(BaseLLMClient):
    """Ollama LLM client."""
    
    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434", 
                 temperature: float = 0.3, timeout: int = 120):
        super().__init__(model, temperature, timeout)
        self.base_url = base_url.rstrip('/')
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text using Ollama API."""
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running."
            )
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Request to Ollama timed out after {self.timeout} seconds")
        except Exception as e:
            raise RuntimeError(f"Error calling Ollama API: {e}")
    
    def check_model(self) -> bool:
        """Check if the model is available."""
        try:
            url = f"{self.base_url}/api/tags"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            models = [m["name"] for m in data.get("models", [])]
            return any(self.model in m for m in models)
        except:
            return False


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", 
                 base_url: Optional[str] = None, temperature: float = 0.3, timeout: int = 120):
        super().__init__(model, temperature, timeout)
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip('/')
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text using OpenAI API."""
        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if response.status_code == 401:
                raise ValueError("Invalid OpenAI API key")
            elif response.status_code == 429:
                raise RuntimeError("OpenAI API rate limit exceeded")
            raise RuntimeError(f"OpenAI API error: {e}")
        except Exception as e:
            raise RuntimeError(f"Error calling OpenAI API: {e}")


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude API client."""
    
    def __init__(self, api_key: str, model: str = "claude-3-haiku-20240307",
                 temperature: float = 0.3, timeout: int = 120):
        super().__init__(model, temperature, timeout)
        self.api_key = api_key
        self.base_url = "https://api.anthropic.com/v1"
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text using Anthropic API."""
        url = f"{self.base_url}/messages"
        
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}]
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data["content"][0]["text"]
        except requests.exceptions.HTTPError as e:
            if response.status_code == 401:
                raise ValueError("Invalid Anthropic API key")
            raise RuntimeError(f"Anthropic API error: {e}")
        except Exception as e:
            raise RuntimeError(f"Error calling Anthropic API: {e}")


def create_llm_client(provider: str = "ollama", model: Optional[str] = None,
                     api_key: Optional[str] = None, base_url: Optional[str] = None,
                     temperature: float = 0.3, timeout: int = 120) -> BaseLLMClient:
    """Create an LLM client based on provider.
    
    Args:
        provider: LLM provider (ollama, openai, anthropic).
        model: Model name.
        api_key: API key for the provider.
        base_url: Base URL for the API.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.
        
    Returns:
        An LLM client instance.
        
    Raises:
        ValueError: If provider is not supported or API key is missing.
    """
    provider = provider.lower()
    
    if provider == "ollama":
        return OllamaClient(
            model=model or "llama3.2",
            base_url=base_url or "http://localhost:11434",
            temperature=temperature,
            timeout=timeout
        )
    
    elif provider == "openai":
        if not api_key:
            raise ValueError("OpenAI API key is required")
        return OpenAIClient(
            api_key=api_key,
            model=model or "gpt-4o-mini",
            base_url=base_url,
            temperature=temperature,
            timeout=timeout
        )
    
    elif provider == "anthropic":
        if not api_key:
            raise ValueError("Anthropic API key is required")
        return AnthropicClient(
            api_key=api_key,
            model=model or "claude-3-haiku-20240307",
            temperature=temperature,
            timeout=timeout
        )
    
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
