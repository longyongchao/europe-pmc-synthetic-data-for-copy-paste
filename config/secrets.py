"""
Secrets Management System

Securely loads API keys and secrets from multiple sources:
1. secrets.yaml file (gitignored)
2. Environment variables
3. Direct input (for testing)

Priority: Environment Variables > secrets.yaml > Direct Input

Usage:
    from config.secrets import get_secret

    # Get Zhipu API key
    api_key = get_secret("zhipu_api_key")

    # Or use the secrets accessor
    from config.secrets import secrets
    api_key = secrets.llm.zhipu_api_key
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class LLMSecrets(BaseModel):
    """LLM API Secrets"""
    zhipu_api_key: str = Field(default="", env="ZHIPU_API_KEY")
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    azure_api_key: str = Field(default="", env="AZURE_API_KEY")


class Secrets(BaseModel):
    """All Secrets Container"""
    llm: LLMSecrets = Field(default_factory=LLMSecrets)


def load_secrets_from_yaml(secrets_path: Path) -> Dict[str, Any]:
    """Load secrets from YAML file"""
    if not secrets_path.exists():
        return {}

    import yaml
    with open(secrets_path, 'r') as f:
        return yaml.safe_load(f) or {}


def get_secrets_dir() -> Path:
    """Get secrets directory"""
    # Try relative to this file first
    current_dir = Path(__file__).parent
    if (current_dir / "secrets.yaml").exists():
        return current_dir

    # Fallback to project root
    project_root = Path(__file__).parent.parent
    config_dir = project_root / "config"
    if (config_dir / "secrets.yaml").exists():
        return config_dir

    # Return current dir even if file doesn't exist (will use env vars)
    return current_dir


def load_secrets() -> Secrets:
    """
    Load secrets from multiple sources

    Priority: Environment Variables > secrets.yaml
    """
    secrets_dir = get_secrets_dir()
    secrets_path = secrets_dir / "secrets.yaml"

    # Load from YAML
    yaml_secrets = load_secrets_from_yaml(secrets_path)

    # Create Secrets object (pydantic will automatically check env vars)
    return Secrets(**yaml_secrets)


# Global secrets instance (lazy-loaded)
_secrets: Optional[Secrets] = None


def get_secrets() -> Secrets:
    """Get global secrets instance"""
    global _secrets

    if _secrets is None:
        _secrets = load_secrets()

    return _secrets


def get_secret(key: str, default: str = "") -> str:
    """
    Get a specific secret by key

    Args:
        key: Secret key (e.g., "zhipu_api_key", "llm.zhipu_api_key")
        default: Default value if not found

    Returns:
        Secret value

    Examples:
        get_secret("zhipu_api_key")
        get_secret("llm.zhipu_api_key")
    """
    secrets = get_secrets()

    # Support dot notation
    if "." in key:
        parts = key.split(".")
        value = secrets
        for part in parts:
            if hasattr(value, part):
                value = getattr(value, part)
            else:
                return default
        return str(value) if value else default
    else:
        # Try to find in llm secrets first
        if hasattr(secrets.llm, key):
            return getattr(secrets.llm, key)

        return default


def validate_secrets() -> tuple[bool, list[str]]:
    """
    Validate that required secrets are configured

    Returns:
        (is_valid, missing_secrets)
    """
    secrets = get_secrets()
    missing = []

    # Check if at least one LLM API key is configured
    if not secrets.llm.zhipu_api_key and not secrets.llm.openai_api_key:
        missing.append("zhipu_api_key or openai_api_key")

    return len(missing) == 0, missing


# Convenience accessor
secrets: Secrets = get_secrets()


if __name__ == "__main__":
    # Test secrets loading
    import sys

    # Validate secrets
    is_valid, missing = validate_secrets()

    if not is_valid:
        print(f"❌ Missing required secrets: {', '.join(missing)}")
        print("\nPlease configure secrets in config/secrets.yaml or set environment variables:")
        print("  export ZHIPU_API_KEY='your-key-here'")
        sys.exit(1)

    print("✅ All secrets configured successfully")

    # Show secrets status (without showing actual values)
    secrets = get_secrets()
    print(f"\nSecrets Status:")
    print(f"  Zhipu API Key: {'✓ Configured' if secrets.llm.zhipu_api_key else '✗ Not set'}")
    print(f"  OpenAI API Key: {'✓ Configured' if secrets.llm.openai_api_key else '✗ Not set'}")
    print(f"  Azure API Key: {'✓ Configured' if secrets.llm.azure_api_key else '✗ Not set'}")
