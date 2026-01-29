"""
Configuration Management System for Europe PMC CopyPaste Data Synthesis

Supports environment-based configuration with YAML overrides:
- base.yaml: Base configuration
- dev.yaml: Development overrides
- production.yaml: Production overrides

Usage:
    from config.settings import settings

    # Access configuration
    api_key = settings.llm.api_key
    model = settings.llm.model
    annotations_path = settings.data.annotations_path
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import yaml


class LLMConfig(BaseModel):
    """LLM API Configuration"""
    provider: str = "zhipu"
    model: str = "glm-4-plus"
    base_url: str = "https://open.bigmodel.cn/api/paas/v4/"
    api_key: str = Field(default="", env="ZHIPU_API_KEY")
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 60
    max_retries: int = 3
    retry_delay: int = 2


class DataPaths(BaseModel):
    """Data Path Configuration"""
    annotations_path: str = "annotations/JSON/ner_rel_fulltext_full.json"
    articles_dir: str = "articles/Sentencised/"
    interim_dir: str = "data/interim/"
    final_dir: str = "data/final/"

    def ensure_dirs(self):
        """Ensure output directories exist"""
        Path(self.interim_dir).mkdir(parents=True, exist_ok=True)
        Path(self.final_dir).mkdir(parents=True, exist_ok=True)


class KGConfig(BaseModel):
    """Knowledge Graph Configuration"""
    min_cross_doc_docs: int = 2
    max_chain_length: int = 5


class QuestionGenConfig(BaseModel):
    """Question Generation Configuration"""
    num_samples: int = 2000
    min_documents: int = 2
    max_documents: int = 5
    min_noise_papers: int = 1
    max_noise_papers: int = 3


class DocRetrievalConfig(BaseModel):
    """Document Retrieval Configuration"""
    noise_strategy: str = "jaccard"
    jaccard_min: float = 0.3
    jaccard_max: float = 0.6


class FactExtractionConfig(BaseModel):
    """Supporting Facts Extraction Configuration"""
    max_sentences: int = 10
    verify_minimization: bool = True


class AnswerGenConfig(BaseModel):
    """Answer Generation Configuration"""
    evidence_tag: str = "<|EVIDENCE|>"
    think_tag: str = "<|think|>"
    answer_tag: str = "<|answer|>"


class QualityConfig(BaseModel):
    """Quality Control Configuration"""
    min_cross_doc_pmcids: int = 2
    require_entity_coverage: bool = True
    require_minimization: bool = True
    require_evidence_copy: bool = True
    min_pass_rate: float = 0.8


class BatchConfig(BaseModel):
    """Batch Processing Configuration"""
    batch_size: int = 10
    checkpoint_interval: int = 100
    parallel_calls: int = 5
    rate_limit: int = 50


class LoggingConfig(BaseModel):
    """Logging Configuration"""
    level: str = "INFO"
    format: str = "json"
    log_file: str = "logs/synthesis.log"


class Settings(BaseModel):
    """Main Settings Container"""
    environment: str = "base"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    data: DataPaths = Field(default_factory=DataPaths)
    kg: KGConfig = Field(default_factory=KGConfig)
    question_generation: QuestionGenConfig = Field(default_factory=QuestionGenConfig)
    doc_retrieval: DocRetrievalConfig = Field(default_factory=DocRetrievalConfig)
    fact_extraction: FactExtractionConfig = Field(default_factory=FactExtractionConfig)
    answer_generation: AnswerGenConfig = Field(default_factory=AnswerGenConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file"""
    if not config_path.exists():
        return {}

    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}


def get_config_dir() -> Path:
    """Get configuration directory"""
    # Try relative to this file first
    current_dir = Path(__file__).parent
    if (current_dir / "base.yaml").exists():
        return current_dir

    # Fallback to project root
    project_root = Path(__file__).parent.parent
    config_dir = project_root / "config"
    if config_dir.exists():
        return config_dir

    raise FileNotFoundError(f"Configuration directory not found")


def load_settings(environment: str = "base") -> Settings:
    """
    Load settings from YAML configuration files

    Args:
        environment: Environment name (base, dev, production)

    Returns:
        Settings object with merged configuration
    """
    config_dir = get_config_dir()

    # Load base configuration
    base_config = load_yaml_config(config_dir / "base.yaml")

    # Load environment-specific overrides
    env_config = load_yaml_config(config_dir / f"{environment}.yaml")

    # Merge configurations (env overrides base)
    merged_config = {**base_config, **env_config}

    # Create Settings object
    return Settings(**merged_config)


# Global settings instance (lazy-loaded)
_settings: Optional[Settings] = None


def get_settings(environment: Optional[str] = None) -> Settings:
    """
    Get global settings instance

    Args:
        environment: Environment name (uses env var if not provided)

    Returns:
        Settings object
    """
    global _settings

    if _settings is None or environment is not None:
        if environment is None:
            environment = os.getenv("SYNTHESIS_ENV", "base")

        _settings = load_settings(environment)

        # Ensure output directories exist
        _settings.data.ensure_dirs()

    return _settings


# Convenience accessor
settings: Settings = get_settings()


if __name__ == "__main__":
    # Test configuration loading
    import sys

    env = sys.argv[1] if len(sys.argv) > 1 else "base"
    test_settings = get_settings(env)

    print(f"Environment: {test_settings.environment}")
    print(f"LLM Model: {test_settings.llm.model}")
    print(f"Annotations Path: {test_settings.data.annotations_path}")
    print(f"Number of Samples: {test_settings.question_generation.num_samples}")
