"""
Structured Logging System for Data Synthesis Pipeline

Provides JSON-formatted logging with sample and stage level tracking.
Supports multiple log levels (DEBUG, INFO, WARNING, ERROR) and structured output.

Usage:
    from src.utils.logger import get_logger

    logger = get_logger("pipeline")
    logger.info("Starting pipeline", sample_id="sample_001", stage="build_kg")
    logger.error("API call failed", sample_id="sample_001", error_code=500)
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from contextlib import contextmanager


class StructuredFormatter(logging.Formatter):
    """
    Custom formatter that outputs logs as JSON
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON

        Args:
            record: Log record to format

        Returns:
            JSON-formatted log string
        """
        # Base log data
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields from record
        if hasattr(record, 'extra_fields'):
            log_data.update(record.extra_fields)

        return json.dumps(log_data, ensure_ascii=False)


class SampleLogger:
    """
    Logger for tracking synthesis progress for individual samples

    Maintains per-sample log context and provides structured logging
    """

    def __init__(self, sample_id: str, logger: logging.Logger):
        """
        Initialize sample logger

        Args:
            sample_id: Sample identifier
            logger: Base logger instance
        """
        self.sample_id = sample_id
        self.logger = logger
        self.start_time = datetime.utcnow()
        self.stage_start_time = None
        self.current_stage = None

    def _log_with_context(
        self,
        level: int,
        message: str,
        stage: Optional[str] = None,
        **extra_fields
    ) -> None:
        """
        Log message with sample context

        Args:
            level: Log level (logging.DEBUG, INFO, WARNING, ERROR)
            message: Log message
            stage: Current pipeline stage
            **extra_fields: Additional structured fields
        """
        # Add sample context
        context = {
            "sample_id": self.sample_id,
            "elapsed_seconds": (datetime.utcnow() - self.start_time).total_seconds()
        }

        if stage:
            context["stage"] = stage
        elif self.current_stage:
            context["stage"] = self.current_stage

        if self.stage_start_time and (stage or self.current_stage):
            context["stage_elapsed_seconds"] = (
                datetime.utcnow() - self.stage_start_time
            ).total_seconds()

        context.update(extra_fields)

        # Log with context
        extra = {"extra_fields": context}
        self.logger.log(level, message, extra=extra)

    def debug(self, message: str, stage: Optional[str] = None, **kwargs) -> None:
        """Log debug message"""
        self._log_with_context(logging.DEBUG, message, stage, **kwargs)

    def info(self, message: str, stage: Optional[str] = None, **kwargs) -> None:
        """Log info message"""
        self._log_with_context(logging.INFO, message, stage, **kwargs)

    def warning(self, message: str, stage: Optional[str] = None, **kwargs) -> None:
        """Log warning message"""
        self._log_with_context(logging.WARNING, message, stage, **kwargs)

    def error(self, message: str, stage: Optional[str] = None, **kwargs) -> None:
        """Log error message"""
        self._log_with_context(logging.ERROR, message, stage, **kwargs)

    def critical(self, message: str, stage: Optional[str] = None, **kwargs) -> None:
        """Log critical message"""
        self._log_with_context(logging.CRITICAL, message, stage, **kwargs)

    @contextmanager
    def stage(self, stage_name: str):
        """
        Context manager for tracking pipeline stages

        Usage:
            with sample_logger.stage("build_kg"):
                # ... perform stage operations
                pass

        Args:
            stage_name: Name of the pipeline stage
        """
        self.info(f"Starting stage: {stage_name}", stage=stage_name)
        start_time = datetime.utcnow()
        old_stage_start_time = self.stage_start_time
        old_current_stage = self.current_stage

        self.stage_start_time = start_time
        self.current_stage = stage_name

        try:
            yield
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            self.info(
                f"Completed stage: {stage_name}",
                stage=stage_name,
                stage_elapsed_seconds=elapsed,
                status="completed"
            )
        except Exception as e:
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            self.error(
                f"Failed stage: {stage_name}",
                stage=stage_name,
                stage_elapsed_seconds=elapsed,
                status="failed",
                error_type=type(e).__name__,
                error_message=str(e)
            )
            raise
        finally:
            # Restore previous stage state (for nested stages)
            self.stage_start_time = old_stage_start_time
            self.current_stage = old_current_stage


class PipelineLogger:
    """
    Main logger for the synthesis pipeline

    Provides both general logging and per-sample logging capabilities
    """

    def __init__(
        self,
        name: str = "synthesis_pipeline",
        log_file: Optional[str] = None,
        level: int = logging.INFO,
        json_output: bool = True
    ):
        """
        Initialize pipeline logger

        Args:
            name: Logger name
            log_file: Optional file path for log output
            level: Logging level (default: INFO)
            json_output: Whether to output JSON format (default: True)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)

        if json_output:
            console_handler.setFormatter(StructuredFormatter())
        else:
            console_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            )

        self.logger.addHandler(console_handler)

        # File handler (if specified)
        self.log_file = log_file
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(StructuredFormatter())
            self.logger.addHandler(file_handler)

    def _log_with_context(
        self,
        level: int,
        message: str,
        **extra_fields
    ) -> None:
        """
        Log message with extra context

        Args:
            level: Log level
            message: Log message
            **extra_fields: Additional structured fields
        """
        extra = {"extra_fields": extra_fields}
        self.logger.log(level, message, extra=extra)

    def debug(self, message: str, **kwargs) -> None:
        """Log debug message"""
        self._log_with_context(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs) -> None:
        """Log info message"""
        self._log_with_context(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs) -> None:
        """Log warning message"""
        self._log_with_context(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs) -> None:
        """Log error message"""
        self._log_with_context(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs) -> None:
        """Log critical message"""
        self._log_with_context(logging.CRITICAL, message, **kwargs)

    def for_sample(self, sample_id: str) -> SampleLogger:
        """
        Create a sample-specific logger

        Args:
            sample_id: Sample identifier

        Returns:
            SampleLogger instance
        """
        return SampleLogger(sample_id, self.logger)

    @contextmanager
    def sample(self, sample_id: str):
        """
        Context manager for tracking sample synthesis

        Usage:
            with pipeline_logger.sample("sample_001"):
                # ... perform synthesis
                pass

        Args:
            sample_id: Sample identifier
        """
        self.info(f"Starting synthesis for sample: {sample_id}", sample_id=sample_id)
        start_time = datetime.utcnow()

        try:
            sample_logger = self.for_sample(sample_id)
            yield sample_logger

            elapsed = (datetime.utcnow() - start_time).total_seconds()
            self.info(
                f"Completed synthesis for sample: {sample_id}",
                sample_id=sample_id,
                elapsed_seconds=elapsed,
                status="completed"
            )
        except Exception as e:
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            self.error(
                f"Failed synthesis for sample: {sample_id}",
                sample_id=sample_id,
                elapsed_seconds=elapsed,
                status="failed",
                error_type=type(e).__name__,
                error_message=str(e)
            )
            raise


# Global logger registry
_loggers: Dict[str, PipelineLogger] = {}


def get_logger(
    name: str = "synthesis_pipeline",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    force_recreate: bool = False
) -> PipelineLogger:
    """
    Get or create a pipeline logger

    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
        force_recreate: Force recreation of existing logger

    Returns:
        PipelineLogger instance
    """
    if name not in _loggers or force_recreate:
        _loggers[name] = PipelineLogger(
            name=name,
            log_file=log_file,
            level=level
        )
    return _loggers[name]


def configure_logging(
    log_file: Optional[str] = None,
    log_level: str = "INFO",
    json_output: bool = True
) -> None:
    """
    Configure global logging settings

    Args:
        log_file: Optional log file path
        log_level: Log level name (DEBUG, INFO, WARNING, ERROR)
        json_output: Whether to use JSON formatting
    """
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL
    }

    level = level_map.get(log_level.upper(), logging.INFO)

    get_logger(
        name="synthesis_pipeline",
        log_file=log_file,
        level=level
    )


if __name__ == "__main__":
    # Test the logger

    # Configure logging
    configure_logging(
        log_file="data/interim/synthesis.log",
        log_level="INFO"
    )

    logger = get_logger()

    # Test general logging
    logger.info("Pipeline started", version="1.0")
    logger.warning("This is a warning", code=123)
    logger.error("This is an error", error_code=500)

    # Test sample logging
    with logger.sample("sample_001") as sample_logger:
        sample_logger.info("Sample context created")

        with sample_logger.stage("build_kg"):
            sample_logger.debug("Building entity index", num_entities=150)
            sample_logger.debug("Building relation graph", num_edges=200)

        with sample_logger.stage("generate_question"):
            sample_logger.info("Question generated", question="Test question?")

        # Simulate error
        with sample_logger.stage("error_stage"):
            sample_logger.error("Something went wrong", error_code=404)
            raise ValueError("Test error")

    print("\n✓ Logging test complete")
