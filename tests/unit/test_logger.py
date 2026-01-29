"""
Unit tests for Structured Logging System

Tests the core functionality:
1. PipelineLogger initialization
2. StructuredFormatter JSON output
3. SampleLogger context tracking
4. Stage context manager
5. Log level filtering
6. File handler output
7. Extra fields integration
"""

import pytest
import json
import logging
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from io import StringIO

from src.utils.logger import (
    StructuredFormatter,
    SampleLogger,
    PipelineLogger,
    get_logger,
    configure_logging
)


@pytest.fixture
def clean_loggers():
    """Clean up global logger registry before each test"""
    from src.utils.logger import _loggers
    _loggers.clear()
    yield
    _loggers.clear()


@pytest.fixture
def log_stream():
    """Create a string stream for log capture"""
    return StringIO()


@pytest.fixture
def pipeline_logger(log_stream):
    """Create pipeline logger with stream handler"""
    logger = logging.getLogger("test_pipeline")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    handler = logging.StreamHandler(log_stream)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(StructuredFormatter())
    logger.addHandler(handler)

    return logger


class TestStructuredFormatter:
    """Test StructuredFormatter"""

    def test_format_basic_log(self, pipeline_logger, log_stream):
        """Test basic log formatting"""
        formatter = StructuredFormatter()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None
        )

        formatted = formatter.format(record)
        log_data = json.loads(formatted)

        assert log_data["level"] == "INFO"
        assert log_data["message"] == "Test message"
        assert log_data["logger"] == "test"
        assert "timestamp" in log_data
        assert "module" in log_data
        assert "function" in log_data
        assert "line" in log_data

    def test_format_with_exception(self, pipeline_logger, log_stream):
        """Test log formatting with exception"""
        formatter = StructuredFormatter()

        try:
            raise ValueError("Test error")
        except Exception:
            import sys
            record = logging.LogRecord(
                name="test",
                level=logging.ERROR,
                pathname="test.py",
                lineno=42,
                msg="Error occurred",
                args=(),
                exc_info=sys.exc_info()
            )

        # Format and check it includes exception field
        formatted = formatter.format(record)
        log_data = json.loads(formatted)

        assert log_data["level"] == "ERROR"
        assert log_data["message"] == "Error occurred"
        assert "exception" in log_data

    def test_format_with_extra_fields(self, pipeline_logger, log_stream):
        """Test log formatting with extra fields"""
        formatter = StructuredFormatter()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None
        )

        extra_fields = {
            "sample_id": "sample_001",
            "stage": "build_kg",
            "custom_field": "custom_value"
        }
        record.extra_fields = extra_fields

        formatted = formatter.format(record)
        log_data = json.loads(formatted)

        assert log_data["sample_id"] == "sample_001"
        assert log_data["stage"] == "build_kg"
        assert log_data["custom_field"] == "custom_value"


class TestSampleLogger:
    """Test SampleLogger"""

    def test_initialization(self, pipeline_logger):
        """Test sample logger initialization"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        assert sample_logger.sample_id == "sample_001"
        assert sample_logger.logger == pipeline_logger
        assert sample_logger.current_stage is None
        assert sample_logger.stage_start_time is None

    def test_log_with_context(self, pipeline_logger, log_stream):
        """Test logging with sample context"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        sample_logger.info("Test message", stage="build_kg", custom_field="value")

        log_output = log_stream.getvalue()
        log_data = json.loads(log_output.strip().split('\n')[-1])

        assert log_data["sample_id"] == "sample_001"
        assert log_data["stage"] == "build_kg"
        assert log_data["message"] == "Test message"
        assert log_data["custom_field"] == "value"
        assert "elapsed_seconds" in log_data

    def test_log_levels(self, pipeline_logger, log_stream):
        """Test different log levels"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        sample_logger.debug("Debug message")
        sample_logger.info("Info message")
        sample_logger.warning("Warning message")
        sample_logger.error("Error message")
        sample_logger.critical("Critical message")

        logs = log_stream.getvalue().strip().split('\n')
        assert len(logs) == 5

        levels = [json.loads(log)["level"] for log in logs]
        assert "DEBUG" in levels
        assert "INFO" in levels
        assert "WARNING" in levels
        assert "ERROR" in levels
        assert "CRITICAL" in levels

    def test_stage_context_manager_success(self, pipeline_logger, log_stream):
        """Test stage context manager on success"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        with sample_logger.stage("build_kg"):
            pass

        logs = log_stream.getvalue().strip().split('\n')
        assert len(logs) == 2

        start_log = json.loads(logs[0])
        complete_log = json.loads(logs[1])

        assert start_log["stage"] == "build_kg"
        assert "Starting stage" in start_log["message"]
        assert complete_log["stage"] == "build_kg"
        assert "Completed stage" in complete_log["message"]
        assert complete_log["status"] == "completed"
        assert "stage_elapsed_seconds" in complete_log

    def test_stage_context_manager_failure(self, pipeline_logger, log_stream):
        """Test stage context manager on failure"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        with pytest.raises(ValueError, match="Test error"):
            with sample_logger.stage("build_kg"):
                raise ValueError("Test error")

        logs = log_stream.getvalue().strip().split('\n')
        assert len(logs) == 2

        start_log = json.loads(logs[0])
        failed_log = json.loads(logs[1])

        assert failed_log["stage"] == "build_kg"
        assert "Failed stage" in failed_log["message"]
        assert failed_log["status"] == "failed"
        assert failed_log["error_type"] == "ValueError"
        assert failed_log["error_message"] == "Test error"

    def test_nested_stages(self, pipeline_logger, log_stream):
        """Test nested stage tracking"""
        sample_logger = SampleLogger("sample_001", pipeline_logger)

        with sample_logger.stage("outer_stage"):
            sample_logger.info("In outer stage")
            with sample_logger.stage("inner_stage"):
                sample_logger.info("In inner stage")

        logs = log_stream.getvalue().strip().split('\n')

        # With proper nesting support, we should get:
        # outer_start, outer_info, inner_start, inner_info, inner_complete, outer_complete
        assert len(logs) == 6

        start_log = json.loads(logs[0])
        outer_info_log = json.loads(logs[1])
        inner_start_log = json.loads(logs[2])
        inner_info_log = json.loads(logs[3])
        inner_complete_log = json.loads(logs[4])
        outer_complete_log = json.loads(logs[5])

        assert start_log["stage"] == "outer_stage"
        assert outer_info_log["stage"] == "outer_stage"
        assert inner_start_log["stage"] == "inner_stage"
        assert inner_info_log["stage"] == "inner_stage"
        assert inner_complete_log["stage"] == "inner_stage"
        assert outer_complete_log["stage"] == "outer_stage"

    def test_elapsed_time_tracking(self, pipeline_logger, log_stream):
        """Test elapsed time tracking"""
        import time

        sample_logger = SampleLogger("sample_001", pipeline_logger)

        sample_logger.info("First message")
        time.sleep(0.01)
        sample_logger.info("Second message")

        logs = log_stream.getvalue().strip().split('\n')
        first_elapsed = json.loads(logs[0])["elapsed_seconds"]
        second_elapsed = json.loads(logs[1])["elapsed_seconds"]

        assert second_elapsed > first_elapsed


class TestPipelineLogger:
    """Test PipelineLogger"""

    def test_initialization(self, clean_loggers):
        """Test pipeline logger initialization"""
        logger = PipelineLogger(name="test_pipeline")

        assert logger.logger.name == "test_pipeline"
        assert logger.log_file is None
        assert len(logger.logger.handlers) == 1

    def test_initialization_with_file(self, clean_loggers, tmp_path):
        """Test pipeline logger with file output"""
        log_file = tmp_path / "test.log"
        logger = PipelineLogger(name="test_pipeline", log_file=str(log_file))

        assert logger.log_file == str(log_file)
        assert len(logger.logger.handlers) == 2
        assert Path(log_file).exists()

    def test_log_levels(self, clean_loggers):
        """Test different log levels"""
        logger = PipelineLogger(name="test_pipeline")

        # Should not raise
        logger.debug("Debug")
        logger.info("Info")
        logger.warning("Warning")
        logger.error("Error")
        logger.critical("Critical")

    def test_log_with_extra_fields(self, clean_loggers, tmp_path):
        """Test logging with extra fields"""
        log_file = tmp_path / "test_extra.log"
        logger = PipelineLogger(name="test_extra", log_file=str(log_file))

        logger.info("Test message", custom_field="value", num_items=42)
        logger.logger.handlers[0].close()  # Close file handler to flush

        with open(log_file, 'r') as f:
            log_output = f.read()
        log_data = json.loads(log_output.strip())

        assert log_data["custom_field"] == "value"
        assert log_data["num_items"] == 42

    def test_for_sample(self, clean_loggers):
        """Test creating sample logger"""
        logger = PipelineLogger(name="test_pipeline")
        sample_logger = logger.for_sample("sample_001")

        assert isinstance(sample_logger, SampleLogger)
        assert sample_logger.sample_id == "sample_001"

    def test_sample_context_manager_success(self, clean_loggers, tmp_path):
        """Test sample context manager on success"""
        log_file = tmp_path / "test_sample_success.log"
        logger = PipelineLogger(name="test_sample_success", log_file=str(log_file))

        with logger.sample("sample_001") as sample_logger:
            sample_logger.info("Test message")

        # Close file handler to flush
        logger.logger.handlers[-1].close()

        with open(log_file, 'r') as f:
            log_output = f.read()

        logs = [line for line in log_output.strip().split('\n') if line.strip()]
        assert len(logs) == 3  # start + info + complete

        start_log = json.loads(logs[0])
        info_log = json.loads(logs[1])
        complete_log = json.loads(logs[2])

        assert start_log["sample_id"] == "sample_001"
        assert "Starting synthesis" in start_log["message"]
        assert info_log["sample_id"] == "sample_001"
        assert complete_log["sample_id"] == "sample_001"
        assert "Completed synthesis" in complete_log["message"]
        assert complete_log["status"] == "completed"

    def test_sample_context_manager_failure(self, clean_loggers, tmp_path):
        """Test sample context manager on failure"""
        log_file = tmp_path / "test_sample_fail.log"
        logger = PipelineLogger(name="test_sample_fail", log_file=str(log_file))

        with pytest.raises(ValueError, match="Test error"):
            with logger.sample("sample_001"):
                raise ValueError("Test error")

        # Close file handler to flush
        logger.logger.handlers[-1].close()

        with open(log_file, 'r') as f:
            log_output = f.read()

        logs = [line for line in log_output.strip().split('\n') if line.strip()]
        assert len(logs) == 2

        start_log = json.loads(logs[0])
        failed_log = json.loads(logs[1])

        assert failed_log["sample_id"] == "sample_001"
        assert "Failed synthesis" in failed_log["message"]
        assert failed_log["status"] == "failed"
        assert failed_log["error_type"] == "ValueError"


class TestGetLogger:
    """Test get_logger function"""

    def test_get_logger_creates_new(self, clean_loggers):
        """Test creating new logger"""
        logger = get_logger(name="test_new")

        assert isinstance(logger, PipelineLogger)
        assert logger.logger.name == "test_new"

    def test_get_logger_reuses_existing(self, clean_loggers):
        """Test reusing existing logger"""
        logger1 = get_logger(name="test_reuse")
        logger2 = get_logger(name="test_reuse")

        assert logger1 is logger2

    def test_get_logger_force_recreate(self, clean_loggers):
        """Test force recreation of logger"""
        logger1 = get_logger(name="test_recreate")
        logger2 = get_logger(name="test_recreate", force_recreate=True)

        assert logger1 is not logger2


class TestConfigureLogging:
    """Test configure_logging function"""

    def test_configure_basic(self, clean_loggers):
        """Test basic configuration"""
        configure_logging(log_level="INFO")

        logger = get_logger()
        assert logger.logger.level == logging.INFO

    def test_configure_with_file(self, clean_loggers, tmp_path):
        """Test configuration with log file"""
        log_file = tmp_path / "test_config.log"
        configure_logging(log_file=str(log_file), log_level="DEBUG")

        logger = get_logger()
        assert logger.log_file == str(log_file)
        assert Path(log_file).exists()

    @pytest.mark.parametrize("level_name,expected_level", [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL)
    ])
    def test_configure_log_levels(self, clean_loggers, level_name, expected_level):
        """Test different log level configurations"""
        configure_logging(log_level=level_name)

        logger = get_logger()
        assert logger.logger.level == expected_level


class TestIntegration:
    """Integration tests for logging system"""

    def test_full_pipeline_logging(self, clean_loggers, tmp_path):
        """Test logging through full pipeline flow"""
        log_file = tmp_path / "test_integration.log"
        logger = PipelineLogger(name="integration_test", log_file=str(log_file))

        logger.info("Pipeline started", version="1.0")

        try:
            with logger.sample("sample_001") as sample_logger:
                with sample_logger.stage("build_kg"):
                    sample_logger.info("Entity index built", num_entities=150)

                with sample_logger.stage("generate_question"):
                    sample_logger.info("Question generated")
                    raise ValueError("Stage failed")
        except ValueError:
            pass  # Expected exception

        # Close file handler to flush
        logger.logger.handlers[-1].close()

        with open(log_file, 'r') as f:
            log_output = f.read()

        logs = [line for line in log_output.strip().split('\n') if line.strip()]

        # Should have:
        # 1. Pipeline started
        # 2. Sample started
        # 3. Stage started (build_kg)
        # 4. Entity index built
        # 5. Stage completed (build_kg)
        # 6. Stage started (generate_question)
        # 7. Question generated
        # 8. Stage failed (generate_question)
        # 9. Sample failed
        assert len(logs) == 9

        # Verify log structure
        for log_str in logs:
            log_data = json.loads(log_str)
            assert "timestamp" in log_data
            assert "level" in log_data
            assert "message" in log_data

    def test_json_output_valid(self, clean_loggers, tmp_path):
        """Test that all JSON output is valid"""
        log_file = tmp_path / "test_json_valid.log"
        logger = PipelineLogger(name="json_valid_test", log_file=str(log_file))

        logger.info("Test 1")
        logger.warning("Test 2", field="value")
        logger.error("Test 3", num=42)

        # Close file handler to flush
        logger.logger.handlers[-1].close()

        with open(log_file, 'r') as f:
            log_output = f.read()

        logs = [line for line in log_output.strip().split('\n') if line.strip()]

        for log_str in logs:
            # Should not raise
            log_data = json.loads(log_str)
            assert isinstance(log_data, dict)
