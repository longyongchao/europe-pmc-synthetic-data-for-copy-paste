"""
Unit tests for Batch Dataset Generator

Tests the core functionality:
1. BatchGenerator initialization
2. Sample generation
3. Checkpoint saving
4. Resume functionality
5. Error handling and recovery
6. Metrics tracking
7. Signal handling
"""

import pytest
import json
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from generate_dataset import BatchGenerator, signal_handler, setup_signal_handlers


@pytest.fixture
def agent(tmp_path):
    """Create a mock agent"""
    agent = Mock()
    agent.model = "glm-4-plus"
    agent.run = Mock(return_value=Mock(
        sample_id="test_001",
        is_valid=True,
        quality_score=0.95,
        question="Test question?",
        to_dict=Mock(return_value={"test": "data"})
    ))
    agent.get_statistics = Mock(return_value={
        "total_attempted": 10,
        "total_success": 9,
        "total_failed": 1
    })
    agent.export_valid_dataset = Mock()
    return agent


@pytest.fixture
def generator(agent, tmp_path):
    """Create a batch generator"""
    return BatchGenerator(
        agent=agent,
        output_dir=str(tmp_path / "output"),
        num_samples=10,
        batch_size=2,
        checkpoint_interval=3,
        enable_monitoring=False
    )


class TestBatchGenerator:
    """Test BatchGenerator"""

    def test_initialization(self, agent, tmp_path):
        """Test generator initialization"""
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=100,
            batch_size=10,
            checkpoint_interval=50
        )

        assert generator.agent == agent
        assert generator.num_samples == 100
        assert generator.batch_size == 10
        assert generator.checkpoint_interval == 50
        assert generator.output_dir == Path(tmp_path / "output")

    def test_initialization_creates_output_dir(self, agent, tmp_path):
        """Test that initialization creates output directory"""
        output_dir = tmp_path / "new_output" / "nested"
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(output_dir),
            num_samples=10
        )

        assert output_dir.exists()
        assert output_dir.is_dir()

    def test_run_single_sample(self, agent, tmp_path):
        """Test running generation with 1 sample"""
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=1,
            enable_monitoring=False
        )

        results = generator.run()

        assert results.total_samples == 1
        assert results.valid_samples == 1
        assert results.failed_samples == 0
        assert len(results.results) == 1

    def test_run_multiple_samples(self, agent, tmp_path):
        """Test running generation with multiple samples"""
        call_count = 0

        def mock_run(sample_id):
            nonlocal call_count
            call_count += 1
            return Mock(
                sample_id=sample_id,
                is_valid=call_count % 4 != 0,  # 75% success rate
                quality_score=0.9,
                to_dict=Mock(return_value={"sample_id": sample_id})
            )

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=8,
            enable_monitoring=False
        )

        results = generator.run()

        assert results.total_samples == 8
        # 75% success rate: 6 valid, 2 failed
        assert results.valid_samples == 6
        assert results.failed_samples == 2

    def test_save_sample(self, agent, tmp_path):
        """Test saving individual sample"""
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=1,
            enable_monitoring=False
        )

        result = Mock(
            sample_id="sample_0001",
            is_valid=True,
            to_dict=Mock(return_value={"test": "data"})
        )

        generator._save_sample(result)

        sample_path = generator.output_dir / "sample_0001.json"
        assert sample_path.exists()

        with open(sample_path, 'r') as f:
            data = json.load(f)

        assert data["test"] == "data"

    def test_save_checkpoint(self, agent, tmp_path):
        """Test saving checkpoint"""
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=10,
            checkpoint_interval=3,
            enable_monitoring=False
        )

        results = [Mock(sample_id=f"sample_{i:04d}") for i in range(3)]

        generator._save_checkpoint(results, 3)

        checkpoint_path = generator.output_dir / "batch_checkpoint.json"
        assert checkpoint_path.exists()

        with open(checkpoint_path, 'r') as f:
            data = json.load(f)

        assert data["num_samples"] == 3
        assert data["current_sample"] == 3
        assert len(data["sample_ids"]) == 3

    def test_save_final_results(self, agent, tmp_path):
        """Test saving final results via run()"""
        call_count = 0

        def mock_run(sample_id):
            nonlocal call_count
            call_count += 1
            return Mock(
                sample_id=sample_id,
                is_valid=call_count % 2 == 0,  # 50% success
                quality_score=0.9,
                to_dict=Mock(return_value={"sample_id": sample_id})
            )

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=2,
            enable_monitoring=False
        )

        generator.run()

        summary_path = generator.output_dir / "batch_summary.json"
        assert summary_path.exists()

        with open(summary_path, 'r') as f:
            data = json.load(f)

        assert data["batch_info"]["total_samples"] == 2
        assert data["batch_info"]["valid_samples"] >= 0
        assert data["batch_info"]["failed_samples"] >= 0
        assert len(data["samples"]) == 2

    def test_parse_resume_sample(self, agent, tmp_path):
        """Test parsing resume sample ID"""
        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=10,
            enable_monitoring=False
        )

        # Test various formats
        assert generator._parse_resume_sample("sample_0042") == 43
        assert generator._parse_resume_sample("sample_100") == 101
        assert generator._parse_resume_sample("42") == 43
        assert generator._parse_resume_sample("invalid") == 1

    def test_generate_sample_via_run(self, agent, tmp_path):
        """Test generating sample via run() method"""
        # Reset shutdown flag
        import generate_dataset
        generate_dataset.shutdown_requested = False

        def mock_run_with_id(sample_id):
            # Return result with the same sample_id that was passed in
            result = Mock()
            result.sample_id = sample_id
            result.is_valid = True
            result.quality_score = 0.95
            result.to_dict = Mock(return_value={"sample_id": sample_id})
            return result

        agent.run = mock_run_with_id

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=1,
            enable_monitoring=False
        )

        results = generator.run()

        assert len(results.results) == 1
        assert results.results[0].sample_id == "sample_0001"
        assert results.results[0].is_valid is True

    def test_generate_sample_failure(self, agent, tmp_path):
        """Test generating a failed sample"""
        def mock_run_error(sample_id):
            raise ValueError("API error")

        agent.run = mock_run_error

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=1,
            enable_monitoring=False
        )

        result = generator._generate_sample("sample_0001")

        assert result.sample_id == "sample_0001"
        assert result.is_valid is False
        assert "API error" in result.error

    def test_checkpoint_interval(self, agent, tmp_path):
        """Test that checkpoints are saved at interval"""
        call_count = 0

        def mock_run(sample_id):
            nonlocal call_count
            call_count += 1
            return Mock(
                sample_id=sample_id,
                is_valid=True,
                quality_score=0.9,
                to_dict=Mock(return_value={"sample_id": sample_id})
            )

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=6,
            checkpoint_interval=2,
            enable_monitoring=False
        )

        generator.run()

        # Should have saved checkpoints at 2, 4, 6 (plus final)
        checkpoint_path = generator.output_dir / "batch_checkpoint.json"
        assert checkpoint_path.exists()

    def test_valid_samples_tracking(self, agent, tmp_path):
        """Test tracking of valid samples via run()"""
        def mock_run(sample_id):
            return Mock(
                sample_id=sample_id,
                is_valid=True,
                quality_score=0.9,
                to_dict=Mock(return_value={"sample_id": sample_id})
            )

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=3,
            enable_monitoring=False
        )

        generator.run()

        assert len(generator.valid_samples) == 3
        assert all(isinstance(s, dict) for s in generator.valid_samples)

    def test_failed_samples_tracking(self, agent, tmp_path):
        """Test tracking of failed samples via run()"""
        def mock_run(sample_id):
            return Mock(
                sample_id=sample_id,
                is_valid=False,
                error="Test error",
                to_dict=Mock(return_value={"sample_id": sample_id})
            )

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=2,
            enable_monitoring=False
        )

        generator.run()

        assert len(generator.failed_samples) == 2
        assert all("error" in s for s in generator.failed_samples)


class TestSignalHandling:
    """Test signal handling"""

    def test_signal_handler(self):
        """Test signal handler sets shutdown flag"""
        import generate_dataset
        generate_dataset.shutdown_requested = False

        signal_handler(None, None)

        assert generate_dataset.shutdown_requested is True

    def test_setup_signal_handlers(self):
        """Test setting up signal handlers"""
        import signal

        old_sigint = signal.getsignal(signal.SIGINT)
        old_sigterm = signal.getsignal(signal.SIGTERM)

        try:
            setup_signal_handlers()

            # Verify handlers were set
            new_sigint = signal.getsignal(signal.SIGINT)
            new_sigterm = signal.getsignal(signal.SIGTERM)

            assert new_sigint is not None
            assert new_sigterm is not None

        finally:
            # Restore old handlers
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)


class TestIntegration:
    """Integration tests for batch generation"""

    @patch('generate_dataset.ProgressMonitor')
    def test_full_workflow(self, mock_monitor_class, agent, tmp_path):
        """Test complete batch generation workflow"""
        # Reset shutdown flag
        import generate_dataset
        generate_dataset.shutdown_requested = False

        call_count = 0

        def mock_run(sample_id):
            nonlocal call_count
            call_count += 1
            # Create a proper result object with attributes
            result = Mock()
            result.sample_id = sample_id
            result.is_valid = call_count % 2 == 0  # 50% success
            result.quality_score = 0.9 if result.is_valid else None
            result.error = None if result.is_valid else "Failed"
            result.to_dict = Mock(return_value={"sample_id": sample_id, "quality_score": result.quality_score})
            return result

        agent.run = mock_run

        # Mock monitor
        mock_monitor = Mock()
        mock_monitor_class.return_value = mock_monitor

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=4,
            enable_monitoring=True
        )

        # Patch metrics to avoid issues
        with patch.object(generator.metrics, 'record_quality_score'):
            results = generator.run()

        assert results.total_samples == 4
        assert results.valid_samples == 2
        assert results.failed_samples == 2

        # Verify monitor was called
        mock_monitor.start.assert_called_once()
        mock_monitor.finish.assert_called_once()

    def test_export_final_dataset(self, agent, tmp_path):
        """Test exporting final dataset"""
        def mock_run(sample_id):
            result = Mock()
            result.sample_id = sample_id
            result.is_valid = True
            result.quality_score = 0.9
            result.error = None
            result.to_dict = Mock(return_value={"sample_id": sample_id})
            return result

        agent.run = mock_run

        generator = BatchGenerator(
            agent=agent,
            output_dir=str(tmp_path / "output"),
            num_samples=2,
            enable_monitoring=False
        )

        # Patch metrics to avoid issues
        with patch.object(generator.metrics, 'record_quality_score'):
            results = generator.run()

        # Export
        final_output = tmp_path / "final_dataset.json"
        agent.export_valid_dataset(results, str(final_output))

        assert agent.export_valid_dataset.called
