"""
Unit tests for Progress Monitoring Dashboard

Tests the core functionality:
1. ProgressMonitor initialization
2. Sample start/update tracking
3. Progress calculation
4. ETA calculation
5. Display rendering
6. Resource tracking
7. Summary generation
"""

import pytest
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock
from io import StringIO

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from monitor_progress import (
    SampleStatus,
    ProgressSnapshot,
    ProgressMonitor
)


@pytest.fixture
def monitor():
    """Create a progress monitor"""
    return ProgressMonitor(total_samples=100)


class TestSampleStatus:
    """Test SampleStatus dataclass"""

    def test_creation(self):
        """Test creating sample status"""
        status = SampleStatus(
            sample_id="sample_001",
            status="completed",
            start_time=datetime.utcnow(),
            end_time=datetime.utcnow(),
            quality_score=0.95
        )

        assert status.sample_id == "sample_001"
        assert status.status == "completed"
        assert status.quality_score == 0.95


class TestProgressSnapshot:
    """Test ProgressSnapshot dataclass"""

    def test_creation(self):
        """Test creating progress snapshot"""
        snapshot = ProgressSnapshot(
            total_samples=100,
            completed_samples=50,
            failed_samples=5,
            success_rate=0.9,
            progress_percent=50.0,
            elapsed_seconds=60.0,
            eta_seconds=60.0,
            current_sample_id="sample_050",
            current_stage="generate_question",
            samples_per_second=0.83,
            api_calls=250,
            total_tokens=50000,
            estimated_cost_usd=0.25
        )

        assert snapshot.total_samples == 100
        assert snapshot.completed_samples == 50
        assert snapshot.success_rate == 0.9
        assert snapshot.progress_percent == 50.0


class TestProgressMonitor:
    """Test ProgressMonitor"""

    def test_initialization(self):
        """Test monitor initialization"""
        monitor = ProgressMonitor(
            total_samples=200,
            refresh_interval=1.0,
            show_bar=True,
            show_details=True
        )

        assert monitor.total_samples == 200
        assert monitor.refresh_interval == 1.0
        assert monitor.show_bar is True
        assert monitor.completed_samples == 0
        assert monitor.failed_samples == 0

    def test_start(self, monitor):
        """Test starting monitor"""
        monitor.start()

        assert monitor.start_time is not None
        assert monitor.last_refresh_time is not None
        assert monitor.start_time == monitor.last_refresh_time

    def test_update_sample_start(self, monitor):
        """Test updating sample start"""
        monitor.update_sample_start("sample_001", "build_kg")

        assert monitor.current_sample_id == "sample_001"
        assert monitor.current_stage == "build_kg"

    def test_update_sample_complete_success(self, monitor):
        """Test updating completed sample successfully"""
        monitor.start()

        monitor.update_sample_complete(
            success=True,
            quality_score=0.95,
            api_calls=5,
            tokens_used=1000,
            cost_usd=0.01
        )

        assert monitor.completed_samples == 1
        assert monitor.failed_samples == 0
        assert monitor.api_calls == 5
        assert monitor.total_tokens == 1000
        assert monitor.estimated_cost_usd == 0.01
        assert len(monitor.sample_timestamps) == 1

    def test_update_sample_complete_failure(self, monitor):
        """Test updating failed sample"""
        monitor.start()

        monitor.update_sample_complete(
            success=False,
            error="API error",
            api_calls=2,
            tokens_used=100,
            cost_usd=0.001
        )

        assert monitor.completed_samples == 1
        assert monitor.failed_samples == 1

    def test_update_stage(self, monitor):
        """Test updating current stage"""
        monitor.update_stage("validate_quality")

        assert monitor.current_stage == "validate_quality"

    def test_get_snapshot_before_start(self, monitor):
        """Test getting snapshot before starting"""
        with pytest.raises(RuntimeError, match="Monitor not started"):
            monitor.get_snapshot()

    def test_get_snapshot(self, monitor):
        """Test getting progress snapshot"""
        monitor.start()

        monitor.update_sample_complete(success=True, api_calls=5, tokens_used=1000)
        monitor.update_sample_complete(success=True, api_calls=5, tokens_used=1000)
        monitor.update_sample_complete(success=False, api_calls=2, tokens_used=100)

        snapshot = monitor.get_snapshot()

        assert snapshot.total_samples == 100
        assert snapshot.completed_samples == 3
        assert snapshot.failed_samples == 1
        assert snapshot.success_rate == 2/3
        assert snapshot.progress_percent == 3.0
        assert snapshot.api_calls == 12
        assert snapshot.total_tokens == 2100
        assert snapshot.estimated_cost_usd == 0.0
        assert snapshot.elapsed_seconds > 0

    def test_eta_calculation_zero_samples(self, monitor):
        """Test ETA calculation with zero samples"""
        monitor.start()

        snapshot = monitor.get_snapshot()
        assert snapshot.eta_seconds == 0.0

    def test_eta_calculation_with_samples(self, monitor):
        """Test ETA calculation with samples"""
        monitor.start()

        # Simulate some samples
        for i in range(10):
            monitor.update_sample_complete(success=True)
            time.sleep(0.01)

        snapshot = monitor.get_snapshot()

        # ETA should be reasonable (90 samples remaining at current rate)
        assert snapshot.eta_seconds > 0
        assert snapshot.eta_seconds < 1000  # Should be less than 16 minutes

    def test_samples_per_second_calculation(self, monitor):
        """Test samples per second calculation"""
        monitor.start()

        # Simulate 10 samples over 1 second
        for i in range(10):
            monitor.update_sample_complete(success=True)

        time.sleep(0.1)  # Small delay

        snapshot = monitor.get_snapshot()

        assert snapshot.samples_per_second > 0
        assert snapshot.samples_per_second < 100  # Should be reasonable

    def test_format_duration(self, monitor):
        """Test duration formatting"""
        assert monitor._format_duration(30) == "30s"
        assert monitor._format_duration(90) == "1m 30s"
        assert monitor._format_duration(3661) == "1h 1m"

    def test_render_progress_bar(self, monitor):
        """Test progress bar rendering"""
        monitor.start()
        monitor.update_sample_complete(success=True)
        monitor.update_sample_complete(success=True)

        snapshot = monitor.get_snapshot()
        bar = monitor._render_progress_bar(snapshot)

        assert "Progress:" in bar
        assert "2/100" in bar
        assert "2.0%" in bar
        assert "ETA:" in bar

    def test_render_details(self, monitor):
        """Test details rendering"""
        monitor.start()
        monitor.update_sample_complete(success=True)
        monitor.update_sample_complete(success=False)

        snapshot = monitor.get_snapshot()
        details = monitor._render_details(snapshot)

        # Check that details are rendered
        assert any("Passed:" in line for line in details)
        assert any("Failed:" in line for line in details)
        assert any("Speed:" in line for line in details)

    def test_render_current_stage(self, monitor):
        """Test current stage rendering"""
        monitor.start()
        monitor.update_sample_start("sample_001", "build_kg")

        snapshot = monitor.get_snapshot()
        stage = monitor._render_current_stage(snapshot)

        assert "sample_001" in stage

    def test_print_summary(self, monitor, capsys):
        """Test printing summary"""
        monitor.start()
        monitor.update_sample_complete(success=True, api_calls=5, tokens_used=1000, cost_usd=0.01)

        monitor.print_summary()

        captured = capsys.readouterr()
        output = captured.out

        assert "Progress:" in output
        assert "Passed:" in output
        assert "API Calls:" in output
        assert "Tokens:" in output
        assert "Cost:" in output

    def test_finish(self, monitor, capsys):
        """Test finishing monitoring"""
        monitor.start()

        for i in range(10):
            monitor.update_sample_complete(success=True, api_calls=5, tokens_used=1000, cost_usd=0.01)

        monitor.finish()

        captured = capsys.readouterr()
        output = captured.out

        assert "BATCH GENERATION COMPLETE" in output
        assert "Final Statistics:" in output
        assert "Timing:" in output
        assert "Resources:" in output

    def test_finish_sets_end_time(self, monitor):
        """Test that finish sets end time"""
        monitor.start()

        assert monitor.end_time is None

        monitor.finish()

        assert monitor.end_time is not None
        assert monitor.end_time >= monitor.start_time

    def test_sliding_window_eta(self, monitor):
        """Test ETA calculation with sliding window"""
        monitor.start()

        # Process samples at varying speeds
        for i in range(20):
            monitor.update_sample_complete(success=True)
            if i < 10:
                time.sleep(0.01)  # Fast initially
            else:
                time.sleep(0.02)  # Slow down

        snapshot = monitor.get_snapshot()

        # ETA should be based on recent (slower) speed
        assert snapshot.eta_seconds > 0

    def test_sample_timestamps_limit(self, monitor):
        """Test that sample timestamps are limited"""
        monitor.start()

        # Process 150 samples (more than the limit of 100)
        for i in range(150):
            monitor.update_sample_complete(success=True)

        # Should only keep last 100 timestamps
        assert len(monitor.sample_timestamps) == 100

    def test_refresh_without_start(self, monitor):
        """Test refresh before starting raises error"""
        # Should raise RuntimeError
        with pytest.raises(RuntimeError, match="Monitor not started"):
            monitor._refresh_display(force=True)

    def test_refresh_honors_interval(self, monitor):
        """Test that refresh respects interval"""
        monitor.start()

        # First refresh
        monitor.refresh(force=True)
        last_refresh = monitor.last_refresh_time

        # Immediate refresh without force should be skipped
        monitor.refresh(force=False)
        assert monitor.last_refresh_time == last_refresh


class TestIntegration:
    """Integration tests for progress monitoring"""

    def test_full_workflow(self, monitor):
        """Test complete monitoring workflow"""
        # Start
        monitor.start()
        assert monitor.start_time is not None

        # Process samples
        for i in range(10):
            sample_id = f"sample_{i:04d}"
            monitor.update_sample_start(sample_id, "build_kg")
            monitor.update_sample_complete(
                success=i % 4 != 0,  # 75% success rate
                api_calls=5,
                tokens_used=1000,
                cost_usd=0.01
            )

        # Check snapshot
        snapshot = monitor.get_snapshot()
        assert snapshot.completed_samples == 10
        assert snapshot.failed_samples == 3  # i % 4 == 0 fails for i=0,4,8
        assert snapshot.api_calls == 50
        assert snapshot.total_tokens == 10000
        assert abs(snapshot.estimated_cost_usd - 0.1) < 0.0001  # Floating point tolerance

    def test_stage_tracking(self, monitor):
        """Test stage tracking during processing"""
        monitor.start()

        monitor.update_sample_start("sample_001", "build_kg")
        assert monitor.current_stage == "build_kg"

        monitor.update_stage("generate_question")
        assert monitor.current_stage == "generate_question"

        monitor.update_stage("validate_quality")
        assert monitor.current_stage == "validate_quality"

    def test_resource_tracking(self, monitor):
        """Test resource usage tracking"""
        monitor.start()

        # Add multiple samples
        for i in range(5):
            monitor.update_sample_complete(
                success=True,
                api_calls=10,
                tokens_used=2000,
                cost_usd=0.02
            )

        snapshot = monitor.get_snapshot()

        assert snapshot.api_calls == 50
        assert snapshot.total_tokens == 10000
        assert snapshot.estimated_cost_usd == 0.1

    def test_success_rate_calculation(self, monitor):
        """Test success rate calculation"""
        monitor.start()

        # Add mixed results
        for i in range(10):
            monitor.update_sample_complete(success=i < 7)  # 7 success, 3 failed

        snapshot = monitor.get_snapshot()

        assert snapshot.completed_samples == 10
        assert snapshot.failed_samples == 3
        assert snapshot.success_rate == 0.7
