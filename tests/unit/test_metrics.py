"""
Unit tests for Metrics Collector

Tests the core functionality:
1. API call metrics recording
2. Quality metrics recording
3. Stage metrics recording
4. Cost estimation
5. Summary generation
6. Metrics persistence
7. Global metrics collector
"""

import pytest
import json
import time
from pathlib import Path
from unittest.mock import patch

from src.utils.metrics import (
    APICallMetric,
    QualityMetric,
    StageMetric,
    PipelineSummary,
    MetricsCollector,
    get_metrics_collector,
    reset_metrics
)


@pytest.fixture
def clean_collector():
    """Clean global collector before each test"""
    reset_metrics()
    yield
    reset_metrics()


@pytest.fixture
def collector():
    """Create a fresh metrics collector"""
    return MetricsCollector()


class TestAPICallMetric:
    """Test APICallMetric dataclass"""

    def test_creation(self):
        """Test creating API call metric"""
        metric = APICallMetric(
            timestamp="2024-01-01T00:00:00Z",
            model="glm-4-plus",
            latency_seconds=1.5,
            prompt_tokens=500,
            completion_tokens=300,
            total_tokens=800,
            success=True
        )

        assert metric.model == "glm-4-plus"
        assert metric.latency_seconds == 1.5
        assert metric.total_tokens == 800
        assert metric.success is True


class TestQualityMetric:
    """Test QualityMetric dataclass"""

    def test_creation(self):
        """Test creating quality metric"""
        metric = QualityMetric(
            timestamp="2024-01-01T00:00:00Z",
            sample_id="sample_001",
            overall_score=0.95,
            cross_doc_score=1.0,
            entity_coverage_score=1.0,
            minimization_score=0.9,
            evidence_copy_score=0.9,
            is_valid=True
        )

        assert metric.sample_id == "sample_001"
        assert metric.overall_score == 0.95
        assert metric.is_valid is True


class TestStageMetric:
    """Test StageMetric dataclass"""

    def test_creation(self):
        """Test creating stage metric"""
        metric = StageMetric(
            timestamp="2024-01-01T00:00:00Z",
            sample_id="sample_001",
            stage="build_kg",
            duration_seconds=1.2,
            success=True
        )

        assert metric.sample_id == "sample_001"
        assert metric.stage == "build_kg"
        assert metric.duration_seconds == 1.2
        assert metric.success is True


class TestMetricsCollector:
    """Test MetricsCollector"""

    def test_initialization(self, collector):
        """Test collector initialization"""
        assert collector.start_time is not None
        assert collector.end_time is None
        assert len(collector.api_calls) == 0
        assert len(collector.quality_metrics) == 0
        assert len(collector.stage_metrics) == 0

    def test_record_api_call_success(self, collector):
        """Test recording successful API call"""
        collector.record_api_call(
            model="glm-4-plus",
            latency_seconds=1.5,
            prompt_tokens=500,
            completion_tokens=300
        )

        assert len(collector.api_calls) == 1
        metric = collector.api_calls[0]
        assert metric.model == "glm-4-plus"
        assert metric.latency_seconds == 1.5
        assert metric.success is True

    def test_record_api_call_failure(self, collector):
        """Test recording failed API call"""
        collector.record_api_call(
            model="glm-4-plus",
            latency_seconds=0.5,
            prompt_tokens=100,
            completion_tokens=0,
            success=False,
            error="Rate limit"
        )

        assert len(collector.api_calls) == 1
        metric = collector.api_calls[0]
        assert metric.success is False
        assert metric.error == "Rate limit"

    def test_record_quality_metric_valid(self, collector):
        """Test recording valid quality metric"""
        collector.record_quality_score(
            sample_id="sample_001",
            overall_score=0.95,
            cross_doc_score=1.0,
            entity_coverage_score=1.0,
            minimization_score=0.9,
            evidence_copy_score=0.9,
            is_valid=True
        )

        assert len(collector.quality_metrics) == 1
        metric = collector.quality_metrics[0]
        assert metric.sample_id == "sample_001"
        assert metric.overall_score == 0.95
        assert metric.is_valid is True

    def test_record_quality_metric_invalid(self, collector):
        """Test recording invalid quality metric"""
        collector.record_quality_score(
            sample_id="sample_002",
            overall_score=0.6,
            cross_doc_score=0.5,
            entity_coverage_score=0.7,
            minimization_score=0.6,
            evidence_copy_score=0.5,
            is_valid=False
        )

        assert len(collector.quality_metrics) == 1
        metric = collector.quality_metrics[0]
        assert metric.is_valid is False

    def test_record_stage_metric(self, collector):
        """Test recording stage metric"""
        collector.start_stage("sample_001", "build_kg")
        time.sleep(0.01)
        collector.end_stage("sample_001", "build_kg", success=True)

        assert len(collector.stage_metrics) == 1
        metric = collector.stage_metrics[0]
        assert metric.sample_id == "sample_001"
        assert metric.stage == "build_kg"
        assert metric.duration_seconds > 0
        assert metric.success is True

    def test_record_stage_metric_failure(self, collector):
        """Test recording failed stage metric"""
        collector.start_stage("sample_001", "build_kg")
        time.sleep(0.01)
        collector.end_stage("sample_001", "build_kg", success=False, error="Out of memory")

        assert len(collector.stage_metrics) == 1
        metric = collector.stage_metrics[0]
        assert metric.success is False
        assert metric.error == "Out of memory"

    def test_multiple_stages_same_sample(self, collector):
        """Test recording multiple stages for same sample"""
        collector.start_stage("sample_001", "build_kg")
        time.sleep(0.01)
        collector.end_stage("sample_001", "build_kg")

        collector.start_stage("sample_001", "generate_question")
        time.sleep(0.01)
        collector.end_stage("sample_001", "generate_question")

        assert len(collector.stage_metrics) == 2
        assert collector.stage_metrics[0].stage == "build_kg"
        assert collector.stage_metrics[1].stage == "generate_question"

    def test_stage_without_start(self, collector):
        """Test ending stage without starting it"""
        collector.end_stage("sample_001", "build_kg")

        # Should not record anything
        assert len(collector.stage_metrics) == 0

    def test_get_api_summary_empty(self, collector):
        """Test API summary with no calls"""
        summary = collector.get_api_summary()

        assert summary["total_calls"] == 0
        assert summary["successful_calls"] == 0
        assert summary["avg_latency_seconds"] == 0.0

    def test_get_api_summary_with_calls(self, collector):
        """Test API summary with calls"""
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)
        collector.record_api_call("glm-4-plus", 2.0, 400, 200)
        collector.record_api_call("glm-4-flash", 0.5, 100, 50, success=False)

        summary = collector.get_api_summary()

        assert summary["total_calls"] == 3
        assert summary["successful_calls"] == 2
        assert summary["failed_calls"] == 1
        assert summary["avg_latency_seconds"] == 1.5
        assert summary["total_tokens"] == 1550

    def test_get_quality_summary_empty(self, collector):
        """Test quality summary with no metrics"""
        summary = collector.get_quality_summary()

        assert summary["total_samples"] == 0
        assert summary["valid_samples"] == 0
        assert summary["pass_rate"] == 0.0

    def test_get_quality_summary_with_metrics(self, collector):
        """Test quality summary with metrics"""
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)
        collector.record_quality_score("s2", 0.75, 1.0, 0.8, 0.7, 0.5, False)
        collector.record_quality_score("s3", 0.85, 1.0, 0.9, 0.8, 0.7, True)

        summary = collector.get_quality_summary()

        assert summary["total_samples"] == 3
        assert summary["valid_samples"] == 2
        assert summary["invalid_samples"] == 1
        assert summary["pass_rate"] == 2/3
        assert summary["avg_quality_score"] == (0.95 + 0.75 + 0.85) / 3

    def test_get_stage_summary_empty(self, collector):
        """Test stage summary with no metrics"""
        summary = collector.get_stage_summary()

        assert summary["total_stages"] == 0
        assert summary["avg_duration_by_stage"] == {}

    def test_get_stage_summary_with_metrics(self, collector):
        """Test stage summary with metrics"""
        collector.start_stage("s1", "build_kg")
        time.sleep(0.01)
        collector.end_stage("s1", "build_kg")

        collector.start_stage("s2", "build_kg")
        time.sleep(0.02)
        collector.end_stage("s2", "build_kg")

        collector.start_stage("s1", "generate_question")
        time.sleep(0.015)
        collector.end_stage("s1", "generate_question")

        summary = collector.get_stage_summary()

        assert summary["total_stages"] == 3
        assert "build_kg" in summary["avg_duration_by_stage"]
        assert "generate_question" in summary["avg_duration_by_stage"]

    def test_estimate_cost_default_costs(self, collector):
        """Test cost estimation with default costs"""
        # glm-4-plus: $2.5 per 1M tokens for both prompt and completion
        collector.record_api_call("glm-4-plus", 1.0, prompt_tokens=1000, completion_tokens=500)

        cost = collector.estimate_cost()

        # Expected: (1000/1M * $2.5) + (500/1M * $2.5) = 0.0025 + 0.00125 = 0.00375
        expected_cost = (1000 / 1_000_000) * 2.5 + (500 / 1_000_000) * 2.5
        assert abs(cost - expected_cost) < 0.0001

    def test_estimate_cost_custom_costs(self, collector):
        """Test cost estimation with custom costs"""
        custom_costs = {
            "glm-4-plus": {"prompt": 5.0, "completion": 10.0}
        }
        collector = MetricsCollector(costs=custom_costs)

        collector.record_api_call("glm-4-plus", 1.0, prompt_tokens=1000, completion_tokens=500)

        cost = collector.estimate_cost()

        # Expected: (1000/1M * $5) + (500/1M * $10) = 0.005 + 0.005 = 0.01
        expected_cost = (1000 / 1_000_000) * 5.0 + (500 / 1_000_000) * 10.0
        assert abs(cost - expected_cost) < 0.0001

    def test_estimate_cost_ignores_failed_calls(self, collector):
        """Test that failed API calls are not included in cost estimation"""
        collector.record_api_call("glm-4-plus", 1.0, 1000, 500)
        collector.record_api_call("glm-4-plus", 0.5, 1000, 500, success=False)

        cost = collector.estimate_cost()

        # Only successful call should be counted
        expected_cost = (1000 / 1_000_000) * 2.5 + (500 / 1_000_000) * 2.5
        assert abs(cost - expected_cost) < 0.0001

    def test_get_summary(self, collector):
        """Test getting comprehensive summary"""
        # Add some metrics
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)
        collector.start_stage("s1", "build_kg")
        time.sleep(0.01)
        collector.end_stage("s1", "build_kg")

        summary = collector.get_summary()

        assert isinstance(summary, PipelineSummary)
        assert summary.total_api_calls == 1
        assert summary.total_samples == 1
        assert summary.total_stages == 1
        assert summary.start_time is not None
        assert summary.end_time is not None
        assert summary.duration_seconds > 0

    def test_save_metrics(self, collector, tmp_path):
        """Test saving metrics to file"""
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)

        save_path = tmp_path / "metrics.json"
        collector.save(str(save_path))

        assert save_path.exists()

        with open(save_path, 'r') as f:
            data = json.load(f)

        assert "summary" in data
        assert "api_calls" in data
        assert "quality_metrics" in data
        assert "stage_metrics" in data

    def test_reset(self, collector):
        """Test resetting metrics"""
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)

        assert len(collector.api_calls) == 1
        assert len(collector.quality_metrics) == 1

        old_start_time = collector.start_time

        collector.reset()

        assert len(collector.api_calls) == 0
        assert len(collector.quality_metrics) == 0
        assert collector.start_time != old_start_time
        assert collector.end_time is None

    def test_print_summary(self, collector, capsys):
        """Test printing summary to console"""
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)

        collector.print_summary()

        captured = capsys.readouterr()

        assert "PIPELINE METRICS SUMMARY" in captured.out
        assert "API Calls:" in captured.out
        assert "Quality:" in captured.out
        assert "Cost:" in captured.out
        assert "Timing:" in captured.out


class TestPipelineSummary:
    """Test PipelineSummary dataclass"""

    def test_to_dict(self):
        """Test converting summary to dictionary"""
        summary = PipelineSummary(
            total_api_calls=10,
            successful_api_calls=9,
            failed_api_calls=1,
            avg_latency_seconds=1.5,
            total_prompt_tokens=5000,
            total_completion_tokens=3000,
            total_tokens=8000,
            total_samples=5,
            valid_samples=4,
            invalid_samples=1,
            avg_quality_score=0.9,
            pass_rate=0.8,
            total_stages=30,
            successful_stages=28,
            failed_stages=2,
            avg_stage_duration_seconds={"build_kg": 1.0, "generate_question": 0.5},
            estimated_cost_usd=0.05,
            start_time="2024-01-01T00:00:00Z",
            end_time="2024-01-01T01:00:00Z",
            duration_seconds=3600.0
        )

        data = summary.to_dict()

        assert data["total_api_calls"] == 10
        assert data["pass_rate"] == 0.8
        assert "build_kg" in data["avg_stage_duration_seconds"]


class TestGlobalMetricsCollector:
    """Test global metrics collector"""

    def test_get_metrics_collector_creates(self, clean_collector):
        """Test creating global collector"""
        collector = get_metrics_collector()

        assert isinstance(collector, MetricsCollector)

    def test_get_metrics_collector_reuses(self, clean_collector):
        """Test reusing existing collector"""
        collector1 = get_metrics_collector()
        collector2 = get_metrics_collector()

        assert collector1 is collector2

    def test_get_metrics_collector_reset(self, clean_collector):
        """Test resetting existing collector"""
        collector1 = get_metrics_collector()
        collector1.record_api_call("glm-4-plus", 1.0, 500, 300)

        collector2 = get_metrics_collector(reset=True)

        assert len(collector2.api_calls) == 0

    def test_get_metrics_collector_custom_costs(self, clean_collector):
        """Test creating collector with custom costs"""
        custom_costs = {"glm-4-plus": {"prompt": 5.0, "completion": 10.0}}
        collector = get_metrics_collector(reset=True, costs=custom_costs)

        assert collector.costs == custom_costs

    def test_reset_metrics(self, clean_collector):
        """Test resetting global metrics"""
        collector = get_metrics_collector()
        collector.record_api_call("glm-4-plus", 1.0, 500, 300)

        assert len(collector.api_calls) == 1

        reset_metrics()

        collector = get_metrics_collector()
        assert len(collector.api_calls) == 0


class TestIntegration:
    """Integration tests for metrics system"""

    def test_full_pipeline_tracking(self, clean_collector):
        """Test tracking a full pipeline run"""
        collector = get_metrics_collector()

        # API calls for different stages
        collector.record_api_call("glm-4-plus", 0.5, 1000, 500)  # Q1
        collector.record_api_call("glm-4-plus", 0.8, 800, 400)   # Q2
        collector.record_api_call("glm-4-plus", 1.2, 1200, 600) # Q3

        # Quality metrics
        collector.record_quality_score("s1", 0.95, 1.0, 1.0, 0.9, 0.9, True)
        collector.record_quality_score("s2", 0.85, 1.0, 0.9, 0.8, 0.7, True)
        collector.record_quality_score("s3", 0.6, 0.5, 0.7, 0.6, 0.5, False)

        # Stage metrics
        for i in range(3):
            sample_id = f"s{i+1}"
            for stage in ["build_kg", "generate_question", "retrieve_docs"]:
                collector.start_stage(sample_id, stage)
                time.sleep(0.01)
                collector.end_stage(sample_id, stage)

        summary = collector.get_summary()

        assert summary.total_api_calls == 3
        assert summary.total_samples == 3
        assert summary.valid_samples == 2
        assert summary.invalid_samples == 1
        assert summary.pass_rate == 2/3
        assert summary.total_stages == 9
        assert summary.estimated_cost_usd > 0
