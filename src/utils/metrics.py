"""
Metrics Collector for Data Synthesis Pipeline

Collects and tracks metrics including:
- API call latency
- Token usage
- Quality metrics aggregation
- Cost estimation

Usage:
    from src.utils.metrics import MetricsCollector, get_metrics_collector

    collector = get_metrics_collector()
    collector.record_api_call("glm-4-plus", latency=1.5, tokens=500)
    collector.record_quality_score(0.95)
    print(collector.get_summary())
"""

import json
import time
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from collections import defaultdict
from pathlib import Path


@dataclass
class APICallMetric:
    """Metric for a single API call"""
    timestamp: str
    model: str
    latency_seconds: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    success: bool
    error: Optional[str] = None


@dataclass
class QualityMetric:
    """Metric for quality validation"""
    timestamp: str
    sample_id: str
    overall_score: float
    cross_doc_score: float
    entity_coverage_score: float
    minimization_score: float
    evidence_copy_score: float
    is_valid: bool


@dataclass
class StageMetric:
    """Metric for pipeline stage execution"""
    timestamp: str
    sample_id: str
    stage: str
    duration_seconds: float
    success: bool
    error: Optional[str] = None


@dataclass
class PipelineSummary:
    """Summary of pipeline metrics"""
    # API metrics
    total_api_calls: int
    successful_api_calls: int
    failed_api_calls: int
    avg_latency_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int

    # Quality metrics
    total_samples: int
    valid_samples: int
    invalid_samples: int
    avg_quality_score: float
    pass_rate: float

    # Stage metrics
    total_stages: int
    successful_stages: int
    failed_stages: int
    avg_stage_duration_seconds: Dict[str, float]

    # Cost estimation
    estimated_cost_usd: float

    # Timing
    start_time: str
    end_time: str
    duration_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert summary to dictionary"""
        return asdict(self)


class MetricsCollector:
    """
    Collects and aggregates metrics for the data synthesis pipeline

    Tracks:
    - API calls (latency, tokens, success/failure)
    - Quality metrics (per-dimension scores, pass/fail)
    - Stage execution (duration, success/failure)
    - Cost estimation
    """

    # Default cost per 1M tokens (USD)
    DEFAULT_COSTS = {
        "glm-4-plus": {"prompt": 2.5, "completion": 2.5},
        "glm-4-flash": {"prompt": 0.1, "completion": 0.1},
        "gpt-4": {"prompt": 30.0, "completion": 60.0},
        "gpt-3.5-turbo": {"prompt": 0.5, "completion": 1.5},
    }

    def __init__(
        self,
        costs: Optional[Dict[str, Dict[str, float]]] = None,
        auto_save: bool = False,
        save_path: Optional[str] = None
    ):
        """
        Initialize metrics collector

        Args:
            costs: Custom token costs per model
            auto_save: Automatically save metrics periodically
            save_path: Path to save metrics JSON
        """
        self.costs = costs or self.DEFAULT_COSTS.copy()
        self.auto_save = auto_save
        self.save_path = save_path

        self.start_time = datetime.utcnow()
        self.end_time: Optional[datetime] = None

        # Metrics storage
        self.api_calls: List[APICallMetric] = []
        self.quality_metrics: List[QualityMetric] = []
        self.stage_metrics: List[StageMetric] = []

        # Stage duration tracking
        self._stage_start_times: Dict[str, datetime] = {}

    def record_api_call(
        self,
        model: str,
        latency_seconds: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        success: bool = True,
        error: Optional[str] = None
    ) -> None:
        """
        Record an API call metric

        Args:
            model: Model name
            latency_seconds: Request latency in seconds
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens
            success: Whether the call succeeded
            error: Error message if failed
        """
        metric = APICallMetric(
            timestamp=datetime.utcnow().isoformat() + "Z",
            model=model,
            latency_seconds=latency_seconds,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            success=success,
            error=error
        )

        self.api_calls.append(metric)

        if self.auto_save and self.save_path:
            self.save()

    def record_quality_score(
        self,
        sample_id: str,
        overall_score: float,
        cross_doc_score: float,
        entity_coverage_score: float,
        minimization_score: float,
        evidence_copy_score: float,
        is_valid: bool
    ) -> None:
        """
        Record a quality metric

        Args:
            sample_id: Sample identifier
            overall_score: Overall quality score (0-1)
            cross_doc_score: Cross-document validation score
            entity_coverage_score: Entity coverage score
            minimization_score: Minimization score
            evidence_copy_score: Evidence copy verification score
            is_valid: Whether sample passed quality control
        """
        metric = QualityMetric(
            timestamp=datetime.utcnow().isoformat() + "Z",
            sample_id=sample_id,
            overall_score=overall_score,
            cross_doc_score=cross_doc_score,
            entity_coverage_score=entity_coverage_score,
            minimization_score=minimization_score,
            evidence_copy_score=evidence_copy_score,
            is_valid=is_valid
        )

        self.quality_metrics.append(metric)

        if self.auto_save and self.save_path:
            self.save()

    def start_stage(self, sample_id: str, stage: str) -> None:
        """
        Start tracking a stage

        Args:
            sample_id: Sample identifier
            stage: Stage name
        """
        key = f"{sample_id}:{stage}"
        self._stage_start_times[key] = datetime.utcnow()

    def end_stage(
        self,
        sample_id: str,
        stage: str,
        success: bool = True,
        error: Optional[str] = None
    ) -> None:
        """
        End tracking a stage

        Args:
            sample_id: Sample identifier
            stage: Stage name
            success: Whether stage succeeded
            error: Error message if failed
        """
        key = f"{sample_id}:{stage}"

        if key not in self._stage_start_times:
            return

        start_time = self._stage_start_times.pop(key)
        duration = (datetime.utcnow() - start_time).total_seconds()

        metric = StageMetric(
            timestamp=datetime.utcnow().isoformat() + "Z",
            sample_id=sample_id,
            stage=stage,
            duration_seconds=duration,
            success=success,
            error=error
        )

        self.stage_metrics.append(metric)

        if self.auto_save and self.save_path:
            self.save()

    def get_api_summary(self) -> Dict[str, Any]:
        """Get summary of API metrics"""
        if not self.api_calls:
            return {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "avg_latency_seconds": 0.0,
                "total_tokens": 0
            }

        successful = [c for c in self.api_calls if c.success]
        failed = [c for c in self.api_calls if not c.success]

        return {
            "total_calls": len(self.api_calls),
            "successful_calls": len(successful),
            "failed_calls": len(failed),
            "avg_latency_seconds": sum(c.latency_seconds for c in successful) / len(successful) if successful else 0.0,
            "total_prompt_tokens": sum(c.prompt_tokens for c in self.api_calls),
            "total_completion_tokens": sum(c.completion_tokens for c in self.api_calls),
            "total_tokens": sum(c.total_tokens for c in self.api_calls),
            "calls_by_model": self._count_by_model()
        }

    def get_quality_summary(self) -> Dict[str, Any]:
        """Get summary of quality metrics"""
        if not self.quality_metrics:
            return {
                "total_samples": 0,
                "valid_samples": 0,
                "invalid_samples": 0,
                "avg_quality_score": 0.0,
                "pass_rate": 0.0
            }

        valid = [m for m in self.quality_metrics if m.is_valid]
        invalid = [m for m in self.quality_metrics if not m.is_valid]

        return {
            "total_samples": len(self.quality_metrics),
            "valid_samples": len(valid),
            "invalid_samples": len(invalid),
            "avg_quality_score": sum(m.overall_score for m in self.quality_metrics) / len(self.quality_metrics),
            "pass_rate": len(valid) / len(self.quality_metrics),
            "avg_scores_by_dimension": {
                "cross_doc": sum(m.cross_doc_score for m in self.quality_metrics) / len(self.quality_metrics),
                "entity_coverage": sum(m.entity_coverage_score for m in self.quality_metrics) / len(self.quality_metrics),
                "minimization": sum(m.minimization_score for m in self.quality_metrics) / len(self.quality_metrics),
                "evidence_copy": sum(m.evidence_copy_score for m in self.quality_metrics) / len(self.quality_metrics)
            }
        }

    def get_stage_summary(self) -> Dict[str, Any]:
        """Get summary of stage metrics"""
        if not self.stage_metrics:
            return {
                "total_stages": 0,
                "successful_stages": 0,
                "failed_stages": 0,
                "avg_duration_by_stage": {}
            }

        successful = [s for s in self.stage_metrics if s.success]
        failed = [s for s in self.stage_metrics if not s.success]

        # Group by stage
        by_stage: Dict[str, List[StageMetric]] = defaultdict(list)
        for metric in self.stage_metrics:
            by_stage[metric.stage].append(metric)

        avg_duration = {}
        for stage, metrics in by_stage.items():
            if metrics:
                avg_duration[stage] = sum(m.duration_seconds for m in metrics) / len(metrics)

        return {
            "total_stages": len(self.stage_metrics),
            "successful_stages": len(successful),
            "failed_stages": len(failed),
            "avg_duration_by_stage": avg_duration
        }

    def estimate_cost(self) -> float:
        """
        Estimate total API cost in USD

        Returns:
            Estimated cost in USD
        """
        total_cost = 0.0

        for call in self.api_calls:
            if not call.success:
                continue

            model_costs = self.costs.get(call.model, {"prompt": 0.0, "completion": 0.0})

            prompt_cost = (call.prompt_tokens / 1_000_000) * model_costs["prompt"]
            completion_cost = (call.completion_tokens / 1_000_000) * model_costs["completion"]

            total_cost += prompt_cost + completion_cost

        return total_cost

    def get_summary(self) -> PipelineSummary:
        """
        Get comprehensive pipeline summary

        Returns:
            PipelineSummary object
        """
        self.end_time = datetime.utcnow()

        api_summary = self.get_api_summary()
        quality_summary = self.get_quality_summary()
        stage_summary = self.get_stage_summary()

        return PipelineSummary(
            # API metrics
            total_api_calls=api_summary["total_calls"],
            successful_api_calls=api_summary["successful_calls"],
            failed_api_calls=api_summary["failed_calls"],
            avg_latency_seconds=api_summary["avg_latency_seconds"],
            total_prompt_tokens=api_summary["total_prompt_tokens"],
            total_completion_tokens=api_summary["total_completion_tokens"],
            total_tokens=api_summary["total_tokens"],

            # Quality metrics
            total_samples=quality_summary["total_samples"],
            valid_samples=quality_summary["valid_samples"],
            invalid_samples=quality_summary["invalid_samples"],
            avg_quality_score=quality_summary["avg_quality_score"],
            pass_rate=quality_summary["pass_rate"],

            # Stage metrics
            total_stages=stage_summary["total_stages"],
            successful_stages=stage_summary["successful_stages"],
            failed_stages=stage_summary["failed_stages"],
            avg_stage_duration_seconds=stage_summary["avg_duration_by_stage"],

            # Cost
            estimated_cost_usd=self.estimate_cost(),

            # Timing
            start_time=self.start_time.isoformat() + "Z",
            end_time=self.end_time.isoformat() + "Z",
            duration_seconds=(self.end_time - self.start_time).total_seconds()
        )

    def save(self, path: Optional[str] = None) -> None:
        """
        Save metrics to JSON file

        Args:
            path: Path to save to (uses self.save_path if None)
        """
        save_path = path or self.save_path

        if not save_path:
            raise ValueError("No save path specified")

        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "summary": self.get_summary().to_dict(),
            "api_calls": [asdict(c) for c in self.api_calls],
            "quality_metrics": [asdict(m) for m in self.quality_metrics],
            "stage_metrics": [asdict(s) for s in self.stage_metrics]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _count_by_model(self) -> Dict[str, int]:
        """Count API calls by model"""
        counts: Dict[str, int] = defaultdict(int)
        for call in self.api_calls:
            counts[call.model] += 1
        return dict(counts)

    def reset(self) -> None:
        """Reset all metrics"""
        self.start_time = datetime.utcnow()
        self.end_time = None
        self.api_calls.clear()
        self.quality_metrics.clear()
        self.stage_metrics.clear()
        self._stage_start_times.clear()

    def print_summary(self) -> None:
        """Print metrics summary to console"""
        summary = self.get_summary()

        print("\n" + "=" * 60)
        print("PIPELINE METRICS SUMMARY")
        print("=" * 60)

        print("\n📊 API Calls:")
        print(f"  Total: {summary.total_api_calls}")
        print(f"  Success: {summary.successful_api_calls}")
        print(f"  Failed: {summary.failed_api_calls}")
        print(f"  Avg Latency: {summary.avg_latency_seconds:.2f}s")
        print(f"  Total Tokens: {summary.total_tokens:,}")
        print(f"    - Prompt: {summary.total_prompt_tokens:,}")
        print(f"    - Completion: {summary.total_completion_tokens:,}")

        print("\n✅ Quality:")
        print(f"  Total Samples: {summary.total_samples}")
        print(f"  Valid: {summary.valid_samples}")
        print(f"  Invalid: {summary.invalid_samples}")
        print(f"  Pass Rate: {summary.pass_rate:.1%}")
        print(f"  Avg Quality Score: {summary.avg_quality_score:.3f}")

        print("\n⚙️  Stages:")
        print(f"  Total Stages: {summary.total_stages}")
        print(f"  Successful: {summary.successful_stages}")
        print(f"  Failed: {summary.failed_stages}")
        if summary.avg_stage_duration_seconds:
            print("  Avg Duration by Stage:")
            for stage, duration in summary.avg_stage_duration_seconds.items():
                print(f"    - {stage}: {duration:.2f}s")

        print("\n💰 Cost:")
        print(f"  Estimated: ${summary.estimated_cost_usd:.4f} USD")

        print("\n⏱️  Timing:")
        print(f"  Duration: {summary.duration_seconds:.1f}s")
        print(f"  Start: {summary.start_time}")
        print(f"  End: {summary.end_time}")

        print("\n" + "=" * 60 + "\n")


# Global metrics collector
_collector: Optional[MetricsCollector] = None


def get_metrics_collector(
    reset: bool = False,
    costs: Optional[Dict[str, Dict[str, float]]] = None
) -> MetricsCollector:
    """
    Get or create global metrics collector

    Args:
        reset: Reset existing collector
        costs: Custom token costs

    Returns:
        MetricsCollector instance
    """
    global _collector

    if _collector is None or reset:
        _collector = MetricsCollector(costs=costs)

    return _collector


def reset_metrics() -> None:
    """Reset global metrics collector"""
    global _collector
    if _collector:
        _collector.reset()


if __name__ == "__main__":
    # Test the metrics collector

    collector = MetricsCollector()

    # Simulate API calls
    collector.record_api_call("glm-4-plus", latency_seconds=1.2, prompt_tokens=500, completion_tokens=300)
    collector.record_api_call("glm-4-plus", latency_seconds=0.8, prompt_tokens=400, completion_tokens=200)
    collector.record_api_call("glm-4-flash", latency_seconds=0.5, prompt_tokens=1000, completion_tokens=500, success=False, error="Rate limit")

    # Simulate quality metrics
    collector.record_quality_score("sample_001", 0.95, 1.0, 1.0, 0.9, 0.9, True)
    collector.record_quality_score("sample_002", 0.75, 1.0, 0.8, 0.7, 0.5, False)

    # Simulate stage metrics
    collector.start_stage("sample_001", "build_kg")
    time.sleep(0.01)
    collector.end_stage("sample_001", "build_kg", success=True)

    collector.start_stage("sample_001", "generate_question")
    time.sleep(0.02)
    collector.end_stage("sample_001", "generate_question", success=True)

    # Print summary
    collector.print_summary()

    # Save metrics
    collector.save("data/interim/metrics_test.json")
    print("✓ Metrics saved to data/interim/metrics_test.json")
