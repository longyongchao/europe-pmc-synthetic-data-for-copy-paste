"""
Unit tests for Experiment Comparison Tool

Tests the core functionality:
1. Experiment metrics extraction
2. Statistical significance testing
3. Comparison report generation
4. Merge recommendations
5. Command-line interface
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, Mock
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.compare_experiments import (
    ExperimentMetrics,
    StatisticalTest,
    ComparisonReport,
    ExperimentComparator
)


@pytest.fixture
def sample_metrics_data():
    """Create sample experiment metrics data"""
    return [
        {
            "batch_info": {
                "total_samples": 100,
                "valid_samples": 85,
                "failed_samples": 15
            },
            "quality_metrics": {
                "cross_document_ratio": 0.95,
                "entity_coverage": {"coverage_rate": 0.90},
                "evidence_format": {"evidence_accuracy_rate": 0.88},
                "quality_score_stats": {"mean": 0.92}
            }
        },
        {
            "batch_info": {
                "total_samples": 100,
                "valid_samples": 80,
                "failed_samples": 20
            },
            "quality_metrics": {
                "cross_document_ratio": 0.90,
                "entity_coverage": {"coverage_rate": 0.85},
                "evidence_format": {"evidence_accuracy_rate": 0.85},
                "quality_score_stats": {"mean": 0.88}
            }
        },
        {
            "batch_info": {
                "total_samples": 100,
                "valid_samples": 75,
                "failed_samples": 25
            },
            "quality_metrics": {
                "cross_document_ratio": 0.85,
                "entity_coverage": {"coverage_rate": 0.80},
                "evidence_format": {"evidence_accuracy_rate": 0.80},
                "quality_score_stats": {"mean": 0.85}
            }
        }
    ]


@pytest.fixture
def sample_experiment_metrics(sample_metrics_data):
    """Create sample ExperimentMetrics objects"""
    return [
        ExperimentMetrics(name="baseline", worktree="experiment-baseline", metrics=sample_metrics_data[0]),
        ExperimentMetrics(name="high_temp", worktree="experiment-high-temp", metrics=sample_metrics_data[1]),
        ExperimentMetrics(name="conservative", worktree="experiment-conservative", metrics=sample_metrics_data[2])
    ]


class TestExperimentMetrics:
    """Test ExperimentMetrics"""

    def test_initialization(self, sample_metrics_data):
        """Test metrics initialization"""
        metrics = ExperimentMetrics(
            name="baseline",
            worktree="experiment-baseline",
            metrics=sample_metrics_data[0]
        )

        assert metrics.name == "baseline"
        assert metrics.worktree == "experiment-baseline"
        assert metrics.metrics == sample_metrics_data[0]

    def test_total_samples(self, sample_experiment_metrics):
        """Test total_samples property"""
        assert all(exp.total_samples == 100 for exp in sample_experiment_metrics)

    def test_valid_samples(self, sample_experiment_metrics):
        """Test valid_samples property"""
        assert sample_experiment_metrics[0].valid_samples == 85
        assert sample_experiment_metrics[1].valid_samples == 80
        assert sample_experiment_metrics[2].valid_samples == 75

    def test_pass_rate(self, sample_experiment_metrics):
        """Test pass_rate property"""
        assert abs(sample_experiment_metrics[0].pass_rate - 0.85) < 0.001
        assert abs(sample_experiment_metrics[1].pass_rate - 0.80) < 0.001
        assert abs(sample_experiment_metrics[2].pass_rate - 0.75) < 0.001

    def test_cross_document_ratio(self, sample_experiment_metrics):
        """Test cross_document_ratio property"""
        assert abs(sample_experiment_metrics[0].cross_document_ratio - 0.95) < 0.001
        assert abs(sample_experiment_metrics[1].cross_document_ratio - 0.90) < 0.001
        assert abs(sample_experiment_metrics[2].cross_document_ratio - 0.85) < 0.001

    def test_entity_coverage_rate(self, sample_experiment_metrics):
        """Test entity_coverage_rate property"""
        assert abs(sample_experiment_metrics[0].entity_coverage_rate - 0.90) < 0.001
        assert abs(sample_experiment_metrics[1].entity_coverage_rate - 0.85) < 0.001
        assert abs(sample_experiment_metrics[2].entity_coverage_rate - 0.80) < 0.001

    def test_evidence_accuracy_rate(self, sample_experiment_metrics):
        """Test evidence_accuracy_rate property"""
        assert abs(sample_experiment_metrics[0].evidence_accuracy_rate - 0.88) < 0.001
        assert abs(sample_experiment_metrics[1].evidence_accuracy_rate - 0.85) < 0.001
        assert abs(sample_experiment_metrics[2].evidence_accuracy_rate - 0.80) < 0.001

    def test_avg_quality_score(self, sample_experiment_metrics):
        """Test avg_quality_score property"""
        assert abs(sample_experiment_metrics[0].avg_quality_score - 0.92) < 0.001
        assert abs(sample_experiment_metrics[1].avg_quality_score - 0.88) < 0.001
        assert abs(sample_experiment_metrics[2].avg_quality_score - 0.85) < 0.001

    def test_pass_rate_zero_samples(self):
        """Test pass_rate with zero samples"""
        metrics = ExperimentMetrics(
            name="test",
            worktree="test",
            metrics={"batch_info": {"total_samples": 0, "valid_samples": 0}}
        )

        assert metrics.pass_rate == 0.0


class TestStatisticalTest:
    """Test StatisticalTest"""

    def test_proportion_test_significant(self):
        """Test proportion test with significant difference"""
        result = StatisticalTest.proportion_test(
            p1=80, n1=100,  # 80%
            p2=60, n2=100   # 60%
        )

        assert result["significant"] is True
        assert result["p_value"] < 0.05
        assert abs(result["difference"] - (-0.2)) < 0.001

    def test_proportion_test_not_significant(self):
        """Test proportion test without significant difference"""
        result = StatisticalTest.proportion_test(
            p1=80, n1=100,  # 80%
            p2=78, n2=100   # 78%
        )

        assert result["significant"] is False
        assert result["p_value"] >= 0.05
        assert abs(result["difference"] - (-0.02)) < 0.001

    def test_proportion_test_zero_samples(self):
        """Test proportion test with zero samples"""
        result = StatisticalTest.proportion_test(
            p1=0, n1=0,
            p2=50, n2=100
        )

        assert result["significant"] is False
        assert result["p_value"] == 1.0
        assert result["z_score"] == 0.0

    def test_proportion_test_identical(self):
        """Test proportion test with identical proportions"""
        result = StatisticalTest.proportion_test(
            p1=80, n1=100,  # 80%
            p2=80, n2=100   # 80%
        )

        # Identical proportions should not be significant
        assert result["significant"] is False
        assert abs(result["difference"]) < 0.001


class TestComparisonReport:
    """Test ComparisonReport"""

    @pytest.fixture
    def report(self, sample_experiment_metrics):
        """Create comparison report"""
        return ComparisonReport(sample_experiment_metrics)

    def test_initialization(self, report, sample_experiment_metrics):
        """Test report initialization"""
        assert len(report.experiments) == 3
        assert all(isinstance(exp, ExperimentMetrics) for exp in report.experiments)

    def test_generate_markdown(self, report, tmp_path):
        """Test markdown report generation"""
        output_path = tmp_path / "comparison_report.md"

        report.generate_markdown(str(output_path))

        assert output_path.exists()

        with open(output_path, 'r') as f:
            content = f.read()

        # Check key sections
        assert "# Experiment Comparison Report" in content
        assert "## Summary Table" in content
        assert "## Detailed Metrics" in content
        assert "## Recommendations" in content

        # Check experiment names
        assert "baseline" in content
        assert "high_temp" in content
        assert "conservative" in content

    def test_generate_markdown_with_statistical_tests(self, report, tmp_path):
        """Test markdown report with statistical tests"""
        output_path = tmp_path / "comparison_report.md"

        statistical_tests = {
            "baseline_vs_high_temp": {
                "significant": True,
                "p_value": 0.02,
                "z_score": 2.5,
                "difference": -0.05
            }
        }

        report.generate_markdown(str(output_path), statistical_tests)

        with open(output_path, 'r') as f:
            content = f.read()

        assert "## Statistical Significance Tests" in content
        assert "baseline_vs_high_temp" in content
        assert "p = 0.0200" in content

    def test_generate_html(self, report, tmp_path):
        """Test HTML report generation"""
        output_path = tmp_path / "comparison_report.html"

        report.generate_html(str(output_path))

        # Should create both HTML and markdown
        assert output_path.exists()
        assert Path(output_path).with_suffix('.md').exists()

        with open(output_path, 'r') as f:
            content = f.read()

        # Check HTML structure
        assert "<!DOCTYPE html>" in content
        assert "<html>" in content
        assert "</html>" in content
        assert "<title>Experiment Comparison Report</title>" in content

    def test_best_experiment_identification(self, report):
        """Test best experiment is correctly identified"""
        # Baseline should be best (highest pass rate)
        best = max(report.experiments, key=lambda e: e.pass_rate)
        assert best.name == "baseline"


class TestExperimentComparator:
    """Test ExperimentComparator"""

    @pytest.fixture
    def sample_results_dir(self, tmp_path, sample_metrics_data):
        """Create sample experiment results directory"""
        results_dir = tmp_path / "experiments"

        for i, name in enumerate(["baseline", "high_temp", "conservative"]):
            exp_dir = results_dir / name
            exp_dir.mkdir(parents=True, exist_ok=True)

            # Create batch summary file
            summary_file = exp_dir / "batch_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(sample_metrics_data[i], f)

        return results_dir

    @pytest.fixture
    def comparator(self, sample_results_dir):
        """Create comparator instance"""
        return ExperimentComparator(
            worktrees=["baseline", "high_temp", "conservative"],
            results_dir=str(sample_results_dir)
        )

    def test_initialization(self, comparator):
        """Test comparator initialization"""
        assert len(comparator.worktrees) == 3
        assert comparator.results_dir.exists()

    def test_load_results(self, comparator):
        """Test loading experiment results"""
        experiments = comparator.load_results()

        assert len(experiments) == 3
        assert all(isinstance(exp, ExperimentMetrics) for exp in experiments)
        assert experiments[0].name == "baseline"
        assert experiments[1].name == "high_temp"
        assert experiments[2].name == "conservative"

    def test_load_results_missing_files(self, tmp_path):
        """Test loading with missing result files"""
        comparator = ExperimentComparator(
            worktrees=["nonexistent"],
            results_dir=str(tmp_path / "empty")
        )

        with pytest.raises(ValueError, match="No experiment results loaded"):
            comparator.load_results()

    def test_compare_metrics(self, comparator):
        """Test metric comparison"""
        comparator.load_results()
        comparison = comparator.compare_metrics()

        # Check metric categories
        assert "pass_rate" in comparison
        assert "cross_document_ratio" in comparison
        assert "entity_coverage" in comparison
        assert "evidence_accuracy" in comparison
        assert "quality_score" in comparison

        # Check best/worst identification
        assert comparison["pass_rate"]["best"] == "baseline"
        assert comparison["pass_rate"]["worst"] == "conservative"

        # Check range calculation (with floating point tolerance)
        assert abs(comparison["pass_rate"]["range"] - 0.10) < 0.001  # 0.85 - 0.75

    def test_perform_statistical_tests(self, comparator):
        """Test statistical significance testing"""
        comparator.load_results()
        tests = comparator.perform_statistical_tests()

        # Should have 2 tests (baseline vs high_temp, baseline vs conservative)
        assert len(tests) == 2

        # Check test structure
        for test_name, result in tests.items():
            assert "significant" in result
            assert "p_value" in result
            assert "z_score" in result
            assert "difference" in result

    def test_generate_reports(self, comparator, tmp_path):
        """Test report generation"""
        comparator.load_results()
        comparator.perform_statistical_tests()

        output_dir = tmp_path / "comparisons"
        comparator.generate_reports(str(output_dir))

        # Check files created
        assert (output_dir / "comparison_report.md").exists()
        assert (output_dir / "comparison_report.html").exists()

    def test_recommend_merge_clear_winner(self, comparator):
        """Test merge recommendation with clear winner"""
        comparator.load_results()
        recommended, reasons = comparator.recommend_merge()

        assert recommended == "baseline"
        assert len(reasons) > 0
        assert isinstance(reasons, list)

    def test_recommend_merge_similar_scores(self):
        """Test merge recommendation with similar scores"""
        # Create metrics with very similar scores
        metrics_data = [
            {
                "batch_info": {"total_samples": 100, "valid_samples": 80, "failed_samples": 20},
                "quality_metrics": {
                    "cross_document_ratio": 0.80,
                    "entity_coverage": {"coverage_rate": 0.80},
                    "evidence_format": {"evidence_accuracy_rate": 0.80},
                    "quality_score_stats": {"mean": 0.80}
                }
            },
            {
                "batch_info": {"total_samples": 100, "valid_samples": 80, "failed_samples": 20},
                "quality_metrics": {
                    "cross_document_ratio": 0.80,
                    "entity_coverage": {"coverage_rate": 0.80},
                    "evidence_format": {"evidence_accuracy_rate": 0.80},
                    "quality_score_stats": {"mean": 0.80}
                }
            }
        ]

        experiments = [
            ExperimentMetrics(name="exp1", worktree="exp1", metrics=metrics_data[0]),
            ExperimentMetrics(name="exp2", worktree="exp2", metrics=metrics_data[1])
        ]

        # Create comparator (not report) for recommend_merge
        comparator = ExperimentComparator(worktrees=["exp1", "exp2"])
        comparator.experiments = experiments

        recommended, reasons = comparator.recommend_merge()

        # Should not have clear recommendation
        assert recommended is None
        assert len(reasons) == 1
        assert "similar" in reasons[0].lower()


class TestIntegration:
    """Integration tests for experiment comparison"""

    def test_full_workflow(self, tmp_path, sample_metrics_data):
        """Test complete comparison workflow"""
        # Create results directory
        results_dir = tmp_path / "experiments"
        for i, name in enumerate(["baseline", "high_temp", "conservative"]):
            exp_dir = results_dir / name
            exp_dir.mkdir(parents=True, exist_ok=True)

            summary_file = exp_dir / "batch_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(sample_metrics_data[i], f)

        # Create comparator
        comparator = ExperimentComparator(
            worktrees=["baseline", "high_temp", "conservative"],
            results_dir=str(results_dir)
        )

        # Load results
        experiments = comparator.load_results()
        assert len(experiments) == 3

        # Compare metrics
        comparison = comparator.compare_metrics()
        assert "pass_rate" in comparison

        # Statistical tests
        tests = comparator.perform_statistical_tests()
        assert len(tests) == 2

        # Generate reports
        output_dir = tmp_path / "comparisons"
        comparator.generate_reports(str(output_dir))

        # Verify reports
        assert (output_dir / "comparison_report.md").exists()
        assert (output_dir / "comparison_report.html").exists()

        # Recommend merge
        recommended, reasons = comparator.recommend_merge()
        assert recommended == "baseline"

    def test_empty_experiments_handling(self, tmp_path):
        """Test handling when no experiments can be loaded"""
        comparator = ExperimentComparator(
            worktrees=["nonexistent"],
            results_dir=str(tmp_path / "empty")
        )

        with pytest.raises(ValueError):
            comparator.load_results()
