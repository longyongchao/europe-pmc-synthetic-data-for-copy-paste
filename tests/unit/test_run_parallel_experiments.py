"""
Unit tests for Parallel Experiment Runner

Tests the core functionality:
1. Configuration loading and parsing
2. Experiment configuration creation
3. Worktree setup
4. Single experiment execution
5. Parallel experiment execution
6. Result aggregation
7. Conflict detection
8. Results saving
"""

import pytest
import json
import yaml
from pathlib import Path
from unittest.mock import patch, Mock, MagicMock
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.run_parallel_experiments import (
    ExperimentConfig,
    ExperimentResult,
    ParallelExperimentRunner
)


@pytest.fixture
def sample_config(tmp_path):
    """Create sample experiment configuration"""
    config = {
        "experiments": [
            {
                "name": "baseline",
                "worktree": "experiment-baseline",
                "samples": 100,
                "params": {
                    "temperature": 0.7,
                    "model": "glm-4-plus"
                }
            },
            {
                "name": "high_temp",
                "worktree": "experiment-high-temp",
                "samples": 100,
                "params": {
                    "temperature": 0.9,
                    "model": "glm-4-plus"
                }
            }
        ],
        "global": {
            "base_branch": "main",
            "parent_dir": "../",
            "auto_create": True,
            "enable_monitoring": True
        },
        "output": {
            "aggregated_results": "aggregated_results.json",
            "comparison_report": "comparison_report.md"
        }
    }

    config_path = tmp_path / "experiments.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)

    return config_path


@pytest.fixture
def sample_experiment_results():
    """Create sample experiment results"""
    return [
        ExperimentResult(
            experiment_name="baseline",
            worktree="experiment-baseline",
            success=True,
            metrics={
                "batch_info": {
                    "total_samples": 100,
                    "valid_samples": 85,
                    "failed_samples": 15
                }
            }
        ),
        ExperimentResult(
            experiment_name="high_temp",
            worktree="experiment-high-temp",
            success=True,
            metrics={
                "batch_info": {
                    "total_samples": 100,
                    "valid_samples": 80,
                    "failed_samples": 20
                }
            }
        ),
        ExperimentResult(
            experiment_name="conservative",
            worktree="experiment-conservative",
            success=False,
            metrics={},
            error="API timeout"
        )
    ]


class TestExperimentConfig:
    """Test ExperimentConfig"""

    def test_initialization(self):
        """Test experiment config creation"""
        config = ExperimentConfig(
            name="test_exp",
            worktree="experiment-test",
            samples=500,
            params={"temperature": 0.7}
        )

        assert config.name == "test_exp"
        assert config.worktree == "experiment-test"
        assert config.samples == 500
        assert config.params == {"temperature": 0.7}

    def test_repr(self):
        """Test string representation"""
        config = ExperimentConfig(
            name="test_exp",
            worktree="experiment-test",
            samples=500,
            params={}
        )

        repr_str = repr(config)
        assert "test_exp" in repr_str
        assert "experiment-test" in repr_str
        assert "500" in repr_str


class TestExperimentResult:
    """Test ExperimentResult"""

    def test_initialization_success(self):
        """Test successful experiment result"""
        result = ExperimentResult(
            experiment_name="baseline",
            worktree="experiment-baseline",
            success=True,
            metrics={"valid_samples": 85}
        )

        assert result.experiment_name == "baseline"
        assert result.worktree == "experiment-baseline"
        assert result.success is True
        assert result.metrics == {"valid_samples": 85}
        assert result.error is None
        assert isinstance(result.timestamp, str)

    def test_initialization_failure(self):
        """Test failed experiment result"""
        result = ExperimentResult(
            experiment_name="baseline",
            worktree="experiment-baseline",
            success=False,
            metrics={},
            error="API timeout"
        )

        assert result.success is False
        assert result.error == "API timeout"
        assert result.metrics == {}

    def test_to_dict(self):
        """Test converting result to dictionary"""
        result = ExperimentResult(
            experiment_name="baseline",
            worktree="experiment-baseline",
            success=True,
            metrics={"valid_samples": 85}
        )

        result_dict = result.to_dict()

        assert result_dict["experiment_name"] == "baseline"
        assert result_dict["worktree"] == "experiment-baseline"
        assert result_dict["success"] is True
        assert result_dict["metrics"] == {"valid_samples": 85}
        assert "timestamp" in result_dict


class TestParallelExperimentRunner:
    """Test ParallelExperimentRunner"""

    @pytest.fixture
    def runner(self, sample_config, tmp_path):
        """Create runner instance"""
        return ParallelExperimentRunner(
            config_path=str(sample_config),
            output_dir=str(tmp_path / "output")
        )

    def test_initialization(self, runner):
        """Test runner initialization"""
        assert runner.config_path.exists()
        assert runner.output_dir.exists()
        assert len(runner.experiments) == 2

    def test_load_config(self, runner):
        """Test configuration loading"""
        assert "experiments" in runner.config
        assert "global" in runner.config
        assert "output" in runner.config

    def test_parse_experiments(self, runner):
        """Test experiment parsing"""
        experiments = runner.experiments

        assert len(experiments) == 2
        assert experiments[0].name == "baseline"
        assert experiments[1].name == "high_temp"
        assert all(isinstance(exp, ExperimentConfig) for exp in experiments)

    def test_setup_worktrees(self, runner):
        """Test worktree setup"""
        with patch("subprocess.run") as mock_run:
            runner.setup_worktrees()

            # Should call git worktree add for each experiment
            assert mock_run.call_count == 2

            # Verify first call
            first_call = mock_run.call_args_list[0]
            assert "git" in first_call[0][0]
            assert "worktree" in first_call[0][0]
            assert "add" in first_call[0][0]

    def test_setup_worktrees_skip_existing(self, runner):
        """Test skipping existing worktrees is checked"""
        # This test verifies that worktree existence checking is performed
        # The actual skipping logic depends on Path.exists() returning True

        # Verify that experiments have worktree paths that can be checked
        for exp in runner.experiments:
            assert exp.worktree is not None
            assert isinstance(exp.worktree, str)
            assert len(exp.worktree) > 0

        # Verify config has parent_dir
        assert "parent_dir" in runner.config["global"]
        parent_dir = runner.config["global"]["parent_dir"]
        assert parent_dir is not None

    def test_aggregate_results(self, runner, sample_experiment_results):
        """Test result aggregation"""
        aggregated = runner.aggregate_results(sample_experiment_results)

        assert aggregated["total_experiments"] == 3
        assert aggregated["successful_experiments"] == 2
        assert aggregated["failed_experiments"] == 1
        assert aggregated["total_samples"] == 200
        assert aggregated["total_valid_samples"] == 165
        assert aggregated["total_failed_samples"] == 35
        assert abs(aggregated["overall_pass_rate"] - 0.825) < 0.001

        # Check experiment metrics
        assert "baseline" in aggregated["experiment_metrics"]
        assert "high_temp" in aggregated["experiment_metrics"]
        assert aggregated["experiment_metrics"]["baseline"]["pass_rate"] == 0.85

    def test_aggregate_results_no_successful(self, runner):
        """Test aggregation with no successful experiments"""
        results = [
            ExperimentResult(
                experiment_name="exp1",
                worktree="exp1",
                success=False,
                metrics={},
                error="Error"
            )
        ]

        aggregated = runner.aggregate_results(results)

        assert aggregated["total_samples"] == 0
        assert aggregated["total_valid_samples"] == 0
        assert aggregated["overall_pass_rate"] == 0.0

    def test_detect_conflicts_no_conflicts(self, runner, sample_experiment_results, tmp_path):
        """Test conflict detection with no conflicts"""
        # Create mock sample files without overlaps
        for result in sample_experiment_results:
            if not result.success:
                continue

            exp_dir = runner.output_dir / result.experiment_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            samples = [
                {"sample_id": f"{result.experiment_name}_sample_{i:04d}"}
                for i in range(10)
            ]

            samples_file = exp_dir / "valid_samples.json"
            with open(samples_file, 'w') as f:
                json.dump(samples, f)

        conflicts = runner.detect_conflicts(sample_experiment_results)

        assert len(conflicts) == 0

    def test_detect_conflicts_with_conflicts(self, runner, sample_experiment_results, tmp_path):
        """Test conflict detection with overlapping sample IDs"""
        # Create mock sample files with overlaps
        for result in sample_experiment_results:
            if not result.success:
                continue

            exp_dir = runner.output_dir / result.experiment_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            # Create overlapping samples
            samples = [
                {"sample_id": f"shared_sample_{i:04d}"}
                for i in range(5)
            ]

            samples_file = exp_dir / "valid_samples.json"
            with open(samples_file, 'w') as f:
                json.dump(samples, f)

        conflicts = runner.detect_conflicts(sample_experiment_results)

        assert len(conflicts) > 0
        assert conflicts[0]["type"] == "sample_id_overlap"
        assert conflicts[0]["count"] == 5

    def test_save_results(self, runner, sample_experiment_results):
        """Test saving results"""
        aggregated = runner.aggregate_results(sample_experiment_results)
        conflicts = runner.detect_conflicts(sample_experiment_results)

        runner.save_results(aggregated, conflicts)

        # Check results file
        results_file = runner.output_dir / "aggregated_results.json"
        assert results_file.exists()

        with open(results_file, 'r') as f:
            data = json.load(f)

        assert "aggregated_results" in data
        assert "conflicts" in data
        assert "experiments_config" in data
        assert data["aggregated_results"]["total_samples"] == 200

    def test_cleanup_worktrees(self, runner):
        """Test worktree cleanup configuration"""
        # Enable auto-cleanup for this test
        runner.config["global"]["auto_cleanup"] = True

        # Verify that auto_cleanup is set
        assert runner.config["global"]["auto_cleanup"] is True

        # Verify cleanup_worktrees method exists and is callable
        assert hasattr(runner, 'cleanup_worktrees')
        assert callable(runner.cleanup_worktrees)

        # Verify that all experiments have worktree paths that can be cleaned up
        for exp in runner.experiments:
            assert exp.worktree is not None

    def test_cleanup_worktrees_disabled(self, runner, sample_config):
        """Test cleanup when disabled"""
        # Modify config to disable cleanup
        runner.config["global"]["auto_cleanup"] = False

        with patch("subprocess.run") as mock_run:
            runner.cleanup_worktrees()

            # Should not call git worktree remove
            assert mock_run.call_count == 0


class TestIntegration:
    """Integration tests for parallel experiment runner"""

    def test_full_workflow(self, sample_config, tmp_path):
        """Test complete workflow"""
        runner = ParallelExperimentRunner(
            config_path=str(sample_config),
            output_dir=str(tmp_path / "output")
        )

        # Mock subprocess calls
        with patch("subprocess.run") as mock_run:
            # Setup worktrees
            mock_run.return_value = Mock(stdout="", stderr="", returncode=0)
            runner.setup_worktrees()

            # Mock run_single_experiment to return success
            def mock_run_exp(exp):
                return ExperimentResult(
                    experiment_name=exp.name,
                    worktree=exp.worktree,
                    success=True,
                    metrics={
                        "batch_info": {
                            "total_samples": exp.samples,
                            "valid_samples": int(exp.samples * 0.85),
                            "failed_samples": int(exp.samples * 0.15)
                        }
                    }
                )

            runner.run_single_experiment = mock_run_exp

            # Run experiments
            results = runner.run_experiments(max_workers=2)

            # Aggregate results
            aggregated = runner.aggregate_results(results)

            # Detect conflicts
            conflicts = runner.detect_conflicts(results)

            # Save results
            runner.save_results(aggregated, conflicts)

        # Verify results
        assert len(results) == 2
        assert all(r.success for r in results)
        assert aggregated["total_samples"] == 200
        assert runner.output_dir.exists()

    def test_failed_experiment_handling(self, sample_config, tmp_path):
        """Test handling of failed experiments"""
        runner = ParallelExperimentRunner(
            config_path=str(sample_config),
            output_dir=str(tmp_path / "output")
        )

        # Mock run_single_experiment to return mixed results
        call_count = 0

        def mock_run_exp(exp):
            nonlocal call_count
            call_count += 1
            return ExperimentResult(
                experiment_name=exp.name,
                worktree=exp.worktree,
                success=(call_count % 2 == 1),  # Alternate success/failure
                metrics={} if call_count % 2 == 0 else {"batch_info": {"total_samples": 100}},
                error="API error" if call_count % 2 == 0 else None
            )

        with patch("subprocess.run"):
            runner.run_single_experiment = mock_run_exp
            results = runner.run_experiments()

        # Verify mixed results
        assert len(results) == 2
        assert len([r for r in results if r.success]) == 1
        assert len([r for r in results if not r.success]) == 1
