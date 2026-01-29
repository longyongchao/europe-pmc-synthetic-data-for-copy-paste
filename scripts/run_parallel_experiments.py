#!/usr/bin/env python3
"""
Parallel Experiment Runner for CopyPaste Dataset Synthesis

Executes multiple experiments in parallel across git worktrees,
distributes sample generation, and aggregates results.

Usage:
    python scripts/run_parallel_experiments.py \
        --config config/experiments.yaml \
        --output data/experiments
"""

import argparse
import json
import sys
import yaml
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import get_logger, configure_logging


class ExperimentConfig:
    """Experiment configuration"""

    def __init__(self, name: str, worktree: str, samples: int, params: Dict[str, Any]):
        self.name = name
        self.worktree = worktree
        self.samples = samples
        self.params = params

    def __repr__(self):
        return f"ExperimentConfig(name={self.name}, worktree={self.worktree}, samples={self.samples})"


class ExperimentResult:
    """Result from a single experiment"""

    def __init__(self, experiment_name: str, worktree: str, success: bool, metrics: Dict[str, Any], error: str = None):
        self.experiment_name = experiment_name
        self.worktree = worktree
        self.success = success
        self.metrics = metrics
        self.error = error
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "experiment_name": self.experiment_name,
            "worktree": self.worktree,
            "success": self.success,
            "metrics": self.metrics,
            "error": self.error,
            "timestamp": self.timestamp
        }


class ParallelExperimentRunner:
    """
    Parallel experiment runner across git worktrees

    Features:
    - Create and manage git worktrees
    - Execute experiments in parallel
    - Aggregate results from multiple worktrees
    - Detect and resolve conflicts
    - Generate comparison reports
    """

    def __init__(self, config_path: str, output_dir: str):
        """
        Initialize parallel experiment runner

        Args:
            config_path: Path to experiments configuration YAML file
            output_dir: Directory to save aggregated results
        """
        self.config_path = Path(config_path)
        self.output_dir = Path(output_dir)
        self.logger = get_logger()

        # Load configuration
        self.config = self._load_config()
        self.experiments = self._parse_experiments()

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Initialized parallel experiment runner with {len(self.experiments)} experiments")

    def _load_config(self) -> Dict[str, Any]:
        """Load experiment configuration from YAML"""
        self.logger.info(f"Loading configuration from {self.config_path}")

        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)

        return config

    def _parse_experiments(self) -> List[ExperimentConfig]:
        """Parse experiment configurations"""
        experiments = []

        for exp_config in self.config.get("experiments", []):
            exp = ExperimentConfig(
                name=exp_config["name"],
                worktree=exp_config["worktree"],
                samples=exp_config["samples"],
                params=exp_config.get("params", {})
            )
            experiments.append(exp)

        return experiments

    def setup_worktrees(self):
        """Create git worktrees for each experiment"""
        global_config = self.config.get("global", {})
        base_branch = global_config.get("base_branch", "main")
        parent_dir = Path(global_config.get("parent_dir", "../"))
        auto_create = global_config.get("auto_create", True)

        if not auto_create:
            self.logger.info("Auto-create worktrees disabled, skipping setup")
            return

        self.logger.info(f"Setting up worktrees (base branch: {base_branch})")

        for exp in self.experiments:
            worktree_path = parent_dir / exp.worktree

            # Check if worktree already exists
            if worktree_path.exists():
                self.logger.info(f"Worktree already exists: {worktree_path}")
                continue

            # Create worktree
            self.logger.info(f"Creating worktree: {worktree_path}")

            try:
                subprocess.run(
                    ["git", "worktree", "add", str(worktree_path), base_branch],
                    check=True,
                    capture_output=True,
                    text=True
                )
                self.logger.info(f"✓ Created worktree: {exp.worktree}")
            except subprocess.CalledProcessError as e:
                self.logger.error(f"Failed to create worktree {exp.worktree}: {e.stderr}")
                raise

    def run_single_experiment(self, experiment: ExperimentConfig) -> ExperimentResult:
        """
        Run a single experiment in its worktree

        Args:
            experiment: Experiment configuration

        Returns:
            ExperimentResult
        """
        global_config = self.config.get("global", {})
        parent_dir = Path(global_config.get("parent_dir", "../"))
        worktree_path = parent_dir / experiment.worktree

        self.logger.info(f"Running experiment: {experiment.name} in {worktree_path}")

        # Create experiment-specific output directory
        exp_output_dir = self.output_dir / experiment.name
        exp_output_dir.mkdir(parents=True, exist_ok=True)

        # Create config file for this experiment
        exp_config_path = exp_output_dir / "experiment_config.json"
        with open(exp_config_path, 'w') as f:
            json.dump({
                "experiment_name": experiment.name,
                "samples": experiment.samples,
                "params": experiment.params
            }, f, indent=2)

        # Run batch generation script
        try:
            cmd = [
                sys.executable,
                "scripts/generate_dataset.py",
                "--num-samples", str(experiment.samples),
                "--output-dir", str(exp_output_dir),
                "--config", str(exp_config_path)
            ]

            global_settings = global_config.get("enable_monitoring", True)
            if global_settings:
                cmd.append("--enable-monitoring")

            self.logger.info(f"Running command: {' '.join(cmd)}")

            result = subprocess.run(
                cmd,
                cwd=str(worktree_path),
                check=True,
                capture_output=True,
                text=True
            )

            # Load results
            results_file = exp_output_dir / "batch_summary.json"
            if results_file.exists():
                with open(results_file, 'r') as f:
                    metrics = json.load(f)

                self.logger.info(f"✓ Experiment {experiment.name} completed successfully")
                return ExperimentResult(
                    experiment_name=experiment.name,
                    worktree=experiment.worktree,
                    success=True,
                    metrics=metrics
                )
            else:
                self.logger.warning(f"Experiment {experiment.name} completed but no results file found")
                return ExperimentResult(
                    experiment_name=experiment.name,
                    worktree=experiment.worktree,
                    success=False,
                    metrics={},
                    error="No results file generated"
                )

        except subprocess.CalledProcessError as e:
            self.logger.error(f"✗ Experiment {experiment.name} failed: {e.stderr}")
            return ExperimentResult(
                experiment_name=experiment.name,
                worktree=experiment.worktree,
                success=False,
                metrics={},
                error=e.stderr
            )
        except Exception as e:
            self.logger.error(f"✗ Experiment {experiment.name} failed with exception: {e}")
            return ExperimentResult(
                experiment_name=experiment.name,
                worktree=experiment.worktree,
                success=False,
                metrics={},
                error=str(e)
            )

    def run_experiments(self, max_workers: int = 4) -> List[ExperimentResult]:
        """
        Run all experiments in parallel

        Args:
            max_workers: Maximum number of parallel experiments

        Returns:
            List of ExperimentResult
        """
        self.logger.info(f"Running {len(self.experiments)} experiments with max {max_workers} workers")

        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all experiments
            future_to_exp = {
                executor.submit(self.run_single_experiment, exp): exp
                for exp in self.experiments
            }

            # Collect results as they complete
            for future in as_completed(future_to_exp):
                exp = future_to_exp[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    self.logger.error(f"Experiment {exp.name} raised exception: {e}")
                    results.append(ExperimentResult(
                        experiment_name=exp.name,
                        worktree=exp.worktree,
                        success=False,
                        metrics={},
                        error=str(e)
                    ))

        return results

    def aggregate_results(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """
        Aggregate results from all experiments

        Args:
            results: List of experiment results

        Returns:
            Aggregated results dictionary
        """
        self.logger.info("Aggregating results from all experiments")

        # Separate successful and failed experiments
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        # Aggregate metrics
        total_samples = 0
        total_valid = 0
        total_failed = 0

        experiment_metrics = {}

        for result in successful:
            metrics = result.metrics
            batch_info = metrics.get("batch_info", {})

            total_samples += batch_info.get("total_samples", 0)
            total_valid += batch_info.get("valid_samples", 0)
            total_failed += batch_info.get("failed_samples", 0)

            # Store per-experiment metrics
            experiment_metrics[result.experiment_name] = {
                "total_samples": batch_info.get("total_samples", 0),
                "valid_samples": batch_info.get("valid_samples", 0),
                "failed_samples": batch_info.get("failed_samples", 0),
                "pass_rate": batch_info.get("valid_samples", 0) / max(batch_info.get("total_samples", 1), 1)
            }

        # Compute overall pass rate
        overall_pass_rate = total_valid / max(total_samples, 1)

        aggregated = {
            "aggregation_timestamp": datetime.now().isoformat(),
            "total_experiments": len(results),
            "successful_experiments": len(successful),
            "failed_experiments": len(failed),
            "total_samples": total_samples,
            "total_valid_samples": total_valid,
            "total_failed_samples": total_failed,
            "overall_pass_rate": overall_pass_rate,
            "experiment_metrics": experiment_metrics,
            "failed_experiments_list": [r.experiment_name for r in failed]
        }

        self.logger.info(
            f"Aggregated {total_samples} samples: "
            f"{total_valid} valid ({overall_pass_rate:.1%}), {total_failed} failed"
        )

        return aggregated

    def detect_conflicts(self, results: List[ExperimentResult]) -> List[Dict[str, Any]]:
        """
        Detect conflicts between experiments

        Args:
            results: List of experiment results

        Returns:
            List of conflict descriptions
        """
        self.logger.info("Detecting conflicts between experiments")

        conflicts = []

        # Check for sample ID overlaps
        sample_ids_by_exp = {}

        for result in results:
            if not result.success:
                continue

            # Load sample IDs from results
            exp_output_dir = self.output_dir / result.experiment_name
            samples_file = exp_output_dir / "valid_samples.json"

            if samples_file.exists():
                with open(samples_file, 'r') as f:
                    samples = json.load(f)

                sample_ids = set(s.get("sample_id", s.get("id", "")) for s in samples)
                sample_ids_by_exp[result.experiment_name] = sample_ids

        # Check for overlaps
        exp_names = list(sample_ids_by_exp.keys())
        for i, exp1 in enumerate(exp_names):
            for exp2 in exp_names[i+1:]:
                overlap = sample_ids_by_exp[exp1] & sample_ids_by_exp[exp2]

                if overlap:
                    conflicts.append({
                        "type": "sample_id_overlap",
                        "experiments": [exp1, exp2],
                        "overlapping_ids": list(overlap),
                        "count": len(overlap)
                    })

        if conflicts:
            self.logger.warning(f"Found {len(conflicts)} conflicts between experiments")
        else:
            self.logger.info("No conflicts detected")

        return conflicts

    def save_results(self, aggregated: Dict[str, Any], conflicts: List[Dict[str, Any]]):
        """
        Save aggregated results and conflicts

        Args:
            aggregated: Aggregated results
            conflicts: List of conflicts
        """
        output_config = self.config.get("output", {})
        results_file = self.output_dir / output_config.get("aggregated_results", "aggregated_results.json")

        self.logger.info(f"Saving results to {results_file}")

        output_data = {
            "aggregated_results": aggregated,
            "conflicts": conflicts,
            "experiments_config": self.config.get("experiments", [])
        }

        with open(results_file, 'w') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✓ Results saved to {results_file}")

    def cleanup_worktrees(self):
        """Cleanup worktrees after completion"""
        global_config = self.config.get("global", {})
        auto_cleanup = global_config.get("auto_cleanup", False)

        if not auto_cleanup:
            self.logger.info("Auto-cleanup disabled, keeping worktrees")
            return

        parent_dir = Path(global_config.get("parent_dir", "../"))

        for exp in self.experiments:
            worktree_path = parent_dir / exp.worktree

            if not worktree_path.exists():
                continue

            self.logger.info(f"Removing worktree: {worktree_path}")

            try:
                subprocess.run(
                    ["git", "worktree", "remove", str(worktree_path)],
                    check=True,
                    capture_output=True,
                    text=True
                )
                self.logger.info(f"✓ Removed worktree: {exp.worktree}")
            except subprocess.CalledProcessError as e:
                self.logger.warning(f"Failed to remove worktree {exp.worktree}: {e.stderr}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Run parallel experiments across git worktrees",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/experiments.yaml",
        help="Path to experiments configuration YAML (default: config/experiments.yaml)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/experiments",
        help="Directory to save aggregated results (default: data/experiments)"
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum number of parallel experiments (default: 4)"
    )

    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="Only setup worktrees, don't run experiments"
    )

    parser.add_argument(
        "--skip-setup",
        action="store_true",
        help="Skip worktree setup"
    )

    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Cleanup worktrees after completion"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )

    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()

    # Setup logging
    configure_logging(log_level=args.log_level)
    logger = get_logger()

    logger.info("=" * 60)
    logger.info("Parallel Experiment Runner Started")
    logger.info("=" * 60)

    # Create runner
    runner = ParallelExperimentRunner(
        config_path=args.config,
        output_dir=args.output
    )

    # Setup worktrees
    if not args.skip_setup:
        runner.setup_worktrees()

    # Exit if setup only
    if args.setup_only:
        logger.info("Setup complete, exiting (--setup-only)")
        return 0

    # Run experiments
    results = runner.run_experiments(max_workers=args.max_workers)

    # Aggregate results
    aggregated = runner.aggregate_results(results)

    # Detect conflicts
    conflicts = runner.detect_conflicts(results)

    # Save results
    runner.save_results(aggregated, conflicts)

    # Cleanup if requested
    if args.cleanup:
        runner.cleanup_worktrees()

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Total Experiments: {len(results)}")
    print(f"Successful: {len([r for r in results if r.success])}")
    print(f"Failed: {len([r for r in results if not r.success])}")
    print(f"\nTotal Samples: {aggregated['total_samples']}")
    print(f"Valid Samples: {aggregated['total_valid_samples']}")
    print(f"Failed Samples: {aggregated['total_failed_samples']}")
    print(f"Overall Pass Rate: {aggregated['overall_pass_rate']:.1%}")

    if conflicts:
        print(f"\n⚠️  Conflicts Detected: {len(conflicts)}")
        for conflict in conflicts:
            print(f"  - {conflict['type']}: {conflict['experiments']} ({conflict['count']} overlaps)")

    print("\nResults saved to:", args.output)
    print("=" * 60)

    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
