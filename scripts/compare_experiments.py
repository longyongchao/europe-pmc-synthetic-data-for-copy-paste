#!/usr/bin/env python3
"""
Experiment Comparison Tool for CopyPaste Dataset Synthesis

Compares quality metrics across different worktrees/experiments,
generates comparison reports, performs statistical significance testing,
and provides recommendations for merging.

Usage:
    python scripts/compare_experiments.py \
        --worktrees experiment-baseline experiment-high-temp \
        --output comparison_report.md
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
from collections import defaultdict
import statistics

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import get_logger, configure_logging


class ExperimentMetrics:
    """Metrics from a single experiment"""

    def __init__(self, name: str, worktree: str, metrics: Dict[str, Any]):
        self.name = name
        self.worktree = worktree
        self.metrics = metrics
        self.batch_info = metrics.get("batch_info", {})
        self.quality_metrics = metrics.get("quality_metrics", {})

    @property
    def total_samples(self) -> int:
        return self.batch_info.get("total_samples", 0)

    @property
    def valid_samples(self) -> int:
        return self.batch_info.get("valid_samples", 0)

    @property
    def failed_samples(self) -> int:
        return self.batch_info.get("failed_samples", 0)

    @property
    def pass_rate(self) -> float:
        if self.total_samples == 0:
            return 0.0
        return self.valid_samples / self.total_samples

    @property
    def cross_document_ratio(self) -> float:
        return self.quality_metrics.get("cross_document_ratio", 0.0)

    @property
    def entity_coverage_rate(self) -> float:
        coverage = self.quality_metrics.get("entity_coverage", {})
        return coverage.get("coverage_rate", 0.0)

    @property
    def evidence_accuracy_rate(self) -> float:
        evidence = self.quality_metrics.get("evidence_format", {})
        return evidence.get("evidence_accuracy_rate", 0.0)

    @property
    def avg_quality_score(self) -> float:
        scores = self.quality_metrics.get("quality_score_stats", {})
        return scores.get("mean", 0.0)


class StatisticalTest:
    """Statistical significance testing"""

    @staticmethod
    def proportion_test(p1: int, n1: int, p2: int, n2: int) -> Dict[str, Any]:
        """
        Two-proportion z-test

        Args:
            p1: Successes in group 1
            n1: Total in group 1
            p2: Successes in group 2
            n2: Total in group 2

        Returns:
            Dictionary with test results
        """
        if n1 == 0 or n2 == 0:
            return {
                "significant": False,
                "p_value": 1.0,
                "z_score": 0.0,
                "difference": 0.0
            }

        # Proportions
        prop1 = p1 / n1
        prop2 = p2 / n2

        # Pooled proportion
        pooled = (p1 + p2) / (n1 + n2)

        # Standard error
        se = (pooled * (1 - pooled) * (1/n1 + 1/n2)) ** 0.5

        if se == 0:
            return {
                "significant": False,
                "p_value": 1.0,
                "z_score": 0.0,
                "difference": prop2 - prop1
            }

        # Z-score
        z_score = (prop2 - prop1) / se

        # P-value (two-tailed)
        # Approximate using normal distribution
        from math import erf, sqrt
        p_value = 2 * (1 - 0.5 * (1 + erf(abs(z_score) / sqrt(2))))

        # Significance at alpha = 0.05
        significant = p_value < 0.05

        return {
            "significant": significant,
            "p_value": p_value,
            "z_score": z_score,
            "difference": prop2 - prop1
        }


class ComparisonReport:
    """Generate comparison report"""

    def __init__(self, experiments: List[ExperimentMetrics]):
        self.experiments = experiments
        self.logger = get_logger()

    def generate_markdown(self, output_path: str, statistical_tests: Dict[str, Any] = None):
        """
        Generate markdown comparison report

        Args:
            output_path: Path to save markdown report
            statistical_tests: Statistical test results
        """
        self.logger.info(f"Generating markdown report: {output_path}")

        lines = [
            "# Experiment Comparison Report\n",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"**Experiments Compared:** {len(self.experiments)}\n",
            "## Overview\n",
            "This report compares quality metrics across multiple experiments.\n",
            "## Summary Table\n",
            "| Experiment | Total | Valid | Failed | Pass Rate | Cross-Doc | Entity Cov | Evidence Acc | Quality Score |",
            "|------------|-------|-------|--------|-----------|-----------|------------|--------------|---------------|"
        ]

        for exp in sorted(self.experiments, key=lambda e: e.name):
            lines.append(
                f"| {exp.name} | {exp.total_samples} | {exp.valid_samples} | "
                f"{exp.failed_samples} | {exp.pass_rate:.1%} | {exp.cross_document_ratio:.1%} | "
                f"{exp.entity_coverage_rate:.1%} | {exp.evidence_accuracy_rate:.1%} | "
                f"{exp.avg_quality_score:.3f} |"
            )

        lines.append("\n## Detailed Metrics\n")

        # Pass rate comparison
        lines.append("### Pass Rate\n")
        best_pass = max(self.experiments, key=lambda e: e.pass_rate)
        worst_pass = min(self.experiments, key=lambda e: e.pass_rate)
        lines.append(f"- **Best:** {best_pass.name} ({best_pass.pass_rate:.1%})")
        lines.append(f"- **Worst:** {worst_pass.name} ({worst_pass.pass_rate:.1%})")
        lines.append(f"- **Range:** {(best_pass.pass_rate - worst_pass.pass_rate):.1%}\n")

        # Cross-document ratio
        lines.append("### Cross-Document Ratio\n")
        best_doc = max(self.experiments, key=lambda e: e.cross_document_ratio)
        lines.append(f"- **Best:** {best_doc.name} ({best_doc.cross_document_ratio:.1%})\n")

        # Entity coverage
        lines.append("### Entity Coverage\n")
        best_cov = max(self.experiments, key=lambda e: e.entity_coverage_rate)
        lines.append(f"- **Best:** {best_cov.name} ({best_cov.entity_coverage_rate:.1%})\n")

        # Evidence accuracy
        lines.append("### Evidence Accuracy\n")
        best_evi = max(self.experiments, key=lambda e: e.evidence_accuracy_rate)
        lines.append(f"- **Best:** {best_evi.name} ({best_evi.evidence_accuracy_rate:.1%})\n")

        # Statistical significance tests
        if statistical_tests:
            lines.append("## Statistical Significance Tests\n")
            lines.append("Tests performed at α = 0.05 (95% confidence)\n")

            for test_name, test_result in statistical_tests.items():
                sig_mark = "✓" if test_result["significant"] else "✗"
                lines.append(
                    f"### {test_name}\n"
                    f"- **Significant:** {sig_mark} (p = {test_result['p_value']:.4f})\n"
                    f"- **Difference:** {test_result['difference']:.1%}\n"
                    f"- **Z-score:** {test_result['z_score']:.2f}\n"
                )

        # Recommendations
        lines.append("## Recommendations\n")

        # Find best overall experiment
        best_overall = max(
            self.experiments,
            key=lambda e: (
                e.pass_rate * 0.4 +
                e.cross_document_ratio * 0.2 +
                e.entity_coverage_rate * 0.2 +
                e.evidence_accuracy_rate * 0.2
            )
        )

        lines.append(f"### Best Overall Experiment\n")
        lines.append(
            f"**{best_overall.name}** appears to be the best performing experiment based on:\n"
            f"- Pass rate: {best_overall.pass_rate:.1%}\n"
            f"- Cross-document ratio: {best_overall.cross_document_ratio:.1%}\n"
            f"- Entity coverage: {best_overall.entity_coverage_rate:.1%}\n"
            f"- Evidence accuracy: {best_overall.evidence_accuracy_rate:.1%}\n"
        )

        # Merge recommendations
        lines.append("\n### Merge Recommendations\n")

        # Check if there's a clear winner
        scores = [
            (
                e.pass_rate * 0.4 +
                e.cross_document_ratio * 0.2 +
                e.entity_coverage_rate * 0.2 +
                e.evidence_accuracy_rate * 0.2
            )
            for e in self.experiments
        ]

        max_score = max(scores)
        winners = [e for e, s in zip(self.experiments, scores) if abs(s - max_score) < 0.01]

        if len(winners) == 1:
            lines.append(
                f"- ✓ **Recommended to merge:** {winners[0].name}\n"
                f"  This experiment shows clear superiority across metrics.\n"
            )
        else:
            lines.append(
                f"- ⚠️  **Multiple top performers:** {', '.join(w.name for w in winners)}\n"
                f"  Consider running additional comparisons or manual inspection.\n"
            )

        # Check for significantly worse experiments
        baseline_pass = best_overall.pass_rate
        for exp in self.experiments:
            if exp != best_overall:
                if exp.pass_rate < baseline_pass * 0.9:  # More than 10% worse
                    lines.append(
                        f"- ✗ **Not recommended:** {exp.name}\n"
                        f"  Pass rate ({exp.pass_rate:.1%}) is significantly lower than best ({baseline_pass:.1%}).\n"
                    )

        # Write report
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))

        self.logger.info(f"✓ Markdown report saved to {output_path}")

    def generate_html(self, output_path: str, statistical_tests: Dict[str, Any] = None):
        """
        Generate HTML comparison report

        Args:
            output_path: Path to save HTML report
            statistical_tests: Statistical test results
        """
        self.logger.info(f"Generating HTML report: {output_path}")

        # Read markdown report
        md_path = Path(output_path).with_suffix('.md')
        if not md_path.exists():
            # Generate markdown first
            self.generate_markdown(str(md_path), statistical_tests)

        # Convert markdown to HTML (basic implementation)
        with open(md_path, 'r') as f:
            md_content = f.read()

        # Simple markdown to HTML conversion
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Experiment Comparison Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            color: #333;
        }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        h3 {{ color: #7f8c8d; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        code {{ background-color: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
        .best {{ color: #27ae60; font-weight: bold; }}
        .worst {{ color: #e74c3c; font-weight: bold; }}
    </style>
</head>
<body>
"""
        # Convert markdown headers
        for line in md_content.split('\n'):
            if line.startswith('# '):
                html_content += f'<h1>{line[2:]}</h1>\n'
            elif line.startswith('## '):
                html_content += f'<h2>{line[3:]}</h2>\n'
            elif line.startswith('### '):
                html_content += f'<h3>{line[4:]}</h3>\n'
            elif line.startswith('- '):
                html_content += f'<li>{line[2:]}</li>\n'
            elif line.startswith('| '):
                # Convert table
                if '---' in line:
                    continue
                cells = line.split('|')[1:-1]
                if cells:
                    html_content += '<tr>\n'
                    for cell in cells:
                        tag = 'th' if 'Experiment' in cell or 'Total' in cell else 'td'
                        html_content += f'<{tag}>{cell.strip()}</{tag}>\n'
                    html_content += '</tr>\n'
            elif line.strip():
                html_content += f'<p>{line}</p>\n'

        html_content += """
</body>
</html>
"""

        # Write HTML report
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write(html_content)

        self.logger.info(f"✓ HTML report saved to {output_path}")


class ExperimentComparator:
    """
    Compare experiments across worktrees

    Features:
    - Load experiment results from multiple worktrees
    - Compare quality metrics
    - Perform statistical significance tests
    - Generate comparison reports
    - Provide merge recommendations
    """

    def __init__(self, worktrees: List[str], results_dir: str = "data/experiments"):
        """
        Initialize experiment comparator

        Args:
            worktrees: List of worktree names or paths to compare
            results_dir: Directory containing experiment results
        """
        self.worktrees = worktrees
        self.results_dir = Path(results_dir)
        self.logger = get_logger()

        self.experiments = []
        self.statistical_tests = {}

        self.logger.info(f"Initialized comparator with {len(worktrees)} worktrees")

    def load_results(self) -> List[ExperimentMetrics]:
        """Load experiment results from worktrees"""
        self.logger.info("Loading experiment results...")

        for worktree in self.worktrees:
            # Try to find results file
            results_file = self.results_dir / worktree / "batch_summary.json"

            if not results_file.exists():
                self.logger.warning(f"Results file not found for {worktree}: {results_file}")
                continue

            with open(results_file, 'r') as f:
                data = json.load(f)

            # Extract metrics
            exp_metrics = ExperimentMetrics(
                name=worktree,
                worktree=worktree,
                metrics=data
            )

            self.experiments.append(exp_metrics)
            self.logger.info(f"✓ Loaded results from {worktree}: {exp_metrics.valid_samples}/{exp_metrics.total_samples} valid")

        if not self.experiments:
            raise ValueError("No experiment results loaded. Check worktree names and results directory.")

        return self.experiments

    def compare_metrics(self) -> Dict[str, Any]:
        """
        Compare metrics across experiments

        Returns:
            Dictionary with comparison results
        """
        self.logger.info("Comparing metrics across experiments...")

        comparison = {
            "pass_rate": {},
            "cross_document_ratio": {},
            "entity_coverage": {},
            "evidence_accuracy": {},
            "quality_score": {}
        }

        for metric_name in comparison.keys():
            values = {}
            for exp in self.experiments:
                if metric_name == "pass_rate":
                    values[exp.name] = exp.pass_rate
                elif metric_name == "cross_document_ratio":
                    values[exp.name] = exp.cross_document_ratio
                elif metric_name == "entity_coverage":
                    values[exp.name] = exp.entity_coverage_rate
                elif metric_name == "evidence_accuracy":
                    values[exp.name] = exp.evidence_accuracy_rate
                elif metric_name == "quality_score":
                    values[exp.name] = exp.avg_quality_score

            comparison[metric_name] = {
                "values": values,
                "best": max(values, key=values.get),
                "worst": min(values, key=values.get),
                "range": max(values.values()) - min(values.values())
            }

        return comparison

    def perform_statistical_tests(self) -> Dict[str, Any]:
        """
        Perform statistical significance tests

        Returns:
            Dictionary with test results
        """
        self.logger.info("Performing statistical significance tests...")

        tests = {}
        baseline = self.experiments[0]

        for exp in self.experiments[1:]:
            # Test pass rate difference
            test_name = f"{baseline.name}_vs_{exp.name}"
            tests[test_name] = StatisticalTest.proportion_test(
                p1=baseline.valid_samples,
                n1=baseline.total_samples,
                p2=exp.valid_samples,
                n2=exp.total_samples
            )

            self.logger.info(
                f"  {test_name}: significant={tests[test_name]['significant']}, "
                f"p={tests[test_name]['p_value']:.4f}"
            )

        self.statistical_tests = tests
        return tests

    def generate_reports(self, output_dir: str):
        """
        Generate comparison reports

        Args:
            output_dir: Directory to save reports
        """
        self.logger.info("Generating comparison reports...")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create report generator
        report = ComparisonReport(self.experiments)

        # Generate markdown report
        md_path = output_dir / "comparison_report.md"
        report.generate_markdown(str(md_path), self.statistical_tests)

        # Generate HTML report
        html_path = output_dir / "comparison_report.html"
        report.generate_html(str(html_path), self.statistical_tests)

        self.logger.info(f"✓ Reports generated in {output_dir}")

    def recommend_merge(self) -> Tuple[Optional[str], List[str]]:
        """
        Recommend experiments to merge

        Returns:
            Tuple of (recommended_experiment, list_of_reasons)
        """
        self.logger.info("Generating merge recommendations...")

        # Score each experiment
        scores = {}
        for exp in self.experiments:
            score = (
                exp.pass_rate * 0.4 +
                exp.cross_document_ratio * 0.2 +
                exp.entity_coverage_rate * 0.2 +
                exp.evidence_accuracy_rate * 0.2
            )
            scores[exp.name] = score

        # Find best
        best_name = max(scores, key=scores.get)
        best_exp = next(e for e in self.experiments if e.name == best_name)

        reasons = [
            f"Best overall score: {scores[best_name]:.3f}",
            f"Pass rate: {best_exp.pass_rate:.1%}",
            f"Cross-document ratio: {best_exp.cross_document_ratio:.1%}",
            f"Entity coverage: {best_exp.entity_coverage_rate:.1%}",
            f"Evidence accuracy: {best_exp.evidence_accuracy_rate:.1%}"
        ]

        # Check if there's a clear winner
        sorted_scores = sorted(scores.values(), reverse=True)
        if len(sorted_scores) > 1 and abs(sorted_scores[0] - sorted_scores[1]) < 0.01:
            self.logger.warning("Multiple experiments have similar scores, manual review recommended")
            return None, ["Multiple top performers with similar scores"]

        self.logger.info(f"✓ Recommended merge: {best_name}")
        return best_name, reasons


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Compare experiments across worktrees",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--worktrees",
        type=str,
        nargs='+',
        required=True,
        help="List of worktree names to compare"
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="data/experiments",
        help="Directory containing experiment results (default: data/experiments)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/comparisons",
        help="Directory to save comparison reports (default: data/comparisons)"
    )

    parser.add_argument(
        "--statistical-tests",
        action="store_true",
        help="Perform statistical significance tests"
    )

    parser.add_argument(
        "--recommend-merge",
        action="store_true",
        help="Print merge recommendations"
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
    logger.info("Experiment Comparison Tool Started")
    logger.info("=" * 60)

    # Create comparator
    comparator = ExperimentComparator(
        worktrees=args.worktrees,
        results_dir=args.results_dir
    )

    # Load results
    experiments = comparator.load_results()

    # Compare metrics
    comparison = comparator.compare_metrics()

    # Perform statistical tests if requested
    if args.statistical_tests:
        comparator.perform_statistical_tests()

    # Generate reports
    comparator.generate_reports(args.output_dir)

    # Print recommendations
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"Experiments Compared: {len(experiments)}")
    print("\nPass Rate:")
    for exp in sorted(experiments, key=lambda e: e.name):
        print(f"  {exp.name}: {exp.pass_rate:.1%}")

    if args.recommend_merge:
        recommended, reasons = comparator.recommend_merge()

        print("\n" + "=" * 60)
        print("MERGE RECOMMENDATION")
        print("=" * 60)

        if recommended:
            print(f"\n✓ Recommended: {recommended}")
            print("\nReasons:")
            for reason in reasons:
                print(f"  - {reason}")
        else:
            print("\n⚠️  No clear recommendation")
            print("  Multiple experiments have similar performance.")

    print(f"\nReports saved to: {args.output_dir}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
