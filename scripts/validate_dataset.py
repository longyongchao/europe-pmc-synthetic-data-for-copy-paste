#!/usr/bin/env python3
"""
Dataset Validation Script for CopyPaste Training Data

Validates synthesized dataset for:
- Schema compliance
- Data format consistency
- Quality metrics computation
- Validation report generation

Usage:
    python scripts/validate_dataset.py \
        --input data/copypaste_training_dataset.json \
        --output validation_report.json \
        --detailed
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime
from collections import Counter

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import get_logger, configure_logging
from src.data.dataset_exporter import DatasetValidator


class ValidationReport:
    """
    Comprehensive validation report generator

    Features:
    - Schema validation results
    - Quality metrics computation
    - Error aggregation and reporting
    - HTML/Markdown report generation
    """

    def __init__(self):
        """Initialize validation report"""
        self.errors = []
        self.warnings = []
        self.stats = {}
        self.quality_metrics = {}

    def add_error(self, category: str, message: str, sample_id: str = None):
        """Add an error to the report"""
        error = {
            "category": category,
            "message": message,
            "sample_id": sample_id,
            "severity": "error"
        }
        self.errors.append(error)

    def add_warning(self, category: str, message: str, sample_id: str = None):
        """Add a warning to the report"""
        warning = {
            "category": category,
            "message": message,
            "sample_id": sample_id,
            "severity": "warning"
        }
        self.warnings.append(warning)

    def compute_summary(self) -> Dict[str, Any]:
        """Compute validation summary"""
        total_errors = len(self.errors)
        total_warnings = len(self.warnings)

        # Group errors by category
        error_categories = Counter(e["category"] for e in self.errors)
        warning_categories = Counter(w["category"] for w in self.warnings)

        # Group errors by sample
        errors_by_sample = Counter(e["sample_id"] for e in self.errors if e["sample_id"])
        warnings_by_sample = Counter(w["sample_id"] for w in self.warnings if w["sample_id"])

        return {
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "error_categories": dict(error_categories),
            "warning_categories": dict(warning_categories),
            "samples_with_errors": len(errors_by_sample),
            "samples_with_warnings": len(warnings_by_sample),
            "is_valid": total_errors == 0
        }

    def generate_report(self) -> Dict[str, Any]:
        """Generate complete validation report"""
        return {
            "validation_timestamp": datetime.now().isoformat(),
            "summary": self.compute_summary(),
            "errors": self.errors[:100],  # Limit to first 100 errors
            "warnings": self.warnings[:100],  # Limit to first 100 warnings
            "truncated_errors": max(0, len(self.errors) - 100),
            "truncated_warnings": max(0, len(self.warnings) - 100),
            "statistics": self.stats,
            "quality_metrics": self.quality_metrics
        }


class DatasetQualityAnalyzer:
    """
    Analyze quality metrics for dataset

    Features:
    - Cross-document ratio
    - Entity coverage rate
    - Evidence copy accuracy
    - Question type distribution
    - Sample quality distribution
    """

    def __init__(self):
        """Initialize quality analyzer"""
        self.logger = get_logger()

    def analyze(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze dataset quality metrics

        Args:
            dataset: Dataset dictionary

        Returns:
            Dictionary of quality metrics
        """
        self.logger.info("Analyzing dataset quality metrics...")

        samples = dataset.get("samples", [])
        if not samples:
            return {"error": "No samples found in dataset"}

        metrics = {}

        # 1. Cross-document ratio
        cross_doc_count = 0
        for sample in samples:
            facts = sample.get("supporting_facts", [])
            pmcids = set(f.get("pmcid") for f in facts)
            if len(pmcids) >= 2:
                cross_doc_count += 1

        metrics["cross_document_ratio"] = cross_doc_count / len(samples) if samples else 0

        # 2. Entity coverage analysis
        entity_coverage_stats = self._analyze_entity_coverage(samples)
        metrics["entity_coverage"] = entity_coverage_stats

        # 3. Question type distribution
        question_types = Counter(s.get("question_type", "unknown") for s in samples)
        metrics["question_type_distribution"] = dict(question_types)

        # 4. Quality score distribution
        quality_scores = [s.get("quality_score", 0.0) for s in samples if s.get("quality_score") is not None]
        if quality_scores:
            metrics["quality_score_stats"] = {
                "min": min(quality_scores),
                "max": max(quality_scores),
                "mean": sum(quality_scores) / len(quality_scores),
                "median": sorted(quality_scores)[len(quality_scores) // 2]
            }

        # 5. Facts per sample distribution
        facts_counts = [len(s.get("supporting_facts", [])) for s in samples]
        if facts_counts:
            metrics["facts_per_sample_stats"] = {
                "min": min(facts_counts),
                "max": max(facts_counts),
                "mean": sum(facts_counts) / len(facts_counts)
            }

        # 6. Document usage
        all_pmcids = set()
        for sample in samples:
            context = sample.get("context", {})
            gold_papers = context.get("gold_papers", [])
            all_pmcids.update(gold_papers)

        metrics["unique_documents"] = len(all_pmcids)

        # 7. Evidence format validation
        evidence_format_stats = self._analyze_evidence_format(samples)
        metrics["evidence_format"] = evidence_format_stats

        self.logger.info(
            f"Quality analysis complete: {metrics.get('cross_document_ratio', 0):.1%} cross-doc"
        )

        return metrics

    def _analyze_entity_coverage(self, samples: List[Dict]) -> Dict[str, Any]:
        """Analyze entity coverage across samples"""
        total_entities = 0
        covered_entities = 0

        for sample in samples:
            entities = sample.get("entities", [])
            facts = sample.get("supporting_facts", [])

            total_entities += len(entities)

            # Check which entities appear in facts
            entity_texts = set(e.get("text", "") for e in entities)
            for fact in facts:
                fact_entities = fact.get("entities", [])
                for entity in entity_texts:
                    if entity in fact_entities:
                        covered_entities += 1
                        break

        coverage_rate = covered_entities / total_entities if total_entities > 0 else 0

        return {
            "total_entities": total_entities,
            "covered_entities": covered_entities,
            "coverage_rate": coverage_rate
        }

    def _analyze_evidence_format(self, samples: List[Dict]) -> Dict[str, Any]:
        """Analyze evidence tag format compliance"""
        total_evidences = 0
        valid_evidences = 0

        for sample in samples:
            answer = sample.get("synthetic_answer", {})
            reasoning = answer.get("reasoning", "")

            # Count evidence tags - match both <|EVIDENCE|>text<|/EVIDENCE|> and <|EVIDENCE|>text</|EVIDENCE|>
            import re
            # Try the primary pattern first: <|EVIDENCE|>text</|EVIDENCE|>
            evidences = re.findall(r'<\|EVIDENCE\|>(.*?)</\|EVIDENCE\|>', reasoning, re.DOTALL)
            # If no matches, try alternate pattern: <|EVIDENCE|>text<|/EVIDENCE|>
            if not evidences:
                evidences = re.findall(r'<\|EVIDENCE\|>(.*?)<\|/EVIDENCE\|>', reasoning, re.DOTALL)
            total_evidences += len(evidences)

            # Check if evidences are in supporting facts
            facts = sample.get("supporting_facts", [])
            fact_texts = [f.get("text", "") for f in facts]

            for evidence in evidences:
                if any(evidence.strip() in fact_text for fact_text in fact_texts):
                    valid_evidences += 1

        return {
            "total_evidences": total_evidences,
            "valid_evidences": valid_evidences,
            "evidence_accuracy_rate": valid_evidences / total_evidences if total_evidences > 0 else 0
        }


class ExtendedDatasetValidator:
    """
    Extended dataset validator with detailed reporting

    Features:
    - Schema validation
    - Quality metrics computation
    - Detailed error reporting
    - Report generation
    """

    def __init__(self, strict: bool = False):
        """
        Initialize extended validator

        Args:
            strict: Whether to use strict validation (warnings become errors)
        """
        self.strict = strict
        self.logger = get_logger()
        self.base_validator = DatasetValidator()

    def validate_dataset(
        self,
        dataset_path: str,
        output_path: str = None
    ) -> Tuple[bool, ValidationReport]:
        """
        Validate dataset and generate report

        Args:
            dataset_path: Path to dataset JSON file
            output_path: Optional path to save validation report

        Returns:
            Tuple of (is_valid, ValidationReport)
        """
        self.logger.info(f"Starting dataset validation: {dataset_path}")

        report = ValidationReport()

        # Step 1: Load dataset
        try:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
        except FileNotFoundError:
            report.add_error("file", f"File not found: {dataset_path}")
            return False, report
        except json.JSONDecodeError as e:
            report.add_error("format", f"Invalid JSON format: {e}")
            return False, report

        # Step 2: Validate dataset structure
        self._validate_structure(dataset, report)

        # Step 3: Validate samples
        samples = dataset.get("samples", [])
        for i, sample in enumerate(samples):
            self._validate_sample(sample, i, report)

        # Step 4: Compute quality metrics
        analyzer = DatasetQualityAnalyzer()
        quality_metrics = analyzer.analyze(dataset)
        report.quality_metrics = quality_metrics

        # Step 5: Generate report statistics
        report.stats = {
            "total_samples": len(samples),
            "validation_timestamp": datetime.now().isoformat()
        }

        # Step 6: Save report if output path provided
        if output_path:
            self._save_report(report, output_path)

        # Compute summary
        summary = report.compute_summary()

        self.logger.info(
            f"Validation complete: {summary['total_errors']} errors, "
            f"{summary['total_warnings']} warnings, "
            f"{'VALID' if summary['is_valid'] else 'INVALID'}"
        )

        return summary["is_valid"], report

    def _validate_structure(self, dataset: Dict, report: ValidationReport):
        """Validate dataset structure"""
        # Check required top-level fields
        required_fields = ["dataset_info", "samples"]
        for field in required_fields:
            if field not in dataset:
                report.add_error("structure", f"Missing required field: {field}")

        # Validate dataset_info
        if "dataset_info" in dataset:
            info = dataset["dataset_info"]
            if "num_samples" not in info:
                report.add_error("structure", "dataset_info missing 'num_samples'")

            # Check consistency
            if "num_samples" in info and "samples" in dataset:
                if info["num_samples"] != len(dataset["samples"]):
                    report.add_error(
                        "consistency",
                        f"Sample count mismatch: dataset_info says {info['num_samples']}, "
                        f"but found {len(dataset['samples'])} samples"
                    )

    def _validate_sample(self, sample: Dict, index: int, report: ValidationReport):
        """Validate individual sample"""
        sample_id = sample.get("id", sample.get("sample_id", f"sample_{index:04d}"))

        # Check required fields
        required_fields = ["question", "context", "supporting_facts", "synthetic_answer"]
        for field in required_fields:
            if field not in sample:
                report.add_error("sample", f"Missing field: {field}", sample_id)

        # Validate question
        if "question" in sample:
            question = sample["question"]
            if not isinstance(question, str):
                report.add_error("sample", f"Question must be string, got {type(question).__name__}", sample_id)
            elif len(question.strip()) == 0:
                report.add_warning("sample", "Question is empty", sample_id)

        # Validate context
        if "context" in sample:
            context = sample["context"]
            if not isinstance(context, dict):
                report.add_error("sample", f"Context must be dict, got {type(context).__name__}", sample_id)
            else:
                # Check gold_papers
                gold_papers = context.get("gold_papers", [])
                if not isinstance(gold_papers, list):
                    report.add_error("sample", "gold_papers must be a list", sample_id)
                elif len(gold_papers) == 0:
                    report.add_warning("sample", "No gold papers specified", sample_id)

                # Check noise_papers
                noise_papers = context.get("noise_papers", [])
                if not isinstance(noise_papers, list):
                    report.add_error("sample", "noise_papers must be a list", sample_id)

        # Validate supporting_facts
        if "supporting_facts" in sample:
            facts = sample["supporting_facts"]
            if not isinstance(facts, list):
                report.add_error("sample", f"supporting_facts must be list, got {type(facts).__name__}", sample_id)
            else:
                for j, fact in enumerate(facts):
                    if not isinstance(fact, dict):
                        report.add_error("sample", f"Fact {j} must be dict", sample_id)
                        continue

                    # Check required fact fields
                    if "pmcid" not in fact:
                        report.add_error("sample", f"Fact {j} missing pmcid", sample_id)
                    if "text" not in fact:
                        report.add_error("sample", f"Fact {j} missing text", sample_id)

                    # Validate pmcid format
                    if "pmcid" in fact:
                        pmcid = fact["pmcid"]
                        if not isinstance(pmcid, str) or not pmcid.startswith("PMC"):
                            report.add_warning("sample", f"Fact {j} has invalid pmcid format: {pmcid}", sample_id)

        # Validate synthetic_answer
        if "synthetic_answer" in sample:
            answer = sample["synthetic_answer"]
            if not isinstance(answer, dict):
                report.add_error("sample", f"synthetic_answer must be dict, got {type(answer).__name__}", sample_id)
            else:
                # Check reasoning
                reasoning = answer.get("reasoning", "")
                if not isinstance(reasoning, str):
                    report.add_error("sample", "reasoning must be string", sample_id)
                elif "<|think|>" not in reasoning:
                    report.add_error("sample", "reasoning missing <|think|> tag", sample_id)
                elif "</|think|>" not in reasoning:
                    report.add_error("sample", "reasoning missing </|think|> tag", sample_id)

                # Check final_answer
                final_answer = answer.get("final_answer", "")
                if not isinstance(final_answer, str):
                    report.add_error("sample", "final_answer must be string", sample_id)
                elif "<|answer|>" not in final_answer:
                    report.add_error("sample", "final_answer missing <|answer|> tag", sample_id)
                elif "</|answer|>" not in final_answer:
                    report.add_error("sample", "final_answer missing </|answer|> tag", sample_id)

                # Check evidence tags
                import re
                evidences = re.findall(r'<\|EVIDENCE\|>.*?<\|/EVIDENCE\|>', reasoning, re.DOTALL)
                if not evidences:
                    report.add_warning("sample", "No evidence tags found in reasoning", sample_id)

        # Validate quality_score if present
        if "quality_score" in sample:
            score = sample["quality_score"]
            if not isinstance(score, (int, float)):
                report.add_error("sample", f"quality_score must be numeric, got {type(score).__name__}", sample_id)
            elif not (0.0 <= score <= 1.0):
                report.add_error("sample", f"quality_score {score} out of range [0, 1]", sample_id)

        # Validate is_valid
        if "is_valid" in sample:
            is_valid = sample["is_valid"]
            if not isinstance(is_valid, bool):
                report.add_error("sample", f"is_valid must be boolean, got {type(is_valid).__name__}", sample_id)

    def _save_report(self, report: ValidationReport, output_path: str):
        """Save validation report to file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate complete report
        report_data = report.generate_report()

        # Write to file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Validation report saved to {output_path}")

        # Also generate markdown report
        md_path = output_path.with_suffix('.md')
        self._generate_markdown_report(report, md_path)

    def _generate_markdown_report(self, report: ValidationReport, output_path: Path):
        """Generate human-readable markdown report"""
        summary = report.compute_summary()

        lines = [
            "# Dataset Validation Report\n",
            f"**Generated:** {report.generate_report()['validation_timestamp']}\n",
            "## Summary\n",
            f"- **Status:** {'✅ VALID' if summary['is_valid'] else '❌ INVALID'}",
            f"- **Total Errors:** {summary['total_errors']}",
            f"- **Total Warnings:** {summary['total_warnings']}",
            f"- **Samples with Errors:** {summary['samples_with_errors']}",
            f"- **Samples with Warnings:** {summary['samples_with_warnings']}\n",
            "## Error Categories\n"
        ]

        # Error categories
        if summary['error_categories']:
            for category, count in sorted(summary['error_categories'].items()):
                lines.append(f"- **{category}:** {count}")
        else:
            lines.append("*No errors*\n")

        lines.append("\n## Warning Categories\n")
        if summary['warning_categories']:
            for category, count in sorted(summary['warning_categories'].items()):
                lines.append(f"- **{category}:** {count}")
        else:
            lines.append("*No warnings*\n")

        # Quality metrics
        if report.quality_metrics:
            lines.append("\n## Quality Metrics\n")
            metrics = report.quality_metrics

            if "cross_document_ratio" in metrics:
                ratio = metrics["cross_document_ratio"]
                lines.append(f"- **Cross-Document Ratio:** {ratio:.1%}")

            if "entity_coverage" in metrics:
                coverage = metrics["entity_coverage"]
                lines.append(f"- **Entity Coverage:** {coverage.get('coverage_rate', 0):.1%}")

            if "question_type_distribution" in metrics:
                lines.append("\n### Question Type Distribution\n")
                for qtype, count in sorted(metrics["question_type_distribution"].items()):
                    lines.append(f"- {qtype}: {count}")

            if "quality_score_stats" in metrics:
                stats = metrics["quality_score_stats"]
                lines.append("\n### Quality Score Statistics\n")
                lines.append(f"- Min: {stats['min']:.3f}")
                lines.append(f"- Max: {stats['max']:.3f}")
                lines.append(f"- Mean: {stats['mean']:.3f}")
                lines.append(f"- Median: {stats['median']:.3f}")

        # Error details (first 20)
        if report.errors:
            lines.append(f"\n## Errors (showing first {min(20, len(report.errors))})\n")
            for i, error in enumerate(report.errors[:20]):
                sample_info = f"[{error['sample_id']}]" if error['sample_id'] else ""
                lines.append(f"{i+1}. **{error['category']}** {sample_info}")
                lines.append(f"   {error['message']}")

        # Warning details (first 20)
        if report.warnings:
            lines.append(f"\n## Warnings (showing first {min(20, len(report.warnings))})\n")
            for i, warning in enumerate(report.warnings[:20]):
                sample_info = f"[{warning['sample_id']}]" if warning['sample_id'] else ""
                lines.append(f"{i+1}. **{warning['category']}** {sample_info}")
                lines.append(f"   {warning['message']}")

        # Write markdown file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        self.logger.info(f"Markdown report saved to {output_path}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Validate CopyPaste training dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input dataset JSON file"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="validation_report.json",
        help="Path to output validation report JSON (default: validation_report.json)"
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use strict validation (treat warnings as errors)"
    )

    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show detailed validation output"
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
    logger.info("Dataset Validation Started")
    logger.info("=" * 60)

    # Create validator
    validator = ExtendedDatasetValidator(strict=args.strict)

    # Validate dataset
    is_valid, report = validator.validate_dataset(
        dataset_path=args.input,
        output_path=args.output
    )

    # Print summary
    summary = report.compute_summary()

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Status: {'✅ VALID' if is_valid else '❌ INVALID'}")
    print(f"Total Errors: {summary['total_errors']}")
    print(f"Total Warnings: {summary['total_warnings']}")
    print(f"Samples with Errors: {summary['samples_with_errors']}")
    print(f"Samples with Warnings: {summary['samples_with_warnings']}")

    # Print error categories
    if summary['error_categories']:
        print("\nError Breakdown:")
        for category, count in sorted(summary['error_categories'].items()):
            print(f"  - {category}: {count}")

    # Print warning categories
    if summary['warning_categories']:
        print("\nWarning Breakdown:")
        for category, count in sorted(summary['warning_categories'].items()):
            print(f"  - {category}: {count}")

    # Print quality metrics
    if report.quality_metrics:
        print("\nQuality Metrics:")
        metrics = report.quality_metrics

        if "cross_document_ratio" in metrics:
            print(f"  Cross-Document Ratio: {metrics['cross_document_ratio']:.1%}")

        if "entity_coverage" in metrics:
            coverage = metrics["entity_coverage"]
            print(f"  Entity Coverage Rate: {coverage.get('coverage_rate', 0):.1%}")

        if "quality_score_stats" in metrics:
            stats = metrics["quality_score_stats"]
            print(f"  Quality Score: mean={stats['mean']:.3f}, min={stats['min']:.3f}, max={stats['max']:.3f}")

    # Print report location
    print(f"\nFull report saved to: {args.output_path}")
    print(f"Markdown report saved to: {Path(args.output).with_suffix('.md')}")

    print("=" * 60)

    # Exit with appropriate code
    return 0 if is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
