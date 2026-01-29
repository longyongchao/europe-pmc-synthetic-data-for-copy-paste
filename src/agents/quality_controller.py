"""
Multi-Dimensional Quality Controller

Implements four-dimensional quality control for synthetic training samples:
1. Cross-document validation (≥2 pmcids)
2. Entity coverage check
3. Minimization verification
4. Evidence copy verification

Outputs pass/fail decision with detailed logging.

Usage:
    from src.agents.quality_controller import QualityController

    controller = QualityController()
    result = controller.validate_sample(
        question=question,
        context=context,
        supporting_facts=facts,
        answer=answer
    )

    if result.is_valid:
        # Accept sample
    else:
        # Reject or fix issues
"""

from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from src.agents.doc_retriever import RetrievedContext
from src.agents.fact_extractor import SupportingFact, MinimizationResult
from src.agents.answer_generator import SyntheticAnswer, VerificationResult


class ValidationStatus(Enum):
    """Validation status"""
    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"


@dataclass
class ValidationIssue:
    """A validation issue"""
    dimension: str  # Which validation failed
    severity: str  # "error", "warning", "info"
    message: str  # Description of the issue
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityMetrics:
    """Quality metrics for a sample"""
    # Dimension scores
    cross_doc_score: float  # 0.0 to 1.0
    entity_coverage_score: float  # 0.0 to 1.0
    minimization_score: float  # 0.0 to 1.0
    evidence_copy_score: float  # 0.0 to 1.0

    # Overall score
    overall_score: float  # Weighted average

    # Dimensions passed
    dimensions_passed: List[str]
    dimensions_failed: List[str]


@dataclass
class ValidationResult:
    """Result of quality validation"""
    is_valid: bool
    status: ValidationStatus

    # Metrics
    metrics: QualityMetrics

    # Issues
    issues: List[ValidationIssue]
    critical_issues: List[ValidationIssue]  # Issues that cause failure

    # Dimension results
    cross_doc_result: Dict[str, Any]
    entity_coverage_result: Dict[str, Any]
    minimization_result: Dict[str, Any]
    evidence_copy_result: Dict[str, Any]

    # Metadata
    validation_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def num_issues(self) -> int:
        """Total number of issues"""
        return len(self.issues)

    @property
    def num_critical_issues(self) -> int:
        """Number of critical issues"""
        return len(self.critical_issues)


class QualityController:
    """
    Multi-dimensional quality controller

    Features:
    - Cross-document validation (≥2 pmcids)
    - Entity coverage check
    - Minimization verification
    - Evidence copy verification
    - Pass/fail decision with detailed logging
    """

    def __init__(
        self,
        min_pmcids: int = 2,
        min_entity_coverage: float = 1.0,  # 100% coverage required
        min_evidence_match_rate: float = 0.95,  # 95% character match required
        minimization_required: bool = True
    ):
        """
        Initialize quality controller

        Args:
            min_pmcids: Minimum number of PMCIDs for cross-document validation
            min_entity_coverage: Minimum entity coverage rate (0.0 to 1.0)
            min_evidence_match_rate: Minimum evidence character match rate
            minimization_required: Whether minimization is required
        """
        self.min_pmcids = min_pmcids
        self.min_entity_coverage = min_entity_coverage
        self.min_evidence_match_rate = min_evidence_match_rate
        self.minimization_required = minimization_required

    def validate_sample(
        self,
        question: str,
        entities: List[str],
        context: RetrievedContext,
        supporting_facts: List[SupportingFact],
        answer: SyntheticAnswer,
        minimization_result: Optional[MinimizationResult] = None
    ) -> ValidationResult:
        """
        Validate a complete synthetic sample

        Args:
            question: Question text
            entities: List of entities in the question
            context: Retrieved document context
            supporting_facts: List of supporting facts
            answer: Generated answer
            minimization_result: Optional pre-computed minimization result

        Returns:
            ValidationResult object
        """
        issues = []
        critical_issues = []
        dimensions_passed = []
        dimensions_failed = []

        # Dimension 1: Cross-document validation
        cross_doc_result = self._validate_cross_document(
            question,
            context,
            supporting_facts
        )

        if cross_doc_result["passed"]:
            dimensions_passed.append("cross_document")
        else:
            dimensions_failed.append("cross_document")
            issue = ValidationIssue(
                dimension="cross_document",
                severity="error",
                message="Cross-document validation failed",
                details=cross_doc_result
            )
            issues.append(issue)
            critical_issues.append(issue)

        # Dimension 2: Entity coverage
        entity_coverage_result = self._validate_entity_coverage(
            entities,
            supporting_facts
        )

        if entity_coverage_result["passed"]:
            dimensions_passed.append("entity_coverage")
        else:
            dimensions_failed.append("entity_coverage")
            issue = ValidationIssue(
                dimension="entity_coverage",
                severity="error",
                message="Entity coverage validation failed",
                details=entity_coverage_result
            )
            issues.append(issue)
            critical_issues.append(issue)

        # Dimension 3: Minimization verification
        if minimization_result is None:
            minimization_result = self._validate_minimization(
                question,
                supporting_facts
            )

        minimization_dict = self._minimization_result_to_dict(minimization_result)

        if minimization_result.is_minimized or not self.minimization_required:
            dimensions_passed.append("minimization")
        else:
            dimensions_failed.append("minimization")
            issue = ValidationIssue(
                dimension="minimization",
                severity="error",
                message="Minimization validation failed",
                details=minimization_dict
            )
            issues.append(issue)
            critical_issues.append(issue)

        # Dimension 4: Evidence copy verification
        evidence_copy_result = self._validate_evidence_copy(
            answer,
            supporting_facts
        )

        if evidence_copy_result["passed"]:
            dimensions_passed.append("evidence_copy")
        else:
            dimensions_failed.append("evidence_copy")
            issue = ValidationIssue(
                dimension="evidence_copy",
                severity="error",
                message="Evidence copy verification failed",
                details=evidence_copy_result
            )
            issues.append(issue)
            critical_issues.append(issue)

        # Calculate scores
        metrics = self._calculate_metrics(
            cross_doc_result,
            entity_coverage_result,
            minimization_dict,
            evidence_copy_result,
            dimensions_passed,
            dimensions_failed
        )

        # Determine overall validity
        is_valid = len(critical_issues) == 0
        status = ValidationStatus.PASSED if is_valid else ValidationStatus.FAILED

        return ValidationResult(
            is_valid=is_valid,
            status=status,
            metrics=metrics,
            issues=issues,
            critical_issues=critical_issues,
            cross_doc_result=cross_doc_result,
            entity_coverage_result=entity_coverage_result,
            minimization_result=minimization_dict,
            evidence_copy_result=evidence_copy_result
        )

    def _validate_cross_document(
        self,
        question: str,
        context: RetrievedContext,
        supporting_facts: List[SupportingFact]
    ) -> Dict[str, Any]:
        """
        Validate cross-document requirement

        Checks:
        1. Question requires ≥2 documents
        2. Supporting facts span ≥2 PMCIDs
        3. Gold papers ≥2
        """
        # Count unique PMCIDs in supporting facts
        pmcids = set(f.pmcid for f in supporting_facts)
        num_pmcids = len(pmcids)

        # Check if question requires multiple docs
        requires_multiple = context.num_gold_papers >= self.min_pmcids

        # Check if supporting facts use multiple docs
        uses_multiple = num_pmcids >= self.min_pmcids

        passed = requires_multiple and uses_multiple

        return {
            "passed": passed,
            "num_pmcids_in_facts": num_pmcids,
            "min_required": self.min_pmcids,
            "pmcids": list(pmcids),
            "requires_multiple_docs": requires_multiple,
            "uses_multiple_docs": uses_multiple
        }

    def _validate_entity_coverage(
        self,
        entities: List[str],
        supporting_facts: List[SupportingFact]
    ) -> Dict[str, Any]:
        """
        Validate entity coverage

        Checks:
        1. All question entities appear in supporting facts
        2. Coverage rate meets threshold
        """
        # Get covered entities
        covered_entities = set()
        for fact in supporting_facts:
            covered_entities.update(fact.entities)

        # Find missing entities
        missing_entities = [
            e for e in entities
            if e not in covered_entities
        ]

        # Calculate coverage rate
        if entities:
            coverage_rate = len(covered_entities & set(entities)) / len(entities)
        else:
            coverage_rate = 0.0

        passed = coverage_rate >= self.min_entity_coverage

        return {
            "passed": passed,
            "question_entities": entities,
            "covered_entities": list(covered_entities),
            "missing_entities": missing_entities,
            "coverage_rate": coverage_rate,
            "min_required": self.min_entity_coverage
        }

    def _validate_minimization(
        self,
        question: str,
        supporting_facts: List[SupportingFact]
    ) -> MinimizationResult:
        """
        Validate minimization

        Uses SupportingFactExtractor to test if facts are minimal.
        """
        from src.agents.fact_extractor import SupportingFactExtractor

        extractor = SupportingFactExtractor()

        return extractor.validate_minimization(
            question,
            supporting_facts,
            use_llm=False
        )

    def _minimization_result_to_dict(self, result: MinimizationResult) -> Dict[str, Any]:
        """Convert MinimizationResult to dictionary"""
        return {
            "passed": result.is_minimized,
            "is_minimized": result.is_minimized,
            "num_removable": len(result.removed_sentences),
            "num_necessary": len(result.necessary_sentences),
            "total_facts": len(result.validation_details),
            "validation_details": result.validation_details
        }

    def _validate_evidence_copy(
        self,
        answer: SyntheticAnswer,
        supporting_facts: List[SupportingFact]
    ) -> Dict[str, Any]:
        """
        Validate evidence copy verification

        Checks:
        1. All <|EVIDENCE|> text is verbatim from facts
        2. Character match rate meets threshold
        """
        from src.agents.answer_generator import AnswerGenerator

        generator = AnswerGenerator()
        verification = generator.verify_evidence_copy(answer, supporting_facts)

        passed = (
            verification.is_verified and
            verification.char_match_rate >= self.min_evidence_match_rate
        )

        return {
            "passed": passed,
            "is_verified": verification.is_verified,
            "total_evidences": verification.total_evidences,
            "verified_evidences": verification.verified_evidences,
            "char_match_rate": verification.char_match_rate,
            "min_required": self.min_evidence_match_rate,
            "failed_evidences": verification.failed_evidences
        }

    def _calculate_metrics(
        self,
        cross_doc_result: Dict,
        entity_coverage_result: Dict,
        minimization_result: Dict,
        evidence_copy_result: Dict,
        dimensions_passed: List[str],
        dimensions_failed: List[str]
    ) -> QualityMetrics:
        """Calculate quality metrics"""
        # Calculate individual scores
        cross_doc_score = 1.0 if cross_doc_result["passed"] else 0.0

        entity_coverage_score = entity_coverage_result.get("coverage_rate", 0.0)

        if minimization_result.get("is_minimized", False):
            minimization_score = 1.0
        else:
            # Partial score based on how many are necessary
            total = minimization_result.get("total_facts", 1)
            necessary = minimization_result.get("num_necessary", total)
            minimization_score = necessary / total if total > 0 else 0.0

        evidence_copy_score = evidence_copy_result.get("char_match_rate", 0.0)

        # Overall score (weighted average)
        # Give more weight to cross-document and evidence copy
        weights = {
            "cross_doc": 0.3,
            "entity_coverage": 0.2,
            "minimization": 0.2,
            "evidence_copy": 0.3
        }

        overall_score = (
            cross_doc_score * weights["cross_doc"] +
            entity_coverage_score * weights["entity_coverage"] +
            minimization_score * weights["minimization"] +
            evidence_copy_score * weights["evidence_copy"]
        )

        return QualityMetrics(
            cross_doc_score=cross_doc_score,
            entity_coverage_score=entity_coverage_score,
            minimization_score=minimization_score,
            evidence_copy_score=evidence_copy_score,
            overall_score=overall_score,
            dimensions_passed=dimensions_passed,
            dimensions_failed=dimensions_failed
        )

    def export_validation_report(
        self,
        result: ValidationResult,
        output_path: str
    ) -> None:
        """Export validation report to JSON"""
        import json
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        report = {
            "is_valid": result.is_valid,
            "status": result.status.value,
            "metrics": {
                "cross_doc_score": result.metrics.cross_doc_score,
                "entity_coverage_score": result.metrics.entity_coverage_score,
                "minimization_score": result.metrics.minimization_score,
                "evidence_copy_score": result.metrics.evidence_copy_score,
                "overall_score": result.metrics.overall_score,
                "dimensions_passed": result.metrics.dimensions_passed,
                "dimensions_failed": result.metrics.dimensions_failed
            },
            "issues": [
                {
                    "dimension": issue.dimension,
                    "severity": issue.severity,
                    "message": issue.message,
                    "details": issue.details
                }
                for issue in result.issues
            ],
            "dimension_results": {
                "cross_document": result.cross_doc_result,
                "entity_coverage": result.entity_coverage_result,
                "minimization": result.minimization_result,
                "evidence_copy": result.evidence_copy_result
            },
            "validation_timestamp": result.validation_timestamp
        }

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"✓ Validation report exported to {output_path}")


if __name__ == "__main__":
    # Test the quality controller
    from src.agents.doc_retriever import DocumentRetriever
    from src.agents.fact_extractor import SupportingFactExtractor, SupportingFact
    from src.agents.answer_generator import AnswerGenerator, SyntheticAnswer
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    print("🔧 Building knowledge graph...")
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Retrieve context
    print("📚 Retrieving documents...")
    retriever = DocumentRetriever(kg_builder=kg_builder)

    question = "How do BRCA1 and TP53 differ in their roles in breast cancer?"
    entities = ["BRCA1", "TP53", "breast cancer"]

    context = retriever.retrieve_context(
        question=question,
        entities=entities,
        num_gold_min=2,
        num_gold_max=3,
        num_noise=2
    )

    # Extract supporting facts
    print("🔍 Extracting supporting facts...")
    extractor = SupportingFactExtractor()
    facts = extractor.extract_supporting_facts(
        question=question,
        entities=entities,
        gold_documents=context.gold_documents
    )

    # Generate answer
    print("✍️  Generating answer...")
    answer_gen = AnswerGenerator()
    answer = answer_gen.generate_answer(question, facts)

    # Validate
    print("✅ Validating quality...")
    controller = QualityController()

    result = controller.validate_sample(
        question=question,
        entities=entities,
        context=context,
        supporting_facts=facts,
        answer=answer
    )

    print(f"\n{'='*60}")
    print("Quality Validation Results:")
    print('='*60)
    print(f"Status: {result.status.value.upper()}")
    print(f"Valid: {result.is_valid}")
    print(f"\nMetrics:")
    print(f"  Cross-Document Score: {result.metrics.cross_doc_score:.2f}")
    print(f"  Entity Coverage Score: {result.metrics.entity_coverage_score:.2f}")
    print(f"  Minimization Score: {result.metrics.minimization_score:.2f}")
    print(f"  Evidence Copy Score: {result.metrics.evidence_copy_score:.2f}")
    print(f"  Overall Score: {result.metrics.overall_score:.2f}")

    print(f"\nDimensions Passed: {result.metrics.dimensions_passed}")
    print(f"Dimensions Failed: {result.metrics.dimensions_failed}")

    if result.issues:
        print(f"\nIssues ({len(result.issues)}):")
        for issue in result.issues:
            print(f"  [{issue.severity.upper()}] {issue.dimension}: {issue.message}")

    # Export
    controller.export_validation_report(result, "data/interim/validation_report.json")
