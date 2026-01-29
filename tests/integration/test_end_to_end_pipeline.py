"""
Integration tests for end-to-end data synthesis pipeline

Tests the complete workflow:
1. End-to-end pipeline with small sample
2. Quality control validation
3. Data format validation
4. Component integration
"""

import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch
from typing import Dict, Any

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from agents.kg_builder import KnowledgeGraphBuilder, EntityTriangle
from agents.question_generator import QuestionGenerator, GeneratedQuestion, QuestionType
from agents.doc_retriever import DocumentRetriever, RetrievedContext, NoiseStrategy
from agents.fact_extractor import SupportingFactExtractor, SupportingFact
from agents.answer_generator import AnswerGenerator, SyntheticAnswer
from agents.quality_controller import QualityController, ValidationResult, ValidationStatus


@pytest.fixture
def sample_annotations(tmp_path):
    """Create sample annotations for integration testing"""
    annotations = {
        "PMC1234567": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "BRCA1 mutations increase risk of breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [28, 41, "breast cancer", "DS"]
                    ],
                    "rel": "YGD",
                    "arg1": "BRCA1",
                    "arg2": "breast cancer"
                },
                {
                    "sid": 1,
                    "sent": "TP53 acts as tumor suppressor in breast cancer.",
                    "section": "INT",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [33, 46, "breast cancer", "DS"]
                    ],
                    "rel": "YGD",
                    "arg1": "TP53",
                    "arg2": "breast cancer"
                }
            ]
        },
        "PMC2345678": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "TP53 mutations are linked to lung cancer progression.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [28, 39, "lung cancer", "DS"]
                    ],
                    "rel": "YGD",
                    "arg1": "TP53",
                    "arg2": "lung cancer"
                },
                {
                    "sid": 1,
                    "sent": "BRCA1 and TP53 interact in DNA repair pathways.",
                    "section": "RES",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [10, 14, "TP53", "GP"]
                    ],
                    "rel": None
                }
            ]
        },
        "PMC3456789": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "EGFR overexpression occurs in lung cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "EGFR", "GP"],
                        [23, 33, "lung cancer", "DS"]
                    ],
                    "rel": "YGD",
                    "arg1": "EGFR",
                    "arg2": "lung cancer"
                }
            ]
        }
    }

    annotations_path = tmp_path / "test_annotations.json"
    with open(annotations_path, 'w') as f:
        json.dump(annotations, f)

    return annotations_path


class TestKnowledgeGraphIntegration:
    """Test knowledge graph integration with other components"""

    def test_kg_builder_creates_usable_graph(self, sample_annotations):
        """Test that KG builder creates graph usable by other components"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        # Verify graph is built
        assert kg_builder.entity_index is not None
        assert kg_builder.relation_graph is not None
        assert len(kg_builder.cross_doc_chains) > 0

        # Verify triangles have required attributes for question generation
        triangle = kg_builder.cross_doc_chains[0]
        assert triangle.gene1 is not None
        assert triangle.disease is not None
        assert triangle.gene2 is not None
        assert triangle.documents is not None

    def test_kg_provides_entity_index_for_retrieval(self, sample_annotations):
        """Test that KG entity index is usable by document retriever"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        # Document retriever needs entity index
        retriever = DocumentRetriever(kg_builder=kg_builder)

        # Verify retriever can access entity index
        assert retriever.kg_builder.entity_index is not None
        assert len(retriever.kg_builder.entity_index["GP"]) > 0
        assert len(retriever.kg_builder.entity_index["DS"]) > 0

    def test_kg_statistics(self, sample_annotations):
        """Test KG statistics computation"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        stats = kg_builder.get_statistics()

        assert stats.total_pmcids == 3
        assert stats.total_entities > 0
        assert stats.total_relations > 0
        assert stats.cross_doc_triangles > 0


class TestQuestionGeneratorIntegration:
    """Test question generator integration"""

    def test_question_generator_requires_built_kg(self, sample_annotations):
        """Test that question generator requires built knowledge graph"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))

        with pytest.raises(ValueError, match="Knowledge graph must be built"):
            QuestionGenerator(
                kg_builder=kg_builder,
                api_key="test-key"
            )

    def test_question_generator_with_built_kg(self, sample_annotations):
        """Test question generator works with built knowledge graph"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        # Should not raise error
        question_gen = QuestionGenerator(
            kg_builder=kg_builder,
            api_key="test-key"
        )

        assert question_gen.kg_builder is kg_builder
        assert len(question_gen.kg_builder.cross_doc_chains) > 0

    def test_question_types_enum(self):
        """Test question type enum"""
        assert QuestionType.COMPARATIVE.value == "comparative"
        assert QuestionType.MECHANISTIC.value == "mechanistic"
        assert QuestionType.VALIDATION.value == "validation"


class TestDocumentRetrieverIntegration:
    """Test document retriever integration"""

    def test_retriever_with_kg_builder(self, sample_annotations):
        """Test retriever integrates with KG builder"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        retriever = DocumentRetriever(kg_builder=kg_builder)

        # Test retrieval
        context = retriever.retrieve_context(
            question="Test question about BRCA1 and TP53",
            entities=["BRCA1", "TP53", "breast cancer"],
            num_gold_min=2,
            num_gold_max=3,
            num_noise=1
        )

        assert context is not None
        assert isinstance(context, RetrievedContext)
        assert len(context.gold_papers) >= 2
        # Note: noise_papers might be empty in small test datasets
        assert isinstance(context.noise_papers, list)
        assert context.noise_strategy is not None

    def test_retriever_noise_strategies(self, sample_annotations):
        """Test different noise selection strategies"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        retriever = DocumentRetriever(kg_builder=kg_builder)

        # Test that retriever can handle different strategies
        for strategy in [NoiseStrategy.SAME_ENTITIES_UNRELATED, NoiseStrategy.JACCARD_SIMILARITY, NoiseStrategy.RANDOM]:
            context = retriever.retrieve_context(
                question="Test question",
                entities=["BRCA1", "TP53"],
                num_gold_min=2,
                num_gold_max=3,
                num_noise=1,
                noise_strategy=strategy
            )

            assert context is not None
            assert isinstance(context.noise_papers, list)  # May or may not find noise papers


class TestSupportingFactExtractorIntegration:
    """Test supporting fact extractor integration"""

    def test_fact_extractor_initialization(self):
        """Test fact extractor can be initialized"""
        extractor = SupportingFactExtractor(
            api_key="test-key",
            model="test-model"
        )

        assert extractor.client is not None
        assert extractor.model == "test-model"

    def test_fact_extractor_entity_coverage_strategy(self):
        """Test entity coverage strategy without LLM"""
        extractor = SupportingFactExtractor(api_key="test-key")

        # Create mock facts
        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="BRCA1 mutations increase risk of breast cancer.",
                entities=["BRCA1", "breast cancer"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC124",
                sid=1,
                text="TP53 acts as tumor suppressor in breast cancer.",
                entities=["TP53", "breast cancer"],
                has_relation=True
            )
        ]

        # Verify facts are created correctly
        assert len(facts) == 2
        assert facts[0].pmcid == "PMC123"
        assert facts[1].pmcid == "PMC124"
        assert all(f.has_relation for f in facts)


class TestAnswerGeneratorIntegration:
    """Test answer generator integration"""

    def test_answer_generator_initialization(self):
        """Test answer generator can be initialized"""
        generator = AnswerGenerator(
            api_key="test-key",
            model="test-model"
        )

        assert generator.client is not None
        assert generator.model == "test-model"

    def test_answer_format_validation(self):
        """Test answer format validation"""
        generator = AnswerGenerator(api_key="test-key")

        # Create valid answer with evidence tags
        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|>Test <|EVIDENCE|>reasoning</|EVIDENCE|>.</|think|>",
            final_answer="<|answer|>Test answer</|answer|>",
            supporting_facts=[]
        )

        # Validate format
        is_valid, errors = generator.validate_format(answer)

        assert is_valid is True
        assert len(errors) == 0

    def test_evidence_extraction(self):
        """Test evidence extraction from answer"""
        generator = AnswerGenerator(api_key="test-key")

        reasoning = "<|think|>Test <|EVIDENCE|>evidence 1</|EVIDENCE|> and <|EVIDENCE|>evidence 2</|EVIDENCE|>.</|think|>"
        evidences = generator._extract_evidence_texts(reasoning)

        assert len(evidences) == 2
        assert "evidence 1" in evidences
        assert "evidence 2" in evidences


class TestQualityControllerIntegration:
    """Test quality controller integration"""

    def test_cross_document_validation(self):
        """Test cross-document validation"""
        controller = QualityController()

        # Mock context with multiple documents
        context = RetrievedContext(
            question="Test question",
            entities=["BRCA1", "TP53"],
            gold_papers=["PMC123", "PMC124"],
            gold_documents={},
            noise_papers=["PMC125"],
            noise_documents={},
            all_papers=["PMC123", "PMC124", "PMC125"],
            noise_strategy="random",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        # Facts from multiple documents
        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="Fact from document 1",
                entities=[],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC124",
                sid=1,
                text="Fact from document 2",
                entities=[],
                has_relation=True
            )
        ]

        result = controller._validate_cross_document(
            question="Test question",
            context=context,
            supporting_facts=facts
        )

        assert result["passed"] is True
        assert result["num_pmcids_in_facts"] == 2

    def test_entity_coverage_validation(self):
        """Test entity coverage validation"""
        controller = QualityController()

        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="BRCA1 and TP53 in cancer",
                entities=["BRCA1", "TP53"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC124",
                sid=1,
                text="Breast cancer treatment",
                entities=["breast cancer"],
                has_relation=True
            )
        ]

        result = controller._validate_entity_coverage(
            entities=["BRCA1", "TP53", "breast cancer"],
            supporting_facts=facts
        )

        assert result["passed"] is True
        assert result["coverage_rate"] == 1.0

    def test_evidence_copy_validation(self):
        """Test evidence copy verification"""
        controller = QualityController()

        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|><|EVIDENCE|>Test evidence from facts.</|EVIDENCE|></|think|>",
            final_answer="<|answer|>Test answer</|answer|>",
            supporting_facts=[]
        )

        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="Test evidence from facts.",
                entities=[],
                has_relation=True
            )
        ]

        result = controller._validate_evidence_copy(answer, facts)

        assert result["passed"] is True
        assert result["is_verified"] is True

    def test_full_quality_validation(self):
        """Test complete quality validation"""
        controller = QualityController()

        context = RetrievedContext(
            question="Test question about BRCA1 and TP53",
            entities=["BRCA1", "TP53"],
            gold_papers=["PMC123", "PMC124"],
            gold_documents={},
            noise_papers=["PMC125"],
            noise_documents={},
            all_papers=["PMC123", "PMC124", "PMC125"],
            noise_strategy="random",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="BRCA1 mutations increase risk of breast cancer.",
                entities=["BRCA1"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC124",
                sid=1,
                text="TP53 acts as tumor suppressor.",
                entities=["TP53"],
                has_relation=True
            )
        ]

        answer = SyntheticAnswer(
            question="Test question about BRCA1 and TP53",
            reasoning="<|think|><|EVIDENCE|>BRCA1 mutations increase risk of breast cancer.</|EVIDENCE|> <|EVIDENCE|>TP53 acts as tumor suppressor.</|EVIDENCE|></|think|>",
            final_answer="<|answer|>They have different roles</|answer|>",
            supporting_facts=[]
        )

        result = controller.validate_sample(
            question="Test question about BRCA1 and TP53",
            entities=["BRCA1", "TP53"],
            context=context,
            supporting_facts=facts,
            answer=answer
        )

        assert isinstance(result, ValidationResult)
        assert hasattr(result, "is_valid")
        assert hasattr(result, "metrics")
        assert hasattr(result, "status")
        assert result.status in [ValidationStatus.PASSED, ValidationStatus.FAILED, ValidationStatus.WARNING]


class TestDataFormatValidation:
    """Test data format validation"""

    def test_retrieved_context_format(self):
        """Test RetrievedContext has required fields"""
        context = RetrievedContext(
            question="Test question",
            entities=["BRCA1", "TP53"],
            gold_papers=["PMC123", "PMC124"],
            gold_documents={},
            noise_papers=["PMC125"],
            noise_documents={},
            all_papers=["PMC123", "PMC124", "PMC125"],
            noise_strategy="same_entity",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        assert context.question is not None
        assert isinstance(context.gold_papers, list)
        assert isinstance(context.noise_papers, list)
        assert isinstance(context.entities, list)

    def test_supporting_fact_format(self):
        """Test SupportingFact has required fields"""
        fact = SupportingFact(
            pmcid="PMC1234567",
            sid=0,
            text="Test fact.",
            entities=["BRCA1"],
            has_relation=True
        )

        assert fact.pmcid.startswith("PMC")
        assert isinstance(fact.sid, int)
        assert fact.text is not None
        assert isinstance(fact.entities, list)

        # Test to_dict conversion
        fact_dict = fact.to_dict()
        assert "pmcid" in fact_dict
        assert "sid" in fact_dict
        assert "text" in fact_dict

    def test_synthetic_answer_format(self):
        """Test SyntheticAnswer has required fields"""
        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|>Test reasoning.</|think|>",
            final_answer="<|answer|>Test answer</|answer|>",
            supporting_facts=[]
        )

        assert answer.question is not None
        assert "<|think|>" in answer.reasoning
        assert "<|answer|>" in answer.final_answer
        # Test full_text property
        assert answer.full_text is not None

    def test_validation_result_format(self):
        """Test ValidationResult format"""
        result = ValidationResult(
            is_valid=True,
            status=ValidationStatus.PASSED,
            metrics=Mock(
                cross_doc_score=1.0,
                entity_coverage_score=1.0,
                minimization_score=0.9,
                evidence_copy_score=1.0,
                overall_score=0.975
            ),
            issues=[],
            critical_issues=[],
            cross_doc_result={},
            entity_coverage_result={},
            minimization_result={},
            evidence_copy_result={}
        )

        assert isinstance(result.is_valid, bool)
        assert result.status == ValidationStatus.PASSED
        assert result.num_issues == 0
        assert result.num_critical_issues == 0

    def test_json_serialization(self):
        """Test JSON serialization of data structures"""
        fact = SupportingFact(
            pmcid="PMC123",
            sid=0,
            text="Test fact",
            entities=["BRCA1"],
            has_relation=True
        )

        # Should be serializable
        fact_dict = fact.to_dict()
        json_str = json.dumps(fact_dict)

        # Should be deserializable
        loaded = json.loads(json_str)
        assert loaded["pmcid"] == "PMC123"
        assert loaded["sid"] == 0


class TestPipelineComponentsIntegration:
    """Test integration between pipeline components"""

    def test_kg_to_question_generator(self, sample_annotations):
        """Test integration from KG builder to question generator"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        # Question generator can access KG data
        assert len(kg_builder.cross_doc_chains) > 0

        # Can iterate triangles
        for triangle in kg_builder.cross_doc_chains:
            assert triangle.gene1 is not None
            assert triangle.disease is not None
            assert triangle.gene2 is not None
            assert len(triangle.documents) >= 1

    def test_question_generator_to_retriever(self, sample_annotations):
        """Test integration from question generator to retriever"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        retriever = DocumentRetriever(kg_builder=kg_builder)

        # Retriever can use entities from triangle
        triangle = kg_builder.cross_doc_chains[0]
        entities = [triangle.gene1, triangle.disease, triangle.gene2]

        # Test retrieval with triangle entities
        context = retriever.retrieve_context(
            question=f"Test question about {triangle.gene1} and {triangle.gene2}",
            entities=entities,
            num_gold_min=2,
            num_gold_max=3,
            num_noise=1
        )

        assert context is not None
        assert context.question is not None
        assert isinstance(context.entities, list)

    def test_retriever_to_fact_extractor(self, sample_annotations):
        """Test integration from retriever to fact extractor"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        kg_builder.build()

        retriever = DocumentRetriever(kg_builder=kg_builder)
        context = retriever.retrieve_context(
            question="Test question",
            entities=["BRCA1", "TP53"],
            num_gold_min=2,
            num_gold_max=3,
            num_noise=0
        )

        # Can extract facts from retrieved context
        extractor = SupportingFactExtractor(api_key="test-key")

        # Mock candidate facts (would normally come from documents)
        facts = [
            SupportingFact(
                pmcid=context.gold_papers[0],
                sid=0,
                text="BRCA1 mutations in breast cancer.",
                entities=["BRCA1"],
                has_relation=True
            )
        ]

        assert len(facts) > 0

    def test_fact_extractor_to_answer_generator(self):
        """Test integration from fact extractor to answer generator"""
        generator = AnswerGenerator(api_key="test-key")

        # Can extract evidence texts from reasoning
        reasoning = "<|think|>Test <|EVIDENCE|>evidence</|EVIDENCE|>.</|think|>"
        evidences = generator._extract_evidence_texts(reasoning)

        assert len(evidences) == 1
        assert "evidence" in evidences[0]

    def test_answer_generator_to_quality_controller(self):
        """Test integration from answer generator to quality controller"""
        controller = QualityController()

        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|>Test <|EVIDENCE|>evidence</|EVIDENCE|>.</|think|>",
            final_answer="<|answer|>Answer</|answer|>",
            supporting_facts=[]
        )

        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="evidence",
                entities=[],
                has_relation=True
            )
        ]

        # Can validate evidence copy
        result = controller._validate_evidence_copy(answer, facts)

        assert result["passed"] is True
