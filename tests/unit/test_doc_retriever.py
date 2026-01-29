"""
Unit tests for Document Retriever

Tests the core functionality:
1. Gold paper retrieval
2. Noise paper selection strategies
3. Document loading
4. Context construction
5. Statistics computation
6. Export functionality
"""

import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.agents.doc_retriever import (
    DocumentRetriever,
    RetrievedContext,
    DocumentStats,
    NoiseStrategy
)
from src.agents.kg_builder import KnowledgeGraphBuilder
from src.data.xml_parser import SentencisedXMLParser
from src.data.annotation_loader import AnnotationLoader


@pytest.fixture
def sample_annotations(tmp_path):
    """Create sample annotations for testing"""
    annotations = {
        "PMC1234567": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "BRCA1 is associated with breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [24, 37, "breast cancer", "DS"]
                    ],
                    "rel": "YGD"
                },
                {
                    "sid": 1,
                    "sent": "TP53 mutations occur in lung cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [23, 33, "lung cancer", "DS"]
                    ],
                    "rel": "YGD"
                }
            ]
        },
        "PMC2345678": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "TP53 is associated with breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [24, 37, "breast cancer", "DS"]
                    ],
                    "rel": "YGD"
                },
                {
                    "sid": 1,
                    "sent": "BRCA1 mutations in breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [19, 32, "breast cancer", "DS"]
                    ],
                    "rel": "NGD"  # No relation
                }
            ]
        },
        "PMC3456789": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "EGFR is overexpressed in lung cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "EGFR", "GP"],
                        [23, 33, "lung cancer", "DS"]
                    ],
                    "rel": "YGD"
                }
            ]
        }
    }

    # Write to temporary file
    annotations_path = tmp_path / "test_annotations.json"
    with open(annotations_path, 'w') as f:
        json.dump(annotations, f)

    return annotations_path


@pytest.fixture
def sample_xml_articles(tmp_path):
    """Create sample XML articles for testing"""
    xml_dir = tmp_path / "Sentencised"
    xml_dir.mkdir()

    # Create sample XML files
    xml_content_1 = """<article>
        <SENT sid="0">BRCA1 is associated with breast cancer.</SENT>
        <SENT sid="1">TP53 mutations occur in lung cancer.</SENT>
    </article>"""

    xml_content_2 = """<article>
        <SENT sid="0">TP53 is associated with breast cancer.</SENT>
        <SENT sid="1">BRCA1 mutations in breast cancer.</SENT>
    </article>"""

    xml_content_3 = """<article>
        <SENT sid="0">EGFR is overexpressed in lung cancer.</SENT>
    </article>"""

    (xml_dir / "PMC1234567.xml").write_text(xml_content_1)
    (xml_dir / "PMC2345678.xml").write_text(xml_content_2)
    (xml_dir / "PMC3456789.xml").write_text(xml_content_3)

    return str(xml_dir)


@pytest.fixture
def built_kg_builder(sample_annotations):
    """Create a built KG builder for testing"""
    kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
    kg_builder.build()
    return kg_builder


@pytest.fixture
def mock_xml_parser(sample_xml_articles):
    """Create mock XML parser"""
    parser = SentencisedXMLParser(sample_xml_articles)
    return parser


@pytest.fixture
def mock_annotation_loader(sample_annotations):
    """Create mock annotation loader"""
    loader = AnnotationLoader(str(sample_annotations))
    return loader


class TestDocumentRetriever:
    """Test Document Retriever"""

    def test_initialization(self, built_kg_builder):
        """Test retriever initialization"""
        with patch('src.agents.doc_retriever.SentencisedXMLParser'), \
             patch('src.agents.doc_retriever.AnnotationLoader'):
            retriever = DocumentRetriever(kg_builder=built_kg_builder)

            assert retriever is not None
            assert retriever.kg_builder == built_kg_builder

    def test_initialization_requires_built_kg(self, sample_annotations):
        """Test that retriever requires built knowledge graph"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        # Don't build it

        with patch('src.agents.doc_retriever.SentencisedXMLParser'), \
             patch('src.agents.doc_retriever.AnnotationLoader'):
            with pytest.raises(ValueError, match="Knowledge graph must be built"):
                DocumentRetriever(kg_builder=kg_builder)

    def test_retrieve_gold_papers(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test gold paper retrieval"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        entities = ["BRCA1", "TP53", "breast cancer"]
        gold_papers = retriever._retrieve_gold_papers(entities, min_papers=2, max_papers=5)

        # Should retrieve papers containing these entities
        assert len(gold_papers) >= 2
        assert isinstance(gold_papers, list)

    def test_retrieve_context_default(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test context retrieval with default settings"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        question = "How do BRCA1 and TP53 differ in breast cancer?"
        entities = ["BRCA1", "TP53", "breast cancer"]

        context = retriever.retrieve_context(
            question=question,
            entities=entities,
            num_gold_min=2,
            num_gold_max=3,
            num_noise=2
        )

        assert isinstance(context, RetrievedContext)
        assert context.question == question
        assert context.entities == entities
        assert context.num_gold_papers >= 2
        assert context.num_noise_papers <= 2

    def test_select_noise_same_entities(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test noise selection with same entities strategy"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        entities = ["BRCA1", "TP53", "breast cancer"]
        gold_papers = ["PMC1234567", "PMC2345678"]

        noise_papers = retriever._select_noise_same_entities(
            entities=entities,
            gold_papers=gold_papers,
            num_noise=2
        )

        # Noise papers should not be in gold papers
        assert all(p not in gold_papers for p in noise_papers)

    def test_select_noise_jaccard(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test noise selection with Jaccard similarity strategy"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        entities = ["BRCA1", "TP53", "breast cancer"]
        gold_papers = ["PMC1234567", "PMC2345678"]

        noise_papers = retriever._select_noise_jaccard(
            entities=entities,
            gold_papers=gold_papers,
            num_noise=2
        )

        # Noise papers should not be in gold papers
        assert all(p not in gold_papers for p in noise_papers)

    def test_select_noise_random(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test random noise selection"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        entities = ["BRCA1", "TP53", "breast cancer"]
        gold_papers = ["PMC1234567", "PMC2345678"]

        noise_papers = retriever._select_noise_random(
            entities=entities,
            gold_papers=gold_papers,
            num_noise=2
        )

        # Noise papers should not be in gold papers
        assert all(p not in gold_papers for p in noise_papers)

    def test_get_documents_for_entity(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test getting documents for an entity"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        docs = retriever._get_documents_for_entity("BRCA1")

        assert isinstance(docs, set)
        assert len(docs) > 0

    def test_load_documents(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test loading documents"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        pmcids = ["PMC1234567", "PMC2345678"]
        documents = retriever._load_documents(pmcids)

        assert len(documents) == 2
        assert "PMC1234567" in documents
        assert "PMC2345678" in documents

        # Check document structure
        doc = documents["PMC1234567"]
        assert "pmcid" in doc
        assert "sentences" in doc
        assert "num_sentences" in doc

    def test_compute_paper_stats(self, built_kg_builder, mock_xml_parser, mock_annotation_loader):
        """Test computing paper statistics"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        pmcids = ["PMC1234567", "PMC2345678"]
        entities = ["BRCA1", "TP53", "breast cancer"]

        stats = retriever._compute_paper_stats(pmcids, entities)

        assert "num_papers" in stats
        assert "total_entities" in stats
        assert "total_relations" in stats
        assert "avg_entities_per_paper" in stats
        assert stats["num_papers"] == 2

    def test_export_context(self, built_kg_builder, mock_xml_parser, mock_annotation_loader, tmp_path):
        """Test exporting context to JSON"""
        retriever = DocumentRetriever(
            kg_builder=built_kg_builder,
            xml_parser=mock_xml_parser,
            annotation_loader=mock_annotation_loader
        )

        question = "Test question?"
        entities = ["BRCA1", "TP53"]

        context = retriever.retrieve_context(
            question=question,
            entities=entities,
            num_gold_min=2,
            num_gold_max=3,
            num_noise=1
        )

        output_path = tmp_path / "context.json"
        retriever.export_context(context, str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            data = json.load(f)

        assert data["question"] == question
        assert "gold_papers" in data
        assert "noise_papers" in data
        assert "documents" in data


class TestRetrievedContext:
    """Test RetrievedContext dataclass"""

    def test_context_creation(self):
        """Test creating a context"""
        context = RetrievedContext(
            question="Test question?",
            entities=["BRCA1", "TP53"],
            gold_papers=["PMC123", "PMC456"],
            gold_documents={},
            noise_papers=["PMC789"],
            noise_documents={},
            all_papers=["PMC123", "PMC456", "PMC789"],
            noise_strategy="jaccard_similarity",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        assert context.question == "Test question?"
        assert context.num_gold_papers == 2
        assert context.num_noise_papers == 1
        assert context.total_papers == 3

    def test_context_properties(self):
        """Test context properties"""
        context = RetrievedContext(
            question="Test?",
            entities=[],
            gold_papers=["PMC1", "PMC2"],
            gold_documents={},
            noise_papers=["PMC3"],
            noise_documents={},
            all_papers=["PMC1", "PMC2", "PMC3"],
            noise_strategy="random",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        assert context.num_gold_papers == 2
        assert context.num_noise_papers == 1
        assert context.total_papers == 3


class TestDocumentStats:
    """Test DocumentStats dataclass"""

    def test_stats_creation(self):
        """Test creating document stats"""
        stats = DocumentStats(
            pmcid="PMC1234567",
            num_entities=5,
            num_relations=3,
            entities={"BRCA1", "TP53", "breast cancer"},
            relations=["YGD", "YGD", "NGD"]
        )

        assert stats.pmcid == "PMC1234567"
        assert stats.num_entities == 5
        assert len(stats.entities) == 3
        assert len(stats.relations) == 3


class TestNoiseStrategy:
    """Test NoiseStrategy enum"""

    def test_strategy_values(self):
        """Test strategy values"""
        assert NoiseStrategy.SAME_ENTITIES_UNRELATED.value == "same_entities_unrelated"
        assert NoiseStrategy.JACCARD_SIMILARITY.value == "jaccard_similarity"
        assert NoiseStrategy.RANDOM.value == "random"
