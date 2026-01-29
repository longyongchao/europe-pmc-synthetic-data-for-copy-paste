"""
Unit tests for CopyPaste Agent

Tests the core functionality:
1. Agent initialization
2. Knowledge graph building
3. Single sample generation
4. Batch generation
5. Error handling and retry
6. Statistics tracking
7. Data export
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from src.agents.copypaste_agent import (
    CopyPasteAgent,
    SynthesisResult,
    BatchResults
)
from src.agents.kg_builder import KnowledgeGraphBuilder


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
                    "rel": "YGD",
                    "arg1": "BRCA1",
                    "arg2": "breast cancer"
                }
            ]
        },
        "PMC2345678": {
            "annotations": [
                {
                    "sid": 1,
                    "sent": "TP53 mutations are linked to breast cancer.",
                    "section": "INTRO",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [28, 41, "breast cancer", "DS"]
                    ],
                    "rel": "YGD",
                    "arg1": "TP53",
                    "arg2": "breast cancer"
                }
            ]
        }
    }

    annotations_path = tmp_path / "test_annotations.json"
    import json
    with open(annotations_path, 'w') as f:
        json.dump(annotations, f)

    return str(annotations_path)


@pytest.fixture
def built_kg_builder(sample_annotations):
    """Create a built KG builder"""
    kg_builder = KnowledgeGraphBuilder(sample_annotations)
    kg_builder.build()
    return kg_builder


class TestCopyPasteAgent:
    """Test CopyPaste Agent"""

    def test_initialization(self, sample_annotations):
        """Test agent initialization"""
        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )

        assert agent is not None
        assert agent.api_key == "test-key"
        assert agent.model == "glm-4-plus"

    def test_initialization_default_api_key(self, sample_annotations):
        """Test initialization with default API key from config"""
        from config import secrets
        with patch.object(secrets, 'get_secret', return_value="config-key"):
            agent = CopyPasteAgent(
                annotations_path=sample_annotations
            )

            assert agent.api_key == "config-key"

    def test_build_knowledge_graph(self, sample_annotations):
        """Test building knowledge graph"""
        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )

        # Build knowledge graph
        agent.build_knowledge_graph()

        # KG should now be built
        assert agent.kg_builder.entity_index is not None
        assert agent.kg_builder.cross_doc_chains is not None

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    @patch('src.agents.copypaste_agent.SynthesisGraph')
    def test_run_success(self, mock_synthesis_graph_class, sample_annotations):
        """Test successful single sample generation"""
        # Mock synthesis graph
        mock_graph = Mock()
        mock_compiled = Mock()

        # Mock final state
        mock_state = {
            "question": "Test question?",
            "synthetic_answer": {"reasoning": "test", "final_answer": "test"},
            "quality_results": {"overall_score": 0.95},
            "is_valid": True,
            "current_stage": "completed",
            "sample_id": "test_001",
            "errors": []
        }

        mock_compiled.invoke.return_value = mock_state
        mock_graph_instance = Mock()
        mock_graph_instance.compile.return_value = mock_compiled
        mock_synthesis_graph_class.return_value = mock_graph_instance

        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )
        agent.build_knowledge_graph()

        result = agent.run(sample_id="test_001")

        assert isinstance(result, SynthesisResult)
        assert result.sample_id == "test_001"
        assert result.is_valid is True
        assert result.question == "Test question?"
        assert result.quality_score == 0.95
        assert result.error is None

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    @patch('src.agents.copypaste_agent.SynthesisGraph')
    def test_run_failure(self, mock_synthesis_graph_class, sample_annotations):
        """Test single sample generation with failure"""
        # Mock synthesis graph to raise error
        mock_graph = Mock()
        mock_compiled = Mock()
        mock_compiled.invoke.side_effect = Exception("Pipeline error")
        mock_graph_instance = Mock()
        mock_graph_instance.compile.return_value = mock_compiled
        mock_synthesis_graph_class.return_value = mock_graph_instance

        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )
        agent.build_knowledge_graph()

        result = agent.run(sample_id="test_001")

        assert result.is_valid is False
        assert result.error == "Pipeline error"
        assert agent.stats["total_failed"] == 1

    def test_run_without_kg(self, sample_annotations):
        """Test run fails when KG not built"""
        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )

        # Don't build KG
        with pytest.raises(RuntimeError, match="Knowledge graph not built"):
            agent.run(sample_id="test_001")

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    @patch('src.agents.copypaste_agent.SynthesisGraph')
    def test_batch_generate_small(
        self,
        mock_synthesis_graph_class,
        sample_annotations,
        tmp_path
    ):
        """Test batch generation with small sample count"""
        # Mock synthesis graph
        mock_graph = Mock()
        mock_compiled = Mock()

        # Mock successful run
        mock_state = {
            "question": "Test?",
            "synthetic_answer": {},
            "quality_results": {"overall_score": 0.8},
            "is_valid": True,
            "sample_id": "",
            "errors": []
        }

        mock_compiled.invoke.return_value = mock_state
        mock_graph_instance = Mock()
        mock_graph_instance.compile.return_value = mock_compiled
        mock_synthesis_graph_class.return_value = mock_graph_instance

        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )
        agent.build_knowledge_graph()

        output_dir = tmp_path / "batch_output"

        # Mock _save_sample to avoid file I/O
        with patch.object(agent, '_save_sample'):
            batch_results = agent.batch_generate(
                num_samples=3,
                output_dir=str(output_dir),
                save_interval=2
            )

            assert isinstance(batch_results, BatchResults)
            assert batch_results.total_samples == 3
            assert batch_results.valid_samples == 3
            assert batch_results.failed_samples == 0
            assert batch_results.success_rate == 1.0

    def test_get_statistics(self, sample_annotations):
        """Test getting statistics"""
        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )

        stats = agent.get_statistics()

        assert "total_attempted" in stats
        assert "total_success" in stats
        assert "total_failed" in stats

    def test_export_valid_dataset(
        self,
        sample_annotations,
        tmp_path
    ):
        """Test exporting valid dataset"""
        # Create batch results with some valid samples
        results = [
            SynthesisResult(
                sample_id="sample_001",
                is_valid=True,
                state={
                    "question": "Q1",
                    "synthetic_answer": {},
                    "quality_results": {"overall_score": 0.9}
                }
            ),
            SynthesisResult(
                sample_id="sample_002",
                is_valid=True,
                state={
                    "question": "Q2",
                    "synthetic_answer": {},
                    "quality_results": {"overall_score": 0.85}
                }
            ),
            SynthesisResult(
                sample_id="sample_003",
                is_valid=False,
                state={},
                error="Failed"
            )
        ]

        batch_results = BatchResults(
            total_samples=3,
            valid_samples=2,
            failed_samples=1,
            results=results,
            start_time=datetime.now().isoformat(),
            end_time=datetime.now().isoformat()
        )

        agent = CopyPasteAgent(
            annotations_path=sample_annotations,
            api_key="test-key"
        )

        output_path = tmp_path / "dataset.json"
        agent.export_valid_dataset(batch_results, str(output_path))

        assert output_path.exists()


class TestSynthesisResult:
    """Test SynthesisResult dataclass"""

    def test_result_creation_success(self):
        """Test creating successful result"""
        result = SynthesisResult(
            sample_id="test_001",
            is_valid=True,
            state={
                "question": "Test question?",
                "synthetic_answer": {"reasoning": "test"},
                "quality_results": {"overall_score": 0.95}
            }
        )

        assert result.sample_id == "test_001"
        assert result.is_valid is True
        assert result.question == "Test question?"
        assert result.quality_score == 0.95

    def test_result_creation_failure(self):
        """Test creating failed result"""
        result = SynthesisResult(
            sample_id="test_001",
            is_valid=False,
            state={},
            error="Pipeline error"
        )

        assert result.is_valid is False
        assert result.error == "Pipeline error"

    def test_result_to_dict(self):
        """Test converting result to dictionary"""
        result = SynthesisResult(
            sample_id="test_001",
            is_valid=True,
            state={
                "question": "Test?",
                "synthetic_answer": {},
                "quality_results": {}
            }
        )

        result_dict = result.to_dict()

        assert result_dict["sample_id"] == "test_001"
        assert result_dict["is_valid"] is True
        assert "question" in result_dict


class TestBatchResults:
    """Test BatchResults dataclass"""

    def test_batch_results_creation(self):
        """Test creating batch results"""
        results = [
            SynthesisResult(
                sample_id="sample_001",
                is_valid=True,
                state={"question": "Q1"}
            ),
            SynthesisResult(
                sample_id="sample_002",
                is_valid=False,
                state={}
            )
        ]

        batch_results = BatchResults(
            total_samples=2,
            valid_samples=1,
            failed_samples=1,
            results=results,
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T01:00:00"
        )

        assert batch_results.total_samples == 2
        assert batch_results.valid_samples == 1
        assert batch_results.failed_samples == 1
        assert batch_results.success_rate == 0.5

    def test_get_valid_results(self):
        """Test filtering valid results"""
        results = [
            SynthesisResult(sample_id="s1", is_valid=True, state={}),
            SynthesisResult(sample_id="s2", is_valid=False, state={})
        ]

        batch = BatchResults(
            total_samples=2,
            valid_samples=1,
            failed_samples=1,
            results=results,
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T01:00:00"
        )

        valid = batch.get_valid_results()
        assert len(valid) == 1
        assert valid[0].sample_id == "s1"

    def test_get_failed_results(self):
        """Test filtering failed results"""
        results = [
            SynthesisResult(sample_id="s1", is_valid=True, state={}),
            SynthesisResult(sample_id="s2", is_valid=False, state={})
        ]

        batch = BatchResults(
            total_samples=2,
            valid_samples=1,
            failed_samples=1,
            results=results,
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T01:00:00"
        )

        failed = batch.get_failed_results()
        assert len(failed) == 1
        assert failed[0].sample_id == "s2"
