"""
Unit tests for Synthesis Graph

Tests the core functionality:
1. Graph initialization
2. State definition
3. Node functions for each phase
4. Graph compilation
5. Checkpoint support
6. Visualization/export
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.graph.synthesis_graph import (
    SynthesisGraph,
    SynthesisState,
    create_initial_state
)
from src.agents.kg_builder import KnowledgeGraphBuilder


@pytest.fixture
def built_kg_builder(sample_annotations):
    """Create a built KG builder for testing"""
    kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
    kg_builder.build()
    return kg_builder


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
                    "rel": "YGD"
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
        import json
        json.dump(annotations, f)

    return annotations_path


@pytest.fixture
def mock_langgraph():
    """Mock langgraph modules for testing"""
    sys.modules['langgraph'] = MagicMock()
    sys.modules['langgraph.graph'] = MagicMock()
    sys.modules['langgraph.checkpoint'] = MagicMock()
    sys.modules['langgraph.checkpoint.sqlite'] = MagicMock()

    # Setup StateGraph mock
    mock_state_graph = MagicMock()
    mock_compiled = MagicMock()

    mock_workflow = MagicMock()
    mock_workflow.add_node = Mock()
    mock_workflow.add_edge = Mock()
    mock_workflow.set_entry_point = Mock()
    mock_workflow.compile = Mock(return_value=mock_compiled)
    mock_workflow.get_graph = Mock(return_value=mock_workflow)

    mock_state_graph.return_value = mock_workflow
    sys.modules['langgraph.graph'].StateGraph = mock_state_graph

    # Setup END constant
    sys.modules['langgraph.graph'].END = "END"

    # Setup SqliteSaver
    sys.modules['langgraph.checkpoint.sqlite'].SqliteSaver = Mock()

    # Patch LANGGRAPH_AVAILABLE in the module
    import src.graph.synthesis_graph as synthesis_module
    original_langgraph = synthesis_module.LANGGRAPH_AVAILABLE
    synthesis_module.LANGGRAPH_AVAILABLE = True

    yield

    # Cleanup
    synthesis_module.LANGGRAPH_AVAILABLE = original_langgraph
    sys.modules.pop('langgraph', None)
    sys.modules.pop('langgraph.graph', None)
    sys.modules.pop('langgraph.checkpoint', None)
    sys.modules.pop('langgraph.checkpoint.sqlite', None)


class TestSynthesisGraph:
    """Test Synthesis Graph"""

    def test_initialization(self, built_kg_builder):
        """Test graph initialization"""
        with patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True):
            graph = SynthesisGraph(kg_builder=built_kg_builder)

            assert graph is not None
            assert graph.kg_builder == built_kg_builder

    def test_initialization_requires_built_kg(self, sample_annotations):
        """Test that graph requires built knowledge graph"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        # Don't build it

        with patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True):
            with pytest.raises(ValueError, match="Knowledge graph must be built"):
                SynthesisGraph(kg_builder=kg_builder)

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', False)
    def test_langgraph_not_available(self, built_kg_builder):
        """Test error when LangGraph not available"""
        with pytest.raises(ImportError, match="LangGraph is required"):
            SynthesisGraph(kg_builder=built_kg_builder)

    def test_build_graph(self, built_kg_builder, mock_langgraph):
        """Test building the graph"""
        import sys
        from unittest.mock import MagicMock

        # Mock langgraph modules before import
        sys.modules['langgraph'] = MagicMock()
        sys.modules['langgraph.graph'] = MagicMock()

        try:
            # Now we can create graph
            graph = SynthesisGraph(kg_builder=built_kg_builder)
            workflow = graph.build_graph()

            assert workflow is not None
        finally:
            # Clean up
            del sys.modules['langgraph']
            del sys.modules['langgraph.graph']

    def test_compile_without_checkpoint(self, built_kg_builder, mock_langgraph):
        """Test compiling graph without checkpoint"""
        graph = SynthesisGraph(kg_builder=built_kg_builder, checkpoint_path=None)
        compiled = graph.compile(checkpointer=None)

        assert compiled is not None

    def test_compile_with_checkpoint(self, built_kg_builder, tmp_path, mock_langgraph):
        """Test compiling graph with checkpoint"""
        checkpoint_path = tmp_path / "test_checkpoint.db"

        graph = SynthesisGraph(kg_builder=built_kg_builder, checkpoint_path=str(checkpoint_path))
        compiled = graph.compile()

        assert compiled is not None

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    def test_node_build_kg(self, built_kg_builder):
        """Test build_kg node"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        state = create_initial_state("test_001")
        result = graph._node_build_kg(state)

        assert result["entity_index"] is not None
        assert result["relation_graph"] is not None
        assert result["cross_doc_chains"] is not None
        assert result["current_stage"] == "kg_built"

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    @patch('src.graph.synthesis_graph.QuestionGenerator')
    def test_node_generate_question(self, mock_qg, built_kg_builder):
        """Test generate_question node"""
        # Mock question generator
        mock_question_obj = Mock()
        mock_question_obj.question = "Test question?"
        mock_qg_instance = Mock()
        mock_qg_instance.generate_question.return_value = mock_question_obj
        mock_qg.return_value = mock_qg_instance

        graph = SynthesisGraph(kg_builder=built_kg_builder)
        graph.question_generator = mock_qg_instance

        # Set up state with cross_doc_chains
        state = create_initial_state("test_001")
        state["entity_index"] = built_kg_builder.entity_index
        state["relation_graph"] = built_kg_builder.relation_graph
        state["cross_doc_chains"] = [
            {
                "gene1": "BRCA1",
                "disease": "breast cancer",
                "gene2": "TP53",
                "documents": ["PMC123", "PMC456"],
                "docs_by_entity": {
                    "BRCA1": ["PMC123"],
                    "breast cancer": ["PMC123", "PMC456"],
                    "TP53": ["PMC456"]
                }
            }
        ]

        result = graph._node_generate_question(state)

        assert result["question"] == "Test question?"
        assert result["entity_chain"] is not None
        assert result["current_stage"] == "question_generated"

    def test_export_mermaid(self, built_kg_builder, tmp_path, mock_langgraph):
        """Test Mermaid export"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        # Mock the get_graph method to return a valid mermaid string
        with patch.object(graph, 'build_graph') as mock_build:
            mock_workflow = MagicMock()
            mock_workflow.get_graph.return_value.draw_mermaid.return_value = "graph TD\nA->B"
            mock_build.return_value = mock_workflow

            output_path = tmp_path / "test_graph.mmd"
            graph.export_mermaid(str(output_path))

            assert output_path.exists()

            # Verify content
            with open(output_path, 'r') as f:
                content = f.read()

            assert "graph TD" in content or "stategraph-v2" in content

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    def test_node_retrieve_docs(self, built_kg_builder):
        """Test retrieve_docs node"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        # Set up state
        state = create_initial_state("test_001")
        state["question"] = "Test question?"
        state["entity_chain"] = {
            "gene1": "BRCA1",
            "disease": "breast cancer",
            "gene2": "TP53"
        }

        # Mock doc_retriever
        mock_context = Mock()
        mock_context.gold_papers = ["PMC123", "PMC456"]
        mock_context.noise_papers = ["PMC789"]
        mock_context.all_papers = ["PMC123", "PMC456", "PMC789"]
        mock_context.num_gold_papers = 2
        mock_context.num_noise_papers = 1
        mock_context.gold_documents = {}
        mock_context.noise_documents = {}

        with patch.object(graph, 'doc_retriever') as mock_retriever:
            mock_retriever.retrieve_context.return_value = mock_context

            result = graph._node_retrieve_docs(state)

            assert result["context"] is not None
            assert result["current_stage"] == "docs_retrieved"

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    def test_node_extract_facts(self, built_kg_builder):
        """Test extract_facts node"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        # Set up state
        state = create_initial_state("test_001")
        state["question"] = "Test question?"
        state["entity_chain"] = {
            "gene1": "BRCA1",
            "disease": "breast cancer",
            "gene2": "TP53"
        }
        state["context"] = {
            "gold_documents": {}
        }

        # Mock fact extractor
        mock_fact = Mock()
        mock_fact.to_dict.return_value = {"pmcid": "PMC123", "sid": 0}

        with patch.object(graph, 'fact_extractor') as mock_extractor:
            mock_extractor.extract_supporting_facts.return_value = [mock_fact]

            result = graph._node_extract_facts(state)

            assert result["supporting_facts"] is not None
            assert result["current_stage"] == "facts_extracted"

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    def test_node_generate_answer(self, built_kg_builder):
        """Test generate_answer node"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        # Set up state
        state = create_initial_state("test_001")
        state["question"] = "Test question?"
        state["supporting_facts"] = [
            {
                "pmcid": "PMC123",
                "sid": 0,
                "text": "Test fact.",
                "entities": ["BRCA1"],
                "has_relation": True
            }
        ]

        # Mock answer generator
        mock_answer = Mock()
        mock_answer.question = "Test?"
        mock_answer.reasoning = "<|think|>Test</|think|>"
        mock_answer.final_answer = "<|answer|>Answer</|answer|>"
        mock_answer.evidence_copy_verified = True
        mock_answer.verification_details = {}

        with patch.object(graph, 'answer_generator') as mock_gen:
            mock_gen.generate_answer.return_value = mock_answer

            result = graph._node_generate_answer(state)

            assert result["synthetic_answer"] is not None
            assert result["current_stage"] == "answer_generated"

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    def test_node_validate_quality(self, built_kg_builder):
        """Test validate_quality node"""
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        # Set up state
        state = create_initial_state("test_001")
        state["question"] = "Test question?"
        state["entity_chain"] = {
            "gene1": "BRCA1",
            "disease": "breast cancer",
            "gene2": "TP53"
        }
        state["context"] = {
            "gold_papers": ["PMC123", "PMC456"],
            "noise_papers": [],
            "all_papers": ["PMC123", "PMC456"],
            "gold_documents": {},
            "noise_documents": {}
        }
        state["supporting_facts"] = [
            {
                "pmcid": "PMC123",
                "sid": 0,
                "text": "Test fact.",
                "entities": ["BRCA1"],
                "has_relation": True
            }
        ]
        state["synthetic_answer"] = {
            "question": "Test?",
            "reasoning": "<|think|>Test</|think|>",
            "final_answer": "<|answer|>Answer</|answer|>",
            "evidence_copy_verified": True,
            "verification_details": {}
        }

        # Mock quality controller
        mock_result = Mock()
        mock_result.is_valid = True
        mock_result.status = Mock()
        mock_result.status.value = "passed"
        mock_result.metrics = Mock()
        mock_result.metrics.overall_score = 0.95
        mock_result.metrics.dimensions_passed = []
        mock_result.metrics.dimensions_failed = []
        mock_result.issues = []

        with patch.object(graph, 'quality_controller') as mock_controller:
            mock_controller.validate_sample.return_value = mock_result

            result = graph._node_validate_quality(state)

            assert result["quality_results"] is not None
            assert result["is_valid"] is True
            assert result["current_stage"] == "completed"


class TestSynthesisState:
    """Test SynthesisState TypedDict"""

    def test_create_initial_state(self):
        """Test creating initial state"""
        state = create_initial_state("test_001")

        assert state["sample_id"] == "test_001"
        assert state["current_stage"] == "initialized"
        assert state["errors"] == []
        assert state["entity_index"] is None
        assert state["question"] is None
        assert state["is_valid"] is None

    def test_state_has_all_fields(self):
        """Test that state has all required fields"""
        state = create_initial_state("test_001")

        # Phase 1 outputs
        assert "entity_index" in state
        assert "relation_graph" in state
        assert "cross_doc_chains" in state

        # Phase 2 outputs
        assert "entity_chain" in state
        assert "question" in state

        # Phase 3 outputs
        assert "context" in state

        # Phase 4 outputs
        assert "supporting_facts" in state

        # Phase 5 outputs
        assert "synthetic_answer" in state

        # Phase 6 outputs
        assert "quality_results" in state
        assert "is_valid" in state

        # Metadata
        assert "errors" in state
        assert "current_stage" in state
        assert "sample_id" in state


class TestGraphIntegration:
    """Integration tests for graph"""

    @patch('src.graph.synthesis_graph.LANGGRAPH_AVAILABLE', True)
    @patch('src.graph.synthesis_graph.QuestionGenerator')
    @patch('src.graph.synthesis_graph.DocumentRetriever')
    @patch('src.graph.synthesis_graph.SupportingFactExtractor')
    @patch('src.graph.synthesis_graph.AnswerGenerator')
    @patch('src.graph.synthesis_graph.QualityController')
    def test_full_pipeline_mocked(
        self,
        mock_qc,
        mock_ag,
        mock_fe,
        mock_dr,
        mock_qg,
        built_kg_builder
    ):
        """Test full pipeline with mocked dependencies"""
        # Setup mocks
        mock_question = Mock()
        mock_question.question = "Test?"

        mock_qg_instance = Mock()
        mock_qg_instance.generate_question.return_value = mock_question
        mock_qg.return_value = mock_qg_instance

        mock_context = Mock()
        mock_context.gold_papers = ["PMC123", "PMC456"]
        mock_context.noise_papers = ["PMC789"]
        mock_context.all_papers = ["PMC123", "PMC456", "PMC789"]
        mock_context.num_gold_papers = 2
        mock_context.num_noise_papers = 1
        mock_context.gold_documents = {}
        mock_context.noise_documents = {}
        mock_dr_instance = Mock()
        mock_dr_instance.retrieve_context.return_value = mock_context
        mock_dr.return_value = mock_dr_instance

        # Create proper SupportingFact mock with all required fields
        from src.agents.fact_extractor import SupportingFact

        mock_fact = SupportingFact(
            pmcid="PMC123",
            sid=0,
            text="Test fact",
            entities=["BRCA1"],
            has_relation=True
        )
        mock_fe_instance = Mock()
        mock_fe_instance.extract_supporting_facts.return_value = [mock_fact]
        mock_fe.return_value = mock_fe_instance

        mock_answer = Mock()
        mock_answer.reasoning = "reasoning"
        mock_answer.final_answer = "answer"
        mock_answer.evidence_copy_verified = True
        mock_answer.verification_details = {}
        mock_ag_instance = Mock()
        mock_ag_instance.generate_answer.return_value = mock_answer
        mock_ag.return_value = mock_ag_instance

        mock_result = Mock()
        mock_result.is_valid = True
        mock_result.status.value = "passed"
        mock_result.metrics.overall_score = 1.0
        mock_result.metrics.dimensions_passed = []
        mock_result.metrics.dimensions_failed = []
        mock_result.issues = []
        mock_qc_instance = Mock()
        mock_qc_instance.validate_sample.return_value = mock_result
        mock_qc.return_value = mock_qc_instance

        # Create graph and run
        graph = SynthesisGraph(kg_builder=built_kg_builder)

        initial_state = create_initial_state("test_001")

        # Run through nodes manually
        state = graph._node_build_kg(initial_state)
        assert state["current_stage"] == "kg_built"

        state = graph._node_generate_question(state)
        assert state["current_stage"] == "question_generated"

        state = graph._node_retrieve_docs(state)
        assert state["current_stage"] == "docs_retrieved"

        state = graph._node_extract_facts(state)
        assert state["current_stage"] == "facts_extracted"

        state = graph._node_generate_answer(state)
        assert state["current_stage"] == "answer_generated"

        state = graph._node_validate_quality(state)
        assert state["current_stage"] == "completed"
        assert state["is_valid"] is True
