"""
LangGraph State Machine for CopyPaste Data Synthesis

Defines the state graph and workflow for 6-phase data synthesis pipeline.
Uses LangGraph for state management, visualization, and checkpoint support.

Usage:
    from src.graph.synthesis_graph import SynthesisGraph
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Create and compile synthesis graph
    graph = SynthesisGraph(kg_builder=kg_builder)
    compiled_graph = graph.compile()

    # Run synthesis
    result = compiled_graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": "sample_001"}}
    )
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, TypedDict, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    from langgraph.graph import StateGraph

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.sqlite import SqliteSaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None  # type: ignore
    END = None  # type: ignore
    print("⚠️  LangGraph not installed. Install with: pip install langgraph")

from src.agents.kg_builder import KnowledgeGraphBuilder, EntityTriangle
from src.agents.question_generator import QuestionGenerator
from src.agents.doc_retriever import DocumentRetriever
from src.agents.fact_extractor import SupportingFactExtractor, SupportingFact
from src.agents.answer_generator import AnswerGenerator, SyntheticAnswer
from src.agents.quality_controller import QualityController, ValidationResult


class SynthesisState(TypedDict):
    """
    State for the synthesis pipeline

    Flows through 6 phases:
    1. build_kg -> entity_index, relation_graph, cross_doc_chains
    2. generate_question -> question, entity_chain
    3. retrieve_docs -> context
    4. extract_facts -> supporting_facts
    5. generate_answer -> synthetic_answer
    6. validate_quality -> quality_results, is_valid
    """
    # Phase 1 outputs
    entity_index: Optional[Dict[str, Dict[str, Set[str]]]]
    relation_graph: Optional[Any]  # nx.Graph
    cross_doc_chains: Optional[List[Dict]]

    # Phase 2 outputs
    entity_chain: Optional[Dict]
    question: Optional[str]

    # Phase 3 outputs
    context: Optional[Dict]

    # Phase 4 outputs
    supporting_facts: Optional[List[Dict]]

    # Phase 5 outputs
    synthetic_answer: Optional[Dict]

    # Phase 6 outputs
    quality_results: Optional[Dict]
    is_valid: Optional[bool]

    # Metadata
    errors: List[str]
    current_stage: str
    sample_id: str


class SynthesisGraph:
    """
    LangGraph-based synthesis pipeline

    Features:
    - Define SynthesisState TypedDict
    - Implement 6 nodes (one per phase)
    - Configure edges (linear flow with quality loops)
    - Add checkpoint support (SqliteSaver)
    - Graph visualization (Mermaid)
    """

    def __init__(
        self,
        kg_builder: KnowledgeGraphBuilder,
        api_key: Optional[str] = None,
        model: str = "glm-4-plus",
        checkpoint_path: Optional[str] = None
    ):
        """
        Initialize synthesis graph

        Args:
            kg_builder: Pre-built knowledge graph builder
            api_key: LLM API key
            model: Model name
            checkpoint_path: Path for checkpoint database
        """
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph is required. Install with: pip install langgraph")

        # Validate knowledge graph is built
        if not kg_builder.entity_index or not kg_builder.cross_doc_chains:
            raise ValueError("Knowledge graph must be built before initializing SynthesisGraph")

        self.kg_builder = kg_builder

        # Initialize agents for each phase
        self.question_generator = QuestionGenerator(
            kg_builder=kg_builder,
            api_key=api_key,
            model=model
        )
        self.doc_retriever = DocumentRetriever(kg_builder=kg_builder)
        self.fact_extractor = SupportingFactExtractor(api_key=api_key, model=model)
        self.answer_generator = AnswerGenerator(api_key=api_key, model=model)
        self.quality_controller = QualityController()

        # Checkpoint configuration
        self.checkpoint_path = checkpoint_path

    def build_graph(self) -> Any:
        """
        Build LangGraph state machine

        Returns:
            Compiled StateGraph
        """
        if not LANGGRAPH_AVAILABLE:
            raise RuntimeError("LangGraph is required but not installed")

        # Create state graph
        from langgraph.graph import StateGraph  # noqa: F401
        workflow = StateGraph(SynthesisState)

        # Add nodes (6 phases)
        workflow.add_node("build_kg", self._node_build_kg)
        workflow.add_node("generate_question", self._node_generate_question)
        workflow.add_node("retrieve_docs", self._node_retrieve_docs)
        workflow.add_node("extract_facts", self._node_extract_facts)
        workflow.add_node("generate_answer", self._node_generate_answer)
        workflow.add_node("validate_quality", self._node_validate_quality)

        # Define edges (linear flow)
        workflow.set_entry_point("build_kg")
        workflow.add_edge("build_kg", "generate_question")
        workflow.add_edge("generate_question", "retrieve_docs")
        workflow.add_edge("retrieve_docs", "extract_facts")
        workflow.add_edge("extract_facts", "generate_answer")
        workflow.add_edge("generate_answer", "validate_quality")
        workflow.add_edge("validate_quality", END)

        return workflow

    def compile(self, checkpointer: Optional[Any] = None) -> Any:
        """
        Compile the graph with optional checkpoint support

        Args:
            checkpointer: Optional checkpointer (uses SqliteSaver if None and checkpoint_path set)

        Returns:
            Compiled graph
        """
        workflow = self.build_graph()

        # Setup checkpoint
        if checkpointer is None and self.checkpoint_path:
            from langgraph.checkpoint.sqlite import SqliteSaver
            checkpointer = SqliteSaver.from_conn_string(self.checkpoint_path)

        if checkpointer:
            return workflow.compile(checkpointer=checkpointer)
        else:
            return workflow.compile()

    # ==================== Node Functions ====================

    def _node_build_kg(self, state: SynthesisState) -> SynthesisState:
        """Phase 1: Build knowledge graph"""
        print("🔧 Phase 1: Building knowledge graph...")

        try:
            # Knowledge graph is already built in kg_builder
            # Just extract the components
            state["entity_index"] = self.kg_builder.entity_index
            state["relation_graph"] = self.kg_builder.relation_graph
            state["cross_doc_chains"] = [
                {
                    "gene1": t.gene1,
                    "disease": t.disease,
                    "gene2": t.gene2,
                    "documents": list(t.documents),
                    "docs_by_entity": {
                        k: list(v) for k, v in t.docs_by_entity.items()
                    }
                }
                for t in self.kg_builder.cross_doc_chains
            ]
            state["current_stage"] = "kg_built"

            print(f"  ✓ Entity index: {sum(len(v) for v in state['entity_index'].values())} entities")
            print(f"  ✓ Relation graph: {state['relation_graph'].number_of_edges()} edges")
            print(f"  ✓ Cross-doc chains: {len(state['cross_doc_chains'])} triangles")

        except Exception as e:
            state["errors"].append(f"Phase 1 failed: {e}")
            print(f"  ✗ Error: {e}")

        return state

    def _node_generate_question(self, state: SynthesisState) -> SynthesisState:
        """Phase 2: Generate cross-document question"""
        print("📝 Phase 2: Generating question...")

        try:
            # Sample entity triangle
            from src.agents.kg_builder import EntityTriangle
            import random

            chain_dicts = state["cross_doc_chains"]
            chain_dict = random.choice(chain_dicts)

            triangle = EntityTriangle(
                gene1=chain_dict["gene1"],
                disease=chain_dict["disease"],
                gene2=chain_dict["gene2"],
                documents=set(chain_dict["documents"]),
                docs_by_entity={
                    k: set(v) for k, v in chain_dict["docs_by_entity"].items()
                }
            )

            state["entity_chain"] = chain_dict

            # Generate question
            question_obj = self.question_generator.generate_question(
                entity_triangle=triangle
            )

            state["question"] = question_obj.question
            state["current_stage"] = "question_generated"

            print(f"  ✓ Question: {state['question'][:80]}...")

        except Exception as e:
            state["errors"].append(f"Phase 2 failed: {e}")
            print(f"  ✗ Error: {e}")

        return state

    def _node_retrieve_docs(self, state: SynthesisState) -> SynthesisState:
        """Phase 3: Retrieve documents with noise injection"""
        print("📚 Phase 3: Retrieving documents...")

        try:
            # Extract entities from question and entity chain
            entities = []
            if state["entity_chain"]:
                entities = [
                    state["entity_chain"]["gene1"],
                    state["entity_chain"]["disease"],
                    state["entity_chain"]["gene2"]
                ]

            # Retrieve context
            context = self.doc_retriever.retrieve_context(
                question=state["question"],
                entities=entities,
                num_gold_min=2,
                num_gold_max=3,
                num_noise=2
            )

            state["context"] = {
                "gold_papers": context.gold_papers,
                "noise_papers": context.noise_papers,
                "all_papers": context.all_papers,
                "gold_documents": context.gold_documents,
                "noise_documents": context.noise_documents,
                "num_gold_papers": context.num_gold_papers,
                "num_noise_papers": context.num_noise_papers
            }
            state["current_stage"] = "docs_retrieved"

            print(f"  ✓ Gold papers: {state['context']['num_gold_papers']}")
            print(f"  ✓ Noise papers: {state['context']['num_noise_papers']}")

        except Exception as e:
            state["errors"].append(f"Phase 3 failed: {e}")
            print(f"  ✗ Error: {e}")

        return state

    def _node_extract_facts(self, state: SynthesisState) -> SynthesisState:
        """Phase 4: Extract supporting facts"""
        print("🔍 Phase 4: Extracting supporting facts...")

        try:
            # Extract entities
            entities = []
            if state["entity_chain"]:
                entities = [
                    state["entity_chain"]["gene1"],
                    state["entity_chain"]["disease"],
                    state["entity_chain"]["gene2"]
                ]

            # Extract facts
            from src.data.xml_parser import SentencisedXMLParser
            xml_parser = SentencisedXMLParser("articles/Sentencised/")

            # Load gold documents
            gold_docs = state["context"]["gold_documents"]

            facts = self.fact_extractor.extract_supporting_facts(
                question=state["question"],
                entities=entities,
                gold_documents=gold_docs,
                strategy="entity_coverage"
            )

            state["supporting_facts"] = [f.to_dict() for f in facts]
            state["current_stage"] = "facts_extracted"

            print(f"  ✓ Extracted {len(facts)} supporting facts")

        except Exception as e:
            state["errors"].append(f"Phase 4 failed: {e}")
            print(f"  ✗ Error: {e}")

        return state

    def _node_generate_answer(self, state: SynthesisState) -> SynthesisState:
        """Phase 5: Generate CopyPaste answer"""
        print("✍️  Phase 5: Generating answer...")

        try:
            # Convert supporting facts back to objects
            facts = [
                SupportingFact(
                    pmcid=f["pmcid"],
                    sid=f["sid"],
                    text=f["text"],
                    entities=f["entities"],
                    has_relation=f["has_relation"]
                )
                for f in state["supporting_facts"]
            ]

            # Generate answer
            answer = self.answer_generator.generate_answer(
                question=state["question"],
                supporting_facts=facts,
                verify_evidence=True
            )

            state["synthetic_answer"] = {
                "question": answer.question,
                "reasoning": answer.reasoning,
                "final_answer": answer.final_answer,
                "evidence_copy_verified": answer.evidence_copy_verified,
                "verification_details": answer.verification_details
            }
            state["current_stage"] = "answer_generated"

            print(f"  ✓ Answer generated (evidence verified: {answer.evidence_copy_verified})")

        except Exception as e:
            state["errors"].append(f"Phase 5 failed: {e}")
            print(f"  ✗ Error: {e}")

        return state

    def _node_validate_quality(self, state: SynthesisState) -> SynthesisState:
        """Phase 6: Validate quality"""
        print("✅ Phase 6: Validating quality...")

        try:
            # Convert back to objects
            from src.agents.doc_retriever import RetrievedContext
            from src.agents.fact_extractor import SupportingFact
            from src.agents.answer_generator import SyntheticAnswer

            context_dict = state["context"]
            context = RetrievedContext(
                question=state["question"],
                entities=[],
                gold_papers=context_dict["gold_papers"],
                gold_documents=context_dict["gold_documents"],
                noise_papers=context_dict["noise_papers"],
                noise_documents=context_dict["noise_documents"],
                all_papers=context_dict["all_papers"],
                noise_strategy="",
                gold_paper_stats={},
                noise_paper_stats={}
            )

            facts = [
                SupportingFact(
                    pmcid=f["pmcid"],
                    sid=f["sid"],
                    text=f["text"],
                    entities=f["entities"],
                    has_relation=f["has_relation"]
                )
                for f in state["supporting_facts"]
            ]

            answer = SyntheticAnswer(
                question=state["question"],
                reasoning=state["synthetic_answer"]["reasoning"],
                final_answer=state["synthetic_answer"]["final_answer"],
                supporting_facts=state["supporting_facts"],
                evidence_copy_verified=state["synthetic_answer"]["evidence_copy_verified"]
            )

            # Get entities
            entities = []
            if state["entity_chain"]:
                entities = [
                    state["entity_chain"]["gene1"],
                    state["entity_chain"]["disease"],
                    state["entity_chain"]["gene2"]
                ]

            # Validate
            result = self.quality_controller.validate_sample(
                question=state["question"],
                entities=entities,
                context=context,
                supporting_facts=facts,
                answer=answer
            )

            state["quality_results"] = {
                "is_valid": result.is_valid,
                "status": result.status.value,
                "overall_score": result.metrics.overall_score,
                "dimensions_passed": result.metrics.dimensions_passed,
                "dimensions_failed": result.metrics.dimensions_failed,
                "issues": [
                    {
                        "dimension": i.dimension,
                        "severity": i.severity,
                        "message": i.message
                    }
                    for i in result.issues
                ]
            }
            state["is_valid"] = result.is_valid
            state["current_stage"] = "completed"

            if result.is_valid:
                print(f"  ✓ Quality passed (score: {result.metrics.overall_score:.2f})")
            else:
                print(f"  ✗ Quality failed (score: {result.metrics.overall_score:.2f})")
                for issue in result.issues:
                    print(f"      - {issue.dimension}: {issue.message}")

        except Exception as e:
            state["errors"].append(f"Phase 6 failed: {e}")
            print(f"  ✗ Error: {e}")
            state["is_valid"] = False

        return state

    # ==================== Utilities ====================

    def visualize(self, output_path: str = "synthesis_graph.png") -> None:
        """
        Visualize the state graph

        Args:
            output_path: Path to save visualization
        """
        try:
            from IPython.display import Image, display
            import mermaid

            graph = self.build_graph()

            # Get Mermaid representation
            mermaid_graph = graph.get_graph().draw_mermaid()

            # Save to file
            with open(output_path.replace('.png', '.mmd'), 'w') as f:
                f.write(mermaid_graph)

            print(f"✓ Graph visualization saved to {output_path.replace('.png', '.mmd')}")

            # Try to render as PNG
            try:
                img = Image(graph.get_graph().draw_mermaid_png())
                with open(output_path, 'wb') as f:
                    f.write(img)
                print(f"✓ Graph PNG saved to {output_path}")
            except:
                print("⚠️  PNG rendering requires mermaid-cli")

        except Exception as e:
            print(f"⚠️  Visualization failed: {e}")

    def export_mermaid(self, output_path: str = "synthesis_graph.mmd") -> None:
        """
        Export Mermaid graph definition

        Args:
            output_path: Path to save Mermaid file
        """
        try:
            graph = self.build_graph()
            mermaid_code = graph.get_graph().draw_mermaid()

            with open(output_path, 'w') as f:
                f.write(mermaid_code)

            print(f"✓ Mermaid graph exported to {output_path}")
        except Exception as e:
            print(f"⚠️  Export failed: {e}")


def create_initial_state(sample_id: str) -> SynthesisState:
    """
    Create initial state for synthesis

    Args:
        sample_id: Sample identifier

    Returns:
        Initial SynthesisState
    """
    return SynthesisState(
        # Phase 1 outputs
        entity_index=None,
        relation_graph=None,
        cross_doc_chains=None,

        # Phase 2 outputs
        entity_chain=None,
        question=None,

        # Phase 3 outputs
        context=None,

        # Phase 4 outputs
        supporting_facts=None,

        # Phase 5 outputs
        synthetic_answer=None,

        # Phase 6 outputs
        quality_results=None,
        is_valid=None,

        # Metadata
        errors=[],
        current_stage="initialized",
        sample_id=sample_id
    )


if __name__ == "__main__":
    # Test the synthesis graph
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    print("🔧 Building knowledge graph...")
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Create synthesis graph
    print("\n📊 Creating synthesis graph...")
    synthesis_graph = SynthesisGraph(kg_builder=kg_builder)

    # Visualize
    synthesis_graph.export_mermaid("data/interim/synthesis_graph.mmd")

    # Compile
    compiled_graph = synthesis_graph.compile(checkpoint_path="data/interim/checkpoints.db")

    # Run synthesis
    print("\n🚀 Running synthesis pipeline...")
    print("=" * 60)

    initial_state = create_initial_state("test_001")

    result = compiled_graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": "test_001"}}
    )

    print("\n" + "=" * 60)
    print("Synthesis Complete!")
    print("=" * 60)
    print(f"Status: {'✓ PASSED' if result['is_valid'] else '✗ FAILED'}")
    print(f"Stage: {result['current_stage']}")

    if result['quality_results']:
        print(f"Quality Score: {result['quality_results']['overall_score']:.2f}")
        print(f"Dimensions Passed: {result['quality_results']['dimensions_passed']}")

    if result['errors']:
        print(f"\nErrors: {result['errors']}")
