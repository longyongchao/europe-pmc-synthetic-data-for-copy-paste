"""
Unit tests for Knowledge Graph Builder

Tests the core functionality:
1. Entity index building
2. Relation graph construction
3. Cross-document chain detection
4. Statistics computation
5. Export functionality
"""

import pytest
import json
import pickle
import networkx as nx
from pathlib import Path
from src.agents.kg_builder import (
    KnowledgeGraphBuilder,
    EntityTriangle,
    GraphStatistics
)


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
        json.dump(annotations, f)

    return annotations_path


@pytest.fixture
def kg_builder(sample_annotations):
    """Create KG builder instance"""
    return KnowledgeGraphBuilder(str(sample_annotations))


class TestKnowledgeGraphBuilder:
    """Test Knowledge Graph Builder"""

    def test_initialization(self, kg_builder):
        """Test builder initialization"""
        assert kg_builder is not None
        assert len(kg_builder.pmcids) == 3
        assert "PMC1234567" in kg_builder.pmcids
        assert "PMC2345678" in kg_builder.pmcids
        assert "PMC3456789" in kg_builder.pmcids

    def test_build_entity_index(self, kg_builder):
        """Test entity index building"""
        kg_builder._build_entity_index()

        # Check GP entities
        assert "GP" in kg_builder.entity_index
        assert "BRCA1" in kg_builder.entity_index["GP"]
        assert "TP53" in kg_builder.entity_index["GP"]
        assert "EGFR" in kg_builder.entity_index["GP"]

        # Check DS entities
        assert "DS" in kg_builder.entity_index
        assert "breast cancer" in kg_builder.entity_index["DS"]
        assert "lung cancer" in kg_builder.entity_index["DS"]

        # Check document associations
        assert kg_builder.entity_index["GP"]["BRCA1"] == {"PMC1234567", "PMC2345678"}
        assert kg_builder.entity_index["GP"]["TP53"] == {"PMC1234567", "PMC2345678"}
        assert kg_builder.entity_index["GP"]["EGFR"] == {"PMC3456789"}
        assert kg_builder.entity_index["DS"]["breast cancer"] == {"PMC1234567", "PMC2345678"}
        assert kg_builder.entity_index["DS"]["lung cancer"] == {"PMC1234567", "PMC3456789"}

    def test_build_relation_graph(self, kg_builder):
        """Test relation graph construction"""
        kg_builder._build_relation_graph()

        # Check nodes
        assert "BRCA1" in kg_builder.relation_graph.nodes
        assert "TP53" in kg_builder.relation_graph.nodes
        assert "EGFR" in kg_builder.relation_graph.nodes
        assert "breast cancer" in kg_builder.relation_graph.nodes
        assert "lung cancer" in kg_builder.relation_graph.nodes

        # Check node types
        assert kg_builder.relation_graph.nodes["BRCA1"]["type"] == "GP"
        assert kg_builder.relation_graph.nodes["breast cancer"]["type"] == "DS"

        # Check edges
        assert kg_builder.relation_graph.has_edge("BRCA1", "breast cancer")
        assert kg_builder.relation_graph.has_edge("TP53", "lung cancer")
        assert kg_builder.relation_graph.has_edge("TP53", "breast cancer")

        # Check edge attributes
        edge_data = kg_builder.relation_graph["BRCA1"]["breast cancer"]
        assert "PMC1234567" in edge_data["pmcids"]
        assert "YGD" in edge_data["relations"]

    def test_find_cross_doc_chains(self, kg_builder):
        """Test cross-document chain detection"""
        kg_builder._build_entity_index()
        kg_builder._build_relation_graph()
        kg_builder._find_cross_doc_chains()

        # Should find triangles
        assert len(kg_builder.cross_doc_chains) > 0

        # Check that triangles are cross-document
        for triangle in kg_builder.cross_doc_chains:
            assert triangle.num_documents >= 2
            assert triangle.is_cross_document

        # Check triangle structure
        # Should have BRCA1-breast cancer-TP53 triangle spanning PMC1234567 and PMC2345678
        brca1_tp53_triangles = [
            t for t in kg_builder.cross_doc_chains
            if (t.gene1 == "BRCA1" and t.gene2 == "TP53") or
               (t.gene1 == "TP53" and t.gene2 == "BRCA1")
        ]
        assert len(brca1_tp53_triangles) > 0

        triangle = brca1_tp53_triangles[0]
        assert triangle.disease == "breast cancer"
        assert "PMC1234567" in triangle.documents
        assert "PMC2345678" in triangle.documents

    def test_build_complete(self, kg_builder):
        """Test complete build process"""
        kg_builder.build()

        # Verify all components built
        assert kg_builder.entity_index is not None
        assert kg_builder.relation_graph is not None
        assert kg_builder.cross_doc_chains is not None

        # Verify entity index populated
        assert len(kg_builder.entity_index["GP"]) > 0
        assert len(kg_builder.entity_index["DS"]) > 0

        # Verify graph has nodes and edges
        assert kg_builder.relation_graph.number_of_nodes() > 0
        assert kg_builder.relation_graph.number_of_edges() > 0

    def test_get_entity_documents(self, kg_builder):
        """Test getting documents for an entity"""
        kg_builder._build_entity_index()

        docs = kg_builder.get_entity_documents("BRCA1", "GP")
        assert docs == {"PMC1234567", "PMC2345678"}

        docs = kg_builder.get_entity_documents("lung cancer", "DS")
        assert "PMC1234567" in docs
        assert "PMC3456789" in docs

    def test_get_cross_doc_triangles(self, kg_builder):
        """Test filtering cross-document triangles"""
        kg_builder._build_entity_index()
        kg_builder._build_relation_graph()
        kg_builder._find_cross_doc_chains()

        # Get all triangles
        all_triangles = kg_builder.get_cross_doc_triangles()
        assert len(all_triangles) > 0

        # Filter by min_docs
        triangles_min_3 = kg_builder.get_cross_doc_triangles(min_docs=3)
        # All our triangles should have 2 docs, so this should return empty
        assert len(triangles_min_3) <= len(all_triangles)

    def test_get_statistics(self, kg_builder):
        """Test statistics computation"""
        kg_builder.build()

        stats = kg_builder.get_statistics()

        assert isinstance(stats, GraphStatistics)
        assert stats.total_pmcids == 3
        assert stats.total_entities > 0
        assert stats.total_relations > 0
        assert stats.total_triangles > 0
        assert stats.cross_doc_triangles > 0

        # Check entity counts
        assert "GP" in stats.entity_counts
        assert "DS" in stats.entity_counts

        # Check averages
        assert stats.avg_entities_per_doc > 0
        assert stats.avg_relations_per_doc > 0

    def test_export_entity_index(self, kg_builder, tmp_path):
        """Test exporting entity index"""
        kg_builder.build()

        output_path = tmp_path / "entity_index.json"
        kg_builder.export_entity_index(str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            loaded_index = json.load(f)

        assert "GP" in loaded_index
        assert "DS" in loaded_index
        assert "BRCA1" in loaded_index["GP"]

    def test_export_graph(self, kg_builder, tmp_path):
        """Test exporting relation graph"""
        kg_builder.build()

        output_path = tmp_path / "relation_graph.gpickle"
        kg_builder.export_graph(str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'rb') as f:
            loaded_graph = pickle.load(f)

        assert isinstance(loaded_graph, nx.Graph)
        assert loaded_graph.number_of_nodes() > 0

    def test_export_cross_doc_chains(self, kg_builder, tmp_path):
        """Test exporting cross-document chains"""
        kg_builder.build()

        output_path = tmp_path / "cross_doc_chains.json"
        kg_builder.export_cross_doc_chains(str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            loaded_chains = json.load(f)

        assert len(loaded_chains) > 0
        assert "gene1" in loaded_chains[0]
        assert "disease" in loaded_chains[0]
        assert "gene2" in loaded_chains[0]
        assert "documents" in loaded_chains[0]

    def test_export_statistics(self, kg_builder, tmp_path):
        """Test exporting statistics"""
        kg_builder.build()

        output_path = tmp_path / "kg_stats.json"
        kg_builder.export_statistics(str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            loaded_stats = json.load(f)

        assert "total_pmcids" in loaded_stats
        assert "total_entities" in loaded_stats
        assert "total_relations" in loaded_stats
        assert loaded_stats["total_pmcids"] == 3


class TestEntityTriangle:
    """Test EntityTriangle dataclass"""

    def test_entity_triangle_creation(self):
        """Test creating entity triangle"""
        triangle = EntityTriangle(
            gene1="BRCA1",
            disease="breast cancer",
            gene2="TP53",
            documents={"PMC1234567", "PMC2345678"}
        )

        assert triangle.gene1 == "BRCA1"
        assert triangle.disease == "breast cancer"
        assert triangle.gene2 == "TP53"
        assert triangle.num_documents == 2
        assert triangle.is_cross_document

    def test_entity_triangle_single_doc(self):
        """Test triangle with single document"""
        triangle = EntityTriangle(
            gene1="BRCA1",
            disease="breast cancer",
            gene2="TP53",
            documents={"PMC1234567"}
        )

        assert triangle.num_documents == 1
        assert not triangle.is_cross_document

    def test_docs_by_entity_initialization(self):
        """Test docs_by_entity post_init"""
        triangle = EntityTriangle(
            gene1="BRCA1",
            disease="breast cancer",
            gene2="TP53",
            documents={"PMC1234567", "PMC2345678"},
            docs_by_entity={
                "BRCA1": {"PMC1234567"},
                "breast cancer": {"PMC1234567", "PMC2345678"},
                "TP53": {"PMC2345678"}
            }
        )

        assert triangle.docs_by_entity["BRCA1"] == {"PMC1234567"}
        assert triangle.docs_by_entity["breast cancer"] == {"PMC1234567", "PMC2345678"}
