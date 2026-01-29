"""
Entity-Aware Knowledge Graph Builder

Loads expert annotations from ner_rel_fulltext_full.json and builds:
1. Entity index by type (GP, DS, OG)
2. Cross-document relation graph using NetworkX
3. Cross-document entity chains (triangles)
4. Graph statistics and visualizations

Usage:
    from src.agents.kg_builder import KnowledgeGraphBuilder

    builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    builder.build()

    # Access outputs
    entity_index = builder.entity_index
    relation_graph = builder.relation_graph
    chains = builder.cross_doc_chains

    # Export
    builder.export_graph("data/interim/relation_graph.gpickle")
    builder.export_statistics("data/interim/kg_stats.json")
"""

import json
import networkx as nx
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict, Counter
import pickle


@dataclass
class EntityTriangle:
    """Entity triangle (Gene-Disease-Gene pattern)"""
    gene1: str
    disease: str
    gene2: str
    documents: Set[str] = field(default_factory=set)
    docs_by_entity: Dict[str, Set[str]] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize docs_by_entity if not provided"""
        if not self.docs_by_entity:
            self.docs_by_entity = {
                self.gene1: set(),
                self.disease: set(),
                self.gene2: set()
            }

    @property
    def num_documents(self) -> int:
        """Number of unique documents"""
        return len(self.documents)

    @property
    def is_cross_document(self) -> bool:
        """Check if triangle spans multiple documents"""
        return self.num_documents >= 2


@dataclass
class GraphStatistics:
    """Knowledge graph statistics"""
    total_pmcids: int
    total_entities: int
    entity_counts: Dict[str, int]
    total_relations: int
    relation_counts: Dict[str, int]
    total_triangles: int
    cross_doc_triangles: int
    avg_entities_per_doc: float
    avg_relations_per_doc: float
    most_common_entities: Dict[str, List[Tuple[str, int]]]
    graph_density: float
    avg_clustering: float


class KnowledgeGraphBuilder:
    """
    Build entity-aware knowledge graph from Europe PMC annotations

    Features:
    - Build entity index by type (GP, DS, OG)
    - Construct relation graph using NetworkX
    - Detect cross-document entity chains
    - Export graph statistics and visualizations
    """

    def __init__(
        self,
        annotations_path: str = "annotations/JSON/ner_rel_fulltext_full.json"
    ):
        """
        Initialize knowledge graph builder

        Args:
            annotations_path: Path to annotations JSON file
        """
        self.annotations_path = Path(annotations_path)

        if not self.annotations_path.exists():
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

        # Load annotations
        with open(self.annotations_path, 'r') as f:
            self.annotations = json.load(f)

        # Initialize outputs
        self.entity_index: Dict[str, Dict[str, Set[str]]] = {
            "GP": {},
            "DS": {},
            "OG": {}
        }
        self.relation_graph: nx.Graph = nx.Graph()
        self.cross_doc_chains: List[EntityTriangle] = []

        # Track PMC IDs
        self.pmcids: List[str] = list(self.annotations.keys())

    def build(self) -> None:
        """
        Build complete knowledge graph

        Steps:
        1. Build entity index
        2. Build relation graph
        3. Find cross-document entity chains
        """
        print(f"🔧 Building knowledge graph from {len(self.pmcids)} documents...")

        # Step 1: Build entity index
        self._build_entity_index()
        print(f"  ✓ Entity index built: {self._count_entities()} entities")

        # Step 2: Build relation graph
        self._build_relation_graph()
        print(f"  ✓ Relation graph built: {self.relation_graph.number_of_edges()} edges")

        # Step 3: Find cross-document chains
        self._find_cross_doc_chains()
        print(f"  ✓ Found {len(self.cross_doc_chains)} entity triangles")

        print(f"\n✓ Knowledge graph construction complete!\n")

    def _build_entity_index(self) -> None:
        """
        Build entity index: entity_type -> entity_text -> {PMCIDs}

        For example:
        {
            "GP": {
                "BRCA1": {"PMC1234567", "PMC2345678"},
                "TP53": {...}
            },
            "DS": {
                "breast cancer": {...}
            }
        }
        """
        for pmcid in self.pmcids:
            doc_data = self.annotations[pmcid]
            annotations = doc_data.get("annotations", [])

            for ann in annotations:
                ner_list = ann.get("ner") or []

                for ner in ner_list:
                    if len(ner) >= 4:
                        start, end, text, etype = ner[0], ner[1], ner[2], ner[3]

                        # Add to entity index
                        if etype in self.entity_index:
                            if text not in self.entity_index[etype]:
                                self.entity_index[etype][text] = set()
                            self.entity_index[etype][text].add(pmcid)

    def _build_relation_graph(self) -> None:
        """
        Build relation graph using NetworkX

        Nodes: Entities (genes, diseases, organisms)
        Edges: Relations (YGD, NGD, AMB)
        Attributes: pmcid, sid, relation_type
        """
        for pmcid in self.pmcids:
            doc_data = self.annotations[pmcid]
            annotations = doc_data.get("annotations", [])

            for ann in annotations:
                rel = ann.get("rel")

                # Skip if no relation
                if not rel or rel == "null":
                    continue

                # Extract entities
                ner_list = ann.get("ner") or []
                entities = [ner[2] for ner in ner_list if len(ner) >= 4]

                # Create edges between entities
                # Note: This assumes binary relations between first two entities
                if len(entities) >= 2:
                    entity1 = entities[0]
                    entity2 = entities[1]

                    # Add nodes with type info
                    if len(ner_list) >= 2:
                        type1 = ner_list[0][3] if len(ner_list[0]) >= 4 else "UNKNOWN"
                        type2 = ner_list[1][3] if len(ner_list[1]) >= 4 else "UNKNOWN"

                        self.relation_graph.add_node(entity1, type=type1)
                        self.relation_graph.add_node(entity2, type=type2)

                    # Add edge
                    if self.relation_graph.has_edge(entity1, entity2):
                        # Edge exists, add this document
                        self.relation_graph[entity1][entity2]["pmcids"].add(pmcid)
                        self.relation_graph[entity1][entity2]["relations"].append(rel)
                    else:
                        # New edge
                        self.relation_graph.add_edge(
                            entity1,
                            entity2,
                            relation=rel,
                            pmcids={pmcid},
                            relations=[rel],
                            sid=ann.get("sid")
                        )

    def _find_cross_doc_chains(self) -> None:
        """
        Find cross-document entity chains (triangles)

        Identifies patterns like Gene1-Disease-Gene2 that span multiple documents.
        These are useful for generating cross-document reasoning questions.
        """
        triangles = []

        # Get all gene nodes
        gene_nodes = [
            n for n in self.relation_graph.nodes()
            if self.relation_graph.nodes[n].get("type") == "GP"
        ]

        # For each gene, find connected diseases, then other genes
        for gene1 in gene_nodes:
            # Find connected diseases
            disease_neighbors = [
                n for n in self.relation_graph.neighbors(gene1)
                if self.relation_graph.nodes[n].get("type") == "DS"
            ]

            for disease in disease_neighbors:
                # Find other genes connected to this disease
                other_genes = [
                    n for n in self.relation_graph.neighbors(disease)
                    if self.relation_graph.nodes[n].get("type") == "GP" and n != gene1
                ]

                for gene2 in other_genes:
                    # Get documents for each entity
                    docs_gene1 = self.entity_index["GP"].get(gene1, set())
                    docs_disease = self.entity_index["DS"].get(disease, set())
                    docs_gene2 = self.entity_index["GP"].get(gene2, set())

                    # Combine all documents
                    all_docs = docs_gene1 | docs_disease | docs_gene2

                    # Only keep triangles spanning multiple documents
                    if len(all_docs) >= 2:
                        triangle = EntityTriangle(
                            gene1=gene1,
                            disease=disease,
                            gene2=gene2,
                            documents=all_docs,
                            docs_by_entity={
                                gene1: docs_gene1,
                                disease: docs_disease,
                                gene2: docs_gene2
                            }
                        )
                        triangles.append(triangle)

        self.cross_doc_chains = triangles

    def get_entity_documents(self, entity_text: str, entity_type: str) -> Set[str]:
        """
        Get PMCIDs containing a specific entity

        Args:
            entity_text: Entity text
            entity_type: Entity type (GP, DS, OG)

        Returns:
            Set of PMCIDs
        """
        if entity_type not in self.entity_index:
            return set()

        return self.entity_index[entity_type].get(entity_text, set())

    def get_cross_doc_triangles(
        self,
        min_docs: int = 2,
        max_docs: Optional[int] = None
    ) -> List[EntityTriangle]:
        """
        Get cross-document triangles with filtering

        Args:
            min_docs: Minimum number of documents
            max_docs: Maximum number of documents (None for no limit)

        Returns:
            List of EntityTriangle objects
        """
        triangles = self.cross_doc_chains

        if min_docs > 2:
            triangles = [t for t in triangles if t.num_documents >= min_docs]

        if max_docs is not None:
            triangles = [t for t in triangles if t.num_documents <= max_docs]

        return triangles

    def get_statistics(self) -> GraphStatistics:
        """
        Compute graph statistics

        Returns:
            GraphStatistics object
        """
        # Count entities
        entity_counts = {
            etype: len(entities)
            for etype, entities in self.entity_index.items()
        }
        total_entities = sum(entity_counts.values())

        # Count relations
        relation_counts = defaultdict(int)
        for u, v, data in self.relation_graph.edges(data=True):
            for rel in data.get("relations", []):
                relation_counts[rel] += 1
        total_relations = self.relation_graph.number_of_edges()

        # Calculate averages
        avg_entities_per_doc = total_entities / len(self.pmcids) if self.pmcids else 0
        avg_relations_per_doc = total_relations / len(self.pmcids) if self.pmcids else 0

        # Most common entities
        most_common_entities = {}
        for etype in ["GP", "DS", "OG"]:
            entities = self.entity_index[etype]
            most_common = Counter(
                {e: len(docs) for e, docs in entities.items()}
            ).most_common(10)
            most_common_entities[etype] = most_common

        # Graph metrics
        graph_density = nx.density(self.relation_graph) if self.relation_graph.number_of_nodes() > 0 else 0

        avg_clustering = 0
        try:
            avg_clustering = nx.average_clustering(self.relation_graph)
        except:
            pass

        return GraphStatistics(
            total_pmcids=len(self.pmcids),
            total_entities=total_entities,
            entity_counts=entity_counts,
            total_relations=total_relations,
            relation_counts=dict(relation_counts),
            total_triangles=len(self.cross_doc_chains),
            cross_doc_triangles=len([t for t in self.cross_doc_chains if t.is_cross_document]),
            avg_entities_per_doc=avg_entities_per_doc,
            avg_relations_per_doc=avg_relations_per_doc,
            most_common_entities=most_common_entities,
            graph_density=graph_density,
            avg_clustering=avg_clustering
        )

    def export_graph(self, output_path: str) -> None:
        """
        Export relation graph to GPickle file

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(self.relation_graph, f)

        print(f"✓ Graph exported to {output_path}")

    def export_entity_index(self, output_path: str) -> None:
        """
        Export entity index to JSON

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert sets to lists for JSON serialization
        serializable_index = {}
        for etype, entities in self.entity_index.items():
            serializable_index[etype] = {
                entity: list(docs)
                for entity, docs in entities.items()
            }

        with open(output_path, 'w') as f:
            json.dump(serializable_index, f, indent=2)

        print(f"✓ Entity index exported to {output_path}")

    def export_cross_doc_chains(self, output_path: str) -> None:
        """
        Export cross-document chains to JSON

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        chains_data = []
        for triangle in self.cross_doc_chains:
            chain_dict = {
                "gene1": triangle.gene1,
                "disease": triangle.disease,
                "gene2": triangle.gene2,
                "documents": list(triangle.documents),
                "docs_by_entity": {
                    k: list(v)
                    for k, v in triangle.docs_by_entity.items()
                },
                "num_documents": triangle.num_documents,
                "is_cross_document": triangle.is_cross_document
            }
            chains_data.append(chain_dict)

        with open(output_path, 'w') as f:
            json.dump(chains_data, f, indent=2)

        print(f"✓ Cross-document chains exported to {output_path}")

    def export_statistics(self, output_path: str) -> None:
        """
        Export statistics to JSON

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        stats = self.get_statistics()

        # Convert to dict
        stats_dict = {
            "total_pmcids": stats.total_pmcids,
            "total_entities": stats.total_entities,
            "entity_counts": stats.entity_counts,
            "total_relations": stats.total_relations,
            "relation_counts": stats.relation_counts,
            "total_triangles": stats.total_triangles,
            "cross_doc_triangles": stats.cross_doc_triangles,
            "avg_entities_per_doc": stats.avg_entities_per_doc,
            "avg_relations_per_doc": stats.avg_relations_per_doc,
            "most_common_entities": {
                k: [(e, c) for e, c in v]
                for k, v in stats.most_common_entities.items()
            },
            "graph_density": stats.graph_density,
            "avg_clustering": stats.avg_clustering
        }

        with open(output_path, 'w') as f:
            json.dump(stats_dict, f, indent=2)

        print(f"✓ Statistics exported to {output_path}")

    def _count_entities(self) -> int:
        """Count total entities in index"""
        return sum(len(entities) for entities in self.entity_index.values())


if __name__ == "__main__":
    # Test the knowledge graph builder
    builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    builder.build()

    # Get statistics
    stats = builder.get_statistics()
    print("\n" + "=" * 60)
    print("Knowledge Graph Statistics")
    print("=" * 60)
    print(f"Total PMCIDs: {stats.total_pmcids}")
    print(f"Total Entities: {stats.total_entities}")
    print(f"  By Type: {stats.entity_counts}")
    print(f"Total Relations: {stats.total_relations}")
    print(f"  By Type: {stats.relation_counts}")
    print(f"Total Triangles: {stats.total_triangles}")
    print(f"Cross-Doc Triangles: {stats.cross_doc_triangles}")
    print(f"Graph Density: {stats.graph_density:.4f}")
    print(f"Avg Clustering: {stats.avg_clustering:.4f}")

    # Export outputs
    builder.export_entity_index("data/interim/entity_index.json")
    builder.export_graph("data/interim/relation_graph.gpickle")
    builder.export_cross_doc_chains("data/interim/cross_doc_chains.json")
    builder.export_statistics("data/interim/kg_stats.json")
