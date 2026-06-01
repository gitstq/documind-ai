"""Knowledge graph builder and visualizer."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx

from documind.models import Entity, Relationship


class KnowledgeGraphBuilder:
    """Builder for knowledge graphs from extracted entities and relationships."""

    def __init__(self):
        """Initialize the knowledge graph builder."""
        self.graph = nx.DiGraph()

    def build(self, entities: List[Entity], relationships: List[Relationship]) -> nx.DiGraph:
        """Build a knowledge graph from entities and relationships.

        Args:
            entities: List of extracted entities.
            relationships: List of relationships between entities.

        Returns:
            NetworkX directed graph.
        """
        self.graph = nx.DiGraph()

        # Add entity nodes
        for entity in entities:
            self.graph.add_node(
                entity.name,
                type=entity.type.value,
                occurrences=entity.occurrences,
                metadata=entity.metadata,
            )

        # Add relationship edges
        for rel in relationships:
            if rel.source in self.graph and rel.target in self.graph:
                self.graph.add_edge(
                    rel.source,
                    rel.target,
                    relation_type=rel.relation_type,
                    confidence=rel.confidence,
                    evidence=rel.evidence,
                )

        return self.graph

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph.

        Returns:
            Dictionary with graph statistics.
        """
        if not self.graph:
            return {"nodes": 0, "edges": 0}

        stats = {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
            "is_connected": nx.is_weakly_connected(self.graph),
        }

        # Get entity type distribution
        type_counts = {}
        for node, data in self.graph.nodes(data=True):
            entity_type = data.get("type", "unknown")
            type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        stats["entity_types"] = type_counts

        # Get most connected entities
        if self.graph.number_of_nodes() > 0:
            degrees = dict(self.graph.degree())
            top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
            stats["most_connected"] = [{"entity": n, "connections": d} for n, d in top_nodes]

        return stats

    def get_related_entities(self, entity_name: str, depth: int = 1) -> List[Dict[str, Any]]:
        """Get entities related to a given entity.

        Args:
            entity_name: Name of the entity.
            depth: How many hops to traverse.

        Returns:
            List of related entities with relationship info.
        """
        if entity_name not in self.graph:
            return []

        related = []

        # Get direct neighbors
        for neighbor in nx.single_source_shortest_path_length(
            self.graph, entity_name, cutoff=depth
        ):
            if neighbor != entity_name:
                path = nx.shortest_path(self.graph, entity_name, neighbor)
                relations = []

                # Get relationships along the path
                for i in range(len(path) - 1):
                    edge_data = self.graph.get_edge_data(path[i], path[i + 1])
                    if edge_data:
                        relations.append(edge_data.get("relation_type", "related_to"))

                related.append({
                    "entity": neighbor,
                    "distance": len(path) - 1,
                    "relations": relations,
                    "type": self.graph.nodes[neighbor].get("type", "unknown"),
                })

        return related

    def find_paths(self, source: str, target: str, max_length: int = 3) -> List[List[str]]:
        """Find paths between two entities.

        Args:
            source: Source entity name.
            target: Target entity name.
            max_length: Maximum path length.

        Returns:
            List of paths (each path is a list of entity names).
        """
        if source not in self.graph or target not in self.graph:
            return []

        try:
            paths = list(
                nx.all_simple_paths(
                    self.graph, source, target, cutoff=max_length
                )
            )
            return paths
        except nx.NetworkXNoPath:
            return []

    def export_to_json(self, output_path: Union[str, Path]) -> None:
        """Export the knowledge graph to JSON format.

        Args:
            output_path: Path to save the JSON file.
        """
        data = {
            "nodes": [
                {
                    "id": node,
                    "name": node,
                    **data
                }
                for node, data in self.graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    **data
                }
                for u, v, data in self.graph.edges(data=True)
            ],
            "stats": self.get_graph_stats(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def export_to_graphml(self, output_path: Union[str, Path]) -> None:
        """Export the knowledge graph to GraphML format.

        Args:
            output_path: Path to save the GraphML file.
        """
        nx.write_graphml(self.graph, output_path)

    def visualize(
        self,
        output_path: Union[str, Path],
        figsize: Tuple[int, int] = (16, 12),
        node_size: int = 2000,
        font_size: int = 8,
        title: str = "Knowledge Graph",
    ) -> None:
        """Visualize the knowledge graph.

        Args:
            output_path: Path to save the visualization.
            figsize: Figure size as (width, height).
            node_size: Size of nodes.
            font_size: Font size for labels.
            title: Title of the graph.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            raise ImportError(
                "matplotlib is required for visualization. "
                "Install with: pip install matplotlib"
            )

        if self.graph.number_of_nodes() == 0:
            print("Cannot visualize empty graph")
            return

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        # Use spring layout for positioning
        pos = nx.spring_layout(self.graph, k=2, iterations=50, seed=42)

        # Define colors for different entity types
        type_colors = {
            "person": "#FF6B6B",
            "organization": "#4ECDC4",
            "location": "#45B7D1",
            "date": "#FFA07A",
            "money": "#98D8C8",
            "product": "#F7DC6F",
            "event": "#BB8FCE",
            "concept": "#85C1E2",
            "keyword": "#F8B739",
            "other": "#BDC3C7",
        }

        # Get node colors
        node_colors = []
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get("type", "other")
            node_colors.append(type_colors.get(node_type, "#BDC3C7"))

        # Draw nodes
        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_color=node_colors,
            node_size=node_size,
            alpha=0.9,
            ax=ax,
        )

        # Draw edges
        nx.draw_networkx_edges(
            self.graph,
            pos,
            edge_color="#95A5A6",
            arrows=True,
            arrowsize=15,
            arrowstyle="->",
            width=1.5,
            alpha=0.7,
            ax=ax,
        )

        # Draw labels
        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=font_size,
            font_weight="bold",
            ax=ax,
        )

        # Add legend
        legend_elements = [
            mpatches.Patch(color=color, label=entity_type.title())
            for entity_type, color in type_colors.items()
        ]
        ax.legend(
            handles=legend_elements,
            loc="upper left",
            bbox_to_anchor=(1, 1),
            title="Entity Types",
        )

        # Set title and remove axis
        ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
        ax.axis("off")

        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()

    def to_dict(self) -> Dict[str, Any]:
        """Convert the knowledge graph to a dictionary.

        Returns:
            Dictionary representation of the graph.
        """
        return {
            "nodes": [
                {"id": node, "name": node, **data}
                for node, data in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **data}
                for u, v, data in self.graph.edges(data=True)
            ],
            "stats": self.get_graph_stats(),
        }
