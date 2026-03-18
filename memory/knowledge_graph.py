
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import networkx as nx


class DSKnowledgeGraph:

    PERSIST_PATH = Path("shared/knowledge_graph.json")

    def __init__(self):
        self.graph = nx.DiGraph()
        self.created_at = datetime.now(timezone.utc).isoformat()

    # ══════════════════════════════════════════════════════════════════════════
    # CORE NODE API
    # ══════════════════════════════════════════════════════════════════════════

    def add_node(
        self,
        node_type: str,
        name: str,
        properties: dict[str, Any],
        agent: str = "system",
    ) -> str:
        """
        Add a node to the graph. Returns the node_id.
        
        node_type: one of dataset | feature | insight | experiment | model | issue
        name:      human-readable identifier
        properties: arbitrary metadata dict
        agent:     which agent created this node (provenance tracking)
        """
        node_id = f"{node_type}:{name}:{uuid.uuid4().hex[:8]}"
        self.graph.add_node(
            node_id,
            node_type=node_type,
            name=name,
            agent=agent,
            created_at=datetime.now(timezone.utc).isoformat(),
            **properties,
        )
        return node_id

    def add_edge(
        self,
        from_id: str,
        to_id: str,
        relationship: str,
        properties: dict[str, Any] | None = None,
    ):
        """
        Add a directed, typed edge between two nodes.
        
        relationship: DERIVED_FROM | DISCOVERED_BY | TRAINED_ON |
                      USES_FEATURE | PRODUCED | OUTPERFORMS | HAS_ISSUE
        """
        self.graph.add_edge(
            from_id,
            to_id,
            relationship=relationship,
            created_at=datetime.now(timezone.utc).isoformat(),
            **(properties or {}),
        )

    def find_nodes(self, node_type: str | None = None, **filters) -> list[dict]:
        """
        Query nodes by type and/or property values.
        
        Examples:
            kg.find_nodes("feature", recommended=True)
            kg.find_nodes("insight", stage="eda")
            kg.find_nodes("experiment")
        """
        results = []
        for node_id, data in self.graph.nodes(data=True):
            if node_type and data.get("node_type") != node_type:
                continue
            if all(data.get(k) == v for k, v in filters.items()):
                results.append({"id": node_id, **data})
        return results

    def get_neighbors(self, node_id: str, relationship: str | None = None) -> list[dict]:
        """
        Get all nodes connected FROM node_id (outgoing edges).
        Optionally filter by relationship type.
        """
        results = []
        for _, target_id, edge_data in self.graph.out_edges(node_id, data=True):
            if relationship and edge_data.get("relationship") != relationship:
                continue
            node_data = self.graph.nodes[target_id]
            results.append({"id": target_id, "edge": edge_data, **node_data})
        return results

    # ══════════════════════════════════════════════════════════════════════════
    # HIGH-LEVEL AGENT API
    # The agents use these methods, not the low-level graph API.
    # ══════════════════════════════════════════════════════════════════════════

    def write_dataset(self, agent: str, name: str, properties: dict) -> str:
        """Register a dataset in the graph. Returns node_id."""
        node_id = self.add_node("dataset", name, properties, agent=agent)
        print(f"  [KG] WRITE dataset:{name} by {agent}")
        return node_id

    def write_insight(
        self,
        agent: str,
        stage: str,
        finding: str,
        confidence: str = "medium",
        source_node_id: str | None = None,
    ) -> str:
        """
        Write an agent's discovery into the graph.
        Optionally link it to the entity it was discovered on.
        """
        node_id = self.add_node(
            "insight",
            f"{stage}_{uuid.uuid4().hex[:6]}",
            {"stage": stage, "finding": finding, "confidence": confidence},
            agent=agent,
        )
        if source_node_id:
            self.add_edge(node_id, source_node_id, "DISCOVERED_BY")
        print(f"  [KG] WRITE insight by {agent}: {finding[:60]}...")
        return node_id

    def write_feature(
        self,
        agent: str,
        name: str,
        transform: str,
        source_dataset_id: str,
        properties: dict | None = None,
    ) -> str:
        """Register an engineered feature and link it to its source dataset."""
        node_id = self.add_node(
            "feature",
            name,
            {"transform": transform, **(properties or {})},
            agent=agent,
        )
        self.add_edge(node_id, source_dataset_id, "DERIVED_FROM")
        print(f"  [KG] WRITE feature:{name} → DERIVED_FROM dataset")
        return node_id

    def write_experiment(
        self,
        agent: str,
        model_name: str,
        params: dict,
        metrics: dict,
        dataset_id: str,
        feature_ids: list[str] | None = None,
    ) -> str:
        """Register a training experiment with its metrics."""
        exp_id = self.add_node(
            "experiment",
            f"{model_name}_{uuid.uuid4().hex[:6]}",
            {"model_name": model_name, "params": params, "metrics": metrics},
            agent=agent,
        )
        self.add_edge(exp_id, dataset_id, "TRAINED_ON")
        for fid in (feature_ids or []):
            self.add_edge(exp_id, fid, "USES_FEATURE")
        print(f"  [KG] WRITE experiment:{model_name} metrics={metrics}")
        return exp_id

    def get_context_for_agent(self, stage: str) -> dict:
        """
        Build a rich context dict for an agent entering a pipeline stage.
        This replaces the pattern of "reading a file" — agents read the graph.
        
        Returns everything the agent needs to know:
          - What datasets exist
          - What features have been engineered
          - What insights prior agents discovered
          - What experiments have been run (if any)
        """
        context: dict[str, Any] = {
            "stage": stage,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }

        # Datasets
        datasets = self.find_nodes("dataset")
        context["datasets"] = [
            {k: v for k, v in d.items() if k not in ("node_type", "created_at")}
            for d in datasets
        ]

        # Insights from prior stages (ordered by creation time)
        insights = sorted(
            self.find_nodes("insight"),
            key=lambda x: x.get("created_at", ""),
        )
        context["prior_insights"] = [
            {"stage": i["stage"], "finding": i["finding"], "confidence": i["confidence"]}
            for i in insights
        ]

        # Features (if any engineered already)
        features = self.find_nodes("feature")
        context["features"] = [
            {k: v for k, v in f.items() if k not in ("node_type", "created_at")}
            for f in features
        ]

        # Best experiment so far (if any)
        experiments = self.find_nodes("experiment")
        if experiments:
            best = max(
                experiments,
                key=lambda x: x.get("metrics", {}).get("roc_auc", 0),
            )
            context["best_experiment"] = {
                "model": best.get("model_name"),
                "metrics": best.get("metrics"),
            }

        return context

    def get_lineage(self, node_id: str, depth: int = 3) -> dict:
        """
        Trace the full lineage of a node — what it was built from.
        Useful for the monitoring agent to understand what to re-run on drift.
        """
        visited = set()
        lineage = {"root": node_id, "path": []}

        def _trace(nid, current_depth):
            if current_depth == 0 or nid in visited:
                return
            visited.add(nid)
            node_data = dict(self.graph.nodes.get(nid, {}))
            node_data["id"] = nid
            lineage["path"].append(node_data)
            for predecessor in self.graph.predecessors(nid):
                _trace(predecessor, current_depth - 1)

        _trace(node_id, depth)
        return lineage

    def summary(self) -> dict:
        """Quick stats about the current graph state."""
        node_types: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("node_type", "unknown")
            node_types[t] = node_types.get(t, 0) + 1

        edge_types: dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            r = data.get("relationship", "unknown")
            edge_types[r] = edge_types.get(r, 0) + 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_types": node_types,
            "edge_types": edge_types,
        }

    # ══════════════════════════════════════════════════════════════════════════
    # PERSISTENCE — save/load as JSON
    # ══════════════════════════════════════════════════════════════════════════

    def save(self, path: Path | None = None) -> Path:
        """Serialize the graph to JSON. Nodes + edges + metadata."""
        target = path or self.PERSIST_PATH
        target.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "created_at": self.created_at,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "nodes": [
                {"id": n, **attrs}
                for n, attrs in self.graph.nodes(data=True)
            ],
            "edges": [
                {"from": u, "to": v, **attrs}
                for u, v, attrs in self.graph.edges(data=True)
            ],
        }
        target.write_text(json.dumps(data, indent=2, default=str))
        print(f"[KG] Saved → {target}  ({self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges)")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "DSKnowledgeGraph":
        """Load a persisted graph, or return a fresh one if none exists."""
        target = path or cls.PERSIST_PATH
        kg = cls()

        if not target.exists():
            print("[KG] No existing graph found — starting fresh.")
            return kg

        data = json.loads(target.read_text())
        kg.created_at = data.get("created_at", kg.created_at)

        for node in data.get("nodes", []):
            node_id = node.pop("id")
            kg.graph.add_node(node_id, **node)

        for edge in data.get("edges", []):
            from_id = edge.pop("from")
            to_id = edge.pop("to")
            kg.graph.add_edge(from_id, to_id, **edge)

        print(f"[KG] Loaded from {target} ({kg.graph.number_of_nodes()} nodes, {kg.graph.number_of_edges()} edges)")
        return kg

    def visualize_text(self) -> str:
        """ASCII representation of the graph — useful for debugging."""
        lines = ["Knowledge Graph State", "=" * 40]
        for node_type in ["dataset", "feature", "insight", "experiment", "model", "issue"]:
            nodes = self.find_nodes(node_type)
            if nodes:
                lines.append(f"\n[{node_type.upper()}S] ({len(nodes)})")
                for n in nodes:
                    lines.append(f"  • {n['name']}")
                    if n.get("finding"):
                        lines.append(f"    → {n['finding'][:80]}")
                    if n.get("metrics"):
                        lines.append(f"    → metrics: {n['metrics']}")
        lines.append(f"\nEdges: {self.graph.number_of_edges()}")
        for u, v, d in list(self.graph.edges(data=True))[:15]:
            u_name = self.graph.nodes[u].get("name", u)
            v_name = self.graph.nodes[v].get("name", v)
            lines.append(f"  {u_name} --[{d['relationship']}]--> {v_name}")
        return "\n".join(lines)