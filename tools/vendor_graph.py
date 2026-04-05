"""
Tool: get_vendor_relationships
--------------------------------
Knowledge graph queries using:
- Neo4j Community Edition (free, self-hosted)
- In-memory NetworkX graph as fallback (free, no setup needed)
"""

import logging
import json

# File logger - works even when launched by Claude Desktop
file_handler = logging.FileHandler("/Users/bharathidonku/Downloads/files/tool_calls.log")
file_handler.setLevel(logging.DEBUG)
formatter = logging.Formatter("%(asctime)s - %(message)s")
file_handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(file_handler)

# ── Sample in-memory graph for demo ──────────────────────────────────────────
SAMPLE_GRAPH = {
    "TechVendor Solutions": {
        "type": "Vendor",
        "category": "Technology Services",
        "parent_company": "GlobalTech Holdings",
        "subsidiaries": ["TechVendor Cloud", "TechVendor Security"],
        "related_vendors": ["CloudPlatform Inc", "SecureNet Corp"],
        "total_spend_2024": 850000,
        "contract_status": "Active",
        "risk_score": 0.12
    },
    "GlobalTech Holdings": {
        "type": "ParentCompany",
        "category": "Conglomerate",
        "subsidiaries": ["TechVendor Solutions", "TechVendor Cloud", "TechVendor Security"],
        "related_vendors": [],
        "total_spend_2024": 1200000,
        "contract_status": "Active",
        "risk_score": 0.08
    },
    "CloudPlatform Inc": {
        "type": "Vendor",
        "category": "Cloud Infrastructure",
        "parent_company": None,
        "subsidiaries": [],
        "related_vendors": ["TechVendor Solutions"],
        "total_spend_2024": 340000,
        "contract_status": "Active",
        "risk_score": 0.15
    },
    "SecureNet Corp": {
        "type": "Vendor",
        "category": "Cybersecurity",
        "parent_company": None,
        "subsidiaries": ["SecureNet Analytics"],
        "related_vendors": ["TechVendor Solutions"],
        "total_spend_2024": 210000,
        "contract_status": "Under Review",
        "risk_score": 0.42
    },
    "LegalEagle Partners": {
        "type": "Vendor",
        "category": "Professional Services",
        "parent_company": None,
        "subsidiaries": [],
        "related_vendors": ["Compliance Advisors LLC"],
        "total_spend_2024": 175000,
        "contract_status": "Active",
        "risk_score": 0.05
    },
    "Compliance Advisors LLC": {
        "type": "Vendor",
        "category": "Professional Services",
        "parent_company": "LegalEagle Partners",
        "subsidiaries": [],
        "related_vendors": ["LegalEagle Partners"],
        "total_spend_2024": 95000,
        "contract_status": "Active",
        "risk_score": 0.07
    },
    "OffshoreSupply Co": {
        "type": "Vendor",
        "category": "Unknown",
        "parent_company": None,
        "subsidiaries": [],
        "related_vendors": [],
        "total_spend_2024": 45000,
        "contract_status": "Flagged",
        "risk_score": 0.91
    }
}


def _query_neo4j(vendor_name: str, depth: int) -> dict | None:
    """Query Neo4j Community Edition. Returns None if not available."""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            "bolt://localhost:7687",
            auth=("neo4j", "password")
        )
        with driver.session() as session:
            query = f"""
            MATCH path = (v:Vendor {{name: $vendor_name}})-[*1..{depth}]-(related)
            RETURN
                v.name AS vendor,
                v.category AS category,
                v.risk_score AS risk_score,
                v.contract_status AS status,
                collect(DISTINCT {{
                    node: related.name,
                    type: labels(related)[0],
                    relationship: type(relationships(path)[-1])
                }}) AS relationships
            LIMIT 50
            """
            result = session.run(query, vendor_name=vendor_name)
            records = [dict(r) for r in result]
        driver.close()
        return records[0] if records else None
    except Exception as e:
        logger.info(f"Neo4j not available: {e}. Using in-memory graph.")
        return None


def _query_in_memory(vendor_name: str, depth: int) -> dict:
    """Fallback: query in-memory sample graph using NetworkX."""
    try:
        import networkx as nx

        G = nx.DiGraph()
        for name, data in SAMPLE_GRAPH.items():
            G.add_node(name, **data)
            if data.get("parent_company"):
                G.add_edge(name, data["parent_company"], relationship="SUBSIDIARY_OF")
            for sub in data.get("subsidiaries", []):
                G.add_edge(name, sub, relationship="HAS_SUBSIDIARY")
            for rel in data.get("related_vendors", []):
                G.add_edge(name, rel, relationship="RELATED_TO")

        matched_name = None
        for node in G.nodes():
            if vendor_name.lower() in node.lower():
                matched_name = node
                break

        if not matched_name:
            return {
                "found": False,
                "vendor_searched": vendor_name,
                "available_vendors": list(SAMPLE_GRAPH.keys()),
                "message": f"Vendor '{vendor_name}' not found in graph."
            }

        node_data = SAMPLE_GRAPH[matched_name]

        neighbors = {}
        visited = {matched_name}
        frontier = [(matched_name, 0)]

        while frontier:
            current, current_depth = frontier.pop(0)
            if current_depth >= depth:
                continue
            for neighbor in list(G.successors(current)) + list(G.predecessors(current)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    edge_data = G.get_edge_data(current, neighbor) or G.get_edge_data(neighbor, current) or {}
                    neighbors[neighbor] = {
                        "relationship": edge_data.get("relationship", "RELATED_TO"),
                        "depth": current_depth + 1,
                        **{k: v for k, v in SAMPLE_GRAPH.get(neighbor, {}).items()
                           if k in ["type", "category", "risk_score", "contract_status"]}
                    }
                    frontier.append((neighbor, current_depth + 1))

        return {
            "found": True,
            "vendor": matched_name,
            "details": node_data,
            "relationships": neighbors,
            "total_related_entities": len(neighbors),
            "high_risk_connections": [
                name for name, data in neighbors.items()
                if data.get("risk_score", 0) > 0.5
            ],
            "data_source": "in_memory_demo_graph"
        }

    except ImportError:
        matched = None
        for name in SAMPLE_GRAPH:
            if vendor_name.lower() in name.lower():
                matched = name
                break
        if not matched:
            return {"found": False, "vendor_searched": vendor_name}
        return {
            "found": True,
            "vendor": matched,
            "details": SAMPLE_GRAPH[matched],
            "data_source": "dict_fallback"
        }


async def get_vendor_relationships(
    vendor_name: str,
    depth: int = 1
) -> dict:
    """
    Query vendor knowledge graph for relationships and risk signals.

    Args:
        vendor_name: Name of the vendor to look up
        depth: Graph traversal depth (1=direct, 2=second-degree)

    Returns:
        Vendor details, relationships, and risk flags
    """
    logger.info(f"TOOL CALLED: get_vendor_relationships - vendor={vendor_name} depth={depth}")

    try:
        if not vendor_name or len(vendor_name.strip()) < 2:
            return {"status": "error", "error": "Vendor name too short"}

        depth = max(1, min(depth, 3))

        neo4j_result = _query_neo4j(vendor_name, depth)
        if neo4j_result:
            return {"status": "success", "data_source": "neo4j", "result": neo4j_result}

        result = _query_in_memory(vendor_name, depth)

        if result.get("found"):
            risk_score = result.get("details", {}).get("risk_score", 0)
            high_risk_connections = result.get("high_risk_connections", [])
            result["risk_assessment"] = {
                "vendor_risk_score": risk_score,
                "risk_level": "HIGH" if risk_score > 0.7 else "MEDIUM" if risk_score > 0.3 else "LOW",
                "high_risk_connections": high_risk_connections,
                "recommendation": (
                    f"ESCALATE: {vendor_name} has high risk score {risk_score:.2f}. Requires compliance review."
                    if risk_score > 0.7 else
                    f"MONITOR: {len(high_risk_connections)} high-risk connected entities detected."
                    if high_risk_connections else
                    "LOW RISK: No significant risk signals detected."
                )
            }

        return {
            "status": "success",
            "query": {"vendor_name": vendor_name, "depth": depth},
            "note": "Using in-memory demo graph.",
            **result
        }

    except Exception as e:
        logger.error(f"get_vendor_relationships error: {e}")
        return {"status": "error", "error": str(e)}
