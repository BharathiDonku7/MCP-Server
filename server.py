"""
Financial Intelligence MCP Server
----------------------------------
A production-grade MCP server exposing financial ML tools
to any MCP-compatible LLM client (Claude Desktop, Cursor, etc.)

All tools use FREE, open-source libraries only:
- Ollama (local LLM - free)
- sentence-transformers (free embeddings)
- FAISS (free vector store)
- scikit-learn / lightgbm (free ML)
- Neo4j Community Edition (free graph DB)
- Evidently AI open-source (free drift monitoring)
"""

import asyncio
import json
import logging
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server import NotificationOptions
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from tools.rag_search import search_financial_docs
from tools.anomaly_detection import analyze_expense_pattern
from tools.contract_summary import summarize_contract
from tools.vendor_graph import get_vendor_relationships
from tools.drift_monitor import monitor_model_drift

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("financial-mcp-server")

# Initialize MCP Server
app = Server("financial-intelligence-server")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register all financial tools with the MCP server."""
    return [
        Tool(
            name="search_financial_docs",
            description=(
                "Search and retrieve relevant information from financial documents "
                "(SEC filings, contracts, invoices, policy docs) using RAG. "
                "Use this when you need to answer questions grounded in financial documents."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or search query about financial documents"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of document chunks to retrieve (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="analyze_expense_pattern",
            description=(
                "Analyze transaction/expense data to detect anomalies and fraudulent patterns "
                "using LightGBM-based anomaly detection. "
                "Input a list of transactions and get back flagged anomalies with risk scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "transactions": {
                        "type": "array",
                        "description": "List of transaction dicts with keys: amount, category, vendor, date",
                        "items": {"type": "object"}
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Anomaly score threshold (0.0-1.0). Default 0.7",
                        "default": 0.7
                    }
                },
                "required": ["transactions"]
            }
        ),
        Tool(
            name="summarize_contract",
            description=(
                "Extract and summarize key clauses from a financial contract or policy document. "
                "Returns: parties involved, key obligations, payment terms, risk clauses, and expiry dates."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "contract_text": {
                        "type": "string",
                        "description": "The full text of the contract or policy document to analyze"
                    },
                    "focus_areas": {
                        "type": "array",
                        "description": "Specific areas to focus on (e.g. ['payment terms', 'penalties'])",
                        "items": {"type": "string"},
                        "default": ["payment terms", "obligations", "risk clauses", "expiry"]
                    }
                },
                "required": ["contract_text"]
            }
        ),
        Tool(
            name="get_vendor_relationships",
            description=(
                "Query the vendor knowledge graph to find relationships between vendors, "
                "subsidiaries, and corporate accounts. Useful for expense categorization "
                "and detecting related-party transactions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "vendor_name": {
                        "type": "string",
                        "description": "Name of the vendor to look up"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Graph traversal depth (1=direct relations, 2=second-degree). Default 1",
                        "default": 1
                    }
                },
                "required": ["vendor_name"]
            }
        ),
        Tool(
            name="monitor_model_drift",
            description=(
                "Check for data drift, prediction drift, or feature distribution shift "
                "in live financial ML models using Evidently AI. "
                "Returns drift scores, affected features, and retraining recommendations."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model_name": {
                        "type": "string",
                        "description": "Name of the model to check (e.g. 'expense_classifier', 'fraud_detector')"
                    },
                    "drift_type": {
                        "type": "string",
                        "enum": ["data", "prediction", "feature"],
                        "description": "Type of drift to check",
                        "default": "data"
                    }
                },
                "required": ["model_name"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Route tool calls to the appropriate handler."""
    logger.info(f"Tool called: {name} with args: {arguments}")

    try:
        if name == "search_financial_docs":
            result = await search_financial_docs(
                query=arguments["query"],
                top_k=arguments.get("top_k", 5)
            )

        elif name == "analyze_expense_pattern":
            result = await analyze_expense_pattern(
                transactions=arguments["transactions"],
                threshold=arguments.get("threshold", 0.7)
            )

        elif name == "summarize_contract":
            result = await summarize_contract(
                contract_text=arguments["contract_text"],
                focus_areas=arguments.get("focus_areas", ["payment terms", "obligations", "risk clauses", "expiry"])
            )

        elif name == "get_vendor_relationships":
            result = await get_vendor_relationships(
                vendor_name=arguments["vendor_name"],
                depth=arguments.get("depth", 1)
            )

        elif name == "monitor_model_drift":
            result = await monitor_model_drift(
                model_name=arguments["model_name"],
                drift_type=arguments.get("drift_type", "data")
            )

        else:
            result = {"error": f"Unknown tool: {name}"}

        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    except Exception as e:
        logger.error(f"Error in tool {name}: {e}")
        return [TextContent(type="text", text=json.dumps({"error": str(e)}, indent=2))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="financial-intelligence-server",
                server_version="1.0.0",
                capabilities=app.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={}
                )
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
