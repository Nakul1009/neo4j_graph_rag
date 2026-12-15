import warnings
warnings.filterwarnings("ignore", message=".*type is unknown and inference may fail.*", category=UserWarning)

import argparse
import json

from core.llm_setup import get_neo4j_graph
from core.pdf_ingestor import ingest_pdfs_to_neo4j
from core.rag_engine import get_graph_stats, query_hybrid_graphrag


def cmd_ingest(file_path: str | None, clear: bool, resume: bool) -> None:
    try:
        summary = ingest_pdfs_to_neo4j(
            target_path=file_path,
            clear_existing=clear,
            resume_only=resume,
        )
    except FileNotFoundError as exc:
        print(f"\n[No PDF Available] {exc}\n")
        return

    print("\n" + "=" * 68)
    print("  PDF -> Neo4j Knowledge Graph & Vector Ingestion Complete")
    print("=" * 68)
    print(f"  PDFs Processed          : {summary['pdfs_processed']}")
    print(f"  Text Chunks Processed   : {summary['chunks_indexed']}")
    print(f"  Graph Nodes Extracted   : {summary['extracted_nodes']}")
    print(f"  Relationships Extracted : {summary['extracted_relationships']}")
    print("=" * 68 + "\n")


def cmd_stats() -> None:
    stats = get_graph_stats()
    print("\n--- Neo4j Node Labels ---")
    if not stats["node_counts"]:
        print("  (Database is empty — place a PDF in data/ and run: python3 main.py ingest)")
    for row in stats["node_counts"]:
        print(f"  :{row['label']:<24} -> {row['count']}")

    print("\n--- Neo4j Relationship Types ---")
    for row in stats["relationship_counts"]:
        print(f"  [:{row['relationship']:<22}] -> {row['count']}")

    print("\n--- Sample Knowledge Graph Triples ---")
    for t in stats["sample_triples"]:
        print(f"  ({t['source']}) -[:{t['relation']}]-> ({t['target']})")
    print()


def cmd_ask(question: str, top_k: int) -> None:
    res = query_hybrid_graphrag(question, k=top_k)
    print(f"\n{res['answer']}\n")


def cmd_cypher(cypher_query: str) -> None:
    graph = get_neo4j_graph()
    rows = graph.query(cypher_query)
    print(json.dumps(rows, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF-to-Knowledge-Graph Hybrid RAG Application (Neo4j + LangChain + NVIDIA NIM)"
    )
    sub = parser.add_subparsers(dest="command")

    p_ingest = sub.add_parser("ingest", help="Parse PDF(s) and build Neo4j Knowledge Graph + Vector Index")
    p_ingest.add_argument("--file", type=str, default=None, help="Path to a specific PDF file (defaults to all data/*.pdf)")
    p_ingest.add_argument("--clear", action="store_true", help="Clear existing Neo4j graph before ingesting")
    p_ingest.add_argument("--resume", action="store_true", help="Resume graph extraction for any unextracted :Chunk nodes")

    sub.add_parser("stats", help="Show Neo4j node counts, relationship counts, and sample triples")

    p_ask = sub.add_parser("ask", help="Query ingested PDFs using Hybrid GraphRAG (Vector + Knowledge Graph)")
    p_ask.add_argument("question", type=str, help="Natural-language question to ask")
    p_ask.add_argument("--k", type=int, default=4, help="Top-k vector chunks to retrieve (default: 4)")

    p_cypher = sub.add_parser("cypher", help="Execute a Cypher query directly against Neo4j")
    p_cypher.add_argument("query", type=str, help="Cypher query string")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args.file, args.clear, args.resume)
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "ask":
        cmd_ask(args.question, args.k)
    elif args.command == "cypher":
        cmd_cypher(args.query)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
