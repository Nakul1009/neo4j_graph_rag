import os
from typing import Any, Dict, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_neo4j import Neo4jVector

from core.llm_setup import call_with_backoff, get_embeddings, get_llm, get_neo4j_graph
from core.pdf_ingestor import VECTOR_INDEX_NAME

HYBRID_RETRIEVAL_QUERY = """
OPTIONAL MATCH (d:Document)-[:MENTIONS]->(e:__Entity__)
WHERE d.source = node.source AND d.page = node.page
OPTIONAL MATCH (e)-[r]-(neighbor:__Entity__)
WITH node, score,
     collect(
       DISTINCT coalesce(e.id, '') + ' (' +
       coalesce([lbl IN labels(e) WHERE lbl <> '__Entity__'][0], 'Entity') + ')'
     ) AS entities,
     collect(
       DISTINCT coalesce(e.id, '') + ' -[' + type(r) + ']-> ' + coalesce(neighbor.id, '')
     ) AS triples
WITH node, score,
     [x IN entities WHERE x <> ' (Entity)'] AS clean_entities,
     [t IN triples WHERE t <> ' -[]-> '] AS clean_triples
RETURN node.text +
       CASE WHEN size(clean_entities) > 0
            THEN '\n[Linked Graph Entities]: ' + apoc.text.join(clean_entities[0..15], ', ')
            ELSE '' END +
       CASE WHEN size(clean_triples) > 0
            THEN '\n[Knowledge Graph Triples]: ' + apoc.text.join(clean_triples[0..20], ' | ')
            ELSE '' END AS text,
       score,
       {
         source: coalesce(node.source, 'unknown.pdf'),
         page: coalesce(node.page, 0),
         linked_entities: size(clean_entities),
         graph_triples: size(clean_triples)
       } AS metadata
"""


def get_graph_stats() -> Dict[str, Any]:
    """Inspect current node labels, relationship types, and sample triples in Neo4j."""
    graph = get_neo4j_graph()
    labels_rows = graph.query(
        "MATCH (n) UNWIND labels(n) AS label "
        "RETURN label, count(*) AS count ORDER BY count DESC;"
    )
    rels_rows = graph.query(
        "MATCH ()-[r]->() "
        "RETURN type(r) AS relationship, count(*) AS count ORDER BY count DESC;"
    )
    sample_triples = graph.query(
        "MATCH (a:__Entity__)-[r]->(b:__Entity__) "
        "RETURN a.id AS source, type(r) AS relation, b.id AS target LIMIT 15;"
    )
    return {
        "node_counts": labels_rows,
        "relationship_counts": rels_rows,
        "sample_triples": sample_triples,
    }


def query_hybrid_graphrag(question: str, k: int = 4) -> Dict[str, Any]:
    """
    Unified Hybrid GraphRAG retrieval:
      1. Fetches top-k vector chunks + 1-hop chunk-linked Knowledge Graph triples via Neo4jVector.
      2. Fetches direct 1-hop Knowledge Graph triples for entities named in the question.
      3. Synthesizes a single clean, cited answer from both vector passages and graph relationships.
    """
    embeddings = get_embeddings()
    hybrid_store = Neo4jVector.from_existing_index(
        embedding=embeddings,
        url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "GraphRag@2026"),
        index_name=VECTOR_INDEX_NAME,
        node_label="Chunk",
        text_node_property="text",
        embedding_node_property="embedding",
        retrieval_query=HYBRID_RETRIEVAL_QUERY,
    )

    docs = call_with_backoff(lambda: hybrid_store.similarity_search(question, k=k))
    context_blocks: List[str] = []
    citations: List[str] = []
    total_triples = 0

    for d in docs:
        src = d.metadata.get("source", "unknown.pdf")
        page = d.metadata.get("page", "?")
        triples_count = int(d.metadata.get("graph_triples", 0))
        total_triples += triples_count
        citations.append(f"{src} (p.{page})")
        context_blocks.append(f"[Source: {src}, Page {page}]\n{d.page_content}")

    # Direct Knowledge Graph lookup for entities mentioned in the question
    graph = get_neo4j_graph()
    direct_rows = graph.query(
        "MATCH (e:__Entity__)-[r]-(neighbor:__Entity__) "
        "WHERE size(e.id) >= 5 AND toLower($question) CONTAINS toLower(e.id) "
        "RETURN DISTINCT e.id + ' -[' + type(r) + ']-> ' + neighbor.id AS triple "
        "LIMIT 25;",
        params={"question": question},
    )
    direct_triples = [row["triple"] for row in direct_rows if row.get("triple")]
    if direct_triples:
        total_triples += len(direct_triples)
        context_blocks.append(
            "[Direct Knowledge Graph Relationships]\n" + " | ".join(direct_triples)
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the question thoroughly and clearly using BOTH the retrieved PDF passages "
            "and the Knowledge Graph relationships provided in the context. "
            "Cite the PDF filename and page number for your claims. "
            "If the context does not contain the answer, state that clearly.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    chain = prompt | get_llm(temperature=0.1) | StrOutputParser()
    answer = call_with_backoff(
        lambda: chain.invoke({"context": "\n\n---\n\n".join(context_blocks), "question": question})
    )

    return {
        "answer": answer.strip(),
        "sources": sorted(set(citations)),
        "chunks_used": len(docs),
        "graph_triples_used": total_triples,
    }
