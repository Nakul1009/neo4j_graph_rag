import glob
import os
import time
from typing import Dict, List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_neo4j import LLMGraphTransformer, Neo4jVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.llm_setup import call_with_backoff, get_embeddings, get_llm, get_neo4j_graph

VECTOR_INDEX_NAME = "pdf_chunk_index"
ENTITY_FULLTEXT_INDEX = "entity_fulltext_index"


def load_and_split_pdfs(pdf_paths: List[str], chunk_size: int = 1800, chunk_overlap: int = 200) -> List[Document]:
    """Parse PDF files page-by-page and split into overlapping chunks with source + page metadata."""
    raw_docs: List[Document] = []
    for path in pdf_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No PDF available at '{path}'.")
        print(f"  [PDF Parser] Loading '{path}'...")
        loader = PyPDFLoader(path)
        pages = loader.load()
        for doc in pages:
            doc.metadata["source"] = os.path.basename(path)
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
        raw_docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_uid"] = f"{chunk.metadata['source']}_p{chunk.metadata['page']}_c{idx}"
        chunk.metadata["graph_extracted"] = False

    print(f"  [Chunker] Parsed {len(raw_docs)} page(s) into {len(chunks)} text chunk(s).")
    return chunks


def ingest_pdfs_to_neo4j(
    target_path: Optional[str] = None,
    clear_existing: bool = False,
    resume_only: bool = False,
    pace_seconds: float = 2.0,
) -> Dict[str, int]:
    """
    Full PDF -> Hybrid Neo4j Knowledge Graph + Vector Index pipeline with
    rate-limit pacing and incremental checkpointing on :Chunk nodes.
    """
    graph = get_neo4j_graph()

    if resume_only:
        pending_rows = graph.query(
            "MATCH (c:Chunk) WHERE coalesce(c.graph_extracted, false) = false "
            "RETURN c.chunk_uid AS chunk_uid, c.source AS source, c.page AS page, c.text AS text "
            "ORDER BY c.page, c.chunk_uid;"
        )
        if not pending_rows:
            print("  [Resume] All :Chunk nodes in Neo4j already have graph entities extracted.")
            return {"pdfs_processed": 0, "chunks_indexed": 0, "extracted_nodes": 0, "extracted_relationships": 0}
        chunks = [
            Document(
                page_content=r["text"],
                metadata={"source": r["source"], "page": r["page"], "chunk_uid": r["chunk_uid"]},
            )
            for r in pending_rows
        ]
        pdfs_count = len({r["source"] for r in pending_rows})
        print(f"  [Resume] Found {len(chunks)} remaining chunk(s) to extract into Knowledge Graph...")
    else:
        if target_path:
            if not os.path.isfile(target_path):
                raise FileNotFoundError(f"No PDF available at '{target_path}'.")
            pdf_paths = [target_path]
        else:
            pdf_paths = sorted(glob.glob("data/*.pdf"))
            if not pdf_paths:
                raise FileNotFoundError(
                    "No PDF files available in 'data/'. Place one or more .pdf files in ~/neo4j_graph_rag/data/ or pass an explicit PDF path."
                )

        chunks = load_and_split_pdfs(pdf_paths)
        if not chunks:
            raise RuntimeError("No extractable text found in the provided PDF(s).")

        pdfs_count = len(pdf_paths)
        if clear_existing:
            print("  [Neo4j] Clearing existing nodes and relationships...")
            graph.query("MATCH (n) DETACH DELETE n;")

        print("  [Neo4jVector] Computing NVIDIA embeddings and populating vector index...")
        embeddings = get_embeddings()
        call_with_backoff(
            lambda: Neo4jVector.from_documents(
                documents=chunks,
                embedding=embeddings,
                url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                username=os.getenv("NEO4J_USERNAME", "neo4j"),
                password=os.getenv("NEO4J_PASSWORD", "GraphRag@2026"),
                index_name=VECTOR_INDEX_NAME,
                node_label="Chunk",
                text_node_property="text",
                embedding_node_property="embedding",
            )
        )
        time.sleep(3)

    llm = get_llm(temperature=0.0, max_tokens=2048)
    transformer = LLMGraphTransformer(
        llm=llm,
        ignore_tool_usage=True,
        node_properties=False,
        relationship_properties=False,
    )

    total_nodes = 0
    total_rels = 0
    for idx, chunk in enumerate(chunks, start=1):
        uid = chunk.metadata.get("chunk_uid", f"chunk_{idx}")
        page = chunk.metadata.get("page", "?")
        print(f"  [LLMGraphTransformer] Extracting chunk {idx}/{len(chunks)} (page {page})...")

        graph_docs = call_with_backoff(lambda c=chunk: transformer.convert_to_graph_documents([c]))
        for gd in graph_docs:
            total_nodes += len(gd.nodes)
            total_rels += len(gd.relationships)

        graph.add_graph_documents(
            graph_docs,
            baseEntityLabel=True,
            include_source=True,
        )
        graph.query(
            "MATCH (c:Chunk {chunk_uid: $uid}) SET c.graph_extracted = true;",
            params={"uid": uid},
        )
        if idx < len(chunks) and pace_seconds > 0:
            time.sleep(pace_seconds)

    graph.query(
        f"CREATE FULLTEXT INDEX {ENTITY_FULLTEXT_INDEX} IF NOT EXISTS "
        "FOR (e:__Entity__) ON EACH [e.id];"
    )
    graph.refresh_schema()

    return {
        "pdfs_processed": pdfs_count,
        "chunks_indexed": len(chunks),
        "extracted_nodes": total_nodes,
        "extracted_relationships": total_rels,
    }
