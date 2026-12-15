import os
import re
import time
from typing import Any, List, Optional

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_neo4j import Neo4jGraph
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings

load_dotenv()

RETRYABLE_TOKENS = (
    "429",
    "Too Many Requests",
    "Read timed out",
    "ReadTimeout",
    "TimeoutError",
    "502",
    "503",
    "504",
    "ConnectionError",
    "Empty final response",
)


def call_with_backoff(fn, max_retries: int = 6, initial_delay: int = 10):
    """Execute an NVIDIA NIM LLM or embedding call with exponential backoff up to 60s."""
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            if any(tok in err for tok in RETRYABLE_TOKENS) and attempt < max_retries - 1:
                print(f"  [NIM Retry] {type(exc).__name__} — waiting {delay}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise


class SafeChatNVIDIA(ChatNVIDIA):
    """
    Strips <think>...</think> blocks and never leaks internal reasoning_content
    into visible assistant responses.
    """

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in result.generations:
            msg = gen.message
            if hasattr(msg, "additional_kwargs") and isinstance(msg.additional_kwargs, dict):
                msg.additional_kwargs.pop("reasoning_content", None)

            text = msg.content if isinstance(msg.content, str) else str(msg.content or "")
            cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
            cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
            if not cleaned:
                raise RuntimeError("Empty final response from model (reasoning tokens exhausted).")
            msg.content = cleaned
        return result


class SafeNVIDIAEmbeddings(Embeddings):
    """
    Wraps NVIDIAEmbeddings to neutralize literal 'data:' substrings in text
    so multimodal Nemotron 3.5 embedding endpoints do not misinterpret prose
    as base64 data URIs (which causes HTTP 422 errors).
    """

    def __init__(self, model: str, api_key: str):
        self._client = NVIDIAEmbeddings(
            model=model,
            api_key=api_key,
            truncate="END",
        )

    @staticmethod
    def _sanitize(text: str) -> str:
        return re.sub(r"(?i)\bdata:", "data :", text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._client.embed_documents([self._sanitize(t) for t in texts])

    def embed_query(self, text: str) -> List[float]:
        return self._client.embed_query(self._sanitize(text))


def get_llm(temperature: float = 0.0, max_tokens: int = 16384) -> SafeChatNVIDIA:
    """Initialize SafeChatNVIDIA with 16384 max_completion_tokens and 180s timeout."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or "xxxx" in api_key:
        raise RuntimeError("Set a valid NVIDIA_API_KEY in ~/neo4j_graph_rag/.env first.")

    llm = SafeChatNVIDIA(
        model=os.getenv("NVIDIA_MODEL", "minimaxai/minimax-m3.1-flash"),
        api_key=api_key,
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    if hasattr(llm, "_client"):
        llm._client.timeout = 180
    return llm


def get_embeddings() -> Embeddings:
    """Initialize active NVIDIA NIM embeddings (default: nvidia/nemotron-3.5-embed-1b)."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or "xxxx" in api_key:
        raise RuntimeError("Set a valid NVIDIA_API_KEY in ~/neo4j_graph_rag/.env first.")

    model_name = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
    return SafeNVIDIAEmbeddings(model=model_name, api_key=api_key)


def get_neo4j_graph() -> Neo4jGraph:
    """Connect to Neo4j over Bolt and introspect live APOC schema metadata."""
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "GraphRag@2026"),
        enhanced_schema=True,
    )
