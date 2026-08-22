"""Answer generation with three interchangeable strategies, tried in order:

- ClaudeGenerator     : streams a cited answer from the Claude API (Anthropic SDK).
- GroqGenerator       : streams from open-source models (Llama 3.x) hosted on
                        Groq's OpenAI-compatible API.
- OllamaGenerator     : streams from a local open-source model (Llama, Mistral,
                        Qwen, ...) served by Ollama — free, private, no API key.
- ExtractiveGenerator : fully offline fallback — ranks context sentences by
                        TF-IDF similarity to the question and composes a
                        cited, extractive answer. Never fails.

All expose the same interface, so the pipeline and the SSE endpoint are
strategy-agnostic. FallbackGenerator chains them: if the hosted API is not
configured or errors at request time, the open-source model takes over; if
that is unavailable too, the extractive composer answers.
"""
import json
import logging
import os
import re
from typing import Iterator, Protocol

logger = logging.getLogger("verirag.generation")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services.chunking import split_sentences
from backend.services.retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are VeriRAG, a retrieval-grounded assistant.

Rules:
- Answer ONLY from the numbered context passages provided.
- Cite passages inline with bracketed numbers, e.g. [1] or [2][3], after each claim.
- Use plain ASCII square brackets for citations: [1] — never 【1】 or (1).
- If the context does not contain the answer, say exactly: "The indexed documents do not contain enough information to answer this."
- Be concise: 2-6 sentences unless the question demands more.
- Never invent facts, numbers, names, or dates that are not in the context."""


class Generator(Protocol):
    mode: str
    model_label: str | None

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        """Yield answer text incrementally."""
        ...


def build_context_block(results: list[RetrievedChunk]) -> str:
    parts = []
    for i, r in enumerate(results, start=1):
        parts.append(f"[{i}] (from \"{r.chunk.doc_name}\")\n{r.chunk.text}")
    return "\n\n".join(parts)


def _build_user_message(question: str, results: list[RetrievedChunk]) -> str:
    return (
        f"Context passages:\n\n{build_context_block(results)}\n\n"
        f"Question: {question}"
    )


class ClaudeGenerator:
    mode = "llm"

    def __init__(self, model: str, max_tokens: int = 1024):
        import anthropic  # imported lazily so offline mode never needs the package configured

        self._client = anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens
        self.model_label = model

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        with self._client.messages.stream(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _build_user_message(question, results)}],
        ) as stream:
            yield from stream.text_stream


class GroqGenerator:
    """Open-source models (Llama 3.x) served by Groq's hosted API.

    Uses the OpenAI-compatible chat-completions endpoint with SSE streaming.
    Fast and free-tier friendly: https://console.groq.com
    """

    mode = "llm"

    def __init__(self, api_key: str, model: str, max_tokens: int = 1024):
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self.model_label = f"{model} (open-source via Groq)"

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        import requests

        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "stream": True,
                "max_tokens": self._max_tokens,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_message(question, results)},
                ],
            },
            stream=True,
            timeout=(5, 120),
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8")
            if not text.startswith("data: "):
                continue
            data = text[len("data: "):]
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if choices:
                piece = choices[0].get("delta", {}).get("content")
                if piece:
                    yield piece


class OllamaGenerator:
    """Open-source models (Llama 3, Mistral, Qwen, ...) served locally by Ollama.

    Uses Ollama's native streaming chat API — one JSON object per line.
    Free, private, and needs no API key: https://ollama.com
    """

    mode = "llm"

    def __init__(self, base_url: str, model: str, max_tokens: int = 1024):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_tokens = max_tokens
        self.model_label = f"{model} (open-source via Ollama)"

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        import requests

        resp = requests.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "stream": True,
                "options": {"num_predict": self._max_tokens, "temperature": 0.2},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_message(question, results)},
                ],
            },
            stream=True,
            timeout=(3, 300),
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if "error" in data:
                raise RuntimeError(f"Ollama error: {data['error']}")
            piece = data.get("message", {}).get("content", "")
            if piece:
                yield piece
            if data.get("done"):
                break


def ollama_available(base_url: str, timeout: float = 1.5) -> bool:
    """True when a local Ollama server is up and has at least one model pulled."""
    import requests

    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return bool(resp.json().get("models"))
    except Exception:
        return False


class ExtractiveGenerator:
    """Offline answer composer: no API, no downloads, deterministic.

    Selects the top context sentences most similar to the question, keeps
    them in document order, and attaches the citation number of the chunk
    each sentence came from.
    """

    mode = "extractive"
    model_label = None

    def __init__(self, max_sentences: int = 4):
        self._max_sentences = max_sentences

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        answer = self._compose(question, results)
        # Emit word-by-word so the frontend streaming path is identical
        # in both modes.
        words = answer.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "

    def _compose(self, question: str, results: list[RetrievedChunk]) -> str:
        candidates: list[tuple[str, int, int]] = []  # (sentence, citation, order)
        order = 0
        for i, r in enumerate(results, start=1):
            # markdown headings would leak into the answer as giant headers
            clean = re.sub(r"^#{1,6}\s.*$", "", r.chunk.text, flags=re.M)
            for sent in split_sentences(clean):
                if len(sent.split()) >= 4:
                    candidates.append((sent, i, order))
                    order += 1
        if not candidates:
            return "The indexed documents do not contain enough information to answer this."

        texts = [c[0] for c in candidates]
        try:
            vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(texts + [question])
        except ValueError:
            return "The indexed documents do not contain enough information to answer this."
        sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

        ranked = sorted(range(len(candidates)), key=lambda idx: sims[idx], reverse=True)
        picked = sorted(ranked[: self._max_sentences], key=lambda idx: candidates[idx][2])

        seen: list[str] = []
        parts = []
        for idx in picked:
            sent, citation, _ = candidates[idx]
            key = re.sub(r"\W+", "", sent.lower())
            # chunk overlap produces truncated duplicates — drop any sentence
            # that contains or is contained by one already picked
            if any(key in prev or prev in key for prev in seen):
                continue
            seen.append(key)
            sent = sent.rstrip()
            if not sent.endswith((".", "!", "?")):
                sent += "."
            parts.append(f"{sent} [{citation}]")
        return " ".join(parts)


class FallbackGenerator:
    """Tries each generator in order; on failure, silently moves to the next.

    The last element of the chain is always ExtractiveGenerator, which never
    raises — so a query can never fail outright because a provider is down.
    `mode`/`model_label` report whichever generator actually produced the
    last answer (initially the preferred one).
    """

    def __init__(self, chain: list):
        self._chain = chain
        self._active = chain[0]

    @property
    def mode(self) -> str:
        return self._active.mode

    @property
    def model_label(self) -> str | None:
        return getattr(self._active, "model_label", None)

    def stream(self, question: str, results: list[RetrievedChunk]) -> Iterator[str]:
        for i, gen in enumerate(self._chain):
            emitted = False
            try:
                for token in gen.stream(question, results):
                    if not emitted:
                        emitted = True
                        self._active = gen
                    yield token
                return
            except Exception as exc:
                if i == len(self._chain) - 1:
                    raise
                logger.warning(
                    "generator %s failed (%s) — falling back to next tier",
                    getattr(gen, "model_label", gen.mode), exc,
                )
                if emitted:
                    # Provider died mid-answer; let the next one restart cleanly.
                    yield "\n\n*(provider interrupted — retrying with fallback)*\n\n"
                continue


def _resolve_ollama_model(base_url: str, preferred: str) -> str | None:
    """Pick the configured model if pulled, else the first available one."""
    import requests

    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        resp.raise_for_status()
        names = [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return None
    if not names:
        return None
    for name in names:
        if name == preferred or name.split(":")[0] == preferred:
            return name
    return names[0]


def get_generator(settings) -> Generator:
    """Build the generation fallback chain from what is actually available.

    Priority: Claude API (if key set) -> Groq hosted open-source models (if
    key set) -> local open-source model via Ollama (if the server is
    running) -> offline extractive composer.
    """
    chain: list = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        chain.append(ClaudeGenerator(model=settings.model, max_tokens=settings.max_answer_tokens))
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        chain.append(
            GroqGenerator(
                api_key=groq_key,
                model=settings.groq_model,
                max_tokens=settings.max_answer_tokens,
            )
        )
    if settings.ollama_enabled:
        resolved = _resolve_ollama_model(settings.ollama_base_url, settings.ollama_model)
        if resolved:
            chain.append(
                OllamaGenerator(
                    base_url=settings.ollama_base_url,
                    model=resolved,
                    max_tokens=settings.max_answer_tokens,
                )
            )
    chain.append(ExtractiveGenerator())
    if len(chain) == 1:
        return chain[0]
    return FallbackGenerator(chain)


REFUSAL_TEXT = (
    "I don't have enough grounded information in the indexed documents to "
    "answer that reliably, so I'm declining rather than guessing. "
    "Try uploading a relevant document or rephrasing the question."
)
