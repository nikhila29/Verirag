# Deploying LLM Applications: Engineering Notes

## Serving and latency

Time-to-first-token (TTFT) and tokens-per-second are the two latency metrics that matter for user-facing LLM apps. Streaming responses over Server-Sent Events (SSE) or WebSockets improves perceived latency dramatically: users start reading while the model is still generating. Continuous batching on the inference server (vLLM, TGI) raises GPU utilization by admitting new requests into a running batch instead of waiting for the batch to drain.

Quantization reduces model memory footprint and increases throughput. INT8 and FP8 quantization typically preserve quality for most tasks, while 4-bit methods like AWQ and GPTQ trade a small quality loss for large memory savings, enabling bigger models on the same hardware.

## Cost control

Prompt caching is the highest-leverage cost optimization for applications with a large, stable system prompt or shared document context: cached prefix tokens can cost an order of magnitude less than fresh input tokens. Semantic caching goes further by serving previously computed answers for near-duplicate queries. Model routing sends easy requests to small, cheap models and reserves frontier models for hard requests, cutting spend without a visible quality drop.

## Observability and evaluation

LLM applications need tracing at the level of the pipeline stage: retrieval time, generation time, token counts, and cost per request. Online evaluation tracks user feedback signals and guardrail trigger rates; offline evaluation runs a fixed golden dataset through the pipeline on every change, gating deploys on regression. Canary releases and shadow traffic let teams compare a new prompt or model against the incumbent on real queries before a full rollout.

Guardrails in production include input validation (prompt-injection screening, PII redaction), output validation (schema checks for structured outputs, groundedness checks for RAG), and rate limiting per tenant. Every guardrail decision should be logged with the request trace so failures are debuggable.

## Security

Prompt injection is the top security risk for LLM apps that process untrusted content. Mitigations include strict separation of instructions from data in the prompt template, allow-listing tool calls, and treating all retrieved or user-supplied text as data rather than instructions. Secrets must never be interpolated into prompts, and model outputs must never be executed or evaluated directly without sandboxing.
