# Transformer Architectures: A Practical Overview

The transformer architecture, introduced in the 2017 paper "Attention Is All You Need", replaced recurrence with self-attention. Self-attention lets every token attend to every other token in a sequence, which enables parallel training and better modeling of long-range dependencies.

## Core components

A transformer block combines multi-head self-attention with a position-wise feed-forward network. Each sub-layer is wrapped with a residual connection and layer normalization. Because attention itself is permutation-invariant, positional information is injected through positional encodings, either fixed sinusoidal functions or learned embeddings. Modern models such as Llama use rotary positional embeddings (RoPE), which encode relative positions directly in the attention computation.

Multi-head attention splits the model dimension into several heads. Each head learns different relational patterns: some heads track syntax, others track coreference or positional offsets. The outputs of all heads are concatenated and projected back to the model dimension.

## Encoder, decoder, and decoder-only models

The original transformer used an encoder-decoder layout for machine translation. BERT kept only the encoder and trained it with masked language modeling, which suits classification and retrieval tasks. GPT-style models keep only the decoder and train it autoregressively with causal masking, predicting the next token. Nearly all modern large language models, including GPT-4, Claude, and Llama, are decoder-only transformers.

## Scaling and efficiency

Attention has quadratic time and memory complexity in sequence length. Practical mitigations include FlashAttention, which reorders computation to be IO-aware and dramatically reduces memory traffic, grouped-query attention (GQA), which shares key and value heads across query heads to shrink the KV cache, and sliding-window attention, which restricts attention to a local window. The KV cache stores keys and values of previous tokens during inference so they are not recomputed at every decoding step; its size grows linearly with context length and is often the bottleneck for serving long contexts.

Mixture-of-experts (MoE) layers replace the dense feed-forward network with many expert networks and a router that activates only a few experts per token. This increases parameter count without a proportional increase in inference compute.
