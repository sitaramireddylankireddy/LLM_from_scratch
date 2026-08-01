# Architecture diagrams

Rendered versions of the `.mmd` files in this folder. Open this file and
preview it (`Ctrl+Shift+V` in VS Code, requires the `bierner.markdown-mermaid`
extension) to see all three diagrams rendered inline.

## Model overview

```mermaid
flowchart TD
    IN["token ids: [batch, seq_len]"] --> EMB["tok_emb: Embedding(vocab_size=8192, hidden_dim=512)"]
    EMB --> X0["x: [batch, seq_len, 512]"]

    X0 --> BLOCK1["TransformerBlock 1"]
    BLOCK1 --> BLOCK2["TransformerBlock 2"]
    BLOCK2 --> DOTS["... x6 total (n_layers)"]
    DOTS --> BLOCK6["TransformerBlock 6"]

    BLOCK6 --> FN["final_norm: RMSNorm"]
    FN --> HEAD["lm_head: Linear(512 -> 8192)<br/>weight TIED to tok_emb.weight"]
    HEAD --> LOGITS["logits: [batch, seq_len, vocab_size]"]
    LOGITS --> CE["cross_entropy(logits, targets)<br/>(only if targets given)"]

    subgraph TB["TransformerBlock (repeated x6)"]
        direction TB
        BIN["input x"] --> AN["attn_norm: RMSNorm"]
        AN --> ATT["CausalSelfAttention (GQA + RoPE)"]
        BIN --> ADD1(("+"))
        ATT --> ADD1
        ADD1 --> MN["mlp_norm: RMSNorm"]
        MN --> MLPB["SwiGLU MLP"]
        ADD1 --> ADD2(("+"))
        MLPB --> ADD2
        ADD2 --> BOUT["output x"]
    end
```

## Attention internals (`CausalSelfAttention`)

```mermaid
flowchart TD
    X["x: [B, T, 512]"] --> QP["q_proj: Linear(512 -> 8*64)"]
    X --> KP["k_proj: Linear(512 -> 2*64)"]
    X --> VP["v_proj: Linear(512 -> 2*64)"]

    QP --> QH["reshape: [B, 8 heads, T, 64]"]
    KP --> KH["reshape: [B, 2 kv_heads, T, 64]"]
    VP --> VH["reshape: [B, 2 kv_heads, T, 64]"]

    QH --> RQ["apply_rope(q)"]
    KH --> RK["apply_rope(k)"]

    RK --> REPK["repeat_interleave x4<br/>(GQA: 2 kv_heads -> 8 heads)"]
    VH --> REPV["repeat_interleave x4<br/>(GQA: 2 kv_heads -> 8 heads)"]

    RQ --> QK["Q @ K^T * (1/sqrt(64))"]
    REPK --> QK
    QK --> MASK["+ causal mask<br/>(upper triangular = -inf)"]
    MASK --> SM["softmax(dim=-1)"]
    SM --> DROP["dropout"]
    DROP --> AV["attn_weights @ V"]
    REPV --> AV
    AV --> RESH["reshape: [B, T, 512]"]
    RESH --> OP["o_proj: Linear(512 -> 512)"]
    OP --> OUT["attention output"]
```

## MLP internals (`SwiGLU`)

```mermaid
flowchart TD
    X["x: [B, T, 512]"] --> GATE["gate_proj: Linear(512 -> 1408)"]
    X --> UP["up_proj: Linear(512 -> 1408)"]
    GATE --> SILU["SiLU activation"]
    SILU --> MUL(("elementwise x"))
    UP --> MUL
    MUL --> DOWN["down_proj: Linear(1408 -> 512)"]
    DOWN --> DROP["dropout"]
    DROP --> OUT["MLP output: [B, T, 512]"]
```
