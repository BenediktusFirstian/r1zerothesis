"""A tiny causal transformer with a KV cache, standing in for Qwen2.5-1.5B (thesis sec 2.1, stage 1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from minithesis.task import Tokenizer

CONTEXT = 112
MAX_RESPONSE = 48  # response cap in tokens, end token included; 0.1% of corpus responses are longer


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 3 * dim), nn.GELU(), nn.Linear(3 * dim, dim))

    def forward(self, x: Tensor, mask: Tensor, cache: tuple[Tensor, Tensor] | None, start: int) -> Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if cache is not None:
            end = start + length
            cache[0][:, :, start:end], cache[1][:, :, start:end] = k, v
            k, v = cache[0][:, :, :end], cache[1][:, :, :end]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, dim))
        return x + self.mlp(self.norm2(x))


class TinyLM(nn.Module):
    """Pre-norm GPT with learned positions and tied embeddings. Prompts are padded on the left."""

    def __init__(self, vocab: int, dim: int = 96, layers: int = 3, heads: int = 4) -> None:
        super().__init__()
        self.dim, self.heads = dim, heads
        self.token, self.position = nn.Embedding(vocab, dim), nn.Embedding(CONTEXT, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        for embedding in (self.token, self.position):
            nn.init.normal_(embedding.weight, std=0.02)

    def forward(self, ids: Tensor, real: Tensor, cache: list | None = None, start: int = 0) -> Tensor:
        """Logits for ids [B, T]. `real` [B, start + T] marks tokens that are not padding."""
        end = start + ids.shape[1]
        positions = (real.long().cumsum(1) - 1).clamp(min=0)[:, start:end]
        causal = torch.ones(end, end, dtype=torch.bool).tril()[start:end]
        # A padding position may see itself; otherwise its softmax would be over nothing and give NaN.
        mask = (causal & real[:, None, None, :]) | torch.eye(end, dtype=torch.bool)[start:end]
        x = self.token(ids) + self.position(positions)
        for i, block in enumerate(self.blocks):
            x = block(x, mask, cache[i] if cache else None, start)
        logits = self.norm(x) @ self.token.weight.T
        # <pad> and <bos> are never output: a sampled <pad> would be mistaken for padding.
        return logits.masked_fill(torch.arange(logits.shape[-1]) < 2, float("-inf"))

    def new_cache(self, batch: int, length: int) -> list[tuple[Tensor, Tensor]]:
        shape = (batch, self.heads, length, self.dim // self.heads)
        return [(torch.zeros(shape), torch.zeros(shape)) for _ in self.blocks]


def pad_prompts(tokenizer: Tokenizer, prompts: list[str]) -> Tensor:
    """Encode prompts as [B, P], padded on the left. The begin token closes the prompt and starts the response."""
    rows = [tokenizer.encode(p) + [tokenizer.bos] for p in prompts]
    width = max(map(len, rows))
    return torch.tensor([[tokenizer.pad] * (width - len(r)) + r for r in rows])


def top_p_filter(logits: Tensor, top_p: float) -> Tensor:
    """Nucleus sampling: keep the smallest set of tokens whose probability reaches top_p."""
    ordered, order = logits.sort(dim=-1, descending=True)
    probs = ordered.softmax(-1)
    drop = probs.cumsum(-1) - probs >= top_p
    return logits.masked_fill(torch.zeros_like(drop).scatter(-1, order, drop), float("-inf"))


@torch.no_grad()
def sample(model: TinyLM, tokenizer: Tokenizer, prompts: Tensor, generator: torch.Generator,
           temperature: float = 1.0, top_p: float = 1.0, max_new: int = MAX_RESPONSE) -> tuple[Tensor, Tensor]:
    """Sample one response per row. Returns response ids [B, R] (padding after the end token) and the log-prob of
    each token under the plain (temperature 1, unfiltered) policy."""
    batch, width = prompts.shape
    ids, real, start = prompts, prompts != tokenizer.pad, 0
    cache = model.new_cache(batch, width + max_new)
    done = torch.zeros(batch, dtype=torch.bool)
    tokens, logps = [], []
    for _ in range(max_new):
        logits = model(ids, real, cache, start)[:, -1]
        start = real.shape[1]
        scaled = logits / temperature
        if top_p < 1:
            scaled = top_p_filter(scaled, top_p)
        token = torch.multinomial(scaled.softmax(-1), 1, generator=generator)[:, 0]
        logp = logits.log_softmax(-1).gather(1, token[:, None])[:, 0]
        tokens.append(token.masked_fill(done, tokenizer.pad))
        logps.append(logp.masked_fill(done, 0.0))
        real = torch.cat([real, ~done[:, None]], 1)
        done = done | (token == tokenizer.eos)
        if done.all():
            break
        ids = tokens[-1][:, None]
    return torch.stack(tokens, 1), torch.stack(logps, 1)


def response_logprobs(model: TinyLM, tokenizer: Tokenizer, prompts: Tensor, responses: Tensor) -> Tensor:
    """Log-prob of every response token [B, R] from one full forward pass. Padding entries are 0."""
    ids = torch.cat([prompts, responses], 1)
    logits = model(ids[:, :-1], ids[:, :-1] != tokenizer.pad)[:, prompts.shape[1] - 1:]
    logps = logits.log_softmax(-1).gather(2, responses[:, :, None])[:, :, 0]
    return logps.masked_fill(responses == tokenizer.pad, 0.0)


def respond(model: TinyLM, tokenizer: Tokenizer, prompts: list[str], seed: int, temperature: float = 0.6,
            top_p: float = 0.95, batch_size: int = 128) -> list[str]:
    """One text response per prompt, with the thesis's evaluation sampling (sec 2.5.1) by default."""
    generator = torch.Generator().manual_seed(seed)
    texts: list[str] = []
    for i in range(0, len(prompts), batch_size):
        ids, _ = sample(model, tokenizer, pad_prompts(tokenizer, prompts[i:i + batch_size]), generator,
                        temperature, top_p)
        texts += [tokenizer.decode(row) for row in ids.tolist()]
    return texts
