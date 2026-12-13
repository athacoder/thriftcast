"""The Thriftcast model: a decoder-only transformer over patches of 16 points.

- Causal instance normalisation: patch t is scaled by the mean and standard deviation of
  every observed point up to the end of patch t. Normalising by the whole window would let
  early positions see statistics of the values they are trained to predict, because every
  position is trained at once. At the last position this is plain instance normalisation
  over the context, which is what forecasting uses.
- Patch embedding: the 16 scaled values and their 16 observed flags (NaN = missing or
  padding) go through a residual MLP to one token.
- Blocks: pre-norm (RMSNorm), causal self-attention with rotary position encoding, GELU MLP.
- Head: the 9 quantiles of each of the next patch's 16 points, in the scale of the
  position that predicts them; pinball loss.
- Forecasting rolls forward a patch at a time, feeding the median back as the next patch.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from thriftcast.metrics import QUANTILES

PATCH = 16
CONTEXT = 1024  # points the model reads: 64 patches
CLIP = 100.0  # bound on scaled values, so a jump after a flat stretch cannot blow up


@dataclass(frozen=True)
class ModelConfig:
    d: int = 256
    layers: int = 6
    heads: int = 4
    patch: int = PATCH

    def params(self) -> int:
        return sum(p.numel() for p in Thriftcast(self).parameters())


def causal_scale(values: torch.Tensor, patch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """values [B, T*patch] with NaN -> (loc, scale), each [B, T], from points up to patch t."""
    b, n = values.shape
    x = values.view(b, n // patch, patch)
    seen = torch.isfinite(x)
    v = torch.where(seen, x, 0.0).double()
    count = seen.sum(-1).cumsum(-1).double()
    total = v.sum(-1).cumsum(-1)
    squares = (v * v).sum(-1).cumsum(-1)
    loc = torch.where(count > 0, total / count.clamp(min=1), 0.0)
    var = (squares / count.clamp(min=1) - loc**2).clamp(min=0)
    floor = 1e-3 * loc.abs() + 1e-6  # a constant stretch still gets a usable scale
    scale = torch.where(count > 0, torch.maximum(var.sqrt(), floor), 1.0)
    return loc.to(values.dtype), scale.to(values.dtype)


def rope(x: torch.Tensor) -> torch.Tensor:
    """Rotary position encoding over the sequence axis of x [B, heads, T, head_dim]."""
    t, half = x.shape[-2], x.shape[-1] // 2
    freq = 10_000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freq[None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__()
        self.hidden, self.out, self.skip = (nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out),
                                            nn.Linear(d_in, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.out(F.gelu(self.hidden(x))) + self.skip(x)
        return out


class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        out: torch.Tensor = x + self.ff(self.n2(x))
        return out


class Thriftcast(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        p, d = config.patch, config.d
        self.embed = ResidualMLP(2 * p, d, d)
        self.blocks = nn.ModuleList(Block(d, config.heads) for _ in range(config.layers))
        self.norm = nn.RMSNorm(d)
        self.head = ResidualMLP(d, d, p * len(QUANTILES))

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """values [B, T*patch] with NaN -> (quantiles [B, T, patch, 9] scaled, loc, scale).

        Position t predicts patch t+1 in the scale (loc[:, t], scale[:, t])."""
        b, n = values.shape
        p = self.config.patch
        loc, scale = causal_scale(values, p)
        x = values.view(b, n // p, p)
        seen = torch.isfinite(x)
        z = ((x - loc[..., None]) / scale[..., None]).clamp(-CLIP, CLIP)
        h = self.embed(torch.cat([torch.where(seen, z, 0.0), seen.to(z.dtype)], dim=-1))
        for block in self.blocks:
            h = block(h)
        q = self.head(self.norm(h)).view(b, n // p, p, len(QUANTILES))
        return q, loc, scale


def pinball_loss(values: torch.Tensor, q: torch.Tensor, loc: torch.Tensor,
                 scale: torch.Tensor) -> torch.Tensor:
    """Mean quantile loss of each position's forecast of the next patch, in its own scale.

    Positions with nothing observed yet, and missing target points, are left out."""
    b, n = values.shape
    p = q.shape[2]
    x = values.view(b, n // p, p)
    target = ((x[:, 1:] - loc[:, :-1, None]) / scale[:, :-1, None]).clamp(-CLIP, CLIP)
    has_context = torch.isfinite(x[:, :-1]).any(-1, keepdim=True)
    valid = torch.isfinite(target) & has_context
    levels = torch.tensor(QUANTILES, device=q.device, dtype=q.dtype)
    error = torch.where(valid, target, 0.0)[..., None] - q[:, :-1]
    loss = torch.maximum(levels * error, (levels - 1) * error)
    return (loss * valid[..., None]).sum() / (valid.sum() * len(QUANTILES)).clamp(min=1)


@torch.no_grad()
def forecast(model: Thriftcast, contexts: list[np.ndarray], h: int,
             device: str | torch.device) -> np.ndarray:
    """Quantile forecasts [n, 9, h]: roll forward a patch at a time on the median."""
    p = model.config.patch
    window = np.full((len(contexts), CONTEXT), np.nan, np.float32)
    for i, c in enumerate(contexts):
        c = np.asarray(c, np.float32)[-CONTEXT:]
        window[i, CONTEXT - len(c):] = c
    values = torch.from_numpy(window).to(device)
    steps = math.ceil(h / p)
    out = []
    model.eval()
    for _ in range(steps):
        with torch.autocast(values.device.type, dtype=torch.bfloat16,
                            enabled=values.device.type == "cuda"):
            q, loc, scale = model(values)
        nxt = q[:, -1].float() * scale[:, -1, None, None].float() + loc[:, -1, None, None].float()
        nxt = nxt.sort(dim=-1).values  # quantiles are predicted jointly and can cross
        out.append(nxt)
        values = torch.cat([values[:, p:], nxt[..., QUANTILES.index(0.5)]], dim=1)
    result = torch.cat(out, dim=1)[:, :h].permute(0, 2, 1)
    return np.asarray(result.cpu().numpy(), np.float64)


class ThriftcastForecaster:
    """A trained checkpoint behind the evaluation harness's Forecaster interface."""

    def __init__(self, path: str, device: str = "cuda") -> None:
        from pathlib import Path

        state = torch.load(path, map_location=device, weights_only=False)
        self.model = Thriftcast(ModelConfig(**state["model_config"])).to(device)
        self.model.load_state_dict(state["model"])
        self.device = device
        self.name = Path(path).parent.name

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        return forecast(self.model, contexts, h, self.device)


def describe(config: ModelConfig) -> dict[str, int]:
    return {**asdict(config), "params": config.params()}
