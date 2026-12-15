"""The Thriftcast model: a decoder-only transformer over patches of 16 points.

The defaults below are the Phase 3 design; ModelConfig switches build the Phase 4
ablation variants (value bins, encoder-only, no normalisation, point head, patch size).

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
CONTEXT = 1024  # points the model reads
CLIP = 100.0  # bound on scaled values, so a jump after a flat stretch cannot blow up
HORIZON = 64  # points the encoder variant forecasts in one pass
N_BINS, BIN_RANGE = 4094, 15.0  # Chronos' value vocabulary
LEADS = 64  # forecast steps the point head's conformal offsets cover
MEDIAN = QUANTILES.index(0.5)


@dataclass(frozen=True)
class ModelConfig:
    """The Phase 3 design is the default; the other fields exist for the Phase 4 ablations."""

    d: int = 256
    layers: int = 6
    heads: int = 4
    patch: int = PATCH
    context: int = CONTEXT
    tokens: str = "patch"  # or "bins": one token per point, a class per value bin
    arch: str = "decoder"  # or "encoder": bidirectional, the whole horizon in one pass
    norm: bool = True  # instance normalisation
    head: str = "quantile"  # or "point": the median only, intervals by conformal offsets

    def __post_init__(self) -> None:
        if self.tokens == "bins" and (self.patch, self.arch, self.head) != (1, "decoder",
                                                                          "quantile"):
            raise ValueError("bins need patch=1, the decoder and the quantile head")
        if self.head == "point" and self.arch != "decoder":
            raise ValueError("the point head is only built for the decoder")
        if self.context % self.patch or HORIZON % self.patch:
            raise ValueError("context and horizon must be whole patches")

    def step(self) -> int:
        """Points produced per forward pass when forecasting."""
        return HORIZON if self.arch == "encoder" else self.patch

    def window(self) -> int:
        """Training window: the context and the points it is trained to predict."""
        return self.context + self.step()

    def seq_len(self) -> int:
        return self.window() // self.patch

    def outputs(self) -> int:
        return 1 if self.head == "point" else len(QUANTILES)

    def params(self) -> int:
        with torch.device("meta"):  # counts without allocating, so large sizes are cheap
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
    def __init__(self, d: int, heads: int, causal: bool = True) -> None:
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=self.causal)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        out: torch.Tensor = x + self.ff(self.n2(x))
        return out


def _pinball(target: torch.Tensor, q: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss of q [..., K] against target [...] where valid; K=1 is the median."""
    levels = torch.tensor(QUANTILES if q.shape[-1] > 1 else (0.5,), device=q.device,
                          dtype=q.dtype)
    error = torch.where(valid, target, 0.0)[..., None] - q
    loss = torch.maximum(levels * error, (levels - 1) * error)
    return (loss * valid[..., None]).sum() / (valid.sum() * q.shape[-1]).clamp(min=1)


class Thriftcast(nn.Module):
    centers: torch.Tensor
    edges: torch.Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        p, d = config.patch, config.d
        if config.tokens == "bins":
            self.embed: nn.Module = nn.Embedding(N_BINS + 1, d)  # the last row: missing
            self.head: nn.Module = nn.Linear(d, N_BINS)
            centers = torch.linspace(-BIN_RANGE, BIN_RANGE, N_BINS)
            self.register_buffer("centers", centers, persistent=False)
            self.register_buffer("edges", (centers[1:] + centers[:-1]) / 2, persistent=False)
        else:
            self.embed = ResidualMLP(2 * p, d, d)
            self.head = ResidualMLP(d, d, p * config.outputs())
        if config.arch == "encoder":
            self.query = nn.Parameter(0.02 * torch.randn(d))
        causal = config.arch == "decoder"
        self.blocks = nn.ModuleList(Block(d, config.heads, causal) for _ in range(config.layers))
        self.norm = nn.RMSNorm(d)
        self.clip = CLIP if config.norm else math.inf

    def _stats(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token (loc, scale) [B, T]: causal for the decoder, the whole context for the
        encoder, (0, 1) with normalisation off."""
        b, n = values.shape
        t = n // self.config.patch
        if not self.config.norm:
            return values.new_zeros(b, t), values.new_ones(b, t)
        loc, scale = causal_scale(values, self.config.patch)
        if self.config.arch == "encoder":
            return loc[:, -1:].expand(b, t), scale[:, -1:].expand(b, t)
        return loc, scale

    def _scaled(self, x: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return ((x - loc) / scale).clamp(-self.clip, self.clip)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """values [B, n] with NaN -> (out, loc, scale), loc and scale [B, T] per input token.

        Decoder: n = T patches; out [B, T, patch, K] (or bin logits [B, T, N_BINS]) where
        position t predicts the next patch in the scale of t. Encoder: n is the context;
        out [B, HORIZON/patch, patch, K] is the horizon after it, in the context's scale."""
        b, n = values.shape
        p = self.config.patch
        loc, scale = self._stats(values)
        x = values.view(b, n // p, p)
        seen = torch.isfinite(x)
        z = self._scaled(x, loc[..., None], scale[..., None])
        if self.config.tokens == "bins":
            idx = torch.bucketize(z[..., 0].clamp(-BIN_RANGE, BIN_RANGE), self.edges)
            h = self.embed(torch.where(seen[..., 0], idx, N_BINS))
        else:
            h = self.embed(torch.cat([torch.where(seen, z, 0.0), seen.to(z.dtype)], dim=-1))
        if self.config.arch == "encoder":
            h = torch.cat([h, self.query.to(h.dtype).expand(b, HORIZON // p, -1)], dim=1)
        for block in self.blocks:
            h = block(h)
        out = self.head(self.norm(h))
        if self.config.tokens == "bins":
            return out, loc, scale
        if self.config.arch == "encoder":
            out = out[:, -(HORIZON // p):]
        return out.view(b, -1, p, self.config.outputs()), loc, scale

    def loss(self, values: torch.Tensor) -> torch.Tensor:
        """Training loss on windows [B, config.window()], in each prediction's own scale.

        Missing targets, and predictions made with nothing observed yet, are left out."""
        b, p = values.shape[0], self.config.patch
        if self.config.arch == "encoder":
            context, future = values[:, :-HORIZON], values[:, -HORIZON:]
            q, loc, scale = self(context)
            target = self._scaled(future.view(b, -1, p), loc[:, :1, None], scale[:, :1, None])
            valid = torch.isfinite(target) & torch.isfinite(context).any(-1)[:, None, None]
            return _pinball(target, q.float(), valid)
        out, loc, scale = self(values)
        x = values.view(b, -1, p)
        target = self._scaled(x[:, 1:], loc[:, :-1, None], scale[:, :-1, None])
        valid = torch.isfinite(target) & torch.isfinite(x[:, :-1]).any(-1, keepdim=True)
        if self.config.tokens == "bins":
            idx = torch.bucketize(target[..., 0].clamp(-BIN_RANGE, BIN_RANGE), self.edges)
            keep = valid[..., 0]
            return F.cross_entropy(out[:, :-1][keep].float(), idx[keep])
        return _pinball(target, out[:, :-1].float(), valid)

    def predict_next(self, values: torch.Tensor) -> torch.Tensor:
        """values [B, context] -> the next config.step() points [B, step, K], real units."""
        out, loc, scale = self(values)
        if self.config.tokens == "bins":
            cdf = out[:, -1].float().softmax(-1).cumsum(-1)
            levels = torch.tensor(QUANTILES, device=cdf.device).expand(len(cdf), -1)
            idx = torch.searchsorted(cdf.contiguous(), levels.contiguous()).clamp(max=N_BINS - 1)
            z = self.centers[idx][:, None, :]
        else:
            z = out[:, -1].float() if self.config.arch == "decoder" else out.float().flatten(1, 2)
        result: torch.Tensor = z * scale[:, -1, None, None].float() + loc[:, -1, None, None].float()
        return result


def pinball_loss(values: torch.Tensor, q: torch.Tensor, loc: torch.Tensor,
                 scale: torch.Tensor) -> torch.Tensor:
    """The decoder's loss from its outputs: position t's forecast of patch t+1."""
    b, n = values.shape
    x = values.view(b, n // q.shape[2], q.shape[2])
    target = ((x[:, 1:] - loc[:, :-1, None]) / scale[:, :-1, None]).clamp(-CLIP, CLIP)
    valid = torch.isfinite(target) & torch.isfinite(x[:, :-1]).any(-1, keepdim=True)
    return _pinball(target, q[:, :-1], valid)


def _context_scale(model: Thriftcast, values: torch.Tensor) -> torch.Tensor:
    if not model.config.norm:
        return values.new_ones(len(values))
    return causal_scale(values, model.config.patch)[1][:, -1]


@torch.no_grad()
def forecast(model: Thriftcast, contexts: list[np.ndarray], h: int,
             device: str | torch.device, calibration: np.ndarray | None = None) -> np.ndarray:
    """Quantile forecasts [n, 9, h]: roll forward on the median.

    The point head's intervals are the median plus the context's scale times the
    calibration offsets of each lead [LEADS, 9]; without calibration all 9 rows are the
    median."""
    c = model.config.context
    window = np.full((len(contexts), c), np.nan, np.float32)
    for i, x in enumerate(contexts):
        x = np.asarray(x, np.float32)[-c:]
        window[i, c - len(x):] = x
    values = torch.from_numpy(window).to(device)
    context_scale = _context_scale(model, values)
    out = []
    model.eval()
    for _ in range(math.ceil(h / model.config.step())):
        with torch.autocast(values.device.type, dtype=torch.bfloat16,
                            enabled=values.device.type == "cuda"):
            nxt = model.predict_next(values).float()
        nxt = nxt.sort(dim=-1).values  # quantiles are predicted jointly and can cross
        out.append(nxt)
        median = nxt[..., MEDIAN if nxt.shape[-1] > 1 else 0]
        values = torch.cat([values[:, median.shape[1]:], median], dim=1)
    result = torch.cat(out, dim=1)[:, :h]
    if result.shape[-1] == 1:
        offsets = torch.zeros(h, len(QUANTILES), device=result.device)
        if calibration is not None:
            rows = np.minimum(np.arange(h), len(calibration) - 1)  # later leads reuse the last
            offsets = torch.as_tensor(calibration[rows], dtype=torch.float32,
                                      device=result.device)
        result = result + context_scale.float()[:, None, None] * offsets
    return np.asarray(result.permute(0, 2, 1).cpu().numpy(), np.float64)


def calibrate(model: Thriftcast, windows: np.ndarray, device: str | torch.device) -> np.ndarray:
    """Split-conformal offsets for the point head: per lead, the 9 quantiles of the scaled
    residual (actual - forecast) / context scale over held-back windows [N, context+LEADS].
    """
    contexts, future = windows[:, :-LEADS], windows[:, -LEADS:]
    median = forecast(model, list(contexts), LEADS, device)[:, MEDIAN]
    scale = _context_scale(model, torch.from_numpy(
        contexts[:, -model.config.context:].copy())).double().numpy()
    residual = (future - median) / scale[:, None]
    offsets = np.nanquantile(residual, QUANTILES, axis=0).T  # [LEADS, 9]
    return np.asarray(np.nan_to_num(offsets), np.float32)


class ThriftcastForecaster:
    """A trained checkpoint behind the evaluation harness's Forecaster interface."""

    def __init__(self, path: str, device: str = "cuda") -> None:
        from pathlib import Path

        state = torch.load(path, map_location=device, weights_only=False)
        self.model = Thriftcast(ModelConfig(**state["model_config"])).to(device)
        self.model.load_state_dict(state["model"])
        self.calibration = state.get("calibration")
        self.device = device
        self.name = Path(path).parent.name

    def predict(self, contexts: list[np.ndarray], h: int, season: int) -> np.ndarray:
        return forecast(self.model, contexts, h, self.device, self.calibration)


def describe(config: ModelConfig) -> dict[str, int]:
    return {**asdict(config), "params": config.params()}
