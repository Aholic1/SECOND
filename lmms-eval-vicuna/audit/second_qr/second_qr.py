"""Question-relative (QR) patch selection for SECOND.

Drop-in replacement for the *ranking* used by SECOND's ``attn_topk`` selector. Off by default:
with SECOND_QR_SIGNAL unset (or "legacy") nothing here runs and SECOND behaves exactly as before.

Why (audit, 3000 POPE questions): SECOND's selection map is the same for every question about an
image (r = 1.000 at stage -2), so small, non-salient targets get cut. Three things in get_heatmap
make it question-blind; each has a switch here so its effect can be measured separately:

  1. LLM attention is averaged over all 32 layers        -> SECOND_QR_LAYERS (default "14", as ViCrop)
  2. it is multiplied by the ViT's own attention rollout  -> signal "direct" drops that product
  3. question-independent hot spots are never removed     -> signal "relative" divides by the map of
     a generic prompt on the same image and masks (rel-att of "MLLMs Know Where to Look", ICLR 2025)

Environment variables
  SECOND_QR_SIGNAL            legacy | direct | relative | random (default legacy = disabled;
                              random = control arm: same selection rules, random ranking)
  SECOND_QR_LAYERS            comma list of LLM layers            (default 14)
  SECOND_QR_EPS               smoothing, in units of uniform share (default 1.0)
  SECOND_QR_FUSE              current | mean   stages used for the score (default current)
  SECOND_QR_MIN_SOURCE_STAGE  transitions from a coarser source stage keep everything (default -2)
  SECOND_QR_PAD               keep | drop      padding cells at target stages (default keep)
  SECOND_QR_HOT_FRAC          top share of cells whose neighbourhood is always kept (default 0.10)
  SECOND_QR_DILATE            neighbourhood radius in source-grid cells (default 1; 0 = off)
  SECOND_QR_FLOOR_STRIDE      keep every k-th content cell as a coverage floor (default 0 = off)
  SECOND_QR_DUMP_DIR          if set, save per-transition score maps for the first answer token
"""
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

GENERIC_QUESTION = "Write a general description of the image."
IMAGE_TAG = "<image>\n"
ASSISTANT_TAG = "ASSISTANT:"


@dataclass(frozen=True)
class QRConfig:
    signal: str = "legacy"
    layers: tuple = (14,)
    eps: float = 1.0
    fuse: str = "current"
    min_source_stage: int = -2
    pad: str = "keep"
    hot_frac: float = 0.10
    dilate: int = 1
    floor_stride: int = 0
    dump_dir: str = ""

    @property
    def enabled(self):
        return self.signal != "legacy"

    @property
    def needs_generic(self):
        return self.signal == "relative"

    @staticmethod
    def from_env(env=None):
        env = os.environ if env is None else env
        cfg = QRConfig(
            signal=env.get("SECOND_QR_SIGNAL", "legacy").strip().lower(),
            layers=tuple(int(x) for x in env.get("SECOND_QR_LAYERS", "14").split(",") if x.strip()),
            eps=float(env.get("SECOND_QR_EPS", "1.0")),
            fuse=env.get("SECOND_QR_FUSE", "current").strip().lower(),
            min_source_stage=int(env.get("SECOND_QR_MIN_SOURCE_STAGE", "-2")),
            pad=env.get("SECOND_QR_PAD", "keep").strip().lower(),
            hot_frac=float(env.get("SECOND_QR_HOT_FRAC", "0.10")),
            dilate=int(env.get("SECOND_QR_DILATE", "1")),
            floor_stride=int(env.get("SECOND_QR_FLOOR_STRIDE", "0")),
            dump_dir=env.get("SECOND_QR_DUMP_DIR", ""),
        )
        if cfg.signal not in ("legacy", "direct", "relative", "random"):
            raise ValueError(f"SECOND_QR_SIGNAL must be legacy|direct|relative|random, got {cfg.signal!r}")
        if cfg.fuse not in ("current", "mean") or cfg.pad not in ("keep", "drop"):
            raise ValueError("SECOND_QR_FUSE must be current|mean and SECOND_QR_PAD keep|drop")
        if not cfg.layers or cfg.eps < 0 or not 0 <= cfg.hot_frac <= 1 or cfg.dilate < 0 or cfg.floor_stride < 0:
            raise ValueError("invalid SECOND_QR_* numeric setting")
        return cfg


# --------------------------------------------------------------------------- prompt

def build_generic_prompt(prompt):
    """Same conversation, same image position, same trailing instruction; only the question changes.

    '... USER: <image>\\nIs there a chair in the image?\\nAnswer ... phrase. ASSISTANT:'
    -> '... USER: <image>\\nWrite a general description of the image.\\nAnswer ... phrase. ASSISTANT:'
    """
    if prompt.count(IMAGE_TAG) != 1:
        raise ValueError("QR selection expects exactly one '<image>\\n' in the prompt")
    head, rest = prompt.split(IMAGE_TAG)
    cut = rest.rfind(ASSISTANT_TAG)
    if cut < 0:
        raise ValueError("QR selection expects a vicuna-style prompt ending in 'ASSISTANT:'")
    body, tail = rest[:cut], rest[cut:]
    stripped = body.rstrip(" ")
    trailing_ws = body[len(stripped):]
    first, sep, remainder = stripped.partition("\n")
    return head + IMAGE_TAG + GENERIC_QUESTION + sep + remainder + trailing_ws + tail


# --------------------------------------------------------------------------- token bookkeeping

def stage_layout(model, tokenizer, prompt, stages, current_stage, image_mask, seq_len=None, n_text_ids=None):
    """Where each stage's visual tokens sit in the LLM sequence. Mirrors get_heatmap's bookkeeping.

    Returns a list (coarse -> current stage) of dicts: stage, start, end, grid, used (bool grid x grid).
    """
    prefix = len(tokenizer(prompt.split("<image>")[0], return_tensors="pt")["input_ids"][0])
    layout, offset = [], 0
    for stage in stages:
        if stage >= 1:
            raise NotImplementedError("QR selection ranks from source stages <= 0 only")
        tower = model.model.downsampled_vision_towers[str(stage)] if stage < 0 else model.model.vision_tower
        grid = int(math.sqrt(tower.vision_tower.vision_model.embeddings.num_patches))
        used = F.interpolate(image_mask[stage][None, None].float(), size=(grid, grid), mode="nearest")[0, 0] > 0.5
        n = int(used.sum())
        if n:
            layout.append({"stage": int(stage), "start": prefix + offset, "end": prefix + offset + n,
                           "grid": grid, "used": used})
            offset += n
        if stage == current_stage:
            break
    if not layout or layout[-1]["stage"] != current_stage:
        raise ValueError(f"stage {current_stage} has no visual tokens")
    if seq_len is not None and n_text_ids is not None:
        expected = n_text_ids - 1 + offset  # the <image> placeholder is replaced by the visual tokens
        if seq_len != expected:
            raise ValueError(f"QR token bookkeeping mismatch: attention length {seq_len}, expected {expected}")
    return layout


def answer_token_attention(outputs, layers):
    """Attention of the position that predicts the first answer token, head-mean, averaged over `layers`."""
    per_layer = outputs["attentions"][0]  # first generated token: tuple over layers of [1, heads, S, S]
    n_layers = len(per_layer)
    for layer in layers:
        if not -n_layers <= layer < n_layers:
            raise ValueError(f"SECOND_QR_LAYERS: layer {layer} outside 0..{n_layers - 1}")
    return torch.stack([per_layer[layer][0, :, -1, :].float().mean(dim=0) for layer in layers]).mean(dim=0)


# --------------------------------------------------------------------------- scoring (pure tensors)

def stage_score(q_vec, g_vec, entry, eps):
    """Per-token score of one stage scattered on its grid. g_vec=None -> direct attention share."""
    used = entry["used"]
    n = int(used.sum())
    q = q_vec[entry["start"]:entry["end"]].float()
    q = q / q.sum().clamp_min(1e-12)
    if g_vec is None:
        tokens = q * n  # 1.0 = uniform share
    else:
        g = g_vec[entry["start"]:entry["end"]].float()
        g = g / g.sum().clamp_min(1e-12)
        e = eps / n
        tokens = (q + e) / (g + e)  # 1.0 = same share as under the generic prompt
    grid = torch.zeros(used.numel(), dtype=torch.float32, device=q.device)
    grid[used.flatten()] = tokens
    return grid.view_as(used)


def fuse_scores(scores, layout, fuse):
    """Score on the current stage's grid. 'mean' averages the stages in which a cell was observed."""
    cur = layout[-1]
    if fuse == "current" or len(layout) == 1:
        return scores[-1]
    total = torch.zeros_like(scores[-1])
    count = torch.zeros_like(scores[-1])
    for score, entry in zip(scores, layout):
        rep = cur["grid"] // entry["grid"]
        up = score.repeat_interleave(rep, 0).repeat_interleave(rep, 1)
        seen = entry["used"].repeat_interleave(rep, 0).repeat_interleave(rep, 1).float()
        total += up * seen
        count += seen
    return total / count.clamp_min(1.0)


def select_cells(score, candidates, content, keep_ratio, hot_frac=0.10, dilate=1, floor_stride=0, pad="keep"):
    """Choose cells of the source grid to keep at the next stage.

    score       float [g, g]  higher = more relevant to the question
    candidates  bool  [g, g]  content cells that have a token at the source stage (rankable)
    content     bool  [g, g]  cells inside the original image (not padding)
    keep_ratio  share of candidates to keep (SECOND's own entropy rule supplies it)

    Order of precedence: (1) neighbourhood of the hottest cells, which may bring back content cells
    dropped earlier; (2) best remaining candidates until the budget is met; (3) optional coverage
    floor; (4) padding kept or dropped as a block, never ranked against content.
    """
    g = score.shape[0]
    n_cand = int(candidates.sum())
    keep = torch.zeros_like(candidates)
    if n_cand:
        budget = min(n_cand, max(1, math.ceil(keep_ratio * n_cand)))
        ranked = score.masked_fill(~candidates, float("-inf")).flatten()
        if hot_frac > 0 and dilate > 0:
            n_hot = max(1, math.ceil(hot_frac * n_cand))
            hot = torch.zeros(g * g, dtype=torch.bool, device=score.device)
            hot[torch.topk(ranked, n_hot).indices] = True
            k = 2 * dilate + 1
            grown = F.max_pool2d(hot.view(1, 1, g, g).float(), k, stride=1, padding=dilate)[0, 0] > 0
            keep |= grown & content
        remaining = budget - int((keep & candidates).sum())
        if remaining > 0:
            rest = ranked.masked_fill(keep.flatten(), float("-inf"))
            keep.view(-1)[torch.topk(rest, remaining).indices] = True
    if floor_stride > 0:
        floor = torch.zeros_like(keep)
        floor[floor_stride // 2::floor_stride, floor_stride // 2::floor_stride] = True
        keep |= floor & content
    if pad == "keep":
        keep |= ~content
    else:
        keep &= content
    return keep


def random_score(q_vec, entry):
    """Control arm: a random score per cell, identical every time the same question is run.

    The seed comes from this stage's attention values, which are bit-reproducible for a given question,
    stage and answer token, so the control is deterministic without needing the sample id.
    The attention values themselves are NOT used for ranking.
    """
    att = q_vec[entry["start"]:entry["end"]].double().cpu()
    seed = int((att * torch.arange(1, att.numel() + 1, dtype=torch.float64)).sum().item() * 1e6) % (2 ** 31 - 1)
    seed = (seed * 1_000_003 + entry["grid"]) % (2 ** 31 - 1)
    gen = torch.Generator().manual_seed(seed)
    g = entry["grid"]
    return torch.rand(g, g, generator=gen).to(q_vec.device)


def to_mask(keep, like):
    """Source-grid decision -> SECOND's image_mask format (float, largest grid)."""
    rep = like.shape[0] // keep.shape[0]
    return keep.repeat_interleave(rep, 0).repeat_interleave(rep, 1).to(dtype=like.dtype, device=like.device)


def content_cells(pad_mask, stage, grid, device):
    """Cells inside the original image at `grid` resolution; all True when no padding info exists."""
    if not pad_mask or stage not in pad_mask:
        return torch.ones(grid, grid, dtype=torch.bool, device=device)
    return F.interpolate(pad_mask[stage][None, None].float(), size=(grid, grid), mode="nearest")[0, 0].to(device) > 0.5


# --------------------------------------------------------------------------- one transition

def qr_transition(cfg, layout, q_vec, g_vec, keep_ratio, pad_mask, mask_like):
    """Full decision for one stage transition. Returns (target mask, diagnostics dict of tensors)."""
    cur = layout[-1]
    device = q_vec.device
    content = content_cells(pad_mask, cur["stage"], cur["grid"], device)
    if cur["stage"] < cfg.min_source_stage:
        keep = content.clone() if cfg.pad == "drop" else torch.ones_like(content)
        score = torch.zeros(cur["grid"], cur["grid"], device=device)
    else:
        if cfg.signal == "random":
            score = random_score(q_vec, cur)
        else:
            scores = [stage_score(q_vec, g_vec, entry, cfg.eps) for entry in layout]
            score = fuse_scores(scores, layout, cfg.fuse)
        keep = select_cells(score, cur["used"] & content, content, keep_ratio,
                            cfg.hot_frac, cfg.dilate, cfg.floor_stride, cfg.pad)
    diag = {"qr_score": score, "qr_keep": keep, "content": content, "observed": cur["used"],
            "keep_ratio": torch.tensor(float(keep_ratio))}
    return to_mask(keep, mask_like), diag


def dump_transition(cfg, sample_id, token_idx, source_stage, target_stage, diag):
    if not cfg.dump_dir or token_idx != 0 or sample_id is None:
        return
    import numpy as np
    out = Path(cfg.dump_dir) / str(sample_id)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"token_000_stage_{source_stage}_to_{target_stage}.npz",
                        **{k: v.detach().float().cpu().numpy() for k, v in diag.items()})
