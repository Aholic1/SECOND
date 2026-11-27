"""CPU tests for second_qr.py (no model needed):  python audit/second_qr/test_second_qr.py"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import second_qr as qr  # noqa: E402

PROMPT = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, "
          "detailed, and polite answers to the user's questions. USER: <image>\nIs there a chair in the image?\n"
          "Answer the question using a single word or phrase. ASSISTANT:")
LARGEST = 48
GRIDS = {-2: 6, -1: 12, 0: 24}


class FakeTok:
    def __call__(self, text, return_tensors=None):
        return {"input_ids": [list(range(len(text.split()) + 1))]}  # +1 = BOS


def fake_model():
    def tower(g):
        return SimpleNamespace(vision_tower=SimpleNamespace(vision_model=SimpleNamespace(
            embeddings=SimpleNamespace(num_patches=g * g))))
    return SimpleNamespace(model=SimpleNamespace(
        downsampled_vision_towers={"-2": tower(6), "-1": tower(12)}, vision_tower=tower(24)))


def full_masks():
    return {s: torch.ones(LARGEST, LARGEST) for s in (-2, -1, 0, 1)}


def test_generic_prompt():
    g = qr.build_generic_prompt(PROMPT)
    assert g.startswith(PROMPT.split("<image>\n")[0] + "<image>\n" + qr.GENERIC_QUESTION + "\nAnswer the question")
    assert g.endswith(" ASSISTANT:") and "chair" not in g
    assert g.split("<image>")[0] == PROMPT.split("<image>")[0]  # identical prefix -> identical token offsets


def test_layout_and_scatter():
    masks = full_masks()
    masks[-1][:, :8] = 0  # two 12-grid columns dropped at stage -1
    masks[0][:] = 0
    n_text = 40
    prefix = len(FakeTok()(PROMPT.split("<image>")[0])["input_ids"][0])
    seq = n_text - 1 + 36 + (144 - 24)
    lay = qr.stage_layout(fake_model(), FakeTok(), PROMPT, [-2, -1, 0, 1], -1, masks, seq_len=seq, n_text_ids=n_text)
    assert [e["stage"] for e in lay] == [-2, -1]
    assert (lay[0]["start"], lay[0]["end"]) == (prefix, prefix + 36)
    assert (lay[1]["start"], lay[1]["end"]) == (prefix + 36, prefix + 36 + 120)
    try:
        qr.stage_layout(fake_model(), FakeTok(), PROMPT, [-2, -1, 0, 1], -1, masks, seq_len=seq + 1, n_text_ids=n_text)
        raise AssertionError("length mismatch not detected")
    except ValueError:
        pass
    # scatter puts token k of the stage on the k-th used cell in row-major order
    vec = torch.zeros(seq)
    vec[lay[1]["start"] + 5] = 1.0
    s = qr.stage_score(vec + 1e-9, None, lay[1], eps=1.0)
    used_idx = lay[1]["used"].flatten().nonzero().flatten()
    assert s.flatten().argmax().item() == used_idx[5].item()
    assert (s[:, :2] == 0).all()


def test_attention_extraction():
    S, layers = 50, 4
    att = tuple(torch.rand(1, 3, S, S) for _ in range(layers))
    out = {"attentions": (att,)}
    v = qr.answer_token_attention(out, (2,))
    assert torch.allclose(v, att[2][0, :, -1, :].mean(0))
    v2 = qr.answer_token_attention(out, (1, 2))
    assert torch.allclose(v2, (att[1][0, :, -1, :].mean(0) + att[2][0, :, -1, :].mean(0)) / 2)


def toy_scene(g=24):
    """A question-independent hot-spot pattern plus a faint bump on a small target (2x2 cells)."""
    torch.manual_seed(0)
    sink = torch.rand(g, g) ** 4 + 0.02          # heavy-tailed, same for every prompt
    target = torch.zeros(g, g, dtype=torch.bool)
    target[20:22, 3:5] = True
    sink[target] = 0.5 * sink.min()              # the target is the least salient region
    q = sink.clone()
    q[target] *= 1.8                             # the question raises attention there, still below every other cell
    return sink, q, target


def test_relative_keeps_small_target_where_raw_drops_it():
    g = 24
    sink, q, target = toy_scene(g)
    entry = {"stage": 0, "start": 0, "end": g * g, "grid": g, "used": torch.ones(g, g, dtype=torch.bool)}
    content = torch.ones(g, g, dtype=torch.bool)
    raw = qr.stage_score(q.flatten(), None, entry, eps=1.0)
    rel = qr.stage_score(q.flatten(), sink.flatten(), entry, eps=1.0)
    keep_raw = qr.select_cells(raw, content, content, 0.92, hot_frac=0, dilate=0)
    keep_rel = qr.select_cells(rel, content, content, 0.92, hot_frac=0, dilate=0)
    assert int(keep_raw.sum()) == int(keep_rel.sum()) == math.ceil(0.92 * g * g)      # same budget
    assert not keep_raw[target].any(), "toy: raw attention should drop the non-salient target"
    assert keep_rel[target].all(), "relative attention must keep the asked-about target"
    # a second question about another object gets a different map (question-conditioned)
    q2 = sink.clone()
    q2[2:4, 18:20] *= 1.8
    rel2 = qr.stage_score(q2.flatten(), sink.flatten(), entry, eps=1.0)
    raw2 = qr.stage_score(q2.flatten(), None, entry, eps=1.0)
    corr = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
    assert corr(raw, raw2) > 0.95 and corr(rel, rel2) < 0.2


def test_budget_padding_and_recovery():
    g = 12
    content = torch.ones(g, g, dtype=torch.bool)
    content[:, :3] = False                                  # 3 padding columns
    observed = torch.ones(g, g, dtype=torch.bool)
    observed[5:7, 5:7] = False                              # content cells dropped at an earlier stage
    cand = observed & content
    score = torch.rand(g, g)
    score[:, :3] = 100.0                                    # padding has the highest raw score
    score[4, 5] = 50.0                                      # hottest content cell, next to the dropped block
    k = qr.select_cells(score, cand, content, 0.9, hot_frac=0.0, dilate=0, pad="keep")
    assert k[:, :3].all() and int((k & cand).sum()) == math.ceil(0.9 * int(cand.sum()))
    assert not k[5:7, 5:7].any()                            # without the hot-zone rule nothing comes back
    k = qr.select_cells(score, cand, content, 0.9, hot_frac=0.0, dilate=0, pad="drop")
    assert not k[:, :3].any() and int(k.sum()) == math.ceil(0.9 * int(cand.sum()))
    k = qr.select_cells(score, cand, content, 0.9, hot_frac=0.02, dilate=1, pad="drop")
    assert k[5, 5] and k[5, 6], "neighbours of the hottest cell must be recovered"
    assert int((k & cand).sum()) == math.ceil(0.9 * int(cand.sum())), "budget on rankable cells unchanged"
    k = qr.select_cells(score, cand, content, 0.5, hot_frac=0.0, dilate=0, floor_stride=4, pad="drop")
    assert k[2::4, 2::4][content[2::4, 2::4]].all()         # coverage floor
    m = qr.to_mask(k, torch.zeros(LARGEST, LARGEST))
    assert m.shape == (LARGEST, LARGEST) and m.dtype == torch.float32 and int(m.sum()) == int(k.sum()) * 16


def test_transition_and_min_stage():
    masks = full_masks()
    lay = qr.stage_layout(fake_model(), FakeTok(), PROMPT, [-2, -1, 0, 1], -2, masks)
    S = lay[-1]["end"] + 10
    qv, gv = torch.rand(S), torch.rand(S)
    cfg = qr.QRConfig(signal="relative", min_source_stage=-1)
    mask, diag = qr.qr_transition(cfg, lay, qv, None, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    assert mask.all() and diag["qr_keep"].all()             # coarsest transition keeps everything
    cfg = qr.QRConfig(signal="relative")
    mask, diag = qr.qr_transition(cfg, lay, qv, gv, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    assert 0 < mask.mean() < 1 and set(mask.unique().tolist()) == {0.0, 1.0}
    # nested stages + fusion
    masks[-1] = mask
    lay2 = qr.stage_layout(fake_model(), FakeTok(), PROMPT, [-2, -1, 0, 1], -1, masks)
    S2 = lay2[-1]["end"] + 10
    for fuse in ("current", "mean"):
        cfg = qr.QRConfig(signal="relative", fuse=fuse)
        m2, d2 = qr.qr_transition(cfg, lay2, torch.rand(S2), torch.rand(S2), 0.9, {}, torch.zeros(LARGEST, LARGEST))
        assert m2.shape == (LARGEST, LARGEST) and torch.isfinite(d2["qr_score"]).all()


def repo_set_pad_mask(size, origin_x, origin_y, stage, image_size=336, patch=14):
    """Copy of LlavaLlamaForRecursion.set_pad_mask for one stage."""
    grid = int(image_size * pow(2, stage) // patch)
    t = torch.zeros(grid, grid)
    step = size / grid
    init_x = init_y = 0
    sx = sy = 0
    while sx <= (size - origin_x) / 2:
        sx += step; init_x += 1
    while sy <= (size - origin_y) / 2:
        sy += step; init_y += 1
    end_x, end_y = init_x, init_y
    while sx < (size + origin_x) / 2:
        sx += step; end_x += 1
    while sy < (size + origin_y) / 2:
        sy += step; end_y += 1
    t[init_y - 1:end_y, init_x - 1:end_x] = 1
    return F.interpolate(t[None, None], size=(LARGEST, LARGEST), mode="nearest")[0, 0]


def test_repo_pad_mask_covers_all_content():
    """SECOND's own pad mask (reused by QR) must not mark a cell as padding if >5% of it is image content.
    (Slivers under one pixel can occur because set_pad_mask does not round the paste offset.)"""
    for (w, h) in [(640, 480), (480, 640), (640, 427), (500, 375), (640, 640), (333, 500), (640, 360)]:
        size = max(384, w, h)
        left, top = (size - w) // 2, (size - h) // 2
        for stage, g in GRIDS.items():
            pm = repo_set_pad_mask(size, w, h, stage)
            cells = qr.content_cells({stage: pm}, stage, g, "cpu")
            s = size / g
            for i in range(g):
                for j in range(g):
                    ox = min((j + 1) * s, left + w) - max(j * s, left)
                    oy = min((i + 1) * s, top + h) - max(i * s, top)
                    if ox > 0 and oy > 0 and ox * oy / (s * s) > 0.05:
                        assert cells[i, j], f"content cell marked as padding: image {w}x{h}, stage {stage}, cell {i},{j}"


def test_config():
    assert not qr.QRConfig.from_env({}).enabled
    c = qr.QRConfig.from_env({"SECOND_QR_SIGNAL": "relative", "SECOND_QR_LAYERS": "12,14,16"})
    assert c.enabled and c.needs_generic and c.layers == (12, 14, 16)
    assert not qr.QRConfig.from_env({"SECOND_QR_SIGNAL": "direct"}).needs_generic
    try:
        qr.QRConfig.from_env({"SECOND_QR_SIGNAL": "foo"})
        raise AssertionError
    except ValueError:
        pass


def test_random_control():
    masks = full_masks()
    lay = qr.stage_layout(fake_model(), FakeTok(), PROMPT, [-2, -1, 0, 1], -1, masks)
    S = lay[-1]["end"] + 10
    torch.manual_seed(3)
    q1, q2 = torch.rand(S), torch.rand(S)
    cfg = qr.QRConfig.from_env({"SECOND_QR_SIGNAL": "random"})
    assert cfg.enabled and not cfg.needs_generic
    m1, d1 = qr.qr_transition(cfg, lay, q1, None, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    m1b, d1b = qr.qr_transition(cfg, lay, q1.clone(), None, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    m2, d2 = qr.qr_transition(cfg, lay, q2, None, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    assert torch.equal(d1["qr_score"], d1b["qr_score"]), "same question must give the same random score"
    assert not torch.equal(d1["qr_score"], d2["qr_score"]), "different questions must get different scores"
    # same budget as the attention arm
    dd, _ = qr.qr_transition(qr.QRConfig(signal="direct"), lay, q1, None, 0.9, {}, torch.zeros(LARGEST, LARGEST))
    assert int(m1.sum()) == int(dd.sum()) or abs(int(m1.sum()) - int(dd.sum())) <= 16 * 9, "budget comparable"
    # the ranking must not follow attention
    rel = qr.stage_score(q1, None, lay[-1], 1.0)
    c = torch.corrcoef(torch.stack([rel.flatten(), d1["qr_score"].flatten()]))[0, 1].abs().item()
    assert c < 0.2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
