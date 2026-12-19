"""Regroup existing tp8 slices (extract_gemma4_tp8.py: 4 cards x 2 engines) into tp10 slices
(5 cards x 2 engines), BIT-EXACTLY: no re-quantization, only cutting and joining the IF4 pairs.

An IF4 pair is (scales bf16 [N*K/64], data uint8 [N*K/2]) for an [N, K] matrix. Every row is K/64
independent 64-wide blocks of (1 bf16 scale, 32 packed bytes), so row ranges and 64-wide column
blocks can be cut and joined exactly.

tp10 layout (read by run/gemma4_card_tp10.py, run by run/gemma4_tp10.py):
  attention : new shards 0..7 keep the tp8 attention data and card metadata unchanged (the 16 query
              heads still sit on shards 0..7, 2 per card); shards 8 and 9 have NO heads (q/k/v/o
              None, q_heads [], groups_s [], groups_g [], kv_head None). Card 4's two engines only
              run the FFN.
  dense FFN : the 33 blocks of 64 neurons over 10 shards as contiguous ranges; shards 7, 8, 9 get
              4 blocks, the others 3 (3*7 + 4*3 = 33).
  experts   : 11 blocks of 64 neurons of EVERY expert. Shard k stores its base block k as
              experts[e] with n = 64 (the same in every layer), and the extra block 10 of expert e
              in layer li is stored on TWO holder shards: h1 = (e + li) % 10, h2 = (h1 + 1 +
              (e // 10) % 9) % 10. A holder h additionally stores experts_ext[e] = {"n": 128,
              gu/down for blocks [h, 10]} (gu rows: gate_h, gate_10, up_h, up_10; down columns:
              block h then block 10). At run time the shard assign_extras() picks computes the ext
              of an expert INSTEAD of its base block, so every block of every expert is computed
              exactly once per token.
  lm_head   : the vocabulary's 64-row blocks split evenly over the 10 shards (tp8 rows regrouped).
  router    : full bf16 copy per shard (unchanged); the embedding table stays on the host.

    python reslice_tp10.py SRC_DIR DST_DIR [--layers a:b] [--no-head]
    python reslice_tp10.py --selftest

DST/plan.json: P=10, the new cards, "expert_blocks_by_layer" = [[k]...] per layer, "extra_holders"
[li][e] = [h1, h2], embed_on_host True, config copied. Every layer is verified by reading it back:
the dense and the expert blocks reassembled from DST (both holders for the extras) equal the SRC
blocks bit for bit, likewise the lm_head. Writes go through .tmp + os.replace; a layer whose DST
files all exist is skipped.
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import torch

BLK = 64
P_SRC, P_DST = 8, 10
NQ = 16                                   # query heads of the 26B model (selftest metadata only)


# ----------------------------------------------------------------- IF4 pair helpers
def split_blocks(total, parts):
    """[(start, end)] of `total` 64-row blocks over `parts` shards, as evenly as possible."""
    b, e = divmod(total, parts)
    sizes = [b + (1 if i < e else 0) for i in range(parts)]
    starts = [sum(sizes[:i]) for i in range(parts)]
    return [(s, s + n) for s, n in zip(starts, sizes)]


def dense10_ranges(ndb):
    """The dense blocks over 10 shards: shards 7, 8, 9 get 4 blocks, the others 3."""
    assert ndb == 33, "dense10_ranges is written for the 26B model's 33 dense blocks"
    sizes = [3] * 7 + [4] * 3
    starts = [sum(sizes[:i]) for i in range(10)]
    return [(s, s + n) for s, n in zip(starts, sizes)]


def extra_holders(li, e):
    """The two shards storing the extra block 10 of expert e in layer li."""
    h1 = (e + li) % P_DST
    h2 = (h1 + 1 + (e // 10) % 9) % P_DST
    assert h2 != h1
    return [h1, h2]


def pair_rows(pair_, N, K, ranges):
    """Rows of an IF4 [N, K] pair: the concatenation of the row ranges [(r0, r1), ...] (exact cut)."""
    s, d = pair_
    s = s.view(N, K // 64)
    d = d.view(N, K // 2)
    ss = torch.cat([s[r0:r1].reshape(-1) for r0, r1 in ranges])
    dd = torch.cat([d[r0:r1].reshape(-1) for r0, r1 in ranges])
    return (ss.clone(), dd.clone())


def pair_cols(pair_, N, K, b0, b1):
    """Columns of an IF4 [N, K] pair: the whole 64-column blocks b0..b1-1 (an exact cut)."""
    s, d = pair_
    ss = s.view(N, K // 64)[:, b0:b1].contiguous().reshape(-1).clone()
    dd = d.view(N, K // 64, 32)[:, b0:b1, :].contiguous().reshape(-1).clone()
    return (ss, dd)


def pair_cat_rows(pairs):
    """Row concatenation of several [n_i, K] pairs: rows [m0; m1; ...]."""
    return (torch.cat([p[0] for p in pairs]).clone(), torch.cat([p[1] for p in pairs]).clone())


def pair_cat_k(pairs, N, Ks):
    """[N, K1] ++ [N, K2] ++ ... along K."""
    s = torch.cat([p[0].view(N, k // 64) for p, k in zip(pairs, Ks)], 1).reshape(-1).clone()
    d = torch.cat([p[1].view(N, k // 64, 32) for p, k in zip(pairs, Ks)], 1).reshape(-1).clone()
    return (s, d)


def clone_tree(obj):
    """Deep-clone every tensor so a saved file never holds the storage of a larger tensor."""
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, (list, tuple)):
        return type(obj)(clone_tree(v) for v in obj)
    if isinstance(obj, dict):
        return {k: clone_tree(v) for k, v in obj.items()}
    return obj


# ----------------------------------------------------------------- reassembly from SRC (8 shards)
def src_dense_full(src, src_plan):
    """The layer's full dense FFN as IF4 pairs: gu [2*ID, H] (gate rows, then up rows), down [H, ID]."""
    H = src_plan["hidden"]
    gates, ups, downs, Ks = [], [], [], []
    for k in range(P_SRC):
        m = src[k]["dense"]
        n = m["n"]
        assert n == (src_plan["cards"][k]["dense_blocks"][1] - src_plan["cards"][k]["dense_blocks"][0]) * BLK
        gates.append(pair_rows(m["gu"], 2 * n, H, [(0, n)]))
        ups.append(pair_rows(m["gu"], 2 * n, H, [(n, 2 * n)]))
        downs.append(m["down"])
        Ks.append(n)
    return pair_cat_rows(gates + ups), pair_cat_k(downs, H, Ks)


def src_expert_blocks(src, src_plan, li, e, neb):
    """The neb blocks of expert e in layer li as [(gate, up, down)] pairs, each [64, H] / [H, 64],
    gathered from the 8 tp8 shards (block b of expert e sits on the shard that holds it)."""
    H = src_plan["hidden"]
    xb = src_plan["expert_blocks_by_layer"][li]
    out = [None] * neb
    for k in range(P_SRC):
        m = src[k]["experts"][e]
        n = m["n"]
        blocks = xb[k]
        assert n == len(blocks) * BLK
        for j, b in enumerate(blocks):
            assert out[b] is None, "block %d stored twice" % b
            out[b] = (pair_rows(m["gu"], 2 * n, H, [(j * BLK, (j + 1) * BLK)]),
                      pair_rows(m["gu"], 2 * n, H, [(n + j * BLK, n + (j + 1) * BLK)]),
                      pair_cols(m["down"], H, n, j, j + 1))
    assert all(x is not None for x in out), "expert %d is missing blocks" % e
    return out


def dst_expert_blocks(dst, dst_plan, li, e, neb):
    """The neb blocks of expert e of layer li rebuilt from the DST slices: blocks 0..neb-2 from the
    base entries of the shards that store them, the extra from BOTH holders (which must agree)."""
    H = dst_plan["hidden"]
    out = [None] * neb
    for k in range(P_DST):
        m = dst[k]["experts"][e]
        assert m["n"] == BLK, "shard %d base expert n != 64" % k
        out[k] = (pair_rows(m["gu"], 2 * BLK, H, [(0, BLK)]),
                  pair_rows(m["gu"], 2 * BLK, H, [(BLK, 2 * BLK)]),
                  pair_cols(m["down"], H, BLK, 0, 1))
    extras = []
    for h in dst_plan["extra_holders"][li][e]:
        m = dst[h]["experts_ext"][e]
        assert m["n"] == 2 * BLK, "shard %d ext expert n != 128" % h
        extras.append((pair_rows(m["gu"], 4 * BLK, H, [(BLK, 2 * BLK)]),       # gate_10
                       pair_rows(m["gu"], 4 * BLK, H, [(3 * BLK, 4 * BLK)]),   # up_10
                       pair_cols(m["down"], H, 2 * BLK, 1, 2)))                # down_10
    assert out[neb - 1] is None, "the extra block must not sit on a base shard"
    a, b = extras
    for x, y in zip(a, b):
        assert _eq_pair(x, y), "the two holders disagree on the extra block of expert %d" % e
    out[neb - 1] = a
    return out




# ----------------------------------------------------------------- plan building
def build_plan(src_plan):
    """The tp10 plan from the tp8 one (see the module docstring)."""
    src_cards = src_plan["cards"]
    ndb = max(c["dense_blocks"][1] for c in src_cards)
    L = src_plan["layers"]
    NE = src_plan["config"]["num_experts"]
    vocab_end = max(c["vocab"][1] for c in src_cards)
    vb = split_blocks(vocab_end // BLK, P_DST)
    dr = dense10_ranges(ndb)
    cards = []
    for k in range(P_DST):
        if k < P_SRC:
            c = {"q_heads": list(src_cards[k]["q_heads"]),
                 "groups_s": src_cards[k]["groups_s"], "groups_g": src_cards[k]["groups_g"],
                 "kv_head": src_cards[k]["kv_head"]}          # attention metadata unchanged
        else:
            c = {"q_heads": [], "groups_s": [], "groups_g": [], "kv_head": None}
        c["dense_blocks"] = list(dr[k])
        c["expert_blocks"] = [k]
        c["vocab"] = [BLK * vb[k][0], BLK * vb[k][1]]
        cards.append(c)
    return {"P": P_DST, "cards": cards, "hidden": src_plan["hidden"], "layers": L, "block": BLK,
            "expert_blocks_by_layer": [[k for k in range(P_DST)] for _ in range(L)],
            "extra_holders": [[extra_holders(li, e) for e in range(NE)] for li in range(L)],
            "embed_on_host": True, "config": src_plan["config"]}


# ----------------------------------------------------------------- per-layer reslice + verify
def _save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _load(d, k, name):
    return torch.load(os.path.join(d, "card_%02d" % k, name), weights_only=False, map_location="cpu")


def reslice_layer(src_dir, dst_dir, li, src_plan, dst_plan, verify=True):
    """One layer: read each SRC file once, write the 10 DST files, verify by reading them back."""
    t0 = time.time()
    H = src_plan["hidden"]
    neb = max(b for row in src_plan["expert_blocks_by_layer"] for bl in row for b in bl) + 1
    src = [_load(src_dir, k, "layer_%02d.pt" % li) for k in range(P_SRC)]
    NE = len(src[0]["experts"])
    assert NE == src_plan["config"]["num_experts"]

    # ---- dense: full reassembly, then the new 10 ranges
    sd_gu, sd_down = src_dense_full(src, src_plan)
    ID = sd_gu[0].numel() * 64 // 2 // H                    # scales numel = 2*ID*H/64
    dst_dense = []
    for k in range(P_DST):
        b0, b1 = dst_plan["cards"][k]["dense_blocks"]
        dst_dense.append({"n": (b1 - b0) * BLK,
                          "gu": pair_rows(sd_gu, 2 * ID, H, [(b0 * BLK, b1 * BLK),
                                                             (ID + b0 * BLK, ID + b1 * BLK)]),
                          "down": pair_cols(sd_down, H, ID, b0, b1)})
    del sd_gu, sd_down

    # ---- experts: the neb blocks of every expert, then the base + ext entries
    blocks_by_e = [src_expert_blocks(src, src_plan, li, e, neb) for e in range(NE)]
    dst_experts = [[None] * NE for _ in range(P_DST)]
    dst_ext = [dict() for _ in range(P_DST)]
    for e in range(NE):
        bl = blocks_by_e[e]
        for k in range(P_DST):                                # base block k, n = 64
            g, u, d = bl[k]
            dst_experts[k][e] = {"n": BLK, "gu": pair_cat_rows([g, u]), "down": d}
        g10, u10, d10 = bl[neb - 1]
        for h in dst_plan["extra_holders"][li][e]:            # ext: blocks [h, 10], n = 128
            gh, uh, dh = bl[h]
            dst_ext[h][e] = {"n": 2 * BLK,
                             "gu": pair_cat_rows([gh, g10, uh, u10]),
                             "down": pair_cat_k([dh, d10], H, [BLK, BLK])}
    del blocks_by_e

    # ---- assemble and write the 10 layer files
    base = src[0]
    common = ("sliding", "head_dim", "layer_scalar", "ln_in", "ln_post_attn", "ln_pre_ff", "ln_pre_ff2",
              "ln_post_ff1", "ln_post_ff2", "ln_post_ff", "q_norm", "k_norm", "router_w")
    for k in range(P_DST):
        layer = {key: base[key] for key in common}
        if k < P_SRC:
            s = src[k]
            layer.update({"q": s["q"], "k": s["k"], "v": s["v"], "o": s["o"], "q_heads": s["q_heads"],
                          "groups_s": s["groups_s"], "groups_g": s["groups_g"], "kv_head": s["kv_head"]})
        else:
            layer.update({"q": None, "k": None, "v": None, "o": None, "q_heads": [], "groups_s": [],
                          "groups_g": [], "kv_head": None})
        layer["dense"] = dst_dense[k]
        layer["experts"] = dst_experts[k]
        layer["expert_blocks"] = [k]
        if dst_ext[k]:
            layer["experts_ext"] = {e: dst_ext[k][e] for e in sorted(dst_ext[k])}
        _save(clone_tree(layer), os.path.join(dst_dir, "card_%02d" % k, "layer_%02d.pt" % li))
    src.clear()
    dst_experts.clear()
    dst_ext.clear()

    if verify:
        verify_layer(src_dir, dst_dir, li, src_plan, dst_plan)
    return time.time() - t0


def _eq(a, b):
    """Bit-exact tensor equality: torch.equal is False for NaNs, so bf16 is compared as int16 bits."""
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


def _eq_pair(a, b):
    return _eq(a[0], b[0]) and _eq(a[1], b[1])


def verify_layer(src_dir, dst_dir, li, src_plan, dst_plan):
    """Read the DST layer files back and check everything bit for bit against the SRC."""
    H = src_plan["hidden"]
    neb = max(b for row in src_plan["expert_blocks_by_layer"] for bl in row for b in bl) + 1
    NE = src_plan["config"]["num_experts"]
    src = [_load(src_dir, k, "layer_%02d.pt" % li) for k in range(P_SRC)]
    dst = [_load(dst_dir, k, "layer_%02d.pt" % li) for k in range(P_DST)]

    # common keys and the attention copies of shards 0..7
    base = src[0]
    for key in ("sliding", "head_dim", "layer_scalar"):
        assert base[key] == dst[0][key], key
    for key in ("ln_in", "ln_post_attn", "ln_pre_ff", "ln_pre_ff2", "ln_post_ff1", "ln_post_ff2",
                "ln_post_ff", "q_norm", "k_norm", "router_w"):
        for k in range(P_DST):
            assert _eq(base[key], dst[k][key]), (key, k)
    for k in range(P_SRC):
        for key in ("q", "k", "v", "o"):
            assert (src[k][key] is None and dst[k][key] is None) or _eq_pair(src[k][key], dst[k][key]), (key, k)
        for key in ("q_heads", "groups_s", "groups_g", "kv_head"):
            assert src[k][key] == dst[k][key], (key, k)
    for k in range(P_SRC, P_DST):
        for key in ("q", "k", "v", "o"):
            assert dst[k][key] is None, (key, k)
        assert dst[k]["q_heads"] == [] and dst[k]["groups_s"] == [] and dst[k]["groups_g"] == []
        assert dst[k]["kv_head"] is None

    # dense: the full [2*ID, H] / [H, ID] reassembled from the DST equals the SRC one
    sd_gu, sd_down = src_dense_full(src, src_plan)
    dd_gates, dd_ups = [], []
    for k in range(P_DST):
        n = dst[k]["dense"]["n"]
        dd_gates.append(pair_rows(dst[k]["dense"]["gu"], 2 * n, H, [(0, n)]))
        dd_ups.append(pair_rows(dst[k]["dense"]["gu"], 2 * n, H, [(n, 2 * n)]))
    dd_gu = pair_cat_rows(dd_gates + dd_ups)                                       # all gates, all ups
    dd_down = pair_cat_k([dst[k]["dense"]["down"] for k in range(P_DST)], H,
                         [dst[k]["dense"]["n"] for k in range(P_DST)])
    assert _eq_pair(sd_gu, dd_gu), "dense gu differs after regrouping"
    assert _eq_pair(sd_down, dd_down), "dense down differs after regrouping"
    del sd_gu, sd_down, dd_gu, dd_down

    # experts: the blocks reassembled from the DST (both holders for the extras) equal the SRC
    # blocks bit for bit, and every SRC shard's stored entry rebuilds from them
    for e in range(NE):
        bl_s = src_expert_blocks(src, src_plan, li, e, neb)
        bl_d = dst_expert_blocks(dst, dst_plan, li, e, neb)
        for b in range(neb):
            for x, y in zip(bl_s[b], bl_d[b]):
                assert _eq_pair(x, y), "expert %d block %d differs" % (e, b)
        for k in range(P_SRC):
            blocks = src_plan["expert_blocks_by_layer"][li][k]
            want = {"n": len(blocks) * BLK,
                    "gu": pair_cat_rows([bl_d[b][0] for b in blocks] + [bl_d[b][1] for b in blocks]),
                    "down": pair_cat_k([bl_d[b][2] for b in blocks], H, [BLK] * len(blocks))}
            got = src[k]["experts"][e]
            assert got["n"] == want["n"] and _eq_pair(want["gu"], got["gu"]) \
                and _eq_pair(want["down"], got["down"]), "expert %d of SRC shard %d differs" % (e, k)
    src.clear()
    dst.clear()


def verify_lm_head(src_dir, dst_dir, src_plan):
    """The full lm_head pair reassembled from the 10 DST shards equals the SRC one, bit for bit."""
    H = src_plan["hidden"]
    parts = [_load(src_dir, k, "lm_head.pt") for k in range(P_SRC)]
    full = pair_cat_rows(parts)
    del parts
    V = full[0].numel() * 64 // H
    got = pair_cat_rows([_load(dst_dir, k, "lm_head.pt") for k in range(P_DST)])
    assert got[0].numel() == V * H // 64 and got[1].numel() == V * H // 2, "lm_head row count"
    assert _eq_pair(full, got), "lm_head differs"


def reslice_lm_head(src_dir, dst_dir, src_plan, dst_plan):
    """The vocab's 64-row blocks regrouped over the 10 shards from the tp8 lm_head.pt rows."""
    H = src_plan["hidden"]
    full = pair_cat_rows([_load(src_dir, k, "lm_head.pt") for k in range(P_SRC)])
    V = full[0].numel() * 64 // H
    for k in range(P_DST):
        v0, v1 = dst_plan["cards"][k]["vocab"]
        _save(pair_rows(full, V, H, [(v0, v1)]), os.path.join(dst_dir, "card_%02d" % k, "lm_head.pt"))
    del full


# ----------------------------------------------------------------- driver
def reslice(src_dir, dst_dir, lo=0, hi=None, head=True, verify=True):
    src_plan = json.load(open(os.path.join(src_dir, "plan.json")))
    assert src_plan["P"] == P_SRC, "SRC plan is not tp8"
    L = src_plan["layers"]
    hi = L if hi is None else hi
    for k in range(P_DST):
        os.makedirs(os.path.join(dst_dir, "card_%02d" % k), exist_ok=True)
    dst_plan = build_plan(src_plan)
    tmp = os.path.join(dst_dir, "plan.json.tmp")
    with open(tmp, "w") as f:
        json.dump(dst_plan, f, indent=1)
    os.replace(tmp, os.path.join(dst_dir, "plan.json"))
    for li in range(lo, min(L, hi)):
        done = all(os.path.exists(os.path.join(dst_dir, "card_%02d" % k, "layer_%02d.pt" % li))
                   for k in range(P_DST))
        if done:
            print("LAYER|%d|%s|skipped" % (li, src_plan["config"]["layer_types"][li]), flush=True)
            continue
        dt = reslice_layer(src_dir, dst_dir, li, src_plan, dst_plan, verify=verify)
        print("LAYER|%d|%s|%.1f s" % (li, src_plan["config"]["layer_types"][li], dt), flush=True)
    if head:
        t0 = time.time()
        if all(os.path.exists(os.path.join(dst_dir, "card_%02d" % k, "lm_head.pt")) for k in range(P_DST)):
            verify_lm_head(src_dir, dst_dir, src_plan)
        else:
            reslice_lm_head(src_dir, dst_dir, src_plan, dst_plan)
            verify_lm_head(src_dir, dst_dir, src_plan)
        print("HEAD|%.1f s" % (time.time() - t0), flush=True)
    print("DONE", flush=True)


# ----------------------------------------------------------------- selftest
def _rnd_pair(N, K, gen):
    s = torch.randint(-30000, 30000, (N * K // 64,), generator=gen, dtype=torch.int16).view(torch.bfloat16)
    d = torch.randint(0, 256, (N * K // 2,), generator=gen, dtype=torch.uint8)
    return (s, d)


def selftest():
    """Build small random synthetic tp8 slices (H=128, 12 experts, 2 layers, vocab 64*80, one sliding
    and one global layer), reslice them, and verify: the plan, the holders, the ext contents, and the
    bit-exact reassembly the reslice itself checks per layer."""
    gen = torch.Generator().manual_seed(7)
    H, NE, L, VOCAB = 128, 12, 2, 64 * 80
    NDB = 33
    db = split_blocks(NDB, P_SRC)                       # (5,4,4,4,4,4,4,4)
    xb = []
    for li in range(L):                                # base [k] + blocks 8,9,10 rotating
        pick = {0: [1, 3, 5], 1: [2, 4, 6]}[li]
        row = [[k] for k in range(P_SRC)]
        for j, k in enumerate(sorted(pick)):
            row[k].append(P_SRC + j)
        xb.append(row)
    cfg = {"num_experts": NE, "hidden_size": H, "num_hidden_layers": L, "vocab_size": VOCAB,
           "num_attention_heads": NQ, "num_key_value_heads": 8, "num_global_key_value_heads": 2,
           "head_dim": 256, "global_head_dim": 512, "moe_intermediate_size": 11 * BLK,
           "intermediate_size": NDB * BLK, "layer_types": ["sliding_attention", "full_attention"],
           "sliding_window": 1024, "final_logit_softcapping": 30.0, "rms_norm_eps": 1e-6}
    tmp = tempfile.mkdtemp(prefix="reslice_tp10_selftest_")
    src_dir, dst_dir = os.path.join(tmp, "tp8"), os.path.join(tmp, "tp10")
    try:
        cards = []
        for k in range(P_SRC):
            cards.append({"q_heads": [2 * k, 2 * k + 1],
                          "groups_s": [(k, [2 * k, 2 * k + 1])],       # 2 heads share KV head k
                          "groups_g": [(k // 4, [2 * k, 2 * k + 1])],
                          "kv_head": None, "dense_blocks": list(db[k]), "expert_blocks": [k],
                          "vocab": [BLK * 10 * k, BLK * 10 * (k + 1)]})
        for k in range(P_SRC):
            os.makedirs(os.path.join(src_dir, "card_%02d" % k), exist_ok=True)
        json.dump({"P": P_SRC, "cards": cards, "hidden": H, "layers": L, "block": BLK,
                   "expert_blocks_by_layer": xb, "embed_on_host": True, "config": cfg},
                  open(os.path.join(src_dir, "plan.json"), "w"), indent=1)
        for li in range(L):
            sliding = cfg["layer_types"][li] == "sliding_attention"
            hd = 256 if sliding else 512
            common = {"sliding": sliding, "head_dim": hd, "layer_scalar": 1.0,
                      "ln_in": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_post_attn": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_pre_ff": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_pre_ff2": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_post_ff1": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_post_ff2": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "ln_post_ff": torch.randn(H, generator=gen).to(torch.bfloat16),
                      "q_norm": torch.randn(hd, generator=gen).to(torch.bfloat16),
                      "k_norm": torch.randn(hd, generator=gen).to(torch.bfloat16),
                      "router_w": torch.randn(NE, H, generator=gen).to(torch.bfloat16)}
            for k in range(P_SRC):
                layer = dict(common)
                nq = 2
                layer.update({"q": _rnd_pair(nq * hd, H, gen), "k": _rnd_pair(hd, H, gen),
                              "v": _rnd_pair(hd, H, gen) if sliding else None,
                              "o": _rnd_pair(H, nq * hd, gen),
                              "q_heads": [2 * k, 2 * k + 1],
                              "groups_s": [(k, [2 * k, 2 * k + 1])] if sliding else [],
                              "groups_g": [] if sliding else [(k // 4, [2 * k, 2 * k + 1])],
                              "kv_head": None if sliding else k // 4})
                b0, b1 = db[k]
                n = (b1 - b0) * BLK
                layer["dense"] = {"n": n, "gu": _rnd_pair(2 * n, H, gen), "down": _rnd_pair(H, n, gen)}
                ne = len(xb[li][k]) * BLK
                layer["experts"] = [{"n": ne, "gu": _rnd_pair(2 * ne, H, gen), "down": _rnd_pair(H, ne, gen)}
                                    for _ in range(NE)]
                layer["expert_blocks"] = xb[li][k]
                _save(layer, os.path.join(src_dir, "card_%02d" % k, "layer_%02d.pt" % li))
            print("LAYER|%d|%s|synthetic" % (li, cfg["layer_types"][li]), flush=True)
        for k in range(P_SRC):
            v0, v1 = cards[k]["vocab"]
            _save(_rnd_pair(v1 - v0, H, gen), os.path.join(src_dir, "card_%02d" % k, "lm_head.pt"))

        reslice(src_dir, dst_dir, 0, L, head=True)     # verifies every layer bit for bit

        # ---- plan checks
        plan = json.load(open(os.path.join(dst_dir, "plan.json")))
        assert plan["P"] == P_DST and plan["hidden"] == H and plan["layers"] == L
        assert plan["config"] == cfg and plan["embed_on_host"] is True
        assert plan["expert_blocks_by_layer"] == [[k for k in range(P_DST)] for _ in range(L)]
        norm = lambda x: json.loads(json.dumps(x))       # JSON turns the tuples into lists
        for k in range(P_SRC):
            for key in ("q_heads", "groups_s", "groups_g", "kv_head"):
                assert plan["cards"][k][key] == norm(cards[k][key]), (k, key)
        for k in range(P_SRC, P_DST):
            c = plan["cards"][k]
            assert c["q_heads"] == [] and c["groups_s"] == [] and c["groups_g"] == [] and c["kv_head"] is None
        dr = [tuple(c["dense_blocks"]) for c in plan["cards"]]
        assert dr == dense10_ranges(NDB) and dr[7] == (21, 25) and dr[9] == (29, 33)
        assert plan["cards"][0]["vocab"][0] == 0 and plan["cards"][-1]["vocab"][1] == VOCAB
        for a, b in zip(plan["cards"], plan["cards"][1:]):
            assert a["vocab"][1] == b["vocab"][0]
        assert all(c["expert_blocks"] == [k] for k, c in enumerate(plan["cards"]))
        holders = plan["extra_holders"]
        assert len(holders) == L and all(len(row) == NE for row in holders)
        for li in range(L):
            for e in range(NE):
                h1, h2 = holders[li][e]
                assert h1 == (e + li) % P_DST and h2 == (h1 + 1 + (e // 10) % 9) % P_DST and h2 != h1

        # ---- file checks
        dst = [_load(dst_dir, k, "layer_00.pt") for k in range(P_DST)]
        for k in range(P_DST):
            assert len(dst[k]["experts"]) == NE and all(m["n"] == BLK for m in dst[k]["experts"])
            want = {e for e in range(NE) if k in holders[0][e]}
            assert set(dst[k].get("experts_ext", {})) == want, (k, sorted(want))
            for e, m in dst[k].get("experts_ext", {}).items():
                assert m["n"] == 2 * BLK
        for k in range(P_SRC, P_DST):
            for key in ("q", "k", "v", "o"):
                assert dst[k][key] is None
        print("SELFTEST|plan + holders + ext OK", flush=True)

        # ---- assign_extras over the synthetic holders (same rules as the real ones)
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "run"))
        import gemma4_card_tp10 as GT
        import random as _random
        rng = _random.Random(99)
        for li in range(L):
            for _ in range(500):
                top = rng.sample(range(NE), 8)
                own = GT.assign_extras(top, holders[li])
                own2 = GT.assign_extras(list(reversed(top)), holders[li])
                assert own == own2, "assign_extras depends on the order of top"
                load = {}
                for e, h in own.items():
                    assert set(own) == set(top)
                    assert h in holders[li][e], (li, e, h)
                    load[h] = load.get(h, 0) + 1
                assert max(load.values()) <= 2
        print("SELFTEST|assign_extras OK", flush=True)
        print("SELFTEST OK", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Regroup tp8 slices into tp10 slices, bit-exactly.")
    ap.add_argument("src", nargs="?", help="tp8 slice directory")
    ap.add_argument("dst", nargs="?", help="tp10 slice directory to create")
    ap.add_argument("--layers", default=None, help="a:b layer range (the lm_head is then skipped)")
    ap.add_argument("--no-head", action="store_true", help="do not regroup the lm_head")
    ap.add_argument("--selftest", action="store_true", help="synthetic tp8 -> tp10 round trip")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    if not a.src or not a.dst:
        ap.error("SRC_DIR and DST_DIR are required (or --selftest)")
    lo, hi = 0, None
    if a.layers:
        lo, hi = (int(v) for v in a.layers.split(":"))
    reslice(a.src, a.dst, lo, hi, head=not a.no_head and a.layers is None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())