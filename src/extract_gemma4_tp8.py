"""Slice google/gemma-4-26b-a4b-it for 4 cards x 2 engines = P=8 shards (host-side preparation only).

First of two steps: reslice_tp10.py regroups these slices for 5 cards. The work is split PER SHARD (engine): the
runner sums each card's two engines' shares, so every engine must hold a DISTINCT slice (like the 12B dense
tp8 and the P=10 reference). gemma4_card_tp8.py reads the per-shard slices.

  attention : the 16 query heads split as evenly as possible over the 8 shards (2 each); shard k holds heads
              [2k, 2k+1]. Sliding layers: each shard computes the K / V of the KV head its query heads use
              (query head i uses KV head i // (NQ / NKV)), so a shard has one sliding KV head. Global layers
              (K = V, 2 KV heads, head_dim 512): query head i uses global KV head i // (NQ / NKVG), so shard
              k uses global KV head k // (P / NKVG); the shards sharing a global KV head each compute it.
  dense FFN : 33 blocks of 64 neurons split over the shards (5,4,4,4,4,4,4,4).
  experts   : 11 blocks of 64 neurons of EVERY expert. In every layer shard k holds block k, and the 3 extra
              blocks (8, 9, 10) go to 3 shards that rotate from layer to layer (expert_schedule): one engine has
              a 2 GB window, so a shard cannot hold two blocks in every layer. The slow x1 card (shards 6, 7)
              takes 6 extras each, the others 13 each. Each shard holds, for every expert, the concatenation of
              its blocks of that layer (n = 64 or 128). per_expert_scale is folded into down.
  router    : a full bf16 copy per shard (the engines split its rows at run time).
  vocab     : 64-row blocks over the shards (LM head); embed.bin / embed.json / final_norm.pt in weights/.
              The embedding table stays on the host (embed.bin, memory-mapped): not on the cards.

    GEMMA4_26B_MODEL=... GEMMA4_26B_WORK=... THREADS=8 python extract_gemma4_tp8.py
    ->  $WORK/tp8/card_00..07 + plan.json + weights/
    GEMMA4_26B_LAYERS=a:b  one layer range (repeat per disjoint range to parallelise), head with GEMMA4_HEAD=1
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.expanduser(os.environ.get("APEX_TP_WORK", "~/apex_tp")))     # quant_lib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_lib as Q  # noqa: E402
from st_read import SafeDir  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
P = 8
BLK = 64
MODEL = os.path.expanduser(os.environ.get("GEMMA4_26B_MODEL", os.path.expanduser("~/models/gemma4_26b/hf/gemma-4-26b-a4b-it")))
WORK = os.path.expanduser(os.environ.get("GEMMA4_26B_WORK", os.path.expanduser("~/gemma26_3048")))
OUT = os.path.join(WORK, "tp8")
WDIR = os.path.join(WORK, "weights")

cfg_all = json.load(open(os.path.join(MODEL, "config.json")))
cfg = cfg_all["text_config"]
H, L = cfg["hidden_size"], cfg["num_hidden_layers"]
NQ, NKV, NKVG = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["num_global_key_value_heads"]
HD, GHD = cfg["head_dim"], cfg["global_head_dim"]
NE, IE, ID = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["intermediate_size"]
VOCAB = cfg["vocab_size"]
NEB, NDB = IE // BLK, ID // BLK

assert IE % BLK == 0 and ID % BLK == 0 and VOCAB % BLK == 0 and H % BLK == 0
assert NQ % P == 0 and NQ % NKV == 0 and NQ % NKVG == 0

S = SafeDir(MODEL)
PRE = "model.language_model."


def get(key):
    return S.get(PRE + key)


def fp4(w):
    """[N, K] -> (scales bf16 [N*K/64], packed uint8 [N*K/2]); K must be a multiple of 64."""
    assert w.dim() == 2 and w.shape[1] % 64 == 0, w.shape
    d, s = Q.quantize_if4(w.to(torch.bfloat16).contiguous(), 64, int_variant=False)
    return (torch.frombuffer(bytearray(s), dtype=torch.bfloat16).clone(),
            torch.frombuffer(bytearray(d), dtype=torch.uint8).clone())


def split_blocks(total, parts):
    b, e = divmod(total, parts)
    sizes = [b + (1 if i < e else 0) for i in range(parts)]
    starts = [sum(sizes[:i]) for i in range(parts)]
    return [(s, s + n) for s, n in zip(starts, sizes)]


def contig(ranges):
    out, s = [], 0
    for n in ranges:
        out.append((s, s + n))
        s += n
    return out


def groups(q0, q1, nkv):
    """[(kv head, [query heads])] of query heads q0..q1-1 with nkv KV heads."""
    per = NQ // nkv
    out = []
    for h in range(q0, q1):
        if not out or out[-1][0] != h // per:
            out.append((h // per, []))
        out[-1][1].append(h)
    return out


qb = split_blocks(NQ, P)             # query heads per SHARD: 2 each (a card's two engines take different heads)
fb = split_blocks(NDB, P)            # dense blocks per shard (33 over 8 -> 5,4,4,4,4,4,4,4)
vb = split_blocks(VOCAB // BLK, P)   # vocab: one 64-row block range per shard


def expert_schedule():
    """Expert blocks per (layer, shard). Every shard holds its own block k in every layer; the NEB - P extra
    blocks of a layer (8, 9, 10) go to NEB - P distinct shards, rotating over the layers so that the card
    memory stays balanced (one engine has a 2 GB window: two blocks in every layer do not fit). The slow x1
    card (the last shard pair, see cards_in_pci_order) gets a smaller quota of extras."""
    n_extra = NEB - P
    assert n_extra >= 0
    slow = [int(v) for v in os.environ.get("GEMMA4_26B_SLOW_SHARDS", "6,7").split(",") if v != ""]
    slow_quota = int(os.environ.get("GEMMA4_26B_SLOW_EXTRA", "6"))
    total = L * n_extra
    fast = [k for k in range(P) if k not in slow]
    rest = total - slow_quota * len(slow)
    quota = {k: slow_quota for k in slow}
    for i, k in enumerate(fast):
        quota[k] = rest // len(fast) + (1 if i < rest % len(fast) else 0)
    assert sum(quota.values()) == total and max(quota.values()) <= L
    sched = []
    for li in range(L):
        # the shards with the most extras still to take; ties rotate with the layer so neighbours alternate
        order = sorted(range(P), key=lambda k: (-quota[k], (k - li) % P))
        pick = order[:n_extra]
        assert all(quota[k] > 0 for k in pick), "expert schedule infeasible"
        for k in pick:
            quota[k] -= 1
        row = [[k] for k in range(P)]
        for j, k in enumerate(sorted(pick)):
            row[k].append(P + j)
        sched.append(row)
    assert all(v == 0 for v in quota.values())
    for row in sched:                                  # every block exactly once per layer
        assert sorted(b for bl in row for b in bl) == list(range(NEB))
    return sched


XB = expert_schedule()               # XB[layer][shard] = expert blocks (base k + rotating extras)

cards = []
for k in range(P):
    q0, q1 = qb[k]
    cards.append({
        "q_heads": list(range(q0, q1)),
        "groups_s": groups(q0, q1, NKV),
        "groups_g": groups(q0, q1, NKVG),
        "kv_head": None,
        "dense_blocks": list(fb[k]),
        "expert_blocks": [k],          # the base block; the per-layer list is plan["expert_blocks_by_layer"]
        "vocab": [BLK * vb[k][0], BLK * vb[k][1]],
    })

os.makedirs(OUT, exist_ok=True)
for k, c in enumerate(cards):
    os.makedirs(os.path.join(OUT, "card_%02d" % k), exist_ok=True)
    print("PLAN|shard %d|q heads %s|sliding groups %s|global groups %s|dense blocks %s|expert blocks %s|vocab %s" % (
        k, c["q_heads"], c["groups_s"], c["groups_g"], c["dense_blocks"], c["expert_blocks"], c["vocab"]), flush=True)
print("PLAN|expert block-layers per shard %s" % [sum(len(XB[li][k]) for li in range(L)) for k in range(P)], flush=True)
json.dump({"P": P, "cards": cards, "hidden": H, "layers": L, "block": BLK,
           "expert_blocks_by_layer": XB, "embed_on_host": True, "config": cfg},
          open(os.path.join(OUT, "plan.json"), "w"), indent=1)


def rows(heads, hd):
    return torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in heads])


def kv_rows(heads, hd):
    """The K rows of the (possibly several) KV heads `heads` use, in group order."""
    return torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in dict.fromkeys(heads)])


_lo, _hi = (int(v) for v in os.environ.get("GEMMA4_26B_LAYERS", "0:100000").split(":"))
DO_HEAD = os.environ.get("GEMMA4_26B_HEAD", "0" if "GEMMA4_26B_LAYERS" in os.environ else "1") == "1"

t_all = time.time()
for li in range(max(0, _lo), min(L, _hi)):
    if all(os.path.exists(os.path.join(OUT, "card_%02d" % k, "layer_%02d.pt" % li)) for k in range(P)):
        continue
    t0 = time.time()
    p = "layers.%d." % li
    sliding = cfg["layer_types"][li] == "sliding_attention"
    hd = HD if sliding else GHD
    wq, wk, wo = get(p + "self_attn.q_proj.weight"), get(p + "self_attn.k_proj.weight"), get(p + "self_attn.o_proj.weight")
    wv = get(p + "self_attn.v_proj.weight") if sliding else None          # global layers: V comes from k_proj (K = V)
    gu = get(p + "experts.gate_up_proj")            # [E, 2*IE, H]: gate rows 0..IE-1, up rows IE..2*IE-1
    dn = get(p + "experts.down_proj")               # [E, H, IE]
    pes = get(p + "router.per_expert_scale").float()
    dg, du, dd = get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight"), get(p + "mlp.down_proj.weight")
    router = (get(p + "router.proj.weight").float()
              * (get(p + "router.scale").float() * H ** -0.5)[None, :]).to(torch.bfloat16)
    bf = lambda n: get(p + n).to(torch.bfloat16)   # noqa: E731
    common = {"sliding": sliding, "head_dim": hd,
              "layer_scalar": float(get(p + "layer_scalar").float()[0]),
              "ln_in": bf("input_layernorm.weight"), "ln_post_attn": bf("post_attention_layernorm.weight"),
              "ln_pre_ff": bf("pre_feedforward_layernorm.weight"), "ln_pre_ff2": bf("pre_feedforward_layernorm_2.weight"),
              "ln_post_ff1": bf("post_feedforward_layernorm_1.weight"),
              "ln_post_ff2": bf("post_feedforward_layernorm_2.weight"),
              "ln_post_ff": bf("post_feedforward_layernorm.weight"),
              "q_norm": bf("self_attn.q_norm.weight"), "k_norm": bf("self_attn.k_norm.weight"),
              "router_w": router}

    def expert_multi(e, blocks):
        """One expert, this shard's contiguous block range: all blocks' gate rows then all blocks' up rows, and
        the down projection over all blocks' neurons (per_expert_scale folded into each block's down)."""
        gate = torch.cat([gu[e][b * BLK:(b + 1) * BLK] for b in blocks], 0)                     # [n, H]
        up = torch.cat([gu[e][IE + b * BLK:IE + (b + 1) * BLK] for b in blocks], 0)              # [n, H]
        down = torch.cat([dn[e][:, b * BLK:(b + 1) * BLK].float() * pes[e] for b in blocks], 1)   # [H, n]
        return {"n": len(blocks) * BLK, "gu": fp4(torch.cat([gate, up], 0)), "down": fp4(down.to(torch.bfloat16))}

    for k, c in enumerate(cards):
        layer = dict(common)
        if c["q_heads"]:
            qr = rows(c["q_heads"], hd)
            if sliding:
                kr = kv_rows([g for g, _ in c["groups_s"]], hd)
                layer.update({"q": fp4(wq[qr]), "k": fp4(wk[kr]), "v": fp4(wv[kr]) if wv is not None else None,
                              "o": fp4(wo[:, qr]), "q_heads": c["q_heads"], "groups_s": c["groups_s"],
                              "groups_g": [], "kv_head": None})
            else:
                # global layers: NKVG=2 KV heads (head_dim 512, K = V, no v_proj). Query head i uses global
                # KV head i // (NQ // NKVG); shard k's heads [2k, 2k+1] -> KV head k // (P // NKVG).
                kv = k // (P // NKVG)
                kr = kv_rows([kv], hd)
                layer.update({"q": fp4(wq[qr]), "k": fp4(wk[kr]), "v": None,
                              "o": fp4(wo[:, qr]), "q_heads": c["q_heads"], "groups_s": [],
                              "groups_g": [(kv, c["q_heads"])], "kv_head": kv})
        else:
            layer.update({"q": None, "k": None, "v": None, "o": None, "q_heads": [], "groups_s": [],
                          "groups_g": [], "kv_head": None})
        b0, b1 = c["dense_blocks"]
        n0, n1 = b0 * BLK, b1 * BLK
        layer["dense"] = {"gu": fp4(torch.cat([dg[n0:n1], du[n0:n1]], 0)),    # [2n, H]: gate rows, then up rows
                          "down": fp4(dd[:, n0:n1]), "n": n1 - n0}
        blocks = XB[li][k]
        layer["experts"] = [expert_multi(e, blocks) for e in range(NE)]
        layer["expert_blocks"] = blocks
        dst = os.path.join(OUT, "card_%02d" % k, "layer_%02d.pt" % li)
        torch.save(layer, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    del gu, dn
    print("LAYER|%d|%s|%.1f s" % (li, cfg["layer_types"][li], time.time() - t0), flush=True)

if DO_HEAD:
    t0 = time.time()
    emb = get("embed_tokens.weight")                 # [VOCAB, H] bf16, tied LM head
    for k, c in enumerate(cards):
        v0, v1 = c["vocab"]
        dst = os.path.join(OUT, "card_%02d" % k, "lm_head.pt")
        if not os.path.exists(dst):
            torch.save(fp4(emb[v0:v1]), dst + ".tmp")
            os.replace(dst + ".tmp", dst)
    os.makedirs(WDIR, exist_ok=True)
    torch.save(get("norm.weight").to(torch.bfloat16), os.path.join(WDIR, "final_norm.pt"))
    scaled = emb * torch.tensor(H ** 0.5, dtype=torch.bfloat16)       # Gemma4TextScaledWordEmbedding, in bf16
    with open(os.path.join(WDIR, "embed.bin.tmp"), "wb") as f:
        f.write(scaled.contiguous().view(torch.int16).numpy().tobytes())
    os.replace(os.path.join(WDIR, "embed.bin.tmp"), os.path.join(WDIR, "embed.bin"))
    json.dump({"shape": list(scaled.shape), "scale": H ** 0.5, "softcap": cfg["final_logit_softcapping"]},
              open(os.path.join(WDIR, "embed.json"), "w"))
    print("HEAD|%.1f s" % (time.time() - t0), flush=True)
print("DONE|%.0f s" % (time.time() - t_all), flush=True)
