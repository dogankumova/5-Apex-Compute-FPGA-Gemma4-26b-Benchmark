"""Driver for the five card workers of gemma4_tp10.py: loads the model, runs one token at a time.

    m = LoadedGemma26("gemma4:26b", num_ctx, emit, details, max_ctx)
    m.command(m.MOD.SEG_RESET, -1)              # new conversation
    m.forward(m.embed[token], pos, want)        # want = 0: prompt token, no LM head; else the best candidates
    m.close()
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

os.environ.setdefault("GEMMA4_WORK", os.path.expanduser("~/gemma26_3048"))
os.environ.setdefault("GEMMA4_MODEL", os.path.expanduser("~/models/gemma4_26b/hf/gemma-4-26b-a4b-it"))
os.environ.setdefault("GEMMA4_PROF", "0")
os.environ.setdefault("GEMMA4_MAX_BLOCK", "0")          # text only, like the chat page
os.environ.setdefault("GEMMA4_VISION_SHARDS", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib  # noqa: E402
G26 = importlib.import_module("gemma4_tp10")

FAILED = G26.FAILED
MAX_RANK = 4
BF16 = 2


class LoadedGemma26:
    """Gemma 4 26B-A4B resident on the cards (driver side)."""
    MOD = G26

    def __init__(self, name, num_ctx, emit, details, max_ctx):
        self.name, self.details = name, details
        self.num_ctx = min(num_ctx, max_ctx)
        self.tdir = os.path.join(G26.WORK, os.environ.get("GEMMA4_26B_TPDIR", "tp10"))
        plan = json.load(open(os.path.join(self.tdir, "plan.json")))
        self.P, self.H = plan["P"], plan["hidden"]
        self.L = plan["layers"]
        self.voff = [c["vocab"][0] for c in plan["cards"]]
        self.E = 2
        n_cards = self.n_cards = self.P // self.E
        devs = G26.cards_in_pci_order()
        if len(devs) < n_cards:
            raise RuntimeError("the model needs %d cards, %d cards are visible" % (n_cards, len(devs)))
        self.devs = devs = devs[:n_cards]
        self.sh = G26.Shared(P=self.P, H=self.H, n_cards=n_cards)
        ctx = mp.get_context("spawn")
        self.host_cpu, self.cpus = G26.cpu_plan(n_cards)
        t0 = time.time()
        self.pipes, self.procs = [], []
        for c, dev in enumerate(devs):
            pa, pb = ctx.Pipe()
            p = ctx.Process(target=G26.worker, args=(c, self.E, self.P, dev, self.tdir, self.num_ctx,
                                                     self.cpus[c], self.sh.names, pb), daemon=True)
            p.start()
            pb.close()
            self.pipes.append(pa)
            self.procs.append(p)
        self.card_info = [None] * self.P
        emb_addr = [None] * self.P
        pending = set(range(n_cards))
        while pending:
            for c in list(pending):
                if self.pipes[c].poll(0.2):
                    m = self.pipes[c].recv()
                    if m[0] != "ready":
                        raise RuntimeError("card %d (%s): %s" % (c, devs[c], m[1] if len(m) > 1 else m))
                    for e, i in enumerate(m[1]):
                        k = c * self.E + e
                        emb_addr[k] = i["emb_addr"]
                        self.card_info[k] = i
                    pending.discard(c)
                    emit(("progress", {"ready": n_cards - len(pending), "cards": n_cards,
                                       "elapsed_s": time.time() - t0}))
                elif not self.procs[c].is_alive():
                    raise RuntimeError("the process of card %d ended unexpectedly (log: %s/card_%02d.log)"
                                       % (c, G26.LOGDIR, c))
        self.n_seg = int(self.card_info[0]["segs"])
        self.load_s = time.time() - t0
        self.embed = G26.make_embed(plan, devs, self.E, emb_addr, self.H)
        self.seq = 0
        self.fed = []
        self.sh.cmd[3] = 1

    def pcie_bytes_per_token(self):
        """Rough estimate for one written token: each card's attention share (H) and FFN share (2H) are read
        back and sent to the other cards, plus the token row to both engines and the head read."""
        share = self.H * BF16
        n_share = max(self.n_seg - 1, 1)
        per_card = n_share * (share + (self.n_cards - 1) * share) + self.E * 2 * share + self.E * 64
        return self.n_cards * per_card

    def info(self):
        cards = []
        for c, dev in enumerate(self.devs):
            eng = self.card_info[c * self.E:(c + 1) * self.E]
            cards.append({"dev": dev, "cpu": self.cpus[c], "pid": self.procs[c].pid, "engines": self.E,
                          "weights_mb": sum(i["params_mb"] for i in eng), "kv_mb": sum(i.get("kv_mb", 0.0) for i in eng),
                          "firmware": eng[0].get("firmware"), "clock_mhz": eng[0].get("clock_mhz")})
        return {"model": self.name, "num_ctx": self.num_ctx, "cards": cards, "host_cpu": self.host_cpu,
                "segments_per_token": self.n_seg, "layers": self.L, "hidden": self.H, "load_s": self.load_s,
                "weights_mb": sum(c["weights_mb"] for c in cards), "details": self.details,
                "pcie_mb_per_token": self.pcie_bytes_per_token() / 1e6}

    def prof_snapshot(self):
        return None                       # the 26B workers do not keep the 12B's per-counter averages

    def prof_report(self, a, b):
        return None

    def command(self, s, pos, limit_s=120.0):
        sh = self.sh
        sh.cmd[1] = s
        sh.cmd[2] = pos
        self.seq += 1
        sh.cmd[0] = self.seq
        t = time.perf_counter()
        n = 0
        while not (sh.done == self.seq).all():
            n += 1
            if n & 0x3FF == 0:
                if (sh.done == FAILED).any():
                    k = int(np.argmax(sh.done == FAILED)) // self.E
                    m = self.pipes[k].recv() if self.pipes[k].poll(2.0) else ("error", "no detail")
                    raise RuntimeError("card %d: %s" % (k, m[1]))
                if time.perf_counter() - t > limit_s:
                    raise RuntimeError("cards %s did not respond" % np.nonzero(sh.done != self.seq)[0].tolist())

    def forward(self, vec_i16, pos, want):
        """One position through all layers; want == 0 runs the token without keeping the head's candidates.
        Returns [(logit, token)] across all shards, or None when want == 0."""
        sh = self.sh
        sh.x[:] = vec_i16
        sh.cmd[3] = max(1, min(int(want), MAX_RANK)) if want else 1
        if getattr(G26, "SELFPACE", False) and G26.MAX_BLOCK == 0:
            # one command per token: the cards step through the segments by themselves (want 0: no LM head)
            sh.cmd[3] = max(1, min(int(want), MAX_RANK)) if want else 0
            self.command(G26.SEG_TOKEN, pos)
            segs = ()
        else:
            segs = range(self.n_seg)
        for s in segs:
            if s < self.n_seg - 1 and s % 4 >= 2:      # D and E run inside the R command (each card picks locally)
                continue
            self.command(s, pos if s == 0 else -1)
        if not want:
            return None
        cands = []
        for k in range(self.P):
            for r in range(max(1, min(want, MAX_RANK))):
                cands.append((float(sh.meta[k, 3 + 2 * r]), self.voff[k] + int(sh.meta[k, 2 + 2 * r])))
        return cands

    def close(self):
        try:
            self.embed.close()
        except Exception:
            pass
        try:
            self.sh.cmd[1] = G26.SEG_QUIT
            self.sh.cmd[0] = self.seq + 1
        except Exception:
            pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for b in self.sh.blocks:
            try:
                b.close()
                b.unlink()
            except Exception:
                pass
