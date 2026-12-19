"""Time of every single token, to show peak speed and the speed of short answers.

usage: GEMMA4_SKIP=0.08 python peak.py peak.json       measure (nothing else may use the cards)
       python peak.py --report peak.json               print the figures from a finished run

The six prompts of bench.py plus six short questions, three runs each, greedy, at most 256 tokens.
"""
import json
import os
import sys
import time

EXTRA = ["Hi!", "Merhaba, nasılsın?", "Why is the sky blue?", "What is the capital of Türkiye?",
         "Count from 1 to 100, separated by commas.", "Türkiye'nin başkenti neresidir? Kısaca anlat."]
REPEATS, MAX_NEW = 3, 256


def measure(path):
    import bench                                              # sets the environment and the path to src/
    import gemma4_adapter as A
    from transformers import AutoTokenizer
    os.sched_setaffinity(0, {0})
    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA4_MODEL"], local_files_only=True)
    stop = {tok.eos_token_id} | set(tok.encode("<turn|>", add_special_tokens=False))
    m = A.LoadedGemma26("gemma4:26b", 2048, lambda e: None, {}, 4096)
    runs = []
    try:
        for rep in range(REPEATS):
            for k, prompt in enumerate(bench.PROMPTS + EXTRA):
                ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False),
                                 add_special_tokens=False)
                m.command(m.MOD.SEG_RESET, -1)
                pre, dec = [], []
                x = time.perf_counter()
                for p, t in enumerate(ids):
                    c = m.forward(m.embed[t], p, 1 if p == len(ids) - 1 else 0)
                    y = time.perf_counter()
                    pre.append(round(1e3 * (y - x), 3))
                    x = y
                out, p = [max(c)[1]], len(ids)                # the first token comes from the prefill
                while len(out) < MAX_NEW + 1 and out[-1] not in stop:
                    c = m.forward(m.embed[out[-1]], p, 1)
                    out.append(max(c)[1])
                    p += 1
                    y = time.perf_counter()
                    dec.append(round(1e3 * (y - x), 3))
                    x = y
                runs.append({"set": "benchmark" if k < len(bench.PROMPTS) else "short", "prompt": prompt, "rep": rep,
                             "prefill_ms": pre, "decode_ms": dec, "text": tok.decode(out)})
    finally:
        m.close()
        json.dump(runs, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)


def report(path):
    runs = json.load(open(path, encoding="utf-8"))
    ms = [t for r in runs for t in r["decode_ms"]]
    print("tokens timed          %d" % len(ms))
    print("fastest single token  %.2f tok/s" % (1e3 / min(ms)))
    print("tokens above 24 tok/s %d" % sum(1e3 / t > 24 for t in ms))
    print("best first 8 tokens   %.2f tok/s" % max(8e3 / sum(r["decode_ms"][:8]) for r in runs if len(r["decode_ms"]) >= 8))
    for name, lo, hi in (("answers under 32 tokens", 1, 31), ("answers of 256 tokens", 256, 256)):
        v = [1e3 * len(r["decode_ms"]) / sum(r["decode_ms"]) for r in runs if lo <= len(r["decode_ms"]) <= hi]
        print("%-24s %.2f to %.2f tok/s (%d answers)" % (name, min(v), max(v), len(v)))


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "--report" else measure(sys.argv[1])
