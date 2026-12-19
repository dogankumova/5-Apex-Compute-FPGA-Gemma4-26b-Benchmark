"""Speed and energy benchmark of Gemma 4 26B-A4B on five Apex FPGA cards.

usage: GEMMA4_SKIP=0.08 python bench.py OUT_DIR      (nothing else may use the cards)

Phases, each with its own time window so the power samples can be matched to it:
  idle       model loaded, workers parked
  prefill    prompt tokens, one at a time, no LM head
  decode     greedy answers to PROMPTS, up to 256 tokens each, REPEATS times
  context    one 1792-token text, to show time per token against context length
"""
import json
import os
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
os.environ.setdefault("APEX_TP_WORK", HOME + "/apex_tp_81ff")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GEMMA4_PROF"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
POWER_PY = os.environ.get("POWER_PY", HOME + "/benchlab-env/bin/python")
HERE = os.path.dirname(os.path.abspath(__file__))
REPEATS, MAX_NEW, IDLE_S = int(os.environ.get("BENCH_REPEATS", "3")), 256, int(os.environ.get("BENCH_IDLE_S", "45"))
PROMPTS = [
    "Explain in detail how a refrigerator works.",
    "Write a Python function that parses a CSV file without using the csv module, and explain each step.",
    "A train covers 240 km in 3 hours. What is its average speed, and how far does it go in 5 hours? Explain step by step.",
    "Write a two-day travel plan for someone visiting Istanbul for the first time.",
    "Compare FPGAs and GPUs for running neural networks. Give advantages and disadvantages of each.",
    "Tell a short story about a lighthouse keeper who finds a message in a bottle.",
]


def main(out_dir):
    import gemma4_adapter as A
    from transformers import AutoTokenizer
    os.makedirs(out_dir, exist_ok=True)
    os.sched_setaffinity(0, {0})
    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA4_MODEL"], local_files_only=True)
    stop = {tok.eos_token_id} | {i for i in tok.encode("<turn|>", add_special_tokens=False)}
    m = A.LoadedGemma26("gemma4:26b", 2048, lambda e: None, {}, 4096)
    log = os.path.join(out_dir, "power.csv")
    meter = subprocess.Popen(["taskset", "-c", "6", POWER_PY, os.path.join(HERE, "power_logger.py"), log])
    win, answers, ctx_ms = [], [], []
    try:
        time.sleep(3)

        def idle(name):
            m.command(m.MOD.SEG_PARK, -1)
            time.sleep(8)                                     # let the power settle
            a = time.time()
            time.sleep(IDLE_S)
            win.append({"phase": name, "t0": a, "t1": time.time(), "tokens": 0})

        idle("idle")
        for rep in range(REPEATS):
            for i, prompt in enumerate(PROMPTS):
                ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False),
                                 add_special_tokens=False)
                m.command(m.MOD.SEG_RESET, -1)
                a = time.time()
                for p, t in enumerate(ids):
                    c = m.forward(m.embed[t], p, 1 if p == len(ids) - 1 else 0)
                b = time.time()
                win.append({"phase": "prefill", "t0": a, "t1": b, "tokens": len(ids), "prompt": i, "rep": rep})
                out, p = [max(c)[1]], len(ids)                # the first token comes from the prefill
                while len(out) < MAX_NEW + 1 and out[-1] not in stop:
                    c = m.forward(m.embed[out[-1]], p, 1)
                    out.append(max(c)[1])
                    p += 1
                win.append({"phase": "decode", "t0": b, "t1": time.time(), "tokens": len(out) - 1, "prompt": i, "rep": rep})
                answers.append({"prompt": prompt, "rep": rep, "text": tok.decode(out)})
        ids = tok.encode(open(os.environ["CONTEXT_TEXT"]).read())[:1792]
        m.command(m.MOD.SEG_RESET, -1)
        a = time.time()
        for p, t in enumerate(ids):
            x = time.perf_counter()
            m.forward(m.embed[t], p, 1)
            ctx_ms.append(1e3 * (time.perf_counter() - x))
        win.append({"phase": "context", "t0": a, "t1": time.time(), "tokens": len(ids)})
        idle("idle_after")
    finally:
        meter.send_signal(signal.SIGTERM)
        m.close()
    json.dump({"windows": win, "context_ms": [round(x, 3) for x in ctx_ms], "answers": answers,
               "skip": os.environ.get("GEMMA4_SKIP", "0")}, open(os.path.join(out_dir, "run.json"), "w"), indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
