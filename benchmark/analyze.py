"""Turn results/run.json + results/power.csv into results/summary.json and the figures in docs/. Standard library only.

usage: python analyze.py [RESULTS_DIR] [DOCS_DIR]

Card power = the five 12 V card inputs of the BENCHLAB meter.
Energy of a phase = mean power inside each of its time windows x the window's length, summed over the windows.
"""
import csv
import json
import os
import sys
from statistics import mean

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
DOC = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "docs")
N = 5
RAILS = ["PCIE1_Power", "PCIE2_Power", "PCIE3_Power", "HPWR1_Power", "HPWR2_Power"]
SETTLE = 0.5                                      # seconds skipped at the start of a window (meter lag)

run = json.load(open(os.path.join(RES, "run.json"), encoding="utf8"))
rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(RES, "power.csv")))]
for r in rows:
    r["cards"] = sum(r[k] for k in RAILS)


def phase(names):
    ws = [w for w in run["windows"] if w["phase"] in names]
    dur = sum(w["t1"] - w["t0"] for w in ws)
    tok = sum(w["tokens"] for w in ws)
    out = {"windows": len(ws), "seconds": dur, "tokens": tok}
    ks = ["cards", "SYS_Power", "CPU_Power"] + RAILS
    en, used, n = dict.fromkeys(ks, 0.0), 0.0, 0
    for w in ws:
        s = [r for r in rows if w["t0"] + SETTLE <= r["time"] <= w["t1"]]
        if not s:
            continue                              # shorter than the meter's sample interval
        d = w["t1"] - w["t0"]
        used += d
        n += len(s)
        for k in ks:
            en[k] += mean(r[k] for r in s) * d
    out["power_samples"] = n
    out["power_coverage"] = used / dur
    out["watts"] = {k: en[k] / used for k in ks}
    if tok:
        out["tokens_per_s"] = tok / dur
        out["ms_per_token"] = 1e3 * dur / tok
        for k, name in (("cards", "cards"), ("SYS_Power", "system")):
            out["joules_per_token_" + name] = out["watts"][k] * dur / tok
            out["tokens_per_joule_" + name] = tok / (out["watts"][k] * dur)
    return out


S = {"cards": N, "expert_weight_threshold": float(run["skip"]),
     "idle": phase(["idle", "idle_after"]), "prefill": phase(["prefill"]), "decode": phase(["decode"])}
S["decode"]["above_idle_joules_per_token_cards"] = (
    (S["decode"]["watts"]["cards"] - S["idle"]["watts"]["cards"]) * S["decode"]["seconds"] / S["decode"]["tokens"])
dec = [w for w in run["windows"] if w["phase"] == "decode"]
S["decode"]["per_answer_tokens_per_s"] = [round(w["tokens"] / (w["t1"] - w["t0"]), 2) for w in dec]
S["per_prompt"] = []
for i in sorted({w["prompt"] for w in dec}):
    ws = [w for w in dec if w["prompt"] == i]
    S["per_prompt"].append({"prompt": run["answers"][i]["prompt"], "answer_tokens": ws[0]["tokens"],
                            "tokens_per_s": [round(w["tokens"] / (w["t1"] - w["t0"]), 2) for w in ws]})
ms = run["context_ms"]
S["context"] = [{"from": a, "to": a + 255, "ms_per_token": mean(ms[a:a + 256]), "tokens_per_s": 1e3 / mean(ms[a:a + 256])}
                for a in range(0, len(ms) - 255, 256)]
json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1)

# ---------------------------------------------------------------- figures (static SVG, light surface)
INK, INK2, GRID, C1 = "#191919", "#666666", "#e4e4e4", "#257de0"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def svg(name, w, h, title, sub, body):
    with open(os.path.join(DOC, name), "w", encoding="utf8", newline="\n") as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s" %s>\n'
                '<rect width="%d" height="%d" fill="#ffffff"/>\n'
                '<text x="24" y="34" font-size="17" font-weight="600" fill="%s">%s</text>\n'
                '<text x="24" y="55" font-size="13" fill="%s">%s</text>\n%s\n</svg>\n'
                % (w, h, w, h, title, FONT, w, h, INK, title, INK2, sub, "\n".join(body)))


def text(x, y, s, size=12, fill=INK2, anchor="start", weight="400"):
    return '<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" font-weight="%s">%s</text>' % (
        x, y, size, fill, anchor, weight, s)


def line_chart(name, title, sub, xs, ys, xt, yt, xlab, ylab, labels, w=760, h=340):
    L, R, T, B = 60, 30, 92, 48
    X = lambda v: L + (v - xt[0]) / (xt[-1] - xt[0]) * (w - L - R)
    Y = lambda v: h - B - (v - yt[0]) / (yt[-1] - yt[0]) * (h - T - B)
    b = [text(24, 78, ylab)]
    for v in yt:
        b.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (L, w - R, Y(v), Y(v), GRID))
        b.append(text(L - 8, Y(v) + 4, "%g" % v, anchor="end"))
    for v in xt:
        b.append(text(X(v), h - B + 18, "{:,}".format(v), anchor="middle"))
    b.append(text((L + w - R) / 2, h - 10, xlab, anchor="middle"))
    b.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>'
             % (C1, " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(xs, ys))))
    for x, y, s, dx, dy, anc in labels:
        if dy is None:
            b.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="#ffffff" stroke-width="2"/>' % (X(x), Y(y), C1))
            dy = -12
        b.append(text(X(x) + dx, Y(y) + dy, s, 13, INK, anc, "600"))
    svg(name, w, h, title, sub, b)


def bar_chart(name, title, sub, items, unit, w=760, left=250):
    h = 78 + 38 * len(items) + 16
    top = max(v for _, v in items)
    b = []
    for i, (lab, v) in enumerate(items):
        y = 78 + 38 * i
        bw = v / top * (w - left - 100)
        b.append(text(left - 12, y + 15, lab, 13, INK, "end"))
        r = min(4, bw)
        b.append('<path d="M%d %d h%.1f a%g %g 0 0 1 %g %g v%g a%g %g 0 0 1 -%g %g h-%.1f z" fill="%s"/>'
                 % (left, y, bw - r, r, r, r, r, 22 - 2 * r, r, r, r, r, bw - r, C1))
        b.append(text(left + bw + 8, y + 15, "%.1f %s" % (v, unit), 13, INK, weight="600"))
    svg(name, w, h, title, sub, b)


cx = S["context"]
line_chart("speed_by_context.svg", "Speed against context length", "One 1,792-token text, mean of each 256-token group",
           [c["from"] + 128 for c in cx], [c["tokens_per_s"] for c in cx], [0, 256, 512, 768, 1024, 1280, 1536, 1792],
           [0, 5, 10, 15, 20, 25], "Tokens already in the context", "tokens/s",
           [(cx[0]["from"] + 128, cx[0]["tokens_per_s"], "%.1f" % cx[0]["tokens_per_s"], 0, None, "middle"),
            (cx[-1]["from"] + 128, cx[-1]["tokens_per_s"], "%.1f" % cx[-1]["tokens_per_s"], 0, None, "middle")])
first = [w for w in run["windows"] if w["phase"] == "idle"][0]
t0, t1 = first["t1"] - 30, first["t1"] + 60
seg = [r for r in rows if t0 <= r["time"] <= t1]
bins = {}
for r in seg:                                     # half-second means: single samples swing with the program steps
    bins.setdefault(int((r["time"] - first["t1"]) // 0.5), []).append(r["cards"])
seg = sorted((k * 0.5 + 0.25, mean(v)) for k, v in bins.items())
dd = S["decode"]["watts"]["cards"]
di = mean(v for t, v in seg if t < 0)
line_chart("power_timeline.svg", "Power of the five cards: idle, then generating",
           "Five 12 V card inputs, half-second means", [t for t, _ in seg],
           [v for _, v in seg], [-30, -15, 0, 15, 30, 45, 60], [0, 25, 50, 75, 100, 125],
           "Seconds from the first request", "watts",
           [(-15, di, "idle: %.0f W" % di, 0, -14, "middle"), (30, dd, "generating: %.0f W (all answers)" % dd, 0, 42, "middle")])
prof = os.path.join(RES, "step_times.json")
if os.path.exists(prof):
    p = json.load(open(prof))
    bar_chart("token_time.svg", "Where the time of one token goes", p["note"], [(k, v) for k, v in p["ms"]], "ms")
print(json.dumps({k: S[k] for k in ("idle", "prefill", "decode", "context", "per_prompt")}, indent=1))
