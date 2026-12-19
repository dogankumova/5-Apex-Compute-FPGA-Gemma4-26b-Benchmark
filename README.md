# Gemma 4 26B on five Apex Compute FPGA cards

A 26-billion-parameter mixture-of-experts language model, split across five Kintex-7 FPGA cards in a desktop PC. This repository holds the engineering report, the code that ran, the benchmark scripts and the raw measurements.

| Result | Measured |
|---|---|
| Generation speed, average | **21.4 tokens/s** (46.7 ms per token) |
| Peak speed | **24.2 tokens/s** (fastest single token) |
| Short answers, 9–26 tokens | **22.6–22.9 tokens/s** |
| Power, five cards | **114.0 W** while generating |
| Energy, five cards | **5.3 J per token** |
| Energy, whole computer | **10.1 J per token** |
| Model weights on the cards | 14.6 GB, 4-bit (FP4) |
| Card firmware and clock | `81fff724`, 236.9 MHz on all five cards |

Conditions for the average, power and energy figures: one user, greedy decoding, 256-token answers to short prompts, 18 answers, 4,608 generated tokens. Speed falls as the conversation grows ([section 5.2](#52-speed-against-context-length)), and the configuration skips low-weight experts, which changes the output slightly ([section 5.4](#54-output-quality)).

**Contents:** [1 Hardware](#1-hardware) · [2 Model](#2-model) · [3 Architecture](#3-architecture) · [4 Test methodology](#4-test-methodology) · [5 Results](#5-results) · [6 Limitations](#6-limitations) · [7 Reproducing](#7-reproducing-the-results) · [8 Repository](#8-repository-layout)

---

## 1. Hardware

### Accelerators

| Item | Value |
|---|---|
| Cards | 5 × Apex Compute FPGA card, PCI ID `10ee:7024` |
| FPGA | AMD/Xilinx Kintex-7 `xc7k480t` |
| Engines | 2 per card, 10 in total, 64 lanes each |
| Firmware | **`81fff724`** on all five cards |
| Engine clock | **236.9 MHz** on all five cards |
| Card memory | 4 GiB per card, used as 2 GB per engine |
| Host link | **PCIe Gen2 x4 on every card** (5 GT/s, width x4, read from the link status registers) |

### Firmware and clock, read from each card

| Card | Firmware | Engine clock | Clock period | Engines | Lanes per engine | Memory bus | Card memory | PCIe link |
|---|---|---|---|---|---|---|---|---|
| 1 | `81fff724` | 236.89 MHz | 4.221 ns | 2 | 64 | 256-bit AXI | 4 GiB | Gen2 x4 |
| 2 | `81fff724` | 236.89 MHz | 4.221 ns | 2 | 64 | 256-bit AXI | 4 GiB | Gen2 x4 |
| 3 | `81fff724` | 236.89 MHz | 4.221 ns | 2 | 64 | 256-bit AXI | 4 GiB | Gen2 x4 |
| 4 | `81fff724` | 236.89 MHz | 4.221 ns | 2 | 64 | 256-bit AXI | 4 GiB | Gen2 x4 |
| 5 | `81fff724` | 236.89 MHz | 4.221 ns | 2 | 64 | 256-bit AXI | 4 GiB | Gen2 x4 |

The clock, engine count, lanes and memory size come from the hardware information register of each card, the firmware version from its version register. All five cards run the same firmware at the same clock, so no card slows the others down.

### Host

| Item | Value |
|---|---|
| Motherboard | ASUS X99-DELUXE, BIOS 4101 |
| CPU | Intel Core i7-5930K, 6 cores / 12 threads, 3.5 GHz base, 3.7 GHz maximum |
| RAM | 16 GB DDR4: 4 × 4 GB Corsair `CMD16GX4M4B3000C15`, quad channel, running at 2133 MT/s |
| Storage | 256 GB SATA SSD |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0 |
| Power meter | BENCHLAB, with every card on its own slot power adapter |

### What the CPU and RAM do

**The CPU and system RAM do not compute the model. They orchestrate it.** Attention, routing, experts, normalization, softmax and the LM head all run on the FPGA cards.

| Runs on the FPGA cards | Runs on the host |
|---|---|
| All matrix multiplications | Text to token IDs and back |
| Attention, RoPE, softmax, KV cache | Reading one embedding row per token from a table in memory |
| Router scores for all 128 experts | Sorting the router scores and passing the 8 best indices back |
| Dense and expert feed-forward layers | Moving partial results between cards over PCIe |
| Summing partial results, normalization | Starting programs on the cards and waiting for them |
| LM head and the best token of each vocabulary slice | Comparing the ten candidates and keeping the highest |

The host still uses power. Its worker processes poll the cards continuously to keep latency low, so the CPU draws 86 W during generation. That power goes into waiting and moving data, not into model arithmetic, and it is included in the whole-computer figures.

## 2. Model

[`google/gemma-4-26b-a4b-it`](https://huggingface.co/google/gemma-4-26b-a4b-it), text path only.

| Property | Value |
|---|---|
| Layers | 30: 25 with a 1,024-token sliding window, 5 with global attention |
| Hidden size | 2,816 |
| Attention | 16 query heads; 8 key/value heads (sliding), 2 (global) |
| Experts | 128 per layer, 3,840 in total; the router picks 8 per layer |
| Expert width / dense width | 704 / 2,112 neurons |
| Vocabulary | 262,144 |

| Data | Number format |
|---|---|
| Attention, dense, expert and LM head weights | FP4, one bfloat16 scale per 64 values |
| Router weights | INT8, one scale per 64 values |
| Activations, KV cache, normalization | bfloat16 |

## 3. Architecture

### 3.1 Splitting the model

Every engine holds a slice of every layer (tensor parallelism). All ten engines work on the same token at the same time.

| Part | Split over the ten engines |
|---|---|
| Attention | 16 query heads on engines 0–7, two each; engines 8–9 have none |
| Dense feed-forward | 33 blocks of 64 neurons: engines 7–9 hold 4, the rest hold 3 |
| Experts | Each expert has 11 blocks of 64 neurons. Engine *k* holds block *k* of **every** expert |
| 11th expert block | Stored on two engines; the less busy one computes it at run time |
| Router | Each engine of a card computes half of the 128 scores |
| LM head | One tenth of the vocabulary per engine |

Storing a piece of every expert on every engine keeps the work even: whichever 8 experts the router picks, all ten engines take part.

### 3.2 One token, step by step

```mermaid
flowchart LR
    T[Token ID] --> E[Host: read embedding row]
    E --> A
    subgraph L[Repeated for 30 layers, on the FPGA cards]
        A[Attention<br/>engines 0-7] --> X1[[Exchange shares<br/>over PCIe]]
        X1 --> R[Router<br/>128 scores]
        R --> D[Dense FFN]
        R --> P[Host: pick top 8]
        D --> M[Expert FFN]
        P --> M
        M --> X2[[Exchange shares<br/>over PCIe]]
    end
    X2 -. next layer .-> A
    X2 --> H[LM head<br/>10 vocabulary slices]
    H --> S[Host: keep the best of 10]
```

Each card first adds the results of its own two engines. The host then copies every card's partial result to all the others, and each card computes the full sum itself. Every card therefore holds the same state and makes the same expert choice.

### 3.3 Techniques in use

**Self-paced cards.** The host sends one command per token. Each card has its own pinned process that runs all 30 layers and meets the others at 60 synchronization points per token through shared memory, with one cache line per card.

**Overlapped expert selection.** The dense feed-forward step does not depend on the expert choice. It starts as soon as the router finishes, and the host sorts the scores while it runs.

**Straight-line expert programs.** The expert step is one pre-compiled instruction stream with eight fixed slots. The host writes only the weight addresses of the chosen experts into registers. There are no subroutine calls.

**Load-balanced 11th block.** For every layer and token, a small matching step decides which of the two holders computes the 11th block of each chosen expert, so that no engine becomes the bottleneck.

**8-bit router.** Router weights are INT8 and stream directly through the dot-product unit. This step took 29 µs in an isolated single-engine test.

**Lagged value transpose.** Attention needs the value cache in transposed form. The cards transpose a 64-row block every eighth token and add the newest positions directly, which gives the same result up to rounding.

**Expert threshold.** An expert is skipped when its weight among the chosen eight is below 8%. In the benchmark run, 6.1 of 8 experts per layer were computed on average. This is the only technique here that deliberately approximates the model at run time.

**Host tuning.** The DMA driver runs in polling mode, its completion threads have real-time priority, the CPU governor is set to `performance`, and deep CPU sleep states are off. The files are in [`system/`](system).

## 4. Test methodology

### 4.1 Workload

1. The model is loaded and the machine is otherwise unused. The chat service is stopped.
2. **Idle:** 8 s to settle, then 45 s of recording with the model loaded.
3. **Generation:** six fixed prompts (explanation, code, arithmetic, travel plan, comparison, story), run three times each. Every answer is 256 tokens, decoded greedily from an empty context.
4. **Context test:** one 1,792-token text, fed one token at a time, with each token timed.
5. **Idle again:** the same 8 s + 45 s, to catch drift.

Prompts have 21 to 48 tokens, chat template included. All 18 answers ran to the full 256 tokens, and the three repeats of each prompt produced **identical text**.

### 4.2 Speed

Generation time starts when the first answer token is known and ends when token 257 is known, so it covers exactly 256 full passes through the model, including all host work. Prompt processing is timed separately.

Peak speed and short answers come from a second run on the same day, in which every token is timed on its own (`benchmark/peak.py`): the same six prompts plus six short questions, three runs each, 6,672 tokens in total. No power was recorded in that run.

### 4.3 Power and energy

| Choice | Detail |
|---|---|
| Instrument | BENCHLAB meter in the computer's power path, logged over USB |
| Sampling | 19.9 samples/s; 4,092 samples during generation, 1,768 at idle |
| Card power | Sum of the five 12 V card inputs |
| Whole computer | The meter's system total |
| Energy | Mean power in each time window × its length, summed, divided by the tokens generated |
| Window trim | The first 0.5 s of each window is left out of the power mean, to allow for meter lag |

Formula, with the generation numbers:

```
card power      = 113.99 W
energy          = 113.99 W × 214.98 s                 = 24,506 J
energy / token  = 24,506 J ÷ 4,608 tokens             = 5.32 J
```

### 4.4 Output quality

The model reads 3,597 tokens of English text and source code. At every position its top prediction is compared with the real next token. The same test runs with all eight experts computed and with the 8% threshold.

### 4.5 Code check

The code published here was run on the same five cards. It gave exactly the same text as the installed version for all six prompts, at 21.3 tokens/s.

## 5. Results

### 5.1 Speed

| Phase | Tokens | Time | Tokens/s | ms/token |
|---|---|---|---|---|
| Generation | 4,608 | 215.0 s | **21.4** | 46.7 |
| Prompt processing | 573 | 22.4 s | 25.6 | 39.0 |

Single answers ranged from 21.2 to 21.6 tokens/s (standard deviation 0.11).

| Peak and short answers | Tokens/s |
|---|---|
| Fastest single token | **24.2** |
| Whole answers of 9 to 26 tokens | **22.6–22.9** |

The peak falls early in an answer, when the context is short, and came at the same token in all three runs. It is a momentary value: 3 of the 6,672 tokens ran above 24 tokens/s. For longer answers the average of 21.4 tokens/s is the figure to expect.

| Prompt | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| How a refrigerator works | 21.44 | 21.46 | 21.46 |
| CSV parser in Python | 21.49 | 21.53 | 21.52 |
| Train speed problem | 21.39 | 21.42 | 21.41 |
| Two days in Istanbul | 21.50 | 21.58 | 21.61 |
| FPGAs and GPUs compared | 21.36 | 21.46 | 21.46 |
| Lighthouse keeper story | 21.18 | 21.28 | 21.27 |

Prompt tokens are processed one at a time and skip the LM head, which is why they are faster. A 32-token prompt takes about 1.2 s before the first answer token.

### 5.2 Speed against context length

![Speed against context length](docs/speed_by_context.svg)

| Tokens in context | ms/token | Tokens/s |
|---|---|---|
| 0–255 | 47.9 | 20.9 |
| 256–511 | 50.5 | 19.8 |
| 512–767 | 51.4 | 19.5 |
| 768–1,023 | 53.2 | 18.8 |
| 1,024–1,279 | 55.3 | 18.1 |
| 1,280–1,535 | 55.9 | 17.9 |
| 1,536–1,791 | 56.5 | 17.7 |

Attention causes the slowdown, because it reads the whole stored history for every token. The other steps stay nearly constant. Speed also depends on the text, since the number of skipped experts varies.

### 5.3 Power and energy

![Power of the five cards](docs/power_timeline.svg)

| Mean power | Idle, model loaded | Prompt processing | Generation |
|---|---|---|---|
| **Five cards** | 76.4 W | 112.1 W | **114.0 W** |
| CPU supply | 33.5 W | 86.2 W | 86.1 W |
| **Whole computer** | 125.7 W | 214.8 W | **216.7 W** |

Idle card power was 79.3 W before the runs and 73.6 W after them; the table shows the mean. During generation the individual cards drew between 20.2 W and 24.7 W.

| Energy during generation | Cards only | Whole computer |
|---|---|---|
| Joules per token | **5.32 J** | **10.11 J** |
| Tokens per joule | 0.188 | 0.099 |
| One 256-token answer | 1,361 J (0.38 Wh) | 2,588 J (0.72 Wh) |
| Tokens per kWh | 677,000 | 356,000 |

Of the 5.32 J per token, about 1.75 J is above idle power. The rest is what the cards would draw anyway in that time, so **a faster token is also a cheaper token**.

### 5.4 Output quality

| Configuration | Experts computed per layer | Next-token accuracy |
|---|---|---|
| All eight experts | 8.00 | 53.1% |
| 8% threshold (benchmarked) | 6.46 | 52.5% |

The difference is 19 predictions out of 3,597, which is within the statistical noise of this test. The threshold does change the output: the two configurations agree on the top prediction in 80.5% of positions, so answers can be worded differently. It can be turned off with `GEMMA4_SKIP=0`.

### 5.5 Where the time goes

![Time of one token by step](docs/token_time.svg)

This comes from a separate run with per-step timers on card 0, over the first 256 tokens of the context test. The timers add some overhead, so the total is 50.0 ms instead of 47.9 ms. The last bar is the remainder: exchanging partial results, waiting for other cards and host control.

### 5.6 What the numbers say

- **Attention is the largest step** and the only one that grows with context. Engines 8 and 9 have no attention heads and wait during it.
- **Idle power dominates card energy.** Two thirds of the energy per token is spent whether or not the cards compute.
- **The host costs almost as much energy as the cards.** A host that waits without polling at full speed would lower the whole-computer figure, if latency can be kept.

## 6. Limitations

- **One request at a time.** Batching and parallel users were not tested.
- **Short context.** The service is configured for 2,048 tokens. Longer contexts were not measured.
- **Text only.** Image input was not part of this benchmark.
- **No reference comparison.** Accuracy was compared between two configurations on the cards, not against the original full-precision model.
- **Small quality test.** Next-token accuracy on 3,597 tokens is not a substitute for a standard benchmark suite.
- **3.3 V rail.** Card power covers the 12 V inputs of the slot adapters. The motherboard's 3.3 V rail (about 4 W, shared) is counted only in the whole-computer figures.
- **Meter accuracy** was not checked against a second instrument. Whole-computer power is measured after the power supply, so wall power is higher.

## 7. Reproducing the results

You need five Apex Compute cards with firmware `81fff724`, the [Apex unified-engine](https://github.com/apex-compute/unified-engine) library matching that firmware (commit `7b70e97` was used), the Xilinx XDMA driver, and a BENCHLAB meter for the power figures. Model weights are not included. The benchmark ran on Python 3.12, PyTorch 2.14.1, NumPy 1.26.4 and Transformers 5.20.2.

```bash
export APEX_TP_WORK=~/unified-engine            # the Apex library
export GEMMA4_WORK=~/gemma4_26b_work            # slices, weights and logs go here
export GEMMA4_MODEL=~/models/gemma-4-26b-a4b-it # downloaded from Hugging Face

# 1. quantize to FP4 and slice, then regroup for five cards
GEMMA4_26B_MODEL=$GEMMA4_MODEL GEMMA4_26B_WORK=$GEMMA4_WORK python src/extract_gemma4_tp8.py
python src/reslice_tp10.py $GEMMA4_WORK/tp8 $GEMMA4_WORK/tp10

# 2. run the benchmark; POWER_PY is a Python with the benchlab-pycore and pyserial packages
export POWER_PY=~/benchlab-env/bin/python
GEMMA4_SKIP=0.08 CONTEXT_TEXT=some_long_text.txt python benchmark/bench.py results
GEMMA4_SKIP=0.08 python benchmark/peak.py results/peak.json   # time of every single token

# 3. compute the tables and draw the figures
python benchmark/analyze.py results docs
```

`CONTEXT_TEXT` needs at least 1,792 tokens; the README of the Apex library was used here. The loader uses the Qwen3.5 example in the library (`models/q35_9b`) as its base module.

## 8. Repository layout

| Path | Content |
|---|---|
| [`src/gemma4_card_tp10.py`](src/gemma4_card_tp10.py) | The program each engine runs: layout, attention, router, experts, LM head |
| [`src/gemma4_tp10.py`](src/gemma4_tp10.py) | Card processes, share exchange, synchronization |
| [`src/gemma4_adapter.py`](src/gemma4_adapter.py) | Driver: load the model and run one token |
| [`src/extract_gemma4_tp8.py`](src/extract_gemma4_tp8.py), [`src/reslice_tp10.py`](src/reslice_tp10.py) | Quantization and slicing |
| [`benchmark/`](benchmark) | Benchmark, per-token timing, power logger, analysis |
| [`results/`](results) | Raw power log, time windows, all answers, time of every token, summary |
| [`system/`](system) | Host settings for the DMA driver and PCIe links |

## License and credits

The code is under the MIT License. It builds on the MIT-licensed [unified-engine](https://github.com/apex-compute/unified-engine) library by Apex Compute, which is not included here. Gemma is a model by Google; its weights are distributed by Google under their own license.
