#!/bin/sh
# xdma runs in poll mode: one completion kthread per CPU (cmpl_status_th0..N) notices finished DMAs.
# The card processes busy-poll, so a plain kthread can wait for its turn on a CPU and every small DMA
# gets slower.
# Real-time priority lets the kthread preempt the spinning process the moment a DMA completes.
n=0
for p in $(pgrep '^cmpl_status_th'); do chrt -f -p 50 "$p" && n=$((n + 1)); done
echo "xdma-cmpl-rt: SCHED_FIFO 50 on $n completion threads"
[ "$n" -gt 0 ]
