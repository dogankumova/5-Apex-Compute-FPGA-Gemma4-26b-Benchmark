#!/bin/sh
# Apex cards (10ee:7024) that trained below Gen2 at boot: retrain the link through the parent port.
for d in /sys/bus/pci/devices/*; do
  [ "$(cat $d/vendor)$(cat $d/device)" = 0x10ee0x7024 ] || continue
  p=$(basename $(dirname $(readlink -f $d))); b=$(basename $d)
  for i in 1 2 3; do
    case "$(cat $d/current_link_speed)" in 2.5*) ;; *) break;; esac
    r=$(setpci -s $p CAP_EXP+10.w); setpci -s $p CAP_EXP+10.w=$(printf %04x $((0x$r | 0x20))); sleep 1
  done
  echo "$b $(cat $d/current_link_speed) x$(cat $d/current_link_width)"
done
exit 0
