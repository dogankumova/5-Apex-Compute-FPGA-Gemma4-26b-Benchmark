"""Log every BENCHLAB power rail to CSV (about 2 samples per second). Read-only: nothing is written to the meter.

usage: python power_logger.py out.csv      (stop with SIGTERM)
"""
import csv
import logging
import sys
import time

import serial

logging.disable(logging.WARNING)
from benchlab_pycore.core import serial_io as s  # noqa: E402
from benchlab_pycore.core.sensor_translation import translate_sensor_struct  # noqa: E402

port = s.find_benchlab_devices()[0]["port"]
with serial.Serial(port, 115200, timeout=1) as ser, open(sys.argv[1], "w", newline="", buffering=1) as f:
    pid = (s.read_device(ser) or {}).get("ProductId")
    out = None
    while True:
        raw = s.read_sensors(ser, pid)
        if raw is None:                       # a dropped read: clear the port and try again
            ser.reset_input_buffer()
            continue
        d = translate_sensor_struct(raw, pid)
        keys = [k for k in d if k.endswith("_Power") and "_W" not in k]
        if out is None:
            out = csv.writer(f)
            out.writerow(["time"] + keys)
        out.writerow(["%.3f" % time.time()] + ["%.3f" % float(d[k]) for k in keys])
