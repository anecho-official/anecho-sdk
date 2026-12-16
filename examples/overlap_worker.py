"""Optional local segmentation worker for the Node example. No network or audio files."""
import os
from pathlib import Path
import struct
import sys

os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from pyannote.audio import Model

from anecho.adaptive import pyannote_detector


def main():
    if not Path(sys.argv[1]).is_file():
        raise FileNotFoundError("Local segmentation checkpoint required")
    device = sys.argv[2]
    segment = Model.from_pretrained(sys.argv[1]).eval().to(device)
    detect = pyannote_detector(segment)
    detect(np.zeros(24000, dtype=np.float32), True)
    print("ready", flush=True)
    stream = sys.stdin.buffer
    while header := stream.read(5):
        live, size = struct.unpack("<BI", header)
        if live not in (0,1) or not 1 <= size <= 80000 or (live and size != 24000):
            raise ValueError("Invalid window")
        buf = stream.read(4 * size)
        if len(buf) != 4 * size:
            raise EOFError("Incomplete audio")
        hit = detect(np.frombuffer(buf,dtype="<f4").astype(np.float32),bool(live))
        print(int(hit),flush=True)


if __name__ == "__main__":
    main()
