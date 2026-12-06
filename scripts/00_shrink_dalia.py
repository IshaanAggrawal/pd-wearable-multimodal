"""
00_shrink_dalia.py - make PPG-DaLiA small enough to work with.

Each original subject file (S1.pkl ... S15.pkl) is ~1.4 GB because it also holds
chest-sensor signals at 700 Hz that this project never uses. This script streams
one file out of data.zip and saves only what the project needs, in the SAME
dictionary layout, so src/ppg.py load_dalia() reads it unchanged:
    signal -> wrist -> BVP (64 Hz), ACC (32 Hz)
    label     reference heart rate from ECG, one value per 8 s window
    activity  activity id at 4 Hz

usage:  unzip -p data.zip PPG_FieldStudy/S1/S1.pkl | python 00_shrink_dalia.py out/S1/S1.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np

out_path = Path(sys.argv[1])
data = pickle.load(sys.stdin.buffer, encoding="latin1")
small = {
    "signal": {"wrist": {"BVP": np.asarray(data["signal"]["wrist"]["BVP"], np.float32),
                         "ACC": np.asarray(data["signal"]["wrist"]["ACC"], np.float32)}},
    "label": np.asarray(data["label"], np.float32),
    "activity": np.asarray(data["activity"], np.float32),
    "subject": data.get("subject", out_path.stem),
}
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "wb") as f:
    pickle.dump(small, f, protocol=4)
print(out_path.name, "BVP", small["signal"]["wrist"]["BVP"].shape, "ACC",
      small["signal"]["wrist"]["ACC"].shape, "labels", small["label"].shape,
      f"{out_path.stat().st_size / 1e6:.1f} MB")
