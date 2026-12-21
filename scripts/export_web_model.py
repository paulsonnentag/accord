"""Export the trained network for the web trainer (float16 weights).

Usage: python scripts/export_web_model.py models/accord.pt trainer/model
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from accord.layout import PRESSES  # noqa: E402
from accord.model import load_model  # noqa: E402


def main(src, out):
    model, enc, ck = load_model(src)
    os.makedirs(out, exist_ok=True)
    tensors, parts, off = {}, [], 0
    for name, t in model.state_dict().items():
        if name == "letter_mask":
            continue
        a = t.detach().float().numpy().astype(np.float16).ravel()
        tensors[name] = [off, list(t.shape)]
        parts.append(a)
        off += a.size
    np.concatenate(parts).tofile(os.path.join(out, "model.bin"))
    # press order of tokens 1..7 = order of the groups in the checkpoint
    lay = ck["layout"]["presses"]
    order = [p for p in PRESSES if p in lay]
    assert [lay[p] for p in order] == list(enc.groups)
    spec = {"config": model.config, "groups": list(enc.groups), "press_order": order, "tensors": tensors,
            "steps": ck.get("steps")}
    json.dump(spec, open(os.path.join(out, "model.json"), "w"))
    print("wrote", out, off * 2 / 1e6, "MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
