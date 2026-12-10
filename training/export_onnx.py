"""Export a trained D-FINE cube finder to ONNX for the browser (onnxruntime-web).

    python3 training/export_onnx.py training/runs/<run>/best.pt [out.onnx]

Input  "images": float32 (1, 3, 640, 640), RGB in [0, 1], the frame letterboxed
       onto a square of grey (114) - see train_dfine.letterbox.
Output "scores": (1, 300) cube probability per query (sigmoid applied)
       "boxes":  (1, 300, 4) cx, cy, w, h in [0, 1] of the 640 square.

Checks the export against PyTorch on held-out frames (max difference in the
top box), and writes <out>.json with the input size and the check.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dfine import CKPT, SIZE, letterbox  # noqa: E402
from train_detector import REAL, Samples  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images):
        out = self.m(pixel_values=images)
        return out.logits.sigmoid()[..., 0], out.pred_boxes


def main():
    from PIL import Image
    from transformers import DFineForObjectDetection

    ck_path = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ck_path.with_name("cube-finder.onnx")
    model = DFineForObjectDetection.from_pretrained(CKPT, num_labels=1, id2label={0: "cube"}, label2id={"cube": 0}, ignore_mismatched_sizes=True)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    w = Wrapped(model).eval()
    x = torch.rand(1, 3, SIZE, SIZE)
    torch.onnx.export(w, (x,), str(out), input_names=["images"], output_names=["scores", "boxes"], opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    s = Samples()
    diffs, times = [], []
    for k in s.held[:: max(1, len(s.held) // 20)][:20]:
        im = np.asarray(Image.open(REAL / "frames" / f"{k}.jpg").convert("RGB"))
        a = torch.from_numpy(letterbox(im)[0].copy()).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            ps, pb = w(a)
        t = time.time()
        os_, ob = sess.run(None, {"images": a.numpy()})
        times.append(time.time() - t)
        i = int(ps[0].argmax())
        diffs.append(max(abs(float(ps[0, i]) - float(os_[0, i])), float(np.abs(pb[0, i].numpy() - ob[0, i]).max())))
    meta = {"checkpoint": str(ck_path), "step": ck["step"], "input": [1, 3, SIZE, SIZE], "letterbox_grey": 114,
            "max_top_box_difference": max(diffs), "cpu_ms_median": 1000 * float(np.median(times)), "bytes": out.stat().st_size}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
