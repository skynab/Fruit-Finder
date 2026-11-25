#!/usr/bin/env python3
"""Export a trained YOLOX checkpoint to ONNX in the form Fruit-Finder's DNN detector reads.

    python training/export_onnx.py --exp training/exps/fruit_yolox_s.py \\
        --ckpt training/.yolox/YOLOX_outputs/fruit_yolox_s/best_ckpt.pth \\
        --out models/fruit_yolox_s.onnx

Does what YOLOX's own tools/export_onnx.py does (raw grid outputs, no decoding in the
model, input "images", output "output", fixed input size), using PyTorch's public export
API: YOLOX's script calls torch.onnx._export, which recent PyTorch versions removed.
The result is one self-contained .onnx file (OpenCV's DNN module can't read external
weight files) with opset 11 by default, which OpenCV 4.6 and newer read.
"""

import argparse
import sys
import warnings
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, type=Path, help="experiment file (training/exps/*.py)")
    p.add_argument("--ckpt", required=True, type=Path, help="checkpoint (.pth) saved by training")
    p.add_argument("--out", required=True, type=Path, help="output .onnx file")
    p.add_argument("--opset", type=int, default=11, help="ONNX opset (default 11)")
    args = p.parse_args()

    import torch
    from torch import nn
    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    exp = get_exp(str(args.exp))
    model = exp.get_model()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)  # export-friendly SiLU, as YOLOX does
    model.head.decode_in_inference = False         # Fruit-Finder decodes the grid itself

    h, w = exp.test_size
    dummy = torch.randn(1, 3, h, w)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), warnings.catch_warnings():
        # dynamo=False: the TorchScript-based exporter, which supports opset 11. The newer
        # exporter needs opset 18+, which older OpenCV versions can't read. PyTorch marks
        # the old exporter deprecated (one reason setup_env.py pins the PyTorch version).
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(model, (dummy,), str(args.out), input_names=["images"],
                          output_names=["output"], opset_version=args.opset, dynamo=False)

    import onnx
    m = onnx.load(str(args.out))
    onnx.checker.check_model(m)
    out_shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    print(f"Wrote {args.out} (input 1x3x{h}x{w}, output {'x'.join(map(str, out_shape))}, "
          f"opset {args.opset}, {args.out.stat().st_size / 1e6:.1f} MB)")
    expected = 5 + exp.num_classes
    if out_shape[-1] != expected:
        sys.exit(f"Unexpected output width {out_shape[-1]} (expected {expected} = 4 box + 1 object "
                 f"+ {exp.num_classes} classes).")


if __name__ == "__main__":
    main()
