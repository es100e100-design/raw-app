"""
Exports RawTo135mmNet to ONNX format ready for Android (ONNX Runtime Mobile).
Run this once on your PC (or Colab) to generate `raw_to_135mm.onnx`,
then copy `raw_to_135mm.onnx` into `app/src/main/assets/` in your Android repo.
"""

import torch
from raw_to_135mm_net import RawTo135mmNet


def export_model(
    weights_path: str | None = None,
    output_path: str = "raw_to_135mm.onnx",
    height: int = 768,
    width: int = 1024,
):
    model = RawTo135mmNet(base_ch=24).eval()
    if weights_path:
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"Loaded trained weights from {weights_path}")
    else:
        print("Exporting zero-initialized baseline model (works immediately for 135mm warp + WB).")

    dummy_raw = torch.rand(1, 4, height, width, dtype=torch.float32)
    dummy_depth = torch.rand(1, 1, height, width, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_raw, dummy_depth),
        output_path,
        export_params=True,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=["raw_4ch", "rel_depth"],
        output_names=["rgb_135mm"],
        dynamic_axes={
            "raw_4ch": {2: "height", 3: "width"},
            "rel_depth": {2: "height", 3: "width"},
            "rgb_135mm": {2: "height", 3: "width"},
        },
    )
    print(f"Exported ONNX model successfully to: {output_path}")


if __name__ == "__main__":
    export_model()
