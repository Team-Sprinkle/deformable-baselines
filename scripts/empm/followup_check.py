import importlib.util
import json
from pathlib import Path

import torch
from pytorch3d.loss import chamfer_distance


def main():
    assert torch.cuda.is_available()
    assert torch.cuda.get_device_capability(0) == (12, 0)
    x = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]], device="cuda", requires_grad=True)
    y = x.detach() + 0.1
    loss, _ = chamfer_distance(x, y)
    assert torch.isfinite(loss).item() and loss.item() > 0
    loss.backward()
    assert torch.isfinite(x.grad).all().item()
    sample = Path("data_custom/ours/data/different_types/double_lift_sloth_test")
    required = ["calibrate.pkl", "metadata.json", "final_data.pkl", "split.json"]
    print(json.dumps({
        "status": "PASS",
        "gpu": torch.cuda.get_device_name(0),
        "pytorch3d_cuda_chamfer": float(loss.item()),
        "pytorch3d_cuda_gradient_finite": True,
        "grounded_sam2_installed": importlib.util.find_spec("sam2") is not None,
        "groundingdino_installed": importlib.util.find_spec("groundingdino") is not None,
        "sample_dir": str(sample),
        "sample_files_present": {name: (sample / name).exists() for name in required},
    }, indent=2))


if __name__ == "__main__":
    main()
