import sys
import torch

for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck.get("metrics") or {}
    print(path)
    print("  epoch:", ck.get("epoch"), "(counted from 0)", "| size:", ck.get("model_config", "-"))
    print("  DA mIoU:", m.get("da_miou"), "| Lane IoU:", m.get("ll_iou"))