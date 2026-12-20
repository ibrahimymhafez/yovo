import math
import pytest
import torch
import torch.nn as nn
from evaluation.metrics import (ConfusionMatrix, MultiTaskSegmentationMetrics,
                                count_parameters)

A = pytest.approx

def L(*rows):  # label map (1,H,W)
    return torch.tensor([list(rows)])

def test_perfect():
    t = L([0, 1], [1, 0]); cm = ConfusionMatrix(2); cm.update(t, t)
    r = cm.compute()
    assert r["iou"] == [1.0, 1.0] and r["mIoU"] == 1.0 and r["pixel_acc"] == 1.0

def test_all_wrong():
    t = L([0, 1], [1, 0]); cm = ConfusionMatrix(2); cm.update(1 - t, t)
    r = cm.compute()
    assert r["iou"] == [0.0, 0.0] and r["pixel_acc"] == 0.0

def test_partial():
    # gt [0,0,1,1], pred [0,1,1,1]: IoU0=1/2, IoU1=2/3, acc=3/4, recall .5/1
    cm = ConfusionMatrix(2); cm.update(L([0, 1, 1, 1]), L([0, 0, 1, 1]))
    r = cm.compute()
    assert r["iou"] == A([0.5, 2 / 3])
    assert r["mIoU"] == A((0.5 + 2 / 3) / 2)
    assert r["pixel_acc"] == A(0.75)
    assert r["recall"] == A([0.5, 1.0]) and r["balanced_acc"] == A(0.75)
    assert r["precision"] == A([1.0, 2 / 3])

def test_multiclass():
    # gt [0,1,2,2], pred [0,2,2,1] -> IoU [1, 0, 1/3]
    cm = ConfusionMatrix(3); cm.update(L([0, 2, 2, 1]), L([0, 1, 2, 2]))
    r = cm.compute()
    assert r["iou"] == A([1.0, 0.0, 1 / 3]) and r["mIoU"] == A(4 / 9)

def test_ignore():
    # valid px: (gt,pred)=(0,0),(1,0),(1,1) -> IoU [1/2,1/2], acc 2/3
    cm = ConfusionMatrix(2, ignore_index=255)
    cm.update(L([0, 1, 0, 1]), L([0, 255, 1, 1]))
    r = cm.compute()
    assert r["num_valid_pixels"] == 3
    assert r["iou"] == A([0.5, 0.5]) and r["pixel_acc"] == A(2 / 3)

def test_all_ignored_no_crash():
    cm = ConfusionMatrix(2, ignore_index=255)
    cm.update(L([0, 1]), L([255, 255]))
    r = cm.compute()
    assert math.isnan(r["mIoU"]) and math.isnan(r["pixel_acc"])


def test_empty_class_is_nan_and_skipped():
    cm = ConfusionMatrix(3); cm.update(L([0, 1]), L([0, 1]))
    r = cm.compute()
    assert math.isnan(r["iou"][2]) and r["mIoU"] == 1.0

def test_batched_equals_single():
    t = torch.randint(0, 2, (4, 8, 8)); p = torch.randint(0, 2, (4, 8, 8))
    a = ConfusionMatrix(2); a.update(p, t)
    b = ConfusionMatrix(2); b.update(p[:2], t[:2]); b.update(p[2:], t[2:])
    assert torch.equal(a.mat, b.mat)

def test_logits_and_onehot_inputs():
    logits = torch.tensor([[[[2., 0.]], [[0., 2.]]]])   # (1,2,1,2) -> [0,1]
    tgt = torch.tensor([[[0, 1]]])
    onehot = torch.tensor([[[[1., 0.]], [[0., 1.]]]])
    for target in (tgt, onehot):
        cm = ConfusionMatrix(2); cm.update(logits, target)
        assert cm.compute()["mIoU"] == 1.0

def test_invalid_inputs():
    cm = ConfusionMatrix(2)
    with pytest.raises(ValueError): cm.update(torch.zeros(1, 2, 2).long(), torch.zeros(1, 3, 3).long())
    with pytest.raises(ValueError): cm.update(torch.zeros(1, 2, 2).long(), torch.full((1, 2, 2), 5))
    with pytest.raises(ValueError): cm.update(torch.zeros(1, 3, 2, 2), torch.zeros(1, 2, 2).long())
    with pytest.raises(ValueError): cm.update(torch.zeros(2, 2), torch.zeros(2, 2).long())

def test_multitask_lane_foreground_iou_and_dict_input():
    m = MultiTaskSegmentationMetrics()
    da = L([0, 0, 1, 1])
    m.update({"drivable": da, "lane": L([0, 1, 1, 1])},
             {"drivable": da, "lane": L([0, 0, 1, 1])})
    s = m.compute()["summary"]
    assert s["drivable_mIoU"] == 1.0
    assert s["lane_IoU"] == A(2 / 3) and s["lane_acc"] == A(0.75)

def test_multitask_bad_input():
    with pytest.raises(ValueError):
        MultiTaskSegmentationMetrics().update(torch.zeros(1), torch.zeros(1))

def test_count_parameters():
    m = nn.Linear(3, 2)           # 3*2 + 2 = 8
    assert count_parameters(m) == 8
    m.weight.requires_grad_(False)
    assert count_parameters(m, trainable_only=True) == 2


def test_parity_with_member2_confusion_matrix():
    from models.twinlitenet.val import SegmentationConfusionMatrix
    torch.manual_seed(0)
    p = torch.randint(0, 2, (3, 16, 16))
    t = torch.randint(0, 2, (3, 16, 16))
    ref = SegmentationConfusionMatrix(num_classes=2); ref.update(p, t)
    mine = ConfusionMatrix(2); mine.update(p, t)
    assert torch.equal(ref.mat, mine.mat)
    assert mine.compute()["mIoU"] == pytest.approx(ref.miou())
    assert mine.compute()["iou"][1] == pytest.approx(ref.class_iou(1))

@pytest.mark.parametrize("make", ["tln", "plus"])
def test_models_plug_into_multitask_metrics(make):
    if make == "tln":
        from models.twinlitenet.model import TwinLiteNet
        model, size = TwinLiteNet().eval(), (1, 3, 64, 96)
    else:
        from models.twinlitenet_plus.model import TwinLiteNetPlus
        model, size = TwinLiteNetPlus("nano").eval(), (1, 3, 64, 96)
    x = torch.randn(*size)
    t = torch.randint(0, 2, (1, 64, 96))
    m = MultiTaskSegmentationMetrics()
    with torch.no_grad():
        m.update(model(x), (t, t))
    s = m.compute()["summary"]
    assert 0.0 <= s["drivable_mIoU"] <= 1.0 and 0.0 <= s["lane_IoU"] <= 1.0

def test_count_parameters_matches_repo_assertion():
    from models.twinlitenet.model import TwinLiteNet
    assert count_parameters(TwinLiteNet()) == 439_633