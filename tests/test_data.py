import csv
import numpy as np
import pytest
from PIL import Image
from audit_data import audit
from segmentation.data import SegmentationDataset


def fixture_data(root, overlap=False):
    (root / "manifests").mkdir()
    for i, split in enumerate(["train", "validation"]):
        value = 20 if overlap else 20+i
        Image.fromarray(np.full((32, 32, 3), value, dtype=np.uint8)).save(root / f"{split}.png")
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(root / f"{split}_mask.png")
        with (root / "manifests" / f"{split}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "split", "image", "mask"])
            w.writeheader()
            w.writerow({"id": split, "split": split, "image": f"{split}.png", "mask": f"{split}_mask.png"})


def test_audit_rejects_rgb_leakage(tmp_path):
    fixture_data(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="crosses"):
        audit(tmp_path)


def test_training_cannot_read_validation_manifest(tmp_path):
    fixture_data(tmp_path)
    with pytest.raises(ValueError, match="incompatible"):
        SegmentationDataset(tmp_path, tmp_path / "manifests/validation.csv", "train")


def test_audit_and_nearest_labels(tmp_path):
    fixture_data(tmp_path)
    result = audit(tmp_path)
    assert result["splits"]["train"]["class_pixels"] == [1024, 0, 0, 0]
    ds = SegmentationDataset(tmp_path, tmp_path / "manifests/train.csv", "train", size=48)
    assert ds[0]["image"].shape == (3, 48, 48)
    assert ds[0]["mask"].unique().tolist() == [0]


def test_zip_storage_matches_png_bytes(tmp_path):
    import io
    import zipfile
    from segmentation.data import PairStore
    (tmp_path / "data").mkdir()
    rgb = np.arange(32*32*3, dtype=np.uint8).reshape(32, 32, 3)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    name = "train/part-000/images/test.png"
    with zipfile.ZipFile(tmp_path / "data/train-00000-of-00024.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, buffer.getvalue())
    store = PairStore(tmp_path)
    assert store.exists(name)
    assert np.array_equal(np.asarray(store.image(name)), rgb)
    store.close()
