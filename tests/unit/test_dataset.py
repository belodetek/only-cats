"""Unit and API tests for dataset.py and /ui/dataset/* endpoints."""

import io
import zipfile

# pylint: disable=import-error
import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

# pylint: enable=import-error
import config
import dataset
import only_cats


def _write_sample_capture(
    images_dir, labels_dir, name: str, label_text: str | None = None
) -> None:
    """Create a synthetic 640x360 JPEG capture and optional YOLO label file."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 200)
    # pylint: disable=no-member
    ok, encoded = cv2.imencode(".jpg", img)
    # pylint: enable=no-member
    assert ok
    (images_dir / name).write_bytes(encoded.tobytes())
    if label_text is not None:
        (labels_dir / f"{name.rsplit('.', 1)[0]}.txt").write_text(
            label_text, encoding="utf-8"
        )


def test_list_filter_and_thumbnail_generation(tmp_data_dirs):
    """Verify newest-first listing, prey/animal/empty filters, pagination, and thumbnails."""
    images_dir, labels_dir = tmp_data_dirs

    _write_sample_capture(
        images_dir, labels_dir, "other_cls.jpg", "1 0.5 0.5 0.4 0.4\n"
    )
    _write_sample_capture(
        images_dir, labels_dir, "cat_only.jpg", "15 0.5 0.5 0.6 0.6\n"
    )
    _write_sample_capture(
        images_dir,
        labels_dir,
        "prey_hit.jpg",
        "0 0.7 0.6 0.1 0.1\n16 0.4 0.5 0.3 0.4\n",
    )
    _write_sample_capture(images_dir, labels_dir, "unlabeled.jpg", None)

    all_res = dataset.list_dataset_items(filter_mode="all")
    assert all_res["counts"] == {"all": 4, "prey": 1, "animal": 1, "empty": 2}
    assert all_res["total"] == 4

    paged_res = dataset.list_dataset_items(filter_mode="all", offset=1, limit=2)
    assert paged_res["total"] == 4
    assert len(paged_res["items"]) == 2

    prey_res = dataset.list_dataset_items(filter_mode="prey")
    assert prey_res["total"] == 1
    assert prey_res["items"][0]["filename"] == "prey_hit.jpg"
    assert prey_res["items"][0]["has_prey"] is True
    assert prey_res["items"][0]["has_animal"] is False

    animal_res = dataset.list_dataset_items(filter_mode="animal")
    assert animal_res["total"] == 1
    assert {it["filename"] for it in animal_res["items"]} == {"cat_only.jpg"}
    assert all(
        it["has_animal"] is True and it["has_prey"] is False
        for it in animal_res["items"]
    )

    empty_res = dataset.list_dataset_items(filter_mode="empty")
    assert empty_res["total"] == 2
    assert {it["filename"] for it in empty_res["items"]} == {
        "cat_only.jpg",
        "unlabeled.jpg",
    }
    assert all(it["has_prey"] is False for it in empty_res["items"])

    thumb_bytes = dataset.get_image_bytes("prey_hit.jpg", thumb=True)
    # pylint: disable=no-member
    decoded = cv2.imdecode(np.frombuffer(thumb_bytes, np.uint8), cv2.IMREAD_COLOR)
    # pylint: enable=no-member
    assert decoded is not None
    assert decoded.shape[1] == dataset.THUMB_MAX_WIDTH


def test_path_traversal_rejected(tmp_path, monkeypatch):
    """Verify directory traversal or non-image filenames raise HTTPException."""
    monkeypatch.setattr(config, "images_dir", str(tmp_path))
    with pytest.raises(HTTPException) as exc_info:
        dataset.get_image_bytes("../secret.txt")
    assert exc_info.value.status_code == 400


def test_dataset_api_relabel_delete_and_zip_export(tmp_data_dirs, monkeypatch):
    """Verify PUT labels, GET export.zip, and DELETE item endpoints end-to-end."""
    images_dir, labels_dir = tmp_data_dirs

    _write_sample_capture(images_dir, labels_dir, "frame_01.jpg", "1 0.5 0.5 0.4 0.4\n")
    _write_sample_capture(images_dir, labels_dir, "frame_02.jpg", None)

    client = TestClient(only_cats.app, headers={"X-Requested-With": "fetch"})

    # Relabel frame_01.jpg to class 0 (prey) + Stage 1 class 15 (cat)
    put_resp = client.put(
        "/ui/dataset/labels/frame_01.jpg",
        json={
            "boxes": [
                {"cls": 0, "x": 0.25, "y": 0.35, "w": 0.2, "h": 0.2},
                {"cls": 15, "x": 0.5, "y": 0.5, "w": 0.6, "h": 0.6},
            ]
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["boxes"][0]["cls"] == 0
    assert "0 0.250000 0.350000 0.200000 0.200000" in (
        labels_dir / "frame_01.txt"
    ).read_text(encoding="utf-8")

    # Export ZIP archive and verify single-class 0: prey data.yaml and stripped Stage 1 15/16 rows
    zip_resp = client.get("/ui/dataset/export.zip")
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        names = set(zf.namelist())
        assert {
            "data.yaml",
            "images/frame_01.jpg",
            "labels/frame_01.txt",
            "images/frame_02.jpg",
            "labels/frame_02.txt",
        }.issubset(names)
        data_yaml = zf.read("data.yaml").decode("utf-8")
        assert "0: prey" in data_yaml
        assert "1:" not in data_yaml
        exported_lbl = zf.read("labels/frame_01.txt").decode("utf-8")
        assert "0 0.250000 0.350000 0.200000 0.200000" in exported_lbl
        assert "15 " not in exported_lbl

    # Verify data.yaml names block derives dynamically from config.target_classes
    monkeypatch.setattr(config, "target_classes", {"bird", "mouse"})
    custom_zip = client.get("/ui/dataset/export.zip")
    with zipfile.ZipFile(io.BytesIO(custom_zip.content)) as zf:
        custom_yaml = zf.read("data.yaml").decode("utf-8")
        assert "  0: bird\n  1: mouse\n" in custom_yaml

    # Delete frame_01.jpg and verify both image and label are removed
    del_resp = client.delete("/ui/dataset/items/frame_01.jpg")
    assert del_resp.status_code == 200
    assert not (images_dir / "frame_01.jpg").exists()
    assert not (labels_dir / "frame_01.txt").exists()


def test_dataset_api_surfaces_metadata_and_strips_exif_on_serve(tmp_data_dirs):
    """Verify GET /ui/dataset/items returns JSON metadata and image endpoint strips EXIF."""
    images_dir, labels_dir = tmp_data_dirs

    # Write a legacy JPEG with EXIF directly into images_dir + a metadata JSON
    img = Image.new("RGB", (32, 32), color=(80, 140, 200))
    exif = Image.Exif()
    exif[272] = "LEGACY-CAM-SERIAL"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    (images_dir / "legacy_01.jpg").write_bytes(buf.getvalue())
    (labels_dir / "legacy_01.json").write_text(
        '{"event_type": "TEST", "infer_ms": 14.2}', encoding="utf-8"
    )

    client = TestClient(only_cats.app)

    items_resp = client.get("/ui/dataset/items?filter=all")
    assert items_resp.status_code == 200
    items = items_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["meta"] == {"event_type": "TEST", "infer_ms": 14.2}

    img_resp = client.get("/ui/dataset/image/legacy_01.jpg")
    assert img_resp.status_code == 200
    assert b"LEGACY-CAM-SERIAL" not in img_resp.content
    with Image.open(io.BytesIO(img_resp.content)) as served:
        assert len(served.getexif()) == 0


def test_dataset_api_purge_requires_delete_confirmation(tmp_data_dirs):
    """Verify DELETE /ui/dataset requires 'DELETE' confirmation and wipes images/labels/json."""
    images_dir, labels_dir = tmp_data_dirs

    _write_sample_capture(images_dir, labels_dir, "prey_01.jpg", "0 0.5 0.5 0.2 0.2\n")
    _write_sample_capture(images_dir, labels_dir, "train_02.jpg", "")
    (labels_dir / "prey_01.json").write_text(
        '{"event_type": "ANIMAL"}', encoding="utf-8"
    )
    (labels_dir / "train_02.json").write_text(
        '{"event_type": "TRAINING"}', encoding="utf-8"
    )

    client = TestClient(only_cats.app, headers={"X-Requested-With": "fetch"})

    # Reject wrong/lowercase confirmation string
    bad_resp = client.request("DELETE", "/ui/dataset", json={"confirm": "delete"})
    assert bad_resp.status_code == 400
    assert len(list(images_dir.glob("*.jpg"))) == 2

    # Accept exact "DELETE" confirmation and remove all images, labels, and JSON sidecars
    ok_resp = client.request("DELETE", "/ui/dataset", json={"confirm": "DELETE"})
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "purged": True,
        "deleted_images": 2,
        "deleted_labels": 2,
        "deleted_meta": 2,
    }
    assert not list(images_dir.iterdir())
    assert not list(labels_dir.iterdir())


def test_dataset_api_delete_filtered_requires_confirm_and_scopes_to_filter(
    tmp_data_dirs,
):
    """Verify DELETE /ui/dataset/filtered validates confirm/filter and never deletes prey."""
    images_dir, labels_dir = tmp_data_dirs

    _write_sample_capture(
        images_dir,
        labels_dir,
        "prey_01.jpg",
        "0 0.5 0.5 0.2 0.2\n15 0.5 0.5 0.6 0.6\n",
    )
    _write_sample_capture(images_dir, labels_dir, "cat_01.jpg", "15 0.5 0.5 0.5 0.5\n")
    _write_sample_capture(images_dir, labels_dir, "dog_02.jpg", "16 0.4 0.4 0.3 0.3\n")
    _write_sample_capture(images_dir, labels_dir, "empty_01.jpg", "")
    (labels_dir / "empty_01.json").write_text(
        '{"event_type": "TRAINING"}', encoding="utf-8"
    )
    (labels_dir / "cat_01.json").write_text(
        '{"event_type": "TRAINING"}', encoding="utf-8"
    )

    client = TestClient(only_cats.app, headers={"X-Requested-With": "fetch"})

    # Reject missing confirmation or invalid "all" filter
    unconfirmed = client.request(
        "DELETE", "/ui/dataset/filtered", json={"filter": "empty", "confirm": False}
    )
    assert unconfirmed.status_code == 400
    all_rejected = client.request(
        "DELETE", "/ui/dataset/filtered", json={"filter": "all", "confirm": True}
    )
    assert all_rejected.status_code == 400
    assert len(list(images_dir.glob("*.jpg"))) == 4

    # Delete Cat/Dog (animal: 15/16 without prey) while preserving prey_01.jpg + empty_01.jpg
    del_animal = client.request(
        "DELETE", "/ui/dataset/filtered", json={"filter": "animal", "confirm": True}
    )
    assert del_animal.status_code == 200
    assert del_animal.json() == {
        "deleted_filter": "animal",
        "deleted_images": 2,
        "deleted_labels": 2,
        "deleted_meta": 1,
    }
    assert not (images_dir / "cat_01.jpg").exists()
    assert not (images_dir / "dog_02.jpg").exists()
    assert (images_dir / "prey_01.jpg").exists()
    assert (images_dir / "empty_01.jpg").exists()

    # Delete Unlabeled (empty + Stage 1 15/16-only) while preserving prey_01.jpg
    _write_sample_capture(images_dir, labels_dir, "cat_03.jpg", "15 0.3 0.3 0.4 0.4\n")
    del_empty = client.request(
        "DELETE", "/ui/dataset/filtered", json={"filter": "empty", "confirm": True}
    )
    assert del_empty.status_code == 200
    assert del_empty.json() == {
        "deleted_filter": "empty",
        "deleted_images": 2,
        "deleted_labels": 2,
        "deleted_meta": 1,
    }
    assert not (images_dir / "empty_01.jpg").exists()
    assert not (images_dir / "cat_03.jpg").exists()
    assert (images_dir / "prey_01.jpg").exists()
