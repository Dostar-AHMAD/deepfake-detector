import zipfile

from src import download_data


def test_zip_is_arranged_into_project_splits(tmp_path, monkeypatch):
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for kaggle_split in ("train", "valid", "test"):
            for cls in ("real", "fake"):
                archive.writestr(f"real_vs_fake/real-vs-fake/{kaggle_split}/{cls}/1.jpg", b"x")
    monkeypatch.setattr(download_data, "RAW_DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(download_data, "PROCESSED_DATA_DIR", tmp_path / "processed")

    download_data.download_and_arrange(zip_path)

    assert download_data.splits_in_place()
    assert (tmp_path / "processed" / "val" / "fake" / "1.jpg").exists()  # "valid" renamed to "val"
