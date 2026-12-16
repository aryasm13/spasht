"""Model download and unpacking, with local file:// URLs instead of the internet."""
import tarfile

from spasht import models


def test_fetch_file_and_archive(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "pack").mkdir(parents=True)
    (src / "pack" / "tokens.txt").write_text("a 0\n")
    (src / "model.onnx").write_bytes(b"x" * 1000)
    with tarfile.open(src / "pack.tar.bz2", "w:bz2") as t:
        t.add(src / "pack", arcname="pack")

    cache = tmp_path / "cache"
    monkeypatch.setattr(models, "CACHE", cache)
    monkeypatch.setattr(models, "FILES", {"one": (src / "model.onnx").as_uri(),
                                          "two": (src / "pack.tar.bz2").as_uri()})

    path = models.fetch("one")
    assert path == cache / "model.onnx" and path.read_bytes() == b"x" * 1000
    folder = models.fetch("two")
    assert folder == cache / "pack" and (folder / "tokens.txt").read_text() == "a 0\n"
    assert not (cache / "pack.tar.bz2").exists()  # archive removed after unpacking
    assert sorted(p.name for p in cache.iterdir()) == ["model.onnx", "pack"]
    assert models.fetch("two") == folder  # second call: no download
