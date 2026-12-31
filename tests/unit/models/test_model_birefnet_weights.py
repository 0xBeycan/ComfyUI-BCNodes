"""BiRefNet weights (no download): a checkpoint missing from models/background_removal is fetched
from beycanai/BiRefNet in float16 (<name>_fp16.safetensors for those released in float32), for every registered matting name; a
float32 file already there is used, not downloaded again."""


def test_every_checkpoint_is_fetched_from_the_pack_repo(bcnodes, monkeypatch, comfy_folders):
    fetched = []
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress",
                        lambda url, path, label: fetched.append((url, path)) or path, raising=True)
    registry = bcnodes["models.common.registry"]
    names = registry.names(registry.MATTING)
    for name in names:
        bcnodes["models.birefnet.weights"].weights_path(name)
    cast = lambda name: "_fp16" if name in bcnodes["models.birefnet.weights"].CAST else ""  # noqa: E731
    folder = comfy_folders / "models" / "background_removal"
    assert len(names) == 11
    assert fetched == [(f"https://huggingface.co/beycanai/BiRefNet/resolve/main/{n}{cast(n)}.safetensors",
                        str(folder / f"{n}{cast(n)}.safetensors")) for n in names]


def test_a_float32_file_of_an_earlier_version_is_used(bcnodes, monkeypatch, comfy_folders):
    monkeypatch.setattr(bcnodes["models.common.download"], "fetch_with_progress",
                        lambda *a: (_ for _ in ()).throw(AssertionError("downloaded")), raising=True)
    folder = comfy_folders / "models" / "background_removal"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Lucida.safetensors").write_bytes(b"")
    assert bcnodes["models.birefnet.weights"].weights_path("Lucida") == str(folder / "Lucida.safetensors")
