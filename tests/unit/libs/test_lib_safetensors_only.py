"""libs/safetensors_info: which file names are safetensors, the list a safetensors-only loader shows, and the refusal
that names the file before anything opens it."""

import pytest


def test_safetensors_names_are_recognised_and_listed_in_order(bcnodes):
    info = bcnodes["libs.safetensors_info"]
    assert info.is_safetensors("a/B.SafeTensors") and info.is_safetensors("x.sft")
    assert not any(info.is_safetensors(n) for n in ("x.pth", "x.pt", "x.ckpt", "x.bin", "x.gguf", "safetensors"))
    assert info.safetensors_only(["b.pth", "a.safetensors", "c.ckpt", "d.sft"]) == ["a.safetensors", "d.sft"]


def test_any_other_file_is_refused_naming_it(bcnodes):
    info = bcnodes["libs.safetensors_info"]
    info.check_safetensors("/m/vae/ok.safetensors", "VAE Loader")
    with pytest.raises(ValueError, match=r"VAE Loader: /m/vae/old\.pth is not a safetensors file"):
        info.check_safetensors("/m/vae/old.pth", "VAE Loader")
