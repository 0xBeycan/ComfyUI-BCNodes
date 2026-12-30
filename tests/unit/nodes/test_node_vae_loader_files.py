"""VAE Loader's vae_name lists the safetensors files of models/vae only."""


def test_vae_name_lists_safetensors_files_only(bcnodes, monkeypatch):
    import folder_paths

    monkeypatch.setattr(folder_paths, "get_filename_list",
                        lambda key: ["wan.safetensors", "old.pth", "ae.sft", "vae.ckpt"] if key == "vae" else [])
    required = bcnodes["nodes.vae_loader"].VAELoader.INPUT_TYPES()["required"]
    assert required["vae_name"][0] == ["wan.safetensors", "ae.sft"]
