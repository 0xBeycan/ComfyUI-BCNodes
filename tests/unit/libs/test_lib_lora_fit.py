"""libs/lora_fit.py's misfits, on core's own patches: comfy.lora.load_lora's from a synthetic file of each format core
reads (LoRA, its conv, flattened-conv, Tucker-mid and reshape_weight forms, LoHa and its CP form, LoKr whole, factored and
in CP form, OFT, BOFT, .diff, .diff_b, set_weight) on a small module (a Linear, a conv, a norm and a fused qkv Linear
whose q / k / v slices the key map names). Core's merge of a LoKr in CP form fails whatever its shape; the Kronecker
product of its factors stands in for it.

A patch that fits gives no misfit, and core's merge agrees: calculate_weight takes it without an error or mismatch line
and gives a weight of the shape core's calculate_shape gives (a set or a reshape_weight widening the weight). A patch of
another shape is named with its shape and the weight's (a slice's): another first dimension at the same number of
values, which core reshapes onto the weight with no line at all, another number of values, another kernel, a slice's
patch the size of the whole fused weight, a .diff of another shape, a set or reshape_weight narrower than the weight.
A key the model has no weight at, and a GLoRA module, are left as they are."""

import logging

import pytest
import torch

QKV = "qkv.weight"
KEY_MAP = {"lin": "lin.weight", "conv": "conv.weight", "norm": "norm.weight",
           "q": (QKV, (0, 0, 8)), "k": (QKV, (0, 8, 8)), "v": (QKV, (0, 16, 8))}


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 12)  # weight 12 x 8, bias 12
        self.conv = torch.nn.Conv2d(4, 6, 3)  # weight 6 x 4 x 3 x 3
        self.norm = torch.nn.LayerNorm(12)  # weight 12
        self.qkv = torch.nn.Linear(8, 24, bias=False)  # q / k / v: 8 rows each


def r(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(len(shape) * 7 + sum(shape)))


FITS = {
    "lora": {"lin.lora_up.weight": r(12, 2), "lin.lora_down.weight": r(2, 8), "lin.alpha": torch.tensor(2.0)},
    "lora conv": {"conv.lora_up.weight": r(6, 2, 1, 1), "conv.lora_down.weight": r(2, 4, 3, 3)},
    "lora conv flattened": {"conv.lora_up.weight": r(6, 2), "conv.lora_down.weight": r(2, 36)},
    "lora tucker mid": {"conv.lora_up.weight": r(6, 2, 1, 1), "conv.lora_down.weight": r(2, 4, 1, 1),
                        "conv.lora_mid.weight": r(2, 2, 3, 3)},
    "lora reshape_weight widening": {"lin.lora_up.weight": r(12, 2), "lin.lora_down.weight": r(2, 10),
                                     "lin.reshape_weight": torch.tensor([12, 10])},
    "lora on a slice": {"k.lora_up.weight": r(8, 2), "k.lora_down.weight": r(2, 8)},
    "loha": {"lin.hada_w1_a": r(12, 2), "lin.hada_w1_b": r(2, 8), "lin.hada_w2_a": r(12, 3), "lin.hada_w2_b": r(3, 8)},
    "loha cp": {"conv.hada_w1_a": r(2, 6), "conv.hada_w1_b": r(2, 4), "conv.hada_t1": r(2, 2, 3, 3),
                "conv.hada_w2_a": r(3, 6), "conv.hada_w2_b": r(3, 4), "conv.hada_t2": r(3, 3, 3, 3)},
    "lokr": {"lin.lokr_w1": r(3, 2), "lin.lokr_w2": r(4, 4)},
    "lokr factored": {"lin.lokr_w1_a": r(3, 1), "lin.lokr_w1_b": r(1, 2), "lin.lokr_w2_a": r(4, 2),
                      "lin.lokr_w2_b": r(2, 4)},
    "oft": {"lin.oft_blocks": r(3, 4, 4)},
    "boft": {"lin.oft_blocks": r(1, 3, 4, 4), "lin.alpha": torch.tensor(0.0)},  # core's BOFT needs an alpha
    "diff and diff_b": {"lin.diff": r(12, 8), "lin.diff_b": r(12)},
    "set": {"norm.set_weight": r(12)},
    "set widening": {"norm.set_weight": r(16)},
}

MISFITS = {
    # another first dimension, as many values: core reshapes it onto the weight with no line
    "lora other rows": ({"lin.lora_up.weight": r(8, 2), "lin.lora_down.weight": r(2, 12)}, [("lin.weight", (8, 12), (12, 8))]),
    "lora other values": ({"lin.lora_up.weight": r(6, 2), "lin.lora_down.weight": r(2, 8)}, [("lin.weight", (6, 8), (12, 8))]),
    "lora other kernel": ({"conv.lora_up.weight": r(6, 2, 1, 1), "conv.lora_down.weight": r(2, 4, 1, 1)},
                          [("conv.weight", (6, 4, 1, 1), (6, 4, 3, 3))]),
    "lora reshape_weight narrower": ({"lin.lora_up.weight": r(12, 2), "lin.lora_down.weight": r(2, 6),
                                      "lin.reshape_weight": torch.tensor([12, 6])}, [("lin.weight", (12, 6), (12, 8))]),
    "lora of the whole fused weight on a slice": ({"q.lora_up.weight": r(24, 2), "q.lora_down.weight": r(2, 8)},
                                                  [(QKV, (24, 8), (8, 8))]),
    "loha": ({"lin.hada_w1_a": r(6, 2), "lin.hada_w1_b": r(2, 8), "lin.hada_w2_a": r(6, 2), "lin.hada_w2_b": r(2, 8)},
             [("lin.weight", (6, 8), (12, 8))]),
    "lokr": ({"lin.lokr_w1": r(2, 2), "lin.lokr_w2": r(4, 4)}, [("lin.weight", (8, 8), (12, 8))]),
    "oft": ({"lin.oft_blocks": r(2, 4, 4)}, [("lin.weight", (2, 4, 4), (12, 8))]),
    "diff": ({"lin.diff": r(8, 12)}, [("lin.weight", (8, 12), (12, 8))]),
    "diff_b": ({"lin.diff_b": r(8)}, [("lin.bias", (8,), (12,))]),
    "set narrower": ({"norm.set_weight": r(8)}, [("norm.weight", (8,), (12,))]),
}


@pytest.fixture
def fit(bcnodes):
    return bcnodes["libs.lora_fit"]


def patches_of(lora):
    import comfy.lora

    return comfy.lora.load_lora(lora, KEY_MAP)


@pytest.mark.parametrize("name", FITS)
def test_a_patch_that_fits_is_no_misfit_and_core_merges_it_without_a_line(fit, caplog, name):
    import comfy.lora
    import comfy.utils

    net = Net()
    patches = patches_of(FITS[name])
    assert patches
    assert fit.misfits(net, patches) == []
    caplog.set_level(logging.INFO)
    for key, patch in patches.items():
        weight_key, offset = (key, None) if isinstance(key, str) else key
        entry = [(1.0, patch, 1.0, offset, None)]
        weight = comfy.utils.get_attr(net, weight_key).detach().clone()
        merged = comfy.lora.calculate_weight(entry, weight.clone(), weight_key)
        assert tuple(merged.shape) == tuple(comfy.lora.calculate_shape(entry, weight, weight_key))
        if merged.shape == weight.shape:
            assert not torch.equal(merged, weight)
    assert not [line for line in caplog.messages if "ERROR" in line or "MISMATCH" in line], caplog.messages


@pytest.mark.parametrize("name", MISFITS)
def test_a_patch_of_another_shape_is_named_with_its_shape_and_the_weights(fit, name):
    lora, expected = MISFITS[name]
    assert fit.misfits(Net(), patches_of(lora)) == expected


def test_core_adds_a_lora_of_another_first_dimension_scrambled_with_no_line(caplog):
    """The silent case the check is for: core's merge reshapes the 8 x 12 difference onto the 12 x 8 weight."""
    import comfy.lora

    caplog.set_level(logging.INFO)
    net = Net()
    (patch,) = patches_of(MISFITS["lora other rows"][0]).values()
    weight = net.lin.weight.detach().clone()
    merged = comfy.lora.calculate_weight([(1.0, patch, 1.0, None, None)], weight.clone(), "lin.weight")
    assert merged.shape == weight.shape and not torch.equal(merged, weight)
    assert caplog.messages == []


def test_a_lokr_in_cp_form_that_fits_is_no_misfit(fit):
    """Core's own merge of a LoKr in CP form fails whatever its shape (ComfyUI 0.47.0: torch.kron of the non-contiguous
    einsum result, an "ERROR lokr ... view size is not compatible" line), so the factors' Kronecker product stands in for
    it: w1 given the kernel's two dimensions, as core gives them."""
    import comfy.lora

    lora = {"conv.lokr_w1": r(2, 2), "conv.lokr_w2_a": r(1, 3), "conv.lokr_w2_b": r(1, 2), "conv.lokr_t2": r(1, 1, 3, 3)}
    w2 = torch.einsum("i j k l, j r, i p -> p r k l", lora["conv.lokr_t2"], lora["conv.lokr_w2_b"], lora["conv.lokr_w2_a"])
    assert torch.kron(lora["conv.lokr_w1"][:, :, None, None], w2.contiguous()).shape == Net().conv.weight.shape
    assert fit.misfits(Net(), comfy.lora.load_lora(lora, KEY_MAP)) == []


def test_a_key_the_model_lacks_and_a_glora_module_are_left_as_they_are(fit):
    lora = {"lin.diff": r(8, 12)}
    patches = {("missing.weight" if k == "lin.weight" else k): v for k, v in patches_of(lora).items()}
    glora = patches_of({"lin.a1.weight": r(2, 8), "lin.a2.weight": r(5, 2), "lin.b1.weight": r(7, 2),
                        "lin.b2.weight": r(2, 3)})
    assert fit.misfits(Net(), {**patches, **glora}) == []
