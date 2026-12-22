"""Batch Gallery (nodes/image_comparer.py) on its own: which images `selected` names, in which order, the picks of
another batch dropped, and the texts and numbers it refuses. The run on the server: tests/execution/test_image_nodes.py."""
import pytest
import torch


@pytest.fixture
def pick(bcnodes, comfy_runtime):
    def pick(images, selected, preselected=""):
        out = bcnodes["image_comparer"].BatchGallery().pick(images, selected, preselected)
        return out["ui"], out["result"][0]
    return pick


@pytest.fixture
def images():
    return torch.arange(5.0).view(5, 1, 1, 1).expand(5, 8, 8, 3) / 10


def test_the_picked_images_go_on_in_their_order(pick, images):
    ui, out = pick(images, "4, 1,4")
    assert torch.equal(out, images[[3, 0]])
    assert len(ui["gallery"]) == 5


def test_nothing_picked_blocks_what_follows_without_an_error(pick, images):
    from comfy_execution.graph import ExecutionBlocker

    for batch in (images, images[:0]):
        _, out = pick(batch, "")
        assert isinstance(out, ExecutionBlocker) and out.message is None


def test_picks_count_only_on_their_own_batch(pick, images):
    from comfy_execution.graph import ExecutionBlocker

    batch = pick(images, "")[0]["batch"][0]
    assert torch.equal(pick(images.clone(), f"2 @{batch}")[1], images[[1]])
    assert torch.equal(pick(images.half(), "2")[1], images[[1]].half())
    assert isinstance(pick(images + .01, f"2 @{batch}")[1], ExecutionBlocker)
    assert isinstance(pick(images[:2], f"5 @{batch}")[1], ExecutionBlocker)


def test_the_preselected_go_on_until_others_are_picked(pick, images):
    ui, out = pick(images, "", "2, 5")
    assert torch.equal(out, images[[1, 4]]) and ui["preselected"] == ["2, 5"]
    assert torch.equal(pick(images, "3", "2, 5")[1], images[[2]])
    assert torch.equal(pick(images, "1 @0000", "2, 5")[1], images[[1, 4]])      # picked on another batch


@pytest.mark.parametrize("selected, message", [("0", "image 0"), ("6", "1 to 5"), ("first", "selected is 'first'")])
def test_what_it_refuses(pick, images, selected, message):
    with pytest.raises(ValueError, match=message):
        pick(images, selected)
