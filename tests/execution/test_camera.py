"""Camera Look on the real server: image in, image out, cached on the second queue; an instant camera crops the
picture to its print and frames it; a camera that comes over a link and is not in the list stops the node, naming it. The cases
keep the flash and the background blur off, so no depth model is loaded."""

from _prompt import N

LOOK = dict(image=["1", 0], strength=1.0, flash="off", depth_of_field=0.0, seed=3)
IMAGE = N("EmptyImage", width=32, height=24, batch_size=2, color=8355711)


def size_of(node):
    return N("BC_MathExpression", expression="a.width * 1000 + a.height", a=[node, 0])


def test_it_runs_and_is_cached_on_the_second_queue(comfy_server, run_twice):
    first, executed = run_twice({"1": IMAGE, "2": N("BC_CameraLook", camera="phone/iphone14_main", **LOOK),
                                 "3": size_of("2")})
    assert first.outputs["3"]["value"] == [32024]
    assert executed == []


def test_an_instant_camera_adds_its_print_frame(comfy_server):
    result = comfy_server.run({"1": IMAGE, "2": N("BC_CameraLook", camera="instant/polaroid_600", **LOOK),
                               "3": size_of("2")})
    assert result.error is None, result.error
    width, height = divmod(result.outputs["3"]["value"][0], 1000)
    # 32x24 cropped to the print's near-square window, on the 88.5 x 107.5 mm card around it
    assert height > 24 and abs(width / height - 88.5 / 107.5) < 0.03


def test_a_linked_camera_outside_the_list_stops_the_node(comfy_server):
    result = comfy_server.run({"1": IMAGE, "4": N("PrimitiveString", value="phone/nokia_3310"),
                               "5": N("BC_AnySwitch", any_01=["4", 0]),
                               "2": N("BC_CameraLook", camera=["5", 0], **LOOK), "3": size_of("2")})
    assert "phone/nokia_3310" in str(result.error) and "not in its list" in str(result.error)
