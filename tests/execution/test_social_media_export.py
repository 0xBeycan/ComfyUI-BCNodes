"""Social Media Export on the real server: an output node that writes under output/; the input passes through and the
report names every file."""

from _prompt import N


def test_social_media_export_writes_passes_the_input_through_reports_and_is_cached(comfy_server, run_twice):
    required = comfy_server.get("/object_info/BC_SocialMediaExport")["BC_SocialMediaExport"]["input"]["required"]
    platforms = {name: name == "instagram_feed" for name, spec in required.items()
                 if spec[0] == "BOOLEAN" and name != "allow_upscale"}
    first, executed = run_twice({
        "1": N("EmptyImage", width=160, height=90, batch_size=1, color=8355711),
        "2": N("BC_SocialMediaExport", images=["1", 0], resize_mode="crop", quality=90, allow_upscale=False,
               filename_prefix="social/export", **platforms),
        "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
        "4": N("PreviewAny", source=["2", 1]),
    })
    written = comfy_server.base / "output" / "social" / "export_instagram_feed_00001_.jpg"
    # writes the derivative, passes the input through, reports
    assert written.is_file() and first.outputs["3"]["value"] == [160] and "instagram_feed" in first.outputs["4"]["text"][0]
    # cached on the second queue
    assert executed == []
