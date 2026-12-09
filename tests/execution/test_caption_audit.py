"""Caption Audit on the real server: an output node over a folder; the card lands in temp/ and comes back through "ui";
the folder's fingerprint keeps it cached until a caption changes. The node reads only under ComfyUI's own folders
and the roots BC_CAPTION_ROOTS names when the server starts: the dataset sits in the server's input folder. A relative
folder is read under the server's base directory, not the folder the server runs from (ComfyUI's own, as a container
runs it with --base-directory elsewhere)."""

from _prompt import N


def test_caption_audit_finds_the_critical_phrase_is_cached_and_reruns_on_an_edit(comfy_server, run_twice):
    dataset = comfy_server.base / "input" / "caption_audit_set"
    dataset.mkdir()
    for i, text in enumerate(["sks1 woman, red scarf, studio", "sks1 woman, red scarf, beach",
                              "sks1 woman, red scarf, street"]):
        (dataset / f"{i}.txt").write_text(text)
    prompt = {"1": N("BC_CaptionAudit", directory=str(dataset), trigger="sks1", class_words="woman", fuse="",
                     critical_threshold=0.85, warn_threshold=0.6, info_threshold=0.35, ngram_max=3, no_stopwords=False,
                     recursive=False, table_rows=8),
              "2": N("PreviewAny", source=["1", 3])}
    first, executed = run_twice(prompt)
    # runs, card in temp/, 'red scarf' critical
    assert first.outputs["1"]["images"][0]["type"] == "temp" and first.outputs["2"]["text"] == ["1"]
    # untouched folder is cached on the second queue
    assert executed == []
    # editing a caption re-runs and clears the finding
    (dataset / "0.txt").write_text("sks1 woman, studio")
    edited = comfy_server.run(prompt)
    assert edited.error is None, edited.error
    assert edited.outputs["2"]["text"] == ["0"]


def test_a_relative_folder_is_read_under_the_servers_base_directory(comfy_server):
    """input/<set> is the set in the base directory's input folder: audited, nothing critical (an error card would give
    critical 1)."""
    dataset = comfy_server.base / "input" / "caption_audit_relative"
    dataset.mkdir()
    for i, text in enumerate(["sks1 woman, studio", "sks1 woman, beach", "sks1 woman, street"]):
        (dataset / f"{i}.txt").write_text(text)
    result = comfy_server.run({
        "1": N("BC_CaptionAudit", directory="input/caption_audit_relative", trigger="sks1", class_words="woman", fuse="",
               critical_threshold=0.85, warn_threshold=0.6, info_threshold=0.35, ngram_max=3, no_stopwords=False,
               recursive=False, table_rows=8),
        "2": N("PreviewAny", source=["1", 3])})
    assert result.error is None, result.error
    assert result.outputs["2"]["text"] == ["0"]
