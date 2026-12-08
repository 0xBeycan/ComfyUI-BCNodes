"""The black box (pipelines/process_monitor/blackbox.py) and the settings file: the writer and its
reader (one pass, a damaged line skipped and counted), rotation, crash detection from a log without an
end record, the oom_kill confirmation, the macOS "fell into swap" note, and the Last run report. A run file is named inside the runs folder: a
client's prompt id brings no path, and a link there that leads out is refused.
"""

import json
import os

import pytest

GIB = 1 << 30


@pytest.fixture
def bb(bcnodes):
    return bcnodes["pipelines.process_monitor.blackbox"]


def start(session="old", oom_kills=0, platform="linux", loaded=(), armed=False, container="boot:1"):
    return {"type": "start", "v": 1, "session": session, "prompt_id": "p-1", "workflow_id": "wf", "t": 100.0, "pid": 7,
            "platform": platform, "ram_source": "cgroup v2 at /sys/fs/cgroup", "ram_limit": 2 * GIB, "oom_kills": oom_kills,
            "container": container, "models_loaded": list(loaded), "armed": armed, "threshold": 0.85}


def sample(t, ram, node="5", line="/x/custom_nodes/pack/nodes.py:120 load", **extra):
    return {"type": "sample", "t": t, "ram": ram, "ram_limit": 2 * GIB, "node": node, "class_type": "LoadThing", "line": line, **extra}


def write(bb, path, records, cut_last=False):
    log = bb.RunLog(str(path))
    for r in records:
        log.write(r)
    log.close()
    if cut_last:
        with open(path, "a") as f:
            f.write('{"type":"sample","t":10')  # the kill cut this line


def test_writer_and_reader(bb, tmp_path):
    path = tmp_path / "run.jsonl"
    recs = [start(), sample(100.1, GIB), {"type": "end", "t": 101.0, "status": "success", "seconds": 1.0, "monitor": {}}]
    write(bb, path, recs)
    assert bb.read_records(str(path)) == recs and bb.ended(recs)


def test_the_end_record_is_the_last_line(bb, tmp_path):
    """finish writes the end record and closes under one hold of the lock: a line the other thread
    writes after it is dropped, never written behind the end (the run would read as crashed)."""
    path = tmp_path / "run.jsonl"
    log = bb.RunLog(str(path))
    log.write(start())
    real = log._lock

    class Interleaving:  # the other thread's write arrives the moment the end record's lock is let go
        def __enter__(self):
            return real.__enter__()

        def __exit__(self, *exc):
            real.__exit__(*exc)
            log._lock = real
            log.write(sample(2.0, 1))

    log._lock = Interleaving()
    log.finish({"type": "end", "t": 3.0, "status": "success", "seconds": 1.0, "monitor": {}})
    assert [r["type"] for r in bb.read_records(str(path))] == ["start", "end"]


def test_lines_reach_the_file_before_close(bb, tmp_path):
    """Line-buffered: a record is in the file the moment write() returns (what a SIGKILL leaves)."""
    path = tmp_path / "run.jsonl"
    log = bb.RunLog(str(path))
    log.write(start())
    with open(path) as f:
        assert json.loads(f.read())["type"] == "start"
    log.close()
    log.write(sample(1.0, 1))  # after close: dropped, no error
    assert len(bb.read_records(str(path))) == 1


def test_a_line_cut_by_the_kill_is_dropped_and_a_damaged_line_is_skipped_and_counted(bb, tmp_path):
    """A log is read back after the fact, at the pack's import too (the crash check): a damaged line (a disk error, a
    value that is not a record) is skipped and counted, never raised on, and a byte that is not UTF-8 is read as U+FFFD;
    the last line cut by the kill is expected and not counted."""
    path = tmp_path / "run.jsonl"
    write(bb, path, [start(), sample(100.1, GIB)], cut_last=True)
    log = bb.RunFile(str(path))
    assert [r["type"] for r in log] == ["start", "sample"] and log.bad == 0
    with open(path, "wb") as f:
        f.write(b'{"type":"start"}\nnot json\n7\n{"type":"sample","line":"\xff"}\n{"type":"end"}\n{"type":"sam')
    log = bb.RunFile(str(path))
    assert [r["type"] for r in log] == ["start", "sample", "end"] and log.bad == 2
    assert [r["type"] for r in bb.read_records(str(path))] == ["start", "sample", "end"]


def test_the_crash_check_never_raises_on_a_damaged_log(bb, tmp_path):
    """A first or last line that is JSON but not a record, or an empty file: the file is passed over, not raised on."""
    runs = tmp_path / "runs"
    runs.mkdir()
    write(bb, runs / "20260101-000001-000-p.jsonl", [start(session="old"), sample(100.1, GIB)])  # the crash
    (runs / "20260101-000002-000-q.jsonl").write_text("[1]\n")  # no start record
    (runs / "20260101-000003-000-r.jsonl").write_text("")
    found = bb.latest_crash(str(runs), session="new")
    assert found is not None and os.path.basename(found).startswith("20260101-000001")
    assert bb.start_record(found)["prompt_id"] == "p-1" and bb.start_record(str(runs / "20260101-000002-000-q.jsonl")) is None
    (runs / "20260101-000004-000-s.jsonl").write_text(json.dumps(start(session="old")) + '\n"end"\n')  # a last line that is no record
    assert os.path.basename(bb.latest_crash(str(runs), session="new")).startswith("20260101-000004")


def test_the_reports_read_a_log_in_one_pass(bb):
    """A run log is megabytes: the reports take the records as they are read (a RunFile is iterated once), and give
    what they give from the whole list."""
    crashed = crashed_run(bb, oom_kills=2, platform="darwin", swap=GIB, ram_last=int(1.9 * GIB))
    assert bb.crash_report(iter(crashed), 3, "boot:1", "darwin") == bb.crash_report(crashed, 3, "boot:1", "darwin")
    finished = crashed + [{"type": "end", "t": 104.0, "status": "success", "seconds": 4.0, "monitor": {"total_s": 0.1}}]
    assert bb.run_report(iter(finished)) == bb.run_report(finished)


def test_rotation_keeps_the_newest(bb, tmp_path):
    for i in range(6):
        (tmp_path / f"20260101-00000{i}-000-p{i}.jsonl").write_text("{}\n")
    bb.rotate(str(tmp_path), keep=3, session="now")  # room for the run about to start: 2 kept
    assert sorted(os.listdir(tmp_path)) == ["20260101-000004-000-p4.jsonl", "20260101-000005-000-p5.jsonl"]
    assert bb.run_files(str(tmp_path / "missing")) == []


def test_rotation_keeps_an_earlier_sessions_crash_for_the_whole_session(bb, tmp_path):
    """The crash the Crash tab and the PM button show is never rotated out while this session runs, keep_runs 1
    included; once an earlier session's later run ended, the crash is history and rotates as any run."""
    end = {"type": "end", "t": 1, "status": "success", "seconds": 1, "monitor": {}}
    write(bb, tmp_path / "20260101-000001-000-p.jsonl", [start(session="old"), sample(100.1, GIB)])  # killed
    crash = bb.latest_crash(str(tmp_path), session="now")
    for i in range(2, 5):  # this session's runs, keep_runs 1: each start makes room for itself
        bb.rotate(str(tmp_path), keep=1, session="now")
        write(bb, tmp_path / f"20260101-00000{i}-000-q.jsonl", [start(session="now"), end])
    assert sorted(os.listdir(tmp_path)) == ["20260101-000001-000-p.jsonl", "20260101-000004-000-q.jsonl"]
    assert crash is not None and bb.latest_crash(str(tmp_path), session="now") == crash
    bb.rotate(str(tmp_path), keep=1, session="next")  # the next session: this one's last run ended
    assert os.listdir(tmp_path) == []


def test_run_path_sorts_by_time(bb, tmp_path):
    a = bb.run_path(str(tmp_path), 1_000_000.25, "abcdefgh-1234")
    b = bb.run_path(str(tmp_path), 1_000_000.75, "00000000-1234")
    assert os.path.basename(a).endswith("-250-abcdefgh.jsonl") and sorted([b, a]) == [a, b]


def test_crash_detection_reads_head_and_tail_only(bb, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    long_run = [start()] + [sample(100 + i * 0.1, GIB, line="x" * 200) for i in range(2000)]  # ~0.5 MB
    write(bb, runs / "20260101-000001-000-p.jsonl", long_run, cut_last=True)
    assert bb.latest_crash(str(runs), session="new") is not None
    write(bb, runs / "20260101-000002-000-p.jsonl", long_run + [{"type": "end", "t": 1, "status": "success", "seconds": 1,
                                                                   "monitor": {}}])
    assert bb.latest_crash(str(runs), session="new") is None  # the end record is seen from the tail
    (runs / "20260101-000003-000-q.jsonl").write_text('{"type":"sta')  # killed inside the start line
    assert bb.latest_crash(str(runs), session="new") is None


def test_crash_detected_only_for_another_session_without_end(bb, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    write(bb, runs / "20260101-000001-000-p.jsonl", [start(session="old"), sample(100.1, GIB)])
    found = bb.latest_crash(str(runs), session="new")
    assert found is not None and bb.read_records(found)[0]["prompt_id"] == "p-1"
    assert bb.latest_crash(str(runs), session="old") is None  # this process's own running run
    # a newer run that ended: the crash is history
    write(bb, runs / "20260101-000002-000-q.jsonl", [start(session="new"), {"type": "end", "t": 1, "status": "success",
                                                                            "seconds": 1, "monitor": {}}])
    assert bb.latest_crash(str(runs), session="newer") is None
    assert bb.start_record(bb.latest_finished(str(runs)))["session"] == "new"


def test_a_crash_stays_visible_for_the_whole_next_session(bb, tmp_path):
    """The crash of an earlier process stays shown while this session runs prompts, finished or running;
    a finished run of an earlier session after it makes it history."""
    runs = tmp_path / "runs"
    runs.mkdir()
    end = {"type": "end", "t": 1, "status": "success", "seconds": 1, "monitor": {}}
    write(bb, runs / "20260101-000001-000-p.jsonl", [start(session="old"), sample(100.1, GIB)])
    write(bb, runs / "20260101-000002-000-q.jsonl", [start(session="now"), end])
    write(bb, runs / "20260101-000003-000-r.jsonl", [start(session="now"), sample(100.1, GIB)])  # running
    found = bb.latest_crash(str(runs), session="now")
    assert found is not None and os.path.basename(found).startswith("20260101-000001")
    assert bb.latest_crash(str(runs), session="later") is not None  # this session's running run, seen from the next
    write(bb, runs / "20260101-000000-000-o.jsonl", [start(session="older"), end])  # older than the crash: no change
    assert bb.latest_crash(str(runs), session="now") == found


def crashed_run(bb, oom_kills=0, platform="linux", swap=None, container="boot:1", ram_last=None):
    recs = [start(oom_kills=oom_kills, platform=platform, container=container)]
    recs.append({"type": "node", "t": 100.5, "node": "5", "display": "5", "class_type": "LoadThing", "ram": 300 << 20,
                 "cache": 0, "inputs": []})
    for i in range(30):
        extra = {} if swap is None else {"swap": swap + i * (100 << 20)}
        recs.append(sample(101.0 + i * 0.1, (400 << 20) + i * (50 << 20), **extra))
    recs.append({"type": "snapshot", "t": 103.5, "ram": int(1.75 * GIB), "ram_limit": 2 * GIB, "threshold": 0.85, "node": "5",
                 "class_type": "LoadThing", "line": "/x/custom_nodes/pack/nodes.py:120 load",
                 "census": {"groups": [{"count": 3, "shape": [609, 1280, 720, 3], "dtype": "float32", "device": "cpu",
                                        "bytes_each": 6735052800, "bytes": 3 * 6735052800}], "small_bytes": 0,
                                        "by_device": {"cpu": 3 * 6735052800}},
                 "stack": ["  File x, line 1\n"], "seconds": 0.4, "stopped": False})
    if ram_last is not None:
        recs.append(sample(103.6, ram_last))
    return recs


def test_crash_report_names_node_line_tensors_and_confirms_the_oom_kill(bb):
    r = bb.crash_report(crashed_run(bb, oom_kills=2), oom_kills_now=3, container_now="boot:1", platform="linux")
    assert r["cause"]["kind"] == "oom_kill" and "2 to 3" in r["cause"]["text"]
    assert (r["node"], r["class_type"], r["line"]) == ("5", "LoadThing", "/x/custom_nodes/pack/nodes.py:120 load")
    assert r["node_start"]["ram"] == 300 << 20 and r["cache"] == 0
    assert r["snapshot"]["census"]["groups"][0]["count"] == 3
    assert r["ran_s"] == pytest.approx(3.5) and r["curve"][0] == [1.0, 400 << 20]
    assert r["growth_per_s"] == pytest.approx(500 << 20, rel=1e-6)  # 50 MiB per 100 ms sample


@pytest.mark.parametrize("before,now,kind", [(1, 1, "not_oom"), (5, 0, "unknown"), (None, 1, "unknown"), (1, None, "unknown")])
def test_crash_cause_without_a_confirmed_oom_kill(bb, before, now, kind):
    assert bb.crash_report(crashed_run(bb, oom_kills=before), now, "boot:1", "linux")["cause"]["kind"] == kind


def test_a_recreated_container_neither_confirms_nor_rules_out(bb):
    """A container recreated after an OOM kill starts its oom_kill counter again at 0, equal to the run's
    start: the counter is compared only within the cgroup the run started in."""
    r = bb.crash_report(crashed_run(bb, oom_kills=0), 0, "boot:2", "linux")
    assert r["cause"]["kind"] == "recreated" and "cannot confirm or rule out" in r["cause"]["text"]
    assert "at the limit" not in r["cause"]["text"]  # the last sample was at 1.8 of 2 GiB
    r = bb.crash_report(crashed_run(bb, oom_kills=0, ram_last=int(1.97 * GIB)), 0, "boot:2", "linux")
    assert r["cause"]["kind"] == "recreated"
    assert "RAM was at the limit at the last sample (2.0 of 2.0 GiB): an OOM kill is likely" in r["cause"]["text"]
    # an older log without the identity: equal at 0 is never "not an OOM kill"
    r = bb.crash_report(crashed_run(bb, oom_kills=0, container=None), 0, "boot:1", "linux")
    assert r["cause"]["kind"] == "unknown" and "no container identity" in r["cause"]["text"]
    assert bb.crash_report(crashed_run(bb, oom_kills=0, container=None), 1, "boot:1", "linux")["cause"]["kind"] == "oom_kill"


def test_macos_says_fell_into_swap(bb):
    r = bb.crash_report(crashed_run(bb, platform="darwin", swap=GIB), None, None, "darwin")
    assert r["cause"]["kind"] == "no_oom_kill"
    assert r["swap"]["text"].startswith("fell into swap") and r["swap"]["node"] == "5"
    assert bb.crash_report(crashed_run(bb, platform="darwin", swap=None), None, None, "darwin")["swap"] is None


def test_run_report(bb):
    recs = [start(loaded=[{"name": "WanModel", "bytes": 10 * GIB}], armed=True), sample(100.1, GIB, vram=3 * GIB, vram_device=9 * GIB),
            sample(100.2, int(1.5 * GIB), vram=4 * GIB, vram_device=8 * GIB),
            {"type": "cached", "t": 100.12, "nodes": [{"node": "4", "class_type": "W", "output_bytes": 8},
                                                      {"node": "6", "class_type": "Y", "output_bytes": 9}]},
            {"type": "node", "t": 100.15, "node": "5", "display": "5", "class_type": "X", "ram": GIB, "cache": 0, "inputs": []},
            {"type": "node_end", "t": 100.3, "node": "5", "display": "5", "class_type": "X", "state": "executed", "seconds": 0.15},
            {"type": "node_end", "t": 100.31, "node": "6", "display": "6", "class_type": "Y", "state": "cached"},
            {"type": "end", "t": 102.0, "status": "success", "seconds": 2.0,
             "monitor": {"hook_s": 0.001, "sampler_s": 0.002, "snapshot_s": 0.0, "total_s": 0.003}}]
    r = bb.run_report(recs)
    assert r["status"] == "success" and r["armed"] and r["overhead_pct"] == pytest.approx(0.15)
    assert r["ram_peak"] == int(1.5 * GIB) and r["vram_peak"] == 4 * GIB and r["vram_device_peak"] == 9 * GIB
    # node 4 never ran (in the cache at the start), node 6 was staged and found cached: one row each
    assert [(n["node"], n["state"]) for n in r["nodes"]] == [("4", "cached"), ("5", "executed"), ("6", "cached")]
    assert r["profile"].startswith("repeat run: 1 model(s)") and "WanModel" in r["profile"]
    # the last node runs until the run ends
    assert r["timeline"] == [{"node": "5", "display": "5", "class_type": "X", "ram": GIB, "cache": 0, "at": 0.15, "seconds": 1.85}]
    assert bb.run_report([start(), recs[-1]])["profile"].startswith("first run")
    assert bb.run_report([start(), recs[-1]])["vram_device_peak"] is None
    # torch's peak over the run (the end record) where the device keeps one: above every 100 ms sample
    assert bb.run_report(recs[:-1] + [dict(recs[-1], vram_peak=5 * GIB)])["vram_peak"] == 5 * GIB


def test_run_report_timeline_seconds(bb):
    node = lambda t, n: {"type": "node", "t": t, "node": n, "display": n, "class_type": "X", "ram": GIB, "cache": 0, "inputs": []}
    end = {"type": "end", "t": 110.0, "status": "success", "seconds": 10.0, "monitor": {}}
    r = bb.run_report([start(), node(100.5, "1"), node(101.0, "2"), node(106.0, "3"), end])
    # each node until the next one starts
    assert [(t["node"], t["at"], t["seconds"]) for t in r["timeline"]] == [("1", 0.5, 0.5), ("2", 1.0, 5.0), ("3", 6.0, 4.0)]
    # a run cut off before its end record: the last node's time is unknown, never a guess
    assert bb.run_report([start(), node(100.5, "1"), node(101.0, "2")])["timeline"][-1]["seconds"] is None


def test_settings_validate_load_and_save(bcnodes, tmp_path):
    st = bcnodes["pipelines.process_monitor.settings"]
    s = st.load(str(tmp_path / "none.json"))
    # no file: the defaults, the monitor on
    assert (s.enabled, s.black_box, s.threshold, s.stop_at_threshold, s.keep_runs) == (True, True, 0.85, False, 20)
    s = st.apply(s, {"threshold": "0.9", "keep_runs": 5, "enabled": False})
    path = str(tmp_path / "pm" / "settings.json")
    st.save(path, s)
    assert st.load(path) == s
    for bad, match in (({"threshold": 1.5}, "between 0.5 and 0.99"), ({"keep_runs": "x"}, "must be a number"),
                       ({"enabled": "yes"}, "true or false"), ({"colour": 1}, "unknown monitor setting")):
        with pytest.raises(ValueError, match=match):
            st.apply(s, bad)


@pytest.mark.parametrize("prompt_id", ["../../x", "/../../.", "..\\..\\x", "a/b"])
def test_a_client_prompt_id_names_a_file_inside_the_runs_folder(bb, tmp_path, prompt_id):
    """ComfyUI takes a prompt_id from the client's request: only its letters, digits, `-` and `_` reach the name."""
    path = bb.run_path(str(tmp_path), 0.0, prompt_id)
    assert os.path.dirname(path) == str(tmp_path) and os.path.basename(path).endswith(".jsonl")
    assert "/" not in os.path.basename(path) and "\\" not in os.path.basename(path) and ".." not in os.path.basename(path)


def test_a_run_file_that_is_a_link_out_of_the_runs_folder_is_refused(bb, tmp_path):
    runs, elsewhere = tmp_path / "runs", tmp_path / "elsewhere"
    runs.mkdir()
    elsewhere.mkdir()
    path = bb.run_path(str(runs), 0.0, "p-1")
    os.symlink(elsewhere / "planted.jsonl", path)
    with pytest.raises(ValueError, match="^Process Monitor: the run file .* is a link that leads out of its folder "):
        bb.run_path(str(runs), 0.0, "p-1")
    assert os.listdir(elsewhere) == []
