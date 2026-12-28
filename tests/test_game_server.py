"""game/server.py input checks. Run from the repo root: python -m pytest tests"""
import json
import os
import tempfile
from pathlib import Path

import pytest

os.environ["VG_WORK"] = tempfile.mkdtemp()  # read when the server module is imported

from fastapi.testclient import TestClient  # noqa: E402

from game import server  # noqa: E402

client = TestClient(server.app)


@pytest.fixture
def clip():
    d = server.WORK / "clip-1"
    d.mkdir(exist_ok=True)
    (d / "analysis.json").write_text(json.dumps(dict(moments=[], width=1280, height=720)), encoding="utf-8")
    (d / "branches.json").write_text(json.dumps([dict(id="pov-1", image="clip-1/x.png", label="cat")]),
                                     encoding="utf-8")
    return "clip-1"


def test_known_clip_is_served(clip):
    assert client.get(f"/api/clips/{clip}").json()["id"] == clip


@pytest.mark.parametrize("cid", ["..", "../outside", r"..\outside", "clip-1/../../outside", "a/b", ".hidden", ""])
def test_clip_id_cannot_leave_the_work_dir(cid, monkeypatch):
    monkeypatch.setattr(server, "deploy_run", lambda *a, **k: pytest.fail("a traversed clip reached the job"))
    outside = server.WORK.parent / "outside"  # a real analysis next to the work dir: reachable only by traversal
    outside.mkdir(exist_ok=True)
    (outside / "analysis.json").write_text(json.dumps(dict(moments=[], width=1280, height=720)), encoding="utf-8")
    (outside / "branches.json").write_text(json.dumps([dict(id="pov-1", image="x.png", label="cat")]),
                                           encoding="utf-8")
    absolute = str(outside)
    for bad in (cid, absolute):
        r = client.post("/api/walk", json=dict(clip=bad, branch="pov-1", actions=["forward"]))
        assert (r.status_code, r.json()["detail"]) == (404, "unknown clip"), bad
        r = client.post("/api/outcome", json=dict(clip=bad, pov="pov-1", outcome="we win"))
        assert (r.status_code, r.json()["detail"]) == (404, "unknown clip"), bad
    assert not (outside / "branches").exists()


def test_backslash_traversal_in_the_url():
    outside = server.WORK.parent / "outside"
    outside.mkdir(exist_ok=True)
    (outside / "analysis.json").write_text("{}", encoding="utf-8")
    assert client.get("/api/clips/..%5Coutside").status_code == 404


def test_upload_over_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD", 1024)
    before = set(server.WORK.iterdir())
    r = client.post("/api/clips", files=dict(file=("big.mp4", b"0" * 4096, "video/mp4")))
    assert r.status_code == 413
    assert set(server.WORK.iterdir()) == before


def test_upload_under_the_cap_still_runs_the_analyzer(monkeypatch):
    def fake_analyze(cmd, **kw):
        out = Path(cmd[cmd.index("--out") + 1])
        assert (out / "source.mp4").read_bytes() == b"0" * 4096
        (out / "analysis.json").write_text('{"moments": []}', encoding="utf-8")
        return type("R", (), dict(returncode=0, stdout="", stderr=""))()

    monkeypatch.setattr(server.subprocess, "run", fake_analyze)
    r = client.post("/api/clips", files=dict(file=("ok.mp4", b"0" * 4096, "video/mp4")))
    assert r.status_code == 200 and r.json()["analysis"] == {"moments": []}


@pytest.mark.parametrize("action", ["up_down_r", "camera", "l", "camera_camera", "forward_camera", "jump",
                                    "none_forward", "camera_l_forward", "forward, back", ""])
def test_nonsense_actions_are_refused(clip, action):
    r = client.post("/api/walk", json=dict(clip=clip, branch="pov-1", actions=[action]))
    assert r.status_code == 400


@pytest.mark.parametrize("action", ["forward", "back", "left", "right", "camera_l", "camera_r", "camera_up",
                                    "camera_down", "none", "forward_left", "forward_camera_r", " Forward "])
def test_real_actions_reach_the_job(clip, action, monkeypatch):
    sent = {}

    def no_deploy(graph, asset_root, out_dir, timeout=0):
        sent.update(graph)
        raise server.HTTPException(502, "no deployment in tests")

    monkeypatch.setattr(server, "deploy_run", no_deploy)
    r = client.post("/api/walk", json=dict(clip=clip, branch="pov-1", actions=[action]))
    assert r.status_code == 502 and action.strip().lower() in json.dumps(sent)
