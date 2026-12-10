import json
import threading
import urllib.error
import urllib.request

import pytest

from app.studio.server import build_server
from tests.studio.conftest import make_storyboard, png_bytes, to_bytes, wait_idle


@pytest.fixture
def api(service):
    server = build_server(service, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    class Client:
        base = f"http://127.0.0.1:{port}"

        def call(self, method, path, body=None, headers=None, raw=None, ctype="application/json"):
            data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
            request = urllib.request.Request(self.base + path, data=data, method=method)
            if data is not None:
                request.add_header("Content-Type", ctype)
            for key, value in (headers or {}).items():
                request.add_header(key, value)
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read()
                    return response.status, response.headers, payload
            except urllib.error.HTTPError as error:
                return error.code, error.headers, error.read()

        def json(self, *args, **kwargs):
            status, headers, payload = self.call(*args, **kwargs)
            return status, json.loads(payload) if payload else None

    client = Client()
    client.service = service
    yield client
    server.shutdown()
    server.server_close()


def test_full_workflow_over_http(api):
    status, project = api.json("POST", "/api/projects", {"name": "HTTP demo"})
    assert status == 201
    pid = project["project_id"]
    status, report = api.json("POST", "/api/storyboards/validate", raw=b"{bad", ctype="application/json")
    assert status == 200 and report["valid"] is False

    status, uploaded = api.json("POST", f"/api/projects/{pid}/storyboard?filename=s.json",
                                raw=to_bytes(make_storyboard("ancient_rome")))
    assert status == 201 and len(uploaded["project"]["clips"]) == 2
    clips = uploaded["project"]["clips"]
    c1, c2 = clips[0]["clip_id"], clips[1]["clip_id"]
    status, _ = api.json("POST", f"/api/projects/{pid}/clips/{c1}/backend", {"mode": "manual", "backend_id": "runway"})
    assert status == 200
    status, _ = api.json("POST", f"/api/projects/{pid}/clips/{c2}/backend", {"mode": "manual", "backend_id": "runway"})
    status, _, _ = api.call("PUT", f"/api/projects/{pid}/clips/{c1}/reference?filename=a.png",
                            raw=png_bytes(), ctype="image/png")
    assert status == 200

    status, error = api.json("POST", f"/api/projects/{pid}/clips/{c2}/generate", {})
    assert status == 409 and error["error"]["code"] == "generation_not_allowed"

    status, started = api.json("POST", f"/api/projects/{pid}/clips/{c1}/generate", {"request_id": "r1"})
    assert status == 202
    wait_idle(api.service, pid)
    status, view = api.json("GET", f"/api/projects/{pid}")
    gen = view["clips"][0]["generations"][0]
    assert gen["status"] == "completed" and gen["video_url"]

    status, headers, body = api.call("GET", gen["video_url"], headers={"Range": "bytes=0-99"})
    assert status == 206 and len(body) == 100 and headers["Content-Range"].startswith("bytes 0-99/")
    status, headers, body = api.call("GET", gen["video_url"])
    assert status == 200 and headers["Content-Type"] == "video/mp4" and body[4:8] == b"ftyp"

    status, approved = api.json("POST", f"/api/projects/{pid}/clips/{c1}/generations/{gen['generation_id']}/approve", {})
    assert status == 200 and approved["project"]["clips"][0]["status"] == "approved"
    status, _ = api.json("POST", f"/api/projects/{pid}/clips/{c2}/generate", {"request_id": "r2"})
    assert status == 202
    wait_idle(api.service, pid)
    view = api.json("GET", f"/api/projects/{pid}")[1]
    api.json("POST", f"/api/projects/{pid}/clips/{c2}/generations/{view['clips'][1]['generations'][0]['generation_id']}/approve", {})
    status, _ = api.json("POST", f"/api/projects/{pid}/compile", {"request_id": "comp_aaaaaaaaaa"})
    assert status == 202
    wait_idle(api.service, pid)
    view = api.json("GET", f"/api/projects/{pid}")[1]
    final = view["compile"]["latest"]
    assert final["status"] == "completed" and final["video_url"]
    assert api.call("GET", final["video_url"])[0] == 200


def test_security_controls(api):
    pid = api.json("POST", "/api/projects", {"name": "sec"})[1]["project_id"]
    # host header / origin checks
    assert api.call("GET", "/api/health", headers={"Host": "evil.example"})[0] == 403
    assert api.call("POST", "/api/projects", {"name": "x"}, headers={"Origin": "http://evil.example"})[0] == 403
    # content type and JSON structure
    status, _, _ = api.call("POST", "/api/projects", raw=b'{"name": "x"}', ctype="text/plain")
    assert status == 415
    assert api.json("POST", "/api/projects", raw=b"[1]")[0] == 400
    # id validation / traversal
    assert api.json("GET", "/api/projects/..%2F..%2Fetc")[0] in {400, 404}
    assert api.json("GET", "/api/projects/proj_zzzzzzzzzz")[0] == 404
    assert api.call("GET", "/static/../../app/studio/service.py")[0] == 404
    assert api.call("GET", "/static/tests/anything.js")[0] == 404
    # upload limits
    status, error = api.json("POST", f"/api/projects/{pid}/storyboard", raw=b" " * (6 * 1024 * 1024))
    assert status == 413
    status, _, _ = api.call("PUT", f"/api/projects/{pid}/clips/clip_00000000/reference",
                            raw=b"not an image", ctype="image/png")
    assert status in {400, 404, 422}
    # unknown routes and structured errors
    status, error = api.json("GET", "/api/nope")
    assert status == 404 and error["error"]["code"] == "not_found"
    # no secrets in any payload
    health = api.call("GET", "/api/health")[2].decode()
    assert "secret" not in health.lower() and "api_key" not in health.lower()


def test_project_payloads_contain_no_absolute_paths_or_secrets(api, tmp_path):
    pid = api.json("POST", "/api/projects", {"name": "leak"})[1]["project_id"]
    api.json("POST", f"/api/projects/{pid}/storyboard", raw=to_bytes(make_storyboard("bakery")))
    text = api.call("GET", f"/api/projects/{pid}")[2].decode()
    assert str(tmp_path) not in text and "C:\\\\" not in text
    for needle in ("RUNWAYML_API_SECRET", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        assert needle not in text


def test_events_stream_delivers_updates(api):
    request = urllib.request.Request(api.base + "/api/events")
    with urllib.request.urlopen(request, timeout=10) as stream:
        api.json("POST", "/api/projects", {"name": "evt"})
        seen = ""
        while "project_created" not in seen:
            seen += stream.readline().decode()
        assert "event: project_created" in seen


def test_ignored_request_body_does_not_corrupt_keep_alive_connection(api):
    """Endpoints that ignore their body (reopen, unapprove, ...) must not leave
    it on the socket, where it would be parsed as part of the next request."""
    import http.client

    from tests.studio.conftest import new_studio

    studio = new_studio(api.service, "bakery")
    clip_id = studio.clip(0)["clip_id"]
    host, port = api.base.replace("http://", "").split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=30)
    try:
        connection.request(
            "POST",
            f"/api/projects/{studio.pid}/clips/{clip_id}/dismiss-flags",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        first = connection.getresponse()
        first.read()
        assert first.status == 200
        connection.request("GET", "/api/health")
        second = connection.getresponse()
        assert second.status == 200 and json.loads(second.read())["status"] == "ok"
    finally:
        connection.close()
