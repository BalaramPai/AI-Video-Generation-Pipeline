"""Drive a running studio server through the production workflow over HTTP.

Used for end-to-end verification:
    python -m scripts.studio_e2e --url http://127.0.0.1:8765 --project proj_x --clips 2 3
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request


def call(base: str, method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        return json.loads(error.read())


def wait_for(base: str, pid: str, index: int, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        view = call(base, "GET", f"/api/projects/{pid}")
        generation = view["clips"][index]["generations"][-1]
        if generation["status"] not in {"queued", "running"}:
            return generation
        time.sleep(5)
    raise TimeoutError("generation did not finish")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--project", required=True)
    parser.add_argument("--clips", type=int, nargs="+", required=True, help="1-based clip numbers")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    pid = args.project
    for number in args.clips:
        index = number - 1
        view = call(args.url, "GET", f"/api/projects/{pid}")
        clip = view["clips"][index]
        reply = call(args.url, "POST", f"/api/projects/{pid}/clips/{clip['clip_id']}/generate",
                     {"request_id": f"e2e{number}{int(time.time())}"})
        if "error" in reply:
            print(f"clip {number}: generate refused -> {reply['error']['code']}: {reply['error']['message']}")
            continue
        generation = wait_for(args.url, pid, index)
        print(f"clip {number}: {generation['status']} via {generation['provider_label']} "
              f"frames={(generation['media'] or {}).get('frame_count')} error={generation['error']}")
        if generation["status"] == "completed":
            call(args.url, "POST",
                 f"/api/projects/{pid}/clips/{clip['clip_id']}/generations/{generation['generation_id']}/approve",
                 {"note": "approved by e2e script after completion"})
    if args.compile:
        reply = call(args.url, "POST", f"/api/projects/{pid}/compile", {})
        if "error" in reply:
            print("compile refused:", reply["error"]["message"])
            return
        while True:
            view = call(args.url, "GET", f"/api/projects/{pid}")
            latest = view["compile"]["latest"]
            if latest and latest["status"] not in {"queued", "running"}:
                print("compile:", latest["status"], json.dumps(latest.get("report", {}).get("validation", {}).get("passed")),
                      latest.get("error"))
                print(json.dumps((latest.get("report") or {}).get("media"), indent=1))
                return
            time.sleep(2)


if __name__ == "__main__":
    main()
