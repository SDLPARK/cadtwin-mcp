"""Record the review page's Play all as an mp4."""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import trimesh

from cadtwin.jsonio import read_json, sha256_file, write_json
from cadtwin.provenance import provenance
from cadtwin.rigid import review
from cadtwin.rigid.build import geometry_cache
from cadtwin.rigid.select import Index

from .grouping import resolve_grouping

VIDEO_JS = Path(__file__).with_name("review_video.js")
VIDEO_CSS = """
#v-title,#v-caption,#v-foot,#v-credits{{display:none}}
body.video{{background:#f3f5f8;overflow:hidden}}
body.video header,body.video #toolbar,body.video #side,body.video #caption{{display:none}}
body.video main{{display:block;padding:0}}
body.video #view{{position:fixed;inset:0;height:100vh;min-height:0;border:0;border-radius:0;
background:#f3f5f8}}
body.video #v-title{{display:block;position:absolute;left:56px;top:44px;font-size:34px;font-weight:700;
color:#1d2330}}
body.video #v-title small{{display:block;font-size:22px;font-weight:500;color:#5b6474;margin-top:6px}}
body.video #v-caption{{display:block;position:absolute;left:56px;bottom:96px;font-size:30px;font-weight:600;
color:#2b6cb0;background:rgba(255,255,255,.85);padding:8px 16px;border-radius:8px}}
body.video #v-caption:empty{{display:none}}
body.video #v-foot{{display:block;position:absolute;left:56px;right:56px;bottom:36px;font-size:19px;
color:#5b6474}}
body.video #v-credits{{position:absolute;inset:0;background:#f3f5f8;padding:120px 160px;font-size:28px;
line-height:1.6;color:#1d2330}}
body.video #v-credits h2{{font-size:40px;margin:0 0 28px}}
body.video #label{{font-size:22px;padding:4px 12px}}
"""


def _video_page() -> str:
    page = review.PAGE
    for old, new in (("</style>", VIDEO_CSS.lstrip("\n") + "</style>"),
                     ('<div id="label"></div></div>',
                      '<div id="label"></div><div id="v-title"></div><div id="v-caption"></div>\n'
                      '<div id="v-foot"></div><div id="v-credits"></div></div>'),
                     ('<script src="viewer.js"></script>',
                      '<script src="review_video.js"></script>\n<script src="viewer.js"></script>')):
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    return page


def _corners(box: dict) -> np.ndarray:
    low, high = np.asarray(box["min"], float), np.asarray(box["max"], float)
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                     for z in (low[2], high[2])])


def _inventory_of(package: Path, report: dict) -> tuple[Path, dict]:
    record = report["provenance"]["inputs"].get("inventory") or {}
    inventory_path = Path(record.get("path") or "")
    if not inventory_path.is_file() or sha256_file(inventory_path) != record.get("sha256"):
        raise ValueError(f"the package's inventory is missing or changed: {inventory_path}")
    return inventory_path, read_json(inventory_path)


def _name_matcher(inventory: dict, patterns: list[str]):
    occurrences = {o["occurrence_id"]: o for o in inventory["occurrences"]}
    parts = {p["part_id"]: p for p in inventory["parts"]}
    wanted = [p.lower() for p in patterns]

    def matches(occurrence: dict) -> bool:
        names = (occurrence.get("name") or "", (parts.get(occurrence["part_id"]) or {}).get("name") or "")
        return any(fnmatch.fnmatchcase(n.lower(), p) for n in names for p in wanted)

    def outermost(leaf: str) -> str | None:
        found, current = None, leaf
        while current:
            if matches(occurrences[current]):
                found = current
            current = occurrences[current]["parent_id"]
        return found

    return outermost


def match_counts(package: Path, report: dict, patterns: list[str]) -> dict:
    _, inventory = _inventory_of(package, report)
    leaves = [o["occurrence_id"] for o in inventory["occurrences"] if not o["is_assembly"]]
    return {pattern: sum(1 for leaf in leaves if _name_matcher(inventory, [pattern])(leaf))
            for pattern in patterns}


def simplified_visuals(package: Path, report: dict, patterns: list[str]) -> tuple[dict, list[dict]]:
    inventory_path, inventory = _inventory_of(package, report)
    plan = resolve_grouping(read_json(package / "grouping.json"), Index(inventory))
    for name, body in report["bodies"].items():
        found = len(plan.bodies[name].leaves) if name in plan.bodies else 0
        if found != body["leaves"]:
            raise ValueError(f"body {name}: grouping.json gives {found} leaves, the report {body['leaves']}")
    occurrences = {o["occurrence_id"]: o for o in inventory["occurrences"]}
    parts = {p["part_id"]: p for p in inventory["parts"]}
    outermost = _name_matcher(inventory, patterns)
    up = np.asarray(report["up_axis"]["rotation"], float)

    def world(occurrence_id: str) -> np.ndarray:
        return up @ np.asarray(occurrences[occurrence_id]["world_matrix"], float)

    cache = geometry_cache(inventory_path, report.get("tessellation"))
    visuals, replaced = {}, []
    try:
        for name, body in plan.bodies.items():
            meshes, groups = [], {}
            for leaf in body.leaves:
                group = outermost(leaf)
                if group is not None:
                    groups.setdefault(group, []).append(leaf)
                    continue
                geom = cache.part(parts[occurrences[leaf]["part_id"]])
                if geom.mesh is not None:
                    mesh = geom.mesh.copy()
                    mesh.apply_transform(world(leaf))
                    meshes.append(mesh)
            for group, leaves in groups.items():
                inverse = np.linalg.inv(world(group))
                boxes = [(leaf, parts[occurrences[leaf]["part_id"]].get("bbox_local_m")) for leaf in leaves]
                corners = [trimesh.transform_points(trimesh.transform_points(_corners(box), world(leaf)),
                                                    inverse) for leaf, box in boxes if box]
                if not corners:
                    continue
                points = np.vstack(corners)
                low, high = points.min(0), points.max(0)
                shape = trimesh.creation.box(extents=np.maximum(high - low, 1e-6))
                shape.apply_translation((low + high) / 2)
                shape.apply_transform(world(group))
                meshes.append(shape)
                path, current = [], group
                while current:
                    path.append(occurrences[current].get("name") or "?")
                    current = occurrences[current]["parent_id"]
                replaced.append({"body": name, "occurrence": "/".join(reversed(path)), "leaves": len(leaves),
                                 "shape": "box", "size_mm": [round(float(v) * 1000, 1) for v in high - low]})
            if meshes:
                merged = trimesh.util.concatenate(meshes)
                visuals[name] = (np.asarray(merged.vertices, float), np.asarray(merged.faces, np.int64))
    finally:
        cache.close()
    return visuals, replaced


def render_video_page(package_dir: Path, out_dir: Path, simplify: list[str] | None = None,
                      credits: list[str] | None = None, title: str | None = None) -> str:
    package = Path(package_dir)
    report = read_json(package / "report.json")
    visuals, replaced = simplified_visuals(package, report, simplify) if simplify else (None, [])
    data = review.review_data(package, report, visuals, show_collisions=not simplify)
    data.update(simplified=replaced, simplify_patterns=list(simplify or []), credits=list(credits or []),
                title=title)
    return review.write_page(Path(out_dir), data, _video_page(), (VIDEO_JS,))


CHROME_PATHS = (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def find_chrome(path: str | None = None) -> str:
    for candidate in (path, os.environ.get("CADTWIN_CHROME"), *CHROME_PATHS, shutil.which("chrome"),
                      shutil.which("google-chrome"), shutil.which("chromium")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Chrome or Edge not found; set CADTWIN_CHROME")


def find_ffmpeg(path: str | None = None) -> str:
    for candidate in (path, os.environ.get("CADTWIN_FFMPEG"), shutil.which("ffmpeg")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise FileNotFoundError("ffmpeg not found; put it on the PATH, set CADTWIN_FFMPEG or install "
                                "imageio-ffmpeg") from exc


class _DevTools:
    def __init__(self, url: str):
        from websockets.sync.client import connect

        self.socket = connect(url, max_size=None, open_timeout=30)
        self.next_id = 0

    def call(self, method: str, params: dict | None = None, timeout: float = 120) -> dict:
        self.next_id += 1
        ident = self.next_id
        self.socket.send(json.dumps({"id": ident, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while True:
            message = json.loads(self.socket.recv(timeout=max(deadline - time.monotonic(), 0.01)))
            if message.get("id") == ident:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})

    def evaluate(self, expression: str, timeout: float = 120):
        result = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True,
                                                 "returnByValue": True}, timeout)
        if "exceptionDetails" in result:
            raise RuntimeError(f"page error: {result['exceptionDetails'].get('text')} "
                               f"{result['exceptionDetails'].get('exception', {}).get('description', '')}")
        return result.get("result", {}).get("value")

    def close(self) -> None:
        self.socket.close()


def _start_chrome(chrome: str, profile: Path, width: int, height: int) -> tuple[subprocess.Popen, int]:
    args = [chrome, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
            f"--window-size={width},{height}", "--hide-scrollbars", "--mute-audio", "--no-first-run",
            "--no-default-browser-check", "--disable-extensions", "--ignore-gpu-blocklist",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "about:blank"]
    process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port_file = profile / "DevToolsActivePort"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if port_file.is_file() and port_file.read_text().strip():
            return process, int(port_file.read_text().split()[0])
        if process.poll() is not None:
            raise RuntimeError(f"Chrome exited with code {process.returncode}")
        time.sleep(0.2)
    process.kill()
    raise RuntimeError("Chrome did not open its DevTools port within 30 s")


def record(package_dir: Path, out: Path, *, simplify: list[str] | None = None,
           credits: list[str] | None = None, title: str | None = None, parts: list[dict] | None = None,
           fps: int = 30, width: int = 1920, height: int = 1080, chrome: str | None = None,
           ffmpeg: str | None = None, detachables: str = "extract") -> dict:
    out = Path(out)
    if detachables not in ("extract", "mark"):
        raise ValueError(f"detachables must be extract or mark: {detachables}")
    parts = list(parts or [])
    for decision in parts:
        if decision.get("action") not in ("simplify", "keep") or not decision.get("pattern"):
            raise ValueError(f"a part decision needs a pattern and action simplify or keep: {decision}")
    simplify = list(simplify or []) + [d["pattern"] for d in parts if d["action"] == "simplify"]
    counts = match_counts(Path(package_dir), read_json(Path(package_dir) / "report.json"),
                          [d["pattern"] for d in parts]) if parts else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    chrome, ffmpeg = find_chrome(chrome), find_ffmpeg(ffmpeg)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cadtwin_video_") as temporary:
        temporary = Path(temporary)
        page = Path(render_video_page(package_dir, temporary / "page", simplify, credits, title))
        data_text = (page.parent / "review_data.js").read_text(encoding="utf-8")
        data = json.loads(data_text[data_text.index("{"):data_text.rindex("}") + 1])
        (temporary / "profile").mkdir()
        process, port = _start_chrome(chrome, temporary / "profile", width, height)
        encoder, tools = None, None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=30) as response:
                target = next(t for t in json.loads(response.read()) if t.get("type") == "page")
            tools = _DevTools(target["webSocketDebuggerUrl"])
            tools.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": height,
                                                              "deviceScaleFactor": 1, "mobile": False})
            tools.call("Page.navigate", {"url": page.as_uri() + f"?video=1&detachables={detachables}"})
            deadline, duration = time.monotonic() + 120, None
            while time.monotonic() < deadline and not duration:
                duration = tools.evaluate("window.cadtwinVideo ? window.cadtwinVideo.duration : null")
                if not duration:
                    if tools.evaluate("!!document.querySelector('#view p')"):
                        raise RuntimeError("the page has no WebGL in this browser")
                    time.sleep(0.25)
            if not duration:
                raise RuntimeError("the review page did not become ready within 120 s")
            frames = int(round(duration * fps))
            fit = tools.evaluate("window.cadtwinVideo.fit")
            encoder = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f",
                                        "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "-",
                                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt",
                                        "yuv420p", "-movflags", "+faststart", str(out)],
                                       stdin=subprocess.PIPE)
            for frame in range(frames):
                tools.evaluate(f"window.cadtwinVideo.renderAt({frame / fps:.6f})")
                shot = tools.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
                encoder.stdin.write(base64.b64decode(shot["data"]))
            encoder.stdin.close()
            if encoder.wait(timeout=600) != 0:
                raise RuntimeError(f"ffmpeg exited with code {encoder.returncode}")
            version = tools.call("Browser.getVersion")
        finally:
            if encoder and encoder.poll() is None:
                encoder.kill()
            if tools:
                with contextlib.suppress(Exception):
                    tools.call("Browser.close", timeout=10)
                tools.close()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)
    ffmpeg_version = subprocess.run([ffmpeg, "-hide_banner", "-version"], capture_output=True,
                                    text=True).stdout.splitlines()[0]
    summary = {"schema": "cadtwin_review_video.v1", "video": out.name, "package": data["package"],
               "title": title, "detachables": detachables, "fps": fps, "width": width, "height": height,
               "frames": frames,
               "seconds": round(frames / fps, 3), "record_seconds": round(time.monotonic() - started, 1),
               "simplify_patterns": data["simplify_patterns"], "simplified": data["simplified"],
               "part_decisions": [dict(d, leaves_matched=counts.get(d["pattern"])) for d in parts],
               "credits": data["credits"], "camera_fit": fit, "browser": version.get("product"),
               "ffmpeg": ffmpeg_version, "kinematic_preview": True,
               "provenance": provenance({"package_report": Path(package_dir) / "report.json"})}
    write_json(out.with_suffix(".json"), summary)
    return summary
