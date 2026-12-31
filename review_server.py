"""Local video review server for rough-cut results and CapCut comparisons."""

import json
from hashlib import sha256
import math
import re
import subprocess
import threading
import webbrowser
from uuid import uuid4
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from capcut_export import edit_intervals, export_capcut
from capcut_parser import merge_intervals, parse_draft
from clip_evidence import ClipEvidence
from cut_gaps import subtract_intervals
from dataset_builder import resolve_source
from highlight_candidates import intersection, interval_seconds
from review_labels import chosen_ranges, scene_labels, validated_boundary

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "review_ui"
DEFAULT_RESULTS = ROOT / "output" / "rough-cut-chat-surprise-1113-1023-0915"
UPLOADS = ROOT / "output/web-uploads"
MAX_VIDEO_BYTES = 20 * 1024**3
JOB_ROUTE = re.compile(r"/api/jobs/([a-f0-9]{32})")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/review.css": ("review.css", "text/css; charset=utf-8"),
    "/review.js": ("review.js", "text/javascript; charset=utf-8"),
}
BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
PROJECT_ROUTE = re.compile(r"/api/projects/([a-zA-Z0-9_-]+)(?:/(video|decision|export|budget|labels|captions|caption-decision|caption-batch|caption-export|metrics|review-time|captions[.]srt))?")


@dataclass
class ReviewProject:
    id: str
    name: str
    report_path: Path
    video: Path
    decision_path: Path
    duration: float
    items: list
    capcut_available: bool
    analyzed_seconds: float = 0
    review_only: bool = False
    export_available: bool = False

    @property
    def budget_path(self):
        return self.report_path.with_name("budget-input.json")

    def overview(self):
        return {"id": self.id, "name": self.name, "file_name": self.video.name,
                "count": len(self.items), "capcut_available": self.capcut_available,
                "analyzed_seconds": self.analyzed_seconds, "budget_available": not self.review_only and self.budget_path.is_file(),
                "review_only": self.review_only,
                "export_available": self.export_available or self.capcut_available}


def spans_for_review(spans, duration):
    valid = []
    for start, end in spans:
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration + 1e-6:
            raise ValueError("검토 결과에 영상 범위를 벗어난 구간이 있습니다.")
        valid.append([start, min(end, duration)])
    return sorted(valid)


def disagreement_items(report, capcut_kept):
    model = spans_for_review(report["model_kept"], report["duration_seconds"])
    items = []
    evidence = ClipEvidence(report)
    for order, row in enumerate(report["review_candidates"], 1):
        span = spans_for_review([[row["start_seconds"], row["end_seconds"]]], report["duration_seconds"])
        start, end = span[0]
        manual = None if capcut_kept is None else intersection(span, capcut_kept)
        automatic = intersection(span, model)
        items.append({
            "id": f"feedback-{round(start * 1e6)}-{round(end * 1e6)}",
            "group": "priority", "start": start, "end": end, "reasons": [],
            "review_kind": row["kind"], "difference_direction": row["direction"],
            "review_order": order, "score": row["model_score"], "evidence": evidence.between(start,end),
            "capcut_kept": manual, "model_kept": automatic,
            "capcut_kept_seconds": None if manual is None else interval_seconds(manual),
            "model_kept_seconds": interval_seconds(automatic),
        })
    return items


def make_items(report, capcut_kept):
    if report.get("review_only"):
        return disagreement_items(report, capcut_kept)
    duration = report["duration_seconds"]
    high = report.get("high_priority_review", [])
    priority_spans = spans_for_review(((r["start_seconds"], r["end_seconds"]) for r in high), duration)
    review_spans = subtract_intervals(merge_intervals(spans_for_review(
        report.get("review_required_before_exclusion", []), duration)), merge_intervals(priority_spans))
    exclude_spans = spans_for_review(report["exclusion_candidates"], duration)

    items = []
    evidence = ClipEvidence(report)
    for group, spans in (("priority", priority_spans), ("review", review_spans), ("exclude", exclude_spans)):
        for start, end in spans:
            interval = [[start, end]]
            reasons = []
            if group == "priority":
                reasons.extend(sign for row in high
                               if row["start_seconds"] < end and row["end_seconds"] > start
                               for sign in row["signs"])
                reasons.extend(event["evidence"] for row in high
                               if row["start_seconds"] < end and row["end_seconds"] > start
                               for event in row["chat_events"])
            elif group == "review":
                reasons.extend(key for key, ranges in report.get("signals", {}).get("review", {}).items()
                               if intersection(interval, ranges))
            else:
                reasons.extend(key for key in ("style_omitted", "death_wait", "silence", "outside_match", "loss", "cancelled")
                               if intersection(interval, report.get("signals", {}).get(key, [])))
            item = {
                "id": f"{group}-{round(start * 1000000)}-{round(end * 1000000)}",
                "group": group, "start": start, "end": end,
                "reasons": list(dict.fromkeys(reasons)),
                "evidence": evidence.between(start,end) if group != "exclude" else [],
                "capcut_kept": None if capcut_kept is None else intersection(interval, capcut_kept),
                "capcut_kept_seconds": None,
            }
            if item["capcut_kept"] is not None:
                item["capcut_kept_seconds"] = interval_seconds(item["capcut_kept"])
            if group == "priority":
                scores = [row["model_score"] for row in high
                          if row.get("model_score") is not None
                          and row["start_seconds"] < end and row["end_seconds"] > start]
                if scores:
                    item["score"] = max(scores)
            items.append(item)
    if any("score" in item for item in items):
        items.sort(key=lambda item: (item["group"] != "priority", -item.get("score", 0),
                                     item["group"] == "exclude", item["start"]))
    return items


def load_projects(results, decisions_dir=None, *, extra_results=()):
    paths = {}
    for location in (results, *extra_results):
        location = location.expanduser().resolve()
        found = [location] if location.is_file() else sorted(location.rglob("rough-cut.json"))
        paths.update(dict.fromkeys(found))
    if not paths:
        raise ValueError(f"검토할 rough-cut.json을 찾지 못했습니다. {results}")
    projects = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        video = Path(report["video"]).resolve()
        if not video.is_file():
            raise ValueError(f"원본 영상을 찾지 못했습니다. {video}")
        draft = report.get("capcut_comparison", {}).get("draft")
        capcut_kept = None
        if draft and Path(draft).is_file():
            project = parse_draft(Path(draft))
            capcut_kept = merge_intervals(resolve_source(project, str(video))["selected_intervals"])
        slug = re.sub(r"[^A-Za-z0-9_-]", "-", path.parent.name)
        slug = slug if slug and slug not in projects else f"project-{len(projects) + 1}"
        if slug in projects:
            raise ValueError("프로젝트 검토 식별자가 겹칩니다.")
        destination = decisions_dir / f"{slug}.json" if decisions_dir else path.with_name("review-decisions.json")
        projects[slug] = ReviewProject(
            slug, path.parent.name, path, video, destination,
            report["duration_seconds"], make_items(report, capcut_kept), capcut_kept is not None,
            interval_seconds(merge_intervals(spans_for_review(report.get("scope", []), report["duration_seconds"]))),
            review_only=report.get("review_only", False),
            export_available=bool(report.get("export_template")),
        )
    return projects


def timeline_overview(project, decisions):
    if project.review_only:
        return None
    kept = [[left / 1_000_000, right / 1_000_000]
            for left, right in edit_intervals(project.items, decisions, project.duration)]
    duration = interval_seconds(kept)
    return {"kept": kept, "duration_seconds": duration,
            "reduction_percent": round(100 * (project.duration - duration) / project.duration, 3)}


def budget_preview(project, item_id, decisions):
    from flow_budget import prioritize

    item = next((row for row in project.items if row["id"] == item_id and "objective_flow" in row["reasons"]
                 and row["group"] == "priority"), None)
    if item is None or not project.budget_path.is_file():
        raise ValueError("같은 길이로 검토할 교전 후보를 선택하세요.")
    settings = json.loads(project.budget_path.read_text(encoding="utf-8"))
    if Path(settings["video"]).resolve() != project.video:
        raise ValueError("같은 원본의 편집 점수 파일이 필요합니다.")
    prior = timeline_overview(project, decisions)
    manual_keep = []
    manual_cut = []
    for row in project.items:
        kept, removed = chosen_ranges(row, decisions.get(row["id"], {}))
        manual_keep.extend(kept)
        manual_cut.extend(removed)
    new, changes = prioritize(
        prior["kept"], settings["zones"], [item["start"], item["end"]],
        merge_intervals(settings["hard"] + manual_cut),
        merge_intervals(settings["protected"] + manual_keep), settings["scored"], settings["fraction"],
    )
    token = sha256(json.dumps([item_id, prior["kept"], new], separators=(",", ":")).encode()).hexdigest()
    return {"item_id": item_id, "token": token, "duration_seconds": prior["duration_seconds"],
            "changes": changes, "kept": new}


def budget_export_input(project, plan):
    removed = subtract_intervals([[0, project.duration]], plan["kept"])
    items = [{"id": f"budget-{index}", "group": "exclude", "start": left, "end": right}
             for index, (left, right) in enumerate(removed)]
    return replace(project, name=project.name + "-길이유지", items=items)


def read_decisions(project):
    if not project.decision_path.is_file():
        return {}
    saved = json.loads(project.decision_path.read_text(encoding="utf-8"))
    if saved["source_video"] != str(project.video):
        raise ValueError("판정 파일이 다른 원본 영상을 가리킵니다.")
    return saved["decisions"]


def save_decision(project, item_id, choice, adjustment=None):
    item = next((row for row in project.items if row["id"] == item_id), None)
    if item is None or choice not in ("keep", "cut", "boundary", None):
        raise ValueError("알 수 없는 구간 또는 판정입니다.")
    boundary = validated_boundary(item, adjustment, project.duration) if choice == "boundary" else None
    decisions = read_decisions(project)
    if choice is None:
        decisions.pop(item_id, None)
    else:
        decisions[item_id] = {
            "decision": choice, "start_seconds": item["start"], "end_seconds": item["end"],
            "group": item["group"], "reviewed_at": datetime.now(timezone.utc).isoformat(),
        }
        if boundary is not None:
            decisions[item_id]["adjusted_seconds"] = boundary
    path = project.decision_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            json.dump({"source_video": str(project.video), "source_report": str(project.report_path),
                       "decisions": decisions, "training_labels": scene_labels(project, decisions)},
                      output, ensure_ascii=False, indent=2)
            output.write("\n")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return decisions


def select_byte_range(header, size):
    if header is None:
        return 0, size - 1
    match = BYTE_RANGE.fullmatch(header)
    if not match or size <= 0:
        raise ValueError("Invalid Range")
    left, right = match.groups()
    if not left and not right:
        raise ValueError("Invalid Range")
    if not left:
        suffix = int(right)
        if not suffix:
            raise ValueError("Invalid Range")
        return max(0, size - suffix), size - 1
    start = int(left)
    end = min(size - 1, int(right)) if right else size - 1
    if not 0 <= start <= end:
        raise ValueError("Invalid Range")
    return start, end


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, projects):
        super().__init__(address, ReviewHandler)
        self.projects = projects
        self.decision_lock = threading.Lock()
        self.export_lock = threading.Lock()
        self.job_lock = threading.Lock()
        self.jobs = {}

    def start_job(self, kind, owner, work):
        with self.job_lock:
            if any(job["owner"] == owner and job["state"] == "running" for job in self.jobs.values()):
                raise ValueError("이 작업이 이미 진행 중입니다.")
            token = uuid4().hex
            initial = {"owner": owner, "kind": kind, "state": "running", "message": "작업 시작"}
            self.jobs[token] = initial

        def update(**fields):
            with self.job_lock:
                self.jobs[token] = {**self.jobs[token], **fields}

        def run():
            try:
                result = work(lambda message: update(message=message))
                update(state="done", result=result)
            except Exception as error:
                update(state="failed", message=str(error) or "작업 실패")

        threading.Thread(target=run, daemon=True).start()
        return token


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_data(self, status, mime, data, head=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def send_json(self, status, body, head=False):
        self.send_data(status, "application/json; charset=utf-8",
                       json.dumps(body, ensure_ascii=False, allow_nan=False).encode(), head)

    def do_GET(self):
        self.read_request()

    def do_HEAD(self):
        self.read_request(head=True)

    def accepts_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def read_request(self, head=False):
        if not self.accepts_host():
            self.send_json(403, {"error": "로컬 주소에서만 검토 화면을 열 수 있습니다."}, head)
            return
        path = urlsplit(self.path).path
        if path in STATIC:
            name, mime = STATIC[path]
            self.send_data(200, mime, (ASSETS / name).read_bytes(), head)
            return
        if path == "/api/projects":
            with self.server.job_lock:
                projects = list(self.server.projects.values())
            self.send_json(200, [p.overview() for p in projects], head)
            return
        job_id = JOB_ROUTE.fullmatch(path)
        if job_id:
            with self.server.job_lock:
                job = self.server.jobs.get(job_id[1])
            self.send_json(200 if job else 404, job or {"error": "작업을 찾지 못했습니다."}, head)
            return
        match = PROJECT_ROUTE.fullmatch(path)
        project = self.server.projects.get(match[1]) if match else None
        if project is None:
            self.send_json(404, {"error": "경로를 찾지 못했습니다."}, head)
        elif match[2] == "video":
            self.send_video(project.video, head)
        elif match[2] == "captions.srt":
            from web_captions import srt
            try:
                data = srt(project).encode("utf-8-sig")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-subrip")
                self.send_header("Content-Disposition", 'attachment; filename="reviewed-captions.srt"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if not head:
                    self.wfile.write(data)
            except (ValueError, OSError, KeyError) as error:
                self.send_json(400, {"error": str(error)}, head)
        elif match[2] == "metrics":
            from review_metrics import overview
            try:
                with self.server.decision_lock:
                    result = overview(project, read_decisions(project))
                self.send_json(200, result, head)
            except (ValueError, OSError, KeyError) as error:
                self.send_json(400, {"error": str(error)}, head)
        elif match[2] == "labels":
            try:
                self.send_json(200, scene_labels(project, read_decisions(project)), head)
            except (ValueError, OSError, KeyError) as error:
                self.send_json(400, {"error": str(error)}, head)
        elif match[2] == "budget":
            try:
                item_id = parse_qs(urlsplit(self.path).query).get("item", [""])[0]
                self.send_json(200, budget_preview(project, item_id, read_decisions(project)), head)
            except (ValueError, OSError, KeyError) as error:
                self.send_json(400, {"error": str(error)}, head)
        elif not match[2]:
            try:
                decisions = read_decisions(project)
                self.send_json(200, {
                    **project.overview(), "duration": project.duration, "items": project.items,
                    "decisions": decisions, "timeline": timeline_overview(project, decisions), "video_url": f"/api/projects/{project.id}/video",
                }, head)
            except (ValueError, OSError, KeyError) as error:
                self.send_json(500, {"error": str(error)}, head)
        else:
            self.send_json(405, {"error": "이 경로에는 POST를 사용하세요."}, head)

    def send_video(self, path, head):
        if not path.is_file():
            self.send_json(404, {"error": "원본 영상 파일을 찾지 못했습니다."}, head)
            return
        size = path.stat().st_size
        request = self.headers.get("Range")
        try:
            start, end = select_byte_range(request, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        length = end - start + 1
        self.send_response(206 if request else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if request:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        try:
            with path.open("rb") as video:
                video.seek(start)
                while length and (data := video.read(min(length, 256 * 1024))):
                    self.wfile.write(data)
                    length -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if not self.accepts_host():
            self.send_json(403, {"error": "로컬 주소에서만 판정을 저장할 수 있습니다."})
            return
        port = self.server.server_port
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            self.send_json(403, {"error": "로컬 검토 화면에서만 판정을 저장할 수 있습니다."})
            return
        path = urlsplit(self.path).path
        if path == "/api/uploads":
            self.upload()
            return
        match = PROJECT_ROUTE.fullmatch(path)
        project = self.server.projects.get(match[1]) if match and match[2] in (
            "decision", "export", "budget", "captions", "caption-decision", "caption-batch", "caption-export", "review-time") else None
        if project is None:
            self.send_json(404, {"error": "판정 경로를 찾지 못했습니다."})
            return
        if project.review_only and match[2] not in ("decision", "review-time"):
            self.send_json(403, {"error": "학습용 검토 대기열에서는 판정만 저장할 수 있습니다."})
            return
        if match[2] == "export":
            self.export_project(project)
            return
        if match[2] == "budget":
            self.export_budget(project)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = 4 * 1024**2 if match[2] == "caption-batch" else 4096
            if self.headers.get_content_type() != "application/json" or not 0 < size <= limit:
                raise ValueError("잘못된 판정 요청입니다.")
            body = json.loads(self.rfile.read(size))
            if match[2] == "review-time":
                from review_metrics import save_time
                with self.server.decision_lock:
                    result = save_time(project, body["session"], body["mode"], body["seconds"])
                self.send_json(200, result)
                return
            if match[2] == "captions":
                from web_captions import review
                with self.server.decision_lock:
                    decisions = read_decisions(project)
                token = self.server.start_job("captions", project.id,
                                              lambda progress: review(project, decisions, progress))
                self.send_json(202, {"job": token})
                return
            if match[2] == "caption-export":
                from caption_capcut import export_reviewed_captions
                with self.server.export_lock, self.server.decision_lock:
                    result = export_reviewed_captions(project)
                    from main import write_json
                    write_json(project.report_path.with_name("caption-export.json"), result)
                self.send_json(201, result)
                return
            if match[2] == "caption-batch":
                from web_captions import apply_suggestions
                with self.server.decision_lock:
                    outcome = apply_suggestions(project, body["items"])
                self.send_json(200, outcome)
                return
            if match[2] == "caption-decision":
                from web_captions import save_correction, set_caption_excluded
                with self.server.decision_lock:
                    if "excluded" in body:
                        saved = set_caption_excluded(project, body["id"], body["excluded"])
                    else:
                        saved = save_correction(project, body["id"], body["corrected"])
                self.send_json(200, saved)
                return
            with self.server.decision_lock:
                saved = save_decision(project, body["item_id"], body["choice"], body.get("adjustment"))
            self.send_json(200, {"decisions": saved, "timeline": timeline_overview(project, saved)})
        except (ValueError, KeyError, TypeError) as error:
            self.send_json(400, {"error": str(error)})
        except OSError as error:
            self.send_json(500, {"error": str(error)})


    def upload(self):
        from shutil import rmtree
        from web_first_pass import make_plan

        folder = None
        try:
            size = int(self.headers.get("Content-Length", 0))
            name = parse_qs(urlsplit(self.path).query).get("filename", [""])[0]
            if (not 0 < size <= MAX_VIDEO_BYTES or not name or len(name.encode()) > 240
                    or Path(name).name != name or chr(92) in name or any(ord(char)<32 for char in name)
                    or Path(name).suffix.lower() != ".mp4"):
                raise ValueError("20 GiB 이하의 MP4 파일을 선택하세요.")
            folder = UPLOADS / ("upload-" + uuid4().hex[:12])
            media = folder / "source" / name
            media.parent.mkdir(parents=True)
            remaining = size
            with media.open("xb") as output:
                while remaining:
                    block = self.rfile.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError("업로드가 중단됐습니다.")
                    output.write(block)
                    remaining -= len(block)

            def analyze(progress):
                make_plan(media, folder, progress)
                projects = load_projects(folder)
                with self.server.job_lock:
                    self.server.projects.update(projects)
                return {"project": folder.name}

            token = self.server.start_job("upload", "upload", analyze)
            self.send_json(202, {"job": token})
        except (ValueError, OSError) as error:
            if folder:
                rmtree(folder, ignore_errors=True)
            self.send_json(400, {"error": str(error)})


    def export_budget(self, project):
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 4096:
                raise ValueError("잘못된 교체 내보내기 요청입니다.")
            body = json.loads(self.rfile.read(size))
            with self.server.export_lock:
                with self.server.decision_lock:
                    plan = budget_preview(project, body["item_id"], read_decisions(project))
                if body["token"] != plan["token"] or not plan["changes"]:
                    raise ValueError("판정이 변경됐거나 교체할 구간이 없습니다. 다시 미리보세요.")
                result = export_capcut(budget_export_input(project, plan), {})
            self.send_json(201, result)
        except (ValueError, KeyError, TypeError) as error:
            self.send_json(400, {"error": str(error)})
        except (OSError, subprocess.CalledProcessError) as error:
            self.send_json(500, {"error": str(error)})

    def export_project(self, project):
        try:
            if self.headers.get_content_type() != "application/json" or self.headers.get("Content-Length") != "2":
                raise ValueError("잘못된 내보내기 요청입니다.")
            if self.rfile.read(2) != b"{}":
                raise ValueError("잘못된 내보내기 요청입니다.")
            with self.server.export_lock:
                with self.server.decision_lock:
                    decisions = read_decisions(project)
                result = export_capcut(project, decisions)
                from main import write_json
                write_json(project.report_path.with_name("latest-capcut.json"), result)
            self.send_json(201, result)
        except (ValueError, KeyError, TypeError) as error:
            self.send_json(400, {"error": str(error)})
        except subprocess.CalledProcessError:
            self.send_json(500, {"error": "원본 영상에서 캡컷 표지를 만들지 못했습니다."})
        except OSError as error:
            self.send_json(500, {"error": str(error)})


def run_review(args):
    extras = [*args.extra_results]
    if UPLOADS.is_dir():
        extras.append(UPLOADS)
    projects = load_projects(args.results, args.decisions_dir, extra_results=extras)
    with ReviewServer(("127.0.0.1", args.port), projects) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"검토 화면 {url} · 프로젝트 {len(projects)}개", flush=True)
        if args.open_browser:
            threading.Timer(0.4, webbrowser.open, args=(url,)).start()
        server.serve_forever()
