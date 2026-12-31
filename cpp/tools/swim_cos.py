"""游泳六路分析 COS 助手：录制自动上传 + Light 包一键在线更新。

两个子命令组：
  upload watch/list   监控 local_data/sessions/ 下已完结录制，幂等防覆盖上传到
                      national-swimming-raw-1306404449/swimlane-topdown/
  update describe/check/download/publish/verify
                      管理 test-1306404449/haotian/project/swim_6cam_update/
                      下的 Light 更新包（核对依赖指纹 + SHA-256）

凭证来源（零明文入库，直接复用本机 lidar_projects 权限）：
  1) 环境变量 SWIM_COS_SECRET_ID / SWIM_COS_SECRET_KEY
  2) 构建时打包进 exe 的本地混淆模块 swim_cos_deployment（来自 lidar_projects）
  3) 开发机源码直跑时，自动从本机 lidar_projects 的 _deployment.py 载入
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import ipaddress
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile

try:
    from qcloud_cos import CosConfig, CosS3Client
    from qcloud_cos.cos_exception import CosServiceError
except ImportError:  # 允许无 COS SDK 的纯单元测试环境导入脱敏/暂存逻辑
    CosConfig = None  # type: ignore
    CosS3Client = object  # type: ignore

    class CosServiceError(Exception):  # type: ignore
        pass

# ── COS 业务常量 ─────────────────────────────────────────────────────────────
UPLOAD_BUCKET = "national-swimming-raw-1306404449"
UPLOAD_REGION = "ap-beijing"
UPLOAD_PREFIX = "swimlane-topdown/"

UPDATE_BUCKET = "test-1306404449"
UPDATE_REGION = "ap-beijing"
UPDATE_PREFIX = "haotian/project/swim_6cam_update/"

LOGS_BUCKET = "test-1306404449"
LOGS_REGION = "ap-beijing"
LOGS_PREFIX = "haotian/project/swim_6cam_logs/"

UPDATE_SCHEMA = "swim-light-update-release-v1"
RELEASE_NAME = re.compile(r"swim_analyse_light_(\d{8}_\d{6}_\d{3})\.zip\Z", re.ASCII)
SESSION_ID = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9]{3}\Z", re.ASCII)
RUN_ID_RE = re.compile(r"run-([0-9]{8})T[0-9]{9}Z-([0-9]+)-[a-f0-9]{16,32}\Z", re.ASCII)
DEVICE_ID_RE = re.compile(r"[a-f0-9]{32}\Z", re.ASCII)
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
LOG_SOURCE_RE = re.compile(
    r"(?:run\.json|launcher\.log|cos-upload\.log|[0-9]{2}-server\.(?:stdout|stderr)\.log)\Z",
    re.ASCII,
)
LOG_PART_RE = re.compile(r"([^/]+)/([0-9]{16})-([0-9a-f]{64})\.json\Z", re.ASCII)
LOG_CHUNK_BYTES = 256 * 1024
BEIJING_TZ = timezone(timedelta(hours=8))

# 严格隐私/凭证脱敏规则（仿 lidar_projects/apps/cos_common/field_logs.py）：
# 绝不将密钥、Token、邮箱、本地绝对路径、公网 IP 或用户目录上传到云端。
_LOG_SECRET_RE = re.compile(
    r"(?i)(?:secret|token|password|passphrase|passwd|passcode|pwd|cookie|authorization|bearer|"
    r"signature|q-(?:sign|ak)|api[-_ ]?key|access[-_ ]?key|credential|private[-_ ]?key|"
    r"session[-_ ]?key|AKID[a-z0-9]+|[\w.+-]+@[\w.-]+|"
    r"密钥|密码|口令|凭据|令牌|签名|browser[-_ ]?profile|user-data-dir)"
)
_LOG_RTSP_RE = re.compile(r"\b(rtsp|rtsps|rtmp|srt)://(?:[^/\s@]+@)?([^/\s:]+)(?::\d+)?(?:/[^\s，。,；;]*)?", re.I)
_LOG_WIN_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|\\\\)[^\s\"'，。()（）<>|]+")
_LOG_UNIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.:/-])/(?:mnt|home|Users|tmp|var|etc)/[^\s\"'，。()（）]+")
_LOG_IP_RE = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
_LOG_FPS_PROGRESS_RE = re.compile(r"^\[\d+s\]\s+\d+\s+帧\s+[0-9.]+\s+fps\b")
_LOG_TRT_PROGRESS_RE = re.compile(r"^\[TRT\]\s+(?:构建中\b|\|\s+)")
DESCRIPTOR_SUFFIX = ".release.json"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
ALLOWED_SESSION_FILES = ("video.mp4", "analysis.jsonl", "summary.json", "session.json")

LOG = logging.getLogger("swim-cos")


def _decode_xor(values) -> str:
    return "".join(chr(byte ^ ((173 + idx * 17) & 255)) for idx, byte in enumerate(values))


def load_credentials() -> tuple[str, str]:
    """加载 COS 凭证：环境变量优先，其次打包内嵌模块，其次直接复用本机 lidar_projects。"""
    sid = os.environ.get("SWIM_COS_SECRET_ID", "").strip()
    sk = os.environ.get("SWIM_COS_SECRET_KEY", "").strip()
    if bool(sid) != bool(sk):
        raise ValueError("SWIM_COS_SECRET_ID 与 SWIM_COS_SECRET_KEY 必须同时设置")
    if sid:
        return sid, sk

    # 打包进 swim_cos.exe 的本地部署模块（由 build_cos.py 从 lidar_projects 复用生成）
    try:
        import swim_cos_deployment as dep  # type: ignore
        return _decode_xor(dep._ID), _decode_xor(dep._KEY)
    except ModuleNotFoundError:
        pass

    # 开发机源码直跑时，自动定位同级 lidar_projects 的本地混淆凭证
    candidates = []
    if os.environ.get("SWIM_LIDAR_REPO"):
        candidates.append(Path(os.environ["SWIM_LIDAR_REPO"]))
    here = Path(__file__).resolve()
    for anc in here.parents:
        candidates.append(anc / "Lidar" / "lidar_projects")
        candidates.append(anc / "lidar_projects")
    for repo in candidates:
        dep_file = repo / "apps" / "cos_common" / "_deployment.py"
        if dep_file.is_file():
            spec = importlib.util.spec_from_file_location("_lidar_dep", dep_file)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return _decode_xor(mod._ID), _decode_xor(mod._KEY)

    raise RuntimeError("未找到本地 COS 凭证（请先在 lidar_projects 刷新凭证或设置 SWIM_COS_SECRET_ID/KEY）")


def safe_error(err: Exception) -> str:
    """脱敏报错：绝不把可能带签名 URL 的 SDK 原始异常打到日志或终端。"""
    if isinstance(err, CosServiceError):
        return f"COS HTTP {err.get_status_code()} / {err.get_error_code()}"
    if isinstance(err, (ValueError, FileNotFoundError, RuntimeError, InterruptedError)):
        return str(err)
    return type(err).__name__


def sha256_file(path: Path, stop: threading.Event | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError("cancelled")
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".tmp-", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)


class ImmutableClient(CosS3Client):
    """带取消检查与分块防覆盖保护的 COS 客户端（与 lidar_projects 同口径）。"""

    def send_request(self, *args, **kwargs):
        stop = getattr(self, "stop_event", None)
        if stop is not None and stop.is_set():
            raise InterruptedError("COS operation cancelled")
        return super().send_request(*args, **kwargs)

    def complete_multipart_upload(self, *args, **kwargs):
        kwargs.setdefault("Metadata", {})["x-cos-forbid-overwrite"] = "true"
        return super().complete_multipart_upload(*args, **kwargs)


class CosStore:
    def __init__(self, bucket: str, region: str, prefix: str, stop: threading.Event | None = None):
        if CosConfig is None:
            raise RuntimeError("当前 Python 环境缺少 qcloud-cos-python-sdk-v5 依赖")
        sid, sk = load_credentials()
        self.bucket = bucket
        self.region = region
        self.prefix = prefix if prefix.endswith("/") else prefix + "/"
        proxy = os.environ.get("SWIM_COS_PROXY", "")
        logging.getLogger("qcloud_cos").setLevel(logging.CRITICAL)
        cfg = CosConfig(Region=region, SecretId=sid, SecretKey=sk, Scheme="https",
                        Timeout=30, Proxies={"http": proxy, "https": proxy})
        self.client = ImmutableClient(cfg, retry=2)
        self.client.stop_event = stop

    def key(self, rel: str) -> str:
        rel = rel.lstrip("/")
        if ".." in Path(rel).parts:
            raise ValueError(f"illegal relative key: {rel}")
        return self.prefix + rel

    def head(self, rel: str) -> dict | None:
        try:
            return self.client.head_object(Bucket=self.bucket, Key=self.key(rel))
        except CosServiceError as e:
            if e.get_status_code() == 404:
                return None
            raise

    def get_json(self, rel: str) -> dict | None:
        h = self.head(rel)
        if h is None:
            return None
        if int(h.get("Content-Length", 0)) > MAX_JSON_BYTES:
            raise ValueError("COS JSON exceeds limit")
        resp = self.client.get_object(Bucket=self.bucket, Key=self.key(rel))
        with closing(resp["Body"].get_raw_stream()) as s:
            raw = s.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("COS JSON exceeds limit")
        return json.loads(raw.decode("utf-8"))

    def put_json(self, rel: str, obj: dict, *, forbid_overwrite: bool = True) -> None:
        body = json_bytes(obj)
        existing = self.get_json(rel)
        if existing is not None:
            if existing == obj:
                return
            if forbid_overwrite:
                raise RuntimeError(f"COS 清单冲突，保留已有对象: {rel}")
        meta = {"x-cos-forbid-overwrite": "true"} if forbid_overwrite else {}
        try:
            self.client.put_object(Bucket=self.bucket, Key=self.key(rel), Body=body,
                                   ContentType="application/json", EnableMD5=True, Metadata=meta)
        except CosServiceError as e:
            if e.get_status_code() == 409 and self.get_json(rel) == obj:
                return
            raise
        if self.get_json(rel) != obj:
            raise RuntimeError(f"COS 清单回读校验失败: {rel}")

    def upload_file(self, rel: str, path: Path, digest_hex: str) -> None:
        size = path.stat().st_size
        h = self.head(rel)
        if h is not None:
            if int(h.get("Content-Length", -1)) == size and h.get("x-cos-meta-sha256") == digest_hex:
                return
            raise RuntimeError(f"COS 对象已存在且内容不同，拒绝覆盖: {rel}")
        try:
            self.client.upload_file(
                Bucket=self.bucket, Key=self.key(rel), LocalFilePath=str(path),
                PartSize=8, MAXThread=4, EnableMD5=True,
                Metadata={"x-cos-meta-sha256": digest_hex, "x-cos-forbid-overwrite": "true"},
            )
        except CosServiceError as e:
            if e.get_status_code() != 409:
                raise
        h2 = self.head(rel)
        if (h2 is None or int(h2.get("Content-Length", -1)) != size
                or h2.get("x-cos-meta-sha256") != digest_hex):
            raise RuntimeError(f"COS 上传后校验失败: {rel}")

    def download_verified(self, rel: str, dst: Path, expected_size: int, expected_sha: str,
                          progress_cb=None) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == expected_size and sha256_file(dst) == expected_sha:
            if progress_cb:
                progress_cb(expected_size, expected_size)
            return
        with tempfile.TemporaryDirectory(prefix=".cos-dl-", dir=dst.parent) as td:
            part = Path(td) / "payload"
            resp = self.client.get_object(Bucket=self.bucket, Key=self.key(rel))
            with closing(resp["Body"].get_raw_stream()) as src, part.open("wb") as out:
                h = hashlib.sha256()
                got = 0
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    if got > expected_size:
                        raise ValueError("下载长度超出预期")
                    if progress_cb:
                        progress_cb(got, expected_size)
            if got != expected_size or h.hexdigest() != expected_sha:
                raise ValueError("下载文件长度或 SHA-256 校验失败")
            os.replace(part, dst)

    def list_keys(self, sub_prefix: str = "", delimiter: str = "/"):
        pref = self.prefix + sub_prefix.lstrip("/")
        marker = ""
        while True:
            page = self.client.list_objects(Bucket=self.bucket, Prefix=pref,
                                            Delimiter=delimiter, Marker=marker, MaxKeys=1000)
            for item in page.get("Contents", []):
                yield ("obj", item["Key"][len(self.prefix):])
            for cp in page.get("CommonPrefixes", []):
                yield ("dir", cp["Prefix"][len(self.prefix):])
            if str(page.get("IsTruncated", "false")).lower() != "true":
                return
            marker = page.get("NextMarker") or (
                page.get("Contents", [{}])[-1].get("Key", "")
                if page.get("Contents") else ""
            )
            if not marker:
                return


# ── 单实例锁与父进程监控 ─────────────────────────────────────────────────────
class RootLock:
    def __init__(self, directory: Path, name: str):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / name
        self.fp = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.fp.seek(0)
                msvcrt.locking(self.fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fp.close()
            raise RuntimeError(f"已有另一个上传实例在运行: {self.path}") from None

    def close(self):
        try:
            if os.name == "nt":
                import msvcrt
                self.fp.seek(0)
                msvcrt.locking(self.fp.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self.fp.close()


def start_parent_monitor(parent_pid: int, stop: threading.Event) -> threading.Thread:
    def _alive(pid: int) -> bool:
        if os.name == "nt":
            import ctypes
            SYNCHRONIZE = 0x00100000
            h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if not h:
                return False
            try:
                WAIT_TIMEOUT = 0x00000102
                return ctypes.windll.kernel32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _run():
        while not stop.is_set():
            if not _alive(parent_pid):
                LOG.info("event=parent_exited parent_pid=%d", parent_pid)
                stop.set()
                return
            stop.wait(1.0)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ── 1. 录制会话自动上传 ──────────────────────────────────────────────────────
def _receipt_path(data_root: Path, sid: str) -> Path:
    return data_root / ".cos-receipts" / f"{sid}.json"


def _session_already_uploaded(data_root: Path, sid: str, session_sha: str, dest: dict) -> bool:
    rp = _receipt_path(data_root, sid)
    if not rp.is_file():
        return False
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
        return (rec.get("version") == 1 and rec.get("session_id") == sid
                and rec.get("destination") == dest and rec.get("session_sha256") == session_sha)
    except (OSError, ValueError):
        return False


def _discover_sessions(data_root: Path, dest: dict) -> list[tuple[str, Path, dict, str]]:
    sess_root = data_root / "sessions"
    if not sess_root.is_dir():
        return []
    pending = []
    for child in sorted(sess_root.iterdir()):
        if not child.is_dir() or not SESSION_ID.fullmatch(child.name):
            continue
        sf = child / "session.json"
        if not sf.is_file():
            continue
        try:
            meta = json.loads(sf.read_text(encoding="utf-8"))
            if meta.get("sport") != "swimming" or meta.get("terminal") is not True or meta.get("state") != "complete":
                continue
            ssha = sha256_file(sf)
            if _session_already_uploaded(data_root, child.name, ssha, dest):
                continue
            pending.append((child.name, child, meta, ssha))
        except (OSError, ValueError) as e:
            LOG.warning("event=session_skip sid=%s error=%s", child.name, safe_error(e))
    return pending


def upload_session(store: CosStore, data_root: Path, sid: str, unit: Path,
                   meta: dict, session_sha: str, stop: threading.Event) -> dict:
    files = []
    for name in ALLOWED_SESSION_FILES:
        p = unit / name
        if not p.is_file():
            if name in ("video.mp4", "analysis.jsonl", "session.json"):
                raise FileNotFoundError(f"会话缺少必需文件: {name}")
            continue
        files.append((name, p, p.stat().st_size, sha256_file(p, stop)))

    prefix = f"sessions/{sid}/"
    for name, p, _sz, digest_hex in files:
        store.upload_file(prefix + "files/" + name, p, digest_hex)

    manifest = {
        "version": 1,
        "sport": "swimming",
        "id": sid,
        "state": "complete",
        "started_epoch_ms": meta.get("started_epoch_ms", 0),
        "ended_epoch_ms": meta.get("ended_epoch_ms", 0),
        "frames": meta.get("frames", 0),
        "files": [{"path": name, "size": sz, "sha256": dig} for name, _, sz, dig in files],
    }
    for link_key in ("run_id", "segment_index", "prev_session_id", "next_session_id",
                     "is_final_segment", "run_frame_offset", "first_src_frame", "last_src_frame"):
        if link_key in meta:
            manifest[link_key] = meta[link_key]
    store.put_json(prefix + "recording.json", manifest, forbid_overwrite=True)

    receipt = {
        "version": 1,
        "session_id": sid,
        "session_sha256": session_sha,
        "destination": {"bucket": store.bucket, "region": store.region, "prefix": store.prefix},
        "uploaded_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "files": len(files),
    }
    write_atomic(_receipt_path(data_root, sid), json_bytes(receipt))
    return manifest


def cmd_upload(args, stop: threading.Event) -> int:
    dest = {"bucket": args.bucket, "region": args.region,
            "prefix": args.prefix if args.prefix.endswith("/") else args.prefix + "/"}
    if args.subcmd == "list":
        store = CosStore(dest["bucket"], dest["region"], dest["prefix"], stop)
        for kind, rel in store.list_keys("sessions/", delimiter="/"):
            if kind != "dir":
                continue
            sid = rel.rstrip("/").split("/")[-1]
            if not SESSION_ID.fullmatch(sid):
                continue
            m = store.get_json(f"sessions/{sid}/recording.json")
            if m:
                print(json.dumps({"id": sid, "frames": m.get("frames"), "files": len(m.get("files", [])),
                                  "bytes": sum(f.get("size", 0) for f in m.get("files", []))}, ensure_ascii=False))
        return 0

    data_root = Path(args.data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    lock = RootLock(data_root, ".swim-cos.lock")
    log_path = data_root / ".swim-cos.log"
    handler = RotatingFileHandler(log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handler)
    if args.once:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("[COS] %(message)s"))
        LOG.addHandler(sh)

    monitor = start_parent_monitor(args.parent_pid, stop) if args.parent_pid else None
    store: CosStore | None = None
    status_path = data_root / ".cos-status.json"
    uploaded_total = 0
    consec_errors = 0
    last_error = ""

    def _write_status(alive: bool, pending_cnt: int) -> None:
        try:
            write_atomic(status_path, json_bytes({
                "alive": alive,
                "pid": os.getpid(),
                "ts_ms": int(time.time() * 1000),
                "pending": pending_cnt,
                "uploaded": uploaded_total,
                "consecutive_errors": consec_errors,
                "last_error": last_error,
            }))
        except Exception:
            pass

    try:
        LOG.info("event=watcher_started data_root=%s bucket=%s prefix=%s",
                 data_root, dest["bucket"], dest["prefix"])
        _write_status(True, 0)
        while not stop.is_set():
            failed = False
            pending_cnt = 0
            try:
                pending = _discover_sessions(data_root, dest)
                pending_cnt = len(pending)
                if pending:
                    if store is None:
                        store = CosStore(dest["bucket"], dest["region"], dest["prefix"], stop)
                    for idx, (sid, unit, meta, ssha) in enumerate(pending):
                        if stop.is_set():
                            break
                        LOG.info("event=upload_start sid=%s", sid)
                        try:
                            m = upload_session(store, data_root, sid, unit, meta, ssha, stop)
                            total_mb = sum(f["size"] for f in m["files"]) / 1e6
                            uploaded_total += 1
                            consec_errors = 0
                            last_error = ""
                            pending_cnt = max(0, len(pending) - idx - 1)
                            _write_status(True, pending_cnt)
                            LOG.info("event=upload_done sid=%s files=%d mb=%.1f", sid, len(m["files"]), total_mb)
                        except Exception as e:
                            if not stop.is_set():
                                failed = True
                                consec_errors += 1
                                last_error = safe_error(e)
                                store = None  # 重建连接池，防陈旧 TLS/Socket 粘死
                                LOG.error("event=upload_failed sid=%s error=%s", sid, last_error)
                                break
                else:
                    if consec_errors > 0:
                        consec_errors = 0
                        last_error = ""
            except Exception as e:
                if not stop.is_set():
                    failed = True
                    consec_errors += 1
                    last_error = safe_error(e)
                    store = None
                    LOG.error("event=cos_loop_failed error=%s", last_error)

            _write_status(True, pending_cnt)
            if args.once:
                return 1 if failed else 0
            # 连续异常时指数退避（基础轮询 -> 2x -> 4x，封顶 120s），恢复即刻回原间隔
            wait_sec = float(args.poll_seconds)
            if consec_errors > 0:
                wait_sec = min(120.0, max(wait_sec, 5.0) * (2 ** min(consec_errors - 1, 4)))
            stop.wait(wait_sec)
        return 0
    finally:
        stop.set()
        _write_status(False, 0)
        if monitor is not None:
            monitor.join(timeout=2.0)
        LOG.info("event=watcher_stopped")
        LOG.removeHandler(handler)
        handler.close()
        lock.close()


# ── 2. Light 包一键在线更新 ──────────────────────────────────────────────────
def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp requires timezone")
    return dt.astimezone(timezone.utc)


def describe_light_zip(archive_path: Path) -> dict:
    p = archive_path.resolve()
    if not RELEASE_NAME.fullmatch(p.name):
        raise ValueError(f"Light 包文件名不符合规范: {p.name}")
    size = p.stat().st_size
    if not 0 < size <= MAX_ARCHIVE_BYTES:
        raise ValueError("Light ZIP 大小异常")
    with zipfile.ZipFile(p) as zf:
        if "light-package.json" not in zf.namelist():
            raise ValueError("Light ZIP 缺少 light-package.json")
        manifest = json.loads(zf.read("light-package.json").decode("utf-8-sig"))
    if manifest.get("mode") != "light" or not isinstance(manifest.get("requires"), dict):
        raise ValueError("light-package.json 格式无效")
    deps_sha = manifest["requires"].get("sha256", "")
    if not SHA256_RE.fullmatch(deps_sha):
        raise ValueError("light-package.json 缺少合法依赖指纹")
    _parse_utc(manifest["packaged_utc"])
    return {
        "schema": UPDATE_SCHEMA,
        "name": p.name,
        "sport": manifest.get("sport", "swimming"),
        "kind": manifest.get("kind", "live"),
        "packaged_utc": manifest["packaged_utc"],
        "dependencies_sha256": deps_sha,
        "size": size,
        "sha256": sha256_file(p),
    }


def _check_updates(store: CosStore, installed_utc: str, deps_sha: str) -> dict:
    cur_t = _parse_utc(installed_utc)
    candidates = []
    for kind, rel in store.list_keys("", delimiter="/"):
        if kind != "obj" or not rel.endswith(DESCRIPTOR_SUFFIX):
            continue
        name = rel[:-len(DESCRIPTOR_SUFFIX)]
        if not RELEASE_NAME.fullmatch(name):
            continue
        try:
            desc = store.get_json(rel)
            if (not isinstance(desc, dict) or desc.get("schema") != UPDATE_SCHEMA
                    or desc.get("name") != name or not SHA256_RE.fullmatch(desc.get("sha256", ""))
                    or not SHA256_RE.fullmatch(desc.get("dependencies_sha256", ""))):
                continue
            ts = _parse_utc(desc["packaged_utc"])
            compat = desc["dependencies_sha256"] == deps_sha
            if compat or ts > cur_t:
                candidates.append((compat, ts, name, desc))
        except Exception:
            continue

    result: dict = {"status": "no_release"}
    for compat, ts, _name, desc in sorted(candidates, key=lambda x: x[:3], reverse=True):
        h = store.head(desc["name"])
        if h is None or int(h.get("Content-Length", -1)) != desc["size"]:
            continue
        identity = {k: desc[k] for k in ("name", "packaged_utc", "size", "sha256")}
        if not compat:
            result["requires_full"] = identity
            break
        if ts > cur_t:
            return {"status": "available", "release": identity}
        if result["status"] == "no_release":
            result = {"status": "current", "release": identity}
    return result


# ── 3. 独立隔离的软件更新窗口（仿 lidar_projects/tools/light_update）──────────
UPDATE_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <title>泳池六路分析 — 软件更新</title>
  <style>
    :root { color-scheme: dark; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 18px;
      background: #14171c; color: #d7dce6; font-size: 14px; line-height: 1.55; }
    main { width: min(100%, 480px); border: 1px solid #343c4d; border-radius: 8px;
      background: #1b1f27; padding: 24px; }
    h1 { font-size: 20px; margin: 0 0 16px; }
    p { margin: 10px 0; overflow-wrap: anywhere; }
    #update-state { font-size: 15px; font-weight: 650; }
    #update-state[data-result="failed"], #update-error { color: #ff8a8a; }
    #update-state[data-result="restart_failed"] { color: #ffcd77; }
    #update-state[data-result="completed"], #update-state[data-result="restarted"],
    #update-state[data-result="current"] { color: #66df89; }
    #update-message { color: #adb8ca; }
    #update-error:empty { display: none; }
    dl { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 5px 12px; margin: 14px 0; }
    dt { color: #adb8ca; }
    dd { margin: 0; overflow-wrap: anywhere; }
    progress { width: 100%; accent-color: #4f8cff; margin: 6px 0 10px; }
    #update-byte-count { color: #adb8ca; margin: -4px 0 0; text-align: right; font-variant-numeric: tabular-nums; }
    .actions { display: flex; justify-content: flex-end; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
    button { padding: 7px 12px; border: 1px solid #48566f; border-radius: 5px;
      background: #2a3140; color: #eff4ff; font: inherit; cursor: pointer; }
    button.primary { background: #225bc7; border-color: #4f8cff; }
    button:disabled { opacity: .54; cursor: default; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <main>
    <h1>泳池六路分析 — 软件更新</h1>
    <p id="update-state" role="status" aria-live="polite">正在检查更新…</p>
    <dl id="update-details" hidden>
      <dt>已安装</dt><dd id="installed-version"></dd>
      <dt id="release-name-label">更新包</dt><dd id="release-name"></dd>
      <dt id="release-date-label">发布时间</dt><dd id="release-date"></dd>
      <dt id="release-size-label">下载大小</dt><dd id="release-size"></dd>
    </dl>
    <p id="update-message" hidden></p>
    <p id="update-error" role="alert"></p>
    <progress id="update-progress" aria-label="更新进度"></progress>
    <p id="update-byte-count" hidden></p>
    <div class="actions">
      <button type="button" id="update-close">关闭</button>
      <button type="button" id="update-check" hidden>重新检查</button>
      <button type="button" id="update-apply" class="primary" hidden>下载并安装</button>
      <button type="button" id="update-restart" class="primary" hidden>重启看板</button>
    </div>
  </main>
  <script>
    'use strict';
    const labels = new Map([
      ['checking', '正在检查更新…'], ['available', '发现可用更新'],
      ['current', '当前已是最新版本'], ['no_release', '暂无适用于当前安装的更新'],
      ['requires_full', '新版需要完整交付包'],
      ['downloading', '正在下载更新包…'], ['validating', '正在校验更新包…'],
      ['waiting', '正在等待泳池看板安全停机…'], ['installing', '正在原子替换文件并自检…'],
      ['completed', '更新成功'], ['failed', '更新失败'],
      ['restarting', '正在重新启动泳池看板…'], ['restarted', '泳池看板已重启就绪'],
      ['restart_failed', '看板重启未确认'],
    ]);
    const active = new Set(['checking', 'downloading', 'validating', 'waiting', 'installing', 'restarting']);
    const el = id => document.getElementById(id);
    const number = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 1});
    const mib = bytes => number.format(bytes / 1048576);
    const phase = el('update-state'), detail = el('update-details'), message = el('update-message');
    const error = el('update-error'), progress = el('update-progress'), byteCount = el('update-byte-count');
    const apply = el('update-apply'), restart = el('update-restart'), dismiss = el('update-close');
    const check = el('update-check');
    let state = {phase: 'checking'}, pending = false, disconnected = false, closing = false, timer = 0;

    function optionalDetail(id, content) {
      const value = el(id);
      value.textContent = content;
      value.hidden = el(id + '-label').hidden = !content;
    }
    function fmtTime(iso) {
      const t = Date.parse(iso || '');
      return Number.isFinite(t) ? new Date(t).toLocaleString('zh-CN') : (iso || '');
    }
    function render() {
      const release = state.release || null;
      const confirm = state.phase === 'available' && typeof release?.token === 'string' && release.token.length > 0;
      const downloaded = state.downloaded_bytes, total = state.total_bytes;
      const measuring = state.phase === 'downloading' && Number.isSafeInteger(total) && total > 0 &&
        Number.isSafeInteger(downloaded) && downloaded >= 0 && downloaded <= total;
      phase.textContent = state.installed && state.phase === 'restart_failed'
        ? '更新已安装，看板重启未确认' : (labels.get(state.phase) || state.phase);
      phase.dataset.result = state.phase;
      detail.hidden = !state.installed_version;
      el('installed-version').textContent = fmtTime(state.installed_version);
      optionalDetail('release-name', release?.name || '');
      optionalDetail('release-date', release?.packaged_utc ? fmtTime(release.packaged_utc) : '');
      optionalDetail('release-size', !measuring && Number.isSafeInteger(release?.size) && release.size > 0
        ? mib(release.size) + ' MiB' : '');
      message.textContent = state.message || (confirm
        ? '下载校验通过后会自动安全收尾录像、关闭主看板并替换文件；安装成功后自动重启新版看板（保留相机配置、时刻表与录像）。'
        : '');
      message.hidden = !message.textContent;
      progress.hidden = !(active.has(state.phase) || pending);
      byteCount.hidden = !measuring;
      if (measuring) {
        progress.max = total; progress.value = downloaded;
        byteCount.textContent = `${mib(downloaded)} / ${mib(total)} MiB（${Math.floor(100 * downloaded / total)}%）`;
      } else {
        progress.removeAttribute('value'); byteCount.textContent = '';
      }
      apply.hidden = !confirm;
      restart.hidden = state.can_restart !== true;
      check.hidden = state.can_check !== true;
      apply.disabled = restart.disabled = check.disabled = pending || disconnected;
      dismiss.textContent = confirm ? '暂不更新' : '关闭';
      dismiss.hidden = active.has(state.phase) && state.phase !== 'checking';
      dismiss.disabled = pending || closing;
    }
    async function request(route, body) {
      const opts = {cache: 'no-store'};
      if (body !== undefined) {
        opts.method = 'POST';
        opts.headers = {'Content-Type': 'application/json'};
        opts.body = JSON.stringify(body);
      }
      const response = await fetch('./' + route, opts);
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || ('更新服务请求失败（HTTP ' + response.status + '）'));
      return data;
    }
    function schedule(ms = 500) {
      if (!closing && (active.has(state.phase) || disconnected)) timer = setTimeout(refresh, ms);
    }
    async function refresh() {
      if (pending || closing) return;
      try {
        const next = await request('status');
        if (pending || closing) return;
        state = next; disconnected = false; error.textContent = '';
      } catch {
        if (pending || closing) return;
        disconnected = true; error.textContent = '无法读取更新状态，正在重试…';
      }
      render();
      schedule(disconnected ? 1200 : 500);
    }
    async function submit(route, body) {
      if (pending || closing) return;
      clearTimeout(timer); pending = true; error.textContent = ''; render();
      try { state = await request(route, body); }
      catch (reason) {
        error.textContent = reason.message;
        try { const next = await request('status'); if (next.phase !== state.phase) error.textContent = ''; state = next; disconnected = false; }
        catch { disconnected = true; }
      } finally { pending = false; render(); schedule(); }
    }
    apply.onclick = () => { if (!apply.disabled && state.phase === 'available' && state.release?.token) submit('apply', {token: state.release.token}); };
    restart.onclick = () => { if (!restart.disabled && state.can_restart === true) submit('restart', {}); };
    check.onclick = () => { if (!check.disabled && state.can_check === true) submit('check', {}); };
    dismiss.onclick = async () => {
      if (dismiss.disabled || dismiss.hidden) return;
      closing = true; clearTimeout(timer); render();
      try { await request('close', {}); window.close(); }
      catch (reason) { closing = false; error.textContent = reason.message; render(); schedule(); }
    };
    window.addEventListener('pagehide', () => { closing = true; clearTimeout(timer); }, {once: true});
    refresh();
  </script>
</body>
</html>
"""


def _read_installed_state(pkg_dir: Path) -> tuple[str, str]:
    base_path = pkg_dir / "package-files.json"
    if not base_path.is_file():
        raise RuntimeError("缺少 package-files.json：在线更新需要先部署新版完整交付包。")
    base = json.loads(base_path.read_text(encoding="utf-8-sig"))
    deps = base.get("dependencies") or {}
    deps_sha = str(deps.get("sha256") or "")
    installed_utc = str(base.get("packaged_utc") or "")
    if not SHA256_RE.fullmatch(deps_sha) or not installed_utc:
        raise RuntimeError("package-files.json 缺少有效的版本或依赖指纹。")
    light_path = pkg_dir / "light-package.json"
    if light_path.is_file():
        try:
            prior = json.loads(light_path.read_text(encoding="utf-8-sig"))
            if (prior.get("mode") == "light"
                    and (prior.get("requires") or {}).get("sha256") == deps_sha
                    and _parse_utc(prior["packaged_utc"]) > _parse_utc(installed_utc)):
                installed_utc = prior["packaged_utc"]
        except Exception:
            pass
    return installed_utc, deps_sha


def _find_app_browser() -> str | None:
    env_b = os.environ.get("SWIM_BROWSER", "").strip()
    if env_b and Path(env_b).is_file():
        return env_b
    for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env_key, "")
        if not base:
            continue
        for rel in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            cand = Path(base) / rel
            if cand.is_file():
                return str(cand)
    return None


def _win_assign_kill_job(proc: subprocess.Popen):
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rt", "wt", "ot")]

        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class EXT_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC_LIMIT),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = EXT_LIMIT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return None
        if not k32.AssignProcessToJobObject(job, int(proc._handle)):
            k32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _win_close_handle(handle) -> None:
    if os.name == "nt" and handle:
        try:
            import ctypes
            ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            pass


def _win_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
        if not h:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(h, 0) == 0x00000102
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _local_service_api(port: int, path: str, post: bool = False, timeout: float = 3.0) -> dict | None:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, method=("POST" if post else "GET"), data=(b"" if post else None))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def cmd_update_ui(args, stop: threading.Event) -> int:
    pkg_dir = Path(args.package_dir).resolve()
    port = int(args.service_port)
    lock = RootLock(pkg_dir / "local_data", ".swim-update-ui.lock")
    token_path = f"/{uuid.uuid4().hex}/"
    running_phases = {"downloading", "validating", "waiting", "installing", "restarting"}
    checkable_phases = {"available", "current", "no_release", "requires_full", "failed"}

    mu = threading.Lock()
    state: dict = {"phase": "checking", "installed_version": "", "can_restart": False, "installed": False}
    candidate: dict | None = None
    deps_sha_cur = ""
    closed_evt = threading.Event()
    server_ref: list[ThreadingHTTPServer | None] = [None]
    browser_proc: list[subprocess.Popen | None] = [None]
    browser_job: list = [None]
    browser_prof: list[Path | None] = [None]

    def set_state(phase: str, **extra) -> None:
        with mu:
            state.clear()
            state.update({"phase": phase, "installed_version": extra.pop("installed_version", state.get("installed_version", "")),
                          "can_restart": extra.pop("can_restart", False),
                          "installed": extra.pop("installed", False)})
            state.update(extra)

    def patch_state(**extra) -> None:
        with mu:
            state.update(extra)

    def visible_state() -> dict:
        with mu:
            s = dict(state)
            s["can_check"] = (not closed_evt.is_set()) and (s.get("phase") in checkable_phases)
            return s

    def trigger_shutdown(delay_sec: float = 0.0) -> None:
        def _do():
            if delay_sec > 0:
                time.sleep(delay_sec)
            closed_evt.set()
            stop.set()
            srv = server_ref[0]
            if srv is not None:
                try:
                    srv.shutdown()
                except Exception:
                    pass
        threading.Thread(target=_do, daemon=True).start()

    def do_check() -> None:
        nonlocal candidate, deps_sha_cur
        candidate = None
        patch_state(phase="checking", message="", release=None, can_restart=False, downloaded_bytes=None, total_bytes=None)
        try:
            inst_utc, deps_sha = _read_installed_state(pkg_dir)
            deps_sha_cur = deps_sha
            patch_state(installed_version=inst_utc)
            store = CosStore(args.bucket, args.region, args.prefix, stop)
            chk = _check_updates(store, inst_utc, deps_sha)
            st = chk.get("status")
            if st == "available" and isinstance(chk.get("release"), dict):
                rel = dict(chk["release"])
                rel["token"] = uuid.uuid4().hex
                candidate = rel
                patch_state(phase="available", release=rel, message="")
            elif st == "current":
                patch_state(phase="current", release=chk.get("release"), message="已与云端最新版本保持一致。")
            elif st == "no_release":
                if chk.get("requires_full"):
                    patch_state(phase="requires_full", release=chk.get("requires_full"),
                                message="云端新版升级了底层运行依赖，请先下载并解压新版完整交付包。")
                else:
                    patch_state(phase="no_release", message="云端暂未发布适配当前依赖的轻量更新包。")
            else:
                raise RuntimeError("云端返回了无法识别的版本信息。")
        except Exception as e:
            if not closed_evt.is_set():
                patch_state(phase="failed", message=safe_error(e))

    def do_restart(was_installed: bool) -> None:
        patch_state(phase="restarting", can_restart=False,
                    message=("更新安装成功，正在重启泳池看板…" if was_installed else "正在启动泳池看板…"))
        try:
            entry = pkg_dir / "run_6cam_web.bat"
            if not entry.is_file():
                raise RuntimeError("找不到主看板入口 run_6cam_web.bat。")
            old_info = _local_service_api(port, "/api/service")
            old_pid = int(old_info.get("pid", 0)) if (old_info and old_info.get("service") == "swim_6cam") else 0
            if os.name == "nt":
                # 用 powershell Start-Process 彻底脱离当前更新进程与 Job Object
                ps = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe")
                subprocess.run(
                    [ps, "-NoProfile", "-NonInteractive", "-Command",
                     f"Start-Process -FilePath '{str(entry)}' -WorkingDirectory '{str(pkg_dir)}'"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                subprocess.Popen([str(entry)], cwd=str(pkg_dir), start_new_session=True)
            deadline = time.time() + 900.0
            while time.time() < deadline:
                info = _local_service_api(port, "/api/service", timeout=1.5)
                if info and info.get("service") == "swim_6cam" and int(info.get("pid", 0)) not in (0, old_pid):
                    patch_state(phase="restarted", message="新版泳池看板已启动就绪，本窗口即将自动关闭。", can_restart=False)
                    if not args.no_browser:
                        trigger_shutdown(1.5)
                    return
                time.sleep(0.4)
            raise RuntimeError("看板已拉起但在 900 秒内未确认就绪，请检查看板窗口状态。")
        except Exception as e:
            patch_state(phase="restart_failed", message=safe_error(e), can_restart=True)

    def do_apply(rel: dict) -> None:
        was_running = False
        work = Path(tempfile.mkdtemp(prefix="swim-upd-job-"))
        try:
            archive = work / rel["name"]
            store = CosStore(args.bucket, args.region, args.prefix, stop)
            patch_state(phase="downloading", downloaded_bytes=0, total_bytes=int(rel["size"]), message="")

            def _on_prog(got: int, tot: int):
                patch_state(downloaded_bytes=got, total_bytes=tot)

            store.download_verified(rel["name"], archive, int(rel["size"]), rel["sha256"], progress_cb=_on_prog)
            patch_state(phase="validating", message="正在校验 SHA-256 与清单完整性…")
            actual = describe_light_zip(archive)
            if (actual["sha256"] != rel["sha256"] or actual["packaged_utc"] != rel["packaged_utc"]
                    or actual["dependencies_sha256"] != deps_sha_cur):
                raise RuntimeError("下载后的更新包校验不一致。")

            patch_state(phase="waiting", message="正在检查并安全停机运行中的泳池看板（如有录制会先完整保存）…")
            info = _local_service_api(port, "/api/service")
            if info and info.get("service") == "swim_6cam" and int(info.get("pid", 0)) > 0:
                was_running = True
                old_pid = int(info["pid"])
                _local_service_api(port, "/api/service/stop", post=True, timeout=5.0)
                deadline = time.time() + 120.0
                while _win_pid_alive(old_pid):
                    if time.time() >= deadline:
                        raise RuntimeError("等待原看板退出超时（120 秒），请手动关闭后重试。")
                    time.sleep(0.3)
                time.sleep(0.5)

            patch_state(phase="installing", message="正在备份旧文件、原子替换并执行启动自检…")
            ps = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe")
            upd_script = pkg_dir / "scripts" / "update_light.ps1"
            if not upd_script.is_file():
                raise RuntimeError("缺少 scripts/update_light.ps1，无法安装更新。")
            proc = subprocess.run(
                [ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                 "-File", str(upd_script), "-LocalZip", str(archive), "-Port", str(port), "-NoRestart"],
                cwd=str(pkg_dir), capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()
                detail = tail[-1] if tail else f"安装脚本退出码 {proc.returncode}"
                raise RuntimeError(detail)

            patch_state(phase="completed", installed=True, installed_version=rel["packaged_utc"],
                        can_restart=True, message="Light 更新已安装并通过自检（原有配置与录像均已保留）。")
            if was_running:
                do_restart(True)
        except Exception as e:
            patch_state(phase="failed", message=safe_error(e), can_restart=was_running)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            if closed_evt.is_set():
                trigger_shutdown(0.1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_origin(self) -> str | None:
            host = self.headers.get("Host", "")
            expected = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin", "")
            if host != expected or (origin and origin != f"http://{expected}"):
                self._send_json(403, {"error": "更新窗口仅允许本机访问。"})
                return None
            if not self.path.startswith(token_path):
                self._send_json(404, {"error": "更新窗口会话已失效。"})
                return None
            return self.path[len(token_path):].split("?", 1)[0]

        def do_GET(self):
            route = self._check_origin()
            if route is None:
                return
            if route == "":
                raw = UPDATE_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif route == "status":
                self._send_json(200, visible_state())
            else:
                self._send_json(404, {"error": "页面不存在。"})

        def do_POST(self):
            route = self._check_origin()
            if route is None:
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                if clen < 0 or clen > 4096:
                    return self._send_json(400, {"error": "请求体大小非法。"})
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}
            except Exception:
                return self._send_json(400, {"error": "请求格式非法。"})

            if route == "check":
                if not visible_state().get("can_check"):
                    return self._send_json(409, {"error": "当前状态无法重新检查。"})
                threading.Thread(target=do_check, daemon=True).start()
                return self._send_json(202, visible_state())
            if route == "apply":
                tok = body.get("token") if isinstance(body, dict) else None
                with mu:
                    cur_phase = state.get("phase")
                    cur_rel = candidate
                if cur_phase != "available" or not cur_rel or tok != cur_rel.get("token"):
                    return self._send_json(409, {"error": "更新确认已失效，请重新检查。"})
                patch_state(phase="downloading", downloaded_bytes=0, total_bytes=int(cur_rel["size"]))
                threading.Thread(target=do_apply, args=(dict(cur_rel),), daemon=True).start()
                return self._send_json(202, visible_state())
            if route == "restart":
                cur = visible_state()
                if not cur.get("can_restart"):
                    return self._send_json(409, {"error": "当前无法重启看板。"})
                threading.Thread(target=do_restart, args=(bool(cur.get("installed")),), daemon=True).start()
                return self._send_json(202, visible_state())
            if route == "close":
                if visible_state().get("phase") in running_phases:
                    return self._send_json(409, {"error": "更新正在执行中，请等待结果。"})
                self._send_json(200, visible_state())
                trigger_shutdown(0.1)
                return
            self._send_json(404, {"error": "操作不存在。"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_ref[0] = srv
    url = f"http://127.0.0.1:{srv.server_port}{token_path}"
    if args.ready_file:
        write_atomic(Path(args.ready_file), json_bytes({"url": url, "pid": os.getpid(), "port": srv.server_port}))

    threading.Thread(target=do_check, daemon=True).start()

    try:
        if not args.no_browser:
            browser_bin = _find_app_browser()
            if browser_bin:
                prof = Path(tempfile.mkdtemp(prefix="swim-upd-win-"))
                browser_prof[0] = prof
                cmd = [
                    browser_bin,
                    f"--user-data-dir={prof}",
                    f"--app={url}",
                    "--window-size=560,540",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-mode",
                ]
                bp = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                browser_proc[0] = bp
                browser_job[0] = _win_assign_kill_job(bp)

                def _watch_browser():
                    bp.wait()
                    closed_evt.set()
                    if visible_state().get("phase") not in running_phases:
                        trigger_shutdown(0.05)

                threading.Thread(target=_watch_browser, daemon=True).start()
            elif os.name == "nt":
                os.startfile(url)

        srv.serve_forever(poll_interval=0.25)
        return 0
    finally:
        try:
            srv.server_close()
        except Exception:
            pass
        bp = browser_proc[0]
        if bp is not None and bp.poll() is None:
            try:
                bp.terminate()
                bp.wait(timeout=3)
            except Exception:
                try:
                    bp.kill()
                except Exception:
                    pass
        _win_close_handle(browser_job[0])
        if browser_prof[0] is not None:
            for _ in range(8):
                try:
                    shutil.rmtree(browser_prof[0])
                    break
                except OSError:
                    time.sleep(0.15)
        lock.close()


def cmd_update(args, stop: threading.Event) -> int:
    if args.subcmd == "describe":
        print(json.dumps(describe_light_zip(Path(args.archive)), ensure_ascii=True))
        return 0

    store = CosStore(args.bucket, args.region, args.prefix, stop)
    if args.subcmd == "check":
        res = _check_updates(store, args.installed_utc, args.dependencies_sha)
        print(json.dumps(res, ensure_ascii=True))
        return 0

    if args.subcmd == "download":
        desc = store.get_json(args.name + DESCRIPTOR_SUFFIX)
        if not desc or desc.get("sha256") != args.sha256 or desc.get("size") != args.size:
            raise ValueError("云端发布清单与确认版本不一致")
        out = Path(args.output).resolve()
        store.download_verified(args.name, out, args.size, args.sha256)
        actual = describe_light_zip(out)
        if actual["sha256"] != args.sha256 or actual["packaged_utc"] != args.packaged_utc:
            raise ValueError("下载后的 Light 包清单校验失败")
        print(json.dumps({"status": "downloaded", "output": str(out), "sha256": args.sha256}, ensure_ascii=True))
        return 0

    if args.subcmd == "publish":
        arc = Path(args.archive).resolve()
        desc = describe_light_zip(arc)
        marker = desc["name"] + DESCRIPTOR_SUFFIX
        if store.head(marker) is None:
            store.upload_file(desc["name"], arc, desc["sha256"])
            with tempfile.TemporaryDirectory(prefix="swim-pub-") as td:
                verify_copy = Path(td) / desc["name"]
                store.download_verified(desc["name"], verify_copy, desc["size"], desc["sha256"])
                if describe_light_zip(verify_copy) != desc:
                    raise RuntimeError("上传后回读校验不一致")
            store.put_json(marker, desc, forbid_overwrite=True)
            status = "published"
        else:
            status = "already_published"
        print(json.dumps({"status": status, "release": desc, "bucket": store.bucket, "prefix": store.prefix},
                         ensure_ascii=True))
        return 0

    if args.subcmd == "verify":
        arc = Path(args.archive).resolve()
        desc = describe_light_zip(arc)
        old_utc = datetime.fromtimestamp(_parse_utc(desc["packaged_utc"]).timestamp() - 1,
                                         tz=timezone.utc).isoformat().replace("+00:00", "Z")
        chk = _check_updates(store, old_utc, desc["dependencies_sha256"])
        if chk.get("status") != "available" or chk["release"]["sha256"] != desc["sha256"]:
            raise RuntimeError("云端未发现该版本的可用更新")
        print(json.dumps({"status": "verified", "check": chk}, ensure_ascii=True))
        return 0

    if args.subcmd == "ui":
        return cmd_update_ui(args, stop)

    return 1


# ── 4. 现场诊断日志脱敏采集、离线暂存补传与只读排障查询（仿 lidar_projects/field_logs）──
def _sanitize_ip(raw_ip: str) -> str:
    try:
        addr = ipaddress.IPv4Address(raw_ip)
        return str(addr) if (addr.is_private and not addr.is_loopback) else "[ip]"
    except ValueError:
        return "[ip]"


def sanitize_log_line(line: str) -> str | None:
    """将单行现场日志做严格隐私脱敏，过滤高频刷屏的每秒进度条，仅保留必要排障信息。"""
    s = line.strip()
    if not s:
        return None
    # 过滤每秒刷新的控制台进度行与 TensorRT 现烘进度条（保留 [Health] / [TRT] 摘要与全部关键事件行）
    if _LOG_FPS_PROGRESS_RE.match(s) or _LOG_TRT_PROGRESS_RE.match(s):
        return None
    # 先剥掉 RTSP/RTMP 凭据段与本机绝对路径，保留有效排障语义的同时绝不泄露账号/目录
    s = _LOG_RTSP_RE.sub(lambda m: f"{m.group(1).lower()}://{_sanitize_ip(m.group(2))}", s)
    s = _LOG_WIN_PATH_RE.sub("[path]", s)
    s = _LOG_UNIX_PATH_RE.sub("[path]", s)
    if _LOG_SECRET_RE.search(s):
        return "[redacted]"
    s = _LOG_IP_RE.sub(lambda m: _sanitize_ip(m.group(0)), s)
    s = re.sub(r"[\x00-\x08\x0b-\x1f\ufffd]", "", s)
    return s[:2048] if s else None


def sanitize_run_manifest(doc: dict) -> dict:
    """只投影运行清单的允许字段，绝不拷贝本机路径、环境变量或命令行原始参数。"""
    out: dict = {
        "version": 1,
        "sport": "swimming",
        "mode": "live",
        "status": sanitize_log_line(str(doc.get("status", ""))) or "unknown",
    }
    for k in ("started_utc", "ended_utc", "package_utc"):
        v = doc.get(k)
        if isinstance(v, str) and v:
            out[k] = v[:64]
    for k in ("launcher_exit_code", "browser_restarts", "cos_restarts", "log_complete"):
        v = doc.get(k)
        if type(v) in (int, bool):
            out[k] = v
    servers = []
    for ch in (doc.get("children") or []):
        if not isinstance(ch, dict):
            continue
        item: dict = {"role": str(ch.get("role", ""))[:32]}
        for sk in ("state", "started_utc", "ended_utc", "native_exit_hex"):
            sv = ch.get(sk)
            if isinstance(sv, str) and sv:
                item[sk] = sv[:64]
        for nk in ("native_exit_code", "log_complete", "stop_requested"):
            nv = ch.get(nk)
            if type(nv) in (int, bool):
                item[nk] = nv
        for stream_name in ("stdout", "stderr"):
            st = ch.get(stream_name)
            if isinstance(st, dict):
                item[stream_name + "_state"] = str(st.get("state", ""))[:24]
                if isinstance(st.get("bytes"), int):
                    item[stream_name + "_bytes"] = st["bytes"]
        servers.append(item)
    out["servers"] = servers
    return out


def _log_sha(obj: dict) -> str:
    return hashlib.sha256(json_bytes(obj)).hexdigest()


def _get_or_create_device_id(state_root: Path, create: bool = True) -> str:
    p = state_root / "device.json"
    if create and not p.exists():
        state_root.mkdir(parents=True, exist_ok=True)
        write_atomic(p, json_bytes({"id": uuid.uuid4().hex}))
    data = json.loads(p.read_text(encoding="utf-8"))
    dev = str(data.get("id", ""))
    if not DEVICE_ID_RE.fullmatch(dev):
        raise ValueError("invalid local device identity")
    return dev


def _stage_log_batch(pending_dir: Path, device: str, rid: str, source: str,
                     records: list, offset: int) -> None:
    if not records:
        return
    body = {"version": 1, "source": source, "offset": int(offset), "records": records}
    env = {"device": device, "run": rid, "body": body}
    digest = _log_sha(env)
    pending_dir.mkdir(parents=True, exist_ok=True)
    target = pending_dir / f"{digest}.pending"
    if not target.exists():
        write_atomic(target, json_bytes(env))


def _collect_text_file(pending_dir: Path, device: str, rid: str, source: str,
                       path: Path, cursor: dict, save_cb, final: bool) -> None:
    if not path.is_file():
        return
    size = path.stat().st_size
    pos = int(cursor.get("pos", 0))
    if size < pos:
        cursor.clear()
        pos = 0
    with path.open("rb") as f:
        if pos > 0:
            f.seek(max(0, pos - 128))
            tail_sha = hashlib.sha256(f.read(min(pos, 128))).hexdigest()
            if tail_sha != cursor.get("tail"):
                cursor.clear()
                pos = 0
        f.seek(pos)
        while pos < size:
            raw = f.read(min(LOG_CHUNK_BYTES, size - pos))
            if not raw:
                break
            last_nl = raw.rfind(b"\n")
            if last_nl >= 0:
                raw = raw[:last_nl + 1]
            elif len(raw) < LOG_CHUNK_BYTES and not final:
                break
            # 按 \n 与 \r 拆分（过滤掉 \r 覆盖刷新的进度行，保留真实诊断事件）
            rows = []
            for seg in raw.replace(b"\r", b"\n").split(b"\n"):
                if not seg or len(seg) > 16384:
                    continue
                cleaned = sanitize_log_line(seg.decode("utf-8-sig", "replace"))
                if cleaned:
                    rows.append(cleaned)
            if rows:
                _stage_log_batch(pending_dir, device, rid, source, rows, pos)
            pos += len(raw)
            f.seek(max(0, pos - 128))
            cursor.clear()
            cursor.update(pos=pos, tail=hashlib.sha256(f.read(min(pos, 128))).hexdigest())
            save_cb()


def _collect_run_dir(state_root: Path, pending_dir: Path, device: str,
                     run_dir: Path, final: bool, cos_log_path: Path | None = None) -> None:
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        return
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    rid = str(doc.get("run_id", ""))
    if not RUN_ID_RE.fullmatch(rid) or doc.get("field_log_upload") is not True:
        return

    ckpt_dir = state_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{rid}.json"
    state = {}
    if ckpt_path.is_file():
        try:
            state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}

    def save_ckpt():
        write_atomic(ckpt_path, json_bytes(state))

    # 1) 投影并暂存 run.json 快照（有变化才递增序号，避免重复上传）
    meta = sanitize_run_manifest(doc)
    meta_sha = _log_sha(meta)
    if state.get("run.json.sha") != meta_sha:
        seq = int(state.get("run.json.seq", 0))
        _stage_log_batch(pending_dir, device, rid, "run.json", [meta], seq)
        state["run.json.seq"] = seq + 1
        state["run.json.sha"] = meta_sha
        save_ckpt()

    # 2) 按字节游标增量采集启动器日志与主服务 stdout/stderr
    sources = [("launcher.log", run_dir / "launcher.log"),
               ("01-server.stdout.log", run_dir / "01-server.stdout.log"),
               ("01-server.stderr.log", run_dir / "01-server.stderr.log")]
    if cos_log_path is not None and cos_log_path.is_file():
        sources.append(("cos-upload.log", cos_log_path))
    for src_name, src_path in sources:
        if not LOG_SOURCE_RE.fullmatch(src_name):
            continue
        cur = state.setdefault(src_name, {})
        _collect_text_file(pending_dir, device, rid, src_name, src_path, cur, save_ckpt, final)

    if final and doc.get("ended_utc"):
        state["complete"] = True
        save_ckpt()


def _deliver_pending_logs(state_root: Path, pending_dir: Path, device: str,
                          store: CosStore | None, bucket: str, region: str,
                          prefix: str, stop: threading.Event) -> tuple[CosStore | None, int, int, int]:
    sent = 0
    errors = 0
    pending = sorted(pending_dir.glob("*.pending"), key=lambda p: p.stat().st_mtime) if pending_dir.is_dir() else []
    consec_fail = 0
    for p in pending:
        if stop.is_set():
            break
        try:
            env = json.loads(p.read_text(encoding="utf-8"))
            rid = str(env["run"])
            body = env["body"]
            m_run = RUN_ID_RE.fullmatch(rid)
            source = str(body["source"])
            offset = int(body["offset"])
            if (not m_run or env.get("device") != device or _log_sha(env) != p.stem
                    or not LOG_SOURCE_RE.fullmatch(source) or offset < 0):
                p.unlink(missing_ok=True)
                continue
            utc_day = m_run.group(1)
            rel_key = f"{device}/{utc_day}/{rid}/{source}/{offset:016d}-{_log_sha(body)}.json"
            if store is None:
                store = CosStore(bucket, region, prefix, stop)
            store.put_json(rel_key, body, forbid_overwrite=True)
            p.unlink(missing_ok=True)
            sent += 1
            consec_fail = 0
        except Exception:
            errors += 1
            consec_fail += 1
            store = None
            if consec_fail >= 2:
                break
    rem = len(list(pending_dir.glob("*.pending"))) if pending_dir.is_dir() else 0
    write_atomic(state_root / "status.json", json_bytes({
        "checked_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "device": device, "sent": sent, "pending": rem, "errors": errors,
        "status": "deferred" if errors else "ok",
    }))
    return store, sent, rem, errors


def cmd_logs(args, stop: threading.Event) -> int:
    if os.environ.get("SWIM_DISABLE_FIELD_LOGS") == "1" and args.subcmd in ("watch", "flush"):
        return 0
    bucket, region, prefix = args.bucket, args.region, args.prefix

    if args.subcmd in ("watch", "flush"):
        data_root = Path(args.data_root).resolve()
        state_root = data_root / "logs" / "field-logs"
        pending_dir = state_root / "pending"
        if args.subcmd == "flush":
            if not pending_dir.is_dir() or not any(pending_dir.glob("*.pending")):
                return 0
            dev = _get_or_create_device_id(state_root, create=False)
            lock = RootLock(state_root, "send.lock")
            try:
                _, _s, _r, errs = _deliver_pending_logs(state_root, pending_dir, dev, None, bucket, region, prefix, stop)
                return 1 if errs else 0
            finally:
                lock.close()

        # watch 模式：与录像上传、主分析服务完全隔离的独立守护进程
        state_root.mkdir(parents=True, exist_ok=True)
        dev = _get_or_create_device_id(state_root, create=True)
        lock = RootLock(state_root, "watch.lock")
        run_dir = Path(args.run_dir).resolve() if args.run_dir else None
        runs_root = data_root / "logs" / "runs"
        cos_log = data_root / ".swim-cos.log"
        monitor = start_parent_monitor(args.parent_pid, stop) if args.parent_pid else None
        store: CosStore | None = None
        try:
            while True:
                final = stop.is_set()
                if final:
                    # 给启动器一点时间完成 run.json 与尾部 stdout 落盘
                    time.sleep(0.8)
                try:
                    if run_dir and run_dir.is_dir():
                        _collect_run_dir(state_root, pending_dir, dev, run_dir, final=final, cos_log_path=cos_log)
                    # 顺带补采此前尚未封口完成的旧运行日志（最多最近 10 次）
                    if runs_root.is_dir():
                        old_runs = sorted(
                            [d for d in runs_root.iterdir() if d.is_dir() and d != run_dir and RUN_ID_RE.fullmatch(d.name)],
                            key=lambda d: d.name, reverse=True
                        )[:10]
                        for old in old_runs:
                            ckpt = state_root / "checkpoints" / f"{old.name}.json"
                            if ckpt.is_file():
                                try:
                                    if json.loads(ckpt.read_text(encoding="utf-8")).get("complete"):
                                        continue
                                except Exception:
                                    pass
                            _collect_run_dir(state_root, pending_dir, dev, old, final=True, cos_log_path=None)
                except Exception:
                    pass
                try:
                    store, _s, _r, errs = _deliver_pending_logs(state_root, pending_dir, dev, store, bucket, region, prefix, stop)
                except Exception:
                    errs = 1
                    store = None
                if final or args.once:
                    return 1 if errs else 0
                stop.wait(max(5.0, float(args.poll_seconds)))
        finally:
            stop.set()
            if monitor is not None:
                monitor.join(timeout=2.0)
            lock.close()

    # 只读排障查询：list / read（按北京时间日期查询云端现场日志）
    store = CosStore(bucket, region, prefix, stop)
    day = datetime.strptime(args.date, "%Y-%m-%d").date()
    utc_days = [(day - timedelta(days=1)).strftime("%Y%m%d"), day.strftime("%Y%m%d")]

    if args.subcmd == "list":
        devices = [args.device] if args.device else [
            rel.rstrip("/") for kind, rel in store.list_keys("", delimiter="/")
            if kind == "dir" and DEVICE_ID_RE.fullmatch(rel.rstrip("/"))
        ]
        rows = []
        for dev in devices:
            for uday in utc_days:
                for kind, rel in store.list_keys(f"{dev}/{uday}/", delimiter="/"):
                    if kind != "dir":
                        continue
                    rid = rel.rstrip("/").split("/")[-1]
                    m = RUN_ID_RE.fullmatch(rid)
                    if not m:
                        continue
                    stamp = datetime.strptime(rid.split("-")[1], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
                    local_dt = stamp.astimezone(BEIJING_TZ)
                    if local_dt.date() == day:
                        rows.append({"device": dev, "run": rid, "beijing": local_dt.isoformat()})
        for row in sorted(rows, key=lambda r: r["beijing"], reverse=True):
            print(json.dumps(row, ensure_ascii=False))
        return 0

    if args.subcmd == "read":
        dev, rid = args.device, args.run
        if not DEVICE_ID_RE.fullmatch(dev) or not RUN_ID_RE.fullmatch(rid):
            raise ValueError("设备编号或运行编号格式无效")
        utc_day = RUN_ID_RE.fullmatch(rid).group(1)
        run_prefix = f"{dev}/{utc_day}/{rid}/"
        groups: dict[str, list[tuple[int, str, str]]] = {}
        for kind, rel in store.list_keys(run_prefix, delimiter=""):
            if kind != "obj":
                continue
            tail = rel[len(run_prefix):]
            pm = LOG_PART_RE.fullmatch(tail)
            if not pm:
                continue
            src_name, off_s, sha_s = pm.groups()
            if not LOG_SOURCE_RE.fullmatch(src_name):
                continue
            groups.setdefault(src_name, []).append((int(off_s), sha_s, rel))
        for src_name in sorted(groups):
            if args.source and src_name not in (args.source, "run.json"):
                continue
            ordered = sorted(groups[src_name])
            if args.tail_parts and args.tail_parts > 0:
                ordered = ordered[-args.tail_parts:]
            for off, sha_s, rel in ordered:
                body = store.get_json(rel)
                if not body or _log_sha(body) != sha_s:
                    raise RuntimeError(f"日志分片校验失败: {src_name}/{off}")
                print(json.dumps({"source": src_name, "offset": off, "count": len(body.get("records", []))}, ensure_ascii=False))
                for rec in body.get("records", []):
                    print(json.dumps(rec, ensure_ascii=False))
        return 0

    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="swim_6cam_analyse COS helper")
    sub = p.add_subparsers(dest="group", required=True)

    # upload
    up = sub.add_parser("upload", help="自动上传已完结游泳录制会话到 COS")
    up_sub = up.add_subparsers(dest="subcmd", required=True)
    w = up_sub.add_parser("watch", help="持续监控并自动上传")
    w.add_argument("--data-root", required=True)
    w.add_argument("--parent-pid", type=int, default=0)
    w.add_argument("--poll-seconds", type=float, default=15.0)
    w.add_argument("--once", action="store_true")
    ls = up_sub.add_parser("list", help="列出云端已上传录制")
    for cmd in (w, ls):
        cmd.add_argument("--bucket", default=os.environ.get("SWIM_COS_BUCKET", UPLOAD_BUCKET))
        cmd.add_argument("--region", default=os.environ.get("SWIM_COS_REGION", UPLOAD_REGION))
        cmd.add_argument("--prefix", default=os.environ.get("SWIM_COS_PREFIX", UPLOAD_PREFIX))

    # update
    ud = sub.add_parser("update", help="Light 包云端一键更新")
    ud_sub = ud.add_subparsers(dest="subcmd", required=True)
    d = ud_sub.add_parser("describe")
    d.add_argument("--archive", required=True)
    c = ud_sub.add_parser("check")
    c.add_argument("--installed-utc", required=True)
    c.add_argument("--dependencies-sha", required=True)
    dl = ud_sub.add_parser("download")
    dl.add_argument("--name", required=True)
    dl.add_argument("--sha256", required=True)
    dl.add_argument("--size", type=int, required=True)
    dl.add_argument("--packaged-utc", required=True)
    dl.add_argument("--output", required=True)
    pb = ud_sub.add_parser("publish")
    pb.add_argument("--archive", required=True)
    vf = ud_sub.add_parser("verify")
    vf.add_argument("--archive", required=True)
    ui = ud_sub.add_parser("ui", help="启动独立隔离的浏览器软件更新窗口")
    ui.add_argument("--package-dir", required=True)
    ui.add_argument("--service-port", type=int, default=8080)
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument("--ready-file", default="")
    for cmd in (c, dl, pb, vf, ui):
        cmd.add_argument("--bucket", default=os.environ.get("SWIM_UPDATE_BUCKET", UPDATE_BUCKET))
        cmd.add_argument("--region", default=os.environ.get("SWIM_UPDATE_REGION", UPDATE_REGION))
        cmd.add_argument("--prefix", default=os.environ.get("SWIM_UPDATE_PREFIX", UPDATE_PREFIX))

    # logs（现场诊断日志脱敏采集上传 + 远端只读排障查询）
    lg = sub.add_parser("logs", help="现场运行诊断日志脱敏上传与远端查询")
    lg_sub = lg.add_subparsers(dest="subcmd", required=True)
    lw = lg_sub.add_parser("watch", help="持续采集脱敏诊断日志并异步上传到 COS")
    lw.add_argument("--data-root", required=True)
    lw.add_argument("--run-dir", default="")
    lw.add_argument("--parent-pid", type=int, default=0)
    lw.add_argument("--poll-seconds", type=float, default=30.0)
    lw.add_argument("--once", action="store_true")
    lf = lg_sub.add_parser("flush", help="补传离线暂存的诊断日志")
    lf.add_argument("--data-root", required=True)
    ll = lg_sub.add_parser("list", help="按北京时间日期列出云端现场启动日志")
    ll.add_argument("--date", required=True, metavar="YYYY-MM-DD")
    ll.add_argument("--device", default="")
    lr = lg_sub.add_parser("read", help="校验并读取指定运行的云端诊断日志")
    lr.add_argument("--date", required=True, metavar="YYYY-MM-DD")
    lr.add_argument("--device", required=True)
    lr.add_argument("--run", required=True)
    lr.add_argument("--source", default="")
    lr.add_argument("--tail-parts", type=int, default=0)
    for cmd in (lw, lf, ll, lr):
        cmd.add_argument("--bucket", default=os.environ.get("SWIM_LOGS_BUCKET", LOGS_BUCKET))
        cmd.add_argument("--region", default=os.environ.get("SWIM_LOGS_REGION", LOGS_REGION))
        cmd.add_argument("--prefix", default=os.environ.get("SWIM_LOGS_PREFIX", LOGS_PREFIX))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        if args.group == "upload":
            return cmd_upload(args, stop)
        if args.group == "logs":
            return cmd_logs(args, stop)
        return cmd_update(args, stop)
    except Exception as e:
        if stop.is_set():
            return 130
        print(json.dumps({"status": "error", "error": safe_error(e)}, ensure_ascii=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
