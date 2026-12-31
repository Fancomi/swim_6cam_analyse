"""Unit tests for swim_cos field diagnostic log sanitization, staging and delivery."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading

TOOLS_DIR = Path(__file__).resolve().parents[1] / "cpp" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import swim_cos  # noqa: E402


def test_sanitize_log_line_redacts_secrets_and_paths_keeps_lan_diagnostics():
    # Per-second FPS console overwrite line is filtered out to keep remote logs compact
    assert swim_cos.sanitize_log_line("[120s] 3600 帧 30.0 fps  当前 4 人 [REC]") is None

    # Secrets, tokens, emails, and credentials must be completely redacted
    assert swim_cos.sanitize_log_line("SWIM_COS_SECRET_KEY=abcdef123456") == "[redacted]"
    assert swim_cos.sanitize_log_line("Authorization: Bearer xyz") == "[redacted]"
    assert swim_cos.sanitize_log_line("contact admin@example.com for key") == "[redacted]"
    assert swim_cos.sanitize_log_line("--user-data-dir=C:\\temp\\prof") == "[redacted]"

    # Camera LAN IP is preserved while RTSP userinfo and local paths are scrubbed
    line = "[Stitch] rtsp://admin:pass@192.168.3.101:554/live_stream 断流，开始重连"
    cleaned = swim_cos.sanitize_log_line(line)
    assert cleaned is not None
    assert "admin" not in cleaned and "pass" not in cleaned
    assert "192.168.3.101" in cleaned

    # Public IPs and Windows/Linux local paths are masked
    line2 = r"[Record] 写盘失败 C:\Users\alice\secret\video.mp4 peer 8.8.8.8"
    cleaned2 = swim_cos.sanitize_log_line(line2)
    assert cleaned2 is not None
    assert "alice" not in cleaned2 and "8.8.8.8" not in cleaned2
    assert "[path]" in cleaned2 and "[ip]" in cleaned2

    # 5-minute [Health] line is preserved intact
    hb = "[Health] elapsed=300s frames=9000 fps=30.0 persons=5 recording=on | 到帧 30.0 30.0"
    assert swim_cos.sanitize_log_line(hb) == hb

    # TensorRT build progress bar spam is filtered while real [TRT] and [Hardware] lines stay intact
    assert swim_cos.sanitize_log_line("[TRT] 构建中 | Measuring tactic time            45%  已用  120 s") is None
    assert swim_cos.sanitize_log_line("[TRT] | Measuring tactic time for layer Conv_42") is None
    assert swim_cos.sanitize_log_line("[TRT] | Determining refit engines (12/50)") is None
    trt_ok = "[TRT] 构建完成 耗时 378.1s"
    assert swim_cos.sanitize_log_line(trt_ok) == trt_ok
    hw_warn = "[Hardware] 告警(ERROR): USB网口降为USB 2.0 | 网卡=Realtek USB GbE link=100Mbps usb=USB 2.0"
    assert swim_cos.sanitize_log_line(hw_warn) == hw_warn


def test_offline_staging_cursor_and_idempotent_delivery(tmp_path: Path):
    data_root = tmp_path / "local_data"
    rid = "run-20261230T090000000Z-1234-0123456789abcdef0123456789abcdef"
    run_dir = data_root / "logs" / "runs" / rid
    run_dir.mkdir(parents=True)

    (run_dir / "run.json").write_text(json.dumps({
        "version": 1, "sport": "swimming", "mode": "live", "run_id": rid,
        "field_log_upload": True, "started_utc": "2026-12-30T09:00:00.000Z",
        "status": "running", "launcher_pid": 1234, "browser_restarts": 1,
        "children": [{"role": "server", "state": "running",
                      "stdout": {"path": r"C:\secret\out.log", "state": "running", "bytes": 128}}],
    }), encoding="utf-8")
    (run_dir / "launcher.log").write_text(
        "2026-12-30T09:00:01Z [INFO] [Web] 已打开独立看板窗口\n", encoding="utf-8"
    )
    (run_dir / "01-server.stdout.log").write_text(
        "\r[1s] 30 帧 30.0 fps 当前 3 人\r[2s] 60 帧 30.0 fps 当前 3 人\n"
        "[Record] 开始录制 20261230_170000_000\n",
        encoding="utf-8"
    )

    state_root = data_root / "logs" / "field-logs"
    pending_dir = state_root / "pending"
    dev = swim_cos._get_or_create_device_id(state_root, create=True)
    swim_cos._collect_run_dir(state_root, pending_dir, dev, run_dir, final=False)

    staged = list(pending_dir.glob("*.pending"))
    assert len(staged) == 3  # run.json + launcher.log + 01-server.stdout.log

    # Deliver with fake in-memory COS store
    uploaded: dict[str, dict] = {}

    class FakeStore:
        def put_json(self, rel: str, obj: dict, *, forbid_overwrite: bool = True):
            assert forbid_overwrite is True
            uploaded[rel] = obj

    stop = threading.Event()
    _, sent, rem, errs = swim_cos._deliver_pending_logs(
        state_root, pending_dir, dev, FakeStore(), "b", "r", "p/", stop
    )
    assert sent == 3 and rem == 0 and errs == 0
    assert any(k.endswith(".json") and "/run.json/" in k for k in uploaded)
    run_body = next(v for k, v in uploaded.items() if "/run.json/" in k)
    assert "C:\\secret" not in json.dumps(run_body)
    out_body = next(v for k, v in uploaded.items() if "/01-server.stdout.log/" in k)
    assert out_body["records"] == ["[Record] 开始录制 20261230_170000_000"]

    # Re-collecting with no new lines stages 0 new batches (byte-cursor idempotency)
    swim_cos._collect_run_dir(state_root, pending_dir, dev, run_dir, final=False)
    assert list(pending_dir.glob("*.pending")) == []
