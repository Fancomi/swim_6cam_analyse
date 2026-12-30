"""将 cpp/tools/swim_cos.py 打包成独立单文件 swim_cos.exe（交付机零 Python 依赖）。

凭证复用（不落库、不复制明文）：
  自动读取本机 lidar_projects/apps/cos_common/_deployment.py（可用 SWIM_LIDAR_REPO 指定），
  在临时构建目录中以 swim_cos_deployment.py 打包进 exe；构建结束自动清理临时文件。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "cpp" / "tools" / "swim_cos.py"


def find_lidar_deployment(lidar_repo: Path | None) -> Path:
    candidates = []
    if lidar_repo is not None:
        candidates.append(lidar_repo)
    if os.environ.get("SWIM_LIDAR_REPO"):
        candidates.append(Path(os.environ["SWIM_LIDAR_REPO"]))
    for anc in ROOT.parents:
        candidates.append(anc / "Lidar" / "lidar_projects")
        candidates.append(anc / "lidar_projects")
    for repo in candidates:
        p = repo / "apps" / "cos_common" / "_deployment.py"
        if p.is_file():
            return p
    raise FileNotFoundError(
        "未找到本机 lidar_projects 的本地 COS 凭证模块（请先在 lidar_projects 刷新凭证，"
        "或用 --lidar-repo / SWIM_LIDAR_REPO 指定仓库目录）"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "cpp" / "build" / "Release")
    parser.add_argument("--lidar-repo", type=Path, default=None)
    args = parser.parse_args()

    dep_src = find_lidar_deployment(args.lidar_repo)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "swim_cos.exe"

    with TemporaryDirectory(prefix="swim-cos-build-") as td:
        stage = Path(td)
        # 将 lidar_projects 的混淆凭证模块拷到临时目录供 PyInstaller 打包（绝不落入本仓库）
        shutil.copy2(dep_src, stage / "swim_cos_deployment.py")
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--onefile", "--console",
            "--name", "swim_cos",
            "--distpath", str(stage / "dist"),
            "--workpath", str(stage / "work"),
            "--specpath", str(stage),
            "--paths", str(stage),
            "--hidden-import", "swim_cos_deployment",
            str(ENTRY),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        built = stage / "dist" / "swim_cos.exe"
        # 验证产物 CLI 正常
        subprocess.run([str(built), "upload", "watch", "--help"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([str(built), "update", "check", "--help"], check=True, stdout=subprocess.DEVNULL)
        os.replace(built, target)
    print(f"[build_cos] ok: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
