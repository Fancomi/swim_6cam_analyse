#!/usr/bin/env bash
# 交接打包：把「从 build 到 dist」的产物打成一个 zip，交给接手方。
#
#   包含（解压后与仓库根合并）：
#     cpp/build/Release/   已编译 swim_analyse.exe 与其运行期 DLL
#     cpp/models/          detect/pose 的 ONNX、sm89 TRT engine、stitch.lut
#     dist/                全能包 swim_analyse/ + 增量包 swim_analyse_update/ + manifest
#     weights/             Git LFS 权重的兜底拷贝（445M；clone 后 git lfs pull 也有）
#     交接说明.txt         zip 根下的 README（UTF-8 带 BOM + CRLF；文件名必须 ASCII，
#                         Git Bash 以 UTF-8 传中文参数给 Windows bsdtar，写进 zip
#                         会变成乱码文件名，故用 README_handoff.txt）
#
#   排除（接手方另有渠道）：
#     源码（走 GitHub）、data/（输入视频，不含）、.venv（install.sh 重建）、
#     TRT / vcpkg 工具链（对方自备）。
#
# 用法：
#   bash scripts/zip.sh                # 输出到 ../swim_6cam_analyse_handoff.zip
#   bash scripts/zip.sh /path/x.zip    # 指定输出路径
#
# 压缩用 Windows 自带 tar.exe（bsdtar），级别 store：内容里 engine/onnx/pt/lut
# 已是压缩或不可压格式，deflate 省不了几百 MB 却要多等几分钟。要压就改
#   ZOPT="--options zip:compression=deflate"  （首行默认值那里）。
# bsdtar 是 Windows 进程，所有路径（含临时目录）必须 cygpath -m 转成 D:/x 形式。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${1:-$ROOT/../swim_6cam_analyse_handoff.zip}"
TAR="/c/Windows/System32/tar.exe"
ZOPT="--options zip:compression=store"

# ── 前置检查 ──────────────────────────────────────────────────────────────
[ -x "$TAR" ] || { echo "[error] $TAR not found - no bsdtar to write a zip"; exit 1; }
[ -f cpp/build/Release/swim_analyse.exe ] || {
  echo "[error] cpp/build/Release/swim_analyse.exe missing - run scripts/build.bat first"; exit 1; }
[ -d cpp/models ] || { echo "[error] cpp/models missing - run scripts/build.bat first"; exit 1; }
[ -d dist/swim_analyse ] && [ -d dist/swim_analyse_update ] || {
  echo "[error] dist/swim_analyse or dist/swim_analyse_update missing - run scripts/dist.bat first"; exit 1; }
for f in weights/yolo_swim_detect.pt weights/rtmpose_m_swim.pth \
         weights/plans/planB_yolo26x_pose_canvas.pt weights/plans/planC_rtmpose_m_canvas.pth; do
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -lt 1000 ]; then
    echo "[warn] $f 看起来是 Git LFS 指针（<1KB）。先跑 git lfs pull 再打包，否则包里是废文件。" >&2
  fi
done

# ── 生成交接说明（UTF-8 带 BOM + CRLF，见 docs/windows.md 的 .txt 约定）──────
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
README="$STAGE/README_handoff.txt"
printf '\xEF\xBB\xBF' > "$README"
sed 's/$/\r/' <<'EOF' >> "$README"
swim_6cam_analyse 交接包（build -> dist 产物，不含源码与数据）
============================================================

本 zip 只含「从构建到交付包」的产物。源码在 GitHub（含 Git LFS 权重），
数据（data/ 输入视频）与构建工具链（TensorRT / vcpkg）都不在此包内。

包内内容（解压后覆盖到仓库根即可）：
  cpp/build/Release/  已编译 swim_analyse.exe 与其运行期 DLL（需自备 TRT）
  cpp/models/         detect/pose 的 ONNX、sm89 TRT engine、stitch.lut
  dist/swim_analyse/  全能交付包：零安装，自带 nvinfer/ffmpeg/engine，
                      双击 run_1cam.bat / run_6cam.bat / run_6cam_web.bat 即可跑
  dist/swim_analyse_update/  增量包 + update.bat（小更新用）
  weights/            Git LFS 权重的兜底拷贝（clone 后 git lfs pull 也能拿到）

接手方还需要（都不在本包）：
  1) data/ 输入视频。默认画布是 data/20260730/merged_3000f.mp4，六路原片是
     SWIM_CAM_DIR 指向的目录。用自己的数据时设：
       set SWIM_CANVAS=<全景 mp4>    （web.bat / preview.bat / analyse.bat 默认源）
       set SWIM_CAM_DIR=<六路片段目录>
  2) 构建工具链（要重新构建时）：VS2022 + CUDA + CMake + TensorRT 10.11 +
     vcpkg(OpenCV)。build.bat 里工具链默认路径是本机写死的，对方请设：
       set SWIM_TRT_ROOT=<TensorRT-10.11 根>
       set SWIM_VCPKG=<vcpkg 根>
     运行 dev 版 exe 还要 set SWIM_TRT_LIB=<TRT lib 目录>（env.bat 用）；
     dist 全能包自带 nvinfer，不需要。
  3) Python 环境（仅「重新导出 ONNX / 烘 LUT / 跑 scripts/run.sh 参考链路」时）：
       bash scripts/install.sh
     已导出好的 ONNX 和烘好的 LUT 都在 cpp/models/ 里，不重构建就无需 Python。
  4) 显卡架构：包内 engine 是 sm89（RTX 40xx）现烘的；换架构时首次运行会用
     ONNX 现烘新 engine（几分钟），ONNX 已随包提供。
EOF

# ── 打 zip ────────────────────────────────────────────────────────────────
ROOT_W="$(cygpath -m -a "$ROOT")"
OUT_W="$(cygpath -m -a "$OUT")"
STAGE_W="$(cygpath -m "$STAGE")"

echo "==> 打包中（store 压缩，约 3.9G 源数据，几十秒）"
echo "    输出: $OUT"
"$TAR" -a -cf "$OUT_W" $ZOPT \
  -C "$ROOT_W" cpp/build/Release cpp/models dist weights \
  -C "$STAGE_W" README_handoff.txt || { rm -f "$OUT_W"; echo "[error] tar failed - partial zip removed"; exit 1; }

echo "==> 完成"
"$TAR" -tf "$OUT_W" | head -n 8 || true   # head 早关管道会让 tar 收 SIGPIPE，兜一下
echo "    共 $("$TAR" -tf "$OUT_W" | wc -l) 项"
du -h "$OUT"
echo "==> 打包就绪。记得向接手方说明：源码走 GitHub，data/ 与工具链另给。"
