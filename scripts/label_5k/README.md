# 六路全景泳者 5,000 帧固定抽图与无代理 `duagy` 并发标注管线

本目录为标准化的可断点续跑数据生产管线，负责从多源泳池视频/图像中按比例抽取 `2560×1076`（4:4:4 JPG）全景画布、切分 `3×1` 横向重叠块、调用无代理 `duagy` 并发子进程自动标框并做跨缝合并、落盘标准 YOLO 标签、统计精确 Token 消耗及做全量质检。

## 核心步骤

1. **多源抽图与六路拼接**（Windows OpenCV 环境）：
   ```bash
   python scripts/label_5k/extract_sources.py --source all_ready --count-0730 1126
   python scripts/label_5k/extract_sources.py --source cos1229 --count-cos 3700
   ```
   - 历史全景图全量纳管；`20260730` 后半段六路 4K 原视频按预烘查找表逐帧对齐拼接；COS 长视频依据实时轨迹日志按“均匀底盘 + 断跟/池壁/低置信难例 + 稀疏负样本”分层抽取。

2. **3×1 重叠切块**（Windows OpenCV 环境）：
   ```bash
   python scripts/label_5k/slice_tiles.py --dataset-root data/swim_5k_dataset --cols 3 --rows 1 --overlap-x 180
   ```

3. **无代理 `duagy` 并发标注**（WSL Linux `python3`，自动剥离代理环境变量并以 `--upstream-proxy off` 启动）：
   ```bash
   python3 scripts/label_5k/run_duagy_labeler.py \
     --dataset-root data/swim_5k_dataset \
     --grid 3x1 --model gemini-4-neon-low --effort low \
     --batch-size 4 --workers 20 --sources all
   ```
   - 每张校验通过后原子写入 JSON 与标准 YOLO `.txt` 并自动清理对应临时切片，同时逐批追加精确 Token 账单至 `token_usage.jsonl` 与汇总文件 `token_summary.json`。支持随时中断与无缝断点续跑。

4. **全量完整性与质量复核**（Windows OpenCV 环境）：
   ```bash
   python scripts/label_5k/audit_and_summarize.py --dataset-root data/swim_5k_dataset
   ```
