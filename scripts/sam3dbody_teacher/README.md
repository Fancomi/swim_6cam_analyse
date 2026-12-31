# SAM 3D Body 离线教师与画布 RTMPose-m 蒸馏管线

本目录实现以 **Meta 官方原版 SAM 3D Body（DINOv3 ViT-H/16+ + Body Decoder + MHR LOD1, bf16）** 为离线教师的关键点伪标注与学生蒸馏链路，用于持续强化线上实时部署的 **Plan C 画布版 RTMPose-m（192×256 SimCC）**。

## 管线架构

1. **多源离线教师生成（`generate_teacher_coco.py`）**
   - **`6cam` 模式（主力高精度源）**：同步 6 路 4K 原片 + 拼接全景画布 + `configs/pool_mesh.json`。先自动校验 6 路相机顺序与帧对齐相关性（低于阈值直接中断），再用检测框映射到最清晰单路 4K 原图（像素面积平均放大 2.7×）运行官方原版 SAM 3D Body，最后经标定网格将 `MHR70 → COCO17` 2D 关键点反投影回画布坐标。若泳者骑在拼接缝上导致单机网格覆盖不全（`<12/12` 且面积倍率 `<1.0×`），自动回退到画布版推理以消除半框截断。
   - **`canvas_gt` 模式（新场馆泛化补充源）**：读取人工/已审核真值框的全景数据（例如带中央白浮线的现场实录），过滤画布极端边缘挤压目标后直接运行官方原版 SAM 3D Body 画布版。
   - **防脑补质量门控**：因为 SAM 3D Body 不提供逐点 2D 置信度，所有候选样本必须通过四重过滤（最小框面积、纯白水花防护、3D 解剖肩宽/躯干合理性、框内关键点覆盖率与网格反投影完整度），并自动输出抽检拼图与审计 JSON。

2. **画布学生蒸馏训练（`train_rtmpose_student.py`）**
   - 直接按 `configs/rtmpose-m_canvas-192x256.py` 构建原版 `RTMPose-m`，复用 `mmpose` 原生 `SimCCLabel`、`get_warp_matrix` 与 `KLDiscretLoss(beta=10.0, label_softmax=True)`，保证输出 logit 尺度与 C++ TensorRT 置信度阈值（`0.40`）完全一致。
   - 预缓存扩边单人裁切图提升 GPU 吞吐；训练期加入适合正俯视泳姿的 **±180° 旋转、水平翻转、尺度位移、水花/反光光度扰动与 EMA**；产出 `.pth` 完整保留 `meta.dataset_meta`，可直接用于 Python 推理与 `cpp/tools/export_onnx.py` 导出。

## 典型用法

```bash
# 1) 生成 SAM 3D Body 离线教师 COCO17 数据集与抽检拼图
python scripts/sam3dbody_teacher/generate_teacher_coco.py \
  --manifest /path/to/teacher_manifest.json \
  --sam-repo /path/to/sam3dbody-ft \
  --yolo-model weights/yolo_swim_detect.pt \
  --out-dir /path/to/teacher_coco \
  --batch-size 24

# 2) 从现有 Plan C 热启动并蒸馏训练画布版 RTMPose-m
python scripts/sam3dbody_teacher/train_rtmpose_student.py \
  --data-dir /path/to/teacher_coco \
  --pose-config configs/rtmpose-m_canvas-192x256.py \
  --init-ckpt weights/plans/planC_rtmpose_m_canvas.pth \
  --out-dir /path/to/run_dir \
  --epochs 40 --batch-size 128 --lr 5e-4
```
