# Plan A（原相机）RTMPose-m 游泳关键点（COCO17）纯推理配置。
#
# 模型结构、输入尺寸（192x256）与预处理流水线和 Plan C 完全相同，区别仅在于
# --pose-checkpoint 指向原相机权重（weights/rtmpose_m_swim.pth）。
# 直接继承 rtmpose-m_canvas-192x256.py，避免维护两份一模一样的配置。
_base_ = ['./rtmpose-m_canvas-192x256.py']
