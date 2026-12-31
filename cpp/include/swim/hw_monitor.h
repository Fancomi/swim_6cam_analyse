// 硬件与网络链路监控（完全独立于主推理/录制/播放线程，仅读系统接口做诊断与告警）。
//
// 监控内容：
//   1. 相机所在网卡的物理协商速率（检测千兆降百兆/断开，如网线不良或端口异常）；
//   2. 若相机接入 USB 网卡，查询其 USB 枚举总线速率（检测 USB 3.0 异常降为 USB 2.0）；
//   3. 相机网卡实时接收吞吐（Mbps）与错包/丢包增量；
//   4. 近 5 分钟相机断流重连风暴计数；
//   5. 端到端滑动窗口真实帧率（对比标称帧率，检测持续掉帧）。
//
// 设计原则：
//   - 后台独立线程每 5 秒轮询一次，退出时 <1ms 唤醒停止；
//   - 任何系统 API 失败均内部吸收降级，绝不抛异常、绝不影响主业务流水线；
//   - 告警结果同步写入 /api/health JSON 与标准输出日志（自动进入现场脱敏日志上云）。
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace swim {

class HardwareMonitor {
 public:
  /// live: 至少有一路直播相机流时才启用网口速率/USB2/重连/掉帧告警（离线视频测试不误报）
  /// stream_uris: 直播相机地址列表，用于自动匹配同网段网卡
  /// target_fps: 期望运行帧率（用于判断端到端真实帧率是否异常偏低）
  /// reconnects_fn: 无锁读取累计断线重连次数的回调
  HardwareMonitor(bool live, std::vector<std::string> stream_uris,
                  double target_fps, std::function<int64_t()> reconnects_fn);
  ~HardwareMonitor();

  HardwareMonitor(const HardwareMonitor&) = delete;
  HardwareMonitor& operator=(const HardwareMonitor&) = delete;

  /// 主分析线程每完成一帧调用（仅一次原子写，零锁零开销）。
  void on_frame(int64_t total_frames) noexcept {
    frames_.store(total_frames, std::memory_order_relaxed);
  }

  /// 线程安全返回最新硬件健康 JSON（供 /api/health，读取缓存快照 <0.01ms）。
  std::string health_json() const;

  /// 线程安全返回一行紧凑摘要（拼入 5 分钟 [Health] 心跳日志）。
  std::string compact_status() const;

  void stop() noexcept;

 private:
  struct Sample {
    double  ms         = 0.0;
    int64_t frames     = 0;
    int64_t reconnects = 0;
  };

  void loop();
  void poll_once(double now_ms_val, bool first_probe);

  bool                     live_ = false;
  double                   target_fps_ = 30.0;
  std::vector<uint32_t>    cam_ips_;          // 相机 IPv4（主机字节序）
  std::function<int64_t()> reconnects_fn_;
  double                   start_ms_ = 0.0;

  std::atomic<int64_t>     frames_{0};
  std::thread              worker_;
  std::mutex               stop_mu_;
  std::condition_variable  stop_cv_;
  bool                     stop_ = false;

  // 仅 worker_ 线程访问的时序状态
  std::deque<Sample> samples_;
  uint64_t           prev_luid_ = 0;
  double             prev_nic_ms_ = 0.0;
  uint64_t           prev_in_octets_ = 0;
  uint64_t           prev_in_err_ = 0;
  int                fps_low_streak_ = 0;
  std::string        last_alert_sig_;
  double             last_alert_log_ms_ = 0.0;
  bool               had_alerts_ = false;

  mutable std::mutex snap_mu_;
  std::string        health_json_;
  std::string        compact_status_;
};

}  // namespace swim
