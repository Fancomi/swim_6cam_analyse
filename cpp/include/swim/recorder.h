// 原分辨率 H.264 写出器 + 现场人数自动录制器（视频与逐帧分析严格对齐）。
//
// 仿照 lidar_projects 吊环录制状态机：
//   - 默认 >= 3 人持续 0.5 秒触发开始录制，人数降到 < 3 人且连续超过容错时间
//     （默认 10 秒）后安全停录；期间恢复 >= 3 人则清零倒计时、不断片。
//   - 每次录制落成一个独立会话目录 <dir>/<YYYYMMDD_HHMMSS_mmm>/：
//       video.mp4       原分辨率 H.264 干净画布（限码率 25M / bufsize 50M / +faststart）
//       analysis.jsonl  逐帧与 video.mp4 一一对齐的完整框/道号/划水/速度/关键点
//       summary.json    本段录制的统计摘要与泳池元数据
//       session.json    最后原子写入的完结标记（terminal=true），供后台 COS 助手发现上传
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "swim/common.h"
#include "swim/proc.h"
#include "swim/stats.h"

namespace swim {

/// 原分辨率 H.264 写出器（主线编码：libx264 veryfast + crf 23 + maxrate + faststart）。
/// 优先走独立 ffmpeg 管道（128 MB 缓冲，多线程与 GPU 推理并行）；
/// 仅当 PATH 里找不到 ffmpeg 时才回退 OpenCV VideoWriter。
class VideoWriter {
 public:
  /// max_bitrate_mbps > 0 时启用 VBR 码率上限（如 25 -> -maxrate 25M -bufsize 50M），
  /// 防止泳池高频水波纹把恒定画质模式的码率拉爆。
  /// playback_path 非空且画布宽度 > 2560 时，在同一 ffmpeg 进程中同步输出一份
  /// 2560 宽（<=4096，确保浏览器 GPU 硬件解码）无 B 帧短 GOP 流畅回放代理。
  VideoWriter(const std::string& path, int w, int h, double fps,
              int max_bitrate_mbps = 25, const std::string& playback_path = "");
  ~VideoWriter() = default;

  VideoWriter(const VideoWriter&) = delete;
  VideoWriter& operator=(const VideoWriter&) = delete;

  void write(const cv::Mat& m);
  /// 显式关闭并校验 ffmpeg 退出码（确保 moov atom 完整写入）。
  void close();

  int64_t frames() const { return frames_; }

 private:
  cv::VideoWriter       w_;
  std::unique_ptr<Proc> pipe_;
  size_t                bytes_ = 0;
  int64_t               frames_ = 0;
};

struct RecordOptions {
  bool        enabled           = false;
  std::string dir               = "local_data/sessions";
  int         min_persons       = 3;      // 触发录制的在场真检出人数下限
  double      grace_sec         = 10.0;   // 人数不足时的容错等待时长（秒）
  double      start_confirm_sec = 0.5;    // 连续满足人数阈值多久才正式开录（防单帧误检）
  int         bitrate_mbps      = 25;     // 原分辨率 H.264 码率上限（Mbps）
  double      segment_sec       = 300.0;  // 连续录制分段时长（秒，默认 300s=5 分钟，0=不分段）
};

/// 自动 + 手动会话录制器（支持异步无缝分段，不阻塞跟踪与分析流水线）。
/// on_frame() 与 finish() 仅在 Pipeline 后处理线程调用；
/// request_*() / set_auto_enabled() / status_json() / want_full_frame() 可跨线程调用。
class AutoRecorder {
 public:
  AutoRecorder(const RecordOptions& opt, int w, int h, double fps,
               float ppm, float kpt_thr);
  ~AutoRecorder();

  AutoRecorder(const AutoRecorder&) = delete;
  AutoRecorder& operator=(const AutoRecorder&) = delete;

  /// 每帧调用（在后处理线程，board.update() 之后、任何原地画框之前）。
  /// bgr 允许为 nullptr（待机时跳过 D2H）；真正开录后仅在收到原分辨率帧时写帧。
  void on_frame(const FrameResult& fr, const StatsBoard& board);

  /// 退出前收尾当前录制并等待后台封口线程完成（写完 moov、summary.json 与 session.json）。幂等。
  void finish();

  /// 当前是否需要 Pipeline 回传完整原分辨率帧（推理线程无锁读取）。
  bool want_full_frame() const { return need_full_.load(std::memory_order_relaxed); }
  bool is_recording() const { return recording_.load(std::memory_order_relaxed); }
  bool auto_enabled() const { return auto_on_.load(std::memory_order_relaxed); }

  // ── 网页/HTTP 线程控制接口 ──────────────────────────────────────────────
  void request_manual_start();
  void request_manual_stop();
  void set_auto_enabled(bool on);
  std::string status_json() const;

 private:
  struct TrackRec {
    int   strokes_start = 0;
    int   strokes_end   = 0;
    float vmax          = 0.f;
    float last_speed    = 0.f;
    int   lane          = 0;
    int   slot          = 0;
    int   frames        = 0;
  };

  /// 交给后台封口线程的待收尾分段：让 ffmpeg -movflags +faststart 完全脱离主分析线程，
  /// 切段时零卡顿、零丢帧，保证 Tracker 与 StatsBoard 的轨迹/划水/速度 100% 连贯。
  struct PendingClose {
    std::string                  sid;
    std::string                  dir;
    std::string                  trigger;
    std::string                  reason;
    std::string                  run_id;
    int                          segment_index    = 1;
    std::string                  prev_sid;
    std::string                  next_sid;
    bool                         is_final         = true;
    int64_t                      started_ms       = 0;
    int64_t                      ended_ms         = 0;
    int64_t                      n_frames         = 0;
    int64_t                      run_frame_offset = 0;
    int64_t                      first_src_frame  = -1;
    int64_t                      last_src_frame   = -1;
    std::unique_ptr<VideoWriter> writer;
    std::ofstream                jsonl;
    std::map<int, TrackRec>      tracks;
  };

  void start_session(const char* trigger, const std::string& pre_sid = "",
                     bool continue_run = false);
  void enqueue_close(const char* reason, const std::string& next_sid, bool is_final);
  void stop_session(const char* reason);
  void rollover_session();
  void write_aligned_frame(const FrameResult& fr, const StatsBoard& board);
  void sync_status();
  void finalizer_loop();
  void finalize_one(PendingClose&& job);

  RecordOptions opt_;
  int           w_ = 0, h_ = 0;
  double        fps_ = 30.0;
  float         ppm_ = 100.f, kpt_thr_ = 0.4f;

  // 状态机（仅后处理线程写）
  bool        active_           = false;
  bool        manual_           = false;
  double      above_sec_        = 0.0;
  double      below_sec_        = 0.0;
  int         last_n_real_      = 0;

  // 当前连续场次（run）与当前分段资源
  std::string                  sid_;
  std::string                  last_sid_;
  std::string                  sess_dir_;
  std::string                  trigger_;
  std::string                  run_id_;
  int                          seg_index_        = 1;
  std::string                  prev_sid_;
  int64_t                      run_frame_offset_ = 0;
  int64_t                      started_ms_       = 0;
  int64_t                      rec_frames_       = 0;
  int64_t                      first_src_frame_  = -1;
  int64_t                      last_src_frame_   = -1;
  std::unique_ptr<VideoWriter> writer_;
  std::ofstream                jsonl_;
  std::map<int, TrackRec>      tracks_;

  // 后台异步封口线程（避免 ffmpeg faststart 重写阻断实时跟踪）
  std::mutex              fin_mu_;
  std::condition_variable fin_cv_;
  std::deque<PendingClose> fin_q_;
  bool                    fin_stop_ = false;
  bool                    fin_busy_ = false;
  std::thread             fin_th_;

  // 跨线程原子与命令槽
  std::atomic<bool> auto_on_{false};
  std::atomic<bool> recording_{false};
  std::atomic<bool> need_full_{false};
  std::atomic<int>  pending_cmd_{0};    // 0=无, 1=手动开录, 2=手动停录
  std::atomic<int>  completed_{0};

  mutable std::mutex mu_;
  std::string        cached_status_;
};

}  // namespace swim
