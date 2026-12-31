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

#include <array>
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
#include <vector>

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
  int         min_persons       = 3;      // 触发录制的在场有效人数下限
  int         min_valid_kpts    = 4;      // 计入自动录制触发人数所需最少有效人体关键点数（挡掉纯反光0关键点误检）
  double      grace_sec         = 10.0;   // 人数不足时的容错等待时长（秒）
  double      start_confirm_sec = 0.5;    // 连续满足人数阈值多久才正式开录（防单帧误检）
  int         bitrate_mbps      = 25;     // 原分辨率 H.264 码率上限（Mbps）
  double      segment_sec       = 300.0;  // 连续录制分段时长（秒，默认 300s=5 分钟，0=不分段）
};

/// 自动 + 手动会话录制器（独立缓冲队列 + 独立写盘线程 + 独立封口线程）。
///
/// 彻底解耦设计：
///   - on_frame() 运行在后处理线程：只跑轻量状态机并把原图+对齐分析打包塞入有界缓冲队列，
///     绝不阻塞、绝不抛异常；写盘来不及时成对丢弃视频与分析帧，保证 1:1 严格对齐且
///     不拖垮实时分析与看板推流。
///   - 独立写盘线程（rec_th_）负责开关分段、ffmpeg 编码与 jsonl 写入，自带磁盘空间保护、
///     双流失败自动降级单流、写错隔离受损分段并指数退避自愈重开新段。
///   - 独立封口线程（fin_th_）异步执行 ffmpeg +faststart 收尾与原子写入 session.json。
class AutoRecorder {
 public:
  AutoRecorder(const RecordOptions& opt, int w, int h, double fps,
               float ppm, float kpt_thr, bool live = false);
  ~AutoRecorder();

  AutoRecorder(const AutoRecorder&) = delete;
  AutoRecorder& operator=(const AutoRecorder&) = delete;

  /// 每帧调用（在后处理线程，board.update() 之后、任何原地画框之前）。
  /// 异常安全：内部捕获全部异常，永不拖垮主分析线程。
  void on_frame(const FrameResult& fr, const StatsBoard& board) noexcept;

  /// 退出前收尾当前录制并等待写盘线程与封口线程优雅完成。幂等。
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
  static constexpr size_t   kRecQueueCap  = 12;                     // 有界录制缓冲帧数（~0.4s 突发吸收）
  static constexpr uint64_t kMinFreeBytes = 2ULL * 1024 * 1024 * 1024;  // 磁盘低于 2 GB 自动保护暂停

  struct TrackRec {
    int   strokes_start = 0;
    int   strokes_end   = 0;
    float vmax          = 0.f;
    float last_speed    = 0.f;
    int   lane          = 0;
    int   slot          = 0;
    int   frames        = 0;
  };

  /// 后处理线程打包好的单人分析快照（避免写盘线程跨线程访问 StatsBoard）。
  struct RecPerson {
    int   track_id = -1;
    int   lane     = 0;
    int   slot     = 0;
    int   lost     = 0;
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0, conf = 0;
    int   strokes  = 0;
    float speed    = 0.f;
    std::array<float, kNumKpts * 2> kpts{};
    std::array<float, kNumKpts>     scores{};
  };

  /// 交给独立写盘线程的有序事件（控制命令绝不丢弃，视频+分析帧按有界队列成对丢弃）。
  struct RecItem {
    enum class Kind { Start, Frame, Stop };
    Kind                    kind      = Kind::Frame;
    std::string             text;       // Start=trigger, Stop=reason
    int64_t                 src_frame = -1;
    int64_t                 ts_ms     = 0;
    int                     n_real    = 0;
    std::vector<uint8_t>    bgr;
    std::vector<RecPerson>  persons;
  };

  /// 交给后台封口线程的待收尾分段：让 ffmpeg -movflags +faststart 完全脱离写盘与主分析线程。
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
    bool                         faulted          = false;  // 写入中途异常的分段：严禁标记 complete 供上传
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

  /// 供 status_json() 按需拼装的线程安全快照（仅状态变化/每秒查询时加锁，零热路径开销）。
  struct StatusSnap {
    bool        logical_active   = false;
    bool        writer_active    = false;
    bool        manual           = false;
    bool        healthy          = true;
    bool        recovering       = false;
    int         n_real           = 0;
    double      below_sec        = 0.0;
    std::string sid;
    std::string run_id;
    int         seg_index        = 0;
    int64_t     rec_frames       = 0;
    int64_t     run_frame_offset = 0;
    double      disk_free_gb     = -1.0;
    std::string last_error;
  };

  // 后处理线程入队工具
  void enqueue_control(RecItem::Kind kind, const char* text);
  bool enqueue_frame(const FrameResult& fr, const StatsBoard& board);

  // 独立写盘线程方法（仅 rec_th_ 调用）
  void writer_loop();
  bool try_open_session(const char* trigger, const std::string& pre_sid,
                        bool continue_run);
  void enqueue_close(const char* reason, const std::string& next_sid,
                     bool is_final, bool faulted);
  void handle_write_error(const std::string& err);
  void rollover_session(const char* reason = "segment_rollover");
  void write_aligned_frame(const RecItem& item);
  void recycle_buf(std::vector<uint8_t>&& buf);
  void update_writer_snap();

  // 后台异步封口线程方法（仅 fin_th_ 调用）
  void finalizer_loop();
  void finalize_one(PendingClose&& job);

  RecordOptions opt_;
  int           w_ = 0, h_ = 0;
  double        fps_ = 30.0;
  float         ppm_ = 100.f, kpt_thr_ = 0.4f;
  bool          live_ = false;
  size_t        frame_bytes_ = 0;

  // 触发状态机（仅后处理线程写）
  bool        logical_active_   = false;
  bool        manual_           = false;
  double      above_sec_        = 0.0;
  double      below_sec_        = 0.0;
  double      last_frame_ms_    = 0.0;
  int         last_n_real_      = 0;
  double      last_drop_log_ms_ = 0.0;

  // 当前连续场次（run）与当前分段资源（仅 rec_th_ 独占访问）
  bool                         want_recording_   = false;
  bool                         session_open_     = false;
  bool                         recovering_       = false;
  bool                         writer_healthy_   = true;
  double                       retry_after_ms_   = 0.0;
  int                          backoff_ms_       = 2000;
  double                       disk_free_gb_     = -1.0;
  std::string                  last_error_;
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

  // 独立录制缓冲队列与缓冲池（后处理线程生产 -> rec_th_ 消费）
  std::mutex                       rec_mu_;
  std::condition_variable          rec_cv_;
  std::deque<RecItem>              rec_q_;
  std::vector<std::vector<uint8_t>> free_bufs_;
  size_t                           queued_frames_ = 0;
  bool                             rec_stop_      = false;
  std::thread                      rec_th_;

  // 后台异步封口线程（rec_th_ 生产 -> fin_th_ 消费）
  std::mutex               fin_mu_;
  std::condition_variable  fin_cv_;
  std::deque<PendingClose> fin_q_;
  bool                     fin_stop_ = false;
  bool                     fin_busy_ = false;
  std::thread              fin_th_;

  // 跨线程原子与命令槽
  std::atomic<bool>    auto_on_{false};
  std::atomic<bool>    recording_{false};
  std::atomic<bool>    need_full_{false};
  std::atomic<int>     pending_cmd_{0};    // 0=无, 1=手动开录, 2=手动停录
  std::atomic<int>     completed_{0};
  std::atomic<int64_t> dropped_frames_{0};
  std::atomic<int64_t> restarts_{0};
  std::atomic<size_t>  queue_depth_{0};
  std::atomic<bool>    finished_{false};

  mutable std::mutex mu_;
  StatusSnap         snap_;
};

}  // namespace swim
