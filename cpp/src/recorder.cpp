#include "swim/recorder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace swim {
namespace {

int64_t epoch_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

/// 生成严格递增的本地时间会话 ID：YYYYMMDD_HHMMSS_mmm（与 lidar_projects 录制会话一致）。
std::string make_session_id(const std::string& base_dir,
                            const std::string& min_sid = "") {
  using namespace std::chrono;
  namespace fs = std::filesystem;
  auto now = system_clock::now();
  for (int bump = 0; bump < 2000; ++bump) {
    const auto tp = now + milliseconds(bump);
    const auto ms = duration_cast<milliseconds>(tp.time_since_epoch()).count() % 1000;
    const std::time_t tt = system_clock::to_time_t(tp);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif
    char buf[32];
    snprintf(buf, sizeof buf, "%04d%02d%02d_%02d%02d%02d_%03d",
             tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
             tm.tm_hour, tm.tm_min, tm.tm_sec, int(ms < 0 ? ms + 1000 : ms));
    std::string sid = buf;
    if ((!min_sid.empty() && sid <= min_sid) || fs::exists(fs::path(base_dir) / sid))
      continue;
    return sid;
  }
  throw std::runtime_error("无法生成唯一录制会话 ID");
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (c < 0x20) {
          char hex[8];
          snprintf(hex, sizeof hex, "\\u%04x", c);
          out += hex;
        } else {
          out.push_back(char(c));
        }
    }
  }
  return out;
}

void write_atomic_file(const std::filesystem::path& target, const std::string& content) {
  namespace fs = std::filesystem;
  const fs::path tmp = target.string() + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    SWIM_CHECK(f.good(), "无法写入 " + tmp.string());
    f.write(content.data(), std::streamsize(content.size()));
    f.flush();
    SWIM_CHECK(f.good(), "写入未完成 " + tmp.string());
  }
  std::error_code ec;
  fs::remove(target, ec);
  fs::rename(tmp, target);
}

}  // namespace

// ── VideoWriter ─────────────────────────────────────────────────────────────
VideoWriter::VideoWriter(const std::string& path, int w, int h, double fps,
                         int max_bitrate_mbps, const std::string& playback_path) {
  char rate_args[128] = "";
  if (max_bitrate_mbps > 0) {
    snprintf(rate_args, sizeof rate_args,
             "-maxrate %dM -bufsize %dM ", max_bitrate_mbps, max_bitrate_mbps * 2);
  }
  const bool dual_pb = !playback_path.empty() && w > 2560;
  char cmd[2048];
  if (dual_pb) {
    // 原画 5002x2102 超过浏览器 H.264 硬件解码 4096 宽度上限（会退回纯 CPU 软解导致回放卡顿）。
    // 在同一 ffmpeg 进程里同步再出一路 2560 宽、1s GOP、无 B 帧的回放代理，既零等待又不影响 COS 归档原画。
    snprintf(cmd, sizeof cmd,
             "ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt bgr24 "
             "-s %dx%d -r %.4f -i - "
             "-filter_complex \"[0:v]split=2[hi][lo];[lo]scale=2560:-2:flags=fast_bilinear[pb]\" "
             "-map \"[hi]\" -c:v libx264 -preset veryfast -crf 23 -g 30 %s-pix_fmt yuv420p -movflags +faststart \"%s\" "
             "-map \"[pb]\" -c:v libx264 -preset ultrafast -crf 23 -g 30 -bf 0 -maxrate 8M -bufsize 16M -pix_fmt yuv420p -movflags +faststart \"%s\"",
             w, h, fps, rate_args, path.c_str(), playback_path.c_str());
  } else {
    snprintf(cmd, sizeof cmd,
             "ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt bgr24 "
             "-s %dx%d -r %.4f -i - -c:v libx264 -preset veryfast -crf 23 -g 30 "
             "%s-pix_fmt yuv420p -movflags +faststart \"%s\"",
             w, h, fps, rate_args, path.c_str());
  }
#ifndef _WIN32
  const bool has_ff = std::system("command -v ffmpeg >/dev/null 2>&1") == 0;
#else
  const bool has_ff = true;   // CreateProcessA 找不到 ffmpeg 会直接返回失败
#endif
  if (has_ff) {
    // 128 MB 写管道缓冲（约 4 帧 5002x2102）：吸收 x264 I 帧抖动，减少内核切换
    auto p = std::make_unique<Proc>(cmd, Proc::Mode::Write, 128u << 20);
    if (bool(*p)) {
      pipe_ = std::move(p);
      bytes_ = size_t(w) * h * 3;
      if (dual_pb)
        printf("[Writer] %s + playback.mp4 (原分辨率 %dx%d 限 %dM + 2560p 流畅代理, ffmpeg 双流)\n",
               path.c_str(), w, h, max_bitrate_mbps);
      else if (max_bitrate_mbps > 0)
        printf("[Writer] %s codec=libx264 (原分辨率 %dx%d 限 %dM, ffmpeg 管道)\n",
               path.c_str(), w, h, max_bitrate_mbps);
      else
        printf("[Writer] %s codec=libx264 (ffmpeg 管道)\n", path.c_str());
      fflush(stdout);
      return;
    }
  }
  for (const char* cc : {"avc1", "mp4v"}) {
    w_.open(path, cv::VideoWriter::fourcc(cc[0], cc[1], cc[2], cc[3]), fps,
            {w, h});
    if (w_.isOpened()) {
      printf("[Writer] %s codec=%s (opencv 回退；装 ffmpeg 到 PATH 可提速并输出 H.264)\n",
             path.c_str(), cc);
      fflush(stdout);
      return;
    }
  }
  SWIM_CHECK(false, "无法打开输出 " + path + "（ffmpeg 管道与 OpenCV 均失败）");
}

void VideoWriter::write(const cv::Mat& m) {
  if (!pipe_) {
    w_.write(m);
    ++frames_;
    return;
  }
  SWIM_CHECK(m.isContinuous(), "帧数据非连续，无法直接写管道");
  ++frames_;
  if (fwrite(m.data, 1, bytes_, pipe_->file()) == bytes_) return;
  throw std::runtime_error("写 ffmpeg 管道失败：第 " + std::to_string(frames_) +
                           " 帧短写，ffmpeg 退出码 " +
                           std::to_string(pipe_->close()) +
                           "（其 stderr 见上方；PATH 里有 ffmpeg 吗？）");
}

void VideoWriter::close() {
  if (!pipe_) {
    if (w_.isOpened()) w_.release();
    return;
  }
  // 最长等待 120 秒收尾写完 moov（5 分钟分段通常只需 2~8 秒），防死锁编码器永久挂死退出流程
  const int code = pipe_->close(120000);
  pipe_.reset();
  SWIM_CHECK(code == 0, "ffmpeg 编码进程退出码 " + std::to_string(code) +
                            "，视频可能不完整（已写 " +
                            std::to_string(frames_) + " 帧）");
}

// ── AutoRecorder ────────────────────────────────────────────────────────────
AutoRecorder::AutoRecorder(const RecordOptions& opt, int w, int h, double fps,
                           float ppm, float kpt_thr, bool live)
    : opt_(opt), w_(w), h_(h), fps_(fps > 0 ? fps : 30.0),
      ppm_(ppm), kpt_thr_(kpt_thr), live_(live),
      frame_bytes_(size_t(std::max(0, w)) * size_t(std::max(0, h)) * 3) {
  auto_on_.store(opt_.enabled, std::memory_order_relaxed);
  fin_th_ = std::thread([this] { finalizer_loop(); });
  rec_th_ = std::thread([this] { writer_loop(); });
}

AutoRecorder::~AutoRecorder() {
  try {
    finish();
  } catch (const std::exception& e) {
    fprintf(stderr, "[Record] 析构收尾异常: %s\n", e.what());
  } catch (...) {
  }
}

void AutoRecorder::request_manual_start() {
  pending_cmd_.store(1, std::memory_order_release);
  need_full_.store(true, std::memory_order_relaxed);
}

void AutoRecorder::request_manual_stop() {
  pending_cmd_.store(2, std::memory_order_release);
}

void AutoRecorder::set_auto_enabled(bool on) {
  auto_on_.store(on, std::memory_order_release);
}

std::string AutoRecorder::status_json() const {
  StatusSnap s;
  {
    std::lock_guard<std::mutex> lk(mu_);
    s = snap_;
  }
  const bool aon = auto_on_.load(std::memory_order_relaxed);
  const bool active = s.logical_active || s.writer_active;
  const char* state = s.recovering ? "recovering"
                    : active       ? "recording"
                    : aon          ? "armed"
                                   : "idle";
  const double dur = s.rec_frames / fps_;
  const double run_dur = active ? ((s.run_frame_offset + s.rec_frames) / fps_) : 0.0;
  const double grace_rem = (s.logical_active && !s.manual && s.below_sec > 0.0)
                               ? std::max(0.0, opt_.grace_sec - s.below_sec)
                               : -1.0;
  char buf[1280];
  snprintf(buf, sizeof buf,
           "{\"state\":\"%s\",\"recording\":%s,\"auto\":%s,\"manual\":%s,"
           "\"healthy\":%s,\"recovering\":%s,"
           "\"session_id\":\"%s\",\"run_id\":\"%s\",\"segment_index\":%d,"
           "\"segment_sec\":%.0f,\"frames\":%lld,\"duration_sec\":%.2f,"
           "\"run_duration_sec\":%.2f,\"n_real\":%d,\"min_persons\":%d,"
           "\"grace_sec\":%.1f,\"below_sec\":%.2f,\"grace_remaining\":%.2f,"
           "\"completed\":%d,\"queue_depth\":%zu,\"queue_cap\":%zu,"
           "\"dropped_frames\":%lld,\"restarts\":%lld,\"disk_free_gb\":%.2f,"
           "\"last_error\":\"%s\"}",
           state, active ? "true" : "false", aon ? "true" : "false",
           s.manual ? "true" : "false",
           s.healthy ? "true" : "false", s.recovering ? "true" : "false",
           json_escape(s.sid).c_str(),
           json_escape(active ? s.run_id : "").c_str(),
           active ? s.seg_index : 0, opt_.segment_sec,
           static_cast<long long>(s.rec_frames), dur, run_dur, s.n_real,
           opt_.min_persons, opt_.grace_sec, s.below_sec, grace_rem,
           completed_.load(std::memory_order_relaxed),
           queue_depth_.load(std::memory_order_relaxed), kRecQueueCap,
           static_cast<long long>(dropped_frames_.load(std::memory_order_relaxed)),
           static_cast<long long>(restarts_.load(std::memory_order_relaxed)),
           s.disk_free_gb,
           json_escape(s.last_error).c_str());
  return buf;
}

void AutoRecorder::update_writer_snap() {
  std::lock_guard<std::mutex> lk(mu_);
  snap_.writer_active    = session_open_;
  snap_.healthy          = writer_healthy_;
  snap_.recovering       = recovering_;
  snap_.sid              = sid_;
  snap_.run_id           = run_id_;
  snap_.seg_index        = seg_index_;
  snap_.rec_frames       = rec_frames_;
  snap_.run_frame_offset = run_frame_offset_;
  snap_.disk_free_gb     = disk_free_gb_;
  snap_.last_error       = last_error_;
}

void AutoRecorder::enqueue_control(RecItem::Kind kind, const char* text) {
  RecItem item;
  item.kind = kind;
  item.text = text ? text : "";
  {
    std::lock_guard<std::mutex> lk(rec_mu_);
    rec_q_.push_back(std::move(item));
  }
  rec_cv_.notify_one();
}

bool AutoRecorder::enqueue_frame(const FrameResult& fr, const StatsBoard& board) {
  if (!fr.bgr || fr.w != w_ || fr.h != h_ || frame_bytes_ == 0) return false;

  std::vector<uint8_t> buf;
  {
    std::lock_guard<std::mutex> lk(rec_mu_);
    if (queued_frames_ >= kRecQueueCap) {
      const int64_t dropped = dropped_frames_.fetch_add(1, std::memory_order_relaxed) + 1;
      const double now = now_ms();
      if (now - last_drop_log_ms_ >= 5000.0) {
        last_drop_log_ms_ = now;
        printf("\n[Record] 写盘缓冲已满(%zu/%zu)，已成对跳过 %lld 帧（主分析与看板不受影响，音画与分析仍严格 1:1 对齐）\n",
               queued_frames_, kRecQueueCap, static_cast<long long>(dropped));
        fflush(stdout);
      }
      return false;
    }
    if (!free_bufs_.empty()) {
      buf = std::move(free_bufs_.back());
      free_bufs_.pop_back();
    }
  }

  // 在锁外完成整帧拷贝与分析快照，彻底不阻塞写盘线程与主分析线程
  buf.resize(frame_bytes_);
  std::memcpy(buf.data(), fr.bgr, frame_bytes_);

  RecItem item;
  item.kind      = RecItem::Kind::Frame;
  item.src_frame = fr.index;
  item.ts_ms     = epoch_ms();
  item.n_real    = board.now_real();
  item.bgr       = std::move(buf);
  item.persons.reserve(fr.persons.size());
  for (const auto& p : fr.persons) {
    RecPerson rp;
    rp.track_id = p.track_id;
    board.display_no(p.track_id, rp.lane, rp.slot);
    rp.lost    = p.lost;
    rp.x1      = p.x1;
    rp.y1      = p.y1;
    rp.x2      = p.x2;
    rp.y2      = p.y2;
    rp.conf    = p.conf;
    rp.strokes = p.strokes;
    rp.speed   = p.speed;
    rp.kpts    = p.kpts;
    rp.scores  = p.scores;
    item.persons.push_back(rp);
  }

  {
    std::lock_guard<std::mutex> lk(rec_mu_);
    if (queued_frames_ >= kRecQueueCap) {
      if (free_bufs_.size() < kRecQueueCap + 2) free_bufs_.push_back(std::move(item.bgr));
      dropped_frames_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    rec_q_.push_back(std::move(item));
    ++queued_frames_;
    queue_depth_.store(queued_frames_, std::memory_order_relaxed);
  }
  rec_cv_.notify_one();
  return true;
}

void AutoRecorder::recycle_buf(std::vector<uint8_t>&& buf) {
  if (buf.empty()) return;
  std::lock_guard<std::mutex> lk(rec_mu_);
  if (want_recording_ && free_bufs_.size() < kRecQueueCap + 2) {
    free_bufs_.push_back(std::move(buf));
  }
}

bool AutoRecorder::try_open_session(const char* trigger, const std::string& pre_sid,
                                    bool continue_run) {
  namespace fs = std::filesystem;
  std::string new_dir;
  try {
    fs::create_directories(opt_.dir);
    std::error_code sp_ec;
    const auto sp = fs::space(opt_.dir, sp_ec);
    if (!sp_ec) {
      disk_free_gb_ = double(sp.available) / (1024.0 * 1024.0 * 1024.0);
      if (sp.available < kMinFreeBytes) {
        writer_healthy_ = false;
        recovering_     = true;
        char ebuf[192];
        snprintf(ebuf, sizeof ebuf,
                 "磁盘剩余空间不足 2GB（当前仅剩 %.2f GB），已暂停录制待空间释放后自动恢复",
                 disk_free_gb_);
        last_error_     = ebuf;
        retry_after_ms_ = now_ms() + 10000.0;
        printf("\n[Record] %s（不影响实时分析与看板）\n", last_error_.c_str());
        fflush(stdout);
        update_writer_snap();
        return false;
      }
    }

    sid_ = pre_sid.empty() ? make_session_id(opt_.dir, last_sid_) : pre_sid;
    last_sid_ = sid_;
    new_dir = (fs::path(opt_.dir) / sid_).string();
    sess_dir_ = new_dir;
    fs::create_directories(sess_dir_);
    trigger_ = trigger ? trigger : "auto";
    started_ms_ = epoch_ms();
    rec_frames_ = 0;
    first_src_frame_ = -1;
    last_src_frame_ = -1;
    tracks_.clear();

    if (!continue_run) {
      run_id_ = sid_;
      seg_index_ = 1;
      prev_sid_.clear();
      run_frame_offset_ = 0;
    }

    const std::string video_path    = (fs::path(sess_dir_) / "video.mp4").string();
    const std::string playback_path = (fs::path(sess_dir_) / "playback.mp4").string();
    const std::string jsonl_path    = (fs::path(sess_dir_) / "analysis.jsonl").string();

    try {
      writer_ = std::make_unique<VideoWriter>(video_path, w_, h_, fps_, opt_.bitrate_mbps, playback_path);
    } catch (const std::exception& dual_err) {
      // 双流（原画 + 2560p 代理）失败时自动降级单流原画录制，绝不因代理编码拖垮归档录制
      fprintf(stderr, "\n[Record] 双流编码启动失败（%s），自动降级单流原画录制\n", dual_err.what());
      fflush(stderr);
      writer_ = std::make_unique<VideoWriter>(video_path, w_, h_, fps_, opt_.bitrate_mbps, "");
    }

    jsonl_.open(jsonl_path, std::ios::binary | std::ios::trunc);
    SWIM_CHECK(jsonl_.good(), "无法创建分析对齐文件 " + jsonl_path);

    session_open_   = true;
    writer_healthy_ = true;
    recovering_     = false;
    backoff_ms_     = 2000;
    last_error_.clear();
    if (continue_run) {
      printf("\n[Record] 无缝续录 %s（场次 %s 第 %d 段，延续轨迹与统计，原分辨率 %dx%d H.264 限 %dM）\n",
             sid_.c_str(), run_id_.c_str(), seg_index_, w_, h_, opt_.bitrate_mbps);
    } else {
      int cur_n = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        cur_n = snap_.n_real;
      }
      printf("\n[Record] 开始录制 %s（触发=%s，人数=%d/%d，容错=%.0fs，分段=%.0fs，原分辨率 %dx%d H.264 限 %dM）\n",
             sid_.c_str(), trigger_.c_str(), cur_n, opt_.min_persons, opt_.grace_sec,
             opt_.segment_sec, w_, h_, opt_.bitrate_mbps);
    }
    fflush(stdout);
    update_writer_snap();
    return true;
  } catch (const std::exception& e) {
    writer_.reset();
    if (jsonl_.is_open()) jsonl_.close();
    if (!new_dir.empty()) {
      std::error_code ec;
      fs::remove_all(new_dir, ec);
    }
    sid_.clear();
    sess_dir_.clear();
    session_open_   = false;
    writer_healthy_ = false;
    recovering_     = true;
    last_error_     = e.what();
    restarts_.fetch_add(1, std::memory_order_relaxed);
    retry_after_ms_ = now_ms() + double(backoff_ms_);
    backoff_ms_     = std::min(backoff_ms_ * 2, 30000);
    fprintf(stderr, "\n[Record] 启动录制分段失败（将在 %.0fs 后自动重试，不影响实时分析）: %s\n",
            (retry_after_ms_ - now_ms()) / 1000.0, e.what());
    fflush(stderr);
    update_writer_snap();
    return false;
  }
}

void AutoRecorder::enqueue_close(const char* reason, const std::string& next_sid,
                                 bool is_final, bool faulted) {
  PendingClose job;
  job.sid              = std::move(sid_);
  job.dir              = std::move(sess_dir_);
  job.trigger          = trigger_;
  job.reason           = reason ? reason : "";
  job.run_id           = run_id_;
  job.segment_index    = seg_index_;
  job.prev_sid         = prev_sid_;
  job.next_sid         = next_sid;
  job.is_final         = is_final;
  job.faulted          = faulted;
  job.started_ms       = started_ms_;
  job.ended_ms         = epoch_ms();
  job.n_frames         = rec_frames_;
  job.run_frame_offset = run_frame_offset_;
  job.first_src_frame  = first_src_frame_;
  job.last_src_frame   = last_src_frame_;
  job.writer           = std::move(writer_);
  job.jsonl            = std::move(jsonl_);
  job.tracks           = std::move(tracks_);

  session_open_    = false;
  sid_.clear();
  sess_dir_.clear();
  rec_frames_      = 0;
  first_src_frame_ = -1;
  last_src_frame_  = -1;
  tracks_.clear();

  {
    std::lock_guard<std::mutex> lk(fin_mu_);
    fin_q_.push_back(std::move(job));
  }
  fin_cv_.notify_one();
  update_writer_snap();
}

void AutoRecorder::handle_write_error(const std::string& err) {
  restarts_.fetch_add(1, std::memory_order_relaxed);
  writer_healthy_ = false;
  recovering_     = true;
  last_error_     = err;
  retry_after_ms_ = now_ms() + double(backoff_ms_);
  backoff_ms_     = std::min(backoff_ms_ * 2, 30000);
  fprintf(stderr, "\n[Record] 写盘异常（隔离当前受损分段，%.0fs 后自动重建新分段，主分析与看板不受影响）: %s\n",
          (retry_after_ms_ - now_ms()) / 1000.0, err.c_str());
  fflush(stderr);
  if (session_open_) {
    const int64_t prev_frames = rec_frames_;
    // 受损分段会被后台封口线程清理，因此不更新 prev_sid_ 指向它（避免回放"上一段"指向已删目录）
    enqueue_close("write_error", "", /*is_final=*/false, /*faulted=*/true);
    if (!run_id_.empty()) {
      ++seg_index_;
      run_frame_offset_ += prev_frames;
    }
  }
  update_writer_snap();
}

void AutoRecorder::rollover_session(const char* reason) {
  if (!session_open_) return;
  try {
    const std::string old_sid = sid_;
    const int64_t prev_frames = rec_frames_;
    const std::string next_sid = make_session_id(opt_.dir, last_sid_);

    // 立即把旧段转交后台封口线程（<1ms），写盘线程立刻续开下一段
    enqueue_close(reason ? reason : "segment_rollover", next_sid, /*is_final=*/false, /*faulted=*/false);

    prev_sid_ = old_sid;
    ++seg_index_;
    run_frame_offset_ += prev_frames;
    try_open_session(trigger_.c_str(), next_sid, /*continue_run=*/true);
  } catch (const std::exception& e) {
    handle_write_error(std::string("分段切换异常: ") + e.what());
  }
}

void AutoRecorder::writer_loop() {
  for (;;) {
    RecItem item;
    {
      std::unique_lock<std::mutex> lk(rec_mu_);
      rec_cv_.wait(lk, [this] { return !rec_q_.empty() || rec_stop_; });
      if (rec_q_.empty() && rec_stop_) break;
      item = std::move(rec_q_.front());
      rec_q_.pop_front();
      if (item.kind == RecItem::Kind::Frame && queued_frames_ > 0) {
        --queued_frames_;
        queue_depth_.store(queued_frames_, std::memory_order_relaxed);
      }
    }

    try {
      if (item.kind == RecItem::Kind::Start) {
        want_recording_ = true;
        backoff_ms_     = 2000;
        retry_after_ms_ = 0.0;
        if (!session_open_) {
          try_open_session(item.text.c_str(), "", /*continue_run=*/false);
        }
      } else if (item.kind == RecItem::Kind::Stop) {
        want_recording_ = false;
        recovering_     = false;
        if (session_open_) {
          enqueue_close(item.text.c_str(), "", /*is_final=*/true, /*faulted=*/false);
        }
        run_id_.clear();
        prev_sid_.clear();
        seg_index_        = 1;
        run_frame_offset_ = 0;
        update_writer_snap();
        // 待机时释放缓冲池，避免空闲期常驻几百 MB 内存
        std::lock_guard<std::mutex> lk(rec_mu_);
        free_bufs_.clear();
      } else if (item.kind == RecItem::Kind::Frame) {
        struct BufReturn {
          AutoRecorder* self;
          std::vector<uint8_t>* buf;
          ~BufReturn() { self->recycle_buf(std::move(*buf)); }
        } guard{this, &item.bgr};

        if (!want_recording_) continue;
        if (!session_open_) {
          if (now_ms() < retry_after_ms_) {
            dropped_frames_.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          if (!try_open_session(trigger_.c_str(), "", /*continue_run=*/!run_id_.empty())) {
            dropped_frames_.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
        }
        try {
          write_aligned_frame(item);
          if (opt_.segment_sec > 0.0) {
            const double frame_dur = rec_frames_ / fps_;
            const double wall_dur =
                started_ms_ > 0 ? std::max(0.0, double(epoch_ms() - started_ms_) / 1000.0) : 0.0;
            if (frame_dur >= opt_.segment_sec) {
              rollover_session("segment_rollover");
            } else if (live_ && rec_frames_ >= 15 && wall_dur >= opt_.segment_sec * 1.25) {
              // 硬件严重降速兜底：即便帧率远低于标称值，也按墙钟及时切段封口，防止 5 分钟分段被拉成 1 小时
              rollover_session("segment_wall_limit");
            }
          }
        } catch (const std::exception& e) {
          handle_write_error(e.what());
        }
      }
    } catch (const std::exception& e) {
      handle_write_error(e.what());
    } catch (...) {
      handle_write_error("录制写盘线程发生未知异常");
    }
  }

  // 兜底：若队列抽干时仍有未关分段，安全收尾
  if (session_open_) {
    enqueue_close("shutdown", "", /*is_final=*/true, /*faulted=*/false);
  }
}

void AutoRecorder::finalizer_loop() {
  for (;;) {
    PendingClose job;
    {
      std::unique_lock<std::mutex> lk(fin_mu_);
      fin_cv_.wait(lk, [this] { return !fin_q_.empty() || fin_stop_; });
      if (fin_q_.empty() && fin_stop_) return;
      job = std::move(fin_q_.front());
      fin_q_.pop_front();
      fin_busy_ = true;
    }
    try {
      finalize_one(std::move(job));
    } catch (const std::exception& e) {
      fprintf(stderr, "[Record] 后台封口失败: %s\n", e.what());
      fflush(stderr);
    } catch (...) {
      fprintf(stderr, "[Record] 后台封口发生未知异常\n");
      fflush(stderr);
    }
    {
      std::lock_guard<std::mutex> lk(fin_mu_);
      fin_busy_ = false;
    }
    fin_cv_.notify_all();
  }
}

void AutoRecorder::finalize_one(PendingClose&& job) {
  namespace fs = std::filesystem;
  bool jsonl_ok = true;
  if (job.jsonl.is_open()) {
    job.jsonl.flush();
    jsonl_ok = job.jsonl.good();
    job.jsonl.close();
  }
  bool video_ok = true;
  std::string close_err;
  if (job.writer) {
    try {
      job.writer->close();
    } catch (const std::exception& e) {
      video_ok = false;
      close_err = e.what();
    }
    job.writer.reset();
  }

  if (job.n_frames <= 0 || job.faulted || !video_ok || !jsonl_ok) {
    // 写入异常或空分段：清理不完整/缺 moov 的损坏目录，避免回放卡死、COS 上传坏文件或泄漏磁盘空间
    std::error_code ec;
    fs::remove_all(job.dir, ec);
    if (job.n_frames <= 0) {
      printf("\n[Record] 取消空录制 %s（%s）\n", job.sid.c_str(), job.reason.c_str());
    } else {
      fprintf(stderr, "\n[Record] 已隔离并清理受损分段 %s（原因=%s%s%s），不触发坏文件上传\n",
              job.sid.c_str(), job.reason.c_str(),
              close_err.empty() ? "" : ", ", close_err.c_str());
      fflush(stderr);
    }
    fflush(stdout);
    return;
  }

  const auto json_opt_str = [](const std::string& v) -> std::string {
    return v.empty() ? "null" : ("\"" + json_escape(v) + "\"");
  };

  const double frame_dur = job.n_frames / fps_;
  const double wall_dur =
      (job.ended_ms > job.started_ms) ? double(job.ended_ms - job.started_ms) / 1000.0 : frame_dur;
  const double real_fps = (wall_dur > 0.5) ? (double(job.n_frames) / wall_dur) : fps_;
  const bool fps_degraded = live_ && wall_dur >= 5.0 && real_fps < fps_ * 0.75;

  // 写出 summary.json（本次分段汇总 + 跨段连贯链信息）
  {
    std::ostringstream os;
    os << "{\n"
       << "  \"session_id\": \"" << json_escape(job.sid) << "\",\n"
       << "  \"run_id\": \"" << json_escape(job.run_id) << "\",\n"
       << "  \"segment_index\": " << job.segment_index << ",\n"
       << "  \"prev_session_id\": " << json_opt_str(job.prev_sid) << ",\n"
       << "  \"next_session_id\": " << json_opt_str(job.next_sid) << ",\n"
       << "  \"is_final_segment\": " << (job.is_final ? "true" : "false") << ",\n"
       << "  \"run_frame_offset\": " << job.run_frame_offset << ",\n"
       << "  \"first_src_frame\": " << job.first_src_frame << ",\n"
       << "  \"last_src_frame\": " << job.last_src_frame << ",\n"
       << "  \"frames\": " << job.n_frames << ",\n"
       << "  \"duration_sec\": " << std::fixed << std::setprecision(2) << frame_dur << ",\n"
       << "  \"wall_duration_sec\": " << std::setprecision(2) << wall_dur << ",\n"
       << "  \"fps\": " << std::setprecision(4) << fps_ << ",\n"
       << "  \"real_fps\": " << std::setprecision(2) << real_fps << ",\n"
       << "  \"fps_degraded\": " << (fps_degraded ? "true" : "false") << ",\n"
       << "  \"width\": " << w_ << ",\n"
       << "  \"height\": " << h_ << ",\n"
       << "  \"ppm\": " << std::setprecision(2) << ppm_ << ",\n"
       << "  \"kpt_thr\": " << std::setprecision(3) << kpt_thr_ << ",\n"
       << "  \"tracks\": {\n";
    bool first = true;
    for (const auto& [tid, tr] : job.tracks) {
      if (!first) os << ",\n";
      first = false;
      os << "    \"" << tid << "\": {\"lane\": " << tr.lane
         << ", \"slot\": " << tr.slot
         << ", \"frames\": " << tr.frames
         << ", \"strokes\": " << std::max(0, tr.strokes_end - tr.strokes_start)
         << ", \"strokes_total\": " << tr.strokes_end
         << ", \"vmax\": " << std::setprecision(3) << tr.vmax
         << ", \"last_speed\": ";
      if (std::isfinite(tr.last_speed)) os << tr.last_speed;
      else os << "null";
      os << "}";
    }
    os << "\n  }\n}\n";
    write_atomic_file(fs::path(job.dir) / "summary.json", os.str());
  }

  // 最后原子写入 session.json（terminal=true）：后台 COS 上传助手与看板回放据此发现并串联分段
  {
    std::ostringstream os;
    os << "{\n"
       << "  \"version\": 1,\n"
       << "  \"sport\": \"swimming\",\n"
       << "  \"session_id\": \"" << json_escape(job.sid) << "\",\n"
       << "  \"run_id\": \"" << json_escape(job.run_id) << "\",\n"
       << "  \"segment_index\": " << job.segment_index << ",\n"
       << "  \"prev_session_id\": " << json_opt_str(job.prev_sid) << ",\n"
       << "  \"next_session_id\": " << json_opt_str(job.next_sid) << ",\n"
       << "  \"is_final_segment\": " << (job.is_final ? "true" : "false") << ",\n"
       << "  \"run_frame_offset\": " << job.run_frame_offset << ",\n"
       << "  \"run_elapsed_offset_s\": " << std::fixed << std::setprecision(3) << (job.run_frame_offset / fps_) << ",\n"
       << "  \"first_src_frame\": " << job.first_src_frame << ",\n"
       << "  \"last_src_frame\": " << job.last_src_frame << ",\n"
       << "  \"terminal\": true,\n"
       << "  \"state\": \"complete\",\n"
       << "  \"complete\": true,\n"
       << "  \"trigger\": \"" << json_escape(job.trigger) << "\",\n"
       << "  \"stop_reason\": \"" << json_escape(job.reason) << "\",\n"
       << "  \"started_epoch_ms\": " << job.started_ms << ",\n"
       << "  \"ended_epoch_ms\": " << job.ended_ms << ",\n"
       << "  \"frames\": " << job.n_frames << ",\n"
       << "  \"duration_sec\": " << std::fixed << std::setprecision(2) << frame_dur << ",\n"
       << "  \"wall_duration_sec\": " << std::setprecision(2) << wall_dur << ",\n"
       << "  \"fps\": " << std::setprecision(4) << fps_ << ",\n"
       << "  \"real_fps\": " << std::setprecision(2) << real_fps << ",\n"
       << "  \"fps_degraded\": " << (fps_degraded ? "true" : "false") << ",\n"
       << "  \"width\": " << w_ << ",\n"
       << "  \"height\": " << h_ << ",\n"
       << "  \"bitrate_mbps\": " << opt_.bitrate_mbps << ",\n"
       << "  \"segment_sec\": " << std::setprecision(0) << opt_.segment_sec << ",\n"
       << "  \"min_persons\": " << opt_.min_persons << ",\n"
       << "  \"grace_sec\": " << std::setprecision(1) << opt_.grace_sec << ",\n"
       << "  \"files\": [\"video.mp4\", \"analysis.jsonl\", \"summary.json\"]\n"
       << "}\n";
    write_atomic_file(fs::path(job.dir) / "session.json", os.str());
  }

  completed_.fetch_add(1, std::memory_order_relaxed);
  printf("\n[Record] 分段封口完成 %s（场次 %s 第 %d 段，%s，共 %lld 帧 / 标称 %.1fs / 墙钟 %.1fs / 真实 %.1f fps，已对齐落盘等待上传）\n",
         job.sid.c_str(), job.run_id.c_str(), job.segment_index, job.reason.c_str(),
         static_cast<long long>(job.n_frames), frame_dur, wall_dur, real_fps);
  if (fps_degraded) {
    printf("[Record] 警告：分段 %s 真实帧率仅 %.1f fps（标称 %.1f fps），请检查 USB 网口速率/网线或相机状态\n",
           job.sid.c_str(), real_fps, fps_);
  }
  fflush(stdout);
}

void AutoRecorder::write_aligned_frame(const RecItem& item) {
  if (item.bgr.size() != frame_bytes_) return;
  const cv::Mat img(h_, w_, CV_8UC3, const_cast<uint8_t*>(item.bgr.data()));
  writer_->write(img);

  const int64_t ridx = rec_frames_;
  const int64_t run_idx = run_frame_offset_ + ridx;
  char head[320];
  snprintf(head, sizeof head,
           "{\"rec_frame\":%lld,\"run_frame\":%lld,\"src_frame\":%lld,\"epoch_ms\":%lld,"
           "\"elapsed_s\":%.3f,\"run_elapsed_s\":%.3f,\"n_real\":%d,\"persons\":[",
           static_cast<long long>(ridx), static_cast<long long>(run_idx),
           static_cast<long long>(item.src_frame), static_cast<long long>(item.ts_ms),
           ridx / fps_, run_idx / fps_, item.n_real);
  std::string line = head;
  line.reserve(512 + item.persons.size() * 480);

  bool first_p = true;
  char buf[256];
  for (const auto& p : item.persons) {
    if (p.lost == 0) {
      auto& tr = tracks_[p.track_id];
      if (tr.frames == 0) tr.strokes_start = p.strokes;
      tr.strokes_end = p.strokes;
      if (std::isfinite(p.speed)) {
        tr.last_speed = p.speed;
        if (p.speed > tr.vmax) tr.vmax = p.speed;
      }
      if (p.slot > 0) { tr.lane = p.lane; tr.slot = p.slot; }
      ++tr.frames;
    }
    if (!first_p) line.push_back(',');
    first_p = false;
    if (std::isfinite(p.speed)) {
      snprintf(buf, sizeof buf,
               "{\"id\":%d,\"lane\":%d,\"slot\":%d,\"lost\":%d,"
               "\"box\":[%.1f,%.1f,%.1f,%.1f],\"conf\":%.3f,"
               "\"strokes\":%d,\"speed\":%.3f,\"kpts\":[",
               p.track_id, p.lane, p.slot, p.lost,
               p.x1, p.y1, p.x2, p.y2, p.conf, p.strokes, p.speed);
    } else {
      snprintf(buf, sizeof buf,
               "{\"id\":%d,\"lane\":%d,\"slot\":%d,\"lost\":%d,"
               "\"box\":[%.1f,%.1f,%.1f,%.1f],\"conf\":%.3f,"
               "\"strokes\":%d,\"speed\":null,\"kpts\":[",
               p.track_id, p.lane, p.slot, p.lost,
               p.x1, p.y1, p.x2, p.y2, p.conf, p.strokes);
    }
    line += buf;
    for (int k = 0; k < kNumKpts; ++k) {
      if (k) line.push_back(',');
      snprintf(buf, sizeof buf, "[%.1f,%.1f,%.3f]",
               p.kpts[k * 2], p.kpts[k * 2 + 1], p.scores[k]);
      line += buf;
    }
    line += "]}";
  }
  line += "]}\n";
  jsonl_.write(line.data(), std::streamsize(line.size()));
  SWIM_CHECK(jsonl_.good(), "写入 analysis.jsonl 失败（磁盘可能已满或权限不足）");

  ++rec_frames_;
  if (first_src_frame_ < 0) first_src_frame_ = item.src_frame;
  last_src_frame_ = item.src_frame;
  // 每 15 帧或首帧刷新一次轻量快照（避免每秒 30 次争锁）
  if (rec_frames_ == 1 || (rec_frames_ % 15) == 0) update_writer_snap();
}

void AutoRecorder::on_frame(const FrameResult& fr, const StatsBoard& board) noexcept {
  try {
    double dt = 1.0 / fps_;
    if (live_) {
      const double now = now_ms();
      if (last_frame_ms_ > 0.0 && now > last_frame_ms_) {
        dt = std::clamp((now - last_frame_ms_) / 1000.0, 1.0 / (fps_ * 4.0), 2.0);
      }
      last_frame_ms_ = now;
    }
    // 自动录制人数门控：只统计真检出(lost==0)且具备起码有效人体关键点的目标，
    // 彻底屏蔽关灯空池天窗反光/水线等 0 关键点静态误检触发录制（不影响画面叠加与统计）。
    int n_trigger = 0;
    for (const auto& p : fr.persons) {
      if (p.lost != 0) continue;
      int valid_kpts = 0;
      for (int k = 0; k < kNumKpts; ++k) {
        if (p.scores[k] >= kpt_thr_) ++valid_kpts;
      }
      if (valid_kpts >= opt_.min_valid_kpts) ++n_trigger;
    }
    last_n_real_ = n_trigger;
    const bool aon = auto_on_.load(std::memory_order_acquire);

    // 先处理网页端手动启停命令
    const int cmd = pending_cmd_.exchange(0, std::memory_order_acq_rel);
    if (cmd == 1 && !logical_active_) {
      logical_active_ = true;
      manual_         = true;
      below_sec_      = 0.0;
      recording_.store(true, std::memory_order_relaxed);
      need_full_.store(true, std::memory_order_relaxed);
      enqueue_control(RecItem::Kind::Start, "manual");
    } else if (cmd == 2 && logical_active_) {
      logical_active_ = false;
      manual_         = false;
      above_sec_      = 0.0;
      below_sec_      = 0.0;
      recording_.store(false, std::memory_order_relaxed);
      need_full_.store(false, std::memory_order_relaxed);
      enqueue_control(RecItem::Kind::Stop, "manual_stop");
    }

    if (logical_active_) {
      enqueue_frame(fr, board);
      if (!manual_) {
        if (!aon) {
          logical_active_ = false;
          above_sec_      = 0.0;
          below_sec_      = 0.0;
          recording_.store(false, std::memory_order_relaxed);
          need_full_.store(false, std::memory_order_relaxed);
          enqueue_control(RecItem::Kind::Stop, "auto_disabled");
        } else if (last_n_real_ >= opt_.min_persons) {
          below_sec_ = 0.0;
        } else {
          below_sec_ += dt;
          if (below_sec_ >= opt_.grace_sec) {
            logical_active_ = false;
            above_sec_      = 0.0;
            below_sec_      = 0.0;
            recording_.store(false, std::memory_order_relaxed);
            need_full_.store(false, std::memory_order_relaxed);
            enqueue_control(RecItem::Kind::Stop, "below_threshold_grace_expired");
          }
        }
      }
    } else if (aon) {
      if (last_n_real_ >= opt_.min_persons) {
        // 刚达到人数即提前请求原分辨率帧，待确认期满时零丢帧无缝开录
        need_full_.store(true, std::memory_order_relaxed);
        above_sec_ += dt;
        if (above_sec_ >= opt_.start_confirm_sec) {
          logical_active_ = true;
          manual_         = false;
          below_sec_      = 0.0;
          recording_.store(true, std::memory_order_relaxed);
          enqueue_control(RecItem::Kind::Start, "auto");
          enqueue_frame(fr, board);
        }
      } else {
        above_sec_ = 0.0;
        need_full_.store(false, std::memory_order_relaxed);
      }
    } else {
      above_sec_ = 0.0;
      need_full_.store(false, std::memory_order_relaxed);
    }

    // 更新状态机快照供 /api/record 与 /api/health 按需读取
    {
      std::lock_guard<std::mutex> lk(mu_);
      snap_.logical_active = logical_active_;
      snap_.manual         = manual_;
      snap_.n_real         = last_n_real_;
      snap_.below_sec      = below_sec_;
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "\n[Record] 状态机异常（已隔离，不影响实时分析）: %s\n", e.what());
    fflush(stderr);
  } catch (...) {
  }
}

void AutoRecorder::finish() {
  if (finished_.exchange(true, std::memory_order_acq_rel)) return;
  if (logical_active_) {
    logical_active_ = false;
    manual_         = false;
    recording_.store(false, std::memory_order_relaxed);
    need_full_.store(false, std::memory_order_relaxed);
    enqueue_control(RecItem::Kind::Stop, "shutdown");
  }
  {
    std::lock_guard<std::mutex> lk(rec_mu_);
    rec_stop_ = true;
  }
  rec_cv_.notify_all();
  if (rec_th_.joinable()) rec_th_.join();

  {
    std::lock_guard<std::mutex> lk(fin_mu_);
    fin_stop_ = true;
  }
  fin_cv_.notify_all();
  if (fin_th_.joinable()) fin_th_.join();

  std::lock_guard<std::mutex> lk(mu_);
  snap_.logical_active = false;
  snap_.writer_active  = false;
  snap_.recovering     = false;
}

}  // namespace swim
