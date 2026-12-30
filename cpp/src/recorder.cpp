#include "swim/recorder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
  const int code = pipe_->close();
  pipe_.reset();
  SWIM_CHECK(code == 0, "ffmpeg 编码进程退出码 " + std::to_string(code) +
                            "，视频可能不完整（已写 " +
                            std::to_string(frames_) + " 帧）");
}

// ── AutoRecorder ────────────────────────────────────────────────────────────
AutoRecorder::AutoRecorder(const RecordOptions& opt, int w, int h, double fps,
                           float ppm, float kpt_thr)
    : opt_(opt), w_(w), h_(h), fps_(fps > 0 ? fps : 30.0),
      ppm_(ppm), kpt_thr_(kpt_thr) {
  auto_on_.store(opt_.enabled, std::memory_order_relaxed);
  fin_th_ = std::thread([this] { finalizer_loop(); });
  sync_status();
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
  std::lock_guard<std::mutex> lk(mu_);
  return cached_status_;
}

void AutoRecorder::sync_status() {
  const bool aon = auto_on_.load(std::memory_order_relaxed);
  const char* state = active_ ? "recording" : (aon ? "armed" : "idle");
  const double dur = rec_frames_ / fps_;
  const double run_dur = active_ ? ((run_frame_offset_ + rec_frames_) / fps_) : 0.0;
  const double grace_rem = (active_ && !manual_ && below_sec_ > 0.0)
                               ? std::max(0.0, opt_.grace_sec - below_sec_)
                               : -1.0;
  char buf[768];
  snprintf(buf, sizeof buf,
           "{\"state\":\"%s\",\"recording\":%s,\"auto\":%s,\"manual\":%s,"
           "\"session_id\":\"%s\",\"run_id\":\"%s\",\"segment_index\":%d,"
           "\"segment_sec\":%.0f,\"frames\":%lld,\"duration_sec\":%.2f,"
           "\"run_duration_sec\":%.2f,\"n_real\":%d,\"min_persons\":%d,"
           "\"grace_sec\":%.1f,\"below_sec\":%.2f,\"grace_remaining\":%.2f,\"completed\":%d}",
           state, active_ ? "true" : "false", aon ? "true" : "false",
           manual_ ? "true" : "false", json_escape(sid_).c_str(),
           json_escape(active_ ? run_id_ : "").c_str(),
           active_ ? seg_index_ : 0, opt_.segment_sec,
           static_cast<long long>(rec_frames_), dur, run_dur, last_n_real_,
           opt_.min_persons, opt_.grace_sec, below_sec_, grace_rem,
           completed_.load(std::memory_order_relaxed));
  std::lock_guard<std::mutex> lk(mu_);
  cached_status_ = buf;
}

void AutoRecorder::start_session(const char* trigger, const std::string& pre_sid,
                                 bool continue_run) {
  namespace fs = std::filesystem;
  fs::create_directories(opt_.dir);
  sid_ = pre_sid.empty() ? make_session_id(opt_.dir, last_sid_) : pre_sid;
  last_sid_ = sid_;
  sess_dir_ = (fs::path(opt_.dir) / sid_).string();
  fs::create_directories(sess_dir_);
  trigger_ = trigger;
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
    below_sec_ = 0.0;
  }

  const std::string video_path    = (fs::path(sess_dir_) / "video.mp4").string();
  const std::string playback_path = (fs::path(sess_dir_) / "playback.mp4").string();
  const std::string jsonl_path    = (fs::path(sess_dir_) / "analysis.jsonl").string();
  writer_ = std::make_unique<VideoWriter>(video_path, w_, h_, fps_, opt_.bitrate_mbps, playback_path);
  jsonl_.open(jsonl_path, std::ios::binary | std::ios::trunc);
  SWIM_CHECK(jsonl_.good(), "无法创建分析对齐文件 " + jsonl_path);

  active_ = true;
  recording_.store(true, std::memory_order_relaxed);
  need_full_.store(true, std::memory_order_relaxed);
  if (continue_run) {
    printf("\n[Record] 无缝续录 %s（场次 %s 第 %d 段，延续轨迹与统计，原分辨率 %dx%d H.264 限 %dM）\n",
           sid_.c_str(), run_id_.c_str(), seg_index_, w_, h_, opt_.bitrate_mbps);
  } else {
    printf("\n[Record] 开始录制 %s（触发=%s，人数=%d/%d，容错=%.0fs，分段=%.0fs，原分辨率 %dx%d H.264 限 %dM）\n",
           sid_.c_str(), trigger, last_n_real_, opt_.min_persons, opt_.grace_sec,
           opt_.segment_sec, w_, h_, opt_.bitrate_mbps);
  }
  fflush(stdout);
}

void AutoRecorder::enqueue_close(const char* reason, const std::string& next_sid,
                                 bool is_final) {
  PendingClose job;
  job.sid              = std::move(sid_);
  job.dir              = std::move(sess_dir_);
  job.trigger          = trigger_;
  job.reason           = reason;
  job.run_id           = run_id_;
  job.segment_index    = seg_index_;
  job.prev_sid         = prev_sid_;
  job.next_sid         = next_sid;
  job.is_final         = is_final;
  job.started_ms       = started_ms_;
  job.ended_ms         = epoch_ms();
  job.n_frames         = rec_frames_;
  job.run_frame_offset = run_frame_offset_;
  job.first_src_frame  = first_src_frame_;
  job.last_src_frame   = last_src_frame_;
  job.writer           = std::move(writer_);
  job.jsonl            = std::move(jsonl_);
  job.tracks           = std::move(tracks_);

  sid_.clear();
  sess_dir_.clear();
  rec_frames_ = 0;
  first_src_frame_ = -1;
  last_src_frame_ = -1;
  tracks_.clear();

  {
    std::lock_guard<std::mutex> lk(fin_mu_);
    fin_q_.push_back(std::move(job));
  }
  fin_cv_.notify_one();
}

void AutoRecorder::stop_session(const char* reason) {
  if (!active_) return;
  active_ = false;
  manual_ = false;
  above_sec_ = 0.0;
  below_sec_ = 0.0;
  recording_.store(false, std::memory_order_relaxed);
  need_full_.store(false, std::memory_order_relaxed);

  enqueue_close(reason, "", /*is_final=*/true);
  run_id_.clear();
  prev_sid_.clear();
  seg_index_ = 1;
  run_frame_offset_ = 0;
  sync_status();
}

void AutoRecorder::rollover_session() {
  if (!active_) return;
  const std::string old_sid = sid_;
  const int64_t prev_frames = rec_frames_;
  const std::string next_sid = make_session_id(opt_.dir, last_sid_);

  // 立即把旧段转交后台线程封口（<1ms），主线程立刻续开下一段，彻底消除跨段卡顿与丢帧
  enqueue_close("segment_rollover", next_sid, /*is_final=*/false);

  prev_sid_ = old_sid;
  ++seg_index_;
  run_frame_offset_ += prev_frames;
  start_session(trigger_.c_str(), next_sid, /*continue_run=*/true);
  sync_status();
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
  if (job.jsonl.is_open()) {
    job.jsonl.flush();
    job.jsonl.close();
  }
  if (job.writer) {
    job.writer->close();
    job.writer.reset();
  }

  if (job.n_frames <= 0) {
    std::error_code ec;
    fs::remove_all(job.dir, ec);
    printf("\n[Record] 取消空录制 %s（%s）\n", job.sid.c_str(), job.reason.c_str());
    fflush(stdout);
    return;
  }

  const auto json_opt_str = [](const std::string& v) -> std::string {
    return v.empty() ? "null" : ("\"" + json_escape(v) + "\"");
  };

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
       << "  \"duration_sec\": " << std::fixed << std::setprecision(2) << (job.n_frames / fps_) << ",\n"
       << "  \"fps\": " << std::setprecision(4) << fps_ << ",\n"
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
       << "  \"duration_sec\": " << std::fixed << std::setprecision(2) << (job.n_frames / fps_) << ",\n"
       << "  \"fps\": " << std::setprecision(4) << fps_ << ",\n"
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
  printf("\n[Record] 分段封口完成 %s（场次 %s 第 %d 段，%s，共 %lld 帧 / %.1fs，已对齐落盘等待上传）\n",
         job.sid.c_str(), job.run_id.c_str(), job.segment_index, job.reason.c_str(),
         static_cast<long long>(job.n_frames), job.n_frames / fps_);
  fflush(stdout);
}

void AutoRecorder::write_aligned_frame(const FrameResult& fr,
                                       const StatsBoard& board) {
  // 必须拿到完整原分辨率画布才写帧，保证 video.mp4 与 analysis.jsonl 帧号 1:1 严格对齐
  if (!fr.bgr || fr.w != w_ || fr.h != h_) return;
  const cv::Mat img(fr.h, fr.w, CV_8UC3, const_cast<uint8_t*>(fr.bgr));
  writer_->write(img);

  const int64_t ridx = rec_frames_++;
  if (first_src_frame_ < 0) first_src_frame_ = fr.index;
  last_src_frame_ = fr.index;
  const int64_t run_idx = run_frame_offset_ + ridx;
  const int64_t ts = epoch_ms();
  char head[320];
  snprintf(head, sizeof head,
           "{\"rec_frame\":%lld,\"run_frame\":%lld,\"src_frame\":%lld,\"epoch_ms\":%lld,"
           "\"elapsed_s\":%.3f,\"run_elapsed_s\":%.3f,\"n_real\":%d,\"persons\":[",
           static_cast<long long>(ridx), static_cast<long long>(run_idx),
           static_cast<long long>(fr.index), static_cast<long long>(ts),
           ridx / fps_, run_idx / fps_, board.now_real());
  std::string line = head;
  line.reserve(512 + fr.persons.size() * 480);

  bool first_p = true;
  char buf[256];
  for (const auto& p : fr.persons) {
    int lane = 0, slot = 0;
    board.display_no(p.track_id, lane, slot);
    if (p.lost == 0) {
      auto& tr = tracks_[p.track_id];
      if (tr.frames == 0) tr.strokes_start = p.strokes;
      tr.strokes_end = p.strokes;
      if (std::isfinite(p.speed)) {
        tr.last_speed = p.speed;
        if (p.speed > tr.vmax) tr.vmax = p.speed;
      }
      if (slot > 0) { tr.lane = lane; tr.slot = slot; }
      ++tr.frames;
    }
    if (!first_p) line.push_back(',');
    first_p = false;
    if (std::isfinite(p.speed)) {
      snprintf(buf, sizeof buf,
               "{\"id\":%d,\"lane\":%d,\"slot\":%d,\"lost\":%d,"
               "\"box\":[%.1f,%.1f,%.1f,%.1f],\"conf\":%.3f,"
               "\"strokes\":%d,\"speed\":%.3f,\"kpts\":[",
               p.track_id, lane, slot, p.lost,
               p.x1, p.y1, p.x2, p.y2, p.conf, p.strokes, p.speed);
    } else {
      snprintf(buf, sizeof buf,
               "{\"id\":%d,\"lane\":%d,\"slot\":%d,\"lost\":%d,"
               "\"box\":[%.1f,%.1f,%.1f,%.1f],\"conf\":%.3f,"
               "\"strokes\":%d,\"speed\":null,\"kpts\":[",
               p.track_id, lane, slot, p.lost,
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
}

void AutoRecorder::on_frame(const FrameResult& fr, const StatsBoard& board) {
  const double dt = 1.0 / fps_;
  last_n_real_ = board.now_real();
  const bool aon = auto_on_.load(std::memory_order_acquire);

  // 先处理网页端手动启停命令
  const int cmd = pending_cmd_.exchange(0, std::memory_order_acq_rel);
  if (cmd == 1 && !active_) {
    manual_ = true;
    start_session("manual");
  } else if (cmd == 2 && active_) {
    stop_session("manual_stop");
  }

  if (active_) {
    write_aligned_frame(fr, board);
    bool stopped = false;
    if (!manual_) {
      if (!aon) {
        stop_session("auto_disabled");
        stopped = true;
      } else if (last_n_real_ >= opt_.min_persons) {
        below_sec_ = 0.0;
      } else {
        below_sec_ += dt;
        if (below_sec_ >= opt_.grace_sec) {
          stop_session("below_threshold_grace_expired");
          stopped = true;
        }
      }
    }
    // 满 5 分钟（默认 300s）异步无缝切段：仅当未停录时切，保留容错计时与轨迹/统计完全连贯
    if (!stopped && active_ && opt_.segment_sec > 0.0 &&
        (rec_frames_ / fps_) >= opt_.segment_sec) {
      rollover_session();
    }
  } else if (aon) {
    if (last_n_real_ >= opt_.min_persons) {
      // 刚达到人数即提前请求原分辨率帧，待确认期满时零丢帧无缝开录
      need_full_.store(true, std::memory_order_relaxed);
      above_sec_ += dt;
      if (above_sec_ >= opt_.start_confirm_sec) {
        manual_ = false;
        start_session("auto");
        write_aligned_frame(fr, board);
      }
    } else {
      above_sec_ = 0.0;
      need_full_.store(false, std::memory_order_relaxed);
    }
  } else {
    above_sec_ = 0.0;
    need_full_.store(false, std::memory_order_relaxed);
  }

  sync_status();
}

void AutoRecorder::finish() {
  if (active_) stop_session("shutdown");
  {
    std::lock_guard<std::mutex> lk(fin_mu_);
    fin_stop_ = true;
  }
  fin_cv_.notify_all();
  if (fin_th_.joinable()) fin_th_.join();
  sync_status();
}

}  // namespace swim
