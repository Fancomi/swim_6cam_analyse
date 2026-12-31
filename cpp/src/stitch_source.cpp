// 六路 4K -> NVDEC -> CUDA 拼接 -> GpuFrame。设计取舍见 include/swim/stitch.h。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixdesc.h>
}

#include "swim/stitch.h"

namespace swim {
namespace {

/// 每路允许「同时被我们持有」的解码帧数。h264_cuvid 的 surface 池大小 =
/// 解码器自身需要 + extra_hw_frames；给不够会在 receive_frame 处**卡住**
/// （不是报错），给太多只是白占显存（每张 4K NV12 约 12 MB）。
///
/// 我们同时扣着的上界：正在拼接的 cur_frames 1 + 预取队列 kLaneQueue(3) +
/// 直播顶帧 last_(1) + 正在解的 1 = 6（拼接同步后即释放源帧，不再随画布环扣押）。
/// 给到 13 留足 7 帧 DPB 余量（4K@60 相机 DPB 比离线片段深），同时比原先 16 省 3 帧/路。
constexpr int kExtraHwFrames = 13;
/// 每路预取深度：解码与拼接重叠够用，再深只是延迟增大。
constexpr int kLaneQueue = 3;
/// 直播流单次读失败（socket 4 s 超时 = 已断流 120 帧）直接判定断流重连；
/// 仅对瞬时 AVERROR(EAGAIN) 才在本 socket 重试，避免在已死 TCP 会话上白白连等 3x5=15 秒。
constexpr int kMaxEagainFails = 5;
/// 重连失败后的退避上下限（指数退避：1s -> 2s -> 4s -> 8s -> 10s）。
/// 相机重启要几十秒，退避太短只是空转（每次尝试本身还要等最多 4 s 的连接超时），
/// 封顶 10s 则在相机恢复后也能快速接回。
constexpr int kReconnectMinMs = 1000;
constexpr int kReconnectMaxMs = 10000;
/// 直播路连续解码包错误达到该阈值时重开本路解码器，防止单包花屏直接触发全量重连，
/// 也防止损坏码流把单路解码器永久卡死。
constexpr int kMaxDecodeErrs = 5;
/// 单路真实等待超过该阈值仍无新帧时立刻置 stalled_，后续帧 0 ms 顶上一帧、绝不再拖慢其它 5 路；
/// 一旦本路解出新帧立刻清零 stalled_ 恢复满速。
constexpr int kStallMarkMs = 28;

std::string json_escape_local(const std::string& s) {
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
        if (c >= 0x20) out.push_back(char(c));
        break;
    }
  }
  return out;
}


std::string av_msg(const std::string& what, int code) {
  char buf[AV_ERROR_MAX_STRING_SIZE] = {};
  av_strerror(code, buf, sizeof buf);
  return what + " 失败: " + buf;
}

/// codec -> cuvid 解码器名。NVDEC 只有这两种在本项目的分辨率下可用
/// （H.264 上限 4096，HEVC 8192；单路 4K 是 3840 宽，两者都装得下）。
const char* cuvid_name(AVCodecID id) {
  if (id == AV_CODEC_ID_H264) return "h264_cuvid";
  if (id == AV_CODEC_ID_HEVC) return "hevc_cuvid";
  return nullptr;
}

/// 打开流用的选项。文件不需要任何选项；网络流这两条是现场必需的：
///   rtsp_transport=tcp   UDP 在 4K 码率下丢包会花屏（前身项目的现场结论）
///   timeout              socket IO 超时，连不上时不要无限期卡住（旧脚本注释
///                        「连不上会卡住」就是缺这个）。新版 ffmpeg 把 rtsp 的
///                        `stimeout` 改名成 `timeout`，两个都下发以兼容旧库 ——
///                        识别不了的键会留在 dict 里被忽略，不是错误。
///
/// 刻意**不加** `fflags=nobuffer` 与 `reorder_queue_size=0`：它们看着能降延迟，
/// 实测（本机 4K@60 RTSP，400 帧）会让 RTP 重排缓冲失效 → `corrupt decoded
/// frame` + `error while decoding MB`，而且更慢（8.7 s vs 7.2 s）。真正的延迟
/// 控制在下游：每路只预取 kLaneQueue 帧，满了就背压。
void open_options(const std::string& uri, AVDictionary** opt) {
  if (!is_stream(uri)) return;
  av_dict_set(opt, "rtsp_transport", "tcp", 0);
  av_dict_set(opt, "timeout", "4000000", 0);            // 4 s socket IO 超时（微秒）
  av_dict_set(opt, "stimeout", "4000000", 0);           // 旧名，兼容老 ffmpeg
  // ZCam RTSP 默认附带 1536 kbps 无用 PCM 音频：只请求视频轨，直接省下 6 路约 9 Mbps 带宽并降低 CSeq 乱序风险
  av_dict_set(opt, "allowed_media_types", "video", 0);
  // 增大底层 TCP 接收缓冲至 4 MB，吸收 4K I 帧突发与网口瞬时抖动
  av_dict_set(opt, "buffer_size", "4194304", 0);
}

/// 一路 NVDEC 解码线程。解出的 AVFrame 是 AV_PIX_FMT_CUDA(NV12)，data[0]/data[1]
/// 直接就是显存指针，全程无 host 拷贝。帧由消费者 av_frame_free 释放，
/// 因此 surface 一直被占住直到拼接 kernel 读完（见 StitchSource 的 slot 回收）。
///
/// uri 既可以是本地文件也可以是 rtsp:// 等网络流 —— libavformat 对两者是同一套
/// API，差别只在打开时给的选项（见 open_options）。
///
/// **每路自建 hw device context**（都带 AV_CUDA_USE_PRIMARY_CONTEXT，所以底层仍是
/// 同一个 CUDA primary context，指针可被我们的 kernel 直接读）。共用一个
/// AVBufferRef 会让六路争同一把 hwctx 锁：满速解码的离线路几乎一直握着它，
/// 直播路的 av_read_frame 迟迟得不到调度 → socket 缓冲堆积 → 相机侧发送阻塞
/// → read 返回 ETIMEDOUT(-138)，表现为整条链路先掉到几 fps 再静默停住。
///
/// **直播路永不结束**：读失败连续 kMaxReadFails 次就在本线程内重开
/// demux + 解码器（hw device context 与 surface 池不动，所以重连只花约 1 秒），
/// 失败则退避后再试，直到 stop()。掉线期间 pop() 超时返回「本路无新帧」，
/// 由 StitchFrameSource 用上一帧顶住，其余五路照常出画。
class NvdecLane {
 public:
  /// pop 的三种结果。Stall 只会出现在直播路：它不是错误，也不是结束。
  enum class Got { Frame, End, Stall };

  explicit NvdecLane(const std::string& uri, int expected_w = 0, int expected_h = 0)
      : path_(uri), live_(is_stream(uri)), w_(expected_w), h_(expected_h) {
    int rc = av_hwdevice_ctx_create(&hw_, AV_HWDEVICE_TYPE_CUDA, "0", nullptr,
                                    AV_CUDA_USE_PRIMARY_CONTEXT);
    SWIM_CHECK(rc >= 0, av_msg("创建 CUDA 硬解上下文", rc));
    pkt_ = av_packet_alloc();
    SWIM_CHECK(pkt_ != nullptr, "分配 AVPacket 失败");
    std::string err;
    if (!try_open(err)) {
      if (!live_) SWIM_CHECK(false, err);
      // 直播相机在启动瞬间离线/重启属现场常态：严禁因此拖垮整个 6 路服务启动！
      // 保留 LUT 约定的源尺寸，标为离线并交给本路后台线程持续指数退避重连，其余相机正常出画。
      healthy_.store(false, std::memory_order_release);
      stalled_.store(true, std::memory_order_release);
      parked_ = true;
      total_ = -1;
      set_last_error(err);
    }
  }

  ~NvdecLane() {
    stop();
    while (!queue_.empty()) {                 // 释放未被消费的帧，归还 surface
      AVFrame* f = queue_.front();
      queue_.pop();
      av_frame_free(&f);
    }
    if (pkt_) av_packet_free(&pkt_);
    close_input();
    if (hw_) av_buffer_unref(&hw_);        // 必须在解码器之后
  }

  NvdecLane(const NvdecLane&) = delete;
  NvdecLane& operator=(const NvdecLane&) = delete;

  /// pace=true 时离线路按 fps 限速（理由见 loop()）。fps 用画布帧率而不是本路
  /// 自报值：--fps 覆盖后两者可能不同，限速要跟着实际时间轴走。
  void start(bool pace, double fps) {
    pace_ = pace && !live_;
    pace_fps_ = fps > 0 ? fps : fps_;
    worker_ = std::thread([this] { loop(); });
  }

  /// 关掉 demux + 解码器，但保留已探到的 w/h/fps/codec，由 loop() 自己补开。
  /// 用在「探完参数到真正开始取帧」之间那段空窗：首次在新 GPU 上要先烘 engine
  /// （几分钟），这期间六路 RTSP 若已 PLAY 着没人读，TCP 缓冲堆满就会一路
  /// -138 超时 + 重连刷屏 —— 现场日志实测正是这个。相机只在真要消费时才拉。
  void park() {
    close_input();
    parked_ = true;
  }

  /// 停线程（幂等）。先置 stop_flag_ 触发 FFmpeg AVIOInterruptCB，立刻打断阻塞在
  /// avformat_open_input / av_read_frame 上的死相机，避免退出时每台离线相机白等 5 秒。
  void stop() noexcept {
    stop_flag_.store(true, std::memory_order_release);
    if (!worker_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_room_.notify_all();
    cv_ready_.notify_all();
    worker_.join();
  }

  /// 取下一帧。Frame 时 out 归调用方所有（负责 av_frame_free）。
  /// 离线路只会给出 Frame / End（队列空就阻塞等，丢帧会与基线对不上）。
  /// 直播路还可能给 Stall：使用调用方传入的整帧共享截止时间 deadline，
  /// 且本路一旦进入 stalled_ 或不健康状态，队列为空时 0 ms 立刻返回 Stall，
  /// 彻底杜绝「单路卡顿拖垮其余 5 路掉到 2.7 fps」的放大效应。
  /// 解码线程的异常在此 rethrow。
  Got pop(AVFrame*& out, std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto ready = [this] { return !queue_.empty() || done_ || stop_; };
    if (live_) {
      if (queue_.empty()) {
        if (!healthy_.load(std::memory_order_acquire) ||
            stalled_.load(std::memory_order_acquire))
          return Got::Stall;
        const auto t_start = std::chrono::steady_clock::now();
        if (t_start >= deadline) return Got::Stall;
        if (!cv_ready_.wait_until(lk, deadline, ready)) {
          const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
          if (waited >= kStallMarkMs)
            stalled_.store(true, std::memory_order_release);
          return Got::Stall;
        }
      }
    } else {
      cv_ready_.wait(lk, ready);
    }
    if (queue_.empty()) {
      if (err_) {
        auto e = err_;
        err_ = nullptr;
        std::rethrow_exception(e);
      }
      return Got::End;
    }
    out = queue_.front();
    queue_.pop();
    cv_room_.notify_one();
    return Got::Frame;
  }

  int    width()  const { return w_; }
  int    height() const { return h_; }
  double fps()    const { return fps_; }
  int64_t total() const { return total_; }
  bool    live()  const { return live_; }
  bool    healthy() const { return healthy_.load(std::memory_order_acquire); }
  bool    stalled() const { return stalled_.load(std::memory_order_acquire); }
  /// 实际用上的 cuvid 解码器名（h264_cuvid / hevc_cuvid），给启动摘要用。
  const char* codec() const { return codec_ ? codec_ : "?"; }
  int64_t reconnects() const { return reconnects_.load(std::memory_order_relaxed); }
  /// 解出并入队的累计帧数。无锁：只给 --show-fps 算「本路到帧率」，差一帧无碍。
  int64_t decoded() const { return decoded_.load(std::memory_order_relaxed); }
  int64_t dropped() const {                 // 只在 live_ 下非零
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
  }
  std::string last_error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_err_;
  }
  const std::string& path() const { return path_; }

 private:
  static int interrupt_cb(void* opaque) {
    return static_cast<NvdecLane*>(opaque)->stop_flag_.load(std::memory_order_relaxed) ? 1 : 0;
  }

  void set_last_error(const std::string& msg) {
    std::lock_guard<std::mutex> lk(mu_);
    last_err_ = msg;
  }

  /// 打开 demux + 解码器（可重复调用：先关掉旧的）。失败时把原因写进 err、
  /// 不留半开状态。离线路首次由构造函数转成异常，直播路用于启动容错与断流重连。
  bool try_open(std::string& err) {
    close_input();
    if (stop_flag_.load(std::memory_order_acquire)) return fail("已请求停止", err);
    fmt_ = avformat_alloc_context();
    if (!fmt_) return fail("分配 AVFormatContext 失败", err);
    fmt_->interrupt_callback.callback = &NvdecLane::interrupt_cb;
    fmt_->interrupt_callback.opaque   = this;
    AVDictionary* opt = nullptr;
    open_options(path_, &opt);
    int rc = avformat_open_input(&fmt_, path_.c_str(), nullptr, &opt);
    av_dict_free(&opt);
    if (rc < 0) return fail(av_msg("打开 " + path_, rc), err);
    rc = avformat_find_stream_info(fmt_, nullptr);
    if (rc < 0) return fail(av_msg("探测 " + path_, rc), err);
    stream_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream_ < 0) return fail(path_ + " 没有视频流", err);
    // 显式丢弃其它流（ZCam 的 RTSP 带一路 1536 kb/s 的 PCM 音频）。只在
    // av_read_frame 里 unref 掉是不够的：libavformat 仍会为它们解析与排队，
    // 而我们永远不消费，积压会让 read 的节奏越来越不稳。
    for (unsigned i = 0; i < fmt_->nb_streams; ++i)
      if (int(i) != stream_) fmt_->streams[i]->discard = AVDISCARD_ALL;
    AVStream* st = fmt_->streams[stream_];

    // NVDEC 支持 H.264 与 HEVC，两者的 cuvid 解码器名不同。现场给什么编码就用
    // 对应的那个，别写死 —— 相机侧一个设置就能从 h264 切到 h265。
    const char* name = cuvid_name(st->codecpar->codec_id);
    if (!name)
      return fail(path_ + " 的编码不是 H.264/HEVC，NVDEC 这条路只支持这两种", err);
    codec_ = name;                            // 字面量，生命期是整个进程
    const AVCodec* dec = avcodec_find_decoder_by_name(name);
    if (!dec) return fail(std::string("FFmpeg 里没有 ") + name + " 解码器", err);
    ctx_ = avcodec_alloc_context3(dec);
    if (!ctx_) return fail("分配解码器上下文失败", err);
    rc = avcodec_parameters_to_context(ctx_, st->codecpar);
    if (rc < 0) return fail(av_msg("拷贝流参数", rc), err);
    ctx_->hw_device_ctx = av_buffer_ref(hw_);
    // 不设 pkt_timebase 会打印 "Invalid pkt_timebase" 并按原样传时间戳
    ctx_->pkt_timebase = st->time_base;
    // 我们会把解码帧一直扣到拼接读完（见 StitchFrameSource 的 slot 回收），
    // 所以要让解码器多备这么多张 surface，否则它会等我们归还而卡住。
    // 用 extra_hw_frames 而不是已废弃的 "surfaces" 选项。
    ctx_->extra_hw_frames = kExtraHwFrames;
    rc = avcodec_open2(ctx_, dec, nullptr);
    if (rc < 0) return fail(av_msg(std::string("打开 ") + name, rc), err);

    const int w = st->codecpar->width, h = st->codecpar->height;
    // 重连或延后连上时分辨率必须匹配 LUT 烘制尺寸，避免越界采样（若相机刚重启暂出 1080p，
    // 返回失败后等待退避重连，直至相机切回 4K）。
    if (w_ > 0 && h_ > 0 && (w != w_ || h != h_))
      return fail(path_ + " 当前分辨率为 " + std::to_string(w) + "x" +
                      std::to_string(h) + "，与期望的 " + std::to_string(w_) +
                      "x" + std::to_string(h_) + " 不一致（LUT 按后者烘制）",
                  err);
    w_ = w;
    h_ = h;
    const AVRational r = st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
    fps_ = r.den > 0 ? double(r.num) / double(r.den) : 0.0;
    total_ = st->nb_frames > 0 ? st->nb_frames : -1;   // 直播流没有总帧数
    flushed_ = false;
    eagain_fails_ = 0;
    decode_errs_ = 0;
    set_last_error({});
    healthy_.store(true, std::memory_order_release);
    stalled_.store(false, std::memory_order_release);
    return true;
  }

  bool fail(std::string msg, std::string& err) {
    close_input();
    err = std::move(msg);
    return false;
  }

  void close_input() noexcept {
    if (ctx_) avcodec_free_context(&ctx_);
    if (fmt_) avformat_close_input(&fmt_);
    stream_ = -1;
  }

  /// 掉线重连（只在直播路、只在解码线程里调）。指数退避 1s -> 2s -> 4s -> 8s -> 10s，
  /// hw device context 不动，重连成功瞬间切回直播画布；期间其余相机继续满速出画。
  /// 返回 false 表示外部要求停止。
  bool reopen(const std::string& why = {}) {
    healthy_.store(false, std::memory_order_release);
    stalled_.store(true, std::memory_order_release);
    if (!why.empty()) set_last_error(why);
    else set_last_error("连接中断，正在重连");
    printf("[Stitch] %s %s，开始后台重连（其余相机继续出画，本路自动顶帧/留黑）\n",
           path_.c_str(), why.empty() ? "断流" : why.c_str());
    fflush(stdout);
    int backoff_ms = kReconnectMinMs;
    for (int attempt = 1; !stop_flag_.load(std::memory_order_acquire); ++attempt) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (cv_room_.wait_for(lk, std::chrono::milliseconds(backoff_ms),
                              [this] { return stop_; }))
          return false;
      }
      backoff_ms = std::min(backoff_ms * 2, kReconnectMaxMs);
      std::string err;
      if (try_open(err)) {
        ++reconnects_;
        printf("[Stitch] %s 重连成功（第 %lld 次，尝试 %d 回，%dx%d %s）\n",
               path_.c_str(), static_cast<long long>(reconnects_.load()),
               attempt, w_, h_, codec());
        fflush(stdout);
        return true;
      }
      set_last_error(err);
      // 每次都打会淹掉日志（相机重启要几十秒），按 1/5/10… 递减频率报进展
      if (attempt == 1 || attempt % 5 == 0) {
        printf("[Stitch] %s 重连第 %d 次未成功（下次退避 %.0fs）: %s\n",
               path_.c_str(), attempt, backoff_ms / 1000.0, err.c_str());
        fflush(stdout);
      }
    }
    return false;
  }

  /// 解一帧到 out（已 ref）；返回 false 表示流结束（直播路只在 stop 时如此）。
  bool decode_one(AVFrame* out) {
    for (;;) {
      if (stop_flag_.load(std::memory_order_acquire)) return false;
      if (!ctx_ || !fmt_) {
        if (!live_) return false;
        if (!reopen("解码会话未就绪")) return false;
        continue;
      }
      int rc = avcodec_receive_frame(ctx_, out);
      if (rc == 0) {
        bool fmt_ok = (out->format == AV_PIX_FMT_CUDA);
        std::string fmt_err;
        if (!fmt_ok) {
          fmt_err = path_ + " 解出的不是 CUDA 帧（hw_device_ctx 没生效？）";
        } else if (out->hw_frames_ctx) {
          const auto* fc =
              reinterpret_cast<const AVHWFramesContext*>(out->hw_frames_ctx->data);
          if (fc->sw_format != AV_PIX_FMT_NV12) {
            fmt_ok = false;
            fmt_err = path_ + " 像素格式为 " +
                      (av_get_pix_fmt_name(fc->sw_format)
                           ? av_get_pix_fmt_name(fc->sw_format)
                           : "?") +
                      "，拼接 kernel 只支持 8bit NV12（请把相机设为 8bit H.264/HEVC）";
          }
        }
        if (!fmt_ok) {
          av_frame_unref(out);
          if (!live_) SWIM_CHECK(false, fmt_err);
          if (!reopen(fmt_err)) return false;
          continue;
        }
        eagain_fails_ = 0;
        decode_errs_ = 0;
        healthy_.store(true, std::memory_order_release);
        return true;
      }
      if (rc != AVERROR(EAGAIN) && rc != AVERROR_EOF) {
        if (!live_) SWIM_CHECK(false, av_msg("接收解码帧", rc));
        // 直播单路解码器错误绝不向外抛异常拖垮其他 5 路：本路自动重开恢复
        if (!reopen(av_msg("接收解码帧", rc))) return false;
        continue;
      }
      if (rc == AVERROR_EOF) {
        // 直播路的 EOF 是相机断开（RTSP 会话结束），重连而不是收摊
        if (!live_) return false;
        if (!reopen()) return false;
        continue;
      }
      rc = av_read_frame(fmt_, pkt_);
      if (rc < 0) {
        if (stop_flag_.load(std::memory_order_acquire)) return false;
        if (live_) {
          stalled_.store(true, std::memory_order_release);
          if (rc == AVERROR(EAGAIN) && ++eagain_fails_ < kMaxEagainFails) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
          }
          // socket 已超时（4s 无数据）或 EOF / IO 错：立即重连，绝不在死 socket 上再连等多次超时
          if (!reopen(rc == AVERROR_EOF ? "对端关闭连接" : av_msg("read", rc)))
            return false;
          continue;
        }
        if (flushed_) return false;
        flushed_ = true;
        avcodec_send_packet(ctx_, nullptr);     // 冲刷解码器里剩下的帧
        continue;
      }
      eagain_fails_ = 0;
      if (pkt_->stream_index != stream_) {
        av_packet_unref(pkt_);
        continue;
      }
      rc = avcodec_send_packet(ctx_, pkt_);
      av_packet_unref(pkt_);
      if (rc < 0) {
        if (!live_) SWIM_CHECK(false, av_msg("送入解码器", rc));
        // 直播码流偶发坏包先丢包容错；连续损坏则重开本路解码器，绝不崩溃整机
        if (rc == AVERROR_INVALIDDATA && ++decode_errs_ < kMaxDecodeErrs) {
          continue;
        }
        if (!reopen(av_msg("送入解码器", rc))) return false;
        continue;
      }
    }
  }

  void loop() try {
    // park() 过的路（含启动时离线延后连接的直播路）在这里补开：开不了就后台退避重连，
    // 绝不拖垮其余相机。
    if (parked_) {
      parked_ = false;
      std::string err;
      if (!try_open(err) && !reopen(err)) return finish(nullptr);
    }
    const auto period = std::chrono::duration<double, std::milli>(
        pace_ && pace_fps_ > 0 ? 1000.0 / pace_fps_ : 0.0);
    auto next_at = std::chrono::steady_clock::now();
    for (;;) {
      if (pace_) {
        next_at += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
        std::this_thread::sleep_until(next_at);
      }
      if (!live_) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_room_.wait(lk, [this] {
          return int(queue_.size()) < kLaneQueue || stop_;
        });
        if (stop_) break;
      } else {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) break;
      }
      AVFrame* f = av_frame_alloc();
      if (!f) {
        if (!live_) SWIM_CHECK(false, "分配 AVFrame 失败");
        if (!reopen("分配 AVFrame 失败")) break;
        continue;
      }
      bool ok = false;
      try {
        ok = decode_one(f);
      } catch (const std::exception& e) {
        av_frame_free(&f);
        if (!live_ || stop_flag_.load(std::memory_order_acquire)) throw;
        // 直播路兜底异常隔离：记日志并本路重连，绝不向外传播
        if (!reopen(e.what())) break;
        continue;
      }
      if (!ok) {
        av_frame_free(&f);
        break;
      }
      std::lock_guard<std::mutex> lk(mu_);
      while (int(queue_.size()) >= kLaneQueue) {
        AVFrame* old = queue_.front();
        queue_.pop();
        av_frame_free(&old);              // 归还 surface，否则解码器会缺帧
        ++dropped_;
      }
      queue_.push(f);
      ++decoded_;
      stalled_.store(false, std::memory_order_release);
      cv_ready_.notify_one();
    }
    finish(nullptr);
  } catch (...) {
    // 离线路异常存下来交给 pop() 在调用线程重抛；直播路已在上方隔离
    finish(std::current_exception());
  }

  void finish(std::exception_ptr e) {
    std::lock_guard<std::mutex> lk(mu_);
    err_ = e;
    done_ = true;
    cv_ready_.notify_all();
  }

  std::string      path_;
  AVBufferRef*     hw_ = nullptr;            // 本路独占的 hw device context
  AVFormatContext* fmt_ = nullptr;
  AVCodecContext*  ctx_ = nullptr;
  AVPacket*        pkt_ = nullptr;
  int     stream_ = -1, w_ = 0, h_ = 0;
  const char* codec_ = nullptr;             // cuvid 解码器名（字面量，不拥有）
  double  fps_ = 0;
  int64_t total_ = -1;
  bool    flushed_ = false;
  bool    live_ = false;                    // 直播流：满队列丢旧帧而不是背压
  bool    parked_ = false;                  // park() 过，等 loop() 补开
  bool    pace_ = false;                    // 离线路按帧率限速（混合来源时）
  double  pace_fps_ = 0;                    // 限速用的帧率（画布帧率，可被 --fps 覆盖）
  int     eagain_fails_ = 0;                // 连续瞬时 EAGAIN 次数
  int     decode_errs_ = 0;                 // 连续解码包错次数（live 下先跳包，超阈值重连）
  // 跨线程：解码线程写，消费者（stitch_loop）读。不健康或卡顿(stalled_)时 pop 0 ms 立即返回 Stall，
  // 绝不拖垮其它健康相机。
  std::atomic<bool>    healthy_{true};
  std::atomic<bool>    stalled_{false};
  std::atomic<bool>    stop_flag_{false};   // 供 AVIOInterruptCB 无锁轮询
  std::atomic<int64_t> reconnects_{0};      // 成功重连次数（运维要看的数）

  std::thread             worker_;
  mutable std::mutex      mu_;
  std::condition_variable cv_ready_, cv_room_;
  std::queue<AVFrame*>    queue_;
  bool                    stop_ = false, done_ = false;
  int64_t                 dropped_ = 0;     // 因追不上而丢弃的帧数（只在 live_）
  std::atomic<int64_t>    decoded_{0};      // 解出并入队的帧数（--show-fps 用）
  std::string             last_err_;
  std::exception_ptr      err_;
};

/// 每路的输入地址，按 LUT 的相机顺序。两种来源共用它，下游不再区分。
using LaneUris = std::vector<std::string>;

/// 目录 -> 每台相机一个片段。一个相机恰好一个文件，多于一个必须报错 ——
/// 静默挑一个等于把错误的相机贴到网格上，症状是接缝错位而不是报错。
LaneUris uris_from_dir(const std::string& dir, const StitchLut& lut) {
  namespace fs = std::filesystem;
  SWIM_CHECK(fs::is_directory(dir), "不是目录: " + dir);
  LaneUris out;
  for (int i = 0; i < lut.lanes(); ++i) {
    const std::string& cam = lut.camera(i);
    const std::string exact  = cam + ".mp4";
    const std::string suffix = "_" + cam + ".mp4";
    std::vector<std::string> hits;
    for (const auto& e : fs::directory_iterator(dir)) {
      const std::string name = e.path().filename().string();
      // AppleDouble 残片（._name）会匹配后缀，且只有 4 KB 非视频内容
      if (name.rfind("._", 0) == 0) continue;
      if (name == exact ||
          (name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0))
        hits.push_back(e.path().string());
    }
    SWIM_CHECK(hits.size() == 1,
               "在 " + dir + " 里为 " + cam + " 找到 " +
                   std::to_string(hits.size()) + " 个片段（应恰好 1 个）");
    out.push_back(hits[0]);
  }
  return out;
}

/// 相机清单文件 -> 每台相机一个地址。每行 `<相机>=<地址>`，`#` 起注释，空行忽略。
/// 用显式的 `相机=地址` 而不是「按行序对应」：现场六台相机的 IP 尾数与 mesh 顺序
/// 不同（20260730 那批实测是 cam3 cam2 cam1 cam4 cam5 cam6），按行序写迟早错位，
/// 而错位的症状是接缝错乱、不报错。
///
/// **允许只给一部分相机**：没列出的那路留空，画布上它的区域是黑的。分批上线
/// （先装两台）与单相机联调都要靠这个，否则本地只有一台相机时根本跑不起来。
LaneUris uris_from_list(const std::string& path, const StitchLut& lut) {
  std::ifstream f(path);
  SWIM_CHECK(f.good(), "无法打开相机清单 " + path);
  std::map<std::string, std::string> map;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    if (!line.empty() && line.back() == '\r') line.pop_back();   // 允许 CRLF
    // 剥 UTF-8 BOM：这个文件是给人在记事本里改的，交付包的模板就带 BOM
    // （见 docs/windows.md 的编码约定）。不剥掉，第一行的相机名会带三个不可见
    // 字节而匹配不上，报错还指向「格式不对」。
    if (lineno == 1 && line.size() >= 3 &&
        static_cast<unsigned char>(line[0]) == 0xEF &&
        static_cast<unsigned char>(line[1]) == 0xBB &&
        static_cast<unsigned char>(line[2]) == 0xBF)
      line.erase(0, 3);
    const size_t begin = line.find_first_not_of(" \t");
    if (begin == std::string::npos || line[begin] == '#') continue;
    const size_t eq = line.find('=', begin);
    SWIM_CHECK(eq != std::string::npos,
               path + ":" + std::to_string(lineno) + " 需要 `相机=地址` 形式");
    std::string key = line.substr(begin, eq - begin);
    std::string val = line.substr(eq + 1);
    while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
    const size_t vb = val.find_first_not_of(" \t");
    val = vb == std::string::npos ? "" : val.substr(vb);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
    SWIM_CHECK(map.emplace(key, val).second,
               path + " 里 " + key + " 出现了两次");
  }
  LaneUris out;
  int active = 0;
  for (int i = 0; i < lut.lanes(); ++i) {
    auto it = map.find(lut.camera(i));
    out.push_back(it == map.end() ? std::string() : it->second);
    if (!out.back().empty()) ++active;
  }
  SWIM_CHECK(active > 0,
             path + " 里没有一台相机与 LUT 对得上（LUT 需要: " + [&] {
               std::string s;
               for (int i = 0; i < lut.lanes(); ++i)
                 s += (i ? " " : "") + lut.camera(i);
               return s;
             }() + "）");
  return out;
}

/// 六路 NVDEC + CUDA 拼接的帧源。
///
/// 同步纪律（与 PrefetchSource 同构，理由不同）：
///   - 拼接排在本类自己的 stream 上，next() 返回前 cudaEventSynchronize，
///     因为 Pipeline 不做任何跨 stream 等待（它只在自己的 stream 上排 kernel）。
///   - 画布环深 ring 决定「多久之后复用同一格」。Pipeline 每帧都会
///     cudaEventSynchronize(ev_count_)，那会迫使它 stream 上此前排的全部工作
///     （含上一帧的 crop_affine 与整帧 D2H）完成，所以领先不超过 1 帧；
///     ring>=3 即安全，默认 4 留余量。
///   - 六路的 AVFrame 必须活到拼接 kernel 读完才能 free：free 会把 surface 还给
///     解码器，提前还就是边解码边覆写正在被读的显存。因此每格记住它的 6 个
///     AVFrame，等该格的 event 之后才释放。
class StitchFrameSource final : public FrameSource {
 public:
  StitchFrameSource(const std::string& spec, bool spec_is_list,
                    const std::string& lut_path, double fps, bool rot180,
                    int ring)
      : ring_n_(ring), rot180_(rot180) {
    SWIM_CHECK(ring_n_ >= 3, "拼接画布环深须 >= 3");
    // 顺序要紧：av_hwdevice_ctx_create(AV_CUDA_USE_PRIMARY_CONTEXT) 要设置
    // primary context 的 flags，若 CUDA runtime API（cudaMalloc 等）已激活它就会
    // 失败（-129）。每路各建一份（见 NvdecLane 的注释），所以这里先建一个临时的
    // 把 flags 定住，再 load LUT（它会 cudaMalloc）。临时的随即释放 ——
    // primary context 的 flags 一旦设定就一直保持。
    AVBufferRef* seed = nullptr;
    const int rc = av_hwdevice_ctx_create(&seed, AV_HWDEVICE_TYPE_CUDA, "0",
                                          nullptr, AV_CUDA_USE_PRIMARY_CONTEXT);
    SWIM_CHECK(rc >= 0, av_msg("创建 CUDA 硬解上下文", rc) +
                            "（拼接源必须在任何 CUDA 分配之前构造）");

    lut_ = StitchLut::load(lut_path);
    const int n = lut_->lanes();
    const LaneUris uris = spec_is_list ? uris_from_list(spec, *lut_)
                                       : uris_from_dir(spec, *lut_);
    // lanes_ 与 LUT 的 lane 一一对应，缺的那路存 nullptr（画布上是黑的）。
    // 保持下标对齐而不是压紧数组，是因为 lane i 的查找表就是 lut 的第 i 条。
    for (int i = 0; i < n; ++i) {
      const std::string& uri = uris[size_t(i)];
      if (uri.empty()) {
        printf("[Stitch] lane %d = %-6s <- (未配置，该区域留黑)\n", i,
               lut_->camera(i).c_str());
        lanes_.push_back(nullptr);
        continue;
      }
      // 打开前先报地址：六路 RTSP 里若有一台不通，卡住的是哪一台要能一眼看出
      // （avformat 的连接超时是 5 s，没有这行就只是黑屏等着）。
      printf("[Stitch] lane %d = %-6s <- %s ...\n", i, lut_->camera(i).c_str(),
             uri.c_str());
      fflush(stdout);
      auto lane = std::make_unique<NvdecLane>(uri, lut_->src_w(), lut_->src_h());
      if (lane->healthy()) {
        printf("[Stitch] lane %d = %-6s %dx%d %.2f fps %s %s\n", i,
               lut_->camera(i).c_str(), lane->width(), lane->height(),
               lane->fps(), lane->codec(), lane->live() ? "直播流" : "离线片段");
      } else {
        printf("[Stitch] lane %d = %-6s 离线待重连（其余相机正常启动，本路暂留黑）：%s\n",
               i, lut_->camera(i).c_str(), lane->last_error().c_str());
      }
      fflush(stdout);
      lanes_.push_back(std::move(lane));
    }
    av_buffer_unref(&seed);

    // 各路必须同分辨率：拼接表按单一源尺寸烘的，混着不同尺寸会越界采样。
    // 帧率取各路最大值（用于划水/速度的时间轴）；直播流的 total 是 -1，
    // 用 min 会让整体退化成 -1 —— 那正是想要的（流没有总帧数）。
    bool live = false;
    for (int i = 0; i < n; ++i) {
      if (!lanes_[i]) continue;
      SWIM_CHECK(lanes_[i]->width() == lut_->src_w() &&
                     lanes_[i]->height() == lut_->src_h(),
                 lanes_[i]->path() + " 是 " + std::to_string(lanes_[i]->width()) +
                     "x" + std::to_string(lanes_[i]->height()) + "，而 LUT 按 " +
                     std::to_string(lut_->src_w()) + "x" +
                     std::to_string(lut_->src_h()) + " 烘制");
      if (lanes_[i]->live() || lanes_[i]->total() <= 0) live = true;
      total_ = total_ < 0 ? lanes_[i]->total()
                          : std::min(total_, lanes_[i]->total());
      fps_ = std::max(fps_, lanes_[i]->fps());
    }
    has_live_ = live;
    if (live) total_ = -1;
    if (fps_ <= 0) fps_ = 30.0;
    // --fps 覆盖：相机侧改成 4KP29.97 后流里仍可能报 59.94（实测 ZCam 的
    // avg_frame_rate 跟不上 movfmt 切换），时间轴按错的帧率走会让速度整体翻倍。
    // 只改时间轴与离线路限速，不影响解码。
    if (fps > 0) {
      printf("[Stitch] --fps %.3f 覆盖源自报的 %.3f（时间轴与限速按前者）\n", fps, fps_);
      fps_ = fps;
    }

    bytes_ = size_t(lut_->canvas_w()) * lut_->canvas_h() * 3;
    last_.resize(size_t(n), nullptr);
    SWIM_CUDA(cudaStreamCreate(&stream_));
    slots_.resize(size_t(ring_n_));
    for (auto& s : slots_) {
      SWIM_CUDA(cudaMalloc(&s.canvas, bytes_));
      SWIM_CUDA(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    }
    printf("[Stitch] %d 路 NVDEC -> 画布 %dx%d，环 %d x %.1f MB，%.2f fps 总帧 %lld%s\n",
           n, lut_->canvas_w(), lut_->canvas_h(), ring_n_, double(bytes_) / 1e6,
           fps_, static_cast<long long>(total_),
           live ? "（含直播流：跟不上时丢旧帧）" : "");
    // 混合来源时给离线路限速，理由见 NvdecLane::loop()。全离线时不限速
    // （那是批处理，越快越好）；全直播时也不需要（各路本来就由相机定速）。
    bool any_file = false;
    for (auto& lane : lanes_) any_file = any_file || (lane && !lane->live());
    pace_ = live && any_file;
    if (pace_) printf("[Stitch] 混合来源：离线路按帧率限速，避免饿死直播路\n");
    // **解码线程推迟到第一次 next() 才起**，直播路的 socket 也先放掉（park）。
    // 构造完到第一次取帧之间，主线程还要烘 TRT engine —— 换代显卡的首次启动是
    // 几分钟。这期间若六路 RTSP 已经 PLAY 着没人读，TCP 缓冲堆满就会一路
    // -138 超时 + 重连刷屏（现场日志实测），engine 转完还得等六路各重连一次。
    // 探参数（分辨率/帧率/编码）必须在这之前做完，所以是「先探后放」。
    for (auto& lane : lanes_)
      if (lane && lane->live() && lane->healthy()) lane->park();
    if (live)
      printf("[Stitch] 已连相机先松开拉流；等模型就绪后六路独立拉流与断线自愈启动\n");
    fflush(stdout);
  }

  ~StitchFrameSource() override {
    // 直播流的运维三项：丢了多少帧（追不上相机帧率）、重连了几次、整帧靠旧帧
    // 顶住了多少帧（掉线时长的直接度量）。持续增长都说明现场有问题。
    int64_t drops = 0, recon = 0;
    for (auto& lane : lanes_)
      if (lane && lane->live()) {
        drops += lane->dropped();
        recon += lane->reconnects();
      }
    if (drops > 0)
      printf("[Stitch] 直播流累计丢弃 %lld 帧（追不上相机帧率时的正常行为）\n",
             static_cast<long long>(drops));
    if (recon > 0 || held_.load() > 0)
      printf("[Stitch] 掉线重连 %lld 次，整帧沿用旧画面 %lld 帧\n",
             static_cast<long long>(recon), static_cast<long long>(held_.load()));
    // 先置停机位并停掉各路解码，唤醒可能卡在 pop() 或背压上的拼接预取线程
    {
      std::lock_guard<std::mutex> lk(stitch_mu_);
      stitch_stop_ = true;
    }
    stitch_cv_room_.notify_all();
    stitch_cv_ready_.notify_all();
    for (auto& lane : lanes_)
      if (lane) lane->stop();
    if (stitch_worker_.joinable()) stitch_worker_.join();
    if (stream_) cudaStreamSynchronize(stream_);
    for (auto*& f : last_)
      if (f) av_frame_free(&f);
    for (auto& s : slots_) {
      if (s.canvas) cudaFree(s.canvas);
      if (s.done) cudaEventDestroy(s.done);
    }
    if (stream_) cudaStreamDestroy(stream_);
    lanes_.clear();                    // 每路自带 hw ctx，随它一起释放
    lut_.reset();
  }

  bool next(GpuFrame& out) override {
    // 解码与拼接预取线程都在这里才起（构造时只探参数，避免烘 engine 期间拉流堆缓冲）。
    if (!started_) {
      started_ = true;
      printf("[Stitch] 模型已就绪，开始取帧（%d 路解码线程 + 异步拼接线程）\n",
             lut_->lanes());
      fflush(stdout);
      stat_decoded_.assign(lanes_.size(), 0);   // 到帧率的差分基准从此刻起算
      stat_ms_ = now_ms();
      for (auto& lane : lanes_)
        if (lane) lane->start(pace_, fps_);
      stitch_worker_ = std::thread([this] { stitch_loop(); });
    }
    std::unique_lock<std::mutex> lk(stitch_mu_);
    stitch_cv_ready_.wait(lk, [this] {
      return !stitch_q_.empty() || stitch_done_ || stitch_stop_;
    });
    if (stitch_q_.empty()) {
      if (stitch_err_) {
        auto e = stitch_err_;
        stitch_err_ = nullptr;
        std::rethrow_exception(e);
      }
      return false;
    }
    out = stitch_q_.front();
    stitch_q_.pop();
    stitch_cv_room_.notify_one();
    return true;
  }

  int     width()  const override { return lut_->canvas_w(); }
  int     height() const override { return lut_->canvas_h(); }
  double  fps()    const override { return fps_; }
  int64_t total()  const override { return total_; }
  const char* backend() const override { return "nvdec-stitch"; }

  /// 每路的**到帧率**（上次调用以来解出的帧数 / 墙钟）+ 三项累计计数。
  /// 端到端帧率掉下来时，这一行当场把责任分清：某一路明显低于其余路 = 那台相机
  /// 或它那段网络的问题；六路一起低 = 下游（NVDEC 吞吐 / 推理）跟不上。
  /// 从前这三项只在退出时打一次，掉帧发生在运行中却看不见，只能事后猜。
  std::string status() const override {
    const double t = now_ms();
    const double dt = (t - stat_ms_) / 1000.0;
    stat_ms_ = t;
    std::string s = "| 到帧";
    char buf[32];
    int64_t drops = 0, recon = 0;
    for (size_t i = 0; i < lanes_.size(); ++i) {
      const int64_t d = lanes_[i] ? lanes_[i]->decoded() : 0;
      snprintf(buf, sizeof buf, " %.1f",
               dt > 0 ? double(d - stat_decoded_[i]) / dt : 0.0);
      stat_decoded_[i] = d;
      s += buf;
      if (lanes_[i] && lanes_[i]->live()) {
        drops += lanes_[i]->dropped();
        recon += lanes_[i]->reconnects();
      }
    }
    snprintf(buf, sizeof buf, " 丢%lld 顶%lld 重连%lld",
             static_cast<long long>(drops), static_cast<long long>(held_.load()),
             static_cast<long long>(recon));
    return s + buf;
  }

  int64_t total_reconnects() const override {
    int64_t recon = 0;
    for (const auto& lane : lanes_)
      if (lane && lane->live()) recon += lane->reconnects();
    return recon;
  }

  std::vector<std::string> stream_uris() const override {
    std::vector<std::string> out;
    for (const auto& lane : lanes_)
      if (lane && lane->live()) out.push_back(lane->path());
    return out;
  }

  std::string health_json() const override {
    int configured = 0, online = 0, reconnecting = 0, stalled_cnt = 0;
    int64_t drops = 0, recon = 0;
    std::string lanes_json = "[";
    for (size_t i = 0; i < lanes_.size(); ++i) {
      if (i) lanes_json.push_back(',');
      const std::string& cam = lut_->camera(int(i));
      const NvdecLane* ln = lanes_[i].get();
      if (!ln) {
        lanes_json += "{\"cam\":\"" + json_escape_local(cam) +
                      "\",\"configured\":false,\"live\":false,\"online\":false,\"stalled\":false,"
                      "\"reconnects\":0,\"drops\":0,\"decoded\":0,\"error\":\"\"}";
        continue;
      }
      ++configured;
      const bool on = ln->healthy();
      const bool st = ln->live() && ln->stalled();
      if (on) ++online;
      else if (ln->live()) ++reconnecting;
      if (on && st) ++stalled_cnt;
      const int64_t r = ln->reconnects();
      const int64_t d = ln->dropped();
      if (ln->live()) {
        recon += r;
        drops += d;
      }
      char item[512];
      snprintf(item, sizeof item,
               "{\"cam\":\"%s\",\"configured\":true,\"live\":%s,\"online\":%s,\"stalled\":%s,"
               "\"reconnects\":%lld,\"drops\":%lld,\"decoded\":%lld,\"error\":\"%s\"}",
               json_escape_local(cam).c_str(),
               ln->live() ? "true" : "false",
               on ? "true" : "false",
               st ? "true" : "false",
               static_cast<long long>(r), static_cast<long long>(d),
               static_cast<long long>(ln->decoded()),
               json_escape_local(ln->last_error()).c_str());
      lanes_json += item;
    }
    lanes_json.push_back(']');
    const bool all_ok = configured > 0 && online == configured && stalled_cnt == 0;
    char head[360];
    snprintf(head, sizeof head,
             "{\"backend\":\"nvdec-stitch\",\"live\":%s,\"healthy\":%s,"
             "\"configured\":%d,\"online\":%d,\"reconnecting\":%d,\"stalled_lanes\":%d,"
             "\"reconnects\":%lld,\"drops\":%lld,\"held\":%lld,\"lanes\":",
             has_live_ ? "true" : "false", all_ok ? "true" : "false",
             configured, online, reconnecting, stalled_cnt,
             static_cast<long long>(recon), static_cast<long long>(drops),
             static_cast<long long>(held_.load(std::memory_order_relaxed)));
    return std::string(head) + lanes_json + "}";
  }

 private:
  /// 给同一张 surface 再加一个引用（不拷像素）。用于「掉线时顶住的上一帧」：
  /// 它与画布环里的那一份指向同一块显存，各自 av_frame_free 独立计数。
  static AVFrame* ref_of(const AVFrame* src) {
    AVFrame* f = av_frame_alloc();
    SWIM_CHECK(f != nullptr, "分配 AVFrame 失败");
    const int rc = av_frame_ref(f, src);
    if (rc < 0) {
      av_frame_free(&f);
      SWIM_CHECK(false, av_msg("引用上一帧", rc));
    }
    return f;
  }

  /// 画布环的一格：画布显存 + 拼接完成事件（lane 描述按值传参进 kernel，无需额外缓冲）。
  struct Slot {
    void*       canvas = nullptr;
    cudaEvent_t done   = nullptr;
  };

  void finish_stitch(std::exception_ptr e) {
    std::lock_guard<std::mutex> lk(stitch_mu_);
    stitch_err_  = e;
    stitch_done_ = true;
    stitch_cv_ready_.notify_all();
  }

  /// 后台异步拼接线程：在推理算第 t 帧的同时提前取第 t+1 帧的六路 NVDEC 并完成拼接，
  /// 下游通过 GpuFrame::ready 事件在 GPU 流间同步，不阻塞 CPU。
  void stitch_loop() try {
    const int n = lut_->lanes();
    // 队列容量 = 1：1 格给上游异步收尾 + 1 格正在推理 + 1 格在队列待取 + 1 格正在拼 = 4 格，
    // 在默认 ring=4 下物理上绝不覆写正在被读取的画布，同时完全隐藏拼接与取帧等待。
    const size_t q_cap = size_t(std::max(1, ring_n_ - 3));
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(stitch_mu_);
        stitch_cv_room_.wait(lk, [this, q_cap] {
          return stitch_q_.size() < q_cap || stitch_stop_;
        });
        if (stitch_stop_) break;
      }

      Slot& s = slots_[size_t(idx_ % ring_n_)];
      // 本帧的六路源帧只在拼接 kernel 期间持有：推出 GpuFrame 后本线程等待 s.done
      // 立刻归还 NV12 surface，避免扣押整个画布环。
      struct FrameGuard {
        std::vector<AVFrame*> frames;
        explicit FrameGuard(size_t count) : frames(count, nullptr) {}
        ~FrameGuard() {
          for (auto*& f : frames)
            if (f) av_frame_free(&f);
        }
      } cur{size_t(n)};

      StitchParams params{};
      params.n = n;
      int fresh = 0;
      bool eof = false;
      // 整帧 6 路共享同一个等待截止时间（30fps 下约 50 ms）：即便多路同时卡住，
      // 整帧总等待也不会叠加成 N 倍，其余健康相机始终维持满帧率出画。
      const int frame_budget_ms =
          std::clamp(int(1000.0 / (fps_ > 0 ? fps_ : 30.0) * 1.5), 35, 65);
      const auto frame_deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(frame_budget_ms);
      for (int i = 0; i < n; ++i) {
        StitchLane lane = lut_->lanes_view()[size_t(i)];
        NvdecLane* src = lanes_[size_t(i)].get();
        AVFrame* f = nullptr;
        if (src) {
          const NvdecLane::Got got = src->pop(f, frame_deadline);
          if (got == NvdecLane::Got::End) { eof = true; break; }
          if (got == NvdecLane::Got::Frame) ++fresh;
          else if (last_[size_t(i)]) f = ref_of(last_[size_t(i)]);
        }
        if (!f) {
          lane.weight = nullptr;
          lane.luma = lane.chroma = nullptr;
          lane.bw = lane.bh = 0;
          params.lanes[i] = lane;
          continue;
        }
        cur.frames[size_t(i)] = f;
        if (src && src->live()) {
          if (last_[size_t(i)]) av_frame_free(&last_[size_t(i)]);
          last_[size_t(i)] = ref_of(f);
        }
        lane.luma = f->data[0];
        lane.chroma = f->data[1];
        lane.luma_pitch = f->linesize[0];
        lane.chroma_pitch = f->linesize[1];
        params.lanes[i] = lane;
      }
      if (eof) break;

      if (fresh == 0) {
        ++held_;
        const int wait_ms = int(fps_ > 0 ? 1000.0 / fps_ : 33.0);
        std::unique_lock<std::mutex> lk(stitch_mu_);
        if (stitch_cv_room_.wait_for(lk, std::chrono::milliseconds(std::max(1, wait_ms)),
                                     [this] { return stitch_stop_; })) {
          break;
        }
      }
      launch_stitch(params, static_cast<uint8_t*>(s.canvas),
                    lut_->canvas_w(), lut_->canvas_h(), lut_->src_w(),
                    lut_->src_h(), rot180_, stream_);
      SWIM_CUDA(cudaEventRecord(s.done, stream_));

      GpuFrame out;
      out.data  = static_cast<uint8_t*>(s.canvas);
      out.w     = lut_->canvas_w();
      out.h     = lut_->canvas_h();
      out.index = idx_++;
      out.ready = s.done;
      {
        std::lock_guard<std::mutex> lk(stitch_mu_);
        if (stitch_stop_) {
          SWIM_CUDA(cudaEventSynchronize(s.done));
          break;
        }
        stitch_q_.push(out);
      }
      stitch_cv_ready_.notify_one();
      // 推完就让下游在 GPU 侧排入推理；本线程等完 s.done 立刻归还 6 路 NV12 surface
      SWIM_CUDA(cudaEventSynchronize(s.done));
    }
    finish_stitch(nullptr);
  } catch (...) {
    finish_stitch(std::current_exception());
  }

  std::unique_ptr<StitchLut>  lut_;
  std::vector<std::unique_ptr<NvdecLane>> lanes_;
  std::vector<AVFrame*>       last_;   // 每路最后一帧（只直播路留），掉线时顶住
  std::vector<Slot>           slots_;
  cudaStream_t stream_ = nullptr;
  size_t  bytes_ = 0;
  int     ring_n_ = 4;
  bool    rot180_ = false;             // 画布整体转 180°，在拼接落点上完成
  double  fps_ = 0;
  int64_t total_ = -1, idx_ = 0;
  std::atomic<int64_t> held_{0};       // 整帧都是「顶住的旧帧」的次数（跨线程读）
  // status() 的差分基准。const 方法里要更新，故 mutable —— 它只被后处理线程
  // （--show-fps 的打印处）调用，单读者，不需要加锁。
  mutable double               stat_ms_ = 0;
  mutable std::vector<int64_t> stat_decoded_;
  bool    has_live_ = false;           // 至少有一路是网络直播流
  bool    pace_ = false;               // 混合来源：离线路按帧率限速
  bool    started_ = false;            // 解码与拼接线程已起（首次 next() 时置位）

  std::thread             stitch_worker_;
  std::mutex              stitch_mu_;
  std::condition_variable stitch_cv_ready_, stitch_cv_room_;
  std::queue<GpuFrame>    stitch_q_;
  bool                    stitch_stop_ = false, stitch_done_ = false;
  std::exception_ptr      stitch_err_;
};

}  // namespace

std::unique_ptr<FrameSource> StitchSource::open(const std::string& spec,
                                                const std::string& lut_path,
                                                double fps, bool rot180,
                                                int ring) {
  // 目录 = 一批离线片段，文件 = 相机清单（每行 `相机=地址`，地址可为 rtsp://）。
  // 两者都只是「怎么给六个地址」，NvdecLane 内部不区分。
  const bool is_list = !std::filesystem::is_directory(spec);
  return std::make_unique<StitchFrameSource>(spec, is_list, lut_path, fps,
                                             rot180, ring);
}

}  // namespace swim
