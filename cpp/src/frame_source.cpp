#include "swim/frame_source.h"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "swim/proc.h"

namespace swim {
namespace {

/// 解码预取骨架：device 环 + 每格锁页 host 缓冲 + 预取线程 + 背压。
/// 子类只需实现 read_into()「把一帧 BGR24 写进 dst」，H2D、环轮转、线程与
/// 异常传递全在这里，两条 CPU 解码路径不重复一行。
///
/// prefetch=true 时解码(13~17 ms/帧 @5002x2102)与推理重叠，否则串行会吃掉
/// 一半吞吐；环深度决定最多预取多少帧（同时也是背压上限）。
class PrefetchSource : public FrameSource {
 public:
  /// name 是后端标识（"ffmpeg-pipe" / "opencv"）：backend() 的 "(prefetch)"
  /// 后缀两条路径完全一样，所以在这里拼一次存进成员 —— backend() 返回
  /// const char*，指向的字符串必须活得跟对象一样长，不能返回临时量。
  /// label_ 先按无后缀初始化，start() 知道 prefetch 后再补后缀，避免
  /// 构造中途（start 之前）调 backend() 拿到空串。
  explicit PrefetchSource(const char* name) : name_(name), label_(name) {}

  // 子类析构已 shutdown()，这里只是兜底（幂等），保证 worker 停了才回收缓冲
  ~PrefetchSource() override {
    shutdown();
    if (stream_) cudaStreamSynchronize(stream_);   // 可能还有 H2D 在飞
    for (auto* e : ev_) cudaEventDestroy(e);
    for (auto* p : dev_) cudaFree(p);
    for (auto* p : pin_) cudaFreeHost(p);
    if (stream_) cudaStreamDestroy(stream_);
  }

  bool next(GpuFrame& out) override {
    if (!prefetch_) {
      if (!fill(out)) return false;
      return true;
    }
    std::unique_lock<std::mutex> lk(mu_);
    // 谓词必须带 stop_：否则析构时若队列空且 done_ 未置，消费者永久卡住
    cv_ready_.wait(lk, [this] { return !queue_.empty() || done_ || stop_; });
    if (queue_.empty()) {
      if (err_) {                     // 把解码线程的异常搬到调用线程再抛
        auto e = err_;
        err_ = nullptr;
        std::rethrow_exception(e);
      }
      return false;
    }
    out = queue_.front();
    queue_.pop();
    cv_full_.notify_one();
    return true;
  }

  int     width()  const override { return w_; }
  int     height() const override { return h_; }
  double  fps()    const override { return fps_; }
  int64_t total()  const override { return total_; }
  const char* backend() const override { return label_.c_str(); }

  std::string health_json() const override {
    const bool on = online_.load(std::memory_order_relaxed);
    char buf[256];
    snprintf(buf, sizeof buf,
             "{\"backend\":\"%s\",\"live\":%s,\"healthy\":%s,"
             "\"configured\":1,\"online\":%d,\"reconnecting\":%d,"
             "\"reconnects\":%lld,\"drops\":0,\"held\":0}",
             name_.c_str(), is_live_ ? "true" : "false", on ? "true" : "false",
             on ? 1 : 0, (is_live_ && !on) ? 1 : 0,
             static_cast<long long>(reconnects_.load(std::memory_order_relaxed)));
    return buf;
  }

  int64_t total_reconnects() const override {
    return reconnects_.load(std::memory_order_relaxed);
  }
  std::vector<std::string> stream_uris() const override {
    if (!is_live_ || live_uri_.empty()) return {};
    return {live_uri_};
  }

 protected:
  /// 子类构造末尾调用：此时宽高已知才能算 bytes_，也才允许起线程
  /// （线程要调用子类的 read_into，早于子类构造完成即为未定义行为）。
  void start(int w, int h, double fps, int64_t total, int ring, bool prefetch,
             bool is_live = false, std::string live_uri = {}) {
    SWIM_CHECK(w > 0 && h > 0, "输入尺寸非法");
    // ring<2 时背压谓词 queue_.size() < ring-1 恒为假 → 解码线程永久等待
    SWIM_CHECK(ring >= 2, "ring 须 >= 2");
    w_ = w; h_ = h;
    fps_ = fps > 0 ? fps : 30.0;      // 流媒体常读不到帧率
    total_ = total > 0 ? total : -1;
    is_live_ = is_live;
    live_uri_ = std::move(live_uri);
    online_.store(true, std::memory_order_relaxed);
    ring_n_ = ring;
    prefetch_ = prefetch;
    bytes_ = size_t(w_) * h_ * 3;
    label_ = prefetch_ ? name_ + "(prefetch)" : name_;

    // device 环 + 每格一块锁页 host 缓冲（H2D 走 DMA，比普通内存快约一倍）
    // 每格配一个 event：H2D 只在这里入队，由 next() 在消费侧等 ——
    // 解码线程不等拷贝完成，30 MB 的 H2D(约 3 ms)就与下一帧解码重叠掉了。
    dev_.resize(ring_n_);
    pin_.resize(ring_n_);
    ev_.resize(ring_n_);
    for (int i = 0; i < ring_n_; ++i) {
      SWIM_CUDA(cudaMalloc(&dev_[i], bytes_));
      SWIM_CUDA(cudaHostAlloc(&pin_[i], bytes_, cudaHostAllocDefault));
      SWIM_CUDA(cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming));
    }
    SWIM_CUDA(cudaStreamCreate(&stream_));
    if (prefetch_) worker_ = std::thread([this] { decode_loop(); });
  }

  /// 子类析构第一件事必须调用它（幂等）：停掉线程，之后才能安全销毁子类自己的
  /// 解码器/管道 —— worker 调的是子类的 read_into，子类先没了就是纯虚调用崩溃。
  void shutdown() {
    stop_flag_.store(true, std::memory_order_release);
    interrupt();
    if (!worker_.joinable()) return;
    {   // stop_ 必须在锁内置位：否则 worker 刚求完谓词、还没 wait 时
        // notify 会丢失（lost wakeup），join 永久阻塞
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_full_.notify_all();
    cv_ready_.notify_all();
    worker_.join();
  }

  /// 子类可选覆盖：在 shutdown() 时主动打断阻塞在读管道上的网络流。
  virtual void interrupt() noexcept {}

  bool is_stopping() const noexcept {
    return stop_flag_.load(std::memory_order_acquire);
  }

  /// 可中断退避休眠（每 100 ms 检查一次停机标记）。返回 false 表示收到停机。
  bool wait_backoff_ms(int ms) const {
    for (int left = ms; left > 0; left -= 100) {
      if (is_stopping()) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(std::min(left, 100)));
    }
    return !is_stopping();
  }

  /// 填一帧 BGR24（恰好 bytes_ 字节）进 dst；返回 false 表示流结束。
  virtual bool read_into(void* dst) = 0;

  size_t                bytes_ = 0;       // 一帧字节数，供 read_into 用
  bool                  is_live_ = false;
  std::string           live_uri_;
  std::atomic<bool>     online_{true};
  std::atomic<int64_t>  reconnects_{0};
  std::atomic<bool>     stop_flag_{false};

 private:
  /// 解一帧到锁页缓冲并把 H2D 入队（不等它完成）。idx_ 只被「worker 或 next()」
  /// 其中一方推进（prefetch_ 决定是哪一方），故无需加锁。
  bool fill(GpuFrame& out) {
    const int slot = int(idx_ % ring_n_);
    // 该格上一轮的 H2D 必须已完成，否则会边传边覆写锁页缓冲。
    // 环深 >= 2 且消费者已等过 event，正常情况下这里不阻塞。
    SWIM_CUDA(cudaEventSynchronize(ev_[slot]));
    if (!read_into(pin_[slot])) {
      if (idx_ == 0) printf("[Source] 首帧读取失败：输入为空或解码器无输出\n");
      return false;
    }
    out.data = static_cast<uint8_t*>(dev_[slot]);
    out.w = w_; out.h = h_; out.index = idx_++;
    out.ready = ev_[slot];
    SWIM_CUDA(cudaMemcpyAsync(out.data, pin_[slot], bytes_,
                              cudaMemcpyHostToDevice, stream_));
    SWIM_CUDA(cudaEventRecord(ev_[slot], stream_));
    return true;
  }

  void decode_loop() try {
    GpuFrame f;
    // 预留 1 格给上游异步 pose/D2H 收尾，避免覆写上一帧仍在显存中被读的槽位
    const int q_cap = std::max(1, ring_n_ - 2);
    for (;;) {
      {   // 队列满则等消费者取走，形成背压（不会无限预取吃内存）
        std::unique_lock<std::mutex> lk(mu_);
        cv_full_.wait(lk, [this, q_cap] {
          return int(queue_.size()) < q_cap || stop_;
        });
        if (stop_) break;
      }
      if (!fill(f)) break;
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push(f);
      cv_ready_.notify_one();
    }
    mark_done(nullptr);
  } catch (...) {
    // 异常在非主线程逃逸会直接 std::terminate（进程无声死掉），
    // 所以存下来交给 next() 在调用线程 rethrow。
    mark_done(std::current_exception());
  }

  void mark_done(std::exception_ptr e) {
    std::lock_guard<std::mutex> lk(mu_);
    err_  = e;
    done_ = true;
    cv_ready_.notify_all();
  }

  std::vector<void*> dev_, pin_;
  std::vector<cudaEvent_t> ev_;             // 每格一个：标记该格 H2D 完成
  cudaStream_t stream_   = nullptr;
  int          ring_n_   = 4;
  bool         prefetch_ = true;
  std::string  name_;                       // 子类给的后端名
  std::string  label_;                      // name_ [+ "(prefetch)"]，backend() 返回它
  int      w_ = 0, h_ = 0;
  double   fps_ = 30.0;
  int64_t  total_ = -1, idx_ = 0;

  std::thread             worker_;
  std::mutex              mu_;              // 保护以下四个成员
  std::condition_variable cv_ready_, cv_full_;
  std::queue<GpuFrame>    queue_;
  bool                    stop_ = false, done_ = false;
  std::exception_ptr      err_;
};

/// 网络流要额外给 ffmpeg/ffprobe 的选项（放在 -i 之前才生效）。
///   rtsp_transport tcp   默认的 UDP 在 4K 码率下丢包会花屏（满屏
///                        "error while decoding MB"），仅 RTSP/RTSPS 有效
///   timeout / rw_timeout socket IO 超时（微秒），连不上时不要无限期卡住
/// 离线文件不需要任何选项，多给也无害但没必要。
std::string stream_opts(const std::string& uri) {
  if (!is_stream(uri)) return "";
  if (uri.rfind("rtsp://", 0) == 0 || uri.rfind("rtsps://", 0) == 0)
    return "-rtsp_transport tcp -allowed_media_types video -buffer_size 4194304 -timeout 4000000 ";
  return "-rw_timeout 4000000 ";
}

/// ffprobe 探到的流信息。ok=false 表示不可用（ffprobe 缺失/字段缺失/尺寸非法），
/// 调用方据此回退 OpenCV。
struct Probe {
  bool    ok = false;
  int     w = 0, h = 0;
  double  fps = 0;
  int64_t total = -1;
};

/// 用 ffprobe 探流。输出为每行一个值，顺序 = -show_entries 的声明顺序
/// （实测与命令行里字段先后无关，故按固定顺序解析是安全的）：
///   width / height / r_frame_rate(num/den) / nb_frames(可能是 N/A)
/// 走 Proc 的二进制读模式：几十字节的文本没有吞吐需求，缓冲用默认值；
/// 二进制读不影响解析 —— 下面本来就在剥行尾的 \r。
Probe probe(const std::string& uri) {
  const std::string cmd =
      "ffprobe -v error " + stream_opts(uri) + "-select_streams v:0 -show_entries "
      "stream=width,height,r_frame_rate,nb_frames "
      "-of default=noprint_wrappers=1:nokey=1 -i \"" + uri + "\"";
  Proc p(cmd, Proc::Mode::Read);
  if (!p) return {};

  char line[256];
  std::string v[4];
  int n = 0;
  while (n < 4 && fgets(line, sizeof line, p.file())) {
    std::string s(line);
    // 去掉行尾 \r\n（Windows 下 ffprobe 输出 CRLF）与首尾空白
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
      s.pop_back();
    if (!s.empty()) v[n++] = s;
  }
  if (n < 4) return {};

  Probe r;
  try {
    r.w = std::stoi(v[0]);
    r.h = std::stoi(v[1]);
    const size_t slash = v[2].find('/');          // r_frame_rate 是 num/den
    const double num = std::stod(v[2].substr(0, slash));
    const double den = slash == std::string::npos ? 1.0
                                                  : std::stod(v[2].substr(slash + 1));
    r.fps = den > 0 ? num / den : 0;
    r.total = v[3] == "N/A" ? -1 : std::stoll(v[3]);   // 流媒体无总帧数
  } catch (...) {
    return {};                                    // 字段不是数字，按不可用处理
  }
  r.ok = r.w > 0 && r.h > 0;
  return r;
}

/// ffmpeg 管道解码：子进程解到 rawvideo bgr24，本进程 fread 直接读进锁页缓冲，
/// 比 OpenCV 路径省掉一次整帧 memcpy（5002x2102 每帧 30 MB）。
/// 实测 13.0 ms/帧，对比 OpenCV(MSMF) 的 16.9 ms/帧。这条路的地板就是 ffmpeg
/// CLI 自己：同样命令落 NUL 实测 10~13.5 ms/帧，取决于文件是否在系统页缓存里
/// （热读 10.0~10.2，冷读要再算上磁盘 IO）；其中纯解码不出像素（-f null -）
/// 7.0 ms/帧，余量是 swscale 转 bgr24。即本实现已贴住地板，不必再优化搬运。
/// 注意这些数只对同一条视频、同一台机器可比 —— 别把单值当常量引用。
/// 附带好处：解码在独立进程，与本进程的 GPU 推理天然并行。
class FfmpegSource final : public PrefetchSource {
 public:
  FfmpegSource(const std::string& uri, const Probe& pr, bool rot180, int ring,
               bool prefetch)
      : PrefetchSource("ffmpeg-pipe"),
        cmd_("ffmpeg -hide_banner -loglevel error -nostdin -noautorotate " +
             stream_opts(uri) + "-i \"" + uri + "\" -map 0:v:0 -an" +
             (rot180 ? " -vf hflip,vflip" : "") +
             " -f rawvideo -pix_fmt bgr24 pipe:1"),
        live_(is_stream(uri)) {
    pipe_ = std::make_unique<Proc>(cmd_, Proc::Mode::Read, 128u << 20);
    SWIM_CHECK(pipe_ && bool(*pipe_), "无法启动 ffmpeg 解码管道（PATH 里有 ffmpeg 吗？）");
    start(pr.w, pr.h, pr.fps, pr.total, ring, prefetch, live_, uri);
  }
  // 先停线程再关管道：shutdown() 会先调用 interrupt() 打断阻塞在 fread 上的直播子进程
  ~FfmpegSource() override { shutdown(); }

 private:
  void interrupt() noexcept override {
    std::lock_guard<std::mutex> lk(pipe_mu_);
    if (pipe_) pipe_->terminate();
  }

  bool read_once(void* dst) {
    FILE* f = nullptr;
    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      f = pipe_ ? pipe_->file() : nullptr;
    }
    if (!f) return false;
    auto* p = static_cast<uint8_t*>(dst);
    for (size_t got = 0; got < bytes_;) {
      if (is_stopping()) return false;
      const size_t want = std::min(bytes_ - got, kChunk);
      const size_t k = fread(p + got, 1, want, f);
      if (k == 0) return false;       // EOF 或出错；不完整帧丢弃
      got += k;
    }
    return true;
  }

  bool read_into(void* dst) override {
    if (read_once(dst)) {
      online_.store(true, std::memory_order_relaxed);
      return true;
    }
    if (!live_ || is_stopping()) return false;

    // 直播流断流自愈：指数退避重建解码管道，不因单次网络抖动拖垮整个分析与看板
    online_.store(false, std::memory_order_relaxed);
    printf("\n[Source] 直播流中断，开始自动重连…\n");
    fflush(stdout);
    int backoff_ms = 1000;
    for (int attempt = 1; !is_stopping(); ++attempt) {
      {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        pipe_.reset();
      }
      if (!wait_backoff_ms(backoff_ms)) return false;
      backoff_ms = std::min(backoff_ms * 2, 10000);
      auto next_pipe = std::make_unique<Proc>(cmd_, Proc::Mode::Read, 128u << 20);
      if (!next_pipe || !bool(*next_pipe)) continue;
      {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        pipe_ = std::move(next_pipe);
      }
      if (read_once(dst)) {
        const int64_t n = reconnects_.fetch_add(1, std::memory_order_relaxed) + 1;
        online_.store(true, std::memory_order_relaxed);
        printf("\n[Source] 直播流重连成功（第 %lld 次，尝试 %d 回）\n",
               static_cast<long long>(n), attempt);
        fflush(stdout);
        return true;
      }
      if (attempt == 1 || attempt % 5 == 0) {
        printf("\n[Source] 直播流第 %d 次重连未成功，继续退避重试…\n", attempt);
        fflush(stdout);
      }
    }
    return false;
  }

  static constexpr size_t kChunk = 1u << 20;
  std::string           cmd_;
  bool                  live_ = false;
  std::mutex            pipe_mu_;
  std::unique_ptr<Proc> pipe_;
};

/// OpenCV 解码 + H2D。VideoCapture 同时支持文件与 rtsp/rtmp，因此离线与 live
/// 共用同一实现，差别只在 total()。作为 ffmpeg 探测失败时的兜底：
/// 本机 vcpkg 版 OpenCV 的 videoio 只有 MSMF（未编 ffmpeg 特性），实测
/// 16.9 ms/帧，比 ffmpeg 管道慢约 30%，且多一次整帧 memcpy。
///
/// 注意这条路径**不只是慢，像素值也不同**：MSMF 的 YUV→BGR 矩阵与 swscale
/// 不一致，同一帧逐像素平均差 4.5、最大 30（拟合 ff ≈ 0.965*msmf + 6.8），
/// 会带来检测置信度与 track 数的小幅漂移。而 ffmpeg 管道路径与 Python 的
/// cv2.VideoCapture（opencv-python 自带 ffmpeg）逐字节相同。
/// 所以：与 Python 对照数值时必须走 Auto，本路径只用于兜底/排障。
class CpuSource final : public PrefetchSource {
 public:
  CpuSource(const std::string& uri, double fps, int ring, bool prefetch)
      : PrefetchSource("opencv"), uri_(uri), live_(is_stream(uri)) {
    SWIM_CHECK(cap_.open(uri), "无法打开输入 " + uri);
    const double n = cap_.get(cv::CAP_PROP_FRAME_COUNT);
    start(int(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
          int(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)),
          fps > 0 ? fps : cap_.get(cv::CAP_PROP_FPS),
          n > 0 ? int64_t(n) : -1,          // 流媒体读不到帧数
          ring, prefetch, live_, uri);
  }
  ~CpuSource() override { shutdown(); }     // 先停线程再释放 cap_

 private:
  bool read_once(void* dst) {
    if (!cap_.read(mat_) || mat_.empty()) return false;
    if (!mat_.isContinuous() || mat_.type() != CV_8UC3 || mat_.total() * 3 != bytes_) {
      if (live_) return false;
      SWIM_CHECK(mat_.isContinuous() && mat_.type() == CV_8UC3, "帧格式非 BGR8 连续");
      SWIM_CHECK(mat_.total() * 3 == bytes_, "帧尺寸与首帧不一致");
    }
    std::memcpy(dst, mat_.data, bytes_);      // VideoCapture 只能写自己的 Mat
    return true;
  }

  bool read_into(void* dst) override {
    if (read_once(dst)) {
      online_.store(true, std::memory_order_relaxed);
      return true;
    }
    if (!live_ || is_stopping()) return false;

    online_.store(false, std::memory_order_relaxed);
    printf("\n[Source] OpenCV 直播流中断，开始自动重连…\n");
    fflush(stdout);
    int backoff_ms = 1000;
    for (int attempt = 1; !is_stopping(); ++attempt) {
      cap_.release();
      if (!wait_backoff_ms(backoff_ms)) return false;
      backoff_ms = std::min(backoff_ms * 2, 10000);
      if (cap_.open(uri_) && read_once(dst)) {
        const int64_t n = reconnects_.fetch_add(1, std::memory_order_relaxed) + 1;
        online_.store(true, std::memory_order_relaxed);
        printf("\n[Source] OpenCV 直播流重连成功（第 %lld 次，尝试 %d 回）\n",
               static_cast<long long>(n), attempt);
        fflush(stdout);
        return true;
      }
    }
    return false;
  }

  std::string      uri_;
  bool             live_ = false;
  cv::VideoCapture cap_;
  cv::Mat          mat_;
};

}  // namespace

std::unique_ptr<FrameSource> FrameSource::open(const std::string& uri,
                                              DecoderPref pref, double fps,
                                              bool rot180, int ring,
                                              bool prefetch) {
  Probe pr = pref == DecoderPref::Cpu ? Probe{} : probe(uri);
  // --fps 覆盖：探测到的帧率只用于时间轴（划水/速度），改它不影响解码。
  // 放在这里而不是各子类里，两条 CPU 路径就都被覆盖到。
  if (fps > 0 && pr.ok) {
    printf("[Source] --fps %.3f 覆盖源自报的 %.3f（只改时间轴，不改解码）\n", fps, pr.fps);
    pr.fps = fps;
  }

  // 首选 ffmpeg 管道（约 13 ms/帧，已贴住 ffmpeg CLI 自身地板，且与 Python 的
  // cv2 逐字节一致）；探测不到才回退 OpenCV/MSMF（16.9 ms/帧，像素值有差异）。
  if (pr.ok) return std::make_unique<FfmpegSource>(uri, pr, rot180, ring, prefetch);
  if (pref != DecoderPref::Cpu)
    printf("[Source] ffprobe 探测失败，回退 OpenCV 解码（更慢，且像素值与 ffmpeg 不同）\n");
  // OpenCV 路没有滤镜链，转 180° 只能整帧再搬一次（5002x2102 每帧 30 MB），
  // 与「零消耗」的要求相悖，故直接拒绝而不是悄悄退化。
  SWIM_CHECK(!rot180, "--rot180 需要 ffmpeg 解码路径（OpenCV 兜底路没有滤镜链，"
                      "转 180° 要整帧再搬一次）：请装好 ffmpeg 并用 --decoder auto");
  return std::make_unique<CpuSource>(uri, fps, ring, prefetch);
}

}  // namespace swim
