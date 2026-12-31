#include "swim/web.h"

// winsock2.h 必须在 windows.h 之前：WIN32_LEAN_AND_MEAN 排除了老 winsock.h，
// 但不会替我们引入 winsock2，顺序错了会拿到「重定义 sockaddr」一串错误。
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
using socket_t = SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
constexpr socket_t INVALID_SOCKET = -1;
#define closesocket ::close
#define SD_BOTH SHUT_RDWR
#endif

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "swim/common.h"

namespace swim {

/// 单页前端，定义在 web_ui.cpp（HTML/CSS/JS 与 C++ 分文件，改样式不必翻这里）。
extern const char kIndexHtml[];

namespace {

// ── socket 小工具 ─────────────────────────────────────────────────────────
int last_err() {
#ifdef _WIN32
  return WSAGetLastError();
#else
  return errno;
#endif
}

/// 收发都设超时：卡住的客户端不能把连接线程永久钉在 send 里，否则析构 join 不回来。
void set_timeout(socket_t s, int opt, int ms) {
#ifdef _WIN32
  DWORD v = DWORD(ms);
  ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&v), sizeof v);
#else
  timeval v{ms / 1000, (ms % 1000) * 1000};
  ::setsockopt(s, SOL_SOCKET, opt, &v, sizeof v);
#endif
}

bool send_all(socket_t s, const void* p, size_t n) {
#ifdef MSG_NOSIGNAL
  constexpr int kFlags = MSG_NOSIGNAL;
#else
  constexpr int kFlags = 0;
#endif
  const char* q = static_cast<const char*>(p);
  while (n) {
    const int chunk = int(n < (1u << 18) ? n : (1u << 18));
    const int k = ::send(s, q, chunk, kFlags);
    if (k <= 0) return false;
    q += k;
    n -= size_t(k);
  }
  return true;
}
bool send_str(socket_t s, const std::string& v) {
  return send_all(s, v.data(), v.size());
}

/// 一次性响应（含 Connection: close，浏览器不会复用这条连接）。
bool send_status(socket_t s, const char* status, const char* type,
                 const std::string& body) {
  return send_str(s, std::string("HTTP/1.1 ") + status + "\r\nContent-Type: " + type +
                         "\r\nCache-Control: no-store\r\nContent-Length: " +
                         std::to_string(body.size()) +
                         "\r\nConnection: close\r\n\r\n") &&
         send_str(s, body);
}
bool send_body(socket_t s, const char* type, const std::string& body) {
  return send_status(s, "200 OK", type, body);
}

std::string query_param(const std::string& query, const std::string& key) {
  size_t pos = 0;
  while (pos <= query.size()) {
    const size_t amp = query.find('&', pos);
    const size_t end = amp == std::string::npos ? query.size() : amp;
    if (end - pos > key.size() &&
        query.compare(pos, key.size(), key) == 0 &&
        query[pos + key.size()] == '=') {
      return query.substr(pos + key.size() + 1, end - pos - key.size() - 1);
    }
    if (amp == std::string::npos) break;
    pos = amp + 1;
  }
  return {};
}

bool valid_page_id(const std::string& page) {
  if (page.size() < 16 || page.size() > 64) return false;
  for (unsigned char ch : page) {
    const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= 'a' && ch <= 'z') || ch == '-' || ch == '_';
    if (!ok) return false;
  }
  return true;
}

/// 严格校验会话目录名 YYYYMMDD_HHMMSS_mmm，杜绝任何路径穿越。
bool valid_session_id(const std::string& sid) {
  if (sid.size() != 19) return false;
  for (size_t i = 0; i < 19; ++i) {
    if (i == 8 || i == 15) {
      if (sid[i] != '_') return false;
    } else if (sid[i] < '0' || sid[i] > '9') {
      return false;
    }
  }
  return true;
}

std::string find_header(const std::string& req, const char* key_lower) {
  const size_t klen = std::strlen(key_lower);
  size_t pos = req.find("\r\n");
  while (pos != std::string::npos) {
    pos += 2;
    const size_t eol = req.find("\r\n", pos);
    if (eol == std::string::npos || eol == pos) break;
    if (eol - pos > klen + 1 && req[pos + klen] == ':') {
      bool match = true;
      for (size_t i = 0; i < klen; ++i) {
        if (std::tolower(static_cast<unsigned char>(req[pos + i])) != key_lower[i]) {
          match = false;
          break;
        }
      }
      if (match) {
        size_t v = pos + klen + 1;
        while (v < eol && (req[v] == ' ' || req[v] == '\t')) ++v;
        size_t e = eol;
        while (e > v && (req[e - 1] == ' ' || req[e - 1] == '\t')) --e;
        return req.substr(v, e - v);
      }
    }
    pos = eol;
  }
  return {};
}

bool parse_u64(const std::string& s, uint64_t& out) {
  if (s.empty()) return false;
  uint64_t v = 0;
  for (unsigned char c : s) {
    if (c < '0' || c > '9') return false;
    if (v > (UINT64_MAX - uint64_t(c - '0')) / 10) return false;
    v = v * 10 + uint64_t(c - '0');
  }
  out = v;
  return true;
}

/// 解析 HTTP 单段 Range: bytes=A-B / A- / -N。返回 false 表示请求范围非法（应回 416）。
bool parse_byte_range(const std::string& raw, uint64_t size,
                      uint64_t& first, uint64_t& last) {
  if (size == 0 || raw.compare(0, 6, "bytes=") != 0 ||
      raw.find(',') != std::string::npos)
    return false;
  const std::string spec = raw.substr(6);
  const size_t dash = spec.find('-');
  if (dash == std::string::npos || spec.find('-', dash + 1) != std::string::npos)
    return false;
  const std::string a = spec.substr(0, dash);
  const std::string b = spec.substr(dash + 1);
  if (a.empty()) {
    uint64_t suffix = 0;
    if (!parse_u64(b, suffix) || suffix == 0) return false;
    first = suffix < size ? size - suffix : 0;
    last = size - 1;
    return true;
  }
  if (!parse_u64(a, first) || first >= size) return false;
  if (b.empty()) {
    last = size - 1;
    return true;
  }
  if (!parse_u64(b, last) || last < first) return false;
  last = std::min(last, size - 1);
  return true;
}

// ── 「只保留最新一份」的广播格 ─────────────────────────────────────────────
/// 生产者 set() 覆盖上一份并递增序号，消费者按自己见过的序号等下一份。
/// 语义就是「慢客户端丢帧」：set 只做一次赋值 + notify，绝不阻塞（它跑在后处理
/// 线程上，阻塞会把背压一路顶到解码线程）。
///
/// 两侧都用回调在锁内操作值，于是单一实现同时服务两种取法：整帧（唯一消费者，
/// swap 走缓冲、零拷贝）与 JPEG（多消费者，必须各拷一份）。
template <typename T>
class Latest {
 public:
  template <typename F>
  void set(F&& fill) {
    {
      std::lock_guard lk(mu_);
      fill(v_);
      ++seq_;
    }
    cv_.notify_all();
  }
  /// 等到序号超过 seq，在锁内调 take(v_) 取值并更新 seq。返回 false = 已停止或被踢下线。
  template <typename F>
  bool wait(uint64_t& seq, F&& take, const std::atomic<bool>* cancel = nullptr) {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [&] {
      return seq_ > seq || stop_ ||
             (cancel && cancel->load(std::memory_order_acquire));
    });
    if (stop_ || (cancel && cancel->load(std::memory_order_acquire))) return false;
    take(v_);
    seq = seq_;
    return true;
  }
  void notify_all() { cv_.notify_all(); }
  void stop() {
    { std::lock_guard lk(mu_); stop_ = true; }
    cv_.notify_all();
  }
  /// 当前序号。新消费者应从这里起等：门控（无人观看即不发布）会把上一次的值
  /// 留在格子里，从 0 起等会先收到那份陈旧帧（跟随流换人后尤其明显）。
  uint64_t seq() const {
    std::lock_guard lk(mu_);
    return seq_;
  }

 private:
  mutable std::mutex      mu_;
  std::condition_variable cv_;
  T        v_{};
  uint64_t seq_  = 0;
  bool     stop_ = false;
};

/// 一帧待编码的画面（BGR packed）。
struct Raw {
  std::vector<uint8_t> bgr;
  int w = 0, h = 0;
};

/// 一路 MJPEG：调用方发布原始画面，编码线程缩放 + JPEG 再广播给各连接。
///
/// 缩放与编码刻意放在独立线程：5002 宽画布缩到 1280 要 4 ms、JPEG 1.5 ms，
/// 摆在后处理线程上会吃掉六分之一的帧预算；发布侧只付一次 memcpy（31.5 MB
/// 约 1.4 ms）。无人观看时线程停在条件变量上，不占 CPU。
class MjpegStream {
 public:
  MjpegStream(int quality, int max_width)
      : max_w_(max_width), par_{cv::IMWRITE_JPEG_QUALITY, quality},
        th_([this] { encode_loop(); }) {}
  ~MjpegStream() {
    stop();
    if (th_.joinable()) th_.join();
  }
  /// 唤醒编码线程与所有正在推流的连接线程。析构前必须先调它再 join 连接 ——
  /// 否则连接线程还停在 jpg_.wait 上，join 永远回不来。幂等。
  void stop() {
    raw_.stop();
    jpg_.stop();
  }

  void publish(const uint8_t* bgr, int w, int h) {
    if (!viewers_ || w <= 0 || h <= 0) return;   // 没人看就连拷贝都不做
    const size_t n = size_t(w) * h * 3;
    raw_.set([&](Raw& r) {
      r.bgr.assign(bgr, bgr + n);                // 容量够时不重新分配
      r.w = w;
      r.h = h;
    });
  }
  void notify_all() { jpg_.notify_all(); }
  bool wanted() const { return viewers_ > 0; }

  /// 在连接线程里推流到客户端结束。
  void serve(socket_t s, const std::atomic<bool>* cancel = nullptr) {
    if (cancel && cancel->load(std::memory_order_acquire)) return;
    if (!send_str(s, "HTTP/1.1 200 OK\r\nCache-Control: no-store\r\n"
                     "Connection: close\r\nContent-Type: "
                     "multipart/x-mixed-replace; boundary=" +
                         std::string(kBoundary) + "\r\n\r\n"))
      return;
    ++viewers_;
    // 已有别人在看 -> 从 0 起等，立刻拿到当前那一帧，不必空等一帧；自己是第一个
    // -> 从当前序号起等，否则先收到的是门控期间（无人观看即不发布）留在格子里
    // 的陈旧帧 —— 跟随流换人时那一帧属于上一个人，很扎眼。
    uint64_t seq = viewers_ > 1 ? 0 : jpg_.seq();
    std::vector<uint8_t> buf;
    char hdr[128];
    for (;;) {
      if (!jpg_.wait(seq, [&](const std::vector<uint8_t>& v) { buf = v; }, cancel)) break;
      if (buf.empty()) continue;
      snprintf(hdr, sizeof hdr,
               "--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
               kBoundary, buf.size());
      if (!send_str(s, hdr) || !send_all(s, buf.data(), buf.size()) ||
          !send_str(s, "\r\n"))
        break;
    }
    --viewers_;
  }

 private:
  void encode_loop() {
    uint64_t seq = 0;
    Raw r;
    cv::Mat resized;
    std::vector<uint8_t> out;
    // swap 而非拷贝：整帧 31.5 MB，且这里是 raw_ 的唯一消费者。
    // 换出去的是上一轮的缓冲，于是两块缓冲被反复复用，运行期不再分配。
    const auto take = [&r](Raw& v) { std::swap(r, v); };
    double last_err_ms = 0.0;
    while (raw_.wait(seq, take)) {
      if (r.w <= 0 || r.h <= 0 || r.bgr.size() != size_t(r.w) * r.h * 3) continue;
      try {
        const cv::Mat m(r.h, r.w, CV_8UC3, r.bgr.data());
        const cv::Mat* src = &m;
        if (r.w > max_w_) {
          // INTER_AREA：4 倍下采样用 LINEAR 会明显走样（细线闪烁），
          // 而这条路在独立线程上，多花的 4 ms 不占帧预算
          cv::resize(m, resized, {max_w_, std::max(1, r.h * max_w_ / r.w)}, 0, 0,
                     cv::INTER_AREA);
          src = &resized;
        }
        if (!cv::imencode(".jpg", *src, out, par_)) continue;
        jpg_.set([&](std::vector<uint8_t>& v) { v.swap(out); });
      } catch (const std::exception& e) {
        const double now = now_ms();
        if (now - last_err_ms >= 5000.0) {
          last_err_ms = now;
          fprintf(stderr, "[Web] MJPEG 编码异常（已隔离，继续下一帧）: %s\n", e.what());
          fflush(stderr);
        }
      } catch (...) {
      }
    }
  }

  static constexpr const char* kBoundary = "swimframe";
  int                          max_w_;
  Latest<Raw>                  raw_;
  Latest<std::vector<uint8_t>> jpg_;
  std::vector<int>             par_;
  std::atomic<int>             viewers_{0};
  std::thread                  th_;
};

bool is_loopback_peer(socket_t s) {
  sockaddr_in peer{};
#ifdef _WIN32
  int len = sizeof peer;
#else
  socklen_t len = sizeof peer;
#endif
  if (::getpeername(s, reinterpret_cast<sockaddr*>(&peer), &len) != 0) return false;
  return peer.sin_family == AF_INET && (ntohl(peer.sin_addr.s_addr) >> 24) == 127;
}

void open_browser(const std::string& url) {
#ifdef _WIN32
  ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
  const int rc = std::system(("xdg-open '" + url + "' >/dev/null 2>&1 &").c_str());
  (void)rc;
#endif
}

/// 为老的 5K 录像在后台生成 2560 宽、短 GOP、无 B 帧的浏览器硬解流畅代理。
/// 优先调用程序同目录自带的 ffmpeg.exe，写 .tmp 后原子改名，停服时可立即中止。
bool transcode_playback_proxy(const std::filesystem::path& src_mp4,
                              const std::filesystem::path& dst_mp4,
                              const std::atomic<bool>& stop) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::is_regular_file(dst_mp4, ec) && fs::file_size(dst_mp4, ec) > 0) return true;
  if (!fs::is_regular_file(src_mp4, ec)) return false;

  const fs::path tmp_mp4 = dst_mp4.parent_path() / "playback.tmp.mp4";
  fs::remove(tmp_mp4, ec);
#ifdef _WIN32
  std::wstring ff_exe;
  wchar_t mod[MAX_PATH]{};
  if (GetModuleFileNameW(nullptr, mod, MAX_PATH) > 0) {
    const fs::path cand = fs::path(mod).parent_path() / L"ffmpeg.exe";
    if (fs::is_regular_file(cand, ec)) ff_exe = cand.wstring();
  }
  const std::wstring ff_arg0 = ff_exe.empty() ? L"ffmpeg.exe" : (L"\"" + ff_exe + L"\"");
  std::wstring cmd =
      ff_arg0 +
      L" -hide_banner -loglevel error -y -i \"" + src_mp4.wstring() +
      L"\" -threads 4 -vf \"scale=min(2560\\,iw):-2:flags=fast_bilinear\" "
      L"-c:v libx264 -preset ultrafast -crf 23 -g 30 -bf 0 "
      L"-maxrate 8M -bufsize 16M -pix_fmt yuv420p -movflags +faststart -an \"" +
      tmp_mp4.wstring() + L"\"";
  STARTUPINFOW si{};
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESHOWWINDOW;
  si.wShowWindow = SW_HIDE;
  PROCESS_INFORMATION pi{};
  std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
  mutable_cmd.push_back(L'\0');
  const wchar_t* app = ff_exe.empty() ? nullptr : ff_exe.c_str();
  // BELOW_NORMAL_PRIORITY_CLASS：老录像代理转码刻意降权，绝不抢占实时六路解码、推理与录制 CPU
  if (!CreateProcessW(app, mutable_cmd.data(), nullptr, nullptr, FALSE,
                      CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                      nullptr, dst_mp4.parent_path().c_str(), &si, &pi)) {
    return false;
  }
  CloseHandle(pi.hThread);
  DWORD exit_code = 1;
  bool aborted = false;
  while (WaitForSingleObject(pi.hProcess, 100) == WAIT_TIMEOUT) {
    if (stop.load(std::memory_order_acquire)) {
      TerminateProcess(pi.hProcess, 1);
      WaitForSingleObject(pi.hProcess, 3000);
      aborted = true;
      break;
    }
  }
  if (!aborted) GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hProcess);
  if (aborted || exit_code != 0 || !fs::is_regular_file(tmp_mp4, ec) ||
      fs::file_size(tmp_mp4, ec) == 0) {
    fs::remove(tmp_mp4, ec);
    return false;
  }
#else
  std::string cmd =
      "ffmpeg -hide_banner -loglevel error -y -i \"" + src_mp4.string() +
      "\" -threads 4 -vf \"scale=min(2560\\,iw):-2:flags=fast_bilinear\" "
      "-c:v libx264 -preset ultrafast -crf 23 -g 30 -bf 0 "
      "-maxrate 8M -bufsize 16M -pix_fmt yuv420p -movflags +faststart -an \"" +
      tmp_mp4.string() + "\"";
  const int rc = std::system(cmd.c_str());
  if (rc != 0 || stop.load(std::memory_order_acquire) ||
      !fs::is_regular_file(tmp_mp4, ec) || fs::file_size(tmp_mp4, ec) == 0) {
    fs::remove(tmp_mp4, ec);
    return false;
  }
#endif
  fs::remove(dst_mp4, ec);
  fs::rename(tmp_mp4, dst_mp4, ec);
  if (ec) {
    fs::remove(tmp_mp4, ec);
    return false;
  }
  return true;
}

}  // namespace

// ── 服务实现 ──────────────────────────────────────────────────────────────
struct WebServer::Impl {
  WebOptions   opt;
  std::string  meta, url;
  WebCallbacks cb;
  socket_t     ls = INVALID_SOCKET;
  MjpegStream  canvas, follow;
  Latest<std::string> stats;
  std::atomic<int>    stats_viewers{0};
  std::atomic<int>    sel{-1};
  std::atomic<bool>   stop{false};
  std::thread         acc;

  /// 每条连接一个线程。done 由线程自己置位，accept 循环顺手回收，
  /// 于是长跑（浏览器反复刷新）不会攒下无限多个 thread 对象。
  struct Conn {
    socket_t          fd = INVALID_SOCKET;
    std::string       page_id;
    bool              streaming = false;
    std::atomic<bool> kicked{false};
    std::thread       th;
    std::atomic<bool> done{false};
  };
  std::mutex conn_mu;
  std::vector<std::unique_ptr<Conn>> conns;
  std::mutex  page_mu;
  std::string current_page;  // single_page: 唯一允许连接的活跃页面 ID

  /// 当前正在回放的 analysis.jsonl 行偏移索引（每帧仅占 8 字节，支持 1 小时级录像秒拖）。
  struct FrameIndex {
    std::string           sid;
    uint64_t              file_size = 0;
    std::vector<uint64_t> offsets;
  };
  std::mutex idx_mu;
  FrameIndex frame_idx;

  // 老录像流畅回放代理（playback.mp4）后台按需转码队列：单并发、按 sid 去重、失败带冷却重试、停服可中断
  struct ProxyFail {
    int    attempts       = 0;
    double retry_after_ms = 0.0;
  };
  static constexpr size_t kMaxConns = 64;
  std::mutex                              pb_mu;
  std::condition_variable                 pb_cv;
  std::deque<std::string>                 pb_q;
  std::unordered_set<std::string>         pb_pending;
  std::unordered_map<std::string, ProxyFail> pb_failed;
  std::atomic<int>                        pb_active{0};
  std::thread                             pb_th;
  bool                                    pb_started = false;

  Impl(const WebOptions& o, std::string m, WebCallbacks c)
      : opt(o), meta(std::move(m)), cb(std::move(c)),
        canvas(o.quality, o.width), follow(o.quality, o.follow_width) {}

  void accept_loop();
  void handle(socket_t s, Conn* conn);
  void reap(bool all);
  bool admit_page(const std::string& page, bool is_stream);
  void claim_page(const std::string& page);
  bool register_stream(Conn* conn, const std::string& page);
  void serve_recordings_list(socket_t s);
  void serve_file(socket_t s, const std::string& method, const std::string& req,
                  const std::filesystem::path& path, const char* mime,
                  const std::atomic<bool>* cancel);
  void serve_recording_frames(socket_t s, const std::string& sid,
                              const std::string& query);
  std::string request_playback_proxy(const std::string& sid);
  void playback_worker_loop();
};

void WebServer::Impl::serve_recordings_list(socket_t s) {
  namespace fs = std::filesystem;
  if (opt.record_dir.empty()) {
    send_body(s, "application/json; charset=utf-8", "{\"sessions\":[]}");
    return;
  }
  std::error_code ec;
  if (!fs::is_directory(opt.record_dir, ec)) {
    send_body(s, "application/json; charset=utf-8", "{\"sessions\":[]}");
    return;
  }
  std::vector<std::string> sids;
  for (const auto& ent : fs::directory_iterator(opt.record_dir, ec)) {
    if (!ent.is_directory(ec)) continue;
    const std::string name = ent.path().filename().string();
    if (valid_session_id(name)) sids.push_back(name);
  }
  std::sort(sids.begin(), sids.end(), std::greater<std::string>());

  std::string out = "{\"sessions\":[";
  bool first = true;
  for (const auto& sid : sids) {
    const fs::path dir = fs::path(opt.record_dir) / sid;
    const fs::path sjson = dir / "session.json";
    const fs::path vmp4  = dir / "video.mp4";
    if (!fs::is_regular_file(sjson, ec) || !fs::is_regular_file(vmp4, ec)) continue;
    const uint64_t jsz = fs::file_size(sjson, ec);
    if (ec || jsz == 0 || jsz > 65536) continue;
    std::ifstream jf(sjson, std::ios::binary);
    std::string meta_raw(size_t(jsz), '\0');
    if (!jf.read(meta_raw.data(), std::streamsize(jsz))) continue;
    if (meta_raw.find("\"terminal\"") == std::string::npos ||
        meta_raw.find("true") == std::string::npos)
      continue;
    const uint64_t vsz = fs::file_size(vmp4, ec);
    const bool has_a = fs::is_regular_file(dir / "analysis.jsonl", ec);
    const bool has_s = fs::is_regular_file(dir / "summary.json", ec);
    const fs::path pmp4 = dir / "playback.mp4";
    const bool has_p = fs::is_regular_file(pmp4, ec) && fs::file_size(pmp4, ec) > 0;
    if (!first) out.push_back(',');
    first = false;
    out += "{\"id\":\"" + sid + "\",\"video_bytes\":" + std::to_string(vsz) +
           ",\"has_analysis\":" + (has_a ? "true" : "false") +
           ",\"has_summary\":" + (has_s ? "true" : "false") +
           ",\"has_playback\":" + (has_p ? "true" : "false") +
           ",\"meta\":" + meta_raw + "}";
  }
  out += "]}";
  send_body(s, "application/json; charset=utf-8", out);
}

void WebServer::Impl::serve_file(socket_t s, const std::string& method,
                                 const std::string& req,
                                 const std::filesystem::path& path,
                                 const char* mime,
                                 const std::atomic<bool>* cancel) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    send_status(s, "404 Not Found", "text/plain", "not found\n");
    return;
  }
  const uint64_t total = fs::file_size(path, ec);
  if (ec) {
    send_status(s, "500 Internal Server Error", "text/plain", "stat failed\n");
    return;
  }
  set_timeout(s, SO_SNDTIMEO, 15000);

  const std::string range_hdr = find_header(req, "range");
  uint64_t first = 0, last = total > 0 ? total - 1 : 0;
  bool partial = false;
  if (!range_hdr.empty()) {
    if (!parse_byte_range(range_hdr, total, first, last)) {
      send_str(s, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */" +
                      std::to_string(total) +
                      "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    partial = true;
  }
  const uint64_t len = total == 0 ? 0 : (last - first + 1);
  std::string hdr = partial ? "HTTP/1.1 206 Partial Content\r\n" : "HTTP/1.1 200 OK\r\n";
  hdr += std::string("Content-Type: ") + mime +
         "\r\nAccept-Ranges: bytes\r\nCache-Control: no-store\r\nContent-Length: " +
         std::to_string(len);
  if (partial) {
    hdr += "\r\nContent-Range: bytes " + std::to_string(first) + "-" +
           std::to_string(last) + "/" + std::to_string(total);
  }
  hdr += "\r\nConnection: close\r\n\r\n";
  if (!send_str(s, hdr) || method == "HEAD" || len == 0) return;

  std::ifstream f(path, std::ios::binary);
  if (!f.good()) return;
  f.seekg(static_cast<std::streamoff>(first));
  std::vector<char> chunk(1u << 19);  // 512 KB 恒定内存流式发包
  uint64_t rem = len;
  while (rem > 0 && !stop && !(cancel && cancel->load(std::memory_order_acquire))) {
    const size_t want = size_t(std::min<uint64_t>(rem, chunk.size()));
    f.read(chunk.data(), std::streamsize(want));
    const std::streamsize got = f.gcount();
    if (got <= 0) break;
    if (!send_all(s, chunk.data(), size_t(got))) break;
    rem -= uint64_t(got);
  }
}

void WebServer::Impl::serve_recording_frames(socket_t s, const std::string& sid,
                                             const std::string& query) {
  namespace fs = std::filesystem;
  const fs::path jpath = fs::path(opt.record_dir) / sid / "analysis.jsonl";
  std::error_code ec;
  if (!fs::is_regular_file(jpath, ec)) {
    send_status(s, "404 Not Found", "application/json; charset=utf-8",
                "{\"error\":\"analysis_not_found\"}");
    return;
  }
  const uint64_t fsz = fs::file_size(jpath, ec);
  if (ec) {
    send_status(s, "500 Internal Server Error", "application/json; charset=utf-8",
                "{\"error\":\"stat_failed\"}");
    return;
  }

  // 解析分页参数：start >= 0, count ∈ [1, 600]（默认 300 帧 ≈ 10 秒）
  uint64_t start = 0, count = 300;
  const std::string start_s = query_param(query, "start");
  const std::string count_s = query_param(query, "count");
  if (!start_s.empty()) parse_u64(start_s, start);
  if (!count_s.empty()) parse_u64(count_s, count);
  count = std::clamp<uint64_t>(count, 1, 600);

  // 索引行偏移（每场次只扫一次，1 MB 顺序读，10 万帧仅占 800 KB 内存）
  uint64_t total = 0, begin_off = 0, end_off = 0;
  size_t take_n = 0;
  {
    std::lock_guard lk(idx_mu);
    if (frame_idx.sid != sid || frame_idx.file_size != fsz) {
      FrameIndex ni;
      ni.sid = sid;
      ni.file_size = fsz;
      std::ifstream f(jpath, std::ios::binary);
      std::vector<char> buf(1u << 20);
      uint64_t pos = 0;
      bool at_line_start = true;
      while (f) {
        f.read(buf.data(), std::streamsize(buf.size()));
        const std::streamsize n = f.gcount();
        if (n <= 0) break;
        for (std::streamsize i = 0; i < n; ++i) {
          const char ch = buf[size_t(i)];
          if (at_line_start && ch != '\n' && ch != '\r') {
            ni.offsets.push_back(pos + uint64_t(i));
            at_line_start = false;
          }
          if (ch == '\n') at_line_start = true;
        }
        pos += uint64_t(n);
      }
      frame_idx = std::move(ni);
    }
    total = frame_idx.offsets.size();
    if (start < total) {
      const uint64_t end_idx = std::min<uint64_t>(start + count, total);
      take_n = size_t(end_idx - start);
      begin_off = frame_idx.offsets[size_t(start)];
      end_off = (end_idx < total) ? frame_idx.offsets[size_t(end_idx)] : fsz;
    }
  }

  std::string body = "{\"total\":" + std::to_string(total) +
                     ",\"start\":" + std::to_string(start) +
                     ",\"count\":" + std::to_string(take_n) + ",\"frames\":[";
  if (take_n > 0 && end_off > begin_off) {
    const uint64_t span = end_off - begin_off;
    std::string raw(size_t(span), '\0');
    std::ifstream f(jpath, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(begin_off));
    if (f.read(raw.data(), std::streamsize(span))) {
      body.reserve(body.size() + size_t(span) + 32);
      bool first = true;
      size_t p = 0;
      while (p < raw.size()) {
        size_t e = raw.find('\n', p);
        if (e == std::string::npos) e = raw.size();
        size_t len = e - p;
        while (len > 0 && (raw[p + len - 1] == '\r' || raw[p + len - 1] == ' ')) --len;
        if (len > 0) {
          if (!first) body.push_back(',');
          first = false;
          body.append(raw.data() + p, len);
        }
        p = e + 1;
      }
    }
  }
  body += "]}";
  send_body(s, "application/json; charset=utf-8", body);
}

std::string WebServer::Impl::request_playback_proxy(const std::string& sid) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::path(opt.record_dir) / sid;
  const fs::path dst = dir / "playback.mp4";
  const fs::path src = dir / "video.mp4";
  std::error_code ec;
  if (fs::is_regular_file(dst, ec) && fs::file_size(dst, ec) > 0) return "ready";
  if (!fs::is_regular_file(src, ec)) return "missing";
  std::lock_guard lk(pb_mu);
  auto fit = pb_failed.find(sid);
  if (fit != pb_failed.end()) {
    if (now_ms() < fit->second.retry_after_ms) return "failed";
    // 冷却期结束后允许自愈重试，不再永久拉黑
  }
  if (!pb_pending.count(sid)) {
    pb_pending.insert(sid);
    // 优先把刚点的场次放到队头，切会话时不必苦等前一条转完
    pb_q.push_front(sid);
    if (!pb_started && !stop) {
      pb_started = true;
      pb_th = std::thread([this] { playback_worker_loop(); });
    }
    pb_cv.notify_one();
  }
  return "building";
}

void WebServer::Impl::playback_worker_loop() {
  namespace fs = std::filesystem;
  for (;;) {
    std::string sid;
    {
      std::unique_lock lk(pb_mu);
      pb_cv.wait(lk, [this] { return stop.load() || !pb_q.empty(); });
      if (stop) return;
      sid = std::move(pb_q.front());
      pb_q.pop_front();
    }
    pb_active.store(1, std::memory_order_relaxed);
    bool ok = false;
    try {
      const fs::path dir = fs::path(opt.record_dir) / sid;
      ok = transcode_playback_proxy(dir / "video.mp4", dir / "playback.mp4", stop);
    } catch (const std::exception& e) {
      fprintf(stderr, "[Web] 回放代理转码异常 %s: %s\n", sid.c_str(), e.what());
      fflush(stderr);
    } catch (...) {
    }
    pb_active.store(0, std::memory_order_relaxed);
    {
      std::lock_guard lk(pb_mu);
      pb_pending.erase(sid);
      if (ok) {
        pb_failed.erase(sid);
      } else if (!stop) {
        auto& rec = pb_failed[sid];
        ++rec.attempts;
        const double cool_ms = std::min(120000.0, 30000.0 * double(1 << std::min(rec.attempts - 1, 2)));
        rec.retry_after_ms = now_ms() + cool_ms;
      }
    }
    if (ok) {
      printf("[Web] 已生成回放流畅代理 %s/playback.mp4\n", sid.c_str());
      fflush(stdout);
    }
  }
}

bool WebServer::Impl::admit_page(const std::string& page, bool is_stream) {
  std::lock_guard lk(page_mu);
  if (page.empty()) return !is_stream || current_page.empty();
  if (current_page.empty()) current_page = page;
  return page == current_page;
}

void WebServer::Impl::claim_page(const std::string& page) {
  {
    std::lock_guard lk(page_mu);
    if (current_page != page) {
      printf("[Web] 页面 %s 已接管看板连接（单页独占）\n", page.substr(0, 8).c_str());
      fflush(stdout);
    }
    current_page = page;
  }
  {
    std::lock_guard lk(conn_mu);
    for (auto& c : conns) {
      if (!c || !c->streaming || c->done || c->page_id == page) continue;
      c->kicked.store(true, std::memory_order_release);
      if (c->fd != INVALID_SOCKET) ::shutdown(c->fd, SD_BOTH);
    }
  }
  stats.notify_all();
  canvas.notify_all();
  follow.notify_all();
}

bool WebServer::Impl::register_stream(Conn* conn, const std::string& page) {
  if (conn) {
    std::lock_guard lk(conn_mu);
    conn->page_id = page;
    conn->streaming = true;
  }
  if (!opt.single_page) return true;
  if (!admit_page(page, true)) {
    if (conn) {
      std::lock_guard lk(conn_mu);
      conn->streaming = false;
    }
    return false;
  }
  return true;
}

void WebServer::Impl::reap(bool all) {
  std::vector<std::unique_ptr<Conn>> dead;
  {
    std::lock_guard lk(conn_mu);
    for (auto& c : conns)
      if (all || c->done) dead.push_back(std::move(c));
    conns.erase(std::remove(conns.begin(), conns.end(), nullptr), conns.end());
  }
  for (auto& c : dead)
    if (c->th.joinable()) c->th.join();
}

void WebServer::Impl::accept_loop() {
  for (;;) {
    const socket_t c = ::accept(ls, nullptr, nullptr);
    if (c == INVALID_SOCKET) {
      if (stop) break;  // 析构关掉监听 socket 即走这里
      // 偶发瞬时 socket 错不退出监听线程，短暂退避后自愈恢复接单
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }
    if (stop) { closesocket(c); break; }
    reap(false);
    {
      std::lock_guard lk(conn_mu);
      if (conns.size() >= kMaxConns) {
        send_status(c, "503 Service Unavailable", "application/json; charset=utf-8",
                    "{\"error\":\"too_many_connections\"}");
        closesocket(c);
        continue;
      }
    }
    auto conn = std::make_unique<Conn>();
    Conn* raw = conn.get();
    raw->fd = c;
    {
      std::lock_guard lk(conn_mu);
      conns.push_back(std::move(conn));
    }
    try {
      raw->th = std::thread([this, c, raw] {
        try {
          handle(c, raw);
        } catch (...) {
        }
        std::lock_guard lk(conn_mu);
        if (raw->fd != INVALID_SOCKET) {
          ::shutdown(raw->fd, SD_BOTH);
          closesocket(raw->fd);
          raw->fd = INVALID_SOCKET;
        }
        raw->streaming = false;
        raw->done = true;
      });
    } catch (...) {
      std::lock_guard lk(conn_mu);
      conns.erase(std::remove_if(conns.begin(), conns.end(),
                                 [raw](const auto& p) { return p.get() == raw; }),
                  conns.end());
      closesocket(c);
    }
  }
}

void WebServer::Impl::handle(socket_t s, Conn* conn) {
  set_timeout(s, SO_RCVTIMEO, 5000);
  // 发送超时兼作「客户端不读」的判据：MJPEG 一帧几十 KB，5 s 发不出去就是死连接
  set_timeout(s, SO_SNDTIMEO, 5000);

  // 只需要请求行，但必须把头读完（否则某些客户端的后续写入会撞上 RST）
  std::string req;
  char buf[2048];
  for (;;) {
    const int n = ::recv(s, buf, sizeof buf, 0);
    if (n <= 0) return;
    req.append(buf, size_t(n));
    if (req.find("\r\n\r\n") != std::string::npos) break;
    if (req.size() > (1u << 16)) return;          // 异常大的请求头直接丢
  }
  const size_t p1 = req.find(' ');
  const size_t p2 = req.find(' ', p1 == std::string::npos ? 0 : p1 + 1);
  if (p1 == std::string::npos || p2 == std::string::npos) return;
  const std::string method = req.substr(0, p1);
  const std::string target = req.substr(p1 + 1, p2 - p1 - 1);
  const size_t q = target.find('?');
  const std::string path  = target.substr(0, q);
  const std::string query = q == std::string::npos ? "" : target.substr(q + 1);
  const bool local_peer = is_loopback_peer(s);

  // ── 运维接口与页面入口（不受单页锁拦截）────────────────────────────────
  if (path == "/" || path == "/index.html") {
    send_body(s, "text/html; charset=utf-8", kIndexHtml);
    return;
  }
  if (path == "/api/service" && method == "GET") {
    const std::string body = cb.service_json ? cb.service_json()
                                             : "{\"service\":\"swim_6cam\"}";
    send_body(s, "application/json; charset=utf-8", body);
    return;
  }
  if (path == "/api/health" && method == "GET") {
    const std::string body = cb.health_json ? cb.health_json() : "{\"ok\":true}";
    send_body(s, "application/json; charset=utf-8", body);
    return;
  }
  if (path == "/api/service/stop" && method == "POST") {
    if (!local_peer) {
      send_str(s, "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    if (cb.request_stop) cb.request_stop();
    send_body(s, "application/json", "{\"status\":\"stopping\"}");
    return;
  }

  // ── 单页面独占认领与准入校验（仿 lidar_projects single_page）─────────────
  const std::string page = query_param(query, "swim_page");
  if (opt.single_page) {
    if (!page.empty() && !valid_page_id(page)) {
      send_status(s, "400 Bad Request", "application/json; charset=utf-8",
                  "{\"error\":\"invalid_page_id\"}");
      return;
    }
    if (path == "/api/page/claim") {
      if (method != "POST") {
        send_status(s, "405 Method Not Allowed", "text/plain", "POST required\n");
        return;
      }
      if (page.empty()) {
        send_status(s, "400 Bad Request", "application/json; charset=utf-8",
                    "{\"error\":\"missing_page_id\"}");
        return;
      }
      claim_page(page);
      send_body(s, "application/json; charset=utf-8",
                "{\"page\":\"" + page + "\"}");
      return;
    }
    if (path == "/api/page/status") {
      if (!admit_page(page, true)) {
        send_status(s, "409 Conflict", "application/json; charset=utf-8",
                    "{\"error\":\"page_superseded\"}");
        return;
      }
      send_body(s, "application/json; charset=utf-8", "{\"active\":true}");
      return;
    }
  }

  const bool is_rec_video = (path.compare(0, 16, "/api/recordings/") == 0 &&
                             ((path.size() > 26 && path.compare(path.size() - 10, 10, "/video.mp4") == 0) ||
                              (path.size() > 29 && path.compare(path.size() - 13, 13, "/playback.mp4") == 0)));
  const bool is_stream = (path == "/canvas.mjpg" || path == "/follow.mjpg" ||
                          path == "/stats" || is_rec_video);
  if (opt.single_page && !is_stream && !admit_page(page, false)) {
    send_status(s, "409 Conflict", "application/json; charset=utf-8",
                "{\"error\":\"page_superseded\"}");
    return;
  }

  if (path == "/meta") {
    send_body(s, "application/json", meta);
  } else if (path == "/canvas.mjpg") {
    if (!register_stream(conn, page)) {
      send_status(s, "409 Conflict", "application/json; charset=utf-8",
                  "{\"error\":\"page_superseded\"}");
      return;
    }
    canvas.serve(s, conn ? &conn->kicked : nullptr);
  } else if (path == "/follow.mjpg") {
    if (!register_stream(conn, page)) {
      send_status(s, "409 Conflict", "application/json; charset=utf-8",
                  "{\"error\":\"page_superseded\"}");
      return;
    }
    follow.serve(s, conn ? &conn->kicked : nullptr);
  } else if (path == "/select") {
    int id = -1;
    const std::string id_s = query_param(query, "id");
    if (!id_s.empty()) {
      char* end = nullptr;
      const long v = std::strtol(id_s.c_str(), &end, 10);
      if (end != id_s.c_str()) id = int(v);
    }
    sel = id;
    printf("[Web] 选中 track %d\n", sel.load());
    fflush(stdout);
    send_str(s, "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
  } else if (path == "/stats") {
    if (!register_stream(conn, page)) {
      send_status(s, "409 Conflict", "application/json; charset=utf-8",
                  "{\"error\":\"page_superseded\"}");
      return;
    }
    if (!send_str(s, "HTTP/1.1 200 OK\r\nCache-Control: no-store\r\n"
                     "Connection: close\r\nContent-Type: text/event-stream\r\n\r\n"))
      return;
    ++stats_viewers;
    uint64_t seq = stats_viewers > 1 ? 0 : stats.seq();   // 同 MjpegStream::serve
    std::string v;
    const auto take = [&v](const std::string& x) { v = x; };
    const auto* cancel = conn ? &conn->kicked : nullptr;
    while (stats.wait(seq, take, cancel))
      if (!send_str(s, "data: " + v + "\n\n")) break;
    --stats_viewers;
  } else if (path == "/api/record" && method == "GET") {
    const std::string body = cb.record_json ? cb.record_json()
                                            : "{\"state\":\"disabled\",\"recording\":false,\"auto\":false}";
    send_body(s, "application/json", body);
  } else if (path == "/api/record/start" && method == "POST") {
    if (cb.record_start) cb.record_start();
    send_body(s, "application/json",
              cb.record_json ? cb.record_json() : "{\"ok\":true}");
  } else if (path == "/api/record/stop" && method == "POST") {
    if (cb.record_stop) cb.record_stop();
    send_body(s, "application/json",
              cb.record_json ? cb.record_json() : "{\"ok\":true}");
  } else if (path == "/api/record/auto" && method == "POST") {
    const std::string on_s = query_param(query, "on");
    const bool on = on_s != "0" && on_s != "false";
    if (cb.record_set_auto) cb.record_set_auto(on);
    send_body(s, "application/json",
              cb.record_json ? cb.record_json() : "{\"ok\":true}");
  } else if (path == "/api/recordings" && method == "GET") {
    serve_recordings_list(s);
  } else if (path.compare(0, 16, "/api/recordings/") == 0) {
    const std::string rest = path.substr(16);
    const size_t sl = rest.find('/');
    const std::string sid  = sl == std::string::npos ? "" : rest.substr(0, sl);
    const std::string leaf = sl == std::string::npos ? "" : rest.substr(sl + 1);
    if (opt.record_dir.empty() || !valid_session_id(sid)) {
      send_status(s, "404 Not Found", "text/plain", "recording not found\n");
    } else if ((leaf == "video.mp4" || leaf == "playback.mp4") &&
               (method == "GET" || method == "HEAD")) {
      if (!register_stream(conn, page)) {
        send_status(s, "409 Conflict", "application/json; charset=utf-8",
                    "{\"error\":\"page_superseded\"}");
        return;
      }
      serve_file(s, method, req,
                 std::filesystem::path(opt.record_dir) / sid / leaf,
                 "video/mp4", conn ? &conn->kicked : nullptr);
    } else if (leaf == "prepare_playback" && method == "POST") {
      const std::string st = request_playback_proxy(sid);
      if (st == "missing") {
        send_status(s, "404 Not Found", "application/json; charset=utf-8",
                    "{\"status\":\"missing\"}");
      } else {
        send_body(s, "application/json; charset=utf-8", "{\"status\":\"" + st + "\"}");
      }
    } else if (leaf == "summary.json" && method == "GET") {
      serve_file(s, method, req,
                 std::filesystem::path(opt.record_dir) / sid / "summary.json",
                 "application/json; charset=utf-8",
                 conn ? &conn->kicked : nullptr);
    } else if (leaf == "frames" && method == "GET") {
      serve_recording_frames(s, sid, query);
    } else {
      send_status(s, "404 Not Found", "text/plain", "recording asset not found\n");
    }
  } else if (path == "/api/update/status" && method == "GET") {
    const bool ok = local_peer && cb.update_available && cb.update_available();
    send_body(s, "application/json",
              std::string("{\"supported\":") + (ok ? "true" : "false") + "}");
  } else if (path == "/api/update/open" && method == "POST") {
    if (!local_peer) {
      send_str(s, "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    const bool ok = cb.update_open && cb.update_open();
    send_body(s, "application/json",
              std::string("{\"launched\":") + (ok ? "true" : "false") + "}");
  } else {
    send_str(s, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n"
                "Connection: close\r\n\r\n");
  }
}

WebServer::WebServer(const WebOptions& opt, std::string meta_json,
                     WebCallbacks callbacks)
    : im_(std::make_unique<Impl>(opt, std::move(meta_json), std::move(callbacks))) {
#ifdef _WIN32
  static std::once_flag wsa_once;
  std::call_once(wsa_once, [] {
    WSADATA d;
    SWIM_CHECK(WSAStartup(MAKEWORD(2, 2), &d) == 0, "WSAStartup 失败");
  });
#endif
  im_->ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  SWIM_CHECK(im_->ls != INVALID_SOCKET,
             "创建 socket 失败 (" + std::to_string(last_err()) + ")");
  const int on = 1;
  ::setsockopt(im_->ls, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&on), sizeof on);
  sockaddr_in sa{};
  sa.sin_family = AF_INET;
  sa.sin_port   = htons(static_cast<uint16_t>(opt.port));
  SWIM_CHECK(::inet_pton(AF_INET, opt.bind.c_str(), &sa.sin_addr) == 1,
             "--web-bind 不是合法 IPv4 地址: " + opt.bind);
  // 快速重启/热更新瞬间端口可能短暂处于释放窗口，自动退避重试最多约 2.8s
  bool bound = false;
  int bind_err = 0;
  for (int attempt = 0; attempt < 8; ++attempt) {
    if (::bind(im_->ls, reinterpret_cast<sockaddr*>(&sa), sizeof sa) == 0) {
      bound = true;
      break;
    }
    bind_err = last_err();
    if (attempt + 1 < 8) std::this_thread::sleep_for(std::chrono::milliseconds(350));
  }
  SWIM_CHECK(bound,
             "绑定 " + opt.bind + ":" + std::to_string(opt.port) + " 失败 (" +
                 std::to_string(bind_err) + ")，端口可能已被占用");
  SWIM_CHECK(::listen(im_->ls, 16) == 0,
             "listen 失败 (" + std::to_string(last_err()) + ")");

  // 0.0.0.0 在 Windows 浏览器里不可直接访问（ERR_ADDRESS_INVALID），自动弹页用回环地址
  const std::string open_host = opt.bind == "0.0.0.0" ? "127.0.0.1" : opt.bind;
  im_->url = "http://" + open_host + ":" + std::to_string(opt.port) + "/";
  im_->acc = std::thread([this] { im_->accept_loop(); });
  const char* scope = opt.bind == "127.0.0.1" ? ""
                    : opt.bind == "0.0.0.0"   ? "  （已开在全部网口，同网段可见）"
                                              : "  （已监听非回环地址，同网段可见）";
  printf("[Web] http://%s:%d/%s\n", opt.bind.c_str(), opt.port, scope);
  fflush(stdout);
  if (opt.open_browser) open_browser(im_->url);
}

WebServer::~WebServer() {
  im_->stop = true;
  // 顺序要紧：先唤醒所有阻塞在 wait 上的连接线程（SSE 与两路 MJPEG），
  // 再关监听 socket 让 accept 返回，最后 join 连接线程。反过来会死等。
  im_->stats.stop();
  im_->canvas.stop();
  im_->follow.stop();
  if (im_->ls != INVALID_SOCKET) {
    closesocket(im_->ls);
    im_->ls = INVALID_SOCKET;
  }
  {
    std::lock_guard lk(im_->conn_mu);
    for (auto& c : im_->conns) {
      if (!c) continue;
      c->kicked.store(true, std::memory_order_release);
      if (c->fd != INVALID_SOCKET) ::shutdown(c->fd, SD_BOTH);
    }
  }
  if (im_->acc.joinable()) im_->acc.join();
  im_->reap(true);
  im_->pb_cv.notify_all();
  if (im_->pb_th.joinable()) im_->pb_th.join();
}

void WebServer::publish_canvas(const uint8_t* bgr, int w, int h) {
  im_->canvas.publish(bgr, w, h);
}
void WebServer::publish_follow(const uint8_t* bgr, int w, int h) {
  im_->follow.publish(bgr, w, h);
}
void WebServer::publish_stats(const std::string& json) {
  im_->stats.set([&](std::string& v) { v = json; });
}
bool WebServer::wants_canvas() const { return im_->canvas.wanted(); }
bool WebServer::wants_follow() const { return im_->follow.wanted(); }
bool WebServer::wants_stats()  const { return im_->stats_viewers > 0; }
int  WebServer::selected() const { return im_->sel; }
std::string WebServer::playback_health_json() const {
  size_t active_conns = 0;
  {
    std::lock_guard lk(im_->conn_mu);
    for (const auto& c : im_->conns)
      if (c && !c->done) ++active_conns;
  }
  size_t pb_queued = 0;
  {
    std::lock_guard lk(im_->pb_mu);
    pb_queued = im_->pb_q.size();
  }
  char buf[256];
  snprintf(buf, sizeof buf,
           "{\"healthy\":%s,\"active_conns\":%zu,\"max_conns\":%zu,"
           "\"canvas_viewers\":%d,\"follow_viewers\":%d,\"stats_viewers\":%d,"
           "\"proxy_active\":%d,\"proxy_queued\":%zu}",
           active_conns < Impl::kMaxConns ? "true" : "false",
           active_conns, Impl::kMaxConns,
           im_->canvas.wanted() ? 1 : 0, im_->follow.wanted() ? 1 : 0,
           im_->stats_viewers.load(std::memory_order_relaxed),
           im_->pb_active.load(std::memory_order_relaxed), pb_queued);
  return buf;
}
const std::string& WebServer::url() const { return im_->url; }

}  // namespace swim
