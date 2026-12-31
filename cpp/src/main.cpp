// CLI：离线视频 / live 流的实时游泳分析。
//
//   swim_analyse --input data/xxx.mp4 --models cpp/models [--out out.mp4] [--json r.json]
//   swim_analyse --input rtsp://...   --models cpp/models --preview --show-fps
//
// 可视化用 OpenCV 在 CPU 侧画（只在需要落盘/预览时才 D2H 整帧；纯分析模式
// 不拷图像，全链路只回读关键点）。--out 落盘、--preview 开窗，两者可独立或同用。
#include <opencv2/opencv.hpp>

#ifdef _WIN32
// windows.h 默认定义 min/max 宏，会打断 std::max / cv:: 里的模板调用
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "swim/frame_source.h"
#include "swim/hw_monitor.h"
#include "swim/metrics.h"
#include "swim/pipeline.h"
#include "swim/proc.h"
#include "swim/recorder.h"
#include "swim/stats.h"
#include "swim/web.h"
#ifdef SWIM_HAS_STITCH
#include "swim/stitch.h"
#endif

using namespace swim;

namespace {

cv::Scalar id_color(int id) {   // 与 web 前端同一个散列（common.h 的 id_rgb）
  const uint32_t c = id_rgb(id);
  // OpenCV 为 BGR 顺序，id_rgb 返回 0xRRGGBB
  return cv::Scalar(c & 255, (c >> 8) & 255, (c >> 16) & 255);
}

/// 叠加层的三个开关。预览窗口里按 1/2/3 实时切换，`--out` 落盘用当前状态
/// （落盘没有键盘，所以静态开关 --no-kpts / --grid 也要保留）。
/// 一个结构体而不是三个 bool 参数：draw()、Preview::show() 与 main 的 sink
/// 共用同一份状态，加第四个开关时不必再改一遍签名。
struct Overlay {
  bool kpts  = true;                    // 1: 人体关键点骨架
  bool boxes = true;                    // 2: 检测框 + ID/划水/速度 标签
  bool grid  = false;                   // 3: 米制标尺网格（按 --ppm）
};

struct Args {
  PipelineOptions opt;                  // 参数默认值只在 pipeline.h 定义一份
                                        // （--help 也从这里现取，见 help_rows）
  WebOptions    web;                    // 同上，默认值只在 web.h 定义一份
  RecordOptions rec;                    // 自动/手动对齐录制参数
  std::string input, out, json, dump;
  std::string cam_dir, lut;             // 六路拼接输入：片段目录 + 查找表
  std::string dump_canvas;              // 首帧画布原样落 PNG（拼接对照用）
  Overlay     ov;                       // 叠加层初始状态
  bool        show_fps = false, preview = false;
  bool        serve = false;            // 开 web 服务（--web）
  /// 画面整体转 180°。**由帧源就地完成**（六路拼接改落点、单画布走解码器滤镜），
  /// 不是后处理：下游拿到的画布本身就已转好，检测/跟踪/渲染全不知道有这回事。
  bool        rot180 = false;
  float       preview_scale = 0.f;      // 0 = 自适应到 1600x900 以内
  float       fps = 0.f;                // 0 = 用源自报的帧率
  DecoderPref decoder   = DecoderPref::Auto;
};

// 进程退出信号桥接：Ctrl-C 或计划任务停机时优雅停止流水线，保证正在进行的录制完整落盘
std::atomic<Pipeline*> g_active_pipe{nullptr};
#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD type) {
  if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT ||
      type == CTRL_CLOSE_EVENT || type == CTRL_SHUTDOWN_EVENT) {
    if (auto* p = g_active_pipe.load()) {
      p->request_stop();
      return TRUE;
    }
  }
  return FALSE;
}
#else
void posix_sig_handler(int) {
  if (auto* p = g_active_pipe.load()) p->request_stop();
}
#endif

std::filesystem::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
  if (n > 0 && n < buf.size()) {
    buf.resize(n);
    return std::filesystem::path(buf).parent_path();
  }
#endif
  return std::filesystem::current_path();
}

/// --queue-depth 的上限，只在 CLI 这一层拦：队列每格在渲染模式下对应一整帧
/// 锁页内存（5002x2102 约 31.5 MB），16 格已经是 500 MB 量级，再大只会白占内存。
/// 不放进 validate() 是因为库内部（非 CLI 调用方）可以自行决定更大的深度。
constexpr int kMaxQueueDepth = 16;

/// 带区间校验的数值解析：std::stoi/stof 对 "abc" 抛异常、对 "12abc" 静默截断，
/// 两种都要在这里拦住，否则 --ppm 0 之类会一路走到"速度 = inf"。
double parse_num(const char* s, const std::string& key, double lo, double hi,
                 bool integer) {
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  SWIM_CHECK(end && end != s && *end == '\0', key + " 需要数值，收到 " + s);
  SWIM_CHECK(v >= lo && v <= hi,
             key + " 超出范围 [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  SWIM_CHECK(!integer || v == std::floor(v), key + " 需要整数");
  return v;
}

// ── --help 表 ─────────────────────────────────────────────────────────────
// 帮助文本里的默认值全部从 PipelineOptions{} / Args{} 的字段现取现格式化，
// 于是「校验、行为、帮助」三处共用同一份默认值，改 pipeline.h 一处即三处同步
// （早先 help 把 0.25/0.4/100 等硬编码了一遍，改默认值必漏其中之一）。

/// printf 风格拼 std::string。帮助文本要就地插默认值，用一次性缓冲比拼 ostream 短。
std::string sfmt(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  return buf;
}

/// 枚举默认值也只写一份：--signal / --decoder 的默认取自字段，名字在这里翻译。
const char* signal_name(StrokeSignal s) {
  return s == StrokeSignal::WristXHead ? "wrist_x_head" : "elbow_angle";
}
const char* decoder_name(DecoderPref d) {
  return d == DecoderPref::Cpu ? "cpu" : "auto";
}

/// 一行帮助。arg 是参数占位，**保持 ASCII**：列宽按 strlen 算字节数，
/// 占位里放中文会让这一列错位。desc 里的 '\n' 表示续行，由 print_help 缩进对齐。
struct HelpRow {
  const char* opt;
  const char* arg;
  std::string desc;
};

std::vector<HelpRow> help_rows() {
  const PipelineOptions d{};        // 流水线参数默认值的唯一来源
  const Args a{};                   // 非流水线参数（预览、绘制开关）的默认值
  return {
    {"--input", "FILE|URL", "已拼好的画布视频或流地址（rtsp:// 等）"},
    {"--cam-dir", "DIR|LIST", "六路输入，GPU 上实时拼接后直接分析（与 --input 二选一）\n"
                              "目录 = 离线片段（名字以 _<相机>.mp4 结尾）\n"
                              "文件 = 相机清单，每行 <相机>=<地址>，地址可为 rtsp://"},
    {"--stitch-lut", "FILE", sfmt("拼接查找表 (默认 <models>/stitch.lut，\n"
                                  "由 cpp/tools/build_stitch_lut.py 生成)")},
    {"--models", "DIR", sfmt("detect.onnx/pose.onnx 所在目录 (默认 %s)",
                             d.models_dir.c_str())},
    {"--out", "FILE", "写出标注视频 (H.264)"},
    {"--json", "FILE", "写出每个 track 的划水次数与速度"},
    {"--dump", "FILE", "逐帧写出每个框(帧号,id,xyxy,conf)+17 个关键点\n"
                       "(kx,ky,ks)，用于与 Python 对照"},
    {"--dump-canvas", "FILE", "把首帧画布原样存成 PNG（未画标注），\n"
                              "用于与离线拼接逐像素对照"},
    {"--max-frames", "N", sfmt("只处理前 N 帧 (默认 %lld = 不限)",
                               static_cast<long long>(d.max_frames))},
    {"--detect-size", "N", sfmt("detect 输入长边, 须与 onnx 长边一致 (默认 %d; 支持矩形如 1280x544)",
                                d.detect_size)},
    {"--max-persons", "N", sfmt("pose 最大人数，显存按此预留 (默认 %d, 上限 %d)",
                                d.max_persons, kMaxPersons)},
    {"--conf", "F", sfmt("检测置信度阈值 [0,1) (默认 %g)", d.conf_thr)},
    {"--kpt-thr", "F", sfmt("关键点置信度阈值 [0,1) (默认 %g)", d.kpt_thr)},
    {"--ppm", "F", sfmt("画布每米像素数 (默认 %g)", d.ppm)},
    {"--containment", "F", sfmt("包含率去重阈值(交集/自身面积) (0,1] (默认 %g)",
                                d.containment)},
    {"--track-iou", "F", sfmt("跟踪匹配的 IoU 阈值 (0,1] (默认 %g)", d.track_iou)},
    {"--track-max-lost", "N", sfmt("track 连续丢失多少帧后销毁 (默认 %d)",
                                   d.track_max_lost)},
    {"--ghost", "N", sfmt("检测漏检时框原地停留的帧数 (默认 %d, 0=关闭)。\n"
                          "占位框与真检出画法一致，只进画面，\n"
                          "不进人次/track/划水统计与 --dump",
                          d.ghost)},
    {"--queue-depth", "N", sfmt("推理->后处理队列深度 1..%d (默认 %d)。渲染时每格\n"
                                "多占一整帧锁页内存，调大只在后处理抖动时有用",
                                kMaxQueueDepth, d.queue_depth)},
    {"--stroke-type", "S", sfmt("泳姿，决定左右是否分开计数 (默认 %s)\n可选: %s",
                                d.stroke_type.c_str(), kStrokeTypes)},
    {"--signal", "S", sfmt("划水信号 elbow_angle|wrist_x_head (默认 %s)",
                           signal_name(d.signal))},
    {"--decoder", "MODE", sfmt("auto|cpu (默认 %s=ffmpeg 管道，探测失败回退 OpenCV;\n"
                               "cpu=强制 OpenCV; nvdec 已废弃，等价 auto)",
                               decoder_name(a.decoder))},
    {"--no-kpts", "", sfmt("启动时不画骨架 (默认%s画，预览中按 1 切换)",
                           a.ov.kpts ? "" : "不")},
    {"--no-boxes", "", sfmt("启动时不画框与标签 (默认%s画，预览中按 2 切换)",
                            a.ov.boxes ? "" : "不")},
    {"--grid", "", sfmt("启动时画米制标尺网格，粗线=2.5m泳道/细线=0.5m (默认%s画，\n"
                        "预览中按 3 切换；间距由 --ppm 决定)",
                        a.ov.grid ? "" : "不")},
    {"--rot180", "", sfmt("画面整体转 180°（默认%s转，尺寸不变）。在帧源里就地\n"
                          "完成而非后处理：六路拼接只改写入落点，单画布走解码器\n"
                          "滤镜，两者都零额外开销；检测非旋转等变，故各自对基线。\n"
                          "--no-rot180 是它的反向开关（同时给时后写的生效），\n"
                          "供交付包的入口脚本默认开启、现场临时关掉",
                          a.rot180 ? "" : "不")},
    {"--fps", "F", "覆盖时间轴与限速用的帧率 (默认取源自报的值)。\n"
                   "相机改成 30fps 而流里报错时用它对齐划水/速度"},
    {"--preview", "", "开实时窗口（画布会缩放后显示，按 q/ESC 退出，\n"
                      "1/2/3 切关键点/分析/网格）"},
    {"--preview-scale", "F", "预览缩放比 0.05~1（默认自适应 1600x900 以内），\n"
                             "给了它就等于同时开 --preview"},
    {"--web", "", sfmt("开浏览器看板：全景画布 + 统计栏 + 点人跟随。\n"
                       "叠加层（关键点/分析/网格）由前端重绘，可勾选；\n"
                       "默认自动弹出 %s", (std::string("http://") + a.web.bind +
                                           ":" + std::to_string(a.web.port) +
                                           "/").c_str())},
    {"--web-port", "N", sfmt("看板端口 (默认 %d)", a.web.port)},
    {"--web-bind", "IP", sfmt("看板监听地址 (默认 %s)。**无认证无加密**，\n"
                              "给 0.0.0.0 等于把实时画面对同网段全部开放",
                              a.web.bind.c_str())},
    {"--web-width", "N", sfmt("看板全景流的横向像素 (默认 %d，源更小则不放大)",
                              a.web.width)},
    {"--web-quality", "N", sfmt("看板 JPEG 质量 1..100 (默认 %d)", a.web.quality)},
    {"--no-browser", "", "开 --web 但不自动弹浏览器"},
    {"--auto-record", "", sfmt("开启按现场人数自动录制对齐视频+分析 (默认%s开；--no-auto-record 关闭)",
                               a.rec.enabled ? "" : "不")},
    {"--record-dir", "DIR", sfmt("自动/手动录制会话输出目录 (默认 %s)", a.rec.dir.c_str())},
    {"--record-min-persons", "N", sfmt("触发自动录制的在场人数阈值 (默认 %d)", a.rec.min_persons)},
    {"--record-grace", "SEC", sfmt("人数不足时的容错等待秒数，超时才停录 (默认 %g)", a.rec.grace_sec)},
    {"--record-bitrate", "M", sfmt("主线原分辨率 H.264 码率上限 Mbps (默认 %d，0=不限)", a.rec.bitrate_mbps)},
    {"--record-segment", "SEC", sfmt("连续录制无缝分段时长秒数 (默认 %.0f=5分钟，0=不分段)", a.rec.segment_sec)},
    {"--show-fps", "", "实时打印吞吐"},
    {"--fp32", "", "engine 算子用 fp32 (默认 fp16)。注意 ONNX 若是\n"
                   "fp16 权重导出的，这只放宽算子精度，不等于真 fp32"},
    {"-h, --help", "", "打印本帮助并退出"},
  };
}

/// 打印 --help。列宽取表内最长的「选项 + 占位」，说明的续行自动缩进到同一列，
/// 于是加参数时不必手数空格。
void print_help() {
  const auto rows = help_rows();
  size_t w = 0;
  for (const auto& r : rows)
    w = std::max(w, strlen(r.opt) + (*r.arg ? strlen(r.arg) + 1 : 0));

  printf("用法: swim_analyse (--input <画布视频|流> | --cam-dir <六路片段目录>) [选项]\n");
  for (const auto& r : rows) {
    std::string head = r.opt;
    if (*r.arg) head += " " + std::string(r.arg);
    bool first = true;
    for (size_t p = 0; p <= r.desc.size();) {
      const size_t nl = r.desc.find('\n', p);
      const std::string seg = r.desc.substr(p, nl - p);   // npos 时取到末尾
      if (first) printf("  %-*s  %s\n", int(w), head.c_str(), seg.c_str());
      else       printf("  %-*s  %s\n", int(w), "", seg.c_str());
      first = false;
      if (nl == std::string::npos) break;
      p = nl + 1;
    }
  }
}

bool parse(int argc, char** argv, Args& a) {
  auto need = [&](int& i) { SWIM_CHECK(i + 1 < argc, "参数缺少值"); return argv[++i]; };
  auto num  = [&](int& i, const std::string& k, double lo, double hi) {
    return static_cast<float>(parse_num(need(i), k, lo, hi, false));
  };
  auto integer = [&](int& i, const std::string& k, long lo, long hi) {
    return static_cast<long>(parse_num(need(i), k, double(lo), double(hi), true));
  };
  // 区间 (0,1]：parse_num 的边界是闭的，0 要单独挡 —— 包含率/IoU 取 0 会让
  // 去重与跟踪匹配退化成「任意两框都算同一目标」，validate() 也会拦，
  // 但在这里报错才带得上参数名。
  auto frac = [&](int& i, const std::string& k) {
    const float v = num(i, k, 0.0, 1.0);
    SWIM_CHECK(v > 0.f, k + " 须在 (0,1]");
    return v;
  };
  auto& o = a.opt;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if      (k == "--input")       a.input = need(i);
    else if (k == "--cam-dir")     a.cam_dir = need(i);
    else if (k == "--stitch-lut")  a.lut = need(i);
    else if (k == "--models")      o.models_dir = need(i);
    else if (k == "--out")         a.out = need(i);
    else if (k == "--json")        a.json = need(i);
    else if (k == "--dump")        a.dump = need(i);
    else if (k == "--dump-canvas") a.dump_canvas = need(i);
    else if (k == "--max-frames")  o.max_frames  = integer(i, k, 0, 1 << 30);
    else if (k == "--detect-size") o.detect_size = int(integer(i, k, 64, 4096));
    else if (k == "--max-persons") o.max_persons = int(integer(i, k, 1, kMaxPersons));
    else if (k == "--conf")        o.conf_thr = num(i, k, 0.0, 0.999);
    else if (k == "--kpt-thr")     o.kpt_thr  = num(i, k, 0.0, 0.999);
    else if (k == "--ppm")         o.ppm      = num(i, k, 1e-3, 1e5);
    else if (k == "--containment") o.containment = frac(i, k);
    else if (k == "--track-iou")   o.track_iou   = frac(i, k);
    else if (k == "--track-max-lost")
      o.track_max_lost = int(integer(i, k, 1, 1 << 20));
    else if (k == "--ghost")        o.ghost = int(integer(i, k, 0, 1 << 20));
    else if (k == "--queue-depth")
      o.queue_depth = int(integer(i, k, 1, kMaxQueueDepth));
    else if (k == "--stroke-type") o.stroke_type = need(i);
    else if (k == "--signal") {
      const std::string v = need(i);
      SWIM_CHECK(v == "elbow_angle" || v == "wrist_x_head",
                 "--signal 只能是 elbow_angle|wrist_x_head");
      o.signal = v == "wrist_x_head" ? StrokeSignal::WristXHead
                                     : StrokeSignal::ElbowAngle;
    }
    else if (k == "--no-kpts")     a.ov.kpts  = false;
    else if (k == "--no-boxes")    a.ov.boxes = false;
    else if (k == "--grid")        a.ov.grid  = true;
    // 成对开关：交付包的入口脚本把 --rot180 写死在命令行里，用户追加的参数排在
    // 它后面，所以「后写的生效」就等于现场能用 --no-rot180 临时转回来。
    else if (k == "--rot180")      a.rot180   = true;
    else if (k == "--no-rot180")   a.rot180   = false;
    else if (k == "--fps")         a.fps = num(i, k, 1e-3, 1000.0);
    else if (k == "--show-fps")    a.show_fps = true;
    else if (k == "--preview")     a.preview = true;
    else if (k == "--preview-scale") {
      a.preview = true;                 // 给了比例显然是要预览，免得漏加 --preview
      a.preview_scale = num(i, k, 0.05, 1.0);
    }
    else if (k == "--web")         a.serve = true;
    // 给了任一看板参数显然是要开看板，免得漏加 --web（与 --preview-scale 同理）
    else if (k == "--web-port")    { a.serve = true; a.web.port = int(integer(i, k, 1, 65535)); }
    else if (k == "--web-bind")    { a.serve = true; a.web.bind = need(i); }
    else if (k == "--web-width")   { a.serve = true; a.web.width = int(integer(i, k, 160, 8192)); }
    else if (k == "--web-quality") { a.serve = true; a.web.quality = int(integer(i, k, 1, 100)); }
    else if (k == "--no-browser")  a.web.open_browser = false;
    else if (k == "--auto-record") a.rec.enabled = true;
    else if (k == "--no-auto-record") a.rec.enabled = false;
    else if (k == "--record-dir")  a.rec.dir = need(i);
    else if (k == "--record-min-persons")
      a.rec.min_persons = int(integer(i, k, 1, kMaxPersons));
    else if (k == "--record-grace")
      a.rec.grace_sec = num(i, k, 0.0, 3600.0);
    else if (k == "--record-bitrate")
      a.rec.bitrate_mbps = int(integer(i, k, 0, 500));
    else if (k == "--record-segment")
      a.rec.segment_sec = num(i, k, 0.0, 86400.0);
    else if (k == "--fp32")        o.fp16 = false;
    else if (k == "--decoder") {
      // 严格校验：拼错的值（如 cpuu）必须报错。早先的三元链把一切非
      // nvdec/cpu 的输入都当 auto，于是 --decoder cpuu 会静默走 ffmpeg 路径，
      // 用它做「强制 OpenCV」的像素对照会得出完全错误的结论。
      const std::string v = need(i);
      if (v == "nvdec") {
        printf("[Source] --decoder nvdec 已废弃：CUVID H.264 上限 4096 "
               "装不下 5002 宽画布，按 auto 处理\n");
        a.decoder = DecoderPref::Auto;
      } else {
        SWIM_CHECK(v == "auto" || v == "cpu",
                   "--decoder 只能是 auto|cpu，收到 " + v);
        a.decoder = v == "cpu" ? DecoderPref::Cpu : DecoderPref::Auto;
      }
    } else if (k == "-h" || k == "--help") {
      print_help();
      return false;
    } else {
      throw std::runtime_error("未知参数 " + k);
    }
  }
  SWIM_CHECK(a.input.empty() != a.cam_dir.empty(),
             "--input（已拼画布）与 --cam-dir（六路实时拼接）必须且只能给一个");
  if (a.lut.empty()) a.lut = o.models_dir + "/stitch.lut";
  // 只有要图像（落盘、预览、看板、自动录制或导出画布）才预留回读环；纯分析模式只回读关键点
  o.need_image = !a.out.empty() || a.preview || a.serve || a.rec.enabled || !a.dump_canvas.empty();
  o.validate();
  return true;
}

/// 按参数选帧源：给了 --cam-dir 走六路 NVDEC 拼接，否则读已拼好的画布。
/// 两条路都产出同一个 GpuFrame（BGR uint8 显存），下游完全不感知差异 ——
/// --rot180 也在这一层各自消化掉（拼接改落点 / 解码器加滤镜），见两边的注释。
std::unique_ptr<FrameSource> make_source(const Args& a) {
  if (a.cam_dir.empty())
    return FrameSource::open(a.input, a.decoder, a.fps, a.rot180);
#ifdef SWIM_HAS_STITCH
  return StitchSource::open(a.cam_dir, a.lut, a.fps, a.rot180);
#else
  throw std::runtime_error(
      "本二进制未编入拼接源（configure 时没找到 FFmpeg libav*），"
      "--cam-dir 不可用；请装 ffmpeg 开发包后重新构建，或改用 --input");
#endif
}

/// 米制标尺网格：**粗线是泳道分割线**（每 2.5 m，纵向正落在那 9 排分道绳上），
/// 细线以它为基准把每条泳道均分 5 格（0.5 m）。用途是目视量距离、核对速度口径
/// （速度 = 框中心位移 / ppm）；只用 --ppm 与画面尺寸换算，不读标定，所以画布与
/// 六路现拼两条路画出来的是同一套刻度。
/// 常数在 common.h（web 前端从 /meta 取同一份，两处刻度必然一致）。
/// 文案一律英文（图内文字规范），且画在缩放后的画面上，故坐标按 s 折算。
void draw_grid(cv::Mat& img, float ppm, float s) {
  const double step = double(ppm) * double(s);        // 1 m 在当前画面上的像素数
  const double lane = kLanePitchM * step;             // 一条泳道的像素宽
  const double fine = lane / kLaneSubdiv;
  if (lane < 4.0) return;                     // 连泳道线都挤成一团，画了只是噪声
  const bool fine_ok = fine >= 4.0;           // 细线太密时只留泳道线，不整片糊掉
  const cv::Scalar thin{90, 90, 90}, bold{0, 210, 210};
  const double fs = std::max(0.35, 0.5 * double(s));
  const double off = kGridMarginM * step;             // 纵向 0 m 线的内缩量
  // 竖线沿 x 量池长（从画布左边缘起，跨度即 50 m 池长）；横线沿 y 量池宽
  // （从池边起，两端各扣掉一条池岸）。两者只差起点与跨度，故共用一个 lambda。
  const double span[2] = {double(img.cols),
                          std::max(0.0, double(img.rows) - 2.0 * off)};
  char buf[32];
  auto axis = [&](bool vertical) {
    const double o = vertical ? 0.0 : off, len = span[vertical ? 0 : 1];
    for (int k = 0; double(k) * fine <= len; ++k) {
      const bool major = k % kLaneSubdiv == 0;
      if (!major && !fine_ok) continue;
      const int p = int(o + double(k) * fine);
      const cv::Point a = vertical ? cv::Point{p, 0} : cv::Point{0, p};
      const cv::Point b = vertical ? cv::Point{p, img.rows} : cv::Point{img.cols, p};
      cv::line(img, a, b, major ? bold : thin, 1, cv::LINE_AA);
      if (!major || k == 0) continue;
      // 只有粗线标米数。%g 去掉多余的 .0，于是 2.5 / 5 / 7.5 混排也整齐
      snprintf(buf, sizeof buf, "%g", double(k) * kLanePitchM / kLaneSubdiv);
      const cv::Point at = vertical ? cv::Point{p + 3, int(off) + 14}
                                    : cv::Point{3, p - 3};
      cv::putText(img, buf, at, cv::FONT_HERSHEY_SIMPLEX, fs, bold, 1, cv::LINE_AA);
    }
  };
  axis(true);
  axis(false);
  snprintf(buf, sizeof buf, "%.1f x %.1f m", span[0] / step, span[1] / step);
  cv::putText(img, buf, {3, img.rows - 5}, cv::FONT_HERSHEY_SIMPLEX, fs, bold, 1,
              cv::LINE_AA);
}

/// 画标注。`s` 是画面缩放比（预览窗口 <1，落盘视频为 1）：坐标乘 s，字号与
/// 线宽跟着降但留下限，否则缩到 1/3 后文字糊成一团。
/// ov 是三个叠加层开关（预览里按 1/2/3 实时切换），关掉的层连计算都跳过。
/// 标签上的编号与看板同一口径（「x 道 y 号」，见 StatsBoard::display_no）；
/// Hershey 字体没有中文，所以这里写作 `L3-3`，池岸的人写 `SIDE`。
void draw(cv::Mat& img, const FrameResult& fr, const StatsBoard& board,
          float kpt_thr, const Overlay& ov, float ppm, float s = 1.f) {
  if (ov.grid) draw_grid(img, ppm, s);
  const double fs = std::max(0.4, double(s));   // 字号下限，保证小窗仍可读
  const int    th = s < 0.6f ? 1 : 2;           // 线宽/字宽
  const int    r  = s < 0.6f ? 2 : 3;           // 关键点半径
  auto pt = [s](float x, float y) {
    return cv::Point(int(x * s), int(y * s));
  };

  for (const auto& p : fr.persons) {
    // ghost（丢检占位）与真检出**画法完全一致**（同色、同线宽、同标签）：
    // 画面上要的是"人一直在"，一帧检没检出是内部状态，弱化反而变成新的闪烁。
    // 两者的分野只在数据出口 —— 统计/落盘/划水信号只认 lost==0，见 Person::lost。
    const auto col = id_color(p.track_id);
    if (ov.boxes) {
      cv::rectangle(img, pt(p.x1, p.y1), pt(p.x2, p.y2), col, th);

      char buf[96], no[16] = "SIDE";
      int lane = 0, slot = 0;
      if (board.display_no(p.track_id, lane, slot))
        snprintf(no, sizeof no, "L%d-%d", lane, slot);
      if (std::isnan(p.speed))
        snprintf(buf, sizeof buf, "%s S:%d", no, p.strokes);
      else
        snprintf(buf, sizeof buf, "%s S:%d %.2fm/s", no, p.strokes, p.speed);
      int base = 0;
      const auto sz = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, fs, th, &base);
      const int tx = int(p.x1 * s);
      const int ty = std::max(int(p.y1 * s) - 6, sz.height + 4);
      cv::rectangle(img, {tx, ty - sz.height - 4}, {tx + sz.width + 4, ty + 2},
                    col, cv::FILLED);
      cv::putText(img, buf, {tx + 2, ty}, cv::FONT_HERSHEY_SIMPLEX, fs,
                  {255, 255, 255}, th, cv::LINE_AA);
    }

    if (!ov.kpts) continue;
    for (const auto& e : kSkeleton) {
      if (p.scores[e[0]] < kpt_thr || p.scores[e[1]] < kpt_thr) continue;
      cv::line(img, pt(p.kpts[e[0] * 2], p.kpts[e[0] * 2 + 1]),
               pt(p.kpts[e[1] * 2], p.kpts[e[1] * 2 + 1]),
               {0, 255, 0}, th, cv::LINE_8);
    }
    for (int k = 0; k < kNumKpts; ++k)
      if (p.scores[k] >= kpt_thr)
        cv::circle(img, pt(p.kpts[k * 2], p.kpts[k * 2 + 1]), r, {0, 0, 255},
                   cv::FILLED, cv::LINE_8);
  }
}

/// 实时预览窗口。画布 5002x2102 装不进任何屏幕，先缩小再画标注，所以窗口里的
/// 字号/线宽是原生清晰度而不是被一起缩糊。**窗口可自由缩放/最大化**：画面按当前
/// 客户区等比放到最大并居中（letterbox），不会只占左上一角。
///
/// 必须在**后处理线程**里构造与使用：Win32 的消息队列按线程分，窗口只能由
/// 创建它的线程 pump（waitKey 做的就是 pump），跨线程会不刷新甚至卡住。
/// 也因此不调 destroyWindow —— 该线程退出时 OS 自动销毁其窗口，而此时若从
/// main 线程 SendMessage(WM_CLOSE) 反而会等一个已死的线程。
class Preview {
 public:
  /// scale 只决定**初始**窗口大小（0 = 自适应到 1600x900 以内）；之后随窗口变。
  Preview(int w, int h, float scale)
      : s0_(scale > 0 ? scale : std::min(1.f, std::min(1600.f / float(w),
                                                      900.f / float(h)))) {
    // 必须 WINDOW_NORMAL：AUTOSIZE 把窗口钉在图像尺寸上，最大化后画面仍按原
    // 尺寸缩在左上角、四周留灰，且 resizeWindow 对它无效。
    cv::namedWindow(kWin, cv::WINDOW_NORMAL);
    cv::resizeWindow(kWin, int(float(w) * s0_), int(float(h) * s0_));
    printf("[Preview] 窗口 %dx%d (x%.3f)，可缩放/最大化（等比居中）；"
           "焦点在窗口上：q/ESC 退出，1 关键点  2 分析框  3 米制网格\n",
           int(float(w) * s0_), int(float(h) * s0_), s0_);
    fflush(stdout);
  }

  /// 返回 false 表示用户要求退出。raw 必须是**未画过**的原始帧。
  /// ov 按引用传：1/2/3 就地翻转，落盘那条路随即用同一份状态，
  /// 于是「窗口里看到的」与「写进 mp4 的」永远一致，无需第二份开关。
  bool show(const cv::Mat& raw, const FrameResult& fr, const StatsBoard& board,
            float kpt_thr, Overlay& ov, float ppm) {
    fit(raw.cols, raw.rows);
    // 直接缩到画板的画面区里：尺寸与类型都和 roi_ 一致，resize 不会重新分配，
    // 于是每帧只有一次缩放、零额外拷贝（黑边是建 pad_ 时就写好的）。
    cv::Mat view = pad_(roi_);
    cv::resize(raw, view, roi_.size(), 0, 0, cv::INTER_AREA);
    draw(view, fr, board, kpt_thr, ov, ppm, s_);  // 标注画在画面区内，溢不到黑边上
    cv::imshow(kWin, pad_);
    // waitKey 只在本线程（创建窗口的那个）有效，也是唯一能读到按键的地方。
    // 高位是修饰键与平台位，取低 8 位才能与字符比。
    const int k = cv::waitKey(1) & 0xff;
    switch (k) {
      case '1': toggle(ov.kpts,  "关键点"); break;
      case '2': toggle(ov.boxes, "分析框"); break;
      case '3': toggle(ov.grid,  "米制网格"); break;
      case 27: case 'q': case 'Q': return false;
      default: break;
    }
    return true;
  }

 private:
  /// 按当前客户区算「等比放到最大 + 居中」的画板与画面矩形；尺寸没变则沿用，
  /// 所以稳态下只多一次 getWindowImageRect。自己做 letterbox 而不用
  /// WINDOW_KEEPRATIO：后者在 Win32 后端与 Qt 后端行为不一致，自己算则处处相同。
  void fit(int w, int h) {
    const cv::Rect r = cv::getWindowImageRect(kWin);
    const int cw = r.width  > 0 ? r.width  : int(float(w) * s0_);
    const int ch = r.height > 0 ? r.height : int(float(h) * s0_);
    if (cw == pad_.cols && ch == pad_.rows) return;
    s_ = std::min(float(cw) / float(w), float(ch) / float(h));
    const int vw = std::max(1, int(float(w) * s_));
    const int vh = std::max(1, int(float(h) * s_));
    pad_ = cv::Mat::zeros(ch, cw, CV_8UC3);   // 黑边只在这里建一次，之后恒黑
    roi_ = cv::Rect((cw - vw) / 2, (ch - vh) / 2, vw, vh);
  }

  static void toggle(bool& flag, const char* name) {
    flag = !flag;
    printf("\n[Preview] %s %s\n", name, flag ? "开" : "关");
    fflush(stdout);
  }

  static constexpr const char* kWin = "swim_analyse";
  float    s0_;                         // 初始窗口缩放（--preview-scale）
  float    s_ = 1.f;                    // 当前画面缩放，随窗口变
  cv::Mat  pad_;                        // 整块客户区（画面 + 黑边）
  cv::Rect roi_;                        // 画面在 pad_ 里的位置（居中）
};

/// 非阻塞读取后台 COS 上传助手心跳文件（local_data/.cos-status.json），零跨进程耦合。
std::string read_cos_upload_health(const std::string& record_dir) {
  namespace fs = std::filesystem;
  const std::string fallback =
      "{\"alive\":false,\"ts_ms\":0,\"pending\":0,\"uploaded\":0,\"consecutive_errors\":0,\"last_error\":\"\"}";
  try {
    if (record_dir.empty()) return fallback;
    fs::path p(record_dir);
    fs::path data_root = (p.filename() == "sessions") ? p.parent_path() : p;
    fs::path st = data_root / ".cos-status.json";
    std::error_code ec;
    if (!fs::is_regular_file(st, ec)) return fallback;
    const uint64_t sz = fs::file_size(st, ec);
    if (ec || sz == 0 || sz > 4096) return fallback;
    std::ifstream f(st, std::ios::binary);
    std::string raw(size_t(sz), '\0');
    if (!f.read(raw.data(), std::streamsize(sz))) return fallback;
    if (raw.empty() || raw.front() != '{' || raw.back() != '}') return fallback;
    return raw;
  } catch (...) {
    return fallback;
  }
}

}  // namespace

int main(int argc, char** argv) try {
#ifdef _WIN32
  // 源码是 UTF-8（/utf-8 编译），控制台默认 936 会把中文输出成乱码
  SetConsoleOutputCP(CP_UTF8);
#endif
  Args a;
  if (!parse(argc, argv, a)) return 0;

  auto src = make_source(a);
  printf("[Input] %dx%d %.2f fps 总帧 %lld 后端 %s%s\n", src->width(), src->height(),
         src->fps(), static_cast<long long>(src->total()), src->backend(),
         a.rot180 ? " 旋转180°" : "");

  // 汇总与序列化都交给 StatsBoard：[Summary]、--json 与看板的 /stats 共用一份口径，
  // 于是「控制台看到的数字」与「网页看到的数字」不可能分叉。
  StatsBoard board(src->width(), src->height(), a.opt.ppm, src->fps(), a.opt.kpt_thr,
                   src->total() < 0 && a.json.empty());

  const bool is_live_src = src->total() < 0;
  std::unique_ptr<AutoRecorder> recorder;
  if (a.rec.enabled || a.serve) {
    recorder = std::make_unique<AutoRecorder>(
        a.rec, src->width(), src->height(), src->fps(), a.opt.ppm, a.opt.kpt_thr, is_live_src);
    if (a.rec.enabled) {
      printf("[Record] 自动录制已启用：>=%d 人触发，<%d 人容错 %.0fs 停止，每 %.0fs 无缝分段，输出 %s（原分辨率 H.264 限 %dM）\n",
             a.rec.min_persons, a.rec.min_persons, a.rec.grace_sec,
             a.rec.segment_sec, a.rec.dir.c_str(), a.rec.bitrate_mbps);
      fflush(stdout);
    }
  }

  std::unique_ptr<HardwareMonitor> hw_mon;
  if (a.serve || a.rec.enabled || is_live_src) {
    hw_mon = std::make_unique<HardwareMonitor>(
        is_live_src, src->stream_uris(), src->fps(),
        [sptr = src.get()] { return sptr ? sptr->total_reconnects() : 0; });
  }

  std::atomic<WebServer*> web_ptr{nullptr};
  // 按需回传与 GPU 侧下采样：纯 --web / --auto-record（无 --out 与 --preview）时，
  // 无人看网页且未在录制时零回传；仅看全景流且未在录制时 GPU 缩到 --web-width 再回传；
  // 只要开录或打开跟随视角，自动切回 5002x2102 原分辨率。
  if (a.opt.need_image && a.out.empty() && !a.preview) {
    const bool need_first = !a.dump_canvas.empty();
    AutoRecorder* rptr = recorder.get();
    a.opt.need_frame = [need_first, rptr, &web_ptr](int64_t idx) {
      if (need_first && idx == 0) return true;
      if (rptr && rptr->want_full_frame()) return true;
      auto* w = web_ptr.load(std::memory_order_acquire);
      return w && (w->wants_canvas() || w->wants_follow());
    };
    const int web_w = a.web.width;
    a.opt.d2h_width = [need_first, web_w, rptr, &web_ptr](int64_t idx) {
      if (need_first && idx == 0) return 0;
      if (rptr && rptr->want_full_frame()) return 0;
      auto* w = web_ptr.load(std::memory_order_acquire);
      if (w && w->wants_canvas() && !w->wants_follow()) return web_w;
      return 0;
    };
  }

  Pipeline pipe(a.opt, src->fps());

  // 构造 WebServer 在 Pipeline 与 AutoRecorder 之后，保证析构时先停 HTTP 线程
  std::unique_ptr<WebServer> web;
  if (a.serve) {
    a.web.record_dir = a.rec.dir;
    WebCallbacks cb;
    const auto exe_root = executable_dir();
    const std::filesystem::path upd_ui  = exe_root / "scripts" / "update_ui.ps1";
    const std::filesystem::path upd_bat = exe_root / "update_online.bat";
    const int web_port = a.web.port;
    const int self_pid =
#ifdef _WIN32
        _getpid();
#else
        int(getpid());
#endif
    cb.service_json = [self_pid, rptr = recorder.get()] {
      char buf[256];
      snprintf(buf, sizeof buf,
               "{\"service\":\"swim_6cam\",\"pid\":%d,\"recording\":%s,\"auto_record\":%s,\"single_page\":true}",
               self_pid,
               (rptr && rptr->is_recording()) ? "true" : "false",
               (rptr && rptr->auto_enabled()) ? "true" : "false");
      return std::string(buf);
    };
    cb.health_json = [sptr = src.get(), rptr = recorder.get(), hptr = hw_mon.get(),
                      &web_ptr, rec_dir = a.rec.dir] {
      try {
        const std::string conn_j = sptr ? sptr->health_json() : "{\"healthy\":false}";
        const std::string rec_j  = rptr ? rptr->status_json()
                                        : "{\"state\":\"disabled\",\"healthy\":true,\"recording\":false}";
        auto* w = web_ptr.load(std::memory_order_acquire);
        const std::string pb_j   = w ? w->playback_health_json() : "{\"healthy\":true}";
        const std::string up_j   = read_cos_upload_health(rec_dir);
        const std::string hw_j   = hptr ? hptr->health_json() : "{\"healthy\":true,\"alerts\":[]}";
        const auto ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
        return std::string("{\"ts_ms\":") + std::to_string(ts_ms) +
               ",\"connection\":" + conn_j +
               ",\"recording\":" + rec_j +
               ",\"playback\":" + pb_j +
               ",\"upload\":" + up_j +
               ",\"hardware\":" + hw_j + "}";
      } catch (...) {
        return std::string("{\"ts_ms\":0,\"error\":\"health_unavailable\"}");
      }
    };
    cb.request_stop = [&pipe] {
      printf("\n[Service] 收到本机优雅停机请求，正在收尾…\n");
      fflush(stdout);
      pipe.request_stop();
    };
    if (recorder) {
      AutoRecorder* rptr = recorder.get();
      cb.record_json     = [rptr] { return rptr->status_json(); };
      cb.record_start    = [rptr] { rptr->request_manual_start(); };
      cb.record_stop     = [rptr] { rptr->request_manual_stop(); };
      cb.record_set_auto = [rptr](bool on) { rptr->set_auto_enabled(on); };
    }
    cb.update_available = [upd_ui, upd_bat] {
      std::error_code ec;
      return std::filesystem::is_regular_file(upd_ui, ec) ||
             std::filesystem::is_regular_file(upd_bat, ec);
    };
    cb.update_open = [upd_ui, upd_bat, web_port] {
#ifdef _WIN32
      std::error_code ec;
      if (std::filesystem::is_regular_file(upd_ui, ec)) {
        // 注意：
        // 1) 不能同时传 DETACHED_PROCESS 与 CREATE_NO_WINDOW（二者在 Win32 下互斥，
        //    会导致 powershell.exe / swim_cos.exe 因无控制台句柄立即静默退出）；
        // 2) 直接解析系统目录下 WindowsPowerShell\v1.0\powershell.exe 绝对路径，
        //    避免受限 PATH 下 CreateProcessW 报 ERROR_FILE_NOT_FOUND(2)；
        // 3) 统一用 CreateProcessW 兼顾含中文的部署目录。
        std::wstring ps_exe;
        wchar_t sysdir[MAX_PATH]{};
        const DWORD n = GetSystemDirectoryW(sysdir, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
          const std::filesystem::path candidate =
              std::filesystem::path(sysdir) / L"WindowsPowerShell" / L"v1.0" / L"powershell.exe";
          if (std::filesystem::is_regular_file(candidate, ec)) {
            ps_exe = candidate.wstring();
          }
        }
        const std::wstring ps_arg0 = ps_exe.empty() ? L"powershell.exe" : (L"\"" + ps_exe + L"\"");
        std::wstring cmd =
            ps_arg0 +
            L" -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File \"" +
            upd_ui.wstring() + L"\" -Port " + std::to_wstring(web_port);
        STARTUPINFOW si{};
        si.cb = sizeof si;
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
        mutable_cmd.push_back(L'\0');
        const std::wstring workdir = upd_ui.parent_path().parent_path().wstring();
        const wchar_t* app = ps_exe.empty() ? nullptr : ps_exe.c_str();
        if (CreateProcessW(app, mutable_cmd.data(), nullptr, nullptr, FALSE,
                           CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
                           nullptr, workdir.c_str(), &si, &pi)) {
          printf("[Update] 已启动独立软件更新窗口 (PID=%lu)\n",
                 static_cast<unsigned long>(pi.dwProcessId));
          fflush(stdout);
          CloseHandle(pi.hThread);
          CloseHandle(pi.hProcess);
          return true;
        }
        printf("[Update] CreateProcessW 启动 update_ui.ps1 失败 (err=%lu)，回退 update_online.bat\n",
               static_cast<unsigned long>(GetLastError()));
        fflush(stdout);
      }
      if (!std::filesystem::is_regular_file(upd_bat, ec)) return false;
      const auto rc = reinterpret_cast<intptr_t>(
          ShellExecuteW(nullptr, L"open", upd_bat.c_str(), nullptr,
                        upd_bat.parent_path().c_str(), SW_SHOWNORMAL));
      return rc > 32;
#else
      return false;
#endif
    };
    web = std::make_unique<WebServer>(a.web, board.meta_json(), std::move(cb));
    web_ptr.store(web.get(), std::memory_order_release);
  }

  std::unique_ptr<VideoWriter> writer;
  if (!a.out.empty())
    writer = std::make_unique<VideoWriter>(
        a.out, src->width(), src->height(), src->fps(), a.rec.bitrate_mbps);

  // 逐帧 dump：定位框消失发生在哪一层，并把关键点一并导出供 Python 侧复算
  // （CSV: frame,id,x1,y1,x2,y2,conf, 之后 17 组 kN_x,kN_y,kN_s）
  std::ofstream dump;
  if (!a.dump.empty()) {
    dump.open(a.dump);
    // 默认 6 位有效数字在 5002 宽画布上只剩 0.01 px，够不上逐点复算：短 track 的
    // 位移本就只有几 px，速度对照会被舍入噪声抬到 1% 量级
    dump.precision(9);
    dump << "frame,id,x1,y1,x2,y2,conf";
    for (int k = 0; k < kNumKpts; ++k)
      dump << ",k" << k << "_x,k" << k << "_y,k" << k << "_s";
    dump << '\n';
  }
  cv::Mat follow;                       // 跟随裁切的落点，copyTo 复用不重复分配
  const double t0 = now_ms();
  double last_log = t0;
  double last_hb  = t0;
  int64_t last_hb_frames = 0;
  // 在 Sink 里首帧惰性构造：窗口必须由 pump 它的线程（后处理线程）创建
  std::unique_ptr<Preview> preview;
  bool quit = false;

  g_active_pipe.store(&pipe);
#ifdef _WIN32
  SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
  std::signal(SIGINT, posix_sig_handler);
  std::signal(SIGTERM, posix_sig_handler);
#endif

  // 各下游模块（录制 / 看板推流 / 预览 / 离线导出）相互隔离：任一模块异常只记日志并自降级，
  // 绝不向外抛异常拖垮其他三个模块或主分析循环。
  double last_web_err_ms = 0.0;
  pipe.run(*src, [&](const FrameResult& fr) {
    if (hw_mon) hw_mon->on_frame(fr.index + 1);
    // 每帧快照一次选中 id：避免同帧内 update / follow_rect / json 读到不同的并发值
    const int sel = web ? web->selected() : -1;
    // ghost 占位框（lost>0）只参与渲染：人次、track 汇总与 --dump 一律只认真检出，
    // 于是加不加 --ghost，[Summary] 与 CSV 都逐字节不变（见 Person::lost）。
    board.update(fr, (now_ms() - t0) / 1000.0, sel);
    // 1) 独立异步录制模块（内部已 noexcept + 有界缓冲 + 独立写盘线程 + 自愈）
    if (recorder) recorder->on_frame(fr, board);

    // 2) 独立 CSV 导出（异常只停导出，不连累录制与看板）
    if (dump.is_open()) {
      try {
        for (const auto& p : fr.persons) {
          if (p.lost) continue;
          dump << fr.index << ',' << p.track_id << ',' << p.x1 << ',' << p.y1
               << ',' << p.x2 << ',' << p.y2 << ',' << p.conf;
          for (int k = 0; k < kNumKpts; ++k)
            dump << ',' << p.kpts[k * 2] << ',' << p.kpts[k * 2 + 1] << ','
                 << p.scores[k];
          dump << '\n';
        }
        if (!dump.good()) throw std::runtime_error("CSV 写入失败");
      } catch (const std::exception& e) {
        fprintf(stderr, "\n[Dump] 导出异常（已停导出，不影响分析与录制）: %s\n", e.what());
        fflush(stderr);
        dump.close();
      }
    }
    const size_t n_real = size_t(board.now_real());

    if (fr.bgr) {
      cv::Mat img(fr.h, fr.w, CV_8UC3, const_cast<uint8_t*>(fr.bgr));
      // 首帧原样落盘必须最先做：下面的 draw 是在整帧上原地画的
      if (!a.dump_canvas.empty() && fr.index == 0) {
        try {
          SWIM_CHECK(cv::imwrite(a.dump_canvas, img), "无法写入 " + a.dump_canvas);
          printf("[Output] 首帧画布 %s (%dx%d)\n", a.dump_canvas.c_str(), fr.w, fr.h);
        } catch (const std::exception& e) {
          fprintf(stderr, "\n[Output] 首帧落盘失败（不影响后续分析）: %s\n", e.what());
          fflush(stderr);
        }
      }
      // 3) 独立实时看板画面推流（异常隔离，不拖垮录制与分析）
      if (web) {
        try {
          if (web->wants_canvas()) web->publish_canvas(fr.bgr, fr.w, fr.h);
          int x, y, w, h;
          // 切入跟随视角的过渡帧可能仍是 GPU 缩小图，仅在原图尺寸就绪时裁切避免越界
          if (fr.w == src->width() && fr.h == src->height() &&
              web->wants_follow() && board.follow_rect(sel, x, y, w, h)) {
            img(cv::Rect(x, y, w, h)).copyTo(follow);   // ROI 不连续，须拷成 packed
            web->publish_follow(follow.data, w, h);
          }
        } catch (const std::exception& e) {
          const double now = now_ms();
          if (now - last_web_err_ms >= 5000.0) {
            last_web_err_ms = now;
            fprintf(stderr, "\n[Web] 画面推流异常（已隔离）: %s\n", e.what());
            fflush(stderr);
          }
        }
      }
      // 4) 独立本地预览窗口
      if (a.preview && !quit) {
        try {
          if (!preview) preview = std::make_unique<Preview>(fr.w, fr.h, a.preview_scale);
          if (!preview->show(img, fr, board, a.opt.kpt_thr, a.ov, a.opt.ppm)) {
            quit = true;
            printf("\n[Preview] 收到退出键，停止取帧（已入队的帧仍会处理完）\n");
            pipe.request_stop();
          }
        } catch (const std::exception& e) {
          fprintf(stderr, "\n[Preview] 本地预览异常（已关闭预览，不影响分析与录制）: %s\n", e.what());
          fflush(stderr);
          preview.reset();
          quit = true;
        }
      }
      // 5) 独立离线 --out 写盘（异常只关闭 --out，不影响直播看板与自动录制）
      if (writer) {
        try {
          draw(img, fr, board, a.opt.kpt_thr, a.ov, a.opt.ppm);
          writer->write(img);
        } catch (const std::exception& e) {
          fprintf(stderr, "\n[Writer] 离线输出写入异常（已停止 --out，不影响实时服务）: %s\n", e.what());
          fflush(stderr);
          writer.reset();
        }
      }
    }
    // 统计流最后推：此时 board 已含本帧，前端的叠加层与画面同属一帧。
    if (web && web->wants_stats()) {
      try {
        web->publish_stats(board.json(sel));
      } catch (const std::exception& e) {
        const double now = now_ms();
        if (now - last_web_err_ms >= 5000.0) {
          last_web_err_ms = now;
          fprintf(stderr, "\n[Web] 统计推送异常（已隔离）: %s\n", e.what());
          fflush(stderr);
        }
      }
    }
    if (a.show_fps && now_ms() - last_log > 1000) {
      const double el = (now_ms() - t0) / 1000.0;
      char gh[16] = "";
      if (fr.persons.size() > n_real)
        snprintf(gh, sizeof gh, "(+%zu)", fr.persons.size() - n_real);
      const char* rec_mark = (recorder && recorder->is_recording()) ? " [REC]" : "";
      printf("\r[%.0fs] %lld 帧 %.1f fps  当前 %zu%s 人%s %s  ", el,
             static_cast<long long>(fr.index + 1), (fr.index + 1) / el,
             n_real, gh, rec_mark, src->status().c_str());
      fflush(stdout);
      last_log = now_ms();
    }
    // 每 5 分钟打印一条独立换行的运行心跳（含区间真实帧率与网卡硬件摘要，供本地与远端日志追踪）
    if ((a.serve || a.rec.enabled) && now_ms() - last_hb >= 300000.0) {
      const double now_hb = now_ms();
      const double win_s = (now_hb - last_hb) / 1000.0;
      const int64_t cur_n = fr.index + 1;
      const double win_fps = win_s > 0 ? double(cur_n - last_hb_frames) / win_s : 0.0;
      const double el = (now_hb - t0) / 1000.0;
      last_hb = now_hb;
      last_hb_frames = cur_n;
      const std::string hw_txt = hw_mon ? hw_mon->compact_status() : std::string();
      printf("\n[Health] elapsed=%.0fs frames=%lld fps=%.1f avg_fps=%.1f persons=%zu recording=%s %s %s\n",
             el, static_cast<long long>(cur_n), win_fps,
             el > 0 ? double(cur_n) / el : 0.0,
             n_real,
             (recorder && recorder->is_recording()) ? "on" : "off",
             src->status().c_str(), hw_txt.c_str());
      fflush(stdout);
    }
  });

  g_active_pipe.store(nullptr);
  if (hw_mon) hw_mon->stop();
  const double total = now_ms() - t0;
  printf("\n");
  if (recorder) recorder->finish();     // 优雅收尾未结束的录制（写完 moov 与 session.json）
  if (writer) writer->close();          // 等 ffmpeg 收尾，否则 mp4 缺 moov
  web_ptr.store(nullptr, std::memory_order_release);
  web.reset();                          // 先停 HTTP 线程，再析构其他状态
  pipe.timers().report("GPU 流水线", total, pipe.frames_done());
  printf("[Summary] %lld 帧, 累计 %lld 人次, %zu 个 track\n",
         static_cast<long long>(pipe.frames_done()),
         static_cast<long long>(board.persons()), board.tracks());
  // 占位框数只在开了 ghost 时报：占 人次 的比例就是 detect 的漏检率
  if (board.ghosts())
    printf("[Summary] ghost 占位 %lld 个框 (%.2f%% of 人次), 每框最长 %d 帧\n",
           static_cast<long long>(board.ghosts()),
           100.0 * double(board.ghosts()) / double(std::max<int64_t>(board.persons(), 1)),
           a.opt.ghost);
  printf("[Summary] 划水合计 %d 次\n", board.total_strokes());

  if (!a.json.empty()) {
    board.write_json(a.json);
    printf("[Output] %s\n", a.json.c_str());
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "[错误] %s\n", e.what());
  return 1;
}
