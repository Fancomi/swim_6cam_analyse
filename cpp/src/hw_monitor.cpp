#include "swim/hw_monitor.h"
#include "swim/common.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <winioctl.h>
#include <iphlpapi.h>
#include <netioapi.h>
#include <initguid.h>
#include <devpkey.h>
#include <cfgmgr32.h>
#include <usbiodef.h>
#include <usbioctl.h>
#else
#include <arpa/inet.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace swim {
namespace {

constexpr int kPollIntervalMs = 5000;
constexpr int64_t kExpectedLinkMbps = 1000;  // 6 路 4K RTSP 需要至少千兆链路

std::string json_esc(const std::string& s) {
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

/// 从 rtsp://[user:pass@]192.168.3.101[:554]/... 提取 IPv4 主机字节序地址。
bool parse_uri_ipv4(const std::string& uri, uint32_t& host_order_ip) {
  const size_t scheme = uri.find("://");
  if (scheme == std::string::npos) return false;
  size_t pos = scheme + 3;
  size_t end = uri.find('/', pos);
  std::string authority = (end == std::string::npos) ? uri.substr(pos)
                                                     : uri.substr(pos, end - pos);
  const size_t at = authority.rfind('@');
  if (at != std::string::npos) authority = authority.substr(at + 1);
  if (authority.empty() || authority.front() == '[') return false;
  const size_t colon = authority.find(':');
  const std::string host = (colon == std::string::npos) ? authority
                                                        : authority.substr(0, colon);
  in_addr addr{};
  if (inet_pton(AF_INET, host.c_str(), &addr) != 1) return false;
  host_order_ip = ntohl(addr.s_addr);
  return true;
}

struct NicSnapshot {
  bool        matched = false;
  bool        up = false;
  uint64_t    luid = 0;
  std::string name;
  std::string desc;
  int64_t     link_mbps = -1;
  uint64_t    in_octets = 0;
  uint64_t    in_errors = 0;   // InErrors + InDiscards
  bool        is_usb = false;
  std::string usb_speed;       // "USB 3.0+" / "USB 2.0" / "USB 1.1" / "USB 1.0" / ""
  bool        usb_downgraded = false;
};

#ifdef _WIN32

std::string wide_to_utf8(const wchar_t* ws) {
  if (!ws || !*ws) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1) return {};
  std::string out(size_t(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
  return out;
}

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  if (n <= 1) return {};
  std::wstring out(size_t(n - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
  return out;
}

bool starts_with_ci(const std::wstring& s, const wchar_t* prefix) {
  const size_t n = wcslen(prefix);
  if (s.size() < n) return false;
  return _wcsnicmp(s.c_str(), prefix, n) == 0;
}

bool contains_ci(const std::wstring& s, const wchar_t* sub) {
  if (!sub || !*sub) return false;
  std::wstring lo = s, needle = sub;
  for (auto& c : lo) c = towlower(c);
  for (auto& c : needle) c = towlower(c);
  return lo.find(needle) != std::wstring::npos;
}

/// 读取网卡 GUID 对应的 PnP 实例 ID（位于系统只读注册表，无需管理员权限）。
std::wstring read_nic_pnp_id(const std::string& adapter_guid) {
  if (adapter_guid.empty()) return {};
  const std::wstring key_path =
      L"SYSTEM\\CurrentControlSet\\Control\\Network\\{4D36E972-E325-11CE-BFC1-08002BE10318}\\" +
      utf8_to_wide(adapter_guid) + L"\\Connection";
  HKEY hk = nullptr;
  if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, key_path.c_str(), 0, KEY_READ, &hk) != ERROR_SUCCESS)
    return {};
  wchar_t buf[512]{};
  DWORD sz = sizeof(buf);
  DWORD type = 0;
  const LONG rc = RegQueryValueExW(hk, L"PnpInstanceID", nullptr, &type,
                                   reinterpret_cast<LPBYTE>(buf), &sz);
  RegCloseKey(hk);
  if (rc != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ)) return {};
  buf[(sizeof(buf) / sizeof(buf[0])) - 1] = L'\0';
  return std::wstring(buf);
}

std::wstring get_dev_instance_id(DEVINST dn) {
  wchar_t buf[MAX_DEVICE_ID_LEN + 1]{};
  if (CM_Get_Device_IDW(dn, buf, MAX_DEVICE_ID_LEN, 0) != CR_SUCCESS) return {};
  return std::wstring(buf);
}

std::wstring get_hub_interface_path(const std::wstring& hub_instance_id) {
  ULONG len = 0;
  GUID hub_guid = GUID_DEVINTERFACE_USB_HUB;
  if (CM_Get_Device_Interface_List_SizeW(
          &len, &hub_guid, const_cast<DEVINSTID_W>(hub_instance_id.c_str()),
          CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS ||
      len <= 1) {
    return {};
  }
  std::wstring buf(len, L'\0');
  if (CM_Get_Device_Interface_ListW(
          &hub_guid, const_cast<DEVINSTID_W>(hub_instance_id.c_str()),
          buf.data(), len, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) {
    return {};
  }
  return std::wstring(buf.c_str());
}

/// 探测 USB 网卡当前实际枚举的 USB 总线速率（区分 USB 3.0+ 与降速后的 USB 2.0/1.1）。
void probe_usb_nic_speed(const std::string& adapter_guid, NicSnapshot& nic) {
  const std::wstring pnp = read_nic_pnp_id(adapter_guid);
  if (pnp.empty() || !starts_with_ci(pnp, L"USB\\")) return;

  nic.is_usb = true;
  nic.usb_speed = "USB";
  nic.usb_downgraded = false;

  std::wstring pnp_mut = pnp;
  DEVINST cur = 0;
  if (CM_Locate_DevNodeW(&cur, pnp_mut.data(), CM_LOCATE_DEVNODE_NORMAL) != CR_SUCCESS)
    return;

  // 向上最多遍历 6 层（复合 USB 网卡 MI_00 -> USB 设备 -> 父 USB Hub）
  for (int depth = 0; depth < 6; ++depth) {
    DEVINST parent = 0;
    if (CM_Get_Parent(&parent, cur, 0) != CR_SUCCESS) break;
    const std::wstring parent_id = get_dev_instance_id(parent);
    if (parent_id.empty()) break;

    if (contains_ci(parent_id, L"ROOT_HUB20")) {
      nic.usb_speed = "USB 2.0";
      nic.usb_downgraded = true;
      return;
    }

    const std::wstring hub_path = get_hub_interface_path(parent_id);
    if (!hub_path.empty()) {
      ULONG port_num = 0;
      DEVPROPTYPE ptype = 0;
      ULONG psize = sizeof(port_num);
      const bool got_port =
          (CM_Get_DevNode_PropertyW(cur, &DEVPKEY_Device_Address, &ptype,
                                    reinterpret_cast<PBYTE>(&port_num), &psize,
                                    0) == CR_SUCCESS &&
           port_num > 0);
      if (got_port) {
        HANDLE h = CreateFileW(hub_path.c_str(), GENERIC_WRITE, FILE_SHARE_WRITE,
                               nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
          h = CreateFileW(hub_path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          nullptr, OPEN_EXISTING, 0, nullptr);
        }
        if (h != INVALID_HANDLE_VALUE) {
          // USB_NODE_CONNECTION_INFORMATION_EX 尾部带变长 PipeList[0]，堆缓冲预留足够管道槽位
          std::vector<uint8_t> ibuf(
              sizeof(USB_NODE_CONNECTION_INFORMATION_EX) + 32 * sizeof(USB_PIPE_INFO), 0);
          auto* info = reinterpret_cast<PUSB_NODE_CONNECTION_INFORMATION_EX>(ibuf.data());
          info->ConnectionIndex = port_num;
          DWORD returned = 0;
          const BOOL ok = DeviceIoControl(
              h, IOCTL_USB_GET_NODE_CONNECTION_INFORMATION_EX,
              ibuf.data(), DWORD(ibuf.size()), ibuf.data(), DWORD(ibuf.size()),
              &returned, nullptr);
          CloseHandle(h);
          if (ok && info->ConnectionStatus == DeviceConnected) {
            switch (info->Speed) {
              case UsbLowSpeed:
                nic.usb_speed = "USB 1.0";
                nic.usb_downgraded = true;
                return;
              case UsbFullSpeed:
                nic.usb_speed = "USB 1.1";
                nic.usb_downgraded = true;
                return;
              case UsbHighSpeed:
                nic.usb_speed = "USB 2.0";
                nic.usb_downgraded = true;
                return;
              case UsbSuperSpeed:
              default:
                nic.usb_speed = "USB 3.0+";
                nic.usb_downgraded = false;
                return;
            }
          }
        }
      }

      // IOCTL 受策略限制时的只读兜底：读 xHCI Root Hub 的 BIOS 端口名（.HSxx=USB2 / .SSxx=USB3）
      wchar_t bios_buf[256]{};
      DEVPROPTYPE btype = 0;
      ULONG bsize = sizeof(bios_buf);
      if (contains_ci(parent_id, L"ROOT_HUB30") &&
          CM_Get_DevNode_PropertyW(cur, &DEVPKEY_Device_BiosDeviceName, &btype,
                                   reinterpret_cast<PBYTE>(bios_buf), &bsize,
                                   0) == CR_SUCCESS) {
        std::wstring bname(bios_buf);
        const size_t dot = bname.rfind(L'.');
        const std::wstring tail = (dot != std::wstring::npos) ? bname.substr(dot + 1) : bname;
        if (starts_with_ci(tail, L"HS")) {
          nic.usb_speed = "USB 2.0";
          nic.usb_downgraded = true;
        } else if (starts_with_ci(tail, L"SS")) {
          nic.usb_speed = "USB 3.0+";
          nic.usb_downgraded = false;
        }
      }
      return;
    }
    cur = parent;
  }
}

/// 匹配与相机同网段（或路由出口）的网卡，并读取实时链路速率、USB 总线速率及统计计数。
NicSnapshot probe_camera_nic(const std::vector<uint32_t>& cam_ips) {
  NicSnapshot out;
  if (cam_ips.empty()) return out;

  ULONG buf_len = 32768;
  std::vector<uint8_t> buf(buf_len);
  ULONG rc = GetAdaptersAddresses(AF_INET, GAA_FLAG_INCLUDE_PREFIX, nullptr,
                                  reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buf.data()),
                                  &buf_len);
  if (rc == ERROR_BUFFER_OVERFLOW) {
    buf.resize(buf_len);
    rc = GetAdaptersAddresses(AF_INET, GAA_FLAG_INCLUDE_PREFIX, nullptr,
                              reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buf.data()),
                              &buf_len);
  }
  if (rc != NO_ERROR) return out;

  PIP_ADAPTER_ADDRESSES best = nullptr;
  int best_score = -1;
  for (auto* aa = reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buf.data());
       aa != nullptr; aa = aa->Next) {
    if (aa->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;
    int hits = 0;
    for (auto* ua = aa->FirstUnicastAddress; ua != nullptr; ua = ua->Next) {
      if (!ua->Address.lpSockaddr || ua->Address.lpSockaddr->sa_family != AF_INET)
        continue;
      const auto* sin = reinterpret_cast<const sockaddr_in*>(ua->Address.lpSockaddr);
      const uint32_t nic_ip = ntohl(sin->sin_addr.s_addr);
      const uint8_t plen = ua->OnLinkPrefixLength;
      const uint32_t mask = (plen == 0) ? 0u : (plen >= 32 ? ~0u : (~0u << (32 - plen)));
      if (mask == 0) continue;
      for (uint32_t cip : cam_ips) {
        if ((cip & mask) == (nic_ip & mask)) ++hits;
      }
    }
    if (hits <= 0) continue;
    int score = hits * 4;
    if (aa->OperStatus == IfOperStatusUp) score += 20;
    if (aa->IfType == IF_TYPE_ETHERNET_CSMACD) score += 6;
    if (score > best_score) {
      best_score = score;
      best = aa;
    }
  }

  // 若无直接同网段网卡（如经三层路由访问相机），回退查系统最佳出口网卡
  if (!best) {
    DWORD best_idx = 0;
    const IPAddr dst = htonl(cam_ips[0]);
    if (GetBestInterface(dst, &best_idx) == NO_ERROR && best_idx != 0) {
      for (auto* aa = reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buf.data());
           aa != nullptr; aa = aa->Next) {
        if (aa->IfIndex == best_idx && aa->IfType != IF_TYPE_SOFTWARE_LOOPBACK) {
          best = aa;
          break;
        }
      }
    }
  }
  if (!best) return out;

  out.matched = true;
  out.luid    = best->Luid.Value;
  out.name    = wide_to_utf8(best->FriendlyName);
  out.desc    = wide_to_utf8(best->Description);
  out.up      = (best->OperStatus == IfOperStatusUp);

  MIB_IF_ROW2 row{};
  row.InterfaceLuid = best->Luid;
  if (GetIfEntry2(&row) == NO_ERROR) {
    out.up = (row.OperStatus == IfOperStatusUp);
    const uint64_t tx = row.TransmitLinkSpeed;
    const uint64_t rx = row.ReceiveLinkSpeed;
    const bool tx_ok = tx > 0 && tx < 1000000000000ULL;
    const bool rx_ok = rx > 0 && rx < 1000000000000ULL;
    if (tx_ok && rx_ok) {
      out.link_mbps = int64_t(std::min(tx, rx) / 1000000ULL);
    } else if (tx_ok || rx_ok) {
      out.link_mbps = int64_t((tx_ok ? tx : rx) / 1000000ULL);
    } else {
      out.link_mbps = 0;
    }
    out.in_octets = row.InOctets;
    out.in_errors = row.InErrors + row.InDiscards;
  } else {
    const uint64_t tx = best->TransmitLinkSpeed;
    const uint64_t rx = best->ReceiveLinkSpeed;
    const bool tx_ok = tx > 0 && tx < 1000000000000ULL;
    const bool rx_ok = rx > 0 && rx < 1000000000000ULL;
    if (tx_ok && rx_ok) out.link_mbps = int64_t(std::min(tx, rx) / 1000000ULL);
    else if (tx_ok || rx_ok) out.link_mbps = int64_t((tx_ok ? tx : rx) / 1000000ULL);
  }

  if (best->AdapterName && best->AdapterName[0]) {
    probe_usb_nic_speed(best->AdapterName, out);
  }
  return out;
}

#else

NicSnapshot probe_camera_nic(const std::vector<uint32_t>&) {
  return {};
}

#endif

struct AlertItem {
  std::string code;
  std::string level;   // "warn" | "error"
  std::string title;
  std::string detail;
};

}  // namespace

HardwareMonitor::HardwareMonitor(bool live, std::vector<std::string> stream_uris,
                                 double target_fps,
                                 std::function<int64_t()> reconnects_fn)
    : live_(live),
      target_fps_(target_fps > 0 ? target_fps : 30.0),
      reconnects_fn_(std::move(reconnects_fn)),
      start_ms_(now_ms()) {
  for (const auto& u : stream_uris) {
    uint32_t ip = 0;
    if (parse_uri_ipv4(u, ip) &&
        std::find(cam_ips_.begin(), cam_ips_.end(), ip) == cam_ips_.end()) {
      cam_ips_.push_back(ip);
    }
  }
  health_json_ = "{\"live\":" + std::string(live_ ? "true" : "false") +
                 ",\"healthy\":true,\"severity\":\"ok\",\"real_fps\":0.0,\"target_fps\":" +
                 std::to_string(target_fps_) + ",\"alerts\":[]}";
  worker_ = std::thread([this] { loop(); });
}

HardwareMonitor::~HardwareMonitor() {
  stop();
}

void HardwareMonitor::stop() noexcept {
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    stop_ = true;
  }
  stop_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

std::string HardwareMonitor::health_json() const {
  std::lock_guard<std::mutex> lk(snap_mu_);
  return health_json_;
}

std::string HardwareMonitor::compact_status() const {
  std::lock_guard<std::mutex> lk(snap_mu_);
  return compact_status_;
}

void HardwareMonitor::loop() {
  try {
    poll_once(now_ms(), /*first_probe=*/true);
  } catch (...) {
  }
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(stop_mu_);
      if (stop_cv_.wait_for(lk, std::chrono::milliseconds(kPollIntervalMs),
                            [this] { return stop_; })) {
        return;
      }
    }
    try {
      poll_once(now_ms(), /*first_probe=*/false);
    } catch (...) {
    }
  }
}

void HardwareMonitor::poll_once(double now_t, bool first_probe) {
  const int64_t cur_frames = frames_.load(std::memory_order_relaxed);
  const int64_t cur_recon = reconnects_fn_ ? reconnects_fn_() : 0;

  samples_.push_back(Sample{now_t, cur_frames, cur_recon});
  while (samples_.size() > 2 && (now_t - samples_.front().ms) > 305000.0) {
    samples_.pop_front();
  }

  // 滑动窗口实时帧率（取约 10 秒前的采样点做差分，比开机累计均值更能第一时间暴露降速）
  double real_fps = 0.0;
  for (auto it = samples_.rbegin(); it != samples_.rend(); ++it) {
    const double dt_s = (now_t - it->ms) / 1000.0;
    if (dt_s >= 8.0) {
      real_fps = double(cur_frames - it->frames) / dt_s;
      break;
    }
  }
  if (real_fps == 0.0 && samples_.size() >= 2) {
    const double dt_s = (now_t - samples_.front().ms) / 1000.0;
    if (dt_s >= 2.0) real_fps = double(cur_frames - samples_.front().frames) / dt_s;
  }

  // 近 5 分钟相机重连增量
  const int64_t recon_5m =
      samples_.size() >= 2 ? std::max<int64_t>(0, cur_recon - samples_.front().reconnects) : 0;

  // 网卡链路与 USB 总线探测
  const NicSnapshot nic = probe_camera_nic(cam_ips_);
  double rx_mbps = -1.0;
  int64_t rx_err_delta = 0;
  if (nic.matched && nic.up) {
    if (prev_luid_ == nic.luid && prev_nic_ms_ > 0.0 && now_t > prev_nic_ms_) {
      const double dt_s = (now_t - prev_nic_ms_) / 1000.0;
      if (dt_s >= 1.0) {
        if (nic.in_octets >= prev_in_octets_) {
          rx_mbps = double(nic.in_octets - prev_in_octets_) * 8.0 / (dt_s * 1e6);
        }
        if (nic.in_errors >= prev_in_err_) {
          rx_err_delta = int64_t(nic.in_errors - prev_in_err_);
        }
      }
    }
    prev_luid_ = nic.luid;
    prev_nic_ms_ = now_t;
    prev_in_octets_ = nic.in_octets;
    prev_in_err_ = nic.in_errors;
  } else {
    prev_luid_ = 0;
    prev_nic_ms_ = 0.0;
  }

  if (first_probe && live_ && nic.matched) {
    printf("[Hardware] 相机网卡监控就绪: %s (%s) 速率=%lldMbps%s 状态=%s\n",
           nic.name.c_str(), nic.desc.c_str(),
           static_cast<long long>(nic.link_mbps),
           nic.is_usb ? (" 总线=" + nic.usb_speed).c_str() : "",
           nic.up ? "已连接" : "已断开");
    fflush(stdout);
  }

  const double elapsed_s = (now_t - start_ms_) / 1000.0;
  if (live_ && elapsed_s >= 15.0 && cur_frames > 0 && real_fps < target_fps_ * 0.75) {
    ++fps_low_streak_;
  } else {
    fps_low_streak_ = 0;
  }

  const bool link_degraded =
      live_ && nic.matched && nic.up && nic.link_mbps > 0 && nic.link_mbps < kExpectedLinkMbps;
  const bool fps_degraded = live_ && fps_low_streak_ >= 2;
  const bool reconnect_storm = live_ && recon_5m >= 4;

  std::vector<AlertItem> alerts;
  if (live_) {
    if (nic.matched && nic.is_usb && nic.usb_downgraded) {
      alerts.push_back({
          "usb_downgraded",
          "error",
          "USB网口降为" + nic.usb_speed,
          "相机 USB 网卡(" + nic.desc + ")当前识别为 " + nic.usb_speed +
              "（应为 USB 3.0），带宽不足易导致掉帧与断流，请重插或更换主板 USB 3.0 接口"});
    }
    if (nic.matched && !nic.up) {
      alerts.push_back({
          "nic_down",
          "error",
          "相机网口已断开",
          "相机所在网卡(" + nic.name + ")当前处于断开状态，请检查网线、交换机供电或 USB 网卡"});
    } else if (link_degraded) {
      char tbuf[64], dbuf[256];
      snprintf(tbuf, sizeof tbuf, "网口降速 %lldM", static_cast<long long>(nic.link_mbps));
      snprintf(dbuf, sizeof dbuf,
               "相机网卡当前协商速率仅 %lld Mbps（6 路 4K 建议 >= %lld Mbps），请检查千兆网线、水晶头或交换机端口",
               static_cast<long long>(nic.link_mbps),
               static_cast<long long>(kExpectedLinkMbps));
      alerts.push_back({
          "link_degraded",
          nic.link_mbps <= 100 ? "error" : "warn",
          tbuf,
          dbuf});
    }
    if (reconnect_storm) {
      char tbuf[64], dbuf[256];
      snprintf(tbuf, sizeof tbuf, "相机频繁重连(%lld次/5分)", static_cast<long long>(recon_5m));
      snprintf(dbuf, sizeof dbuf,
               "近 5 分钟相机累计断流重连 %lld 次，可能存在 USB 网口降速、网线接触不良或交换机拥塞",
               static_cast<long long>(recon_5m));
      alerts.push_back({
          "reconnect_storm",
          recon_5m >= 10 ? "error" : "warn",
          tbuf,
          dbuf});
    }
    if (fps_degraded) {
      char tbuf[64], dbuf[256];
      snprintf(tbuf, sizeof tbuf, "实时帧率偏低(%.1ffps)", real_fps);
      snprintf(dbuf, sizeof dbuf,
               "当前实时处理帧率仅 %.1f fps（目标 %.1f fps），可能存在网卡带宽瓶颈、相机丢帧或设备负载过高",
               real_fps, target_fps_);
      alerts.push_back({
          "fps_degraded",
          real_fps < target_fps_ * 0.50 ? "error" : "warn",
          tbuf,
          dbuf});
    }
    if (nic.matched && nic.up && rx_err_delta >= 50) {
      char dbuf[224];
      snprintf(dbuf, sizeof dbuf,
               "相机网卡 5 秒内出现 %lld 个接收错包/丢包，请检查网线质量或网卡接口接触",
               static_cast<long long>(rx_err_delta));
      alerts.push_back({"rx_errors", "warn", "网口丢包错包", dbuf});
    }
  }

  std::string severity = "ok";
  for (const auto& a : alerts) {
    if (a.level == "error") { severity = "error"; break; }
    severity = "warn";
  }

  // 告警日志：状态变化立刻记一条，持续告警每 60 秒记一条，恢复时立刻记恢复，便于远端日志排查
  std::string sig;
  for (const auto& a : alerts) {
    if (!sig.empty()) sig += "+";
    sig += a.code;
  }
  if (!alerts.empty()) {
    if (sig != last_alert_sig_ || (now_t - last_alert_log_ms_) >= 60000.0) {
      std::string titles;
      for (size_t i = 0; i < alerts.size(); ++i) {
        if (i) titles += " / ";
        titles += alerts[i].title;
      }
      printf("\n[Hardware] 告警(%s): %s | 网卡=%s link=%lldMbps%s rx=%.1fMbps fps=%.1f/%.1f recon5m=%lld\n",
             severity == "error" ? "ERROR" : "WARN",
             titles.c_str(),
             nic.matched ? nic.desc.c_str() : "unmatched",
             static_cast<long long>(nic.link_mbps),
             nic.is_usb ? (" usb=" + nic.usb_speed).c_str() : "",
             rx_mbps >= 0 ? rx_mbps : 0.0,
             real_fps, target_fps_,
             static_cast<long long>(recon_5m));
      fflush(stdout);
      last_alert_sig_ = sig;
      last_alert_log_ms_ = now_t;
    }
    had_alerts_ = true;
  } else if (had_alerts_) {
    printf("\n[Hardware] 硬件与网络状态已恢复正常: 网卡=%s link=%lldMbps%s rx=%.1fMbps fps=%.1f/%.1f\n",
           nic.matched ? nic.desc.c_str() : "unmatched",
           static_cast<long long>(nic.link_mbps),
           nic.is_usb ? (" usb=" + nic.usb_speed).c_str() : "",
           rx_mbps >= 0 ? rx_mbps : 0.0,
           real_fps, target_fps_);
    fflush(stdout);
    had_alerts_ = false;
    last_alert_sig_.clear();
  }

  // 生成 JSON 快照与 5 分钟心跳紧凑摘要
  std::ostringstream js;
  char head[768];
  snprintf(head, sizeof head,
           "{\"live\":%s,\"healthy\":%s,\"severity\":\"%s\","
           "\"real_fps\":%.2f,\"target_fps\":%.2f,\"fps_degraded\":%s,"
           "\"nic_matched\":%s,\"nic_name\":\"%s\",\"nic_desc\":\"%s\","
           "\"nic_up\":%s,\"link_mbps\":%lld,\"expected_mbps\":%lld,\"link_degraded\":%s,"
           "\"rx_mbps\":%.2f,\"rx_errors_delta\":%lld,"
           "\"is_usb\":%s,\"usb_speed\":\"%s\",\"usb_downgraded\":%s,"
           "\"reconnects_5m\":%lld,\"reconnect_storm\":%s,\"alerts\":[",
           live_ ? "true" : "false",
           alerts.empty() ? "true" : "false",
           severity.c_str(),
           real_fps, target_fps_, fps_degraded ? "true" : "false",
           nic.matched ? "true" : "false",
           json_esc(nic.name).c_str(),
           json_esc(nic.desc).c_str(),
           nic.up ? "true" : "false",
           static_cast<long long>(nic.link_mbps),
           static_cast<long long>(kExpectedLinkMbps),
           link_degraded ? "true" : "false",
           rx_mbps >= 0.0 ? rx_mbps : 0.0,
           static_cast<long long>(rx_err_delta),
           nic.is_usb ? "true" : "false",
           json_esc(nic.usb_speed).c_str(),
           nic.usb_downgraded ? "true" : "false",
           static_cast<long long>(recon_5m),
           reconnect_storm ? "true" : "false");
  js << head;
  for (size_t i = 0; i < alerts.size(); ++i) {
    if (i) js << ',';
    js << "{\"code\":\"" << json_esc(alerts[i].code)
       << "\",\"level\":\"" << json_esc(alerts[i].level)
       << "\",\"title\":\"" << json_esc(alerts[i].title)
       << "\",\"detail\":\"" << json_esc(alerts[i].detail) << "\"}";
  }
  js << "]}";

  char cbuf[192];
  if (nic.matched) {
    snprintf(cbuf, sizeof cbuf, "nic=%lldM%s rx=%.1fM recon5m=%lld%s",
             static_cast<long long>(nic.link_mbps),
             nic.is_usb ? ("(" + nic.usb_speed + ")").c_str() : "",
             rx_mbps >= 0.0 ? rx_mbps : 0.0,
             static_cast<long long>(recon_5m),
             alerts.empty() ? "" : (" hw_alert=" + sig).c_str());
  } else {
    snprintf(cbuf, sizeof cbuf, "recon5m=%lld%s",
             static_cast<long long>(recon_5m),
             alerts.empty() ? "" : (" hw_alert=" + sig).c_str());
  }

  std::lock_guard<std::mutex> lk(snap_mu_);
  health_json_ = js.str();
  compact_status_ = cbuf;
}

}  // namespace swim
