// 单页前端（HTML + CSS + JS）。独立 TU 是为了让 web.cpp 只管协议、这里只管界面。
//
// 切成多段 R"( )" 相邻拼接：MSVC 单个字符串字面量上限 65535 字节，超了是 C2026
// 且只截断不报错。每段不超过 ~8 KB，加内容时照样往里插新段即可。
//
// 与 C++ 侧的契约只有两条：/meta 给的几何与绘制口径（画布尺寸、ppm、骨架边表、
// 网格常数、kpt 门限），/stats 每帧一条 JSON（见 stats.cpp 的 json()）。
// 四个叠加层完全由这里用 <canvas> 重绘，C++ 只推未标注的原始画面。
namespace swim {

extern const char kIndexHtml[];

const char kIndexHtml[] =
R"HTML(<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>泳池实时分析</title><style>
*{box-sizing:border-box;margin:0}
:root{--bg:#0d1117;--fg:#e6edf3;--dim:#8b949e;--line:#30363d;--card:#161b22;--acc:#2f81f7}
body{background:var(--bg);color:var(--fg);font:13px/1.5 "Segoe UI",system-ui,sans-serif;
     height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:12px;padding:8px 14px;border-bottom:1px solid var(--line);
       background:var(--card);flex:none}
header h1{font-size:14px;font-weight:600;letter-spacing:.5px;white-space:nowrap}
.seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{background:none;border:0;color:var(--dim);padding:4px 12px;cursor:pointer;font:inherit}
.seg button.on{background:var(--acc);color:#fff}
.grp{display:flex;align-items:center;gap:8px;padding:2px 10px;border:1px solid var(--line);
     border-radius:6px;white-space:nowrap}
.grp>em{font-style:normal;color:var(--dim);font-size:11px;letter-spacing:1px}
label{display:flex;align-items:center;gap:4px;color:var(--dim);cursor:pointer;user-select:none}
label:has(input:checked){color:var(--fg)}
input[type=checkbox]{accent-color:var(--acc);width:13px;height:13px}
.sp{flex:1}
#hud{color:var(--dim);font-variant-numeric:tabular-nums;white-space:nowrap}
#hud b{color:var(--fg);font-weight:600}
.btn{background:none;border:1px solid var(--line);color:var(--dim);border-radius:6px;
     padding:4px 10px;cursor:pointer;font:inherit}
.btn:hover{color:var(--fg);border-color:var(--acc)}
.btn.rec{border-color:#f85149;color:#ff7b72}
.rec-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#6e7681;margin-right:5px}
.rec-dot.on{background:#f85149;box-shadow:0 0 6px #f85149}
.rec-dot.arm{background:#3fb950}
#rec-box{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--dim);white-space:nowrap}
main{flex:1;display:grid;gap:8px;padding:8px;min-height:0}
main.m0{grid-template-columns:1fr;grid-template-rows:auto 1fr}
main.m1{grid-template-columns:1fr 300px;grid-template-rows:1.5fr 1fr}
main.m2{grid-template-columns:1fr;grid-template-rows:1fr}
main.m0 #fstage,main.m0 #person,main.m0 #rview,main.m1 #rview{display:none}
main.m2 #stage,main.m2 #global,main.m2 #fstage,main.m2 #person{display:none}
#rview{display:grid;grid-template-columns:1fr 320px;gap:8px;min-height:0;height:100%}
#rleft{display:flex;flex-direction:column;gap:8px;min-height:0}
#rstage{flex:1.45;min-height:0}
#rstage video{width:100%;height:100%;object-fit:contain;display:block;background:#000}
#rstage canvas{cursor:crosshair}
#rbar{display:flex;align-items:center;gap:8px;padding:6px 10px;background:var(--card);
      border:1px solid var(--line);border-radius:8px;flex:none;flex-wrap:wrap}
#rbar .btn{padding:3px 9px;font-size:12px}
#rbar .btn.pri{background:var(--acc);border-color:var(--acc);color:#fff}
#rseek{flex:1;min-width:140px;accent-color:var(--acc);cursor:pointer}
#rtime{color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap}
#rrate{background:#0d1117;color:var(--fg);border:1px solid var(--line);border-radius:6px;
       padding:3px 6px;font:12px inherit;cursor:pointer}
#rfstage{flex:1;min-height:0;display:none}
#rfstage.on{display:block}
#rfstage canvas{position:absolute;inset:0;width:100%;height:100%}
#rpanel{display:flex;flex-direction:column;gap:8px;min-height:0}
#rsess-card{flex:1;display:flex;flex-direction:column;min-height:0}
#rinfo-card{flex:1;display:flex;flex-direction:column;min-height:0}
.phead{display:flex;align-items:center;justify-content:space-between;padding-bottom:6px;
       border-bottom:1px solid var(--line);margin-bottom:8px;flex:none}
.phead h2{border:0;padding:0;margin:0}
.plist{flex:1;overflow:auto;display:flex;flex-direction:column;gap:5px;min-height:0}
.sitem{background:#0d1117;border:1px solid var(--line);border-radius:6px;padding:7px 9px;
       cursor:pointer;transition:border-color .15s}
.sitem:hover{border-color:#58a6ff}
.sitem.on{border-color:var(--acc);background:#122036}
.sitem .st{display:flex;justify-content:space-between;align-items:center;font-weight:600;font-size:12px}
.sitem .sm{color:var(--dim);font-size:11px;margin-top:2px;font-variant-numeric:tabular-nums}
.badge{font-size:10px;padding:1px 6px;border-radius:10px;border:1px solid var(--line);color:var(--dim)}
.badge.auto{border-color:#3fb950;color:#56d364}
.badge.man{border-color:#d29922;color:#e3b341}
.swrow{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 7px;
       border:1px solid var(--line);border-radius:5px;background:#0d1117;cursor:pointer;font-size:12px}
.swrow:hover{border-color:#58a6ff}
.swrow.on{border-color:var(--acc);background:#122036}
.swdot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.stage{position:relative;background:#000;border:1px solid var(--line);border-radius:8px;
       overflow:hidden;min-height:0}
.stage img{width:100%;height:100%;object-fit:contain;display:block}
.stage canvas{position:absolute;inset:0;width:100%;height:100%}
#stage canvas{cursor:crosshair}
.tip{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
     color:var(--dim);pointer-events:none;text-align:center;padding:20px}
.tag{position:absolute;left:8px;top:6px;color:var(--dim);font-size:11px;letter-spacing:1px;
     pointer-events:none;text-shadow:0 1px 3px #000}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;
       overflow:auto;min-height:0}
.panel h2{font-size:11px;color:var(--dim);letter-spacing:1.5px;font-weight:600;
          padding-bottom:6px;border-bottom:1px solid var(--line);margin-bottom:8px}
.panel h2.sub{margin-top:12px}
.kv{display:grid;grid-template-columns:1fr auto;gap:2px 8px;font-variant-numeric:tabular-nums}
.kv span{color:var(--dim)}
.kv b{font-weight:600}
.big{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px}
.big div{background:#0d1117;border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.big i{display:block;color:var(--dim);font-style:normal;font-size:11px}
.big b{font-size:19px;font-variant-numeric:tabular-nums}
.big b u{font-size:11px;color:var(--dim);margin-left:2px;text-decoration:none}
.lanes{margin-top:10px;display:grid;gap:3px}
.lane{display:grid;grid-template-columns:34px 1fr 20px;align-items:center;gap:6px;
      color:var(--dim);font-size:11px}
.lane u{height:7px;border-radius:4px;background:#21262d;display:block;text-decoration:none}
.lane u>i{display:block;height:100%;border-radius:4px;background:var(--acc)}
.lane b{color:var(--fg);text-align:right;font-variant-numeric:tabular-nums}
/* 纯全景布局：概览横过来放顶上。画布是 5002x2102 的扁形，右侧栏会白白吃掉宽度，
   而上方那点高度画布本来也用不满。m1 下仍是右侧栏（那时高度才是紧的）。*/
main.m0 #global{order:-1;display:flex;align-items:center;gap:16px;padding:6px 12px;
                overflow:hidden}
main.m0 #global h2{border:0;padding:0;margin:0;flex:none}
main.m0 .big{margin:0;grid-template-columns:repeat(4,minmax(92px,1fr));flex:none}
main.m0 .kv{grid-template-columns:auto auto}
main.m0 .lanes{margin:0;grid-template-columns:repeat(8,1fr);flex:1;min-width:0}
main.m0 .lane{grid-template-columns:24px 1fr 14px;gap:4px}
main.m0 .sub{display:none}
#pid{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;
     vertical-align:-1px;background:#444}
.off{color:#f85149}
#page-superseded{position:fixed;inset:0;z-index:10000;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:16px;background:rgba(13,17,23,.94);
  color:var(--fg);font-size:16px;text-align:center;padding:24px}
#page-superseded button{background:var(--acc);color:#fff;border:0;border-radius:6px;
  padding:8px 20px;font:14px/1.4 inherit;cursor:pointer}
#page-superseded button:hover{filter:brightness(1.12)}
</style></head><body>
<header>
  <h1>泳池实时分析</h1>
  <div class="seg" id="modes">
    <button data-m="0" class="on">全景</button><button data-m="1">全景 + 个人</button><button data-m="2">回放</button>
  </div>
  <span class="grp"><em>全景</em>
    <label><input type="checkbox" data-g="c" data-k="kpts" checked>关键点</label>
    <label><input type="checkbox" data-g="c" data-k="det">检测</label>
    <label><input type="checkbox" data-g="c" data-k="info" checked>分析</label>
    <label><input type="checkbox" data-g="c" data-k="grid" checked>网格</label></span>
  <span class="grp" id="fgrp"><em>跟随</em>
    <label><input type="checkbox" data-g="f" data-k="kpts">关键点</label>
    <label><input type="checkbox" data-g="f" data-k="det">检测</label>
    <label><input type="checkbox" data-g="f" data-k="info" checked>分析</label>
    <label><input type="checkbox" data-g="f" data-k="grid" checked>网格</label>
    <label title="没在跟谁时立刻跟上近期均速最快的人（与概览同一口径）；正在跟的人离场约 1.5 秒后换人">
      <input type="checkbox" data-g="f" data-k="auto" checked>自动接管</label></span>
  <span class="sp"></span>
  <span id="rec-box">
    <span id="rec-txt"><i class="rec-dot" id="rec-dot"></i>待机</span>
    <label title="现场达到触发人数时自动录制并保存对齐分析"><input type="checkbox" id="rec-auto">自动录</label>
    <button class="btn" id="rec-btn">开始录制</button>
  </span>
  <span id="hud">连接中…</span>
  <button class="btn" id="upd" style="display:none">软件更新</button>
  <button class="btn" id="fs">全屏</button>
</header>
<main id="app" class="m0">
  <section class="stage" id="stage">
    <img id="cv" alt=""><canvas id="co"></canvas><span class="tag">CANVAS</span>
  </section>
  <aside class="panel" id="global"></aside>
  <section class="stage" id="fstage">
    <img id="fv" alt=""><canvas id="fo"></canvas><span class="tag">FOLLOW</span>
    <div class="tip" id="ftip">在全景画面中点击一名运动员即可跟随</div>
  </section>
  <aside class="panel" id="person"></aside>
  <section id="rview">
    <div id="rleft">
      <div class="stage" id="rstage">
        <video id="rv" playsinline preload="metadata"></video>
        <canvas id="ro"></canvas>
        <span class="tag">PLAYBACK</span>
        <div class="tip" id="rtip">从右侧选择一段已录制的视频即可回放（支持倍速、逐帧与点击运动员放大跟随）</div>
      </div>
      <div id="rbar">
        <button class="btn pri" id="rplay">播放</button>
        <button class="btn" id="rback5">-5s</button>
        <button class="btn" id="rprev">-1帧</button>
        <button class="btn" id="rnext">+1帧</button>
        <button class="btn" id="rfwd5">+5s</button>
        <input type="range" id="rseek" min="0" max="1000" value="0" step="1">
        <span id="rtime">0:00.0 / 0:00.0 · 帧 0/0</span>
        <select id="rrate" title="播放倍速">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="1" selected>1.0x</option>
          <option value="1.5">1.5x</option>
          <option value="2">2.0x</option>
        </select>
        <button class="btn" id="rprev-seg" style="display:none">上一段</button>
        <button class="btn" id="rnext-seg" style="display:none">下一段</button>
        <button class="btn" id="rclr" style="display:none">关闭跟随</button>
      </div>
      <div class="stage" id="rfstage">
        <canvas id="rfv"></canvas>
        <canvas id="rfo"></canvas>
        <span class="tag">FOLLOW · 原分辨率近景</span>
      </div>
    </div>
    <aside id="rpanel">
      <div class="panel" id="rsess-card">
        <div class="phead"><h2>录像场次</h2><button class="btn" id="rrefresh">刷新</button></div>
        <div class="plist" id="rsess-list"><div style="color:var(--dim);font-size:12px">加载中…</div></div>
      </div>
      <div class="panel" id="rinfo-card">
        <div class="phead"><h2>回放分析</h2><span id="rstat-tag" style="color:var(--dim);font-size:11px">未选场次</span></div>
        <div class="plist" id="rinfo-body"><div style="color:var(--dim);font-size:12px">在回放画面点击任意运动员，可展开 5K 原分辨率近景跟随</div></div>
      </div>
    </aside>
  </section>
</main>
<script>
)HTML"
R"JS('use strict';
const $ = s => document.querySelector(s);
const app = $('#app'), hud = $('#hud');
const co = $('#co'), fo = $('#fo'), cv = $('#cv'), fv = $('#fv');
let meta = null, S = null, sel = -1, mode = 0;
let selPendingUntil = 0, lastPanelAt = 0, panelDirty = true;

// 两组叠加层开关：全景一组、跟随一组（同名不同默认值，见 header 里的 checked）。
// 绘制函数只收其中一组，于是「画哪个视图」与「开了什么」彻底解耦。
// det（检测框）与 info（文本标签）刻意分开：跟随视图要读数字但不要框挡住手臂。
// f.auto 不是叠加层，只是搭同一个收集器（省一套 DOM 绑定），绘制侧不看它。
const SW = {c: {}, f: {}};
for (const el of document.querySelectorAll('header input[type=checkbox][data-g]')) {
  const g = el.dataset.g, k = el.dataset.k;
  SW[g][k] = el.checked;
  el.onchange = () => { SW[g][k] = el.checked; dirty = true; if (mode === 2 && typeof rDraw === 'function') rDraw(false); };
}

// track 配色：与 C++ 的 id_rgb 同一个式子（Knuth 乘法散列）。
// 必须用 Math.imul —— 普通乘法在 id*2654435761 时已超出 2^53，低位会被舍掉。
const idColor = id => {
  const h = Math.imul(id, 2654435761) >>> 0;
  return `rgb(${h & 255},${h >> 8 & 255},${h >> 16 & 255})`;
};
const num = (v, d = 2) => (v === null || v === undefined || !isFinite(v)) ? '—' : v.toFixed(d);

// 显示编号：界面一律「x 道 y 号」，道内号由服务端按占位分配（见 stats.cpp 的
// take_slot）。原始 track id 是选人、跟随、统计的唯一键 —— 它全程不变，而显示号会
// 随换道重排，拿它当键就会串；id 刻意不出现在界面上。
// 没有号只有两种情形：人在池岸（不属于任何泳道），或号已随离场回收 —— 后者只可能
// 出现在「跟随一个早已离场的人」这一档，故 alt 由调用方给。
const ptag = (ln, sl, alt = '池岸') => sl ? `${ln} 道 ${sl} 号` : alt;
/// 按原始 id 取本帧的显示号（概览的「最快」用，那人必然在场）。
const idtag = id => {
  const p = S.p.find(q => q.id === id);
  return p ? ptag(p.ln, p.sl) : '—';
};

// ── 画面区计算：<img object-fit:contain> 的实际显示矩形 ────────────────────
// 叠加层与画面必须共用同一个 letterbox，否则骨架整体偏移。
function fitRect(box, aw, ah) {
  const s = Math.min(box.clientWidth / aw, box.clientHeight / ah);
  const w = aw * s, h = ah * s;
  return {x: (box.clientWidth - w) / 2, y: (box.clientHeight - h) / 2, s};
}
function prep(cvs, box) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(box.clientWidth * dpr), h = Math.round(box.clientHeight * dpr);
  if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
  const g = cvs.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, box.clientWidth, box.clientHeight);
  return g;
}

// ── 米制标尺 ──────────────────────────────────────────────────────────────
// 口径全部来自 /meta，与 C++ 的 draw_grid 一致：横线即分道绳（pitch 2.5 m，8 条），
// 纵向零点在池端。lane>0 时只画那一道并沿道标米数（跟随视图），否则画全池。
// vx/vw 是可视范围（画布像素），画布坐标乘 s 即屏幕坐标。
//
// 跟随视图换配色与字号：水面本身偏青蓝，青色标注混在里面读不出来，所以改用
// 互补的橙黄并放大 —— 那一格是给人逐帧看泳姿的，米数要能一眼读到。
const LINE = 'rgba(0,220,220,.8)', HOT = '#ffb300', DIM = 'rgba(160,175,185,.22)';
function drawGrid(g, s, vx, vw, lane) {
  const G = meta.grid, m = meta.ppm;
  const tick = (lane ? 1 : G.pitch / G.subdiv) * m;   // 刻度间距（画布像素）
  if (tick * s < 3) return;                           // 太密就整体不画
  const k0 = Math.max(0, Math.floor(vx / tick)), k1 = Math.ceil((vx + vw) / tick);
  const r0 = lane ? lane - 1 : 0, r1 = lane ? lane : G.lanes;
  const yt = (G.margin + r0 * G.pitch) * m * s, yb = (G.margin + r1 * G.pitch) * m * s;
  const col = lane ? HOT : LINE, lw = lane ? 1.6 : 1;
  g.font = lane ? '700 19px system-ui' : '11px system-ui';
  g.textBaseline = 'top';
  g.lineJoin = 'round';
  // 文字一律「黑描边 + 亮填充」：压在泳道线或白色水花上都还读得清
  const label = (t, x, y) => {
    g.lineWidth = lane ? 4.5 : 3;
    g.strokeStyle = 'rgba(0,0,0,.8)';
    g.strokeText(t, x, y);
    g.fillStyle = col;
    g.fillText(t, x, y);
  };
  for (let r = r0; r <= r1; r++) {                    // 分道绳
    const y = Math.round((G.margin + r * G.pitch) * m * s) + .5;
    g.lineWidth = lw;
    g.strokeStyle = col;
    g.beginPath(); g.moveTo(vx * s, y); g.lineTo((vx + vw) * s, y); g.stroke();
  }
  for (let k = k0; k <= k1; k++) {                    // 纵向刻度，每 5 格标米数
    const major = k % 5 === 0;
    if (!major && tick * s < 6) continue;
    const x = Math.round(k * tick * s) + .5;
    g.lineWidth = lw;
    g.strokeStyle = major ? col : DIM;
    g.beginPath(); g.moveTo(x, yt); g.lineTo(x, yb); g.stroke();
    if (major && k) label(k * tick / m + ' m', x + 4, yt + 3);
  }
  if (lane) label(lane + ' 道', vx * s + 6, yb - 27);
}
)JS"
R"JS(
// ── 一个人的框 / 标签 / 骨架 ───────────────────────────────────────────────
// 骨架分色：手臂最亮（划水动作的主体），躯干次之，腿与面部压暗，
// 于是一眼看到的是划手而不是一团绿线。分类按关键点语义（COCO17）而非边序号，
// 换骨架表也不会错配。
const limbColor = (a, b) => {
  const hi = Math.max(a, b);
  return (a > 6 && a < 11) || (b > 6 && b < 11) ? '#ffd23f'
       : hi > 12 ? '#4fc3f7'
       : hi < 5  ? 'rgba(255,255,255,.5)'
       : '#7bed9f';
};

/// V = {s, tx, ty, thick, sw, fix?, solo?}：s 缩放、tx/ty 画布→屏幕平移、
/// thick 线宽、sw 该视图的开关组。fix 给出时标签钉死在这个画布坐标（跟随视图只画
/// 一个人，钉住远比跟着 bbox 上下抖好读）；不给则贴在框的上沿 —— 全景同一条道可能
/// 两人并列，标签必须各自跟着自己的框走。solo = 本视图只画选中者，于是不必再把他
/// 从别人里挑出来（见下面的 hl）。
function drawPerson(g, p, V) {
  const s = V.s, th = V.thick, sw = V.sw;
  const X = x => V.tx + x * s, Y = y => V.ty + y * s;
  const curSel = V.sel !== undefined ? V.sel : sel;
  const col = idColor(p.id), on = p.id === curSel;
  // 高亮 = 「他是选中的那个，且画面里还有别人」。全景默认不画检测框，所以认人全靠
  // 骨架本身：给它加一圈白光环并加粗（白色与框/标签的选中色同源，是同一套语言）。
  const hl = on && !V.solo;
  const bx = X(p.b[0]), by = Y(p.b[1]);
  g.lineJoin = g.lineCap = 'round';
  if (sw.det) {
    g.beginPath();
    g.roundRect(bx, by, (p.b[2] - p.b[0]) * s, (p.b[3] - p.b[1]) * s, 4);
    g.strokeStyle = 'rgba(0,0,0,.5)';  g.lineWidth = th + 2; g.stroke();  // 暗描边
    g.strokeStyle = on ? '#fff' : col; g.lineWidth = th + (on ? 1.2 : 0); g.stroke();
  }
  if (sw.info) {
    // 半透明胶囊 + 色点：比纯色块压画面轻，水面上也读得清
    const txt = `${ptag(p.ln, p.sl)} · ${p.s} 划`
              + (p.v === null ? '' : ` · ${p.v.toFixed(2)} m/s`);
    const fh = V.fix ? 19 : Math.max(11, Math.min(16, 13 * Math.max(s * 3, .8)));
    g.font = `600 ${fh}px system-ui`;
    const ph = fh + 7, pw = g.measureText(txt).width + ph + 8;
    const lx = V.fix ? X(V.fix[0]) + 6 : bx;
    const ly = V.fix ? Y(V.fix[1]) + 6 : Math.max(by - ph - 3, 0);
    g.beginPath();
    g.roundRect(lx, ly, pw, ph, ph / 2);
    g.fillStyle = 'rgba(13,17,23,.8)'; g.fill();
    g.strokeStyle = on ? '#fff' : col; g.lineWidth = 1; g.stroke();
    g.beginPath();
    g.arc(lx + ph / 2, ly + ph / 2, fh * .28, 0, 6.2832);
    g.fillStyle = col; g.fill();
    g.fillStyle = '#fff';
    g.textBaseline = 'middle';
    g.fillText(txt, lx + ph - 1, ly + ph / 2 + .5);
  }
  if (!sw.kpts) return;
  const K = p.k, thr = meta.kpt_thr;
  // 按颜色归拢成几条 Path2D，再「暗底 + 亮线」各描一遍：描两遍的成本远小于
  // 逐边 beginPath，而暗底让亮线在白色水花上也不糊。
  const paths = {};
  for (const [a, b] of meta.skel) {
    if (K[a * 3 + 2] < thr || K[b * 3 + 2] < thr) continue;
    const c = limbColor(a, b);
    const q = paths[c] || (paths[c] = new Path2D());
    q.moveTo(X(K[a * 3]), Y(K[a * 3 + 1]));
    q.lineTo(X(K[b * 3]), Y(K[b * 3 + 1]));
  }
  // 逐色描边：暗底压住白色水花 →（选中时）白光环 → 彩色本体。全景默认不画检测框，
  // 光环 + 加粗就是「锁定的是他」的唯一信号，白色与框/标签的选中色同源。
  // 光环比暗底细一点，于是暗底仍在最外圈，亮线压在水花上也不糊。
  const lw = th + (hl ? 1 : 0);
  for (const c in paths) {
    g.strokeStyle = 'rgba(0,0,0,.45)'; g.lineWidth = lw + 2.2; g.stroke(paths[c]);
    if (hl) { g.strokeStyle = '#fff';  g.lineWidth = lw + 1.5; g.stroke(paths[c]); }
    g.strokeStyle = c;                 g.lineWidth = lw;       g.stroke(paths[c]);
  }
  const r = Math.max(1.6, lw * 1.3);
  for (let i = 0; i < meta.nk; i++) {
    if (K[i * 3 + 2] < thr) continue;
    const wrist = i === 9 || i === 10;                // 手腕点大一号：划水看的就是它
    g.beginPath();
    g.arc(X(K[i * 3]), Y(K[i * 3 + 1]), r * (wrist ? 1.7 : 1), 0, 6.2832);
    g.fillStyle = wrist ? '#ffd23f' : '#fff';
    g.fill();
    // 选中者的点加一圈暗边：点被加粗的亮线包着容易糊成一团，描边把它们分回来
    if (hl) { g.strokeStyle = 'rgba(13,17,23,.8)'; g.lineWidth = 1; g.stroke(); }
  }
}
)JS"
R"JS(
// ── 每帧重绘（rAF 驱动，与 SSE 的到达节奏解耦）────────────────────────────
let dirty = true;
function render() {
  requestAnimationFrame(render);
  if (!meta || !S || !dirty) return;
  dirty = false;

  const box = $('#stage'), r = fitRect(box, meta.w, meta.h), g = prep(co, box);
  g.save();
  g.translate(r.x, r.y);
  if (SW.c.grid) drawGrid(g, r.s, 0, meta.w, 0);
  const V = {s: r.s, tx: 0, ty: 0, thick: 1.4, sw: SW.c};
  // 选中者排到最后画：全景里人会重叠，被压在别人骨架下面的高亮就白加了。
  // 十几人的浅拷贝 + 排序在每帧预算里可忽略，比另起一个「先别人后他」的双循环短。
  for (const p of [...S.p].sort((a, b) => (a.id === sel) - (b.id === sel))) {
    g.globalAlpha = p.g ? .55 : 1;             // ghost 占位框画淡一点（web 侧才区分）
    drawPerson(g, p, V);
  }
  g.globalAlpha = 1;
  g.restore();

  const followId = S.sel ? S.sel.id : -1;
  if (mode === 1) {
    autoFollow();
    const fbox = $('#fstage'), rc = S.sel && S.sel.rect;
    // 提示层按「有没有跟随矩形」显示，而不是按有没有选人 —— 选中的人离场后
    // 跟随流停在最后一帧，不给提示的话看起来像画面卡住了。自动接管开着时不说
    // 「点一名运动员」（它自己会挑），而是照实说在等什么：清场、还是刚入场的人
    // 还没观察满 3 秒（服务端的排名门限，见 stats.cpp 的 kRecentMinSec）。
    $('#ftip').style.display = rc ? 'none' : '';
    // 离场者的号取自 S.sel（服务端保留他最后的道与号），不查 S.p —— 他已经不在里面。
    const who = S.sel ? ptag(S.sel.lane, S.sel.slot, '跟随目标') + '已离场，' : '';
    $('#ftip').textContent = !SW.f.auto
      ? (who ? who + '等待重新出现' : '在全景画面中点击一名运动员即可跟随')
      : who + (S.all.hotid >= 0 ? '正在接管近期最快的人'
             : S.all.now > 0    ? '正在挑选跟随目标…'
                                : '全场暂无人在场，有人入场即自动跟随');
    const fg = prep(fo, fbox);
    if (rc) {
      const fr = fitRect(fbox, rc[2], rc[3]);
      fg.save();
      fg.translate(fr.x - rc[0] * fr.s, fr.y - rc[1] * fr.s);
      if (SW.f.grid) drawGrid(fg, fr.s, rc[0], rc[2], S.sel.lane);
      // solo：这个视图只画他一个，不必再把他从别人里高亮出来（见 drawPerson 的 hl）
      const FV = {s: fr.s, tx: 0, ty: 0, thick: 2.2, sw: SW.f,
                  fix: [rc[0], rc[1]], solo: 1};
      for (const p of S.p)
        if (p.id === followId) drawPerson(fg, p, FV);
      fg.restore();
    }
  }
  const now = performance.now();
  if (panelDirty || now - lastPanelAt >= 200) {
    paintPanels();
    lastPanelAt = now;
    panelDirty = false;
  }
}

// ── 自动接管：让跟随视图在「有人可跟」时永不空着 ──────────────────────────
// 三种入场都走同一段：进入本模式时还没选人、被跟的人离场、清场后又有人下水。
// 差别只在宽限 —— 已经在跟的人丢了要等 AUTO_GRACE_SEC（短暂丢检很常见，服务端
// 会用 ghost 顶几帧，一丢就跳会让画面乱蹦）；而「本来就没在跟谁」没有可丢的东西，
// 立刻接管。全场无人时 hotid 为 -1，什么都不做、也不清计时：等到有人入场并观察
// 满 3 秒，那时 S.t - lostAt 早已超过宽限，于是自动接管，正是清场后想要的行为。
// 计时用 S.t（服务端的流内秒数）而不是墙钟：暂停或掉帧时两者会分叉。
// 判据是概览里那个「近 N 秒最快」（all.hotid，服务端算的均速）—— 前端只有逐帧
// 瞬时速度，自己反推不出来，而瞬时会每帧换人。
// 副作用：开着它就点不成「谁都不跟」（点空水面会立刻被接管回来），要空着就取消勾选。
const AUTO_GRACE_SEC = 1.5;
let lostAt = -1;                               // <0 = 未在计时（S.t 可能正好是 0）
function autoFollow() {
  if (!SW.f.auto || (S.sel && S.sel.rect)) { lostAt = -1; return; }
  if (sel >= 0 && lostAt < 0) { lostAt = S.t; return; }  // 目标刚丢：宽限从此刻起算
  const hot = S.all.hotid;                               // 全场无人在场时为 -1
  if (hot < 0 || hot === sel) return;                    // 无人可跟 / 已经在跟他
  if (sel < 0 || S.t - lostAt >= AUTO_GRACE_SEC) select(hot);
}

// ── 统计面板 ──────────────────────────────────────────────────────────────
// 口径刻意只报「此刻在场者」的均值：逐帧人数之和、累计 track 数、全场里程合计
// 这类量会被 ID 切换灌水，对教练没有意义。
const row = (k, v) => `<span>${k}</span><b>${v}</b>`;
const cell = (k, v, u) => `<div><i>${k}</i><b>${v}${u ? `<u>${u}</u>` : ''}</b></div>`;
function paintPanels() {
  const a = S.all;
  hud.innerHTML = `帧 <b>${S.i}</b> · <b>${num(S.fps, 1)}</b> fps · ` +
                  `${Math.floor(S.t / 60)}:${String(Math.floor(S.t % 60)).padStart(2, '0')}`;
  $('#global').innerHTML =
    `<h2>全场概览</h2><div class="big">
       ${cell('在场人数', a.now)}
       ${cell('平均速度', num(a.vavg), 'm/s')}
       ${cell('平均划频', num(a.spm, 1), 'spm')}
       ${cell('每划距离', num(a.dps), 'm')}
     </div>
     <div class="kv">
       ${row(`近 ${a.hotsec} 秒最快`,
             (a.hotid >= 0 ? idtag(a.hotid) + ' · ' : '') + num(a.hotv) + ' m/s')}
       ${row('画布', meta.w + ' x ' + meta.h + ' px')}
       ${row('标定', meta.ppm + ' px/m · ' + meta.grid.lanes + ' 道')}
     </div>
     <div class="lanes"><h2 class="sub">分道占用</h2>` +
    a.lanes.map((n, i) => `<div class="lane"><span>${i + 1} 道</span>
       <u><i style="width:${Math.min(100, n * 25)}%"></i></u><b>${n}</b></div>`).join('') +
    '</div>';

  if (mode !== 1) return;
  const s = S.sel;
  // 色点仍按原始 id 取（与全景里他的框同色，换道也不变），但标题只写显示号。
  // 标题已含道号，所以不再单列「所在泳道」那一行。
  $('#person').innerHTML = !s
    ? '<h2>个人统计</h2><div class="kv"><span>未选中运动员</span><b></b></div>'
    : `<h2><i id="pid" style="background:${idColor(s.id)}"></i>${ptag(s.lane, s.slot, '跟随目标')}
         ${s.rect ? '' : '<span class="off">（已离场）</span>'}</h2>
       <div class="big">
         ${cell('划水次数', s.strokes)}
         ${cell('当前速度', num(s.v), 'm/s')}
         ${cell('平均速度', num(s.vavg), 'm/s')}
         ${cell('划频', num(s.spm, 1), 'spm')}
       </div>
       <div class="kv">
         ${row('在场时长', num(s.sec, 1) + ' s')}
         ${row('累计里程', num(s.dist, 1) + ' m')}
         ${row('峰值速度', num(s.vmax) + ' m/s')}
         ${row('每划距离', num(s.dps) + ' m')}
         ${row('划水指数', num(s.si))}
       </div>`;
}
)JS"
R"JS(
// ── 交互 ──────────────────────────────────────────────────────────────────
function setMode(m) {
  const prev = mode;
  mode = m;
  app.className = 'm' + m;
  $('#fgrp').style.display = m === 0 ? 'none' : '';
  for (const b of $('#modes').children) b.classList.toggle('on', +b.dataset.m === m);
  if (m === 2) {
    // 进入回放时暂停实时 MJPEG 推流，省下后端编码带宽；后台分析、录制与上传不受影响
    cv.onerror = null; cv.removeAttribute('src');
    fv.onerror = null; fv.removeAttribute('src');
    if (typeof rOnEnter === 'function') rOnEnter();
  } else {
    if (prev === 2 && typeof rOnLeave === 'function') rOnLeave();
    if (meta && !cv.getAttribute('src')) stream(cv, 'canvas.mjpg');
    // 跟随流只在模式 1 下拉：没人看时 C++ 侧连裁切与编码都跳过。
    // 停流用 removeAttribute 而不是 src=''：后者会被解析成页面 URL，既触发一次
    // onerror（重连逻辑会把流拉回来），又让 <img> 去下载整张 HTML。
    if (m === 1) stream(fv, 'follow.mjpg');
    else { fv.onerror = null; fv.removeAttribute('src'); }
  }
  panelDirty = true;
  dirty = true;
}
$('#modes').onclick = e => { if (e.target.dataset.m) setMode(+e.target.dataset.m); };
$('#fs').onclick = () => document.fullscreenElement ? document.exitFullscreen()
                                                    : document.documentElement.requestFullscreen();
addEventListener('resize', () => { dirty = true; if (mode === 2 && typeof rDraw === 'function') rDraw(false); });

/// 点击选人：命中框内则选中（重叠时取面积最小的那个，通常是想点的人）。
co.onclick = e => {
  if (!meta || !S) return;
  const box = $('#stage'), r = fitRect(box, meta.w, meta.h), b = box.getBoundingClientRect();
  const x = (e.clientX - b.left - r.x) / r.s, y = (e.clientY - b.top - r.y) / r.s;
  let hit = -1, best = Infinity;
  for (const p of S.p) {
    if (x < p.b[0] || x > p.b[2] || y < p.b[1] || y > p.b[3]) continue;
    const area = (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]);
    if (area < best) { best = area; hit = p.id; }
  }
  select(hit);
};
function select(id) {
  sel = id;
  selPendingUntil = performance.now() + 500;
  lostAt = -1;                                 // 手工点人即重置自动接管的宽限计时
  apiFetch('select?id=' + id).catch(() => {});
  if (id >= 0 && mode !== 1) setMode(1);
  panelDirty = true;
  dirty = true;
}

// ── 单页面独占认领（仿 lidar_projects single_page）──────────────────────────
const PAGE_ID = (globalThis.crypto && crypto.randomUUID)
  ? crypto.randomUUID()
  : (Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10) + '-' + Math.random().toString(36).slice(2, 10));
let superseded = false, es = null, pollTimer = null, checkingLease = false;
let bc = typeof BroadcastChannel === 'function' ? new BroadcastChannel('swim-dashboard-page') : null;

function withPage(url) {
  return url + (url.includes('?') ? '&' : '?') + 'swim_page=' + encodeURIComponent(PAGE_ID);
}
function enterSuperseded() {
  if (superseded) return;
  superseded = true;
  if (es) { es.close(); es = null; }
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  if (bc) { bc.close(); bc = null; }
  cv.onerror = null; cv.removeAttribute('src');
  fv.onerror = null; fv.removeAttribute('src');
  if (typeof rStopAll === 'function') rStopAll();
  hud.textContent = '已由其他页面接管';
  const cover = document.createElement('div');
  cover.id = 'page-superseded';
  cover.innerHTML = '<div>泳池看板已在另一个页面打开，同一时间只允许一个页面连接。</div>' +
                    '<button type="button">在此页面继续</button>';
  cover.querySelector('button').onclick = () => {
    fetch(withPage('api/page/claim'), {method: 'POST', cache: 'no-store'})
      .catch(() => {})
      .finally(() => location.reload());
  };
  document.body.appendChild(cover);
}
async function apiFetch(url, init) {
  if (superseded) throw new Error('page_superseded');
  const opts = Object.assign({cache: 'no-store'}, init || {});
  const resp = await fetch(withPage(url), opts);
  if (resp.status === 409) {
    const body = await resp.clone().json().catch(() => null);
    if (body && body.error === 'page_superseded') {
      enterSuperseded();
      throw new Error('page_superseded');
    }
  }
  return resp;
}
async function checkPageLease() {
  if (superseded || checkingLease) return;
  checkingLease = true;
  try { await apiFetch('api/page/status'); }
  catch {}
  finally { checkingLease = false; }
}
async function claimPage() {
  try {
    await fetch(withPage('api/page/claim'), {method: 'POST', cache: 'no-store'});
  } catch {}
  if (bc) {
    bc.onmessage = () => checkPageLease();
    bc.postMessage({page: PAGE_ID});
  }
}
addEventListener('pageshow', e => { if (e.persisted) location.reload(); });

// ── 录制与软件更新控制 ────────────────────────────────────────────────────
let recState = null, lastCompletedRec = -1;
function paintRec(r) {
  recState = r;
  if (r && typeof r.completed === 'number') {
    if (lastCompletedRec >= 0 && r.completed > lastCompletedRec && mode === 2 && typeof rLoadSessions === 'function') {
      rLoadSessions(false);
    }
    lastCompletedRec = r.completed;
  }
  if (!r || r.state === 'disabled') { $('#rec-box').style.display = 'none'; return; }
  $('#rec-box').style.display = '';
  const dot = $('#rec-dot'), txt = $('#rec-txt'), btn = $('#rec-btn');
  $('#rec-auto').checked = !!r.auto;
  if (r.recording) {
    dot.className = 'rec-dot on';
    const sec = (r.run_duration_sec > 0 ? r.run_duration_sec : r.duration_sec) || 0;
    const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    const seg = r.segment_index > 1 ? `第${r.segment_index}段 ` : '';
    const tail = r.grace_remaining >= 0 ? ` · 容错 ${Math.ceil(r.grace_remaining)}s` : '';
    txt.innerHTML = `<i class="rec-dot on" id="rec-dot"></i>录制中 ${seg}${m}:${String(s).padStart(2,'0')}${tail}`;
    btn.textContent = '停止录制';
    btn.classList.add('rec');
  } else if (r.auto) {
    dot.className = 'rec-dot arm';
    txt.innerHTML = `<i class="rec-dot arm" id="rec-dot"></i>自动待命(${r.n_real}/${r.min_persons}人 · 已录${r.completed})`;
    btn.textContent = '立即录制';
    btn.classList.remove('rec');
  } else {
    dot.className = 'rec-dot';
    txt.innerHTML = `<i class="rec-dot" id="rec-dot"></i>未开启(已录${r.completed})`;
    btn.textContent = '开始录制';
    btn.classList.remove('rec');
  }
}
function pollRec() {
  if (superseded) return;
  apiFetch('api/record').then(r => r.json()).then(paintRec).catch(() => {});
}
$('#rec-auto').onchange = e => {
  apiFetch('api/record/auto?on=' + (e.target.checked ? '1' : '0'), {method: 'POST'})
    .then(r => r.json()).then(paintRec).catch(() => {});
};
$('#rec-btn').onclick = () => {
  const url = recState && recState.recording ? 'api/record/stop' : 'api/record/start';
  apiFetch(url, {method: 'POST'}).then(r => r.json()).then(paintRec).catch(() => {});
};
let updBusy = false;
$('#upd').onclick = () => {
  if (updBusy) return;
  updBusy = true;
  const btn = $('#upd'), orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = '正在打开更新…';
  apiFetch('api/update/open', {method: 'POST'})
    .then(r => r.json())
    .then(res => {
      btn.textContent = (res && res.launched) ? '已打开更新窗口' : '打开更新失败';
    })
    .catch(() => { btn.textContent = '打开更新失败'; })
    .finally(() => {
      setTimeout(() => { btn.textContent = orig; btn.disabled = false; updBusy = false; }, 2500);
    });
};

// ── 连接 ──────────────────────────────────────────────────────────────────
// MJPEG 断了（服务退出、网络抖动）就退避重连；被其他页面接管后彻底停止重连。
function stream(img, url) {
  if (superseded) return;
  img.onerror = () => setTimeout(() => {
    if (!superseded && img.getAttribute('src')) img.src = withPage(url + '?t=' + Date.now());
  }, 1500);
  img.src = withPage(url + '?t=' + Date.now());
}
setMode(0);
claimPage().then(() => {
  apiFetch('api/update/status').then(r => r.json()).then(u => {
    if (u && u.supported) $('#upd').style.display = '';
  }).catch(() => {});
  pollRec();
  pollTimer = setInterval(pollRec, 1000);
  return apiFetch('meta').then(r => r.json());
}).then(m => {
  if (superseded) return;
  meta = m;
  document.title = `泳池实时分析 ${m.w}x${m.h}`;
  stream(cv, 'canvas.mjpg');
  es = new EventSource(withPage('stats'));
  es.onmessage = e => {
    S = JSON.parse(e.data);
    // 与服务端跟随目标保持一致（刷新页面时，否则叠加层与 follow.mjpg 失配）
    const srvSel = S.sel ? S.sel.id : -1;
    if (srvSel === sel) {
      selPendingUntil = 0;
    } else if (performance.now() >= selPendingUntil) {
      sel = srvSel;
      lostAt = -1;
      panelDirty = true;
    }
    dirty = true;
  };
  es.onerror = () => {
    if (superseded) return;
    hud.textContent = '连接中断，重试中…';
    checkPageLease();
  };
  render();
}).catch(() => { if (!superseded) hud.textContent = '无法连接服务'; });
)JS"
R"JS(
// ── 录像回放（独立于实时流：原生 H.264 <video> + 按需分片帧索引 + 5K 近景跟随）──
const rv = $('#rv'), ro = $('#ro'), rfv = $('#rfv'), rfo = $('#rfo');
const rplay = $('#rplay'), rseek = $('#rseek'), rtime = $('#rtime'), rrate = $('#rrate');
const R_CHUNK = 300, R_MAX_CHUNKS = 16;
let rSessions = [], rCur = null, rSummary = null, rSel = -1;
let rCache = new Map(), rInflight = new Map();
let rTotalFrames = 0, rFollowX = null, rFollowY = null, rLastPanelAt = 0, rRafId = 0;

function fmtSec(sec) {
  if (!isFinite(sec) || sec < 0) return '0:00.0';
  const m = Math.floor(sec / 60), s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${m}:${s}`;
}
function fmtSid(sid) {
  if (!sid || sid.length < 15) return sid || '';
  return `${sid.slice(4,6)}-${sid.slice(6,8)} ${sid.slice(9,11)}:${sid.slice(11,13)}:${sid.slice(13,15)}`;
}
function adaptRecFrame(rf) {
  const ps = (rf.persons || []).map(rp => {
    const kpts = rp.kpts || [];
    const k = new Array(kpts.length * 3);
    for (let i = 0; i < kpts.length; i++) {
      k[i * 3] = kpts[i][0];
      k[i * 3 + 1] = kpts[i][1];
      k[i * 3 + 2] = kpts[i][2];
    }
    return {id: rp.id, ln: rp.lane || 0, sl: rp.slot || 0, g: rp.lost ? 1 : 0,
            b: rp.box, s: rp.strokes || 0, v: rp.speed, k};
  });
  return {idx: rf.rec_frame, t: rf.elapsed_s || 0, n: rf.n_real || 0, p: ps};
}
function rFps() {
  return (rCur && rCur.meta && rCur.meta.fps > 0) ? rCur.meta.fps
       : (meta && meta.fps > 0) ? meta.fps : 30;
}
function rVideoDims() {
  const w = rv.videoWidth || (rCur && rCur.meta && rCur.meta.width) || (meta && meta.w) || 5002;
  const h = rv.videoHeight || (rCur && rCur.meta && rCur.meta.height) || (meta && meta.h) || 2102;
  return {w, h};
}
function rFrameIdx(mt) {
  const t = (typeof mt === 'number' && isFinite(mt)) ? mt : (rv.currentTime || 0);
  const idx = Math.round(t * rFps());
  return Math.max(0, Math.min(Math.max(0, rTotalFrames - 1), idx));
}
function rEnsureChunk(frameIdx) {
  if (!rCur || !rCur.has_analysis || superseded) return;
  const start = Math.floor(Math.max(0, frameIdx) / R_CHUNK) * R_CHUNK;
  if (rCache.has(start) || rInflight.has(start)) return;
  const sid = rCur.id;
  const p = apiFetch(`api/recordings/${sid}/frames?start=${start}&count=${R_CHUNK}`)
    .then(r => r.ok ? r.json() : null)
    .then(data => {
      rInflight.delete(start);
      if (!data || !rCur || rCur.id !== sid) return;
      if (typeof data.total === 'number' && data.total > 0) rTotalFrames = data.total;
      const arr = (data.frames || []).map(adaptRecFrame);
      if (rCache.size >= R_MAX_CHUNKS) {
        const oldest = rCache.keys().next().value;
        rCache.delete(oldest);
      }
      rCache.set(start, arr);
      if (mode === 2) rDraw(true);
    })
    .catch(() => { rInflight.delete(start); });
  rInflight.set(start, p);
}
function rGetFrame(idx) {
  if (!rCur || !rCur.has_analysis) return null;
  const start = Math.floor(idx / R_CHUNK) * R_CHUNK;
  const chunk = rCache.get(start);
  if (!chunk) { rEnsureChunk(idx); return null; }
  // 预取下一段，顺序播放不断档
  if (idx - start >= R_CHUNK - 60 && start + R_CHUNK < rTotalFrames) {
    rEnsureChunk(start + R_CHUNK);
  }
  return chunk[idx - start] || null;
}
function rPaintSessions() {
  const box = $('#rsess-list');
  if (!rSessions.length) {
    box.innerHTML = '<div style="color:var(--dim);font-size:12px;line-height:1.6">暂无已完结录像。<br>现场满 3 人会自动录制，也可点顶栏「开始录制」手动录一段后再来回放。</div>';
    return;
  }
  box.innerHTML = rSessions.map(s => {
    const m = s.meta || {};
    const trig = m.trigger === 'manual' ? '<span class="badge man">手动</span>'
                                        : '<span class="badge auto">自动</span>';
    const segBadge = (m.segment_index > 1 || m.next_session_id)
      ? `<span class="badge" style="margin-right:4px">第${m.segment_index || 1}段</span>` : '';
    const mb = (s.video_bytes / 1048576).toFixed(1);
    const active = rCur && rCur.id === s.id ? ' on' : '';
    return `<div class="sitem${active}" data-sid="${s.id}">
      <div class="st"><span>${fmtSid(s.id)}</span><span>${segBadge}${trig}</span></div>
      <div class="sm">${fmtSec(m.duration_sec || 0)} · ${m.frames || 0} 帧 · ${mb} MB</div>
    </div>`;
  }).join('');
}
function rLoadSessions(autoPick) {
  apiFetch('api/recordings').then(r => r.json()).then(data => {
    rSessions = (data && data.sessions) || [];
    rPaintSessions();
    if (autoPick && !rCur && rSessions.length) rOpenSession(rSessions[0]);
  }).catch(() => {});
}
function rSetFollow(id) {
  rSel = id;
  rFollowX = rFollowY = null;
  $('#rfstage').classList.toggle('on', id >= 0);
  $('#rclr').style.display = id >= 0 ? '' : 'none';
  rDraw(true);
}
function rOpenSession(sess, opts) {
  if (!sess) return;
  const o = opts || {};
  rv.pause();
  rCur = sess;
  rSummary = null;
  rCache.clear();
  rInflight.clear();
  rTotalFrames = (sess.meta && sess.meta.frames) || 0;
  if (!o.keepFollow) rSetFollow(-1);
  else { rFollowX = rFollowY = null; }
  const m = sess.meta || {};
  $('#rprev-seg').style.display = m.prev_session_id ? '' : 'none';
  $('#rnext-seg').style.display = m.next_session_id ? '' : 'none';
  rPaintSessions();
  $('#rtip').style.display = 'none';
  const segLabel = (m.segment_index > 1 || m.next_session_id) ? ` · 第${m.segment_index || 1}段` : '';
  $('#rstat-tag').textContent = fmtSid(sess.id) + segLabel;
  rplay.textContent = '播放';
  rseek.value = 0;
  rv.playbackRate = parseFloat(rrate.value) || 1;
  rv.src = withPage(`api/recordings/${sess.id}/video.mp4`);
  rv.load();
  if (o.autoPlay) {
    rv.addEventListener('canplay', () => { if (rCur && rCur.id === sess.id && mode === 2) rv.play().catch(() => {}); }, {once: true});
  }
  if (sess.has_analysis) rEnsureChunk(0);
  if (sess.has_summary) {
    apiFetch(`api/recordings/${sess.id}/summary.json`).then(r => r.ok ? r.json() : null)
      .then(s => { if (rCur && rCur.id === sess.id) { rSummary = s; rDraw(true); } })
      .catch(() => {});
  }
}
function rJumpSegment(targetSid, autoPlay) {
  if (!targetSid) return;
  const hit = rSessions.find(s => s.id === targetSid);
  if (hit) { rOpenSession(hit, {keepFollow: true, autoPlay: !!autoPlay}); return; }
  apiFetch('api/recordings').then(r => r.json()).then(data => {
    rSessions = (data && data.sessions) || [];
    rPaintSessions();
    const h2 = rSessions.find(s => s.id === targetSid);
    if (h2) rOpenSession(h2, {keepFollow: true, autoPlay: !!autoPlay});
  }).catch(() => {});
}
function rFollowCrop(p, cw, ch, snap) {
  const G = meta ? meta.grid : {margin: 0.5, pitch: 2.5, lanes: 8};
  const ppm = (meta && meta.ppm) || 100;
  const hh = Math.min((G.pitch + 1.0) * ppm, ch);
  const ww = Math.min(hh * 2.5, cw);
  const tx = (p.b[0] + p.b[2]) / 2;
  const ty = p.ln > 0 ? (G.margin + (p.ln - 0.5) * G.pitch) * ppm : (p.b[1] + p.b[3]) / 2;
  if (snap || rFollowX === null) { rFollowX = tx; rFollowY = ty; }
  else { rFollowX = rFollowX * 0.8 + tx * 0.2; rFollowY = rFollowY * 0.85 + ty * 0.15; }
  const x = Math.max(0, Math.min(cw - ww, rFollowX - ww / 2));
  const y = Math.max(0, Math.min(ch - hh, rFollowY - hh / 2));
  return [x, y, ww, hh];
}
function rPaintInfo(idx, fr) {
  const box = $('#rinfo-body');
  if (!rCur) return;
  const m = rCur.meta || {};
  const persons = fr ? fr.p : [];
  const curP = rSel >= 0 ? persons.find(q => q.id === rSel) : null;
  const tracks = (rSummary && rSummary.tracks) || {};
  let html = `<div class="kv">
    ${row('场次分辨率', `${m.width || 5002} x ${m.height || 2102}`)}
    ${row('当前帧人数', fr ? fr.n : '—')}
    ${row('录像帧率', num(rFps(), 2) + ' fps')}
    ${(m.segment_index > 1 || m.next_session_id) ? row('连续场次进度', `第 ${m.segment_index || 1} 段 · 整场 ${fmtSec((m.run_elapsed_offset_s || 0) + (rv.currentTime || 0))}`) : ''}
  </div>`;
  if (rSel >= 0) {
    const tr = tracks[String(rSel)];
    const title = curP ? ptag(curP.ln, curP.sl)
                : tr   ? ptag(tr.lane || 0, tr.slot || 0, '跟随目标')
                       : '跟随目标';
    html += `<h2 class="sub"><span class="swdot" style="background:${idColor(rSel)}"></span>${title}${curP ? '' : ' <span class="off">（本帧未出现）</span>'}</h2>
      <div class="kv">
        ${row('当前速度', curP ? num(curP.v) + ' m/s' : '—')}
        ${row('累计划水', curP ? curP.s + ' 划' : (tr ? tr.strokes + ' 划' : '—'))}
        ${row('本场峰值速度', tr ? num(tr.vmax) + ' m/s' : '—')}
      </div>`;
  }
  const entries = Object.entries(tracks).sort((a, b) => (a[1].lane - b[1].lane) || (a[1].slot - b[1].slot));
  if (entries.length) {
    html += '<h2 class="sub">本场泳者（点击放大跟随）</h2>';
    html += entries.map(([tid, tr]) => {
      const id = Number(tid), on = id === rSel ? ' on' : '';
      return `<div class="swrow${on}" data-tid="${id}">
        <span><i class="swdot" style="background:${idColor(id)}"></i>${ptag(tr.lane || 0, tr.slot || 0, '泳者')}</span>
        <span style="color:var(--dim);font-variant-numeric:tabular-nums">${tr.strokes} 划 · 峰 ${num(tr.vmax)} m/s</span>
      </div>`;
    }).join('');
  }
  box.innerHTML = html;
}
function rDraw(forcePanel, mediaTime) {
  if (mode !== 2 || !rCur) return;
  const dims = rVideoDims();
  const idx = rFrameIdx(mediaTime);
  const dur = isFinite(rv.duration) && rv.duration > 0 ? rv.duration : ((rCur.meta && rCur.meta.duration_sec) || 0);
  const curT = (typeof mediaTime === 'number' && isFinite(mediaTime)) ? mediaTime : (rv.currentTime || 0);
  if (dur > 0) rseek.value = Math.round(Math.min(1, curT / dur) * 1000);
  rtime.textContent = `${fmtSec(curT)} / ${fmtSec(dur)} · 帧 ${idx}/${rTotalFrames}`;

  const fr = rGetFrame(idx);
  const box = $('#rstage'), r = fitRect(box, dims.w, dims.h), g = prep(ro, box);
  g.save();
  g.translate(r.x, r.y);
  if (meta && SW.c.grid) drawGrid(g, r.s, 0, dims.w, 0);
  if (meta && fr) {
    const V = {s: r.s, tx: 0, ty: 0, thick: 1.4, sw: SW.c, sel: rSel};
    for (const p of [...fr.p].sort((a, b) => (a.id === rSel) - (b.id === rSel))) {
      g.globalAlpha = p.g ? .55 : 1;
      drawPerson(g, p, V);
    }
    g.globalAlpha = 1;
  }
  g.restore();

  if (rSel >= 0) {
    const fbox = $('#rfstage');
    const vg = prep(rfv, fbox), og = prep(rfo, fbox);
    const p = fr ? fr.p.find(q => q.id === rSel) : null;
    if (p) {
      const rc = rFollowCrop(p, dims.w, dims.h, rv.paused);
      const fit = fitRect(fbox, rc[2], rc[3]);
      if (rv.readyState >= 2) {
        vg.drawImage(rv, rc[0], rc[1], rc[2], rc[3], fit.x, fit.y, rc[2] * fit.s, rc[3] * fit.s);
      }
      og.save();
      og.translate(fit.x - rc[0] * fit.s, fit.y - rc[1] * fit.s);
      if (meta && SW.f.grid) drawGrid(og, fit.s, rc[0], rc[2], p.ln);
      if (meta) drawPerson(og, p, {s: fit.s, tx: 0, ty: 0, thick: 2.2, sw: SW.f, fix: [rc[0], rc[1]], solo: 1, sel: rSel});
      og.restore();
    } else {
      og.fillStyle = '#8b949e';
      og.font = '13px system-ui';
      og.textAlign = 'center';
      og.fillText('当前帧未检测到该运动员，拖动进度条或点击其他运动员', fbox.clientWidth / 2, fbox.clientHeight / 2);
    }
  }
  const now = performance.now();
  if (forcePanel || now - rLastPanelAt >= 200) {
    rPaintInfo(idx, fr);
    rLastPanelAt = now;
  }
}
function rScheduleFrame() {
  if (mode !== 2 || rv.paused || rv.ended) return;
  if (typeof rv.requestVideoFrameCallback === 'function') {
    rv.requestVideoFrameCallback((_now, info) => {
      rDraw(false, info.mediaTime);
      rScheduleFrame();
    });
  } else {
    rRafId = requestAnimationFrame(() => {
      rDraw(false);
      rScheduleFrame();
    });
  }
}
function rSeekBy(deltaSec) {
  if (!rCur) return;
  rv.pause();
  const dur = isFinite(rv.duration) ? rv.duration : ((rCur.meta && rCur.meta.duration_sec) || 0);
  rv.currentTime = Math.max(0, Math.min(dur, (rv.currentTime || 0) + deltaSec));
}
function rOnEnter() { rLoadSessions(true); }
function rOnLeave() { rv.pause(); cancelAnimationFrame(rRafId); }
function rStopAll() { rv.pause(); cancelAnimationFrame(rRafId); rv.removeAttribute('src'); rv.load(); }

$('#rrefresh').onclick = () => rLoadSessions(false);
$('#rsess-list').onclick = e => {
  const item = e.target.closest('.sitem');
  if (!item) return;
  const hit = rSessions.find(s => s.id === item.dataset.sid);
  if (hit) rOpenSession(hit);
};
$('#rinfo-body').onclick = e => {
  const rowEl = e.target.closest('.swrow');
  if (!rowEl) return;
  const tid = Number(rowEl.dataset.tid);
  rSetFollow(tid === rSel ? -1 : tid);
};
$('#rclr').onclick = () => rSetFollow(-1);
$('#rprev-seg').onclick = () => { if (rCur && rCur.meta && rCur.meta.prev_session_id) rJumpSegment(rCur.meta.prev_session_id, false); };
$('#rnext-seg').onclick = () => { if (rCur && rCur.meta && rCur.meta.next_session_id) rJumpSegment(rCur.meta.next_session_id, false); };
ro.onclick = e => {
  if (!rCur) return;
  const fr = rGetFrame(rFrameIdx());
  if (!fr || !fr.p.length) return;
  const dims = rVideoDims(), box = $('#rstage'), r = fitRect(box, dims.w, dims.h), b = box.getBoundingClientRect();
  const x = (e.clientX - b.left - r.x) / r.s, y = (e.clientY - b.top - r.y) / r.s;
  let hit = -1, best = Infinity;
  for (const p of fr.p) {
    if (x < p.b[0] || x > p.b[2] || y < p.b[1] || y > p.b[3]) continue;
    const area = (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]);
    if (area < best) { best = area; hit = p.id; }
  }
  rSetFollow(hit);
};
rplay.onclick = () => { if (!rCur) return; if (rv.paused) rv.play().catch(() => {}); else rv.pause(); };
$('#rback5').onclick = () => rSeekBy(-5);
$('#rfwd5').onclick  = () => rSeekBy(5);
$('#rprev').onclick  = () => rSeekBy(-1 / rFps());
$('#rnext').onclick  = () => rSeekBy(1 / rFps());
rrate.onchange = () => { rv.playbackRate = parseFloat(rrate.value) || 1; };
rseek.oninput = () => {
  if (!rCur || !isFinite(rv.duration) || rv.duration <= 0) return;
  rv.currentTime = (Number(rseek.value) / 1000) * rv.duration;
};
rv.addEventListener('play', () => { rplay.textContent = '暂停'; rScheduleFrame(); });
rv.addEventListener('pause', () => { rplay.textContent = '播放'; rDraw(true); });
rv.addEventListener('ended', () => {
  rplay.textContent = '播放';
  rDraw(true);
  if (mode === 2 && rCur && rCur.meta && rCur.meta.next_session_id) {
    rJumpSegment(rCur.meta.next_session_id, true);
  }
});
rv.addEventListener('loadedmetadata', () => { rDraw(true); });
rv.addEventListener('seeked', () => { rFollowX = rFollowY = null; rDraw(true); });
addEventListener('keydown', e => {
  if (mode !== 2 || !rCur) return;
  if (e.target && /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); rplay.click(); }
  else if (e.code === 'ArrowLeft')  { e.preventDefault(); rSeekBy(e.shiftKey ? -5 : -1 / rFps()); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); rSeekBy(e.shiftKey ? 5 : 1 / rFps()); }
});
</script></body></html>
)JS";

}  // namespace swim
