// 单页前端（HTML + CSS + JS）。独立 TU 是为了让 web.cpp 只管协议、这里只管界面。
//
// 切成多段 R"( )" 相邻拼接：MSVC 单个字符串字面量上限 65535 字节，超了是 C2026
// 且只截断不报错。每段不超过 ~14 KB，加内容时照样往里插新段即可。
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
header{display:flex;align-items:center;gap:10px;padding:7px 14px;border-bottom:1px solid var(--line);
       background:var(--card);flex:none;flex-wrap:wrap}
header h1{font-size:14px;font-weight:600;letter-spacing:.5px;white-space:nowrap}
.seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;flex:none}
.seg button{background:none;border:0;color:var(--dim);padding:4px 11px;cursor:pointer;font:inherit;white-space:nowrap}
.seg button:hover{color:var(--fg)}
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
     padding:4px 10px;cursor:pointer;font:inherit;white-space:nowrap}
.btn:hover:not(:disabled){color:var(--fg);border-color:var(--acc)}
.btn:disabled{opacity:.42;cursor:default}
.btn.rec{border-color:#f85149;color:#ff7b72}
.rec-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#6e7681;margin-right:5px}
.rec-dot.on{background:#f85149;box-shadow:0 0 6px #f85149}
.rec-dot.arm{background:#3fb950}
.rec-dot.warn{background:#e3b341;box-shadow:0 0 6px #e3b341}
.hpill{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border:1px solid var(--line);
       border-radius:12px;font-size:11px;color:var(--dim);white-space:nowrap;cursor:default}
.hpill i{display:inline-block;width:7px;height:7px;border-radius:50%;background:#6e7681}
.hpill.ok{border-color:#238636;color:#3fb950}.hpill.ok i{background:#3fb950}
.hpill.warn{border-color:#9e6a03;color:#e3b341}.hpill.warn i{background:#e3b341}
.hpill.err{border-color:#da3633;color:#ff7b72}.hpill.err i{background:#f85149}
#hw-alert{display:none;align-items:center;gap:10px;padding:6px 14px;border-bottom:1px solid #9e6a03;
          background:#2b2111;color:#f2cc60;font-size:12px;flex:none}
#hw-alert.err{border-bottom-color:#da3633;background:#311417;color:#ffa198}
#hw-alert b{font-weight:600;white-space:nowrap}
#hw-alert .hw-msg{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#hw-alert button{background:none;border:1px solid currentColor;color:inherit;border-radius:4px;
                 padding:1px 8px;font:11px inherit;cursor:pointer;opacity:.82;white-space:nowrap}
#hw-alert button:hover{opacity:1}
#rec-box{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--dim);white-space:nowrap}

main{flex:1;display:grid;gap:8px;padding:8px;min-height:0}
/* 2x2 正交视图：live-pan / live-solo / replay-pan / replay-solo */
main.live-pan{grid-template-columns:1fr;grid-template-rows:auto 1fr}
main.live-solo{grid-template-columns:1fr 300px;grid-template-rows:1.5fr 1fr}
main.replay-pan,main.replay-solo{grid-template-columns:1fr;grid-template-rows:1fr}
main.live-pan #fstage,main.live-pan #person,main.live-pan #rview,
main.live-solo #rview{display:none}
main.replay-pan #stage,main.replay-pan #global,main.replay-pan #fstage,main.replay-pan #person,
main.replay-solo #stage,main.replay-solo #global,main.replay-solo #fstage,main.replay-solo #person{display:none}

/* 回放主容器：顶部日历与会话切换条 + 下方画布区（全景全宽 / 个人带近景与右侧分析） */
#rview{display:flex;flex-direction:column;gap:8px;min-height:0;height:100%}
#rnav{display:flex;align-items:center;gap:10px;padding:6px 10px;background:var(--card);
      border:1px solid var(--line);border-radius:8px;flex:none;flex-wrap:wrap}
.rnav-grp{display:inline-flex;align-items:center;gap:6px;min-width:0}
.rnav-lbl{color:var(--dim);font-size:12px;white-space:nowrap}
.rnav-sess{flex:1 1 280px;max-width:520px}
#rnav-meta{color:var(--dim);font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap;margin-left:auto}
#rnav-meta .pill{display:inline-block;padding:1px 7px;border-radius:10px;border:1px solid var(--line);font-size:11px;margin-left:6px}
#rnav-meta .pill.ok{border-color:#238636;color:#3fb950}
#rnav-meta .pill.busy{border-color:#9e6a03;color:#e3b341}

/* LiDAR 风格日期日历控件（左右切有数据日期 + 月历浮层 + 有数据蓝点） */
.session-calendar{display:inline-flex;align-items:center;flex:0 0 auto;gap:4px;font-size:12px;line-height:1.3}
.session-calendar[hidden],.session-calendar button[hidden]{display:none}
.session-calendar button,.session-calendar summary,.session-calendar input{
  min-height:28px;border:1px solid var(--line);border-radius:5px;background:#0d1117;
  color:var(--fg);padding:4px 8px;font:inherit}
.session-calendar button,.session-calendar summary{cursor:pointer;white-space:nowrap}
.session-calendar :is(button:disabled,summary[aria-disabled="true"]){cursor:default;opacity:.45}
.session-calendar :is(button:not(:disabled),summary:not([aria-disabled="true"])):hover{border-color:var(--acc)}
.session-calendar-arrows>:is([data-cal-prev],[data-cal-next]){
  width:28px;min-height:28px;padding:0;font-size:17px;line-height:1;display:grid;place-items:center}
.session-calendar-menu{position:relative;margin:0}
.session-calendar-menu summary{display:flex;align-items:center;gap:6px;list-style:none;font-variant-numeric:tabular-nums}
.session-calendar-menu summary::-webkit-details-marker{display:none}
.session-calendar-menu summary::after{content:"▾";opacity:.8}
.session-calendar-popup{
  position:fixed;z-index:200;visibility:hidden;width:288px;max-width:calc(100% - 12px);
  overflow-y:auto;padding:8px;border:1px solid var(--line);border-radius:8px;
  background:var(--card);box-shadow:0 10px 26px rgba(0,0,0,.55)}
.session-calendar-month-bar{display:grid;grid-template-columns:28px minmax(0,1fr) 28px;gap:4px;margin-bottom:6px}
.session-calendar-month-bar button{padding:0;display:grid;place-items:center;font-size:16px}
.session-calendar-month-bar input{min-width:0;color-scheme:dark}
.session-calendar-weekdays,.session-calendar-days{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:3px;text-align:center}
.session-calendar-weekdays{margin:4px 0;color:var(--dim);font-size:11px}
.session-calendar-days button{position:relative;padding:3px 0 6px;border-color:transparent;background:transparent}
.session-calendar-days button:not(.has-data){opacity:.48}
.session-calendar-days button.has-data{font-weight:600}
.session-calendar-days button.has-data::after{
  content:"";position:absolute;width:4px;height:4px;bottom:2px;left:calc(50% - 2px);
  border-radius:50%;background:var(--acc)}
.session-calendar-days button[aria-pressed="true"]{
  opacity:1;border-color:var(--acc);background:#122036;box-shadow:inset 0 0 0 1px var(--acc)}

/* LiDAR 风格左右切会话步进器 */
.session-stepper{display:inline-flex;align-items:center;gap:4px;flex:1 1 auto;min-width:0}
.session-stepper>button{
  display:grid;place-items:center;flex:0 0 28px;width:28px;min-height:28px;padding:0;
  font-size:17px;line-height:1;border:1px solid var(--line);border-radius:5px;
  background:#0d1117;color:var(--fg);cursor:pointer}
.session-stepper>button:hover:not(:disabled){border-color:var(--acc)}
.session-stepper>button:disabled{opacity:.42;cursor:default}
.session-stepper>select{
  flex:1 1 auto;min-width:0;min-height:28px;padding:3px 8px;border:1px solid var(--line);
  border-radius:5px;background:#0d1117;color:var(--fg);font:12px inherit;
  font-variant-numeric:tabular-nums;cursor:pointer;text-overflow:ellipsis}
.session-stepper>select:hover:not(:disabled){border-color:var(--acc)}
.session-stepper>select:disabled{opacity:.5;cursor:default}

#rbody{flex:1;display:grid;gap:8px;min-height:0}
main.replay-pan #rbody{grid-template-columns:1fr}
main.replay-solo #rbody{grid-template-columns:1fr 300px}
main.replay-pan #rfstage,main.replay-pan #rinfo-card{display:none}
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
#rfstage{flex:1;min-height:0}
#rfstage canvas{position:absolute;inset:0;width:100%;height:100%}
#rinfo-card{display:flex;flex-direction:column;min-height:0}
.phead{display:flex;align-items:center;justify-content:space-between;padding-bottom:6px;
       border-bottom:1px solid var(--line);margin-bottom:8px;flex:none}
.phead h2{border:0;padding:0;margin:0}
.plist{flex:1;overflow:auto;display:flex;flex-direction:column;gap:5px;min-height:0}
.swrow{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:5px 8px;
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
/* 实时纯全景布局：概览横过来放顶上，给 5002x2102 画布让出整屏宽度 */
main.live-pan #global{order:-1;display:flex;align-items:center;gap:16px;padding:6px 12px;overflow:hidden}
main.live-pan #global h2{border:0;padding:0;margin:0;flex:none}
main.live-pan .big{margin:0;grid-template-columns:repeat(4,minmax(92px,1fr));flex:none}
main.live-pan .kv{grid-template-columns:auto auto}
main.live-pan .lanes{margin:0;grid-template-columns:repeat(8,1fr);flex:1;min-width:0}
main.live-pan .lane{grid-template-columns:24px 1fr 14px;gap:4px}
main.live-pan .sub{display:none}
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
)HTML"
R"HTML(<header>
  <h1>泳池实时分析</h1>
  <div class="seg" id="src-modes" aria-label="数据源">
    <button data-src="live" class="on">实时</button><button data-src="replay">回放</button>
  </div>
  <div class="seg" id="view-modes" aria-label="视图模式">
    <button data-view="pan" class="on">全景</button><button data-view="solo">个人</button>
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
    <label id="fauto-lbl" title="没在跟谁时立刻跟上近期均速最快的人（与概览同一口径）；正在跟的人离场约 1.5 秒后换人">
      <input type="checkbox" data-g="f" data-k="auto" checked>自动接管</label></span>
  <span class="sp"></span>
  <span id="rec-box">
    <span id="rec-txt"><i class="rec-dot" id="rec-dot"></i>待机</span>
    <label title="现场达到触发人数时自动录制并保存对齐分析"><input type="checkbox" id="rec-auto">自动录</label>
    <button class="btn" id="rec-btn">开始录制</button>
  </span>
  <span id="health-pill" class="hpill" title="连接 / 录制 / 播放 / 上传 / 硬件网络独立运行状态"><i></i>检测中</span>
  <span id="hud">连接中…</span>
  <button class="btn" id="upd" style="display:none">软件更新</button>
  <button class="btn" id="fs">全屏</button>
</header>
<div id="hw-alert" role="alert"><b id="hw-alert-tag">⚠ 硬件/网络告警</b><span class="hw-msg" id="hw-alert-msg"></span><button type="button" id="hw-alert-hide">暂隐</button></div>
<main id="app" class="live-pan">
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
    <div id="rnav">
      <div class="rnav-grp">
        <span class="rnav-lbl">日期</span>
        <div id="rcal" class="session-calendar session-calendar-arrows"></div>
      </div>
      <div class="rnav-grp rnav-sess">
        <span class="rnav-lbl">会话</span>
        <div class="session-stepper" role="group" aria-label="切换会话">
          <button type="button" id="rsess-prev" title="上一项会话（快捷键 [）" aria-label="上一项会话">‹</button>
          <select id="rsess-sel" aria-label="选择录像会话"><option value="">加载中…</option></select>
          <button type="button" id="rsess-next" title="下一项会话（快捷键 ]）" aria-label="下一项会话">›</button>
        </div>
      </div>
      <button class="btn" id="rrefresh" title="刷新录像目录">刷新</button>
      <button class="btn" id="rprev-seg" style="display:none">上一段</button>
      <button class="btn" id="rnext-seg" style="display:none">下一段</button>
      <span id="rnav-meta">未选场次</span>
    </div>
    <div id="rbody">
      <div id="rleft">
        <div class="stage" id="rstage">
          <video id="rv" playsinline muted preload="auto"></video>
          <canvas id="ro"></canvas>
          <span class="tag">PLAYBACK</span>
          <div class="tip" id="rtip">暂无已录制会话（现场满 3 人自动录制，或点顶栏「开始录制」）</div>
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
          <button class="btn" id="rclr" style="display:none">取消跟随</button>
        </div>
        <div class="stage" id="rfstage">
          <canvas id="rfv"></canvas>
          <canvas id="rfo"></canvas>
          <span class="tag">FOLLOW · 近景跟随</span>
          <div class="tip" id="rftip">在全景画面或右侧泳者列表点击任意运动员即可放大跟随</div>
        </div>
      </div>
      <aside class="panel" id="rinfo-card">
        <div class="phead"><h2>回放分析</h2><span id="rstat-tag" style="color:var(--dim);font-size:11px">未选场次</span></div>
        <div id="rinfo-live"></div>
        <div class="plist" id="rinfo-swimmers"><div style="color:var(--dim);font-size:12px">点击全景画面的运动员或下方列表展开个人近景跟随</div></div>
      </aside>
    </div>
  </section>
</main>
<script>
)HTML"
R"JS('use strict';
const $ = s => document.querySelector(s);
const app = $('#app'), hud = $('#hud');
const co = $('#co'), fo = $('#fo'), cv = $('#cv'), fv = $('#fv');
let meta = null, S = null, sel = -1;
let srcMode = 'live', viewMode = 'pan';   // 【实时/回放】x【全景/个人】正交双维
let selPendingUntil = 0, lastPanelAt = 0, panelDirty = true;

// 两组叠加层开关：全景一组、跟随一组（同名不同默认值，见 header 里的 checked）。
const SW = {c: {}, f: {}};
for (const el of document.querySelectorAll('header input[type=checkbox][data-g]')) {
  const g = el.dataset.g, k = el.dataset.k;
  SW[g][k] = el.checked;
  el.onchange = () => {
    SW[g][k] = el.checked;
    dirty = true;
    if (srcMode === 'replay' && typeof rDraw === 'function') rDraw(true);
  };
}

// track 配色：与 C++ 的 id_rgb 同一个式子（Knuth 乘法散列）。
const idColor = id => {
  const h = Math.imul(id, 2654435761) >>> 0;
  return `rgb(${h & 255},${h >> 8 & 255},${h >> 16 & 255})`;
};
const num = (v, d = 2) => (v === null || v === undefined || !isFinite(v)) ? '—' : v.toFixed(d);
const ptag = (ln, sl, alt = '池岸') => sl ? `${ln} 道 ${sl} 号` : alt;
const idtag = id => {
  const p = S && S.p ? S.p.find(q => q.id === id) : null;
  return p ? ptag(p.ln, p.sl) : '—';
};

// ── 画面区计算：<img/video object-fit:contain> 的实际显示矩形 ────────────────
function fitRect(box, aw, ah) {
  const cw = box.clientWidth, ch = box.clientHeight;
  if (!cw || !ch || !aw || !ah) return {x: 0, y: 0, s: 1};
  const s = Math.min(cw / aw, ch / ah);
  return {x: (cw - aw * s) / 2, y: (ch - ah * s) / 2, s};
}
function prep(cvs, box) {
  const cw = box.clientWidth, ch = box.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(cw * dpr)), h = Math.max(1, Math.round(ch * dpr));
  if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
  const g = cvs.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cw, ch);
  return g;
}

// ── 米制标尺 ──────────────────────────────────────────────────────────────
const LINE = 'rgba(0,220,220,.8)', HOT = '#ffb300', DIM = 'rgba(160,175,185,.22)';
function drawGrid(g, s, vx, vw, lane) {
  const G = meta.grid, m = meta.ppm;
  const tick = (lane ? 1 : G.pitch / G.subdiv) * m;
  if (tick * s < 3) return;
  const k0 = Math.max(0, Math.floor(vx / tick)), k1 = Math.ceil((vx + vw) / tick);
  const r0 = lane ? lane - 1 : 0, r1 = lane ? lane : G.lanes;
  const yt = (G.margin + r0 * G.pitch) * m * s, yb = (G.margin + r1 * G.pitch) * m * s;
  const col = lane ? HOT : LINE, lw = lane ? 1.6 : 1;
  g.font = lane ? '700 19px system-ui' : '11px system-ui';
  g.textBaseline = 'top';
  g.lineJoin = 'round';
  const label = (t, x, y) => {
    g.lineWidth = lane ? 4.5 : 3;
    g.strokeStyle = 'rgba(0,0,0,.8)';
    g.strokeText(t, x, y);
    g.fillStyle = col;
    g.fillText(t, x, y);
  };
  for (let r = r0; r <= r1; r++) {
    const y = Math.round((G.margin + r * G.pitch) * m * s) + .5;
    g.lineWidth = lw;
    g.strokeStyle = col;
    g.beginPath(); g.moveTo(vx * s, y); g.lineTo((vx + vw) * s, y); g.stroke();
  }
  for (let k = k0; k <= k1; k++) {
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
const limbColor = (a, b) => {
  const hi = Math.max(a, b);
  return (a > 6 && a < 11) || (b > 6 && b < 11) ? '#ffd23f'
       : hi > 12 ? '#4fc3f7'
       : hi < 5  ? 'rgba(255,255,255,.5)'
       : '#7bed9f';
};
function drawPerson(g, p, V) {
  const s = V.s, th = V.thick, sw = V.sw;
  const X = x => V.tx + x * s, Y = y => V.ty + y * s;
  const curSel = V.sel !== undefined ? V.sel : sel;
  const col = idColor(p.id), on = p.id === curSel;
  const hl = on && !V.solo;
  const bx = X(p.b[0]), by = Y(p.b[1]);
  g.lineJoin = g.lineCap = 'round';
  if (sw.det) {
    g.beginPath();
    g.roundRect(bx, by, (p.b[2] - p.b[0]) * s, (p.b[3] - p.b[1]) * s, 4);
    g.strokeStyle = 'rgba(0,0,0,.5)';  g.lineWidth = th + 2; g.stroke();
    g.strokeStyle = on ? '#fff' : col; g.lineWidth = th + (on ? 1.2 : 0); g.stroke();
  }
  if (sw.info) {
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
  const paths = {};
  for (const [a, b] of meta.skel) {
    if (K[a * 3 + 2] < thr || K[b * 3 + 2] < thr) continue;
    const c = limbColor(a, b);
    const q = paths[c] || (paths[c] = new Path2D());
    q.moveTo(X(K[a * 3]), Y(K[a * 3 + 1]));
    q.lineTo(X(K[b * 3]), Y(K[b * 3 + 1]));
  }
  const lw = th + (hl ? 1 : 0);
  for (const c in paths) {
    g.strokeStyle = 'rgba(0,0,0,.45)'; g.lineWidth = lw + 2.2; g.stroke(paths[c]);
    if (hl) { g.strokeStyle = '#fff';  g.lineWidth = lw + 1.5; g.stroke(paths[c]); }
    g.strokeStyle = c;                 g.lineWidth = lw;       g.stroke(paths[c]);
  }
  const r = Math.max(1.6, lw * 1.3);
  for (let i = 0; i < meta.nk; i++) {
    if (K[i * 3 + 2] < thr) continue;
    const wrist = i === 9 || i === 10;
    g.beginPath();
    g.arc(X(K[i * 3]), Y(K[i * 3 + 1]), r * (wrist ? 1.7 : 1), 0, 6.2832);
    g.fillStyle = wrist ? '#ffd23f' : '#fff';
    g.fill();
    if (hl) { g.strokeStyle = 'rgba(13,17,23,.8)'; g.lineWidth = 1; g.stroke(); }
  }
}

// ── 实时渲染（回放模式下完全休眠，彻底释放主线程；异常隔离防死循环）──────────
let dirty = true;
function render() {
  requestAnimationFrame(render);
  if (srcMode !== 'live' || !meta || !S || !dirty) return;
  dirty = false;
  try {
    const box = $('#stage'), r = fitRect(box, meta.w, meta.h), g = prep(co, box);
    g.save();
    g.translate(r.x, r.y);
    if (SW.c.grid) drawGrid(g, r.s, 0, meta.w, 0);
    const V = {s: r.s, tx: 0, ty: 0, thick: 1.4, sw: SW.c};
    for (const p of [...S.p].sort((a, b) => (a.id === sel) - (b.id === sel))) {
      g.globalAlpha = p.g ? .55 : 1;
      drawPerson(g, p, V);
    }
    g.globalAlpha = 1;
    g.restore();

    const followId = S.sel ? S.sel.id : -1;
    if (viewMode === 'solo') {
      autoFollow();
      const fbox = $('#fstage'), rc = S.sel && S.sel.rect;
      $('#ftip').style.display = rc ? 'none' : '';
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
  } catch {}
}

const AUTO_GRACE_SEC = 1.5;
let lostAt = -1;
function autoFollow() {
  if (!SW.f.auto || (S.sel && S.sel.rect)) { lostAt = -1; return; }
  if (sel >= 0 && lostAt < 0) { lostAt = S.t; return; }
  const hot = S.all.hotid;
  if (hot < 0 || hot === sel) return;
  if (sel < 0 || S.t - lostAt >= AUTO_GRACE_SEC) select(hot);
}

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

  if (viewMode !== 'solo') return;
  const s = S.sel;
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
// ── 双维交互：【实时/回放】x【全景/个人】+ 实时断线自愈看门狗 ─────────────────
let lastStatsAt = 0, sseBackoff = 1000, sseRetryTimer = 0;
let watchTimer = 0, healthTimer = 0, renderLoopStarted = false;
const imgState = new WeakMap();

function scheduleLiveStatsReconnect() {
  if (superseded || srcMode !== 'live' || sseRetryTimer) return;
  const delay = sseBackoff;
  sseBackoff = Math.min(5000, Math.round(sseBackoff * 1.6));
  sseRetryTimer = setTimeout(() => {
    sseRetryTimer = 0;
    connectLiveStats();
  }, delay);
}
function connectLiveStats() {
  if (superseded || es || !meta || srcMode !== 'live') return;
  if (sseRetryTimer) { clearTimeout(sseRetryTimer); sseRetryTimer = 0; }
  lastStatsAt = performance.now();
  es = new EventSource(withPage('stats'));
  es.onmessage = e => {
    try {
      S = JSON.parse(e.data);
      lastStatsAt = performance.now();
      sseBackoff = 1000;
      const srvSel = S.sel ? S.sel.id : -1;
      if (srvSel === sel) {
        selPendingUntil = 0;
      } else if (performance.now() >= selPendingUntil) {
        sel = srvSel;
        lostAt = -1;
        panelDirty = true;
      }
      dirty = true;
    } catch {}
  };
  es.onerror = () => {
    if (es) { es.close(); es = null; }
    if (superseded || srcMode !== 'live') return;
    hud.textContent = '实时数据重连中…';
    checkPageLease();
    scheduleLiveStatsReconnect();
  };
}
function clearImgStream(img) {
  const st = imgState.get(img);
  if (st && st.timer) { clearTimeout(st.timer); st.timer = 0; }
  img.onload = null;
  img.onerror = null;
  img.removeAttribute('src');
}
function disconnectLiveStreams() {
  if (sseRetryTimer) { clearTimeout(sseRetryTimer); sseRetryTimer = 0; }
  if (es) { es.close(); es = null; }
  clearImgStream(cv);
  clearImgStream(fv);
}

function applyLayout(nextSrc, nextView) {
  const prevSrc = srcMode, prevView = viewMode;
  srcMode = nextSrc;
  viewMode = nextView;
  app.className = `${srcMode}-${viewMode}`;
  $('#fgrp').style.display = viewMode === 'pan' ? 'none' : '';
  $('#fauto-lbl').style.display = srcMode === 'live' ? '' : 'none';
  for (const b of $('#src-modes').children) b.classList.toggle('on', b.dataset.src === srcMode);
  for (const b of $('#view-modes').children) b.classList.toggle('on', b.dataset.view === viewMode);

  if (srcMode === 'replay') {
    // 进入回放立刻断开实时 MJPEG 与 SSE，彻底解放浏览器主线程与后端带宽
    disconnectLiveStreams();
    hud.textContent = '回放模式';
    if (prevSrc !== 'replay' && typeof rOnEnter === 'function') rOnEnter();
    else if (prevView !== viewMode && typeof rOnViewChange === 'function') rOnViewChange();
  } else {
    if (prevSrc === 'replay' && typeof rOnLeave === 'function') rOnLeave();
    if (meta) {
      connectLiveStats();
      if (!cv.getAttribute('src')) stream(cv, 'canvas.mjpg');
      if (viewMode === 'solo') {
        if (!fv.getAttribute('src')) stream(fv, 'follow.mjpg');
      } else {
        clearImgStream(fv);
      }
    }
  }
  panelDirty = true;
  dirty = true;
}
$('#src-modes').onclick = e => {
  const b = e.target.closest('button[data-src]');
  if (b) applyLayout(b.dataset.src, viewMode);
};
$('#view-modes').onclick = e => {
  const b = e.target.closest('button[data-view]');
  if (b) applyLayout(srcMode, b.dataset.view);
};
$('#fs').onclick = () => document.fullscreenElement ? document.exitFullscreen()
                                                    : document.documentElement.requestFullscreen();
addEventListener('resize', () => {
  dirty = true;
  if (srcMode === 'replay' && typeof rDraw === 'function') rDraw(true);
});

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
  lostAt = -1;
  apiFetch('select?id=' + id).catch(() => {});
  if (id >= 0 && viewMode !== 'solo') applyLayout(srcMode, 'solo');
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
  disconnectLiveStreams();
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  if (watchTimer) { clearInterval(watchTimer); watchTimer = 0; }
  if (healthTimer) { clearInterval(healthTimer); healthTimer = 0; }
  if (bc) { bc.close(); bc = null; }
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
)JS"
R"JS(
// ── 录制与软件更新控制 ────────────────────────────────────────────────────
let recState = null, lastCompletedRec = -1;
function paintRec(r) {
  recState = r;
  if (r && typeof r.completed === 'number') {
    if (lastCompletedRec >= 0 && r.completed > lastCompletedRec && srcMode === 'replay' && typeof rLoadSessions === 'function') {
      rLoadSessions(false);
    }
    lastCompletedRec = r.completed;
  }
  if (!r || r.state === 'disabled') { $('#rec-box').style.display = 'none'; return; }
  $('#rec-box').style.display = '';
  const dot = $('#rec-dot'), txt = $('#rec-txt'), btn = $('#rec-btn');
  $('#rec-auto').checked = !!r.auto;
  const errTip = r.last_error ? `异常: ${r.last_error}` : '';
  const bufTip = `缓冲 ${r.queue_depth || 0}/${r.queue_cap || 12}` +
    (r.dropped_frames ? ` · 保护跳过 ${r.dropped_frames} 帧` : '') +
    (r.restarts ? ` · 自愈 ${r.restarts} 次` : '') +
    (r.disk_free_gb >= 0 ? ` · 余盘 ${Number(r.disk_free_gb).toFixed(1)} GB` : '');
  txt.title = errTip ? `${errTip}\n${bufTip}` : bufTip;
  if (r.recovering || r.healthy === false) {
    dot.className = 'rec-dot warn';
    txt.innerHTML = `<i class="rec-dot warn" id="rec-dot"></i>录制自愈中…`;
    btn.textContent = r.recording ? '停止录制' : '开始录制';
    btn.classList.toggle('rec', !!r.recording);
  } else if (r.recording) {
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
let hwDismissedSig = '';
if ($('#hw-alert-hide')) {
  $('#hw-alert-hide').onclick = () => {
    const bar = $('#hw-alert');
    if (bar) {
      hwDismissedSig = bar.dataset.sig || '';
      bar.style.display = 'none';
    }
  };
}
function paintHealth(h) {
  const pill = $('#health-pill');
  const bar = $('#hw-alert');
  if (!pill) return;
  if (!h || h.error) {
    pill.className = 'hpill warn';
    pill.innerHTML = '<i></i>服务重连中';
    pill.title = '正在重连后端健康接口，界面将在恢复后自动刷新';
    return;
  }
  const c = h.connection || {}, r = h.recording || {}, p = h.playback || {}, u = h.upload || {};
  const hw = h.hardware || {};
  const hwAlerts = Array.isArray(hw.alerts) ? hw.alerts : [];
  const issues = [];
  let hasErr = (c.configured > 0 && c.online === 0);
  for (const al of hwAlerts) {
    if (al && al.title) issues.push(al.title);
    if (al && al.level === 'error') hasErr = true;
  }
  if (c.configured > 0 && c.online < c.configured) issues.push(`相机重连中(${c.online}/${c.configured})`);
  else if (c.stalled_lanes > 0) issues.push(`${c.stalled_lanes}路相机卡顿`);
  if (r.recovering || r.healthy === false) {
    issues.push((r.disk_free_gb >= 0 && r.disk_free_gb < 2) ? '磁盘空间不足' : '录制自愈中');
  }
  if (p.healthy === false) issues.push('播放连接繁忙');
  const upFresh = u.ts_ms > 0 && Math.abs(Date.now() - u.ts_ms) < 180000;
  if (upFresh && u.consecutive_errors > 0) issues.push('上传重试中');

  const hwParts = [];
  if (hw.nic_matched) {
    hwParts.push(`${hw.nic_name || '相机网卡'} ${hw.nic_up ? ((hw.link_mbps >= 0 ? hw.link_mbps : '?') + ' Mbps') : '已断开'}`);
    if (hw.is_usb && hw.usb_speed) hwParts.push(hw.usb_speed);
    if (hw.nic_up && hw.rx_mbps >= 0) hwParts.push(`入流 ${Number(hw.rx_mbps).toFixed(1)} Mbps`);
  }
  if (hw.real_fps > 0) hwParts.push(`实测 ${Number(hw.real_fps).toFixed(1)}/${Number(hw.target_fps || 30).toFixed(1)} fps`);
  if (hw.reconnects_5m > 0) hwParts.push(`近5分重连 ${hw.reconnects_5m} 次`);

  const lines = [
    `连接: ${c.online ?? '?'}/${c.configured ?? '?'} 在线` +
      (c.stalled_lanes ? `（${c.stalled_lanes} 路暂卡顿顶帧中）` : '') +
      (c.reconnects ? `（累计重连 ${c.reconnects} 次）` : ''),
    `硬件/网络: ${hwAlerts.length ? hwAlerts.map(a => a.title).join(' / ') : '正常'}` +
      (hwParts.length ? `（${hwParts.join(' · ')}）` : ''),
    `录制: ${r.recovering ? '自愈重建中' : r.healthy === false ? '异常保护' : (r.recording ? '录制中' : '正常')}` +
      (r.disk_free_gb >= 0 ? `（余盘 ${Number(r.disk_free_gb).toFixed(1)} GB，缓冲 ${r.queue_depth || 0}/${r.queue_cap || 12}）` : ''),
    `播放: ${p.healthy === false ? '繁忙' : '正常'}（活跃连接 ${p.active_conns || 0}/${p.max_conns || 64}` +
      (p.proxy_active ? '，后台转代理中' : '') + '）',
    `上传: ${upFresh && u.alive ? (u.consecutive_errors > 0 ? '退避重试中' : '运行正常') : '未启动/待机'}` +
      (u.ts_ms > 0 ? `（待传 ${u.pending || 0}，已传 ${u.uploaded || 0}）` : ''),
  ];
  for (const al of hwAlerts) {
    if (al && al.detail) lines.push('硬件提示: ' + al.detail);
  }
  if (r.last_error) lines.push('录制提示: ' + r.last_error);
  if (u.last_error) lines.push('上传提示: ' + u.last_error);
  pill.title = lines.join('\n');

  if (!issues.length) {
    pill.className = 'hpill ok';
    const okLabel = (c.live && c.configured > 1) ? `${c.online}路正常` : '系统正常';
    pill.innerHTML = `<i></i>${okLabel}`;
  } else {
    pill.className = hasErr ? 'hpill err' : 'hpill warn';
    pill.innerHTML = `<i></i>${issues[0]}`;
  }

  if (bar) {
    if (!hwAlerts.length) {
      hwDismissedSig = '';
      bar.dataset.sig = '';
      bar.style.display = 'none';
    } else {
      const sig = hwAlerts.map(a => a.code || a.title).join('+');
      bar.dataset.sig = sig;
      bar.className = (hw.severity === 'error') ? 'err' : '';
      const msgEl = $('#hw-alert-msg');
      if (msgEl) {
        const text = hwAlerts.map(a => `${a.title}：${a.detail}`).join(' ｜ ');
        msgEl.textContent = text;
        msgEl.title = text;
      }
      bar.style.display = (sig === hwDismissedSig) ? 'none' : 'flex';
    }
  }
}
function pollHealth() {
  if (superseded) return;
  fetch('api/health', {cache: 'no-store'}).then(r => r.ok ? r.json() : null)
    .then(h => paintHealth(h))
    .catch(() => paintHealth(null));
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

// ── 连接初始化与自愈看门狗 ────────────────────────────────────────────────
function stream(img, url) {
  if (superseded || srcMode !== 'live') return;
  let st = imgState.get(img);
  if (!st) { st = {backoff: 1000, timer: 0, url, startedAt: 0}; imgState.set(img, st); }
  st.url = url;
  if (st.timer) { clearTimeout(st.timer); st.timer = 0; }
  const loadNow = () => {
    if (superseded || srcMode !== 'live') return;
    st.startedAt = performance.now();
    img.src = withPage(url + '?t=' + Date.now());
  };
  img.onload = () => { st.backoff = 1000; };
  img.onerror = () => {
    if (superseded || srcMode !== 'live' || !img.getAttribute('src')) return;
    checkPageLease();
    const wait = st.backoff;
    st.backoff = Math.min(5000, Math.round(st.backoff * 1.6));
    if (st.timer) clearTimeout(st.timer);
    st.timer = setTimeout(() => { st.timer = 0; loadNow(); }, wait);
  };
  loadNow();
}
function liveWatchdogTick() {
  if (superseded || !meta || srcMode !== 'live') return;
  const now = performance.now();
  if (!es && !sseRetryTimer) {
    connectLiveStats();
  } else if (es && lastStatsAt > 0 && now - lastStatsAt > 6500) {
    // 僵尸 SSE 连接（对端重启/网络半开未触发 onerror）：主动断开并指数退避重建
    es.close();
    es = null;
    hud.textContent = '实时数据静默，正在重连…';
    checkPageLease();
    scheduleLiveStatsReconnect();
  }
  for (const [img, url, need] of [[cv, 'canvas.mjpg', true], [fv, 'follow.mjpg', viewMode === 'solo']]) {
    if (!need) continue;
    const st = imgState.get(img);
    if (!img.getAttribute('src')) {
      stream(img, url);
    } else if (st && !st.timer && img.naturalWidth === 0 && now - st.startedAt > 7000) {
      stream(img, url);
    }
  }
}

applyLayout('live', 'pan');
let bootBackoff = 1000;
function bootDashboard() {
  if (superseded) return;
  claimPage().then(() => {
    apiFetch('api/update/status').then(r => r.json()).then(u => {
      if (u && u.supported) $('#upd').style.display = '';
    }).catch(() => {});
    if (!pollTimer) { pollRec(); pollTimer = setInterval(pollRec, 1000); }
    if (!healthTimer) { pollHealth(); healthTimer = setInterval(pollHealth, 3000); }
    if (!watchTimer) { watchTimer = setInterval(liveWatchdogTick, 2000); }
    return apiFetch('meta').then(r => r.json());
  }).then(m => {
    if (superseded) return;
    bootBackoff = 1000;
    meta = m;
    document.title = `泳池实时分析 ${m.w}x${m.h}`;
    if (srcMode === 'live') {
      stream(cv, 'canvas.mjpg');
      if (viewMode === 'solo') stream(fv, 'follow.mjpg');
      connectLiveStats();
    }
    if (!renderLoopStarted) { renderLoopStarted = true; render(); }
  }).catch(() => {
    if (superseded) return;
    hud.textContent = '等待服务就绪，自动重试中…';
    const wait = bootBackoff;
    bootBackoff = Math.min(5000, Math.round(bootBackoff * 1.5));
    setTimeout(bootDashboard, wait);
  });
}
bootDashboard();
)JS"
R"JS(
// ── LiDAR 风格日历组件（左右切有数据日期 + 弹出月历网格 + 有数据蓝点）───────
const CAL_PAD = n => String(n).padStart(2, '0');
const CAL_ISO_DAY = /^((?:19|20)\d{2})-(\d{2})-(\d{2})$/;
const CAL_ISO_MONTH = /^((?:19|20)\d{2})-(0[1-9]|1[0-2])$/;
const calDaysInMonth = (y, m) => new Date(Date.UTC(y, m, 0)).getUTCDate();
function calValidDay(day) {
  const m = CAL_ISO_DAY.exec(day);
  if (!m) return false;
  const y = +m[1], mo = +m[2], d = +m[3];
  return mo >= 1 && mo <= 12 && d >= 1 && d <= calDaysInMonth(y, mo);
}
function sessionDayFromId(sid) {
  const m = /^((?:19|20)\d{2})(\d{2})(\d{2})/.exec(String(sid || ''));
  if (!m) return '';
  const v = `${m[1]}-${m[2]}-${m[3]}`;
  return calValidDay(v) ? v : '';
}
class SessionCalendar {
  constructor(host, onSelectDay) {
    this.host = host;
    this.onSelectDay = onSelectDay;
    this.day = null;
    const now = new Date();
    this.month = `${now.getFullYear()}-${CAL_PAD(now.getMonth() + 1)}`;
    this.counts = new Map();
    this.days = [];
    this.userSelected = false;
    host.innerHTML =
      '<button type="button" data-cal-prev title="上一个有数据的日期" aria-label="上一个有数据的日期">‹</button>' +
      '<details class="session-calendar-menu">' +
        '<summary data-cal-toggle aria-label="按日期查看会话">暂无录制</summary>' +
        '<div class="session-calendar-popup">' +
          '<div class="session-calendar-month-bar">' +
            '<button type="button" data-cal-mback aria-label="上个月">‹</button>' +
            '<input type="month" min="1900-01" max="2099-12" data-cal-month aria-label="选择年月">' +
            '<button type="button" data-cal-mfwd aria-label="下个月">›</button>' +
          '</div>' +
          '<div class="session-calendar-weekdays" aria-hidden="true"><span>一</span><span>二</span><span>三</span><span>四</span><span>五</span><span>六</span><span>日</span></div>' +
          '<div class="session-calendar-days" role="group" aria-label="选择日期"></div>' +
        '</div>' +
      '</details>' +
      '<button type="button" data-cal-next title="下一个有数据的日期" aria-label="下一个有数据的日期">›</button>';
    const q = s => host.querySelector(s);
    this.prevBtn = q('[data-cal-prev]');
    this.nextBtn = q('[data-cal-next]');
    this.menu = q('.session-calendar-menu');
    this.toggle = q('[data-cal-toggle]');
    this.popup = q('.session-calendar-popup');
    this.mBack = q('[data-cal-mback]');
    this.mFwd = q('[data-cal-mfwd]');
    this.mInput = q('[data-cal-month]');
    this.grid = q('.session-calendar-days');

    this.toggle.addEventListener('click', e => { if (!this.counts.size) e.preventDefault(); });
    this.prevBtn.addEventListener('click', () => this.choose(this.previousDay()));
    this.nextBtn.addEventListener('click', () => this.choose(this.nextDay()));
    this.mBack.addEventListener('click', () => this.moveMonth(-1));
    this.mFwd.addEventListener('click', () => this.moveMonth(1));
    this.mInput.addEventListener('change', () => {
      if (CAL_ISO_MONTH.test(this.mInput.value)) this.month = this.mInput.value;
      this.renderMonth();
    });
    this.grid.addEventListener('click', e => {
      const btn = e.target.closest('[data-cal-day]');
      if (btn) this.choose(btn.dataset.calDay);
    });
    this.menu.addEventListener('keydown', e => {
      if (e.key === 'Escape' && this.menu.open) {
        e.preventDefault(); e.stopPropagation();
        this.menu.open = false; this.toggle.focus();
      }
    });
    document.addEventListener('click', e => {
      if (this.menu.open && !this.menu.contains(e.target)) this.menu.open = false;
    });
    this.menu.addEventListener('toggle', () => {
      this.popup.style.visibility = '';
      if (this.menu.open) this.positionPopup();
    });
    addEventListener('resize', () => { if (this.menu.open) this.positionPopup(); });
  }
  positionPopup() {
    const vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
    const a = this.toggle.getBoundingClientRect();
    const edge = 6, gap = 4;
    if (!a.width || a.bottom <= 0 || a.top >= vh) { this.menu.open = false; return; }
    const pw = this.popup.getBoundingClientRect().width || 288;
    const ph = this.popup.scrollHeight + 4;
    const below = Math.max(0, vh - a.bottom - edge - gap);
    const above = Math.max(0, a.top - edge - gap);
    const up = ph > below && above > below;
    const left = a.left + pw + edge <= vw ? a.left : a.right - pw;
    Object.assign(this.popup.style, {
      left: Math.max(edge, Math.min(left, vw - pw - edge)) + 'px',
      top: (up ? a.top - gap - Math.min(ph, above) : a.bottom + gap) + 'px',
      maxHeight: (up ? above : below) + 'px',
      visibility: 'visible'
    });
  }
  previousDay() {
    if (!this.days.length) return undefined;
    if (!this.day) return this.days[this.days.length - 1];
    for (let i = this.days.length - 1; i >= 0; i--) if (this.days[i] < this.day) return this.days[i];
    return undefined;
  }
  nextDay() {
    if (!this.days.length || !this.day) return undefined;
    for (let i = 0; i < this.days.length; i++) if (this.days[i] > this.day) return this.days[i];
    return undefined;
  }
  update(days, preferred) {
    const counts = new Map();
    for (const d of days) {
      const k = calValidDay(d) ? d : '';
      counts.set(k, (counts.get(k) || 0) + 1);
    }
    this.counts = counts;
    this.days = [...counts.keys()].filter(Boolean).sort();
    const prev = this.day;
    if (!counts.size) {
      this.day = null;
      this.userSelected = false;
      this.menu.open = false;
    } else if (preferred && counts.has(preferred)) {
      this.day = preferred;
    } else if (this.day === null || (!this.userSelected && !counts.has(this.day))) {
      this.day = this.days.length ? this.days[this.days.length - 1] : '';
    }
    if (this.day && prev !== this.day) this.month = this.day.slice(0, 7);
    this.render();
  }
  select(day) {
    if (!this.counts.size || !calValidDay(day)) return;
    this.day = day;
    this.month = day.slice(0, 7);
    this.render();
  }
  choose(day) {
    if (!day || !calValidDay(day)) { this.menu.open = false; return; }
    if (this.day === day) { this.menu.open = false; return; }
    this.day = day;
    this.month = day.slice(0, 7);
    this.userSelected = true;
    this.menu.open = false;
    this.render();
    this.onSelectDay(day);
  }
  moveMonth(delta) {
    const [y, m] = this.month.split('-').map(Number);
    const t = new Date(Date.UTC(y, m - 1 + delta, 1));
    if (t.getUTCFullYear() < 1900 || t.getUTCFullYear() > 2099) return;
    this.month = `${t.getUTCFullYear()}-${CAL_PAD(t.getUTCMonth() + 1)}`;
    this.renderMonth();
  }
  render() {
    const empty = !this.counts.size;
    const cnt = this.day !== null ? (this.counts.get(this.day) || 0) : 0;
    const lbl = empty ? '暂无录制' : `${this.day || '日期未知'} · ${cnt} 条`;
    this.toggle.textContent = lbl;
    this.toggle.setAttribute('aria-disabled', String(empty));
    this.prevBtn.disabled = !this.previousDay();
    this.nextBtn.disabled = !this.nextDay();
    this.renderMonth();
  }
  renderMonth() {
    this.mInput.value = this.month;
    this.mBack.disabled = this.month === '1900-01';
    this.mFwd.disabled = this.month === '2099-12';
    const [y, m] = this.month.split('-').map(Number);
    const indent = (new Date(Date.UTC(y, m - 1, 1)).getUTCDay() + 6) % 7;
    const frag = document.createDocumentFragment();
    for (let i = 0; i < indent; i++) frag.append(document.createElement('span'));
    const total = calDaysInMonth(y, m);
    for (let d = 1; d <= total; d++) {
      const day = `${this.month}-${CAL_PAD(d)}`;
      const cnt = this.counts.get(day) || 0;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.dataset.calDay = day;
      btn.classList.toggle('has-data', cnt > 0);
      btn.setAttribute('aria-pressed', String(day === this.day));
      btn.title = cnt ? `${day} · ${cnt} 条会话` : `${day} · 当天没有录制`;
      btn.textContent = String(d);
      frag.append(btn);
    }
    this.grid.replaceChildren(frag);
    if (this.menu.open) this.positionPopup();
  }
}

// ── 录像回放引擎（硬件硬解代理 + 零卡顿叠加层 + 点击会话即刻自动播放）──────
)JS"
R"JS(const rv = $('#rv'), ro = $('#ro'), rfv = $('#rfv'), rfo = $('#rfo');
const rplay = $('#rplay'), rseek = $('#rseek'), rtime = $('#rtime'), rrate = $('#rrate');
const rsessSel = $('#rsess-sel'), rsessPrev = $('#rsess-prev'), rsessNext = $('#rsess-next');
const R_CHUNK = 300, R_MAX_CHUNKS = 16;
let rSessions = [], rDaySessions = [], rCur = null, rSummary = null, rSel = -1;
let rCache = new Map(), rInflight = new Map(), rChunkRetry = new Map();
let rTotalFrames = 0, rFollowX = null, rFollowY = null;
let rLastPanelAt = 0, rRafId = 0, rVfcToken = 0, rAutoPlaySeq = 0;
let rSeeking = false, rProxyTimer = 0, rProxyMode = '', rProxyErrs = 0;
let rVideoErrs = 0, rStallTimer = 0, rRecoverTimer = 0, rRecoverMsg = '';

const rCal = new SessionCalendar($('#rcal'), day => {
  rRefreshDayPicker(day);
  if (rDaySessions.length) rOpenSession(rDaySessions[0], {autoPlay: true});
  else rShowEmptyDay(day);
});

function fmtSec(sec) {
  if (!isFinite(sec) || sec < 0) return '0:00.0';
  const m = Math.floor(sec / 60), s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${m}:${s}`;
}
function fmtClock(sid) {
  if (!sid || sid.length < 15) return sid || '';
  return `${sid.slice(9,11)}:${sid.slice(11,13)}:${sid.slice(13,15)}`;
}
function fmtSid(sid) {
  if (!sid || sid.length < 15) return sid || '';
  return `${sid.slice(4,6)}-${sid.slice(6,8)} ${fmtClock(sid)}`;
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
// 叠加层与 analysis.jsonl 永远使用原画逻辑坐标（如 5002x2102），与是否切到 2560p 流畅代理完全解耦
function rCanonicalDims() {
  const w = (rCur && rCur.meta && rCur.meta.width) || (meta && meta.w) || rv.videoWidth || 5002;
  const h = (rCur && rCur.meta && rCur.meta.height) || (meta && meta.h) || rv.videoHeight || 2102;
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
    .then(r => { if (!r.ok) throw new Error('chunk_http_' + r.status); return r.json(); })
    .then(data => {
      rInflight.delete(start);
      rChunkRetry.delete(start);
      if (!data || !rCur || rCur.id !== sid) return;
      if (typeof data.total === 'number' && data.total > 0) rTotalFrames = data.total;
      const arr = (data.frames || []).map(adaptRecFrame);
      if (rCache.size >= R_MAX_CHUNKS) {
        const oldest = rCache.keys().next().value;
        rCache.delete(oldest);
      }
      rCache.set(start, arr);
      if (srcMode === 'replay') rDraw(true);
    })
    .catch(() => {
      rInflight.delete(start);
      if (superseded || !rCur || rCur.id !== sid || srcMode !== 'replay') return;
      const n = (rChunkRetry.get(start) || 0) + 1;
      if (n <= 3) {
        rChunkRetry.set(start, n);
        setTimeout(() => {
          if (!superseded && rCur && rCur.id === sid && srcMode === 'replay') rEnsureChunk(start);
        }, 1000 * (1 << (n - 1)));
      }
    });
  rInflight.set(start, p);
}
function rGetFrame(idx) {
  if (!rCur || !rCur.has_analysis) return null;
  const start = Math.floor(idx / R_CHUNK) * R_CHUNK;
  const chunk = rCache.get(start);
  if (!chunk) { rEnsureChunk(idx); return null; }
  if (idx - start >= R_CHUNK - 60 && start + R_CHUNK < rTotalFrames) {
    rEnsureChunk(start + R_CHUNK);
  }
  return chunk[idx - start] || null;
}

function rSessionOptionText(s) {
  const m = s.meta || {};
  const trig = m.trigger === 'manual' ? '手动' : '自动';
  const seg = (m.segment_index > 1 || m.next_session_id) ? ` · 第${m.segment_index || 1}段` : '';
  const mb = (s.video_bytes / 1048576).toFixed(1);
  return `${fmtClock(s.id)}${seg} · ${trig} · ${fmtSec(m.duration_sec || 0)} · ${mb} MB`;
}
function rUpdateStepperBtns() {
  const idx = rsessSel.selectedIndex;
  const ok = !rsessSel.disabled && rDaySessions.length > 0 && idx >= 0;
  rsessPrev.disabled = !ok || idx <= 0;
  rsessNext.disabled = !ok || idx >= rDaySessions.length - 1;
}
function rRefreshDayPicker(day) {
  rDaySessions = day ? rSessions.filter(s => s.day === day) : rSessions.slice();
  if (!rDaySessions.length) {
    rsessSel.innerHTML = `<option value="">（${day ? day + ' 当天没有录制' : '暂无已录制会话'}）</option>`;
    rsessSel.disabled = true;
    rUpdateStepperBtns();
    return;
  }
  const activeId = rCur && rDaySessions.some(s => s.id === rCur.id) ? rCur.id : rDaySessions[0].id;
  rsessSel.innerHTML = rDaySessions.map(s =>
    `<option value="${s.id}"${s.id === activeId ? ' selected' : ''}>${rSessionOptionText(s)}</option>`
  ).join('');
  rsessSel.disabled = false;
  rUpdateStepperBtns();
}
function rShowEmptyDay(day) {
  rCancelProxyPoll();
  rAutoPlaySeq++;
  rVfcToken++;
  rv.pause();
  rv.removeAttribute('src');
  rv.load();
  rCur = null;
  rSummary = null;
  rSel = -1;
  $('#rprev-seg').style.display = 'none';
  $('#rnext-seg').style.display = 'none';
  $('#rclr').style.display = 'none';
  $('#rtip').textContent = day ? `${day} 当天暂无录像，可点左右箭头切换有数据的日期` : '暂无已录制会话';
  $('#rtip').style.display = '';
  $('#rnav-meta').textContent = day ? `${day} · 0 条` : '暂无录像';
  $('#rstat-tag').textContent = '未选场次';
  $('#rinfo-live').innerHTML = '';
  $('#rinfo-swimmers').innerHTML = '';
  rplay.textContent = '播放';
  rseek.value = 0;
  rtime.textContent = '0:00.0 / 0:00.0 · 帧 0/0';
}

function rLoadSessions(autoPick) {
  apiFetch('api/recordings').then(r => r.json()).then(data => {
    rSessions = ((data && data.sessions) || []).map(s => Object.assign({}, s, {day: sessionDayFromId(s.id)}));
    const preferredDay = rCur ? rCur.day : undefined;
    rCal.update(rSessions.map(s => s.day), preferredDay);
    rRefreshDayPicker(rCal.day);
    if (!rSessions.length) {
      rShowEmptyDay('');
      return;
    }
    if (autoPick && !rCur && rDaySessions.length) {
      rOpenSession(rDaySessions[0], {autoPlay: true});
    } else if (rCur) {
      const updated = rSessions.find(s => s.id === rCur.id);
      if (updated) {
        rCur.has_playback = updated.has_playback;
        rsessSel.value = rCur.id;
        rUpdateStepperBtns();
      }
    }
  }).catch(() => {});
}
function rCancelProxyPoll() {
  if (rProxyTimer) { clearTimeout(rProxyTimer); rProxyTimer = 0; }
  rProxyErrs = 0;
}
function rClearRecoveryTimers() {
  if (rStallTimer) { clearTimeout(rStallTimer); rStallTimer = 0; }
  if (rRecoverTimer) { clearTimeout(rRecoverTimer); rRecoverTimer = 0; }
  rRecoverMsg = '';
}
function rReloadVideoAt(sid, file, curT, wasPlaying, retryTag) {
  if (!rCur || rCur.id !== sid || srcMode !== 'replay' || superseded) return;
  const rate = parseFloat(rrate.value) || 1;
  const playSeq = ++rAutoPlaySeq;
  rv.defaultPlaybackRate = rate;
  const suffix = retryTag ? `?r=${retryTag}` : '';
  rv.src = withPage(`api/recordings/${sid}/${file}${suffix}`);
  rv.load();
  rv.playbackRate = rate;
  const restore = () => {
    if (!rCur || rCur.id !== sid) return;
    if (curT > 0.05 && isFinite(rv.duration)) rv.currentTime = Math.min(curT, Math.max(0, rv.duration - 0.05));
    if (wasPlaying && playSeq === rAutoPlaySeq && srcMode === 'replay') {
      rv.play().then(() => { if (playSeq === rAutoPlaySeq) rAutoPlaySeq++; }).catch(() => {});
    }
    rDraw(true);
  };
  rv.addEventListener('loadedmetadata', restore, {once: true});
}
function rHotSwapToProxy(sid) {
  if (!rCur || rCur.id !== sid || srcMode !== 'replay') return;
  const wasPlaying = !rv.paused && !rv.ended;
  const curT = rv.currentTime || 0;
  rProxyMode = 'proxy';
  rCur.has_playback = true;
  rReloadVideoAt(sid, 'playback.mp4', curT, wasPlaying, 0);
  rPaintNavMeta(rGetFrame(rFrameIdx()));
}
function rEnsurePlaybackProxy(sess) {
  rCancelProxyPoll();
  if (!sess || sess.has_playback || superseded) return;
  const sid = sess.id;
  const poll = () => {
    if (!rCur || rCur.id !== sid || srcMode !== 'replay' || superseded) return;
    apiFetch(`api/recordings/${sid}/prepare_playback`, {method: 'POST'})
      .then(r => { if (!r.ok) throw new Error('proxy_http_' + r.status); return r.json(); })
      .then(res => {
        rProxyErrs = 0;
        if (!res || !rCur || rCur.id !== sid) return;
        if (res.status === 'ready') {
          rHotSwapToProxy(sid);
        } else if (res.status === 'building') {
          rProxyMode = 'building';
          rPaintNavMeta(rGetFrame(rFrameIdx()));
          rProxyTimer = setTimeout(poll, 1500);
        } else {
          rProxyMode = 'orig';
          rPaintNavMeta(rGetFrame(rFrameIdx()));
        }
      }).catch(() => {
        if (!rCur || rCur.id !== sid || srcMode !== 'replay' || superseded) return;
        if (++rProxyErrs <= 10) {
          rProxyTimer = setTimeout(poll, 2500);
        } else {
          rProxyMode = 'orig';
          rPaintNavMeta(rGetFrame(rFrameIdx()));
        }
      });
  };
  poll();
}

function rPaintSwimmerList() {
  const box = $('#rinfo-swimmers');
  const tracks = (rSummary && rSummary.tracks) || {};
  const entries = Object.entries(tracks).sort((a, b) => (a[1].lane - b[1].lane) || (a[1].slot - b[1].slot));
  if (!entries.length) {
    box.innerHTML = '<div style="color:var(--dim);font-size:12px">在全景画面点击任意运动员，即可展开近景跟随</div>';
    return;
  }
  box.innerHTML = '<h2 class="sub" style="margin-top:6px">本场泳者（点击放大跟随）</h2>' +
    entries.map(([tid, tr]) => {
      const id = Number(tid), on = id === rSel ? ' on' : '';
      return `<div class="swrow${on}" data-tid="${id}">
        <span><i class="swdot" style="background:${idColor(id)}"></i>${ptag(tr.lane || 0, tr.slot || 0, '泳者')}</span>
        <span style="color:var(--dim);font-variant-numeric:tabular-nums">${tr.strokes} 划 · 峰 ${num(tr.vmax)} m/s</span>
      </div>`;
    }).join('');
}
function rSetFollow(id) {
  rSel = id;
  rFollowX = rFollowY = null;
  $('#rclr').style.display = id >= 0 ? '' : 'none';
  $('#rftip').style.display = id >= 0 ? 'none' : '';
  for (const el of document.querySelectorAll('#rinfo-swimmers .swrow')) {
    el.classList.toggle('on', Number(el.dataset.tid) === rSel);
  }
  if (id >= 0 && viewMode !== 'solo') {
    applyLayout('replay', 'solo');
    return;
  }
  rDraw(true);
}
function rOpenSession(sess, opts) {
  if (!sess) return;
  const o = opts || {};
  rCancelProxyPoll();
  rClearRecoveryTimers();
  rVideoErrs = 0;
  const playSeq = ++rAutoPlaySeq;
  rVfcToken++;
  rv.pause();
  rCur = sess;
  rSummary = null;
  rCache.clear();
  rInflight.clear();
  rChunkRetry.clear();
  rTotalFrames = (sess.meta && sess.meta.frames) || 0;
  if (sess.day && rCal.day !== sess.day) {
    rCal.select(sess.day);
    rRefreshDayPicker(sess.day);
  }
  if (rsessSel.value !== sess.id) rsessSel.value = sess.id;
  rUpdateStepperBtns();

  if (!o.keepFollow) {
    rSel = -1;
    rFollowX = rFollowY = null;
    $('#rclr').style.display = 'none';
    $('#rftip').style.display = '';
  } else {
    rFollowX = rFollowY = null;
  }
  const m = sess.meta || {};
  $('#rprev-seg').style.display = m.prev_session_id ? '' : 'none';
  $('#rnext-seg').style.display = m.next_session_id ? '' : 'none';
  $('#rtip').style.display = 'none';
  const segLabel = (m.segment_index > 1 || m.next_session_id) ? ` · 第${m.segment_index || 1}段` : '';
  $('#rstat-tag').textContent = fmtSid(sess.id) + segLabel;
  rplay.textContent = '播放';
  rseek.value = 0;

  const rate = parseFloat(rrate.value) || 1;
  rv.defaultPlaybackRate = rate;
  const useProxy = !!sess.has_playback;
  rProxyMode = useProxy ? 'proxy' : 'building';
  rv.src = withPage(`api/recordings/${sess.id}/${useProxy ? 'playback.mp4' : 'video.mp4'}`);
  rv.load();
  rv.playbackRate = rate;
  if (o.autoPlay !== false) {
    const tryPlay = () => {
      if (playSeq !== rAutoPlaySeq || !rCur || rCur.id !== sess.id || srcMode !== 'replay') return;
      rv.play().then(() => {
        if (playSeq === rAutoPlaySeq) rAutoPlaySeq++;
      }).catch(() => {});
    };
    tryPlay();
    rv.addEventListener('canplay', tryPlay, {once: true});
  }
  if (!useProxy) rEnsurePlaybackProxy(sess);
  rPaintNavMeta(null);
  rPaintSwimmerList();
  if (sess.has_analysis) rEnsureChunk(0);
  if (sess.has_summary) {
    apiFetch(`api/recordings/${sess.id}/summary.json`).then(r => r.ok ? r.json() : null)
      .then(s => {
        if (rCur && rCur.id === sess.id) {
          rSummary = s;
          rPaintSwimmerList();
          rDraw(true);
        }
      })
      .catch(() => {});
  }
}
function rJumpSegment(targetSid, autoPlay) {
  if (!targetSid) return;
  const hit = rSessions.find(s => s.id === targetSid);
  if (hit) { rOpenSession(hit, {keepFollow: true, autoPlay: autoPlay !== false}); return; }
  apiFetch('api/recordings').then(r => r.json()).then(data => {
    rSessions = ((data && data.sessions) || []).map(s => Object.assign({}, s, {day: sessionDayFromId(s.id)}));
    const h2 = rSessions.find(s => s.id === targetSid);
    if (h2) {
      rCal.update(rSessions.map(s => s.day), h2.day);
      rRefreshDayPicker(rCal.day);
      rOpenSession(h2, {keepFollow: true, autoPlay: autoPlay !== false});
    }
  }).catch(() => {});
}

function rFollowCrop(p, cw, ch, snap) {
)JS"
R"JS(  const G = meta ? meta.grid : {margin: 0.5, pitch: 2.5, lanes: 8};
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
function rPaintNavMeta(fr) {
  if (!rCur) return;
  const n = fr ? `${fr.n} 人` : '—';
  const fps = num(rFps(), 1) + ' fps';
  const pill = rRecoverMsg
    ? `<span class="pill busy">${rRecoverMsg}</span>`
    : rProxyMode === 'proxy'
    ? '<span class="pill ok">流畅硬解</span>'
    : rProxyMode === 'building'
    ? '<span class="pill busy">生成流畅缓存…</span>'
    : '';
  $('#rnav-meta').innerHTML = `${n} · ${fps}${pill}`;
}
function rPaintLiveMetrics(fr) {
  if (viewMode !== 'solo' || !rCur) return;
  const box = $('#rinfo-live');
  const m = rCur.meta || {};
  const persons = fr ? fr.p : [];
  const curP = rSel >= 0 ? persons.find(q => q.id === rSel) : null;
  const tracks = (rSummary && rSummary.tracks) || {};
  let html = `<div class="kv">
    ${row('当前帧人数', fr ? fr.n : '—')}
    ${row('录像帧率', num(rFps(), 2) + ' fps')}
    ${(m.segment_index > 1 || m.next_session_id) ? row('连续场次', `第 ${m.segment_index || 1} 段 · ${fmtSec((m.run_elapsed_offset_s || 0) + (rv.currentTime || 0))}`) : ''}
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
  box.innerHTML = html;
}
function rDraw(forcePanel, mediaTime) {
  if (srcMode !== 'replay' || !rCur) return;
  try {
    const dims = rCanonicalDims();
    const idx = rFrameIdx(mediaTime);
    const dur = isFinite(rv.duration) && rv.duration > 0 ? rv.duration : ((rCur.meta && rCur.meta.duration_sec) || 0);
    const curT = (typeof mediaTime === 'number' && isFinite(mediaTime)) ? mediaTime : (rv.currentTime || 0);
    if (!rSeeking && dur > 0) rseek.value = Math.round(Math.min(1, curT / dur) * 1000);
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

    if (viewMode === 'solo') {
      const fbox = $('#rfstage');
      const vg = prep(rfv, fbox), og = prep(rfo, fbox);
      if (rSel >= 0) {
        const p = fr ? fr.p.find(q => q.id === rSel) : null;
        if (p) {
          const rc = rFollowCrop(p, dims.w, dims.h, rv.paused);
          const fit = fitRect(fbox, rc[2], rc[3]);
          if (rv.readyState >= 2 && rv.videoWidth > 0 && rv.videoHeight > 0) {
            const sx = rv.videoWidth / dims.w, sy = rv.videoHeight / dims.h;
            vg.drawImage(rv, rc[0] * sx, rc[1] * sy, rc[2] * sx, rc[3] * sy,
                         fit.x, fit.y, rc[2] * fit.s, rc[3] * fit.s);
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
    }
    const now = performance.now();
    if (forcePanel || now - rLastPanelAt >= 200) {
      rPaintNavMeta(fr);
      rPaintLiveMetrics(fr);
      rLastPanelAt = now;
    }
  } catch {}
}
function rScheduleFrame(token) {
  if (srcMode !== 'replay' || rv.paused || rv.ended || token !== rVfcToken) return;
  if (typeof rv.requestVideoFrameCallback === 'function') {
    rv.requestVideoFrameCallback((_now, info) => {
      if (token !== rVfcToken) return;
      rDraw(false, info.mediaTime);
      rScheduleFrame(token);
    });
  } else {
    rRafId = requestAnimationFrame(() => {
      if (token !== rVfcToken) return;
      rDraw(false);
      rScheduleFrame(token);
    });
  }
}
function rSeekBy(deltaSec) {
  if (!rCur) return;
  rAutoPlaySeq++;
  rv.pause();
  const dur = isFinite(rv.duration) ? rv.duration : ((rCur.meta && rCur.meta.duration_sec) || 0);
  rv.currentTime = Math.max(0, Math.min(dur, (rv.currentTime || 0) + deltaSec));
}
function rStepSession(delta) {
  if (rsessSel.disabled || !rDaySessions.length) return;
  const nextIdx = rsessSel.selectedIndex + delta;
  if (nextIdx < 0 || nextIdx >= rDaySessions.length) return;
  rsessSel.selectedIndex = nextIdx;
  rOpenSession(rDaySessions[nextIdx], {autoPlay: true});
}
function rOnEnter() { rLoadSessions(true); }
function rOnViewChange() {
  if (viewMode === 'solo' && rSel < 0 && rCur) {
    // 切到个人视图时自动选中当前帧首位泳者（若暂无则保持提示）
    const fr = rGetFrame(rFrameIdx());
    if (fr && fr.p.length) { rSetFollow(fr.p[0].id); return; }
  }
  rDraw(true);
}
function rOnLeave() {
  rCancelProxyPoll();
  rClearRecoveryTimers();
  rAutoPlaySeq++;
  rVfcToken++;
  rv.pause();
  cancelAnimationFrame(rRafId);
}
function rStopAll() {
  rOnLeave();
  rv.removeAttribute('src');
  rv.load();
}

$('#rrefresh').onclick = () => rLoadSessions(false);
rsessPrev.onclick = () => rStepSession(-1);
rsessNext.onclick = () => rStepSession(1);
rsessSel.onchange = () => {
  const hit = rDaySessions.find(s => s.id === rsessSel.value);
  if (hit) rOpenSession(hit, {autoPlay: true});
};
$('#rinfo-swimmers').onclick = e => {
  const rowEl = e.target.closest('.swrow');
  if (!rowEl) return;
  const tid = Number(rowEl.dataset.tid);
  rSetFollow(tid === rSel ? -1 : tid);
};
$('#rclr').onclick = () => rSetFollow(-1);
$('#rprev-seg').onclick = () => { if (rCur && rCur.meta && rCur.meta.prev_session_id) rJumpSegment(rCur.meta.prev_session_id, true); };
$('#rnext-seg').onclick = () => { if (rCur && rCur.meta && rCur.meta.next_session_id) rJumpSegment(rCur.meta.next_session_id, true); };
ro.onclick = e => {
  if (!rCur) return;
  const fr = rGetFrame(rFrameIdx());
  if (!fr || !fr.p.length) return;
  const dims = rCanonicalDims(), box = $('#rstage'), r = fitRect(box, dims.w, dims.h), b = box.getBoundingClientRect();
  const x = (e.clientX - b.left - r.x) / r.s, y = (e.clientY - b.top - r.y) / r.s;
  let hit = -1, best = Infinity;
  for (const p of fr.p) {
    if (x < p.b[0] || x > p.b[2] || y < p.b[1] || y > p.b[3]) continue;
    const area = (p.b[2] - p.b[0]) * (p.b[3] - p.b[1]);
    if (area < best) { best = area; hit = p.id; }
  }
  rSetFollow(hit);
};
rplay.onclick = () => {
  if (!rCur) return;
  rAutoPlaySeq++;
  if (rv.paused) rv.play().catch(() => {});
  else rv.pause();
};
$('#rback5').onclick = () => rSeekBy(-5);
$('#rfwd5').onclick  = () => rSeekBy(5);
$('#rprev').onclick  = () => rSeekBy(-1 / rFps());
$('#rnext').onclick  = () => rSeekBy(1 / rFps());
rrate.onchange = () => {
  const r = parseFloat(rrate.value) || 1;
  rv.defaultPlaybackRate = r;
  rv.playbackRate = r;
};
rseek.addEventListener('pointerdown', () => { rSeeking = true; });
addEventListener('pointerup', () => { rSeeking = false; });
rseek.oninput = () => {
  if (!rCur || !isFinite(rv.duration) || rv.duration <= 0) return;
  rv.currentTime = (Number(rseek.value) / 1000) * rv.duration;
};
rv.addEventListener('play', () => {
  rplay.textContent = '暂停';
  const tok = ++rVfcToken;
  rScheduleFrame(tok);
});
rv.addEventListener('pause', () => {
  rVfcToken++;
  rplay.textContent = '播放';
  rDraw(true);
});
rv.addEventListener('ended', () => {
  rVfcToken++;
  rplay.textContent = '播放';
  rDraw(true);
  if (srcMode === 'replay' && rCur && rCur.meta && rCur.meta.next_session_id) {
    rJumpSegment(rCur.meta.next_session_id, true);
  }
});
rv.addEventListener('loadedmetadata', () => { rDraw(true); });
rv.addEventListener('seeked', () => { rClearRecoveryTimers(); rFollowX = rFollowY = null; rDraw(true); });
rv.addEventListener('playing', () => {
  rVideoErrs = 0;
  if (rStallTimer) { clearTimeout(rStallTimer); rStallTimer = 0; }
  if (rRecoverMsg) { rRecoverMsg = ''; rPaintNavMeta(rGetFrame(rFrameIdx())); }
});
rv.addEventListener('canplay', () => {
  if (rRecoverMsg) { rRecoverMsg = ''; rPaintNavMeta(rGetFrame(rFrameIdx())); }
});
rv.addEventListener('error', () => {
  if (superseded || srcMode !== 'replay' || !rCur || !rv.getAttribute('src')) return;
  const sid = rCur.id, curT = rv.currentTime || 0, wasPlaying = !rv.paused && !rv.ended;
  checkPageLease();
  if (rProxyMode === 'proxy') {
    // 流畅代理读取或解码失败：立刻无缝回退到原画 video.mp4，绝不黑屏卡死
    rProxyMode = 'orig';
    rCur.has_playback = false;
    rRecoverMsg = '已切回原画恢复…';
    rPaintNavMeta(rGetFrame(rFrameIdx()));
    rReloadVideoAt(sid, 'video.mp4', curT, wasPlaying, Date.now());
    return;
  }
  if (rVideoErrs < 3) {
    const n = ++rVideoErrs;
    rRecoverMsg = `回放重连中(${n}/3)…`;
    rPaintNavMeta(rGetFrame(rFrameIdx()));
    const delay = n === 1 ? 800 : n === 2 ? 2000 : 4000;
    if (rRecoverTimer) clearTimeout(rRecoverTimer);
    rRecoverTimer = setTimeout(() => {
      rRecoverTimer = 0;
      rReloadVideoAt(sid, 'video.mp4', curT, wasPlaying, Date.now());
    }, delay);
  } else {
    rRecoverMsg = '视频加载失败，点刷新或切场次重试';
    rPaintNavMeta(rGetFrame(rFrameIdx()));
  }
});
function rArmStallWatchdog() {
  if (superseded || srcMode !== 'replay' || !rCur || rv.paused || rv.ended || rStallTimer) return;
  const sid = rCur.id, snapT = rv.currentTime || 0;
  rStallTimer = setTimeout(() => {
    rStallTimer = 0;
    if (superseded || srcMode !== 'replay' || !rCur || rCur.id !== sid || rv.paused || rv.ended) return;
    if (Math.abs((rv.currentTime || 0) - snapT) < 0.01 && rv.readyState < 3) {
      rRecoverMsg = '缓冲恢复中…';
      rPaintNavMeta(rGetFrame(rFrameIdx()));
      const file = rProxyMode === 'proxy' ? 'playback.mp4' : 'video.mp4';
      rReloadVideoAt(sid, file, snapT, true, Date.now());
    }
  }, 4500);
}
rv.addEventListener('stalled', rArmStallWatchdog);
rv.addEventListener('waiting', rArmStallWatchdog);
addEventListener('keydown', e => {
  if (srcMode !== 'replay') return;
  if (e.target && /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (e.code === 'Space' && rCur) { e.preventDefault(); rplay.click(); }
  else if (e.code === 'ArrowLeft' && rCur)  { e.preventDefault(); rSeekBy(e.shiftKey ? -5 : -1 / rFps()); }
  else if (e.code === 'ArrowRight' && rCur) { e.preventDefault(); rSeekBy(e.shiftKey ? 5 : 1 / rFps()); }
  else if (e.key === '[') { e.preventDefault(); rStepSession(-1); }
  else if (e.key === ']') { e.preventDefault(); rStepSession(1); }
});
</script></body></html>
)JS";

}  // namespace swim
