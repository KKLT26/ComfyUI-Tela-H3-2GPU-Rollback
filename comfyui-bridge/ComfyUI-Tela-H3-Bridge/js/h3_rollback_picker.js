import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const STYLE_ID = "tela-h3-rollback-picker-style";
const TARGET_NODE = "MiniMaxH3Rollback17F";
const H3_FPS = 24;

function ensureStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    .h3rb-box {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 6px;
      box-sizing: border-box;
      width: 100%;
      background: #141821;
      border: 1px solid #2b3548;
      border-radius: 8px;
      color: #dbe4f3;
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      font-size: 11px;
      user-select: none;
    }
    .h3rb-toolbar {
      display: flex;
      gap: 5px;
      align-items: center;
    }
    .h3rb-btn {
      border: 1px solid #384763;
      background: #1f293b;
      color: #e6eefc;
      border-radius: 5px;
      padding: 4px 8px;
      font-size: 11px;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    .h3rb-btn:hover {
      background: #2b3a55;
      border-color: #5b7bb2;
    }
    .h3rb-btn-primary {
      flex: 1;
      background: #1e4b7a;
      border-color: #3a7ec2;
      font-weight: 600;
    }
    .h3rb-btn-primary:hover {
      background: #26609c;
    }
    .h3rb-btn-export {
      background: #174936;
      border-color: #2c7a5b;
      color: #d1fae5;
      font-weight: 600;
    }
    .h3rb-btn-export:hover {
      background: #1f6148;
      border-color: #3ca379;
    }
    .h3rb-export-note {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 4px 7px;
      border-radius: 5px;
      background: #0f2920;
      border: 1px solid #245f48;
      color: #a7f3d0;
      font-size: 10.5px;
    }
    .h3rb-export-note.err {
      background: #361419;
      border-color: #7c2732;
      color: #fecaca;
    }
    .h3rb-export-link {
      color: #7dd3fc;
      text-decoration: underline;
      flex-shrink: 0;
      cursor: pointer;
    }
    .h3rb-video-wrap {
      position: relative;
      width: 100%;
      height: 148px;
      background: #0a0d13;
      border: 1px solid #222b3b;
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .h3rb-video-wrap video {
      width: 100%;
      height: 100%;
      object-fit: contain;
      background: #0a0d13;
    }
    .h3rb-empty {
      color: #7c8aa3;
      font-size: 11px;
      text-align: center;
      padding: 12px;
      line-height: 1.45;
    }
    .h3rb-meta {
      display: flex;
      flex-direction: column;
      gap: 3px;
      background: #10141d;
      border: 1px solid #232c3e;
      border-radius: 5px;
      padding: 5px 7px;
      line-height: 1.35;
    }
    .h3rb-meta-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      overflow: hidden;
    }
    .h3rb-title {
      font-weight: 600;
      color: #edf3ff;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .h3rb-sub {
      color: #96a5be;
      font-size: 10.5px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .h3rb-pill {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 600;
      flex-shrink: 0;
    }
    .h3rb-pill-full { background: #143d2c; color: #6ee7b7; border: 1px solid #256f50; }
    .h3rb-pill-cut { background: #473214; color: #fcd34d; border: 1px solid #8a5e1e; }
    .h3rb-pill-on { background: #123b5e; color: #7dd3fc; border: 1px solid #2874b5; }
    .h3rb-pill-off { background: #262b36; color: #9ca7ba; border: 1px solid #3c4456; }
    .h3rb-pill-err { background: #4a1a1f; color: #fca5a5; border: 1px solid #9b2c37; }

    /* Modal Gallery */
    .h3rb-backdrop {
      position: fixed;
      inset: 0;
      z-index: 99999;
      background: rgba(5, 8, 14, 0.78);
      backdrop-filter: blur(4px);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      box-sizing: border-box;
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    }
    .h3rb-modal {
      width: min(1060px, 94vw);
      height: min(760px, 86vh);
      background: #131823;
      border: 1px solid #303d56;
      border-radius: 12px;
      box-shadow: 0 22px 60px rgba(0, 0, 0, 0.65);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      color: #e5edf9;
    }
    .h3rb-modal-head {
      flex-shrink: 0;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      padding: 12px 16px;
      background: #182030;
      border-bottom: 1px solid #2a364d;
    }
    .h3rb-modal-title {
      font-size: 14px;
      font-weight: 700;
      margin-right: auto;
    }
    .h3rb-search {
      width: 210px;
      padding: 5px 9px;
      border-radius: 6px;
      border: 1px solid #394865;
      background: #0e131d;
      color: #e8f0ff;
      font-size: 12px;
      outline: none;
    }
    .h3rb-search:focus { border-color: #5596e6; }
    .h3rb-filter-group {
      display: flex;
      gap: 4px;
    }
    .h3rb-filter {
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid #364561;
      background: #151c2a;
      color: #b7c5dd;
      font-size: 11.5px;
      cursor: pointer;
    }
    .h3rb-filter.active {
      background: #235991;
      border-color: #4f97e0;
      color: #ffffff;
      font-weight: 600;
    }
    .h3rb-modal-subbar {
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 16px;
      background: #101520;
      border-bottom: 1px solid #232d40;
      font-size: 11.5px;
      color: #95a4bd;
    }
    .h3rb-grid {
      flex: 1 1 auto;
      min-height: 0;
      padding: 14px 16px 18px;
      overflow-y: auto;
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
      grid-auto-rows: max-content;
      align-content: start;
      gap: 12px;
    }
    .h3rb-card {
      background: #181f2e;
      border: 1.5px solid #2b374e;
      border-radius: 9px;
      overflow: hidden;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      transition: transform 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease;
    }
    .h3rb-card:hover {
      transform: translateY(-2px);
      border-color: #5a9cf2;
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
    }
    .h3rb-card.selected {
      border-color: #38bdf8;
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25);
    }
    .h3rb-card-thumb {
      position: relative;
      width: 100%;
      height: 136px;
      flex-shrink: 0;
      background: #090c12;
      overflow: hidden;
    }
    .h3rb-card-thumb video {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .h3rb-card-badges {
      position: absolute;
      top: 6px;
      left: 6px;
      right: 6px;
      display: flex;
      justify-content: space-between;
      gap: 6px;
      pointer-events: none;
    }
    .h3rb-card-dur {
      background: rgba(8, 12, 19, 0.82);
      color: #e6eefc;
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 600;
    }
    .h3rb-card-body {
      flex-shrink: 0;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .h3rb-card-name {
      font-size: 12px;
      font-weight: 700;
      color: #f1f5ff;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .h3rb-card-info {
      font-size: 10.5px;
      color: #93a3bd;
      display: flex;
      justify-content: space-between;
      gap: 6px;
    }
  `;
  document.head.appendChild(style);
}

let cachedCatalog = {
  latest_option: "(latest archived shot)",
  wired_option: "(use wired video input)",
  clips: [],
};

async function fetchClipsCatalog() {
  const resp = await api.fetchApi("/h3-rollback/clips");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  cachedCatalog = data;
  return data;
}

function resolveDisplayedClip(catalog, historyVal, overrideVal) {
  const clips = catalog.clips || [];
  const ov = (overrideVal || "").trim().replace(/^["']|["']$/g, "");
  if (ov) {
    const norm = ov.replace(/\\/g, "/").toLowerCase();
    const hit = clips.find(
      (c) =>
        norm.endsWith("/" + c.rel_path.toLowerCase()) ||
        norm.endsWith("/" + c.subpath.toLowerCase()) ||
        norm === c.filename.toLowerCase()
    );
    if (hit) return { clip: hit, modeNote: "路径指定" };
    return { clip: null, modeNote: `自定义路径: ${ov}` };
  }
  if (historyVal === catalog.latest_option) {
    const latestFull = clips.find((c) => c.kind === "full");
    const chosen = latestFull || clips[0] || null;
    return { clip: chosen, modeNote: "自动最新" };
  }
  if (historyVal === catalog.wired_option) {
    return { clip: null, modeNote: "使用连线输入" };
  }
  const exact = clips.find((c) => c.label === historyVal) || null;
  return { clip: exact, modeNote: exact ? "历史选中" : "未找到对应归档" };
}

function openGalleryModal({ catalog, currentLabel, onSelect, onRefresh }) {
  ensureStyles();
  const backdrop = document.createElement("div");
  backdrop.className = "h3rb-backdrop";

  const modal = document.createElement("div");
  modal.className = "h3rb-modal";
  backdrop.appendChild(modal);

  let activeFilter = "all";
  let searchText = "";
  let currentData = catalog;
  let observer = null;

  const head = document.createElement("div");
  head.className = "h3rb-modal-head";

  const title = document.createElement("div");
  title.className = "h3rb-modal-title";
  title.textContent = "🎬 历史归档视频库（17 帧无损回退 / 续接）";

  const search = document.createElement("input");
  search.className = "h3rb-search";
  search.placeholder = "搜索文件名 / 目录 / 日期...";
  search.addEventListener("input", () => {
    searchText = search.value.trim().toLowerCase();
    renderGrid();
  });

  const filters = document.createElement("div");
  filters.className = "h3rb-filter-group";
  const filterDefs = [
    ["all", "全部"],
    ["full", "原片 [Full]"],
    ["cut", "已裁剪 [Cut]"],
  ];
  const filterBtns = {};
  for (const [key, label] of filterDefs) {
    const b = document.createElement("button");
    b.className = "h3rb-filter" + (key === activeFilter ? " active" : "");
    b.textContent = label;
    b.addEventListener("click", () => {
      activeFilter = key;
      for (const [k, btn] of Object.entries(filterBtns)) {
        btn.classList.toggle("active", k === activeFilter);
      }
      renderGrid();
    });
    filterBtns[key] = b;
    filters.appendChild(b);
  }

  const refreshBtn = document.createElement("button");
  refreshBtn.className = "h3rb-btn";
  refreshBtn.textContent = "🔄 刷新";
  refreshBtn.addEventListener("click", async () => {
    refreshBtn.disabled = true;
    refreshBtn.textContent = "刷新中...";
    try {
      currentData = await onRefresh();
      renderGrid();
    } finally {
      refreshBtn.disabled = false;
      refreshBtn.textContent = "🔄 刷新";
    }
  });

  const closeBtn = document.createElement("button");
  closeBtn.className = "h3rb-btn";
  closeBtn.textContent = "✕ 关闭";

  head.append(title, search, filters, refreshBtn, closeBtn);

  const subbar = document.createElement("div");
  subbar.className = "h3rb-modal-subbar";
  const countSpan = document.createElement("span");
  const latestBtn = document.createElement("button");
  latestBtn.className = "h3rb-btn";
  latestBtn.textContent = "⭐ 切换为：自动跟随最新归档镜头";
  latestBtn.addEventListener("click", () => {
    onSelect(currentData.latest_option, currentData);
    close();
  });
  subbar.append(countSpan, latestBtn);

  const grid = document.createElement("div");
  grid.className = "h3rb-grid";
  modal.append(head, subbar, grid);

  function close() {
    if (observer) observer.disconnect();
    window.removeEventListener("keydown", onKeyDown);
    backdrop.remove();
  }
  function onKeyDown(e) {
    if (e.key === "Escape") close();
  }
  closeBtn.addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });
  window.addEventListener("keydown", onKeyDown);

  function renderGrid() {
    if (observer) observer.disconnect();
    grid.innerHTML = "";
    const allClips = currentData.clips || [];
    const list = allClips.filter((c) => {
      if (activeFilter !== "all" && c.kind !== activeFilter) return false;
      if (searchText) {
        const hay = `${c.filename} ${c.folder} ${c.rel_path} ${c.mtime_str}`.toLowerCase();
        if (!hay.includes(searchText)) return false;
      }
      return true;
    });

    countSpan.textContent = `显示 ${list.length} / ${allClips.length} 条带潜空间存档的视频（鼠标悬停可动态预览，点击即选中）`;

    if (!list.length) {
      const empty = document.createElement("div");
      empty.className = "h3rb-empty";
      empty.style.gridColumn = "1 / -1";
      empty.textContent = "暂无符合条件的归档视频。请先用 MiniMaxH3Archive17F 生成至少一段视频。";
      grid.appendChild(empty);
      return;
    }

    observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const v = entry.target;
          if (!v.src && v.dataset.src) {
            v.src = v.dataset.src;
          }
          observer.unobserve(v);
        }
      },
      { root: grid, rootMargin: "120px" }
    );

    for (const clip of list) {
      const card = document.createElement("div");
      card.className = "h3rb-card" + (clip.label === currentLabel ? " selected" : "");

      const thumb = document.createElement("div");
      thumb.className = "h3rb-card-thumb";

      const vid = document.createElement("video");
      vid.muted = true;
      vid.loop = true;
      vid.playsInline = true;
      vid.preload = "metadata";
      vid.dataset.src = `${clip.media_url}#t=0.1`;
      observer.observe(vid);

      const badges = document.createElement("div");
      badges.className = "h3rb-card-badges";
      const kindBadge = document.createElement("span");
      kindBadge.className = "h3rb-pill " + (clip.kind === "full" ? "h3rb-pill-full" : "h3rb-pill-cut");
      kindBadge.textContent = clip.kind === "full" ? `原片 · 可退 ${clip.max_steps} 步` : "已裁剪缓存";
      const durBadge = document.createElement("span");
      durBadge.className = "h3rb-card-dur";
      durBadge.textContent = `${clip.frames}f · ${clip.duration_s.toFixed(1)}s`;
      badges.append(kindBadge, durBadge);

      thumb.append(vid, badges);

      const body = document.createElement("div");
      body.className = "h3rb-card-body";

      const name = document.createElement("div");
      name.className = "h3rb-card-name";
      name.title = clip.rel_path;
      name.textContent = clip.filename;

      const row1 = document.createElement("div");
      row1.className = "h3rb-card-info";
      const r1a = document.createElement("span");
      r1a.textContent = `📁 ${clip.folder || clip.root}`;
      const r1b = document.createElement("span");
      r1b.textContent = `${clip.width}×${clip.height}`;
      row1.append(r1a, r1b);

      const row2 = document.createElement("div");
      row2.className = "h3rb-card-info";
      const r2a = document.createElement("span");
      r2a.textContent = `🕒 ${clip.mtime_str}`;
      const r2b = document.createElement("span");
      r2b.textContent = clip.root;
      row2.append(r2a, r2b);

      body.append(name, row1, row2);
      card.append(thumb, body);

      card.addEventListener("mouseenter", () => {
        if (!vid.src && vid.dataset.src) vid.src = vid.dataset.src;
        vid.play().catch(() => {});
      });
      card.addEventListener("mouseleave", () => {
        vid.pause();
      });
      card.addEventListener("click", () => {
        onSelect(clip.label, currentData);
        close();
      });

      grid.appendChild(card);
    }
  }

  renderGrid();
  document.body.appendChild(backdrop);
  search.focus();
}

const activeInstances = new Set();

function autoRepairH3Loaders(graph) {
  const nodes = graph?._nodes || [];
  const isBridgeGraph = nodes.some(
    (n) => n?.comfyClass === "TelaH3RemoteModelLoader" || n?.comfyClass === TARGET_NODE
  );
  if (!isBridgeGraph) return;

  const hasActiveTurboLora = nodes.some(
    (n) => n?.comfyClass === "LoraLoaderModelOnly" && (n.mode === 0 || n.mode === undefined)
  );
  const getW = (n, name) => (n.widgets || []).find((w) => w.name === name);
  const pickMissing = (w, matchers) => {
    if (!w || !w.options || !Array.isArray(w.options.values) || !w.options.values.length) return false;
    const vals = w.options.values;
    if (vals.includes(w.value)) return false;
    for (const fn of matchers) {
      const hit = vals.find((v) => typeof v === "string" && fn(v));
      if (hit) {
        w.value = hit;
        if (typeof w.callback === "function") w.callback(hit);
        return true;
      }
    }
    return false;
  };

  let changed = false;
  for (const n of nodes) {
    if (n?.comfyClass === "UNETLoader") {
      const w = getW(n, "unet_name");
      const isH3 = (s) => /(?:minimax[_-]?h3|(?:^|[_\-\s/\\])h3(?:[_\-\s.]|$))/i.test(s);
      const matchers = hasActiveTurboLora
        ? [(s) => isH3(s) && !/(?:fused|turbo)/i.test(s), isH3]
        : [(s) => isH3(s) && /(?:fused|turbo)/i.test(s), isH3];
      if (pickMissing(w, matchers)) changed = true;
    } else if (n?.comfyClass === "CLIPLoader") {
      const w = getW(n, "clip_name");
      const typeW = getW(n, "type");
      if (typeW?.value === "minimax") {
        if (pickMissing(w, [(s) => /qwen3.*vl.*h3|minimax.*h3/i.test(s), (s) => /qwen3.*vl/i.test(s)])) {
          changed = true;
        }
      }
    } else if (n?.comfyClass === "LoraLoaderModelOnly") {
      const w = getW(n, "lora_name");
      if (pickMissing(w, [(s) => /minimax.*h3.*turbo|h3.*turbo/i.test(s), (s) => /minimax.*h3/i.test(s)])) {
        changed = true;
      }
    } else if (n?.comfyClass === "VAELoader") {
      const w = getW(n, "vae_name");
      if (typeof w?.value === "string" && /audio/i.test(w.value)) {
        if (pickMissing(w, [(s) => /minimax.*h3.*audio.*vae/i.test(s), (s) => /h3.*audio/i.test(s)])) changed = true;
      } else if (typeof w?.value === "string" && /video/i.test(w.value)) {
        if (pickMissing(w, [(s) => /minimax.*h3.*video.*vae/i.test(s), (s) => /h3.*video/i.test(s)])) changed = true;
      }
    }
  }
  if (changed) {
    graph.setDirtyCanvas(true, true);
  }
}

app.registerExtension({
  name: "ComfyUI.TelaH3Bridge.RollbackPicker",
  setup() {
    api.addEventListener("executed", () => {
      if (!activeInstances.size) return;
      fetchClipsCatalog()
        .then((cat) => {
          for (const inst of activeInstances) inst.syncCatalog(cat);
        })
        .catch(() => {});
    });
  },
  afterConfigureGraph() {
    autoRepairH3Loaders(app.graph);
  },
  nodeCreated(node) {
    if (node.comfyClass !== TARGET_NODE) return;
    ensureStyles();

    const getWidget = (name) => (node.widgets || []).find((w) => w.name === name);

    const container = document.createElement("div");
    container.className = "h3rb-box";
    container.addEventListener("mousedown", (e) => e.stopPropagation());
    container.addEventListener("wheel", (e) => e.stopPropagation());

    const toolbar = document.createElement("div");
    toolbar.className = "h3rb-toolbar";

    const pickBtn = document.createElement("button");
    pickBtn.className = "h3rb-btn h3rb-btn-primary";
    pickBtn.textContent = "🎬 选历史视频";

    const cutFrameBtn = document.createElement("button");
    cutFrameBtn.className = "h3rb-btn";
    cutFrameBtn.title = "将预览播放器定位到当前回退步数对应的裁剪末帧（下一镜续接起点）";
    cutFrameBtn.textContent = "⏮ 末帧";

    const exportBtn = document.createElement("button");
    exportBtn.className = "h3rb-btn h3rb-btn-export";
    exportBtn.title = "无需重跑第 2 镜，立即按当前回退步数导出裁剪后的 MP4 到 output/h3_director_cuts/（同时保留无损续接缓存）";
    exportBtn.textContent = "✂ 导出裁剪";

    const reloadBtn = document.createElement("button");
    reloadBtn.className = "h3rb-btn";
    reloadBtn.title = "刷新归档视频列表";
    reloadBtn.textContent = "🔄";

    toolbar.append(pickBtn, cutFrameBtn, exportBtn, reloadBtn);

    const videoWrap = document.createElement("div");
    videoWrap.className = "h3rb-video-wrap";

    const videoEl = document.createElement("video");
    videoEl.controls = true;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.preload = "metadata";
    videoEl.style.display = "none";

    const emptyEl = document.createElement("div");
    emptyEl.className = "h3rb-empty";
    emptyEl.textContent = "正在加载归档视频预览...";

    videoWrap.append(videoEl, emptyEl);

    const metaBox = document.createElement("div");
    metaBox.className = "h3rb-meta";

    const metaRow1 = document.createElement("div");
    metaRow1.className = "h3rb-meta-row";
    const titleEl = document.createElement("span");
    titleEl.className = "h3rb-title";
    const kindPill = document.createElement("span");
    kindPill.className = "h3rb-pill h3rb-pill-off";
    metaRow1.append(titleEl, kindPill);

    const metaRow2 = document.createElement("div");
    metaRow2.className = "h3rb-meta-row";
    const cutEl = document.createElement("span");
    cutEl.className = "h3rb-sub";
    const statePill = document.createElement("span");
    statePill.className = "h3rb-pill h3rb-pill-off";
    metaRow2.append(cutEl, statePill);

    metaBox.append(metaRow1, metaRow2);

    const exportNote = document.createElement("div");
    exportNote.className = "h3rb-export-note";
    const exportText = document.createElement("span");
    exportText.style.overflow = "hidden";
    exportText.style.textOverflow = "ellipsis";
    exportText.style.whiteSpace = "nowrap";
    const exportLink = document.createElement("a");
    exportLink.className = "h3rb-export-link";
    exportLink.textContent = "⬇ 下载";
    exportNote.append(exportText, exportLink);

    container.append(toolbar, videoWrap, metaBox, exportNote);

    const domWidget = node.addDOMWidget("h3_rollback_preview", "div", container, {
      serialize: false,
      hideOnZoom: false,
    });
    domWidget.computeSize = (w) => [Math.max(360, w || 420), 258];

    let currentClip = null;
    let currentMediaUrl = "";

    function computeCutTarget(clip) {
      const stepsW = getWidget("rollback_steps");
      const steps = Math.max(0, parseInt(stepsW?.value ?? 1, 10) || 0);
      const keep = clip.frames - steps * 17;
      return { steps, keep };
    }

    function seekToCutFrame() {
      if (!currentClip || !videoEl.src) return;
      const { keep } = computeCutTarget(currentClip);
      if (keep < 1) return;
      const targetSec = Math.max(0, (keep - 1) / H3_FPS);
      const doSeek = () => {
        try {
          videoEl.pause();
          videoEl.currentTime = Math.min(targetSec, Math.max(0, (videoEl.duration || targetSec) - 0.02));
        } catch (_) {}
      };
      if (videoEl.readyState >= 1) doSeek();
      else videoEl.addEventListener("loadedmetadata", doSeek, { once: true });
    }

    function updatePreview(seekOnStepsChange = false) {
      const enW = getWidget("enable");
      const histW = getWidget("history_clip");
      const ovW = getWidget("video_path_override");
      const isEnabled = Boolean(enW?.value);

      statePill.className = "h3rb-pill " + (isEnabled ? "h3rb-pill-on" : "h3rb-pill-off");
      statePill.textContent = isEnabled ? "已启用回退" : "未启用(OFF)";

      const { clip, modeNote } = resolveDisplayedClip(
        cachedCatalog,
        histW?.value ?? cachedCatalog.latest_option,
        ovW?.value ?? ""
      );
      currentClip = clip;

      if (!clip) {
        currentMediaUrl = "";
        videoEl.removeAttribute("src");
        videoEl.style.display = "none";
        emptyEl.style.display = "block";
        emptyEl.textContent =
          modeNote === "使用连线输入"
            ? "当前使用外部 video 连线输入（可点上方按钮改选归档视频）"
            : `暂无可预览视频（${modeNote}）`;
        titleEl.textContent = modeNote;
        kindPill.className = "h3rb-pill h3rb-pill-off";
        kindPill.textContent = "无预览";
        cutEl.textContent = "先生成一段带 MiniMaxH3Archive17F 的视频即可预览";
        return;
      }

      emptyEl.style.display = "none";
      videoEl.style.display = "block";
      const nextUrl = `${clip.media_url}&v=${Math.round(clip.mtime)}`;
      if (currentMediaUrl !== nextUrl) {
        currentMediaUrl = nextUrl;
        videoEl.src = nextUrl;
      }

      titleEl.textContent = `${clip.filename} · ${clip.mtime_str}`;
      titleEl.title = `${clip.rel_path} (${clip.width}×${clip.height})`;
      kindPill.className = "h3rb-pill " + (clip.kind === "full" ? "h3rb-pill-full" : "h3rb-pill-cut");
      kindPill.textContent = clip.kind === "full" ? `原片 · ${modeNote}` : `已裁剪 · ${modeNote}`;

      const { steps, keep } = computeCutTarget(clip);
      if (keep < 22) {
        cutEl.textContent = `⚠ 退 ${steps} 步后仅剩 ${keep}f (<22f 下限，最多可退 ${clip.max_steps} 步)`;
        cutEl.style.color = "#fca5a5";
      } else {
        cutEl.style.color = "#96a5be";
        const keepSec = (keep / H3_FPS).toFixed(2);
        cutEl.textContent =
          steps === 0
            ? `${clip.frames}f (${clip.duration_s.toFixed(2)}s) · 不裁切直接无损续接`
            : `${clip.frames}f → 退 ${steps} 步 (-${steps * 17}f) → 留 ${keep}f (${keepSec}s)`;
        if (seekOnStepsChange) seekToCutFrame();
      }
    }

    function syncCatalog(cat) {
      const histW = getWidget("history_clip");
      if (histW && histW.options) {
        histW.options.values = [
          cat.latest_option,
          cat.wired_option,
          ...(cat.clips || []).map((c) => c.label),
        ];
      }
      updatePreview(false);
    }

    async function refreshNow() {
      reloadBtn.disabled = true;
      try {
        const cat = await fetchClipsCatalog();
        syncCatalog(cat);
        return cat;
      } catch (err) {
        emptyEl.textContent = `加载历史视频列表失败: ${err.message}`;
        return cachedCatalog;
      } finally {
        reloadBtn.disabled = false;
      }
    }

    // Wrap existing widget callbacks so changes update preview immediately
    for (const [wName, seekFlag] of [
      ["enable", false],
      ["rollback_steps", true],
      ["history_clip", false],
      ["video_path_override", false],
    ]) {
      const w = getWidget(wName);
      if (!w) continue;
      const origCb = w.callback;
      w.callback = function (...args) {
        const r = origCb ? origCb.apply(this, args) : undefined;
        updatePreview(seekFlag);
        return r;
      };
    }

    pickBtn.addEventListener("click", async () => {
      const cat = await refreshNow();
      const histW = getWidget("history_clip");
      const ovW = getWidget("video_path_override");
      openGalleryModal({
        catalog: cat,
        currentLabel: histW?.value,
        onRefresh: refreshNow,
        onSelect: (chosenLabel, freshCat) => {
          syncCatalog(freshCat);
          if (histW) histW.value = chosenLabel;
          if (ovW) ovW.value = "";
          updatePreview(true);
          app.graph.setDirtyCanvas(true, true);
        },
      });
    });

    cutFrameBtn.addEventListener("click", seekToCutFrame);
    reloadBtn.addEventListener("click", refreshNow);

    exportBtn.addEventListener("click", async () => {
      if (!currentClip) {
        exportNote.className = "h3rb-export-note err";
        exportNote.style.display = "flex";
        exportText.textContent = "请先选择一段带潜空间存档的历史视频";
        exportLink.style.display = "none";
        return;
      }
      const { steps, keep } = computeCutTarget(currentClip);
      if (steps < 1) {
        exportNote.className = "h3rb-export-note err";
        exportNote.style.display = "flex";
        exportText.textContent = "rollback_steps=0 无需裁剪，请设为 ≥ 1 后再导出";
        exportLink.style.display = "none";
        return;
      }
      if (keep < 22) {
        exportNote.className = "h3rb-export-note err";
        exportNote.style.display = "flex";
        exportText.textContent = `退 ${steps} 步后仅剩 ${keep}f (<22f)，请减小 rollback_steps`;
        exportLink.style.display = "none";
        return;
      }
      exportBtn.disabled = true;
      exportBtn.textContent = "⏳ 导出中...";
      try {
        const resp = await api.fetchApi("/h3-rollback/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            root: currentClip.root,
            subpath: currentClip.subpath,
            steps,
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          throw new Error(data.error || `HTTP ${resp.status}`);
        }
        exportNote.className = "h3rb-export-note";
        exportNote.style.display = "flex";
        exportText.textContent = `✅ 已导出 ${data.rel_path} (${data.keep_frames}f)`;
        exportText.title = data.rel_path;
        exportLink.href = data.download_url;
        exportLink.download = data.filename;
        exportLink.style.display = "inline";
        await refreshNow();
      } catch (err) {
        exportNote.className = "h3rb-export-note err";
        exportNote.style.display = "flex";
        exportText.textContent = `导出失败: ${err.message}`;
        exportLink.style.display = "none";
      } finally {
        exportBtn.disabled = false;
        exportBtn.textContent = "✂ 导出裁剪";
      }
    });

    const instance = { syncCatalog };
    activeInstances.add(instance);
    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
      activeInstances.delete(instance);
      return origRemoved ? origRemoved.apply(this, args) : undefined;
    };

    const origConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = origConfigure ? origConfigure.apply(this, args) : undefined;
      updatePreview(false);
      return r;
    };

    // Ensure node height accommodates the preview widget cleanly
    if (!node.size || node.size[1] < 455) {
      node.setSize([Math.max(425, node.size?.[0] || 425), 460]);
    }

    refreshNow();
  },
});
