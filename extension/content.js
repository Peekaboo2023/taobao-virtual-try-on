(function () {
  console.log("[CatVTON 插件] content.js 已注入：", location.href);

  const API_HOST = "http://127.0.0.1:7860";
  const FLOATING_BUTTON_ID = "catvton-taobao-floating-button";
  const SELECT_MODAL_ID = "catvton-taobao-modal";
  const PREVIEW_MODAL_ID = "catvton-preview-modal";

  if (window.__CATVTON_TAOBAO_EXTENSION_V3_INJECTED__) {
    const existingButton = document.getElementById(FLOATING_BUTTON_ID);
    if (existingButton) {
      existingButton.style.display = "flex";
      existingButton.style.zIndex = "2147483647";
    }
    return;
  }
  window.__CATVTON_TAOBAO_EXTENSION_V3_INJECTED__ = true;

  function normalizeUrl(url) {
    if (!url || typeof url !== "string") return "";
    let u = url.trim();

    if (!u || u === "none" || u === "null") return "";
    if (u.startsWith("url(")) {
      u = u.replace(/^url\((.*)\)$/i, "$1").trim().replace(/^["']|["']$/g, "");
    }
    if (u.startsWith("//")) u = "https:" + u;

    try {
      return new URL(u, location.href).href;
    } catch (e) {
      return "";
    }
  }

  function parseSrcset(srcset) {
    if (!srcset) return [];
    return srcset
      .split(",")
      .map(item => item.trim().split(/\s+/)[0])
      .map(normalizeUrl)
      .filter(Boolean);
  }

  function isBadUrl(url) {
    const lower = url.toLowerCase();
    return (
      !lower ||
      lower.startsWith("data:") ||
      lower.includes(".svg") ||
      lower.includes(".gif") ||
      lower.includes("qrcode") ||
      lower.includes("qr_code") ||
      lower.includes("sprite") ||
      lower.includes("icon") ||
      lower.includes("logo") ||
      lower.includes("avatar") ||
      lower.includes("loading") ||
      lower.includes("placeholder")
    );
  }

  function scoreCandidate(item) {
    const url = item.url.toLowerCase();
    let score = 0;
    const area = (item.width || 0) * (item.height || 0);

    score += Math.min(area / 10000, 90);

    if (url.includes("alicdn.com/imgextra")) score += 40;
    if (url.includes("gw.alicdn.com")) score += 24;
    if (url.includes("img.alicdn.com")) score += 18;
    if (url.includes("taobaocdn") || url.includes("tbcdn")) score += 12;

    if (item.width >= 500 && item.height >= 500) score += 25;
    if (item.width < 180 || item.height < 180) score -= 80;

    const ratio = item.width && item.height ? item.width / item.height : 1;
    if (ratio > 0.55 && ratio < 1.45) score += 12;
    if (ratio < 0.25 || ratio > 3.2) score -= 40;

    if (url.includes("detail") || url.includes("item")) score += 8;
    if (url.includes("size") || url.includes("尺码")) score -= 20;

    return score;
  }

  function collectImageCandidates() {
    const map = new Map();

    function add(url, width = 0, height = 0, source = "unknown") {
      const normalized = normalizeUrl(url);
      if (!normalized || isBadUrl(normalized)) return;
      if (!/(alicdn|taobaocdn|tbcdn|tmall|taobao)/i.test(normalized)) return;

      const old = map.get(normalized);
      const item = {
        url: normalized,
        width: Math.max(width || 0, old ? old.width || 0 : 0),
        height: Math.max(height || 0, old ? old.height || 0 : 0),
        source: old ? old.source + "," + source : source
      };
      item.score = scoreCandidate(item);
      map.set(normalized, item);
    }

    document.querySelectorAll("img").forEach(img => {
      const width = img.naturalWidth || img.width || img.clientWidth || 0;
      const height = img.naturalHeight || img.height || img.clientHeight || 0;

      [
        img.currentSrc,
        img.src,
        img.getAttribute("data-src"),
        img.getAttribute("data-ks-lazyload"),
        img.getAttribute("data-lazyload"),
        img.getAttribute("data-original"),
        img.getAttribute("data-img"),
        img.getAttribute("data-url")
      ].forEach(url => add(url, width, height, "img"));

      parseSrcset(img.getAttribute("srcset")).forEach(url => add(url, width, height, "srcset"));
    });

    document.querySelectorAll("*").forEach(el => {
      const bg = getComputedStyle(el).backgroundImage;
      if (!bg || bg === "none") return;
      const matches = bg.match(/url\((.*?)\)/g) || [];
      matches.forEach(m => {
        add(m, el.clientWidth || 0, el.clientHeight || 0, "background");
      });
    });

    return Array.from(map.values())
      .sort((a, b) => b.score - a.score)
      .slice(0, 24);
  }

  function createFloatingButton() {
    let button = document.getElementById(FLOATING_BUTTON_ID);
    if (button) return button;

    button = document.createElement("button");
    button.id = FLOATING_BUTTON_ID;
    button.type = "button";
    button.innerHTML = `
      <span class="catvton-float-main">AI 虚拟试穿</span>
      <span class="catvton-float-sub">CatVTON</span>
    `;
    button.addEventListener("click", openSelectModal);
    document.documentElement.appendChild(button);
    return button;
  }

  function closeSelectModal() {
    const modal = document.getElementById(SELECT_MODAL_ID);
    if (modal) modal.remove();
  }

  function closePreviewModal() {
    const modal = document.getElementById(PREVIEW_MODAL_ID);
    if (modal) modal.remove();
  }

  function openSelectModal() {
    closeSelectModal();
    closePreviewModal();

    const candidates = collectImageCandidates();

    const modal = document.createElement("div");
    modal.id = SELECT_MODAL_ID;
    modal.innerHTML = `
      <div class="catvton-modal-card">
        <div class="catvton-modal-head">
          <div>
            <div class="catvton-modal-title">选择商品图</div>
            <div class="catvton-modal-desc">纯服装图建议选择“直接导入”；模特穿衣图选择“自动提取”。</div>
          </div>
          <button class="catvton-modal-close" type="button">×</button>
        </div>

        <div class="catvton-control-row">
          <div class="catvton-control-group">
            <div class="catvton-control-label">服装类型</div>
            <div class="catvton-radio-line">
              <label><input type="radio" name="catvton_cloth_type" value="upper" checked> 上装</label>
              <label><input type="radio" name="catvton_cloth_type" value="lower"> 下装</label>
              <label><input type="radio" name="catvton_cloth_type" value="overall"> 连体/裙装</label>
            </div>
          </div>

          <div class="catvton-control-group">
            <div class="catvton-control-label">图片处理方式</div>
            <div class="catvton-mode-box">
              <label class="catvton-mode-option">
                <input type="radio" name="catvton_process_mode" value="direct" checked>
                <span>
                  <b>纯服装图，直接导入 CatVTON</b>
                  <em>适合白底图、平铺图、无模特商品图，效果通常更稳定。</em>
                </span>
              </label>
              <label class="catvton-mode-option">
                <input type="radio" name="catvton_process_mode" value="extract">
                <span>
                  <b>模特图，自动提取服装</b>
                  <em>适合只有模特穿衣图时使用，会调用 try-off-anyone。</em>
                </span>
              </label>
            </div>
          </div>
        </div>

        <div class="catvton-image-grid"></div>

        <div class="catvton-modal-footer">
          <div class="catvton-selected-text">请选择一张图片</div>
          <button class="catvton-submit-btn" type="button" disabled>处理并预览</button>
        </div>
      </div>
    `;

    document.documentElement.appendChild(modal);

    modal.querySelector(".catvton-modal-close").onclick = closeSelectModal;

    const grid = modal.querySelector(".catvton-image-grid");
    const submitBtn = modal.querySelector(".catvton-submit-btn");
    const selectedText = modal.querySelector(".catvton-selected-text");

    let selectedUrl = "";

    if (!candidates.length) {
      grid.innerHTML = `<div class="catvton-empty">没有识别到可用商品图。可尝试滚动页面加载图片后再次点击。</div>`;
    } else {
      candidates.forEach((item, idx) => {
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "catvton-image-cell";
        cell.dataset.url = item.url;
        cell.innerHTML = `
          <img src="${item.url}" referrerpolicy="no-referrer">
          <div class="catvton-image-meta">
            <span>#${idx + 1}</span>
            <span>${item.width || "?"}×${item.height || "?"}</span>
          </div>
        `;
        cell.onclick = () => {
          grid.querySelectorAll(".catvton-image-cell").forEach(x => x.classList.remove("selected"));
          cell.classList.add("selected");
          selectedUrl = item.url;
          selectedText.textContent = `已选择：#${idx + 1}  ${item.width || "?"}×${item.height || "?"}`;
          submitBtn.disabled = false;
        };
        grid.appendChild(cell);
      });
    }

    submitBtn.onclick = () => {
      if (!selectedUrl) return;
      const clothTypeInput = modal.querySelector('input[name="catvton_cloth_type"]:checked');
      const modeInput = modal.querySelector('input[name="catvton_process_mode"]:checked');

      const clothType = clothTypeInput ? clothTypeInput.value : "upper";
      const processMode = modeInput ? modeInput.value : "direct";
      const directUse = processMode === "direct";

      submitBtn.disabled = true;
      submitBtn.textContent = directUse ? "正在直接导入..." : "正在自动提取...";
      selectedText.textContent = directUse
        ? "正在处理纯服装图，请稍候。"
        : "正在调用 try-off-anyone 提取服装，请稍候。";

      chrome.runtime.sendMessage({
        type: "CATVTON_EXTRACT_PRODUCT_CLOTH",
        payload: {
          image_url: selectedUrl,
          cloth_type: clothType,
          page_url: location.href,
          title: document.title,
          direct_use: directUse
        }
      }, response => {
        const lastError = chrome.runtime.lastError;
        if (lastError) {
          submitBtn.disabled = false;
          submitBtn.textContent = "处理并预览";
          selectedText.textContent = "插件通信失败：" + lastError.message;
          return;
        }

        if (!response || response.ok === false) {
          submitBtn.disabled = false;
          submitBtn.textContent = "处理并预览";
          selectedText.textContent = "处理失败：" + ((response && response.error) || "未知错误");
          return;
        }

        closeSelectModal();
        showClothPreview(response, {
          sourceImageUrl: selectedUrl,
          directUse,
          clothType
        });
      });
    };
  }

  function makeAbsoluteUrl(url) {
    if (!url) return "";
    if (/^https?:\/\//i.test(url)) return url;
    if (url.startsWith("/")) return API_HOST + url;
    return API_HOST + "/" + url;
  }

  function showClothPreview(response, context) {
    closePreviewModal();

    const clothUrl = makeAbsoluteUrl(response.cloth_url);
    const modeText = response.mode === "direct_use" || context.directUse
      ? "纯服装图直接导入"
      : "模特图自动提取";

    const modal = document.createElement("div");
    modal.id = PREVIEW_MODAL_ID;
    modal.innerHTML = `
      <div class="catvton-preview-card">
        <div class="catvton-preview-head">
          <div>
            <div class="catvton-preview-title">服装输入图预览</div>
            <div class="catvton-preview-desc">处理方式：${modeText}。确认效果可用后再进入虚拟试穿。</div>
          </div>
          <button class="catvton-preview-close" type="button">×</button>
        </div>

        <div class="catvton-preview-compare">
          <div class="catvton-preview-panel">
            <div class="catvton-preview-label">原始商品图</div>
            <img src="${context.sourceImageUrl}" referrerpolicy="no-referrer">
          </div>
          <div class="catvton-preview-panel">
            <div class="catvton-preview-label">最终服装图 cloth.png</div>
            <img src="${clothUrl}?t=${Date.now()}">
          </div>
        </div>

        <div class="catvton-preview-actions">
          <button id="catvton-preview-reselect" type="button">重新选择</button>
          <button id="catvton-preview-open" type="button">进入虚拟试穿</button>
        </div>

        <div class="catvton-preview-tip">
          如果右侧服装图效果不好，建议重新选择白底纯服装图，或切换“模特图自动提取”模式。
        </div>
      </div>
    `;

    document.documentElement.appendChild(modal);

    modal.querySelector(".catvton-preview-close").onclick = closePreviewModal;
    modal.querySelector("#catvton-preview-reselect").onclick = () => {
      closePreviewModal();
      openSelectModal();
    };
    modal.querySelector("#catvton-preview-open").onclick = () => {
      window.open(response.catvton_url, "_blank");
      closePreviewModal();
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", createFloatingButton);
  } else {
    createFloatingButton();
  }

  setTimeout(createFloatingButton, 800);
  setTimeout(createFloatingButton, 1800);
})();