const CATVTON_API_URL = "http://127.0.0.1:7860/api/product-cloth/extract";
const DEFAULT_TIMEOUT_MS = 15 * 60 * 1000;

function fetchWithTimeout(url, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, { ...options, signal: controller.signal })
    .finally(() => clearTimeout(timeout));
}

chrome.action.onClicked.addListener(async (tab) => {
  if (!tab || !tab.id) return;

  try {
    await chrome.scripting.insertCSS({
      target: { tabId: tab.id, allFrames: true },
      files: ["style.css"]
    });

    await chrome.scripting.executeScript({
      target: { tabId: tab.id, allFrames: true },
      files: ["content.js"]
    });
  } catch (error) {
    console.error("[CatVTON 插件] 手动注入失败：", error);
  }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || message.type !== "CATVTON_EXTRACT_PRODUCT_CLOTH") {
    return false;
  }

  const payload = message.payload || {};
  const imageUrl = payload.image_url;
  const clothType = payload.cloth_type || "upper";

  if (!imageUrl) {
    sendResponse({
      ok: false,
      error: "未收到商品图 URL。"
    });
    return false;
  }

  fetchWithTimeout(CATVTON_API_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      image_url: imageUrl,
      cloth_type: clothType,
      page_url: payload.page_url || "",
      title: payload.title || "",
      direct_use: !!payload.direct_use
    })
  })
    .then(async (response) => {
      const text = await response.text();
      let data = null;

      try {
        data = text ? JSON.parse(text) : {};
      } catch (error) {
        throw new Error("CatVTON 接口返回的不是合法 JSON：" + text.slice(0, 500));
      }

      if (!response.ok || data.ok === false) {
        throw new Error(data.error || data.message || `CatVTON 接口 HTTP ${response.status}`);
      }

      sendResponse(data);
    })
    .catch((error) => {
      sendResponse({
        ok: false,
        error: error && error.message ? error.message : String(error)
      });
    });

  return true;
});