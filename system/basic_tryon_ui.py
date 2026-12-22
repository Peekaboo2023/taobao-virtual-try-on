import base64
import io
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image

from model.cloth_masker import vis_mask
from utils import resize_and_crop, resize_and_padding


BASIC_HTML_NAME = "basic_test.html"
DESIGN_WIDTH = 1440
DESIGN_HEIGHT = 2064


def _font_media_type(font_path: Path) -> str:
    return {
        ".ttf": "font/ttf",
        ".otf": "font/otf",
        ".woff": "font/woff",
        ".woff2": "font/woff2",
    }.get(font_path.suffix.lower(), "application/octet-stream")


def _pil_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def _data_url_to_mask(mask_data: str):
    if not mask_data or "," not in mask_data:
        return None
    try:
        raw = base64.b64decode(mask_data.split(",", 1)[1])
        mask_rgba = Image.open(io.BytesIO(raw)).convert("RGBA")
        alpha = np.asarray(mask_rgba.getchannel("A"), dtype=np.uint8)
        rgb = np.asarray(mask_rgba.convert("RGB"), dtype=np.uint8)
        mask_array = np.where(alpha > 0, 255, 0).astype(np.uint8)
        mask_array[np.all(rgb > 180, axis=2)] = 255
        if mask_array.max() == 0:
            return None
        return Image.fromarray(mask_array, mode="L")
    except Exception:
        return None


def _normalize_show_type(show_type: str) -> str:
    mapping = {
        "result only": "result only",
        "input&result": "input & result",
        "input & result": "input & result",
        "input&result&mask": "input & mask & result",
        "input & mask & result": "input & mask & result",
    }
    return mapping.get(show_type, "result only")


def _example_path(project_root: Path, kind: str):
    root = project_root / "resource" / "demo" / "example"
    mapping = {
        "person1": root / "person" / "men" / "Simon_1.png",
        "person2": root / "person" / "women" / "049713_0.jpg",
        "upper": root / "condition" / "upper" / "21514384_52353349_1000.jpg",
        "overall": root / "condition" / "overall" / "21744571_51588794_1000.jpg",
    }
    path = mapping.get(kind)
    if path and path.exists():
        return path
    fallback_dirs = {
        "person1": root / "person" / "men",
        "person2": root / "person" / "women",
        "upper": root / "condition" / "upper",
        "overall": root / "condition" / "overall",
    }
    folder = fallback_dirs.get(kind)
    if folder and folder.exists():
        for item in sorted(folder.iterdir()):
            if item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                return item
    return None




def _example_folder(project_root: Path, category: str):
    root = project_root / "resource" / "demo" / "example"
    folders = {
        "person1": root / "person" / "men",
        "person2": root / "person" / "women",
        "upper": root / "condition" / "upper",
        "overall": root / "condition" / "overall",
    }
    return folders.get(category)


def _example_items(project_root: Path, category: str):
    folder = _example_folder(project_root, category)
    if folder is None or not folder.exists():
        return []
    files = [
        item for item in sorted(folder.iterdir())
        if item.is_file() and item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ]
    labels = {
        "person1": "男性人物案例",
        "person2": "女性人物案例",
        "upper": "上衣案例",
        "overall": "裙装案例",
    }
    prefix = labels.get(category, "案例")
    return [
        {
            "index": idx,
            "label": f"{prefix}{idx + 1}",
            "filename": item.name,
            "url": f"/tryon-example-file/{category}/{idx}",
        }
        for idx, item in enumerate(files)
    ]

def _inject_basic_tryon_assets(html: str) -> str:
    viewport = '<meta name="viewport" content="width=device-width, initial-scale=1.0" />'
    if 'name="viewport"' not in html and "</head>" in html:
        html = html.replace("</head>", f"    {viewport}\n  </head>")

    html = html.replace(
        "class=\"absolute left-0 top-11 text-left text-base font-['GFSDidot'] font-normal text-[#26130c]\"",
        "class=\"catvton-nav-subtitle absolute left-0 top-11 text-left text-base font-['GFSDidot'] font-normal text-[#26130c]\"",
    )
    html = html.replace(
        "Basic Virtual Try-On Interface",
        '<span class="catvton-gfsdidot-text">Basic Virtual Try-On Interface</span>',
    )

    assets = r'''
<style id="catvton-basic-interactive-style">
html,body{margin:0;width:100%;min-height:100%;overflow-x:hidden;background:#fffdf9}#catvton-basic-shell{width:100%;min-width:100%;min-height:100vh;overflow:visible;display:flex;justify-content:center;align-items:flex-start;background:#fffdf9}#catvton-basic-stage{position:relative;flex:0 0 auto;transform-origin:top center}#catvton-basic-design-root{position:absolute!important;left:0;top:0;transform-origin:top left;will-change:transform}@font-face{font-family:'CatVTONHomeCustomFont';src:url('/home-font/home-custom.ttf') format('truetype');font-display:swap}@font-face{font-family:'CatVTONHomeGFSDidot';src:url('/home-font/gfsdidot.ttf') format('truetype');font-display:swap}#catvton-basic-design-root,#catvton-basic-design-root *{font-family:'CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif!important}#catvton-basic-design-root [class*="GFSDidot"],#catvton-basic-design-root .catvton-gfsdidot-text{font-family:'CatVTONHomeGFSDidot','Times New Roman',Georgia,serif!important}#catvton-basic-design-root .catvton-nav-subtitle{white-space:nowrap!important;width:max-content!important;min-width:max-content!important}.catvton-basic-layer{position:absolute;left:0;top:0;width:1440px;height:2064px;z-index:50;pointer-events:none}.catvton-basic-layer *{box-sizing:border-box;pointer-events:auto}.cat-upload-zone{position:absolute;border:none!important;border-radius:0;background:transparent!important;overflow:hidden;cursor:pointer;display:flex;align-items:center;justify-content:center;padding:12px}.cat-upload-zone:hover{background:transparent!important;border:none!important}.cat-upload-zone img,.cat-preview-img,.cat-result-img{width:100%;height:100%;object-fit:contain;display:none}.cat-upload-zone.has-image img,.cat-preview-card.has-image img,.cat-result-box.has-image img{display:block}.cat-upload-placeholder{position:absolute;inset:12px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;color:#8a6551;text-align:center;font-size:15px;line-height:1.45;padding:0;background:transparent!important;pointer-events:none}.cat-upload-zone.has-image .cat-upload-placeholder,.cat-preview-card.has-image .cat-upload-placeholder,.cat-result-box.has-image .cat-upload-placeholder{display:none}.cat-hidden-input{display:none}.cat-mask-stage{position:absolute;border-radius:18px;overflow:hidden;background:rgba(255,255,255,.38);border:1px solid rgba(122,85,61,.36)}.cat-mask-inner{position:relative;width:100%;height:100%;transform-origin:center center}#cat-mask-image,#cat-mask-canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}#cat-mask-image{opacity:.96}#cat-mask-canvas{cursor:crosshair}.cat-mask-empty{position:absolute;inset:0;z-index:4;display:flex;align-items:center;justify-content:center;color:#8a6551;font-size:15px;text-align:center;line-height:1.5;padding:12px}.cat-mask-stage.has-image .cat-mask-empty{display:none}.cat-mask-tools{position:absolute;display:flex;flex-wrap:wrap;gap:8px;align-content:flex-start}.cat-tool-btn,.cat-option-chip,.cat-example-btn{border:1px solid rgba(122,85,61,.38);background:rgba(255,250,244,.78);color:#6f4c36;border-radius:999px;padding:7px 13px;font-size:15px;line-height:1;cursor:pointer;transition:all .15s ease;white-space:nowrap}.cat-tool-btn.active,.cat-option-chip.active,.cat-example-btn:hover,.cat-tool-btn:hover,.cat-option-chip:hover{background:#7a553d;color:#fff;border-color:#7a553d}.cat-range-control{position:absolute;display:grid;grid-template-columns:245px 64px;justify-content:space-between;align-items:center;gap:0;color:#7a553d;font-size:17px}.cat-range-control input[type=range]{width:100%;accent-color:#7a553d;transform:translateX(10px)}.cat-value-pill{width:64px;height:30px;border-radius:999px;background:rgba(255,250,244,.8);color:#513526;display:flex;align-items:center;justify-content:center;border:1px solid rgba(122,85,61,.26);font-size:15px;white-space:nowrap}.cat-segmented{position:absolute;display:flex;align-items:center;gap:14px}.cat-submit-btn{position:absolute;border:none;border-radius:24px;background:linear-gradient(135deg,#7a553d 0%,#513526 100%);color:#fff;font-size:20px;letter-spacing:.06em;cursor:pointer;box-shadow:0 16px 32px rgba(81,53,38,.22)}.cat-submit-btn:disabled{cursor:not-allowed;opacity:.68}.cat-status-text{position:absolute;color:#7a553d;font-size:15px;text-align:center}.cat-preview-card,.cat-result-box{position:absolute;overflow:hidden;border-radius:0;background:transparent!important;border:none!important;display:flex;align-items:center;justify-content:center;padding:10px}.cat-result-box{border-radius:0;padding:14px}.cat-result-box.loading:after{content:'模型推理中...';position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);color:#7a553d;background:rgba(255,250,244,.92);border-radius:999px;padding:10px 18px;font-size:17px}.cat-meta-row{position:absolute;display:flex;gap:18px;align-items:center;justify-content:center;color:#7a553d;font-size:18px}.cat-meta-badge{min-width:108px;height:34px;border-radius:999px;background:rgba(255,250,244,.82);display:flex;align-items:center;justify-content:center;border:1px solid rgba(122,85,61,.22)}.cat-download-link{position:absolute;display:none;align-items:center;justify-content:center;width:148px;height:38px;border-radius:999px;color:white;background:#7a553d;text-decoration:none;font-size:16px;box-shadow:0 10px 24px rgba(81,53,38,.18)}.cat-download-link.show{display:flex}

.cat-example-hit{position:absolute;border:none!important;background:transparent!important;color:transparent!important;box-shadow:none!important;cursor:pointer;padding:0}.cat-submit-hitbox{position:absolute;border:none!important;background:transparent!important;color:transparent!important;box-shadow:none!important;cursor:pointer;padding:0}.cat-submit-hitbox:disabled{cursor:not-allowed}.cat-show-segment{gap:8px!important;justify-content:flex-end!important}.cat-show-segment .cat-option-chip{font-size:13px!important;padding:7px 8px!important}.cat-static-meta-text{white-space:nowrap!important;font-size:16px!important;line-height:30px!important;letter-spacing:0!important}.cat-mask-help-nowrap{white-space:nowrap!important;font-size:15px!important;line-height:30px!important;text-align:left!important;width:max-content!important;min-width:max-content!important}.cat-example-modal-card,.cat-example-modal-card *{font-family:'tianShuSongDemiBold(+]','CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif!important;font-weight:600!important}.cat-example-modal-mask{position:absolute;left:0;top:0;width:100%;height:100vh;z-index:99999;background:rgba(38,19,12,.32);display:flex;align-items:center;justify-content:center}.cat-example-modal-card{width:560px;max-width:calc(100vw - 48px);max-height:70vh;overflow:auto;border-radius:22px;background:#fffaf4;box-shadow:0 24px 70px rgba(38,19,12,.28);padding:22px 24px 24px;border:1px solid rgba(122,85,61,.22)}.cat-example-modal-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;color:#54443c;font-size:22px}.cat-example-modal-close{border:none;background:transparent;color:#7a553d;font-size:28px;line-height:1;cursor:pointer}.cat-example-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:14px}.cat-example-item{border:1px solid rgba(122,85,61,.22);border-radius:16px;background:#fff;cursor:pointer;overflow:hidden;padding:8px;text-align:center;color:#7a553d;font-size:14px}.cat-example-item:hover{border-color:#7a553d;box-shadow:0 8px 20px rgba(81,53,38,.16)}.cat-example-item img{width:100%;height:118px;object-fit:contain;display:block;background:#fffdf9;border-radius:12px;margin-bottom:7px}.cat-preview-card .cat-upload-placeholder{display:none!important}.cat-basic-repro-copy,.cat-basic-repro-copy *{line-height:25px!important;letter-spacing:1px!important}.cat-basic-repro-copy p+p{margin-top:11px!important}.cat-preview-hidden{visibility:hidden!important;pointer-events:none!important}.cat-static-preview-hidden{visibility:hidden!important}
</style>

<script id="catvton-shared-fixed-nav-script">
(function () {
  var DESIGN_WIDTH = 1440;
  var NAV_HEIGHT = 90;
  var MAX_SCALE = 1.12;
  var MIN_SCALE = 0.28;
  var LINE_SRC = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFAAAAAECAYAAAAZDrhMAAAAAXNSR0IArs4c6QAAAARzQklUCAgICHwIZIgAAAAgSURBVDiNY9w+ufo/wyggGzANtAOGOhgNQArBaABSCADxnQLMv7jyjQAAAABJRU5ErkJggg==";
  var NAVS = {"系统首页": "/", "基础虚拟试穿": "/tryon", "参数实验": "/recommend"};

  function viewportWidth() { return Math.max(document.documentElement.clientWidth || 0, window.innerWidth || 0); }
  function navScale() {
    var scale = viewportWidth() / DESIGN_WIDTH;
    scale = Math.min(scale, MAX_SCALE);
    scale = Math.max(scale, MIN_SCALE);
    return scale;
  }
  function activeLabel() {
    var path = window.location.pathname || "/";
    if (path.indexOf("/recommend") === 0 || path.indexOf("/param") === 0) return "参数实验";
    if (path.indexOf("/tryon") === 0 || path.indexOf("/basic_tryon") === 0) return "基础虚拟试穿";
    return "系统首页";
  }
  function smoothNavigate(url) {
    if (!url || url === window.location.pathname) return;
    var stage = document.getElementById("catvton-home-adaptive-stage") || document.getElementById("catvton-basic-stage");
    if (stage) {
      stage.style.transition = "opacity .18s ease, transform .18s ease";
      stage.style.opacity = "0";
    }
    window.setTimeout(function () { window.location.href = url; }, 120);
  }
  window.catvtonSmoothNavigate = smoothNavigate;

  function textOf(node) { return (node.textContent || "").replace(/\s+/g, " ").trim(); }
  function designRoot() {
    return document.getElementById("catvton-basic-design-root") ||
           document.getElementById("catvton-home-design-root") ||
           document.body.querySelector(":scope > div.relative") ||
           document.body.querySelector(":scope > div");
  }
  function findOriginalNav(root) {
    if (!root) return null;
    var children = Array.prototype.slice.call(root.children || []);
    for (var i = 0; i < children.length; i++) {
      var t = textOf(children[i]);
      if (t.indexOf("CatVTON") >= 0 && t.indexOf("系统首页") >= 0 && t.indexOf("基础虚拟试穿") >= 0) return children[i];
    }
    var all = Array.prototype.slice.call(root.querySelectorAll("div"));
    for (var j = 0; j < all.length; j++) {
      var tt = textOf(all[j]);
      if (tt.indexOf("CatVTON") >= 0 && tt.indexOf("系统首页") >= 0 && tt.indexOf("基础虚拟试穿") >= 0) return all[j];
    }
    return null;
  }
  function navLabelNodes(nav) {
    var result = {};
    if (!nav) return result;
    Array.prototype.slice.call(nav.querySelectorAll("div,span,a,button")).forEach(function (node) {
      var txt = textOf(node);
      if (Object.prototype.hasOwnProperty.call(NAVS, txt)) result[txt] = node;
    });
    return result;
  }
  function clearUnderline(nav) {
    if (!nav) return;
    Array.prototype.slice.call(nav.querySelectorAll("[data-catvton-nav-line='1']")).forEach(function (n) { n.remove(); });
    Array.prototype.slice.call(nav.querySelectorAll("img")).forEach(function (img) {
      var cls = String(img.getAttribute("class") || "");
      if (cls.indexOf("w-20") >= 0 && cls.indexOf("h-1") >= 0) img.remove();
    });
  }
  function bindNode(node, url) {
    if (!node || node.__catvtonNavBound === true) return;
    node.__catvtonNavBound = true;
    node.removeAttribute("data-catvton-nav-bound");
    node.style.cursor = "pointer";
    node.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      smoothNavigate(url);
    });
  }
  function applyNavFonts(nav) {
    if (!nav) return;
    Array.prototype.slice.call(nav.querySelectorAll("div,span,a,button")).forEach(function(node) {
      var txt = textOf(node);
      if (txt === "CatVTON" || txt === "AI Virtual Try-On System") {
        node.classList.add("catvton-gfsdidot-text");
        node.style.fontFamily = "CatVTONHomeGFSDidot, 'Times New Roman', Georgia, serif";
      } else if (txt === "系统首页" || txt === "基础虚拟试穿" || txt === "参数实验" || txt === "欢迎使用") {
        node.classList.add("catvton-nav-cn-text");
        node.style.fontFamily = "'tianShuSongDemiBold(+]', CatVTONHomeCustomFont, 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif";
      }
    });
  }
  function applyActive(nav) {
    if (!nav) return;
    applyNavFonts(nav);
    var active = activeLabel();
    var labels = navLabelNodes(nav);
    Object.keys(NAVS).forEach(function (label) {
      if (!labels[label]) return;
      labels[label].style.color = label === active ? "#513526" : "#000000";
      labels[label].style.cursor = "pointer";
      bindNode(labels[label], NAVS[label]);
    });
    clearUnderline(nav);
    var target = labels[active];
    if (target) {
      var line = document.createElement("img");
      line.setAttribute("data-catvton-nav-line", "1");
      line.src = LINE_SRC;
      line.style.position = "absolute";
      line.style.width = "80px";
      line.style.height = "4px";
      line.style.top = "71px";
      line.style.left = (target.offsetLeft + target.offsetWidth / 2 - 40) + "px";
      line.style.overflow = "hidden";
      line.style.pointerEvents = "none";
      nav.appendChild(line);
    }
  }
  function resizeFixedNav() {
    var shell = document.getElementById("catvton-shared-fixed-nav-shell");
    var stage = document.getElementById("catvton-shared-fixed-nav-stage");
    var nav = document.getElementById("catvton-shared-fixed-nav");
    if (!shell || !stage || !nav) return;
    var scale = navScale();
    shell.style.height = (NAV_HEIGHT * scale) + "px";
    stage.style.width = (DESIGN_WIDTH * scale) + "px";
    stage.style.height = (NAV_HEIGHT * scale) + "px";
    nav.style.width = DESIGN_WIDTH + "px";
    nav.style.height = NAV_HEIGHT + "px";
    nav.style.left = "0";
    nav.style.top = "0";
    nav.style.transformOrigin = "top left";
    nav.style.transform = "scale(" + scale + ")";
  }
  function ensureFixedNav() {
    var root = designRoot();
    var original = findOriginalNav(root);
    if (!original) return false;
    applyActive(original);

    var shell = document.getElementById("catvton-shared-fixed-nav-shell");
    var stage = document.getElementById("catvton-shared-fixed-nav-stage");
    var fixed = document.getElementById("catvton-shared-fixed-nav");

    if (!shell) {
      shell = document.createElement("div");
      shell.id = "catvton-shared-fixed-nav-shell";
      document.body.appendChild(shell);
    }
    if (!stage) {
      stage = document.createElement("div");
      stage.id = "catvton-shared-fixed-nav-stage";
      shell.appendChild(stage);
    }
    if (!fixed) {
      fixed = original.cloneNode(true);
      fixed.id = "catvton-shared-fixed-nav";
      Array.prototype.slice.call(fixed.querySelectorAll("[data-catvton-nav-bound]")).forEach(function(n){n.removeAttribute("data-catvton-nav-bound")});
      fixed.removeAttribute("data-catvton-nav-bound");
      stage.appendChild(fixed);
    } else if (fixed.parentNode !== stage) {
      stage.appendChild(fixed);
    }

    shell.style.position = "fixed";
    shell.style.left = "0";
    shell.style.top = "0";
    shell.style.width = "100%";
    shell.style.zIndex = "99999";
    shell.style.display = "flex";
    shell.style.justifyContent = "center";
    shell.style.alignItems = "flex-start";
    shell.style.pointerEvents = "none";
    shell.style.overflow = "visible";
    shell.style.background = "transparent";

    stage.style.position = "relative";
    stage.style.flex = "0 0 auto";
    stage.style.pointerEvents = "none";
    stage.style.overflow = "visible";

    fixed.style.position = "absolute";
    fixed.style.left = "0";
    fixed.style.top = "0";
    fixed.style.right = "auto";
    fixed.style.zIndex = "1";
    fixed.style.margin = "0";
    fixed.style.overflow = "hidden";
    fixed.style.pointerEvents = "auto";
    fixed.style.boxShadow = "0 8px 22px rgba(81, 53, 38, 0.06)";
    fixed.style.background = "#fffdf9";

    applyActive(fixed);
    resizeFixedNav();
    return true;
  }
  function boot(attempt) {
    if (ensureFixedNav()) return;
    if (attempt < 40) window.setTimeout(function () { boot(attempt + 1); }, 50);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { boot(0); });
  else boot(0);
  window.addEventListener("resize", resizeFixedNav);
  window.addEventListener("orientationchange", resizeFixedNav);
  window.addEventListener("pageshow", function () {
    document.body.classList.remove("catvton-page-leaving");
    ensureFixedNav();
  });

/* product-cloth-auto-injection */
function getTryonQueryParam(name){
  try{
    var u=new URL(window.location.href);
    return u.searchParams.get(name);
  }catch(e){return null}
}
function setProductClothTypeFromQuery(t){
  if(!t)return;
  t=String(t).toLowerCase();
  if(['upper','lower','overall'].indexOf(t)<0)return;
  try{state.clothType=t;}catch(e){}
  document.querySelectorAll('.cat-show-type-btn,.show-type-btn,.param-chip,[data-show-type],[data-cloth]').forEach(function(b){
    var v=(b.dataset.showType||b.dataset.cloth||b.getAttribute('data-value')||'').toLowerCase();
    if(v){
      b.classList.toggle('active',v===t);
    }
  });
  var select=document.querySelector('select[name="cloth_type"],#cloth-type,#show-type');
  if(select){select.value=t;}
}
async function autoLoadProductClothFromQuery(){
  var clothUrl=getTryonQueryParam('cloth_url')||getTryonQueryParam('product_cloth')||getTryonQueryParam('product_image');
  var clothType=getTryonQueryParam('cloth_type')||getTryonQueryParam('show_type');
  if(!clothUrl)return;
  setProductClothTypeFromQuery(clothType);
  try{
    var proxy='/tryon-product-image?url='+encodeURIComponent(clothUrl);
    var res=await fetch(proxy,{cache:'no-store'});
    if(!res.ok)throw new Error('商品图加载失败');
    var blob=await res.blob();
    var ext='png';
    if(blob.type&&blob.type.indexOf('jpeg')>=0)ext='jpg';
    if(blob.type&&blob.type.indexOf('webp')>=0)ext='webp';
    var file=new File([blob],'product_cloth.'+ext,{type:blob.type||'image/png'});
    try{state.clothFile=file;}catch(e){}
    // Prefer existing helper if the page has one.
    if(typeof setImg==='function'){
      try{setImg('cat-cloth-zone','cat-cloth-img',file);return;}catch(e){}
      try{setImg('cloth-zone','cloth-img',file);return;}catch(e){}
      try{setImg('param-cloth-zone','param-cloth-img',file);return;}catch(e){}
    }
    var img=document.getElementById('cat-cloth-img')||document.getElementById('cloth-img')||document.getElementById('param-cloth-img')||document.querySelector('.cloth-preview img,.cat-cloth-preview img');
    var zone=document.getElementById('cat-cloth-zone')||document.getElementById('cloth-zone')||document.getElementById('param-cloth-zone')||(img?img.parentElement:null);
    if(img){
      img.src=URL.createObjectURL(file);
      img.style.display='block';
      if(zone)zone.classList.add('has-image');
    }
    var input=document.getElementById('cat-cloth-input')||document.getElementById('cloth-input')||document.querySelector('input[type=file][name*=cloth],input[type=file]#cloth_image');
    if(input){
      try{
        var dt=new DataTransfer();
        dt.items.add(file);
        input.files=dt.files;
        input.dispatchEvent(new Event('change',{bubbles:true}));
      }catch(e){}
    }
  }catch(e){
    console.warn('[CatVTON] product cloth auto load failed:',e);
  }
}
window.addEventListener('DOMContentLoaded',function(){
  window.setTimeout(autoLoadProductClothFromQuery,80);
});
window.setTimeout(autoLoadProductClothFromQuery,300);

})();
</script>
<style id="catvton-shared-fixed-nav-style">
html, body { scroll-behavior: smooth; overflow-x: hidden; }
#catvton-home-adaptive-stage,#catvton-basic-stage{transition:opacity .18s ease,transform .18s ease;}
#catvton-shared-fixed-nav-shell{position:fixed;left:0;top:0;width:100%;z-index:99999;display:flex;justify-content:center;align-items:flex-start;pointer-events:none;overflow:visible;background:transparent;}
#catvton-shared-fixed-nav-stage{position:relative;flex:0 0 auto;pointer-events:none;overflow:visible;}
#catvton-shared-fixed-nav{position:absolute;left:0;top:0;pointer-events:auto;}
#catvton-shared-fixed-nav,
#catvton-shared-fixed-nav * {
  -webkit-font-smoothing: antialiased;
  text-rendering: geometricPrecision;
}
#catvton-shared-fixed-nav .catvton-gfsdidot-text { font-family: CatVTONHomeGFSDidot, 'Times New Roman', Georgia, serif !important; }
#catvton-shared-fixed-nav .catvton-nav-cn-text { font-family: 'tianShuSongDemiBold(+]', CatVTONHomeCustomFont, 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif !important; }
</style>

<script id="catvton-basic-interactive-script">
(function(){
var DESIGN_WIDTH=1440,DESIGN_HEIGHT=2064,MAX_SCALE=1.12,MIN_SCALE=.28;
var state={personBlob:null,personName:'',clothBlob:null,clothName:'',brushMode:'draw',brushSize:20,maskZoom:1,lastObjectUrls:[]};
function qs(id){return document.getElementById(id)}function px(n){return n+'px'}function setRect(el,l,t,w,h){el.style.left=px(l);el.style.top=px(t);el.style.width=px(w);el.style.height=px(h)}
function makeEl(tag,attrs,parent){var el=document.createElement(tag);Object.keys(attrs||{}).forEach(function(k){if(k==='className')el.className=attrs[k];else if(k==='text')el.textContent=attrs[k];else if(k==='html')el.innerHTML=attrs[k];else el.setAttribute(k,attrs[k])});if(parent)parent.appendChild(el);return el}
function vw(){return Math.max(document.documentElement.clientWidth||0,window.innerWidth||0)}function resizePage(){var st=qs('catvton-basic-stage'),root=qs('catvton-basic-design-root');if(!st||!root)return;var scale=vw()/DESIGN_WIDTH;scale=Math.min(scale,MAX_SCALE);scale=Math.max(scale,MIN_SCALE);st.style.width=px(DESIGN_WIDTH*scale);st.style.height=px(DESIGN_HEIGHT*scale);root.style.transform='scale('+scale+')'}
function setupPage(){if(qs('catvton-basic-shell')){resizePage();return}var root=document.body.querySelector(':scope > div.relative')||document.body.querySelector(':scope > div');if(!root)return;root.id='catvton-basic-design-root';var shell=makeEl('div',{id:'catvton-basic-shell'},null),stage=makeEl('div',{id:'catvton-basic-stage'},null);document.body.insertBefore(shell,root);stage.appendChild(root);shell.appendChild(stage);resizePage()}
function nav(label,url){Array.prototype.slice.call(document.querySelectorAll('div,span,a,button')).forEach(function(n){if((n.textContent||'').trim()===label){n.style.cursor='pointer';if(n.__catvtonBasicNavBound!==true){n.__catvtonBasicNavBound=true;n.removeAttribute('data-catvton-basic-nav-bound');n.addEventListener('click',function(e){e.preventDefault();e.stopPropagation();if(window.catvtonSmoothNavigate)window.catvtonSmoothNavigate(url);else location.href=url})}}})}
function fixStaticText(){['5.Interence Step','6.CFG','7.Random Seed','8.Show Type'].forEach(function(t){Array.prototype.slice.call(document.querySelectorAll('div,span')).forEach(function(n){if((n.textContent||'').trim()===t){n.style.whiteSpace='nowrap';n.style.textAlign='left';n.style.width='max-content';n.style.minWidth='max-content';}})});Array.prototype.slice.call(document.querySelectorAll('#catvton-basic-design-root div,#catvton-basic-design-root span')).forEach(function(n){var txt=(n.textContent||'').trim();if(txt==='支持手动 Mask 绘制，优先级高于自动 Mask'){n.classList.add('cat-mask-help-nowrap');n.style.whiteSpace='nowrap';n.style.fontSize='15px';n.style.left='12.25rem';n.style.width='max-content';n.style.minWidth='max-content';n.style.textAlign='left';}});var metaMap={'Step 50':'meta-step','CFG 2.5':'meta-cfg','Seed 40':'meta-seed'};function leafText(n){return n.children.length===0 || Array.prototype.every.call(n.children,function(c){return c.tagName==='BR'})}Array.prototype.slice.call(document.querySelectorAll('#catvton-basic-design-root div,#catvton-basic-design-root span')).forEach(function(n){var txt=(n.textContent||'').trim();if(metaMap[txt]&&!qs(metaMap[txt])&&leafText(n)){n.id=metaMap[txt];n.classList.add('cat-static-meta-text');n.style.whiteSpace='nowrap'}else if(/^\d{4}\.\d{2}\.\d{2}/.test(txt)&&!qs('meta-time')&&leafText(n)){n.id='meta-time';n.classList.add('cat-static-meta-text');n.style.whiteSpace='nowrap'}})}
function remember(url){state.lastObjectUrls.push(url);if(state.lastObjectUrls.length>16){try{URL.revokeObjectURL(state.lastObjectUrls.shift())}catch(e){}}}
function setPreview(id,url){var c=qs(id+'-card'),img=qs(id+'-img');if(c&&img){img.src=url;c.classList.add('has-image')}}
function setBlob(id,blob,name,img,zone){var url=URL.createObjectURL(blob);remember(url);img.src=url;zone.classList.add('has-image');if(id==='person'){state.personBlob=blob;state.personName=name||'person.png';syncMask(url);setPreview('thumb-person',url)}else{state.clothBlob=blob;state.clothName=name||'cloth.png';setPreview('thumb-cloth',url)}}
function uploadZone(layer,id,text,l,t,w,h){var input=makeEl('input',{id:id+'-input',className:'cat-hidden-input',type:'file',accept:'image/*'},layer),zone=makeEl('div',{id:id+'-zone',className:'cat-upload-zone'},layer);setRect(zone,l,t,w,h);var img=makeEl('img',{id:id+'-preview',alt:text},zone);makeEl('div',{className:'cat-upload-placeholder',html:'<strong>'+text+'</strong><span>点击上传图像</span>'},zone);zone.onclick=function(){input.click()};input.onchange=function(){if(input.files&&input.files[0])setBlob(id,input.files[0],input.files[0].name,img,zone)};return zone}
function syncMask(url){var stage=qs('cat-mask-stage'),img=qs('cat-mask-image');if(stage&&img){img.src=url;stage.classList.add('has-image');clearMask(false)}}
function clearMask(msg){var c=qs('cat-mask-canvas');if(!c)return;var ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);if(msg)setStatus('已清除手动 Mask，生成时将使用自动 Mask。')}
function setTool(m){state.brushMode=m;['draw','erase'].forEach(function(x){var el=qs('tool-'+x);if(el)el.classList.toggle('active',x===m)})}
function updateBrush(v){state.brushSize=parseInt(v||20,10);var el=qs('brush-size-value');if(el)el.textContent=String(state.brushSize)}
function updateZoom(v){state.maskZoom=parseFloat(v||1);var inner=qs('cat-mask-inner'),el=qs('mask-zoom-value');if(inner)inner.style.transform='scale('+state.maskZoom+')';if(el)el.textContent=Math.round(state.maskZoom*100)+'%'}
function setupMask(){var c=qs('cat-mask-canvas');if(!c)return;var ctx=c.getContext('2d');function resize(){var r=c.getBoundingClientRect(),s=window.devicePixelRatio||1;c.width=Math.max(1,Math.round(r.width*s));c.height=Math.max(1,Math.round(r.height*s));ctx.setTransform(s,0,0,s,0,0);ctx.lineCap='round';ctx.lineJoin='round'}setTimeout(resize,50);window.addEventListener('resize',resize);var drawing=false;function pt(e){var r=c.getBoundingClientRect(),cx=e.clientX,cy=e.clientY;if(e.touches&&e.touches[0]){cx=e.touches[0].clientX;cy=e.touches[0].clientY}return{x:(cx-r.left)*(c.width/r.width)/(window.devicePixelRatio||1),y:(cy-r.top)*(c.height/r.height)/(window.devicePixelRatio||1)}}function start(e){if(!state.personBlob)return;drawing=true;var p=pt(e);ctx.beginPath();ctx.moveTo(p.x,p.y);e.preventDefault()}function move(e){if(!drawing)return;var p=pt(e);ctx.lineWidth=state.brushSize;if(state.brushMode==='erase'){ctx.globalCompositeOperation='destination-out';ctx.strokeStyle='rgba(0,0,0,1)'}else{ctx.globalCompositeOperation='source-over';ctx.strokeStyle='rgba(255,255,255,.58)'}ctx.lineTo(p.x,p.y);ctx.stroke();e.preventDefault()}function end(){drawing=false;ctx.closePath();ctx.globalCompositeOperation='source-over'}c.addEventListener('mousedown',start);c.addEventListener('mousemove',move);window.addEventListener('mouseup',end);c.addEventListener('touchstart',start,{passive:false});c.addEventListener('touchmove',move,{passive:false});window.addEventListener('touchend',end)}
function chips(sel,hid){var list=Array.prototype.slice.call(document.querySelectorAll(sel));list.forEach(function(ch){ch.onclick=function(){list.forEach(function(c){c.classList.remove('active')});ch.classList.add('active');qs(hid).value=ch.getAttribute('data-value');if(hid==='show-type-value')updateShowTypeVisibility()}})}
function rangeVal(id){var i=qs(id),p=qs(id+'-value');if(!i||!p)return;function r(){p.textContent=i.value}i.addEventListener('input',r);r()}
function setStatus(t){window.catvtonLastStatus=t||'';try{console.log('[CatVTON]',t)}catch(e){}}
function markStaticPreviewGroups(){var map={'人物图像':'static-thumb-person','服装图像':'static-thumb-cloth','Mask区域':'static-thumb-mask'};Array.prototype.slice.call(document.querySelectorAll('#catvton-basic-design-root div,#catvton-basic-design-root span')).forEach(function(n){var txt=(n.textContent||'').trim();if(map[txt]&&!qs(map[txt])&&n.parentElement){n.parentElement.id=map[txt]}})}
function setPreviewImageVisible(id,show){var card=qs(id),img=null;if(card){img=card.querySelector('img')}if(img){img.style.display=show?'block':'none';img.style.visibility=show?'visible':'hidden'}if(card){card.style.visibility='visible';card.style.pointerEvents='auto'}}
function updateShowTypeVisibility(){var v=qs('show-type-value'),mode=v?v.value:'result only';var showInput=mode!=='result only',showMask=mode==='input & mask & result';setPreviewImageVisible('thumb-person-card',showInput);setPreviewImageVisible('thumb-cloth-card',showInput);setPreviewImageVisible('thumb-mask-card',showMask)}
function canvasHasMask(c){var d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;for(var i=3;i<d.length;i+=4){if(d[i]>0)return true}return false}
function maskData(){var c=qs('cat-mask-canvas');return c&&canvasHasMask(c)?c.toDataURL('image/png'):''}
function meta(m){if(!qs('meta-step')||!qs('meta-cfg')||!qs('meta-seed')||!qs('meta-time'))fixStaticText();var a=qs('meta-step'),b=qs('meta-cfg'),c=qs('meta-seed'),d=qs('meta-time');if(a)a.textContent='Step '+m.steps;if(b)b.textContent='CFG '+m.cfg;if(c)c.textContent='Seed '+m.seed;if(d)d.textContent=m.finished_at||'';[a,b,c,d].forEach(function(x){if(x){x.classList.add('cat-static-meta-text');x.style.whiteSpace='nowrap';x.style.fontSize='16px';x.style.lineHeight='30px';}})}
function result(data){var box=qs('result-box'),img=qs('result-img');if(box&&img){img.src=data;box.classList.add('has-image')}}function maskPreview(data){var c=qs('thumb-mask-card'),img=qs('thumb-mask-img');if(c&&img){img.src=data;c.classList.add('has-image')}}
function exampleTitle(category){return {'person1':'人物案例1','person2':'人物案例2','upper':'上衣案例','overall':'裙装案例'}[category]||'示例资源'}
function closeExampleModal(){var m=qs('cat-example-modal');if(m)m.remove()}

function positionExampleModal(mask){
  if(!mask)return;
  function apply(){
    try{
      var p=window.parent;
      var fe=p.document.getElementById('catvton-content-frame');
      if(!fe){mask.style.position='fixed';mask.style.inset='0';mask.style.height='100vh';return}
      var r=fe.getBoundingClientRect();
      var vh=p.innerHeight||document.documentElement.clientHeight||window.innerHeight||720;
      var vw=p.innerWidth||document.documentElement.clientWidth||window.innerWidth||1280;
      var top=Math.max(0,-r.top);
      var bottom=Math.min(r.height,vh-r.top);
      var h=Math.max(320,bottom-top);
      mask.style.position='absolute';
      mask.style.left='0px';
      mask.style.top=top+'px';
      mask.style.width=Math.max(document.documentElement.scrollWidth||0,vw)+'px';
      mask.style.height=h+'px';
      mask.style.minHeight='320px';
      mask.style.display='flex';
      mask.style.alignItems='center';
      mask.style.justifyContent='center';
      mask.style.fontFamily="'tianShuSongDemiBold(+]','CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif";
    }catch(e){
      mask.style.position='fixed';
      mask.style.inset='0';
      mask.style.height='100vh';
    }
  }
  apply();
  if(mask.__catExamplePositionBound)return;
  mask.__catExamplePositionBound=true;
  try{
    window.parent.addEventListener('scroll',apply,{passive:true});
    window.parent.addEventListener('resize',apply);
  }catch(e){}
  window.addEventListener('resize',apply);
  setTimeout(apply,60);
  setTimeout(apply,220);
}

async function loadExampleFile(category,url,name){setStatus('正在加载示例资源...');var resp=await fetch(url);if(!resp.ok){setStatus('示例资源加载失败。');return}var blob=await resp.blob();if(category.indexOf('person')===0)setBlob('person',blob,name||category+'.png',qs('person-preview'),qs('person-zone'));else setBlob('cloth',blob,name||category+'.png',qs('cloth-preview'),qs('cloth-zone'));closeExampleModal();setStatus('示例资源已加载。')}
async function loadExample(key){return loadExampleFile(key,'/tryon-example/'+key,key+'.png')}
async function openExampleModal(category){closeExampleModal();var mask=makeEl('div',{id:'cat-example-modal',className:'cat-example-modal-mask'},document.body);positionExampleModal(mask);var card=makeEl('div',{className:'cat-example-modal-card'},mask);var head=makeEl('div',{className:'cat-example-modal-head'},card);makeEl('div',{text:exampleTitle(category)+' · 选择案例'},head);makeEl('button',{type:'button',className:'cat-example-modal-close',text:'×','aria-label':'关闭'},head).onclick=closeExampleModal;var grid=makeEl('div',{className:'cat-example-grid'},card);mask.addEventListener('click',function(e){if(e.target===mask)closeExampleModal()});try{var resp=await fetch('/tryon-example-list/'+category),payload=await resp.json();if(!resp.ok||!payload.ok)throw new Error('示例列表加载失败');if(!payload.items.length){grid.textContent='暂无可用案例';return}payload.items.forEach(function(item){var one=makeEl('button',{type:'button',className:'cat-example-item'},grid);var im=makeEl('img',{src:item.url,alt:item.label},one);makeEl('div',{text:item.label},one);one.onclick=function(){loadExampleFile(category,item.url,item.filename||item.label)}})}catch(e){grid.textContent='示例资源加载失败。'}}
async function submit(){if(!state.personBlob){setStatus('请先上传或加载人物图像。');return}if(!state.clothBlob){setStatus('请先上传或加载服装图像。');return}var btn=qs('submit-tryon'),box=qs('result-box');if(btn)btn.disabled=true;if(box)box.classList.add('loading');setStatus('模型推理中，请等待当前任务完成。');var fd=new FormData();fd.append('person_image',state.personBlob,state.personName||'person.png');fd.append('cloth_image',state.clothBlob,state.clothName||'cloth.png');fd.append('mask_data',maskData());fd.append('cloth_type',qs('cloth-type-value').value);fd.append('steps',qs('steps-range').value);fd.append('cfg',qs('cfg-range').value);fd.append('seed',qs('seed-range').value);fd.append('show_type',qs('show-type-value').value);try{var resp=await fetch('/tryon-api/run',{method:'POST',body:fd}),p=await resp.json();if(!resp.ok||!p.ok)throw new Error(p.error||'推理失败');result(p.result_image);maskPreview(p.mask_image);meta(p.metadata);updateShowTypeVisibility();setStatus(p.status||'试穿完成。')}catch(e){setStatus('推理失败：'+e.message)}finally{if(btn)btn.disabled=false;if(box)box.classList.remove('loading')}}
function layer(){var root=qs('catvton-basic-design-root');if(!root||qs('catvton-basic-layer'))return;var l=makeEl('div',{id:'catvton-basic-layer',className:'catvton-basic-layer'},root);uploadZone(l,'person','人物图像上传',70,646,243,242);uploadZone(l,'cloth','服装图像上传',349,646,243,242);var ms=makeEl('div',{id:'cat-mask-stage',className:'cat-mask-stage'},l);setRect(ms,78,956,328,198);var mi=makeEl('div',{id:'cat-mask-inner',className:'cat-mask-inner'},ms);makeEl('img',{id:'cat-mask-image'},mi);makeEl('canvas',{id:'cat-mask-canvas'},mi);makeEl('div',{className:'cat-mask-empty',html:'上传人物图像后<br>此处同步显示并支持绘制 Mask'},ms);var tools=makeEl('div',{className:'cat-mask-tools'},l);setRect(tools,426,976,152,180);makeEl('button',{id:'tool-draw',className:'cat-tool-btn active',type:'button',text:'画笔'},tools).onclick=function(){setTool('draw')};makeEl('button',{id:'tool-erase',className:'cat-tool-btn',type:'button',text:'橡皮擦'},tools).onclick=function(){setTool('erase')};makeEl('button',{id:'tool-clear',className:'cat-tool-btn',type:'button',text:'清除'},tools).onclick=function(){clearMask(true)};makeEl('div',{style:'width:152px;color:#7a553d;font-size:14px;',html:'画笔大小 <span id="brush-size-value">20</span><input id="brush-size-input" type="range" min="4" max="60" value="20" style="width:150px;accent-color:#7a553d;">'},tools);makeEl('div',{style:'width:152px;color:#7a553d;font-size:14px;',html:'放大比例 <span id="mask-zoom-value">100%</span><input id="mask-zoom-input" type="range" min="1" max="2.5" step="0.1" value="1" style="width:150px;accent-color:#7a553d;">'},tools);var ct=makeEl('div',{className:'cat-segmented'},l);setRect(ct,86,1231,470,38);makeEl('input',{type:'hidden',id:'cloth-type-value',value:'upper'},ct);[['upper','upper'],['lower','lower'],['overall','overall']].forEach(function(it,i){makeEl('button',{type:'button',className:'cat-option-chip cat-cloth-chip'+(i===0?' active':''),'data-value':it[0],text:it[1]},ct)});var step=makeEl('div',{className:'cat-range-control'},l);setRect(step,245,1389,367,32);step.innerHTML='<input id="steps-range" type="range" min="10" max="100" step="5" value="50"><span id="steps-range-value" class="cat-value-pill">50</span>';var cfg=makeEl('div',{className:'cat-range-control'},l);setRect(cfg,245,1436,367,32);cfg.innerHTML='<input id="cfg-range" type="range" min="0" max="7.5" step="0.5" value="2.5"><span id="cfg-range-value" class="cat-value-pill">2.5</span>';var seed=makeEl('div',{className:'cat-range-control'},l);setRect(seed,245,1483,367,32);seed.innerHTML='<input id="seed-range" type="range" min="-1" max="10000" step="1" value="40"><span id="seed-range-value" class="cat-value-pill">40</span>';var st=makeEl('div',{className:'cat-segmented'},l);setRect(st,202,1528,410,38);st.classList.add('cat-show-segment');makeEl('input',{type:'hidden',id:'show-type-value',value:'result only'},st);[['result only','result only'],['input & result','input&result'],['input & mask & result','input&result&mask']].forEach(function(it,i){makeEl('button',{type:'button',className:'cat-option-chip cat-show-chip'+(i===0?' active':''),'data-value':it[0],text:it[1]},st)});var sub=makeEl('button',{id:'submit-tryon',type:'button',className:'cat-submit-hitbox','aria-label':'开始单次生成'},l);setRect(sub,81,1580,517,48);sub.onclick=submit;[['person1',104,1946],['person2',279,1946],['upper',454,1946],['overall',629,1946]].forEach(function(it){var b=makeEl('button',{type:'button',className:'cat-example-hit','aria-label':'打开示例资源'},l);setRect(b,it[1],it[2],112,34);b.onclick=function(){openExampleModal(it[0])}});[['thumb-person',713,685],['thumb-cloth',936,685],['thumb-mask',1159,685]].forEach(function(it){var c=makeEl('div',{id:it[0]+'-card',className:'cat-preview-card'},l);setRect(c,it[1],it[2],194,207);makeEl('img',{id:it[0]+'-img',className:'cat-preview-img'},c)});var rb=makeEl('div',{id:'result-box',className:'cat-result-box'},l);setRect(rb,715,1006,635,527);makeEl('img',{id:'result-img',className:'cat-result-img'},rb);makeEl('div',{className:'cat-upload-placeholder',html:'试穿结果将在这里显示<br>支持 result only / 对比 / Mask 对比'},rb);setupMask();markStaticPreviewGroups();chips('.cat-cloth-chip','cloth-type-value');chips('.cat-show-chip','show-type-value');rangeVal('steps-range');rangeVal('cfg-range');rangeVal('seed-range');updateShowTypeVisibility();qs('brush-size-input').addEventListener('input',function(){updateBrush(this.value)});qs('mask-zoom-input').addEventListener('input',function(){updateZoom(this.value)})}
function init(){setupPage();fixStaticText();nav('系统首页','/');nav('基础虚拟试穿','/tryon');nav('参数实验','/recommend');layer();setTimeout(function(){window.dispatchEvent(new Event('pageshow'))},60)}if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();window.addEventListener('resize',resizePage);window.addEventListener('orientationchange',resizePage);
})();
</script>
'''
    if "</head>" in html:
        html = html.replace("</head>", assets + "\n  </head>")
    else:
        html = assets + html
    return html


def load_basic_html(project_root: Path) -> str:
    basic_path = project_root / BASIC_HTML_NAME
    if not basic_path.exists():
        return """
        <!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1.0"><title>基础虚拟试穿</title></head>
        <body style="font-family:Microsoft YaHei,Arial,sans-serif;padding:40px"><h1>基础虚拟试穿</h1><p>未找到 basic_test.html，请确认文件位于项目根目录。</p><p><a href="/">返回系统首页</a></p></body></html>
        """
    return _inject_basic_tryon_assets(basic_path.read_text(encoding="utf-8"))


def register_basic_tryon_routes(
    app,
    *,
    project_root: Path,
    args,
    automasker,
    mask_processor,
    run_tryon_inference,
    build_display_image,
    save_generation_outputs,
    build_output_paths,
):
    @app.get("/tryon_content", response_class=HTMLResponse, include_in_schema=False)
    async def basic_tryon_page():
        return HTMLResponse(load_basic_html(project_root))

    @app.get("/basic_tryon_content", response_class=HTMLResponse, include_in_schema=False)
    async def basic_tryon_page_alias():
        return HTMLResponse(load_basic_html(project_root))

    @app.get("/tryon-example/{kind}", include_in_schema=False)
    async def tryon_example(kind: str):
        path = _example_path(project_root, kind)
        if path is None:
            return Response(status_code=404)
        return FileResponse(path)



    @app.get("/tryon-example-list/{category}", include_in_schema=False)
    async def tryon_example_list(category: str):
        return JSONResponse({"ok": True, "items": _example_items(project_root, category)})

    @app.get("/tryon-example-file/{category}/{index}", include_in_schema=False)
    async def tryon_example_file(category: str, index: int):
        items = _example_items(project_root, category)
        if index < 0 or index >= len(items):
            return Response(status_code=404)
        folder = _example_folder(project_root, category)
        if folder is None:
            return Response(status_code=404)
        files = [
            item for item in sorted(folder.iterdir())
            if item.is_file() and item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        if index >= len(files):
            return Response(status_code=404)
        return FileResponse(files[index])


    @app.get("/tryon-product-image", include_in_schema=False)
    async def tryon_product_image(url: str):
        """Proxy product cloth images for same-origin auto-loading in the basic try-on page."""
        try:
            raw_url = urllib.parse.unquote(url or "").strip()
            if not raw_url:
                return Response(status_code=400)
            # Local static path support, e.g. /resource/demo/example.png
            if raw_url.startswith("/"):
                local_path = (project_root / raw_url.lstrip("/")).resolve()
                if not str(local_path).startswith(str(project_root.resolve())) or not local_path.exists():
                    return Response(status_code=404)
                return FileResponse(local_path)
            # Remote image support. Restrict to http/https.
            parsed = urllib.parse.urlparse(raw_url)
            if parsed.scheme not in {"http", "https"}:
                return Response(status_code=400)
            req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "image/png")
                if not ctype.startswith("image/"):
                    ctype = "image/png"
                return Response(content=data, media_type=ctype)
        except Exception:
            return Response(status_code=500)

    @app.post("/tryon-api/run", include_in_schema=False)
    async def tryon_api_run(
        person_image: UploadFile = File(...),
        cloth_image: UploadFile = File(...),
        mask_data: str = Form(""),
        cloth_type: str = Form("upper"),
        steps: int = Form(50),
        cfg: float = Form(2.5),
        seed: int = Form(40),
        show_type: str = Form("result only"),
    ):
        started = time.time()
        try:
            person_raw = await person_image.read()
            cloth_raw = await cloth_image.read()
            person = Image.open(io.BytesIO(person_raw)).convert("RGB")
            cloth = Image.open(io.BytesIO(cloth_raw)).convert("RGB")
            person = resize_and_crop(person, (args.width, args.height))
            cloth = resize_and_padding(cloth, (args.width, args.height))
            manual_mask = _data_url_to_mask(mask_data)
            if manual_mask is not None:
                base_mask = resize_and_crop(manual_mask, (args.width, args.height))
                mask_source = "manual"
            else:
                base_mask = automasker(person, cloth_type)["mask"]
                mask_source = "auto"
            mask = mask_processor.blur(base_mask, blur_factor=9)
            safe_steps = max(10, min(100, int(steps)))
            safe_cfg = max(0.0, min(7.5, float(cfg)))
            safe_seed = int(seed)
            normalized_show_type = _normalize_show_type(show_type)
            result = run_tryon_inference(person, cloth, mask, safe_steps, safe_cfg, safe_seed, args.repaint)
            masked_person = vis_mask(person, mask)
            display_image = build_display_image(normalized_show_type, person, masked_person, cloth, result)
            paths = build_output_paths(args.output_dir, tag="basic_ui")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            finished_display = datetime.now().strftime("%Y.%m.%d %H:%M")
            metadata = {
                "timestamp": timestamp,
                "finished_at_display": finished_display,
                "elapsed_seconds": round(time.time() - started, 2),
                "steps": safe_steps,
                "guidance_scale": safe_cfg,
                "seed": safe_seed,
                "cloth_type": cloth_type,
                "mask_source": mask_source,
                "mask_blur": 9,
                "repaint": bool(args.repaint),
                "show_type": normalized_show_type,
                "ui": "basic_test_html",
                "result_path": paths["result"],
                "compare_path": paths["compare"],
                "mask_path": paths["mask"],
            }
            save_generation_outputs(person, cloth, mask, result, paths, metadata, normalized_show_type)
            return JSONResponse(
                {
                    "ok": True,
                    "status": f"✅ 试穿完成。Mask 来源：{mask_source}，耗时 {metadata['elapsed_seconds']} 秒。",
                    "result_image": _pil_to_data_url(result),
                    "person_image": _pil_to_data_url(person),
                    "cloth_image": _pil_to_data_url(cloth),
                    "mask_image": _pil_to_data_url(base_mask.convert("RGB")),
                    "download_name": f"catvton_result_{timestamp}.png",
                    "metadata": {
                        "steps": safe_steps,
                        "cfg": safe_cfg,
                        "seed": safe_seed,
                        "finished_at": finished_display,
                        "mask_source": mask_source,
                        "cloth_type": cloth_type,
                        "show_type": normalized_show_type,
                        "elapsed_seconds": metadata["elapsed_seconds"],
                    },
                }
            )
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
