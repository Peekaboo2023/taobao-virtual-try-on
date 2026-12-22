import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
import uuid
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlparse, unquote

import gradio as gr
import uvicorn
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, Response
import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from pydantic import BaseModel

from model.cloth_masker import AutoMasker, vis_mask
from model.pipeline import CatVTONPipeline
from utils import init_weight_dtype, repaint_result, resize_and_crop, resize_and_padding
from basic_tryon_ui import register_basic_tryon_routes
from parameter_recommend_ui import register_parameter_recommend_routes


CLOTH_TYPE_LABELS = {
    "upper": "上装 / Upper",
    "lower": "下装 / Lower",
    "overall": "连体 / Overall",
}
SHOW_TYPE_LABELS = {
    "result only": "仅结果",
    "input & result": "输入 + 结果",
    "input & mask & result": "输入 + Mask + 结果",
}


PROJECT_ROOT = Path(__file__).resolve().parent
TRYOFF_PROJECT_DIR = PROJECT_ROOT.parent / "try-off-anyone"
TRYOFF_OUTPUT_DIR = TRYOFF_PROJECT_DIR / "data"
TRYOFF_TIMEOUT_SECONDS = 900
TRYOFF_OUTPUT_WAIT_SECONDS = 30
TRYOFF_PYTHON_EXE = os.environ.get("TRYOFF_PYTHON_EXE", sys.executable)


class ProductClothExtractRequest(BaseModel):
    """Request body for receiving a product/model image URL from an e-commerce page."""
    image_url: str
    cloth_type: str = "upper"
    page_url: Optional[str] = None
    title: Optional[str] = None
    # True: treat the selected image as a clean product garment image and skip try-off-anyone.
    # False: treat the selected image as a model-wearing image and run try-off-anyone first.
    direct_use: bool = False

HOME_HTML_PATH = PROJECT_ROOT / "index.html"
HOME_FONT_DIR = PROJECT_ROOT / "assets" / "fonts"
HOME_FONT_PREFERRED_NAME = "home-custom.ttf"
HOME_GFSDIDOT_FONT_PREFERRED_NAME = "GFSDidot-Regular.ttf"


def resolve_home_font_path():
    """Return the general Chinese homepage font if the user has placed it in assets/fonts."""
    preferred_path = HOME_FONT_DIR / HOME_FONT_PREFERRED_NAME
    if preferred_path.exists():
        return preferred_path

    # Avoid accidentally using GFSDidot as the global Chinese UI font.
    for pattern in ("*.ttf", "*.otf", "*.woff", "*.woff2"):
        candidates = [
            item for item in sorted(HOME_FONT_DIR.glob(pattern))
            if "gfsdidot" not in item.name.lower()
        ]
        if candidates:
            return candidates[0]
    return None


def resolve_home_gfsdidot_font_path():
    """Return the GFSDidot font used by the CatVTON logo and English title text."""
    preferred_path = HOME_FONT_DIR / HOME_GFSDIDOT_FONT_PREFERRED_NAME
    if preferred_path.exists():
        return preferred_path

    for pattern in ("*.ttf", "*.otf", "*.woff", "*.woff2"):
        candidates = [
            item for item in sorted(HOME_FONT_DIR.glob(pattern))
            if "gfsdidot" in item.name.lower() or "didot" in item.name.lower()
        ]
        if candidates:
            return candidates[0]
    return None


def inject_home_custom_font(html: str) -> str:
    """Apply the general homepage font and GFSDidot overrides for selected text."""
    # The exported page has one mixed Chinese/English title. Wrap only the CatVTON token
    # so the Chinese parts keep the general homepage font.
    html = html.replace(
        "基础 CatVTON 的<br />智能虚拟试衣系统",
        "基础 <span class=\"catvton-gfsdidot-text\">CatVTON</span> 的<br />智能虚拟试衣系统",
    )

    font_assets = """
<style id="catvton-home-custom-font-style">
  @font-face {
    font-family: 'CatVTONHomeCustomFont';
    src: url('/home-font/home-custom.ttf') format('truetype');
    font-weight: 100 900;
    font-style: normal;
    font-display: swap;
  }

  @font-face {
    font-family: 'CatVTONHomeGFSDidot';
    src: url('/home-font/gfsdidot.ttf') format('truetype');
    font-weight: 100 900;
    font-style: normal;
    font-display: swap;
  }

  html,
  body,
  #catvton-home-adaptive-shell,
  #catvton-home-adaptive-stage,
  #catvton-home-design-root,
  #catvton-home-design-root * {
    font-family: 'CatVTONHomeCustomFont', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', Arial, sans-serif !important;
  }

  #catvton-home-design-root [class*="GFSDidot"],
  #catvton-home-design-root .catvton-gfsdidot-text {
    font-family: 'CatVTONHomeGFSDidot', 'Times New Roman', Georgia, serif !important;
  }

  # Fine-tune exported homepage text blocks.
  # Keep the brand subtitle on one line, and style only the explanatory
  # paragraphs under the four workflow step titles.
  #catvton-home-design-root .catvton-nav-subtitle {
    white-space: nowrap !important;
    width: max-content !important;
    min-width: max-content !important;
  }

  #catvton-home-design-root .catvton-flow-desc {
    color: #383838 !important;
    font-size: 16px !important;
    line-height: 1.875rem !important;
    font-weight: 400 !important;
  }

</style>
"""
    if "catvton-home-custom-font-style" in html:
        return html
    if "</head>" in html:
        return html.replace("</head>", font_assets + "\n  </head>")
    return font_assets + html


def inject_home_responsive_layout(html: str) -> str:
    """Make the fixed-size exported homepage scale responsively in the browser."""
    viewport_meta = '<meta name="viewport" content="width=device-width, initial-scale=1.0" />'
    if 'name="viewport"' not in html and "</head>" in html:
        html = html.replace("</head>", f"    {viewport_meta}\n  </head>")

    responsive_assets = """
<style id="catvton-responsive-home-style">
  html,
  body {
    margin: 0;
    width: 100%;
    min-height: 100%;
    overflow-x: hidden;
    background: #fffdf9;
  }

  body {
    min-height: 100vh;
  }

  #catvton-home-adaptive-shell {
    width: 100%;
    min-height: 100vh;
    overflow: visible;
    display: flex;
    justify-content: center;
    align-items: flex-start;
    background: #fffdf9;
  }

  #catvton-home-adaptive-stage {
    position: relative;
    flex: 0 0 auto;
    transform-origin: top center;
  }

  #catvton-home-design-root {
    position: absolute !important;
    left: 0;
    top: 0;
    transform-origin: top left;
    will-change: transform;
  }

  @media (max-width: 640px) {
    #catvton-home-adaptive-shell {
      justify-content: flex-start;
    }
  }
</style>
<script id="catvton-responsive-home-script">
(function () {
  var DESIGN_WIDTH = 1440;
  var DESIGN_HEIGHT = 1864;
  var MAX_SCALE = 1.12;
  var MIN_SCALE = 0.28;

  function getViewportWidth() {
    return Math.max(document.documentElement.clientWidth || 0, window.innerWidth || 0);
  }

  function setupAdaptiveHome() {
    if (document.getElementById('catvton-home-adaptive-shell')) {
      resizeAdaptiveHome();
      return;
    }

    var root = document.body.querySelector(':scope > div.relative') || document.body.querySelector(':scope > div');
    if (!root) {
      return;
    }

    root.id = 'catvton-home-design-root';

    var shell = document.createElement('div');
    shell.id = 'catvton-home-adaptive-shell';

    var stage = document.createElement('div');
    stage.id = 'catvton-home-adaptive-stage';

    document.body.insertBefore(shell, root);
    stage.appendChild(root);
    shell.appendChild(stage);

    resizeAdaptiveHome();
  }

  function resizeAdaptiveHome() {
    var stage = document.getElementById('catvton-home-adaptive-stage');
    var root = document.getElementById('catvton-home-design-root');
    if (!stage || !root) {
      return;
    }

    var scale = getViewportWidth() / DESIGN_WIDTH;
    scale = Math.min(scale, MAX_SCALE);
    scale = Math.max(scale, MIN_SCALE);

    stage.style.width = (DESIGN_WIDTH * scale) + 'px';
    stage.style.height = (DESIGN_HEIGHT * scale) + 'px';
    root.style.transform = 'scale(' + scale + ')';
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupAdaptiveHome);
  } else {
    setupAdaptiveHome();
  }

  window.addEventListener('resize', resizeAdaptiveHome);
  window.addEventListener('orientationchange', resizeAdaptiveHome);
})();
</script>
"""

    if "</head>" in html:
        html = html.replace("</head>", responsive_assets + "\n  </head>")
    else:
        html = responsive_assets + html
    return html


def load_home_html():
    """Load the exported homepage and make its top navigation enter the Gradio try-on page."""
    if not HOME_HTML_PATH.exists():
        return """
        <!doctype html>
        <html lang="zh-CN">
        <head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>CatVTON</title></head>
        <body style="font-family: CatVTONHomeCustomFont, Microsoft YaHei, Arial, sans-serif; padding: 40px;">
          <h1>CatVTON 智能虚拟试衣系统</h1>
          <p>未找到首页文件 index.html，请确认文件位于项目根目录。</p>
          <p><a href="/tryon">进入基础虚拟试穿</a></p>
        </body>
        </html>
        """

    html = HOME_HTML_PATH.read_text(encoding="utf-8")
    html = inject_home_responsive_layout(html)
    html = inject_home_custom_font(html)
    nav_script = r"""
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

"""
    if "</body>" in html:
        return html.replace("</body>", nav_script + "\n</body>")
    return html + nav_script


def parse_args():
    parser = argparse.ArgumentParser(description="CatVTON intelligent virtual try-on demo.")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="booksforcharlie/stable-diffusion-inpainting",
        help="Base inpainting model path or HuggingFace model id.",
    )
    parser.add_argument(
        "--resume_path",
        type=str,
        default="zhengchong/CatVTON",
        help="Checkpoint path or HuggingFace model id of CatVTON.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="resource/demo/output",
        help="Directory for generated results and history metadata.",
    )
    parser.add_argument("--width", type=int, default=768, help="Input width used by the model.")
    parser.add_argument("--height", type=int, default=1024, help="Input height used by the model.")
    parser.add_argument(
        "--repaint",
        action="store_true",
        help="Default to preserving the original unmasked background in the final result.",
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        default=True,
        help="Enable TF32 on supported NVIDIA GPUs.",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode. bf16 requires a supported GPU.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. auto chooses CUDA when available.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    parser.add_argument(
        "--server_name",
        type=str,
        default="127.0.0.1",
        help="Gradio server host. Use 0.0.0.0 for LAN access.",
    )
    parser.add_argument("--server_port", type=int, default=7860, help="Gradio server port.")
    parser.add_argument("--local_rank", type=int, default=-1, help="Reserved for distributed launchers.")

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1:
        args.local_rank = env_local_rank
    return args


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available on this machine.")
    return device_arg


def resolve_weight_dtype(mixed_precision: str, device: str):
    if device == "cpu" and mixed_precision != "no":
        # CPU bf16/fp16 is easy to run into unsupported kernels; prefer a safe default.
        return torch.float32
    return init_weight_dtype(mixed_precision)


def image_grid(imgs, rows, cols):
    assert len(imgs) == rows * cols
    w, h = imgs[0].size
    grid = Image.new("RGB", size=(cols * w, rows * h))
    for i, img in enumerate(imgs):
        grid.paste(img, box=(i % cols * w, i // cols * h))
    return grid


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def build_output_paths(output_dir: str, tag: str = ""):
    now = datetime.now()
    day_dir = Path(output_dir) / now.strftime("%Y%m%d")
    ensure_dir(day_dir)
    prefix = now.strftime("%H%M%S_%f")[:-3]
    safe_tag = ""
    if tag:
        safe_tag = "_" + "".join(ch if ch.isalnum() else "_" for ch in str(tag))[:40].strip("_")
    return {
        "result": str(day_dir / f"{prefix}{safe_tag}_result.png"),
        "compare": str(day_dir / f"{prefix}{safe_tag}_compare.png"),
        "mask": str(day_dir / f"{prefix}{safe_tag}_mask.png"),
        "metadata": str(day_dir / f"{prefix}{safe_tag}_metadata.json"),
    }


def get_recent_results(output_dir: str, limit: int = 8):
    root = Path(output_dir)
    if not root.exists():
        return []
    result_files = sorted(root.glob("**/*_compare.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    gallery_items = []
    for path in result_files[:limit]:
        caption = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        gallery_items.append((str(path), caption))
    return gallery_items


def append_history(output_dir: str, record: dict):
    ensure_dir(output_dir)
    csv_path = Path(output_dir) / "history.csv"
    fieldnames = [
        "time",
        "mode",
        "scheme_name",
        "cloth_type",
        "steps",
        "guidance_scale",
        "seed",
        "mask_blur",
        "repaint",
        "show_type",
        "total_score",
        "result_path",
        "compare_path",
        "mask_path",
    ]
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: record.get(key, "") for key in fieldnames})
    return str(csv_path)


def extract_editor_paths(person_image):
    if person_image is None:
        raise gr.Error("请先上传人物图像。")
    background = person_image.get("background") if isinstance(person_image, dict) else None
    layers = person_image.get("layers", []) if isinstance(person_image, dict) else []
    if not background:
        raise gr.Error("请先上传人物图像。")
    mask_layer = layers[0] if layers and layers[0] else None
    return background, mask_layer


def load_manual_mask(mask_path):
    if not mask_path:
        return None
    mask = Image.open(mask_path).convert("L")
    mask_array = np.array(mask)
    if len(np.unique(mask_array)) == 1:
        return None
    mask_array[mask_array > 0] = 255
    return Image.fromarray(mask_array)


args = parse_args()
DEVICE = resolve_device(args.device)
WEIGHT_DTYPE = resolve_weight_dtype(args.mixed_precision, DEVICE)
ensure_dir(args.output_dir)
repo_path = snapshot_download(repo_id=args.resume_path)

# Pipeline
pipeline = CatVTONPipeline(
    base_ckpt=args.base_model_path,
    attn_ckpt=repo_path,
    attn_ckpt_version="mix",
    weight_dtype=WEIGHT_DTYPE,
    use_tf32=args.allow_tf32 and DEVICE == "cuda",
    device=DEVICE,
)

# AutoMasker
mask_processor = VaeImageProcessor(
    vae_scale_factor=8,
    do_normalize=False,
    do_binarize=True,
    do_convert_grayscale=True,
)
automasker = AutoMasker(
    densepose_ckpt=os.path.join(repo_path, "DensePose"),
    schp_ckpt=os.path.join(repo_path, "SCHP"),
    device=DEVICE,
)


def prepare_tryon_inputs(person_input, cloth_input, cloth_type):
    """Load user inputs once and build the unblurred base mask."""
    person_path, mask_path = extract_editor_paths(person_input)
    if not cloth_input:
        raise gr.Error("请先上传服装图像。")

    person_image = Image.open(person_path).convert("RGB")
    cloth_image = Image.open(cloth_input).convert("RGB")
    person_image = resize_and_crop(person_image, (args.width, args.height))
    cloth_image = resize_and_padding(cloth_image, (args.width, args.height))

    # Mask priority: manual painted mask > automatic mask by cloth type.
    base_mask = load_manual_mask(mask_path)
    mask_source = "manual" if base_mask is not None else "auto"
    if base_mask is not None:
        base_mask = resize_and_crop(base_mask, (args.width, args.height))
    else:
        base_mask = automasker(person_image, cloth_type)["mask"]
    return person_image, cloth_image, base_mask, mask_source


def apply_mask_blur(base_mask, mask_blur):
    mask_blur = int(mask_blur)
    mask = base_mask.copy()
    if mask_blur > 0:
        mask = mask_processor.blur(mask, blur_factor=mask_blur)
    return mask


def run_tryon_inference(person_image, cloth_image, mask, num_inference_steps, guidance_scale, seed, use_repaint):
    generator = None
    seed = int(seed)
    if seed != -1:
        generator = torch.Generator(device=DEVICE).manual_seed(seed)

    try:
        result_image = pipeline(
            image=person_image,
            condition_image=cloth_image,
            mask=mask,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        )[0]
    except Exception as e:
        raise gr.Error(f"推理失败：{e}")

    if use_repaint:
        result_image = repaint_result(result_image, person_image, mask)
    return result_image


def build_display_image(show_type, person_image, masked_person, cloth_image, result_image):
    if show_type == "result only":
        return result_image

    width, height = person_image.size
    if show_type == "input & result":
        condition_width = width // 2
        conditions = image_grid([person_image, cloth_image], 2, 1)
    else:
        condition_width = width // 3
        conditions = image_grid([person_image, masked_person, cloth_image], 3, 1)
    conditions = conditions.resize((condition_width, height), Image.NEAREST)
    display_image = Image.new("RGB", (width + condition_width + 5, height))
    display_image.paste(conditions, (0, 0))
    display_image.paste(result_image, (condition_width + 5, 0))
    return display_image


def save_generation_outputs(
    person_image,
    cloth_image,
    mask,
    result_image,
    paths,
    metadata,
    show_type,
):
    masked_person = vis_mask(person_image, mask)
    compare_image = image_grid([person_image, masked_person, cloth_image, result_image], 1, 4)
    result_image.save(paths["result"])
    compare_image.save(paths["compare"])
    mask.save(paths["mask"])
    with open(paths["metadata"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    append_history(args.output_dir, metadata)
    display_image = build_display_image(show_type, person_image, masked_person, cloth_image, result_image)
    return display_image, compare_image


def _mean_abs_diff(a, b, region=None):
    if region is None:
        return float(np.mean(np.abs(a - b)))
    if not np.any(region):
        return 255.0
    return float(np.mean(np.abs(a[region] - b[region])))


def _peak_score(value, target, tolerance):
    score = 100.0 - abs(float(value) - float(target)) / max(float(tolerance), 1e-6) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def _gradient_energy(gray_crop):
    if gray_crop.size == 0 or min(gray_crop.shape) < 3:
        return 0.0
    gx = np.abs(np.diff(gray_crop, axis=1)).mean()
    gy = np.abs(np.diff(gray_crop, axis=0)).mean()
    return float(gx + gy)


def _region_crop(gray, region):
    if not np.any(region):
        return gray
    ys, xs = np.where(region)
    y1, y2 = max(0, ys.min() - 4), min(gray.shape[0], ys.max() + 5)
    x1, x2 = max(0, xs.min() - 4), min(gray.shape[1], xs.max() + 5)
    return gray[y1:y2, x1:x2]


def score_tryon_result(result_image, person_image, cloth_image, mask, cloth_type):
    """Lightweight image-quality scoring for parameter comparison.

    The score is heuristic, but it is deterministic and dependency-free. It is intended for
    demo comparison: higher means better background stability, smoother boundary, clearer
    garment details, and more reasonable try-on area.
    """
    result_np = np.asarray(result_image.convert("RGB"), dtype=np.float32)
    person_np = np.asarray(person_image.convert("RGB"), dtype=np.float32)
    cloth_np = np.asarray(cloth_image.convert("RGB"), dtype=np.float32)
    mask_np = np.asarray(mask.convert("L"), dtype=np.uint8) > 127
    outside = ~mask_np

    edge_img = mask.convert("L").filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(7))
    boundary = np.asarray(edge_img, dtype=np.uint8) > 0

    coverage = float(mask_np.mean())
    coverage_ranges = {
        "upper": (0.16, 0.46, 0.30),
        "lower": (0.15, 0.44, 0.28),
        "overall": (0.30, 0.72, 0.51),
    }
    low, high, target = coverage_ranges.get(cloth_type, (0.15, 0.55, 0.35))
    if low <= coverage <= high:
        coverage_score = 100.0
    else:
        coverage_score = max(0.0, 100.0 - min(abs(coverage - low), abs(coverage - high)) * 500.0)

    outside_diff = _mean_abs_diff(result_np, person_np, outside)
    background_score = float(np.clip(100.0 - outside_diff * 2.2, 0.0, 100.0))

    boundary_diff = _mean_abs_diff(result_np, person_np, boundary)
    edge_score = _peak_score(boundary_diff, target=38.0, tolerance=58.0)

    inside_diff = _mean_abs_diff(result_np, person_np, mask_np)
    change_score = _peak_score(inside_diff, target=68.0, tolerance=70.0)

    result_gray = np.asarray(result_image.convert("L"), dtype=np.float32)
    result_crop = _region_crop(result_gray, mask_np)
    detail_energy = _gradient_energy(result_crop)
    detail_score = float(np.clip(detail_energy * 8.0, 0.0, 100.0))

    cloth_non_bg = np.mean(cloth_np, axis=2) < 245
    cloth_region = cloth_np[cloth_non_bg] if np.any(cloth_non_bg) else cloth_np.reshape(-1, 3)
    cloth_mean = cloth_region.mean(axis=0)
    result_inside = result_np[mask_np] if np.any(mask_np) else result_np.reshape(-1, 3)
    result_mean = result_inside.mean(axis=0)
    color_distance = float(np.linalg.norm(result_mean - cloth_mean) / np.sqrt(3.0))
    color_score = float(np.clip(100.0 - color_distance * 1.15, 0.0, 100.0))

    total = (
        background_score * 0.22
        + edge_score * 0.20
        + detail_score * 0.18
        + color_score * 0.18
        + change_score * 0.14
        + coverage_score * 0.08
    )

    return {
        "total": round(float(total), 2),
        "background": round(background_score, 2),
        "edge": round(edge_score, 2),
        "detail": round(detail_score, 2),
        "color": round(color_score, 2),
        "change": round(change_score, 2),
        "coverage": round(coverage_score, 2),
        "mask_coverage_ratio": round(coverage, 4),
    }


def clamp_value(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def build_recommended_schemes(cloth_type, base_steps, base_cfg, base_blur, base_seed, use_repaint, recommend_mode):
    base_steps = int(base_steps)
    base_cfg = float(base_cfg)
    base_blur = int(base_blur)
    base_seed = int(base_seed)
    if base_seed == -1:
        base_seed = random.randint(0, 9000)

    templates = [
        {
            "name": "均衡推荐",
            "steps_delta": 0,
            "cfg_delta": 0.0,
            "blur_delta": 0,
            "repaint": use_repaint,
            "desc": "以当前参数为中心，适合作为稳定基准。",
        },
        {
            "name": "边缘柔和",
            "steps_delta": -5,
            "cfg_delta": -0.5,
            "blur_delta": 6,
            "repaint": True,
            "desc": "增强衣服与人体边缘过渡，适合边界生硬的图片。",
        },
        {
            "name": "细节增强",
            "steps_delta": 10,
            "cfg_delta": 0.5,
            "blur_delta": -3,
            "repaint": use_repaint,
            "desc": "提高生成强度和细节保留，适合纹理复杂的服装。",
        },
        {
            "name": "背景稳定",
            "steps_delta": -5,
            "cfg_delta": -0.5,
            "blur_delta": 3,
            "repaint": True,
            "desc": "优先减少背景和非试衣区域变化。",
        },
        {
            "name": "结构强化",
            "steps_delta": 5,
            "cfg_delta": 1.0,
            "blur_delta": 1,
            "repaint": use_repaint,
            "desc": "加强服装结构响应，适合版型不明显的结果。",
        },
    ]

    # Lower/overall garments usually need a little more structure and area tolerance.
    if cloth_type == "lower":
        templates[2]["cfg_delta"] = 0.8
        templates[2]["blur_delta"] = -2
    elif cloth_type == "overall":
        templates[1]["blur_delta"] = 8
        templates[3]["steps_delta"] = 0

    scheme_count = 3 if str(recommend_mode).startswith("快速") else 5
    schemes = []
    for idx, tpl in enumerate(templates[:scheme_count]):
        schemes.append(
            {
                "name": tpl["name"],
                "desc": tpl["desc"],
                "steps": int(clamp_value(base_steps + tpl["steps_delta"], 10, 100)),
                "guidance_scale": round(float(clamp_value(base_cfg + tpl["cfg_delta"], 0.0, 7.5)), 2),
                "mask_blur": int(clamp_value(base_blur + tpl["blur_delta"], 0, 30)),
                "seed": int(clamp_value(base_seed + idx, 0, 10000)),
                "repaint": bool(tpl["repaint"]),
            }
        )
    return schemes


def format_score_comment(score):
    weak_items = []
    if score["background"] < 70:
        weak_items.append("背景稳定性偏低")
    if score["edge"] < 70:
        weak_items.append("边缘融合可继续优化")
    if score["detail"] < 70:
        weak_items.append("服装细节清晰度一般")
    if score["color"] < 70:
        weak_items.append("服装颜色/纹理一致性一般")
    if not weak_items:
        return "综合表现较稳定"
    return "；".join(weak_items[:2])


def submit_function(
    person_image,
    cloth_image,
    cloth_type,
    num_inference_steps,
    guidance_scale,
    seed,
    show_type,
    mask_blur,
    use_repaint,
):
    person_image, cloth_image, base_mask, mask_source = prepare_tryon_inputs(person_image, cloth_image, cloth_type)
    mask = apply_mask_blur(base_mask, mask_blur)
    result_image = run_tryon_inference(
        person_image,
        cloth_image,
        mask,
        num_inference_steps,
        guidance_scale,
        seed,
        use_repaint,
    )

    paths = build_output_paths(args.output_dir)
    metadata = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "single",
        "scheme_name": "手动参数",
        "cloth_type": cloth_type,
        "cloth_type_label": CLOTH_TYPE_LABELS.get(cloth_type, cloth_type),
        "steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "seed": int(seed),
        "mask_blur": int(mask_blur),
        "mask_source": mask_source,
        "repaint": bool(use_repaint),
        "show_type": show_type,
        "device": DEVICE,
        "result_path": paths["result"],
        "compare_path": paths["compare"],
        "mask_path": paths["mask"],
    }
    display_image, _ = save_generation_outputs(
        person_image, cloth_image, mask, result_image, paths, metadata, show_type
    )
    history_csv = str(Path(args.output_dir) / "history.csv")

    status = (
        "✅ 试衣生成完成  \n"
        f"- Mask 来源：{'手动绘制' if mask_source == 'manual' else '自动生成'}  \n"
        f"- 服装类型：{CLOTH_TYPE_LABELS.get(cloth_type, cloth_type)}  \n"
        f"- Seed：{int(seed)}，Steps：{int(num_inference_steps)}，CFG：{float(guidance_scale)}  \n"
        f"- 已保存结果：`{paths['result']}`  \n"
        f"- 历史记录表：`{history_csv}`"
    )
    return display_image, paths["result"], status, get_recent_results(args.output_dir), metadata


def recommend_function(
    person_image,
    cloth_image,
    cloth_type,
    num_inference_steps,
    guidance_scale,
    seed,
    show_type,
    mask_blur,
    use_repaint,
    recommend_mode,
):
    person_image, cloth_image, base_mask, mask_source = prepare_tryon_inputs(person_image, cloth_image, cloth_type)
    schemes = build_recommended_schemes(
        cloth_type,
        num_inference_steps,
        guidance_scale,
        mask_blur,
        seed,
        use_repaint,
        recommend_mode,
    )

    rows = []
    scheme_gallery = []
    scheme_records = []
    best_record = None

    for idx, scheme in enumerate(schemes, start=1):
        mask = apply_mask_blur(base_mask, scheme["mask_blur"])
        result_image = run_tryon_inference(
            person_image,
            cloth_image,
            mask,
            scheme["steps"],
            scheme["guidance_scale"],
            scheme["seed"],
            scheme["repaint"],
        )
        score = score_tryon_result(result_image, person_image, cloth_image, mask, cloth_type)
        paths = build_output_paths(args.output_dir, tag=f"scheme_{idx}_{scheme['name']}")
        metadata = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "recommendation",
            "scheme_rank_index": idx,
            "scheme_name": scheme["name"],
            "scheme_desc": scheme["desc"],
            "cloth_type": cloth_type,
            "cloth_type_label": CLOTH_TYPE_LABELS.get(cloth_type, cloth_type),
            "steps": int(scheme["steps"]),
            "guidance_scale": float(scheme["guidance_scale"]),
            "seed": int(scheme["seed"]),
            "mask_blur": int(scheme["mask_blur"]),
            "mask_source": mask_source,
            "repaint": bool(scheme["repaint"]),
            "show_type": show_type,
            "device": DEVICE,
            "score": score,
            "total_score": score["total"],
            "result_path": paths["result"],
            "compare_path": paths["compare"],
            "mask_path": paths["mask"],
        }
        display_image, compare_image = save_generation_outputs(
            person_image, cloth_image, mask, result_image, paths, metadata, show_type
        )

        row = [
            scheme["name"],
            scheme["steps"],
            scheme["guidance_scale"],
            scheme["mask_blur"],
            "是" if scheme["repaint"] else "否",
            scheme["seed"],
            score["total"],
            score["background"],
            score["edge"],
            score["detail"],
            score["color"],
            format_score_comment(score),
        ]
        rows.append(row)
        scheme_gallery.append((paths["compare"], f"{scheme['name']}｜{score['total']}分"))
        record = {
            "scheme": scheme,
            "score": score,
            "paths": paths,
            "metadata": metadata,
            "display_image": display_image,
            "compare_image": compare_image,
        }
        scheme_records.append(record)
        if best_record is None or score["total"] > best_record["score"]["total"]:
            best_record = record

    rows.sort(key=lambda item: item[6], reverse=True)
    best_scheme = best_record["scheme"]
    best_score = best_record["score"]
    best_paths = best_record["paths"]
    best_metadata = best_record["metadata"]
    best_metadata["is_best_recommendation"] = True
    best_metadata["all_scheme_scores"] = [
        {
            "scheme_name": r["metadata"].get("scheme_name"),
            "scheme_desc": r["metadata"].get("scheme_desc"),
            "steps": r["metadata"].get("steps"),
            "guidance_scale": r["metadata"].get("guidance_scale"),
            "mask_blur": r["metadata"].get("mask_blur"),
            "seed": r["metadata"].get("seed"),
            "repaint": r["metadata"].get("repaint"),
            "score": r["metadata"].get("score"),
            "result_path": r["metadata"].get("result_path"),
            "compare_path": r["metadata"].get("compare_path"),
        }
        for r in scheme_records
    ]
    with open(best_paths["metadata"], "w", encoding="utf-8") as f:
        json.dump(best_metadata, f, ensure_ascii=False, indent=2)

    best_summary = (
        "### 🏆 最优方案推荐\n"
        f"推荐使用 **{best_scheme['name']}**。综合评分 **{best_score['total']} / 100**。  \n"
        f"- 参数：Steps={best_scheme['steps']}，CFG={best_scheme['guidance_scale']}，"
        f"Mask Blur={best_scheme['mask_blur']}，Seed={best_scheme['seed']}，"
        f"Repaint={'开启' if best_scheme['repaint'] else '关闭'}。  \n"
        f"- 推荐理由：{best_scheme['desc']}  \n"
        f"- 评分依据：背景稳定 {best_score['background']}，边缘融合 {best_score['edge']}，"
        f"细节清晰 {best_score['detail']}，服装颜色/纹理一致性 {best_score['color']}。"
    )
    status = (
        "✅ 智能推荐完成  \n"
        f"- 已比较 {len(schemes)} 组推荐参数方案  \n"
        f"- 最优方案：{best_scheme['name']}，综合评分：{best_score['total']} / 100  \n"
        f"- 最优结果已保存：`{best_paths['result']}`"
    )
    return (
        best_record["display_image"],
        best_paths["result"],
        status,
        get_recent_results(args.output_dir),
        best_metadata,
        rows,
        best_summary,
        scheme_gallery,
    )

def person_example_fn(image_path):
    return image_path


def random_seed_fn():
    return random.randint(0, 10000)


HEADER = """
<div class="app-hero">
  <div class="app-hero-badge">AI Virtual Try-On System</div>
  <h1>基于 CatVTON 的智能虚拟试衣系统</h1>
  <p>支持人物图像上传、服装图像上传、手动 / 自动 Mask、参数调节、智能推荐、评分比较、最优方案选择、结果下载与历史记录管理。</p>
</div>
"""

CUSTOM_CSS = """
.app-hero {
    padding: 28px 32px;
    border-radius: 24px;
    background: linear-gradient(135deg, #fff7ed 0%, #f4e3d4 42%, #edf2ff 100%);
    border: 1px solid rgba(120, 78, 50, .14);
    box-shadow: 0 18px 50px rgba(120, 78, 50, .12);
    margin-bottom: 22px;
}
.app-hero-badge {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, .75);
    color: #8a5a35;
    font-weight: 700;
    letter-spacing: .02em;
    margin-bottom: 10px;
}
.app-hero h1 {
    margin: 0 0 8px 0;
    font-size: 34px;
    line-height: 1.18;
    color: #332017;
}
.app-hero p {
    margin: 0;
    color: #66534a;
    font-size: 16px;
}
.tips-card {
    padding: 12px 14px;
    border-radius: 14px;
    background: #fffaf3;
    border: 1px solid #f0dcc8;
    color: #7b5b45;
    font-size: 13px;
}
"""


def build_tryon_demo():
    with gr.Blocks(title="CatVTON 智能虚拟试衣系统", css=CUSTOM_CSS) as demo:
        gr.Markdown(HEADER)
        with gr.Row():
            with gr.Column(scale=1, min_width=360):
                gr.Markdown("### 1. 上传与 Mask 设置")
                image_path = gr.Image(type="filepath", interactive=True, visible=False)
                person_image = gr.ImageEditor(
                    interactive=True,
                    label="人物图像 Person Image（可用画笔绘制试衣区域 Mask）",
                    type="filepath",
                )
                cloth_image = gr.Image(
                    interactive=True,
                    label="服装图像 Garment / Condition Image",
                    type="filepath",
                )
                with gr.Row():
                    cloth_type = gr.Radio(
                        label="试衣类型 Try-On Cloth Type",
                        choices=["upper", "lower", "overall"],
                        value="upper",
                        info="没有手动画 Mask 时，将根据该类型自动生成试衣区域。",
                    )
                    use_repaint = gr.Checkbox(
                        label="保留原图背景 Repaint",
                        value=args.repaint,
                        info="只替换 Mask 区域，尽量保留背景与未遮罩区域。",
                    )

                gr.Markdown(
                    '<div class="tips-card">Mask 优先级：手动画笔 Mask ＞ 自动 Mask。若不绘制 Mask，系统会根据上装 / 下装 / 连体自动生成区域。</div>'
                )

                gr.Markdown("### 2. 推理参数")
                with gr.Accordion("高级参数 Advanced Options", open=True):
                    num_inference_steps = gr.Slider(
                        label="推理步数 Inference Steps",
                        minimum=10,
                        maximum=100,
                        step=5,
                        value=50,
                    )
                    guidance_scale = gr.Slider(
                        label="引导强度 CFG Strength",
                        minimum=0.0,
                        maximum=7.5,
                        step=0.5,
                        value=2.5,
                    )
                    mask_blur = gr.Slider(
                        label="Mask 边缘柔化 Mask Blur",
                        minimum=0,
                        maximum=30,
                        step=1,
                        value=9,
                        info="数值越大，衣服与人体边缘过渡越柔和。",
                    )
                    with gr.Row():
                        seed = gr.Slider(label="随机种子 Seed（-1 表示随机）", minimum=-1, maximum=10000, step=1, value=42)
                        random_seed_btn = gr.Button("随机 Seed")
                    show_type = gr.Radio(
                        label="结果展示方式 Show Type",
                        choices=["result only", "input & result", "input & mask & result"],
                        value="input & mask & result",
                    )

                submit = gr.Button("开始智能试衣", variant="primary")

                gr.Markdown("### 3. 智能推荐与评分")
                recommend_mode = gr.Radio(
                    label="推荐比较模式 Recommendation Mode",
                    choices=["快速比较（3组）", "标准比较（5组）"],
                    value="快速比较（3组）",
                    info="会自动生成多组参数方案并逐一推理评分；标准模式更全面但耗时更长。",
                )
                recommend_btn = gr.Button("生成推荐方案并自动评分", variant="secondary")
                gr.Markdown(
                    '<center><span style="color: #D97706">智能推荐会连续运行多次推理，执行期间请勿重复点击。</span></center>'
                )

                with gr.Accordion("示例图片 Examples", open=False):
                    root_path = "resource/demo/example"
                    with gr.Row():
                        with gr.Column():
                            if os.path.exists(os.path.join(root_path, "person", "men")):
                                gr.Examples(
                                    examples=[
                                        os.path.join(root_path, "person", "men", _)
                                        for _ in os.listdir(os.path.join(root_path, "person", "men"))
                                    ],
                                    examples_per_page=4,
                                    inputs=image_path,
                                    label="人物示例 ①",
                                )
                            if os.path.exists(os.path.join(root_path, "person", "women")):
                                gr.Examples(
                                    examples=[
                                        os.path.join(root_path, "person", "women", _)
                                        for _ in os.listdir(os.path.join(root_path, "person", "women"))
                                    ],
                                    examples_per_page=4,
                                    inputs=image_path,
                                    label="人物示例 ②",
                                )
                        with gr.Column():
                            for folder, label in [
                                ("upper", "上装示例"),
                                ("overall", "连体服示例"),
                                ("person", "参考人物服装示例"),
                            ]:
                                folder_path = os.path.join(root_path, "condition", folder)
                                if os.path.exists(folder_path):
                                    gr.Examples(
                                        examples=[os.path.join(folder_path, _) for _ in os.listdir(folder_path)],
                                        examples_per_page=4,
                                        inputs=cloth_image,
                                        label=label,
                                    )

            with gr.Column(scale=2, min_width=520):
                gr.Markdown("### 3. 结果展示与下载")
                result_image = gr.Image(interactive=False, label="试衣结果 Result")
                download_file = gr.File(label="下载生成结果 Download Result")
                status = gr.Markdown("等待生成结果。")
                metadata = gr.JSON(label="本次生成参数 Metadata")

                with gr.Accordion("智能推荐评分与方案比较", open=True):
                    best_summary = gr.Markdown("尚未运行智能推荐。")
                    score_table = gr.Dataframe(
                        headers=[
                            "方案",
                            "Steps",
                            "CFG",
                            "Mask Blur",
                            "Repaint",
                            "Seed",
                            "综合得分",
                            "背景稳定",
                            "边缘融合",
                            "细节清晰",
                            "颜色/纹理",
                            "评价说明",
                        ],
                        datatype=["str", "number", "number", "number", "str", "number", "number", "number", "number", "number", "number", "str"],
                        value=[],
                        interactive=False,
                        label="评分比较表 Score Comparison",
                    )
                    scheme_gallery = gr.Gallery(
                        label="推荐方案对比图 Recommended Scheme Comparisons",
                        columns=3,
                        height=320,
                    )

                result_gallery = gr.Gallery(
                    label="最近生成历史 Recent Results",
                    columns=4,
                    height=360,
                    value=get_recent_results(args.output_dir),
                )

        image_path.change(person_example_fn, inputs=image_path, outputs=person_image)
        random_seed_btn.click(random_seed_fn, outputs=seed)
        submit.click(
            submit_function,
            [
                person_image,
                cloth_image,
                cloth_type,
                num_inference_steps,
                guidance_scale,
                seed,
                show_type,
                mask_blur,
                use_repaint,
            ],
            [result_image, download_file, status, result_gallery, metadata],
        )
        recommend_btn.click(
            recommend_function,
            [
                person_image,
                cloth_image,
                cloth_type,
                num_inference_steps,
                guidance_scale,
                seed,
                show_type,
                mask_blur,
                use_repaint,
                recommend_mode,
            ],
            [
                result_image,
                download_file,
                status,
                result_gallery,
                metadata,
                score_table,
                best_summary,
                scheme_gallery,
            ],
        )

    return demo.queue()



SHARED_NAV_HTML_PATH = PROJECT_ROOT / "shared_nav.html"


def load_shell_html(active_page: str = "home", passthrough_query: str = "") -> str:
    """Single-shell UI: fixed shared navbar stays alive while the iframe content switches smoothly."""
    try:
        shared_nav_html = SHARED_NAV_HTML_PATH.read_text(encoding="utf-8")
    except Exception:
        shared_nav_html = """
        <div style="position:relative;width:90rem;height:5.625rem;background:#fffdf9">
          <div style="position:absolute;left:3.25rem;top:.8125rem;font-family:Georgia,serif;font-size:2.5rem;color:#26130c">CatVTON</div>
          <div style="position:absolute;left:30.375rem;top:2.0625rem;font-size:1.25rem">系统首页</div>
          <div style="position:absolute;left:38.5625rem;top:2.0625rem;font-size:1.25rem">基础虚拟试穿</div>
          <div style="position:absolute;left:49.0625rem;top:2.0625rem;font-size:1.25rem">参数实验</div>
        </div>
        """
    active_page = active_page if active_page in {"home", "tryon", "recommend"} else "home"
    content_url = "/recommend_content" if active_page == "recommend" else ("/tryon_content" if active_page == "tryon" else "/home_content")
    initial_content_src = content_url + "?_embedded=1"
    
    if active_page == "tryon" and passthrough_query:
        initial_content_src += "&" + passthrough_query
    active_label = "参数实验" if active_page == "recommend" else ("基础虚拟试穿" if active_page == "tryon" else "系统首页")
    # Keep this line source identical to the exported design underline.
    line_src = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFAAAAAECAYAAAAZDrhMAAAAAXNSR0IArs4c6QAAAARzQklUCAgICHwIZIgAAAAgSURBVDiNY9w+ufo/wyggGzANtAOGOhgNQArBaABSCADxnQLMv7jyjQAAAABJRU5ErkJggg=="

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CatVTON 智能虚拟试衣系统</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @font-face {{
      font-family: 'CatVTONHomeCustomFont';
      src: url('/home-font/home-custom.ttf') format('truetype');
      font-display: swap;
    }}
    @font-face {{
      font-family: 'CatVTONHomeGFSDidot';
      src: url('/home-font/gfsdidot.ttf') format('truetype');
      font-display: swap;
    }}
    html, body {{
      margin: 0;
      width: 100%;
      min-height: 100%;
      overflow-x: hidden;
      background: #fffdf9;
    }}
    body {{
      min-height: 100vh;
      font-family: CatVTONHomeCustomFont, 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif;
    }}
    #catvton-shell-nav {{
      position: fixed;
      left: 0;
      top: 0;
      z-index: 99999;
      width: 100%;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      pointer-events: none;
      background: transparent;
      overflow: visible;
    }}
    #catvton-shell-nav-stage {{
      position: relative;
      flex: 0 0 auto;
      overflow: visible;
      pointer-events: none;
    }}
    #catvton-shell-nav-design {{
      position: absolute !important;
      left: 0 !important;
      top: 0 !important;
      width: 90rem !important;
      height: 5.625rem !important;
      transform-origin: top left;
      overflow: hidden;
      pointer-events: auto;
      background: #fffdf9;
      box-shadow: 0 8px 22px rgba(81,53,38,0.06);
    }}
    #catvton-shell-nav-design .catvton-shell-brand {{
      font-family: CatVTONHomeGFSDidot, 'Times New Roman', Georgia, serif !important;
    }}
    #catvton-shell-nav-design .catvton-shell-cn {{
      font-family: 'tianShuSongDemiBold(+]', CatVTONHomeCustomFont, 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif !important;
    }}
    #catvton-content-frame {{
      width: 100%;
      border: 0;
      display: block;
      opacity: 0;
      transition: opacity .22s ease;
      background: #fffdf9;
    }}
    #catvton-content-frame.is-visible {{
      opacity: 1;
    }}
  </style>
</head>
<body>
  <div id="catvton-shell-nav">
    <div id="catvton-shell-nav-stage">
      <div id="catvton-shell-nav-design">{shared_nav_html}</div>
    </div>
  </div>
  <iframe id="catvton-content-frame" src="{initial_content_src}" scrolling="no"></iframe>

  <script>
  (function() {{
    var DESIGN_WIDTH = 1440;
    var NAV_HEIGHT = 90;
    var MAX_SCALE = 1.12;
    var MIN_SCALE = 0.28;
    var ACTIVE = {active_label!r};
    var LINE_SRC = {line_src!r};
    var ROUTES = {{
      "系统首页": {{ path: "/", content: "/home_content" }},
      "基础虚拟试穿": {{ path: "/tryon", content: "/tryon_content" }},
      "参数实验": {{ path: "/recommend", content: "/recommend_content" }}
    }};

    function viewportWidth() {{
      return Math.max(document.documentElement.clientWidth || 0, window.innerWidth || 0);
    }}
    function calcScale() {{
      var s = viewportWidth() / DESIGN_WIDTH;
      s = Math.min(s, MAX_SCALE);
      s = Math.max(s, MIN_SCALE);
      return s;
    }}
    function textOf(n) {{
      return (n.textContent || "").replace(/\\s+/g, " ").trim();
    }}
    function resizeNav() {{
      var shell = document.getElementById("catvton-shell-nav");
      var stage = document.getElementById("catvton-shell-nav-stage");
      var nav = document.getElementById("catvton-shell-nav-design");
      var s = calcScale();
      if (!shell || !stage || !nav) return;
      shell.style.height = (NAV_HEIGHT * s) + "px";
      stage.style.width = (DESIGN_WIDTH * s) + "px";
      stage.style.height = (NAV_HEIGHT * s) + "px";
      nav.style.transform = "scale(" + s + ")";
    }}
    function labelNodes() {{
      var nav = document.getElementById("catvton-shell-nav-design");
      var result = {{}};
      Array.prototype.slice.call(nav.querySelectorAll("div,span,a,button")).forEach(function(n) {{
        var t = textOf(n);
        if (ROUTES[t]) result[t] = n;
        if (t === "CatVTON" || t === "AI Virtual Try-On System") {{
          n.classList.add("catvton-shell-brand");
          n.style.fontFamily = "CatVTONHomeGFSDidot, 'Times New Roman', Georgia, serif";
        }}
        if (t === "系统首页" || t === "基础虚拟试穿" || t === "参数实验" || t === "欢迎使用") {{
          n.classList.add("catvton-shell-cn");
          n.style.fontFamily = "'tianShuSongDemiBold(+]', CatVTONHomeCustomFont, 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif";
          n.style.whiteSpace = "nowrap";
        }}
      }});
      return result;
    }}
    function clearUnderline() {{
      var nav = document.getElementById("catvton-shell-nav-design");
      Array.prototype.slice.call(nav.querySelectorAll("[data-catvton-shell-line='1']")).forEach(function(n){{n.remove();}});
      Array.prototype.slice.call(nav.querySelectorAll("img")).forEach(function(img) {{
        var cls = String(img.getAttribute("class") || "");
        if (cls.indexOf("w-20") >= 0 && cls.indexOf("h-1") >= 0) img.remove();
      }});
    }}
    function applyActive(label) {{
      ACTIVE = label || ACTIVE;
      var nav = document.getElementById("catvton-shell-nav-design");
      var labels = labelNodes();
      Object.keys(ROUTES).forEach(function(k) {{
        if (!labels[k]) return;
        labels[k].style.color = k === ACTIVE ? "#513526" : "#000000";
        labels[k].style.cursor = "pointer";
      }});
      clearUnderline();
      var target = labels[ACTIVE];
      if (target) {{
        var line = document.createElement("img");
        line.setAttribute("data-catvton-shell-line", "1");
        line.src = LINE_SRC;
        line.style.position = "absolute";
        line.style.width = "80px";
        line.style.height = "4px";
        line.style.top = "71px";
        line.style.left = (target.offsetLeft + target.offsetWidth / 2 - 40) + "px";
        line.style.pointerEvents = "none";
        nav.appendChild(line);
      }}
    }}
    function sizeFrame() {{
      var frame = document.getElementById("catvton-content-frame");
      if (!frame) return;
      try {{
        var doc = frame.contentDocument || frame.contentWindow.document;
        if (!doc) return;
        doc.documentElement.style.overflow = "hidden";
        doc.body.style.overflow = "hidden";
        var h = Math.max(
          doc.documentElement.scrollHeight || 0,
          doc.body.scrollHeight || 0,
          doc.documentElement.offsetHeight || 0,
          doc.body.offsetHeight || 0
        );
        frame.style.height = Math.max(h, window.innerHeight) + "px";
      }} catch(e) {{}}
    }}
    function loadContent(label, push) {{
      var route = ROUTES[label];
      if (!route) return;
      var frame = document.getElementById("catvton-content-frame");
      applyActive(label);
      frame.classList.remove("is-visible");
      window.setTimeout(function() {{
        frame.src = route.content + "?_embedded=1&_ts=" + Date.now();
        if (push !== false) history.pushState({{page: label}}, "", route.path);
      }}, 120);
    }}
    function bindNav() {{
      var labels = labelNodes();
      Object.keys(ROUTES).forEach(function(k) {{
        if (!labels[k] || labels[k].__catvtonShellBound) return;
        labels[k].__catvtonShellBound = true;
        labels[k].addEventListener("click", function(e) {{
          e.preventDefault();
          e.stopPropagation();
          if (k !== ACTIVE) loadContent(k, true);
        }});
      }});
    }}
    function currentLabelFromPath() {{
      var p = location.pathname || "/";
      if (p.indexOf("/recommend") === 0 || p.indexOf("/param") === 0) return "参数实验";
      if (p.indexOf("/tryon") === 0) return "基础虚拟试穿";
      return "系统首页";
    }}
    var frame = document.getElementById("catvton-content-frame");
    frame.addEventListener("load", function() {{
      sizeFrame();
      window.setTimeout(sizeFrame, 80);
      window.setTimeout(sizeFrame, 260);
      window.setTimeout(function(){{ frame.classList.add("is-visible"); }}, 30);
    }});
    window.addEventListener("resize", function(){{ resizeNav(); sizeFrame(); }});
    window.addEventListener("orientationchange", function(){{ resizeNav(); sizeFrame(); }});
    window.addEventListener("popstate", function() {{
      loadContent(currentLabelFromPath(), false);
    }});

    resizeNav();
    applyActive(ACTIVE);
    bindNav();
    window.setInterval(sizeFrame, 600);
  }})();
  </script>
</body>
</html>"""



def launch_system():
    """Launch the homepage, the custom basic try-on page, and a Gradio fallback interface."""
    tryon_demo = build_tryon_demo()
    app = FastAPI(title="CatVTON 智能虚拟试衣系统")
    app.mount(
        "/resource",
        StaticFiles(directory=str(PROJECT_ROOT / "resource")),
        name="resource",
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def system_index():
        return HTMLResponse(load_shell_html("home"))

    @app.get("/tryon", response_class=HTMLResponse, include_in_schema=False)
    async def system_tryon(request: Request):
        return HTMLResponse(load_shell_html("tryon", request.url.query))

    @app.get("/home", response_class=HTMLResponse, include_in_schema=False)
    async def system_home_alias():
        return HTMLResponse(load_shell_html("home"))

    @app.get("/basic_tryon", response_class=HTMLResponse, include_in_schema=False)
    async def system_basic_tryon_alias(request: Request):
        return HTMLResponse(load_shell_html("tryon", request.url.query))


    @app.get("/product_demo", response_class=HTMLResponse, include_in_schema=False)
    async def product_demo_page():
        """Simple single-product page demo for testing auto-injection into Basic Try-On."""
        return HTMLResponse("""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>商品详情页试穿演示</title>
<style>
body{margin:0;background:#fffdf9;font-family:Microsoft YaHei,Arial,sans-serif;color:#26130c}
.wrap{max-width:1120px;margin:60px auto;display:grid;grid-template-columns:480px 1fr;gap:48px;padding:0 24px}
.card{background:#fffaf4;border:1px solid #eadbd1;border-radius:24px;box-shadow:0 18px 50px rgba(81,53,38,.08);padding:26px}
.product-img{width:100%;height:560px;object-fit:contain;background:#fff;border-radius:18px}
h1{font-size:30px;margin:0 0 16px}
.price{font-size:28px;color:#9a5a38;margin:18px 0}
.meta{line-height:2;color:#6f5a50}
.btn{display:inline-flex;align-items:center;justify-content:center;height:48px;padding:0 28px;border-radius:999px;border:none;background:#7a553d;color:white;text-decoration:none;font-weight:700;margin-right:12px;margin-top:24px}
.btn.secondary{background:#fff;border:1px solid #c9aa98;color:#7a553d}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <img id="product-main-image" class="product-img" src="/resource/demo/example/condition/person/baumu30483223c3_1719437121402_2-0._QL90_UX564_V12524t6_.jpg" onerror="this.alt='图片加载失败：请检查 /resource/demo/example/condition/person/baumu30483223c3_1719437121402_2-0._QL90_UX564_V12524t6_.jpg 是否真实存在'; this.style.border='2px solid #d33';"/>
  </div>
  <div class="card">
    <h1>示例商品：米白色针织上衣</h1>
    <div class="price">￥199</div>
    <div class="meta">
      <div>颜色：米白色</div>
      <div>尺码：S / M / L / XL</div>
      <div>试穿类型：upper</div>
      <div>说明：点击 AI 虚拟试穿后，商品图会自动出现在基础试穿页的服装上传框。</div>
    </div>
    <a class="btn" href="/tryon?cloth_url=/resource/demo/example/condition/person/baumu30483223c3_1719437121402_2-0._QL90_UX564_V12524t6_.jpg&cloth_type=upper">AI 虚拟试穿</a>
    <a class="btn secondary" href="/tryon">普通试穿页</a>
  </div>
</div>
</body>
</html>""")



    def _resolve_local_resource_path(image_url: str):
        """Resolve /resource/... or local-host resource URLs to a filesystem path.

        This avoids a blocking self-request when testing with
        http://127.0.0.1:7860/resource/... while the FastAPI endpoint is running.
        """
        if not image_url:
            return None

        parsed = urlparse(image_url)
        path = unquote(parsed.path if parsed.scheme else image_url)

        if path.startswith("/resource/"):
            candidate = PROJECT_ROOT / path.lstrip("/")
            try:
                candidate = candidate.resolve()
                resource_root = (PROJECT_ROOT / "resource").resolve()
                if resource_root in candidate.parents or candidate == resource_root:
                    return candidate
            except Exception:
                return None
        return None


    def _save_product_image_to_job(image_url: str, page_url: Optional[str], raw_path: Path):
        """Save the selected product/model image as a standard PNG file.

        The try-off-anyone workflow is more stable when the input has a normal
        image suffix. Therefore raw_path is saved as raw_image.png instead of
        an extensionless raw_image file.
        """
        local_path = _resolve_local_resource_path(image_url)

        if local_path is not None:
            if not local_path.exists():
                raise FileNotFoundError(f"本地图片不存在：{local_path}")
            with Image.open(local_path) as image:
                image.convert("RGB").save(raw_path)
            return

        request = urllib.request.Request(
            image_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                "Referer": page_url or "https://www.taobao.com/",
            },
        )
        tmp_path = raw_path.with_suffix(".download")
        with urllib.request.urlopen(request, timeout=25) as response:
            tmp_path.write_bytes(response.read())

        try:
            with Image.open(tmp_path) as image:
                image.convert("RGB").save(raw_path)
        finally:
            try:
                tmp_path.unlink()
            except Exception:
                pass


    def _is_readable_image_file(path: Path) -> bool:
        """Return True if PIL can open the file as an image.

        try-off-anyone may output files without image suffix, for example raw_i.
        Therefore, suffix-based detection is not reliable.
        """
        if not path.is_file():
            return False
        try:
            with Image.open(path) as img:
                img.verify()
            return True
        except Exception:
            return False


    def _postprocess_cloth_for_catvton(src_path: Path, dst_path: Path, target_size=(768, 1024)):
        """Normalize a garment image into CatVTON's cloth.png input.

        This is intentionally conservative. It avoids aggressive background removal,
        because white/light garments can be damaged by simple thresholding.

        Processing steps:
        1. Load and fix EXIF orientation;
        2. If an alpha channel exists, crop transparent padding and composite on white;
        3. Lightly enhance contrast and sharpness to preserve product logos/textures;
        4. Resize proportionally and place it centered on a white 768x1024 canvas.
        """
        if not src_path.exists():
            raise FileNotFoundError(f"待处理服装图不存在：{src_path}")

        with Image.open(src_path) as image:
            image = ImageOps.exif_transpose(image)

            if image.mode == "RGBA":
                alpha = image.getchannel("A")
                bbox = alpha.getbbox()
                if bbox:
                    image = image.crop(bbox)
                white_bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
                white_bg.alpha_composite(image)
                image = white_bg.convert("RGB")
            else:
                image = image.convert("RGB")

            # Mild enhancement only. Strong enhancement may amplify compression artifacts.
            image = ImageEnhance.Contrast(image).enhance(1.05)
            image = ImageEnhance.Sharpness(image).enhance(1.18)

            target_w, target_h = target_size
            max_w = int(target_w * 0.92)
            max_h = int(target_h * 0.92)
            image.thumbnail((max_w, max_h), Image.LANCZOS)

            canvas = Image.new("RGB", target_size, (255, 255, 255))
            x = (target_w - image.width) // 2
            y = (target_h - image.height) // 2
            canvas.paste(image, (x, y))

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(dst_path)


    def _snapshot_tryoff_images(folder: Path):
        snapshots = {}
        if not folder.exists():
            return snapshots
        for item in folder.rglob("*"):
            if not item.is_file():
                continue
            if not _is_readable_image_file(item):
                continue
            try:
                stat = item.stat()
                snapshots[str(item.resolve())] = stat.st_mtime
            except Exception:
                continue
        return snapshots


    def _list_tryoff_output_files(folder: Path, limit: int = 20):
        """Return recent files under try-off-anyone/data for debugging."""
        if not folder.exists():
            return []
        files = []
        for item in folder.rglob("*"):
            if item.is_file():
                try:
                    stat = item.stat()
                    files.append({
                        "path": str(item),
                        "name": item.name,
                        "suffix": item.suffix,
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                        "is_image": _is_readable_image_file(item),
                    })
                except Exception:
                    continue
        files.sort(key=lambda x: x["mtime"], reverse=True)
        return files[:limit]


    def _wait_for_tryoff_output(before_snapshots: dict, folder: Path, wait_seconds: int):
        """Wait for try-off-anyone output image to become visible on disk."""
        deadline = time.time() + wait_seconds
        last_after = {}
        while time.time() <= deadline:
            after = _snapshot_tryoff_images(folder)
            selected = _select_tryoff_output(before_snapshots, after)
            if selected is not None and selected.exists():
                return selected, after
            time.sleep(1.0)
        after = _snapshot_tryoff_images(folder)
        selected = _select_tryoff_output(before_snapshots, after)
        return selected, after


    def _select_tryoff_output(before_snapshots: dict, after_snapshots: dict):
        """Pick the most likely newly generated garment image from try-off-anyone/data.

        Prefer files like raw_i and avoid input-like files such as raw_image.
        """
        candidates = []
        for path_str, mtime in after_snapshots.items():
            p = Path(path_str)
            name = p.name.lower()
            before_mtime = before_snapshots.get(path_str)

            is_new_or_updated = before_mtime is None or mtime > before_mtime + 1e-6
            if not is_new_or_updated:
                continue

            score = mtime

            # try-off-anyone commonly writes the extracted garment as raw_i.
            if name == "raw_i" or name.startswith("raw_i"):
                score += 1_000_000

            # Avoid selecting input/cache-like files.
            if name in {"raw_image", "input", "download_without_id"}:
                score -= 1_000_000

            if "mask" in name or "parse" in name or "pose" in name:
                score -= 500_000

            candidates.append((score, path_str))

        if not candidates:
            return None

        candidates.sort(reverse=True)
        return Path(candidates[0][1])


    def _find_generated_cloth_from_job_dir(job_dir: Path):
        """Find try-off-anyone garment output in the current CatVTON job folder.

        In the current integrated workflow, try-off-anyone may generate the
        extracted garment directly beside raw_image.png, for example:
        raw_i.png, raw_i.jpg, raw_i.webp, or extensionless raw_i.
        """
        preferred_names = [
            "raw_i.png",
            "raw_i.jpg",
            "raw_i.jpeg",
            "raw_i.webp",
            "raw_i",
        ]

        for name in preferred_names:
            candidate = job_dir / name
            if candidate.exists() and candidate.is_file():
                if _is_readable_image_file(candidate):
                    return candidate

        candidates = []
        for item in job_dir.rglob("*"):
            if not item.is_file():
                continue
            lower_name = item.name.lower()
            if not lower_name.startswith("raw_i"):
                continue
            if not _is_readable_image_file(item):
                continue
            candidates.append(item)

        if not candidates:
            return None

        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]


    def _run_tryoff_anyone(image_url: str, page_url: Optional[str], raw_path: Path, cloth_path: Path):
        if not TRYOFF_PROJECT_DIR.exists():
            raise FileNotFoundError(f"未找到 try-off-anyone 项目目录：{TRYOFF_PROJECT_DIR}")
        if not Path(TRYOFF_PYTHON_EXE).exists():
            raise FileNotFoundError(f"未找到 try-off-anyone Python 解释器：{TRYOFF_PYTHON_EXE}")
        if not TRYOFF_OUTPUT_DIR.exists():
            raise FileNotFoundError(f"未找到 try-off-anyone 输出目录：{TRYOFF_OUTPUT_DIR}")

        # Important:
        # Do not pass http://127.0.0.1:7860/resource/... into try-off-anyone here.
        # This endpoint is running inside the same FastAPI process; a blocking subprocess
        # can prevent the server from responding to its own local image request and cause
        # ReadTimeout. Instead, pass the saved local file path to try-off-anyone.
        effective_url = str(raw_path)

        # Keep existing images. Only accept new or updated outputs.
        before = _snapshot_tryoff_images(TRYOFF_OUTPUT_DIR)
        start_time = time.time()
        cmd = [TRYOFF_PYTHON_EXE, 'main.py', '--inference', '--url', effective_url]
        proc = subprocess.run(
            cmd,
            cwd=str(TRYOFF_PROJECT_DIR),
            capture_output=True,
            text=True,
            timeout=TRYOFF_TIMEOUT_SECONDS,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or '').strip()
            raise RuntimeError(f"try-off-anyone 执行失败：{err}")

        # Prefer the actual current CatVTON job directory.
        # The integrated try-off-anyone run may write raw_i.png beside raw_image.png.
        job_dir = cloth_path.parent
        output_image = _find_generated_cloth_from_job_dir(job_dir)

        # Fallback: still support try-off-anyone/data if the project writes there.
        if output_image is None:
            output_image, after = _wait_for_tryoff_output(
                before_snapshots=before,
                folder=TRYOFF_OUTPUT_DIR,
                wait_seconds=TRYOFF_OUTPUT_WAIT_SECONDS,
            )

        if output_image is None or not output_image.exists():
            recent_job_files = _list_tryoff_output_files(job_dir)
            recent_data_files = _list_tryoff_output_files(TRYOFF_OUTPUT_DIR)
            raise FileNotFoundError(
                f"try-off-anyone 执行完成，但未找到提取后的服装图。"
                f"已优先检查当前任务目录：{job_dir}；"
                f"同时检查 try-off-anyone 输出目录：{TRYOFF_OUTPUT_DIR}。"
                f"当前任务目录最近文件：{recent_job_files}。"
                f"data 目录最近文件：{recent_data_files}。"
            )

        # Convert/copy to a standardized PNG path used by CatVTON.
        _postprocess_cloth_for_catvton(output_image, cloth_path)

        return {
            'effective_url': effective_url,
            'tryoff_output_image': str(output_image),
            'cleared_old_output_images': 0,
            'started_at': datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S'),
            'stdout': (proc.stdout or '').strip()[-4000:],
            'stderr': (proc.stderr or '').strip()[-4000:],
        }


    @app.post("/api/product-cloth/extract", include_in_schema=False)
    async def extract_product_cloth(req: ProductClothExtractRequest):
        """
        Receive a product/model image URL, call try-off-anyone to extract garment,
        and return a CatVTON try-on URL.
        """
        if req.cloth_type not in {"upper", "lower", "overall"}:
            return {"ok": False, "error": "cloth_type 只能是 upper、lower 或 overall。"}

        job_id = uuid.uuid4().hex[:10]
        job_dir = PROJECT_ROOT / "resource" / "demo" / "product_cloth" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        raw_path = job_dir / "raw_image.png"
        cloth_path = job_dir / "cloth.png"

        try:
            _save_product_image_to_job(
                image_url=req.image_url,
                page_url=req.page_url,
                raw_path=raw_path,
            )

            cloth_url = f"/resource/demo/product_cloth/{job_id}/cloth.png"
            encoded_cloth_url = quote(cloth_url, safe="/:")
            catvton_url = (
                f"http://127.0.0.1:{args.server_port}"
                f"/tryon?cloth_url={encoded_cloth_url}&cloth_type={req.cloth_type}"
            )

            if req.direct_use:
                _postprocess_cloth_for_catvton(raw_path, cloth_path)
                return {
                    "ok": True,
                    "mode": "direct_use",
                    "job_id": job_id,
                    "raw_path": str(raw_path),
                    "cloth_path": str(cloth_path),
                    "cloth_url": cloth_url,
                    "catvton_url": catvton_url,
                    "note": "已跳过 try-off-anyone，直接将所选商品图标准化为 cloth.png 供 CatVTON 自动加载。",
                }

            tryoff_info = _run_tryoff_anyone(
                image_url=req.image_url,
                page_url=req.page_url,
                raw_path=raw_path,
                cloth_path=cloth_path,
            )

            return {
                "ok": True,
                "mode": "extract",
                "job_id": job_id,
                "raw_path": str(raw_path),
                "cloth_path": str(cloth_path),
                "cloth_url": cloth_url,
                "catvton_url": catvton_url,
                "tryoff_output_image": tryoff_info["tryoff_output_image"],
                "cleared_old_output_images": tryoff_info.get("cleared_old_output_images", 0),
                "effective_url": tryoff_info["effective_url"],
                "note": "已调用 try-off-anyone，并对提取结果进行轻量后处理后保存为 cloth.png 供 CatVTON 自动加载。",
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.get("/recommend", response_class=HTMLResponse, include_in_schema=False)
    async def system_recommend():
        return HTMLResponse(load_shell_html("recommend"))

    @app.get("/param", response_class=HTMLResponse, include_in_schema=False)
    async def system_param_alias():
        return HTMLResponse(load_shell_html("recommend"))

    @app.get("/home_content", response_class=HTMLResponse, include_in_schema=False)
    async def system_home_content():
        return HTMLResponse(load_home_html())

    register_basic_tryon_routes(
        app,
        project_root=PROJECT_ROOT,
        args=args,
        automasker=automasker,
        mask_processor=mask_processor,
        run_tryon_inference=run_tryon_inference,
        build_display_image=build_display_image,
        save_generation_outputs=save_generation_outputs,
        build_output_paths=build_output_paths,
    )

    register_parameter_recommend_routes(
        app,
        project_root=PROJECT_ROOT,
        args=args,
        automasker=automasker,
        mask_processor=mask_processor,
        run_tryon_inference=run_tryon_inference,
        build_display_image=build_display_image,
        save_generation_outputs=save_generation_outputs,
        build_output_paths=build_output_paths,
    )

    def get_font_media_type(font_path: Path) -> str:
        suffix = font_path.suffix.lower()
        return {
            ".ttf": "font/ttf",
            ".otf": "font/otf",
            ".woff": "font/woff",
            ".woff2": "font/woff2",
        }.get(suffix, "application/octet-stream")

    @app.get("/home-font/home-custom.ttf", include_in_schema=False)
    async def home_custom_font():
        font_path = resolve_home_font_path()
        if font_path is None:
            return Response(status_code=404)
        return FileResponse(font_path, media_type=get_font_media_type(font_path))

    @app.get("/home-font/gfsdidot.ttf", include_in_schema=False)
    async def home_gfsdidot_font():
        font_path = resolve_home_gfsdidot_font_path()
        if font_path is None:
            return Response(status_code=404)
        return FileResponse(font_path, media_type=get_font_media_type(font_path))

    app = gr.mount_gradio_app(app, tryon_demo, path="/tryon_gradio")

    home_font_path = resolve_home_font_path()
    if home_font_path is None:
        print(f"提示：若要启用首页中文自定义字体，请将字体文件放入 {HOME_FONT_DIR}，并命名为 {HOME_FONT_PREFERRED_NAME}")
    else:
        print(f"首页中文自定义字体已启用：{home_font_path}")

    gfsdidot_path = resolve_home_gfsdidot_font_path()
    if gfsdidot_path is None:
        print(f"提示：若要启用 GFSDidot，请将字体文件放入 {HOME_FONT_DIR}，并命名为 {HOME_GFSDIDOT_FONT_PREFERRED_NAME}")
    else:
        print(f"首页 GFSDidot 字体已启用：{gfsdidot_path}")

    if args.share:
        print("提示：当前系统首页模式使用 FastAPI 挂载 Gradio，--share 公网链接不会自动创建。")
    print(f"系统首页：http://{args.server_name}:{args.server_port}/")
    print(f"基础虚拟试穿：http://{args.server_name}:{args.server_port}/tryon")
    print(f"参数实验与智能推荐：http://{args.server_name}:{args.server_port}/recommend")
    print(f"备用 Gradio 试穿界面：http://{args.server_name}:{args.server_port}/tryon_gradio")
    uvicorn.run(app, host=args.server_name, port=args.server_port)


if __name__ == "__main__":
    launch_system()
