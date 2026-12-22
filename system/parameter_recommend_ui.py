
from __future__ import annotations

import asyncio
import threading
import base64
import csv
import io
import itertools
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image, ImageFilter

from model.cloth_masker import vis_mask
from utils import resize_and_crop, resize_and_padding

PARAMETER_HTML_NAME = "parameter.html"
DESIGN_WIDTH = 1440
DESIGN_HEIGHT = 2424
PARAM_RECOMMEND_RUN_LOCK = threading.Lock()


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
        "person1": "人物案例1",
        "person2": "人物案例2",
        "upper": "上衣案例",
        "overall": "裙装案例",
    }
    prefix = labels.get(category, "案例")
    return [
        {"index": idx, "label": f"{prefix}-{idx + 1}", "filename": item.name, "url": f"/recommend-example-file/{category}/{idx}"}
        for idx, item in enumerate(files)
    ]


def _normalize_score(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return max(0.0, min(100.0, (value - low) / (high - low) * 100.0))


def _clarity_score(image: Image.Image) -> float:
    gray = image.convert("L").resize((256, 342))
    arr = np.asarray(gray, dtype=np.float32)
    lap = (-4 * arr[1:-1, 1:-1] + arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:])
    return _normalize_score(float(np.var(lap)), 20.0, 900.0)


def _edge_score(result: Image.Image, mask: Optional[Image.Image]) -> float:
    if mask is None:
        return 78.0
    result_l = result.convert("L").resize((256, 342))
    mask_l = mask.resize(result_l.size).convert("L")
    dilated = mask_l.filter(ImageFilter.MaxFilter(9))
    eroded = mask_l.filter(ImageFilter.MinFilter(9))
    boundary = np.clip(np.asarray(dilated, dtype=np.float32) - np.asarray(eroded, dtype=np.float32), 0, 255) / 255.0
    if float(np.sum(boundary)) < 10:
        return 75.0
    arr = np.asarray(result_l, dtype=np.float32)
    gx = np.abs(arr[:, 1:] - arr[:, :-1])
    gy = np.abs(arr[1:, :] - arr[:-1, :])
    grad = np.zeros_like(arr)
    grad[:, 1:] += gx
    grad[1:, :] += gy
    mean_grad = float(np.sum(grad * boundary) / (np.sum(boundary) + 1e-6))
    return max(0.0, min(100.0, 100.0 - _normalize_score(mean_grad, 10.0, 55.0) * 0.75))


def _garment_score(cloth: Image.Image, result: Image.Image, mask: Optional[Image.Image]) -> float:
    c = np.asarray(cloth.convert("RGB").resize((128, 128)), dtype=np.float32)
    c_mean = np.mean(c.reshape(-1, 3), axis=0)
    result = result.convert("RGB")
    if mask is not None:
        m = np.asarray(mask.resize(result.size).convert("L"), dtype=np.float32) / 255.0
        r = np.asarray(result, dtype=np.float32)
        if float(np.sum(m)) > 10:
            r_mean = np.sum(r * m[:, :, None], axis=(0, 1)) / (np.sum(m) + 1e-6)
        else:
            r_mean = np.mean(np.asarray(result.resize((128, 128)), dtype=np.float32).reshape(-1, 3), axis=0)
    else:
        r_mean = np.mean(np.asarray(result.resize((128, 128)), dtype=np.float32).reshape(-1, 3), axis=0)
    dist = float(np.linalg.norm(c_mean - r_mean))
    return 100.0 - _normalize_score(dist, 20.0, 180.0)


def _background_score(person: Image.Image, result: Image.Image, mask: Optional[Image.Image]) -> float:
    person = person.resize(result.size).convert("RGB")
    result = result.convert("RGB")
    if mask is None:
        p = np.asarray(person.resize((128, 170)), dtype=np.float32)
        r = np.asarray(result.resize((128, 170)), dtype=np.float32)
        mad = float(np.mean(np.abs(p - r)))
        return 100.0 - _normalize_score(mad, 5.0, 80.0)
    bg = Image.eval(mask.resize(result.size).convert("L"), lambda x: 255 - x)
    p_arr = np.asarray(person, dtype=np.float32)
    r_arr = np.asarray(result, dtype=np.float32)
    b_arr = np.asarray(bg, dtype=np.float32) / 255.0
    denom = float(np.sum(b_arr) * 3.0 + 1e-6)
    mad = float(np.sum(np.abs(p_arr - r_arr) * b_arr[:, :, None]) / denom)
    return 100.0 - _normalize_score(mad, 3.0, 55.0)


def _score_result(person: Image.Image, cloth: Image.Image, result: Image.Image, mask: Optional[Image.Image]) -> Dict[str, float]:
    clarity = _clarity_score(result)
    edge = _edge_score(result, mask)
    garment = _garment_score(cloth, result, mask)
    background = _background_score(person, result, mask)
    total = 0.25 * clarity + 0.30 * edge + 0.20 * garment + 0.25 * background
    return {
        "clarity": round(float(clarity), 2),
        "edge": round(float(edge), 2),
        "garment": round(float(garment), 2),
        "background": round(float(background), 2),
        "total": round(float(total), 2),
    }


MODE_PRESETS = {
    "fast": {"step_min": 20, "step_max": 50, "step_interval": 10, "cfg_min": 1.5, "cfg_max": 3.0, "cfg_interval": 0.5, "count": 3},
    "balanced": {"step_min": 30, "step_max": 70, "step_interval": 5, "cfg_min": 2.0, "cfg_max": 3.5, "cfg_interval": 0.5, "count": 5},
    "fine": {"step_min": 50, "step_max": 90, "step_interval": 5, "cfg_min": 2.0, "cfg_max": 4.0, "cfg_interval": 0.5, "count": 6},
}


def _sample_params(count: int, step_min: int, step_max: int, step_interval: int, cfg_min: float, cfg_max: float, cfg_interval: float, seed_min: int, seed_max: int):
    if step_min > step_max:
        step_min, step_max = step_max, step_min
    if cfg_min > cfg_max:
        cfg_min, cfg_max = cfg_max, cfg_min
    if seed_min > seed_max:
        seed_min, seed_max = seed_max, seed_min
    step_interval = max(1, int(step_interval))
    cfg_interval = max(0.1, float(cfg_interval))
    steps = list(range(int(step_min), int(step_max) + 1, step_interval)) or [50]
    cfgs = []
    v = float(cfg_min)
    while v <= float(cfg_max) + 1e-9:
        cfgs.append(round(v, 2))
        v += cfg_interval
    cfgs = cfgs or [2.5]
    pairs = list(itertools.product(steps, cfgs))
    rec = [(s, c) for s, c in pairs if 40 <= s <= 60 and 2.0 <= c <= 3.0]
    exp = [(s, c) for s, c in pairs if (s, c) not in set(rec)]
    random.shuffle(rec)
    random.shuffle(exp)
    count = max(1, min(int(count), 6))
    rec_count = min(len(rec), max(1, round(count * 0.6)))
    chosen = rec[:rec_count]
    rest = [p for p in exp + rec[rec_count:] if p not in set(chosen)]
    chosen += rest[: max(0, count - len(chosen))]
    while len(chosen) < count:
        chosen.append(random.choice(pairs))
    rows = []
    for i, (s, c) in enumerate(chosen[:count], start=1):
        zone = "推荐区" if 40 <= s <= 60 and 2.0 <= c <= 3.0 else "探索区"
        rows.append({"group": i, "steps": int(s), "cfg": float(c), "seed": random.randint(int(seed_min), int(seed_max)), "zone": zone, "status": "待运行"})
    return rows


def _save_record(project_root: Path, rows: List[Dict]) -> str:
    record_dir = project_root / "resource" / "demo" / "recommendation_records"
    record_dir.mkdir(parents=True, exist_ok=True)
    name = f"recommendation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    path = record_dir / name
    if not rows:
        return ""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return f"/recommend-record/{name}"


def _inject_parameter_assets(html: str) -> str:
    viewport = '<meta name="viewport" content="width=device-width, initial-scale=1.0" />'
    if 'name="viewport"' not in html and "</head>" in html:
        html = html.replace("</head>", f"    {viewport}\n  </head>")
    html = html.replace('class="relative w-[90rem] h-[151.5rem] overflow-hidden bg-white"', 'id="catvton-param-design-root" class="relative w-[90rem] h-[151.5rem] overflow-hidden bg-white"', 1)
    html = html.replace('<body>', '<body><div id="catvton-param-shell"><div id="catvton-param-stage">', 1)
    assets = r'''
<style id="catvton-param-interactive-style">
html,body{margin:0;width:100%;min-height:100%;overflow:hidden;background:#fffdf9}#catvton-param-shell{width:100%;min-height:100vh;overflow:visible;display:flex;justify-content:center;align-items:flex-start;background:#fffdf9}#catvton-param-stage{position:relative;flex:0 0 auto;transform-origin:top center}#catvton-param-design-root{position:absolute!important;left:0;top:0;transform-origin:top left;will-change:transform}@font-face{font-family:'CatVTONHomeCustomFont';src:url('/home-font/home-custom.ttf') format('truetype');font-display:swap}@font-face{font-family:'CatVTONHomeGFSDidot';src:url('/home-font/gfsdidot.ttf') format('truetype');font-display:swap}#catvton-param-design-root,#catvton-param-design-root *{font-family:'CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif!important}#catvton-param-design-root [class*="GFSDidot"]{font-family:'CatVTONHomeGFSDidot','Times New Roman',Georgia,serif!important}.cat-param-layer{position:absolute;left:0;top:0;width:1440px;height:2424px;z-index:80;pointer-events:none}.cat-param-layer *{box-sizing:border-box;pointer-events:auto}.param-upload{position:absolute;border:none;background:transparent;overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:pointer;border-radius:16px}.param-upload img{width:100%;height:100%;object-fit:contain;display:none}.param-upload.has-image img{display:block}.param-hidden{display:none}.param-mask-stage{position:absolute;border-radius:18px;overflow:hidden;background:rgba(255,255,255,.45);border:1px solid rgba(122,85,61,.35)}.param-mask-stage img,.param-mask-stage canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}.param-mask-stage img{display:none}.param-mask-stage.has-image img{display:block}.param-mask-empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;color:#8a6551;font-size:14px;line-height:1.45;padding:10px}.param-mask-stage.has-image .param-mask-empty{display:none}.param-tool{position:absolute;border:1px solid rgba(122,85,61,.38);border-radius:999px;background:#fffaf4;color:#7a553d;padding:6px 12px;font-size:14px;cursor:pointer}.param-tool.active{background:#7a553d;color:#fff}.param-chip{position:absolute;border:1px solid rgba(122,85,61,.35);border-radius:16px;background:rgba(255,250,244,.76);color:#7a553d;display:flex;align-items:center;justify-content:center;font-size:15px;cursor:pointer}.param-chip.active{background:#7a553d;color:#fff}.param-card-btn{position:absolute;border:1px solid #eadbd1;border-radius:16px;background:rgba(255,253,249,.96);color:#26130c;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:7px;cursor:pointer;text-align:center;box-shadow:0 4px 12px rgba(81,53,38,.04)}.param-card-btn .ico{font-size:27px;color:#9a6a4b;line-height:1}.param-card-btn .t{font-size:16px;font-weight:600}.param-card-btn .d{font-size:13px;color:#808080}.param-card-btn.active{border-color:#b87950;background:#fff9f4;box-shadow:0 0 0 1px rgba(184,121,80,.26) inset}.param-card-btn.active .t{color:#965a2f}.param-card-btn.active:after{content:'✓';position:absolute;right:12px;top:10px;width:24px;height:24px;border-radius:50%;background:#b87950;color:white;display:flex;align-items:center;justify-content:center;font-size:15px}.param-count-btn{position:absolute;border:1px solid #eadbd1;background:#fffdf9;border-radius:10px;color:#513526;display:flex;align-items:center;justify-content:center;font-size:17px;cursor:pointer}.param-count-btn.active{border-color:#b87950;background:#fff9f4;color:#965a2f;font-weight:600}.param-advanced-hit{position:absolute;border:none;background:transparent;cursor:pointer}.param-advanced-panel{position:absolute;left:679px;top:913px;width:700px;min-height:190px;background:rgba(255,253,249,.98);border:1px solid #e6d6cc;border-radius:16px;box-shadow:0 18px 48px rgba(81,53,38,.16);z-index:120;padding:18px 20px;display:none;color:#513526}.param-advanced-panel.show{display:block}.param-adv-row{display:grid;grid-template-columns:90px 1fr 1fr 1fr;gap:12px;align-items:center;margin-bottom:12px;font-size:15px}.param-adv-row input{height:34px;border:1px solid #e0cfc4;border-radius:10px;background:#fffaf4;color:#513526;padding:0 10px;font-size:15px}.param-adv-tip{font-size:13px;color:#8a6551;line-height:1.6;margin-top:4px}.param-action-hit{position:absolute;border:none;background:transparent;cursor:pointer}.param-status{position:absolute;left:780px;top:1006px;width:500px;text-align:center;color:#8a6551;font-size:14px;line-height:1.5}.param-table-wrap{position:absolute;left:64px;top:1457px;width:740px;height:275px;overflow:auto;border-radius:14px;background:rgba(255,253,249,.96);border:1px solid #eadfd8}.param-table{border-collapse:collapse;width:max-content;min-width:100%;font-size:14px;color:#513526}.param-table th,.param-table td{border:1px solid #f0e6df;padding:8px 12px;white-space:nowrap;text-align:center}.param-table th{background:#f8f0eb;position:sticky;top:0;z-index:2}.param-zone-rec{color:#2f7d46;background:#eaf6ed;border-radius:999px;padding:3px 9px}.param-zone-exp{color:#b05d29;background:#fff0e6;border-radius:999px;padding:3px 9px}.param-results-wrap{position:absolute;left:57px;top:1884px;width:1324px;height:455px;overflow-x:auto;overflow-y:hidden;padding:10px 8px 12px}.param-results-inner{display:flex;gap:18px;height:100%;min-width:max-content}.param-result-card{position:relative;width:252px;height:415px;flex:0 0 auto;border-radius:18px;background:rgba(255,253,249,.98);border:1px solid #eadfd8;box-shadow:0 10px 26px rgba(81,53,38,.08);padding:12px}.param-result-card.best{border:2px solid #b87950;box-shadow:0 12px 30px rgba(184,121,80,.22)}.param-best-badge{position:absolute;right:10px;top:10px;width:30px;height:30px;border-radius:50%;background:#b87950;color:#fff;display:flex;align-items:center;justify-content:center;font-size:16px;z-index:2}.param-result-card img{width:100%;height:250px;object-fit:contain;border-radius:14px;background:#fffaf4}.param-result-meta{display:flex;justify-content:space-between;gap:8px;color:#54443c;font-size:12px;margin-top:8px}.param-score-lines{font-size:13px;color:#54443c;line-height:1.55;margin-top:8px}.param-total{font-size:20px;color:#965a2f;font-weight:700;text-align:right;margin-top:4px}.param-example-hit{position:absolute;border:none;background:transparent;cursor:pointer}.param-modal-mask{position:absolute;left:0;top:0;width:100%;height:100vh;z-index:99999;background:rgba(38,19,12,.32);display:flex;align-items:center;justify-content:center}.param-modal-card{width:560px;max-width:calc(100vw - 48px);max-height:72vh;overflow:auto;border-radius:22px;background:#fffaf4;box-shadow:0 24px 70px rgba(38,19,12,.28);padding:22px 24px 24px;border:1px solid rgba(122,85,61,.22);font-family:'tianShuSongDemiBold(+]','CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif!important;font-weight:600!important}.param-modal-card,.param-modal-card *{font-family:'tianShuSongDemiBold(+]','CatVTONHomeCustomFont','Microsoft YaHei','PingFang SC',Arial,sans-serif!important;font-weight:600!important}.param-modal-head{display:flex;justify-content:space-between;align-items:center;color:#54443c;font-size:22px;margin-bottom:16px}.param-modal-close{border:none;background:transparent;color:#7a553d;font-size:28px;cursor:pointer}.param-example-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:14px}.param-example-item{border:1px solid rgba(122,85,61,.22);border-radius:16px;background:#fff;cursor:pointer;overflow:hidden;padding:8px;text-align:center;color:#7a553d;font-size:14px}.param-example-item:hover{border-color:#7a553d;box-shadow:0 8px 20px rgba(81,53,38,.16)}.param-example-item img{width:100%;height:118px;object-fit:contain;display:block;background:#fffdf9;border-radius:12px;margin-bottom:7px}.param-export-row{display:none!important}
.param-card-btn,.param-count-btn,.param-action-hit,.param-example-hit,.param-advanced-hit,.param-tool,.param-chip{touch-action:manipulation}
/* detail-adjustments-20260617 */
.param-upload-empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;color:#7a553d;font-size:20px;line-height:1.9;font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei',Arial,sans-serif;pointer-events:none}
.param-upload.has-image .param-upload-empty{display:none}
.param-mask-stage.has-image .param-mask-empty{display:none}
.param-mask-stage img,.param-mask-stage canvas{transform-origin:center center}
.param-mask-control{position:absolute;color:#7a553d;font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei',Arial,sans-serif;font-size:18px;line-height:1.4;z-index:60}
.param-mask-control input[type=range]{width:100%;accent-color:#8a5f45}
.param-mask-label{margin-bottom:6px;white-space:nowrap}



.param-table-wrap{left:64px!important;top:1459px!important}






#param-status{display:none!important}

.param-advanced-panel{
  position:absolute;
  left:679px;
  top:925px;
  width:700px;
  min-height:238px;
  background:rgba(255,253,249,.98);
  border:1px solid #e6d6cc;
  border-radius:16px;
  box-shadow:0 18px 48px rgba(81,53,38,.16);
  z-index:120;
  padding:18px 20px;
  display:none;
  color:#513526;
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei',Arial,sans-serif;
}
.param-advanced-panel.show{display:block}
.param-adv-title{
  font-size:16px;
  color:#513526;
  margin:6px 0 8px;
  font-weight:600;
}
.param-adv-grid{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:12px;
  margin-bottom:12px;
}
.param-adv-grid-seed{
  grid-template-columns:repeat(2,1fr);
  width:66%;
}
.param-adv-grid label{
  font-size:14px;
  color:#7a553d;
  line-height:1.6;
  display:flex;
  align-items:center;
  gap:8px;
  white-space:nowrap;
}
.param-adv-grid input{
  width:96px;
  height:32px;
  border:1px solid #e0cfc4;
  border-radius:10px;
  background:#fffaf4;
  color:#513526;
  padding:0 8px;
  font-size:15px;
  text-align:center;
}
.param-advanced-hit{
  position:absolute;
  border:none;
  background:transparent;
  cursor:pointer;
  z-index:135;
}


/* advanced-icon-toggle-click-fix */
.param-advanced-hit{
  position:absolute!important;
  border:none!important;
  background:rgba(255,0,0,0)!important;
  cursor:pointer!important;
  z-index:999!important;
  pointer-events:auto!important;
}
#param-advanced-panel{
  position:absolute!important;
  left:679px!important;
  top:925px!important;
  width:700px!important;
  min-height:238px!important;
  background:rgba(255,253,249,.99)!important;
  border:1px solid #e6d6cc!important;
  border-radius:16px!important;
  box-shadow:0 18px 48px rgba(81,53,38,.18)!important;
  z-index:998!important;
  padding:18px 20px!important;
  display:none!important;
  color:#513526!important;
  pointer-events:auto!important;
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei',Arial,sans-serif!important;
}
#param-advanced-panel.show{
  display:block!important;
}
#param-advanced-panel .param-adv-title{
  font-size:16px!important;
  color:#513526!important;
  margin:6px 0 8px!important;
  font-weight:600!important;
}
#param-advanced-panel .param-adv-grid{
  display:grid!important;
  grid-template-columns:repeat(3,1fr)!important;
  gap:12px!important;
  margin-bottom:12px!important;
}
#param-advanced-panel .param-adv-grid-seed{
  grid-template-columns:repeat(2,1fr)!important;
  width:66%!important;
}
#param-advanced-panel label{
  font-size:14px!important;
  color:#7a553d!important;
  line-height:1.6!important;
  display:flex!important;
  align-items:center!important;
  gap:8px!important;
  white-space:nowrap!important;
}
#param-advanced-panel input{
  width:96px!important;
  height:32px!important;
  border:1px solid #e0cfc4!important;
  border-radius:10px!important;
  background:#fffaf4!important;
  color:#513526!important;
  padding:0 8px!important;
  font-size:15px!important;
  text-align:center!important;
}


/* start-recommend-click-fix */
#param-run-btn{
  position:absolute!important;
  transform:none!important;
  border:none!important;
  background:rgba(255,0,0,0)!important;
  cursor:pointer!important;
  z-index:999!important;
  pointer-events:auto!important;
  display:block!important;
}


/* advanced-dropdown-position-final */
#param-advanced-toggle{
  position:absolute!important;
  left:1308px!important;
  top:880px!important;
  width:60px!important;
  height:42px!important;
  border:none!important;
  background:rgba(255,0,0,0)!important;
  cursor:pointer!important;
  z-index:999!important;
  pointer-events:auto!important;
  transform:none!important;
}
#param-advanced-panel{
  position:absolute!important;
  left:679px!important;
  top:929px!important;
  width:700px!important;
  min-height:238px!important;
  display:none!important;
  background:rgba(255,253,249,.995)!important;
  border:1px solid #e6d6cc!important;
  border-radius:16px!important;
  box-shadow:0 18px 48px rgba(81,53,38,.18)!important;
  z-index:998!important;
  padding:18px 20px!important;
  color:#513526!important;
  pointer-events:auto!important;
  transform:none!important;
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei',Arial,sans-serif!important;
}
#param-advanced-panel.show{
  display:block!important;
}
#param-advanced-panel .param-adv-title{
  font-size:16px!important;
  color:#513526!important;
  margin:6px 0 8px!important;
  font-weight:600!important;
  line-height:1.4!important;
}
#param-advanced-panel .param-adv-grid{
  display:grid!important;
  grid-template-columns:repeat(3,1fr)!important;
  gap:12px!important;
  margin-bottom:12px!important;
}
#param-advanced-panel .param-adv-grid-seed{
  grid-template-columns:repeat(2,1fr)!important;
  width:66%!important;
}
#param-advanced-panel label{
  font-size:14px!important;
  color:#7a553d!important;
  line-height:1.6!important;
  display:flex!important;
  align-items:center!important;
  gap:8px!important;
  white-space:nowrap!important;
}
#param-advanced-panel input{
  width:96px!important;
  height:32px!important;
  border:1px solid #e0cfc4!important;
  border-radius:10px!important;
  background:#fffaf4!important;
  color:#513526!important;
  padding:0 8px!important;
  font-size:15px!important;
  text-align:center!important;
  outline:none!important;
}
#param-advanced-panel input:focus{
  border-color:#b87950!important;
  box-shadow:0 0 0 2px rgba(184,121,80,.14)!important;
}


/* overlay-scale-system-fix
   Visual design and transparent interaction hotspots share the same 1440px design
   coordinate system and the same runtime scale. */
.cat-param-layer{
  position:absolute!important;
  left:0!important;
  top:0!important;
  width:1440px!important;
  height:2424px!important;
  transform-origin:top left!important;
  will-change:transform!important;
  z-index:80!important;
  pointer-events:none!important;
}
#catvton-param-design-root{
  transform-origin:top left!important;
}
#catvton-param-stage{
  position:relative!important;
  transform-origin:top left!important;
}
.cat-param-layer button,
.cat-param-layer label,
.cat-param-layer input,
.cat-param-layer select,
.cat-param-layer textarea,
.cat-param-layer a,
#param-advanced-panel{
  pointer-events:auto!important;
}


/* overlay-coordinate-reset
   Keep hotspots in the original 1440px design coordinates.
   Scaling is handled only by .cat-param-layer in fit(); no child translate offsets. */
.param-upload,
.param-mask-stage,
.param-tool,
.param-chip,
.param-card-btn,
.param-count-btn,
.param-advanced-hit,
.param-advanced-panel,
.param-action-hit,
.param-status,
.param-example-hit,
.param-mask-control{
  transform:none!important;
}


/* local-input-table-adjust */
.param-mask-control{
  max-width:175px!important;
}
.param-mask-control input[type=range]{
  width:175px!important;
  max-width:175px!important;
}


/* current-file-cloth-type-table-adjust */
.param-chip{
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei','PingFang SC',Arial,sans-serif!important;
  font-weight:600!important;
}


/* mask-desc-nowrap-left-fix */
.catvton-mask-desc-nowrap{
  white-space:nowrap!important;
  width:max-content!important;
  min-width:max-content!important;
  max-width:none!important;
  overflow:visible!important;
  text-align:left!important;
}



/* upload-mask-empty-text-style */
.param-upload-empty{
  font-size:15px!important;
  line-height:1.55!important;
}
.param-mask-empty{
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei','PingFang SC',Arial,sans-serif!important;
  font-weight:600!important;
}


/* param-table-tianshu-demibold-font */
.param-table,
.param-table thead,
.param-table tbody,
.param-table tr,
.param-table th,
.param-table td,
#param-table-body,
#param-table-body td{
  font-family:'tianShuSongDemiBold(+]',CatVTONHomeCustomFont,'Microsoft YaHei','PingFang SC',Arial,sans-serif!important;
  font-weight:600!important;
}


/* recommend-mode-optional-custom-fix */
.param-card-btn:not(.active)::after{
  content:none!important;
}

</style>
<div class="cat-param-layer">
  <input id="param-person-input" class="param-hidden" type="file" accept="image/*" />
  <input id="param-cloth-input" class="param-hidden" type="file" accept="image/*" />
  <label for="param-person-input" id="param-person-zone" class="param-upload" style="left:59px;top:646px;width:243px;height:242px"><img id="param-person-img" /><div class="param-upload-empty">人物图像上传<br/>点击上传图像</div></label>
  <label for="param-cloth-input" id="param-cloth-zone" class="param-upload" style="left:345px;top:646px;width:243px;height:242px"><img id="param-cloth-img" /><div class="param-upload-empty">服装图像上传<br/>点击上传图像</div></label>
  <div id="param-mask-stage" class="param-mask-stage" style="left:59px;top:964px;width:356px;height:188px"><img id="param-mask-image" /><canvas id="param-mask-canvas"></canvas><div class="param-mask-empty">上传人物图像后<br/>此处同步显示并支持绘制 Mask</div></div>
  <button class="param-tool active" data-tool="draw" style="left:434px;top:968px">画笔</button><button class="param-tool" data-tool="erase" style="left:493px;top:968px">橡皮</button><button class="param-tool" id="param-mask-clear" style="left:434px;top:1010px">清除</button><div class="param-mask-control" style="left:434px;top:1052px;width:175px"><div class="param-mask-label">画笔大小&nbsp;&nbsp;<span id="param-brush-label">20</span></div><input id="param-brush-size" type="range" min="4" max="60" value="20"></div><div class="param-mask-control" style="left:434px;top:1114px;width:175px"><div class="param-mask-label">放大比例&nbsp;&nbsp;<span id="param-zoom-label">100%</span></div><input id="param-zoom-scale" type="range" min="100" max="220" value="100"></div>
  <button class="param-chip active" data-cloth="upper" style="left:60px;top:1258px;width:104px;height:36px">upper</button><button class="param-chip" data-cloth="lower" style="left:178px;top:1258px;width:104px;height:36px">lower</button><button class="param-chip" data-cloth="overall" style="left:296px;top:1258px;width:120px;height:36px">overall</button>
  <button class="param-example-hit" data-category="person1" style="left:733px;top:1294px;width:78px;height:28px"></button><button class="param-example-hit" data-category="person2" style="left:907px;top:1294px;width:78px;height:28px"></button><button class="param-example-hit" data-category="upper" style="left:1082px;top:1294px;width:78px;height:28px"></button><button class="param-example-hit" data-category="overall" style="left:1257px;top:1294px;width:78px;height:28px"></button>
  <button class="param-card-btn" data-mode="fast" style="left:688px;top:646px;width:205px;height:108px"><span class="ico">⚡</span><span class="t">快速推荐</span><span class="d">生成速度快，范围较小</span></button>
  <button class="param-card-btn active" data-mode="balanced" style="left:914px;top:646px;width:205px;height:108px"><span class="ico">⚖</span><span class="t">均衡推荐</span><span class="d">默认推荐，速度和质量平衡</span></button>
  <button class="param-card-btn" data-mode="fine" style="left:1140px;top:646px;width:205px;height:108px"><span class="ico">☆</span><span class="t">精细推荐</span><span class="d">更重视效果，耗时更长</span></button>
  <button class="param-count-btn" data-count="3" style="left:689px;top:807px;width:115px;height:40px">3组</button><button class="param-count-btn" data-count="4" style="left:819px;top:807px;width:115px;height:40px">4组</button><button class="param-count-btn active" data-count="5" style="left:949px;top:807px;width:115px;height:40px">5组</button><button class="param-count-btn" data-count="6" style="left:1079px;top:807px;width:115px;height:40px">6组</button>
  <button id="param-advanced-toggle" class="param-advanced-hit" style="left:1308px;top:880px;width:60px;height:42px" title="展开高级参数范围设置" type="button" aria-label="展开高级参数范围设置"></button>

  <div id="param-advanced-panel" class="param-advanced-panel" aria-hidden="true">
    <div class="param-adv-title">Step 范围：</div>
    <div class="param-adv-grid">
      <label>最小值 <input id="adv-step-min" type="number" value="30" step="1"></label>
      <label>最大值 <input id="adv-step-max" type="number" value="70" step="1"></label>
      <label>间隔 <input id="adv-step-interval" type="number" value="5" step="1"></label>
    </div>

    <div class="param-adv-title">CFG 范围：</div>
    <div class="param-adv-grid">
      <label>最小值 <input id="adv-cfg-min" type="number" value="2.0" step="0.1"></label>
      <label>最大值 <input id="adv-cfg-max" type="number" value="3.5" step="0.1"></label>
      <label>间隔 <input id="adv-cfg-interval" type="number" value="0.5" step="0.1"></label>
    </div>

    <div class="param-adv-title">Seed 范围：</div>
    <div class="param-adv-grid param-adv-grid-seed">
      <label>最小值 <input id="adv-seed-min" type="number" value="0" step="1"></label>
      <label>最大值 <input id="adv-seed-max" type="number" value="999999" step="1"></label>
    </div>
  </div>
<button id="param-run-btn" class="param-action-hit" style="left:765px;top:950px;width:529px;height:48px" title="开始智能推荐" type="button" aria-label="开始智能推荐"></button>
<div id="param-status" class="param-status" style="display:none"></div>
  <div class="param-table-wrap"><table class="param-table"><thead><tr><th>实验组</th><th>Step</th><th>CFG</th><th>Seed</th><th>清晰度</th><th>边缘融合度</th><th>服装保真度</th><th>背景稳定性</th><th>综合评分</th><th>状态</th></tr></thead><tbody id="param-table-body"><tr><td colspan="10">点击“随机生成参数组合”或“开始智能推荐”后显示</td></tr></tbody></table></div>
  <div class="param-results-wrap"><div id="param-results-inner" class="param-results-inner"></div></div>
  <div class="param-export-row"><span id="param-best-summary">等待智能推荐结果生成。</span></div>
</div>
<script id="catvton-param-interactive-script">
(function(){
var DESIGN_WIDTH=1440,DESIGN_HEIGHT=2424,MAX_SCALE=1.12,MIN_SCALE=.28;
var presets={fast:{stepMin:20,stepMax:50,stepInterval:10,cfgMin:1.5,cfgMax:3.0,cfgInterval:.5,count:3},balanced:{stepMin:30,stepMax:70,stepInterval:5,cfgMin:2.0,cfgMax:3.5,cfgInterval:.5,count:5},fine:{stepMin:50,stepMax:90,stepInterval:5,cfgMin:2.0,cfgMax:4.0,cfgInterval:.5,count:6}};
var state={personFile:null,clothFile:null,clothType:'upper',mode:'balanced',count:5,params:[],results:[],best:null,tool:'draw',drawing:false,maskDirty:false,brushSize:20,zoomScale:100,running:false};







function forceBindAdvancedToggle(){
  var btn=document.getElementById('param-advanced-toggle');
  var panel=document.getElementById('param-advanced-panel');
  if(!btn || !panel) return;
  btn.onclick=function(e){
    if(e){e.preventDefault();e.stopPropagation();}
    panel.classList.toggle('show');
    panel.setAttribute('aria-hidden', panel.classList.contains('show') ? 'false' : 'true');
    return false;
  };
}
function forceApplyAdvancedDefaults(mode){
  var presets={
    fast:{stepMin:20,stepMax:50,stepInt:5,cfgMin:1.5,cfgMax:3.0,cfgInt:0.5,seedMin:0,seedMax:999999},
    balanced:{stepMin:30,stepMax:70,stepInt:5,cfgMin:2.0,cfgMax:3.5,cfgInt:0.5,seedMin:0,seedMax:999999},
    fine:{stepMin:50,stepMax:90,stepInt:5,cfgMin:2.0,cfgMax:4.0,cfgInt:0.5,seedMin:0,seedMax:999999}
  };
  var p=presets[mode]||presets.balanced;
  var map={
    'adv-step-min':p.stepMin,'adv-step-max':p.stepMax,'adv-step-interval':p.stepInt,
    'adv-cfg-min':p.cfgMin,'adv-cfg-max':p.cfgMax,'adv-cfg-interval':p.cfgInt,
    'adv-seed-min':p.seedMin,'adv-seed-max':p.seedMax
  };
  Object.keys(map).forEach(function(id){var el=document.getElementById(id);if(el)el.value=map[id];});
}


function fixScoringMetricLabels(){
  var labels=[
    '清晰度(Clarity)',
    '边缘融合度(Edge Blending)',
    '服装保真度(Garment Fidelity)',
    '背景稳定性(Background Stability)'
  ];
  Array.prototype.slice.call(document.querySelectorAll('div,span,p')).forEach(function(n){
    var txt=(n.textContent||'').replace(/\s+/g,' ').trim();
    if(labels.indexOf(txt)>=0){
      n.style.whiteSpace='nowrap';
      n.style.fontSize='17px';
      n.style.width='max-content';
      n.style.minWidth='max-content';
      n.style.maxWidth='none';
      n.style.overflow='visible';
      n.style.textAlign='left';
      n.classList.remove('text-center');
      n.classList.add('text-left');
    }
  });
}




function bindStartRecommendFallback(){
  var btn=document.getElementById('param-run-btn');
  if(!btn || btn.__catvtonStartBoundFallback) return;
  btn.__catvtonStartBoundFallback=true;
  btn.addEventListener('click',function(){
    var ev=new Event('catvton-start-recommend');
    document.dispatchEvent(ev);
  });
}


function applyModeDefaultsToAdvanced(mode){
  var p=presets[mode]||presets.balanced;
  var map={
    'adv-step-min':p.stepMin,
    'adv-step-max':p.stepMax,
    'adv-step-interval':p.stepInterval,
    'adv-cfg-min':p.cfgMin,
    'adv-cfg-max':p.cfgMax,
    'adv-cfg-interval':p.cfgInterval,
    'adv-seed-min':0,
    'adv-seed-max':999999
  };
  Object.keys(map).forEach(function(id){
    var el=document.getElementById(id);
    if(el) el.value=map[id];
  });
}
function bindAdvancedToggle(){
  var btn=document.getElementById('param-advanced-toggle');
  var panel=document.getElementById('param-advanced-panel');
  if(!btn||!panel) return;
  btn.onclick=function(e){
    if(e){e.preventDefault();e.stopPropagation();}
    panel.classList.toggle('show');
    panel.setAttribute('aria-hidden',panel.classList.contains('show')?'false':'true');
    return false;
  };
}
function markAdvancedCustom(){
  if(state.mode!=='custom'){
    setCustomMode();
  }else{
    clearGeneratedParams();
  }
}
function bindAdvancedInputs(){
  ['adv-step-min','adv-step-max','adv-step-interval','adv-cfg-min','adv-cfg-max','adv-cfg-interval','adv-seed-min','adv-seed-max'].forEach(function(id){
    var el=document.getElementById(id);
    if(el && !el.__catvtonAdvancedInputBound){
      el.__catvtonAdvancedInputBound=true;
      el.addEventListener('input',markAdvancedCustom);
      el.addEventListener('change',markAdvancedCustom);
    }
  });
}


function fixMaskDescriptionNoWrap(){
  Array.prototype.slice.call(document.querySelectorAll('div,span,p')).forEach(function(n){
    var txt=(n.textContent||'').replace(/\s+/g,' ').trim();
    if(txt==='支持手动 Mask 绘制，优先级高于自动 Mask'){
      n.classList.add('catvton-mask-desc-nowrap');
      n.style.whiteSpace='nowrap';
      n.style.width='max-content';
      n.style.minWidth='max-content';
      n.style.maxWidth='none';
      n.style.overflow='visible';
      n.style.textAlign='left';
      n.classList.remove('text-center');
      n.classList.add('text-left');
      // 仅当元素仍然太靠右时，左移一些，给 Mask 单词留出空间
      var cls=n.getAttribute('class')||'';
      if(cls.indexOf('left-[14.5625rem]')>=0){
        n.setAttribute('class',cls.replace('left-[14.5625rem]','left-[11.875rem]'));
      }
    }
  });
}



function q(id){return document.getElementById(id)}
function fit(){var shell=q('catvton-param-shell'),stage=q('catvton-param-stage'),root=q('catvton-param-design-root'),layer=document.querySelector('.cat-param-layer');if(!shell||!stage||!root)return;var w=Math.max(document.documentElement.clientWidth||0,window.innerWidth||0);var s=Math.max(MIN_SCALE,Math.min(MAX_SCALE,w/DESIGN_WIDTH));stage.style.width=(DESIGN_WIDTH*s)+'px';stage.style.height=(DESIGN_HEIGHT*s)+'px';root.style.transform='scale('+s+')';if(layer){layer.style.transform='scale('+s+')';layer.style.transformOrigin='top left';layer.style.width=DESIGN_WIDTH+'px';layer.style.height=DESIGN_HEIGHT+'px';}}
function status(t){var el=q('param-status');if(el){el.textContent=t||'';el.style.display=t?'block':'none'}}
window.addEventListener('resize',fit);fit();window.setTimeout(fixScoringMetricLabels,120);
window.setTimeout(fixMaskDescriptionNoWrap,120);
fixScoringMetricLabels();
fixMaskDescriptionNoWrap();
function setImg(zoneId,imgId,file){var z=q(zoneId),img=q(imgId);if(file){img.src=URL.createObjectURL(file);img.style.display='block';z.classList.add('has-image');}}
function setupInput(inputId,zoneId,imgId,key){q(inputId).addEventListener('change',function(){var f=this.files&&this.files[0];if(!f)return;state[key]=f;setImg(zoneId,imgId,f);if(key==='personFile')setMaskImage(f);});}
setupInput('param-person-input','param-person-zone','param-person-img','personFile');setupInput('param-cloth-input','param-cloth-zone','param-cloth-img','clothFile');
function setMaskImage(file){var img=q('param-mask-image');img.src=URL.createObjectURL(file);img.style.display='block';q('param-mask-stage').classList.add('has-image');clearCanvas();}
function canvasPos(e){var c=q('param-mask-canvas'),r=c.getBoundingClientRect();return{x:(e.clientX-r.left)*(c.width/r.width),y:(e.clientY-r.top)*(c.height/r.height)}}
function clearCanvas(){var c=q('param-mask-canvas');c.width=356;c.height=188;c.getContext('2d').clearRect(0,0,c.width,c.height);state.maskDirty=false;applyMaskZoom();}
q('param-mask-canvas').addEventListener('mousedown',function(e){state.drawing=true;draw(e)});window.addEventListener('mouseup',function(){state.drawing=false});q('param-mask-canvas').addEventListener('mousemove',function(e){if(state.drawing)draw(e)});
function draw(e){var c=q('param-mask-canvas'),ctx=c.getContext('2d'),p=canvasPos(e);ctx.globalCompositeOperation=state.tool==='erase'?'destination-out':'source-over';ctx.fillStyle='rgba(255,255,255,.78)';ctx.beginPath();ctx.arc(p.x,p.y,Math.max(2,state.brushSize/2),0,Math.PI*2);ctx.fill();state.maskDirty=true;}
function applyMaskZoom(){var z=state.zoomScale/100;var img=q('param-mask-image'),c=q('param-mask-canvas');if(img)img.style.transform='scale('+z+')';if(c)c.style.transform='scale('+z+')';}
var brushInput=q('param-brush-size');if(brushInput){brushInput.addEventListener('input',function(){state.brushSize=parseInt(this.value)||20;q('param-brush-label').textContent=state.brushSize})}
var zoomInput=q('param-zoom-scale');if(zoomInput){zoomInput.addEventListener('input',function(){state.zoomScale=parseInt(this.value)||100;q('param-zoom-label').textContent=state.zoomScale+'%';applyMaskZoom()})}
document.querySelectorAll('.param-tool').forEach(function(b){b.addEventListener('click',function(){if(b.id==='param-mask-clear'){clearCanvas();return}state.tool=b.dataset.tool;document.querySelectorAll('.param-tool').forEach(function(x){x.classList.toggle('active',x.dataset.tool===state.tool)})})});
document.querySelectorAll('.param-chip').forEach(function(b){b.addEventListener('click',function(){state.clothType=b.dataset.cloth;document.querySelectorAll('.param-chip').forEach(function(x){x.classList.toggle('active',x===b)})})});
function updateAdvancedFromMode(){
  if(!presets[state.mode]) return;
  applyModeDefaultsToAdvanced(state.mode);
}
function clearGeneratedParams(){
  state.params=[];
  state.results=[];
  state.best=null;
  try{renderTable([]);}catch(e){}
  var inner=q('param-results-inner');if(inner)inner.innerHTML='';
  var summary=q('param-best-summary');if(summary)summary.textContent='等待智能推荐结果生成。';
}
function setCustomMode(){
  state.mode='custom';
  document.querySelectorAll('.param-card-btn').forEach(function(b){b.classList.remove('active')});
  clearGeneratedParams();
}
function setMode(m){
  if(state.mode===m){
    setCustomMode();
    return;
  }
  state.mode=m;
  document.querySelectorAll('.param-card-btn').forEach(function(b){
    b.classList.toggle('active',b.dataset.mode===m);
  });
  updateAdvancedFromMode();
  clearGeneratedParams();
}
document.querySelectorAll('.param-card-btn').forEach(function(b){
  b.addEventListener('click',function(e){
    if(e){e.preventDefault();e.stopPropagation();}
    setMode(b.dataset.mode);
  });
});
function setCount(n){state.count=parseInt(n);document.querySelectorAll('.param-count-btn').forEach(function(b){b.classList.toggle('active',parseInt(b.dataset.count)===state.count)})}
document.querySelectorAll('.param-count-btn').forEach(function(b){b.addEventListener('click',function(){setCount(b.dataset.count)})});
bindAdvancedToggle();
function getSettings(){return{mode:(state.mode==='custom'?'':state.mode),trial_count:state.count,step_min:q('adv-step-min').value,step_max:q('adv-step-max').value,step_interval:q('adv-step-interval').value,cfg_min:q('adv-cfg-min').value,cfg_max:q('adv-cfg-max').value,cfg_interval:q('adv-cfg-interval').value,seed_min:q('adv-seed-min').value,seed_max:q('adv-seed-max').value}}
function fdSettings(){var fd=new FormData(),s=getSettings();Object.keys(s).forEach(function(k){fd.append(k,s[k])});return fd;}
function renderTable(rows){var body=q('param-table-body');if(!rows||!rows.length){body.innerHTML='<tr><td colspan="10">暂无随机参数组合</td></tr>';return}body.innerHTML=rows.map(function(r){var sc=r.score||{};return '<tr><td>'+r.group+'</td><td>'+r.steps+'</td><td>'+r.cfg+'</td><td>'+r.seed+'</td><td>'+(sc.clarity??'')+'</td><td>'+(sc.edge??'')+'</td><td>'+(sc.garment??'')+'</td><td>'+(sc.background??'')+'</td><td>'+(sc.total??'')+'</td><td>'+(r.status||'待运行')+'</td></tr>'}).join('')}
async function sampleParams(){var res=await fetch('/recommend-api/sample',{method:'POST',body:fdSettings()});var data=await res.json();if(!data.ok)throw new Error(data.error||'参数生成失败');state.params=data.params;renderTable(state.params);return data.params;}
var genBtn=q('param-generate-btn');if(genBtn){genBtn.addEventListener('click',async function(){try{status('正在随机生成参数组合...');await sampleParams();status('已生成 '+state.params.length+' 组参数组合，可点击开始智能推荐。')}catch(e){status('生成失败：'+e.message)}});}
function currentMask(){if(!state.maskDirty)return'';return q('param-mask-canvas').toDataURL('image/png')}
function renderResults(results,best){var inner=q('param-results-inner');if(!results||!results.length){inner.innerHTML='';return}inner.innerHTML=results.map(function(r){var isBest=best&&r.group===best.group;return '<div class="param-result-card '+(isBest?'best':'')+'">'+(isBest?'<div class="param-best-badge">♛</div>':'')+'<img src="'+r.result_image+'"><div class="param-result-meta"><span>Step:'+r.steps+'</span><span>CFG:'+r.cfg+'</span><span>Seed:'+r.seed+'</span></div><div class="param-score-lines">清晰度 '+r.score.clarity+'<br>边缘融合度 '+r.score.edge+'<br>服装保真度 '+r.score.garment+'<br>背景稳定性 '+r.score.background+'</div><div class="param-total">综合评分 '+r.score.total+'</div></div>'}).join('')}
async function startRecommendationRun(e){
  if(e){e.preventDefault();e.stopPropagation();}
  if(state.running){
    status('参数实验正在运行中，请等待当前批量任务完成。');
    return;
  }
  if(!state.personFile||!state.clothFile){
    status('请先上传人物图像和服装图像。');
    return;
  }
  var btn=q('param-run-btn');
  state.running=true;
  if(btn){
    btn.disabled=true;
    btn.style.pointerEvents='none';
    btn.setAttribute('aria-busy','true');
  }
  try{
    if(!state.params.length){
      status('正在生成随机参数组合...');
      await sampleParams();
    }
    state.params=state.params.map(function(r){return Object.assign({},r,{status:'生成中'})});
    renderTable(state.params);
    status('正在进行批量试穿与评分，请稍候...');
    var fd=fdSettings();
    fd.append('person_image',state.personFile);
    fd.append('cloth_image',state.clothFile);
    fd.append('cloth_type',state.clothType);
    fd.append('mask_data',currentMask());
    fd.append('param_json',JSON.stringify(state.params));
    var res=await fetch('/recommend-api/run',{method:'POST',body:fd});
    var data=await res.json();
    if(!res.ok || !data.ok)throw new Error(data.error||'运行失败');
    state.params=data.params;
    state.results=data.results;
    state.best=data.best;
    renderTable(data.params);
    renderResults(data.results,data.best);
    if(data.best){
      q('param-best-summary').innerHTML='推荐最优：实验组 '+data.best.group+' ｜ Step '+data.best.steps+' ｜ CFG '+data.best.cfg+' ｜ Seed '+data.best.seed+' ｜ 综合评分 '+data.best.score.total;
    }
    status('智能推荐完成，已生成结果对比、评分与最优方案。');
  }catch(e){
    status('运行失败：'+e.message);
  }finally{
    state.running=false;
    if(btn){
      btn.disabled=false;
      btn.style.pointerEvents='auto';
      btn.removeAttribute('aria-busy');
    }
  }
}
var runBtn=q('param-run-btn');
if(runBtn && !runBtn.__catvtonRunBound){
  runBtn.__catvtonRunBound=true;
  runBtn.addEventListener('click',startRecommendationRun);
}

var viewBestBtn=q('param-view-best');if(viewBestBtn)viewBestBtn.addEventListener('click',function(){if(!state.best){status('暂无推荐结果。');return}var w=window.open('');w.document.write('<title>推荐结果</title><body style="margin:0;background:#fffdf9;display:flex;align-items:center;justify-content:center;min-height:100vh"><img src="'+state.best.result_image+'" style="max-width:96vw;max-height:96vh;object-fit:contain"></body>')});
async function chooseExample(category,item){var res=await fetch(item.url);var blob=await res.blob();var file=new File([blob],item.filename||'example.png',{type:blob.type||'image/png'});if(category==='person1'||category==='person2'){state.personFile=file;setImg('param-person-zone','param-person-img',file);setMaskImage(file)}else{state.clothFile=file;setImg('param-cloth-zone','param-cloth-img',file);if(category==='upper')state.clothType='upper';if(category==='overall')state.clothType='overall';document.querySelectorAll('.param-chip').forEach(function(x){x.classList.toggle('active',x.dataset.cloth===state.clothType)})}}

function positionParamModal(mask){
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
  if(mask.__catParamPositionBound)return;
  mask.__catParamPositionBound=true;
  try{
    window.parent.addEventListener('scroll',apply,{passive:true});
    window.parent.addEventListener('resize',apply);
  }catch(e){}
  window.addEventListener('resize',apply);
  setTimeout(apply,60);
  setTimeout(apply,220);
}

async function openExamples(category){var res=await fetch('/tryon-example-list/'+category);if(!res.ok)res=await fetch('/recommend-example-list/'+category);var data=await res.json();var mask=document.createElement('div');mask.className='param-modal-mask';var title={person1:'人物案例1',person2:'人物案例2',upper:'上衣案例',overall:'裙装案例'}[category]||'示例资源';mask.innerHTML='<div class="param-modal-card"><div class="param-modal-head"><span>'+title+'</span><button class="param-modal-close">×</button></div><div class="param-example-grid"></div></div>';document.body.appendChild(mask);positionParamModal(mask);mask.querySelector('.param-modal-close').onclick=function(){mask.remove()};var grid=mask.querySelector('.param-example-grid');(data.items||[]).forEach(function(item){var div=document.createElement('div');div.className='param-example-item';div.innerHTML='<img src="'+item.url+'"><div>'+item.label+'</div>';div.onclick=async function(){await chooseExample(category,item);mask.remove();status('已加载 '+item.label)};grid.appendChild(div)});if(!(data.items||[]).length)grid.innerHTML='<div style="color:#7a553d">暂无示例资源</div>'}
document.querySelectorAll('.param-example-hit').forEach(function(b){b.addEventListener('click',function(){openExamples(b.dataset.category)})});
bindAdvancedToggle();
bindAdvancedToggle();bindAdvancedInputs();updateAdvancedFromMode();renderTable([]);



/* bindStartRecommendFallback disabled: direct click binding with state.running guard is used. */
window.setTimeout(function(){bindAdvancedToggle();bindAdvancedInputs();},150);
})();
</script>
'''
    html = html.replace('</body>', assets + '</div></div></body>', 1)
    return html


def load_parameter_html(project_root: Path) -> str:
    path = project_root / PARAMETER_HTML_NAME
    if not path.exists():
        return '<!doctype html><html><body style="font-family:Microsoft YaHei;padding:40px">未找到 parameter.html</body></html>'
    return _inject_parameter_assets(path.read_text(encoding="utf-8"))


def register_parameter_recommend_routes(app, *, project_root: Path, args, automasker, mask_processor, run_tryon_inference, build_display_image, save_generation_outputs, build_output_paths):
    @app.get("/recommend_content", response_class=HTMLResponse, include_in_schema=False)
    async def recommend_content():
        return HTMLResponse(load_parameter_html(project_root))

    @app.get("/param_content", response_class=HTMLResponse, include_in_schema=False)
    async def param_content_alias():
        return HTMLResponse(load_parameter_html(project_root))

    @app.get("/recommend-example-file/{category}/{index}", include_in_schema=False)
    async def recommend_example_file(category: str, index: int):
        folder = _example_folder(project_root, category)
        if folder is None or not folder.exists():
            return Response(status_code=404)
        files = [item for item in sorted(folder.iterdir()) if item.is_file() and item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
        if index < 0 or index >= len(files):
            return Response(status_code=404)
        return FileResponse(files[index])

    @app.get("/recommend-record/{filename}", include_in_schema=False)
    async def recommend_record(filename: str):
        safe = Path(filename).name
        path = project_root / "resource" / "demo" / "recommendation_records" / safe
        if not path.exists():
            return Response(status_code=404)
        return FileResponse(path, filename=safe, media_type="text/csv")

    @app.post("/recommend-api/sample", include_in_schema=False)
    async def recommend_sample(
        mode: str = Form("balanced"),
        trial_count: int = Form(5),
        step_min: int = Form(30),
        step_max: int = Form(70),
        step_interval: int = Form(5),
        cfg_min: float = Form(2.0),
        cfg_max: float = Form(3.5),
        cfg_interval: float = Form(0.5),
        seed_min: int = Form(0),
        seed_max: int = Form(999999),
    ):
        try:
            params = _sample_params(trial_count, step_min, step_max, step_interval, cfg_min, cfg_max, cfg_interval, seed_min, seed_max)
            return JSONResponse({"ok": True, "params": params})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    @app.post("/recommend-api/run", include_in_schema=False)
    async def recommend_run(
        person_image: UploadFile = File(...),
        cloth_image: UploadFile = File(...),
        mask_data: str = Form(""),
        cloth_type: str = Form("upper"),
        mode: str = Form("balanced"),
        trial_count: int = Form(5),
        step_min: int = Form(30),
        step_max: int = Form(70),
        step_interval: int = Form(5),
        cfg_min: float = Form(2.0),
        cfg_max: float = Form(3.5),
        cfg_interval: float = Form(0.5),
        seed_min: int = Form(0),
        seed_max: int = Form(999999),
        param_json: str = Form(""),
    ):
        started = time.time()
        if not PARAM_RECOMMEND_RUN_LOCK.acquire(blocking=False):
            return JSONResponse({"ok": False, "error": "参数实验正在运行中，请等待当前批量任务完成后再启动新的实验。"}, status_code=409)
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
            try:
                params = json.loads(param_json) if param_json else []
            except Exception:
                params = []
            if not params:
                params = _sample_params(trial_count, step_min, step_max, step_interval, cfg_min, cfg_max, cfg_interval, seed_min, seed_max)
            params = params[:6]
            results = []
            rows = []
            best = None
            best_score = -1.0
            for p in params:
                group = int(p.get("group", len(results) + 1))
                safe_steps = max(10, min(100, int(p.get("steps", 50))))
                safe_cfg = max(0.0, min(7.5, float(p.get("cfg", 2.5))))
                safe_seed = int(p.get("seed", random.randint(0, 999999)))
                zone = str(p.get("zone", "推荐区"))
                t0 = time.time()
                result = await asyncio.to_thread(run_tryon_inference, person, cloth, mask, safe_steps, safe_cfg, safe_seed, args.repaint)
                if not isinstance(result, Image.Image):
                    result = Image.fromarray(result)
                result = result.convert("RGB")
                score = _score_result(person, cloth, result, mask)
                masked_person = vis_mask(person, mask)
                display_image = build_display_image("result only", person, masked_person, cloth, result)
                paths = build_output_paths(args.output_dir, tag="recommend_ui")
                metadata = {
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "steps": safe_steps,
                    "guidance_scale": safe_cfg,
                    "seed": safe_seed,
                    "cloth_type": cloth_type,
                    "mask_source": mask_source,
                    "ui": "parameter_recommend_html",
                    "score": score,
                }
                save_generation_outputs(person, cloth, mask, result, paths, metadata, "result only")
                item = {"group": group, "steps": safe_steps, "cfg": safe_cfg, "seed": safe_seed, "zone": zone, "status": "已完成", "score": score, "result_image": _pil_to_data_url(result), "elapsed_seconds": metadata["elapsed_seconds"]}
                results.append(item)
                rows.append({"group": group, "steps": safe_steps, "cfg": safe_cfg, "seed": safe_seed, "zone": zone, "clarity": score["clarity"], "edge": score["edge"], "garment": score["garment"], "background": score["background"], "total": score["total"], "elapsed_seconds": metadata["elapsed_seconds"]})
                if score["total"] > best_score:
                    best_score = score["total"]
                    best = item
            record_url = ""
            return JSONResponse({"ok": True, "params": results, "results": results, "best": best, "record_url": record_url, "elapsed_seconds": round(time.time() - started, 2)})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        finally:
            try:
                PARAM_RECOMMEND_RUN_LOCK.release()
            except RuntimeError:
                pass
