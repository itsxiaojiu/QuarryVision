import base64
import ctypes
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

APP_TITLE = "料源地识别"
BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset_multi"
INDEX_DIR = BASE_DIR / "indexes"
CONFIG_FILE = BASE_DIR / "source_config.json"
ARCHIVE_ROOT = BASE_DIR / "backend_archive"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PHOTO_BLUR_MIN = 55.0
PHOTO_BRIGHT_MIN = 40.0
PHOTO_BRIGHT_MAX = 215.0
STONE_AREA_MIN_RATIO = 0.08

DEFAULT_CONFIG = {
    "sources": {
        "1标": {"gap_threshold": 0.0016, "unknown_pos_threshold": 0.75},
        "2标": {"gap_threshold": 0.0085, "unknown_pos_threshold": 0.75},
        "3标": {"gap_threshold": 0.0039, "unknown_pos_threshold": 0.75},
        "4标": {"gap_threshold": 0.0086, "unknown_pos_threshold": 0.75},
        "5标": {"gap_threshold": 0.0068, "unknown_pos_threshold": 0.75},
        "6标": {"gap_threshold": 0.0041, "unknown_pos_threshold": 0.75},
    }
}


def load_config() -> Dict:
    if not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def ensure_hidden_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if attrs != -1:
            ctypes.windll.kernel32.SetFileAttributesW(str(path), attrs | 0x02)
    except Exception:
        pass


def ensure_project_layout() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_hidden_directory(ARCHIVE_ROOT)
    config = load_config()
    for source_name in config["sources"].keys():
        source_dir = DATASET_ROOT / source_name
        source_dir.mkdir(parents=True, exist_ok=True)

        pos_dir = source_dir / "source_positive"
        neg_dir = source_dir / "_NEGATIVE"
        pos_dir.mkdir(parents=True, exist_ok=True)
        neg_dir.mkdir(parents=True, exist_ok=True)

        pos_tip = pos_dir / "把该料源地正样本图片放这里.txt"
        neg_tip = neg_dir / "把非该料源地负样本图片放这里.txt"
        if not pos_tip.exists():
            pos_tip.write_text("把属于该料源地的正样本图片放到这个文件夹。", encoding="utf-8")
        if not neg_tip.exists():
            neg_tip.write_text("把不属于该料源地的负样本图片放到这个文件夹。", encoding="utf-8")


def get_source_names() -> List[str]:
    return list(load_config()["sources"].keys())


def get_source_cfg(source_name: str) -> Dict:
    config = load_config()
    if source_name not in config["sources"]:
        raise ValueError(f"未找到料源地配置：{source_name}")
    return config["sources"][source_name]


def index_file_for(source_name: str) -> Path:
    safe_name = source_name.replace("/", "_").replace("\\", "_")
    return INDEX_DIR / f"{safe_name}.pkl"


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    n = np.linalg.norm(x)
    if n < eps:
        return x
    return x / n


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def read_image(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    return img


def imdecode_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法读取图片")
    return img


def image_to_jpg_bytes(img: np.ndarray, max_side: int = 0, quality: int = 85) -> bytes:
    h, w = img.shape[:2]
    target = img
    if max_side and max(h, w) > max_side:
        scale = max_side / max(h, w)
        target = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", target, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("图片编码失败")
    return buf.tobytes()


def image_to_base64_jpg(img: np.ndarray, max_side: int = 360) -> str:
    try:
        return base64.b64encode(image_to_jpg_bytes(img, max_side=max_side, quality=85)).decode("utf-8")
    except Exception:
        return ""


def resize_keep_ratio(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return img
    scale = min(max_w / w, max_h / h)
    if scale >= 1:
        return img.copy()
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def segment_stone(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
    img = bgr.copy()
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = hsv[:, :, 1]
    _, mask_s = cv2.threshold(s, 25, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(gray, 40, 120)
    mask = cv2.bitwise_or(mask_s, edges)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > int(0.02 * h * w):
            areas.append(area)
    areas.sort(reverse=True)
    if not areas:
        return img, mask, {
            "large_component_count": 0,
            "largest_area_ratio": 0.0,
            "second_area_ratio": 0.0,
            "stone_area_ratio": 0.0,
        }
    best_idx = 1
    best_area = 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_idx = i
    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    ww = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    hh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    pad = 10
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + ww + pad)
    y2 = min(h, y + hh + pad)
    crop = img[y1:y2, x1:x2]
    crop = crop if crop.size > 0 else img
    largest = areas[0]
    second = areas[1] if len(areas) >= 2 else 0
    metrics = {
        "large_component_count": len(areas),
        "largest_area_ratio": largest / float(h * w),
        "second_area_ratio": second / float(max(largest, 1)),
        "stone_area_ratio": sum(areas) / float(h * w),
    }
    return crop, mask, metrics


def calc_color_feature(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [24], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [24], [0, 256]).flatten()
    return l2_normalize(np.concatenate([hist_h, hist_s, hist_v]))


def calc_lbp_feature(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    center = gray[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        gray[:-2, :-2], gray[:-2, 1:-1], gray[:-2, 2:], gray[1:-1, 2:],
        gray[2:, 2:], gray[2:, 1:-1], gray[2:, :-2], gray[1:-1, :-2]
    ]
    for i, n in enumerate(neighbors):
        lbp |= ((n >= center).astype(np.uint8) << i)
    hist = cv2.calcHist([lbp], [0], None, [64], [0, 256]).flatten().astype(np.float32)
    return l2_normalize(hist)


def calc_edge_feature(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = 18
    hist = np.zeros(bins, dtype=np.float32)
    idx = np.floor(ang / (360.0 / bins)).astype(np.int32) % bins
    for b in range(bins):
        hist[b] = mag[idx == b].sum()
    return l2_normalize(hist)


def calc_shape_feature(bgr: np.ndarray) -> np.ndarray:
    import math

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(th > 0) > 0.6:
        th = cv2.bitwise_not(th)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(10, dtype=np.float32)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    rect_area = max(w * h, 1)
    hull = cv2.convexHull(c)
    hull_area = max(cv2.contourArea(hull), 1.0)
    aspect = w / max(h, 1)
    extent = area / rect_area
    solidity = area / hull_area
    circularity = 4 * math.pi * area / max(peri * peri, 1.0)
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = np.sign(hu) * np.log1p(np.abs(hu))
    feat = np.array([
        area / (gray.shape[0] * gray.shape[1]),
        peri / max(2 * (gray.shape[0] + gray.shape[1]), 1),
        aspect, extent, solidity, circularity, *hu[:4]
    ], dtype=np.float32)
    return l2_normalize(feat)


def analyze_quality_and_feature(bgr: np.ndarray) -> Dict:
    proc, mask, seg = segment_stone(bgr)
    proc = resize_keep_ratio(proc, 512, 512)
    gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    feat = np.concatenate([
        0.38 * calc_color_feature(proc),
        0.28 * calc_lbp_feature(proc),
        0.20 * calc_edge_feature(proc),
        0.14 * calc_shape_feature(proc),
    ]).astype(np.float32)
    reasons = []
    if blur_score < PHOTO_BLUR_MIN:
        reasons.append("图片过糊")
    if brightness < PHOTO_BRIGHT_MIN:
        reasons.append("图片过暗")
    if brightness > PHOTO_BRIGHT_MAX:
        reasons.append("图片过亮")
    if seg["stone_area_ratio"] < STONE_AREA_MIN_RATIO:
        reasons.append("石头占画面过小")
    return {
        "feature": l2_normalize(feat),
        "proc": proc,
        "blur_score": blur_score,
        "brightness": brightness,
        "seg": seg,
        "photo_bad_reasons": reasons,
    }


def list_images_in_dir(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def get_source_image_sets(source_name: str) -> Tuple[List[Path], List[Path], str]:
    """只读取当前料源地自己的 source_positive 和 _NEGATIVE。"""
    current_dir = DATASET_ROOT / source_name
    pos_manual = list_images_in_dir(current_dir / "source_positive")
    neg_manual = list_images_in_dir(current_dir / "_NEGATIVE")
    if pos_manual and neg_manual:
        return pos_manual, neg_manual, "正负样本"
    return pos_manual, neg_manual, "未准备好"


def archive_prediction(source_name: str, filename: str, original_data: bytes, result: Dict) -> None:
    now = datetime.now()
    record_dir = ARCHIVE_ROOT / now.strftime("%Y-%m-%d") / source_name / now.strftime("%H%M%S_%f")
    record_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(filename or "").suffix.lower()
    if suffix not in IMAGE_EXTS:
        suffix = ".jpg"

    original_path = record_dir / f"拍摄原图{suffix}"
    original_path.write_bytes(original_data)

    processed_path = record_dir / "识别处理图.jpg"
    processed_path.write_bytes(image_to_jpg_bytes(result["proc"], max_side=1600, quality=92))

    archive_payload = {
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "source_name": source_name,
        "original_name": filename or "",
        "decision": result["decision"],
        "final_label": result["final_label"],
        "reasons": result["reasons"],
        "pos_score": result["pos_score"],
        "neg_score": result["neg_score"],
        "gap": result["gap"],
        "confidence": result["confidence"],
        "blur_score": result["blur_score"],
        "brightness": result["brightness"],
        "original_image": str(original_path.relative_to(BASE_DIR)),
        "processed_image": str(processed_path.relative_to(BASE_DIR)),
    }
    (record_dir / "识别结果.json").write_text(
        json.dumps(archive_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )



class BinaryIndex:
    def __init__(self):
        self.positive: List[Dict] = []
        self.negative: List[Dict] = []
        self.mode: str = ""

    def build_for_source(self, source_name: str):
        pos_paths, neg_paths, mode = get_source_image_sets(source_name)
        if not pos_paths:
            raise ValueError(
                f"{source_name} 没有可用正样本。\n"
                f"请把正样本放到 dataset_multi/{source_name}/source_positive"
            )
        if not neg_paths:
            raise ValueError(
                f"{source_name} 没有可用负样本。\n"
                f"请把负样本放到 dataset_multi/{source_name}/_NEGATIVE"
            )

        self.positive = []
        self.negative = []
        self.mode = mode
        for paths, target in [(pos_paths, self.positive), (neg_paths, self.negative)]:
            for p in paths:
                ana = analyze_quality_and_feature(read_image(p))
                target.append({
                    "path": str(p.relative_to(BASE_DIR)),
                    "feature": ana["feature"],
                    "thumb_b64": image_to_base64_jpg(ana["proc"], max_side=220),
                })

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"positive": self.positive, "negative": self.negative, "mode": self.mode}, f)

    def load(self, path: Path):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.positive = payload["positive"]
        self.negative = payload["negative"]
        self.mode = payload.get("mode", "")

    def _top_mean(self, feat: np.ndarray, items: List[Dict], k: int = 5) -> Tuple[float, List[Tuple[float, Dict]]]:
        sims = []
        for it in items:
            sims.append((cosine_similarity(feat, it["feature"]), it))
        sims.sort(reverse=True, key=lambda x: x[0])
        top = sims[:min(k, len(sims))]
        score = float(np.mean([s for s, _ in top])) if top else 0.0
        return score, top

    def predict(self, bgr: np.ndarray, source_cfg: Dict) -> Dict:
        ana = analyze_quality_and_feature(bgr)
        feat = ana["feature"]
        pos_score, pos_top = self._top_mean(feat, self.positive, k=5)
        neg_score, neg_top = self._top_mean(feat, self.negative, k=5)
        gap = pos_score - neg_score
        unknown_pos_threshold = float(source_cfg.get("unknown_pos_threshold", 0.75))
        gap_threshold = float(source_cfg.get("gap_threshold", 0.0086))

        if ana["photo_bad_reasons"]:
            decision = "photo_bad"
            final_label = "拍摄不合格"
            reasons = ana["photo_bad_reasons"]
        elif pos_score < unknown_pos_threshold:
            decision = "unknown"
            final_label = "未知类型"
            reasons = [f"正样本分 {pos_score:.4f} < {unknown_pos_threshold:.4f}，归为未知类型"]
        elif gap >= gap_threshold:
            decision = "positive"
            final_label = "来自料源地"
            reasons = [f"安全差 {gap:.4f} >= {gap_threshold:.4f}"]
        else:
            decision = "negative"
            final_label = "不来自料源地"
            reasons = [f"安全差 {gap:.4f} < {gap_threshold:.4f}"]

        confidence = max(0.0, min(1.0, 0.55 * pos_score + 0.25 * max(gap, 0.0) + 0.20 * (1.0 - max(neg_score - pos_score, 0.0))))
        return {
            "decision": decision,
            "final_label": final_label,
            "reasons": reasons,
            "pos_score": pos_score,
            "neg_score": neg_score,
            "gap": gap,
            "confidence": confidence,
            "proc": ana["proc"],
            "blur_score": ana["blur_score"],
            "brightness": ana["brightness"],
            "pos_top": pos_top,
            "neg_top": neg_top,
        }


INDEX_CACHE: Dict[str, BinaryIndex] = {}
ensure_project_layout()

app = FastAPI(title=APP_TITLE)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def get_index(source_name: str) -> BinaryIndex:
    if source_name not in INDEX_CACHE:
        INDEX_CACHE[source_name] = BinaryIndex()
    return INDEX_CACHE[source_name]


def source_status(source_name: str) -> Dict:
    cfg = get_source_cfg(source_name)
    pos_imgs, neg_imgs, mode = get_source_image_sets(source_name)
    return {
        "source_name": source_name,
        "gap_threshold": cfg.get("gap_threshold", 0.0086),
        "unknown_pos_threshold": cfg.get("unknown_pos_threshold", 0.75),
        "index_ready": index_file_for(source_name).exists(),
        "positive_count": len(pos_imgs),
        "negative_count": len(neg_imgs),
        "mode": mode,
    }


def render_home_html() -> str:
    source_names = get_source_names()
    first_source = source_names[0] if source_names else ""
    config_map = {name: source_status(name) for name in source_names}
    options_html = "".join([f'<option value="{name}">{name}</option>' for name in source_names])
    return f"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
  <title>{APP_TITLE}</title>
  <style>
    :root {{ --bg:#f6f8fb; --card:#ffffff; --line:#dbe3ee; --text:#1f2937; --muted:#6b7280; --primary:#2563eb; --ok:#0f766e; --warn:#b45309; --bad:#b91c1c; --mid:#6d28d9; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }}
    .wrap {{ max-width:1040px; margin:0 auto; padding:16px; }}
    .card {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px; box-shadow:0 6px 20px rgba(0,0,0,.04); margin-bottom:16px; }}
    h1 {{ font-size:24px; margin:0 0 8px; }}
    h3 {{ margin:0 0 10px; }}
    p {{ margin:6px 0; color:var(--muted); line-height:1.6; }}
    .row {{ display:flex; gap:12px; flex-wrap:wrap; align-items:center; }}
    .btn {{ border:0; border-radius:12px; padding:12px 16px; background:var(--primary); color:#fff; font-weight:600; cursor:pointer; }}
    .btn.secondary {{ background:#eef2ff; color:#1d4ed8; }}
    .status {{ font-size:14px; color:var(--muted); margin-top:10px; white-space:pre-wrap; }}
    input[type=file], select {{ padding:10px 12px; border:1px solid var(--line); border-radius:12px; background:#fafcff; min-width:180px; height:48px; }}
    .result-big {{ font-size:22px; font-weight:700; margin-bottom:8px; }}
    .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; background:#ecfeff; color:var(--ok); font-size:13px; margin-right:8px; margin-bottom:8px; }}
    .badge.warn {{ background:#fff7ed; color:var(--warn); }} .badge.bad {{ background:#fef2f2; color:var(--bad); }} .badge.mid {{ background:#f5f3ff; color:#6d28d9; }}
    .imgbox img {{ max-width:100%; border-radius:12px; border:1px solid var(--line); }}
    .match {{ display:grid; grid-template-columns:96px 1fr; gap:12px; padding:10px 0; border-top:1px solid #eef2f7; }}
    .match:first-child {{ border-top:0; }} .thumb {{ width:96px; height:96px; object-fit:cover; }}
    .muted {{ color:var(--muted); word-break:break-all; }} .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
    ul {{ margin:8px 0 0 20px; color:var(--text); }} .inline-help {{ font-size:13px; color:#64748b; }}
    @media (max-width: 800px) {{ .grid2 {{ grid-template-columns:1fr; }} h1 {{ font-size:20px; }} .row {{ align-items:flex-start; }} }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>{APP_TITLE}</h1>

  <div class="card">
    <h3>选择料源地</h3>
    <div class="row">
      <select id="sourceSelect">{options_html}</select>
      <button class="btn secondary" onclick="checkStatus()">检查状态</button>
      <button class="btn secondary" onclick="buildCurrent()">构建当前料源索引</button>
    </div>
    <div class="inline-help" id="sourceHelp"></div>
    <div id="status" class="status">等待操作</div>
  </div>

  <div class="card">
    <h3>拍照 / 上传图片</h3>
    <div class="row">
      <input id="fileInput" type="file" accept="image/*" capture="environment">
      <button class="btn" onclick="predict()">开始识别</button>
    </div>
  </div>

  <div id="resultCard" class="card" style="display:none">
    <div class="grid2">
      <div>
        <div class="result-big" id="predText"></div>
        <div id="badges"></div>
        <h4>判定原因</h4>
        <ul id="reasonList"></ul>
        <h4>查询图（预处理后）</h4>
        <div class="imgbox"><img id="queryImg" alt="query"></div>
      </div>
      <div>
        <h4>最相似正样本</h4>
        <div id="posMatches"></div>
        <h4 style="margin-top:14px">最相似负样本</h4>
        <div id="negMatches"></div>
      </div>
    </div>
  </div>
</div>

<script>
const sourceInfoMap = {json.dumps(config_map, ensure_ascii=False)};
function badgeClass(decision) {{
  if(decision === 'positive') return 'badge';
  if(decision === 'unknown') return 'badge mid';
  if(decision === 'photo_bad') return 'badge bad';
  return 'badge bad';
}}
function selectedSource() {{ return document.getElementById('sourceSelect').value; }}
function updateSourceHelp() {{
  const s = sourceInfoMap[selectedSource()];
  const el = document.getElementById('sourceHelp');
  if (!s) {{ el.textContent = '未找到当前料源地配置'; return; }}
  el.textContent = `当前：${{s.source_name}}｜模式：${{s.mode}}｜正样本 ${{s.positive_count}}｜负样本 ${{s.negative_count}}｜未知阈值 ${{Number(s.unknown_pos_threshold).toFixed(4)}}｜安全差阈值 ${{Number(s.gap_threshold).toFixed(4)}}`;
}}
async function refreshCurrentStatus(showMessage=false) {{
  const source_name = selectedSource();
  const r = await fetch(`/api/status?source_name=${{encodeURIComponent(source_name)}}`);
  const data = await r.json();
  if(!r.ok) throw new Error(data.detail || '加载状态失败');
  sourceInfoMap[source_name] = data;
  updateSourceHelp();
  if (showMessage) document.getElementById('status').textContent = '状态已刷新';
}}
async function checkStatus() {{
  const status = document.getElementById('status');
  const source_name = selectedSource();
  status.textContent = `正在检查 ${{source_name}} 状态...`;
  try {{
    await refreshCurrentStatus(false);
    const s = sourceInfoMap[source_name];
    status.textContent = `${{s.source_name}}\n模式：${{s.mode}}\n正样本：${{s.positive_count}}\n负样本：${{s.negative_count}}\n索引：${{s.index_ready ? '已构建' : '未构建'}}`;
  }} catch(err) {{
    status.textContent = '状态检查失败：' + err.message;
  }}
}}
async function buildCurrent() {{
  const status = document.getElementById('status');
  const source_name = selectedSource();
  status.textContent = `正在构建 ${{source_name}} 索引，请稍候...`;
  try {{
    const r = await fetch('/api/build_index', {{
      method:'POST',
      headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{source_name}})
    }});
    const data = await r.json();
    if(!r.ok) throw new Error(data.detail || '构建失败');
    sourceInfoMap[source_name] = data.status;
    updateSourceHelp();
    status.textContent = `${{data.source_name}} 构建完成：正样本 ${{data.positive_count}} 张，负样本 ${{data.negative_count}} 张`;
  }} catch(err) {{
    status.textContent = '构建失败：' + err.message;
  }}
}}
async function predict() {{
  const fileInput = document.getElementById('fileInput');
  const status = document.getElementById('status');
  const source_name = selectedSource();
  if(!fileInput.files || !fileInput.files.length) {{
    status.textContent = '请先选择或拍摄一张图片';
    return;
  }}
  status.textContent = `正在用 ${{source_name}} 识别，请稍候...`;
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  formData.append('source_name', source_name);
  try {{
    const r = await fetch('/api/predict', {{method:'POST', body:formData}});
    const data = await r.json();
    if(!r.ok) throw new Error(data.detail || '识别失败');
    document.getElementById('resultCard').style.display = 'block';
    document.getElementById('predText').textContent = `识别结果：${{data.final_label}}（${{data.source_name}}）`;
    document.getElementById('queryImg').src = 'data:image/jpeg;base64,' + data.query_b64;

    const badges = document.getElementById('badges');
    badges.innerHTML = '';
    const tags = [
      {{cls: badgeClass(data.decision), text: data.final_label}},
      {{cls: 'badge', text: '料源地：' + data.source_name}},
      {{cls: 'badge', text: '正样本分：' + Number(data.pos_score).toFixed(4)}},
      {{cls: 'badge warn', text: '负样本分：' + Number(data.neg_score).toFixed(4)}},
      {{cls: 'badge warn', text: '安全差：' + Number(data.gap).toFixed(4)}},
      {{cls: 'badge', text: '清晰度：' + Number(data.blur_score).toFixed(1)}},
      {{cls: 'badge', text: '亮度：' + Number(data.brightness).toFixed(1)}},
    ];
    tags.forEach(t => {{ const s = document.createElement('span'); s.className = t.cls; s.textContent = t.text; badges.appendChild(s); }});

    const reasonList = document.getElementById('reasonList');
    reasonList.innerHTML = '';
    data.reasons.forEach((x) => {{ const li = document.createElement('li'); li.textContent = x; reasonList.appendChild(li); }});

    function renderMatches(elId, items) {{
      const box = document.getElementById(elId);
      box.innerHTML = '';
      items.forEach((item, idx) => {{
        const div = document.createElement('div');
        div.className = 'match';
        div.innerHTML = `<img class="thumb" src="data:image/jpeg;base64,${{item.thumb_b64}}" alt="thumb"><div><div><strong>${{idx + 1}}. 分数：${{Number(item.score).toFixed(4)}}</strong></div><div class="muted">${{item.path}}</div></div>`;
        box.appendChild(div);
      }});
    }}
    renderMatches('posMatches', data.pos_top);
    renderMatches('negMatches', data.neg_top);
    status.textContent = `${{data.source_name}} 识别完成，结果已显示`;
  }} catch(err) {{
    status.textContent = '识别失败：' + err.message;
  }}
}}

document.getElementById('sourceSelect').addEventListener('change', updateSourceHelp);
updateSourceHelp();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(render_home_html())


@app.get("/health")
def health():
    return {"ok": True, "app": APP_TITLE}


@app.get("/api/status")
def api_status(source_name: str):
    try:
        return source_status(source_name)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/build_index")
async def build_index(payload: Dict = Body(...)):
    try:
        source_name = payload.get("source_name")
        if not source_name:
            raise HTTPException(status_code=400, detail="缺少 source_name")
        cfg = get_source_cfg(source_name)
        idx = get_index(source_name)
        idx.build_for_source(source_name)
        idx.save(index_file_for(source_name))
        return {
            "ok": True,
            "source_name": source_name,
            "positive_count": len(idx.positive),
            "negative_count": len(idx.negative),
            "gap_threshold": cfg.get("gap_threshold", 0.0086),
            "unknown_pos_threshold": cfg.get("unknown_pos_threshold", 0.75),
            "status": source_status(source_name),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), source_name: str = Form(...)):
    try:
        source_cfg = get_source_cfg(source_name)
        idx = get_index(source_name)
        idx_file = index_file_for(source_name)
        if not idx.positive or not idx.negative:
            if idx_file.exists():
                idx.load(idx_file)
            else:
                raise HTTPException(status_code=400, detail=f"{source_name} 请先构建索引")
        data = await file.read()
        bgr = imdecode_bytes(data)
        result = idx.predict(bgr, source_cfg)
        try:
            archive_prediction(source_name, file.filename or "", data, result)
        except Exception as archive_exc:
            print(f"[archive] save failed: {archive_exc}")
        return JSONResponse({
            "source_name": source_name,
            "decision": result["decision"],
            "final_label": result["final_label"],
            "reasons": result["reasons"],
            "pos_score": result["pos_score"],
            "neg_score": result["neg_score"],
            "gap": result["gap"],
            "confidence": result["confidence"],
            "gap_threshold": source_cfg.get("gap_threshold", 0.0086),
            "unknown_pos_threshold": source_cfg.get("unknown_pos_threshold", 0.75),
            "blur_score": result["blur_score"],
            "brightness": result["brightness"],
            "query_b64": image_to_base64_jpg(result["proc"], max_side=360),
            "pos_top": [{"score": s, "path": it["path"], "thumb_b64": it["thumb_b64"]} for s, it in result["pos_top"]],
            "neg_top": [{"score": s, "path": it["path"], "thumb_b64": it["thumb_b64"]} for s, it in result["neg_top"]],
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
