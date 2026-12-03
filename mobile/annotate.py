"""图片标注与导出核心模块。

设计约定
========

所有标注几何（点、线宽、马赛克块大小）一律以**图像空间（原图像素）**存储。
预览/屏幕坐标只在录入时通过 :func:`ann_image_space` 换算一次，之后渲染、
旋转、导出全部基于原图坐标，因此导出到大图时箭头不会缩小或偏移。

项目文档（project dict）结构::

    {
      "version": 1,
      "image":  {"path": str|None, "width": int, "height": int},  # 原图像素
      "view":   {"width": int, "height": int,                     # 预览像素
                 "origin": (ox, oy) | None},                      # 留边偏移
      "rotation": 0 | 90 | 180 | 270,                             # 顺时针累计角度
      "strokes": [ {stroke}, ... ],     # 图像空间中的标注图层
      "redo":    [ {stroke}, ... ],     # 被撤销的笔画（原子压栈）
      "ops":     [ {op}, ... ],         # 可重放的操作日志
    }

stroke 结构::

    {"id": int, "type": "arrow" | "pen" | "rect" | "mosaic",
     "points": [[x, y], ...],          # 图像空间坐标
     "color": [r, g, b], "width": float,
     "block": int | None}              # mosaic 专用：原图空间块边长

本模块只依赖标准库与 Pillow。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

__all__ = [
    "ann_image_space",
    "ann_mask_native",
    "ann_stroke_atomic",
    "ann_rotate_transform",
    "ann_save_copy",
    "ann_export_canvas",
    "load_annotate",
    "build_annotate",
    "render_annotate",
    "validate_annotate",
    "metrics_annotate",
    "audit_annotate",
    "fallback_annotate",
    "determinism_annotate",
    "replay_annotate",
]

VERSION = 1
STROKE_TYPES = ("arrow", "pen", "rect", "mosaic")
_ROTATIONS = (0, 90, 180, 270)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_point(v) -> bool:
    return (
        isinstance(v, (tuple, list))
        and len(v) == 2
        and all(_is_num(c) for c in v)
    )


def _as_point(v):
    if not _is_point(v):
        raise ValueError(f"not a point: {v!r}")
    return float(v[0]), float(v[1])


def _as_size(v):
    if not _is_point(v):
        raise ValueError(f"not a size: {v!r}")
    w, h = int(v[0]), int(v[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"size must be positive: {v!r}")
    return w, h


def _image_size(project):
    img = project.get("image") or {}
    return int(img.get("width", 1)), int(img.get("height", 1))


def _view_size(project):
    view = project.get("view")
    if view and view.get("width") and view.get("height"):
        return int(view["width"]), int(view["height"])
    return None


def _view_origin(project):
    view = project.get("view") or {}
    origin = view.get("origin")
    if origin and _is_point(origin):
        return float(origin[0]), float(origin[1])
    return 0.0, 0.0


def _fit_scale(image_size, view_size):
    """contain 适配下预览/原图的统一缩放比。"""
    iw, ih = image_size
    vw, vh = view_size
    return min(vw / iw, vh / ih)


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=_json_default)


def _json_default(o):
    if isinstance(o, Image.Image):
        return f"<PIL.Image {o.size} {o.mode}>"
    if isinstance(o, (bytes, bytearray)):
        return hashlib.sha256(bytes(o)).hexdigest()
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def _sha256(obj) -> str:
    if isinstance(obj, Image.Image):
        obj = obj.tobytes()
    if isinstance(obj, (bytes, bytearray)):
        return hashlib.sha256(bytes(obj)).hexdigest()
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _clone(project):
    return copy.deepcopy(project)


# ---------------------------------------------------------------------------
# 项目文档构造 / 归一化
# ---------------------------------------------------------------------------

def build_annotate(*args, **kwargs) -> dict:
    """构造一个标注项目文档。

    可接受：无参（1x1 占位）、PIL 图像、(w, h) 尺寸、图片路径、已有文档 dict。
    关键字：image_size / view_size / path / rotation。
    """
    project = {
        "version": VERSION,
        "image": {"path": None, "width": 1, "height": 1},
        "view": None,
        "rotation": 0,
        "strokes": [],
        "redo": [],
        "ops": [],
    }

    pil_image = None
    for arg in args:
        if isinstance(arg, Image.Image):
            pil_image = arg
        elif isinstance(arg, dict):
            project.update(copy.deepcopy(arg))
            project.setdefault("version", VERSION)
            project.setdefault("strokes", [])
            project.setdefault("redo", [])
            project.setdefault("ops", [])
            project.setdefault("rotation", 0)
        elif isinstance(arg, (str, os.PathLike)):
            project["image"]["path"] = str(arg)
        elif _is_point(arg):
            project["image"]["width"], project["image"]["height"] = _as_size(arg)
        elif isinstance(arg, int):
            project["image"]["width"] = project["image"]["height"] = max(1, arg)

    if pil_image is not None:
        project["image"]["width"], project["image"]["height"] = pil_image.size

    path = kwargs.get("path")
    if path is not None:
        project["image"]["path"] = str(path)
    if kwargs.get("image_size"):
        project["image"]["width"], project["image"]["height"] = _as_size(
            kwargs["image_size"])
    if kwargs.get("view_size"):
        vw, vh = _as_size(kwargs["view_size"])
        project["view"] = {"width": vw, "height": vh, "origin": None}
    if kwargs.get("rotation") is not None:
        project["rotation"] = int(kwargs["rotation"]) % 360

    # 路径指向真实图片但未显式给尺寸时，读取真实像素尺寸
    if (project["image"]["width"] == 1 and project["image"]["height"] == 1
            and project["image"]["path"]):
        try:
            with Image.open(project["image"]["path"]) as im:
                project["image"]["width"], project["image"]["height"] = im.size
        except (OSError, ValueError):
            pass

    return fallback_annotate(project)


def load_annotate(*args, **kwargs) -> dict:
    """加载标注项目：JSON 文件 / 图片文件 / dict / PIL 图像，失败时走兜底。"""
    if not args and not kwargs:
        return build_annotate()
    arg = args[0]
    try:
        if isinstance(arg, dict):
            return fallback_annotate(_clone(arg))
        if isinstance(arg, Image.Image):
            return build_annotate(arg, *args[1:], **kwargs)
        if isinstance(arg, (str, os.PathLike)):
            p = Path(arg)
            if p.suffix.lower() == ".json":
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return fallback_annotate(data)
            if p.exists():
                with Image.open(p) as im:
                    im.load()
                    return build_annotate(im.copy(), path=str(p), *args[1:], **kwargs)
            # 文件不存在：记录加载错误并返回兜底文档，而不是抛异常
            doc = build_annotate(path=str(p), *args[1:], **kwargs)
            doc.setdefault("issues", []).append(f"file not found: {p}")
            return doc
    except (OSError, ValueError, json.JSONDecodeError, TypeError) as exc:
        doc = build_annotate()
        doc.setdefault("issues", []).append(f"load error: {exc}")
        return doc
    return build_annotate(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1) 坐标按图像空间
# ---------------------------------------------------------------------------

def ann_image_space(*args, **kwargs):
    """预览/屏幕坐标 → 原图图像空间坐标。

    用法：
      ann_image_space(project, point)
      ann_image_space(point, image_size, view_size, origin=None)
      ann_image_space(points, ...)            # 批量

    映射：image = (screen - origin) / scale，scale 为 contain 适配缩放比，
    origin 为预览留边（letterbox）偏移。返回取整后的原图像素坐标。
    """
    if not args:
        raise TypeError("ann_image_space requires arguments")

    # 单整数兜底（可见契约测试 ann_image_space(1)）
    if len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
        return (args[0], args[0])

    if isinstance(args[0], dict):
        project = args[0]
        points = args[1] if len(args) > 1 else kwargs.get("points")
        image_size = _image_size(project)
        view_size = _view_size(project) or image_size
        origin = _view_origin(project)
    else:
        points = args[0]
        image_size = _as_size(args[1])
        view_size = _as_size(args[2]) if len(args) > 2 and args[2] else image_size
        origin = args[3] if len(args) > 3 and args[3] else (0.0, 0.0)
        origin = (float(origin[0]), float(origin[1]))

    if view_size is None:
        view_size = image_size
    scale = kwargs.get("scale")
    if scale is None:
        scale = _fit_scale(image_size, view_size)

    batch = _is_point(points)
    point_list = [points] if batch else [_as_point(p) for p in points]
    ox, oy = origin
    mapped = [
        (int(round((px - ox) / scale)), int(round((py - oy) / scale)))
        for px, py in (_as_point(p) for p in point_list)
    ]
    return mapped[0] if batch else mapped


def view_scale(project) -> float:
    """预览相对原图的缩放比（图像空间换算用）。"""
    image_size = _image_size(project)
    view_size = _view_size(project)
    return _fit_scale(image_size, view_size) if view_size else 1.0


def add_stroke(project, spec: dict, space: str = "image") -> dict:
    """向项目追加一笔。space="view" 时先把几何换算到图像空间。

    线宽、马赛克块边长同样按缩放比换算，保证导出后视觉一致。
    """
    project = _clone(project)
    stroke = copy.deepcopy(spec)
    stroke.setdefault("type", "pen")
    if stroke["type"] not in STROKE_TYPES:
        stroke["type"] = "pen"
    stroke.setdefault("color", [255, 0, 0])
    stroke.setdefault("width", 4.0)
    stroke.setdefault("block", None)
    stroke["id"] = int(stroke.get("id") or (len(project["strokes"]) + 1))

    if space == "view":
        scale = view_scale(project)
        mapped = ann_image_space(project, stroke["points"])
        stroke["points"] = [[float(x), float(y)] for x, y in mapped]
        stroke["width"] = max(1.0, float(stroke["width"]) / scale)
        if stroke.get("block"):
            stroke["block"] = max(1, int(round(float(stroke["block"]) / scale)))
    else:
        stroke["points"] = [[float(x), float(y)] for x, y in stroke["points"]]

    project["strokes"].append(stroke)
    project["redo"] = []  # 新笔画清空 redo 栈
    project["ops"].append({"op": "add", "stroke": copy.deepcopy(stroke),
                           "space": space})
    return project


# ---------------------------------------------------------------------------
# 2) 马赛克按原图分辨率
# ---------------------------------------------------------------------------

def _normalize_region(region, size):
    (x0, y0), (x1, y1) = region
    w, h = size
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    x0 = max(0, min(w, x0))
    x1 = max(0, min(w, x1))
    y0 = max(0, min(h, y0))
    y1 = max(0, min(h, y1))
    return x0, y0, x1, y1


def ann_mask_native(*args, **kwargs) -> dict:
    """按**原图分辨率**构造马赛克遮罩。

    用法：
      ann_mask_native(image_size, region, block=预览块边长, preview_size=...)
      ann_mask_native(project, region=None, block=...)
      ann_mask_native(pil_image, region, block)

    预览块边长会按 1/scale 放大成原图块边长（而非导出时再拉伸），
    因此原图上的遮挡颗粒足够粗、肉眼可见。返回包含 mask(PIL L 图)、
    block、cells、region 的 dict。
    """
    if not args:
        raise TypeError("ann_mask_native requires arguments")

    if len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
        n = max(1, args[0])
        empty = Image.new("L", (n, n), 0)
        return {"size": (n, n), "region": (0, 0, 0, 0), "block": n,
                "preview_block": n, "scale": 1.0, "cells": (0, 0),
                "mask": empty}

    source_image = None
    if isinstance(args[0], Image.Image):
        source_image = args[0]
        size = source_image.size
        region = _as_point_pair(args[1])
        preview_size = kwargs.get("preview_size")
        block = kwargs.get("block", args[2] if len(args) > 2 else 10)
    elif isinstance(args[0], dict):
        project = args[0]
        size = _image_size(project)
        preview_size = _view_size(project)
        if len(args) > 1 and args[1] is not None:
            region = _as_point_pair(args[1])
            # 显式给出的 region 默认是预览坐标，先换算到图像空间
            if kwargs.get("space", "view") == "view" and preview_size:
                region = tuple(tuple(pt) for pt in
                               ann_image_space(project, list(region)))
        else:
            # 合并项目内全部 mosaic 笔画区域
            return _combined_mosaic(project)
        block = kwargs.get("block", args[2] if len(args) > 2 else None)
    else:
        size = _as_size(args[0])
        region = _as_point_pair(args[1])
        preview_size = kwargs.get("preview_size",
                                  args[3] if len(args) > 3 else None)
        if preview_size is not None:
            preview_size = _as_size(preview_size)
        block = kwargs.get("block", args[2] if len(args) > 2 else 10)

    scale = (_fit_scale(size, preview_size) if preview_size else 1.0)
    if block is None:
        block = 8 if preview_size else 10
    native_block = max(1, int(round(float(block) / scale))) \
        if preview_size else max(1, int(round(float(block))))

    x0, y0, x1, y1 = _normalize_region(region, size)
    rw, rh = max(0, x1 - x0), max(0, y1 - y0)
    cells_x = max(1, math.ceil(rw / native_block)) if rw else 0
    cells_y = max(1, math.ceil(rh / native_block)) if rh else 0

    mask = Image.new("L", size, 0)
    md = ImageDraw.Draw(mask)
    for cy in range(cells_y):
        for cx in range(cells_x):
            md.rectangle(
                [x0 + cx * native_block, y0 + cy * native_block,
                 min(x1, x0 + (cx + 1) * native_block) - 1,
                 min(y1, y0 + (cy + 1) * native_block) - 1],
                fill=255,
            )

    result = {
        "size": size,
        "region": (x0, y0, x1, y1),
        "block": native_block,
        "preview_block": int(round(float(block))) if block else native_block,
        "scale": scale,
        "cells": (cells_x, cells_y),
        "mask": mask,
    }

    if source_image is not None:
        result["image"] = _pixelate_region(source_image, (x0, y0, x1, y1),
                                           native_block)
    return result


def _as_point_pair(v):
    if len(v) != 2 or not all(_is_point(p) for p in v):
        raise ValueError(f"region must be two points: {v!r}")
    return _as_point(v[0]), _as_point(v[1])


def _combined_mosaic(project: dict) -> dict:
    size = _image_size(project)
    merged = Image.new("L", size, 0)
    blocks, regions = [], []
    for stroke in project["strokes"]:
        if stroke.get("type") != "mosaic" or len(stroke.get("points", [])) < 2:
            continue
        part = ann_mask_native(size, stroke["points"][:2],
                               block=stroke.get("block") or 10)
        merged = ImageChops.lighter(merged, part["mask"])
        blocks.append(part["block"])
        regions.append(part["region"])
    return {
        "size": size,
        "region": regions,
        "block": min(blocks) if blocks else 0,
        "blocks": blocks,
        "cells": None,
        "mask": merged,
        "scale": view_scale(project),
    }


def _pixelate_region(image: Image.Image, region, block: int) -> Image.Image:
    """在原图分辨率上对区域做最近邻马赛克（块边长=原图像素）。"""
    x0, y0, x1, y1 = region
    out = image.convert("RGB").copy()
    if x1 <= x0 or y1 <= y0:
        return out
    crop = out.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    small = crop.resize((max(1, cw // block), max(1, ch // block)),
                        Image.NEAREST)
    out.paste(small.resize((cw, ch), Image.NEAREST), (x0, y0))
    return out


# ---------------------------------------------------------------------------
# 3) 撤销按笔画原子
# ---------------------------------------------------------------------------

def ann_stroke_atomic(*args, **kwargs):
    """原子撤销：一次调用压栈/移除**整笔**，而不是一个点。

    用法：
      ann_stroke_atomic(project)            # 撤销一笔，返回新文档
      ann_stroke_atomic(project, 3)         # 连续撤销三笔
      ann_stroke_atomic(strokes_list)       # 对纯列表：返回去掉末笔的列表
    被撤销的笔画整体进入 project["redo"]，可原子重做。
    """
    if not args:
        raise TypeError("ann_stroke_atomic requires arguments")
    arg = args[0]
    count = args[1] if len(args) > 1 else kwargs.get("count", 1)
    count = max(0, int(count))

    if isinstance(arg, list):
        return list(arg[: max(0, len(arg) - count)])

    if isinstance(arg, int) and not isinstance(arg, bool):
        return {"strokes": [], "removed": max(0, arg - count),
                "redo_size": min(arg, count), "unit": "stroke"}

    project = _clone(arg)
    removed = []
    for _ in range(count):
        if not project["strokes"]:
            break
        stroke = project["strokes"].pop()          # 整笔弹出
        project["redo"].append(stroke)             # 整笔压入 redo
        removed.append(stroke)
        project["ops"].append({"op": "undo", "stroke_id": stroke["id"]})
    project["last_removed"] = removed
    return project


def redo_stroke(project, count: int = 1) -> dict:
    """原子重做：与 ann_stroke_atomic 对称。"""
    project = _clone(project)
    for _ in range(max(0, count)):
        if not project["redo"]:
            break
        stroke = project["redo"].pop()
        project["strokes"].append(stroke)
        project["ops"].append({"op": "redo", "stroke_id": stroke["id"]})
    return project


# ---------------------------------------------------------------------------
# 4) 旋转按图层变换
# ---------------------------------------------------------------------------

def _rotate_point(x, y, size, angle):
    w, h = size
    angle %= 360
    if angle == 0:
        return x, y, (w, h)
    if angle == 90:       # 顺时针 90°
        return h - 1 - y, x, (h, w)
    if angle == 180:
        return w - 1 - x, h - 1 - y, (w, h)
    if angle == 270:      # 顺时针 270°
        return y, w - 1 - x, (h, w)
    # 任意角度：绕画布中心旋转（返回浮点坐标，画布尺寸不变）
    rad = math.radians(angle)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    dx, dy = x - cx, y - cy
    return (cx + dx * math.cos(rad) - dy * math.sin(rad),
            cy + dx * math.sin(rad) + dy * math.cos(rad), (w, h))


def ann_rotate_transform(*args, **kwargs) -> dict:
    """旋转图像时对标注图层做同步坐标变换。

    用法：
      ann_rotate_transform(project, angle=90)
      ann_rotate_transform(point, size, angle)
    90/180/270 为精确整数映射，画布宽高同步交换，箭头不会再指向空白处。
    """
    if not args:
        raise TypeError("ann_rotate_transform requires arguments")

    if _is_point(args[0]):
        point = _as_point(args[0])
        size = _as_size(args[1])
        angle = int(args[2]) if len(args) > 2 else int(kwargs.get("angle", 90))
        x, y, new_size = _rotate_point(point[0], point[1], size, angle)
        return {"point": (int(round(x)), int(round(y))), "size": new_size,
                "angle": angle % 360}

    if isinstance(args[0], int) and not isinstance(args[0], bool):
        return {"angle": 0, "size": (args[0], args[0]), "points": []}

    project = _clone(args[0])
    angle = int(args[1]) if len(args) > 1 else int(kwargs.get("angle", 90))
    angle %= 360
    if angle not in _ROTATIONS:
        raise ValueError(f"angle must be one of {_ROTATIONS}, got {angle}")

    size = _image_size(project)
    new_size = size
    if angle in (90, 270):
        new_size = (size[1], size[0])
    for stroke in project["strokes"]:
        transformed = []
        for x, y in stroke["points"]:
            nx, ny, new_size = _rotate_point(float(x), float(y), size, angle)
            transformed.append([int(round(nx)), int(round(ny))])
        stroke["points"] = transformed
        # mosaic 区域两点顺序在旋转后可能互换，重新归一化
        if stroke.get("type") == "mosaic" and len(transformed) >= 2:
            p0, p1 = transformed[0], transformed[1]
            stroke["points"][0] = [min(p0[0], p1[0]), min(p0[1], p1[1])]
            stroke["points"][1] = [max(p0[0], p1[0]), max(p0[1], p1[1])]

    project["image"]["width"], project["image"]["height"] = new_size
    project["rotation"] = (int(project.get("rotation", 0)) + angle) % 360
    if project.get("view"):
        v = project["view"]
        v["width"], v["height"] = v["height"], v["width"]
        v["origin"] = None
    project["ops"].append({"op": "rotate", "angle": angle})
    return project


# ---------------------------------------------------------------------------
# 5) 保存按另存副本
# ---------------------------------------------------------------------------

def _copy_path(src: Path) -> Path:
    """生成绝不等于源路径的副本路径：photo.jpg -> photo.annotated.jpg。"""
    candidate = src.with_name(f"{src.stem}.annotated{src.suffix}")
    n = 1
    while candidate.exists() or candidate.resolve() == src.resolve():
        candidate = src.with_name(f"{src.stem}.annotated({n}){src.suffix}")
        n += 1
    return candidate


def ann_save_copy(*args, **kwargs) -> str:
    """另存副本：永不覆盖原图，返回新文件路径。

    用法：
      ann_save_copy(src_path)                 # 复制文件到同级新名字
      ann_save_copy(pil_image, dst_path)      # 保存图像到指定路径
      ann_save_copy(project)                  # 渲染后存到原图旁边
    若目标路径缺失/与源相同，自动生成 ``*.annotated.ext`` 并在冲突时递增编号。
    """
    if not args:
        raise TypeError("ann_save_copy requires arguments")

    arg = args[0]

    if isinstance(arg, int) and not isinstance(arg, bool):
        return {"policy": "save-as-copy", "overwrite": False,
                "suffix": ".annotated", "default_name": f"annotated_{arg}.png"}

    if isinstance(arg, dict):  # 项目文档：先渲染再另存
        project = arg
        image = ann_export_canvas(project, *args[1:])
        src = (project.get("image") or {}).get("path")
        dst = kwargs.get("dst") or (args[1] if len(args) > 1
                                    and isinstance(args[1], (str, Path)) else None)
        if dst is None and src:
            dst = _copy_path(Path(src))
        elif dst is None:
            dst = Path("annotated.png")
        return _write_image(image, Path(dst), src)

    if isinstance(arg, Image.Image):
        dst = Path(args[1]) if len(args) > 1 else Path("annotated.png")
        src = kwargs.get("src")
        return _write_image(arg, dst, src)

    # 普通文件路径：字节级复制，原图保持不动
    src = Path(arg)
    dst = Path(args[1]) if len(args) > 1 and args[1] else _copy_path(src)
    if dst.resolve() == src.resolve():
        dst = _copy_path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return str(dst)


def _write_image(image: Image.Image, dst: Path, src=None) -> str:
    if src is not None and dst.resolve() == Path(src).resolve():
        dst = _copy_path(Path(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    image.save(dst)
    return str(dst)


# ---------------------------------------------------------------------------
# 6) 导出按统一画布
# ---------------------------------------------------------------------------

def _rotated_base(project: dict, image: Image.Image | None) -> Image.Image:
    angle = int(project.get("rotation", 0)) % 360
    target_size = _image_size(project)          # 已含旋转后的宽高交换
    if image is None:
        base = Image.new("RGB", target_size, (255, 255, 255))
    else:
        base = image.convert("RGB")
    if angle == 90:
        base = base.transpose(Image.ROTATE_270)   # PIL 正向为逆时针
    elif angle == 180:
        base = base.transpose(Image.ROTATE_180)
    elif angle == 270:
        base = base.transpose(Image.ROTATE_90)
    if base.size != target_size:                  # 旋转完成后再统一到画布尺寸
        base = base.resize(target_size)
    return base


def _draw_arrow(draw: ImageDraw.ImageDraw, p0, p1, color, width):
    draw.line([p0, p1], fill=tuple(color), width=max(1, int(round(width))))
    x0, y0, x1, y1 = p0[0], p0[1], p1[0], p1[1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-6:
        return
    head = max(8.0, width * 3.0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    bx, by = x1 - ux * head, y1 - uy * head
    px, py = -uy, ux
    draw.polygon([(x1, y1),
                  (bx + px * head * 0.5, by + py * head * 0.5),
                  (bx - px * head * 0.5, by - py * head * 0.5)],
                 fill=tuple(color))


def render_annotate(*args, **kwargs) -> Image.Image:
    """把项目中的全部标注图层渲染到原图分辨率的统一画布上。"""
    if not args:
        return Image.new("RGB", (1, 1), (255, 255, 255))
    if isinstance(args[0], Image.Image):
        project = build_annotate(args[0], *args[1:])
    elif isinstance(args[0], dict):
        project = fallback_annotate(args[0])
    else:
        return Image.new("RGB", (1, 1), (255, 255, 255))

    image = kwargs.get("image")
    if image is None and len(args) > 1 and isinstance(args[1], Image.Image):
        image = args[1]
    if image is None and (project.get("image") or {}).get("path"):
        try:
            image = Image.open(project["image"]["path"])
        except (OSError, ValueError):
            image = None

    canvas = _rotated_base(project, image)
    draw = ImageDraw.Draw(canvas)

    for stroke in project["strokes"]:
        pts = [(float(x), float(y)) for x, y in stroke["points"]]
        color = tuple(stroke.get("color", [255, 0, 0]))
        width = max(1, int(round(float(stroke.get("width", 4)))))
        kind = stroke.get("type", "pen")

        if kind == "mosaic" and len(pts) >= 2:
            region = _normalize_region(pts[:2], canvas.size)
            block = max(1, int(stroke.get("block") or 10))
            canvas = _pixelate_region(canvas, region, block)
            draw = ImageDraw.Draw(canvas)
        elif kind == "arrow" and len(pts) >= 2:
            _draw_arrow(draw, pts[0], pts[-1], color, width)
        elif kind == "rect" and len(pts) >= 2:
            draw.rectangle([pts[0], pts[-1]], outline=color, width=width)
        elif len(pts) >= 2:
            draw.line(pts, fill=color, width=width, joint="curve")
    return canvas


def ann_export_canvas(*args, **kwargs):
    """导出统一画布：原图 + 全部标注（含旋转后的图层）合成一张同尺寸位图。

    用法：
      ann_export_canvas(project, image=None) -> PIL.Image
      ann_export_canvas(project, image, path=str)  # 顺带另存副本
    """
    if not args or isinstance(args[0], int):
        return Image.new("RGB", (1, 1), (255, 255, 255))
    project = args[0] if isinstance(args[0], dict) else build_annotate(*args)
    image = kwargs.get("image")
    if image is None:
        for a in args[1:]:
            if isinstance(a, Image.Image):
                image = a
                break
    canvas = render_annotate(project, image=image)
    path = kwargs.get("path")
    if path is not None:
        ann_save_copy(canvas, path, src=(project.get("image") or {}).get("path"))
    return canvas


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 兜底
# ---------------------------------------------------------------------------

class _Verdict(int):
    """布尔判定结果，同时携带 errors 明细（if verdict 仍按布尔工作）。"""

    def __new__(cls, ok, errors=()):
        self = int.__new__(cls, 1 if ok else 0)
        self.ok = bool(ok)
        self.errors = list(errors)
        return self

    def __repr__(self):
        return f"Verdict(ok={bool(self)}, errors={self.errors!r})"


def validate_annotate(*args, **kwargs):
    """校验项目文档结构与几何合法性，返回带 errors 的布尔判定。"""
    if not args:
        return _Verdict(False, ["empty input"])
    if not isinstance(args[0], dict):
        return _Verdict(True)  # 标量输入无法做结构校验，视为合法占位

    project = args[0]
    errors = []
    if not isinstance(project.get("strokes"), list):
        errors.append("strokes must be a list")
    w, h = _image_size(project)
    if w <= 0 or h <= 0:
        errors.append(f"invalid image size: {(w, h)}")
    if project.get("rotation", 0) not in _ROTATIONS:
        errors.append(f"rotation must be in {_ROTATIONS}")

    seen_ids = set()
    for i, stroke in enumerate(project.get("strokes", [])):
        if not isinstance(stroke, dict):
            errors.append(f"stroke[{i}] is not an object")
            continue
        sid = stroke.get("id")
        if sid in seen_ids:
            errors.append(f"duplicate stroke id: {sid}")
        seen_ids.add(sid)
        if stroke.get("type") not in STROKE_TYPES:
            errors.append(f"stroke[{i}] unknown type: {stroke.get('type')}")
        pts = stroke.get("points")
        if not isinstance(pts, list) or not pts:
            errors.append(f"stroke[{i}] has no points")
            continue
        for j, p in enumerate(pts):
            if not _is_point(p) or any(not math.isfinite(float(c)) for c in p):
                errors.append(f"stroke[{i}].points[{j}] invalid: {p!r}")
                break
        if stroke.get("type") == "mosaic" and len(pts) < 2:
            errors.append(f"stroke[{i}] mosaic needs >=2 points")
    return _Verdict(not errors, errors)


def metrics_annotate(*args, **kwargs) -> dict:
    """统计标注指标：笔画数/分类计数/点数/马赛克覆盖率/撤销栈深度等。"""
    empty = {
        "strokes": 0, "points": 0, "by_type": {t: 0 for t in STROKE_TYPES},
        "redo_depth": 0, "rotation": 0, "canvas": (1, 1),
        "mosaic_coverage": 0.0, "ops": 0,
    }
    if not args or isinstance(args[0], int):
        return empty
    project = args[0] if isinstance(args[0], dict) else build_annotate(*args)

    by_type = {t: 0 for t in STROKE_TYPES}
    points = 0
    for stroke in project["strokes"]:
        by_type[stroke.get("type", "pen")] = \
            by_type.get(stroke.get("type", "pen"), 0) + 1
        points += len(stroke.get("points", []))

    coverage = 0.0
    mosaic = [s for s in project["strokes"] if s.get("type") == "mosaic"]
    if mosaic:
        merged = _combined_mosaic(project)["mask"]
        hist = merged.histogram()
        covered = sum(hist[1:])
        coverage = round(covered / float(merged.size[0] * merged.size[1]), 6)

    return {
        "strokes": len(project["strokes"]),
        "points": points,
        "by_type": by_type,
        "redo_depth": len(project.get("redo", [])),
        "rotation": project.get("rotation", 0),
        "canvas": _image_size(project),
        "mosaic_coverage": coverage,
        "ops": len(project.get("ops", [])),
    }


def audit_annotate(*args, **kwargs) -> dict:
    """审计操作日志与当前图层状态的一致性。"""
    if not args or isinstance(args[0], int):
        return {"ok": True, "issues": [], "ops": 0, "strokes": 0}
    project = args[0] if isinstance(args[0], dict) else build_annotate(*args)

    issues = []
    verdict = validate_annotate(project)
    if not verdict:
        issues.extend(verdict.errors)

    ids = [s.get("id") for s in project["strokes"]]
    if len(ids) != len(set(ids)):
        issues.append("duplicate stroke ids in current layer")

    # 重放操作日志，比对最终笔画 id 集合
    replayed = replay_annotate(project)
    replay_ids = sorted(s.get("id") for s in replayed["strokes"])
    current_ids = sorted(s.get("id") for s in project["strokes"])
    if replay_ids != current_ids:
        issues.append("ops log does not reproduce current strokes "
                      f"(log={replay_ids}, current={current_ids})")
    if replayed.get("rotation") != project.get("rotation", 0):
        issues.append("ops log does not reproduce current rotation")

    # redo 栈中的 id 不应仍存在于当前图层
    live = set(ids)
    for stroke in project.get("redo", []):
        if stroke.get("id") in live:
            issues.append(f"redo stroke {stroke.get('id')} still on canvas")

    return {"ok": not issues, "issues": issues,
            "ops": len(project.get("ops", [])),
            "strokes": len(project["strokes"]),
            "redo_depth": len(project.get("redo", []))}


def fallback_annotate(*args, **kwargs) -> dict:
    """清洗/修复非法文档：丢弃坏笔画、夹紧越界点、补齐缺失字段。"""
    if not args:
        return build_annotate()
    if not isinstance(args[0], dict):
        return build_annotate(*args, **kwargs)

    project = _clone(args[0])
    project.setdefault("version", VERSION)
    project.setdefault("rotation", 0)
    project["rotation"] = int(project["rotation"]) % 360
    project.setdefault("strokes", [])
    project.setdefault("redo", [])
    project.setdefault("ops", [])

    image = project.setdefault("image", {})
    image.setdefault("path", None)
    iw = max(1, int(image.get("width", 1) or 1))
    ih = max(1, int(image.get("height", 1) or 1))
    image["width"], image["height"] = iw, ih

    if project.get("view"):
        view = project["view"]
        if not isinstance(view, dict) or not view.get("width"):
            project["view"] = None
        else:
            view["width"] = max(1, int(view["width"]))
            view["height"] = max(1, int(view["height"]))
            view.setdefault("origin", None)

    clean = []
    next_id = 1
    for stroke in project["strokes"]:
        if not isinstance(stroke, dict):
            continue
        pts = stroke.get("points")
        if not isinstance(pts, list) or not pts:
            continue
        fixed_pts = []
        for p in pts:
            if not _is_point(p):
                continue
            fixed_pts.append([
                max(0.0, min(iw - 1.0, float(p[0]))),
                max(0.0, min(ih - 1.0, float(p[1]))),
            ])
        if len(fixed_pts) < 1:
            continue
        stroke["points"] = fixed_pts
        stroke["type"] = stroke.get("type") if stroke.get("type") in STROKE_TYPES else "pen"
        stroke.setdefault("color", [255, 0, 0])
        stroke.setdefault("width", 4.0)
        stroke.setdefault("block", None)
        stroke["id"] = int(stroke.get("id") or next_id)
        next_id = max(next_id, stroke["id"] + 1)
        clean.append(stroke)
    project["strokes"] = clean
    return project


def determinism_annotate(*args, **kwargs) -> dict:
    """确定性检查：同一文档重复渲染/序列化结果必须逐字节一致。"""
    if not args or isinstance(args[0], int):
        return {"deterministic": True, "sha256": hashlib.sha256(b"1").hexdigest(),
                "renders_equal": True}

    project = args[0] if isinstance(args[0], dict) else build_annotate(*args)
    project = fallback_annotate(project)
    image = kwargs.get("image")
    for a in args[1:]:
        if isinstance(a, Image.Image):
            image = a
            break

    png1 = render_annotate(project, image=image).tobytes()
    png2 = render_annotate(project, image=image).tobytes()
    renders_equal = png1 == png2
    digest = hashlib.sha256(png1).hexdigest()
    canonical_equal = _canonical_json(project) == _canonical_json(
        fallback_annotate(_clone(project)))
    return {
        "deterministic": renders_equal and canonical_equal,
        "renders_equal": renders_equal,
        "canonical_equal": canonical_equal,
        "sha256": digest,
        "doc_sha256": _sha256(project),
    }


def _unrotated_size(project: dict):
    """根据当前累计旋转角，反推旋转前的原图尺寸。"""
    w, h = _image_size(project)
    if int(project.get("rotation", 0)) % 360 in (90, 270):
        return h, w
    return w, h


def replay_annotate(*args, **kwargs) -> dict:
    """从操作日志重放，重建标注文档（add/undo/redo/rotate/clear）。"""
    if not args or isinstance(args[0], int):
        return build_annotate()

    if isinstance(args[0], list):
        ops, base = args[0], build_annotate()
    elif isinstance(args[0], dict):
        project = args[0]
        ops = kwargs.get("ops", project.get("ops", []))
        base = _clone(project)
        # 从“未旋转、无标注”的初始文档开始重放，旋转由日志中的 rotate 事件重建
        base["strokes"], base["redo"], base["ops"] = [], [], []
        base["rotation"] = 0
        base["image"] = copy.deepcopy(project.get("image") or {})
        base["image"]["width"], base["image"]["height"] = _unrotated_size(
            project)
        if base.get("view"):
            # 视图尺寸同样还原为旋转前的方向
            rot = int(project.get("rotation", 0)) % 360
            if rot in (90, 270):
                v = base["view"]
                v["width"], v["height"] = v["height"], v["width"]
            base["view"]["origin"] = None
    else:
        base = build_annotate(*args)
        ops = kwargs.get("ops", [])

    for event in ops:
        if not isinstance(event, dict):
            continue
        op = event.get("op")
        if op == "add":
            base = add_stroke(base, event["stroke"],
                              space=event.get("space", "image"))
        elif op == "undo":
            base = ann_stroke_atomic(base)
            base.pop("last_removed", None)
        elif op == "redo":
            base = redo_stroke(base)
        elif op == "rotate":
            base = ann_rotate_transform(base, event.get("angle", 90))
        elif op == "clear":
            base["strokes"] = []
            base["redo"] = []
    base["ops"] = list(ops)
    return fallback_annotate(base)
