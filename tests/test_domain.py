"""六个缺陷修复的端到端领域测试。

对应关系：
1. ann_image_space     —— 坐标按图像空间（导出箭头不缩小、不偏移）
2. ann_mask_native     —— 马赛克按原图分辨率（颗粒粗到肉眼可见）
3. ann_stroke_atomic   —— 撤销按笔画原子（一次撤销整笔，不是一个点）
4. ann_rotate_transform —— 旋转按图层变换（标注随图旋转，不指空白）
5. ann_save_copy       —— 保存按另存副本（永不覆盖原图）
6. ann_export_canvas   —— 导出按统一画布（同尺寸、确定性、可重放）
"""

import json
from pathlib import Path

import pytest
from PIL import Image

import mobile.annotate as mod

IMG_W, IMG_H = 1000, 800
VIEW_W, VIEW_H = 500, 400          # scale = 0.5，无留边
LETTER_W, LETTER_H = 600, 400      # scale = 0.5，origin=(50, 0)


def make_project(view=(VIEW_W, VIEW_H), origin=None):
    p = mod.build_annotate((IMG_W, IMG_H), view_size=view)
    if origin is not None:
        p["view"]["origin"] = origin
    return p


def solid_image(w=IMG_W, h=IMG_H, color=(20, 40, 60)):
    return Image.new("RGB", (w, h), color)


# ---------------------------------------------------------------------------
# 1) 坐标按图像空间
# ---------------------------------------------------------------------------

class TestImageSpace:
    def test_screen_to_image_basic_scale(self):
        p = make_project()
        # 预览 500x400 -> 原图 1000x800，缩放 0.5
        assert mod.ann_image_space(p, (100, 200)) == (200, 400)
        assert mod.ann_image_space(p, (0, 0)) == (0, 0)
        assert mod.ann_image_space(p, (499, 399)) == (998, 798)

    def test_letterbox_origin(self):
        p = make_project(view=(LETTER_W, LETTER_H), origin=(50, 0))
        # 屏幕点先减去留边再除以 0.5
        assert mod.ann_image_space(p, (50, 100)) == (0, 200)
        assert mod.ann_image_space(p, (250, 0)) == (400, 0)

    def test_batch_points(self):
        p = make_project()
        out = mod.ann_image_space(p, [(10, 10), (20, 20)])
        assert out == [(20, 20), (40, 40)]

    def test_arrow_keeps_native_geometry_on_export(self):
        """缺陷复现：屏幕坐标画箭头，导出后箭头应保持在原图对应位置且线宽放大。"""
        p = make_project()
        p = mod.add_stroke(p, {
            "type": "arrow", "points": [(100, 100), (400, 300)],
            "color": [255, 0, 0], "width": 4,
        }, space="view")
        stroke = p["strokes"][0]
        assert stroke["points"] == [[200, 200], [800, 600]]
        assert stroke["width"] == pytest.approx(8.0)      # 4 / 0.5
        canvas = mod.ann_export_canvas(p, solid_image())
        assert canvas.size == (IMG_W, IMG_H)
        # 箭头尖端 (800,600) 处必须有红色像素
        assert canvas.getpixel((800, 600)) == (255, 0, 0)

    def test_explicit_args_form(self):
        out = mod.ann_image_space((100, 200), (IMG_W, IMG_H),
                                  (VIEW_W, VIEW_H))
        assert out == (200, 400)


# ---------------------------------------------------------------------------
# 2) 马赛克按原图分辨率
# ---------------------------------------------------------------------------

class TestMaskNative:
    def test_block_scaled_to_native(self):
        p = make_project()
        mask = mod.ann_mask_native(p, ((50, 50), (250, 250)), block=8)
        # 预览块 8px / 0.5 = 原图块 16px，而不是把 8px 拉伸到原图
        assert mask["block"] == 16
        assert mask["size"] == (IMG_W, IMG_H)
        assert mask["region"] == (100, 100, 500, 500)
        assert mask["cells"] == (25, 25)

    def test_mask_pixels_visible_in_native_resolution(self):
        image = Image.new("RGB", (400, 400), (0, 0, 0))
        from PIL import ImageDraw
        d = ImageDraw.Draw(image)
        for x in range(400):                      # 横向渐变，保证块间有差异
            d.line([(x, 0), (x, 400)], fill=(x % 256, 0, 0))
        mask = mod.ann_mask_native(image, ((0, 0), (200, 200)), block=20)
        out = mask["image"]
        # 同一块内像素被压成同一颜色：块内两点相同、相邻块不同
        assert out.getpixel((5, 5)) == out.getpixel((15, 15))
        assert out.getpixel((5, 5)) != out.getpixel((25, 25))
        # 遮罩区域外保持原样
        assert mask["mask"].getpixel((300, 300)) == 0
        assert mask["mask"].getpixel((100, 100)) == 255

    def test_mosaic_stroke_renders_coarse_on_canvas(self):
        p = make_project()
        p = mod.add_stroke(p, {
            "type": "mosaic",
            "points": [(50, 50), (250, 250)], "block": 8,
        }, space="view")
        assert p["strokes"][0]["block"] == 16   # 原图块边长
        image = Image.new("RGB", (IMG_W, IMG_H), (120, 130, 140))
        from PIL import ImageDraw
        ImageDraw.Draw(image).rectangle([100, 100, 500, 500],
                                        fill=(10, 200, 90))
        canvas = mod.ann_export_canvas(p, image)
        # 马赛克区域取的是块代表色（10,200,90），不会退化成细到看不出的颗粒
        assert canvas.getpixel((120, 120)) == (10, 200, 90)
        assert canvas.getpixel((480, 480)) == (10, 200, 90)

    def test_native_block_without_preview(self):
        mask = mod.ann_mask_native((100, 100), ((0, 0), (50, 50)), block=10)
        assert mask["block"] == 10
        assert mask["cells"] == (5, 5)


# ---------------------------------------------------------------------------
# 3) 撤销按笔画原子
# ---------------------------------------------------------------------------

class TestStrokeAtomic:
    def _five_strokes(self):
        p = make_project()
        for i in range(5):
            p = mod.add_stroke(p, {
                "type": "pen",
                "points": [[i * 10, 0], [i * 10, 50]],
            })
        return p

    def test_undo_removes_whole_stroke_not_point(self):
        p = self._five_strokes()
        p = mod.ann_stroke_atomic(p)
        assert len(p["strokes"]) == 4               # 整笔消失
        assert len(p["redo"]) == 1
        assert len(p["redo"][0]["points"]) == 2     # 整笔（含两个点）进 redo
        # 再撤销三笔，一次调用原子完成
        p = mod.ann_stroke_atomic(p, 3)
        assert len(p["strokes"]) == 1
        assert len(p["redo"]) == 4

    def test_redo_restores_atom(self):
        p = self._five_strokes()
        p = mod.ann_stroke_atomic(p, 2)
        assert len(p["strokes"]) == 3
        p = mod.redo_stroke(p)
        assert len(p["strokes"]) == 4
        assert len(p["redo"]) == 1

    def test_undo_underflow_is_safe(self):
        p = self._five_strokes()
        p = mod.ann_stroke_atomic(p, 99)
        assert p["strokes"] == []
        assert len(p["redo"]) == 5

    def test_list_form(self):
        strokes = [{"id": i, "points": [[i, i]]} for i in range(3)]
        assert len(mod.ann_stroke_atomic(strokes)) == 2


# ---------------------------------------------------------------------------
# 4) 旋转按图层变换
# ---------------------------------------------------------------------------

class TestRotateTransform:
    def test_point_mapping_90_cw(self):
        # 100x80 画布上左上角点顺时针 90° 后落到 (79, 0)，画布变为 80x100
        out = mod.ann_rotate_transform((0, 0), (100, 80), 90)
        assert out["point"] == (79, 0)
        assert out["size"] == (80, 100)

    def test_all_quadrants(self):
        size = (100, 80)
        p = (10, 20)
        r90 = mod.ann_rotate_transform(p, size, 90)["point"]
        r180 = mod.ann_rotate_transform(p, size, 180)["point"]
        r270 = mod.ann_rotate_transform(p, size, 270)["point"]
        # 四次 90° 顺时针旋转回到原位（画布尺寸随之交替）
        back = r90
        back = mod.ann_rotate_transform(back, (80, 100), 90)["point"]
        back = mod.ann_rotate_transform(back, (100, 80), 90)["point"]
        back = mod.ann_rotate_transform(back, (80, 100), 90)["point"]
        assert back == p
        assert r90 == (59, 10)
        assert r180 == (89, 59)
        assert r270 == (20, 89)

    def test_strokes_follow_rotation_on_canvas(self):
        """缺陷复现：旋转后箭头必须跟着转，仍落在图像内容上。"""
        p = make_project()
        p = mod.add_stroke(p, {
            "type": "arrow", "points": [[100, 100], [400, 300]],
            "width": 8, "color": [255, 0, 0],
        })
        p = mod.ann_rotate_transform(p, 90)
        # 原 (100,100) -> (699,100)；原 (400,300) -> (499,400)，画布交换为 800x1000
        assert (p["image"]["width"], p["image"]["height"]) == (800, 1000)
        assert p["strokes"][0]["points"] == [[699, 100], [499, 400]]
        canvas = mod.ann_export_canvas(p, solid_image())
        assert canvas.size == (800, 1000)
        # 旋转后箭头尖端 (499,400) 仍有红色像素，而不是指向空白
        assert canvas.getpixel((499, 400)) == (255, 0, 0)

    def test_rotation_is_cumulative(self):
        p = mod.ann_rotate_transform(make_project(), 90)
        p = mod.ann_rotate_transform(p, 180)
        assert p["rotation"] == 270
        assert (p["image"]["width"], p["image"]["height"]) == (800, 1000)


# ---------------------------------------------------------------------------
# 5) 保存按另存副本
# ---------------------------------------------------------------------------

class TestSaveCopy:
    def test_never_overwrites_source(self, tmp_path):
        src = tmp_path / "photo.jpg"
        solid_image(50, 50).save(src)
        before = src.read_bytes()
        out = Path(mod.ann_save_copy(src))
        assert out != src
        assert src.read_bytes() == before          # 原图像节不变
        assert out.exists()
        assert out.read_bytes() == before

    def test_auto_name_and_collision(self, tmp_path):
        src = tmp_path / "photo.png"
        solid_image().save(src)
        first = Path(mod.ann_save_copy(src))
        second = Path(mod.ann_save_copy(src))
        assert first.name == "photo.annotated.png"
        assert second.name == "photo.annotated(1).png"

    def test_project_export_saves_copy(self, tmp_path):
        src = tmp_path / "shot.png"
        solid_image().save(src)
        p = mod.load_annotate(src)
        p = mod.add_stroke(p, {"type": "pen",
                               "points": [[0, 0], [100, 100]], "width": 6})
        out = Path(mod.ann_save_copy(p))
        assert out.exists() and out != src
        assert Image.open(out).size == (IMG_W, IMG_H)

    def test_dst_equal_src_is_redirected(self, tmp_path):
        src = tmp_path / "a.png"
        solid_image(10, 10).save(src)
        out = Path(mod.ann_save_copy(src, src))    # 显式要求写源路径也被重定向
        assert out != src and src.exists()


# ---------------------------------------------------------------------------
# 6) 导出按统一画布 + 流水线函数
# ---------------------------------------------------------------------------

class TestExportCanvas:
    def test_canvas_matches_native_size_after_rotation(self):
        p = mod.ann_rotate_transform(make_project(), 90)
        canvas = mod.ann_export_canvas(p, solid_image())
        assert canvas.size == (800, 1000)

    def test_deterministic_render(self):
        p = make_project()
        p = mod.add_stroke(p, {"type": "rect",
                               "points": [[10, 10], [90, 90]], "width": 5})
        r = mod.determinism_annotate(p, solid_image())
        assert r["deterministic"] and r["renders_equal"]
        a = mod.ann_export_canvas(p, solid_image())
        b = mod.ann_export_canvas(p, solid_image())
        assert a.tobytes() == b.tobytes()

    def test_replay_rebuilds_document(self):
        p = make_project()
        for i in range(5):
            p = mod.add_stroke(p, {"type": "pen",
                                   "points": [[i, i], [i + 1, i + 1]]})
        p = mod.ann_stroke_atomic(p, 2)
        p = mod.ann_rotate_transform(p, 90)
        rebuilt = mod.replay_annotate(p)
        assert [s["id"] for s in rebuilt["strokes"]] == \
               [s["id"] for s in p["strokes"]]
        assert rebuilt["rotation"] == p["rotation"]
        assert rebuilt["image"]["width"] == p["image"]["width"]
        audit = mod.audit_annotate(p)
        assert audit["ok"], audit["issues"]

    def test_validate_metrics_fallback_roundtrip(self, tmp_path):
        p = make_project()
        p = mod.add_stroke(p, {"type": "arrow",
                               "points": [[0, 0], [100, 100]]})
        p = mod.add_stroke(p, {"type": "mosaic",
                               "points": [[0, 0], [200, 200]], "block": 16})
        assert mod.validate_annotate(p)
        m = mod.metrics_annotate(p)
        assert m["strokes"] == 2
        assert m["by_type"]["arrow"] == 1
        assert m["by_type"]["mosaic"] == 1
        assert 0 < m["mosaic_coverage"] < 1

        # 损坏文档经 fallback 修复后可通过校验
        broken = {"image": {"width": 0, "height": -3}, "rotation": 450,
                  "strokes": [{"type": "ghost", "points": []},
                              {"type": "pen", "points": [[5, 5], [99999, 3]]}]}
        fixed = mod.fallback_annotate(broken)
        assert mod.validate_annotate(fixed)
        assert fixed["rotation"] == 90        # 450 % 360 归一化到合法角

        path = tmp_path / "doc.json"
        path.write_text(json.dumps(p))
        assert mod.load_annotate(path)["strokes"]

    def test_load_missing_file_returns_fallback(self):
        doc = mod.load_annotate("/nonexistent/path/photo.png")
        assert doc["issues"] and doc["strokes"] == []
