# pairwise-photo-annotate-export

## 领域

应用开发

## 主题

图片标注与导出

## 说明

图片标注与导出，六个修复原则：

1. **坐标按图像空间**：屏幕/预览坐标录入时经 `ann_image_space` 换算为原图像素（含留边偏移与 contain 缩放），线宽同步换算，导出后箭头不缩小、不偏移。
2. **马赛克按原图分辨率**：`ann_mask_native` 把预览块边长按 `1/scale` 放大为原图块边长，在原图上做最近邻像素化，颗粒肉眼可见。
3. **撤销按笔画原子**：`ann_stroke_atomic` 一次移除整笔并整体压入 redo 栈，支持连续撤销与原子重做。
4. **旋转按图层变换**：`ann_rotate_transform` 对每个笔画的点做 90/180/270 精确映射，画布宽高同步交换，标注随图旋转。
5. **保存按另存副本**：`ann_save_copy` 永不覆盖原图，自动生成 `*.annotated.ext`，冲突时递增编号。
6. **导出按统一画布**：`ann_export_canvas` 在原图分辨率画布上合成底图与全部图层（含旋转），结果确定、可由操作日志重放。

## 目录

- `mobile/__init__.py`
- `mobile/annotate.py`：6 个领域函数 + 9 个流水线函数
- `tests/test_annotate.py`：15 个参数化契约用例
- `tests/test_domain.py`：覆盖六个缺陷场景的端到端领域测试
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

当前状态：41 个用例全部通过。
