# 基础虚拟试穿界面接入说明

本版本将 `basic_test.html` 接入为系统第二个页面 `/tryon`，并通过 FastAPI 接口绑定 CatVTON 原始推理流程。

## 页面路由

- `/`：系统首页
- `/tryon`：美化后的基础虚拟试穿界面
- `/tryon_gradio`：备用 Gradio 试穿界面，保留原项目功能用于回退调试

## 已绑定功能

1. 人物图像上传：上传后在人物框中等比例显示，不拉伸变形。
2. 服装图像上传：上传后在服装框中等比例显示，不拉伸变形。
3. 手动 Mask 绘制：人物图像上传后，Mask 区域同步显示人物图像，可使用画笔、橡皮擦、清除和放大比例。
4. 自动 Mask：未绘制手动 Mask 时，根据 Try-On Cloth Type 的 upper / lower / overall 自动生成 Mask。
5. 推理参数：Inference Step、CFG、Random Seed、Show Type 均会传入后端推理。
6. 结果展示：结果区展示试穿结果，顶部展示人物、服装、Mask，底部实时更新 Step、CFG、Seed 和生成时间。
7. 示例资源：人物案例1加载男性示例，人物案例2加载女性示例，上衣案例加载上装，裙装案例加载连体/裙装示例。

## 字体文件

压缩包中不内置字体文件。若需要字体效果，请继续在本地放置：

```text
assets/fonts/home-custom.ttf
assets/fonts/GFSDidot-Regular.ttf
```
