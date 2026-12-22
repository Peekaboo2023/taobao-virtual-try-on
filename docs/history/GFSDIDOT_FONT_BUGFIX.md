# GFSDidot 字体启动错误修复说明

本版本修复了首页字体服务启动阶段的变量作用域错误：

```text
NameError: name 'font_path' is not defined
```

修复内容：

1. 修正 `/home-font/home-custom.ttf` 字体路由缩进。
2. 新增 `/home-font/gfsdidot.ttf` 字体路由。
3. 恢复 FastAPI 挂载 Gradio 页面到 `/tryon`。
4. 字体不存在时返回 404，不再导致系统启动失败。
5. 保持首页、基础虚拟试穿、智能推荐与评分功能逻辑不变。

字体放置建议：

```text
assets/fonts/home-custom.ttf
assets/fonts/GFSDidot-Regular.ttf
```

运行命令：

```bash
python app.py --device auto --server_name 127.0.0.1 --server_port 7860
```
