# 系统首页接入说明

本版本只完成系统首页接入，不改动原有基础虚拟试穿推理逻辑。

## 页面结构

- `/`：系统首页，使用用户提供的 `index.html`。
- `/home`：系统首页别名。
- `/tryon`：基础虚拟试穿页面，即原来的 Gradio 试衣界面。

## 已做修改

1. 将 `index.html` 放入项目根目录。
2. 在 `app.py` 中使用 FastAPI 承载系统首页。
3. 使用 `gr.mount_gradio_app` 将原 Gradio 试穿界面挂载到 `/tryon`。
4. 给首页导航栏中的“基础虚拟试穿”添加点击跳转到 `/tryon` 的行为。
5. 保留原有基础试穿功能、参数设置、智能推荐与评分逻辑。

## 运行方式

```bash
conda activate catvton
cd system
python app.py --device auto --server_name 127.0.0.1 --server_port 7860
```

启动后访问：

```text
http://127.0.0.1:7860/
```

点击首页顶部导航栏“基础虚拟试穿”即可进入：

```text
http://127.0.0.1:7860/tryon
```

## 关于首页素材

当前 `index.html` 中的大部分图片资源已经以内嵌 base64 方式写在 HTML 文件里，因此本次不需要额外导出素材文件。如果后续想减小 HTML 体积，可以再把这些 base64 图片拆成独立 PNG/JPG 素材，并统一放入 `static/` 目录。
