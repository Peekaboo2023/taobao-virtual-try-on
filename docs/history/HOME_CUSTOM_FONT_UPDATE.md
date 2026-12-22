# 首页字体统一替换说明

本版本将系统首页中的所有文字统一设置为自定义字体。

## 使用方法

将你的字体文件复制到：

```text
assets/fonts/
```

推荐命名为：

```text
home-custom.ttf
```

如果没有重命名，系统也会自动使用 `assets/fonts/` 目录下第一个 `.ttf`、`.otf`、`.woff` 或 `.woff2` 字体文件。

## 生效范围

- 系统首页 `/` 中所有文字；
- 包括 Logo、副标题、导航栏、欢迎语、首页标题、系统简介等；
- 基础虚拟试穿 `/tryon` 页面暂不改动，保持原功能界面稳定。

## 运行方式

```bash
conda activate catvton
cd system
python app.py --device auto --server_name 127.0.0.1 --server_port 7860
```

打开：

```text
http://127.0.0.1:7860/
```
