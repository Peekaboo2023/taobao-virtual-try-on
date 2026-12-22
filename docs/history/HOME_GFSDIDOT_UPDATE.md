# 首页 GFSDidot 字体局部替换说明

本版本在首页字体系统中新增了 GFSDidot 局部字体引用。

## 已应用 GFSDidot 的位置

- 顶部导航栏左侧 Logo：`CatVTON`
- 顶部导航栏左侧英文副标题：`AI Virtual Try-On System`
- 首页主视觉大标题中的英文片段：`CatVTON`
- 首页主视觉大标题下方英文副标题：`AI Virtual Try-On System Based on CatVTON`

## 字体文件放置方式

请将 GFSDidot 字体文件放到：

```text
CatVTON-edited/assets/fonts/GFSDidot-Regular.ttf
```

中文主体字体仍然读取：

```text
CatVTON-edited/assets/fonts/home-custom.ttf
```

如果不放置 `GFSDidot-Regular.ttf`，上述英文区域会回退到系统 serif 字体。
