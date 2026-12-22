# CatVTON 淘宝虚拟试穿助手 v1.2.0

## 新增功能

1. 支持两种图片处理方式：
   - 纯服装图，直接导入 CatVTON
   - 模特图，自动提取服装

2. 处理完成后不再直接跳转，而是先显示服装图预览：
   - 左侧：原始商品图
   - 右侧：最终传给 CatVTON 的 cloth.png
   - 用户确认后再进入虚拟试穿页面

3. background.js 已支持向后端发送 direct_use 参数。

## 使用前提

CatVTON 后端需要使用支持 direct_use 的新版 app.py，并且服务运行在：

http://127.0.0.1:7860

## 安装方法

1. 解压本压缩包。
2. 打开 Chrome：chrome://extensions/
3. 开启“开发者模式”。
4. 点击“加载已解压的扩展程序”。
5. 选择直接包含 manifest.json 的文件夹。
6. 如果之前安装过旧版本，请先删除旧版本或点击“重新加载”。

## 使用方法

1. 启动 CatVTON：
   ```powershell
   cd .\system
   python app.py --device auto --server_name 127.0.0.1 --server_port 7860
   ```

2. 打开淘宝/天猫商品详情页。
3. 点击页面右侧“AI 虚拟试穿”。
4. 选择服装类型。
5. 选择图片处理方式：
   - 如果是白底服装图、平铺图，选“纯服装图，直接导入 CatVTON”。
   - 如果是模特穿衣图，选“模特图，自动提取服装”。
6. 点击“处理并预览”。
7. 确认右侧 cloth.png 效果后，点击“进入虚拟试穿”。

## 排查

如果页面没有按钮：
- 刷新淘宝页面；
- 点击浏览器右上角插件图标手动注入；
- 打开 F12 Console，查看是否有：
  [CatVTON 插件] content.js 已注入

如果处理失败：
- 先确认 CatVTON 后端已经启动；
- 打开 http://127.0.0.1:7860 是否正常；
- 检查后端 /api/product-cloth/extract 是否能正常返回。