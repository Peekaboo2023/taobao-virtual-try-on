# 淘宝虚拟试穿助手

从淘宝或天猫商品页选一张图，预览准备好的服装，再进入本地 CatVTON 页面上传人物照片，生成试穿效果。也可以直接从本地页面上传人物图和服装图，比较不同参数下的结果。

[插件说明](extension/README.md) · [历史设计记录](docs/history/)

| 目录 | 用途 | 入口 |
| --- | --- | --- |
| [system](system/) | 中文首页、基础试穿、参数实验、商品图接口 | [app.py](system/app.py) |
| [extension](extension/) | 淘宝与天猫浏览器扩展，Manifest V3，版本 1.2.0 | [manifest.json](extension/manifest.json) |
| [Try-Off-Anyone](https://github.com/ixarchakos/try-off-anyone) | 从模特穿着图中提取服装，使用本地 RMBG 模型 | [集成脚本](scripts/prepare_tryoff.py) |

## 安装与启动

在仓库根目录打开 PowerShell。已有环境可跳过创建和安装步骤。请从 system 目录启动，示例图片使用相对路径。

```powershell
conda create -n catvton python=3.9 -y
conda activate catvton
python -m pip install -r system/requirements.txt
cd system
python app.py --device auto --server_name 127.0.0.1 --server_port 7860
```

服务就绪后打开 [首页](http://127.0.0.1:7860/)、[基础试穿](http://127.0.0.1:7860/tryon) 或 [参数实验](http://127.0.0.1:7860/recommend)。首次使用可能需要联网下载 CatVTON 和基础模型。建议使用支持 CUDA 的显卡。依赖清单沿用原项目，尚未在全新环境验证。

## 可选安装模特图提取模块

直接导入平铺图可跳过以下步骤。模特图提取默认使用 CUDA。

1. 在仓库根目录运行 `python scripts/prepare_tryoff.py`，脚本会检出固定版本并应用本地读图、背景移除和推理兼容补丁。已有同名目录时会停止。
2. 在提取环境中运行 `python -m pip install -r try-off-anyone/requirements.txt`。
3. 将 [Try-Off 权重](https://huggingface.co/ixarchakos/tryOffAnyone) 的 `model.safetensors` 放入 `try-off-anyone/ckpt/`。将 [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) 的模型、配置和配套代码放入 `try-off-anyone/ckpt/RMBG14/`。加载时会执行该模型的自定义代码，请核对来源。

## 从商品页试穿

1. 在 Chrome 或 Edge 的扩展管理页开启开发者模式，选择“加载已解压的扩展程序”，选中本项目的 `extension` 目录。
2. 刷新商品页，点击“AI 虚拟试穿”，选图并选上装、下装或连体服。
3. 白底图或平铺图选直接导入。有人穿着的商品图选自动提取。点击“处理并预览”，确认服装图后进入试穿页。
4. 上传人物图并生成。若想比较参数，进入参数实验页。试穿输出和商品图分别保存在 `system/resource/demo/output` 和 `system/resource/demo/product_cloth`。

插件通过本机端口 7860 调用 `POST /api/product-cloth/extract`。直接导入会跳过提取模型。若仅自动提取失败，检查 CUDA、`try-off-anyone/ckpt` 和 Python 环境。需要独立环境时，在启动前将 `TRYOFF_PYTHON_EXE` 设为相应解释器的完整路径。

## 来源和使用范围

保留了 [CatVTON 原说明](system/README.md)、[CC BY-NC-SA 4.0 许可](system/LICENSE) 和 [Try-Off-Anyone 上游说明](https://github.com/ixarchakos/try-off-anyone#readme)。本项目在这些工作基础上集成了中文界面、参数实验和电商插件。历史文档中的旧路径仅供追溯。[CatVTON 上游项目](https://github.com/Zheng-Chong/CatVTON) 的代码和示例沿用原许可。模型权重和自定义字体未随仓库分发。使用第三方组件时请遵守各自的许可。

