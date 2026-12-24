# RecipeRAG · 中文菜谱检索与问答

当用户搜「糖醋小排」，菜谱却叫「糖醋排骨」，如何找到正确做法，还能核对每种食材的用量？

RecipeRAG 在本机检索 **323 份菜谱、1,764 个标题分块**。页面并排展示原句与最终检索的排名，展开结果即可核对整份菜谱。准备好资源后，无需 API Key 即可检索。可选 DeepSeek 改写问题、生成带出处的回答。

[快速运行](#快速运行) · [评测与失败案例](evaluation/README.md) · [源码导览](docs/architecture.md) · [文档问答截图](docs/screenshots/documents.png)

![糖醋小排的原句首条为糖醋汁，别名匹配后首条为糖醋排骨](docs/screenshots/search.png)

## 如何找到一份完整菜谱

```mermaid
flowchart LR
  A[用户问题] --> B[可选意图识别与改写]
  B --> C[菜名别名匹配]
  C --> D[BGE + FAISS]
  C --> E[jieba + BM25]
  D --> F[RRF 融合]
  E --> F
  F --> G[按父文档去重]
  G --> H[展示整份菜谱]
  G --> I[可选 DeepSeek 引用回答]
```

- **命中步骤也能看到用量**。按 Markdown 标题切分，子块带菜名。检索命中「收汁」时，通过父文档路径取回同一菜谱里的原料、用量和操作。
- **改写与别名分开验证**。模型把口语描述整理成检索词。对「糖醋小排 酸甜 挂汁 做法」这类仍有别名的查询，再用词表对齐库内标题，保留其他文字。
- **通用文档问答**。另一个页面支持文本 PDF、TXT 和 Markdown。可设置分块、重叠和 Top-K，查看命中片段、相似度与 PDF 页码。扫描件需要先做 OCR。

## 快速运行

需要 Git、Python 3.12 和可访问 GitHub、Hugging Face、PyPI 的网络。已在 Windows CPU 环境验证。以下命令在仓库根目录执行。

```bash
git clone https://github.com/moxipihai/RecipeRAG.git
cd RecipeRAG
python -m venv .venv
```

PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 或 Linux 使用 `source .venv/bin/activate`。也可以把下列命令的 python 替换为虚拟环境内的解释器路径。

```bash
python -m pip install -r requirements.txt
python scripts/prepare.py
python -m src.retrieval
python -m streamlit run app.py
```

打开 [本机页面](http://127.0.0.1:8501)。首次构建会在 CPU 上计算向量，后续启动复用本机缓存。试着输入 **糖醋小排 酸甜 挂汁 做法**，查看两列排名。切换到文档问答，使用自带示例提问「蓝莓酱用了多少克蓝莓？」。

### Windows 双击运行

首次安装时先完成上面安装依赖和准备资源的步骤。使用已有的 `.venv` 升级时，在该虚拟环境中重新执行 `python -m pip install -r requirements.txt`。准备好后，以下脚本可以替代手动运行 Streamlit。

| 脚本 | 用途 |
| --- | --- |
| `启动RecipeRAG.cmd` | 启动服务并打开本机页面。再次双击会复用当前实例。 |
| `停止RecipeRAG.cmd` | 核对进程创建时间、命令和工作目录，只停止当前目录脚本启动的服务。 |
| `配置DeepSeek.cmd` | 可选。通过 Windows 当前账户加密保存密钥，保存后刷新页面。 |

配置保存在 `%LOCALAPPDATA%\RecipeRAG\deepseek.dpapi`，不进入 Git。读取时优先使用环境变量或 `.env` 的非空值。若 8501 已被其他程序占用，脚本会提示并退出。手动启动的服务请回原终端按 Ctrl+C 停止。启动日志位于 `.cache/server.log`。

[查看历史实验、复测明细和 Windows 实测](evaluation/history/README.md)

### 可选在线生成

菜谱页检测到已保存的密钥时默认开启在线生成，可在侧栏关闭。文档页每次进入时默认离线。也可以在侧栏临时输入自己的密钥，或将 `.env.example` 复制成 `.env` 后填写 `DEEPSEEK_API_KEY` 并重启。默认模型为 `deepseek-flash`。在线请求会将问题与命中内容发送给 DeepSeek，可能产生费用。不要发送敏感资料。请仅在可信本机环境运行，应用没有多用户鉴权。

## 实测检索表现

| 查询集 | 检索方式 | 首位命中 | 前三命中 | MRR@5 |
|---|---|---:|---:|---:|
| 新增 50 题 | 离线混合检索，开启别名 | 36/50 | 46/50 | 0.810 |
| 开发集 10 道模糊题 | 原句 | 6/10 | 7/10 | 0.653 |
| 同一开发集 | 回放改写词 | 9/10 | 9/10 | 0.900 |
| 同一开发集 | 回放改写词＋别名 | 10/10 | 10/10 | 1.000 |

开发集参与了别名规则调整。新增 50 题没有调用在线模型，两组难度和执行方式不同，不能据此推断线上准确率。另有两道明确菜名的对照题。[逐题结果](evaluation/results.json)包含所有候选和未命中记录。

```bash
python -m unittest discover -s tests -v
python -m evaluation.run
```

## 项目来源与实现范围

项目起点是 Datawhale [All-in-RAG 第八章](https://github.com/datawhalechina/all-in-rag/tree/df20779771cedf72f74f2c2d83a8a706fe23a605/code/C8) 的父子分块和混合检索方法。本仓库独立实现运行路径，不导入教程仓库代码。扩展包括 CPU 量化推理与向量缓存、DeepSeek 路由、菜名别名匹配、检索对照页、文档问答和可复现评测。

菜谱取自教程整理的 HowToCook 数据，模型使用 Xenova 转换的 BGE 中文量化版。数据、模型和第三方软件保留各自的许可，详见 [来源与许可](LICENSE)。
