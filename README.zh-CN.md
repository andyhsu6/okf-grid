# okf-grid

[English](README.md) | 简体中文

`okf-grid` 是一个独立运行、基于 SQLite 的 **Open Knowledge Format (OKF) v0.3** 结构化知识库引擎与 MCP Server。它将结构化知识卡片、只读原始参考语料与可一键重建的本地混合索引保持同步，并通过 CLI 与 MCP 协议向命令行工具和多个 AI Agent 安全暴露。

> **独立开源实现声明**：`okf-grid` 是基于 MIT 协议发布的 Open Knowledge Format v0.3 规范独立实现，与规范原作者无隶属或背书关系，且不包含任何上游代码。

## 三层解耦架构

每个知识库（Vault）都按三层物理分离，确保原始参考语料不可篡改、索引缓存可随时重建且零数据丢失：

| 层级 | 路径 | 职责 |
| :--- | :--- | :--- |
| 原始层（Raw） | `raw/` | 只读原始参考资料，附带仅追加写入的 `manifest.json` 内容哈希清单 |
| 权威层（Wiki） | `wiki/` | 符合 OKF v0.3 规范的结构化概念卡片（Markdown + YAML Frontmatter） |
| 派生层（Index） | `.index/` | 可一键重建的 SQLite WAL 本地索引缓存（`rjieba` FTS5 与可选 ONNX 分区向量） |

引擎将 `raw/` 视为只读真源，仅在 `wiki/` 下写入受门禁保护的 OKF 页面，并可随时丢弃重算 `.index/`。页面通过 `sources` 中的 `raw://project/path` URI 引用原始语料。

## 安装

`okf-grid` 需要 **Python 3.12 及以上版本**。

```bash
# 使用 uv（推荐）
uv add okf-grid
uv run okf-grid --help

# 使用 pip
pip install okf-grid
okf-grid --help
```

从本地源码仓开发安装：

```bash
uv sync
uv run okf-grid --help
```

**Intel Mac 说明**：`onnxruntime` 官方未发布 macOS `x86_64` 预编译 Wheel，因此本地语义向量为可选能力。`okf-grid` 会自动检测运行环境并优雅降级为纯 FTS5 关键词检索；也可在 `.okf-grid.yaml` 中显式关闭向量或按子目录配置 `raw_index_mode`：

```yaml
embedding_enabled: false
raw_index_mode:
  cold-books: fts_only
```

所有核心读写、Schema 校验与检索功能在无向量模型时均可完整工作。

## 快速上手（CLI）

```bash
# 1. 初始化新知识库（自动生成 wiki/、raw/、schemas/、.okf-grid.yaml 与 .gitignore）
okf-grid init my-vault

# 2. 在 wiki/ 与 raw/ 中加入内容后构建本地索引
okf-grid reindex --kb my-vault

# 3. 执行 OKF 合规体检，或探测上游 OKF 规范与标签版本漂移
okf-grid lint --kb my-vault
okf-grid spec-check --kb my-vault

# 4. 为页面追加人工签核记录（human: verified）
okf-grid sign "wiki/shared-lore/figures/lin-su.md" --kb my-vault

# 5. 将既有 Bundle 无损迁移至目标 OKF 版本
okf-grid migrate --to 0.3 --kb my-vault
```

`--kb` 可省略：省略时按以下顺序自动发现 Vault 根目录：

1. 显式传入的 `--kb <path>` 参数
2. 环境变量 `OKF_GRID_KB`（纯空白值视为未设置）
3. 逐级向上查找含 `.okf-grid.yaml` 或 `wiki/index.md` 的最近父目录
4. 用户级 `~/.config/okf-grid/config.yaml` 中的 `default_vault`（尊重 `XDG_CONFIG_HOME`）
5. 以上均未命中时明确报错，并列出已检查的位置

因此在 Vault 任意深层子目录都可以直接运行命令，无需重复指定 Vault 路径。
`service status` 与 `service uninstall` 完全不需要 Vault，可在任意工作目录执行。

### 导入外部语料（`okf-grid ingest`）

`ingest` 从 Git 仓库或本地目录拉取语料，拼装为 `raw/` 下的文档并分批建立索引。
该能力仅在 CLI 提供，绝不注册为 MCP Tool。

```bash
okf-grid ingest corpora/example.yaml --dry-run        # 预演，不写任何文件
okf-grid ingest corpora/example.yaml --batch-size 20  # 正式执行
okf-grid ingest corpora/example.yaml --no-reindex     # 仅落盘，不建索引
okf-grid ingest corpora/example.yaml --json           # 输出机器可读报告
```

清单模板如下（请替换为自己的语料来源）：

```yaml
version: 1
project: example-corpus
# subdir: editions                  # 可选，相对 raw/<project>/
source:
  type: git_sparse                  # 也可用 local_dir（path: ../my-corpus）
  repo: https://example.com/texts.git
  ref: v1                           # 可选分支或标签
  root_path: texts                  # 可选仓库内子目录
items:                              # 一级条目名称或通配模式
  - "*"
exclude:
  - ".DS_Store"
assembler:
  type: merge_subdirs_to_md         # 也可用 copy_as_is
  file_pattern: text.txt
  fallback_pattern: "*.txt"
  ignore_files:
    - "sources.txt"
  metadata_file: "sources.txt"
  sort: natural
  heading_level: 2
indexing:
  mode: auto                        # auto | raw_fts | both | none
  batch_size: 40
```

`ingest` 绝不覆盖已存在的文件或已登记在 `raw/manifest.json` 中的路径，这些文件会计入
跳过统计。建议先以 `--dry-run` 查看命中条目数与预计写入字符数。

更多常用命令：

- `okf-grid index-gen` — 根据当前磁盘卡片重新生成根 `wiki/index.md` 目录（保留原有 frontmatter）。
- `okf-grid serve --transport streamable-http|stdio` — 启动 MCP Server（详见下文）。
- `okf-grid service render|install|uninstall|status` — 生成或管理跨平台常驻守护进程（macOS `launchd` LaunchAgent / Linux `systemd --user`）。

## MCP 集成

`okf-grid` 原生提供 MCP Server，支持以常驻无状态 Streamable HTTP 守护进程方式供多个 AI 客户端共享：

```bash
okf-grid service install --kb my-vault      # 安装 LaunchAgent 或 systemd --user 服务
# 或在前台直接启动：
okf-grid serve --transport streamable-http --host 127.0.0.1 --port 18765 --stateless
```

也支持按客户端零配置启动 `stdio` 模式：

```bash
okf-grid serve --kb my-vault --transport stdio
```

服务对外暴露 **8 个 MCP 工具**：

| 工具名 | 用途 |
| :--- | :--- |
| `wiki_search` | 对 `wiki/` 页面执行三路混合检索（别名精确置顶 + FTS5 + 分区向量 RRF） |
| `wiki_query_cards` | 使用白名单结构化过滤 DSL 按卡片列与 `attrs.<key>` 精确查询与投影 |
| `wiki_get_page` | 读取单张卡片完整元数据、正文、`sha256`、信任等级与正反链（自动跟踪 `superseded_by`） |
| `wiki_search_raw` | 在只读 `raw/` 原始语料中执行混合检索并返回起止行号切片 |
| `wiki_raw_coverage` | 统计各项目 `raw/` 文件被 `wiki/` 引用覆盖情况 |
| `wiki_upsert_page` | 经过 OCC、双层 Schema、别名防重、双轨溯源与 `length_drop` 门禁创建或更新单页 |
| `wiki_lint` | 执行 OKF v0.3 合规与知识库一致性体检（可选调用外部校验器） |
| `wiki_reindex` | 按作用域（`wiki` / `raw_fts` / `raw_vec` / `all`）增量或全量重建索引 |

以及 **3 个 JSON Schema 资源**：

- `schema://list`
- `schema://canonical/{type_name}`
- `schema://domain/{project}/{type_name}`

## Obsidian 集成

仓库内置了开箱即用的 Obsidian Shell Commands 插件配置模板：[`src/okf_grid/templates/obsidian/shell-commands-sign.json`](src/okf_grid/templates/obsidian/shell-commands-sign.json)。配置快捷键后将执行：

```bash
okf-grid sign "{{file_path:relative}}" --kb "{{vault_path}}"
```

在 Obsidian 当前打开的笔记上按下快捷键即可写入一条 `human:` 人工签核记录。将该模板合并到知识库 `.obsidian/plugins/obsidian-shellcommands/data.json` 并在 Obsidian 设置中绑定快捷键即可使用。

如需在不修改 `wiki/` 正文、不写入越界图片链接的前提下预览 frontmatter `sources` 中挂载的 `raw://` 图片附件，可将可选零构建伴生插件 [`integrations/obsidian/okf-raw-assets/`](integrations/obsidian/okf-raw-assets/) 复制到知识库 `.obsidian/plugins/` 目录并在 Obsidian 第三方插件中启用 **OKF Raw Assets Preview**（需以包含 `wiki/` 与 `raw/` 的知识库根目录打开）。

## 公开示例库

[`examples/demo-bundle/`](examples/demo-bundle) 提供了一个完全虚构、脱敏的 OKF v0.3 示例知识库，可直接用以下命令做严格校验：

```bash
okf-grid lint --strict --kb examples/demo-bundle
```

该示例库同样通过上游 Open Knowledge Format 官方校验器（`validate.py --strict examples/demo-bundle/wiki`）的零错误零告警检查。

## 开源协议

[MIT](LICENSE)
