# GKG部署包：共享内容与导入规范

> 适用于 Galatea-Core v3.21.24。社区工具和 Link 读取器均可使用本文公开的容器合同。

PTH 的 `net_config.self_style_version` 和 ONNX 的 `galatea.self_style_version` 标明己方构筑的计算方式。缺失或 0 表示只读当前画像，1 表示同时读取开局构筑和当前画像，2 在双路基础上加入己方开局逐卡表示，3 还将可唯一确认的己方额外区特殊召唤候选接入动作门。同一轮次的 PTH 和 ONNX 必须匹配。ONNX 客户端需按[观测修订 27](public_observations.md#visible-history)提供 119 项输入。PTH 若在 `net_config` 中带有 `legacy_turn_fact_layout=absent_v1`，表示仅刷新过资产信息，仍用旧权重布局，读取时须为两条回合属性投影补零。`legacy_chain_fact_layout=absent_v1` 独立标记缺少链节投影的旧权重。载入时按固定初始化恢复入口投影，出口投影清零。

PTH 的 `net_config.opponent_film_version` 与 ONNX 的 `galatea.opponent_film_version` 也必须一致。缺失或 0 表示没有对手分支，1 表示旧场面调制，2 表示按本席可见卡片预测对手开局风格。对手分支版本 2 支持 `self_style_version` 为 1、2 或 3。标准 ONNX 内含预测所需的静态特征，部署时不传对手牌表或真值向量。

## 选择哪一种包

| 导出内容 | 写出的容器 | 读取要求 |
|---|---|---|
| 原有模型、运行资产、可选语义源和142宣言追加池 | GKG4 | 原GKG4读取器或新版Core |
| 上述内容加卡组、重放、说明或预设中的任意文件 | GKG5 | 支持GKG5的新版Core或Link读取器 |

新版Core读取两种格式。没有共享附件时，继续写GKG4；不需要重新打包已有GKG4。
GKG5仅扩展容器，包内模型仍为V4，不要求重新训练或更换模型UUID。
默认包名`Galatea_V4_Pkg_<时间戳>.gkg`中的V4是模型协议，读取时应检查`manifest.json`。

模型主文件、ONNX外置权重、`card_vocab.json`及编译运行资产仍使用原有校验。
知识库/代码向量/索引是可选的接续语义源，三者不能拆开选择。GKG打包不自动重导出ONNX；
需要同步语义时，先使用[资源同步中的ONNX维护入口](code_semantics.md#onnx引擎更新)。

## 在WebUI导出与导入

1. 打开“模型部署与打包”，先选择同一UUID下的模型文件
2. 展开“可选共享内容”，在对应分类中勾选携带，读取本地来源目录；选择整目录或单个文件，重叠选择会去重
3. 说明文档请同时选择相对链接指向的页面和图片。Core 配置页导出的 JSON 可按用途复用，YAML、TOML 等普通预设可作为附件查看
4. 确认附件数量和GKG4/5标识，再生成本地部署包
5. 在“解包与选择性导入”中解包到暂存区，分别选择模型、语义维护组件和共享附件；附件默认不选，可选一类全部文件或逐个选择

只选择附件时，不会安装模型、词表、运行语义或接续源。导入完成后，“最近导入的说明与预设”
可打开文档查看器。UTF-8 Markdown 支持本地链接和图片，其他预设文本按原文显示。
导入本身只保存预设，应用 Core 配置的操作见下文。导入的 Markdown 不执行嵌入 HTML。
PDF和其他较大附件可在本地目录查看；文本预览上限为4 MiB。

## 共享配置预设

在训练启动、普通竞技、WindBot 独立受控对局或卡池调控页展开「导入 / 导出本页配置」，点击「保存当前配置到预设库」。JSON 会保存在项目的 `presets/`，随后可下载。打包时选择这个目录中的文件，作为 GKG5 的 `presets` 附件随模型分发。

接收方先选择导入预设附件，再进入对应配置页面，选择已导入的文件并显式应用。也可上传单独收到的 Core JSON 预设。

| 配置页 | JSON 的 `section` | 应用后的结果 |
|---|---|---|
| 主训练 | `training` | 填入本次训练表单。检查本机模型、卡池和运行参数后，通过启动按钮开始训练 |
| 竞技 | `arena` | 填入本次竞技表单。选择本机模型、对手等资源后，通过启动按钮开局 |
| WindBot 独立受控 BO1 | `windbot_arena` | 填入执行器名称、对手类型、原生侧卡组来源、模型决策策略、局数和种子等。读取本机兼容执行器，核对原生模型和选项后启动对局 |
| 卡池调控 | `deck_pools` | 替换本机全局权重表与虚拟池配方。虚拟池保留原名，配方内的物理池按下述规则对应。卡组文件通过 `decks` 分类共享 |

配置 JSON 使用 `format: "galatea.core.config"`、`version: 1`、`section` 和对象类型的 `settings`。模型、外部程序和机器专属路径由接收方在本机选择。普通 YAML、TOML、TXT 等预设仍可查看原文。

### 随包卡组怎样对应

例如，竞技预设引用 `烙印池/构筑.ydk`。接收方本机已有该池和这份卡组时，优先使用本机卡组。如果本机缺少指定卡组，选择从该 GKG 已导入的预设时，Core 会读取同包导入清单，查找原池名和文件名。唯一匹配时使用实际安装位置，例如 `decks/GKG_…/构筑.ydk`。选整个物理池时，优先使用同名本机池，否则使用同包中可唯一对应的物理池。只打包或导入部分 YDK 时，该池可选范围也只有已导入的部分。

竞技预设遇到来源缺失或匹配不唯一会提示。卡池调控预设还会按相同规则对应全局权重和虚拟池配方里的物理来源；尚未安装、也无对应附件的池名可保留，安装卡组后才能使用。单独上传的 JSON 没有关联的 GKG 导入清单。如需复用已安装包内的卡组映射，请在配置页选择已导入的预设文件。

## 文件会存到哪里

每次导入按包名、模型引用和附件清单生成稳定的包分组。同一包重复导入时，相同内容复用；
已有文件内容不同则报告冲突，不覆盖。附件安装失败会回收本次新增文件，保留此前已导入的内容。
这是附件自身的处理规则，不表示模型、根资产和附件之间存在一个整包事务。

| 分类 | 包内相对路径示例 | Core导入位置与行为 |
|---|---|---|
| `decks` | `content/decks/烙印池/构筑.ydk` | `decks/GKG_<包分组>__<原目录标识>/构筑.ydk`；每个原目录建立独立物理池，同名卡组不会混到一起 |
| `replays` | `content/replays/holographic/Game1.json` | `ai_thoughts/GKG_<包分组>_<路径标识>_<原名>.json`，进入现有全息回放列表 |
| `replays` | `content/replays/raw/link_captures/duel.core.jsonl.gz` | `replays/imported/<包分组>/link_captures/duel.core.jsonl.gz`，保留原始字节 |
| `documents` | `content/documents/README.md` | `deploy_packages/imported/<包分组>/documents/README.md`，保留文档相对目录 |
| `presets` | `content/presets/deployment.yaml` | `deploy_packages/imported/<包分组>/presets/deployment.yaml`。Core 配置 JSON 可在对应页面应用 |

卡组导入不覆盖`global_weights.json`或`virtual_pools.json`。新增物理池沿用现有默认权重规则，
可能参与后续随机抽样，可在资产与卡组管理中调整。YDK扩展名在导入时统一为小写以适配现有加载器，
原包内路径保留在导入清单中。可在资产与卡组管理页预检卡组所需的 CDB、词表和 Lua 脚本。

原始录像的存储不等于新增格式解析器。能否转换和用于模仿学习，继续由现有录像入口按格式和完整性判定；
本次导入不会启动训练，也不会把原始轨迹自动送入PPO或BC。

导入清单自动写入`deploy_packages/imported/<包分组>/contents.json`，记录模型引用、原包内路径、
实际落点、大小和摘要。它无需手工维护；清理解包暂存区不会删除已导入文件。

## GKG5文件与清单合同

`.gkg`仍是ZIP。原GKG4模型和运行资产保持根目录布局，只有附件进入`content/`：

```text
manifest.json
galatea_iter_200.onnx
galatea_iter_200.onnx.data
card_vocab.json
semantic_lookup_v1.json
semantic_lookup_v1.npz
content/decks/烙印池/构筑.ydk
content/replays/holographic/Game1.json
content/replays/raw/duel.yrp3d
content/documents/README.md
content/documents/images/example.png
content/presets/deployment.yaml
```

完整清单沿用模型身份和协议字段，新增字段如下。示例摘要对应UTF-8文本
`#main\n100\n#extra\n!side\n`的23个字节：

```json
{
  "package_format_version": 5,
  "optional_content": {
    "format_version": 1,
    "files": [
      {
        "category": "decks",
        "path": "content/decks/Pool/A.ydk",
        "relative_path": "Pool/A.ydk",
        "size": 23,
        "sha256": "6969174311fe19974964da39551c0f1bdd8ff0d70ac639272f79cacda4fdc77d"
      }
    ]
  }
}
```

- `category`只能为`decks`、`replays`、`documents`、`presets`；`path`必须以对应的`content/<category>/`开头，`relative_path`必须等于余下路径
- `size`是未压缩字节数，`sha256`是实际入包字节的64位小写十六进制摘要；读取器应逐文件核对，不把校验和当作发布者签名
- GKG4不声明`optional_content`；GKG5要求附件清单格式1及非空文件列表。未声明的附件、缺失文件、摘要错误或未知附件格式不能导入
- 文件名支持中文、空格和相对目录；拒绝绝对路径、父目录、反斜杠、控制字符、跨平台保留名、符号链接、目录联接和大小写/Unicode等价路径冲突
- 模型和根资产仍使用原单层文件名规则。新包不允许把其他嵌套路径伪装成模型或协议资产
- 当前附件最多16,384个；GKG5总成员上限16,640，GKG4仍为256。展开总量64 GiB、单文件32 GiB；GKG5清单32 MiB，GKG4清单2 MiB，保留原压缩比限制

全息回放使用`replays`分类下的`holographic/`前缀且为JSON；原始文件推荐使用`raw/`前缀。
Core对其他`replays`相对路径按原始文件归档。说明允许Markdown、TXT、PDF和常见图片；
预设允许JSON、YAML、TOML、INI、CFG、TXT，不作为脚本执行。

## Core API与Link读取器

API位于[model_artifacts.py](../model_artifacts.py)，不新增独立运行模块：

```python
from model_artifacts import create_deployment_package, install_deployment_content

create_deployment_package(
    "deploy_packages/Shared.gkg", "models", ["galatea_iter_200.onnx"],
    package_name="Shared",
    optional_files={
        "decks": {"Pool/A.ydk": "decks/Pool/A.ydk"},
        "documents": {"README.md": "model_docs/README.md"},
        "presets": {"deployment.yaml": "presets/deployment.yaml"},
    },
)

# 在解包、核验后，只安装选中的附件
install_deployment_content(
    "deploy_packages/unpacked/Shared", ".",
    selected_paths=["content/documents/README.md"],
)
```

`discover_deployment_content`供文件选择使用；`safe_extract_zip`和`validate_deployment_package`
分别负责有界解包与完整核验；`plan_deployment_content_import`预览落点和已有文件状态。
`optional_files`由调用者显式提供“分类→相对路径→本地来源”，打包器不自动扫描并加入其他目录。

Link读取器可以按同一ZIP/JSON合同实现附件展示和选择导入，无需运行Core训练或语义生成流程。
它需识别GKG4/5、保留模型身份校验、验证附件清单和字节，并自行决定本地存储位置。
Core JSON 预设使用上文的配置域和值结构，其他读者可将预设作为普通附件展示。
