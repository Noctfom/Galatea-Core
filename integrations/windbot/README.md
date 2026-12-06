# WindBot 可选集成

WindBot 使用自己的执行器和配套构筑，通过本机协议桥向 Galatea 的 Core 提交响应。三个入口产生的数据如下。

| 入口 | 产生什么 |
|---|---|
| 竞技场 → WindBot 可选受控对局 | 实际 BO1 对局、原始捕获，可选全息录像及独立校验 |
| 发起训练 → WindBot 主训练对手 | 模型自己作出的决策进入 PPO，WindBot 动作作为环境状态变化 |
| 独立模仿学习 | 单独采集或准备专家样本、行为克隆训练、固定换边评测 |

组件可按需安装。普通训练、竞技场和回放可以独立运行。[English summary](#english-summary)

## 运行包与使用

源码检出和源码归档内的 `runtime/` 包含程序和运行配置。Windows 使用 .NET Framework 4.8，Linux 使用 Mono 与系统 SQLite。WebUI 自动选择启动方式。Ubuntu/Debian 的 `bash setup.sh --install-only` 使用当前 Python 环境并安装缺少的运行依赖，`--check` 只检查，`--skip-windbot` 跳过本组件。手动安装 Ubuntu 运行依赖可执行：

```sh
sudo apt-get install mono-runtime libmono-system-data4.0-cil libmono-system-web4.0-cil libmono-system-runtime-serialization4.0-cil libsqlite3-0
```

保留 `WindBot.exe`、配置、依赖程序集、卡组、Dialogs 及其相对目录。Windows 还使用随包的 SQLite 原生库。Linux 使用系统 SQLite 映射。公共程序缺失时，加载器也会查找 `runtime/windows/WindBot.exe` 或 `runtime/linux/WindBot.exe`。`--runtime` 与 `--mono` 可指定程序及解释器路径。旧便携包缺少组件时，可将匹配的运行包解压至项目根目录。

```sh
python main.py windbot --inspect
python main.py windbot --executor Blue-Eyes --windbot-seat 0 --verify
python main.py windbot --executor Blue-Eyes --opponent-executor Blue-Eyes --verify
python main.py windbot --executor Blue-Eyes --model models/your_v4_model.pth --policy-mode deployment --temperature 0.2
python main.py windbot --executor Blue-Eyes --native-deck-source physical:your_pool --games 10 --record-replay
python main.py windbot --executor Blue-Eyes --model models/your_v4_model.pth --record-replay --record-evaluations
```

`--inspect` 列出运行环境及可用执行器。WebUI 中点击“读取/刷新”后，选执行器、对手类型及相应的模型或第二个执行器。原生侧默认镜像 WindBot 构筑，也可通过竞技场的卡组选择器指定物理池、虚拟池、单卡组或权重区间。缺卡或与词表不兼容的构筑会列入跳过说明。

模型策略可选贪心、训练采样（默认 T=1.0），或部署采样（T=0.05～5.0，初始 0.8）。宏询问通过模型 Pass1 为组合评分。结果 JSON 的 `native_policy` 和全息录像记录策略、温度和候选生成标识。P0 先手，默认随机开局，`--seed` 固定 Core 牌序。比较两个模型时使用同一固定发牌计划并交换座位；WindBot 内部选择仍有随机性。[固定发牌评测](../../docs/features.md#windbot-固定发牌棋力评测)

### 初始化次数与校验开销

每场受控对局独立加载原生模型（若选用）并启动 Core。启用 `--verify` 后，实际对局、离线转换和独立重放各初始化一次 Core。因此五场顺利结束并完成校验的对局会看到十五次脚本预加载。后两步按捕获的真实响应运行，无需重新运行 WindBot 或策略网络。

`[WindBot/对局]` 和 `[WindBot/校验]` 标出阶段。结果中的 `seconds` 统计受控会话，前置模型载入和事后校验不计入这个数；`verification_seconds` 单列转换与重放。只需观看时可关闭即时校验，原始捕获保存在 `replays/link_captures/`，全息录像默认写入 `ai_thoughts/`。开启 `--record-replay` 后可在全息回放查看动作和公开事件；`--record-evaluations` 额外记录模型侧状态预测。每席的曲线只有在对应席使用模型时才有数据。

<a id="3154主训练对手"></a>

## 主训练对手

在 **启动与监控中枢 → 发起训练** 勾选 WindBot，刷新兼容执行器，选择训练和留出名单。相同主/额外构筑的别名一起移动。在有多个可用执行器的 Normal/Easy 层级中默认留出一个执行器；NotFinished 和 Test 默认不选。脚本层级是上游分类，实际强度请用对局评估。这里的留出只限制 WindBot 训练对手，其他卡组池或模仿学习仍可能使用相同构筑。

```sh
python main.py train --resume models/galatea_iter_200.pth --additional-iterations 10 --windbot --no_compile
python main.py train --resume models/galatea_iter_200.pth --additional-iterations 10 --windbot --league-weights 0.05 0.15 0.20 0.60 --no_compile
python main.py train --resume models/galatea_iter_200.pth --additional-iterations 10 --windbot --windbot-executor Blue-Eyes --windbot-holdout Albaz --windbot-deck-mode mixed --windbot-mirror-probability 0.6 --no_compile
```

- **联盟份额**。四项依次为 RuleBot、WindBot、历史模型、自对局。默认关闭 WindBot 时为 `0.15/0/0.25/0.60`，开启后为 `0/0.15/0.25/0.60`。自定义份额合计须为 1。默认调度按 Worker 抽选来源；选择“按有效样本配额调度”后，权重对应目标模型动作数，Worker 可在局间换来源。历史池为空时相应份额转入自对局。混合联盟保留 RuleBot 补局，100% WindBot 时只打 WindBot。旧的 `--windbot-rate r` 将其余三项乘以 `1-r`，例如 0.2 对应 `0.12/0.20/0.20/0.48`；它与 `--league-weights` 互斥。
- **每局构筑**。每场从训练名单等概率选择执行器，模型席位随机。默认模式为镜像。`training-pool` 从常规训练池抽模型侧构筑，`mixed` 每场在镜像与常规池之间抽选。`--windbot-mirror-probability` 控制该场条件概率，范围 0～1，混合默认 0.5。它与联盟份额独立。常规池全部不可用时记录失败，不会自动改为镜像。Side 只用于握手及来源记录。
- **接续与统计**。检查点及 `Configuration/WindBot` 保存名单、构筑、运行程序摘要和抽样配置。接续时显式启用 WindBot，并按当前资源检查名单。训练只保存模型自身有效动作；异常局回滚。单局机器人日志位于 `system_logs/windbot/`，主训练默认不录整局。生态大盘通过 `web_data/windbot_history_<run_id>.csv` 分别统计镜像和常规池，展示执行器、先后手、真实胜平负及异常。联盟总体胜率包含完成的 WindBot 对局，普通卡池榜与克制矩阵独立统计。读取旧记录时，只有带对手来源或可识别镜像标记的场次才能单独归类。[TensorBoard 指标](../../docs/tensorboard_metrics.md#11-windbot主训练对手指标)

<a id="3173消息唤醒与启动资源复用"></a>

## 消息唤醒与启动资源复用

随库程序在连接建立、收到完整消息和断开时唤醒等待线程，执行器按队列顺序处理。桥接器将同一次询问前的各帧按顺序一并发送。主训练 Worker 首次使用 WindBot 时准备只读资源，后续各局复用；每局启动独立进程、连接和工作目录。日志中“WindBot 启动”单列资源准备、进程启动和握手，“WindBot 刷新与响应”统计局内交互。Worker 占用和整轮采集秒数包含启动开销。

### Linux多Worker与高编号描述符

连接使用 `selectors.DefaultSelector`，Linux 后端能处理高编号 socket。Torch 共享张量可使主训练 Worker 的描述符编号高于竞技场。若旧安装报告 `filedescriptor out of range in select()`，检查实际加载的桥接器是否仍调用 `select()`；放宽 `ulimit` 无法解除 `select()` 自身的编号限制。[Linux select](https://man7.org/linux/man-pages/man2/select.2.html) · [Python selectors](https://docs.python.org/3.12/library/selectors.html)

## 接口归属与运行边界

Core 管理对局、可见性、动作和采集。WindBot 适配器管理本机房间、执行器和进程生命周期。会话合同由 `../duel_session.py` 定义，包含会话 UUID、单调请求编号和物理响应者。YGOPro 客户端按顺序响应同一时刻的一次询问。断线或超时会终止本局并回收对应进程。受控端校验回环连接、房间口令和实际提交的构筑。

### Link 玩家视角中的派生查询接口

`../player_view.py` 负责 Start、区域/单卡刷新和玩家可见字段。客户端只接收本席合法信息。私有确认和错过时点按接收者分流，Type 2 的子类型 4 发给报文所指玩家的另一席，子类型 11 发给双方，对外桥过滤 Type 160 卡片提示。原始捕获另行保存 Core 块和实际响应。仅客户端见到的 Start、UpdateData、UpdateCard 等宿主消息归入 `player_view`，不能据此声称完整重放。[玩家视角与数据来源](../../docs/core_trajectories.md)

### 原始重放与学习标签等价性

例如 Type 15 要求从八张牌中选两张时，`02 07 00` 和 `02 00 07` 选中相同两项。重放向 Core 提交原始字节。[`response_label_bytes(adapter, response, prompt_type, payload)`](../duel_session.py) 为各来源生成标签比较键。WindBot 专家席使用 `windbot_select_card_set_v1`：先检查数量、索引边界、重复项及取消权限，再按已用物理索引的集合匹配。相同卡密的不同个体保持可区分。适配合同只作用于声明为 WindBot 的席位和对应询问类型。`response_label_adapters` 记录逐席合同，其他询问按各自的顺序规则比较。

合格的完整原始捕获可在独立模仿学习中准备，也可执行 `python main.py replay-ingest PATH --source link` 单独检查。旧规范轨迹若没有适配声明，仍按原字节规则比较。需要重建标签时，使用原始捕获重新生成规范文件及质量/划分清单。精确重放独立核对原始输出、动作和观测摘要。专家的合法组合若超出候选生成预算或 120 个策略槽位，原生模仿数据可跳过该标签；状态失效会排除整局。离线专家池采用均匀先验。模仿学习、评测以及用 `train --init-from` 将 BC 权重接入新的 PPO 分支均须显式启动。[独立模仿学习](../../docs/core_trajectories.md#3153独立模仿学习工作流)

## 上游来源与许可证

上游为 [IceYGO/windbot](https://github.com/IceYGO/windbot)，源码固定在 `master` 的 `dec0535f8669dca01457a898890a968139711b19`，`vendor/` 保存源码和 [MIT 许可证](vendor/LICENSE)。分发时保留上游版权 `Copyright (c) 2015-2017 IceYGO` 与依赖通知。消息唤醒适配涉及 `Program.cs` 和 `YGOSharp.Network/BinaryClient.cs`。修改记录及固定版本摘要见 [UPSTREAM.json](UPSTREAM.json)，运行文件摘要见[运行包清单](runtime/manifest.json)。

## 源码与 Git 管理

Galatea 的适配代码位于 `bridge.py`、`runtime.py`、`session.py` 和 `training.py`。提交时区分上游快照导入、上游更新与 Galatea 适配。`runtime/` 公共程序、配置、依赖、卡组与通知按名单入库，Git 属性保留原始字节。`build/`、上游 `bin/obj`、调试文件和嵌套 `.git` 排除在版本管理之外。

便携包默认只带适配代码。使用 `build_portable_package.py --with-windbot` 可携带源码、运行目录和许可证。维护者在目标机器上通过独立[构建工具](../../windbot_build/README.md)生成、验收运行文件；GKG 模型部署包使用独立格式。

## English summary

WindBot is an optional loopback BO1 opponent. Arena writes full captures and can record model predictions or verify a game. In main training, only the model’s actions supply PPO samples. To learn WindBot’s actions, start the independent imitation workflow.

**Installation and Arena.** Source checkouts include the managed program under `runtime/`. Windows uses .NET Framework 4.8. Linux uses Mono and system SQLite. On Debian/Ubuntu, `bash setup.sh --install-only` installs missing runtime dependencies. Use `--check` to inspect the environment and `python main.py windbot --inspect` to inspect executors. For a portable package, select `--with-windbot` when building or extract the matching runtime archive into the project root. Keep the executable, configuration, assemblies, card lists and Dialogs together. Maintainers can build the runtime with the separate [build kit](../../windbot_build/README.md).

In Arena, refresh the executor and compatible V4 checkpoint lists before selecting an opponent. The native side can mirror the Bot, use a weighted/physical/virtual pool, or use a specific deck. Options for the native model are training sampling at T=1.0, greedy selection and deployment sampling with T=0.05–5.0. Results record the policy, temperature and candidate generation method. `--seed` fixes the Core opening. P0 starts. A paired benchmark swaps seats while preserving the two deals. WindBot may still make randomized choices. [Paired benchmark](../../docs/features_en.md#paired-windbot-strength-benchmark)

Each verified controlled game initializes the Core three times for actual play, conversion and independent replay. For faster viewing, omit `--verify` and check the full capture later. The result’s `verification_seconds` reports the additional time. Captures default to `replays/link_captures/`, holographic replays to `ai_thoughts/`. `--record-replay` saves a holographic replay and `--record-evaluations` adds predictions from the native model.

### Optional main-training opponents

Enable WindBot in the training tab or pass `train --windbot`. League weights are ordered RuleBot/WindBot/history/self. Defaults are `0.15/0/0.25/0.60` with WindBot off and `0/0.15/0.25/0.60` with it on. Supply four weights totaling 1 with `--league-weights`. The default scheduler draws one source per worker. Sample-quota mode targets accepted model decisions and can switch sources between games. The legacy `--windbot-rate r` scales the other three shares by `1-r` and cannot be combined with `--league-weights`. Mixed leagues retain RuleBot coverage unless WindBot has the entire allocation.

The training and holdout rosters update together. Compatible Normal/Easy levels with multiple executors reserve a whole executor and its Main/Extra aliases by default. Unfinished/Test scripts are opt-in. These holdouts apply to WindBot opponents only. The model seat is randomized each game. Mirroring uses the executor’s deck. Choose `--windbot-deck-mode training-pool` for the regular pool, or `mixed` with `--windbot-mirror-probability` to set the per-game mirror probability. WindBot always uses the assigned executor deck.

Checkpoints and `Configuration/WindBot` retain roster and asset identities, weights and deck mode. Enable WindBot explicitly on resume. Bot logs go to `system_logs/windbot/`. The WindBot dashboard separates mirror and pool outcomes by executor and seat. Older mixed records can be separated only when the opponent source or mirror marker identifies them. Supply full captures for expert labels through the independent imitation workflow. A BC checkpoint can initialize a separate PPO branch using `train --init-from` with a fresh PPO optimizer. [Metrics](../../docs/tensorboard_metrics_en.md#11-windbot-main-training-opponent-metrics) · [Imitation workflow](../../docs/core_trajectories_en.md#3153-independent-imitation-workflow)

### Linux Workers and high descriptor numbers

Connections use `selectors.DefaultSelector` to support high socket descriptor numbers on Linux. If an older installation reports `filedescriptor out of range in select()`, check whether its bridge still uses `select()`. Worker slots may hold many shared-tensor descriptors even when standalone Arena games run successfully.

**Capture and labels.** Core owns the session and per-seat observation contracts. The bridge sends visible host-generated updates to each client. Full native capture separately preserves raw Core chunks and responses. Replay submits the original bytes. [`response_label_bytes(adapter, response, prompt_type, payload)`](../duel_session.py) derives the key used to compare expert labels. For a Type 15 choose-many prompt, `windbot_select_card_set_v1` validates the response and compares sets of physical indices at WindBot seats. For example, `02 07 00` and `02 00 07` select the same pair. Captures carry the adapter identity. Unsupported or ambiguous labels cannot supply an expert action. [Core trajectory interface](../../docs/core_trajectories_en.md)

**Attribution.** The pinned source is [IceYGO/windbot](https://github.com/IceYGO/windbot), commit `dec0535f8669dca01457a898890a968139711b19`, redistributed under the [MIT license](vendor/LICENSE) with dependency notices. Local message-wakeup changes, source digests and runtime identities are listed in [UPSTREAM.json](UPSTREAM.json) and the [runtime manifest](runtime/manifest.json).
