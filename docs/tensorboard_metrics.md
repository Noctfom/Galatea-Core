# TensorBoard 指标手册

> 适用于 Galatea-Core 的模型协议 V4。
> 面向使用者和开发者：说明每项图表的功能、纵轴、记录位置和趋势含义。
> [English](tensorboard_metrics_en.md)

主 PPO 的 Scalars 面板按来源、对手、模型更新和预测任务分组。可见图表取决于训练配置与该轮样本。规划分布在 Histograms，启动配置、运行中生效的调整以及逐轮对手风格明细在 Text。卡组与 WindBot 执行器有各自的胜率序列，独立模仿学习的 10 个标量记在单独的运行中。

| 分组 | 回答的问题 |
|---|---|
| League / Deck_WinRates | 训练内对哪些对手、用哪些卡组更容易赢？ |
| Rollout | 一局获得多少奖励、进行多少操作、如何结束？ |
| Auxiliary_Targets | 实际采集的数据能提供多少监督标签、发生过哪些事件？ |
| Auxiliary_Train | 给定当前状态和本次动作，能否预测其后果？ |
| Planning | 不预先指定动作时，能否形成对未来资源和结果有用的表示？ |
| Train / PPO_Update | 策略和值如何更新，实际用了多少样本，是否触及保护边界？ |
| Opponent_Style_Current | 根据可见卡片预测对手开局构筑，能否胜过历史均值？清空卡片线索后误差会增加多少？ |
| Opponent_Opening | 训练席按常规方式预测、关闭构筑 FiLM 或获得真实开局风格时，各有多少完成局、胜率如何？ |
| Performance / Configuration | 时间花在哪里，实际按什么训练参数运行？ |
| Collection | 各来源实际提供多少有效样本，每个Worker秒产出多少，是否出现采集失败？ |
| Imitation（独立 run） | 策略是否更愿意选择专家动作，对留出示范的拟合是否改善？ |

快速跳转：[记录规则](#1-记录位置横轴与读图规则) · [对局胜率](#2-league训练内对局胜率) · [采集结果](#3-rollout采集结果与终止情况) · [标签覆盖](#4-auxiliary_targets标签覆盖与事件分布) · [辅助预测](#5-auxiliary_train结构化预测学习) · [目标规划](#6-planning目标隐变量与策略接入) · [训练更新](#7-train当前小批的-ppo-联合更新) · [更新保护](#8-ppo_update整轮更新控制与实际复用) · [耗时与配置](#9-performance-与-configuration) · [独立模仿](#10-独立模仿学习指标) · [WindBot](#11-windbot主训练对手指标) · [对手风格与空输入对照](#12-局内对手风格预测)

## 1. 记录位置、横轴与读图规则

### 文件与界面

- 文件位于 `runs/<模型前缀>_<启动日期-时间>/events.out.tfevents.*`。每次启动创建新目录；恢复训练继承 iteration 和 train_step，不保证横轴从零开始。前缀相同不代表模型 UUID 相同。
- WebUI：**训练流形图 → 启动 TensorBoard**。标量在 Scalars，规划分布在 Histograms / Distributions，启动参数在 Text 的 `Configuration/PPO`。
- 单独启动可用 `python -m tensorboard.main --logdir ./runs`。多次恢复训练的文件应先按 run 分开核对，再比较连续步数。
- 入口源码：[SummaryWriter 与配置文本](../trainer.py#L1195)、[WebUI TensorBoard 模块](../app.py#L5323)。

### 频率与统计单位

| 分组 | 横轴 Step | 写入频率 | 每个点的统计范围 |
|---|---|---|---|
| `League_Overall/*`、`League_Self/*`、`League_Opponent/*` | 采集轮次 iteration | 每轮采集后 | 汇总成功读入的 Worker 对局计数，不是整个训练的累计胜率 |
| `Rollout/*` | iteration | 每轮采集后 | 有效对局计数或对局平均值，详见第 3 节 |
| `Auxiliary_Targets/*` | iteration | 每轮合并后 | 本轮有效训练样本行上的标签审计，不是对局比例 |
| `Train/*`、`Auxiliary_Train/*`、`Planning/*` | 累计优化器更新数 train_step | 每 20 次更新位置 | 当前一个 mini-batch 的诊断，不是整轮平均 |
| `Planning_Histograms/*` | train_step | 每 200 次更新位置 | 当前批规划向量，或当前模型的门参数 |
| `PPO_Update/*` | iteration | 每轮 PPO 后 | 所有被检查小批的摘要，以及实际完成的优化器更新 |
| `Performance/*` | iteration | 每轮对应阶段后 | 完整采集/更新耗时及提交样本吞吐 |
| `Collection/{source}/*` | iteration | 每轮合并后 | 各来源有效行数、占用时间与Worker分配；无样本也写零 |
| `Opponent_Style_Current/*` | iteration | 拟合指标按轮，留出指标每十轮评估 | 拟合使用更新前的预测头，留出使用更新后的预测头，多个时点按局等权 |
| `Opponent_Opening/*` | iteration | 启用对手开局分组且收到分组记录时，按轮汇总 | 只统计训练席提交过样本且收到 Core 终局的对局，分组规则见第 12 节 |
| `Configuration/PPO` | 启动时 train_step | 每次启动一次 | JSON 文本：本次 PPO 配置与实际优化器学习率 |
| `Configuration/Runtime` | iteration | 启动时 | 实际网络规模、接续来源与采集配置 |
| `Configuration/Runtime_Update` | iteration | 实际应用修改时 | 动态调整的内容与生效轮次 |
| `Performance_Details/Collection` | iteration | 每轮采集完成后 | 采集各阶段、来源耗时与计算图使用情况的文本汇总 |

`train_step` 仅在实际优化器更新成功后递增。诊断条件在更新前判断：第一个点可以是 Step 0；若 FP16 溢出导致更新跳过，同一步可能重复写点。梯度范数在反向、AMP unscale 后测量，**记录的是裁剪前范数**；损失/预测对应本次更新前的前向。

深色 Smoothed 是 TensorBoard 的显示平滑，浅色和 Value 是原始写入值。不要把平滑后的 `Epochs_Completed=1.44` 理解为完成了 1.44 个整 epoch；原始值是整数。也不要把纵轴自动缩放后的剧烈抖动当成大幅变化，例如 coverage_next 从 0.9997 到 0.9999 只差 0.02 个百分点。界面显示方式见 [TensorBoard 官方说明](https://www.tensorflow.org/tensorboard/get_started)。

### 术语与纵轴单位

- **轮次 iteration**：一次采集和随后的 PPO 更新。**小批 mini-batch**：一次优化器更新处理的样本行；一轮包含多个小批。**epoch**：遍历本轮数据一次。
- **样本行**：一个被保留的训练决策。**对局**：一次完整决斗。一局可产生很多行，双方决策和 Core 消息也不是同一计数单位。
- **比例/准确率**：0.8 表示相应分母的 80%。coverage 是“有标签”，Accuracy 是“预测正确”，WinRate 是“实际赢局”，三者不能互换。
- **Loss（损失）**：训练用的误差分数，不是奖励。BCE 衡量多个是/否预测；交叉熵衡量类别预测；Smooth L1 衡量数值预测与目标的差距。比较相同任务、归一化方式和数据分布时，通常越低表示拟合越好。它没有通用的“合格线”，也不等于平均错了多少 LP、多少张卡或多少回合。
- **RMS / Std / 梯度范数**：分别表示数值整体幅度、不同样本间的变化程度、参数受到的更新信号强度；都不是百分比。梯度裁剪限制过大的更新信号，图表仍记录裁剪前的值。
- **秒 / 行每秒 / nats**：分别用于耗时、训练样本吞吐和策略熵。除明确标注的计数与时间外，网络幅度和归一化误差不使用游戏原单位。

例如 `coverage_terminal=0.8` 是 80% 的训练行有终局标签，`Terminal_Accuracy=0.8` 是有效行中 80% 的终局分类预测正确，`RuleBot=0.8` 才是该轮对 RuleBot 的胜局占比。读取趋势前先确认是哪一种。

### 常见曲线形态

| 想判断什么 | 可以支持该判断的走势 | 解读前核对 |
|---|---|---|
| 固定对手下的棋力改善 | 同牌表、发牌和决策模式，交换先后手后，跨多个种子的净胜局增加 | 训练面板会混入执行器与卡池变化。WindBot 同模式跨轮胜率用总胜局数除以总完成局数 |
| PPO 是否仍在学习 | 每轮 `Optimizer_Updates` 持续大于零，有一定样本复用，KL 与裁剪比例有界波动 | 每轮早停和多次成功更新可以同时发生。若更新数反复接近零，再查触发时的 KL、学习率和旧动作概率 |
| 辅助任务的拟合改善 | 覆盖率和类别分布相近时，损失降低，少数类或留出样本也改善 | 标签减少、零目标增多、某一类别占比升高，都能制造好看的损失或准确率 |
| 单位时间获得更多训练数据 | 同配置下，每小时实际接纳的决策数上升，各来源欠额没有持续扩大 | 采集行/秒只覆盖采集阶段。比较整轮效率时，将总接纳行数除以包括 PPO 在内的实际耗时 |

## 2. League：训练内对局胜率

相关实现见 [联盟统计](../trainer.py#L2343) 和 [Worker 对局结算](../worker.py#L448)。参阅[联盟训练机制](architecture.md#联盟训练机制)、[竞技场固定基准与推理模式](features.md#启动与监控中枢)。

以下纵轴均为 **胜局数 / 计入该组的对局数**，范围 0～1。First/Second 按训练席 `train_p_id` 的先后手划分。下表计入训练席有提交样本的常规预测局和关闭构筑 FiLM 的对局，排除获得对手真实开局风格的对照局（`Oracle`）。平局与可信截断只计入分母，异常局回滚后不提交。WindBot 专项胜率的分母另见第 11 节。

| 图表 | 分组与纵轴含义 | 走向与限制 |
|---|---|---|
| `League_Overall/WinRate_Total` | 所有计入联盟对局的混合总胜率（含 WindBot） | 上升是混合训练环境改善；对手比例变化也会影响结果 |
| `League_Overall/WinRate_First` | 混合对手中的先手胜率 | 与后手比较时需同时核对卡组、对手和样本量 |
| `League_Overall/WinRate_Second` | 混合对手中的后手胜率 | 高于先手不自动说明身份错标，也可能是环境或卡组偏向 |
| `League_Self/WinRate_Total` | 对本轮当前权重副本的胜率 | 在双方/座位/卡组对称且无截断时应接近 0.5；不是必须持续上涨的棋力曲线 |
| `League_Self/WinRate_First` | Self 对局中的先手胜率 | 用于观察座位差异；有限采样允许偏离 0.5 |
| `League_Self/WinRate_Second` | Self 对局中的后手胜率 | 同上；截断、双方推理路径和卡组不对称也能造成差异 |
| `League_Opponent/Historical_AI` | 对本模型历史池的胜率 | 池会随检查点更新，基准不是固定不动的对手 |
| `League_Opponent/RuleBot` | 对规则机器人胜率 | 衡量对此规则策略的适应，不等于对真人/其他模型的胜率 |

对应分组没有计入任何对局时，本轮不写该组胜率。旧记录可能以 0 表示空组。比较多个轮次时，按各轮有效局数加权，缺少分母时无法从这些曲线还原精确总胜率。

`Deck_WinRates/{卡组}_Total/First/Second` 只统计本轮有胜负的普通卡池对局，排除 WindBot 与真值组。某副卡组无对应对局时不写该分项。数千张 cards 指的是数千条 TensorBoard 指标序列。

## 3. Rollout：采集结果与终止情况

本节的奖励、长度和终止统计覆盖所有提交样本的组，包括真值组。耗时、提交步数和 PPO 更新也保留这些样本。参阅[采集汇总](../trainer.py#L2365)、[Worker 奖励与 GAE](../worker.py#L129)、[训练流程](architecture.md#训练流程)、[PPO 更新控制](quickstart.md#ppo-更新控制)。

| 图表 | 纵轴与记录方式 | 走向与限制 |
|---|---|---|
| `Rollout/Average_Reward` | 已合并的有效单局总奖励之和 ÷ 对局数，包含零奖励 | 相同对手分布下上升表示平均回报提高，可用同组胜率区分终局奖励与步奖励的影响 |
| `Rollout/Average_Length` | 有效对局的实际 ep_steps 之和 ÷ 对局数 | 在同类对手下，长度下降并伴随胜率上升支持更快取胜。超时率上升或短败增多也会缩短对局 |
| `Rollout/Timeout_Rate` | 可信非终局截断局数 ÷ 计入的总局数，每局计一次 | 结合步数上限、Worker 预算和真实完成局数判断上升原因，异常回滚另计 |
| `Rollout/Deadlock_Rate` | Worker 的 deadlocks 计数 / 总计入对局数 | 当前异常局通常在此计数前回滚；零线不能证明没有异常或死锁 |
| `Rollout/Draw_Rate` | Worker 的 draws 计数 / 总计入对局数 | 观察真实平局类结算；不包含所有非终局截断或异常回滚 |

单局奖励是训练方轨迹的 **step_reward 总和 + final_reward**，不是折扣回报。当前也并非严格“只有胜负奖励”：

- 正常胜利在不超过 50 回合时为 +1，超过 50 回合胜利为 +0.05；失败为 −1，平局/非终局截断的终局部分为 0。
- 超过 40 回合的模型决策步 −0.0001；单回合超过 300 个模型决策步额外 −0.0005。
- 相同场面、相同候选的无进展重复达到阈值会扣 −0.005，Cancel/Unselect 阈值为 5，其他为 10；Retry 可扣 −0.001。这不是按“进行了多次材料选择”统一惩罚。
- 辅助/规划 Loss **不是奖励**，不会把预测准确率转换成额外胜局或额外 Reward。

`ep_steps` 在 Self/Hist 场次累计双方模型决策。RuleBot/WindBot 对手的操作采用不同计数口径。平均长度随对手构成改变。异常局通常在结算之前回滚，`Deadlock_Rate` 长期为零时，仍可用 Worker 错误日志和 `Collection/{source}/Aborted_Games` 核实失败情况。

## 4. Auxiliary_Targets：标签覆盖与事件分布

记录：[trainer.py 标签审计](../trainer.py#L2386)；计算：[summarize_auxiliary_targets](../auxiliary_targets.py#L357)；原事件：[event_history.py](../event_history.py#L326)。相关功能：[事件与公开提示](public_observations.md)、[网络与辅助目标](architecture.md#开局构筑与卡组编码)。

前四项分母是本轮合并的训练样本行数；后五项分母是其中 **NEXT_DECISION 标签有效的样本行数**。纵轴都是 0～1 的比例，不是预测准确率，不直接参与奖励。

| 图表 | 纵轴含义 | 走向与限制 |
|---|---|---|
| `Auxiliary_Targets/coverage_next` | 能找到本次动作到下一决策/Retry/真实终局边界的行比例 | 接近 1 有利；少量未闭合尾部允许缺失 |
| `Auxiliary_Targets/coverage_chain` | 有可靠连锁末未来摘要的行比例 | 只有符合连锁上下文的样本有此目标；约 0.4 不代表丢了 60% 解析 |
| `Auxiliary_Targets/coverage_turn` | 有可靠回合末未来摘要的行比例 | 上升表示标签更完整；截断尾部可使其略低于 1 |
| `Auxiliary_Targets/coverage_terminal` | 有真实 Core 终局未来/胜负标签的行比例 | 不能解释为正常结束对局比例；一局会贡献很多行 |
| `Auxiliary_Targets/retry_rate` | 有 RETRY 结果位的即时有效行比例 | 持续升高需排查响应/解析；接近零是有利证据，不等于无所有错误 |
| `Auxiliary_Targets/cancel_rate` | 有 CANCELLED 位的即时有效行比例 | 合法取消也计入；不包含所有 Decline/完成选择；上升不自动代表无意义循环 |
| `Auxiliary_Targets/state_changed_rate` | 有 STATE_CHANGED 位的即时有效行比例 | LP、区域数量、连锁深度变化或出现转移消息可置位；不是“战术进展成功率” |
| `Auxiliary_Targets/negated_rate` | 转移中有 CHAIN_NEGATED 位的行比例 | 可能涉及双方及对应连锁，不是 AI 成功交康率；极低值通常是稀疏标签 |
| `Auxiliary_Targets/disabled_rate` | 转移中有 CHAIN_DISABLED 位的行比例 | 与发动无效不是同一标签；同样不能直接判断对局能力 |

事件位可以同时为真，不是一组总和必须为 1 的类别。coverage_terminal=0.9663 表示约 96.63% **行**可用于真实终局监督，不表示 AI 胜率 96.63%，也不表示只截断了 3.37% **局**。

## 5. Auxiliary_Train：结构化预测学习

记录：[trainer.py 联合 Loss 与诊断](../trainer.py#L2973)；计算：[auxiliary_heads.py](../auxiliary_heads.py#L233)。相关功能：[辅助头与梯度隔离](architecture.md#开局构筑与卡组编码)。

这里衡量的是**后果预测**：选定一个动作后，会不会取消、出现何类消息、改变多少资源，以及最后是否获胜、多久结束。这不是评判该动作“符不符合某个人工最优规则”，也不会把预测准确率加进对局奖励。

每点是当前训练小批，不是独立验证集。辅助头读取当前状态表示和**已执行候选**表示，预测它的后验；标签只在采集结束后构建，不作为推理输入。无有效标签时对应掩码均值为零，不能把零损失当作完美预测。

| 图表 | 纵轴与公式口径 | 走向与限制 |
|---|---|---|
| `Auxiliary_Train/Total_Loss` | 辅助头整体后果预测误差；七个分任务的加权平均，权重依次为 1/1/0.5/1/1/0.5/0.25，总权重 5.25 | 不乘外层 0.1；同版本、相似标签分布下下降才可比 |
| `Auxiliary_Train/Backbone_Scale` | 辅助任务对共享表示的反向影响强度；辅助表示梯度桥乘数：前 100 次为 0，随后 900 次线性升至 0.2 | 是既定日程，不是模型学得好坏；不保证辅助梯度只占总梯度 20% |
| `Auxiliary_Train/Gradient_Norm` | 预测解码器受到的更新信号强度；纯预测/目标解码参数组裁剪前 L2 梯度范数，裁剪上限 1.0 | 包含规划目标解码器；不是共享主干受到辅助影响的比例 |
| `Auxiliary_Train/Result_Loss` | 预测动作是否完成、取消、重试或引发无效等即时结果的误差；11 个即时结果位的 masked BCE-with-logits | 降低代表这些位更容易预测；稀疏负类很多，不能只看总值 |
| `Auxiliary_Train/Message_Loss` | 预测本动作之后会出现哪些公开消息类别的误差；11 个公开 Core 消息组出现位的 masked BCE | 不是预测逐条完整报文、卡名或所有效果结果 |
| `Auxiliary_Train/Boundary_Loss` | 预测动作后继续决策、被要求重试或结束决斗的误差；下一决策 / Retry / 终局三分类 masked 交叉熵 | 普通下一决策占多数，低值可能部分来自多数类 |
| `Auxiliary_Train/Immediate_Delta_Loss` | 预测本动作到下一边界期间 LP、卡片数量与连锁深度变化的误差；即时 20 维摘要的 masked Smooth L1：双方 LP、16 区域变化、结束/最大连锁深度 | 许多选择不改变 LP/资源，零目标很多；不是原单位的误差 |
| `Auxiliary_Train/Future_Delta_Loss` | 预测后续连锁末、回合末、终局资源变化的误差；连锁末、回合末、终局的 18 维 LP/区域摘要 masked Smooth L1 | 可观察未来资源理解；覆盖率、场面尺度变化会影响损失 |
| `Auxiliary_Train/Terminal_Outcome_Loss` | 预测从这次动作之后最终会败、平还是胜的误差；真实终局败/平/胜三分类 masked 交叉熵 | 预测未来真实结果，不是当前 value 的回归误差 |
| `Auxiliary_Train/Terminal_Remaining_Loss` | 预测距真实终局还有多少转移事件的误差；对 log1p(剩余转移事件数)/log1p(1500) 的 masked Smooth L1 | 不是“还差多少回合”的绝对误差；1500 是归一化尺度，不是标签截断上限 |
| `Auxiliary_Train/Result_Bit_Accuracy` | 即时有效行×11 结果位上的逐位正确率，logit≥0 判真 | 99% 不等于 99% 的完整事件正确，也不等于稀有无效事件识别率 |
| `Auxiliary_Train/Message_Bit_Accuracy` | 即时有效行×11 消息组上的逐位正确率 | 正负类不平衡时高值容易；需后续逐类验证 |
| `Auxiliary_Train/Boundary_Accuracy` | 即时有效行上三分类 argmax 正确率 | 高值应与“永远猜下一决策”的基线比较 |
| `Auxiliary_Train/Terminal_Accuracy` | 有真实终局标签的行上败/平/胜分类正确率 | 不是模型胜率；长局、多次 epoch、临近终局行并非独立测试样本 |
| `Auxiliary_Train/Future_Valid_Fraction` | 当前批三种未来 horizon 的有效位均值 | 与三个未来 coverage 的均值相关；本批抽样与全轮统计不必相同 |

11 结果位：Resolved、Retry、Cancelled、Declined、SelectionFinished、ChainNegated、ChainDisabled、Terminal、StateChanged、MessageOverflow、MissedTiming。11 消息组：回合/阶段、移动/表示、场面控制、召唤、连锁、目标/装备、抽卡、LP、指示物、战斗、公开通知。详情见 [事件定义](../data_types.py#L107)、[消息组与区域顺序](../event_history.py#L24)。

连续目标统一采用行动者相对视角：LP 差÷8000，区域数量差÷5，分别裁至 [−4,4]；连锁深度÷16，裁至 [0,4]。区域包括双方卡组、手牌、怪兽、魔陷、墓地、除外、额外、叠放。Remaining 是双方决策间转移事件数，包含当前事件，不是训练方独自的动作数。

## 6. Planning：目标隐变量与策略接入

记录：[trainer.py 规划诊断](../trainer.py#L3154)；计算：[goal_planner.py](../goal_planner.py#L201)；接入：[galatea_net.py](../galatea_net.py#L1446)。相关功能：[规划路径与训练边界](architecture.md#开局构筑与卡组编码)。

这里衡量的是**当前局面的未来摘要**。与辅助头先给定已执行动作不同，规划器不预先读取这次实际选了哪个动作；它从场面和卡组条件提取对未来资源、终局和剩余长度有预测力的向量。相邻决策的一致性反映这个摘要是否延续，跨样本差异反映不同场面是否被区分。

规划器根据当前状态、构筑风格与全局时局生成 128 维 `plan_latent`。己方和对手的开局风格各有独立的规划投影。第 12 节的 `NoDeckFiLM` 组仍保留这些投影。目标解码器只在训练或诊断时运行，规划表示通过两条独立的有界残差进入策略与价值。

| 图表 | 纵轴与记录方式 | 走向与限制 |
|---|---|---|
| `Planning/Total_Loss` | 规划表示的未来预测与连续性综合误差；Future/TerminalOutcome/Remaining/Consistency 按 1/0.5/0.25/0.1 加权，再÷1.85 | 不乘外层 0.05；分项和数据分布改变时不要求单调下降 |
| `Planning/Gradient_Norm` | 规划路径受到的联合更新信号强度；规划器非解码部分、两条投影与门的裁剪前 L2 范数，裁剪上限 1.0 | 包含 PPO 与规划监督的联合作用；不能和主干范数直接比较“重要性” |
| `Planning/Future_Loss` | 从当前局面预测连锁末、回合末和终局资源变化的误差；从 plan_latent 预测三种未来 18 维 LP/区域摘要的 masked Smooth L1 | 与辅助未来头同标签，但此头不输入本次已执行候选 |
| `Planning/Terminal_Outcome_Loss` | 从当前局面预测最终败、平、胜的误差；从规划表示预测真实终局三分类交叉熵 | 下降可说明状态摘要更有预测力；不是独立验证或棋力 |
| `Planning/Terminal_Remaining_Loss` | 从当前局面预测距终局还有多少转移事件的误差；同上节 log 归一化剩余事件目标的 Smooth L1 | 小误差不等于准确预测绝对回合数 |
| `Planning/Consistency_Loss` | 相邻同阶段决策的计划方向差异；合规相邻配对的 mean(1−cosine(plan_a,plan_b)) | 越低方向越连续，但强求零可能抹平必要的计划变化 |
| `Planning/Latent_RMS` | 计划向量数值的整体幅度；当前批 128 维向量整体 sqrt(mean(z²)) | 输出有 LayerNorm，约 1 正常；不能据此证明不同状态共享同一计划 |
| `Planning/Latent_Mean_Dimension_Std` | 计划在不同样本之间的平均变化程度；每个维度在当前批不同样本间的 std，再对 128 维平均 | 接近零需警惕跨状态坍塌；增加也不保证获得可解释语义 |
| `Planning/Latent_Active_Dimension_Fraction` | 在本小批中确实随样本变化的计划维度比例；批间 std>0.01 的维度数÷128 | 1 表示每维在变化，不证明矩阵满秩或每维有独立用途 |
| `Planning/Pair_Cosine` | 相邻合规决策的计划方向相似程度；合规相邻配对的平均余弦相似度 | 有配对时约等于 1−Consistency_Loss；高值必须结合跨样本 std 看 |
| `Planning/Pair_Valid_Fraction` | 本小批实际用于连续性监督的配对起点覆盖率；当前批合规相邻配对起点数÷(批大小−1) | 不是参与配对的行比例；512 批量的最大值约为 256/511≈0.501 |
| `Planning/Terminal_Accuracy` | 有真实终局标签的行上规划三分类正确率 | 不是当局最终胜率，不是独立验证集正确率 |
| `Planning/Future_Valid_Fraction` | 当前批三类未来目标有效位均值 | 与辅助未来有效率相同口径，不是预测质量 |
| `Planning/Policy_Gate_RMS` | 规划残差通向动作概率路径的门幅度；sqrt(mean(tanh(策略门参数)²))，范围 0～1 | 从零缓慢打开说明规划路径开始参与；0.045 不等于贡献 4.5% 棋力 |
| `Planning/Value_Gate_RMS` | 规划残差通向回报估计路径的门幅度；sqrt(mean(tanh(价值门参数)²))，范围 0～1 | 与策略门独立学习；快速接近 1 需复核，而非越大越好 |

最终残差为 `tanh(gate) × 0.5 × tanh(projection(plan))`，门 RMS 没有包含后面的投影和 0.5。因此不能把门幅度当作 logits、value 或梯度占比。共享输入的梯度桥沿用 Backbone_Scale，但门/规划器与预测解码器有独立参数组。

一致性只配同一行动者、同一回合、同一阶段的相邻训练决策，并保留不重叠双样本单元进行 shuffle。Pair_Valid_Fraction≈0.44，在 512 批量下约对应 88% 的行参加真实配对，**不是只覆盖了 44% 的行**；它不要求不同阶段、不同玩家或不同对局的计划一致。

### Planning_Histograms：不是普通标量纵轴

| 分布 | 被记录的值 | 怎么读 |
|---|---|---|
| `Planning_Histograms/Plan_Latent` | 当前批所有 plan_latent 元素 | 观察宽度、长尾和是否退成常数；钟形分布不代表已学出具体战术 |
| `Planning_Histograms/Policy_Gate` | 当前模型逐通道 tanh(策略门) | 从零附近逐步展开是正常开放；尖峰仍可能表示部分通道不开门 |
| `Planning_Histograms/Value_Gate` | 当前模型逐通道 tanh(价值门) | 与策略门对照；不需要两者分布一致 |

Histograms 的值轴是张量数值，桶高是该区间的元素计数，叠层/时间轴是 train_step；Distributions 会使用分位数带显示。时间/叠层轴上的 Step 是更新步数，**不是 latent 数值或样本置信度**。这些分布不是预测胜率曲线。

## 7. Train：当前小批的 PPO 联合更新

记录与计算：[trainer.py](../trainer.py#L3073)；偏移计算：[ppo_control.py](../ppo_control.py#L20)。对应方案：[PPO 框架](architecture.md#ppo-训练框架)、[KL 提前停止](architecture.md#kl-提前停止如何解读)。

**Policy** 是“各合法动作的选择概率”，**Value** 是“当前状态的预计训练回报”，并不是胜率。GAE advantage（优势）估计一个已采样动作相对价值基线好或坏多少；策略更新提高正优势动作的概率、降低负优势动作的概率。价值头拟合的是 GAE 构建的回报目标，目标包含后续奖励和价值估计，不只是真实终局的 ±1。参数解释见 [PPO 更新控制](quickstart.md#ppo-更新控制)。

令 `d=log π_new(a|s)−log π_old(a|s)`、`r=exp(d)`、A 为本轮归一化的 GAE advantage。以下计算都针对采样到的动作和当前小批，不是完整状态空间。

| 图表 | 纵轴与公式 | 走向与限制 |
|---|---|---|
| `Train/Total_Loss` | 本次联合更新所优化的综合目标；Policy + 0.5×Value − entropy_coef×Entropy + 0.1×AuxiliaryTotal + 0.05×PlanningTotal | 可为负；不是所有分项的等权和，也不要求像监督学习一样持续下降 |
| `Train/Policy_Loss` | 根据优势调整动作概率的优化目标；−mean(min(rA,clip(r,1−ε,1+ε)A)) | 正负/波动都可能正常；优势每轮改变，不能单独测棋力 |
| `Train/Value_Loss` | 预计回报与本批 GAE 回报目标的数值差距；value 与 GAE lambda-return 的 Smooth L1 | 不是与真实胜率或完整 Monte Carlo 回报的误差；回报变难时可上升 |
| `Train/Entropy` | 当前选择有多分散：越高越随机，越低越集中；有合法候选掩码的动作分布熵均值，单位 nats，自然对数 | 最高约 log(候选数)，单候选为零；候选结构不同也会改变平均熵 |
| `Train/Approx_KL` | 当前策略相对采集时策略改变了多少；mean(exp(d)−1−d) 的 sampled-action 近似量 | 新旧策略偏移，越大不代表越聪明；不是相邻轮固定测试集的精确全分布 KL |
| `Train/Clip_Fraction` | 采样动作概率比值越出 PPO 允许区间的比例；mean(abs(r−1)>ε) | 默认 ε=0.2；统计比率越界，而非梯度被实际截掉的精确比例 |
| `Train/Explained_Variance` | 价值预测解释本批回报目标变化的程度；1−Var(return−value)/Var(return)；目标方差极小时写零 | 可小于零、上限为 1；接近 1 只说明本批目标残差方差小，不保证预测无偏或泛化 |
| `Train/Gradient_Norm` | 共享主干受到的联合更新信号强度；PPO 主干参数组的裁剪前 L2 范数，裁剪上限 0.5 | 共享参数的辅助/规划梯度也在其中；不含独立规划与解码参数组；超过 0.5 不代表裁剪失效 |

熵不是“对正确答案的置信度”：三个等概率候选的熵为 ln(3)≈1.10，只剩一个合法候选时为 0，即使模型没有学会策略也会如此。只有在候选数量和类型相近时，逐渐下降才更能说明选择倾向变得明确。

KL 衡量策略改变的幅度，不衡量改变后的优劣；低 KL 可能表示稳定，也可能表示几乎没更新。Clip_Fraction=0.2 表示约 20% 的采样动作比值越界，不表示删掉了 20% 的训练数据。

高 Explained_Variance 也不能直接说明“AI 预测终局准确 95%”：GAE return 自带价值 bootstrap，且这里在训练样本上测量。终局分类准确率、回报回归解释率、对局胜率是三个不同概念。

### 己方开局逐卡表示

| 曲线 | 记录方式 | 怎样看 |
| --- | --- | --- |
| `Train/Opening_Card_Gradient_Norm` | 每 20 个优化步，与其他 Train 指标同一横轴。记录联合损失回传到逐卡注意力和输出归一化的 L2 范数，已去掉混合精度缩放，尚未裁剪，不含两个门 | 新门从零开始时首次反传可以为零。门已打开且多轮仍接近零时，核对候选覆盖和梯度。短时尖峰要结合主干梯度和 KL 判断 |
| `Opening_Cards/Context_RMS` | 按训练轮次，每逢第 10 轮且发生过 PPO 更新，在更新后计算。对同卡、同分区、同开局张数的表示做组内中心化，经实体门与动作门加权后计算均方根，取各组中位数 | 衡量同一卡在不同开局构筑中的绝对变化。随门一起增长可能只是放大了输出 |
| `Opening_Cards/Context_Ratio` | 每组的上述差异除以本组过门后、未中心化的总均方根，排除总量为零的组，再取中位数 | 在卡池可比时，与绝对差异同步上升，说明构筑差异占比也在增加。若占比上升而绝对差异下降，先检查总量是否收缩 |

每次从该轮样本引用的己方牌表中等距选取至多 64 个索引，按编码去重，每组至少横跨两份构筑。两个门的贡献合并计算，不按出牌频率加权。缺少可比组时不画差异，门全为零时不画占比。**Text** 中的 `Opening_Cards/Details` 记录构筑数、可比组数、非零组数、两个门的均方根、过门前的差异与过门后的总量。若显示 `Skipped_OOM`，本轮因显存不足跳过测量。

比较长训趋势时先核对构筑来源和可比组数。两条差异曲线长期收窄、门值稳定时，可用同一批牌表复核。差异越大未必越好，是否改变出招、提高胜率还要另做配对对局。这些统计不会给卡片设置分值或参与损失。

## 8. PPO_Update：整轮更新控制与实际复用

统计定义：[PPOUpdateAudit](../ppo_control.py#L47)；触发顺序：[trainer.py](../trainer.py#L3008)。相关功能：[PPO 训练框架](architecture.md#ppo-训练框架)、[KL 功能解释](architecture.md#kl-提前停止如何解读)。

| 图表 | 纵轴与记录方式 | 走向与限制 |
|---|---|---|
| `PPO_Update/Requested_Epochs` | 本轮配置的最大遍历数，默认 4 | 是上限，不是实际学习四次的保证 |
| `PPO_Update/Epochs_Started` | 已进入的 epoch 数，包括中途停止的那次 | Started>Completed 通常只是本轮中途 KL 停止 |
| `PPO_Update/Epochs_Completed` | 完整走完小批循环的 epoch 数 | 整数；跳过非有限批也可能走完循环，需结合更新数 |
| `PPO_Update/Optimizer_Updates` | 实际完成的优化器小批更新次数 | 零或长期骤减需排查；不是本轮前向次数 |
| `PPO_Update/Effective_Epochs` | 实际更新样本次数总和 / 本轮有效样本行数 | 可为小数；衡量真实复用，不是 KL 平滑指标 |
| `PPO_Update/Samples_Updated` | 完成优化器更新的样本次数总和，重复 epoch 重复计数 | 不等于独立环境交互数量 |
| `PPO_Update/Skipped_Tail_Samples_Per_Epoch` | 本轮样本数 % mini_batch_size | 当前不更新随机尾部；512 批量最多 511 行，不等于本轮全部丢弃量 |
| `PPO_Update/KL_Early_Stop` | 本轮是否触发 KL 停止，0/1 | 长期 1 说明更新受边界限制，不是每轮训练失败或已经收敛 |
| `PPO_Update/First_Pass_KL_Skipped` | 因 KL 停止跳过的首遍行数，含触发批，排除随机尾数及此前梯度跳步 | 同等预算下越低，首遍覆盖越完整。为 0 且触发停止，通常说明停在后续遍历 |
| `PPO_Update/First_Pass_Full_KL_Max` | 首遍有效检查中最高的小批全候选平均 KL，有有效数据才显示 | 超过目标的 1.5 倍会直接停止。与采样尖峰对照，判断偏移是否也出现在完整分布中 |
| `PPO_Update/First_Pass_KL_Continued` | 首遍因全候选复核而获准继续的采样尖峰次数，单位为小批 | 配合首遍跳过行数和实际更新次数判断覆盖。放行后仍可能遇到梯度溢出，次数多不代表棋力更高 |
| `PPO_Update/Target_KL` | 配置目标值，默认 0.02 | target=0 可关闭有限值阈值，非有限保护仍保留；频繁停止本身不代表阈值错误 |
| `PPO_Update/KL_Stop_Threshold` | 1.5×Target_KL，默认 0.03 | 是触发条件，不是所有记录值的严格上界 |
| `PPO_Update/Approx_KL_Mean` | 所有登记小批 KL 均值的再均值 | 不是更新后重新评估整批的最终 KL；包含过程中的检查 |
| `PPO_Update/Approx_KL_P50` | 上述小批 KL 均值序列的中位数 | 不是 50% 动作各自的 KL |
| `PPO_Update/Approx_KL_P95` | 上述序列的第 95 百分位 | 不是逐动作尾部；较高表示部分小批偏移更强 |
| `PPO_Update/Approx_KL_Max` | 上述序列最大值，包括触发停止的小批 | 超过 0.03 正是可能触发停止的记录；不是保护自动失效 |
| `PPO_Update/Clip_Fraction_P50` | 各小批 clip fraction 的中位数 | 与 Train 的单点不必相同 |
| `PPO_Update/Clip_Fraction_P95` | 各小批 clip fraction 的第 95 百分位 | 不代表 95% 样本被截断 |
| `PPO_Update/Nonfinite_Batches` | KL、裁剪比例、损失或任一组梯度范数出现非有限值，或 FP16 缩放器跳过更新的小批数 | 理想值为 0。偶发时对照实际更新次数，连续上升时排查数值稳定性。有限 KL 超阈值导致的正常早停单独统计 |

### 为什么 KL_Max 超过阈值，而训练仍然正常？

每个小批先前向，登记 KL/clip，再判断停止。若 KL 超过 0.03，**该小批不反向更新**，并结束本轮剩余策略/价值/辅助/规划联合更新；此前已经完成的更新保留，下一轮正常采集。因此停止小批会进入 PPO_Update 的 Max/分位数，却不会出现在普通 Train 的反向诊断点里。

这并不把策略投影回严格 KL 边界：已执行更新在后续某批上可能测出 0.05，停止只能避免继续扩大偏移，不能保证模型所有状态的 KL≤0.03。PPO clipping 本身也不是严格的全分布约束，KL early stop 是额外保护；相关原理见 [Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)。

例如某轮 Effective_Epochs≈1.05、Completed=1、Started=2，表示完整走了一次并在第二次早期停止，**不是没有训练**。若长期第一批就停止、更新数逼近零，才需优先排查 old log-prob、采样/更新推理模式、学习率与数据分布；不能直接认定阈值太小。

## 9. Performance 与 Configuration

记录：[collect_rollouts](../trainer.py#L1930)、[run_training_loop](../trainer.py#L3222)、[配置文本](../trainer.py#L1195)。对应方案：[CPU/CUDA 中央推理](architecture.md#中央批量推理服务)、[CUDA 语义聚合边界](architecture.md#cuda-语义直接聚合)。

| 图表/文本 | 纵轴或内容 | 走向与限制 |
|---|---|---|
| `Performance/Collection_Seconds` | 本轮完整 collect_rollouts 秒数，含启动/资源载入、等待、回收、合并及统计 | 接近 timeout 时优先理解成采集时间预算，不是单局变慢或 GPU 更新耗时 |
| `Performance/PPO_Update_Seconds` | 本轮完整 update_policy 秒数，含 CPU/GPU 搬运、重建、前后向和审计 | KL 缩短更新数也会降低耗时；不能单凭下降声称算子加速 |
| `Performance/Rollout_Steps_Per_Second` | 实际合并的训练样本行数÷Collection_Seconds | 不是所有 Core 动作/秒或每 Worker 吞吐；乘回采集秒数可近似还原实际提交行数 |
| `Configuration/PPO` | 启动时记录 gamma、lambda、请求/实际学习率、entropy、clip、epochs、target KL、multiplier、mini_batch | Text，不是标量图；恢复时看实际优化器学习率，不能只看命令行请求值 |

`Configuration/PPO` 的 `runtime` 记录 Worker 数、目标行数、时间预算、设备、PyTorch/CUDA 版本、编译、CUDA 图和传输布局。`Configuration/Runtime` 给出网络规模、对手配比、镜像概率、接续路径及学习率。运行中调整实际生效后，可在 `Configuration/Runtime_Update` 找到对应轮次。显存峰值和 RSS 需查内存日志，`collection_phase_seconds` 可用来定位采集耗时。[中央推理的分段计时](architecture.md#cuda图加速中央推理)

### 按来源的采集吞吐

`Collection/{source}/*`中`source`为`self`、`hist`、`windbot`、`rule`。每轮合并结束记录一次，
横轴为PPO采集轮次；没有样本的来源也写零值，以保留失败和未分配的信息。记录位置为
[Trainer来源汇总](../trainer.py)、[Worker提交位置](../worker.py)和[共享计数器](../rollout_cursor.py)。

| 图表模板 | 纵坐标与记录方式 | 走向与限制 |
|---|---|---|
| `Collection/{source}/Accepted_Steps` | 成功合并的训练模型动作行数；对手动作、异常回滚、未接收文件均不计入 | 表示可供本轮PPO使用的量，不是优化器实际复用次数；小批尾部处理规则不变 |
| `Collection/{source}/Sample_Fraction` | 该来源Accepted_Steps÷整轮成功合并行数；无样本记0 | 是实际采集分布；不等于配置中的Worker抽选概率，补Rule局也会贡献样本 |
| `Collection/{source}/Worker_Seconds` | 该来源所有Worker的占用秒之和，包含进程启动、资源载入、重置、对局、标签计算、领局等待与保存收尾 | 并行时可以大于整轮耗时；失败Worker已观测到的耗时也保留，时间精度受5秒计数刷新和进程回收观察影响 |
| `Collection/{source}/Steps_Per_Worker_Second` | Accepted_Steps÷Worker_Seconds；分母为0时以极小正数保护 | 可比较各来源的单位Worker产出，不是GPU吞吐或总墙钟吞吐；执行器、构筑、局长与并发数变化都会影响 |
| `Collection/{source}/Aborted_Games` | 已记录的重置/解析/标签等失败局数，按实际对手归类 | 上涨需结合异常日志；进程被强杀后尚未发布的计数不可恢复，不能视为完整故障率 |
| `Collection/{source}/Assigned_Workers` | 本轮初始分配给该来源的Worker数 | 不是样本配额，未包含由其他来源Worker承担的额外RuleBot单局；历史池为空时实际回退到self |

配额模式每轮另记以下指标，未启用时不写，不能将缺测点理解为零：

| 图表模板 | 纵坐标与记录方式 | 走向与限制 |
|---|---|---|
| `Collection/{source}/Target_Steps` | 当轮基础样本目标乘有效来源比例并取整；历史池为空转入self，正比例至少1，零Rule比例补局目标为1 | 表示目标而非强制精确裁切；Rule目标1要求一局有效对局，整局所有样本均保留 |
| `Collection/{source}/Shortfall_Steps` | max(0,Target_Steps−Accepted_Steps)，使用合并后的真实有效数量 | 持续非零需结合超时、异常或容量上限检查；超额记录为0，不代表比例完全相同 |
| `Collection/{source}/Participating_Workers` | 本轮曾领取该来源任务的不同Worker数量 | 失败任务也计入，表示调度范围；同一Worker可出现在多个来源，合计可能超过总Worker数 |

Worker会分别累计完整终局与可信截断。实时面板在合并前显示**Worker已提交**数量，合并后显示
最终有效数量；进程丢失文件时两者可能不同。单局审计的`steps`包含双方模型交互，不能替代这里的
训练行数。细分CPU/中央推理/WindBot计时沿用原账本，在对局收尾时更新，额外启动/保存时间只进入占用秒。
配额调度按逐局任务耗时估算各来源的样本速度和平均局长。重启后从本机采集重新估计。状态面板主表扣除领局等待，仍包含启动和写盘。原始占用见耗时明细与 TensorBoard 的 `Worker_Seconds`。跨版本比较请使用相同口径。

在 **文本（Text）** 的 `Performance_Details/Collection` 查看每轮汇总。对照独立推理报告前，先核对运行标识 `run_id`、轮次 `iteration` 和实收步数 `accepted_rollout_steps`。

- 在实收步数相近的轮次比较 `sources`。`t_central` 上升可能包含排队和自对局双侧推理。历史对手另看 `t_local_opponent` 与 `t_pass1_cpu`。各时间按并行进程相加。`place_skips_central` 和 `place_skips_local` 统计中央与历史席省去的单格预打分次数，含中途回滚对局已经完成的工作。
- 在 `sources.hist` 查看历史席。用 `hist_single_actions` 除以它与 `hist_policy_forwards` 的和，得到只剩一个合法动作而免去最终前向的比例。`hist_prepass_skips` 单列单格以外省掉的预打分。同一次询问可能同时省掉两遍，不能把两个比例相加。计数包含回滚前已发生的工作。
- `onnx_full` 是完整图调用数，`onnx_reused` 是复用本询问局面只运行动作子图的次数。`onnx_changed` 和 `onnx_disabled` 分别表示输入变化引起重算和复用停用。这四项只统计支持拆分的历史 ONNX 会话。原来若已复用局面，省掉预打分后最终评分可能改跑完整图。比较历史席开销时，先把两项 CPU 推理秒数相加，再除以相同来源的实收样本数。
- 配额模式下，`quota.reservation_capacity` 表示调度时允许在途和已提交样本合计预留的最大行数，`quota.merge_capacity` 表示本轮 CPU 合并池可容纳的行数。前者可以大于后者。核对实收要看 `accepted_rollout_steps`。如果末次待命下降但实收超额增加，请同时比较每秒实收和 PPO 更新次数。
- `batch_wait_ms` 是取完队列后整批共用的补等预算。若中央往返缩短，同时检查平均批量和每秒实收样本。批量变小可能抵消等待减少的收益。
- 配额模式下，`sources` 中的 `task_wait_seconds` 汇总领局等待，`final_wait_seconds` 是其中已确认停止或到期的最后一次等待。等待按上一个来源归类，初始空闲暂记自对局。某来源末次等待长，可能只是它先完成任务。各 Worker 并行等待，秒数相加可以超过整轮耗时。
- `active_worker_seconds` 从原占用中扣除领局等待一次，保留初始化、对局及写盘。`steps_per_active_worker_second` 用实收样本除以该时间，分母为零时留空。若原吞吐下降、扣除等待后稳定且末次待命增加，先排查最后完成的来源。若两种吞吐一起下降，再对照编码、推理和对手耗时。概率模式没有领局等待。
- 启用 CUDA 图时，用 `round_eager_batches` 除以它和 `round_captures`、`round_replays` 三项之和，得到常规动作批的普通前向占比。占比下降时还要确认实收吞吐是否上升。`round_replacements` 中若换入后重放次数 `replays` 少、捕获耗时 `capture_ms` 长，收益可能有限。`round_growth_block` 记录阻止换入较大批量的显存检查结果。
- 开启分段诊断后，先对比 `complete_profiles` 和 `observed_workers` 再看 `worker_backends` 的汇总耗时，末次等待已包含在领局总等待中。用 `collection_cuda_memory` 对照采集显存峰值。逐进程明细和微批抽样时间仍保存在独立诊断 JSON。

历史 ONNX 单局日志统计完整前向、状态复用和变化后重算的次数。`Collection/hist/Steps_Per_Worker_Second` 同时受对手决策次数、会话加载和并发影响。中央推理往返包含自对局双方、排队、等候微批、搬运及前向。历史对手 CPU 和 WindBot 响应另外计时。

WindBot 单局启动时间含准备资源、启动进程和握手，已计入 `Collection/windbot/Worker_Seconds`。`WindBot_Training/Bot_Response_Seconds` 只累计成功响应的刷新和等待时间，除以 `Bot_Responses` 可得到平均响应耗时。比较两个运行时，同时核对完成局数和样本欠额。

## 10. 独立模仿学习指标

记录位置：[独立训练器](../integrations/imitation/workflow.py)，文件为
`runs/imitation_<run_id>/events.out.tfevents.*`。每个epoch结束记录一次，横轴为BC遍历轮次，
不是PPO iteration或对局事件数。恢复BC延续同一run与epoch，并清理检查点之后的旧事件显示。
训练统计跨本轮依次更新的小批次；验证统计是本轮结束后固定权重的只读前向，不参与梯度。
强制单候选状态不进入这两类指标。

| 图表 | 纵轴与记录方式 | 走向与限制 |
|---|---|---|
| `Imitation_Train/cross_entropy`、`Imitation_Validation/cross_entropy` | 所有有效示范的平均 `-log π(专家动作)`，自然对数 | 下降表示更愿意选专家动作；训练下降而验证持续上升可能过拟合，不代表真实对局胜率 |
| `Imitation_Train/balanced_cross_entropy`、`Imitation_Validation/balanced_cross_entropy` | 每位教师按有效样本数反比加权后的平均交叉熵 | 教师总体等权，避免长展开支配；验证该值用于记录最佳检查点，不读取测试集 |
| `Imitation_Train/top1_accuracy`、`Imitation_Validation/top1_accuracy` | 最高Logit候选等于专家标签的有效样本比例，0～1 | 上升表示更像教师，不代表只有该动作正确，也不代表最优策略 |
| `Imitation_Train/effective_samples`、`Imitation_Validation/effective_samples` | 本epoch实际统计的多候选样本数 | 固定数据时通常保持不变；不是累计步数，也不含单候选、无映射或无效对局 |
| `Imitation_Train/learning_rate` | BC优化器的配置学习率 | 当前阶段为固定值；不是主PPO的学习率 |
| `Imitation_Train/optimizer_updates` | 本BC任务累计实际优化小批次数，恢复后延续 | 衡量训练预算，不衡量棋力或对局数 |

每位教师和每种提示类型的数量、交叉熵、Top1位于实验目录 `epoch_*.json` 的 `breakdown`，
不展开为大量TensorBoard卡片。`result_*.json`记录父模型、数据摘要、已保存与最佳验证检查点。
独立实际对局的胜负/异常/完成局胜率见 `evaluation.json`，不能用动作准确率代替。
教师池、缓存与显式启动入口见 [独立模仿工作流](core_trajectories.md#3153独立模仿学习工作流)。

## 11. WindBot主训练对手指标

启用 WindBot 训练对手时，主 PPO 的事件文件每轮记录一次该来源的对局统计。镜像与常规池按每局实际抽中的模式分开。`Configuration/WindBot` 中的 `mirror_probability` 是开局抽样概率，50% 也可以得到不同的完成局数。混合选法在配置中记为 `mixed`，逐局 CSV 用 `mirror` 或 `training-pool` 标识实际模式，包括已抽取模式的启动失败局。[统计汇总](../trainer.py#L1727) · [Worker 对局结算](../worker.py)

本节的完成局数、胜率、平局率、执行器分组和逐局 CSV 均排除真值组。失败、截断、提交步数、响应次数和耗时覆盖所有组。因此 `Games_Completed`、`Games_Aborted` 与 `Games_Truncated` 的和会漏掉真值组完成局，不能用来估算总开局数。

| 图表/文本 | 纵轴与记录方式 | 解释与限制 |
|---|---|---|
| `League_Opponent/WindBot` | 本轮可信完成WindBot对局中的模型获胜数÷完成局数，0～1 | 真实平局计入分母；异常与截断不计。没有完成局时不写零点；卡组/执行器分布变化会影响曲线，不等于固定基准 |
| `WindBot_Training/Games_Completed` | 本轮排除真值组后收到 Core 终局且处理成功的对局数 | 无符合条件的终局时写 0。即使训练席没有行动也可计入，与第 12 节要求提交样本的分组口径有别 |
| `WindBot_Training/Games_Aborted` | 本轮上传诊断中启动、连接、解析或标签对齐等失败的对局数 | 失败局不进入训练动作；硬杀且未能上传的Worker不在此计数，仍需结合进程日志 |
| `WindBot_Training/Games_Truncated` | 本轮达到训练预算或长局截断、未取得真实终局且无基础设施异常的对局数 | 继续使用原训练截断与GAE规则，不伪造胜负 |
| `WindBot_Training/Accepted_Model_Steps` | 本轮WindBot场次实际提交给PPO的模型动作行数 | 不含WindBot响应、Pass1预查询或回滚样本；实际样本占比不一定等于配置的Worker比例 |
| `WindBot_Training/Bot_Responses` | 已上传诊断中成功收到的WindBot响应数 | 不等于训练步数，同一次选择链可能有多个外部响应 |
| `WindBot_Training/Bot_Response_Seconds` | 上述成功响应的累计墙钟秒数，含查询刷新与等待 | 不是纯Bot计算时间，也不是每局平均；对比时结合响应数和完成局数 |
| `WindBot_Mirror/WinRate` | 镜像/常规池对WindBot的本轮模型胜率，胜局÷真实完成局，0～1 | 两种采样分布分别统计；真实平局计入分母，异常/截断排除；有完成局才写点 |
| `WindBot_Mirror/DrawRate` | 相应模式平局数÷真实完成局数，0～1 | 不把预算截断当平局 |
| `WindBot_Mirror/Games` | 相应模式的本轮真实完成局数 | 分母计数；无完成局时写0 |
| `WindBot_Mirror/WinRate_First` | 相应模式下模型先/后手的胜局÷该席位真实完成局，0～1 | 无该席位完成局时不写点；P0先手不等于模型永远先手 |
| `WindBot_Mirror/WinRate_Second` | 相应模式下模型先/后手的胜局÷该席位真实完成局，0～1 | 无该席位完成局时不写点；P0先手不等于模型永远先手 |
| `WindBot_Mirror/Games_First` | 对应先/后手胜率的完成局分母 | 0不代表胜率0% |
| `WindBot_Mirror/Games_Second` | 对应先/后手胜率的完成局分母 | 0不代表胜率0% |
| `WindBot_Pool/WinRate` | 镜像/常规池对WindBot的本轮模型胜率，胜局÷真实完成局，0～1 | 两种采样分布分别统计；真实平局计入分母，异常/截断排除；有完成局才写点 |
| `WindBot_Pool/DrawRate` | 相应模式平局数÷真实完成局数，0～1 | 不把预算截断当平局 |
| `WindBot_Pool/Games` | 相应模式的本轮真实完成局数 | 分母计数；无完成局时写0 |
| `WindBot_Pool/WinRate_First` | 相应模式下模型先/后手的胜局÷该席位真实完成局，0～1 | 无该席位完成局时不写点；P0先手不等于模型永远先手 |
| `WindBot_Pool/WinRate_Second` | 相应模式下模型先/后手的胜局÷该席位真实完成局，0～1 | 无该席位完成局时不写点；P0先手不等于模型永远先手 |
| `WindBot_Pool/Games_First` | 对应先/后手胜率的完成局分母 | 0不代表胜率0% |
| `WindBot_Pool/Games_Second` | 对应先/后手胜率的完成局分母 | 0不代表胜率0% |
| `WindBot_Executors/{Mirror,Pool}/<执行器>/WinRate` | 本轮该模式、该执行器可信完成局的模型胜率，0～1 | 只在有完成局时写点；脚本分类或执行器名不能代替实测强度 |
| `WindBot_Executors/{Mirror,Pool}/<执行器>/Games` | 对应胜率点的完成局分母 | 先看样本数，再解读波动 |
| `Configuration/WindBot` | 启动时的训练/留出名单、固定构筑、层级、文件与程序摘要、比例和模型侧卡组选法 | Text面板，不是标量图；用于核对本次训练条件，恢复检查点不会自动启用对手 |

`Configuration/PPO` 的 `league_weights` 按 RuleBot、WindBot、历史、自对局顺序记录配置配比。实现的样本分布见 `Collection/{source}/Sample_Fraction`。两种模式合计胜率用两组总胜局数除以两组总完成局数。若总体上升但两个分组胜率平稳，先检查常规池与镜像完成局的占比。[WindBot 对手配置](../integrations/windbot/README.md#主训练对手)

普通 `Deck_WinRates` 按卡组名称汇总胜负局，可能合并不同卡池的同名构筑。WindBot 的真实平局计入胜率分母，WebUI 的 WindBot 专区从 `web_data/windbot_history_<run_id>.csv` 读取模式、执行器、卡池、席位与终局结果，支持按条件对照。

## 12. 局内对手风格预测

<a id="局内对手风格预测"></a>

`Opponent_Style_Current/` 以采集轮为横轴。预测头估计对手开局主卡组和额外卡组的风格向量。每轮 PPO 有效更新后，训练器用本轮模型重新编码完整牌表作为监督目标。误差先对向量各维取平方差的平均值（MSE），再对同一局的抽样点取平均，最后让各局等权。目标随模型变化，跨轮比较要同时看相对增益、构筑分布和样本量。

### 预测误差与留出评估

策略每次前向和训练器事后抽样都从本席观测的同一组 9 个字段中提取三组卡名。

1. 当前能识别且原所有者确定为对手的卡。控制权改变不影响原所有者。
2. 本席已知的对手牌库中的卡，以及能确认对手手中至少还有一张的卡。
3. 曾经公开、现在可能仍在对手手中的卡。

各组分别去重，计算静态卡片特征均值和 `ln(1 + 种数)`，空组填零。预测头输入不含位置、出现顺序、重复张数、当前决策者、己方牌表或合法动作。策略使用本轮缓存的逐卡特征。事后拟合按抽样行提取特征，无需重跑策略主干，只有独立预测头接受该项误差的梯度。[取样观测](../trainer.py#L1509) · [分组与编码](../deck_encoder.py#L364) · [开局目标](../deck_encoder.py#L580)

**先看留出增益，再核对卡片是否有用。** 打开 **Text → Opponent_Style_Details/Round**，选择与标量图相同的评估轮。两项 `Heldout_*` 增益都评估校准前的独立监督头，使用同一批非镜像留出局。

- `Heldout_Nonmirror_MSE_Gain` = 历史牌表均值误差 − 正常预测误差。历史均值取此前最多 64 局拟合牌表，用本轮模型重算后求平均。正值表示胜过这个固定猜法。
- `Heldout_Nonmirror_Evidence_Gain` = 同一预测头的全零输入误差 − 正常预测误差。清空三组特征及种数仍保留预测头学到的偏置。正值表示提供卡片信息能进一步降低误差，负值表示这批卡片信息使误差增大。这个对照包含本来就没有卡片线索的时点。[空输入对照](../trainer.py#L410)

例如，历史均值、空输入和正常预测的误差分别为 0.050、0.041 和 0.040，两个增益分别为 0.010 和 0.001。大部分优势在没有卡片时就已具备。若第二项长期接近零，先查 `Heldout_Nonmirror_Evidence_Rows / Heldout_Nonmirror_Rows`。有线索的时点很少时，两种输入常常完全相同。覆盖充分、构筑多样且两项增益连续为正，才更支持预测头在其他对局中利用了卡片信息。

| 标量 | 走势与读法 |
|---|---|
| `Opponent_Style_Current/Heldout_Nonmirror_MSE_Gain` | 每十轮比较一次历史均值与预测头。从负数升向零表示正在追平基线。缺历史牌表或非镜像样本时没有点 |
| `Opponent_Style_Current/Heldout_Nonmirror_Games` | 本次评估的非镜像局数，重复构筑仍计多局。局数骤减时，少数对局就能明显改变增益 |
| `Opponent_Style_Current/Calibration_Gain_Over_Raw` | 原头误差减去校准误差。为正表示在有证据时校准有效，还要看下一项能否超过固定猜法 |
| `Opponent_Style_Current/Calibration_Gain_Over_Center` | 校准样本的目标均值误差减去校准误差。持续为正才支持区分构筑，接近零说明与始终猜平均值相近，负值说明猜平均值更准 |
| `Opponent_Style_Current/All_MSE` | 本轮更新前的拟合误差。持续下降时核对留出增益，防止将目标向量本身变得集中误读为预测进步 |
| `Opponent_Style_Current/Distinct_Deck_Dispersion` | 本轮可编码的不同对手牌表逐维方差的均值，各构筑等权，至少两副才有值。固定多副不同牌表后长期趋零才值得检查表示是否收缩 |
| `Opponent_Style_Current/Update_Steps` | 预测头累计成功优化次数。连续有效训练通常每轮上升 1，停滞时检查 `Skipped_No_PPO_Update`、`Skipped_Nonfinite` 和 `Observed_States` |
| `Opponent_Style_Current/Policy_FiLM_Strength` | 本轮拟合结束后，下一轮常规预测可使用的固定系数。分支关闭或预测头未就绪时为 0，就绪且启用时为 0.25。持续水平属正常，留出增益不会自动改变系数 |

**两条校准曲线要一起读**

每次监督头更新成功后，用前两轮的样本做[校准](../trainer.py#L175)。每十轮比较新发布的实际快照、原头与校准目标均值，只计本轮相同的非镜像留出局中有卡片证据的时点，每局等权。三种训练组均可参与，即使是真值组也统一使用可见卡片预测。原留出增益包含空证据且使用另一套基线，不能直接和这两项相减。

第 100 轮末发布的快照从第 101 轮开始影响采集。第 100 轮的 PPO KL 只覆盖发布前的策略更新。第 100 轮没有评分，可能只是留出局缺少合格证据，是否发布要单独查 `Calibration_Published`。

例如原头、中心、校准后的误差分别为 0.012、0.005、0.006，两条增益就是 +0.006 和 −0.001。校准修正了部分误差，但仍不如每局猜平均构筑。两项持续为正时，再看近期未见牌表的表现和样本量。增益只衡量预测误差，训练器不会拿它决定是否发布或给对局加分。

在 **Text → Opponent_Style_Details/Round** 中查看以下带 `Calibration_` 前缀的字段。

- `Published` 为 1 表示本轮末已经把校准后的预测器写入策略，下一轮开始使用。为 0 时保留已有权重，新模型尚未就绪时保持关闭。另查不带前缀的 `Policy_Predictor_Ready_At_Start`，了解刚结束的采集轮有没有可用快照
- `Saved_Games/Rows` 记录本轮为后续校准保留的局数和时点数。`Fit_Rounds/Games/Decks/Rows` 记录用于校准的历史轮数、局数、不同牌表数和时点数。`Games` 和 `Rows` 是本轮评分局数和时点数。仅当发布成功且存在可评分的留出时点时，两条曲线才有数据
- `Raw_MSE`、`Center_MSE`、`Adjusted_MSE`、`Reference_MSE` 依次对应原头、校准目标均值、校准输出、原有最多 64 局历史牌表均值。最后一项需要可用的参考牌表。`Unseen_Games` 及其他 `Unseen_*` 字段只计校准样本中未出现的完整开局牌表，仍可能见过相近构筑或在更早训练中见过同一副牌。
- `Seconds` 为本轮额外用时，已计入拟合耗时。`Skipped_Insufficient_History` 表示前两轮合格的对手牌表不足两种。`Skipped_Missing_Target`、`Skipped_Invalid_Fit`、`Skipped_OOM` 分别表示缺少目标、拟合退化或数值无效、发布前显存不足。`Score_Skipped_Nonfinite` 和 `Score_Skipped_OOM` 只影响发布后的评分

**系数与实际作用。** `Configuration/Runtime` 的 `opponent_style_film_strength` 是启动配置允许的系数。对手开局向量通过独立参数进入分层 FiLM、共享状态和规划，与己方开局向量的接入位置相同。0.25 乘在经过限幅的对手分支输出上。它不能换算成“对手影响占 25%”。新分支的门值和两条投影从零起步，实际影响还取决于学到的权重与当前可见证据。[开局分支](../galatea_net.py#L467) · [分层调制](../galatea_net.py#L1112) · [状态与规划](../galatea_net.py#L1179)

| TensorBoard 标签 | 记录方式 |
|---|---|
| `Opponent_Style_Details/Round` | 同一事件文件的 **Text** 面板按轮次记录实际计算的 JSON 字段，含分阶段误差及空输入对照 |
| `Performance/Opponent_Style_Current_Target_Seconds` | 刷新策略逐卡特征缓存、编码本轮及参考开局牌表的总秒数 |
| `Performance/Opponent_Style_Current_Fit_Seconds` | 抽样、提取卡片特征、计算误差和拟合合计秒数，含评估轮的额外对照 |

**抽样与留出。** 每轮最多抽取 512 个对局片段、3,072 个状态。先等距选取最多 256 局。每逢第十轮，若这批有至少两局，就按整局留出约五分之一，用更新后的预测头评估。历史均值只从这批的拟合局取牌表。额外拟合名额优先补齐未覆盖的构筑。留出仅针对本轮预测头，同局仍可用于 PPO，同一构筑也可出现在其他拟合局。[选局](../deck_trajectory.py#L314) · [取样](../deck_trajectory.py#L383) · [误差与拟合](../trainer.py#L371)

`Early` 为首次已提交决策，`Middle` 为第 2～64 次，`Late` 从第 65 次开始。拟合时中段约每 16 次、晚段约每 32 次决策分一区间，每段最多四个区间，受全轮预算限制。每个区间轮换取一点。留出局每个阶段最多取一点。若只有晚段增益为正，可在同一批到达晚段的对局上复核早晚误差，排除长局构筑差异的影响。

| Text 字段 | 如何阅读 |
|---|---|
| `Registered_Rows`、`Labeled_Rows`、`Unique_Decks`、`Labeled_Decks` | 已接纳且有对手牌表引用的决策数、其中可编码的决策数，以及两组各自的去重牌表数 |
| `Eligible_Games`、`Fit_Games`、`Fit_Decks` | 可抽样片段数、实际拟合片段数、拟合中不同对手构筑数。用 `Fit_Decks / Labeled_Decks` 查看构筑覆盖率 |
| `Planned_States`、`Observed_States`、`Evidence_Rows` | 拟合与留出合计计划抽取的状态数、实际提取特征的状态数、其中至少一组有有效卡片的状态数 |
| `<范围>_Rows`、`<范围>_MSE` | 更新前的拟合状态数和误差。范围包括全部、非镜像及两者各自的早中晚阶段。每个范围独立按局等权 |
| `Reference_Games`、`<范围>_Reference_MSE`、`<范围>_MSE_Gain` | 可用历史参考局数、历史牌表均值误差及相对该均值的误差减少量 |
| `Heldout_Games`、`Heldout_<范围>_*` | 本轮留出局数，以及更新后在各留出分组计算的状态数、误差和增益 |
| `Heldout_Nonmirror_Games`、`Heldout_Nonmirror_Deck_Dispersion` | 非镜像留出局数及其不同对手构筑目标的逐维方差均值。牌表少于两种时离散度为零 |
| `Heldout_Nonmirror_Evidence_Rows`、`Heldout_Nonmirror_Empty_MSE`、`Heldout_Nonmirror_Evidence_Gain` | 非镜像留出中有卡片线索的状态数、同一头空输入误差、正常输入相对空输入减少的误差。无可评估的非镜像状态时后两项缺省 |
| `Update_Steps`、`Skipped_Nonfinite`、`Skipped_No_PPO_Update` | 预测头累计成功优化次数、非有限数值跳过标记、本轮无有效 PPO 更新而跳过的标记 |
| `Policy_FiLM_Published`、`Policy_FiLM_Evaluated` | 当前分支中前者与 `Calibration_Published` 一致，即使关闭调制也可更新快照。后者为旧式发布评估标记，现为 0。留出评估另查 `Heldout_Games` |

### 开局风格分组与胜率

启用对手开局分支后，每局为训练席抽一次组别，整局沿用。自对局的另一席始终按自己的可见信息行动。三组轨迹都参与 PPO，更新时沿用采集时的组别与输入。**每组只计训练席提交过至少一行样本且收到 Core 终局的对局**。平局计入分母，截断和回滚排除。组别按开局概率抽取，完成局比例和样本行比例都可能偏离该概率。[抽组与计数](../worker.py#L415) · [按轮汇总](../trainer.py#L1708)

| TensorBoard 标签 | 读法 |
|---|---|
| `Opponent_Opening/Predicted_Games` | 常规预测组的完成局数，开局概率 85%。预测头尚未就绪或本席暂无线索时，对手分支输出为零，这些局仍属于本组 |
| `Opponent_Opening/Predicted_WinRate` | 常规预测组胜局数 ÷ 该组完成局数。反映本轮对手与卡池下的实际表现 |
| `Opponent_Opening/NoDeckFiLM_Games` | 关闭构筑 FiLM 组的完成局数，开局概率 10%。训练席关闭己方当前、己方开局和对手开局的分层调制，保留全局 FiLM、共享状态与规划中的构筑信息 |
| `Opponent_Opening/NoDeckFiLM_WinRate` | 关闭构筑 FiLM 组胜率。与常规组的差距反映多条构筑调制路径的合计作用，无法单独归因于对手预测头 |
| `Opponent_Opening/Oracle_Games` | 真值组的完成局数，开局概率 5%。本轮采集模型在开局时编码对手完整主卡组和额外卡组，训练席整局用这个向量替代预测，无公开线索时也可使用 |
| `Opponent_Opening/Oracle_WinRate` | 真值组胜率。与常规组比较可检查更早、更完整的开局信息是否有帮助。真值组也在学习如何使用该信息，胜率可能低于常规组 |
| `Opponent_Style_Details/Opening_Groups` | **Text** 中每轮一份 JSON。组名 `normal`、`no_film`、`oracle` 对应上述三组，按 `self`、`hist`、`rule`、`windbot` 分列 `games`、`wins`、`draws`。无该来源时可缺省 |

**先看局数，再比较同一来源。** 某组零局时只写局数，胜率留空。真值组若仅完成 5 局，多赢 1 局就差 20 个百分点。在 Text 中按来源跨轮先加总胜局与完成局，再相除。若同类对手下真值组持续领先，可结合留出误差检查证据覆盖和预测质量。若三组胜率接近，先检查局数、对手分布和分支是否已学会利用构筑信息。三组抽到的对局各不相同，无法从单轮胜率差推算同一局更换输入后的结果。

## 附录：跨版本读取已有事件

- 3.19.5 起，新训练使用固定系数与三组对照。3.19.4 的三组卡片预测仅用于拟合和回放，当时的强度图反映旧场面预测器快照。接续时可沿用已训练的卡片预测头，旧场面调制权重和强度不迁入新分支。首次从更早的场面头切换时，预测头计数和参考牌表从零开始。新旧输入共用六条标量，跨切换点应分段比较。
- 旧版动态调制中，`Policy_FiLM_Evaluated` 和 `Policy_FiLM_Published` 为 1 分别表示完成策略评估和替换生效快照。旧记录中的 `Policy_FiLM_Deployed_MSE` 是原生效预测器在非镜像留出集的误差，`Policy_FiLM_Relative_Gain` 是候选与生效头中较优者相对历史均值的误差降幅。旧版至少需要 4 局非镜像留出及有效离散度和基线，候选头优于基线和已有快照才会发布。强度每次最多改变 0.125，故旧图可能呈阶梯状。

- 仅有三点监督的旧事件缺少 `Eligible_Games` 和 `Fit_Decks`。扩大拟合抽样后，`All_MSE`、各阶段拟合误差和行数都受构筑与时点变化影响。非镜像留出增益沿用原选局、取点、盲均值抽样和按局平均的口径；跨运行比较时仍应核对构筑分布和局数。

- 早于 3.16.8 的事件可能重复计入截断，并将 Worker 预算结束的长度记为 1500。早于 3.17.1 的平均长度与平均奖励按 Worker 均值汇总，且平均奖励排除零均值 Worker。跨越这些边界时应分段比较。
- 早于 3.15.6 的 WindBot 执行器标签合并镜像与常规池，缺来源的旧卡池记录无法事后准确拆分。较早的配置文本也可能缺运行参数，读取时将缺项视为未知。
- `Opponent_Style/` 的目标来自冻结教师，`Opponent_Style_Current/` 的目标随当轮模型重算。查看含大量分组标量的已有运行时，可在标签过滤器粘贴以下表达式，只看当前手册的八项。

```text
^Opponent_Style_Current/(All_MSE|Heldout_Nonmirror_MSE_Gain|Heldout_Nonmirror_Games|Calibration_Gain_Over_Raw|Calibration_Gain_Over_Center|Distinct_Deck_Dispersion|Policy_FiLM_Strength|Update_Steps)$
```
