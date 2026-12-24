# TensorBoard Metric Reference

> Applies to Galatea-Core with Model Protocol V4.
> For users and developers: chart purposes, y-axes, logging locations, and trend interpretation.
> [中文](tensorboard_metrics.md)

The main PPO run groups scalars by rollout source, opponent, model update and prediction task. The visible charts depend on the training configuration and the samples available in an iteration. The Histograms panel shows planning distributions. The Text panel contains startup configuration, applied runtime changes and opponent-style details by iteration. Decks and WindBot executors have individual win-rate series. Independent imitation logs ten scalars in a separate run.

| Group | Question it answers |
|---|---|
| League / Deck_WinRates | Which opponents and decks are easier to win against during training? |
| Rollout | How much reward does a game produce, how many decisions occur, and how does it end? |
| Auxiliary_Targets | How many supervision labels are available, and what events occurred? |
| Auxiliary_Train | Given the current state and chosen action, can its consequences be predicted? |
| Planning | Without specifying the chosen action, is the representation informative about future resources and outcomes? |
| Train / PPO_Update | How do policy/value change, how much data is actually used, and which guards trigger? |
| Opponent_Style_Current | Can visible cards predict the opponent’s opening deck better than the historical mean? How much does error increase when the card evidence is removed? |
| Opponent_Opening | How many games did the learner complete and win with normal predictions, deck FiLM disabled, or access to the actual opening style? |
| Performance / Configuration | Where does runtime go, and which training settings are actually used? |
| Collection | How many valid samples does each source provide per worker-second, and did collection fail? |
| Imitation (separate run) | Does policy agree more with experts, and does agreement improve on held-out demonstrations? |

Jump to: [logging rules](#1-storage-axes-and-reading-rules) · [win rates](#2-league-training-game-win-rates) · [collection](#3-rollout-collection-outcomes-and-termination) · [labels](#4-auxiliary_targets-coverage-and-event-distribution) · [auxiliary prediction](#5-auxiliary_train-structured-predictive-learning) · [planning](#6-planning-latent-goals-and-policy-integration) · [training updates](#7-train-current-mini-batch-ppo-joint-update) · [update guards](#8-ppo_update-iteration-controls-and-actual-reuse) · [runtime and settings](#9-performance-and-configuration) · [independent imitation](#10-independent-imitation-metrics) · [WindBot](#11-windbot-main-training-opponent-metrics) · [opponent style and the empty-input comparison](#12-predicting-opponent-deck-style)

## 1. Storage, axes, and reading rules

### Files and interface

- Events are stored in `runs/<model_prefix>_<launch_date-time>/events.out.tfevents.*`. Each launch creates a run directory; resuming inherits iteration and train_step, so axes need not restart at zero. Matching prefixes do not establish matching model UUIDs.
- WebUI: **TensorBoard → Start TensorBoard**. Scalars shows scalar metrics, Histograms / Distributions shows planning distributions, and Text contains `Configuration/PPO`.
- Standalone launch: `python -m tensorboard.main --logdir ./runs`. Inspect resumed runs separately before comparing continuous steps.
- Sources: [SummaryWriter and configuration](../trainer.py#L1195), [WebUI TensorBoard module](../app.py#L5323).

### Frequency and statistical unit

| Group | Step axis | Frequency | Scope of one point |
|---|---|---|---|
| `League_Overall/*`, `League_Self/*`, `League_Opponent/*` | Collection iteration | After each collection | Game counters from successfully loaded Worker outputs; not cumulative training win rate |
| `Rollout/*` | iteration | After each collection | Valid episode counts or episode averages; see section 3 |
| `Auxiliary_Targets/*` | iteration | After merging | Label audit over valid training rows; not fractions of games |
| `Train/*`, `Auxiliary_Train/*`, `Planning/*` | Cumulative optimizer updates, train_step | Every 20-update position | Diagnostics for the current mini-batch, not iteration averages |
| `Planning_Histograms/*` | train_step | Every 200-update position | Current batch planning vectors or current gate parameters |
| `PPO_Update/*` | iteration | After each PPO update phase | Summaries of inspected batches and actual optimizer updates |
| `Performance/*` | iteration | After the corresponding phase | Complete collection/update durations and submitted-row throughput |
| `Collection/{source}/*` | iteration | After merging | Source rows, occupancy and worker allocation; zeros are recorded for empty sources |
| `Opponent_Style_Current/*` | iteration | Fitting metrics each round, holdout assessments every tenth round | Fitting scores the head before its update and holdout scores it afterwards. Each game has equal weight across its sampled states |
| `Opponent_Opening/*` | iteration | Each merge with group records and opponent opening conditioning enabled | Requires a Core terminal and at least one committed learner row. Section 12 explains the groups |
| `Configuration/PPO` | train_step at launch | Once per launch | JSON text of PPO settings and actual optimizer learning rates |
| `Configuration/Runtime` | iteration | At launch | Actual network dimensions, resume source and collection settings |
| `Configuration/Runtime_Update` | iteration | When a change is applied | Changed settings and effective iteration |
| `Performance_Details/Collection` | iteration | After collection | Text summary of collection phases, source costs and graph usage |

train_step advances only after a successful optimizer update. Logging conditions are checked before the update: the first point can be Step 0, and FP16 overflow skipping an update can produce repeated steps. Gradient norms are measured after backward and AMP unscaling, **before clipping**. Predictions and losses come from the pre-update forward pass.

The dark Smoothed line is TensorBoard display smoothing; the light line and Value are original logged values. A smoothed `Epochs_Completed=1.44` does not mean 1.44 whole epochs were completed: raw values are integers. Automatic axis zoom can magnify tiny changes; coverage_next changing from 0.9997 to 0.9999 is only 0.02 percentage points. See the [official TensorBoard guide](https://www.tensorflow.org/tensorboard/get_started) for dashboard presentation.

### Terms and y-axis units

- **Iteration**: one collection followed by PPO updates. **Mini-batch**: training rows handled in one optimizer update; an iteration contains multiple batches. **Epoch**: one traversal of that iteration's data.
- **Training row**: one retained training decision. **Game**: one duel, which can produce many rows. Decisions by both players and Core messages also have different counting rules.
- **Fraction/accuracy**: 0.8 means 80% of the specified denominator. Coverage means labels exist, Accuracy means predictions are correct, and WinRate means games were actually won.
- **Loss**: a training error score, not reward. BCE scores multiple yes/no predictions; cross-entropy scores class predictions; Smooth L1 scores numerical differences. Lower usually means better fit only for the same task, normalization, and comparable data. There is no universal passing threshold, and the value is not the average LP, card, or turn error.
- **RMS / Std / gradient norm**: overall magnitude, variation across samples, and parameter-update signal strength, respectively. None is a percentage. Gradient clipping limits excessively large signals; charts still show pre-clipping values.
- **Seconds / rows per second / nats**: runtime, training-row throughput, and policy entropy. Network magnitudes and normalized errors are not measured in original game units.

For example, `coverage_terminal=0.8` means 80% of training rows have terminal labels; `Terminal_Accuracy=0.8` means 80% of eligible rows' outcomes were classified correctly; `RuleBot=0.8` means 80% of that iteration's counted RuleBot games were won. Identify the quantity before interpreting its trend.

### Reading trends across charts

| Question | Pattern to look for | What to check |
|---|---|---|
| Is play improving against a fixed opponent? | Net wins increase across several fixed deals with the seats swapped, the same lists and the same decision mode | Training rates also depend on executor and deck mix. Pool each WindBot mode across rounds by summing wins and completed games before dividing |
| Is PPO updating effectively? | Positive optimizer update counts each round, measurable sample reuse and bounded fluctuations in KL and clip fraction | An early stop can follow many successful updates. Repeated stops with nearly zero updates warrant inspecting KL at the stop, learning rate and stored action probabilities |
| Is an auxiliary prediction improving? | Falling loss with similar label coverage and class frequencies, accompanied by improvement on rare classes or held-out examples | Fewer labels, more zero targets or a growing majority class can also improve training loss or accuracy |
| Is training producing more usable data per hour? | More accepted decisions per wall-clock hour with comparable configuration and stable shortfalls by source | The collection rate covers rollout time alone. For end-to-end throughput, divide total accepted rows by elapsed time including PPO |

## 2. League: training game win rates

See [league aggregation](../trainer.py#L2343), [worker settlement](../worker.py#L448), [league training](architecture_en.md#league-training-mechanism) and [Arena benchmarks and policy modes](features_en.md#launch--monitor-hub).

All values below are **wins / games counted in the group**, in [0,1]. First/Second identifies the learner’s seat (`train_p_id`). This table includes normal prediction and deck-FiLM-off games with committed learner rows. It excludes games where the learner received the actual opponent opening style (`Oracle`). Draws and valid truncations count only in the denominator. Aborted games roll back. See Section 11 for the separate WindBot denominator.

| Chart | Group and y-axis meaning | Interpretation and limits |
|---|---|---|
| `League_Overall/WinRate_Total` | Win rate across the sampled league opponents, including WindBot | Improvement in the mixed environment; changing opponent proportions also changes this value |
| `League_Overall/WinRate_First` | First-seat mixed-opponent win rate | Compare seats only after considering decks, opponents, and game counts |
| `League_Overall/WinRate_Second` | Second-seat mixed-opponent win rate | Exceeding first-seat performance does not automatically imply identity mislabelling |
| `League_Self/WinRate_Total` | Win rate against this iteration's current-weight copy | Approximately 0.5 under symmetric seats/decks and no truncation; not a strength curve that must rise |
| `League_Self/WinRate_First` | First-seat Self win rate | Reveals seat differences; finite samples can deviate from 0.5 |
| `League_Self/WinRate_Second` | Second-seat Self win rate | Truncation, inference paths, and deck asymmetry can also cause differences |
| `League_Opponent/Historical_AI` | Win rate against this model's historical pool | The pool changes as checkpoints are added; not a fixed opponent benchmark |
| `League_Opponent/RuleBot` | Win rate against the rule-based bot | Measures adaptation to this rule policy, not human/general-model strength |

A group with no counted games has no win-rate point for that iteration. Older runs may show zero for empty groups. Pool rates using game counts. Without the denominators these curves cannot establish the exact pooled rate.

`Deck_WinRates/{deck}_Total/First/Second` counts decisive ordinary pool games this iteration, excluding WindBot and oracle games. A missing subgroup produces no point. Thousands of TensorBoard cards represent thousands of metric series.

## 3. Rollout: collection outcomes and termination

Reward, length and termination statistics cover all groups with committed samples, including oracle games. Collection time, accepted steps and PPO updates also include these games. See [aggregation](../trainer.py#L2365), [worker rewards and GAE](../worker.py#L129), [training loop](architecture_en.md#training-loop) and [PPO controls](quickstart_en.md).

| Chart | Y-axis and aggregation | Interpretation and limits |
|---|---|---|
| `Rollout/Average_Reward` | Sum of returns of valid merged episodes divided by episode count, including zero returns | An increase against the same opponent mix means more reward per game. Check the win rate to distinguish terminal outcomes from step rewards |
| `Rollout/Average_Length` | Sum of actual ep_steps for valid episodes divided by episode count | Shorter games together with more wins against the same opponents support faster victories. Short losses or more truncations can also lower this value |
| `Rollout/Timeout_Rate` | Trusted nonterminal truncations divided by counted games, once per game | Inspect step limits, worker budgets and completed-game counts when this rises. Rollbacks have separate counters |
| `Rollout/Deadlock_Rate` | Worker deadlocks counter / total counted games | Aborts generally roll back before this counter; zero does not establish absence of errors/deadlocks |
| `Rollout/Draw_Rate` | Worker draws counter / total counted games | Tracks draw-like settlements, not all truncations or aborted games |

Episode reward is **the training trajectory's summed step_reward + final_reward**, not a discounted return. Current rewards are not strictly win/loss-only:

- Wins at up to 50 turns give +1; later wins give +0.05. Losses give −1; draws/nonterminal truncations have zero terminal reward.
- Model decisions after turn 40 incur −0.0001; after 300 model decisions within one turn, an additional −0.0005 applies.
- Repeated identical candidates in identical states without progress can incur −0.005 after the threshold: 5 for Cancel/Unselect, 10 for other actions. Retry can incur −0.001. This does not penalize every multi-material selection indiscriminately.
- Auxiliary/planning losses **are not rewards** and do not turn prediction accuracy into additional wins or reward.

Self and historical matches include both model seats’ decisions in `ep_steps`. RuleBot and WindBot actions use a different counting convention, so a changing opponent mix affects average length. A worker may roll a game back before settlement. Even when `Deadlock_Rate` stays at zero, check worker errors and `Collection/{source}/Aborted_Games` for failures.

## 4. Auxiliary_Targets: coverage and event distribution

Logging: [trainer.py label audit](../trainer.py#L2386). Computation: [summarize_auxiliary_targets](../auxiliary_targets.py#L357). Events: [event_history.py](../event_history.py#L326). Related functionality: [events and public hints](public_observations_en.md), [network and auxiliary targets](architecture_en.md#opening-decks-and-deck-encoding).

The first four denominators are merged training-row counts. The last five denominators are **rows with valid NEXT_DECISION labels**. All values are proportions in [0,1], not prediction accuracy or reward.

| Chart | Y-axis meaning | Interpretation and limits |
|---|---|---|
| `Auxiliary_Targets/coverage_next` | Rows with a reliable next-decision/Retry/true-terminal boundary | Near 1 is desirable; small unclosed tails can be missing |
| `Auxiliary_Targets/coverage_chain` | Rows with a reliable chain-end future summary | Only eligible chain contexts have this target; 0.4 does not imply 60% parsing loss |
| `Auxiliary_Targets/coverage_turn` | Rows with a reliable turn-end future summary | Higher coverage supplies more labels; truncated tails can reduce it slightly |
| `Auxiliary_Targets/coverage_terminal` | Rows with true Core-terminal future/outcome labels | Not the fraction of completed games; a game contributes many rows |
| `Auxiliary_Targets/retry_rate` | Valid immediate rows with the RETRY bit | Sustained growth warrants response/parser checks; near zero does not cover every failure |
| `Auxiliary_Targets/cancel_rate` | Valid immediate rows with CANCELLED | Includes legitimate cancellation; not all Decline/selection completion; rising does not prove a loop |
| `Auxiliary_Targets/state_changed_rate` | Valid immediate rows with STATE_CHANGED | LP/zone counts/chain depth changes or transition messages can set it; not tactical success |
| `Auxiliary_Targets/negated_rate` | Rows whose transition includes CHAIN_NEGATED | Can involve either player and a chain context; not successful AI interruption rate |
| `Auxiliary_Targets/disabled_rate` | Rows whose transition includes CHAIN_DISABLED | Distinct from activation negation; sparse rates do not directly measure strength |

Bits can coexist and need not sum to 1. coverage_terminal=0.9663 means about 96.63% of **rows** support true-terminal supervision, not 96.63% wins or only 3.37% truncated **games**.

## 5. Auxiliary_Train: structured predictive learning

Logging: [trainer.py joint loss and diagnostics](../trainer.py#L2973). Computation: [auxiliary_heads.py](../auxiliary_heads.py#L233). Related functionality: [auxiliary heads and gradient boundaries](architecture_en.md#opening-decks-and-deck-encoding).

These charts measure **consequence prediction**: after a specified action, will cancellation occur, which messages appear, how do resources change, and how and when does the game end? They do not score agreement with a hand-written optimal strategy or convert prediction accuracy into game reward.

Each point measures a training mini-batch, not an independent validation set. Heads consume the current representation and the **executed candidate** representation to predict consequences. Labels are constructed after collection and never used as inference inputs. An empty valid mask returns zero masked means; zero loss can therefore mean no usable targets, not perfect prediction.

| Chart | Y-axis and aggregation | Interpretation and limits |
|---|---|---|
| `Auxiliary_Train/Total_Loss` | Overall consequence-prediction error; Weighted mean of seven tasks: 1/1/0.5/1/1/0.5/0.25, total weight 5.25 | Excludes the outer 0.1 coefficient; compare matched versions and label distributions |
| `Auxiliary_Train/Backbone_Scale` | Strength of auxiliary backpropagation into shared representations; Gradient-bridge multiplier: zero for 100 updates, then ramps to 0.2 over 900 | A schedule, not prediction quality or a guarantee of a 20% total-gradient share |
| `Auxiliary_Train/Gradient_Norm` | Update signal strength on prediction decoders; Pre-clipping L2 norm of pure prediction/target-decoder parameters; cap 1.0 | Includes the planner target decoder; not auxiliary influence on the shared backbone |
| `Auxiliary_Train/Result_Loss` | Error predicting resolution, cancellation, Retry, negation, and other immediate results; Masked BCE-with-logits over 11 immediate result bits | Many negative sparse bits; low total loss alone is insufficient |
| `Auxiliary_Train/Message_Loss` | Error predicting which public message categories follow the action; Masked BCE over occurrence bits for 11 public Core-message groups | Does not reconstruct complete messages, card names, or every effect result |
| `Auxiliary_Train/Boundary_Loss` | Error predicting continued decisions, Retry, or game end; Masked three-class CE: next decision / Retry / terminal | Ordinary next decisions dominate; low loss can partly reflect majority-class frequency |
| `Auxiliary_Train/Immediate_Delta_Loss` | Error predicting LP, card-count, and chain-depth changes before the next boundary; Masked Smooth L1 over 20 normalized fields: two LP, 16 zone deltas, final/max chain depth | Many selections have zero resource change; not error in original units |
| `Auxiliary_Train/Future_Delta_Loss` | Error predicting resource changes at chain-end, turn-end, and terminal; Masked Smooth L1 over 18 LP/zone fields at chain-end, turn-end, terminal | Indicates future-resource learning; label coverage and changing board scales affect it |
| `Auxiliary_Train/Terminal_Outcome_Loss` | Error predicting loss/draw/win after the specified action; Masked CE for true-terminal loss/draw/win | Predicts actual future outcomes, not value regression targets |
| `Auxiliary_Train/Terminal_Remaining_Loss` | Error predicting remaining transition events until true terminal; Masked Smooth L1 for log1p(remaining transition events)/log1p(1500) | Not absolute turn error; 1500 normalizes labels rather than clipping them |
| `Auxiliary_Train/Result_Bit_Accuracy` | Per-bit accuracy over valid immediate rows×11 bits, logit≥0 means true | 99% is not 99% fully correct transitions or rare-negation recall |
| `Auxiliary_Train/Message_Bit_Accuracy` | Per-bit accuracy over valid rows×11 message groups | Class imbalance makes high values easy; independent per-class checks remain needed |
| `Auxiliary_Train/Boundary_Accuracy` | Argmax accuracy for three boundary classes on valid rows | Compare with an always-next-decision baseline |
| `Auxiliary_Train/Terminal_Accuracy` | True-terminal labelled rows' loss/draw/win classification accuracy | Not model win rate; repeated epochs and many states from one game are not independent tests |
| `Auxiliary_Train/Future_Valid_Fraction` | Mean validity across three future horizons in the current batch | Related to mean future coverage; batch and iteration statistics need not match |

The 11 result bits are Resolved, Retry, Cancelled, Declined, SelectionFinished, ChainNegated, ChainDisabled, Terminal, StateChanged, MessageOverflow, and MissedTiming. The 11 message groups cover turn/phase, movement/position, field control, summon, chain, target/equip, draw, LP, counters, battle, and public notifications. See [event definitions](../data_types.py#L107) and [message groups/zone order](../event_history.py#L24).

Continuous targets are actor-relative: LP delta/8000 and zone-count delta/5, both clamped to [−4,4]; chain depth/16 clamped to [0,4]. Zones include both players' deck, hand, monster, spell/trap, graveyard, banished, extra, and overlay. Remaining length counts both players' inter-decision transition events, including the current event, not only training-player actions.

## 6. Planning: latent goals and policy integration

Logging: [trainer.py](../trainer.py#L3154). Computation: [goal_planner.py](../goal_planner.py#L201). Integration: [galatea_net.py](../galatea_net.py#L1446). Related functionality: [planning paths and training boundaries](architecture_en.md#opening-decks-and-deck-encoding).

These charts measure a **future-oriented summary of the current position**. Unlike the action-conditioned auxiliary heads, the planner does not read which action was actually selected. State and deck context produce a vector informative about future resources, outcomes, and remaining length. Neighbouring-pair consistency measures continuity; cross-sample variation measures whether different positions remain distinguishable.

The planner generates a 128-dimensional `plan_latent` from the current state, deck style and global context. Separate projections carry both players’ opening styles into planning. The `NoDeckFiLM` group in Section 12 retains these projections. The target decoder runs during training or diagnostics. Separate bounded residuals carry the plan into policy and value.

| Chart | Y-axis and aggregation | Interpretation and limits |
|---|---|---|
| `Planning/Total_Loss` | Combined future-prediction and continuity error; Future/TerminalOutcome/Remaining/Consistency weighted 1/0.5/0.25/0.1, divided by 1.85 | Excludes outer 0.05; changing tasks/data can prevent monotonic decline |
| `Planning/Gradient_Norm` | Joint update signal strength on the planning path; Pre-clipping L2 norm of non-decoder planner, projections, and gates; cap 1.0 | Includes PPO and planning supervision; not directly comparable parameter importance |
| `Planning/Future_Loss` | Error predicting chain-end, turn-end, and terminal resources from the current position; Masked Smooth L1 for three 18-field future LP/zone summaries | Same targets as auxiliary future prediction, but no executed-candidate input |
| `Planning/Terminal_Outcome_Loss` | Error predicting eventual loss/draw/win from the position; True-terminal three-class CE from the planning representation | Training predictive performance, not independent validation or strength |
| `Planning/Terminal_Remaining_Loss` | Error predicting remaining transition events from the position; Smooth L1 over the same log-normalized remaining-event target | Low error does not imply exact absolute-turn prediction |
| `Planning/Consistency_Loss` | Difference between plan directions at eligible neighbouring decisions; mean(1−cosine(plan_a,plan_b)) over eligible neighbouring pairs | Lower means more directional continuity; forcing zero can erase needed plan changes |
| `Planning/Latent_RMS` | Overall planning-vector magnitude; sqrt(mean(z²)) across the current 128-dimensional batch | LayerNorm makes approximately 1 normal; does not imply constant plans |
| `Planning/Latent_Mean_Dimension_Std` | Average plan variation across batch samples; Batch std for each dimension, then mean over 128 dimensions | Near zero warns of cross-state collapse; growth alone does not establish interpretable goals |
| `Planning/Latent_Active_Dimension_Fraction` | Fraction of planning dimensions that vary across this batch; Fraction of dimensions with batch std>0.01 | 1 means all dimensions vary, not full matrix rank or independent meanings |
| `Planning/Pair_Cosine` | Plan-direction similarity at eligible neighbouring decisions; Mean cosine similarity of eligible neighbouring pairs | Approximately 1−Consistency_Loss when pairs exist; inspect cross-batch std too |
| `Planning/Pair_Valid_Fraction` | Coverage of eligible pair starts used for continuity supervision; Valid adjacent pair starts / (batch size−1) | Not fraction of participating rows; maximum at batch512 is about 256/511≈0.501 |
| `Planning/Terminal_Accuracy` | Planning outcome classification accuracy over true-terminal labelled rows | Neither eventual game win rate nor held-out validation accuracy |
| `Planning/Future_Valid_Fraction` | Mean validity across the batch's three future horizons | Same definition as the auxiliary metric; coverage, not prediction quality |
| `Planning/Policy_Gate_RMS` | Gate magnitude on the planning-to-action-probability path; sqrt(mean(tanh(policy gate)²)), in [0,1] | Slow opening indicates participation; 0.045 does not mean 4.5% strength contribution |
| `Planning/Value_Gate_RMS` | Gate magnitude on the planning-to-return-estimation path; sqrt(mean(tanh(value gate)²)), in [0,1] | Learns independently; near-one saturation merits review, not celebration |

The actual residual is `tanh(gate) × 0.5 × tanh(projection(plan))`. Gate RMS omits the projection and 0.5 multiplier; it is not a logit, value, or gradient contribution percentage. Shared inputs use the Backbone_Scale bridge; the planner/gates and prediction decoders occupy separate parameter groups.

Consistency pairs contain adjacent training decisions by the same actor in the same turn/phase. Non-overlapping two-row units survive shuffling. At batch 512, Pair_Valid_Fraction≈0.44 corresponds to approximately 88% of rows in real pairs, **not 44% row coverage**. Different players, phases, and games need not have consistent plans.

### Planning_Histograms: not scalar y-axes

| Distribution | Logged tensor | How to read it |
|---|---|---|
| `Planning_Histograms/Plan_Latent` | All current batch plan_latent elements | Inspect width, tails, or collapse to constants; bell shape does not establish tactics |
| `Planning_Histograms/Policy_Gate` | Current model's channelwise tanh(policy gate) | Gradual spreading from zero means opening; a central spike can mean inactive channels |
| `Planning_Histograms/Value_Gate` | Current model's channelwise tanh(value gate) | Compare with policy gates; distributions need not match |

Histogram value axes contain tensor values, bucket heights count elements, and stacked/time axes use train_step. Distributions uses percentile bands. Step values on the time/stack axis are optimizer update counts, **not latent values or sample confidence**. These distributions are not predicted win-rate curves.

## 7. Train: current mini-batch PPO joint update

Logging/computation: [trainer.py](../trainer.py#L3073). Policy shift: [ppo_control.py](../ppo_control.py#L20). Related design: [PPO framework](architecture_en.md#ppo-training-framework), [KL early stopping](architecture_en.md#interpreting-kl-early-stopping).

**Policy** is the probability distribution over legal actions; **Value** is expected training return, not win probability. GAE advantage estimates whether a sampled action was better or worse than the value baseline. Policy updates increase positive-advantage action probabilities and decrease negative-advantage probabilities. Value fits GAE return targets combining later rewards and estimated values, not just terminal ±1 outcomes. See [PPO controls](quickstart_en.md#ppo-update-controls).

Let `d=log π_new(a|s)−log π_old(a|s)`, `r=exp(d)`, and A be the iteration-normalized GAE advantage. Metrics below use sampled actions in the current batch, not the entire state space.

| Chart | Y-axis and formula | Interpretation and limits |
|---|---|---|
| `Train/Total_Loss` | Combined objective optimized by this update; Policy + 0.5×Value − entropy_coef×Entropy + 0.1×AuxiliaryTotal + 0.05×PlanningTotal | Can be negative; not an unweighted sum or a supervised loss that must always fall |
| `Train/Policy_Loss` | Objective adjusting action probabilities according to advantage; −mean(min(rA,clip(r,1−ε,1+ε)A)) | Positive/negative values and fluctuations can be normal; advantages change each iteration |
| `Train/Value_Loss` | Difference between estimated return and this batch's GAE return target; Smooth L1 between value and GAE lambda-return | Not error against true win probability or pure Monte Carlo returns |
| `Train/Entropy` | How spread out choices are: higher is more random, lower is more concentrated; Mean entropy of legal-candidate masked policy, in natural-log nats | Maximum is about log(candidate count), zero for one option; option structure affects averages |
| `Train/Approx_KL` | How much the policy changed relative to the collection policy; Sampled-action estimate mean(exp(d)−1−d) | Policy shift, not intelligence; not exact full-distribution KL on a fixed evaluation set |
| `Train/Clip_Fraction` | Fraction of sampled-action probability ratios outside PPO's permitted interval; mean(abs(r−1)>ε) | ε defaults to 0.2; out-of-range ratios, not exact fraction of gradients clipped |
| `Train/Explained_Variance` | How well value predictions explain variation in batch return targets; 1−Var(return−value)/Var(return); zero for tiny target variance | Can be negative, maximum 1; low residual variance does not guarantee unbiasedness/generalization |
| `Train/Gradient_Norm` | Joint update signal strength on the shared backbone; Pre-clipping backbone-group L2 norm; cap 0.5 | Includes auxiliary/planning gradients on shared parameters, excludes separate groups; >0.5 does not mean clipping failed |

Entropy is not confidence in a correct answer. Three equally likely candidates have entropy ln(3)≈1.10; a single legal candidate has zero entropy even without a learned strategy. Falling entropy more clearly indicates increasingly distinct preferences only when candidate counts and types are comparable.

KL measures the magnitude of change, not its quality. Low KL can mean stability or almost no updates. Clip_Fraction=0.2 means about 20% of sampled-action ratios are outside the interval, not that 20% of training data was removed.

High explained variance is not “95% terminal prediction accuracy”: GAE targets include value bootstrapping and this measures training samples. Outcome-classification accuracy, return-regression explained variance, and game win rate are different quantities.

### Opening card representations

| Metric | Measurement | Interpretation |
| --- | --- | --- |
| `Train/Opening_Card_Gradient_Norm` | Every 20 optimizer steps, on the Train axis. L2 norm of joint loss gradients for card attention and output normalization, after unscaling and before clipping. Excludes both gates | The first backward pass can yield zero with new gates. If gradients stay near zero with open gates, check candidate coverage and the gradient path. Compare spikes with backbone gradients and KL |
| `Opening_Cards/Context_RMS` | Every tenth iteration after a successful PPO update. Within each group of matching card token, section and opening count, center the vectors across decks and compute their RMS after applying the entity and action gates. Report the median over groups | Measures the absolute variation of a card across opening decks. Rising gate magnitudes alone can raise this value |
| `Opening_Cards/Context_Ratio` | Divide each group’s variation by the RMS of its uncentered gated vectors. Take the median across groups with positive denominators | For similar deck pools, increases in both metrics indicate that deck variation also gained relative weight. If the ratio rises while absolute variation falls, check for a shrinking denominator |

Each measurement samples up to 64 evenly spaced indices from the player's profiles referenced that iteration and deduplicates encoded lists. Each group spans at least two decks. Both gates contribute equally regardless of play frequency. Variation needs comparable groups and the ratio needs nonzero output. **Text** under `Opening_Cards/Details` reports deck and group counts, active groups, gate RMS values, raw variation and gated total magnitude. `Skipped_OOM` indicates insufficient GPU memory for this measurement.

Compare deck sources and group counts before reading trends. If both measures keep falling with stable gates, retest on a fixed sample. Larger distances alone do not establish stronger play. Use paired games to check decisions and outcomes. These diagnostics have no effect on the loss.

## 8. PPO_Update: iteration controls and actual reuse

Definitions: [PPOUpdateAudit](../ppo_control.py#L47). Ordering: [trainer.py](../trainer.py#L3008). Related functionality: [PPO framework](architecture_en.md#ppo-training-framework), [KL explanation](architecture_en.md#interpreting-kl-early-stopping).

| Chart | Y-axis and aggregation | Interpretation and limits |
|---|---|---|
| `PPO_Update/Requested_Epochs` | Configured maximum traversals, default 4 | An upper limit, not a guarantee of four learning passes |
| `PPO_Update/Epochs_Started` | Entered epochs, including the interrupted pass | Exceeding Completed usually means mid-iteration KL stopping |
| `PPO_Update/Epochs_Completed` | Entirely traversed mini-batch loops | Integer; a loop can finish despite skipped nonfinite batches |
| `PPO_Update/Optimizer_Updates` | Successfully completed mini-batch optimizer steps | Persistent zeros/collapse merit checks; not forward-pass count |
| `PPO_Update/Effective_Epochs` | Actual sample uses in successful updates / accepted rows | Can be fractional; real reuse, not a smoothed KL statistic |
| `PPO_Update/Samples_Updated` | Sample uses in completed optimizer updates, counting repeated epochs | Not unique environment interactions |
| `PPO_Update/Skipped_Tail_Samples_Per_Epoch` | Accepted row count % mini_batch_size | Random incomplete tails are unused; up to511 at batch512, not all discarded rows |
| `PPO_Update/KL_Early_Stop` | Whether KL stopping triggered, 0/1 | Persistent1 means update-limited, not failed training or proven convergence |
| `PPO_Update/First_Pass_KL_Skipped` | First-pass rows skipped by KL stopping, including the triggering batch, excluding the random tail and earlier gradient skips | Lower means better first-pass coverage at equal budgets. Zero with a stop flag usually means a later pass stopped |
| `PPO_Update/First_Pass_Full_KL_Max` | Largest verified first-pass mean KL over all final candidates, when available | Above 1.5×target directly stops the update. Check isolated sampled spikes against this value |
| `PPO_Update/First_Pass_KL_Continued` | Sampled spikes cleared by the optional check, in mini-batches | Read with skipped rows and actual updates. Clearance alone does not prove an optimizer step or a win-rate gain |
| `PPO_Update/Target_KL` | Configured target, default0.02 | Zero disables the finite threshold, not nonfinite protection; frequent stops alone do not establish an incorrect threshold |
| `PPO_Update/KL_Stop_Threshold` | 1.5×Target_KL, default0.03 | A trigger, not a strict bound on every logged value |
| `PPO_Update/Approx_KL_Mean` | Mean of inspected mini-batch mean KL values | Not final full-batch re-evaluation; includes checks along the update path |
| `PPO_Update/Approx_KL_P50` | Median of those mini-batch means | Not a percentile of individual actions' KL |
| `PPO_Update/Approx_KL_P95` | 95th percentile of mini-batch means | Higher means some batches shift more; not per-action tails |
| `PPO_Update/Approx_KL_Max` | Maximum inspected mean KL, including the stopping batch | Crossing0.03 can be the trigger; not automatically a failed guard |
| `PPO_Update/Clip_Fraction_P50` | Median mini-batch clip fraction | Need not match a Train single point |
| `PPO_Update/Clip_Fraction_P95` | 95th percentile of mini-batch clip fraction | Does not mean95% of samples were clipped |
| `PPO_Update/Nonfinite_Batches` | Minibatches with nonfinite KL, clip fraction, loss or gradient norm in any group, or updates skipped by FP16 scaling | Aim for zero. Check isolated spikes against optimizer updates and investigate repeated increases. Early stops due to finite KL above the limit are counted separately |

### Why can KL_Max exceed the threshold?

Each batch is forwarded, its KL/clip registered, then checked. KL above 0.03 stops **before backward on that batch**, ending remaining joint policy/value/auxiliary/planning updates. Already-completed updates stay in place and the next iteration collects normally. The stopping batch enters PPO_Update Max/percentiles but not the ordinary Train backward-diagnostic points.

This does not project the policy back into a strict KL region. Completed updates may measure 0.05 on a subsequent batch; stopping prevents further updates rather than guaranteeing every state's KL≤0.03. PPO clipping is not a strict full-distribution constraint either. See [Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) for the rationale behind additional KL stopping.

For example, an iteration with Effective_Epochs≈1.05, Completed=1, Started=2 completed one traversal and stopped early in the second, **not no learning**. Persistent first-batch stops/near-zero updates warrant checking old log-probs, sampling/update modes, learning rate, and data shifts before simply widening the threshold.

## 9. Performance and Configuration

Sources: [collect_rollouts](../trainer.py#L1930), [run_training_loop](../trainer.py#L3222), [configuration text](../trainer.py#L1195). Related design: [central inference](architecture_en.md#central-batched-inference-service), [CUDA semantic allocation boundaries](architecture_en.md#direct-cuda-semantic-aggregation).

| Chart/text | Y-axis or contents | Interpretation and limits |
|---|---|---|
| `Performance/Collection_Seconds` | Complete collect_rollouts seconds, including launch/loading, waiting, cleanup, merge/statistics | Near-timeout behavior points to a collection budget, not GPU-update duration |
| `Performance/PPO_Update_Seconds` | Complete update_policy seconds including transfers, reconstruction, forward/backward, audit | KL reducing update count also reduces time; not direct operator speedup |
| `Performance/Rollout_Steps_Per_Second` | Accepted merged training rows / Collection_Seconds | Not all Core actions/sec or per-Worker throughput; multiply by duration to estimate accepted rows |
| `Configuration/PPO` | gamma, lambda, requested/actual lr, entropy, clip, epochs, target KL, multiplier, mini_batch at launch | Text, not a scalar; actual optimizer lr matters when resuming |

The `runtime` block in `Configuration/PPO` records workers, target rows, time budget, device, PyTorch/CUDA versions, compilation, CUDA Graphs and transfer layout. `Configuration/Runtime` records network size, opponent mix, mirror probability, resume path and learning rates. `Configuration/Runtime_Update` identifies the iteration when a runtime change took effect. Read the memory log for peak VRAM and RSS, and `collection_phase_seconds` for time spent in each rollout phase. [Collection timing](architecture_en.md#cuda-graph-acceleration-for-central-inference)

### Collection throughput by source

`Collection/{source}/*` uses `self`, `hist`, `windbot` and `rule`. Values are recorded after each merge; the X-axis
is the collection iteration. Unassigned/empty sources also write zeros. Sources: [Trainer aggregation](../trainer.py),
[Worker commits](../worker.py) and [shared counters](../rollout_cursor.py).

| Tag template | Y-axis and recording | Interpretation and limits |
|---|---|---|
| `Collection/{source}/Accepted_Steps` | Successfully merged training-model action rows; excludes opponent actions, rollbacks and unreceived files | Available PPO rows, not optimizer reuse count; minibatch-tail handling is unchanged |
| `Collection/{source}/Sample_Fraction` | Source Accepted_Steps / all merged rows; zero for an empty iteration | Actual sample distribution, not configured worker probabilities; extra RuleBot games contribute here |
| `Collection/{source}/Worker_Seconds` | Summed worker occupancy for the source, including process launch, loading, reset, games, labels, assignment waits, save and cleanup | Can exceed elapsed collection time in parallel; observed failed-worker time remains included. Precision is limited by 5-second counter updates and process-exit observation |
| `Collection/{source}/Steps_Per_Worker_Second` | Accepted_Steps / Worker_Seconds, using a tiny positive denominator at zero | Per-worker yield, not GPU throughput or aggregate wall-clock throughput; executor, deck, game length and concurrency affect it |
| `Collection/{source}/Aborted_Games` | Recorded reset/parser/label and other failed games, attributed to actual opponents | Investigate increases using logs; unpublished counters from forcibly terminated workers cannot be recovered, so this is not a complete failure rate |
| `Collection/{source}/Assigned_Workers` | Initial workers assigned to the source in this iteration | Not a sample quota; excludes extra RuleBot games handled by workers assigned elsewhere. An empty history pool assigns its workers to self-play |

Quota mode also records the following after each merge. Disabled-mode gaps are not zeros:

| Tag template | Y-axis and recording | Interpretation and limits |
|---|---|---|
| `Collection/{source}/Target_Steps` | Rounded source share of the base target; empty history transfers to self, positive shares have a minimum of1, and a zero-share RuleBot supplement has target1 | A target, not an instruction to slice games; Rule target1 requests one valid game and retains every sample in it |
| `Collection/{source}/Shortfall_Steps` | max(0,Target_Steps−Accepted_Steps), using final merged rows | Persistent deficits warrant checking timeouts, errors or capacity; overshoot reports0, not exact proportion agreement |
| `Collection/{source}/Participating_Workers` | Distinct workers that received a task for this source during the iteration | Includes failed tasks; one worker can serve several sources, so their sum can exceed worker count |

Workers count terminal games and valid truncations separately. The live panel shows worker-committed counts before
merging and final valid counts afterward; lost files can make them differ. The existing game-audit `steps` includes
both modeled players and cannot substitute for training-row counts. CPU/central/WindBot timings reuse the existing
ledger and accumulate at game end; startup/save overhead only enters worker-seconds. Quota scheduling estimates sample rates and game lengths from completed tasks. Each new process estimates rates locally. The status table excludes assignment waits and includes setup and writes. For comparisons across versions, use the timing breakdown or the original TensorBoard `Worker_Seconds` with a consistent denominator.

Open **Text** → `Performance_Details/Collection` for the collection summary at each step. Match `run_id`, `iteration` and `accepted_rollout_steps` before comparing with a separate inference report.

- Compare `sources` at similar accepted counts. Rising `t_central` can include queueing and both seats in self-play. Check `t_local_opponent` and `t_pass1_cpu` for historical opponents. Times add across parallel workers. `place_skips_central` and `place_skips_local` count single-zone prompts that saved a preliminary pass, including work in aborted games.
- In `sources.hist`, divide `hist_single_actions` by the sum of `hist_single_actions` and `hist_policy_forwards` to measure how often one legal slot eliminated final scoring. `hist_prepass_skips` counts additional preliminary passes skipped beyond the single-zone case. Both passes can be skipped for one prompt. Counts include work before a rollback.
- For historical ONNX sessions with a derived action graph, `onnx_full` counts full graph calls and `onnx_reused` counts calls that reused the current state and ran only the action graph. `onnx_changed` records recomputation after state changes and `onnx_disabled` records deactivation of reuse. Skipping a preliminary pass may move full graph execution to final scoring. Compare the sum of both CPU inference times divided by accepted historical samples.
- In quota mode, `quota.reservation_capacity` limits the combined reservation for committed rows and games in progress. It may exceed `quota.merge_capacity`, the row capacity of the CPU merge buffer. Use `accepted_rollout_steps` for actual yield. If final waits fall but overshoot increases, check accepted samples per second alongside PPO update counts.
- `batch_wait_ms` is the shared wait budget after the server drains queued requests. Compare round-trip latency with average batch size and accepted samples per second. Smaller batches can offset latency gains.
- Under quotas, `sources` includes `task_wait_seconds` for time waiting for assignments. Its subset `final_wait_seconds` counts the last wait on confirmed stop or timeout. Waits follow the preceding source. Initially idle workers use self-play until their first assignment. High final waits may mean a source finished early. Concurrent waits can sum to more than wall time.
- `active_worker_seconds` subtracts assignment waits once from total occupancy, retaining startup, games and writes. `steps_per_active_worker_second` divides accepted samples by that time and is null at zero duration. If raw yield drops while active yield holds and final waits grow, check the last source to finish. If both yields drop, check encoding, inference and opponent times. Worker probability mode has no assignment waits.
- With CUDA Graphs, divide `round_eager_batches` by the sum of that count, `round_captures` and `round_replays`. This covers regular action batches only. A lower fraction is useful when throughput improves too. In `round_replacements`, compare `replays` after admission with `capture_ms`. Few replays with long captures suggest little benefit. `round_growth_block` records a memory check that prevented larger replacements.
- With profiling enabled, check `complete_profiles` against `observed_workers` before interpreting `worker_backends` time totals. The final wait is part of total task wait. Compare `collection_cuda_memory` peaks between runs. Individual worker rows and sampled batch times remain in the diagnostic JSON.

Historical ONNX game logs count full forwards, reuse hits and recomputation after state changes. `Collection/hist/Steps_Per_Worker_Second` depends on opponent decisions, session loading and concurrency. Central round-trip time includes both self-play seats, queuing, micro-batch waits, transfers and forward passes. Historical CPU inference and WindBot replies are timed separately.

WindBot startup includes assets, process creation and the handshake. It is already included in `Collection/windbot/Worker_Seconds`. For mean response latency, divide `WindBot_Training/Bot_Response_Seconds` by `Bot_Responses`. Compare completed games and sample shortfalls alongside latency.

## 10. Independent imitation metrics

Source: [independent trainer](../integrations/imitation/workflow.py), writing
`runs/imitation_<run_id>/events.out.tfevents.*`. Ten additional scalar tags are separate from PPO.
Each records once per completed BC epoch; X is an imitation pass, not a PPO iteration or Core event.
BC resume preserves run/epoch and purges later stale event displays. Training statistics span changing
mini-batch weights during an epoch; validation is read-only with final epoch weights. Single-choice
forced states contribute to neither.

| Chart | Y-axis and aggregation | Interpretation and limits |
|---|---|---|
| `Imitation_Train/cross_entropy`, `Imitation_Validation/cross_entropy` | Mean natural-log `-log π(expert action)` over effective examples | Lower means assigning more probability to demonstrations, not higher playing strength. Falling train/rising validation may indicate overfitting |
| `Imitation_Train/balanced_cross_entropy`, `Imitation_Validation/balanced_cross_entropy` | Mean CE with inverse teacher-effective-count weights | Teachers contribute equally overall; balanced validation CE identifies best checkpoints without test data |
| `Imitation_Train/top1_accuracy`, `Imitation_Validation/top1_accuracy` | Fraction of effective examples whose argmax equals the expert label,0–1 | Agreement, not proof the label is uniquely good or optimal |
| `Imitation_Train/effective_samples`, `Imitation_Validation/effective_samples` | Effective multi-choice examples measured this epoch | Usually constant for fixed data; not cumulative events or forced/unmapped/invalid examples |
| `Imitation_Train/learning_rate` | BC optimizer's configured learning rate | Currently fixed and separate from main PPO |
| `Imitation_Train/optimizer_updates` | Cumulative BC mini-batch optimizer steps, continuing on resume | Training budget, not games or playing strength |

Per-teacher/prompt counts, CE and Top1 are in each experiment's `epoch_*.json` under `breakdown`, not
thousands of scalar cards. `result_*.json` records parent, dataset digest, saved and best-validation
checkpoints. Actual game outcomes, aborts and completed-game win rates are in `evaluation.json` and
cannot be replaced by action accuracy. See [explicit workflow and cache usage](core_trajectories_en.md#3153-independent-imitation-workflow).

## 11. WindBot main-training opponent metrics

Enabling WindBot opponents records match statistics in the main PPO event file at each rollout merge. Each game contributes to its actual mirror or regular-pool mode. `Configuration/WindBot` records `mirror_probability` at game start. A value of 50% can yield different completed-game counts. Mixed selection uses `mixed` in the run configuration and `mirror` or `training-pool` in each game’s CSV row, including startup failures after mode selection. [Trainer aggregation](../trainer.py#L1727) · [Worker settlement](../worker.py)

Completed-game counts, win and draw rates, executor breakdowns and the per-game CSV exclude the oracle group. Failures, truncations, accepted steps, response counts and timing cover all groups. The sum of `Games_Completed`, `Games_Aborted` and `Games_Truncated` therefore omits completed oracle games and can understate the number of starts.

| Chart/text | Vertical axis or recording | Interpretation and limits |
|---|---|---|
| `League_Opponent/WindBot` | Model wins / trustworthy completed WindBot games this iteration, 0–1 | Real draws count in the denominator; failures/truncations do not. No completed games means no zero point. Changing executor/build mixes differ from a fixed benchmark |
| `WindBot_Training/Games_Completed` | Successfully processed games with a genuine Core terminal, excluding oracle games | Zero when none qualify. Games without learner actions can count here. Section 12 requires a committed learner row |
| `WindBot_Training/Games_Aborted` | Uploaded diagnostics for startup, connection, parsing or target-alignment failures | Failed games supply no training actions. Workers killed before upload are absent; also consult process logs |
| `WindBot_Training/Games_Truncated` | Budget/long-game truncations without a genuine terminal or infrastructure failure | Original truncation/GAE rules apply without invented outcomes |
| `WindBot_Training/Accepted_Model_Steps` | Model action rows from WindBot games actually committed to PPO | Excludes Bot replies, Pass1 queries and rolled-back rows. Sample share need not match Worker allocation probability |
| `WindBot_Training/Bot_Responses` | Successfully received Bot replies in uploaded diagnostics | Not training steps; a selection chain may contain multiple replies |
| `WindBot_Training/Bot_Response_Seconds` | Summed wall time for those successful replies, including refreshes/waiting | Neither pure Bot compute nor an average; compare alongside response/game counts |
| `WindBot_Mirror/WinRate` | Per-mode model wins / genuine completed games this iteration, 0–1 | Mirror and training-pool distributions remain separate; draws count, aborts/truncations do not; no point without completed games |
| `WindBot_Mirror/DrawRate` | Genuine draws / completed games for the mode, 0–1 | Budget truncations are not draws |
| `WindBot_Mirror/Games` | Completed games for the mode this iteration | Denominator count; zero when none complete |
| `WindBot_Mirror/WinRate_First` | Model wins / completed games in the corresponding mode and seat, 0–1 | No point without that seat's completed games; the model is not always P0/first |
| `WindBot_Mirror/WinRate_Second` | Model wins / completed games in the corresponding mode and seat, 0–1 | No point without that seat's completed games; the model is not always P0/first |
| `WindBot_Mirror/Games_First` | Completed-game denominator for the corresponding seat rate | Zero does not mean a0% win rate |
| `WindBot_Mirror/Games_Second` | Completed-game denominator for the corresponding seat rate | Zero does not mean a0% win rate |
| `WindBot_Pool/WinRate` | Per-mode model wins / genuine completed games this iteration, 0–1 | Mirror and training-pool distributions remain separate; draws count, aborts/truncations do not; no point without completed games |
| `WindBot_Pool/DrawRate` | Genuine draws / completed games for the mode, 0–1 | Budget truncations are not draws |
| `WindBot_Pool/Games` | Completed games for the mode this iteration | Denominator count; zero when none complete |
| `WindBot_Pool/WinRate_First` | Model wins / completed games in the corresponding mode and seat, 0–1 | No point without that seat's completed games; the model is not always P0/first |
| `WindBot_Pool/WinRate_Second` | Model wins / completed games in the corresponding mode and seat, 0–1 | No point without that seat's completed games; the model is not always P0/first |
| `WindBot_Pool/Games_First` | Completed-game denominator for the corresponding seat rate | Zero does not mean a0% win rate |
| `WindBot_Pool/Games_Second` | Completed-game denominator for the corresponding seat rate | Zero does not mean a0% win rate |
| `WindBot_Executors/{Mirror,Pool}/<executor>/WinRate` | Model wins / trustworthy completed games for that mode and executor, 0–1 | Written only with completed games; executor labels are not measured ratings |
| `WindBot_Executors/{Mirror,Pool}/<executor>/Games` | Completed-game denominator for the associated win-rate point | Check sample size before interpreting fluctuations |
| `Configuration/WindBot` | Active/reserved rosters, fixed builds, upstream levels, file/runtime hashes, allocation and model deck mode | Text, not a scalar. Records this launch's settings; resuming does not automatically enable opponents |

`league_weights` in `Configuration/PPO` gives the configured shares in RuleBot, WindBot, historical and self-play order. Read `Collection/{source}/Sample_Fraction` for the accepted mix. To combine mirror and pool wins, divide their total wins by their total completed games. A rising overall rate with flat per-mode rates can follow a change in the mix of completed games. [WindBot training configuration](../integrations/windbot/README.md#optional-main-training-opponents)

Ordinary `Deck_WinRates` groups decisive games by deck name and may combine same-name builds from different pools. WindBot rates include genuine draws in the denominator. The WindBot dashboard reads `web_data/windbot_history_<run_id>.csv` and supports comparison by mode, executor, model pool, seat and outcome.

## 12. Predicting opponent deck style

<a id="predicting-opponent-deck-style"></a>

`Opponent_Style_Current/` uses the rollout iteration as its horizontal axis. The predictor estimates a style vector for the opponent’s opening main and extra decks. After each effective PPO update, the trainer encodes the complete lists with the current model to produce targets. It averages squared error across coordinates (MSE), then across sampled points within each game, and finally across games with equal weight. The targets change with the model. Check gains, deck mix and sample counts when comparing iterations.

### Prediction errors and holdout evaluation

Each policy forward pass and the trainer’s later sampling use the same nine observation fields from the learner’s perspective to identify three groups of cards.

1. Cards the seat can currently identify and knows the opponent originally owned. A change of control preserves that ownership.
2. Known cards in the opponent’s deck and cards known to have at least one copy in their hand.
3. Previously revealed cards that may still be in the opponent’s hand.

Each group contributes the mean static features of its distinct cards and `ln(1 + distinct count)`. Empty groups contribute zeros. The predictor input omits positions, reveal order, copy counts, the current decision maker, the player’s decklist and legal actions. The policy reads per-card features cached for this round. The trainer later extracts features for sampled rows without rerunning the backbone. Only the independent predictor receives gradients from this loss. [Observation sampling](../trainer.py#L1509) · [Grouping and encoding](../deck_encoder.py#L364) · [Opening targets](../deck_encoder.py#L580)

**Check holdout gain first, then test the contribution of the cards.** Open **Text → Opponent_Style_Details/Round** at the same evaluation iteration as the scalar chart. Both `Heldout_*` comparisons evaluate the supervised predictor before calibration on the same nonmirror holdout games.

- `Heldout_Nonmirror_MSE_Gain` = historical mean MSE − normal prediction MSE. The trainer re-encodes up to 64 previous fitting lists with the current model and averages them. Positive gain beats this constant guess.
- `Heldout_Nonmirror_Evidence_Gain` = the same predictor’s empty-input MSE − normal prediction MSE. Zeroing all three feature groups and counts preserves the predictor’s learned biases. A positive value means the cards reduced error. A negative value means they increased error on this sample. The comparison includes states that already had no card evidence. [Empty-input comparison](../trainer.py#L410)

For example, historical mean, empty-input and normal errors of 0.050, 0.041 and 0.040 yield gains of 0.010 and 0.001. Most of the advantage is already present with no cards. If the second gain stays near zero, check `Heldout_Nonmirror_Evidence_Rows / Heldout_Nonmirror_Rows`. With sparse coverage, many inputs are identical in both conditions. Repeated positive values for both gains with broad coverage and diverse decks give stronger evidence that the predictor uses cards in other games.

| Scalar | Reading the trend |
|---|---|
| `Opponent_Style_Current/Heldout_Nonmirror_MSE_Gain` | Every tenth iteration, compare the historical mean with the predictor. A rise from below zero closes the gap. Missing historical lists or nonmirror samples leave a gap in the chart |
| `Opponent_Style_Current/Heldout_Nonmirror_Games` | Count of nonmirror games in this assessment, including repeated lists. When the count drops, a few games can move the gain substantially |
| `Opponent_Style_Current/Calibration_Gain_Over_Raw` | Original MSE minus calibrated MSE. Positive values mean the correction helps on states with evidence. Check the next curve to see whether a constant guess would suffice |
| `Opponent_Style_Current/Calibration_Gain_Over_Center` | MSE of the calibration target mean minus calibrated MSE. Sustained positive values support distinguishing builds. Values near zero mean little advantage over a constant. Negative values favor the mean |
| `Opponent_Style_Current/All_MSE` | Fitting error before this iteration’s update. If it keeps falling, check holdout gain to distinguish better prediction from targets growing closer together |
| `Opponent_Style_Current/Distinct_Deck_Dispersion` | Mean coordinate variance across distinct encodable opponent lists, equally weighted. Requires at least two lists. Persistent shrinkage toward zero on a fixed set of different decks warrants checking for collapse |
| `Opponent_Style_Current/Update_Steps` | Cumulative successful predictor updates. Usually rises by one per eligible iteration. On a plateau, inspect `Skipped_No_PPO_Update`, `Skipped_Nonfinite` and `Observed_States` |
| `Opponent_Style_Current/Policy_FiLM_Strength` | Fixed coefficient available to the next rollout’s normal prediction group after fitting. Zero when the branch is disabled or the predictor is unready, 0.25 when ready and enabled. A plateau is expected. Holdout gains do not adjust the coefficient |

**Reading the two calibration curves together**

After a successful supervised step the trainer [fits a correction](../trainer.py#L175) using the two preceding iterations. Every tenth iteration it scores the actual new snapshot, the raw predictor and the calibration target mean on the same nonmirror holdout states with visible evidence. Each game has equal weight. All three training groups can supply cases. Even oracle games use the visible-card predictor for scoring. The older holdout gain includes empty evidence and uses a different reference.

A publication at the end of iteration 100 first affects collection at 101. PPO KL at 100 measures changes before publication. A missing score at 100 can mean that the holdout had no eligible evidence. Check `Calibration_Published` separately.

For example, errors of 0.012 for the original predictor, 0.005 for the mean and 0.006 after calibration give gains of +0.006 and −0.001. The correction reduces error but a constant still does better. When both gains stay positive, check cases absent from the recent sample and the number of games before drawing conclusions. These curves measure prediction error. The trainer never uses the gains as a publication threshold or a reward.

In **Text → Opponent_Style_Details/Round**, all of the following fields start with `Calibration_`.

- `Published` is 1 when the policy receives the calibrated predictor for the next rollout. A zero keeps the previous weights, or leaves a new predictor inactive. The separate field `Policy_Predictor_Ready_At_Start` records whether a predictor was available for the rollout just completed
- `Saved_Games/Rows` count games and states retained this iteration for later fits. `Fit_Rounds/Games/Decks/Rows` count the earlier fitting sample. `Games` and `Rows` count the current evaluation sample. The curves require successful publication and eligible holdout states
- `Raw_MSE`, `Center_MSE`, `Adjusted_MSE` and `Reference_MSE` compare the original head, calibration target mean, corrected output and up to 64 historical lists. The last requires an available reference. `Unseen_Games` and other `Unseen_*` fields use only exact opening lists absent from the calibration sample. Similar builds and previous training exposure remain possible.
- `Seconds` is included in the fit timer. `Skipped_Insufficient_History` means the preceding two iterations supplied fewer than two distinct eligible opponent lists. `Skipped_Missing_Target`, `Skipped_Invalid_Fit` and `Skipped_OOM` indicate unavailable targets, a degenerate or invalid fit, or insufficient GPU memory before publication. `Score_Skipped_Nonfinite` and `Score_Skipped_OOM` affect only evaluation after publication

**Coefficient and actual influence.** The `opponent_style_film_strength` field in `Configuration/Runtime` reports the coefficient allowed at startup. The opponent opening vector enters layered FiLM, shared state and planning at the same points as the learner’s own opening vector, with independent parameters. The 0.25 coefficient multiplies the bounded opponent contributions. It cannot be interpreted as a 25% share of decision influence. The new gates and both projections start at zero. Learned weights and currently visible evidence determine the actual effect. [Opening branch](../galatea_net.py#L467) · [Layered conditioning](../galatea_net.py#L1112) · [State and planning](../galatea_net.py#L1179)

| TensorBoard tag | What is recorded |
|---|---|
| `Opponent_Style_Details/Round` | The **Text** panel in the same event file records computed JSON fields by iteration, including phase errors and the empty-input comparison |
| `Performance/Opponent_Style_Current_Target_Seconds` | Seconds spent refreshing the policy’s per-card feature cache and encoding current and reference opening lists |
| `Performance/Opponent_Style_Current_Fit_Seconds` | Combined seconds spent sampling, extracting card features, scoring and fitting, including extra comparisons on evaluation iterations |

**Sampling and holdouts.** Each iteration samples at most 512 game segments and 3,072 states. The trainer first selects up to 256 evenly spaced games. Every tenth iteration, if there are at least two such games, it reserves about one fifth as whole games for evaluation with the updated predictor. Only fitting games in this group supply historical reference lists. Extra fitting slots prioritize decks missing from the sample. The holdout applies only to this iteration’s predictor. PPO may use the same games and other fitting games can share those decks. [Game selection](../deck_trajectory.py#L314) · [Sampling](../deck_trajectory.py#L383) · [Scoring and fitting](../trainer.py#L371)

`Early` is the first committed decision, `Middle` covers decisions 2–64 and `Late` starts at 65. For fitting, the middle phase gets about one interval per 16 decisions and the late phase one per 32, up to four intervals per phase as the budget allows. The sampled position rotates within each interval. Each holdout game contributes at most one point per phase. If only late games show positive gains, compare early and late errors on the same games that reached the late phase to account for their deck mix.

| Text field | Interpretation |
|---|---|
| `Registered_Rows`, `Labeled_Rows`, `Unique_Decks`, `Labeled_Decks` | Accepted decision rows with opponent deck references, rows with encodable targets and distinct deck counts for each group |
| `Eligible_Games`, `Fit_Games`, `Fit_Decks` | Eligible segments, segments used for fitting and distinct opponent decks in those fitting segments. Read `Fit_Decks / Labeled_Decks` for deck coverage |
| `Planned_States`, `Observed_States`, `Evidence_Rows` | Planned fitting and holdout states, states with features extracted and those with at least one valid card in any group |
| `<scope>_Rows`, `<scope>_MSE` | Pre-update fitting counts and error for all games, nonmirror games and each group’s early, middle and late phases. Each scope gives its games equal weight |
| `Reference_Games`, `<scope>_Reference_MSE`, `<scope>_MSE_Gain` | Available historical game count, historical mean error and reduction in error relative to that mean |
| `Heldout_Games`, `Heldout_<scope>_*` | Holdout games and post-update counts, errors and gains in each holdout group |
| `Heldout_Nonmirror_Games`, `Heldout_Nonmirror_Deck_Dispersion` | Count of nonmirror holdout games and mean coordinate variance of their distinct opponent targets. Dispersion is zero with fewer than two lists |
| `Heldout_Nonmirror_Evidence_Rows`, `Heldout_Nonmirror_Empty_MSE`, `Heldout_Nonmirror_Evidence_Gain` | Nonmirror holdout states with card evidence, the same head’s empty-input error and the error reduction with normal input. The last two fields require evaluable nonmirror states |
| `Update_Steps`, `Skipped_Nonfinite`, `Skipped_No_PPO_Update` | Successful predictor updates, nonfinite-value skip indicator and skip indicator for an iteration without an effective PPO update |
| `Policy_FiLM_Published`, `Policy_FiLM_Evaluated` | The first mirrors `Calibration_Published` on the current branch. A snapshot can be updated while conditioning is disabled. The legacy assessment flag stays at 0. Check `Heldout_Games` for holdout evaluation |

### Opening style groups and win rates

With opponent opening conditioning enabled, the learner draws one group per game. In self-play the other seat always acts on its own observations. All three groups contribute to PPO, which reuses the group and inputs from collection. **Each group counts only games with a Core terminal and at least one committed learner row.** Draws count in the denominator. Truncations and rollbacks are excluded. The shares of completions and training rows may differ from the assignment probabilities. [Assignment and counting](../worker.py#L415) · [Aggregation by iteration](../trainer.py#L1708)

| TensorBoard tag | Interpretation |
|---|---|
| `Opponent_Opening/Predicted_Games` | Completed normal prediction games, assigned with 85% probability. When the predictor is unready or no cards are visible yet, the opponent contribution is zero and the group stays the same |
| `Opponent_Opening/Predicted_WinRate` | Normal prediction wins divided by completed games in this group. Measures performance under the current mix of opponents and decks |
| `Opponent_Opening/NoDeckFiLM_Games` | Completed games with deck FiLM disabled, assigned with 10% probability. The learner disables layered modulation from its current and opening decks and the opponent’s opening deck. Global FiLM and deck information in shared state and planning remain available |
| `Opponent_Opening/NoDeckFiLM_WinRate` | Win rate with deck FiLM disabled. The gap from normal play reflects multiple conditioning paths together and cannot isolate the effect of the opponent predictor |
| `Opponent_Opening/Oracle_Games` | Completed oracle games, assigned with 5% probability. The rollout model encodes the opponent’s full main and extra decks at game start. This vector replaces the prediction throughout the game, even before any public evidence |
| `Opponent_Opening/Oracle_WinRate` | Oracle win rate. Compare with normal play to check whether earlier and more complete opening information helps. The learner must still learn to use it, so this rate can fall below normal play |
| `Opponent_Style_Details/Opening_Groups` | One JSON record per iteration in **Text**. The keys `normal`, `no_film` and `oracle` identify the groups above. Each reports `games`, `wins` and `draws` by source (`self`, `hist`, `rule`, `windbot`). Missing sources can be omitted |

**Check game counts first, then compare within each source.** A group with zero games logs its count and leaves the rate blank. With only five oracle games, one extra win changes the rate by 20 percentage points. In Text, sum wins and completions separately across iterations for the same source before dividing. A persistent oracle lead warrants checking evidence coverage and holdout errors. If all groups look similar, check counts, opponent mix and whether the branch has learned to use deck information. Each group plays different games, so a single iteration cannot tell you what changing the input would have done in the same game.

## Appendix: comparing older event files

- Training from 3.19.5 uses a fixed coefficient and three comparison groups. In 3.19.4 the card predictor was limited to fitting and replay evaluation. The strength chart then described the existing state-based policy snapshot. Resuming can retain a trained card predictor. The old state-based projections and strength do not transfer to the new branch. The first switch from a state-based predictor resets the update counter and reference history. Both inputs use the same six scalar tags, so compare trends separately across the switch.
- Under previous dynamic conditioning, `Policy_FiLM_Evaluated` and `Policy_FiLM_Published` were one for completed policy assessments and replacement of the active snapshot respectively. Historical `Policy_FiLM_Deployed_MSE` measured the active predictor’s nonmirror holdout error. `Policy_FiLM_Relative_Gain` measured the fractional error reduction of the better predictor relative to the historical mean. The old rule required at least four nonmirror holdout games, valid dispersion and a valid baseline. To be published, the candidate had to beat that baseline and any active snapshot. Strength moved by up to 0.125 per assessment, explaining steps on historical charts.

- Events recorded with the three-point fitting sampler omit `Eligible_Games` and `Fit_Decks`. Fitting a wider range of decks and states changes the population behind `All_MSE`, phase fitting errors and row counts. The nonmirror holdout gain retains the same game selection, sampled positions, blind reference sampling and game weighting. Check deck mix and game count when comparing runs.

- Before 3.16.8, a truncation could be counted twice and a worker-budget exit could be logged as 1,500 steps. Before 3.17.1, average length and reward were means of worker means, and workers with a mean reward of zero were excluded from the reward average. Compare trends separately across these boundaries.
- Before 3.15.6, per-executor WindBot tags combined mirror and regular-pool games. Old pool records without provenance cannot be reliably separated. Treat missing runtime configuration fields in older events as unknown.
- `Opponent_Style/` used a frozen teacher. `Opponent_Style_Current/` re-encodes its targets with the model from the same iteration. For runs containing many scalar breakdowns, paste this tag filter to select the eight curves in this guide.

```text
^Opponent_Style_Current/(All_MSE|Heldout_Nonmirror_MSE_Gain|Heldout_Nonmirror_Games|Calibration_Gain_Over_Raw|Calibration_Gain_Over_Center|Distinct_Deck_Dispersion|Policy_FiLM_Strength|Update_Steps)$
```
