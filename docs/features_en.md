# 📚 Feature Guide

> Complete guide to all Galatea-Core modules, including WebUI and CLI tools.

> Model Protocol V4, checkpoint format 3, observation revision 28. See [public observations](public_observations_en.md) for checkpoint and replay compatibility.

---

## 📋 Table of Contents

- [WebUI Module Details](#webui-module-details)
  - [Meta Dashboard](#meta-dashboard)
  - [Training Manifold](#training-manifold)
  - [Launch & Monitor Hub](#launch--monitor-hub)
  - [Assets & Deck Management](#assets--deck-management)
  - [Resource Sync Hub](#resource-sync-hub)
  - [Semantic Knowledge Engine](#semantic-knowledge-engine)
  - [Storage & Logs](#storage--logs)
  - [Holographic Replay](#holographic-replay)
  - [Model Deployment & Packaging](#-model-deployment--packaging)
- [CLI Mode](#cli-mode)
- [Model Deployment Tool](#model-deployment-tool)
- [Parameter Reference](#parameter-reference)
- [FAQ](#faq)

---

## WebUI Module Details

### Meta Dashboard

**Overview**: Real-time win rate statistics for each deck during training.

#### Main Features

1. **Overall Dashboard**
   - Overall Win Rate: all decks ranked by total win rate
   - Going First Win Rate: each deck's win rate when going first
   - Going Second Win Rate: each deck's breakthrough rate when going second
   - Counter Matrix: training win rates between decks within the current filter. Large matrices paginate both sides for styling and allow full CSV export. Pagination does not change statistics; unplayed matchups stay blank, not 0% wins. Colors consistently represent 0–100%

2. **Dual Deck Comparison**
   - Select two decks for detailed comparison
   - View direct head-to-head records
   - Analyze first/second advantage

#### Usage

1. Select **📈 Meta Dashboard** in sidebar
2. Use slider to select iteration range for analysis
3. Switch between environment pools (if multiple deck folders exist)
4. View statistics

**WindBot tab**: select `windbot_history_<run>.csv` for separate mirror and training-pool sections.
Filter executors; pool games also support model-pool filters and per-deck results. Win rate uses genuine
completed games including draws; aborts/truncations remain separate. Tables include seat denominators.
Curves describe training samples, not a fixed benchmark. Ordinary pool rankings/matrices exclude
WindBot. Identifiable legacy mirror rows are separate; legacy pool rows lack enough provenance to
split reliably. Both CSV families from the most recently updated run are selected by default and can
be managed in the storage repository's match-data page.

![Meta Dashboard](图片/卡组生态大盘.png)

---

### Training Manifold

**Overview**: Embedded TensorBoard for real-time training metric monitoring.

See the [TensorBoard Metric Reference](tensorboard_metrics_en.md) for complete axes, frequencies, source/functionality links and trend interpretation. The table below is a quick reference, not the full aggregation specification.

#### Key Metrics

| Metric | Meaning | How to read changes |
|--------|---------|-------------|
| `Train/Total_Loss` | Combined policy, value, entropy and weighted auxiliary/planning objectives | Need not decrease monotonically; watch for non-finite values and persistent discontinuities |
| `Train/Policy_Loss` | Clipped policy objective | May oscillate around zero and is not a standalone playing-strength metric |
| `Train/Value_Loss` | Smooth L1 between values and GAE lambda-returns | Read alongside target distributions and explained variance; need not narrow monotonically |
| `Train/Entropy` | Entropy of the distribution over legal actions | With similar legal menus, a decline means the policy favors fewer actions. If fixed-match results also worsen, inspect early loss of exploration |
| `Train/Approx_KL` | Approximate old/new policy divergence | Small and stable; avoid persistent spikes |
| `Train/Clip_Fraction` | Fraction of probability ratios outside the clip interval | Not the exact fraction of gradients clipped; interpret alongside KL |
| `Train/Explained_Variance` | Share of return-target variation explained by the value network | An increase under a comparable sampling distribution means smaller relative residuals. Persistent negative values warrant checking returns and truncation targets |
| `Train/Gradient_Norm` | Pre-clipping joint gradient norm on PPO-base parameters, excluding separate planning/prediction groups | Finite and without sustained abnormal spikes |
| `Rollout/Average_Reward` | Equal-weight mean of nonzero Worker episode-reward means | Not a game-weighted mean; inspect win rates and opponent composition |
| `League_Overall/WinRate_Total` | Win rate over the mixed league pool | Read alongside Rule/Self/Hist splits to avoid opponent-mixture bias |
| `Performance/Rollout_Steps_Per_Second` | Valid rollout samples collected per second | Stable or increasing |
| `Performance/Collection_Seconds` | Collection duration for the iteration | Stable at comparable batch and opponent composition |
| `Performance/PPO_Update_Seconds` | PPO update duration for the iteration | Stable at comparable sample counts |

#### Usage

1. Select **📉 Training Manifold** in sidebar
2. Click **🚀 Start TensorBoard**
3. Wait for TensorBoard service to start
4. View curves in embedded window, or open link in new tab

TensorBoard is launched as a module by the active bundled Python, so no separate command is required on the system `PATH`. The Stop button only terminates a service verified as belonging to this project; if another program owns port 6006, it is left running and the UI reports the conflict.

![TensorBoard](图片/TensorBoard.png)

---

### Launch & Monitor Hub

**Overview**: Core control panel for training and arena.

#### Three Function Tabs

##### 🔥 Start Training (Train)

Configure and launch AI training tasks.

**Checkpoint Loader**:
- Select existing `.pth` model to resume training
- Select "None" to train from scratch
- New training accepts a filename prefix, while `model_id` is an automatically generated UUID with no manual edit control
- Resume inherits UUID, prefix, embedded iteration, and network architecture from the checkpoint and checks directory identity conflicts

**Model Architecture Parameters**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| d_model | Feature dimension | 256 |
| n_heads | Attention heads | 4 |
| n_layers | Transformer layers | 2 |

> ⚠️ When resuming, architecture params are auto-locked from checkpoint.

**Training Environment Config**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| Target Iterations | Total training iterations | 5000 |
| Batch Size | Steps per update | 4096 |
| Mini Batch | PPO update batch | 512 |
| Workers | Parallel processes | 4 |
| Training Device | auto / cpu / cuda | auto |

**Advanced Toggles**:
- **Central Batched Inference**: Always enabled; all workers stay on CPU
- **Disable Compile**: Recommended on Windows or when the compiler toolchain is incomplete
- **Export ONNX**: Export synchronously at every 10-iteration checkpoint for historical opponents in workers
- **Core protocol**. Training reads the layout used by the bundled public Core. Verify message compatibility before switching engines.
- **Central Inference Data Transfer**: keep Batched Transfer (recommended) for normal CPU/CUDA training. Per-field Transfer (original) is for performance comparisons or investigating problems. See [batched transfers](architecture_en.md#dtype-packed-transfers)
- **Central inference timing**: enable when collection is slow to inspect time spent waiting, transferring data and computing. Detailed timing covers the first 200 batches by default. Full-iteration counts, sparse timing samples and worker load times are included. Leave it off for normal training. Reports are under Storage & Logs → Runtime Diagnostics; see [field definitions](architecture_en.md#central-inference-timing-diagnostics)

RuleBot self-check optionally compares native and player observations at the first 32 decision
points across both players. It adds query/encoding cost, never drives a model and does not enable
online inference. See the [player observation contract](core_trajectories_en.md#player-observation-contract-and-field-comparison).

**What the model sees at a decision**

Each seat observes its own opening Main and Extra Deck, the visible board and public events between decisions. Cards use exact vocabulary IDs. Lua effect slots identify matching effect descriptions. Summon methods the Core cannot establish remain unknown. Side Decks and the opponent’s complete decklist stay outside the single-duel policy input. [Public observations](public_observations_en.md) · [Semantic assets](code_semantics_en.md)

The Core supplies the choices and constraints for each prompt. Types 15/20/23 select a complete combination. Type 26 selects or unselects an item at each prompt. The policy scores candidates using the visible state and its own deck representation. PPO updates also use observed outcomes and genuine terminals to supervise auxiliary predictions. See [architecture](architecture_en.md) for the paths into the policy.

##### 🏟️ Start Arena (Duel)

Test trained models in battle.

**Config**:
- P0 Model: Attacking AI model
- P1 Model: Opponent (select "None" for RuleBot)
- Normal Arena samples each game. A fixed schedule shuffles two deck orders per deal. Players keep their orders when swapping seats. An odd game count leaves the final game unpaired. If an old plan’s card codes or deck hashes differ from the current decklists, regenerate the plan and use it for all models being compared
- P0 Deck: Current weighted ranges, one physical pool, one virtual pool, or one exact deck
- P1 Deck: The same four independent modes, plus Follow P0 Range and Use Exact P0 Deck
- Decision Policy: Greedy Argmax, training-distribution sampling at T=1.0, or adjustable deployment-temperature sampling
- Game Count: Total test games
- Thought Frequency: Save AI decision record every N games

Normal Arena preserves the existing default: P0 samples a range under current global weights and P1 independently samples inside P0's resolved range. Benchmark mode saves plans and results; use the same plan, policy, and temperature for a direct cross-model comparison.

#### Paired WindBot strength benchmark

Read the executor and checkpoint lists in the Arena and open **Paired WindBot strength benchmark**. Choose the checkpoints and mirror executors. Each checkpoint plays twice per deal and executor, once per seat. The model plays greedily. WindBot makes its own randomized decisions.

```bash
python main.py windbot --benchmark --model models/galatea_iter_1300.pth --compare-model models/galatea_iter_1500.pth --benchmark-executor Blue-Eyes --benchmark-executor Albaz --games-per-seat 8 --seed 73
```

Each run under `arena_benchmarks/windbot/` contains `plan.json`, raw game captures and `summary.json`. Use `--benchmark-plan PATH` to replay the deals with new checkpoints. The Core and replay receive the injected order. Model inputs follow the acting player's visibility.

Win rates include terminal wins, draws and losses. Truncations and aborts have separate counts. A paired difference requires both seats to finish for both models. The 95% bootstrap interval resamples whole deals within each executor. Sparse or constant strata can yield a wider bounded interval.

“Interventions” counts how often the model starts avoiding a branch. “Early Type26 interventions” (`type26_cycle_interventions`) counts the subset triggered early by two identical Type 26 cycles. “Leaf tried once” counts interventions where the deepest action occurred only once.
“Greedy choice changes” counts decisions where soft restrictions changed the legal greedy first choice. One intervention may change zero, one or several choices. Rates per thousand use the model’s decisions.

“Select/unselect changes” counts switches to untried replies during repeated material selection. A switch that alters the original greedy first choice also counts toward “Greedy choice changes”. The two counts can overlap. Older reports leave this field blank.

##### 🛠️ Rules Self-Check (Stress Test)

High-speed pure RuleBot battles to verify engine and script stability.

**RuleBot** remains the default with the existing random deck-pool workflow. Select **WindBot**, read compatible executors, then choose two WindBots or WindBot against mirrored RuleBot. Executors retain their fixed upstream decks. Batches support 1–100 games with random Core starts; the installed optional runtime is reused without downloading or compiling components.

WindBot self-check always saves raw captures under `replays/link_captures/`. Holographic recordings under `ai_thoughts/` and post-game independent replay verification are optional. Verification adds runtime cost. Failures stop the batch without replacing opponents or producing training samples. Neither rule bot produces model win predictions.

#### Live Terminal Mapping

Bottom of page shows real-time training/arena logs:
- **Full Terminal Logs**: Complete output
- **Alert Extraction**: Auto-extract error messages

![Launch & Monitor Hub](图片/启动与监控中枢.png)

---

### Assets & Deck Management

**Overview**: Manage deck files, staple pools, environment weights, and virtual mix pools.

#### 🃏 142 Announcement Add-on Pool

`meta_staples.json` adds cards to Type 142's known-candidate range. Own Main/Extra cards, known hands, and public cards are collected automatically; the add-on pool supplies currently unknown environment cards, not an independently preferred pool or whitelist. All sources are combined and filtered by Core's RPN predicate. Only an empty filtered pool triggers a database search under the same predicate.

**Features**:
- Add card: enter a numeric code present in the current database; eight-digit padding is not required
- Remove card: select and delete unwanted cards
- Preview list: view additional codes; running processes cache this configuration, so restart affected training/duel processes after edits

> 📖 See [Special Handling - 142 Announce Pool](special_handling.md#142-宣言池包装逻辑)

#### 📂 Deck & Pool Management

Manage `.ydk` deck files in `decks/` directory.

**Features**:
- Upload decks: supports `.ydk` format
- Create subfolders: as different "environment pools"
- Holographic deck viewer: visualize deck contents
- Batch operations: move, delete deck files

#### 🌐 Online Dynamic Environment Builder

Auto-fetch decks from online libraries like YGOProDeck with scheduled auto-updates. Each online pool independently selects Latest or Random mode, batch size, and a capacity cap (100 decks by default); only that pool's oldest excess deck files are removed.

![Online Fetch](图片/在线爬取卡组.png)

**Features**:
- Select target labels (Tournament TCG/OCG, Meta Decks, Casual, etc.)
- Set fetch quantity and depth mode (Latest/Historical Random)
- One-click fetch auto-creates environment pool
- **Background Daemon**: Set global cycle interval to auto-pull new decks from API periodically, ensuring AI always faces the latest meta

**Available Labels**:
| Label | Source |
|-------|--------|
| 🏆 Tournament TCG/OCG | Event top decks |
| ⚔️ Meta Decks | Current meta staples |
| 🎉 Non-Meta | Rogue brews |
| 📺 Anime Decks | Character-themed decks |
| 🕰️ Special Formats | Edison/Goat/Speed Duel |

#### ⚖️ Dynamic Environment Weight Scheduler

Control sampling probability for each environment pool during training.

**Features**:
- Set weight per pool (0.0 ~ 10.0)
- Categorized by source (Online/Virtual/Local pools)
- Bulk set applies to all pools in category at once
- Takes effect immediately, Workers read on next game

> 📖 See [Special Handling - Global Weights](special_handling.md#卡组权重调整global-weights)

#### 🧠 Virtual Mix Pool Builder

Create cross-pool mixing recipes, allowing decks from different physical pools to battle each other.

**Features**:
- Create virtual mix pool recipes
- Mix multiple physical pools with per-pool weights
- Automatically appears in global weights panel after creation

> 📖 See [Special Handling - Virtual Mix Pools](special_handling.md#虚拟伪装池模块virtual-mix-pools)

---

### Resource Sync Hub

**ONNX Engine Update** is available only here. Check versions/dependencies or replace/create same-name ONNX files in original training directories, refreshing PTH asset metadata while preserving identity and learning state. No automatic packaging. See [ONNX engine updates](code_semantics_en.md#onnx-engine-updates).

**Overview**: Sync latest card data and scripts from official repositories.

#### Sync Targets

- **Update Core Code**: Pull latest framework code from GitHub
- **Update CDB, Exact Vocabulary & Scripts**: Sync `cards.cdb` and `script/` from MyCard/official repos plus the cross-machine authoritative `card_vocab.json` from Galatea
- **Deck Compatibility Preflight** checks each original `.ydk` code against the card database and V4 vocabulary, then checks `script/` and `script/official/` for the Lua script the engine loads. Alternate artwork uses the original card’s script. Distinct cards sharing a name under the rules use their own scripts. Non-Pendulum Normal Monsters can be used without a script. Missing Main or Extra resources exclude a deck from BO1 sampling. Side-only issues are reported separately and still allow BO1 play

#### Advanced Options

- **GitHub Download Route**: direct by default, with GH-Proxy, GHProxy or a custom HTTPS prefix. The sync and semantic hubs select routes independently without changing source URLs, remotes or global Git configuration. Git rewrites apply only to the current command; ZIP, Raw, CDB, vocabulary and complete semantic assets use the chosen route. Custom non-GitHub file sources stay direct. Third-party availability is not guaranteed; switch routes or use direct access on failure
- **CDB file / vocabulary repository or file source**: independently configurable; one model lineage requires one append-only vocabulary, and divergent token assignments cannot be merged
- **Script Repo Source**: Specify custom script repository URL
- **Force Overwrite**: Override local modifications

![Resource Sync](图片/资源同步.png)

On **Local/Custom Card Vocabulary**, acknowledgement immediately enables **Check and Append New Cards**; clearing it disables the button again. Acknowledgement alone never modifies the vocabulary. The existing CLI validation and append-only IDs remain in place.

### Project Documentation

Click **📖 Open Project README** in the sidebar to read the local `README.md` or `README_EN.md` for the current UI language. Relative Markdown links navigate inside the viewer, including section anchors, language links and local images; external URLs still open external sites. Browser back/forward navigation returns to previous documents, and missing files show an error. Viewing public documentation does not start downloads or training.

---

### Semantic Knowledge Engine



**Overview**: Parse Lua scripts to extract semantic features for AI learning.

#### ⚙️ Execution Hub

Scan all Lua scripts in `script/` directory to extract semantic information.

**Options**:
- **Physical Clear**: Delete the local KB, Hash map, and code-semantic vectors before a full rebuild
- **Remote Sync**: download structured knowledge, Hash mappings, code vectors/index and modern provenance; do not scan local Lua
- **Local Extraction/Continuation**: validate source, dependencies, encoder and chunking policy; reuse unchanged slots, regenerate changed same-key content and rebuild legacy vectors without provenance on the first update. Sync and local updates work independently or as sync-then-continuation
- **Model-side static table**: Exact-card-token/Lua-effect-slot cache. Compatible PTH checkpoints can automatically use current semantics when IDs and vector encoders remain compatible, preserving weights and recording content changes. Exact replay and ONNX retain content validation; unknown historical bases need evidence. See [semantic updates](code_semantics_en.md#existing-models-and-semantic-updates)

#### 🧬 Custom Hash Explorer

Select a category to inspect its normalized Lua template and the cards and slots that use it. A card can appear at several slots. Select the card and slot to open that slot in the viewer. The unclassified group contains effects with insufficient evidence for a category.

#### 🔍 Card Semantic Viewer

Enter a card code or part of a local card name. The viewer shows printed text from the local CDB, Lua slots, menu references and [conditions by source slot](code_semantics_en.md#reading-the-card-viewer). Choose a custom category button to open its catalog page with the matching member highlighted.

#### 🧪 V3 Observation Audit

- Training and Arena generate independent reports only with `--protocol-audit`; RuleBot self-check remains enabled by default
- Reports are stored under `system_logs/protocol_v3_audit/`
- Full-bundle validation cross-checks KB effect slots, code-vector rows, and index keys
- Reports can be filtered by source to inspect chain-structure anomalies and effect-slot mappings
- The audit parses Lua `Stringid` offline on demand, with no extra script reads during training

![Semantic KB](图片/语义知识库.png)

---

### Storage & Logs

**Overview**: Manage all files generated during system operation.

#### Managed File Types

| Tab | Directory | File Type |
|-----|-----------|-----------|
| System Logs | `./system_logs/` | `.log` |
| V3 Audit Reports | `./system_logs/protocol_v3_audit/` | `.json` |
| Runtime Diagnostics | `./system_logs/inference_profiles/`, `./system_logs/player_view_audit/` | Separate timing/observation JSON groups for viewing, export and deletion |
| Thought Records | `./ai_thoughts/` | `.json` |
| Trajectory & Imitation Files | `./replays/`, `./replay_data/imitation/`, `./models/imitation/` and matching TensorBoard | Source replays, captures, traces, caches, reports, logs and BC checkpoints |
| Model Storage | `./models/` | `.pth`, `.onnx`, `.onnx.data`, `.artifacts.json` |
| Match Data | `./web_data/` | `.csv` |
| TensorBoard | `./runs/` | Binary |

#### Common Functions

- View/preview file contents
- Export (download) files
- Batch delete
- One-click purge (requires confirmation)

V3 audit reports have a dedicated tab for preview, download, batch deletion, and
confirmed purge. Removing these diagnostics does not affect models, checkpoints,
or semantic assets. If the corresponding audited task is still active, its next
periodic flush may recreate a deleted report.

Model storage is grouped by embedded `model_id`, then by embedded iteration. ONNX
uploads must include both the graph and every referenced `.onnx.data` file. Deleting
an iteration removes its PTH, ONNX, external data, and artifact manifest together.

The WebUI warns about the same prefix with different UUIDs, or one UUID with multiple prefixes.
Resume and overwrite authorization always use the embedded UUID rather than trusting filenames alone.

Use **Trajectory & Imitation Files** to inspect, download or remove entire batches. Files are grouped by data batch or BC experiment. Older files are grouped by their recorded source. After selecting a batch, adjust individual files as needed. Deletion preserves external source files. For inspection, conversion, example extraction and dataset splits, open the first **Independent Imitation Learning** tab. [Workflow and quality boundaries](core_trajectories_en.md#3135-external-ingestion-and-isolated-quality-gates)

![Storage & Logs](图片/存储与日志仓库.png)

---

### Holographic Replay

**Overview**: Holographic Replay Format 3 presents both players' decisions, Core resolution events and V4 action semantics as one synchronized timeline. Older formats 1/2 remain viewable without fabricating missing information.

#### Interface Components

1. **Board View**
   - True coordinate card layout
   - Dynamic display of hand, field, graveyard zones
   - Highlight both players' acting cards and every target
   - Directional arrows for chains, attacks, movement, equips, and targeting; direct attacks point to opposing LP
   - LP before/after/delta display and ghost origins for cards that have already moved away
   - Expand either player's complete initial Main and Extra Deck; duplicate cards are grouped with counts, while older recordings show a compatibility notice when this metadata is absent

2. **Decision List**
   - Show all available actions
   - Show probabilities for both P0 and P1 models and the actual RuleBot response
   - Highlight each player's final chosen action
   - Expose Select/Unselect/Finish/Cancel, selection bounds, result sets, material values, and Core prompt fields
   - Click any candidate row to preview its card images and highlight the actor, targets, and materials on the board without changing the recorded decision
   - Main Phase operations name their concrete card target; summon method, source zone, and monster category are displayed separately. When standard Core provides no direct evidence, replay explicitly says the exact method is unknown instead of guessing from an Extra Deck card type

3. **Playback Controls**
   - Previous/Next step
   - Auto-play (adjustable speed)
   - Timeline slider
   - Selecting another replay stops playback and returns to frame 0

4. **Event Timeline**
   - Records moves, summons, sets, chain construction/resolution, attacks, draws, counters, and LP events
   - Board snapshots are deduplicated through a state table so abnormal long games do not copy the full board into every frame
   - Older JSON recordings with inline states and P0-only decisions remain readable

#### Vision Toggles

- 👁️ P1 Hand: Show/hide opponent hand
- 👁️ P0 Hand: Show/hide own hand
- 👁️ P1 Set: Show/hide opponent face-downs
- 👁️ P0 Set: Show/hide own face-downs
- 🔄 P1 Flip: Rotate opponent perspective 180°
- 📊 P1 Confidence: Show/hide the P1 model or RuleBot candidate-confidence table

Full deck lists are post-game audit metadata only. They are never exposed to the Arena model and do not change training observations.

With a full PTH, enable **Record AI prediction curves** in Arena to plot win probability, draw probability and predicted remaining transition events, each from the model seat’s own view. The standard ONNX artifact provides action logits and a value estimate. A fourth chart shows the mean squared error of the predicted opponent style when the seat uses a full PTH with a trained style head and the opponent’s opening deck is known. Select individual charts to display up to two per row. Clear all four to keep just the readings below. The dashed line marks the current raw frame. Dots mark each seat’s latest recorded prediction at or before that frame. Each seat has its own row of values with source steps and a separate terminal comparison. Older replays display the predictions stored in the file. [Prediction semantics](core_trajectories_en.md#evaluation-semantics) · [Curves and playback](core_trajectories_en.md#prediction-curves-and-playback-position)

The visible-card predictor records opening style error on each frame, including the other seat’s decisions and events with no action. Unchanged evidence can produce a flat line. Legacy shared-state predictors and unmarked recordings show errors only on that model seat’s decisions. Between points the readout names the source step and stays blank until the first prediction. [Card evidence and scoring](architecture_en.md#predicting-opponent-deck-style-during-play)

Playing, pausing and stepping refresh only the replay area and retain the prediction toggle and playback position. Greedy replays skip recognized repeated cancellations or deselections by default, keeping the first attempt and the changed choice. Turn off **Skip repeated greedy retries** to play every frame, or seek directly to any original frame on the timeline. Charts and saved recordings retain their original frame numbers.

![Holographic Replay](图片/全息回放.png)

---

### 📦 Model Deployment & Packaging

**Overview**: Package trained models and knowledge bases into `.gkg` deployment packages for easy sharing and import.

#### 📥 Export Package

Package models as .gkg format:

- Select an embedded `model_id` pool first, then choose `.pth`/`.onnx` primaries from that pool
- Referenced `.onnx.data` files are included automatically
- When both PTH and ONNX are selected, their embedded iteration sets must match
- Always include the compiled `semantic_lookup_v1.npz` + `semantic_lookup_v1.json` runtime assets and exact vocabulary, allowing PTH construction and cross-machine ONNX identity validation
- Optionally include semantic sources for continuation (`knowledge_base.json` + `code_embeddings.npy` + `code_embeddings_idx.json`, modern `code_embeddings_meta.json` and `hash_mapping_report.json` when present) and the 142 announcement add-on pool (`meta_staples.json`)
- The three semantic source files cannot be imported or exported separately; the manifest cross-checks source files, compiled tables, vocabulary, and the model's logical semantic identity
- Always generate and validate `manifest.json`
- Packages can include YDK decks, holographic/raw replays, developer/trainer notes and preset files. Select directories or individual files, preserving Unicode names and relative paths with deduplication. Nothing is included by default
- Export GKG4 without shared attachments and GKG5 with them. Core reads both formats. A GKG5 package requires a compatible reader in Core or Link. Both packages carry V4 models
- Custom package names; leaving the WebUI field blank generates `Galatea_V4_Pkg_<timestamp>.gkg`. `V4` identifies the model protocol. Compatibility is determined by the embedded manifest, not the filename

#### 📤 Unpack & Selective Import

Import external .gkg packages into current system:

- Support direct unpack from local filesystem (no upload needed)
- Fine-grained selection of models and config files to import
- Staging area management (preview before import decision)
- Enforce path, file-type, member-count, expanded-size, and compression-ratio limits before import; revalidate UUID, prefix, and iteration before installation

The `.gkg` protocol version is maintained independently from the framework version as
`DEPLOY_PACKAGE_FORMAT_VERSION` in `model_artifacts.py`.

Shared content can be imported independently without installing models, vocabulary or semantic tables.
Decks enter package-prefixed physical pools for their original directories. Holographic JSON joins the
existing replay list; raw files enter `replays/imported/`. Notes and presets use
`deploy_packages/imported/<group>/` with a traceable `contents.json`. Identical files are reused;
different existing content is never overwritten. After import, open the training, Arena, WindBot controlled duel or pool page to apply a matching Core JSON preset. Other preset attachments can be viewed as text. [Configuration presets](deployment_packages_en.md#sharing-configuration-presets)

New deck pools follow current
weight rules, adjustable in Asset Management. See the [GKG 4/5 guide and reader contract](deployment_packages_en.md).

---

## CLI Mode

Galatea-Core also supports full command-line operation.

### Training Command

```bash
python main.py train [options]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--dir` | Model save directory | `./models` |
| `--target-iteration` | Absolute stopping iteration; mutually exclusive with additional iterations | - |
| `--additional-iterations` | Iterations to add from the current checkpoint | 1000 when omitted for new training |
| `--model-prefix` | New model filename prefix; inherited on resume | `galatea` |
| `--deck_dir` | Deck directory | `./decks` |
| `--d_model` | Feature dimension | 256 |
| `--n_heads` | Attention heads | 4 |
| `--n_layers` | Transformer layers | 2 |
| `--resume` | Checkpoint to resume from | - |
| `--batch_size` | Steps per collection | 4096 |
| `--mini_batch` | PPO update batch | 512 |
| `--workers` | Parallel processes | 4 |
| `--device` | Main training device (auto / cpu / cuda) | auto |
| `--timeout` | Worker collection timeout; must be greater than 30 seconds | 300 |
| `--use_onnx` | Export ONNX at checkpoints and accelerate historical opponents | - |
| `--no_compile` | Disable compilation | - |
| `--protocol-audit` | Generate V3 protocol and effect-slot diagnostics | Off |
| `--inference-profile-batches` | Detailed timing for the first 1–10000 central microbatches per iteration. Set 0 to disable diagnostics | 0 |
| `--inference-transport` | `packed`: batched transfer recommended for normal training; `fields`: original per-field transfer for performance comparison or troubleshooting | packed |
| `--inference-cuda-graph` | Replay central forward for small GPU batches; warm up each iteration, use extra GPU memory during collection, release before PPO and rebuild next iteration; no Torch Compile required; CPU or capture failure uses normal inference | CLI off; WebUI checked by default |
| `--gamma` | Discount factor | 0.998 |
| `--lr` | Learning rate | 1e-4 |
| `--entropy` | Entropy regularization coefficient | 0.03 |
| `--gae_lambda` | GAE smoothing coefficient | 0.99 |
| `--clip_eps` | PPO clipping threshold | 0.2 |
| `--ppo-epochs` | PPO epoch limit, range 1–4 | 4 |
| `--target-kl` | Approximate-KL target; 0 disables the finite threshold | 0.02 |
| `--kl-first-pass` | Check all final candidates on the first PPO pass when target KL is positive | Off |

`--target-iteration` and `--additional-iterations` are mutually exclusive. Resume requires one
of them explicitly; new training defaults to 1,000 additional iterations when both are omitted.
`--model-prefix` accepts only letters, digits, underscores, and hyphens, and cannot override the
checkpoint prefix during resume.

**Examples**:

```bash
# Basic training
python main.py train --dir ./models --additional-iterations 1000 --model-prefix galatea --no_compile

# Advanced config
python main.py train \
  --dir ./models \
  --additional-iterations 1000 \
  --model-prefix galatea \
  --batch_size 16384 \
  --mini_batch 512 \
  --workers 6 \
  --device auto \
  --d_model 512 \
  --n_heads 8 \
  --n_layers 6 \
  --no_compile

# Resume training
python main.py train \
  --resume ./models/galatea_iter_100.pth \
  --target-iteration 5000 \
  --device auto \
  --no_compile
```

### Arena Command

```bash
python main.py duel [options]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--p0` | P0 model path | - |
| `--p1` | P1 model path (None = RuleBot) | - |
| `-n, --num` | Game count | 100 |
| `--device` | Inference device | cpu |
| `--deck_dir` | Deck directory | `./decks` |
| `--thought_freq` | Thought log save frequency | 0 |
| `--policy-mode` | `greedy` / `training` distribution / `deployment` sampling | greedy |
| `--temperature` | Deployment sampling temperature from 0.05 to 5.0 | 0.8 |
| `--arena-mode` | `normal` random Arena / `benchmark` fixed schedule | normal |
| `--p0-deck-source` | P0 deck source | weighted |
| `--p1-deck-source` | P1 deck source | same_range |
| `--benchmark-seed` | uint32 selection seed for a new plan | 20260906 |
| `--benchmark-name` | Name for a new benchmark | baseline |
| `--benchmark-plan` | Reuse a plan JSON; its game count overrides `--num` | - |

#### Leaf-first Arena retries

Arena loads the architecture stored in each P0 and P1 checkpoint. The following rules apply in all three decision modes in regular Arena games, fixed benchmarks and the native model side of controlled WindBot duels. Main training retains its sampling and repetition penalties.

**Ordinary returns** After five complete returns to the same entry on an unchanged visible board, the model first avoids the deepest option that led back. It tries a different parent entry only after exhausting the encodable alternatives at that level. A first cancellation or a selection in progress can proceed normally.

**Early Type26 interventions** Within the last 64 decisions, the same seat must complete one of these paths twice in succession on the same visible board.

- Select and deselect cards in Type 26, returning to the original selection and menu
- Take the same battle or Main Phase entry (Type 10 or 11), enter Type 26 and cancel back to the original menu. For example, after two identical cancellations at material selection for a Special Summon, the model tries other materials first

Both passes must match at every step in the full visible prompt, candidate order, submitted slot and operation. The only intervening messages allowed are material selection hints to the acting seat between the entry and Type 26, or repeated hints with the same value to that seat between Type 26 prompts. Other messages, a seat change, visible progress or an engine rejection break the consecutive run.

**Long selection sequences** Starting at step 16 of a continuous selection by the same seat on the same visible board and prompt context, the model may try a fresh reply even without a repeated path. If it would select or deselect using a reply already accepted five times in the same visible menu, it tries an untried legal reply. Greedy uses the highest score among these replies. Both sampling modes resample at the original temperature. If no fresh reply remains, the original choice stands. This rule respects a direct choice of Finish or Cancel. Copies at different positions count separately. A seat change, visible progress, a new prompt context, another decision or an accepted exit ends the sequence.

Each seat keeps its ordinary retry path through concealed card reordering. Visible changes to cards, counters, chains or resources restart the count on that seat’s next decision. The model matches responses by identity after macro-pool reordering. Engine Retry remains a hard rejection. Exhausted soft restrictions retain the least-visited legal choices. Retries respect the step limit and require no Core rewind, extra queries or additional model forwards.

`greedy` selects the highest filtered logit for deterministic stress checks. `training` samples from
the same `Categorical(logits)` distribution used during training at fixed T=1.0. `deployment` uses
an adjustable temperature: lower values approach greedy behavior while higher values explore more.
All modes share the same encoder, masks, macro pool, and response packer and never modify the model.
“Training distribution” describes the base T=1 sampler. Once protection triggers, sampling uses the
remaining choices, so a protected Arena sequence is not an exact main-training action replay.
Controlled WindBot duels share this guard on the native model side, without controlling WindBot.
PPO uses the same visible-board comparison. Within the same board and candidate menu, the fifth and subsequent visits to the same cancel or deselect action incur a 0.005 penalty. For other actions the penalty starts on the tenth visit. All legal candidates still participate in policy sampling.

Deck-source syntax is `weighted`, `physical:<pool>`, `virtual:<pool>`, or
`deck:<physical-pool>/<deck-name>`. P1 also accepts `same_range` and `same_deck`.
`same_range` follows P0's resolved physical/virtual range and draws independently;
`same_deck` copies the exact deck.

New benchmarks freeze both builds, hashes, deck orders and Core seed for each pair. Players keep their orders when swapping seats. An odd game count leaves one unpaired game at the end.
Results include model hashes, per-game outcomes, abort rate, seat splits, inference policy and
temperature, and a 95% Wilson
interval for P0 win rate. Plans are under `arena_benchmarks/plans/` and results under
`arena_benchmarks/results/`; changed deck contents invalidate an old plan.
New results record `loop_policy=leaf_first_v4`, the ordinary return threshold of five and the candidate proposal version. Results from v1–v3 and files without a version remain readable. Check the retry policy before comparing runs. The seed fixes the
schedule and framework RNG sources, but different hardware or inference backends may still have
low-level numerical nondeterminism.

**Examples**:

```bash
# AI vs RuleBot
python main.py duel --p0 ./models/galatea_iter_100.pth --num 100

# AI vs AI
python main.py duel --p0 ./models/model_a.pth --p1 ./models/model_b.pth --num 100

# Save thought records
python main.py duel --p0 ./models/galatea_iter_100.pth --thought_freq 5 --num 100

# Evaluate the same stochastic policy used during training
python main.py duel --p0 ./models/galatea_iter_100.pth --policy-mode training --num 100

# Deployment sampling at temperature 0.8
python main.py duel --p0 ./models/galatea_iter_100.pth --policy-mode deployment --temperature 0.8 --num 100

# Draw from one physical pool and mirror P0's exact deck
python main.py duel --p0 ./models/model_a.pth --p1 ./models/model_b.pth --p0-deck-source physical:ranked --p1-deck-source same_deck --num 100

# Create a fixed benchmark; later rerun with --benchmark-plan and the generated plan
python main.py duel --p0 ./models/model_a.pth --arena-mode benchmark --benchmark-name rule_baseline --benchmark-seed 20260906 --num 200
```

### Self-Check Command

```bash
python main.py play [options]
```

| Option | Description | Default |
|--------|-------------|---------|
| `-n, --num` | Game count | 10 |
| `--deck_dir` | Deck directory | `./decks` |

### Update Command

```bash
python main.py update [options]
```

| Option | Description |
|--------|-------------|
| `--core` | Update core code |
| `--data` | Update card DB and scripts |
| `--repo` | Specify script repo source |
| `--cdb-url` | Specify the CDB file-source URL |
| `--card-vocab-url` | Specify a vocabulary repository or file URL |
| `--force` | Force overwrite local changes |

For local/custom cards, run `python main.py vocab --cdb <path> [--output card_vocab.json]` to append vocabulary IDs. Distribute the output file to every machine that uses the model.

### Semantic Parse Command

```bash
python main.py parse [options]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--script_dir` | Lua script directory | `./script` |
| `--output` | Output file path | `knowledge_base.json` |
| `--clear` | Physically clear local semantic assets before selected operations | - |
| `--sync` | Only pull the complete remote semantic baseline; do not scan local Lua | - |
| `--remote_url` | Semantic repository URL; legacy raw `knowledge_base.json` links remain accepted | Galatea repository URL |
| `--local-update` | Parse local Lua and automatically continue structured semantics and code vectors | - |

---

## Model Deployment Tool

Galatea-Core provides standalone model packaging and deployment tools.

### Launch Deployment Tool

```bash
python deploy_tool.py
```

### Features

#### 1. Package New Model (.gkg)

Package trained models into `.gkg` deployment packages containing:
- Model files from one `model_id` pool (`.pth`/`.onnx`/`.onnx.data`)
- Required V4 exact card vocabulary (`card_vocab.json`)

- Compiled runtime tables (`semantic_lookup_v1.npz`, `semantic_lookup_v1.json`, required)
- Optional complete semantic sources: KB, vectors/index, modern provenance and Hash continuation index when present
- Optional staple pool (`meta_staples.json`)
- Manifest file (`manifest.json`)

#### 2. Unpack & Import

Extract `.gkg` packages and import into current system:
- Model files extracted to `./models/`
- Knowledge base files overwritten to root directory
- Unsafe deserialization, out-of-bound filenames, zip bombs, and identity/iteration mismatches are rejected

---

## Parameter Reference

### Model Architecture Parameters

| Parameter | Description | Tuning Advice |
|-----------|-------------|---------------|
| `d_model` | Feature dimension | Higher = smarter, but computation increases exponentially. Must be divisible by `n_heads` |
| `n_heads` | Attention heads | Typically 4 or 8. More heads = stronger complex relationship handling |
| `n_layers` | Transformer layers | 2 for quick experiments, 4-6 for competitive decks |
| `vocab_size` | V4 exact-card vocabulary capacity | Fixed at 20000 by the model protocol; do not override manually |

### Training Parameters

| Parameter | Description | Resource Impact |
|-----------|-------------|-----------------|
| `batch_size` | Steps per collection | ⬆️ **RAM** (primary) — larger = more stable but needs more memory |
| `mini_batch` | PPO update batch | Mainly VRAM in CUDA mode and RAM in CPU mode |
| `workers` | Parallel processes | ⬆️ **RAM** (primary) — adjust by CPU cores, typically 4-12 |
| `timeout` | Worker single-collection timeout | Prevents zombie processes, default 300s, large decks can use 600s |
| `device` | Main training device | `auto` prefers CUDA; `cpu` is CPU-only; workers always use CPU |
| `use_onnx` | Historical-opponent ONNX inference | Exports complete ONNX artifacts synchronously at checkpoints and falls back to historical PTH on failure |
| `no_compile` | Disable compilation | Recommended for Windows or legacy environments |
| `protocol_audit` | V3 observation audit | Enable manually for diagnosis; leave off for long training |

#### RL Soul Hyperparameters (Deep Tuning)

These parameters can be adjusted in WebUI or CLI for fine-grained PPO algorithm control:

| Parameter | CLI Flag | Description | Default | Tuning Advice |
|-----------|----------|-------------|---------|---------------|
| Discount Factor | `--gamma` | Future reward weighting | 0.998 | Higher = more emphasis on long-term, good for long games |
| Learning Rate | `--lr` | Neural plasticity speed | 1e-4 | Too high = unstable, too low = slow convergence |
| Exploration Coef | `--entropy` | Curiosity/exploration strength | 0.03 | Encourages trying new actions and stays at the configured value during training |
| GAE Lambda | `--gae_lambda` | Generalized Advantage Estimation λ | 0.99 | Higher values carry more of the outcome and more sampling noise back to earlier decisions |
| PPO Clip Epsilon | `--clip_eps` | Policy update clipping threshold | 0.2 | Limits single update magnitude, prevents overshooting |
| Epoch Limit | `--ppo-epochs` | Maximum epochs per rollout | 4 | Range 1–4; KL may stop earlier |
| Target KL | `--target-kl` | Default stop threshold for sampled KL is 1.5×target | 0.02 | 0 disables the finite threshold. Nonfinite KL always stops |
| First-pass full KL | `--kl-first-pass` | Check sampled spikes against the full distribution and stop independently on large full KL | Off | Useful for repeated first-pass stops. Adds 30 MiB of temporary scores per 65,536 rows at 120 slots |

TensorBoard `PPO_Update/*` reports actual updates and early stopping by collection iteration;
the text tab `Configuration/PPO` stores launch settings. Audits keep small-batch scalars only,
without larger per-step trajectories or another network pass. Arena optionally records per-duel AI
prediction curves; training-batch accuracy is not the win probability of one position. Standard
ONNX does not output diagnostic curves.

---

## FAQ

### Q1: CUDA Out of Memory (VRAM insufficient)

**Solutions**:

```bash
# Option 1: Switch to CPU-only training
python main.py train --device cpu

# Option 2: Reduce mini_batch
python main.py train --mini_batch 256

# Option 3: Reduce workers
python main.py train --workers 2
```

### Q2: Out of Memory (RAM insufficient)

**Solutions**:

```bash
# Option 1: Reduce workers
python main.py train --workers 2

# Option 2: Reduce Batch Size
python main.py train --batch_size 4096
```

On Windows, each iteration reports system commit headroom and the estimated safe requirement before
starting workers. If the preflight rejects startup, close memory-heavy applications or enlarge the
system page file in addition to reducing workers/batch size; increasing the ZMQ timeout cannot fix
commit exhaustion.
Normal training reuses the trainer's merged trajectory pool across iterations. Only a failed
headroom check releases the already-consumed old pool and retries once. Compare the staged memory
snapshots with each worker's opponent-backend line to distinguish trainer retention from a
hist/ONNX per-iteration peak.

### Q3: Windows torch.compile error

**Solution**: Add `--no_compile` flag, or check "Disable Model Compilation" in WebUI.

### Q4: Training speed is slow

**Possible causes and solutions**:

1. **No GPU**: Use `--device auto` and ensure PyTorch detects CUDA
2. **Too many workers**: Reduce `--workers`
3. **CPU thread contention**: Reduce workers to leave cores for central inference and PPO updates

### Q5: Model not converging

**Possible causes and solutions**:

1. **Learning rate too high**: Lower `--lr` or the corresponding WebUI value
2. **Batch too small**: Increase `--batch_size`
3. **Too few decks**: Add more decks to `decks/` directory

### Q6: Missing cards.cdb or script directory

**Solution**: Use built-in update tool:

```bash
python main.py update --data
```

Or click sync in WebUI's **🔄 Resource Sync Hub**.

---

## Optional WindBot controlled duels

Enable WindBot on the main training page. The default weights for RuleBot/WindBot/history/self are `15%/0%/25%/60%` with WindBot off and `0%/15%/25%/60%` with it on. Custom weights must total 100%. Windows/Linux startup adapts automatically. The model mirrors the executor’s build by default. Choose **Mix Mirror and Training Pool** to sample both sources.
Each WindBot game independently selects the model deck source, with a default 50% mirror probability
adjustable from 0–100%; 100% is mirror only, 0% regular pool only. WindBot always keeps its fixed build.
This is separate from league allocation: a 15% WindBot allocation and 60% mirror probability mean
that each game within a WindBot Worker has a 60% chance of mirroring. It is not a completed-game or
sample-step quota; game length and failures affect realized shares. Dashboard/TensorBoard keep
actual mirror/pool partitions without a separate mixed leaderboard. Per-level holdouts remain editable.
Regular-pool mode draws only the model-side deck. Empty or currently incompatible ranges are retried
within the remaining enabled ranges, including virtual-pool recipes. Zero-weight ranges stay disabled;
the mode never silently switches to mirror. A game is skipped only when all enabled ranges are unusable.
The original uniform fallback when all top-level weights are zero is retained. A nonempty Main Deck is
required; one usable deck in the root directory is sufficient.
Only model actions train PPO; imitation remains separate. A mixed opponent league retains extra
Rule coverage; 100% WindBot league allocation uses WindBot only. Checkpoints/TensorBoard retain
rosters, file/runtime hashes and settings, including model-side mirror probability.
Example: `python main.py train --resume models/galatea_iter_200.pth --additional-iterations 10 --windbot --windbot-deck-mode mixed --windbot-mirror-probability 0.6 --no_compile`.
Resume requires explicit WindBot opt-in. WebUI can read saved deck settings. Supply any overrides on the CLI. [Configuration and metrics](../integrations/windbot/README.md#optional-main-training-opponents)

Independent Imitation in the training console provides teacher, validation and test pools,
one-time compressed caches, BC epochs/experimental checkpoints and fixed-build swapped-seat
candidate/baseline evaluation. It never auto-joins PPO or online-human learning, and PPO `--resume`
cannot restore BC optimizers. See the [workflow guide](core_trajectories_en.md#3153-independent-imitation-workflow).

Names such as `galatea_iter_200_bc_5.pth` keep separate PPO/BC counters. Selecting BC weights on
the main training page explicitly creates a separate PPO branch with a fresh optimizer and both
cumulative counters retained. Model Storage and packaging offer experiment/branch directory selectors.
Independent evaluation replays default to model-side state predictions, with an opt-out, and appear
in the unified replay list.

The first Imitation tab checks the input, reconstructs trajectories when needed, extracts examples and splits the dataset. Validation uses distinct complete games from the same teachers by default. You can also hold out executors. Existing full captures can be used directly. Storage groups files by source and batch. [Expert sample interface](core_trajectories_en.md#3152-expert-samples-from-complete-verified-traces)

Open **Optional WindBot Controlled Duel** in Arena to run native RuleBot/V4 opponents or WindBot mirrors. Each BO1 saves a raw capture with optional independent replay verification. This panel can save and apply a `windbot_arena` preset. Read the available executors on the receiving machine. Decks referenced by the native side can be imported as YDK attachments from the same GKG5 package. [Matching bundled decks](deployment_packages_en.md#matching-bundled-decks-to-local-sources)

Read/refresh local executor and compatible-model lists, then select entries from dropdowns with immediate side-type updates. Native opponents may follow the Bot build or reuse weighted/physical/virtual/single-deck Arena sources; WindBot keeps its fixed build. Optional Holographic Replay records both sides and board events for the existing viewer, with optional native-model state-prediction curves. External/rule actions have no model confidence, and WindBot win-rate curves are not fabricated.

V4 opponents have independent greedy, training-style sampling (default T=1.0) and adjustable-temperature deployment controls, affecting only native model decisions. Terminal conversion and independent replay each initialize another Core, normally producing three script preloads per game with verification enabled. Disable immediate checks to retain captures and convert later; see [initialization/verification cost](../integrations/windbot/README.md#初始化次数与校验开销).

Executors use their assigned builds. P0 starts and the Bot can take either seat. To compare checkpoints on the same openings, use the [paired WindBot benchmark](#paired-windbot-strength-benchmark). WindBot's own randomized choices can vary between games. See the [optional module's build instructions, CLI, provenance and MIT licensing](../integrations/windbot/README.md).

## Next Steps

- 🔧 Read [Architecture](architecture_en.md) for framework internals
- 📝 View [Changelog](changelog_en.md) for version history
- 🚀 Return to [Quick Start](quickstart_en.md) to begin training
