# 🚀 Quick Start Guide

> Configure your first training run in **5–10 minutes** when the environment and assets are ready. Initial downloads or full semantic generation may take substantially longer.

> This guide uses Model Protocol V4 and checkpoint format 3.

> See the [semantic-asset guide](code_semantics_en.md) for builds/sync and quality checks. Source/vector/index/provenance files form one bundle; compatible IDs and encoders allow old PTH weights to use updated semantics. For existing ONNX engines, see [ONNX engine updates](code_semantics_en.md#onnx-engine-updates).

---

## 📋 Table of Contents

- [One-Click Launch](#one-click-launch)
- [Sync Resources & Card DB](#sync-resources--card-db)
- [Build Semantic Knowledge Base](#build-semantic-knowledge-base)
- [Prepare Decks](#prepare-decks)
- [Adjust Deck Weights (Optional)](#adjust-deck-weights-optional)
- [Configure the 142 Announcement Add-on Pool (Optional)](#configure-the-142-announcement-add-on-pool-optional)
- [RuleBot Stress Test (Optional)](#rulebot-stress-test-optional)
- [Start Training](#start-training)
- [View Training Results](#view-training-results)
- [Arena Model Testing](#arena-model-testing)
- [Independent Imitation Learning (Optional)](#independent-imitation-learning-optional)
- [[Alternate] Using Packaged Models](#alternate-using-packaged-models)

---

## One-Click Launch

### Windows Users

Double-click `一键包启动Webui.bat`. The launcher verifies and repairs dependencies before opening
`http://127.0.0.1:8501`.

![One-Click Launch](图片/一键包启动窗口.png)

> 💡 If the browser does not open, manually visit `http://127.0.0.1:8501`

The current Windows bundle supports RTX 20/30/40/50 and GTX 16 series GPUs. Systems
without a compatible GPU automatically use CPU mode; GTX 10 and older GPUs need an older
PyTorch build compatible with their architecture for GPU training.

Maintainers can double-click `构建一键包.bat` in the project root to create a release.
After validation, it writes `Galatea_Core_Vx.x.x.zip` without including local models,
logs, or training data.

If a large CUDA runtime makes the ZIP reach GitHub Release's 2 GiB per-file limit, the
builder automatically creates approximately 1900 MiB `.partNNN` volumes, a SHA256
manifest, and a Windows merge script. Upload all parts, the manifest, and
`Merge_Galatea_Core_Vx.x.x.bat`; after downloading them into one folder, users run the
script to reconstruct and verify the ZIP. `--allow-cpu-only` only relaxes CUDA validation
and does not uninstall or trim existing CUDA files. Use
`build_portable_package.py --split-existing <ZIP>` to split an existing oversized archive
without recompressing it.

### Linux Users

See [README_EN.md](../README_EN.md#linux-users). Activate an existing Python3.10+/Conda environment and run `bash setup.sh --install-only`. No new venv is created; an existing Torch is constrained to its full version. By default the script checks the bundled WindBot program and installs missing Mono/SQLite runtime packages through apt on Ubuntu/Debian, without build tools. The Windows portable environment cannot be copied to Linux.

```bash
bash setup.sh --check                    # Read-only; no installation or resource updates
bash setup.sh                            # Initialize and launch WebUI
bash setup.sh --train --workers 6         # Initialize and train, retaining --no_compile
bash setup.sh --skip-windbot --install-only  # Skip optional WindBot prerequisites
bash setup.sh --python /path/to/python --install-only
```

`--python` or `GALATEA_PYTHON` selects an interpreter; otherwise the current PATH's `python` is preferred, preserving an activated environment. Without Torch, installation follows `requirements.txt` and the current pip source. Install a specific build manually first, or set `GALATEA_TORCH_INDEX_URL=<wheel-source> bash setup.sh --install-only`; this source applies only when Torch is absent. cu121 is no longer hardcoded. Broken existing Torch or dependency conflicts stop instead of replacing it. For distribution-managed Python, activate a writable environment; the script never uses `--break-system-packages`. Installation mode fetches missing card/script resources through the existing `main.py update --data`; read-only mode only reports missing files.

---

### Refresh the WebUI after updating a running cloud machine

Verify that the project directory contains a complete copy of the same source version. For a `cannot import name` error, try the exact import in a new terminal using the WebUI’s Python environment. For example, test the replay module with `python -c "from replay_utils import adjacent_replay_step; print(adjacent_replay_step.__module__)"`. If that also fails, check the uploaded directory, file versions and Python environment.

Choose **Rerun** in the upper-right page menu or press `R` on the page. The project sets `server.fileWatcherType = "none"` in `.streamlit/config.toml` to avoid watching the entire resource tree. Python modules already imported by the WebUI process can remain in memory after a page rerun or browser refresh.

If the import works in a new interpreter but the page still fails, open another terminal in the same project, activate the same environment and start a separate interface on a free port.

```bash
python -m streamlit run app.py --server.port 8502
```

Open port 8502 through your existing SSH tunnel or cloud provider’s port forwarding and check the running session in **Control & Logs**. This command starts only a WebUI process. The existing Trainer continues its current task. If you also replaced training source files, newly spawned workers may load the new code. Prepare upgrades in a separate directory when the entire training run must use one revision. [Streamlit page controls](https://docs.streamlit.io/develop/concepts/architecture/app-chrome)

## Sync Resources & Card DB

Go to **🔄 Resource Sync Hub**:

1. Check **🃏 Update CDB Database & Official Lua Scripts**
2. Click **🚀 Start Sync**

![Resource Sync](图片/资源同步.png)

Wait a few minutes. This updates `cards.cdb`, official `script/`, and the repository-authoritative `card_vocab.json`. Advanced options may point to a custom CDB file source, vocabulary repository/file source, and script repository. If the CDB contains cards not yet numbered by that vocabulary, the runtime remains usable while affected decks temporarily leave random pools; inspect them under Assets & Decks → Deck & Pool Manager → Deck Compatibility Preflight.

Official environments should synchronize the repository vocabulary directly. For custom cards, use **Resource Sync Hub → Local/Custom Card Vocabulary** and acknowledge the warning before appending IDs from a local CDB. The CLI equivalent is `python main.py vocab --cdb <custom-cdb-path>`. Back up and distribute the resulting `card_vocab.json` to every training/deployment machine; forks created by different append orders cannot be merged automatically.

For slow GitHub access, choose **GitHub Download Route** in the sync or semantic hub. Direct access is the default; [GH-Proxy](https://gh-proxy.com/docs/quick-start), [GHProxy](https://ghproxy.net/) and custom HTTPS prefixes are available. Routes apply only to this operation's public GitHub requests, without changing Git configuration, routing custom file sources, or bypassing vocabulary/semantic checks.

```bash
python main.py update --data --github-mirror gh-proxy
python main.py parse --sync --local-update --github-mirror ghproxy
# Example custom prefix
python main.py update --core --github-mirror https://your-proxy.example/
```

Third-party routes are transports, not publication sources. Switch routes or use `direct` on failure. **📖 Open Project README** in the sidebar opens the local README and its relative documentation links inside WebUI.

---

## Build Semantic Knowledge Base

Go to **🧠 Semantic Knowledge Engine**:

1. Select **🌐 Sync Remote Semantic Assets Only** when only repository assets are needed; this downloads without scanning local Lua
2. Select **🧬 Extract/Continue Local Semantics** to process the current `script/`; structured semantics and code vectors continue incrementally
3. Combine **Clear Local KB** with local update only for an intentional from-scratch build; sync and local update may be selected together to sync first and then continue
4. The remote base defaults to the Galatea repository URL while legacy raw `knowledge_base.json` links remain accepted

![Semantic KB](图片/语义知识库.png)

> 📖 See [Special Handling - Semantic KB](special_handling.md#语义化模块semantic-kb) for Hash clustering details.

Wait for parsing to complete (first time may take several minutes). Structured knowledge, the Hash continuation index, and code-semantic vectors are stored together in the project root.

Sync and local updates generate `semantic_lookup_v1.npz` and `semantic_lookup_v1.json`. Training and Arena look up this static table by card ID and Lua effect slot. A PTH can continue with updated semantics when card IDs, vector encoding and learned weights remain compatible. Exact replay and ONNX still check semantic content. After a semantic update, use **Resource Sync Hub → ONNX Engine Updates** to check or re-export an engine.

Training and Arena create reports only when **V3 Observation Audit (`--protocol-audit`)** is enabled; RuleBot self-check keeps it enabled by default. Inspect reports under **Semantic Knowledge Engine → V3 Observation Audit** or as raw JSON under `system_logs/protocol_v3_audit/`. Before the first real training run, use **Validate Semantic Bundle**.

`known_observation_gap` records observations the Core cannot fully reconstruct, including some Type 35 bulk zone exchanges and Type 161 Tag messages. The report identifies the message type for the affected game.

---

## Prepare Decks

Multiple ways:

### Method 1: Use bundled test decks

The one-click package includes several `.ydk` test decks ready to use.

### Method 2: Manual upload

Go to **🗃️ Assets & Deck Management → 📂 Deck & Pool Manager**:
- Drag your `.ydk` files into the upload area
- Create subfolders for categorization (e.g. `tier1_meta`, `fun_decks`)

### Method 3: Online fetch (Recommended)

Go to **🗃️ Assets & Deck Management → 🌐 Online Fetcher**:
- Select target label (e.g. `🏆 Tournament TCG`, `⚔️ Meta Decks`)
- Set fetch quantity
- Click fetch to batch download decks automatically

![Online Fetch](图片/在线爬取卡组.png)

---

## Adjust Deck Weights (Optional)

Go to **🗃️ Assets & Deck Management → ⚖️ Dynamic Pool Weights**:

- Set weight for each pool (0.0 ~ 10.0)
- Higher weight = AI trains more in that environment
- Adjust anytime, takes effect next game

![Weight Adjustment](图片/权重调整界面.png)

> 📖 See [Special Handling - Global Weights](special_handling.md#卡组权重调整global-weights)

---

## Configure the 142 Announcement Add-on Pool (Optional)

Go to **🗃️ Assets & Deck Management → 🃏 142 Announcement Add-on Pool**:

- Own Main/Extra cards, known hands, and public cards automatically supply candidates; there is no need to repeat full deck lists here
- Add common but currently unknown cards through `meta_staples.json` (defaults include Ash Blossom and Maxx "C"); every candidate still passes Core's predicate
- This is not a whitelist or guaranteed priority. Only an empty filtered pool triggers a database search under the same predicate
- Running processes cache this pool; restart affected training/duel processes after edits

![Staple Configuration](图片/泛用卡组配置.png)

> 📖 See [Special Handling - 142 Announce Pool](special_handling.md#142-宣言池包装逻辑)

---

## RuleBot Stress Test (Optional)

Go to **⚔️ Launch & Monitor Hub → 🛠️ Rules Self-Check**:

- Set game count (recommend 50-100)
- Start to verify engine & script stability
- Run once before first training to ensure environment is healthy

To check the external bridge, select **WindBot**, read compatible executors, then choose two WindBots or mirrored RuleBot. Holographic recording and independent replay verification are optional. This reuses controlled duels without training. Equivalent CLI example:

```bash
python main.py windbot --executor Blue-Eyes --opponent-executor Blue-Eyes --games 5 --verify
```

---

## Start Training

Go to **⚔️ Launch & Monitor Hub → 🔥 Start Training (Train)**.

### Parameter Classification

Galatea-Core's training parameters are divided into three tiers:

| Tier | Parameters | Characteristics |
|------|-----------|-----------------|
| 🧠 **Brain Structure** | `d_model`, `n_heads`, `n_layers` | Like AI's brain capacity — fixed after definition (model architecture is locked) |
| ⚙️ **Training Config** | `batch_size`, `mini_batch`, `workers`, `timeout`, `device`, `no_compile`, plus RL hyperparameters below | Can be freely adjusted when resuming training |
| 🗂️ **Environment Config** | Deck weights, virtual pools, staple pool | Fully decoupled from training module, adjustable in real-time during training |

> ℹ️ When resuming, brain structure params are auto-locked from checkpoint. Training and environment configs can be freely modified.

> 🔐 New training automatically generates a read-only UUID. Resume inherits the UUID, model prefix,
> and embedded iteration. Filenames are descriptive; resume progress follows embedded metadata. The
> WebUI warns and rejects direct resume when the checkpoint protocol version differs.

### Parameter Quick Reference

| Parameter | Description | Beginner | Memory/VRAM Impact |
|-----------|-------------|----------|---------------------|
| **Checkpoint Loader** | "None" = train from scratch | None | - |
| **Model Prefix** | Output prefix for new models; inherited on resume | galatea | - |
| **d_model** | 🧠 Feature dimension (larger = more capacity) | 256 | ⬆️ RAM/VRAM |
| **n_heads** | 🧠 Attention heads | 4 | ⬆️ RAM/VRAM |
| **n_layers** | 🧠 Transformer layers | 2 | ⬆️ RAM/VRAM |
| **Iteration Mode** | Train to an absolute iteration or add iterations from a checkpoint | Add 1000 | - |
| **Batch Size** | Steps per collection | 4096 | ⬆️ RAM (primary) |
| **Mini Batch** | PPO update batch | 256-512 | VRAM in CUDA mode; RAM in CPU mode |
| **Workers** | Parallel worker processes | 4 (by CPU cores) | ⬆️ RAM (primary) |
| **Timeout** | Shared budget after launching the last worker, including 30 seconds to finish and save | 300s | Above 30s |
| **Training Device** | auto / cpu / cuda | auto | Controls central inference and PPO device |
| **Export ONNX** | Synchronous historical-opponent export at checkpoints | As needed | Extra storage |
| **Disable Compile** | Recommended on Windows | On | - |

> 💡 **RAM/VRAM Tuning Rule**: `batch_size` and `workers` mainly consume RAM. In CUDA mode, `mini_batch` mainly consumes VRAM. Reduce workers for RAM pressure, reduce mini_batch or use `device=cpu` for VRAM pressure. Keep some CPU time available for central inference. Check the CPU budget in the effective runtime configuration, then compare accepted samples per second and truncations across worker counts.

### Recommended Configurations

#### 🧪 Beginner Test (Quick Validation)

| Parameter | Value |
|-----------|-------|
| d_model | 128 |
| n_layers | 2 |
| Target Iterations | 100 |
| Batch Size | 2048 |
| Mini Batch | 128 |
| Workers | 2 |
| Training Device | cpu or auto |
| Timeout | 300 |

#### 🏆 Full Training (Competitive)

| Parameter | Value |
|-----------|-------|
| d_model | 512 |
| n_layers | 6 |
| Target Iterations | 5000+ |
| Batch Size | 16384 |
| Mini Batch | 256 |
| Workers | 6-8 |
| Training Device | auto (prefers CUDA) |
| Timeout | 600 |

Click **🔥 Start Training Process**.

The WebUI checks **Accelerate Central Inference with CUDA Graphs** by default. Uncheck
to disable it. CLI still requires explicit `--inference-cuda-graph`. NVIDIA collection warms up each
batch size with extra GPU memory and no Torch Compile requirement. CPU or capture failure uses normal
inference. Graph memory is released before PPO and rebuilt next collection automatically.
See [CUDA Graph acceleration](architecture_en.md#cuda-graph-acceleration-for-central-inference).

To investigate central latency, temporarily enable Central Inference Timing (200 microbatches
per iteration by default), or append `--inference-profile-batches 200` to the original training
command. It is off by default, changes no learning parameters and adds diagnostic overhead.
Reports appear under **Storage & Logs → Runtime Diagnostics**; see the [timing definitions](architecture_en.md#central-inference-timing-diagnostics).
The separate RuleBot player-view comparison is also a diagnostic, not an online Link switch;
see the [observation contract](core_trajectories_en.md#player-observation-contract-and-field-comparison).

![Launch & Monitor Hub](图片/启动与监控中枢.png)

> 📖 Full CLI parameter reference: [Feature Guide - CLI Mode](features_en.md#cli-mode)

---

## View Training Results

### Runtime status and live collection configuration

Open **Control & Logs → Training Status** to see current/target iterations, the active phase and actual settings.
Browser refresh recovers the running Trainer, including CLI-started jobs. The panel independently refreshes a small
snapshot every 5 seconds; initialization or export can delay updates, in which case its age is shown. An exited
process with an unfinished snapshot is not reported as completed. Actual optimizer learning rates may differ from
startup values when optimizer state is restored from a checkpoint.

The adjacent **Live Collection Config** tab adjusts allocation mode, league proportions and WindBot's per-game mirror probability:

1. Set the four league percentages to a total of 100%, then submit for the next collection iteration
2. The current iteration keeps its settings. Refresh applied status to see the effective iteration or rejection reason
3. A 100% mirror probability uses the bot's fixed deck; 0% uses the regular training pool; intermediate values mix per game. This does not alter WindBot's league probability

**Allocate by valid sample quotas** is checked by default in Start Training. Live Collection Config displays the running job’s allocation mode. Changes take effect at the next collection.

- **Unchecked**: each worker retains its drawn opponent; league proportions are worker assignment probabilities
- **Checked**: proportions target valid model-action rows. Workers are assigned by remaining quotas and observed samples per second, switching sources only between complete games. Rates start with equal estimates and are smoothed from game results

For example, 15% WindBot in a 32,768-step target gives about 4,915 model actions. Complete games may overshoot;
time budgets, failures or bounded storage may leave a shortfall. The panel separates targets, accepted rows,
shortfalls and initial/participating/current workers. A worker may participate in several sources.
Low-share sources get at least one game; games are not sliced to hit exact quotas. Empty history falls back to
self-play. At zero RuleBot share, one valid RuleBot game is still added with all its samples, except at 100% WindBot.

<a id="rollout-integrity"></a>

**Collection and recovery**

Both allocation modes aim for the full rollout target. After merging, the accepted count must reach at least 60% of the target rounded up and cover one full minibatch. A 65,536-step target with a 512-step minibatch requires 39,322 steps. If 56,340 steps arrive, PPO receives 56,340 and the global step count advances by that amount. Individual sources may fall short and complete games can exceed quotas. Check the actual source mix and truncation rate if shortfalls persist.

Both schedulers let workers start collecting as soon as they are ready. With `timeout=400`, workers have 370 seconds after the last launch for remaining initialization and collection. They then stop starting games, allow up to 15 seconds to reach a reliable truncation point and save committed samples. Workers that finish early can exit immediately. Process launch, reaping and merging take additional time.

Before workers start, the trainer estimates disk space for the target number of rollout rows. Allow extra space in the working directory for complete games, file metadata and logs, plus room for checkpoints in the model directory. If space is insufficient, a chunk fails to save or merge, or too few rows arrive, training stops before updating or saving that iteration. Check free space and worker logs. For frequent timeouts, increase `timeout` or reduce `batch_size`, then resume from the last successful checkpoint.

Each worker reuses its environment and at most one historical-model runtime during the iteration. Complete episodes are committed in chunks. PPO begins after all workers finish. Claiming each game has a small CPU messaging cost.

With ONNX export enabled, compatible historical opponents can reuse a state computation between two scoring passes. The historical ONNX entry in the episode log reports reuse counts. The cache uses CPU memory. A changed state triggers a fresh calculation. [Historical opponent state reuse](architecture_en.md#historical-opponent-state-reuse)

WindBot workers share read-only assets between games and launch a separate bot process per game. The episode audit lists startup and handshake time separately from in-game refresh and response time. [WindBot runtime](../integrations/windbot/README.md#english-summary)

A running job cannot initialize disabled WindBot support or change its network, worker count, rollout target or PPO settings.
New processes use startup settings and do not inherit pending requests. CLI: `--collection-allocation sample_quota`;
the default is `worker_probability`.

Worker-committed samples count only valid training-model actions, excluding opponent actions and rolled-back rows.
Final counts become available after merging. Worker-seconds sum startup, reset, games and cleanup across processes,
so they can exceed the collection's elapsed time. See the [collection metrics](tensorboard_metrics_en.md#9-performance-and-configuration).

Runtime files require no manual maintenance or upload. The latest snapshot uses `.galatea_train.lock.owner.json` in
the project root; requests use `system_logs/training_control/<session_id>/` and are removed after processing.
Applied changes are also recorded in TensorBoard configuration text and subsequent checkpoint history. None of these
files change model inputs.

### Live Logs

After training starts, view real-time logs at the bottom of **⚔️ Launch & Monitor Hub**.

### TensorBoard Curves

See the [TensorBoard Metric Reference](tensorboard_metrics_en.md) for every fixed chart's purposes, axes, aggregation and trend interpretation.

Go to **📉 Training Manifold**, click **🚀 Start TensorBoard** to view:

For a first run, start with three questions.

| Question | Curves | How to read them |
|---|---|---|
| Does PPO use the collected decisions? | `Performance/Rollout_Steps_Per_Second`, `PPO_Update/Effective_Epochs` | Stable or rising throughput under a comparable opponent mix and hardware means collection is keeping pace. Repeated zero effective epochs warrant checking KL, nonfinite batches and optimizer updates |
| Is play improving? | `WindBot_Mirror/WinRate`, `WindBot_Pool/WinRate` and their `Games` counts | Pool wins by completed games within the same mode, executor and seat. Gains across windows corroborated by fixed-deal evaluation give stronger evidence. Self-play may stay near 50% as both seats improve |
| Does opponent style help prediction? | `Opponent_Style_Current/Heldout_Nonmirror_MSE_Gain`, `Heldout_Nonmirror_Games`, `Policy_FiLM_Strength` | Every ten iterations compare nonmirror holdouts with the reference mean. Look for sustained positive gains with adequate game counts. Check the empty-input comparison in Text to isolate card evidence. A coefficient of 0.25 means that predictions are available. Each step still requires visible evidence. Compare game counts and win rates in `Opponent_Opening` |

<a id="ppo-update-controls-3130"></a>

### PPO Update Controls

New and resumed PPO runs use the launch settings. To keep the previous value, set `--gae_lambda 0.98` or enter `0.980` in the WebUI. Check the displayed value after importing a preset.

Advanced training settings expose GAE lambda (default 0.99), PPO epoch limit (4),
and target KL (0.02 by default, 0 disables the finite threshold). The command below uses these settings.

```bash
python main.py train --gae_lambda 0.99 --ppo-epochs 4 --target-kl 0.02 --no_compile
```

TensorBoard `PPO_Update/Effective_Epochs` is updated samples divided by valid rollout samples;
`Epochs_Completed` counts complete traversals and `KL_Early_Stop` flags stopping. Different values
are not inherently errors. `Approx_KL_P95` / `Clip_Fraction_P95` summarize mini-batch means, not
individual-action distributions. Current controls appear under the text tab `Configuration/PPO`.
Repeated first-mini-batch stops require checking sampling/update modes and old log-probabilities
before relaxing thresholds.

If `PPO_Update/First_Pass_KL_Skipped` is often high, try `--kl-first-pass` with a positive KL target. It checks all final candidates only during the first pass. Leave it off for the default comparison.

KL stopping ends only the **remaining updates of this rollout**, not training, and does not undo
completed optimizer steps. Default target0.02 gives an actual `1.5×0.02=0.03` threshold checked
before the triggering mini-batch's backward pass. Policy/value/auxiliary/planning updates stop
together; the next iteration collects with the updated policy. Occasional stops are not errors
or evidence of convergence. With31,648 valid samples and512-sized batches, an epoch has61 full
mini-batches;165 completed updates equal about2.67 effective sample reuses, not “no learning”.
See [KL interpretation and metrics](architecture_en.md#interpreting-kl-early-stopping).

Enable “Record AI prediction curves” and a positive thought-log frequency in Arena to view both
players' state predictions in Holographic Replay. Manual calibration is not required to view them,
but they express AI understanding, not actual win rates. Remaining length means both players'
decision-transition events, not turns. This diagnostic requires full PTH; standard ONNX still
outputs only logits/value. New recordings evaluate model sides on every recorded event/decision snapshot;
the cursor follows the zero-based timeline and hover identifies message mirrors or corrected decisions.
Legacy recordings are not recomputed. Extra state inference can increase logged-game duration and file size,
not training costs. Coverage diagnostics explain gaps. See [curves and playback](core_trajectories_en.md#prediction-curves-and-playback-position).

### Meta Dashboard

Go to **📈 Meta Dashboard** to view win rate stats and counter matrix.

---

## Arena Model Testing

After training, go to **⚔️ Launch & Monitor Hub → 🏟️ Start Arena (Duel)**:

1. **P0 Model**: Select your trained `.pth` model
2. **P1 Model**: Select "None" to fight RuleBot
3. Select both deck sources. The default “P0 weighted current ranges + P1 follow P0 range” preserves previous behavior. You may instead pin a physical pool, virtual pool, exact deck, or mirror P0's exact deck
4. Select a mode: Normal Arena is for quick random play; Arena Benchmark freezes decks/seeds and alternates seats for model comparisons
5. Select a decision policy: Training Distribution best reflects training behavior, Greedy is a deterministic stress check, and Deployment Sampling can start at temperature 0.8
6. Set game count and thought-log frequency, then click **⚔️ Start Arena Process**

Normal results are viewable in **📈 Meta Dashboard**, and AI decisions in **👁️ Holographic Replay**. Benchmark results appear below the Arena form. Compare model versions by selecting “Reuse an existing schedule” and keeping the same policy and temperature.

![Holographic Replay](图片/全息回放.png)

---

## Independent Imitation Learning (Optional)

Open **Launch & Monitor Hub → Independent Imitation**. Collect teacher demonstrations, or process
existing replays in one action covering checks, reconstruction and preparation. By default, different
complete games from the same teachers form train/validation/test splits; separate executors are optional,
as is training on everything. Select the dataset/V4 checkpoint, explicitly run BC epochs, then optionally
evaluate known-teacher regression or held-out opponents. Collection/playing evaluation need WindBot
runtime; replay preparation and BC do not start it. Core starts randomize by default with a fixed-seed
option; split and optimizer seeds are separate.

Prepared data lives under `replay_data/imitation/`, checkpoints under `models/imitation/<run_id>/`,
and TensorBoard logs under `runs/imitation_<run_id>/`. Epochs count passes over demonstrations;
action accuracy is not playing win rate. This workflow starts neither PPO nor online-human learning,
and ordinary duels are not automatically demonstrations. Main training accepts BC as an explicit
weight source via `train --init-from`, never restoring its optimizer. Filenames retain independent
PPO/BC counters, e.g. `galatea_iter_200_bc_5.pth`. Model management/packaging list BC/PPO directories;
evaluation replays include AI prediction curves by default and appear in Holographic Replay.

See [Independent imitation learning](core_trajectories_en.md#3153-independent-imitation-workflow)
for collection, preparation, training, resume and evaluation CLI examples.

---

## [Alternate] Using Packaged Models

If you received a `.gkg` packaged model:

1. Go to **📦 Model Deployment → 📤 Unpack & Import**
2. Place `.gkg` in local packages folder
3. Select to unpack, check desired model/knowledge files
4. Click import

Imported models appear in `./models/`. Jump to [Arena Testing](#arena-model-testing) or [Holographic Replay](#view-training-results).

---

## Next Steps

- 🎞️ Use [Canonical Core trajectories and state-evaluation replay](core_trajectories_en.md): enable Arena recording options, turn on evaluation curves in replay, or run read-only `trajectory-check --replay`
- 🧪 Process external replays in Independent Imitation → tab1; Storage & Logs only views/downloads/cleans source and batch files. Readable YRP/partial Link data does not automatically qualify for learning
- 🧩 Optional [WindBot integration](../integrations/windbot/README.md): install separately for controlled Arena duels or explicitly enable WindBot opponents on the main training page. `python main.py windbot --inspect` checks executors/runtime; ordinary duels do not train automatically
- 📚 Read [Feature Guide](features.md) for detailed module usage
- 🔧 Read [Architecture](architecture.md) for framework internals
- 🧬 Read [Special Handling](special_handling.md) for unique features

Issues? [GitHub Issues](https://github.com/Noctfom/Galatea-Core/issues) or QQ Group **492420925**

📧 Contact: noctfom114514@outlook.com
