<div align="center">

<img src="docs/图片/logo.png" alt="Galatea Logo" width="50%">

# Galatea-Core

**Yu-Gi-Oh! Universal AI Training Framework based on Transformer + PPO**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Release: v3.22.1](https://img.shields.io/badge/Release-v3.22.1-brightgreen.svg)](docs/changelog_en.md)
[![Model Protocol: V4](https://img.shields.io/badge/Model_Protocol-V4-6f42c1.svg)](docs/architecture_en.md#exact-card-identity-model-protocol-v4)
[![Python: 3.11 recommended](https://img.shields.io/badge/Python-3.11_recommended-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

English | [简体中文](README.md)

</div>

---

## ✨ Key Features

- 🧠 **Universal AI Model** - Deck-agnostic, automatically parses Lua scripts to learn card effects
- 🎮 **Complete WebUI** - All-in-one training, testing, and management console
- 📦 **One-Click Package** - Built-in Python environment, just double-click to start
- 🔥 **Efficient Training** - Always-on central batching + CPU/CUDA modes + league training
- 🔐 **Model Identity Management** - Dynamic prefixes, automatic UUIDs, embedded iterations, and complete ONNX artifact bundles
- 🆔 **V4 Identity & State** - Authoritative append-only card IDs, separated player state, and Core-evidenced operation/summon categories
- 🧩 **Action Protocol** - Sequential selection, macro combinations, response semantics, and constraints are visible to the policy network
- 👁️ **Decision Visualization** - Holographic replay system to understand AI thinking process

---

## 🖥️ Showcase

<div align="center">

| | |
|:---:|:---:|
| ![Deck Ecosystem Dashboard](docs/图片/卡组生态大盘.png) | ![TensorBoard](docs/图片/TensorBoard.png) |
| **📈 Meta Dashboard** | **📉 Training Manifold** |
| ![Launch & Monitor Hub](docs/图片/启动与监控中枢.png) | ![Holographic Replay](docs/图片/全息回放.png) |
| **⚔️ Launch & Monitor Hub** | **👁️ Holographic Replay** |

</div>

---

## 🚀 Quick Start

### Windows Users

#### One-Click Package (Recommended, no Python setup required)

1. Download and extract the integrated package
2. Double-click `一键包启动Webui.bat`
3. Browser automatically opens the WebUI

The current Windows bundle includes PyTorch 2.9.1 with CUDA 13.0 and targets RTX
20/30/40/50 and GTX 16 series GPUs. `auto` falls back to CPU when no compatible NVIDIA
GPU is available. GTX 10 and older GPUs require an older compatible PyTorch/CUDA runtime
for GPU training.

#### Building a Portable Release

Maintainers can double-click `构建一键包.bat` to run dependency, runtime-resource,
engine, and CUDA probes. A successful build writes `Galatea_Core_Vx.x.x.zip` to the
project root. The archive includes portable Python, the card database, Lua scripts, and
decks while excluding local models, logs, replays, caches, and Git development data.

If the ZIP reaches GitHub Release's 2 GiB per-file limit, the builder automatically emits
approximately 1900 MiB `.part001`, `.part002`, and subsequent volumes, a SHA256 manifest,
and `Merge_Galatea_Core_Vx.x.x.bat`. Upload every part, the manifest, and the merge script
instead of the oversized original ZIP. Users download them into one folder and run the
merge script to reconstruct and verify the original archive. `--allow-cpu-only` only skips
the CUDA release probe; it does not remove CUDA libraries already present in `python_env`
or reduce their size. An existing ZIP can be split with
`python_env\python.exe build_portable_package.py --split-existing <ZIP-path>`.

#### Manual Install (Developers)

```bash
# Clone repository
git clone https://github.com/Noctfom/Galatea-Core.git
cd Galatea-Core

# Install PyTorch (matches the current Windows bundle; older GPUs need a compatible build)
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
# For CPU-only environments use: https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Prepare resource files
python main.py update --data
python main.py parse --sync

# Start WebUI
python -m streamlit run app.py
```

### Linux Users

```bash
# Clone repository
git clone https://github.com/Noctfom/Galatea-Core.git
cd Galatea-Core

# Activate an existing Python/Conda environment first; no new venv is created
bash setup.sh --install-only  # Install dependencies and WindBot prerequisites, then exit
bash setup.sh --check         # Read-only check; no installation or resource update
bash setup.sh                 # Initialize and launch WebUI
bash setup.sh --train         # Initialize and launch CLI training
bash setup.sh --duel          # Initialize and launch Arena

# Or manual install
python3 -m venv venv
source venv/bin/activate
# Example matching the Windows bundle; first verify GPU/driver support for this build
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python main.py update --data
python main.py parse --sync
python -m streamlit run app.py
```

`setup.sh` requires Python3.10+, reuses the current environment and constrains an installed Torch to its exact version. Without Torch it uses `requirements.txt` and the current pip source; install a specific CUDA build first using the [official guide](https://pytorch.org/get-started/locally/), or use the explicit source option in Quick Start. It no longer hardcodes cu121 or upgrades existing Torch to satisfy new dependencies; resolver conflicts stop with the pip error.

Source distributions include the shared WindBot AnyCPU program, run through Mono on Linux without compilation. On Ubuntu/Debian the initializer installs missing Mono/SQLite runtime packages through apt, using sudo when needed; other distributions need equivalent prerequisites prepared manually. Use `--skip-windbot` for ordinary training/Arena without the optional module, for example `bash setup.sh --skip-windbot --install-only`. The Windows Python environment cannot be copied to Linux, and arbitrary newer Core binaries are not drop-in replacements for the bundled public ABI.

📖 **Detailed Tutorial**: [Quick Start Guide](docs/quickstart_en.md)

---

## 🖥️ WebUI Features

| Module | Function |
|--------|----------|
| 📈 **Meta Dashboard** | Win rate stats, counter matrix |
| 📉 **Training Manifold** | Embedded TensorBoard |
| ⚔️ **Launch & Monitor Hub** | One-click training/arena |
| 🗃️ **Assets & Deck Management** | Deck upload, staple pool, weight scheduling, online fetching |
| 🔄 **Resource Sync Hub** | Sync CDB, scripts and exact vocabulary; append local/custom card IDs |
| 🧠 **Semantic Knowledge Engine** | Lua semantic sync/continuation, code-vector quality and observation audits |
| 📁 **Storage & Log Repository** | Categorized logs, models, canonical trajectories and quality reports |
| 👁️ **Holographic Replay** | Both players' decisions, public events and optional AI prediction curves |
| 📦 **Model Deploy & Packaging** | Package models, vocabulary and compiled semantics by UUID/iteration |

---

## 📚 Documentation

Use **📖 Open Project README** in the WebUI sidebar to read this page and follow local documentation links.

| Document | Description |
|----------|-------------|
| [🚀 Quick Start](docs/quickstart_en.md) | Installation, asset preparation and first training |
| [📚 Feature Guide](docs/features_en.md) | Complete WebUI and CLI guide |
| [🔧 Architecture](docs/architecture_en.md) | Technical principles and core algorithms |
| [📊 TensorBoard Metric Reference](docs/tensorboard_metrics_en.md) | Chart purposes, logging definitions, y-axis units and trend interpretation |
| [🧬 Special Handling](docs/special_handling_en.md) | Implementation details of unique features |
| [📝 Changelog](docs/changelog_en.md) | Version history |

---

## 🛠️ CLI Commands

```bash
# Training
python main.py train --dir ./models --additional-iterations 1000 --model-prefix galatea --device auto --no_compile

# Arena
python main.py duel --p0 ./models/galatea_iter_100.pth --num 100

# Evaluate the training distribution (or use deployment --temperature 0.8)
python main.py duel --p0 ./models/galatea_iter_100.pth --policy-mode training --num 100

# Fixed-schedule benchmark (create once, then rerun with --benchmark-plan)
python main.py duel --p0 ./models/galatea_iter_100.pth --arena-mode benchmark --benchmark-name rule_baseline --benchmark-seed 20260906 --num 100

# Update resources
python main.py update --data

# Append vocabulary IDs from a local/custom CDB
python main.py vocab --cdb ./cards.cdb

# Sync semantic assets only / continue from local Lua
python main.py parse --sync
python main.py parse --local-update --script_dir ./script
```

---

## 📋 System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | Current PyTorch 2.9.1 requires 3.10+ | 3.11 (locally verified environment) |
| GPU | Optional (CPU-only training is supported) | RTX 3060 12GB+ |
| RAM | 16GB | 32GB+ |
| Disk | 10GB | SSD |
| Linux | GLIBC ≥ 2.35 (Ubuntu 22.04+) | — |

VRAM use depends mainly on network size and the PPO mini-batch. For a `512/8/6` network, start with a smaller mini-batch, run collection and a PPO update, then size the batch against the observed PPO peak. See the [memory measurements](docs/architecture_en.md#direct-cuda-semantic-aggregation) for the conditions behind the figures.

---

## 🤝 Community

- **QQ Group**: 492420925
- **GitHub Issues**: [Submit an Issue](https://github.com/Noctfom/Galatea-Core/issues)
- 📧 Contact Author: noctfom114514@outlook.com

---

## 📄 License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

---

## 🙏 Acknowledgements

- [YGOProCore](https://github.com/Fluorohydride/ygopro-core) - YGOPRO core engine, the foundation of everything
- [MDPro3](https://code.moenext.com/sherry_chaos/MDPro3) - MDPro3, the currently preferred client
- [YGOPro Official Scripts](https://github.com/Fluorohydride/ygopro-scripts) - Official Lua script repository, basis for card effect parsing
- [MyCard](https://github.com/mycard/ygopro-database) - cards.cdb card database source
- [YGOCDB](https://ygocdb.com/) - Card image rendering API and data query
- [YGOProDeck](https://ygoprodeck.com/) - Online deck data fetching source
- [YugiohAi](https://github.com/crispy-chiken/YugiohAi) - Tribute to fellow developers on the same path; referenced for post-v1.0 iteration optimizations
- [ygo-agent](https://github.com/sbl1996/ygo-agent) - Tribute to fellow developers on the same path; referenced for post-v1.0 iteration optimizations
- **Prayer** - Highlighted how quickly the direct contribution of terminal rewards to early decisions decays in GAE and suggested adjusting λ
- **rikimtasu** and [EDOPBot](https://github.com/rikimtasu/edopbot) - Inspired our review of option descriptions, turn-end evaluation, effect usage and action limits
- [MirrorForce](https://github.com/tommy85/MirrorForce) - Helped us assess training scale, compute needs and research directions for Galatea
- [IceYGO/windbot](https://github.com/IceYGO/windbot) - Upstream optional controlled-duel component; unmodified source and MIT licensing are kept separately. See the [module guide](integrations/windbot/README.md). Ordinary training and Arena do not require installation.

---

<div align="center">

**If this project helps you, please give it a ⭐ Star!**

</div>
