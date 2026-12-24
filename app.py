# webui
#输入命令：streamlit run app.py

import streamlit as st
import pandas as pd
import os
import glob
import subprocess
import torch
import psutil
import json
import shutil
import streamlit.components.v1 as components
import socket
import time
import sys
import tempfile
import inspect
import html
from pathlib import Path
from collections import deque
import deck_utils
from integrations import config_presets
from arena_benchmark import load_benchmark_results
from card_reader import CardReader, card_db as card_db_ui
from checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    DEFAULT_MODEL_PREFIX,
    MODEL_PROTOCOL_VERSION,
    inspect_training_checkpoint,
)
from model_artifacts import (
    discover_model_repository,
    discover_checkpoint_artifacts,
    find_model_prefix_namespace_files,
    install_model_artifact_bundle,
    is_primary_model_filename,
    validate_model_artifact_filename,
)
from managed_processes import (
    build_managed_process_env,
    process_identity_matches,
    process_matches_project,
    purge_managed_processes,
)
from training_validation import (
    resolve_training_target,
    validate_model_prefix,
    validate_training_config,
)
from ppo_control import DEFAULT_GAE_LAMBDA, DEFAULT_PPO_EPOCHS, DEFAULT_TARGET_KL
from training_lock import read_training_runtime, request_training_update, pending_training_updates
from update_tools import CARD_VOCAB_URL, MOCKA_CDB_URL, GITHUB_DOWNLOAD_MIRRORS
from semantic_assets import (
    DEFAULT_SEMANTIC_REPOSITORY_URL,
    validate_semantic_bundle,
)
from protocol_v3_audit import (
    enrich_effect_slot_observation,
    load_protocol_v3_audit_reports,
)
from replay_utils import (
    format_action_semantics,
    get_replay_frame_state,
    get_replay_decklists,
    get_frame_visuals,
    get_replay_frames,
    get_selected_replay_option_index,
    group_replay_card_codes,
    adjacent_replay_step,
    greedy_replay_retry_spans,
    set_replay_cursor,
    sync_replay_session,
)

import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.realpath(os.path.dirname(__file__))



def get_stretch_width_args(widget):
    """按当前 Streamlit 版本选择无弃用警告的拉伸宽度参数。"""
    if "width" in inspect.signature(widget).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


REPLAY_BUTTON_WIDTH = get_stretch_width_args(st.button)
REPLAY_DATAFRAME_WIDTH = get_stretch_width_args(st.dataframe)


def render_github_mirror(key):
    """在同步入口提供同一组公开 GitHub 下载线路"""
    selected = st.selectbox(
        _("GitHub 下载线路", "GitHub Download Route"),
        [*GITHUB_DOWNLOAD_MIRRORS, "custom"], key=key,
        format_func=lambda item: {
            "direct": _("直连（默认）", "Direct (default)"),
            "gh-proxy": "GH-Proxy · gh-proxy.org",
            "ghproxy": "GHProxy · ghproxy.net",
            "custom": _("自定义加速前缀", "Custom mirror prefix"),
        }[item],
        help=_("仅改写本次公开 GitHub 下载，覆盖 Git、ZIP、Raw、词表与语义资产；不修改仓库地址或全局 Git 配置。第三方线路的可用性可能变化，失败时可切换线路或直连。",
               "Routes this operation's public GitHub Git/ZIP/Raw, vocabulary and semantic downloads only. Repository URLs and global Git configuration are unchanged. Third-party availability varies; switch routes or use direct access on failure."),
    )
    if selected == "custom":
        return st.text_input(_("HTTPS 加速前缀", "HTTPS Mirror Prefix"), key=f"{key}_custom",
            placeholder="https://your-proxy.example/",
            help=_("使用前缀拼接格式：加速前缀 + 完整 GitHub HTTPS 地址；不要填写登录凭据或私有仓库令牌。",
                   "Prefix format: mirror prefix + full GitHub HTTPS URL. Do not include credentials or private-repository tokens."))
    return selected


def resolve_local_document(path):
    """只允许访问项目内的公开说明文档，拒绝越界路径和目录"""
    from pathlib import Path
    from urllib.parse import unquote
    root = Path(PROJECT_ROOT).resolve()
    target = (root / unquote(str(path))).resolve()
    relative = target.relative_to(root)
    imported_text = (len(relative.parts) >= 5 and relative.parts[:2] == ('deploy_packages', 'imported')
        and relative.parts[3] in {'documents', 'presets'}
        and target.suffix.lower() in {'.md', '.txt', '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg'}
        and not any(part.startswith('.') for part in relative.parts))
    allowed = (relative.as_posix() in {"README.md", "README_EN.md", "LICENSE"}
        or (target.suffix.lower() == ".md" and relative.parts[0] in {"docs", "integrations"}
            and not any(part.startswith(".") or part in {"vendor", "runtime"} for part in relative.parts))
        or imported_text)
    if not allowed or not target.is_file():
        raise ValueError("local document is absent or outside the documentation directories")
    return target


def render_local_document(path):
    """渲染本地 Markdown，将跨页链接和图片解析到当前文档位置"""
    import base64
    import mimetypes
    import re
    import unicodedata
    from pathlib import Path
    from urllib.parse import quote, unquote, urlencode, urlsplit
    from markdown_it import MarkdownIt

    target = resolve_local_document(path)
    relative = target.relative_to(Path(PROJECT_ROOT).resolve())
    imported = relative.parts[:2] == ('deploy_packages', 'imported')
    if imported and target.stat().st_size > 4 * 1024 * 1024:
        raise ValueError('imported text exceeds the 4 MiB preview limit; open the local file instead')
    content = target.read_text(encoding="utf-8-sig")
    if target.name == "LICENSE" or imported and target.suffix.lower() != '.md':
        return "<pre>" + html.escape(content) + "</pre>"
    root = Path(PROJECT_ROOT).resolve()

    def local_url(url, image=False):
        parts = urlsplit(html.unescape(url))
        if parts.scheme in {"http", "https"} or (not image and parts.scheme == "mailto"):
            return url
        if parts.scheme or parts.netloc:
            return ""
        try:
            destination = (target.parent / unquote(parts.path)).resolve() if parts.path else target
            relative = destination.relative_to(root).as_posix()
            if image:
                if destination.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}:
                    return ""
                if destination.stat().st_size > 8 * 1024 * 1024:
                    return ""
                mime = mimetypes.guess_type(destination.name)[0] or "application/octet-stream"
                return f"data:{mime};base64," + base64.b64encode(destination.read_bytes()).decode("ascii")
            resolve_local_document(relative)
            if not parts.path:
                return "#" + quote(unquote(parts.fragment))
            return "?" + urlencode({"doc": relative}) + ("#" + quote(unquote(parts.fragment)) if parts.fragment else "")
        except (OSError, ValueError):
            return ""

    parser = MarkdownIt("commonmark", {"html": not imported}).enable(["table", "strikethrough"])
    tokens = parser.parse(content)
    headings = {}
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", tokens[index + 1].content).lower()
            slug = "".join(ch for ch in title if unicodedata.category(ch)[0] in "LNM" or ch in " _-").replace(" ", "-")
            count = headings.get(slug, 0)
            headings[slug] = count + 1
            token.attrSet("id", slug if count == 0 else f"{slug}-{count}")
        for child in token.children or []:
            if child.type == "link_open":
                child.attrSet("href", local_url(child.attrGet("href") or ""))
                child.attrSet("target", "_self" if (child.attrGet("href") or "").startswith(("?", "#")) else "_blank")
            elif child.type == "image":
                child.attrSet("src", local_url(child.attrGet("src") or "", image=True))
                child.attrSet("style", "max-width:100%;height:auto")
        for raw in [token, *(token.children or [])]:
            if raw.type in {"html_block", "html_inline"}:
                raw.content = re.sub(r'(<img\b[^>]*\bsrc=)([\"\x27])(.*?)\2',
                    lambda match: match[1] + match[2] + html.escape(local_url(match[3], image=True), quote=True) + match[2],
                    raw.content, flags=re.IGNORECASE)
                raw.content = re.sub(r'(<a\b[^>]*\bhref=)([\"\x27])(.*?)\2',
                    lambda match: match[1] + match[2] + html.escape(local_url(match[3]), quote=True) + match[2],
                    raw.content, flags=re.IGNORECASE)
    return parser.renderer.render(tokens, parser.options, {})

st.set_page_config(page_title="Galatea 司令塔", page_icon="🤖", layout="wide")


@st.cache_data(ttl=10, show_spinner=False)
def load_arena_deck_catalog(deck_root):
    """短时缓存竞技场卡组目录，避免一次页面刷新重复扫描磁盘"""
    return deck_utils.discover_arena_deck_catalog(deck_root)


def scan_deck_compatibility(deck_root):
    """更新中的 WebUI 也按当前项目的卡库、词表和脚本检查卡组"""
    paths = dict(cdb_path=os.path.join(PROJECT_ROOT, "cards.cdb"),
                 vocabulary_path=os.path.join(PROJECT_ROOT, "card_vocab.json"),
                 script_dir=os.path.join(PROJECT_ROOT, "script"))
    if "script_dir" in inspect.signature(deck_utils.audit_deck_directory).parameters:
        return deck_utils.audit_deck_directory(deck_root, **paths)

    # 页面重跑可能仍持有旧模块，让这次手动扫描在独立解释器读取磁盘上的实现
    scan = (
        "import contextlib, json, os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "with contextlib.redirect_stdout(sys.stderr):\n"
        "    from deck_utils import audit_deck_directory\n"
        "    records = audit_deck_directory(sys.argv[1], **json.loads(sys.argv[2]))\n"
        "print(json.dumps(records))"
    )
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", scan, os.path.abspath(deck_root), json.dumps(paths)],
        cwd=PROJECT_ROOT, capture_output=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        reason = detail[-1] if detail else f"Python exit {result.returncode}"
        if "unexpected keyword argument 'script_dir'" in reason:
            raise RuntimeError(_(
                "磁盘上的 deck_utils.py 也缺少脚本预检，请将它与当前 app.py 更新到同一版本",
                "The deck_utils.py file on disk also lacks script checks. Update it to the same version as app.py.",
            ))
        raise RuntimeError(reason)
    return json.loads(result.stdout)


def render_arena_deck_source(prefix, catalog, allow_follow=False):
    """渲染一侧竞技场选池控件并返回稳定的 CLI 来源字符串"""
    choices = []
    if allow_follow:
        choices.extend([
            (
                _("与 P0 自动相同区间", "Follow P0 range"),
                deck_utils.ARENA_SOURCE_SAME_RANGE,
            ),
            (
                _("与 P0 自动相同卡组", "Use exact P0 deck"),
                deck_utils.ARENA_SOURCE_SAME_DECK,
            ),
        ])
    choices.extend([
        (
            _("当前权重随机区间", "Weighted current ranges"),
            deck_utils.ARENA_SOURCE_WEIGHTED,
        ),
        (
            _("单一物理卡组池", "Single physical pool"),
            deck_utils.ARENA_SOURCE_PHYSICAL,
        ),
        (
            _("单一虚拟池", "Single virtual pool"),
            deck_utils.ARENA_SOURCE_VIRTUAL,
        ),
        (
            _("单个卡组", "Single deck"),
            deck_utils.ARENA_SOURCE_DECK,
        ),
    ])
    source_labels = {kind: label for label, kind in choices}
    kind = st.selectbox(
        _(
            f"{prefix} 卡组选择方式",
            f"{prefix} deck selection",
        ),
        list(source_labels), format_func=source_labels.get,
        key=f"arena_{prefix.lower()}_source_kind",
    )
    if kind in {
        deck_utils.ARENA_SOURCE_WEIGHTED,
        deck_utils.ARENA_SOURCE_SAME_RANGE,
        deck_utils.ARENA_SOURCE_SAME_DECK,
    }:
        return kind

    physical_pools = catalog.get("physical_pools", {})
    if kind == deck_utils.ARENA_SOURCE_PHYSICAL:
        pool_name = st.selectbox(
            _("选择物理卡组池", "Physical pool"),
            list(physical_pools),
            key=f"arena_{prefix.lower()}_physical_pool",
        )
        return f"physical:{pool_name}" if pool_name else None

    if kind == deck_utils.ARENA_SOURCE_VIRTUAL:
        virtual_name = st.selectbox(
            _("选择虚拟池", "Virtual pool"),
            list(catalog.get("virtual_pools", {})),
            key=f"arena_{prefix.lower()}_virtual_pool",
        )
        return f"virtual:{virtual_name}" if virtual_name else None

    pool_name = st.selectbox(
        _("单卡组所属物理池", "Deck's physical pool"),
        list(physical_pools),
        key=f"arena_{prefix.lower()}_deck_pool",
    )
    deck_names = physical_pools.get(pool_name, []) if pool_name else []
    deck_name = st.selectbox(
        _("选择单个卡组", "Exact deck"),
        deck_names,
        key=f"arena_{prefix.lower()}_deck_name",
    )
    return f"deck:{pool_name}/{deck_name}" if deck_name else None

# ==========================================
# 🚀 全局版本控制与智能探测器
# ==========================================
LOCAL_VERSION = "3.21.24"  # 当前本地版本号
REMOTE_VERSION_URL = "https://raw.githubusercontent.com/Noctfom/Galatea-Core/main/version.txt"

@st.cache_data(ttl=10800, show_spinner=False) # 缓存 3 小时，绝不拖慢用户启动速度
def check_remote_version():
    import requests
    try:
        # 设置极短的超时时间，防止断网时卡死
        resp = requests.get(REMOTE_VERSION_URL, timeout=3)
        if resp.status_code == 200:
            return resp.text.strip()
    except:
        pass
    return LOCAL_VERSION

remote_version = check_remote_version()

# 解析语义化版本号 X.Y.Z
def parse_version(v_str):
    try: return [int(x) for x in v_str.split(".")]
    except: return [0, 0, 0]

v_local = parse_version(LOCAL_VERSION)
v_remote = parse_version(remote_version)

has_critical_update = (v_remote[0] > v_local[0]) or (v_remote[0] == v_local[0] and v_remote[1] > v_local[1])
has_patch_update = (not has_critical_update) and (v_remote[2] > v_local[2])

# 初始化全局导航劫持状态
if "jump_to_update" not in st.session_state:
    st.session_state.jump_to_update = False

CACHE_KEYS = {
    't_steps': 5000, 't_batch': 4096, 't_mini': 256, 't_workers': 6, 't_timeout': 300,
    't_gamma': 0.998, 't_lr': 0.0001, 't_entropy': 0.03, 't_gae': DEFAULT_GAE_LAMBDA, 't_clip': 0.2,
    't_ppo_epochs': DEFAULT_PPO_EPOCHS, 't_target_kl': DEFAULT_TARGET_KL,
    't_device': 'auto', 't_d_model': 256, 't_n_heads': 4, 't_n_layers': 2,
    't_model_prefix': DEFAULT_MODEL_PREFIX,
    'sp_games': 100, 'sp_freq': 50
}

if 'ui_cache' not in st.session_state:
    st.session_state.ui_cache = CACHE_KEYS.copy()
else:
    for cache_key, default_value in CACHE_KEYS.items():
        st.session_state.ui_cache.setdefault(cache_key, default_value)

def cache_val(key):
    st.session_state.ui_cache[key] = st.session_state[f"widget_{key}"]


def validate_local_asset_name(filename, *, required_suffix=None):
    """校验允许中文但不含路径、控制字符或 Windows 保留设备名的本地资产名"""
    if not isinstance(filename, str) or not filename or filename in {".", ".."}:
        raise ValueError("文件名不能为空或使用相对路径标记")
    if filename != os.path.basename(filename) or "/" in filename or "\\" in filename:
        raise ValueError("文件名不得包含目录路径")
    if filename[-1] in {" ", "."} or any(ord(char) < 32 for char in filename):
        raise ValueError("文件名包含跨平台不支持的字符")
    if len(filename.encode("utf-8")) > 200:
        raise ValueError("文件名超过 200 字节限制")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"COM{index}" for index in range(1, 10))
    reserved.update(f"LPT{index}" for index in range(1, 10))
    if filename.split(".", 1)[0].upper() in reserved:
        raise ValueError("文件名使用了 Windows 保留设备名")
    if required_suffix and not filename.casefold().endswith(required_suffix.casefold()):
        raise ValueError(f"文件名必须以 {required_suffix} 结尾")
    return filename


def resolve_online_pool_path(task_name):
    """将在线订阅任务解析到卡组根目录内，拒绝越界和符号链接。"""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("在线卡池任务名不能为空")
    deck_root = os.path.realpath(os.path.join(PROJECT_ROOT, "decks"))
    target_path = os.path.abspath(os.path.join(deck_root, task_name))
    if (
        os.path.commonpath([deck_root, target_path]) != deck_root
        or target_path == deck_root
    ):
        raise ValueError("在线卡池任务越过 decks 根目录")
    relative_parts = os.path.relpath(target_path, deck_root).split(os.sep)
    current_path = deck_root
    for part in relative_parts:
        if part in {"", ".", ".."}:
            raise ValueError("在线卡池任务包含非法路径段")
        current_path = os.path.join(current_path, part)
        if os.path.islink(current_path):
            raise ValueError("在线卡池任务不能通过符号链接")
    return target_path

# ==========================================
# 🛠️ 进程管理辅助函数与状态初始化
# ==========================================
def terminate_process(pid, expected_create_time=None):
    """跨平台安全终止进程及其所有子进程"""
    try:
        parent = psutil.Process(pid)
        if expected_create_time is None:
            if not process_matches_project(parent, PROJECT_ROOT):
                return False
        elif not process_identity_matches(parent, expected_create_time):
            return False
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
        return True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    except Exception as e:
        print(f"终止进程错误: {e}")
        return False

def is_process_alive(pid, expected_create_time=None):
    """精准判断进程是否存活，剔除僵尸进程"""
    if not pid or not psutil.pid_exists(pid):
        return False
    try:
        p = psutil.Process(pid)
        if expected_create_time is None:
            if not process_matches_project(p, PROJECT_ROOT):
                return False
        elif not process_identity_matches(p, expected_create_time):
            return False
        if p.status() in [psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD]:
            return False
        return True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def launch_managed_task(command):
    """启动带项目归属标记的后台任务并登记可靠的进程身份。"""
    process = subprocess.Popen(
        command,
        env=build_managed_process_env(PROJECT_ROOT),
    )
    st.session_state.running_pid = process.pid
    try:
        st.session_state.running_process_create_time = psutil.Process(
            process.pid
        ).create_time()
    except psutil.Error:
        st.session_state.running_process_create_time = None
    return process

if 'running_pid' not in st.session_state:
    st.session_state.running_pid = None
if 'running_process_create_time' not in st.session_state:
    st.session_state.running_process_create_time = None
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = False
if 'tensorboard_pid' not in st.session_state:
    st.session_state.tensorboard_pid = None
if 'tensorboard_process_create_time' not in st.session_state:
    st.session_state.tensorboard_process_create_time = None

if st.session_state.running_pid:
    if st.session_state.running_process_create_time is None:
        try:
            registered_process = psutil.Process(st.session_state.running_pid)
            if process_matches_project(registered_process, PROJECT_ROOT):
                st.session_state.running_process_create_time = registered_process.create_time()
            else:
                st.session_state.running_pid = None
        except psutil.Error:
            st.session_state.running_pid = None
    if not is_process_alive(
        st.session_state.running_pid,
        st.session_state.running_process_create_time,
    ):
        st.session_state.running_pid = None
        st.session_state.running_process_create_time = None
        st.session_state.auto_refresh = False # 进程结束，自动关闭刷新开关

# ==========================================
# 🧠 全局辅助：读取存档身份与模型架构
# 🌟 必须写在最外层全局，否则缓存会失效
# ==========================================
@st.cache_data(show_spinner=False)
def _load_model_metadata_cached(path, semantic_signature):
    """读取恢复训练所需的协议版本、UUID、前缀、轮次和架构信息"""
    try:
        metadata = inspect_training_checkpoint(path, map_location='cpu')
        metadata['load_error'] = None
        return metadata
    except Exception as e:
        print(f"读取配置失败: {e}")
        return {'load_error': str(e), 'net_config': {}}


def load_model_metadata(path):
    """语义或词表更新后立即重新核验，不复用缓存中的旧错误或兼容结论"""
    paths = [path, 'card_vocab.json', 'semantic_lookup_v1.json', 'semantic_lookup_v1.npz', 'semantic_compatibility_v1.json']
    signature = tuple((name, stat.st_mtime_ns, stat.st_size) for name in paths if os.path.isfile(name) for stat in [os.stat(name)])
    return _load_model_metadata_cached(path, signature)


def get_model_identity_signature(model_dir):
    """生成模型身份相关文件的轻量缓存签名，文件变化时自动失效"""
    paths = []
    for pattern in ("*.pth", "*.onnx", "*.onnx.data", "*.artifacts.json"):
        paths.extend(glob.glob(os.path.join(model_dir, pattern)))
    paths.extend(name for name in ('card_vocab.json', 'semantic_lookup_v1.json', 'semantic_lookup_v1.npz',
                                  'semantic_compatibility_v1.json') if os.path.isfile(name))
    records = []
    for path in paths:
        try:
            records.append((path, os.path.getmtime(path), os.path.getsize(path)))
        except OSError:
            continue
    return tuple(sorted(records))


def model_repository_directories(root='./models'):
    """Expose isolated BC/PPO branches without flattening or renaming files."""
    from pathlib import Path
    directory = Path(root).resolve()
    folders = {directory}
    for pattern in ('**/*.pth', '**/*.onnx'):
        for path in directory.glob(pattern):
            if not path.is_symlink() and path.resolve().is_relative_to(directory):
                folders.add(path.parent.resolve())
    return [str(directory)] + sorted(str(path) for path in folders if path != directory)


@st.cache_data(show_spinner=False)
def load_folder_model_identities(model_dir, file_signature):
    """缓存目录身份扫描，避免 WebUI 重绘时反复读取孤立大检查点"""
    del file_signature
    return discover_checkpoint_artifacts(
        model_dir,
        include_orphan_checkpoints=True,
    )


@st.cache_data(show_spinner=False)
def load_model_repository(model_dir, file_signature):
    """缓存按 UUID 和轮次整理的模型仓库视图，避免重复解析大文件"""
    del file_signature
    return discover_model_repository(model_dir)


def render_onnx_updates():
    """在资源同步中枢检查并维护原训练目录内的ONNX引擎"""
    from model_artifacts import inspect_onnx_updates

    st.subheader(_("🔁 ONNX 引擎更新", "🔁 ONNX Engine Update"))
    st.info(_(
        "检查原训练目录中的ONNX是否匹配当前观测协议、语义和依赖文件；更新时从对应PTH重导出，直接替换同名旧ONNX，没有则补齐。只使用CPU，不启动训练，也不自动生成GKG",
        "Check training-directory ONNX engines against the current observation protocol, semantics and dependencies. Update re-exports the corresponding PTH, replacing its same-name ONNX or creating it when missing. Runs on CPU without training or automatic GKG packaging"))
    st.caption(_(
        "使用项目根目录当前词表与语义资产，需要时同步PTH的资产标记并保留旧来源；模型UUID、已学权重、优化器状态和PPO/BC计数不变。请先结束主训练；后续Worker直接加载原路径的新引擎。检查可单独使用，不必先检查才能更新",
        "Uses current project-root assets and refreshes PTH asset metadata when needed, retaining provenance. Model UUID, learned weights, optimizer state and PPO/BC counters stay unchanged. End main training first; later Workers use the original engine path. Checking is independent and is not required before an update"))
    root = st.text_input(_("模型目录", "Model Directory"), './models', key='onnx_update_source',
        help=_("递归检查目录内PTH和ONNX，包括独立BC/PPO分支。仅有ONNX时可检查可用性，但更新需要同名PTH",
               "Recursively checks PTH and ONNX files, including BC/PPO branches. ONNX-only files can be checked; updating requires a same-name PTH"))
    directory = Path(root).resolve()
    paths = sorted(str(path.relative_to(directory)) for path in directory.glob('**/*.pth')
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory)
        and not any(part.startswith(('.onnx_update_', '.onnx_recovery_')) for part in path.relative_to(directory).parts)) if directory.is_dir() else []
    if st.session_state.get('onnx_update_checked_source') != str(directory):
        st.session_state.onnx_update_report = None
        st.session_state.onnx_update_selection = []
        st.session_state.onnx_update_checked_source = str(directory)
    if st.button(_("检查 ONNX 引擎", "Check ONNX Engines"), key='onnx_update_check',
                 disabled=not directory.is_dir(), help=_(
                     "只检查协议、语义前缀、同轮次身份和外置文件，不导出或修改模型；检查后会推荐勾选缺失或待更新且有PTH的条目",
                     "Checks protocol, semantic prefixes, iteration identity and external files without exporting or modifying models. Recommends missing or outdated entries that have a PTH"), **REPLAY_BUTTON_WIDTH):
        try:
            report = inspect_onnx_updates(str(directory))
            st.session_state.onnx_update_report = report
            if not st.session_state.get('onnx_update_selection'):
                st.session_state.onnx_update_selection = [str(Path(row['checkpoint_path']).relative_to(directory))
                    for row in report['models'] if row['can_update'] and row['needs_update']]
        except Exception as error:
            st.session_state.onnx_update_report = None
            st.error(_(f"检查失败: {error}", f"Check failed: {error}"))
    selected = st.multiselect(_("选择要替换或补齐 ONNX 的 PTH", "PTH Files to Replace or Create ONNX"),
        paths, key='onnx_update_selection', help=_(
            "可跨模型或BC/PPO分支选择，每项更新同名ONNX与清单，需要时一并刷新PTH内的资产版本，不修改学习状态",
            "Select across model pools or BC/PPO branches. Updates each same-name ONNX and manifest, refreshing PTH asset versions when needed without changing learning state"))
    if not paths:
        st.info(_("目录内没有PTH，可检查已有ONNX；需要更新时请补充对应PTH",
                  "No PTH files found. Existing ONNX files can be checked; add corresponding PTH files to update them"))
    if st.button(_("更新所选 ONNX（替换 / 补齐）", "Update Selected ONNX (Replace / Create)"),
                 key='onnx_update_start', disabled=not selected, help=_(
                     "通过CPU输出对照后，PTH资产标记、ONNX和清单一并写回原目录，失败时恢复该模型旧制品。需要临时磁盘空间，不生成部署包",
                     "After CPU output comparison, writes PTH asset metadata, ONNX and its manifest back together, restoring that model's artifacts if replacement fails. Requires temporary disk space; no deployment package is created"), **REPLAY_BUTTON_WIDTH):
        command = [sys.executable, os.path.join(PROJECT_ROOT, 'main.py'), 'onnx-update']
        for name in selected:
            command.extend(['--checkpoint', str(directory / name)])
        with st.spinner(_("正在CPU导出、校验并写回原模型目录", "Exporting on CPU, validating and updating original model directories")):
            try:
                environment = os.environ.copy()
                environment['PYTHONIOENCODING'] = 'utf-8'
                result = subprocess.run(command, cwd=PROJECT_ROOT, env=environment,
                    capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
                if result.returncode == 0:
                    st.success(_("所选ONNX已在原目录替换或补齐，PTH资产标记已同步，模型身份与学习状态不变", "ONNX files replaced or created in place and PTH asset metadata synchronized; model identity and learning state are unchanged"))
                else:
                    st.error(_("更新中断，已完成条目保留；失败条目的恢复情况见日志", "Update interrupted. Completed items are retained; see the log for recovery of the failed item"))
                st.code(result.stdout + '\n' + result.stderr, language='text')
                st.session_state.onnx_update_report = inspect_onnx_updates(str(directory))
            except Exception as error:
                st.error(_(f"导出或复查失败: {error}", f"Export or recheck failed: {error}"))
    report = st.session_state.get('onnx_update_report')
    if report is not None:
        labels = {'current': _("当前可用", "Current"), 'append_only': _("可用，未覆盖新增卡", "Usable; added cards not covered"),
            'checkpoint_assets_changed': _("PTH资产标记待同步", "PTH asset metadata outdated"),
            'observation_changed': _("观测协议已更新，需重导出", "Observation protocol changed; re-export required"),
            'graph_changed': _("ONNX 计算图已变更，需重导出", "ONNX graph changed, re-export required"),
            'semantic_changed': _("旧卡语义已变化", "Old semantics changed"), 'missing': _("缺少ONNX", "ONNX missing"),
            'incomplete': _("制品不完整", "Incomplete artifacts"), 'invalid': _("ONNX校验失败", "ONNX validation failed"),
            'checkpoint_invalid': _("PTH或同名身份异常", "PTH or target identity invalid")}
        rows = [{_('PTH', 'PTH'): str(Path(row['checkpoint_path']).relative_to(directory)),
                 _('状态', 'Status'): labels.get(row['status'], _(
                     f"未识别状态（{row['status']}）", f"Unrecognized status ({row['status']})")),
                 _('可更新', 'Can Update'): row['can_update'],
                 _('说明', 'Details'): row['reason']} for row in report['models']]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, **REPLAY_DATAFRAME_WIDTH)
        else:
            st.info(_("目录内没有PTH或ONNX", "No PTH or ONNX files in this directory"))

@st.fragment(run_every=5)
def render_training_runtime():
    """独立刷新小型状态快照，浏览器重连后恢复实际训练参数"""
    state = read_training_runtime(PROJECT_ROOT)
    st.subheader(_("当前训练状态", "Current Training Status"))
    st.caption(_("每5秒刷新本面板，不读取模型或扫描完整日志；命令行启动的训练也会显示", "Refreshes this panel every 5 seconds without reading models or scanning full logs; CLI training is also shown"))
    if not state.get('session_id'):
        st.info(_("尚无运行记录，启动3.17.0及后续版本的训练后自动显示", "No runtime record yet; start training with version 3.17.0 or later"))
        return
    phases = {'initializing': _("初始化", "Initializing"), 'ready': _("已就绪", "Ready"),
        'collecting': _("采集", "Collecting"), 'merging': _("合并轨迹", "Merging rollouts"),
        'updating': _("PPO更新", "PPO update"), 'saving': _("保存 / 导出", "Saving / exporting"),
        'between_iterations': _("轮次收尾", "Finishing iteration"),
        'completed': _("已完成", "Completed"), 'failed': _("异常退出", "Failed"),
        'interrupted': _("已中断", "Interrupted"), 'stopped': _("已停止", "Stopped")}
    phase = phases.get(state.get('phase'), str(state.get('phase', '—')))
    if state.get('active'):
        st.success(_(f"训练运行中 · PID {state['pid']} · {state.get('run_id') or '初始化'}", f"Training active · PID {state['pid']} · {state.get('run_id') or 'initializing'}"))
    elif state.get('phase') not in ('completed', 'failed', 'interrupted', 'stopped'):
        st.warning(_("训练进程已退出，以下为最后一次快照，无法据此确认正常完成", "Training process has exited; this is its last snapshot, not confirmation of completion"))
    else:
        st.info(_("以下为最近一次训练记录", "Showing the most recent training run"))
    if state.get('active') and state.get('snapshot_age_seconds', 0) > 30:
        st.caption(_(f"快照已有 {state['snapshot_age_seconds']:.0f} 秒未更新，可能正在初始化或导出；进程存活不等于采集仍在推进", f"Snapshot is {state['snapshot_age_seconds']:.0f} seconds old; initialization or export may be in progress. A live process does not guarantee progress"))
    columns = st.columns(3)
    columns[0].metric(_("当前轮次 / 目标", "Iteration / target"), f"{state.get('iteration', '—')} / {state.get('target_iteration', '—')}")
    columns[1].metric(_("阶段", "Phase"), phase)
    columns[2].metric(_("已完成轮次", "Last completed iteration"), state.get('last_completed_iteration', '—'))
    config = state.get('config') or {}
    quota_mode = config.get('allocation_mode') == 'sample_quota'
    if state.get('error'):
        st.error(state['error'])
    collection = state.get('collection') or {}
    if collection:
        merged = collection.get('sample_stage') == 'merged'
        if not merged:
            st.caption(_(f"仍在运行的Worker：{collection.get('active_workers', 0)} / {config.get('workers', '—')}",
                f"Workers still running: {collection.get('active_workers', 0)} / {config.get('workers', '—')}"))
        total = collection.get('accepted_steps', sum(row['committed_steps'] for row in collection['sources'].values()))
        st.metric(_("合并后有效样本" if merged else "Worker已提交样本", "Merged valid samples" if merged else "Worker-committed samples"),
                  f"{int(total):,} / {config.get('rollout_steps', '—')}")
        st.caption(_("按训练模型自己的动作计数，排除对手动作与已回滚样本；合并前的提交数仍可能因进程异常或文件丢弃而减少", "Counts the training model's actions only, excluding opponent actions and rolled-back rows. Before merging, counts can still decrease if a worker or file is lost"))
        names = {'rule': 'RuleBot', 'windbot': 'WindBot', 'hist': _("历史模型", "Historical models"), 'self': _("自对局", "Self-play")}
        rows = []
        # 旧进程的状态没有领局计时，继续展示原有占用口径
        show_active = quota_mode and all('active_worker_seconds' in row for row in collection['sources'].values())
        for source, row in collection['sources'].items():
            steps = row.get('accepted_steps', row['committed_steps'])
            seconds = row['active_worker_seconds' if show_active else 'worker_seconds']
            rows.append({_('来源', 'Source'): names[source],
                _('目标样本比例' if quota_mode else '抽选比例', 'Target sample share' if quota_mode else 'Worker probability'): f"{config.get('league_weights', {}).get(source, 0):.1%}",
                _('初始分配Worker' if quota_mode else '本轮分配Worker', 'Initially assigned workers' if quota_mode else 'Assigned workers'): collection.get('assigned_workers', {}).get(source, 0),
                _('样本数', 'Samples'): int(steps), _('实际样本占比', 'Actual sample share'): f"{steps / max(1, total):.1%}",
                _('扣除等待后用时（Worker秒）' if show_active else 'Worker占用秒',
                  'Active worker-seconds' if show_active else 'Worker-seconds'): round(seconds, 1),
                _('样本/Worker秒（已扣等待）' if show_active else '每Worker秒样本',
                  'Samples per active worker-second' if show_active else 'Samples per worker-second'):
                    round(steps / seconds, 2) if seconds > 0 else None,
                _('完整终局', 'Terminal games'): int(row['completed_games']),
                _('可信截断', 'Valid truncations'): int(row['truncated_games']),
                _('异常丢弃局', 'Aborted games'): int(row['aborted_games'])})
            if collection.get('quota'):
                quota = collection['quota']
                target = quota['target_steps'][source]
                rows[-1].update({_("目标样本", "Target samples"): target,
                    _("距目标仍缺", "Remaining shortfall"): max(0, target - int(steps)),
                    _("本轮参与Worker", "Participating workers"): quota['participating_workers'][source],
                    _("当前承接Worker", "Workers assigned now"): quota['inflight_workers'][source]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **REPLAY_DATAFRAME_WIDTH)
        st.caption(_("占用时间合计所有Worker的启动、对局和收尾，并行时可大于整轮耗时。样本配额模式允许整局收尾超额；概率模式不保证样本占比。一个Worker可先后参与多个来源", "Worker-seconds sum startup, games and cleanup and may exceed elapsed time. Quotas allow full-game overshoot; worker probabilities do not guarantee sample shares. A worker can serve several sources"))
        if show_active:
            waiting = sum(row['task_wait_seconds'] for row in collection['sources'].values())
            final = sum(row['final_wait_seconds'] for row in collection['sources'].values())
            st.caption(_(f"领取任务累计等待 {waiting:.1f} Worker秒，其中已确认的末次待命 {final:.1f} Worker秒。表中已扣除领局等待，仍包含初始化和写盘。原始占用见下方耗时组成",
                         f"Workers spent {waiting:.1f} worker-seconds waiting for assignments, including {final:.1f} in confirmed final waits. The table excludes these waits and includes startup and writes. See the timing breakdown for total occupancy."))
        if collection.get('quota', {}).get('rule_supplement'):
            st.caption(_("RuleBot目标1表示独立补一局有效对局，完整样本仍全部保留，不是只保留一条动作", "RuleBot target 1 requests one additional game with valid model actions; all of that game's samples are retained"))
        if collection.get('quota', {}).get('capacity_limited'):
            st.caption(_("接近本轮轨迹容量，不再分配可能超出容量的新对局；已开始的对局仍正常收尾", "Near the rollout capacity: no new game is assigned without room for a complete episode; active games still finish normally"))
        if collection.get('forced_rule_worker') is not None:
            st.caption(_(f"Worker {collection['forced_rule_worker']} 承担额外RuleBot补局，补局样本归入RuleBot", f"Worker {collection['forced_rule_worker']} covers the extra RuleBot game; its samples are attributed to RuleBot"))
        if collection.get('unattributed_steps', 0):
            st.warning(_(f"{collection['unattributed_steps']} 条有效样本缺少来源统计，训练样本已保留", f"{collection['unattributed_steps']} valid samples lack source metrics; training samples are retained"))
        with st.expander(_("查看耗时组成与历史推理后端", "Timing breakdown and historical inference backend")):
            st.write(_("历史Worker后端", "Historical worker backends"),
                {name: collection.get('backends', {}).get(name, 0) for name in ('ONNX', 'PyTorch')})
            timing_names = {'t_cpp_env': _("环境秒", "Environment seconds"), 't_encoder': _("编码秒", "Encoder seconds"),
                't_central': _("中央往返秒", "Central round-trip seconds"), 't_local_opponent': _("历史CPU前向秒", "Historical CPU forward seconds"),
                't_pass1_cpu': _("历史Pass1秒", "Historical Pass1 seconds"), 't_windbot': _("WindBot秒", "WindBot seconds"),
                't_rule_bot': _("规则/宏池秒", "Rule / macro-pool seconds")}
            if show_active:
                timing_names = {'worker_seconds': _("原始Worker秒", "Total worker-seconds"),
                                'task_wait_seconds': _("领局等待秒", "Assignment wait seconds"),
                                'final_wait_seconds': _("其中末次待命秒", "Of which final wait seconds"), **timing_names}
                st.caption(_("等待沿用上一个来源归类，首次领局前暂记自对局。末次待命包含在领局等待中", "Waits follow the preceding source. Initially idle workers use self-play until their first assignment. Final waits count toward assignment waits."))
            st.dataframe(pd.DataFrame([{_('来源', 'Source'): names[source], **{label: round(row[key], 2)
                for key, label in timing_names.items()}} for source, row in collection['sources'].items()]),
                hide_index=True, **REPLAY_DATAFRAME_WIDTH)
            st.caption(_("细分计时沿用单局审计，在每局收尾后累加；启动、重置与保存等额外时间只计入Worker占用秒", "Breakdowns reuse per-game audit timings, accumulated at game end. Startup, reset and save overhead is included only in worker-seconds"))
    ppo = state.get('ppo')
    if ppo:
        st.caption(_(f"本轮PPO已更新 {ppo['optimizer_updates']} 个小批次 · 已进入 {ppo['epochs_started']}/{ppo['requested_epochs']} 个epoch · KL提前停止：{'是' if ppo['kl_stopped'] else '否'}",
            f"PPO: {ppo['optimizer_updates']} optimizer updates · {ppo['epochs_started']}/{ppo['requested_epochs']} epochs started · KL early stop: {ppo['kl_stopped']}"))
    if config:
        with st.expander(_("实际运行配置", "Effective runtime configuration"), expanded=not bool(collection)):
            network = config.get('network', {})
            cpu = config.get('cpu_budget') or {}
            values = {
                _('模型', 'Model'): config.get('model_prefix'), _('模型UUID', 'Model UUID'): config.get('model_id'),
                _('接续来源', 'Resume source'): (config.get('resume_source') or {}).get('checkpoint_path', '—'),
                _('网络宽度 / 头数 / 层数', 'Width / heads / layers'): ' / '.join(str(network.get(k, '—')) for k in ('d_model', 'n_heads', 'n_layers')),
                _('设备', 'Device'): config.get('device'), 'Workers': config.get('workers'),
                _('可用 CPU 预算', 'Available CPU budget'): cpu.get('available', '—'),
                _('采集线程数（每个 Worker / 中央推理）', 'Threads per worker / central inference'):
                    f"{cpu.get('worker', '—')} / {cpu.get('collection', '—')}",
                _('合并与 PPO 的 CPU 线程数', 'CPU threads for merge and PPO'): cpu.get('policy', '—'),
                _('采集目标步数', 'Target rollout steps'): config.get('rollout_steps'),
                _('采集调度', 'Collection allocation'): _("有效样本配额" if quota_mode else "Worker概率", "Sample quotas" if quota_mode else "Worker probability"),
                _('PPO小批次', 'PPO minibatch'): config.get('mini_batch_size'), _('Worker时间预算（秒）', 'Worker time budget (seconds)'): config.get('worker_timeout'),
                _('实际优化器学习率', 'Actual optimizer learning rates'): config.get('optimizer_learning_rates'),
                _('启动参数学习率', 'Requested learning rate'): config.get('requested_learning_rate'),
                'Gamma / GAE lambda': f"{config.get('gamma')} / {config.get('gae_lambda')}",
                'Entropy / Clip': f"{config.get('entropy')} / {config.get('clip_eps')}",
                'PPO epochs / Target KL': f"{config.get('ppo_epochs')} / {config.get('target_kl')}",
                _('首遍全候选 KL 确认', 'First-pass full KL check'): bool(config.get('kl_first_pass')),
                _('使用对手开局风格', 'Use opponent opening style'): config.get('opponent_style_film', '—'),
                _('对手开局风格系数（0 为关闭）', 'Opponent opening coefficient (0 = off)'): config.get('opponent_style_film_strength', '—'),
                'ONNX / compile / CUDA Graph': f"{config.get('onnx')} / {config.get('compile')} / {config.get('inference_cuda_graph')}",
                _('中央搬运布局', 'Central transfer layout'): config.get('inference_transport'),
                _('卡组目录', 'Deck directory'): config.get('deck_dir'), _('保存目录', 'Save directory'): config.get('save_dir'),
                _('WindBot训练执行器', 'WindBot training executors'): config.get('windbot_executors'),
            }
            st.dataframe(pd.DataFrame([{_('参数', 'Parameter'): key, _('生效值', 'Effective value'): str(value)} for key, value in values.items()]),
                hide_index=True, **REPLAY_DATAFRAME_WIDTH)
            st.caption(_("这里显示Trainer实际使用的值。接续时恢复优化器可能沿用检查点学习率，与启动表单填写值不同", "These are the Trainer's actual values. A restored optimizer may retain checkpoint learning rates that differ from the startup form"))
    if state.get('last_checkpoint'):
        st.caption(_(f"最近保存：{state['last_checkpoint']}", f"Last checkpoint: {state['last_checkpoint']}"))


@st.fragment
def render_dynamic_collection_config():
    """将动态调整与启动参数分开，明确展示请求是否已经生效"""
    st.subheader(_("动态采集配置", "Live Collection Configuration"))
    st.button(_("刷新生效状态", "Refresh applied status"), key='runtime_config_refresh',
        help=_("查看最新生效比例及上次提交结果，不会重启训练", "Read current proportions and the last request result without restarting training"))
    state = read_training_runtime(PROJECT_ROOT)
    config = state.get('config') or {}
    result = state.get('control_result') or {}
    if result.get('status') == 'applied':
        st.success(_(f"上次修改已从第 {result['iteration']} 轮采集起生效", f"Last change applied from collection iteration {result['iteration']}"))
    elif result.get('status') == 'rejected':
        st.warning(_(f"上次请求未应用：{result.get('reason', '')}", f"Last request was not applied: {result.get('reason', '')}"))
    if not state.get('active') or not config:
        st.info(_("请先启动训练；此处调整正在运行的任务，下一次启动参数请在“发起训练”中设置", "Start training first. This panel changes the running task; use Start Training for a new run"))
        return
    if state.get('target_iteration') is not None and state.get('iteration', 0) >= state['target_iteration']:
        st.info(_("当前已是本次任务的最后一轮，没有下一轮采集可应用修改；后续任务请在发起训练中配置", "This is the final iteration of this run; there is no next collection to apply changes to. Configure a new run in Start Training"))
        return
    weights = config['league_weights']
    labels = {'rule': 'RuleBot', 'windbot': 'WindBot', 'hist': _("历史模型", "Historical models"), 'self': _("自对局", "Self-play")}
    st.caption(_("配额模式按目标有效样本比例调度，概率模式按Worker抽选。修改在下一轮采集前生效，不打断当前对局；总Worker数、采集目标和PPO参数需重新启动时修改", "Quota mode targets valid sample shares; probability mode draws worker opponents. Changes apply before the next collection without interrupting games. Worker count, rollout target and PPO settings require a new run"))
    st.write(_("当前调度：", "Current allocation: ") + (_("有效样本配额", "Sample quotas") if config.get('allocation_mode') == 'sample_quota' else _("Worker概率", "Worker probability")))
    st.write(_("当前生效：", "Currently applied: ") + ' · '.join(f'{labels[key]} {value:.1%}' for key, value in weights.items()))
    if config.get('windbot_enabled'):
        st.caption(_(f"WindBot当前每局镜像概率：{config['windbot_mirror_probability']:.1%}", f"Current WindBot mirror probability per game: {config['windbot_mirror_probability']:.1%}"))
    pending = pending_training_updates(PROJECT_ROOT, state['session_id'])
    if pending:
        st.info(_("请求待生效：将在下一轮采集前处理，点击上方刷新可查看结果", "Request pending: it will be processed before the next collection iteration. Refresh above to check the result"))
        for request in pending:
            change = request.get('changes', {})
            if 'allocation_mode' in change:
                st.caption(_("待生效调度：", "Pending allocation: ") + (_("有效样本配额", "Sample quotas") if change['allocation_mode'] == 'sample_quota' else _("Worker概率", "Worker probability")))
            st.write(_("待生效比例：", "Pending proportions: ") + ' · '.join(f'{labels[key]} {value:.1%}' for key, value in change.get('league_weights', {}).items()))
            if 'windbot_mirror_probability' in change:
                st.caption(_(f"待生效镜像概率：{change['windbot_mirror_probability']:.1%}", f"Pending mirror probability: {change['windbot_mirror_probability']:.1%}"))
    key = f"runtime_{state['session_id']}_{state.get('config_revision', 0)}"
    with st.form(key):
        sample_quota = st.checkbox(_("按有效样本配额调度", "Allocate by valid sample quotas"),
            value=config.get('allocation_mode') == 'sample_quota', key=f'{key}_quota',
            disabled=bool(pending) or not config.get('sample_quota_supported'),
            help=_("勾选后，四项比例表示本轮目标有效样本占比，按预计耗时分配Worker，整局结束后可换来源；允许整局超额，超时或异常可能欠额。不勾选则保留每Worker固定对手的概率抽选方式",
                   "Checked: proportions target valid samples; workers are assigned by estimated work and may switch sources between games. Full-game overshoot and timeout/failure shortfalls are possible. Unchecked: each worker retains its probabilistically selected opponent"))
        if not config.get('sample_quota_supported'):
            st.caption(_("当前Trainer未提供配额调度，使用3.17.1或更新版本启动后可切换；仍可调整原有比例", "This Trainer does not support quota scheduling; start version3.17.1 or later to switch modes. Existing proportions remain adjustable"))
        columns = st.columns(4)
        changes = {}
        for column, source in zip(columns, ('rule', 'windbot', 'hist', 'self')):
            changes[source] = column.number_input(labels[source] + ' (%)', 0.0, 100.0,
                float(weights[source] * 100), step=1.0, key=f'{key}_{source}',
                disabled=bool(pending) or (source == 'windbot' and not config.get('windbot_enabled')),
                help=_("四项合计100%。含义由调度方式决定；历史池为空时历史份额回到自对局。RuleBot覆盖独立保留，只有100% WindBot时不补", "Values total 100%; their meaning follows the allocation mode. Empty history falls back to self-play. RuleBot coverage is retained except at 100% WindBot")) / 100
        mirror = st.number_input(_("WindBot每局镜像概率 (%)", "WindBot mirror probability per game (%)"),
            0.0, 100.0, float(config.get('windbot_mirror_probability', 1.0) * 100), step=5.0,
            key=f'{key}_mirror', disabled=bool(pending) or not config.get('windbot_enabled'),
            help=_("仅作用于WindBot对局：100%让模型使用对手固定构筑，0%从常规训练卡组池抽取，中间值逐局混合；不改变WindBot在联盟中的比例", "Applies only to WindBot games: 100% mirrors the bot's fixed deck, 0% samples the regular training deck pool, and intermediate values mix per game. This does not change WindBot's league share")) / 100
        if not config.get('windbot_enabled'):
            st.caption(_("本次未初始化WindBot，无法运行中新增；需在发起训练时启用", "WindBot was not initialized for this run; enable it when starting a new run"))
        submitted = st.form_submit_button(_("提交，下一轮采集生效", "Submit for next collection iteration"), disabled=bool(pending))
    if submitted:
        update = {'league_weights': changes}
        if config.get('sample_quota_supported'):
            update['allocation_mode'] = 'sample_quota' if sample_quota else 'worker_probability'
        if config.get('windbot_enabled'):
            update['windbot_mirror_probability'] = mirror
        try:
            request_training_update(PROJECT_ROOT, state['session_id'], state.get('config_revision', 0), update)
        except (ValueError, OSError) as error:
            st.error(_(f"未提交：{error}", f"Not submitted: {error}"))
        else:
            st.rerun()


# ==========================================
# 🎨 前端 CSS 魔法
# ==========================================
st.markdown("""
<style>
/* 🔪 精准隐藏 Deploy 按钮 */
.stAppDeployButton {display: none !important;}
/* 🔪 隐藏底部 Streamlit 水印 */
footer {visibility: hidden !important;}
/* 🛡️ 强制保护侧边栏展开按钮 */
[data-testid="collapsedControl"] {visibility: visible !important; display: flex !important; z-index: 9999 !important;}
.stDataFrame {width: 100%;}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 🌐 国际化与侧边栏
# ==========================================
lang = st.sidebar.radio("🌐 Language / 语言", ["🇨🇳 中文", "🇺🇸 English"])
def _(zh, en): return zh if lang == "🇨🇳 中文" else en

menu_options = [
    _("📈 卡组生态大盘", "📈 Meta Dashboard"), 
    _("📉 训练流形图", "📉 TensorBoard"), 
    _("⚔️ 启动与监控中枢", "⚔️ Control & Logs"),
    _("🗃️ 资产与卡组管理", "🗃️ Assets & Decks"),  
    _("🔄 资源同步中枢", "🔄 Update Manager"),  
    _("🧠 语义知识库引擎", "🧠 Semantic KB Engine"), 
    _("📁 存储与日志仓库", "📁 Storage & Logs"), 
    _("👁️ 全息读心回放", "👁️ Holographic Replay"),
    _("📦 模型部署与打包", "📦 Model Deployment"),
    _("📖 项目文档", "📖 Project Documentation"),
]

# 文档链接通过查询参数导航，保留浏览器前进后退和同页锚点
document_query = (dict(st.query_params) if hasattr(st, "query_params") else
    {key: value[-1] for key, value in st.experimental_get_query_params().items()})
document_route = document_query.get("doc")
if document_route and document_route != st.session_state.get("last_document_route"):
    st.session_state.main_menu_radio = _("📖 项目文档", "📖 Project Documentation")
    st.session_state.last_document_route = document_route

# 如果检测到跳转指令，强行覆盖当前菜单的 index
if st.session_state.jump_to_update:
    st.session_state.main_menu_radio = _("🔄 资源同步中枢", "🔄 Update Manager")
    st.session_state.jump_to_update = False

st.sidebar.title(_("🎛️ 司令塔菜单", "🎛️ Command Menu"))
if st.sidebar.button(_("📖 打开项目主文档", "📖 Open Project README"), key="open_project_documentation",
        help=_("在 WebUI 内查看本地 README，支持相对文档链接、章节锚点与中英文文档互跳。", "Read the local README inside WebUI, including relative document links, section anchors and language links.")):
    document_route = "README.md" if lang == "🇨🇳 中文" else "README_EN.md"
    if hasattr(st, "query_params"):
        st.query_params["doc"] = document_route
    else:
        st.experimental_set_query_params(doc=document_route)
    st.session_state.last_document_route = document_route
    st.session_state.main_menu_radio = _("📖 项目文档", "📖 Project Documentation")
# 🌟 核心：绑定 key="main_menu_radio"
menu = st.sidebar.radio("Navigation", menu_options, key="main_menu_radio", label_visibility="collapsed")
in_control_hub = menu == _("⚔️ 启动与监控中枢", "⚔️ Control & Logs")
if in_control_hub and "parked_control_widgets" in st.session_state:
    st.session_state.update(st.session_state.pop("parked_control_widgets"))
elif not in_control_hub and st.session_state.get("preset_previous_control_hub"):
    # 离开页面时单独保存控件值，Streamlit 会清理没有渲染的控件
    keys = set()
    for section in ("training", "arena", "windbot_arena"):
        keys.update(st.session_state.get(f"applied_{section}_widget_keys", ()))
    st.session_state["parked_control_widgets"] = {k: st.session_state[k] for k in keys if k in st.session_state}
st.session_state["preset_previous_control_hub"] = in_control_hub

if menu != _("👁️ 全息读心回放", "👁️ Holographic Replay") and "replay_document" in st.session_state:
    del st.session_state.replay_document
    st.session_state.is_playing = False

csv_path = "./web_data/match_history.csv"

if has_critical_update:
    st.warning(f"🚀 **{_('发现重要核心更新！', 'Critical Update Available!')}** | {_('当前版本:', 'Current:')} `v{LOCAL_VERSION}` ➡️ {_('最新版本:', 'Latest:')} `v{remote_version}`", icon="✨")
    if st.button("👉 " + _("立即前往同步中枢查看详情", "Go to Update Manager"), type="primary"):
        st.session_state.jump_to_update = True
        st.rerun()
elif has_patch_update:
    # 小修小补只给个极其轻量的提示
    st.toast(f"ℹ️ {_('检测到小版本更新', 'Minor patch available')}: v{remote_version}", icon="🔧")

# ==========================================
# 📈 模块一：卡组生态大盘 (代码保持不变)
# ==========================================
if menu == _("📖 项目文档", "📖 Project Documentation"):
    st.title(_("📖 项目文档", "📖 Project Documentation"))
    selected_document = document_route or ("README.md" if lang == "🇨🇳 中文" else "README_EN.md")
    try:
        document_path = resolve_local_document(selected_document)
        st.caption(document_path.relative_to(Path(PROJECT_ROOT).resolve()).as_posix())
        st.markdown(render_local_document(selected_document), unsafe_allow_html=True)
        # 跨页链接先重跑应用，等待文档挂载后再定位浏览器中的章节锚点
        components.html("""<script>
        let attempts = 0;
        const timer = setInterval(() => {
            let anchor;
            try { anchor = decodeURIComponent(window.parent.location.hash.slice(1)); }
            catch (_) { clearInterval(timer); return; }
            if (!anchor) { clearInterval(timer); return; }
            const heading = window.parent.document.getElementById(anchor);
            if (heading) { heading.scrollIntoView(); clearInterval(timer); }
            else if (++attempts >= 20) { clearInterval(timer); }
        }, 100);
        </script>""", height=0)
        # 跨页链接先重跑应用，等待文档挂载后再定位浏览器中的章节锚点
        components.html("""<script>
        let attempts = 0;
        const timer = setInterval(() => {
            let anchor;
            try { anchor = decodeURIComponent(window.parent.location.hash.slice(1)); }
            catch (_) { clearInterval(timer); return; }
            if (!anchor) { clearInterval(timer); return; }
            const heading = window.parent.document.getElementById(anchor);
            if (heading) { heading.scrollIntoView(); clearInterval(timer); }
            else if (++attempts >= 20) { clearInterval(timer); }
        }, 100);
        </script>""", height=0)
    except (OSError, ValueError) as error:
        st.error(_(f"文档无法打开：{error}", f"Cannot open document: {error}"))
        st.info(_("请通过侧边栏“打开项目主文档”返回 README。", "Use Open Project README in the sidebar to return to the README."))

elif menu == _("📈 卡组生态大盘", "📈 Meta Dashboard"):
    st.title(_("📈 实时 Meta 卡组天梯", "📈 Live Meta Tier List"))
    if st.sidebar.button(_("🔄 刷新数据", "🔄 Refresh Data"), **REPLAY_BUTTON_WIDTH):
        st.rerun()

    data_dir = "./web_data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')],
        key=lambda filename: os.path.getmtime(os.path.join(data_dir, filename)), reverse=True)

    @st.cache_data(show_spinner=False, max_entries=10)
    def load_csv_cached(filepath, mtime):
        # 参数中传入 mtime(文件最后修改时间)。只要文件没被训练进程写入新数据，就直接走内存秒读！
        temp_df = pd.read_csv(filepath)
        filename = os.path.basename(filepath)
        run_id = filename.replace("match_history_", "").replace("windbot_history_", "").replace(".csv", "")
        temp_df['run_id'] = run_id
        temp_df['dataset_kind'] = 'windbot' if filename.startswith('windbot_history_') else 'ordinary'
        return temp_df

    if not csv_files:
        st.info(_("数据库为空，等待训练进程写入数据...", "Database is empty. Waiting for training process..."))
    else:
        # 🌟 新增：多选数据源
        latest_run = csv_files[0].replace('match_history_', '').replace('windbot_history_', '')
        default_csvs = [name for name in csv_files if name.replace('match_history_', '').replace('windbot_history_', '') == latest_run]
        selected_csvs = st.multiselect(_("📂 选择要分析的对局数据源 (可多选对比)", "📂 Select Match Data Sources"),
            csv_files, default=default_csvs,
            help=_("match_history 为普通卡池，windbot_history 为 WindBot 独立数据；默认选中最近更新运行的两类文件。", "match_history contains ordinary pool games; windbot_history contains separate Bot results. Both files from the most recently updated run are selected by default."))
        
        if not selected_csvs:
            st.warning(_("请至少选择一个数据源进行分析。", "Please select at least one data source."))
        else:
            # 🌟 新增：合并多个 CSV，并打上来源标签
            all_dfs = []
            for f in selected_csvs:
                filepath = os.path.join(data_dir, f)
                mtime = os.path.getmtime(filepath) # 获取文件当前的物理修改时间
                # 如果文件没变，这行代码只需不到 1 毫秒！
                all_dfs.append(load_csv_cached(filepath, mtime)) 
            
            df = pd.concat(all_dfs, ignore_index=True)

            min_iter, max_iter = int(df['iteration'].min()), int(df['iteration'].max())
            if min_iter == max_iter:
                st.info(_("当前数据仅包含一个迭代轮次，无法选择范围。", "Only one iteration available, range selection disabled."))
                selected_range = (min_iter, max_iter)   # 单点范围
            else:
                # 🌟 核心修复：用 form 表单上锁，阻断拖动时的疯狂重绘
                st.markdown(_("⏳ **选择分析的训练轮次范围**", "⏳ **Select Iteration Range**"))
                with st.form("range_filter_form"):
                    c_slider, c_btn = st.columns([8, 2])
                    with c_slider:
                        selected_range = st.slider(
                            "Range", # Label 隐藏掉
                            min_value=min_iter, max_value=max_iter, value=(max(min_iter, max_iter-200), max_iter),
                            label_visibility="collapsed"
                        )
                    with c_btn:
                        st.form_submit_button("✅ " + _("应用筛选", "Apply"), **get_stretch_width_args(st.form_submit_button))
                        
            filtered_df = df[(df['iteration'] >= selected_range[0]) & (df['iteration'] <= selected_range[1])]
            
            if filtered_df.empty:
                st.warning(_("选定范围内无数据", "No data in selected range."))
            else:
                main_tab_overview, main_tab_compare, main_tab_windbot = st.tabs([
                    _("📊 综合大盘战报", "📊 Overall Dashboard"), 
                    _("⚔️ 双卡组胜率对比", "⚔️ Deck Comparison"),
                    _("🤖 WindBot 专区", "🤖 WindBot Matches"),
                ])

                # 旧镜像记录可按来源识别，旧常规池记录缺少对手类型时无法可靠反推
                environments = filtered_df.get('env', pd.Series('', index=filtered_df.index)).fillna('').astype(str)
                opponents = filtered_df.get('opponent_type', pd.Series('', index=filtered_df.index)).fillna('')
                legacy_mirror = filtered_df[(filtered_df['dataset_kind'] == 'ordinary') & environments.str.startswith('windbot:')]
                ordinary_df = filtered_df[(filtered_df['dataset_kind'] == 'ordinary') & ~environments.str.startswith('windbot:') & opponents.ne('windbot')]
                windbot_df = filtered_df[filtered_df['dataset_kind'] == 'windbot']
                
                with main_tab_overview:
                    st.caption(_("普通卡池榜排除 WindBot；旧数据缺少对手类型时，无法追溯拆分混入的常规池 WindBot 场次。", "WindBot is excluded from ordinary pools. Legacy pool games without opponent metadata cannot be reliably separated."))
                    env_pools = ordinary_df.get('env', pd.Series(dtype=str)).dropna().unique().tolist()
                    if not env_pools:
                        st.info(_("当前筛选范围没有普通卡池对局。", "No ordinary pool games in this selection."))
                    sub_tabs = st.tabs(env_pools) if env_pools else []
                    for tab, env in zip(sub_tabs, env_pools):
                        with tab:
                            env_df = ordinary_df[ordinary_df['env'] == env]
                            st.markdown(_(f"### 📊 【{env}】卡池综合战报", f"### 📊 [{env}] Pool Overview"))
                            
                            stats = env_df.groupby('my_deck').agg(
                                总场数=('is_win', 'count'),
                                总胜场=('is_win', 'sum'),
                                先手场数=('is_first', 'sum')
                            ).reset_index()
                            
                            first_wins = env_df[env_df['is_first'] == True].groupby('my_deck')['is_win'].sum().reset_index(name='先手胜场')
                            second_wins = env_df[env_df['is_first'] == False].groupby('my_deck')['is_win'].sum().reset_index(name='后手胜场')
                            second_games = env_df[env_df['is_first'] == False].groupby('my_deck')['is_first'].count().reset_index(name='后手场数')
                            
                            stats = stats.merge(first_wins, on='my_deck', how='left').merge(second_wins, on='my_deck', how='left').merge(second_games, on='my_deck', how='left').fillna(0)
                            stats['总胜率'] = stats['总胜场'] / stats['总场数']
                            stats['先手胜率'] = stats['先手胜场'] / stats['先手场数'].replace(0, 1)
                            stats['后手胜率'] = stats['后手胜场'] / stats['后手场数'].replace(0, 1)
                            stats = stats[stats['总场数'] >= 5]
                            
                            if not stats.empty:
                                col_a, col_b, col_c = st.columns(3)
                                with col_a:
                                    st.caption(_("🏆 综合胜率榜", "🏆 Overall Win Rate"))
                                    df_overall = stats[['my_deck', '总场数', '总胜率']].sort_values(by='总胜率', ascending=False)
                                    st.dataframe(df_overall.style.format({'总胜率': "{:.1%}"}).background_gradient(cmap='RdYlGn', subset=['总胜率']), hide_index=True)
                                with col_b:
                                    st.caption(_("🥇 先手胜率榜", "🥇 Going 1st Win Rate"))
                                    df_first = stats[['my_deck', '先手场数', '先手胜率']].sort_values(by='先手胜率', ascending=False)
                                    st.dataframe(df_first.style.format({'先手胜率': "{:.1%}"}).background_gradient(cmap='Greens', subset=['先手胜率']), hide_index=True)
                                with col_c:
                                    st.caption(_("🥈 后手突破榜", "🥈 Going 2nd Win Rate"))
                                    df_second = stats[['my_deck', '后手场数', '后手胜率']].sort_values(by='后手胜率', ascending=False)
                                    st.dataframe(df_second.style.format({'后手胜率': "{:.1%}"}).background_gradient(cmap='Oranges', subset=['后手胜率']), hide_index=True)
                                
                                st.divider()
                                st.markdown(_("#### ⚔️ 卡组克制矩阵 (行: 我方, 列: 敌方)", "#### ⚔️ Matchup Matrix (Row: My Deck, Col: Opponent)"))
                                pivot_df = env_df.pivot_table(index='my_deck', columns='opp_deck', values='is_win', aggfunc='mean')
                                from matchup_matrix_ui import render_matchup_matrix
                                render_matchup_matrix(pivot_df, _, key=f'matchup_matrix_{env}')
                            else:
                                st.info(_("该池子有效对局数不足。", "Not enough valid games in this pool."))
                                
                with main_tab_compare:
                    st.markdown(_("### ⚔️ 双卡组核心指标 PK", "### ⚔️ Dual Deck PK"))
                    
                    env_pools_compare = ordinary_df.get('env', pd.Series(dtype=str)).dropna().unique().tolist()
                    if not env_pools_compare:
                        st.info(_("无可用的环境池数据。", "No environment pools available."))
                    else:
                        selected_env = st.selectbox(_("1️⃣ 首先，选择要对比的环境池", "1️⃣ First, Select Environment Pool"), env_pools_compare, key="compare_env_select")
                        compare_df = ordinary_df[ordinary_df['env'] == selected_env]
                        all_decks_in_env = sorted(compare_df['my_deck'].unique().tolist())
                        
                        if len(all_decks_in_env) >= 2:
                            st.markdown(_("### 2️⃣ 接下来，选择要对决的卡组", "### 2️⃣ Next, Select Decks"))
                            col_pk1, col_pk2 = st.columns(2)
                            with col_pk1:
                                deck_a = st.selectbox(_("选择卡组 A (蓝方)", "Select Deck A (Blue)"), all_decks_in_env, index=0)
                            with col_pk2:
                                deck_b = st.selectbox(_("选择卡组 B (红方)", "Select Deck B (Red)"), all_decks_in_env, index=1 if len(all_decks_in_env) > 1 else 0)
                                
                            if deck_a and deck_b:
                                df_a = compare_df[compare_df['my_deck'] == deck_a]
                                df_b = compare_df[compare_df['my_deck'] == deck_b]
                                
                                def calc_metrics(df_sub):
                                    total = len(df_sub)
                                    wins = df_sub['is_win'].sum()
                                    first_games = len(df_sub[df_sub['is_first'] == True])
                                    first_wins = df_sub[df_sub['is_first'] == True]['is_win'].sum()
                                    second_games = len(df_sub[df_sub['is_first'] == False])
                                    second_wins = df_sub[df_sub['is_first'] == False]['is_win'].sum()
                                    return {
                                        "total": total,
                                        "win_rate": (wins / total) if total > 0 else 0,
                                        "first_wr": (first_wins / first_games) if first_games > 0 else 0,
                                        "second_wr": (second_wins / second_games) if second_games > 0 else 0
                                    }
                                    
                                metrics_a = calc_metrics(df_a)
                                metrics_b = calc_metrics(df_b)
                                
                                st.markdown("---")
                                c1, c2, c3 = st.columns(3)
                                
                                c1.metric(label=_("总胜率对比", "Overall Win Rate"), 
                                          value=f"{deck_a}: {metrics_a['win_rate']:.1%}", 
                                          delta=f"{metrics_a['win_rate'] - metrics_b['win_rate']:.1%} (vs {deck_b})",
                                          delta_color="normal" if metrics_a['win_rate'] >= metrics_b['win_rate'] else "inverse")
                                c1.caption(f"{deck_b}: {metrics_b['win_rate']:.1%}")
                                
                                c2.metric(label=_("先手压制力对比", "Going 1st WR"), 
                                          value=f"{deck_a}: {metrics_a['first_wr']:.1%}", 
                                          delta=f"{metrics_a['first_wr'] - metrics_b['first_wr']:.1%} (vs {deck_b})",
                                          delta_color="normal" if metrics_a['first_wr'] >= metrics_b['first_wr'] else "inverse")
                                c2.caption(f"{deck_b}: {metrics_b['first_wr']:.1%}")
                                
                                c3.metric(label=_("后手突破力对比", "Going 2nd WR"), 
                                          value=f"{deck_a}: {metrics_a['second_wr']:.1%}", 
                                          delta=f"{metrics_a['second_wr'] - metrics_b['second_wr']:.1%} (vs {deck_b})",
                                          delta_color="normal" if metrics_a['second_wr'] >= metrics_b['second_wr'] else "inverse")
                                c3.caption(f"{deck_b}: {metrics_b['second_wr']:.1%}")
                                
                                st.markdown("---")
                                st.markdown(_("#### 🥊 直接交锋 (Head-to-Head)", "#### 🥊 Head-to-Head"))
                                h2h_df = df_a[df_a['opp_deck'] == deck_b]
                                h2h_games = len(h2h_df)
                                if h2h_games > 0:
                                    h2h_wins = h2h_df['is_win'].sum()
                                    st.info(f"在限定轮次内，**{deck_a}** 与 **{deck_b}** 共交手 **{h2h_games}** 次。")
                                    st.success(f"**{deck_a}** 赢了 **{h2h_wins}** 次 (胜率: {h2h_wins/h2h_games:.1%})")
                                else:
                                    st.info(_("在限定轮次内，这两个卡组没有直接交手记录。", "No direct matches between these two decks in the selected range."))
                        else:
                            st.info(_("所选环境池中卡组种类不足 2 个，无法进行对比。", "Not enough deck types in this pool for comparison."))

# ==========================================
                with main_tab_windbot:
                    st.caption(_("按模型视角统计真实胜/平/负；胜率=胜局÷真实完成局数。异常和截断单独计数，不计为负局。镜像与常规池互不合并，层级是脚本分类而非实测强度。", "Results use the model's perspective. Win rate is wins / genuine completed games, including draws. Aborts and truncations are separate. Mirror and pool matches stay separate; levels describe scripts, not measured strength."))
                    if windbot_df.empty:
                        st.info(_("尚无新版 WindBot 独立记录，训练后会生成 windbot_history_<运行标识>.csv，可在上方选中。", "No separate WindBot data selected. Training writes windbot_history_<run>.csv; select it above."))
                    else:
                        mode_tabs = st.tabs([_("镜像对局", "Mirror Matches"), _("常规训练池对局", "Training Pool Matches")])
                        for mode_tab, mode in zip(mode_tabs, ('mirror', 'training-pool')):
                            with mode_tab:
                                mode_df = windbot_df[windbot_df['deck_mode'] == mode].copy()
                                if mode_df.empty:
                                    st.info(_("此模式暂无记录。", "No games for this mode."))
                                    continue
                                executors = sorted(mode_df['executor'].dropna().unique())
                                selected_executors = st.multiselect(_("执行器筛选", "Filter Executors"), executors,
                                    default=executors, key=f'windbot_stats_executors_{mode}',
                                    help=_("仅筛选图表，不改变训练或留出配置。", "Filters charts only; training and holdout settings are unchanged."))
                                mode_df = mode_df[mode_df['executor'].isin(selected_executors)]
                                if mode == 'training-pool':
                                    mode_df['model_pool'] = mode_df['model_pool'].fillna('').astype(str)
                                    pools = sorted(mode_df['model_pool'].unique())
                                    selected_pools = st.multiselect(_("模型卡池筛选", "Filter Model Pools"), pools,
                                        default=pools, key='windbot_stats_pools',
                                        format_func=lambda pool: pool or _("未确定卡池（如启动失败）", "Unknown Pool (e.g. Startup Failure)"))
                                    mode_df = mode_df[mode_df['model_pool'].isin(selected_pools)]
                                if mode_df.empty:
                                    st.info(_("当前筛选无记录。", "No games match the filters."))
                                    continue
                                completed = mode_df[mode_df['outcome'].isin(['win', 'draw', 'loss'])].copy()
                                counts = mode_df['outcome'].value_counts()
                                columns = st.columns(5)
                                for column, outcome, label in zip(columns, ('win', 'draw', 'loss', 'aborted', 'truncated'),
                                        (_("胜", "Wins"), _("平", "Draws"), _("负", "Losses"), _("异常", "Aborted"), _("截断", "Truncated"))):
                                    column.metric(label, int(counts.get(outcome, 0)))
                                if completed.empty:
                                    st.info(_("尚无可信完成局，暂不计算胜率。", "No genuine completed games; win rate is unavailable."))
                                else:
                                    completed['win'] = completed['outcome'].eq('win')
                                    completed['draw'] = completed['outcome'].eq('draw')
                                    completed['loss'] = completed['outcome'].eq('loss')
                                    first = completed['is_first'].astype(str).str.lower().isin(['true', '1', '1.0'])
                                    completed['first_games'] = first.astype(int)
                                    completed['first_wins'] = (first & completed['win']).astype(int)
                                    completed['second_games'] = (~first).astype(int)
                                    completed['second_wins'] = (~first & completed['win']).astype(int)
                                    rates = completed.groupby('iteration')[['win', 'draw', 'loss']].mean()
                                    rates.index.name = _("训练轮次", "Iteration")
                                    st.line_chart(rates.rename(columns={'win': _("模型胜率", "Model Win Rate"),
                                        'draw': _("平局率", "Draw Rate"), 'loss': _("模型负率", "Model Loss Rate")}),
                                        **get_stretch_width_args(st.line_chart))
                                    st.caption(_("曲线按每轮完成局加权汇总，数据为训练采样结果，不是固定赛程评测。请结合各执行器样本量解读。", "Each point pools completed games within an iteration. These are training samples, not a fixed benchmark; check executor sample counts."))

                                    def summarize_windbot_games(group_keys):
                                        summary = completed.groupby(group_keys, dropna=False).agg(
                                            games=('win', 'size'), wins=('win', 'sum'), draws=('draw', 'sum'), losses=('loss', 'sum'),
                                            first_games=('first_games', 'sum'), first_wins=('first_wins', 'sum'),
                                            second_games=('second_games', 'sum'), second_wins=('second_wins', 'sum')).reset_index()
                                        summary['win_rate'] = summary['wins'] / summary['games']
                                        for seat in ('first', 'second'):
                                            summary[f'{seat}_rate'] = summary[f'{seat}_wins'] / summary[f'{seat}_games'].replace(0, float('nan'))
                                        summary = summary.drop(columns=['first_wins', 'second_wins'])
                                        return summary.rename(columns={
                                            'executor': _("执行器", "Executor"), 'level': _("层级", "Level"),
                                            'model_pool': _("模型卡池", "Model Pool"), 'model_deck': _("模型卡组", "Model Deck"),
                                            'games': _("完成局", "Completed"), 'wins': _("胜", "Wins"),
                                            'draws': _("平", "Draws"), 'losses': _("负", "Losses"),
                                            'first_games': _("先手局", "Going First"), 'second_games': _("后手局", "Going Second"),
                                            'win_rate': _("胜率", "Win Rate"), 'first_rate': _("先手胜率", "First Win Rate"),
                                            'second_rate': _("后手胜率", "Second Win Rate")})

                                    st.dataframe(summarize_windbot_games(['executor', 'level']), hide_index=True,
                                        **REPLAY_DATAFRAME_WIDTH)
                                    if mode == 'training-pool':
                                        with st.expander(_("模型卡组对各执行器的结果", "Model Deck Results by Executor")):
                                            st.dataframe(summarize_windbot_games(['model_pool', 'model_deck', 'executor']),
                                                hide_index=True, **REPLAY_DATAFRAME_WIDTH)
                                with st.expander(_("逐局明细与构筑指纹", "Per-Game Records and Build Fingerprints")):
                                    st.dataframe(mode_df.drop(columns=['dataset_kind'], errors='ignore'), hide_index=True,
                                        **REPLAY_DATAFRAME_WIDTH)
                    if not legacy_mirror.empty:
                        with st.expander(_("旧版镜像记录（仅胜负，信息不完整）", "Legacy Mirror Records (Incomplete Metadata)")):
                            st.caption(_("这些记录已从普通卡池榜移出；没有可靠的平局、层级与构筑指纹，不与新版曲线合并。旧常规池 WindBot 场次无法从原始 CSV 中识别。", "Removed from ordinary pool rankings. Draws, levels and build hashes are unavailable, so these rows are not merged with new curves. Legacy pool WindBot games cannot be identified from the old CSV."))
                            st.dataframe(legacy_mirror[['iteration', 'env', 'my_deck', 'opp_deck', 'is_first', 'is_win']],
                                hide_index=True, **REPLAY_DATAFRAME_WIDTH)

# ⚔️ 模块二：启动与监控中枢
# ==========================================
elif menu == _("⚔️ 启动与监控中枢", "⚔️ Control & Logs"):
    st.title(_("🚀 进程控制与全息监控", "🚀 Process Control & Live Logs"))
    
    # 新增：全局进程控制台
    is_running = False
    runtime_state = read_training_runtime(PROJECT_ROOT)
    if st.session_state.running_pid:
        is_running = is_process_alive(
            st.session_state.running_pid,
            st.session_state.running_process_create_time,
        )
        if not is_running:
            st.session_state.running_pid = None
            st.session_state.running_process_create_time = None
    if not is_running and runtime_state.get('active'):
        st.session_state.running_pid = runtime_state['pid']
        st.session_state.running_process_create_time = runtime_state['process_create_time']
        is_running = True
            
    col_status, col_kill, col_purge = st.columns([6, 2, 2])
    with col_status:
        if is_running:
            st.success(f"🟢 {_('检测到后台正在运行任务', 'Task running')} (PID: {st.session_state.running_pid})")
        else:
            st.info(f"⚪ {_('当前没有任务在后台运行', 'No tasks running')}")
    
    with col_kill:
        if is_running:
            if st.button("🛑 " + _("紧急制动", "Abort"), type="primary", **REPLAY_BUTTON_WIDTH):
                terminate_process(
                    st.session_state.running_pid,
                    st.session_state.running_process_create_time,
                )
                st.session_state.running_pid = None
                st.session_state.running_process_create_time = None
                st.rerun()

    with col_purge:
        if st.button(
            "🧨 " + _("净化僵尸进程", "Purge Zombies"),
            **REPLAY_BUTTON_WIDTH,
            help=_(
                "仅终止由本项目 WebUI 标记的后台任务及其子进程，不会终止其他 Python 程序或当前 WebUI。",
                "Only stop background processes owned by this project; unrelated Python tasks and this UI are preserved.",
            ),
        ):
            result = purge_managed_processes(
                PROJECT_ROOT,
                known_root_pid=st.session_state.running_pid,
                known_root_create_time=st.session_state.running_process_create_time,
            )
            if result["matched_pids"]:
                st.session_state.running_pid = None
                st.session_state.running_process_create_time = None
                st.session_state.auto_refresh = False
                st.success(
                    _(
                        f"已清理本项目托管进程: {result['matched_pids']}",
                        f"Purged project-owned processes: {result['matched_pids']}",
                    )
                )
            else:
                st.info(_("未发现本项目托管的残留进程。", "No project-owned zombie process was found."))
            if result["failed"]:
                st.warning(_(f"部分进程清理失败: {result['failed']}", f"Some processes could not be stopped: {result['failed']}"))
    st.divider()
    
    tab_train, tab_runtime, tab_runtime_config, tab_duel, tab_selfcheck, tab_imitation = st.tabs([
        _("🔥 发起训练 (Train)", "🔥 Start Training"), 
        _("📊 当前训练状态", "📊 Training Status"),
        _("⚖️ 动态采集配置", "⚖️ Live Collection Config"),
        _("🏟️ 发起竞技 (Duel)", "🏟️ Start Arena"),
        _("🛠️ 规则自检压测 (Self-Check)", "🛠️ Rules Self-Check"),
        _("🧑‍🏫 独立模仿学习", "🧑‍🏫 Independent Imitation")
    ])
    with tab_runtime:
        render_training_runtime()
    with tab_runtime_config:
        render_dynamic_collection_config()
    models = ["None"] + sorted(
        (
            path
            for path in glob.glob("./models/**/*.pth", recursive=True)
            if is_primary_model_filename(os.path.basename(path))
            and not os.path.islink(path)
        ),
        key=os.path.getmtime,
        reverse=True,
    )
    
    # --- 🔥 训练控制台 ---
    with tab_train:
        # 🌟 核心修复：将选择框移出表单！这样一选中就会立刻刷新网页！
        st.markdown("### 📂 " + _("存档加载器", "Checkpoint Loader"))
        t_resume = st.selectbox(
            _("选择恢复存档 (Resume)", "Resume Checkpoint"), models, key="training_local_checkpoint",
            help=_("选择一个之前训练好的 .pth 文件继续训练。如果选 None 则是从零开始。", "Select a checkpoint to resume training.")
        )
        
        is_resume = (t_resume != "None")
        pending = st.session_state.pop("config_preset_training_pending", None)
        if pending is not None:
            try:
                catalog = st.session_state.get("training_windbot_catalog", {})
                if pending["windbot_enabled"] and not catalog:
                    from integrations.windbot.training import training_catalog, suggest_training_split
                    report = {}
                    catalog = training_catalog(diagnostics=report)
                    st.session_state["training_windbot_catalog"] = catalog
                    st.session_state["training_windbot_defaults"] = suggest_training_split(catalog)
                    st.session_state["training_windbot_report"] = report
                updates = config_presets.training_updates(pending, t_resume, catalog)
                st.session_state.update(updates)
                st.session_state["applied_training_widget_keys"] = (*updates, "training_local_checkpoint")
                st.session_state.ui_cache.update({f"t_{k}": pending[k] for k in config_presets.TRAIN_CACHE})
                st.success(_("训练配置已应用，接续训练时架构由所选检查点决定", "Training settings applied. On resume, the checkpoint supplies the architecture."))
            except (ValueError, TypeError, OSError, RuntimeError, ImportError) as error:
                st.error(str(error))
        folder_identity_records = load_folder_model_identities(
            "./models",
            get_model_identity_signature("./models"),
        )
        saved_meta = load_model_metadata(t_resume) if is_resume else {}
        is_bc_initialization = is_resume and saved_meta.get('training_stage') == 'imitation'
        saved_lineage = saved_meta.get('training_lineage') or {}
        if is_bc_initialization:
            st.info(_("此BC模型将作为权重来源建立新PPO分支：保留PPO/BC累计计数，重建PPO优化器、更新步与采集步计数；原BC实验不修改。",
                      "This BC model initializes a new PPO branch: cumulative PPO/BC counts remain, PPO optimizer/update/rollout counters reset, and the BC experiment is preserved."))
        saved_cfg = saved_meta.get('net_config', {})
        resume_metadata_error = saved_meta.get('load_error') if is_resume else None
        resume_format_warning = saved_meta.get('format_warning') if is_resume else None
        resume_model_protocol_warning = (
            saved_meta.get('model_protocol_warning') if is_resume else None
        )

        if resume_metadata_error:
            st.error(_(
                f"无法读取检查点元数据: {resume_metadata_error}",
                f"Unable to read checkpoint metadata: {resume_metadata_error}",
            ))
        elif saved_meta.get('semantic_update'):
            st.info(_("语义库已更新，这个模型可继续使用和训练，已学习的模型权重予以保留",
                      "The semantic library has been updated. This model remains usable and can continue training with its learned weights retained"))
        elif resume_format_warning:
            st.warning(_(
                f"⚠️ {resume_format_warning}",
                f"⚠️ {resume_format_warning}",
            ))
        elif resume_model_protocol_warning:
            st.warning(_(
                f"⚠️ {resume_model_protocol_warning}",
                f"⚠️ {resume_model_protocol_warning}",
            ))
        if not resume_metadata_error and saved_meta.get('observation_update'):
            update = saved_meta['observation_update']
            revisions = f"{update['source_protocol_schema_revision']} → {update['runtime_protocol_schema_revision']}"
            st.info(_(f"观测修订 {revisions}，保留已学权重。额外特召与选卡的判断可能变化。请从新一轮采集开始，并在资源同步中枢更新旧 ONNX",
                      f"Observation revision {revisions} keeps learned weights. Extra Deck summons and selections may change. Start a fresh rollout and update older ONNX models in Resource Sync."))
        
        # 将读取到的配置安全转化为整数，防止格式报错
        default_d_model = int(saved_cfg.get('d_model', 256))
        default_n_heads = int(saved_cfg.get('n_heads', 4))
        default_n_layers = int(saved_cfg.get('n_layers', 2))

        # 只有按下这个按钮才提交训练
        # --- 模型架构参数区 ---
        with st.expander("🧠 " + _("模型架构参数 (Model Architecture)", "Model Architecture"), expanded=not is_resume):
            if is_resume:
                st.success(_("🔒 已选择恢复存档，架构参数已自动读取并锁定！", "Architecture locked to the selected checkpoint."))

            default_model_prefix = (
                saved_lineage.get('base_prefix', saved_meta.get('model_prefix')) if is_bc_initialization else saved_meta.get('model_prefix')
                if is_resume and saved_meta.get('model_prefix')
                else st.session_state.ui_cache['t_model_prefix']
            )
            t_model_prefix = st.text_input(
                _("模型前缀 (Model Prefix)", "Model Prefix"),
                value=default_model_prefix,
                disabled=is_resume,
                key=f"widget_t_model_prefix_{t_resume}",
                help=_(
                    "仅允许字母、数字、下划线和短横线，最长 64 字符。恢复训练时由检查点自动继承。",
                    "Letters, digits, underscores and hyphens only, up to 64 characters. Inherited on resume.",
                ),
            )
            if not is_resume:
                st.session_state.ui_cache['t_model_prefix'] = t_model_prefix

            identity_conflicts = []
            prefix_namespace_files = []
            if is_resume and not is_bc_initialization and saved_meta.get('model_id') and saved_meta.get('model_prefix'):
                identity_conflicts = [
                    record
                    for record in folder_identity_records
                    if record['model_prefix'].casefold()
                    == saved_meta['model_prefix'].casefold()
                    and record['model_id'] != saved_meta['model_id']
                ]
            elif not is_resume:
                try:
                    validate_model_prefix(t_model_prefix)
                    identity_conflicts = [
                        record
                        for record in folder_identity_records
                        if record['model_prefix'].casefold()
                        == t_model_prefix.casefold()
                    ]
                    prefix_namespace_files = find_model_prefix_namespace_files(
                        "./models",
                        t_model_prefix,
                    )
                except ValueError:
                    identity_conflicts = []

            if is_resume and saved_meta.get('model_id'):
                st.caption(_(
                    f"来源模型: {saved_meta.get('display_name', os.path.basename(t_resume))} | 来源UUID: {saved_meta['model_id']} | 累计PPO: {saved_lineage.get('ppo_iteration', saved_meta.get('iteration'))} | 累计BC: {saved_lineage.get('bc_epochs', 0)} | 模型协议: {saved_meta.get('model_protocol_version')}/{MODEL_PROTOCOL_VERSION}",
                    f"Source: {saved_meta.get('display_name', os.path.basename(t_resume))} | Source UUID: {saved_meta['model_id']} | PPO: {saved_lineage.get('ppo_iteration', saved_meta.get('iteration'))} | BC: {saved_lineage.get('bc_epochs', 0)} | Model protocol: {saved_meta.get('model_protocol_version')}/{MODEL_PROTOCOL_VERSION}",
                ))
            
            m1, m2, m3 = st.columns(3)
            with m1:
                t_d_model = st.number_input("d_model", key=f"arch_d_model_{t_resume}", value=default_d_model, step=64, disabled=is_resume,
                                            help=_("卡片向量的维度。越高越聪明，但计算越慢。必须能被 n_heads 整除。", "Feature dimension. Must be divisible by n_heads."))
            with m2:
                t_n_heads = st.number_input("n_heads", key=f"arch_n_heads_{t_resume}", value=default_n_heads, step=1, disabled=is_resume,
                                            help=_("注意力头数。AI同时观察局面的视角数量(例如有的头看手牌，有的头看墓地)。", "Num of attention heads."))
            with m3:
                t_n_layers = st.number_input("n_layers", key=f"arch_n_layers_{t_resume}", value=default_n_layers, step=1, disabled=is_resume,
                                                help=_("神经网络的思考深度。2层适合简单尝试，6层适合复杂的长线战术推演。", "Num of Transformer layers."))

        if identity_conflicts:
            conflict_ids = sorted({item['model_id'] for item in identity_conflicts})
            st.warning(_(
                f"目录中存在同前缀但不同 UUID 的模型: {conflict_ids}。训练加载会按 UUID 严格隔离。",
                f"The folder contains the same prefix under different UUIDs: {conflict_ids}. Loading is UUID-isolated.",
            ))
        elif prefix_namespace_files:
            st.warning(_(
                f"该前缀的规范文件名空间已被现有检查点占用: {prefix_namespace_files}",
                f"The canonical filename namespace is already occupied: {prefix_namespace_files}",
            ))

        st.markdown("---")
        
        # --- 训练超参数区 ---
        st.markdown("### ⚙️ " + _("训练环境配置", "Training Hyperparameters"))
        # 1. 常规配置区 (恢复三列布局，把 device 加回来)
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            iteration_mode = st.radio(
                _("轮次计算方式", "Iteration Mode"),
                ["target", "additional"], key="training_iteration_mode",
                format_func=lambda mode: _("训练至指定轮次", "Train to iteration") if mode == "target" else _("追加训练轮数", "Additional iterations"),
                horizontal=True,
                help=_("两种方式互斥，不再自动追加 1000 轮。", "The modes are exclusive; no implicit 1000-iteration extension."),
            )
            t_steps = st.number_input(_("轮次数值", "Iteration Value"),
                                    value=st.session_state.ui_cache['t_steps'], step=100,
                                    key="widget_t_steps", on_change=cache_val, args=('t_steps',),
                                    help=_("根据上方模式解释为绝对停止轮次或追加轮数。", "Interpreted as an absolute target or additional count."))
            t_workers = st.number_input(_("进程数 (CPU Workers)", "CPU Workers"), 
                                        value=st.session_state.ui_cache['t_workers'], min_value=1, 
                                        key="widget_t_workers", on_change=cache_val, args=('t_workers',),
                                        help=_("同时运行的采集进程数。云机请参考实际运行配置里的可用 CPU，给中央推理留出余量。增加进程后若每秒实收样本反而减少，请调低此数值", "Parallel rollout processes. Check the available CPU budget in the runtime panel and leave room for central inference. Lower this number if more workers reduce collected samples per second."))
        with col_r2:
            t_batch = st.number_input(_("总经验池 (Batch Size)", "Batch Size"), 
                                    value=st.session_state.ui_cache['t_batch'], step=512, 
                                    key="widget_t_batch", on_change=cache_val, args=('t_batch',),
                                    help=_("每次网络更新前收集的总步数。越大越稳定，但内存需求大。", "Total steps before updating policy."))
            t_timeout = st.number_input(_("超时强杀 (Timeout/s)", "Collection Timeout"), 
                                        value=st.session_state.ui_cache['t_timeout'], step=10, 
                                        key="widget_t_timeout", on_change=cache_val, args=('t_timeout',),
                                        help=_("最后一个 Worker 进程发起后统一计时（秒），包含环境初始化的剩余时间和 30 秒收尾。先就绪的 Worker 可提前采集。实收低于目标的 60% 或不足一个完整小批次时停止训练。经常欠额可调高此值或减小总经验池。", "The budget starts once the last worker process is launched. It includes any remaining initialization and 30 seconds to finish and save. Earlier workers can collect immediately. Training stops below 60% of the target or one full minibatch. For frequent shortfalls, increase this limit or reduce the rollout target."))
        with col_r3:
            t_mini = st.number_input(_("切片大小 (Mini Batch)", "Mini Batch"),
                                    value=st.session_state.ui_cache['t_mini'], step=64,
                                    key="widget_t_mini", on_change=cache_val, args=('t_mini',),
                                    help=_("PPO 梯度下降时每次送入所选训练设备的数据量。", "Data slice size for updates on the selected training device."))
            training_devices = ["auto", "cpu", "cuda"]
            cached_device = st.session_state.ui_cache['t_device']
            device_index = (
                training_devices.index(cached_device)
                if cached_device in training_devices
                else 0
            )
            t_device = st.selectbox(_("训练设备", "Training Device"), training_devices,
                                    index=device_index, key="widget_t_device", on_change=cache_val, args=('t_device',),
                                    help=_("auto 自动使用可用 CUDA，否则仅用 CPU；所有 Worker 始终使用 CPU。", "Auto uses CUDA when available; all workers always stay on CPU."))

        # 高级超参数区 (完整找回 t_gae 和 t_clip)
        with st.expander(_("🛠️ 深度学习核心超参数", "Advanced Hyperparameters")):
            hc1, hc2, hc3 = st.columns(3)
            with hc1:
                t_gamma = st.number_input(_("折扣因子 (Gamma)", "Gamma"), 
                                            value=float(st.session_state.ui_cache['t_gamma']), format="%.3f", step=0.001, 
                                            key="widget_t_gamma", on_change=cache_val, args=('t_gamma',),
                                            help=_("目光远视程度。推荐 0.998 以应对长盘对局。", "Discount factor for future rewards."))
                t_clip = st.number_input(_("截断阈值 (Clip)", "PPO Clip"), 
                                            value=float(st.session_state.ui_cache['t_clip']), format="%.2f", step=0.05, 
                                            key="widget_t_clip", on_change=cache_val, args=('t_clip',),
                                            help=_("限制单次更新的策略变动幅度，防止学‘飘’了。", "PPO policy clipping epsilon."))
            with hc2:
                t_lr = st.number_input(_("学习率 (LR)", "Learning Rate"), 
                                        value=float(st.session_state.ui_cache['t_lr']), format="%.5f", step=0.00001, 
                                        key="widget_t_lr", on_change=cache_val, args=('t_lr',),
                                        help=_("大脑神经元重塑速度。太大会导致训练震荡。", "Adam optimizer learning rate."))
                t_entropy = st.number_input(_("探索系数 (Entropy)", "Entropy Coef"), 
                                            value=float(st.session_state.ui_cache['t_entropy']), format="%.3f", step=0.005, 
                                            key="widget_t_entropy", on_change=cache_val, args=('t_entropy',),
                                            help=_("鼓励 AI 尝试新操作；训练期间保持所设定的系数。", "Encourages exploration and remains at the configured value during training."))
            with hc3:
                t_gae = st.number_input(
                    _("GAE Lambda", "GAE Lambda"),
                    value=float(st.session_state.ui_cache['t_gae']),
                    min_value=0.0, max_value=1.0, format="%.3f", step=0.001,
                    key="widget_t_gae", on_change=cache_val, args=('t_gae',),
                    help=_(
                        f"新训和接续默认 {DEFAULT_GAE_LAMBDA:.3f}，按本栏数值启动。数值越高，终局胜负对早期选择的直接影响越强，"
                        "也更容易受后续随机操作影响。沿用旧设置可填 0.980，长局对照可试 0.995。",
                        f"New and resumed runs default to {DEFAULT_GAE_LAMBDA:.3f} and use the value shown here. "
                        "Higher values give early choices more direct feedback from the outcome, with more noise "
                        "from later actions. Use 0.980 for the previous setting or try 0.995 for long duels.",
                    ),
                )
                t_ppo_epochs = st.number_input(
                    _("PPO 更新上限 (Epochs)", "PPO Epoch Limit"),
                    value=int(st.session_state.ui_cache['t_ppo_epochs']),
                    min_value=1, max_value=4, step=1,
                    key="widget_t_ppo_epochs", on_change=cache_val,
                    args=('t_ppo_epochs',),
                    help=_("每批经验最多重复更新 4 次，达到目标 KL 时可提前停止。", "At most four passes per rollout; target KL can stop updates earlier."),
                )
                t_target_kl = st.number_input(
                    _("目标 KL (0 关闭)", "Target KL (0 disables)"),
                    value=float(st.session_state.ui_cache['t_target_kl']),
                    min_value=0.0, step=0.005, format="%.3f",
                    key="widget_t_target_kl", on_change=cache_val,
                    args=('t_target_kl',),
                    help=_("默认 0.02，停止线为目标的 1.5 倍。越线后跳过触发小批和本轮剩余更新，下轮照常采集。设为 0 关闭有限值门槛。", "The stop threshold is 1.5 times the target (default 0.02). Stopping skips this batch and the remaining updates for this rollout. The next rollout proceeds normally. Set to 0 to disable the threshold."),
                )
        
            kl_first_pass = st.checkbox(
                _("首遍用全候选 KL 确认提前停止", "Check all candidates before stopping the first PPO pass"),
                key="training_kl_first_pass", value=False, disabled=t_target_kl <= 0,
                help=_("适合首遍经常没跑完的训练。开启后，完整分布越过停止线会直接停。只有采样值越线时，还需本批或最近三批的完整 KL 均值超过目标才停。每 65536 步多保存约 30 MiB 临时分数。关闭或进入第二遍后只看采样 KL。",
                       "Useful when the first pass often stops early. Full KL above the stop threshold stops immediately. A sampled spike alone needs full KL above target in this batch or on average over the last three batches. Adds about 30 MiB of temporary scores per 65,536 steps. Later passes and the default mode use sampled KL."),
            )
            style_modes = {
                'inherit': _('沿用检查点开关（新模型默认开启）', 'Inherit checkpoint setting (on for new models)'),
                'enable': _('使用预测并抽取真值对照局', 'Use predictions and sample oracle games'),
                'disable': _('仅训练预测头，关闭对手调制和真值局', 'Train predictor only, disable conditioning and oracle games'),
            }
            style_mode = st.selectbox(_('对手开局风格调制', 'Opponent opening style conditioning'), list(style_modes),
                format_func=style_modes.get, key='training_opponent_style_film',
                help=_('开启后每局抽一次。85% 使用本席可见卡片预测，10% 关闭双方构筑对学习席的分层 FiLM，仍保留共享状态和规划输入，5% 给学习席真实对手开局风格并单列胜率。三组都训练。对手系数固定为 0.25，预测头未训练或没有可见证据时跳过预测调制。关闭可用于比较完全不使用对手风格的策略。',
                       'Each game draws one group. 85% use visible-card predictions. 10% disable layered deck FiLM on the learning seat but retain shared state and planning inputs. 5% give that seat the true opposing opening style and report wins separately. All train. The coefficient is 0.25. Predictions need a trained head and visible evidence. Disable to train without any opponent conditioning.'))

        # --- 高级开关 ---
        st.write(_("⚡ 高级开关", "⚡ Advanced Toggles"))
        st.caption(_(
            "中央批量推理服务固定启用；采集 Worker 固定使用 CPU。",
            "Central batched inference is always enabled; collection workers always use CPU.",
        ))
        c_nocomp = st.checkbox(_("禁用模型编译 (--no_compile)", "Disable Torch Compile"), key="training_no_compile", value=True,
                                help=_("Windows 系统下 PyTorch 2.0+ 的 compile 极易报错，勾选此项牺牲 5% 速度换取绝对稳定。", "Disable torch.compile for Windows compatibility."))
        c_onnx = st.checkbox(_("同时导出 ONNX 静态模型 (--use_onnx)", "Export ONNX Model (--use_onnx)"), key="training_export_onnx", value=True,
                             help=_("保存检查点时同步导出ONNX，主训练的历史对手优先使用CPU ONNX推理。材料、多选等操作会自动复用两次评分间未变化的局面计算；当前模型与自对局仍使用中央推理。导出会增加保存耗时与磁盘占用。",
                                   "Export ONNX when saving checkpoints and prefer CPU ONNX for historical training opponents. Material and multi-selection prompts automatically reuse unchanged state computation between their two scoring passes. Current-policy and self-play inference remain centralized. Export adds save time and disk usage."))
        c_protocol_audit = st.checkbox(
            _("V3 观测审计 (--protocol-audit)", "V3 Observation Audit (--protocol-audit)"), key="training_protocol_audit",
            value=False,
            help=_(
                "仅用于协议排查：按 Worker 统计 Core 消息和效果槽映射。默认关闭，不影响模型输入或训练结果。",
                "Diagnostic only: records Core messages and effect-slot mappings per worker. Disabled by default and never changes model inputs or training results.",
            ),
        )
        c_inference_profile = st.checkbox(
            _("中央推理分段诊断（默认关闭）", "Central Inference Timing (off by default)"), value=False, key='training_inference_profile',
            help=_("采集速度慢时开启，查看时间主要花在等待、数据传输还是模型计算上。报告在“存储与日志仓库 → 运行诊断”查看。诊断本身会增加少量耗时，正常训练时保持关闭即可",
                   "Enable when rollout collection is slow to see whether time is spent waiting, transferring data, or running the model. View reports under Storage & Logs → Runtime Diagnostics. Timing adds some overhead; leave it off for normal training"))
        t_inference_profile_batches = st.number_input(
            _("每轮开头详细计时的微批数", "Initial Microbatches for Detailed Timing"), min_value=1, max_value=10000, value=200,
            disabled=not c_inference_profile, key='training_inference_profile_batches',
            help=_("默认详细测量每轮前 200 批，包含模型预热。想看稳定期和收尾速度，直接查看同一报告的整轮抽样和 Worker 耗时即可。调大数值会增加计时开销，不改变训练批量或采集步数",
                   "Detailed timing covers the first 200 batches by default, including warm-up. For mid-iteration and tail performance, check the same report for timing samples and worker costs. Higher limits add overhead without changing training batches or rollout steps"))
        t_inference_transport = st.selectbox(_("中央推理数据传输方式", "Central Inference Data Transfer"), ['packed', 'fields'],
            key='training_inference_transport',
            format_func=lambda value: _("批量传输（推荐）", "Batched Transfer (recommended)") if value == 'packed' else _("逐字段传输（原方式）", "Per-field Transfer (original)"),
            help=_("批量传输：把观测数据集中复制，减少小块传输的次数，适合正常训练；CPU和CUDA均可使用。\n\n逐字段传输：沿用原来的逐项复制方式，适合比较传输性能，或排查批量方式下的运行问题。\n\n两者使用相同的观测信息和数值精度，一般保留推荐项即可",
                   "Batched transfer: copies observation data in larger groups to reduce small-copy overhead. Recommended for normal training on both CPU and CUDA.\n\nPer-field transfer: uses the original field-by-field copies. Select it to compare transfer performance or investigate problems with batched transfer.\n\nBoth use the same observation information and numeric precision. Keep the recommended option for routine use"))
        c_inference_cuda_graph = st.checkbox(
            _("CUDA 图加速中央推理", "Accelerate Central Inference with CUDA Graphs"),
            value=True, key='training_inference_cuda_graph',
            help=_("适合使用 NVIDIA 显卡、中央推理耗时较高的训练。每轮采集按实际批量自动预热并复用 GPU 前向；采集时增加显存占用，PPO 更新前自动释放图缓存，为训练预留显存，下一轮重新构建。无需开启模型编译，观测、网络与采样方式不变。CPU 或捕获失败时使用常规前向，可配合上方分段诊断比较耗时",
                   "For NVIDIA GPU training with slow central inference. Automatically warms up and replays exact-batch forward passes within each collection round. Collection uses extra GPU memory; graphs are released before PPO and rebuilt next round. Does not require Torch Compile and preserves observations, the network and sampling. CPU or capture failure uses normal forward. Use stage timing above to compare performance"))
        
        windbot_training_options = None
        with st.expander(_("🤖 WindBot 主训练对手（可选）", "🤖 WindBot Training Opponents (optional)")):
            t_windbot_enabled = st.checkbox(_("启用 WindBot 对手", "Enable WindBot Opponents"),
                key='training_windbot_enabled', value=False,
                help=_("只学习模型自己的动作，机器人只作为环境对手。未开启时不加载此模块；恢复模型也需显式勾选，不自动启用模仿或真人学习",
                       "Only the model's actions train PPO. Disabled mode never loads this optional module. Resume requires explicit opt-in; no imitation or human learning starts"))
            if t_windbot_enabled:
                st.caption(_("默认镜像构筑；上游层级是脚本分类，不代表实测强度。按层级保留执行器只隔离WindBot训练对手，不保证主模型未在其他池见过该构筑",
                             "Mirror builds by default. Upstream levels are script labels, not measured strength. Held-out executors never train as WindBot opponents; other pools may still contain those builds"))
                wb_rescanned = False
                wb_was_empty = not st.session_state.get('training_windbot_catalog')
                if st.button(_("读取 / 刷新兼容执行器", "Read / Refresh Compatible Executors"), key='training_windbot_refresh') or 'training_windbot_catalog' not in st.session_state:
                    wb_rescanned = True
                    try:
                        from integrations.windbot.training import training_catalog, suggest_training_split
                        wb_report = {}
                        wb_catalog = training_catalog(diagnostics=wb_report)
                        wb_train, wb_holdouts = suggest_training_split(wb_catalog)
                        st.session_state['training_windbot_catalog'] = wb_catalog
                        st.session_state['training_windbot_defaults'] = (wb_train, wb_holdouts)
                        st.session_state['training_windbot_report'] = wb_report
                    except Exception as error:
                        st.session_state['training_windbot_catalog'] = {}
                        st.session_state['training_windbot_defaults'] = ([], [])
                        st.session_state['training_windbot_report'] = {'error': str(error)}
                        st.error(_(f'WindBot执行器读取失败: {error}', f'WindBot catalog failed: {error}'))
                wb_catalog = st.session_state.get('training_windbot_catalog', {})
                wb_train, wb_holdouts = st.session_state.get('training_windbot_defaults', ([], []))
                wb_saved = saved_meta.get('windbot_training') or {}
                default_train = [entry['executor'] for entry in wb_saved.get('training', [])] or wb_train
                default_holdouts = [entry['executor'] for entry in wb_saved.get('holdouts', [])] if wb_saved else wb_holdouts
                wb_options = sorted(wb_catalog)
                wb_format = lambda name: f"{name} | {wb_catalog[name]['level']}"
                wb_train_key = f'training_windbot_train_{t_resume}'
                wb_holdout_key = f'training_windbot_holdouts_{t_resume}'
                # 空目录恢复后补回默认选项，正常刷新保留用户选择并剔除已失效执行器
                for key, defaults in ((wb_train_key, default_train), (wb_holdout_key, default_holdouts)):
                    wb_selection_initialized = key not in st.session_state or (wb_rescanned and wb_was_empty and wb_options)
                    if wb_selection_initialized:
                        st.session_state[key] = [name for name in defaults if name in wb_catalog]
                    elif wb_rescanned:
                        st.session_state[key] = [name for name in st.session_state[key] if name in wb_catalog]
                    if wb_selection_initialized or wb_rescanned or key + '_previous' not in st.session_state:
                        st.session_state[key + '_previous'] = list(st.session_state[key])
                def synchronize_windbot_pools(changed_key, other_key):
                    from integrations.windbot.training import synchronize_training_split
                    selected, other = synchronize_training_split(
                        st.session_state.get('training_windbot_catalog', {}),
                        st.session_state[changed_key], st.session_state.get(changed_key + '_previous', []),
                        st.session_state.get(other_key, []))
                    st.session_state[changed_key] = selected
                    st.session_state[other_key] = other
                    st.session_state[changed_key + '_previous'] = selected
                    st.session_state[other_key + '_previous'] = other
                st.caption(_(f"兼容执行器: {len(wb_options)} 个", f"Compatible executors: {len(wb_options)}"))
                if not wb_options:
                    st.warning(_("未找到兼容构筑，请查看扫描结果中的卡库、词表与缺卡原因；修复后点击刷新",
                                 "No compatible builds found. Check the scan report for database, vocabulary and missing-card issues, then refresh"))
                wb_report = st.session_state.get('training_windbot_report', {})
                with st.expander(_("扫描结果与跳过的构筑", "Scan Report and Skipped Builds")):
                    st.json(wb_report)
                wb_selected = st.multiselect(_("训练执行器", "Training Executors"), wb_options,
                    format_func=wb_format,
                    key=wb_train_key,
                    on_change=synchronize_windbot_pools, args=(wb_train_key, wb_holdout_key),
                    help=_("移除后立即转入留出，加入时从留出移除；同构筑别名一起移动。每局等概率抽取训练执行器，缺卡或词表不兼容的构筑不列入选项",
                           "Removing moves to holdouts; adding removes from holdouts. Identical-build aliases move together. Training executors are sampled uniformly per game; incompatible builds are excluded"))
                wb_reserved = st.multiselect(_("留出评测执行器", "Held-out Evaluation Executors"), wb_options,
                    format_func=wb_format,
                    key=wb_holdout_key,
                    on_change=synchronize_windbot_pools, args=(wb_holdout_key, wb_train_key),
                    help=_("不会作为WindBot训练对手，移除后立即转入训练，加入时从训练移除；同构筑别名一起移动。留出执行器可在独立评测页手动选择，不会自动评测",
                           "Excluded from training; removing moves to training and adding removes from training. Identical-build aliases move together. Evaluation still requires an explicit launch"))
                wb_unassigned = len(set(wb_options) - set(wb_selected) - set(wb_reserved))
                st.caption(_(f"两侧名单即时联动；尚未分组 {wb_unassigned} 个（默认未选的未完成/测试执行器可手动加入）",
                             f"Both lists update together; {wb_unassigned} unassigned (unfinished/test executors can be added manually)"))
                wb_modes = ['mirror', 'training-pool', 'mixed']
                wb_mode_labels = {'mirror': _("镜像WindBot固定构筑", "Mirror WindBot Build"),
                    'training-pool': _("常规训练卡组池", "Regular Training Deck Pool"),
                    'mixed': _("按概率混合镜像与常规池", "Mix Mirror and Training Pool")}
                wb_saved_mode = wb_saved.get('deck_mode', 'mirror')
                wb_mode = st.selectbox(_("模型侧卡组选法", "Model-side Deck Selection"), wb_modes,
                    index=wb_modes.index(wb_saved_mode) if wb_saved_mode in wb_modes else 0,
                    format_func=wb_mode_labels.get,
                    key=f'training_windbot_mode_{t_resume}',
                    help=_("只改变WindBot场次的模型卡组。镜像适合同构筑练习；常规池练习不同构筑对抗，沿用当前启用范围和权重；混合在每局开始时按下方概率二选一。WindBot始终使用执行器固定构筑，Side不进入模型观测，不改变联盟对手比例",
                           "Affects only the model's deck in WindBot games. Mirror practices the same build; regular pool practices different builds using enabled training ranges and weights. Mixed mode chooses per game with the probability below. WindBot keeps its fixed build. Side Deck is not observed; league opponent probabilities stay unchanged"))
                wb_mirror_probability = None
                wb_mirror_cache_key = f'training_windbot_mirror_percent_saved_{t_resume}'
                if wb_mirror_cache_key not in st.session_state:
                    st.session_state[wb_mirror_cache_key] = (round(100 * wb_saved.get('mirror_probability', 0.5))
                        if wb_saved_mode == 'mixed' else 50)
                if wb_mode == 'mixed':
                    wb_mirror_percent = st.slider(_("WindBot场次镜像构筑概率 (%)", "Mirror Probability in WindBot Games (%)"),
                        min_value=0, max_value=100,
                        value=st.session_state[wb_mirror_cache_key],
                        step=1, key=f'training_windbot_mirror_percent_{t_resume}',
                        help=_("每局独立抽取，100%仅镜像，0%仅常规池，其余比例两者共存。概率按开局次数计算，长短局和异常跳过会使有效局数、样本步数占比不同；常规池不可用时不会自动换成镜像",
                               "Drawn independently per game: 100% mirror, 0% regular pool, intermediate values mix both. This is a start probability, not a quota for completed games or sample steps. Game length and skipped failures affect observed shares. An unavailable regular pool never silently switches to mirror"))
                    st.session_state[wb_mirror_cache_key] = wb_mirror_percent
                    wb_mirror_probability = wb_mirror_percent / 100
                    st.caption(_(f"仅WindBot场次：镜像 {wb_mirror_percent}% / 常规训练池 {100 - wb_mirror_percent}%；不影响下方联盟配比",
                                 f"WindBot games only: {wb_mirror_percent}% mirror / {100 - wb_mirror_percent}% training pool; league probabilities below are separate"))
                wb_runtime = st.text_input(_("WindBot程序路径（空为默认）", "WindBot Executable (blank for default)"),
                    value='', key='training_windbot_runtime',
                    help=_("留空自动选取当前平台运行文件；Windows直接启动，Linux自动使用Mono与系统SQLite。依赖缺失时提示，不自动安装或换成RuleBot",
                           "Blank selects the current platform runtime automatically: direct on Windows, Mono/system SQLite on Linux. Missing dependencies are reported without installation or RuleBot substitution"))
                st.caption(_("Windows/Linux启动方式自动适配，无需选择平台；基础比例在下方联盟配比中显示和调整",
                             "Windows/Linux startup adapts automatically. View or customize the base probabilities below"))
                windbot_training_options = {'executors': wb_selected, 'holdouts': wb_reserved,
                    'deck_mode': wb_mode, 'mirror_probability': wb_mirror_probability, 'runtime': wb_runtime.strip() or None}

        from training_validation import resolve_league_weights
        c_sample_quota = st.checkbox(_("按有效样本配额调度", "Allocate by valid sample quotas"),
            value=True, key='training_sample_quota',
            help=_("适合不同对手采集速度差异较大时使用。勾选后，联盟比例作为有效样本目标。Worker 在局间领取任务，按剩余样本和实测速度安排，耗时较长的来源会适当提前。整局保留，实际比例可能有偏差。不勾选时按概率为每个 Worker 抽取对手。运行中可在动态采集配置切换",
                   "Useful when opponents have different collection speeds. Proportions become target sample shares. Workers take new assignments between games based on remaining samples and measured speed. Sources with longer games get a head start. Complete games are retained, so shares can over/undershoot. Unchecked keeps fixed worker draws. Switch during a run in Live Collection Config"))
        with st.expander(_("⚖️ 联盟对手配比（可选高级设置）", "⚖️ League Opponent Mix (optional)")):
            league_custom = st.checkbox(_("自定义联盟配比", "Customize League Mix"),
                value=False, key=f'league_custom_{t_resume}',
                help=_("默认关闭：原联盟为15% RuleBot/25%历史/60%自对局；启用WindBot后由它接替基础RuleBot的15%。勾选后可逐项调整，总和必须为100%",
                       "Defaults: 15% RuleBot, 25% history, 60% self-play. WindBot replaces the base RuleBot 15% when enabled. Customize all four probabilities with a 100% total"))
            league_defaults = resolve_league_weights(windbot_enabled=t_windbot_enabled)
            if league_custom and saved_meta.get('league_weights'):
                saved_weights = saved_meta['league_weights']
                if t_windbot_enabled or not saved_weights.get('windbot', 0):
                    league_defaults = dict(saved_weights)
            league_values = {}
            for column, name, label in zip(st.columns(4), ('rule', 'windbot', 'hist', 'self'),
                    ('RuleBot', 'WindBot', _("历史模型", "Historical Models"), _("自对局", "Self-play"))):
                with column:
                    league_values[name] = float(st.number_input(f'{label} (%)', min_value=0.0, max_value=100.0,
                        value=round(league_defaults[name] * 100, 8), step=1.0, format='%.2f',
                        key=f'league_{name}_{t_resume}_{t_windbot_enabled}_{league_custom}',
                        disabled=not league_custom or (name == 'windbot' and not t_windbot_enabled),
                        help=_("配额模式表示目标有效样本比例，普通模式表示Worker抽选概率；四项合计100%，不隐式归一化",
                               "Quota mode targets valid sample shares; ordinary mode draws worker opponents. Total must be 100%; no implicit normalization"))) / 100.0
            st.caption(_(f"基础分配合计: {sum(league_values.values()):.2%}。额外RuleBot补局独立保留；只有100% WindBot时不补。历史池为空时，其份额回落到自对局",
                         f"Total base probability: {sum(league_values.values()):.2%}. Extra RuleBot coverage is retained except at 100% WindBot. Empty history falls back to self-play"))
            if abs(sum(league_values.values()) - 1) > 1e-8:
                st.error(_("四类对手的基础比例必须合计100%", "The four base probabilities must total 100%"))

        config_presets.render_controls(st, _, "training", lambda: config_presets.training_snapshot(st.session_state, t_resume))

        if st.button("🔥 " + _("在后台启动训练", "Start Training Process"), **REPLAY_BUTTON_WIDTH):
            if is_running:
                st.error(_("⚠️ 请先终止当前任务！", "⚠️ Stop current task first!"))
            else:
                launch_error = None
                try:
                    validate_training_config(
                        {
                            'd_model': int(t_d_model),
                            'n_heads': int(t_n_heads),
                            'n_layers': int(t_n_layers),
                            'vocab_size': 20000,
                        },
                        update_timesteps=int(t_batch),
                        mini_batch_size=int(t_mini),
                        num_workers=int(t_workers),
                        training_device=t_device,
                        worker_timeout=float(t_timeout),
                        gamma=float(t_gamma), learning_rate=float(t_lr),
                        entropy=float(t_entropy), gae_lambda=float(t_gae),
                        clip_eps=float(t_clip), ppo_epochs=int(t_ppo_epochs),
                        target_kl=float(t_target_kl),
                    )
                    if t_device == "cuda" and not torch.cuda.is_available():
                        raise RuntimeError("当前 PyTorch 环境无法使用 CUDA，请选择 auto 或 cpu")
                    validate_model_prefix(t_model_prefix)
                    resolve_league_weights(league_values, windbot_enabled=t_windbot_enabled)
                    if windbot_training_options is not None and league_values['windbot'] > 0:
                        if not windbot_training_options['executors']:
                            raise ValueError('WindBot训练执行器名单不能为空')
                        if set(windbot_training_options['executors']) & set(windbot_training_options['holdouts']):
                            raise ValueError('WindBot训练与留出执行器名单不能重叠')
                    if is_resume:
                        if resume_metadata_error:
                            raise ValueError(resume_metadata_error)
                        if resume_format_warning:
                            raise ValueError(resume_format_warning)
                        if resume_model_protocol_warning:
                            raise ValueError(resume_model_protocol_warning)
                        if not saved_meta.get('model_id'):
                            raise ValueError("检查点缺少自动生成的 model_id")
                    elif identity_conflicts or prefix_namespace_files:
                        raise PermissionError(
                            "新模型前缀已被现有 UUID 使用，请更换模型前缀"
                        )
                    current_iteration = (int(saved_lineage['ppo_iteration']) if is_bc_initialization else
                                         int(saved_meta.get('iteration', 0)) if is_resume else 0)
                    if iteration_mode == "target":
                        resolve_training_target(
                            current_iteration,
                            target_iteration=int(t_steps),
                        )
                    else:
                        resolve_training_target(
                            current_iteration,
                            additional_iterations=int(t_steps),
                        )
                except (ValueError, PermissionError, RuntimeError) as error:
                    launch_error = str(error)

                if launch_error:
                    st.error(_(
                        f"训练参数校验失败: {launch_error}",
                        f"Training validation failed: {launch_error}",
                    ))
                    st.stop()

                iteration_flag = (
                    "--target-iteration"
                    if iteration_mode == "target"
                    else "--additional-iterations"
                )
                cmd = [
                    sys.executable, "main.py", "train",
                    iteration_flag, str(t_steps),
                    "--model-prefix", str(t_model_prefix),
                    "--batch_size", str(t_batch),
                    "--mini_batch", str(t_mini),
                    "--workers", str(t_workers),
                    "--device", str(t_device),
                    "--d_model", str(int(t_d_model)),                # 🌟 补回
                    "--n_heads", str(int(t_n_heads)),                # 🌟 补回
                    "--n_layers", str(int(t_n_layers)),              # 🌟 补回
                    "--timeout", str(t_timeout),
                    "--gamma", str(t_gamma),
                    "--lr", str(t_lr),
                    "--entropy", str(t_entropy),
                    "--gae_lambda", str(t_gae),
                    "--clip_eps", str(t_clip),
                    "--ppo-epochs", str(t_ppo_epochs),
                    "--target-kl", str(t_target_kl),
                ]
                if kl_first_pass and t_target_kl > 0:
                    cmd.append("--kl-first-pass")
                if t_resume != "None":
                    cmd.extend(['--init-from' if is_bc_initialization else '--resume', t_resume])
                    if not is_bc_initialization:
                        cmd.extend(['--dir', os.path.dirname(os.path.abspath(t_resume))])
                if c_nocomp: cmd.append("--no_compile")
                if style_mode != 'inherit':
                    cmd.append('--opponent-style-film' if style_mode == 'enable' else '--no-opponent-style-film')
                if c_onnx: cmd.append("--use_onnx")
                if c_protocol_audit: cmd.append("--protocol-audit")
                if c_inference_profile: cmd.extend(["--inference-profile-batches", str(t_inference_profile_batches)])
                cmd.extend(['--inference-transport', t_inference_transport])
                if c_inference_cuda_graph: cmd.append('--inference-cuda-graph')
                cmd.extend(['--collection-allocation', 'sample_quota' if c_sample_quota else 'worker_probability'])
                cmd.extend(['--league-weights', *(str(league_values[name]) for name in ('rule', 'windbot', 'hist', 'self'))])
                if windbot_training_options is not None:
                    cmd.extend(['--windbot', '--windbot-deck-mode', windbot_training_options['deck_mode']])
                    if windbot_training_options['mirror_probability'] is not None:
                        cmd.extend(['--windbot-mirror-probability', str(windbot_training_options['mirror_probability'])])
                    for name in windbot_training_options['executors']:
                        cmd.extend(['--windbot-executor', name])
                    for name in windbot_training_options['holdouts']:
                        cmd.extend(['--windbot-holdout', name])
                    if windbot_training_options['runtime']:
                        cmd.extend(['--windbot-runtime', windbot_training_options['runtime']])
                p = launch_managed_task(cmd)
                st.success(_(f"指令已发送 (PID: {p.pid})！", f"Dispatched (PID: {p.pid})!"))
                time.sleep(0.5)
                st.rerun()

    # --- 🏟️ 竞技场表单 ---
    with tab_duel:
        pending = st.session_state.pop("config_preset_arena_pending", None)
        if pending is not None:
            try:
                updates = config_presets.arena_updates(pending, load_arena_deck_catalog("./decks"))
                st.session_state.update(updates)
                st.session_state["applied_arena_widget_keys"] = (*updates, "arena_model_p0", "arena_model_p1", "arena_benchmark_plan")
                st.success(_("竞技配置已应用", "Arena settings applied"))
            except (ValueError, TypeError, OSError) as error:
                st.error(str(error))
        st.markdown("### ⚔️ " + _("发起模型对决", "Initiate Model Duel"))
        
        # 同样把竞技场的出战模型拉到表单外面
        c_p0, c_p1 = st.columns(2)
        with c_p0:
            d_p0 = st.selectbox(_("出战模型 (P0)", "Select P0 Model"), models, index=1 if len(models)>1 else 0, key="arena_model_p0")
        with c_p1:
            d_p1 = st.selectbox(_("守擂模型/规则 (P1)", "Select P1 Model/RuleBot"), models, index=0, key="arena_model_p1", help=_("如果选 None，对手就是内置的规则脚本 (RuleBot)。", "Opponent. None means RuleBot."))

        d_arena_mode = st.radio(
            _("竞技方式", "Arena mode"),
            ["normal", "benchmark"],
            format_func=lambda value: _(
                "普通竞技（每局随机抽取）" if value == "normal" else "竞技场基准（固定赛程并交替座位）",
                "Normal arena (random per game)" if value == "normal" else "Arena benchmark (fixed schedule, alternating seats)",
            ),
            horizontal=True,
            key="arena_mode",
        )

        benchmark_plan_mode = "new"
        selected_benchmark_plan = None
        benchmark_plans = []
        if d_arena_mode == "benchmark":
            benchmark_plans = sorted(
                (
                    path
                    for path in glob.glob("./arena_benchmarks/plans/*.json")
                    if os.path.isfile(path) and not os.path.islink(path)
                ),
                key=os.path.getmtime,
                reverse=True,
            )
            benchmark_plan_mode = st.radio(
                _("基准赛程", "Benchmark schedule"),
                ["new", "reuse"],
                format_func=lambda value: _(
                    "按当前设置新建固定赛程" if value == "new" else "复用已有固定赛程",
                    "Create from current settings" if value == "new" else "Reuse an existing schedule",
                ),
                horizontal=True,
                key="arena_benchmark_plan_mode",
            )
            if benchmark_plan_mode == "reuse":
                selected_benchmark_plan = st.selectbox(
                    _("选择既有基准计划", "Existing benchmark plan"),
                    benchmark_plans,
                    format_func=lambda path: os.path.basename(path),
                    key="arena_benchmark_plan",
                )
                st.caption(_(
                    "复用计划时，局数、双方卡组、决斗种子和换边顺序均以计划文件为准。",
                    "When reusing a plan, game count, both decks, duel seeds, and seat order come from that plan.",
                ))

        d_p0_source = None
        d_p1_source = None
        arena_sources_available = True
        if d_arena_mode == "normal" or benchmark_plan_mode == "new":
            arena_catalog = load_arena_deck_catalog("./decks")
            if not arena_catalog.get("physical_pools"):
                arena_sources_available = False
                st.error(_(
                    "./decks 中没有可用的普通 .ydk 卡组。",
                    "No usable regular .ydk deck was found under ./decks.",
                ))
            deck_col0, deck_col1 = st.columns(2)
            with deck_col0:
                d_p0_source = render_arena_deck_source(
                    "P0",
                    arena_catalog,
                    allow_follow=False,
                )
            with deck_col1:
                d_p1_source = render_arena_deck_source(
                    "P1",
                    arena_catalog,
                    allow_follow=True,
                )
            st.caption(_(
                "“相同区间”跟随 P0 本局最终抽中的物理池或虚拟池并独立抽卡组；“相同卡组”复制 P0 本局的确切卡组。",
                "Same range follows P0's resolved physical or virtual pool and draws independently; same deck copies P0's exact deck.",
            ))

        d_policy_mode = st.radio(
            _("模型决策策略", "Model decision policy"),
            ["greedy", "training", "deployment"],
            format_func=lambda value: {
                "greedy": _("贪心决策（Argmax）", "Greedy (Argmax)"),
                "training": _("训练同分布（T=1.0）", "Training distribution (T=1.0)"),
                "deployment": _("部署温度采样", "Deployment temperature sampling"),
            }[value],
            horizontal=True,
            key="arena_policy_mode",
            help=_(
                "贪心取最高分，训练式采样固定 T=1，部署采样可调温度。三种模式都允许正常选材和首次取消。连续两遍走完完全相同的选撤或选材取消路径后，优先换末端选项。其他回退累计 5 次才干预。主训练不受影响。",
                "Greedy takes the highest score. Training-style sampling uses T=1 and deployment uses your temperature. All modes allow ordinary selections and first cancellations. After two identical consecutive select/undo or material-cancel cycles, the model tries a different final choice first. Other loops require five returns. Main training is unchanged.",
            ),
        )
        d_policy_temperature = 0.8
        if d_policy_mode == "deployment":
            d_policy_temperature = st.number_input(
                _("部署采样温度", "Deployment temperature"), key="arena_temperature",
                min_value=0.05,
                max_value=5.0,
                value=0.8,
                step=0.05,
                format="%.2f",
                help=_(
                    "越低越接近贪心，越高越愿意尝试低置信度合法动作；推荐先从 0.8 开始。",
                    "Lower values approach greedy play; higher values explore lower-confidence legal actions. Start with 0.8.",
                ),
            )
        elif d_policy_mode == "training":
            st.caption(_(
                "按训练时的 Categorical(Logits) 形式采样，温度固定为1.0；反复回退触发竞技场防循环后，会在剩余候选内重新采样。",
                "Samples Categorical(logits) at fixed T=1.0; after repeated backtracking triggers Arena protection, sampling uses the remaining candidates.",
            ))

        with st.container():
            c1, c2 = st.columns(2)
            with c1:
                d_num = st.number_input(_("对战局数", "Number of Games"), key="arena_games", min_value=1, max_value=10000 if d_arena_mode == "benchmark" else 100000, value=100, step=10,
                                        help=_("让双方在竞技场打多少局。打完会在终端打印胜负原因统计。", "Total games to play."))
            with c2:
                d_freq = st.number_input("🧠 " + _("读心频率 (导出 JSON)", "Thought Log Freq"), key="arena_log_freq", min_value=0, value=5,
                                         help=_("每隔 N 局保存一次极其详尽的 AI 脑电波日志（存放于 ./ai_thoughts/），用于后续读心回放复盘。设为 0 关闭。", "Save AI probability dist every N games for replay."))
            d_benchmark_seed = 20260906
            d_benchmark_name = "baseline"
            if d_arena_mode == "benchmark" and benchmark_plan_mode == "new":
                b1, b2 = st.columns(2)
                with b1:
                    d_benchmark_seed = st.number_input(
                        _("基准随机种子", "Benchmark seed"), key="arena_benchmark_seed",
                        min_value=0,
                        max_value=0xFFFFFFFF,
                        value=20260906,
                        step=1,
                    )
                with b2:
                    d_benchmark_name = st.text_input(
                        _("基准名称", "Benchmark name"), key="arena_benchmark_name",
                        value="baseline",
                        max_chars=64,
                    )
            d_record_trajectory = st.checkbox(
                _("记录规范 Core 轨迹（仅录像局）", "Record canonical Core trajectories (logged games only)"),
                key="arena_record_trajectory", value=False,
                help=_("保存原始消息/响应、注入顺序和资产身份；逐行压缩，上限 64 MiB 未压缩数据。",
                       "Save raw messages/responses, injection order and asset identities; streamed gzip, 64 MiB uncompressed limit."),
            )
            d_record_evaluations = st.checkbox(
                _("记录 AI 预测曲线（仅录像局）", "Record AI prediction curves (logged games only)"),
                key="arena_record_evaluations", value=False,
                help=_("逐事件和决策记录各模型席的胜平负与预计剩余转移事件数。新风格头根据本席可见的卡片逐帧预测对手开局构筑，旧风格头只在本席出招时记录误差。启用后会增加录像局的推理时间和文件体积。",
                       "Records each model seat’s outcome and remaining-transition predictions on events and decisions. New style heads estimate the opponent’s opening deck from cards visible to each seat on every frame. Legacy heads record errors only at that seat’s decisions. Recording adds inference time and increases replay size."),
            )
            d_protocol_audit = st.checkbox(
                _("V3 观测审计 (--protocol-audit)", "V3 Observation Audit (--protocol-audit)"),
                key="arena_protocol_audit", value=False,
                help=_(
                    "为本次竞技场生成独立的 V3 协议诊断报告。",
                    "Generate an independent V3 protocol diagnostic report for this Arena run.",
                ),
            )
            
            def current_arena_preset():
                return dict(mode=d_arena_mode, policy_mode=d_policy_mode, temperature=d_policy_temperature,
                            games=d_num, log_freq=d_freq, benchmark_plan_mode=benchmark_plan_mode,
                            benchmark_seed=d_benchmark_seed, benchmark_name=d_benchmark_name,
                            record_trajectory=d_record_trajectory, record_evaluations=d_record_evaluations,
                            protocol_audit=d_protocol_audit, p0_source=d_p0_source or "weighted",
                            p1_source=d_p1_source or "same_range")
            config_presets.render_controls(st, _, "arena", current_arena_preset)
            if st.button("⚔️ " + _("在后台启动竞技场", "Start Arena Process"), **REPLAY_BUTTON_WIDTH):
                if is_running:
                    st.error(_("⚠️ 请先终止当前任务！", "⚠️ Stop current task first!"))
                elif (d_record_trajectory or d_record_evaluations) and d_freq <= 0:
                    st.error(_("轨迹/预测记录需要读心频率大于 0。", "Trajectory/evaluation recording requires a positive thought-log frequency."))
                elif d_arena_mode == "benchmark" and benchmark_plan_mode == "reuse" and not selected_benchmark_plan:
                    st.error(_("没有可复用的基准计划。", "No benchmark plan is available for reuse."))
                elif benchmark_plan_mode == "new" and (
                    not arena_sources_available
                    or not d_p0_source
                    or not d_p1_source
                ):
                    st.error(_("所选卡组来源没有可用候选。", "The selected deck source has no usable candidate."))
                elif d_p0 != "None":
                    cmd = [
                        sys.executable, "main.py", "duel",
                        "--p0", d_p0,
                        "--num", str(d_num),
                        "--thought_freq", str(d_freq),
                        "--arena-mode", d_arena_mode,
                        "--policy-mode", d_policy_mode,
                    ]
                    if d_policy_mode == "deployment":
                        cmd.extend(["--temperature", str(d_policy_temperature)])
                    if d_p1 != "None":
                        cmd.extend(["--p1", d_p1])
                    if selected_benchmark_plan:
                        cmd.extend(["--benchmark-plan", selected_benchmark_plan])
                    else:
                        cmd.extend([
                            "--p0-deck-source", d_p0_source,
                            "--p1-deck-source", d_p1_source,
                        ])
                    if d_arena_mode == "benchmark" and benchmark_plan_mode == "new":
                        cmd.extend([
                            "--benchmark-seed", str(d_benchmark_seed),
                            "--benchmark-name", d_benchmark_name,
                        ])
                    if d_protocol_audit: cmd.append("--protocol-audit")
                    if d_record_trajectory: cmd.append("--record-trajectory")
                    if d_record_evaluations: cmd.append("--record-evaluations")
                    p = launch_managed_task(cmd)
                    st.success(_(f"竞技场启动 (PID: {p.pid})！", f"Arena started (PID: {p.pid})!"))

                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(_("请至少为 P0 选择一个有效的出战模型！", "Please select a valid P0 model!"))

        with st.expander(_("🧩 WindBot 可选受控对局", "🧩 Optional WindBot Controlled Duels")):
            st.info(_(
                "独立 BO1 对局按种子洗牌，P0 先手。完整捕获保存实际牌序。比较多个模型时可使用下方的固定发牌评测。",
                "Independent BO1 games shuffle decks by seed. P0 goes first. Captures preserve the injected orders. Use the paired benchmark below to compare checkpoints.",
            ))
            wb_runtime = st.text_input(_("WindBot运行文件（空为自动）", "WindBot Runtime (blank for automatic)"),
                value="", key="wb_runtime",
                help=_("留空自动选择当前Windows/Linux预编译运行文件；Linux自动使用Mono和系统SQLite。不需要编译器，界面不安装系统依赖",
                       "Blank automatically selects the current Windows/Linux prebuilt runtime. Linux uses Mono/system SQLite. No compiler is required; the UI does not install system dependencies"))
            if st.button(_("读取/刷新执行器与 V4 模型列表", "Read/Refresh Executors and V4 Models"), key="wb_inspect"):
                try:
                    from integrations.windbot.runtime import inspect_runtime
                    wb_inspection = inspect_runtime(wb_runtime)
                    wb_model_options = []
                    wb_model_errors = {}
                    for path in models[1:]:
                        try:
                            metadata = inspect_training_checkpoint(path, map_location='cpu')
                            if metadata.get('format_warning') or metadata.get('model_protocol_warning'):
                                raise ValueError(metadata.get('format_warning') or metadata.get('model_protocol_warning'))
                            wb_model_options.append(path)
                        except Exception as error:
                            wb_model_errors[path] = str(error)
                    st.session_state.wb_inspection = wb_inspection
                    st.session_state.wb_inspected_runtime = wb_runtime
                    st.session_state.wb_model_options = wb_model_options
                    st.session_state.wb_model_errors = wb_model_errors
                except (ImportError, OSError, ValueError) as error:
                    st.warning(_(f"WindBot 可选组件不可用：{error}", f"Optional WindBot component unavailable: {error}"))
            wb_inspection = st.session_state.get('wb_inspection', {})
            wb_executors = [item['executor'] for item in wb_inspection.get('executors', []) if item['deck_available']]
            wb_model_options = [path for path in st.session_state.get('wb_model_options', []) if os.path.isfile(path)]
            if wb_inspection:
                st.caption(_(f"已读取 {len(wb_executors)} 个带构筑的执行器、{len(wb_model_options)} 个兼容 V4 模型。",
                    f"Loaded {len(wb_executors)} executors with decks and {len(wb_model_options)} compatible V4 models."))
                with st.expander(_("运行环境与跳过的模型", "Runtime and Skipped Models")):
                    st.json({**wb_inspection, 'skipped_models': st.session_state.get('wb_model_errors', {})})
            else:
                st.info(_("请先点击上方读取按钮；仅扫描本地文件，不启动对局。", "Read the local lists above first; this does not start a duel."))
            # These controls deliberately live outside a form: mode/deck changes
            # must rerun immediately, before the launch button is pressed.
            if wb_executors:
                pending = st.session_state.pop("config_preset_windbot_arena_pending", None)
                if pending is not None:
                    try:
                        updates = config_presets.windbot_arena_updates(pending, wb_executors, load_arena_deck_catalog("./decks"))
                        st.session_state.update(updates)
                        st.session_state["applied_windbot_arena_widget_keys"] = (*updates, "wb_model", "wb_runtime")
                        st.success(_("WindBot 对局配置已应用", "WindBot duel settings applied"))
                    except (ValueError, TypeError, OSError) as error:
                        st.error(str(error))
                wb_executor = st.selectbox(_("WindBot 执行器", "WindBot Executor"), wb_executors,
                    index=wb_executors.index('Blue-Eyes') if 'Blue-Eyes' in wb_executors else 0, key='wb_executor',
                    help=_("执行器始终携带自己的上游固定构筑；不从训练池给 WindBot 随机换牌。", "Each executor keeps its upstream fixed deck, never a random training-pool deck."))
                wb_other = st.selectbox(_("另一侧类型", "Other Side"), ["rule", "model", "windbot"],
                    key='wb_other',
                    format_func=lambda kind: {"rule": "RuleBot", "model": _("V4 模型", "V4 Model"), "windbot": "WindBot"}[kind])
                wb_model = wb_second = wb_native_source = None
                wb_policy_mode, wb_policy_temperature = 'training', 0.8
                if wb_other == 'model':
                    wb_model = st.selectbox(_("另一侧 V4 模型", "Other-side V4 Model"), wb_model_options,
                        key='wb_model', format_func=lambda path: os.path.basename(path),
                    help=_("原生模型当前使用 CPU 推理；与普通竞技场的中央推理设置独立。", "Native models use CPU inference here, independently of normal Arena settings."))
                    if not wb_model_options:
                        st.warning(_("未找到兼容的 V4 PTH，请导入模型后刷新列表。", "No compatible V4 PTH found; import a model and refresh the lists."))
                    wb_policy_mode = st.radio(
                        _("原生模型决策策略", "Native model decision policy"),
                        ['greedy', 'training', 'deployment'], index=1, key='wb_policy_mode', horizontal=True,
                        format_func=lambda mode: {
                            'greedy': _("贪心决策（Argmax）", "Greedy (Argmax)"),
                            'training': _("训练式采样（T=1.0）", "Training-style sampling (T=1.0)"),
                            'deployment': _("部署温度采样", "Deployment temperature sampling"),
                        }[mode],
                        help=_("仅控制原生 V4 模型。连续两遍走完完全相同的选撤或选材取消路径后，优先换末端选项。其他回退累计 5 次才干预。此处设置与普通竞技场独立，WindBot 和主训练不受影响。",
                            "Controls the native V4 model only. Two identical consecutive select/undo or material-cancel cycles trigger a different final choice first. Other loops require five returns. Independent of normal arena settings. WindBot and main training are unaffected."))
                    if wb_policy_mode == 'deployment':
                        wb_policy_temperature = st.number_input(
                            _("原生模型采样温度", "Native model sampling temperature"),
                            min_value=0.05, max_value=5.0, value=0.8, step=0.05, format='%.2f',
                            key='wb_policy_temperature',
                            help=_("温度越低越接近贪心；越高越容易探索其他合法动作。只用于部署温度采样。",
                                "Lower temperatures approach greedy play; higher values explore other legal actions. Used only in deployment sampling."))
                    elif wb_policy_mode == 'training':
                        st.caption(_("按模型概率采样，温度固定为1.0；多选组合先由模型给素材打分，再构建合法候选，与主训练使用相同的候选生成方式。本入口模型在CPU运行。",
                            "Samples model probabilities at fixed T=1.0. For combination choices, the model scores materials before building legal candidates, using the training proposal method. This session runs the model on CPU."))
                    else:
                        st.caption(_("每次选择最高 Logit 的合法动作，不使用采样温度。", "Chooses the legal action with the highest logit; no sampling temperature is used."))
                elif wb_other == 'windbot':
                    wb_second = st.selectbox(_("另一侧 WindBot 执行器", "Other WindBot Executor"), wb_executors,
                        index=wb_executors.index('Blue-Eyes') if 'Blue-Eyes' in wb_executors else 0, key='wb_second')
                wb_seat = st.selectbox(_("WindBot 物理座位", "WindBot Physical Seat"), [1, 0], key='wb_seat', format_func=lambda actor: f"P{actor}")
                wb_same_deck = True
                if wb_other != 'windbot':
                    wb_same_deck = st.checkbox(_("原生侧使用该 WindBot 的相同构筑", "Native Side Uses the Same WindBot Deck"),
                        value=True, key='wb_same_deck', help=_("关闭后复用普通竞技场选池器，每局从所选来源重新抽取。只改变原生 RuleBot/模型，不改变 WindBot 构筑。", "Disable to use normal Arena deck sources, sampled per game. Only the native RuleBot/model deck changes."))
                    if not wb_same_deck:
                        wb_native_source = render_arena_deck_source('WB', load_arena_deck_catalog('./decks'))
                wb_games = st.number_input(_("受控对局数", "Controlled Games"), min_value=1, max_value=100, value=1, key='wb_games')
                wb_random_seed = st.checkbox(_("随机 Core 开局", "Random Core Starts"), value=True, key='wb_random_seed',
                    help=_("每批随机生成起始种子并在日志/捕获中记录；取消后使用固定序列。只控制Core，不控制WindBot自身随机性。",
                           "Generates and records a random starting seed for this batch. Disable for a fixed sequence. WindBot RNG is separate."))
                wb_seed = None if wb_random_seed else st.number_input(_("固定 Core 起始种子", "Fixed Core Starting Seed"),
                    min_value=0, max_value=4294967196, value=73, key='wb_seed',
                    help=_("各局使用此值加局数偏移，记录后可重用。", "Each game adds its index to this seed; reuse the recorded value to reproduce Core starts."))
                wb_timeout = st.number_input(_("单局时间上限（秒）", "Duel Time Limit (seconds)"), min_value=1, max_value=3600, value=600, key='wb_timeout')
                wb_record = st.checkbox(_("保存全息录像（双方动作与场面事件）", "Save Holographic Replay (Both Sides and Board Events)"),
                    value=False, key='wb_record', help=_("写入 ai_thoughts，可在全息回放页播放。WindBot 只有实际动作，没有模型置信度。", "Saved under ai_thoughts for Holographic Replay. WindBot supplies actual actions, not model confidence."))
                wb_evaluations = False
                if wb_record and wb_other == 'model':
                    wb_evaluations = st.checkbox(_("记录原生模型侧状态预测曲线", "Record Native Model State-Prediction Curves"),
                        value=False, key='wb_evaluations', help=_("逐帧记录模型席的胜平负和预计剩余事件数。新风格头根据本席可见的卡片逐帧预测对手开局构筑，旧风格头只在本席出招时记录误差。额外的 CPU 推理会增加对局耗时。", "Records outcome and remaining-event predictions for the model seat on each replay frame. New style heads estimate the opponent’s opening deck from cards visible to each seat on every frame. Legacy heads record errors only at that seat’s decisions. Additional CPU inference increases game duration."))
                st.caption(_("原始 Core 捕获始终开启；全息录像和终局重放校验是两个独立选项。", "Raw Core capture is always enabled; Holographic Replay and terminal replay verification are separate options."))
                wb_verify = st.checkbox(_("终局后独立转换与重放", "Convert and Independently Replay After Terminal"), value=True,
                    key='wb_verify',
                    help=_("每个正常终局额外初始化两次 Core（离线转换、独立重放），因此通常每局加载三次脚本，不是新增对局。关闭后仍保存原始捕获和已勾选的全息录像，可稍后手动转换。校验不会启动学习。",
                        "Each successful terminal adds two Core initializations for conversion and independent replay: normally three script loads per game, not three games. Disable to keep raw captures/selected Holographic Replays and convert later. Verification never starts learning."))
                def current_windbot_preset():
                    return dict(executor=wb_executor, other=wb_other, second=wb_second, policy_mode=wb_policy_mode,
                                policy_temperature=wb_policy_temperature, seat=wb_seat, same_deck=wb_same_deck,
                                native_source=wb_native_source or "weighted", games=wb_games, random_seed=wb_random_seed,
                                seed=wb_seed if wb_seed is not None else 73, timeout=wb_timeout, record=wb_record,
                                evaluations=wb_evaluations, verify=wb_verify)
                config_presets.render_controls(st, _, "windbot_arena", current_windbot_preset)
                if st.button(_("启动独立受控对局", "Start Controlled Duel"), key='wb_launch'):
                    if is_running:
                        st.error(_("请先终止当前任务。", "Stop the current task first."))
                    elif wb_other == "model" and (not wb_model or not os.path.isfile(wb_model)):
                        st.error(_("请选择存在的模型 PTH。", "Select an existing PTH checkpoint."))
                    elif wb_other != 'windbot' and not wb_same_deck and not wb_native_source:
                        st.error(_("请选择有效的原生侧卡组来源。", "Select a valid native-side deck source."))
                    elif st.session_state.get('wb_inspected_runtime') != wb_runtime:
                        st.error(_("运行路径已修改，请重新读取列表。", "Runtime path changed; refresh the lists first."))
                    elif not wb_inspection.get('runtime_ready'):
                        st.error(_("WindBot 运行文件不存在，其他功能不受影响。", "WindBot runtime is missing; other features are unaffected."))
                    else:
                        cmd = [sys.executable, "main.py", "windbot",
                            "--executor", wb_executor, "--windbot-seat", str(wb_seat),
                            "--games", str(wb_games), "--timeout", str(wb_timeout)]
                        if wb_runtime.strip():
                            cmd.extend(['--runtime', wb_runtime.strip()])
                        if wb_seed is not None:
                            cmd.extend(['--seed', str(wb_seed)])
                        if wb_other == "windbot":
                            cmd.extend(["--opponent-executor", wb_second])
                        elif wb_other == "model":
                            cmd.extend(["--model", wb_model, "--policy-mode", wb_policy_mode])
                            if wb_policy_mode == 'deployment':
                                cmd.extend(["--temperature", str(wb_policy_temperature)])
                        if wb_other != "windbot" and wb_native_source:
                            cmd.extend(["--native-deck-source", wb_native_source])
                        if wb_record:
                            cmd.append('--record-replay')
                        if wb_evaluations:
                            cmd.append('--record-evaluations')
                        if wb_verify:
                            cmd.append("--verify")
                        process = launch_managed_task(cmd)
                        st.success(_(f"受控会话启动，PID {process.pid}；日志在系统日志，原始捕获在轨迹入口中管理。",
                            f"Controlled session started, PID {process.pid}; manage logs and captures in Storage and Logs."))
                        st.rerun()

        with st.expander(_("WindBot 固定发牌棋力评测", "Paired WindBot strength benchmark")):
            wb_bench_root = Path("arena_benchmarks/windbot")
            wb_plans = sorted(wb_bench_root.glob("*/plan.json"), reverse=True)
            wb_plan = st.selectbox(_("发牌表", "Deal schedule"), [None, *wb_plans],
                format_func=lambda p: p.parent.name if p else _("生成新表", "Create a schedule"), key="wb_bench_plan")
            wb_checks = st.multiselect(_("参评检查点", "Checkpoints"), wb_model_options, format_func=os.path.basename,
                help=_("所有模型以贪心策略打同一赛程，可选择两个或更多模型查看配对胜率差。",
                       "Every checkpoint plays greedily on the same schedule. Select two or more to compare paired win rates."))
            wb_opponents, wb_groups, wb_opening_seed = [], 8, None
            if not wb_plan:
                wb_opponents = st.multiselect(_("镜像执行器", "Mirror executors"), wb_executors, key="wb_bench_executors")
                wb_groups = st.number_input(_("每个执行器的发牌组数", "Deals per executor"), 1, 1000, 8,
                    help=_("一组含两份独立洗好的牌序。模型携带同一副起手分别先攻、后攻，各打一局。",
                           "Each deal freezes two independent deck orders. The model plays its hand once in each seat."))
                wb_opening_seed = st.number_input(_("发牌表种子（留空随机）", "Schedule seed (blank for random)"),
                    min_value=0, max_value=4294967295, value=None, step=1)
            if not wb_model_options:
                st.caption(_("请先在上方受控对局中读取执行器与 V4 模型列表。", "Read the executor and V4 model lists above first."))
            if st.button(_("启动配对评测", "Start paired benchmark"), key="wb_bench_start",
                    disabled=not wb_checks or not (wb_plan or wb_opponents)):
                if is_running or st.session_state.get('wb_inspected_runtime') != wb_runtime or not wb_inspection.get('runtime_ready'):
                    st.error(_("请确认当前任务已结束，并刷新 WindBot 运行环境。", "Finish the active task and refresh the WindBot runtime."))
                else:
                    cmd = [sys.executable, "main.py", "windbot", "--benchmark", "--model", wb_checks[0]]
                    for path in wb_checks[1:]:
                        cmd.extend(["--compare-model", path])
                    if wb_runtime.strip():
                        cmd.extend(["--runtime", wb_runtime.strip()])
                    if wb_plan:
                        cmd.extend(["--benchmark-plan", str(wb_plan)])
                    else:
                        cmd.extend(["--games-per-seat", str(wb_groups)])
                        for executor in wb_opponents:
                            cmd.extend(["--benchmark-executor", executor])
                        if wb_opening_seed is not None:
                            cmd.extend(["--seed", str(wb_opening_seed)])
                    launch_managed_task(cmd)
                    st.rerun()
            wb_reports = sorted(wb_bench_root.glob("*/summary.json"), reverse=True)
            if wb_reports:
                selected = st.selectbox(_("评测结果", "Benchmark result"), wb_reports,
                    format_func=lambda p: p.parent.name, key="wb_bench_result")
                try:
                    from arena_benchmark import load_windbot_summary
                    summary = load_windbot_summary(selected)
                    rows = []
                    for model in summary['models']:
                        for label, item in [(_('全部', 'All'), model), *model['by_executor'].items(),
                                *((f'P{s}', v) for s, v in model['by_seat'].items())]:
                            rows.append({_('模型', 'Model'): model['model']['name'], _('范围', 'Scope'): label,
                                _('胜', 'Wins'): item['win'], _('平', 'Draws'): item['draw'], _('负', 'Losses'): item['loss'],
                                _('截断', 'Truncated'): item['truncated'], _('异常', 'Aborts'): item['aborted'],
                                _('有效局胜率', 'Win rate'): f"{item['win_rate']:.1%}" if item['completed'] else '—',
                                _('模型决策', 'Model decisions'): item['audit'].get('model_decisions', 0),
                                _('回退干预', 'Interventions'): item['audit'].get('interventions', 0),
                                _('末端仅试一次', 'Leaf tried once'): item['audit'].get('single_leaf_interventions', 0),
                                _('选撤提前干预', 'Early Type26 interventions'): item['audit'].get('type26_cycle_interventions'),
                                _('选卡循环改选', 'Select/unselect changes'): item['audit'].get('type26_changes'),
                                _('实际改选次数', 'Greedy choice changes'): item['audit'].get('greedy_choices_changed', 0),
                                _('每千次决策的干预', 'Interventions per 1,000 decisions'): item['interventions_per_1000'],
                                _('每千次贪心决策的改选', 'Changes per 1,000 greedy decisions'): item['greedy_changes_per_1000']})
                    st.dataframe(rows, hide_index=True, **REPLAY_DATAFRAME_WIDTH)
                    for diff in summary['comparisons']:
                        interval = diff['paired_bootstrap95'] or diff['bounded95']
                        if interval:
                            st.caption(_(f"{diff['candidate']['name']} 相对 {diff['baseline']['name']}：{100*diff['difference']:+.1f} 个百分点，95% 区间 [{100*interval[0]:+.1f}, {100*interval[1]:+.1f}]，共 {diff['matched_deals']} 组完整发牌。",
                                f"{diff['candidate']['name']} vs {diff['baseline']['name']}: {100*diff['difference']:+.1f} pp, 95% interval [{100*interval[0]:+.1f}, {100*interval[1]:+.1f}], {diff['matched_deals']} matched deals."))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    st.warning(_(f"评测结果读取失败：{error}", f"Cannot read benchmark result: {error}"))

        benchmark_results = load_benchmark_results(limit=100)
        if benchmark_results:
            st.markdown("#### 📈 " + _("竞技场基准结果", "Arena benchmark results"))
            st.caption(_(
                "比较模型表现时，请对齐赛程、策略、温度、重试版本和候选版本。模型哈希可用于区分同名权重。",
                "Compare models on the same schedule, policy, temperature, retry version and candidate version. Model hashes distinguish checkpoints with the same name.",
            ))
            benchmark_rows = []
            for result in benchmark_results:
                summary = result.get("summary", {})
                models_meta = result.get("models", {})
                inference_meta = result.get("inference", {})
                policy_mode = inference_meta.get("policy_mode", "greedy")
                policy_temperature = inference_meta.get("temperature")
                if policy_mode == "training":
                    policy_label = _("训练采样 T=1.0", "Training T=1.0")
                elif policy_mode == "deployment":
                    policy_label = _("部署采样", "Deployment") + f" T={policy_temperature:g}"
                else:
                    policy_label = _("贪心", "Greedy")
                interval = summary.get("p0_win_rate_95ci", [0.0, 0.0])
                benchmark_rows.append({
                    _("时间", "Time"): result.get("created_at", ""),
                    _("基准", "Benchmark"): result.get("benchmark_name", ""),
                    _("计划", "Plan"): result.get("plan_file", ""),
                    "P0": models_meta.get("p0", {}).get("name", ""),
                    "P0 SHA": str(models_meta.get("p0", {}).get("sha256", "rule"))[:12],
                    "P1": models_meta.get("p1", {}).get("name", ""),
                    "P1 SHA": str(models_meta.get("p1", {}).get("sha256", "rule"))[:12],
                    _("策略", "Policy"): policy_label,
                    _("重试版本", "Retry version"): inference_meta.get("loop_policy", _("未记录", "Unrecorded")),
                    _("候选版本", "Candidate version"): inference_meta.get("candidate_proposal", _("未记录", "Unrecorded")),
                    _("比分", "Score"): f"{summary.get('p0_wins', 0)}-{summary.get('p1_wins', 0)}",
                    _("P0 胜率", "P0 win rate"): f"{summary.get('p0_win_rate', 0.0):.1%}",
                    "95% CI": f"{interval[0]:.1%}～{interval[1]:.1%}",
                    _("异常局", "Aborts"): summary.get("abnormal_games", 0),
                    _("平均决策步", "Avg. steps"): round(summary.get("average_decision_steps", 0.0), 1),
                })
            st.dataframe(
                benchmark_rows,
                hide_index=True,
                **REPLAY_DATAFRAME_WIDTH,
            )

    with tab_imitation:
        st.subheader(_("独立模仿学习", "Independent Imitation Learning"))
        st.info(_("先准备示范数据，再显式训练，最后选择是否评测。普通对局不会自动进入学习；此处不启动 PPO 或真人在线学习。",
                  "Prepare demonstrations, explicitly train, then optionally evaluate. Ordinary games do not train automatically; this workflow starts neither PPO nor online-human learning."))
        im_data_tab, im_train_tab, im_eval_tab = st.tabs([
            _("1. 采集 / 录像一站式准备", "1. Collect / Prepare Replays"),
            _("2. 独立模仿训练", "2. Independent BC Training"),
            _("3. 对局评测", "3. Playing Evaluation")])
        im_models = sorted(set(glob.glob('./models/**/*.pth', recursive=True)), key=os.path.getmtime, reverse=True)
        im_datasets = sorted(glob.glob('./replay_data/imitation/**/dataset.json', recursive=True), key=os.path.getmtime, reverse=True)
        with im_data_tab:
            im_source_mode = st.radio(_("数据来源", "Data Source"), ('collect', 'prepare'), horizontal=True,
                key='imitation_source_mode', format_func=lambda value: _("新采集 WindBot 示范", "Collect WindBot Demonstrations") if value == 'collect'
                else _("已有录像 / 捕获", "Existing Replays / Captures"),
                help=_("新采集需要本地 WindBot；已有文件直接读取其中的来源信息，不需要导入或启动执行器。",
                       "New collection needs local WindBot. Existing files use their recorded provenance without importing or starting executors."))
            im_catalog = st.session_state.get('imitation_catalog', {})
            if im_source_mode == 'collect':
                if st.button(_("读取 / 刷新 WindBot 教师名单", "Read / Refresh WindBot Teachers"), key='imitation_catalog_refresh',
                    help=_("仅扫描本地执行器与自带构筑，不开始对局。", "Scans local executors and paired builds without starting games.")):
                    try:
                        from integrations.windbot.runtime import executor_catalog
                        im_catalog = {name: info for name, info in executor_catalog().items() if info['deck_available']}
                        st.session_state.imitation_catalog = im_catalog
                    except Exception as error:
                        st.error(str(error))
                im_teachers = st.multiselect(_("要学习的教师执行器", "Teacher Executors to Learn From"), sorted(im_catalog),
                    default=[name for name in ('Blue-Eyes', 'Albaz') if name in im_catalog], key='imitation_teachers',
                    format_func=lambda name: f"{name} [{im_catalog.get(name, {}).get('level', 'Normal')}]",
                    help=_("每个教师用自带构筑镜像对局，保存双方示范。方括号层级是上游声明，不是实测棋力。",
                           "Mirrors each teacher with its paired build and records both sides. Bracketed levels are upstream declarations, not measured strength."))
                im_games = st.number_input(_("每个教师采集局数", "Games per Teacher"), 1, 10000, 10, key='imitation_collect_games',
                    help=_("完整对局是划分单位；只有一局时全部用于训练，不会把同局帧拆到验证集。", "Splits use whole duels. A single duel stays in training rather than splitting its frames into validation."))
                im_random = st.checkbox(_("随机 Core 开局（推荐）", "Random Core Starts (Recommended)"), value=True, key='imitation_random_seed',
                    help=_("每批生成随机起始种子，各局依次递增；实际值保存在 plan.json 和捕获中。取消后可指定固定值。WindBot 自身随机性不受此控制。",
                           "Generates a random starting seed per batch, incremented per duel and recorded in plan.json/captures. Disable to reproduce a fixed schedule. WindBot RNG is separate."))
                im_core_seed = None if im_random else int(st.number_input(_("固定 Core 起始种子", "Fixed Core Starting Seed"), 0, 2**32-1, 73,
                    key='imitation_core_seed', help=_("只控制 Core 的开局序列，不是数据划分种子。", "Controls Core starts, not dataset splitting.")))
                with st.expander(_("采集运行设置", "Collection Runtime Settings")):
                    im_runtime = st.text_input(_("WindBot 运行文件（空为默认）", "WindBot Runtime (blank for default)"), key='imitation_collect_runtime',
                        help=_("留空自动适配当前Windows/Linux；系统运行依赖需已安装，无需另选平台",
                               "Blank adapts automatically to Windows/Linux with installed system dependencies; no platform selection is needed"))
                    im_timeout = st.number_input(_("单局时间上限（秒）", "Time Limit per Game (seconds)"), 1, 3600, 600, key='imitation_collect_timeout',
                        help=_("超时局保留诊断，不生成示范缓存或虚构终局。", "Timed-out games keep diagnostics but produce no demonstration cache or invented terminal."))
            else:
                im_paths = sorted(set(glob.glob('./replays/**/*.yrp', recursive=True) + glob.glob('./replays/**/*.yrp3d', recursive=True)
                    + glob.glob('./replays/**/*.link.jsonl.gz', recursive=True) + glob.glob('./replays/**/*.core.jsonl.gz', recursive=True)))
                im_input_mode = st.radio(_("选择处理范围", "Input Scope"), ('file', 'directory'), horizontal=True, key='imitation_input_mode',
                    format_func=lambda v: _("一个已有文件", "One Existing File") if v == 'file' else _("一个目录内的全部文件", "All Files in a Directory"),
                    help=_("文件和目录均自动识别格式，不需要先手动转换。目录递归扫描支持的录像及捕获。", "Both modes detect formats automatically; no prior conversion is needed. Directories are scanned recursively."))
                if im_input_mode == 'file':
                    im_path = st.selectbox(_("录像 / 捕获文件", "Replay / Capture File"), im_paths, key='imitation_prepare_file',
                        help=_("支持 YRP/YRP3D、完整 Link 捕获与规范 Core 轨迹。也可切到目录方式填写自定义路径。",
                               "Supports YRP/YRP3D, full Link captures and canonical Core traces. Use directory/path mode for another location."))
                else:
                    im_path = st.text_input(_("录像文件或目录路径", "Replay File or Directory Path"), value='./replays', key='imitation_prepare_source',
                        help=_("自动完成读取、必要重建、标签提取与划分，原文件不修改。", "Reads, reconstructs where needed, extracts labels and splits in one task, leaving originals unchanged."))
                im_seats = st.selectbox(_("学习录像中的哪一方", "Which Recorded Side to Imitate"), ('windbot', '0', '1', 'both'),
                    key='imitation_prepare_seats', format_func=lambda value: {'windbot': _("自动：记录中声明的 WindBot", "Automatic: Recorded WindBot"),
                        '0': _("只学习物理 P0", "Physical P0 Only"), '1': _("只学习物理 P1", "Physical P1 Only"),
                        'both': _("学习双方", "Both Sides")}[value],
                    help=_("决定提取哪一方的动作作为正确示范，不是选择观看视角或先后手。自动模式不会学习陪练模型/RuleBot；真人或其他来源请指定 P0/P1/双方。",
                           "Selects whose actions become expert labels, not the viewing perspective or starting role. Automatic mode excludes native-model/RuleBot opponents; select seats for human/other sources."))
                st.caption(_("一键准备已包含格式检查、必要重建和样本核验，无需再运行专家只读核验。普通 YRP 缺原始报文/历史资产时只产诊断报告；单方捕获不会补造隐藏信息。",
                             "Preparation already includes format checks, reconstruction and label verification. No extra expert-read step is needed. Ordinary YRP without original output/assets stays diagnostic; partial views do not invent hidden information."))
            im_val, im_test = [], []
            with st.expander(_("数据划分与泛化测试（可选）", "Data Splitting & Generalization (Optional)")):
                st.write(_("训练集用于更新权重；验证集每个 epoch 只读检查拟合并记录最佳检查点；测试集留到最后主动评估，不参与选模。它们不是检查执行器安装是否成功。",
                           "Training updates weights; validation checks fit and records the best checkpoint each epoch; test data is reserved for explicit final evaluation. These are not executor installation checks."))
                im_split = st.selectbox(_("如何划分示范", "How to Split Demonstrations"), ('episode', 'none', 'deck', 'executor'), key='imitation_split_mode',
                    format_func=lambda value: {'episode': _("同一教师的不同对局（默认）", "Different Games from the Same Teachers (Default)"),
                        'none': _("全部训练，不保留验证 / 测试", "Train on Everything, No Holdout"),
                        'deck': _("按完整构筑分离", "Separate Exact Builds"), 'executor': _("额外保留不同 WindBot 执行器", "Hold Out Different WindBot Executors")}[value],
                    help=_("默认允许相同教师/构筑出现在各集合，但同局不跨集合。构筑模式检查未见构筑；执行器模式检查未见教师。更严格不等于日常训练必需。",
                           "Default allows shared teachers/builds, never frames from one game in multiple splits. Build mode tests unseen builds; executor mode tests unseen teachers. Stricter modes are optional."))
                im_fraction_val = im_fraction_test = 0.0
                if im_split in ('episode', 'deck'):
                    im_fraction_val = st.number_input(_("验证集目标比例", "Target Validation Fraction"), 0.0, 0.4, 0.1, step=0.05, key='imitation_val_fraction',
                        help=_("默认约10%；按独立完整组分配，组少时不能精确满足比例。", "Targets about 10%; whole independent groups may prevent exact fractions."))
                    im_fraction_test = st.number_input(_("最终测试集目标比例", "Target Final-Test Fraction"), 0.0, 0.4, 0.1, step=0.05, key='imitation_test_fraction',
                        help=_("默认约10%；不会每轮自动查看测试表现。", "Targets about 10%; test performance is not monitored every epoch."))
                if im_split == 'executor':
                    if im_source_mode == 'collect':
                        im_names = sorted(im_catalog)
                    else:
                        im_names = []
                        if im_path:
                            from integrations.imitation.data import recorded_teacher_names
                            im_names = recorded_teacher_names(im_path)
                        st.caption(_("名单只从已有记录读取；不会启动或要求安装这些执行器。", "Names come from existing records; no executors are started or required."))
                    im_val = st.multiselect(_("留作验证的执行器（可留空）", "Validation Executors (Optional)"), im_names, key='imitation_validation',
                        help=_("这些执行器的整局不更新权重，用于开发验证。采集模式会额外采集它们；已有文件模式只筛选现有记录。", "Their games never update weights. Collection adds their games; existing-file mode only assigns recorded games."))
                    im_test = st.multiselect(_("留作最终测试的执行器（可留空）", "Final-Test Executors (Optional)"), im_names, key='imitation_test',
                        help=_("只在最后显式评测；不得同时属于训练教师或验证名单。", "Reserved for explicit final evaluation; cannot also be training or validation teachers."))
                im_split_seed = st.number_input(_("数据划分种子", "Dataset Split Seed"), 0, 2**32-1, 73, key='imitation_split_seed',
                    help=_("仅控制完整关联组的可复现分配，与 Core 开局种子和优化随机种子独立。", "Controls reproducible group assignment independently of Core starts and optimizer randomness."))
            im_command = None
            if st.button(_("采集并准备可学习数据" if im_source_mode == 'collect' else "一键检查、重建并准备数据",
                           "Collect & Prepare Demonstrations" if im_source_mode == 'collect' else "Inspect, Reconstruct & Prepare Once"),
                key='imitation_collect_start' if im_source_mode == 'collect' else 'imitation_prepare_start',
                disabled=not im_teachers if im_source_mode == 'collect' else not im_path,
                help=_("独立 CPU 任务，一次完成全部前处理；自动排除失败局和不可用标签，不训练、不需要逐局人工放行。结果和缓存写入同一批次目录。",
                       "One separate CPU task completes preprocessing, excluding failed games/unavailable labels automatically. No training or per-game human approval; outputs and caches share a batch directory.")):
                import uuid
                if im_source_mode == 'collect' and (set(im_teachers) & (set(im_val) | set(im_test)) or set(im_val) & set(im_test)):
                    st.error(_("额外保留的执行器不能同时成为训练教师。默认同教师不同对局模式无需填写这两个名单。",
                               "Held-out executors cannot also teach training. Default same-teacher/different-game mode needs neither list."))
                else:
                    im_output = './replay_data/imitation/' + ('collection_' if im_source_mode == 'collect' else 'prepared_') + uuid.uuid4().hex
                    im_command = [sys.executable, 'main.py', 'imitate', im_source_mode, '--output', im_output,
                                  '--split-mode', im_split, '--validation-fraction', str(im_fraction_val),
                                  '--test-fraction', str(im_fraction_test)]
                    if im_source_mode == 'collect':
                        im_command.extend(['--games-per-executor', str(im_games), '--timeout', str(im_timeout), '--split-seed', str(im_split_seed)])
                        for name in im_teachers:
                            im_command.extend(['--train-executor', name])
                        if im_core_seed is not None:
                            im_command.extend(['--seed', str(im_core_seed)])
                        if im_runtime:
                            im_command.extend(['--runtime', im_runtime])
                    else:
                        im_command.insert(4, im_path)
                        im_command.extend(['--seed', str(im_split_seed)])
                        for seat in (('0', '1') if im_seats == 'both' else (im_seats,)):
                            if seat != 'windbot':
                                im_command.extend(['--expert-seat', seat])
                    for flag, names in (('--validation-executor', im_val), ('--test-executor', im_test)):
                        for name in names:
                            im_command.extend([flag, name])
                    if is_running:
                        st.error(_("请先停止当前托管任务。", "Stop the current managed task first."))
                    else:
                        process = launch_managed_task(im_command)
                        st.success(_(f"已启动 PID {process.pid}；批次：{im_output}", f"Started PID {process.pid}; batch: {im_output}"))
            im_reports = sorted(glob.glob('./replay_data/imitation/**/preparation.json', recursive=True)
                                + glob.glob('./replay_data/imitation/**/dataset.json', recursive=True), key=os.path.getmtime, reverse=True)
            im_report = st.selectbox(_("查看准备结果 / 划分报告", "Preparation / Split Report"), im_reports, key='imitation_data_report',
                help=_("只读查看本批可用局数、排除原因及训练/验证/测试去向，不再重放。仅诊断批次没有 dataset.json，不能用于训练。",
                       "Read ready games, exclusions and splits without another replay. Diagnostic-only batches have no dataset.json and cannot train."))
            if im_report and st.button(_("显示准备结果", "Show Preparation Results"), key='imitation_data_show',
                help=_("不启动检查或训练，只读取已有报告。", "Reads a saved report without starting verification or training.")):
                with open(im_report, encoding='utf-8') as stream:
                    im_report_value = json.load(stream)
                if im_report_value.get('counts'):
                    for column, role in zip(st.columns(3), ('train', 'validation', 'test')):
                        column.metric({'train': _("训练对局", "Training Games"), 'validation': _("验证对局", "Validation Games"),
                                       'test': _("最终测试对局", "Final-Test Games")}[role], im_report_value['counts'].get(role, 0))
                if im_report_value.get('processing'):
                    reason_names = {'original_output_or_assets_unverified': _("缺原始报文或历史资产证据，仅保留诊断", "Missing original output/historical assets; diagnostic only"),
                                    'incomplete_visibility': _("单方视图，无法还原完整训练观测", "Partial view cannot reconstruct complete training observations")}
                    st.dataframe([{_("来源文件", "Source"): row['path'], _("处理结果", "Result"):
                        {'ready': _("可学习", "Ready"), 'diagnostic_only': _("仅诊断", "Diagnostic Only"), 'excluded': _("未纳入", "Excluded")}.get(row['status'], row['status']),
                        _("说明", "Reason"): reason_names.get(row.get('reason'), row.get('reason', ''))}
                        for row in im_report_value['processing']], hide_index=True, **REPLAY_DATAFRAME_WIDTH)
                if im_report_value.get('entries'):
                    st.dataframe([{_("教师 / 来源", "Teacher / Source"): ', '.join(row.get('executors', [])) or row['cache'],
                        _("用途", "Role"): {'train': _("训练", "Train"), 'validation': _("验证", "Validation"), 'test': _("最终测试", "Final Test")}[row['split']],
                        _("样本数", "Samples"): row['sample_count'], _("有效多候选样本", "Effective Choices"): row['effective_count']}
                        for row in im_report_value['entries']], hide_index=True, **REPLAY_DATAFRAME_WIDTH)
                with st.expander(_("查看原始报告详情", "Raw Report Details")):
                    st.json(im_report_value)
        with im_train_tab:
            st.caption(_("不恢复：复制权重，创建新 UUID、优化器和 epoch 计数。恢复：继续原 BC 实验，保留优化器动量、累计 epoch 和随机状态。两者都不启动 PPO。",
                         "New experiment: copy weights into a new UUID/optimizer with epoch zero. Resume: continue the BC experiment, retaining optimizer momentum, cumulative epochs and RNG. Neither starts PPO."))
            im_dataset = st.selectbox(_("已准备的示范数据集", "Prepared Demonstration Dataset"), im_datasets, key='imitation_train_dataset',
                help=_("选择一站式准备生成的 dataset.json；读取缓存，不再启动 Core。训练、验证、测试分区沿用此清单。", "Select prepared dataset.json; reuses caches without Core, retaining its train/validation/test assignments."))
            im_model = st.selectbox(_("来源检查点", "Source Checkpoint"), ['None'] + im_models, key='imitation_train_model',
                help=_("选择兼容 V4 PTH。默认只读取权重；若要继续已有 BC 任务，再勾选恢复。", "Choose a compatible V4 PTH. Weights initialize a new experiment unless BC resume is enabled."))
            im_resume = st.checkbox(_("继续原 BC 实验（恢复优化器与进度）", "Continue BC Experiment (Restore Optimizer & Progress)"), key='imitation_resume',
                help=_("只接受 BC 检查点；同 UUID/目录继续计数。数据清单、batch、学习率和种子必须一致。取消勾选则复制权重另开实验，原任务不修改。",
                       "BC checkpoints only: continue the same UUID/directory. Dataset, batch, learning rate and seed must match. Uncheck to branch from weights without changing the original experiment."))
            im_meta = load_model_metadata(im_model) if im_model and im_model != 'None' else {}
            im_config = (im_meta.get('imitation') or {}).get('config') or {} if im_resume else {}
            im_epochs = st.number_input(_("本次追加训练轮次（epoch）", "Additional Training Epochs"), 1, 10000, 5, key='imitation_epochs',
                help=_("每轮遍历训练示范一次；恢复时是追加轮次。例如从 epoch 5 追加2轮，结束于7。不是 PPO 对局采集轮次。",
                       "One pass over training demonstrations per epoch. Resuming epoch 5 for two more ends at 7; these are not PPO rollout iterations."))
            im_batch = st.number_input(_("小批量样本数", "Mini-batch Samples"), 1, 1024, int(im_config.get('batch_size', 64)),
                key=f'imitation_batch_resume_{im_model}' if im_resume else 'imitation_batch', disabled=im_resume,
                help=_("每次优化同时处理的示范数；越大通常越占显存。恢复时沿用原设置。", "Examples per optimizer update; larger batches generally use more VRAM. Resume retains the original setting."))
            im_lr = st.number_input(_("学习率", "Learning Rate"), 0.0000001, 0.01, float(im_config.get('learning_rate', 0.00001)), format='%.7f',
                key=f'imitation_lr_resume_{im_model}' if im_resume else 'imitation_lr', disabled=im_resume,
                help=_("控制 BC 权重更新幅度，默认1e-5，与 PPO 学习率独立。恢复不改原优化器设置。", "Controls BC update size, default 1e-5, independently of PPO. Resume retains the optimizer setting."))
            im_train_seed = st.number_input(_("优化随机种子", "Optimizer Random Seed"), 0, 2**32-1, int(im_config.get('seed', 73)),
                key=f'imitation_seed_resume_{im_model}' if im_resume else 'imitation_seed', disabled=im_resume,
                help=_("控制示范打乱与模型训练随机性，不重建或改变 Core 开局。恢复还会读取保存的随机状态。", "Controls example shuffling/model randomness, not Core starts. Resume also restores saved RNG state."))
            im_device = st.selectbox(_("训练设备", "Training Device"), ('auto', 'cpu', 'cuda'), key='imitation_device',
                help=_("auto优先可用CUDA，否则CPU；不会启动 Worker 对局。", "Auto uses available CUDA, otherwise CPU; no duel Workers start."))
            im_save = st.number_input(_("保存间隔（epoch）", "Save Interval (epochs)"), 1, int(im_epochs), 1, key='imitation_save_every',
                help=_("每隔N个累计epoch保存PTH；最后一轮及新的最佳验证轮始终保存。", "Saves at cumulative epoch multiples of N; always saves the final epoch and new validation bests."))
            if im_resume and im_meta.get('training_stage') != 'imitation':
                st.warning(_("所选不是 BC 检查点；取消恢复可只复制其权重。", "This is not a BC checkpoint; uncheck resume to copy its weights only."))
            if st.button(_("启动独立模仿训练", "Start Independent Imitation Training"), key='imitation_train_start',
                disabled=not im_dataset or not im_model or im_model == 'None' or (im_resume and im_meta.get('training_stage') != 'imitation'),
                help=_("仅运行选定epoch的BC。输出 models/imitation/<run_id> 和独立TensorBoard；不自动接续主训练。",
                       "Runs only the requested BC epochs, writing models/imitation/<run_id> and separate TensorBoard logs; never auto-continues into PPO.")):
                if is_running:
                    st.error(_("请先停止当前托管任务。", "Stop the current managed task first."))
                else:
                    command = [sys.executable, 'main.py', 'imitate', 'train', '--dataset', im_dataset,
                        '--resume' if im_resume else '--init-from', im_model, '--epochs', str(im_epochs), '--batch-size', str(im_batch),
                        '--lr', str(im_lr), '--seed', str(im_train_seed), '--device', im_device, '--save-every', str(im_save)]
                    process = launch_managed_task(command)
                    st.success(_(f"独立 BC 任务 PID {process.pid}。", f"Independent BC task PID {process.pid}."))
            im_results = sorted(glob.glob('./models/imitation/**/result_*.json', recursive=True), key=os.path.getmtime, reverse=True)
            im_result = st.selectbox(_("训练报告", "Training Report"), im_results, key='imitation_result',
                help=_("每个阶段的拟合指标与最佳检查点，不是实战胜率。", "Fit metrics and selected checkpoints, not playing win rates."))
            if im_result and st.button(_("查看训练指标", "View Training Metrics"), key='imitation_metrics_show',
                help=_("只读报告；详细教师/提示分项见epoch_*.json，曲线在runs/imitation_<run_id>。", "Reads reports only; teacher/prompt breakdowns are in epoch_*.json, curves in runs/imitation_<run_id>.")):
                with open(im_result, encoding='utf-8') as stream:
                    result = json.load(stream)
                st.dataframe([{'epoch': row['epoch'], 'train_ce': row['train']['cross_entropy'], 'train_top1': row['train']['top1_accuracy'],
                    'validation_ce': row['validation']['cross_entropy'], 'validation_top1': row['validation']['top1_accuracy']} for row in result['history']],
                    hide_index=True, **REPLAY_DATAFRAME_WIDTH)
                st.caption(_("交叉熵越低表示越愿意选教师动作；Top1是动作一致率，不是胜率。", "Lower CE means greater probability on teacher actions; Top1 is action agreement, not win rate."))
        with im_eval_tab:
            st.write(_("此页实际运行模型对 WindBot，不更新权重。它与训练页的示范拟合验证不同，可使用已见教师做回归，也可用留出对手检查泛化。",
                       "Runs actual model-versus-WindBot games without weight updates. Unlike validation-example fit, this checks playing behavior against known regression opponents or held-out opponents."))
            im_eval_dataset = st.selectbox(_("提供构筑与来源的示范数据集", "Dataset Providing Builds & Provenance"), im_datasets, key='imitation_eval_dataset',
                help=_("读取记录中的执行器及实际构筑，不重新采集数据或训练。实际对局仍需要WindBot运行文件。", "Reads recorded executors/builds without collection or training; actual games still need WindBot runtime."))
            im_eval_model = st.selectbox(_("待评测模型", "Evaluation Candidate"), ['None'] + im_models, key='imitation_eval_model',
                help=_("兼容V4 PTH，可以是BC、原PPO或其他兼容模型。评测不修改文件。", "Compatible V4 PTH, including BC or PPO models; evaluation does not modify it."))
            im_baseline = st.selectbox(_("对照基线（可不选）", "Baseline (Optional)"), ['None'] + im_models, key='imitation_eval_baseline',
                help=_("选择模仿前模型可比较前后；候选/基线共用构筑、种子、策略和换边计划。", "Choose the pre-BC model to compare before/after; both use the same builds, seeds, policy and paired seats."))
            im_eval_role = st.radio(_("评测目的", "Evaluation Purpose"), ('regression', 'validation', 'test'), horizontal=True, key='imitation_eval_role',
                format_func=lambda v: {'regression': _("已知教师回归", "Known-Teacher Regression"), 'validation': _("留出验证", "Held-out Validation"), 'test': _("最终测试", "Final Test")}[v],
                help=_("回归可对训练过的教师检查进步，不宣称未见泛化。验证/测试使用准备时保留的集合；测试不应反复用于选模。",
                       "Regression checks progress against learned teachers without an unseen claim. Validation/test use reserved splits; do not repeatedly use final test for selection."))
            im_eval_executors = []
            if im_eval_role == 'regression':
                im_known = []
                if im_eval_dataset:
                    try:
                        with open(im_eval_dataset, encoding='utf-8') as stream:
                            im_known = sorted({name for entry in json.load(stream)['entries'] for name in entry.get('executors', [])})
                    except (OSError, ValueError, KeyError):
                        pass
                im_eval_executors = st.multiselect(_("回归对手执行器", "Regression Opponent Executors"), im_known, default=im_known[:1], key='imitation_eval_executors',
                    help=_("名单来自数据集，不需要额外读取执行器列表。回归使用执行器自带默认构筑，报告明确标注回归覆盖。",
                           "Names come from the dataset without catalog import. Regression uses paired default builds and is explicitly labeled regression."))
            im_eval_games = st.number_input(_("每个对手、每个模型座位的局数", "Games per Opponent per Model Seat"), 1, 1000, 5, key='imitation_eval_games',
                help=_("每个模型/对手总局数=此值×2；选择基线再×2。例如5意味着候选10局，另有基线时共20局。",
                       "Games per model/opponent equal this value times two; adding a baseline doubles total games. Five means ten candidate games, twenty with baseline."))
            im_eval_policy = st.selectbox(_("模型决策策略", "Model Decision Policy"), ('training', 'greedy', 'deployment'), key='imitation_eval_policy',
                help=_("training按T=1采样；greedy取最高概率；deployment使用下方温度。只影响模型，不影响WindBot。", "Training samples at T=1; greedy takes the highest logit; deployment uses the temperature below. WindBot is unaffected."))
            im_eval_temperature = st.number_input(_("部署采样温度", "Deployment Sampling Temperature"), 0.05, 5.0, 0.8,
                key='imitation_eval_temperature', disabled=im_eval_policy != 'deployment',
                help=_("仅deployment生效；较低更集中于高概率动作，较高更分散。", "Only affects deployment sampling: lower concentrates on high-probability actions; higher spreads choices."))
            im_eval_random = st.checkbox(_("随机生成本次评测开局计划", "Generate a Random Evaluation Schedule"), value=True, key='imitation_eval_random',
                help=_("随机计划仍由候选和基线共用并保存，可用其中seed复现。取消后输入固定种子。", "Candidate/baseline share the random schedule, which is saved with its seed for reuse. Disable to supply a fixed seed."))
            im_eval_seed = None if im_eval_random else int(st.number_input(_("评测 Core 起始种子", "Evaluation Core Starting Seed"), 0, 2**32-1, 10073,
                key='imitation_eval_seed', help=_("只控制Core，WindBot自身随机性不保证完全复现。", "Controls Core; WindBot RNG prevents guaranteed exact reproduction.")))
            im_eval_runtime = st.text_input(_("WindBot 运行文件（空为默认）", "WindBot Runtime (blank for default)"), key='imitation_eval_runtime',
                help=_("实际评测时才启动本地WindBot，不用于读取录像或BC训练。", "Starts local WindBot only for actual evaluation, not replay preparation or BC training."))
            im_eval_timeout = st.number_input(_("评测单局上限（秒）", "Evaluation Limit per Game (seconds)"), 1, 3600, 600, key='imitation_eval_timeout',
                help=_("超时记为异常，不算获胜或伪造平局。", "Timeouts are aborts, not wins or invented draws."))
            im_eval_replay = st.checkbox(_("保存全息录像", "Save Holographic Replays"), key='imitation_eval_replay',
                help=_("保存在该评测批次的replays目录，包含双方动作；增加文件体积。", "Saves both sides under this evaluation batch's replays directory, with extra storage."))
            im_eval_predictions = False
            if im_eval_replay:
                im_eval_predictions = st.checkbox(_("记录模型侧AI预测曲线", "Record Model AI Prediction Curves"), value=True,
                    key='imitation_eval_predictions', help=_("逐帧记录模型席的胜平负和预计剩余事件数。新风格头根据本席可见的卡片逐帧预测对手开局构筑，旧风格头只在本席出招时记录误差。BC 监督动作，共享表示的变化也会影响预测。启用后增加 CPU 推理耗时。",
                        "Records model-side outcome and remaining-event predictions on each frame. New style heads estimate the opponent’s opening deck from cards visible to each seat on every frame. Legacy heads record errors only at that seat’s decisions. BC supervises actions, and changes to shared features can shift predictions. Recording adds CPU inference time."))
            if st.button(_("启动对局评测（不学习）", "Run Playing Evaluation (No Learning)"), key='imitation_eval_start',
                disabled=not im_eval_dataset or not im_eval_model or im_eval_model == 'None' or (im_eval_role == 'regression' and not im_eval_executors),
                help=_("候选和基线分别运行同一计划，输出胜负、异常与描述性区间。不会修改权重或回流示范训练。", "Runs the shared schedule for candidate/baseline, reporting outcomes, aborts and descriptive intervals. No weight updates or demonstration ingestion.")):
                if is_running:
                    st.error(_("请先停止当前托管任务。", "Stop the current managed task first."))
                else:
                    import uuid
                    output = './replay_data/imitation/evaluation_' + uuid.uuid4().hex
                    command = [sys.executable, 'main.py', 'imitate', 'evaluate', '--dataset', im_eval_dataset,
                        '--checkpoint', im_eval_model, '--output', output, '--split', 'validation' if im_eval_role == 'regression' else im_eval_role,
                        '--games-per-seat', str(im_eval_games), '--policy-mode', im_eval_policy, '--temperature', str(im_eval_temperature),
                        '--timeout', str(im_eval_timeout)]
                    for name in im_eval_executors:
                        command.extend(['--executor', name])
                    if im_eval_seed is not None:
                        command.extend(['--seed', str(im_eval_seed)])
                    if im_baseline != 'None':
                        command.extend(['--baseline', im_baseline])
                    if im_eval_runtime:
                        command.extend(['--runtime', im_eval_runtime])
                    if im_eval_replay:
                        command.append('--record-replay')
                        command.append('--record-evaluations' if im_eval_predictions else '--no-record-evaluations')
                    process = launch_managed_task(command)
                    st.success(_(f"评测 PID {process.pid}；批次 {output}", f"Evaluation PID {process.pid}; batch {output}"))
            im_eval_reports = sorted(glob.glob('./replay_data/imitation/**/evaluation.json', recursive=True), key=os.path.getmtime, reverse=True)
            im_eval_report = st.selectbox(_("对局评测报告", "Playing Evaluation Report"), im_eval_reports, key='imitation_eval_report',
                help=_("查看已完成局的胜负与异常数；这是实际对局统计，与动作一致率不同。", "Shows completed-game outcomes and aborts, distinct from action agreement."))
            if im_eval_report and st.button(_("查看评测结果", "View Evaluation Results"), key='imitation_eval_show',
                help=_("只读已有evaluation.json，不重跑对局。", "Reads saved evaluation.json without running games again.")):
                with open(im_eval_report, encoding='utf-8') as stream:
                    st.json(json.load(stream))

    # --- 🛠️ 规则自检测试舱 ---
    with tab_selfcheck:
        st.markdown("### " + _("🛠️ 核心规则系统与环境压测", "🛠️ Core Rules & Environment Stress Test"))
        sc_mode = st.radio(_("自检对手", "Self-Check Bots"), ["rule", "windbot"], key="selfcheck_mode",
            horizontal=True, format_func=lambda mode: "RuleBot" if mode == "rule" else "WindBot",
            help=_("RuleBot保持原有随机池自对决；WindBot使用上游固定构筑，检查外部协议桥和Core解析，不加载神经网络、不进行PPO或模仿学习。",
                   "RuleBot keeps random-pool self-play. WindBot uses fixed upstream decks to check the external bridge and Core parsing, without neural models, PPO or imitation learning."))
        st.info(_("RuleBot适合快速规则压测；WindBot可对WindBot或镜像RuleBot，逐局隔离并保存原始捕获。两种方式速度不可直接比较。",
                  "RuleBot provides fast rules stress tests. WindBot can face another WindBot or mirrored RuleBot, with isolated sessions and raw captures. Their speeds are not directly comparable."))
        
        c_check, c_run = st.columns([1, 1])
        with c_check:
            st.markdown("**🔍 运行环境基准探测**")
            import platform
            dll_name = "ocgcore.dll" if platform.system() == "Windows" else "ocgcore.so"
            st.write(f"⚙️ 核心引擎 (`{dll_name}`): ", "✅ 存在" if os.path.exists(f"./{dll_name}") else "❌ 缺失")
            st.write("🗃️ 卡片数据库 (`cards.cdb`): ", "✅ 存在" if os.path.exists("./cards.cdb") else "❌ 缺失")
            st.write("📜 脚本目录 (`./script/`): ", "✅ 存在" if os.path.exists("./script") else "❌ 缺失")
        
        with c_run:
            sc_options = []
            sc_inspection = {}
            if sc_mode == "windbot":
                sc_runtime = st.text_input(_("WindBot运行文件（空为自动）", "WindBot Runtime (blank for automatic)"),
                    key="selfcheck_runtime", help=_("自动适配Windows/Linux，复用已安装运行环境，不在测试时下载或编译。", "Uses the installed Windows/Linux runtime automatically, without downloads or compilation."))
                if st.button(_("读取 / 刷新兼容执行器", "Read / Refresh Compatible Executors"), key="selfcheck_refresh",
                        help=_("检查运行前置及主/额外构筑的卡库、精确词表兼容性，不启动对局。", "Checks prerequisites and main/extra deck compatibility with CDB and exact vocabulary without starting games.")):
                    try:
                        from integrations.windbot.runtime import inspect_runtime
                        from integrations.windbot.training import training_catalog
                        st.session_state.selfcheck_inspection = inspect_runtime(sc_runtime)
                        st.session_state.selfcheck_catalog = training_catalog()
                        st.session_state.selfcheck_checked_runtime = sc_runtime
                    except (ImportError, OSError, RuntimeError, ValueError) as error:
                        st.session_state.selfcheck_inspection = {}
                        st.session_state.selfcheck_catalog = {}
                        st.error(_(f"WindBot不可用：{error}", f"WindBot unavailable: {error}"))
                if st.session_state.get("selfcheck_checked_runtime") == sc_runtime:
                    sc_inspection = st.session_state.get("selfcheck_inspection", {})
                    sc_options = sorted(st.session_state.get("selfcheck_catalog", {}))
                if sc_inspection and not sc_inspection.get("runtime_ready"):
                    st.error(sc_inspection.get("runtime_error", "WindBot runtime unavailable"))
                if not sc_options:
                    st.info(_("请先读取兼容执行器；可选组件缺失时仍可使用RuleBot自检。", "Read compatible executors first; RuleBot self-check remains available without the optional module."))
                else:
                    for selection_key in ("selfcheck_executor", "selfcheck_second"):
                        if st.session_state.get(selection_key) not in sc_options:
                            st.session_state[selection_key] = "Blue-Eyes" if "Blue-Eyes" in sc_options else sc_options[0]
                sc_executor = st.selectbox(_("WindBot执行器", "WindBot Executor"), sc_options, key="selfcheck_executor",
                    help=_("使用执行器配套固定卡组；不会随机替换WindBot卡组。", "Uses the executor's fixed upstream deck without random replacements."))
                sc_other = st.radio(_("另一侧", "Other Side"), ["windbot", "rule"], key="selfcheck_other", horizontal=True,
                    format_func=lambda kind: "WindBot" if kind == "windbot" else "RuleBot",
                    help=_("双WindBot可分别选择执行器；RuleBot使用第一侧WindBot的镜像构筑。", "Two WindBots may use different executors; RuleBot uses a mirror of the first WindBot deck."))
                sc_second = None
                if sc_other == "windbot":
                    sc_second = st.selectbox(_("另一侧WindBot执行器", "Other WindBot Executor"), sc_options, key="selfcheck_second",
                        help=_("可选择与第一侧相同或其他兼容执行器。", "Choose the same executor as the first side or another compatible executor."))
                sc_seat = st.selectbox(_("第一侧WindBot座位", "First WindBot Seat"), [1, 0], key="selfcheck_seat",
                    format_func=lambda seat: f"P{seat}", help=_("当前受控Core对局P0先手，P1后手。", "Controlled Core games start with P0, followed by P1."))
                sc_timeout = st.number_input(_("单局时间上限（秒）", "Game Timeout (seconds)"), min_value=1, max_value=3600, value=600,
                    key="selfcheck_timeout", help=_("超时或外部协议失败会终止本批，不替换对手或伪造胜负。", "Timeouts and external protocol failures stop the batch without substituting opponents or inventing outcomes."))
                sc_verify = st.checkbox(_("终局后独立重放校验", "Verify by Independent Replay"), key="selfcheck_verify",
                    help=_("额外重跑Core以比较原始输出与响应，耗时增加；未勾选仍保存原始捕获。", "Re-runs Core to compare raw output and responses at extra cost. Raw captures are saved either way."))
                sc_record = st.checkbox(_("保存全息回放", "Save Holographic Replay"), key="selfcheck_record",
                    help=_("保存双方操作到ai_thoughts；规则机器人没有模型胜率预测。", "Saves both sides' actions to ai_thoughts; rule bots have no model win predictions."))
            else:
                sc_player_view_audit = st.checkbox(_("原生 / 玩家观测对照（默认关闭）", "Native / Player Observation Comparison (off by default)"),
                    value=False, key="selfcheck_player_view_audit",
                    help=_("检查玩家端收到的信息与本地训练观测有哪些差异，供在线接入排查使用。报告在“存储与日志仓库 → 运行诊断”查看。比较会使自检变慢，普通卡组或规则压测无需开启",
                           "Checks differences between player-side information and local training observations when investigating online integration. View reports under Storage & Logs → Runtime Diagnostics. Comparisons slow down self-checks; leave this off for normal deck or rules testing"))
                sc_player_view_checks = st.number_input(_("每局观测对照点上限", "Maximum Comparison Points per Game"),
                    min_value=1, max_value=256, value=32, key="selfcheck_player_view_checks", disabled=not sc_player_view_audit,
                    help=_("每局最多比较多少个决策点，双方合计，默认32个。调大可检查更长的对局过程，但自检耗时也会增加；达到数量后，对局继续进行",
                           "Maximum decision points compared per game across both players; the default is 32. Increase it to inspect a longer portion of the game at additional cost. The game continues after this limit"))
            sc_num = st.number_input(_("极端压测局数", "Number of Games"), min_value=1,
                max_value=100 if sc_mode == "windbot" else 100000, value=50, step=1, key=f"selfcheck_games_{sc_mode}",
                help=_("WindBot每批1～100局，RuleBot沿用普通随机池。Core开局默认随机，实际种子记录在日志和捕获中。", "WindBot batches support 1–100 games; RuleBot uses the normal pool. Core starts are random by default and recorded in logs/captures."))
            if st.button("🚀 " + _("启动自检压测", "Start Self-Check"), key="selfcheck_start", type="primary", **REPLAY_BUTTON_WIDTH):
                if is_running:
                    st.error(_("⚠️ 请先终止当前任务！", "⚠️ Stop current task first!"))
                elif sc_mode == "windbot" and (not sc_executor or not sc_inspection.get("runtime_ready")
                        or (sc_other == "windbot" and not sc_second)):
                    st.error(_("请先读取可用运行环境与兼容执行器。", "Read a ready runtime and compatible executors first."))
                else:
                    if sc_mode == "rule":
                        cmd = [sys.executable, "main.py", "play", "-n", str(sc_num)]
                        if sc_player_view_audit:
                            cmd.extend(["--player-view-audit", "--player-view-audit-checks", str(sc_player_view_checks)])
                    else:
                        cmd = [sys.executable, "main.py", "windbot", "--executor", sc_executor,
                            "--games", str(sc_num), "--windbot-seat", str(sc_seat), "--timeout", str(sc_timeout)]
                        if sc_runtime: cmd.extend(["--runtime", sc_runtime])
                        if sc_second: cmd.extend(["--opponent-executor", sc_second])
                        if sc_verify: cmd.append("--verify")
                        if sc_record: cmd.append("--record-replay")
                    p = launch_managed_task(cmd)
                    st.success(_(f"自检压测启动 (PID: {p.pid})！", f"Self-Check started (PID: {p.pid})!"))
                    time.sleep(0.5)
                    st.rerun()

    st.divider()
    
    # --- 终端日志全息映射 (滚动 + 自动刷新版) ---
    st.divider()
    
    # --- 终端日志全息映射 ---
    col_log, col_btn_manual, col_btn_auto = st.columns([6, 2, 2])
    with col_log:
        st.subheader("📝 " + _("实时终端映射 (Live Logs)", "Live Logs"))
    with col_btn_manual:
        if st.button("🔄 " + _("手动刷新", "Refresh"), **REPLAY_BUTTON_WIDTH):
            pass # 点击触发 Rerun
    with col_btn_auto:
        auto_refresh = st.toggle("⏱️ " + _("自动刷新", "Auto"), value=False)

    # 🌟 修改：抓取所有的 log 文件，不局限于 Trainer
    log_files = glob.glob("./system_logs/*.log")
    if log_files:
        latest_log = max(log_files, key=os.path.getmtime)
        
        # 🌟 补回丢失的控制器栏位，定义 display_limit
        c_info, c_limit = st.columns([8, 2])
        with c_info:
            st.caption(_(f"正在监视文件: `{latest_log}`", f"Monitoring: `{latest_log}`"))
        with c_limit:
            display_limit = st.selectbox(
                _("左侧显示行数", "Display Lines"), 
                [500, 1000, 3000, 5000, 10000], 
                index=0, 
                help=_("调大可看更早的完整上下文，但前端浏览器可能会变卡", "Increase to see older context, but may lag browser")
            )
        
        try:
            with open(latest_log, "r", encoding="utf-8", errors="ignore") as f:
                # 🚀 性能革命：绝对禁止用 readlines() 吞入动辄几十MB的整个文件！
                # 使用 deque 在底层极速截取最后 30000 行
                # 彻底解决 WebUI 刷新导致的 CPU 100% 卡死和 C++ 引擎内存越界问题！
                lines = list(deque(f, maxlen=30000))
                
                # 根据用户在右上角的选择动态切片
                display_lines = lines[-display_limit:] if len(lines) > display_limit else lines
                log_text = "".join(display_lines)
                
                # --- 🚨 错误自动提纯引擎 (高性能优化版) ---
                error_lines = []
                # 转为元组，匹配速度更快
                keywords = ("🚨", "❌", "Error", "Exception", "Traceback", "死循环", "熔断")
                
                # 🛡️ 防御性编程：只扫描最后 20000 行。
                # 即使是老日志，也不会导致 while 循环把 CPU 撑爆
                scan_lines = lines[-20000:] if len(lines) > 20000 else lines
                scan_offset = len(lines) - len(scan_lines)
                
                i = 0
                while i < len(scan_lines):
                    # 高速匹配
                    if any(kw in scan_lines[i] for kw in keywords):
                        start = max(0, i - 5)
                        end = min(len(scan_lines), i + 11)
                        block = "".join(scan_lines[start:end])
                        actual_line_num = scan_offset + i + 1
                        error_lines.append(f"--- Line {actual_line_num} Context ---\n{block}")
                        i = end
                    else:
                        i += 1
                        
                if len(error_lines) > 30:
                    error_lines = ["... " + _("(错误过多，仅展示最近 30 个)", "(Too many errors, showing last 30)") + " ...\n"] + error_lines[-30:]
                    
                error_text = "\n\n".join(error_lines)
                # --------------------------------
            
            # 🌟 核心升级：日志双列视图 (左侧完整，右侧提纯)
            log_col1, log_col2 = st.columns([6, 4])
            
            with log_col1:
                # [修复 4] 添加中英双语切换
                st.markdown("**📜 " + _("完整终端日志 (Full Logs)", "Full Terminal Logs") + "**")
                with st.container(height=550):
                    st.code(log_text, language="bash")
                    
            with log_col2:
                # [修复 4] 添加中英双语切换
                st.markdown("**🚨 " + _("异常警报分离器 (Alerts Extraction)", "Alerts Extraction") + "**")
                with st.container(height=550):
                    if error_lines:
                        # 用红色醒目标注
                        st.error(_("检测到严重的报错或异常！(已过滤常规 Retry)", "Critical errors detected! (Normal retries filtered)"))
                        st.code(error_text, language="bash")
                    else:
                        st.success(_("✅ 全局扫描未检测到严重报错。一切平稳！", "✅ No critical errors detected in the entire log. All good!"))
                
        except Exception as e:
            st.error(_(f"读取日志失败: {e}", f"Failed to read logs: {e}"))
    else:
        st.info(_("暂无日志文件生成。请点击上方的启动按钮。", "No logs generated yet. Click start above."))

    # 🌟 自动刷新引擎 (放在文件最末尾)
    if auto_refresh:
        import time
        time.sleep(2) # 每 2 秒刷新一次
        st.rerun()

# ==========================================
# 🔄 模块三：资源同步中枢 (带版本检测与日志阅读器)
# ==========================================
elif menu == _("🔄 资源同步中枢", "🔄 Update Manager"):
    st.title(_("🌐 核心数据与代码同步", "🌐 Data & Core Sync"))
    
    # 顶部状态栏
    c_ver1, c_ver2 = st.columns(2)
    c_ver1.info(f"📌 **{_('本地当前版本', 'Local Version')}**: `v{LOCAL_VERSION}`")
    if has_critical_update: c_ver2.error(f"✨ **{_('云端最新版本', 'Remote Version')}**: `v{remote_version}` ({_('强烈建议更新', 'Update Recommended')})")
    elif has_patch_update: c_ver2.warning(f"🔧 **{_('云端最新版本', 'Remote Version')}**: `v{remote_version}` ({_('可选热修复', 'Optional Patch')})")
    else: c_ver2.success(f"✅ **{_('云端最新版本', 'Remote Version')}**: `v{remote_version}` ({_('已是最新', 'Up to date')})")

    st.write("")
    
    tab_sync, tab_vocab, tab_onnx_update, tab_changelog = st.tabs([
        _("🔄 同步控制台", "🔄 Sync Dashboard"),
        _("🆔 本地/自制卡词表", "🆔 Local/Custom Card Vocabulary"),
        _("🔁 ONNX 引擎更新", "🔁 ONNX Engine Update"),
        _("📜 更新日志", "📜 Changelog")
    ])
    
    with tab_onnx_update:
        render_onnx_updates()

    with tab_sync:
        st.markdown(_("从官方与萌卡仓库拉取最新的环境依赖，确保您的 AI 掌握最新的卡片效果与规则。", 
                      "Fetch latest databases and Lua scripts to keep your AI up to date."))
        sync_mirror = render_github_mirror("sync_github_mirror")
        
        with st.form("update_form"):
            st.subheader(_("选择同步目标", "Select Sync Targets"))
            c_core = st.checkbox(_("🔄 更新 Galatea 核心代码 (Git Pull)", "Sync Core Code (Git Pull)"), value=has_critical_update, 
                                 help=_("从 GitHub 拉取最新的框架 Python 代码。", "Pull the latest framework Python code from GitHub."))
            c_data = st.checkbox(_("🃏 更新 CDB、精确词表与官方 Lua 脚本", "Sync CDB, Exact Vocabulary & Scripts"), value=True,
                                 help=_("从萌卡拉取 cards.cdb，从 Galatea 仓库同步跨机器唯一的 card_vocab.json，并同步官方脚本。", "Fetch cards.cdb from MyCard, the cross-machine authoritative card_vocab.json from Galatea, and Lua scripts from the official repository."))
            
            st.subheader(_("高级选项", "Advanced Options"))
            t_repo = st.text_input(_("脚本仓库源 (留空为官方)", "Script Repo Source"), value="default")
            t_cdb_url = st.text_input(
                _("CDB 文件源 URL", "CDB File Source URL"),
                value=MOCKA_CDB_URL,
                help=_("默认使用萌卡中文 cards.cdb；可改为自建的 HTTP/HTTPS 文件源。", "Defaults to the MyCard Chinese cards.cdb; may be replaced with a custom HTTP/HTTPS file source."),
            )
            t_vocab_url = st.text_input(
                _("词表仓库/文件源 URL", "Vocabulary Repository/File URL"),
                value=CARD_VOCAB_URL,
                help=_("既可填写 card_vocab.json 直链，也可填写包含该文件的 GitHub 仓库地址。", "Accepts either a direct card_vocab.json URL or a GitHub repository containing it."),
            )
            c_force = st.checkbox(_("⚠️ 覆盖模式 (强制覆盖本地修改)", "Force Overwrite"), value=False)
            
            if st.form_submit_button("🚀 " + _("立即开始同步", "Start Synchronization"), type="primary", **get_stretch_width_args(st.form_submit_button)):
                if not c_core and not c_data:
                    st.warning(_("请至少勾选一个同步目标！", "Please select at least one target!"))
                else:
                    cmd = [sys.executable, "main.py", "update"]
                    cmd.extend(["--github-mirror", sync_mirror])
                    if c_core: cmd.append("--core")
                    if c_data: cmd.append("--data")
                    if t_repo != "default": cmd.extend(["--repo", t_repo])
                    if c_data:
                        cmd.extend(["--cdb-url", t_cdb_url])
                        cmd.extend(["--card-vocab-url", t_vocab_url])
                    if c_force: cmd.append("--force")
                    
                    with st.spinner(_("⏳ 正在全力同步中，这可能需要几分钟时间，请勿刷新页面...", "⏳ Syncing... Please wait.")):
                        try:
                            custom_env = os.environ.copy()
                            custom_env["PYTHONIOENCODING"] = "utf-8"
                            result = subprocess.run(cmd, capture_output=True, text=True, check=False, encoding='utf-8', env=custom_env)
                            
                            if c_data:
                                st.session_state.pop("deck_compatibility_audit", None)
                            if result.returncode == 0:
                                st.success(_("✅ 同步完成！建议重启整个系统以加载最新代码。", "✅ Synchronization Complete! Restart recommended."))
                            else:
                                st.error(_("⚠️ 同步遇到问题，请查看下方日志：", "⚠️ Sync encountered issues:"))
                            
                            import re
                            ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
                            clean_log = ansi_escape.sub('', result.stdout + "\n" + result.stderr)
                            st.code(clean_log, language="bash")
                            
                        except Exception as e:
                            st.error(f"执行失败: {e}")

    with tab_vocab:
        st.markdown("### " + _("本地精确词表追加", "Append Local Exact Vocabulary"))
        st.error(_(
            "⚠️ 自制卡会永久占用新的词表编号。不同机器若以不同顺序追加会形成不可自动合并的词表分叉；更新后必须备份并向训练、竞技场与部署端分发同一份 card_vocab.json。已有较短 V4 前缀模型仍可加载，但不能与分叉词表混用。",
            "⚠️ Custom cards permanently consume new vocabulary IDs. Appending in a different order on another machine creates a vocabulary fork that cannot be merged automatically. Back up and distribute the same card_vocab.json to training, Arena, and deployment systems. Existing shorter-prefix V4 models remain loadable, but forked vocabularies must never be mixed.",
        ))
        # 确认框必须即时刷新，表单内的勾选不会重新计算按钮禁用状态
        with st.container():
            local_cdb_path = st.text_input(
                _("本地 CDB 路径", "Local CDB Path"),
                value=os.path.join(PROJECT_ROOT, "cards.cdb"),
                help=_("可指向含自制卡的 SQLite cards.cdb；只读取 datas.id，不会修改数据库。", "May point to a SQLite cards.cdb containing custom cards; only datas.id is read and the database is never modified."),
            )
            local_vocab_path = os.path.join(PROJECT_ROOT, "card_vocab.json")
            st.caption(_("目标词表固定为项目协议资产：", "Target is fixed to the project protocol asset:"))
            st.code(local_vocab_path, language=None)
            confirm_local_vocab = st.checkbox(_(
                "我已理解词表只追加和跨机器一致性要求",
                "I understand the append-only and cross-machine identity requirements",
            ), key="local_vocab_confirm", help=_("勾选后启用追加按钮；不会自动修改词表，仍需点击按钮。", "Enables the append button without changing the vocabulary; click the button to run."))
            run_local_vocab = st.button(
                "🆔 " + _("检查并追加新卡", "Check and Append New Cards"),
                type="primary",
                key="local_vocab_start",
                **REPLAY_BUTTON_WIDTH,
                disabled=not confirm_local_vocab,
            )

        if run_local_vocab:
            cmd = [
                sys.executable,
                "main.py",
                "vocab",
                "--cdb",
                local_cdb_path,
                "--output",
                local_vocab_path,
            ]
            with st.spinner(_("正在校验并只追加新卡编号...", "Validating and appending new card IDs...")):
                custom_env = os.environ.copy()
                custom_env["PYTHONIOENCODING"] = "utf-8"
                vocab_result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    encoding="utf-8",
                    env=custom_env,
                )
            if vocab_result.returncode == 0:
                st.session_state.pop("deck_compatibility_audit", None)

        # 从已落盘的词表计算卡数与待追加示例
        try:
            from card_vocab import (
                find_card_vocabulary_cdb_gaps,
                load_card_vocabulary,
            )
            current_vocabulary = load_card_vocabulary(local_vocab_path)
            missing_codes = find_card_vocabulary_cdb_gaps(
                current_vocabulary,
                local_cdb_path,
            )
            metric_vocab, metric_missing = st.columns(2)
            metric_vocab.metric(
                _("当前词表卡数", "Current Vocabulary Cards"),
                f"{current_vocabulary.card_count}/{current_vocabulary.capacity}",
            )
            metric_missing.metric(
                _("CDB 待追加卡数", "CDB Cards to Append"),
                len(missing_codes),
            )
            if missing_codes:
                st.caption(_(
                    "待追加示例：" + ", ".join(str(code) for code in missing_codes[:12]),
                    "Pending sample: " + ", ".join(str(code) for code in missing_codes[:12]),
                ))
        except Exception as error:
            st.warning(_(
                f"当前路径预检失败：{error}",
                f"Path preflight failed: {error}",
            ))

        if run_local_vocab:
            output = vocab_result.stdout + "\n" + vocab_result.stderr
            if vocab_result.returncode == 0:
                st.success(_("✅ 本地词表更新完成。", "✅ Local vocabulary update completed."))
            else:
                st.error(_("❌ 本地词表更新失败，原文件保持不变。", "❌ Local vocabulary update failed; the original file is unchanged."))
            st.code(output.strip(), language="bash")

    with tab_changelog:
        st.markdown("### " + _("📝 版本更新日志", "📝 Release Notes"))
        
        # 智能判定读取中文还是英文文档
        doc_filename = "changelog.md" if lang == "🇨🇳 中文" else "changelog_en.md"
        doc_path = os.path.join(".", "docs", doc_filename)
        
        if os.path.exists(doc_path):
            try:
                with open(doc_path, 'r', encoding='utf-8') as f:
                    markdown_content = f.read()
                
                # 用一个带边框的容器装起来，显得更正式
                with st.container(border=True):
                    st.markdown(markdown_content, unsafe_allow_html=True)
            except Exception as e:
                st.error(_(f"读取日志文件失败: {e}", f"Failed to read changelog: {e}"))
        else:
            st.info(_(f"未找到日志文件: `{doc_path}`。您可以去 GitHub 仓库查看最新变更。", 
                      f"Changelog file not found: `{doc_path}`. Please check the GitHub repository."))

# ==========================================
# 🧠 模块四：语义知识库引擎
# ==========================================
elif menu == _("🧠 语义知识库引擎", "🧠 Semantic KB Engine"):
    st.title(_("🧠 语义知识库引擎", "🧠 Semantic KB Engine"))
    st.markdown(_("将 Lua 脚本降维提纯，生成供神经网络食用的高维特征字典。", 
                  "Compress Lua scripts into high-dimensional semantic features for neural networks."))
    
    semantic_view_directory = st.text_input(_("语义资产目录（查看/构建目标）", "Semantic Asset Directory (View/Build Target)"), value=".")
    st.info(_("使用下方同步或本地更新即可维护语义库。兼容的更新可供已有模型继续使用和训练；兼容性记录自动维护，无需手工编辑JSON。请先结束正在运行的训练，再更新语义资产",
              "Use sync or local update below to maintain the semantic library. Existing models can use compatible updates and continue training. Compatibility records are maintained automatically; no manual JSON editing is needed. Finish active training before updating assets"))
    tab_exec, tab_hash, tab_card, tab_quality, tab_audit = st.tabs([
        _("⚙️ 执行中枢", "⚙️ Execution Hub"),
        _("🧬 特殊效果图鉴", "🧬 Custom Hash Explorer"),
        _("🔍 单卡语义解剖", "🔍 Card Semantic Viewer"),
        _("📊 代码语义质量", "📊 Code Semantic Quality"),
        _("🧪 V3 观测审计", "🧪 V3 Observation Audit"),
    ])
    
    # --- 1. 执行中枢 ---
    with tab_exec:
        st.markdown("### " + _("扫描与构建", "Scan & Build"))
        semantic_mirror = render_github_mirror("semantic_github_mirror")
        with st.form("parse_form"):
            st.info(_("一键扫描 `./script` 目录下的所有 Lua 脚本，利用正则与降维算法提取出所有卡片的动作条件与种类。", 
                      "Scan all Lua scripts to extract semantic requirements and categories."))
            p_clear = st.checkbox(_("🧨 物理清空本地旧数据 (--clear)", "Clear Local KB"), value=False,
                                  help=_("删除本地效果知识库、Hash报告和代码向量，供全量重建使用。已有模型使用的标签编号记录会保留，无需手工恢复", "Deletes the local effect library, Hash report and code vectors for a full rebuild. Label-ID records used by existing models are retained automatically"))
            p_sync = st.checkbox(_("🌐 仅同步远程语义资产 (--sync)", "Sync Remote Semantic Assets Only"), value=False,
                                 help=_("从远程仓库下载语义库及配套向量、生成记录和兼容性记录。适合直接使用已发布的语义库；不扫描本地Lua脚本", "Downloads the semantic library and its vectors, generation records and compatibility records. Use this to install a published library without scanning local Lua scripts"))
            p_local_update = st.checkbox(_("🧬 本地提取/接续语义 (--local-update)", "Extract/Continue Local Semantics"), value=False,
                                         help=_("扫描本地Lua脚本，更新新增或改动的卡片效果，并复用没有变化的语义数据。适合更新脚本或导入自制卡后使用；缺少可复用的生成记录时会重新生成向量", "Scans local Lua scripts, updates new or changed effects and reuses unchanged semantic data. Use after script updates or custom-card imports. Vectors are regenerated when reusable generation records are missing"))
            p_url = st.text_input(
                _("远程基座仓库 URL", "Remote Base Repository URL"),
                value=DEFAULT_SEMANTIC_REPOSITORY_URL,
                help=_("默认填写仓库地址；仍兼容旧式 knowledge_base.json Raw 直链。", "Repository URLs are preferred; legacy raw knowledge_base.json links remain supported."),
            )
            st.caption(_(
                "执行规则：同步只负责下载；本地更新始终自动接续。勾选物理清空且不勾选同步时，本地更新会从零构建；其他本地更新组合均从现有或刚同步的资产接续。",
                "Rules: sync only downloads; local update always continues automatically. Clear + local update without sync rebuilds from scratch; every other local-update combination continues from existing or freshly synchronized assets.",
            ))
            
            if st.form_submit_button("🧠 " + _("开始提取卡片语义", "Start Semantic Parsing"), **get_stretch_width_args(st.form_submit_button)):
                if not p_sync and not p_local_update:
                    st.warning(_("请至少选择远程同步或本地提取/接续。", "Select remote sync and/or local extraction/continuation."))
                else:
                    cmd = [sys.executable, "main.py", "parse", "--output", os.path.join(semantic_view_directory, "knowledge_base.json")]
                    if p_clear: cmd.append("--clear")
                    if p_sync:
                        cmd.append("--sync")
                        if p_url: cmd.extend(["--remote_url", p_url])
                        cmd.extend(["--github-mirror", semantic_mirror])
                    if p_local_update: cmd.append("--local-update")

                    with st.spinner(_("⏳ 正在执行所选语义资产操作，请耐心等待...", "⏳ Running the selected semantic asset operations...")):
                        try:
                            custom_env = os.environ.copy()
                            custom_env["PYTHONIOENCODING"] = "utf-8"
                            result = subprocess.run(cmd, capture_output=True, text=True, check=False, encoding='utf-8', env=custom_env)

                            import re
                            ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
                            clean_log = ansi_escape.sub('', result.stdout + "\n" + result.stderr)

                            if result.returncode == 0:
                                st.success(_("✅ 语义资产操作完成！", "✅ Semantic asset operation complete!"))
                            else:
                                st.error(_("⚠️ 语义资产操作遇到异常：", "⚠️ Semantic asset operation encountered issues:"))
                            st.code(clean_log, language="bash")
                        except Exception as e:
                            st.error(f"执行失败: {e}")

    # --- 2. 特殊效果图鉴 ---
    with tab_hash:
        st.markdown("### " + _("共用底层逻辑探测仪", "Shared Logic Detector"))
        hash_file = os.path.join(semantic_view_directory, "hash_mapping_report.json")
        if os.path.exists(hash_file):
            with open(hash_file, 'r', encoding='utf-8') as f:
                hash_data = json.load(f)
            
            if hash_data:
                # 按共用这张卡的数量从大到小排序
                hash_keys = sorted(list(hash_data.keys()), key=lambda k: len(hash_data[k]["cards"]), reverse=True)
                
                # 提取格式供展示
                display_options = [f"{k} ({_('共用卡数:', 'Shared Cards:')} {len(hash_data[k]['cards'])})" for k in hash_keys]
                selected_idx = st.selectbox(_("选择降维 Hash 标签查看", "Select Custom Hash Tag"), range(len(display_options)), format_func=lambda x: display_options[x])
                
                if selected_idx is not None:
                    selected_hash = hash_keys[selected_idx]
                    h_info = hash_data[selected_hash]
                    
                    c1, c2 = st.columns([1, 1])
                    with c1:
                        st.markdown(f"**🛠️ {_('极致压缩提取的底层逻辑 (机器码):', 'Compressed Lua Logic:')}**")
                        st.code(h_info.get("sample_code", "N/A"), language="lua")
                    
                    with c2:
                        st.markdown(f"**🔗 {_('共用此逻辑的卡片族群', 'Cards sharing this logic')} (Total: {len(h_info['cards'])}):**")
                        # 格式化输出带名称的卡片列表
                        card_displays = []
                        for cl in h_info["cards"]:
                            c_id = cl.split('_')[0]
                            # 使用强绑定的 UI 专属 DB 读取
                            c_name = card_db_ui.get_card_name(int(c_id)) 
                            # 如果实在查不到(比如是先行卡/未同步)，给个干净的占位符
                            if c_name.startswith("Code "): c_name = "未收录卡片"
                            
                            ygocdb_link = f"https://ygocdb.com/card/{c_id}"
                            card_displays.append(f"- **{c_name}** (`{c_id}`) → [🌐 百鸽 YGOCDB]({ygocdb_link}) *(Slot: {cl.split('_')[1]})*")
                        
                        with st.container(height=400):
                            st.markdown("\n".join(card_displays))
            else:
                st.info(_("映射表为空。", "Hash mapping report is empty."))
        else:
            st.info(_("请先在 [执行中枢] 提取语义数据。", "Please run the parser in Execution Hub first."))

    # --- 3. 单卡语义解剖 ---
    with tab_card:
        st.markdown("### " + _("AI 视觉下的单卡解剖", "AI Vision Semantic Viewer"))
        kb_file = os.path.join(semantic_view_directory, "knowledge_base.json")
        if os.path.exists(kb_file):
            with open(kb_file, 'r', encoding='utf-8') as f:
                kb_data = json.load(f)
                
            search_id = st.text_input(_("输入 8 位卡片密码 (Code) 进行搜索", "Enter 8-digit Card Code"), placeholder="例如: 14558127")
            if search_id:
                if search_id in kb_data:
                    c_name = card_db_ui.get_card_name(int(search_id))
                    st.success(f"**{c_name}** (`{search_id}`)")
                    st.markdown(f"🔗 **[点击此处在 百鸽 (YGOCDB) 中查看卡图与详细裁定](https://ygocdb.com/card/{search_id})** *(鸣谢: YGOCDB)*")
                    st.json(kb_data[search_id])
                else:
                    st.warning(_("知识库中未找到该卡片的独立效果，这可能是一张白板怪兽，或脚本极其特殊。", "Card not found in Knowledge Base. It might be a Normal Monster or has no extractable effects."))
        else:
            st.info(_("请先在 [执行中枢] 提取语义数据。", "Please run the parser in Execution Hub first."))

    with tab_quality:
        st.info(_("只读检查文件/来源摘要、编码器身份、分块覆盖和重复向量；只在点击按钮时执行，不参与训练。重复向量不自动等同于错误。", "Read-only file/source hashes, encoder identity, chunk coverage and repeated vectors. Runs only on request, outside training. Repeated vectors alone do not prove an error."))
        if st.button(_("检查代码语义质量", "Inspect Code Semantic Quality"), key="code_semantic_quality", **REPLAY_BUTTON_WIDTH):
            try:
                from semantic_assets import audit_code_semantic_quality
                quality = audit_code_semantic_quality(semantic_view_directory)
                first, second, third = st.columns(3)
                first.metric(_("效果槽", "Effect Slots"), quality['effect_slots'])
                second.metric(_("不同向量", "Distinct Vectors"), quality['distinct_vectors'])
                third.metric(_("最大相同向量组", "Largest Identical Group"), quality['largest_identical_group'])
                if quality['generation_verified']:
                    st.success(_("源码/向量生成清单一致。此检查不证明模型棋力或语义理解质量。", "Source/vector provenance is coherent. This does not certify playing strength or semantic understanding."))
                for warning in quality['warnings']:
                    st.warning(warning)
                st.json(quality)
            except (OSError, ValueError) as error:
                st.error(_(f"代码语义校验失败：{error}", f"Code semantic validation failed: {error}"))

    # --- 4. Model Protocol V3 运行观测与效果槽映射审计 ---
    with tab_audit:
        st.markdown("### " + _("Model Protocol V3 观测审计", "Model Protocol V3 Observation Audit"))
        st.info(_(
            "训练和竞技场仅在勾选 `--protocol-audit` 时采集；RuleBot 自检仍默认开启。每个进程/训练轮次生成独立 JSON，保存在 `system_logs/protocol_v3_audit/`。审计只读取公开报文，不改变模型输入、动作或奖励。",
            "Training and Arena collect only when `--protocol-audit` is enabled; RuleBot self-check remains enabled by default. Each process/iteration writes an independent JSON under `system_logs/protocol_v3_audit/`. Auditing observes public packets only and never changes model inputs, actions, or rewards.",
        ))

        validation_col, refresh_col = st.columns(2)
        with validation_col:
            if st.button(_("校验完整语义资产", "Validate Semantic Bundle"), key="validate_v3_semantics", **REPLAY_BUTTON_WIDTH):
                try:
                    validated = validate_semantic_bundle(semantic_view_directory)
                    st.success(_(
                        f"语义资产一致：{validated['effect_slot_count']} 个效果槽、{validated['runtime_effect_binding_count']} 个运行时 Lua 绑定，向量维度 {validated['shape']}。",
                        f"Semantic bundle is coherent: {validated['effect_slot_count']} effect slots, {validated['runtime_effect_binding_count']} runtime Lua bindings, matrix shape {validated['shape']}.",
                    ))
                    if validated.get('metadata') is None:
                        st.warning(_("旧资产仅通过结构一致性检查，缺少生成清单；请查看“代码语义质量”，不要把文件可加载等同于代码语义有效。", "Legacy assets pass structural checks only, without generation provenance. Inspect Code Semantic Quality; loadability does not certify semantic validity."))
                except (OSError, ValueError) as error:
                    st.error(_(f"语义资产校验失败：{error}", f"Semantic validation failed: {error}"))
        with refresh_col:
            st.button(_("刷新审计报告", "Refresh Audit Reports"), key="refresh_v3_audit", **REPLAY_BUTTON_WIDTH)

        audit_reports = load_protocol_v3_audit_reports(
            os.path.join(PROJECT_ROOT, "system_logs", "protocol_v3_audit")
        )
        if not audit_reports:
            st.warning(_(
                "尚无动态审计报告。运行一次训练、模型竞技场或 `python main.py play` 后再刷新此页。",
                "No dynamic audit report exists yet. Run training, Arena, or `python main.py play`, then refresh this tab.",
            ))
        else:
            available_sources = sorted({report.get("source", "unknown") for report in audit_reports})
            selected_sources = st.multiselect(
                _("运行来源", "Run Sources"),
                available_sources,
                default=available_sources,
                key="v3_audit_sources",
            )
            visible_reports = [
                report for report in audit_reports
                if report.get("source", "unknown") in selected_sources
            ]

            total_messages = 0
            total_chain_events = 0
            structural_issues = 0
            known_gap_messages = {}
            effect_rows = []
            status_totals = {}
            structural_issue_keys = {
                "chain_depth_overflow",
                "invalid_chain_index",
                "invalid_handler_controller",
                "invalid_trigger_controller",
                "invalid_handler_location",
                "invalid_trigger_location",
                "invalid_handler_sequence",
                "invalid_trigger_sequence",
            }
            for report in visible_reports:
                counters = report.get("counters", {})
                total_messages += int(counters.get("messages_total", 0))
                total_chain_events += int(counters.get("chain_events", 0))
                structural_issues += sum(
                    int(counters.get(key, 0)) for key in structural_issue_keys
                )
                for message_type, categories in report.get(
                    "coverage_by_message", {}
                ).items():
                    gap_count = int(categories.get("known_observation_gap", 0))
                    if gap_count:
                        known_gap_messages[message_type] = (
                            known_gap_messages.get(message_type, 0) + gap_count
                        )
                for raw_observation in report.get("effect_observations", []):
                    observation = enrich_effect_slot_observation(raw_observation)
                    count = int(observation.get("count", 0))
                    status = str(observation.get("status", "unverified"))
                    status_totals[status] = status_totals.get(status, 0) + count
                    card_code = int(observation.get("card_code", 0))
                    description_index = int(observation.get("description_index", -1))
                    runtime_desc = int(observation.get("runtime_desc", 0))
                    effect_rows.append({
                        _("状态", "Status"): status,
                        _("卡片", "Card"): card_db_ui.get_card_name(card_code),
                        _("卡号", "Card Code"): card_code,
                        _("Stringid 索引(0基)", "Stringid Index (0-based)"): description_index,
                        _("Lua 绑定语义槽(1基)", "Lua-bound Semantic Slot (1-based)"): (
                            str(int(observation["resolved_effect_slot"]) + 1)
                            if observation.get("resolved_effect_slot") is not None
                            else "-"
                        ),
                        _("原始 desc", "Raw desc"): runtime_desc,
                        _("语义槽", "Semantic Slots"): ", ".join(
                            str(int(slot) + 1) for slot in observation.get("semantic_slots", [])
                        ) or "-",
                        _("Lua 显式槽", "Explicit Lua Slots"): ", ".join(
                            str(int(slot) + 1) for slot in observation.get("explicit_lua_slots", [])
                        ) or "-",
                        _("出现次数", "Count"): count,
                        _("来源", "Source"): report.get("source", "unknown"),
                        _("批次", "Run"): report.get("run_label", "run"),
                        _("更新时间", "Updated"): report.get("updated_at", ""),
                    })

            mismatch_count = int(status_totals.get("mismatch", 0))
            missing_count = sum(
                int(status_totals.get(status, 0))
                for status in (
                    "missing_card_semantics",
                    "binding_missing",
                    "outside_model_slots",
                    "outside_semantic_slots",
                    "explicit_slot_missing_semantics",
                    "invalid_observation",
                )
            )
            metric_columns = st.columns(6)
            metric_columns[0].metric(_("报告", "Reports"), len(visible_reports))
            metric_columns[1].metric(_("Core 消息", "Core Messages"), total_messages)
            metric_columns[2].metric(_("连锁发动", "Chain Events"), total_chain_events)
            metric_columns[3].metric(_("显式错位", "Explicit Mismatches"), mismatch_count)
            metric_columns[4].metric(_("结构/语义异常", "Structural/Semantic Issues"), structural_issues + missing_count)
            metric_columns[5].metric(
                _("待补消息", "Coverage Gaps"),
                sum(known_gap_messages.values()),
            )

            if known_gap_messages:
                st.warning(_(
                    "下列公开 Core 消息目前只被记录、尚未进入持久模型观测；它们不会改变 Core 的规则执行，但出现时模型观测可能不完整，需要据此审查协议："
                    + ", ".join(
                        f"Type {message_type} × {count}"
                        for message_type, count in sorted(
                            known_gap_messages.items(), key=lambda item: int(item[0])
                        )
                    ),
                    "These public Core messages are audited but do not yet enter persistent model observation. They do not alter Core rule execution, but may leave model observation incomplete and should trigger protocol review when observed: "
                    + ", ".join(
                        f"Type {message_type} × {count}"
                        for message_type, count in sorted(
                            known_gap_messages.items(), key=lambda item: int(item[0])
                        )
                    ),
                ))

            if effect_rows:
                status_priority = {
                    "mismatch": 0,
                    "missing_card_semantics": 1,
                    "binding_missing": 2,
                    "outside_model_slots": 3,
                    "outside_semantic_slots": 4,
                    "explicit_slot_missing_semantics": 5,
                    "invalid_observation": 6,
                    "unverified": 7,
                    "exact": 8,
                }
                status_column = _("状态", "Status")
                count_column = _("出现次数", "Count")
                effect_rows.sort(
                    key=lambda row: (
                        status_priority.get(row[status_column], 99),
                        -int(row[count_column]),
                    )
                )
                st.caption(_(
                    "`exact` 表示完整运行时 desc 已通过 Lua Effect 对象绑定到代码语义槽；`binding_missing` 表示脚本使用动态或未支持的写法，系统会安全回退到整卡语义，不会猜测。Stringid 仅作调试展示，不再当作效果槽序号。",
                    "`exact` means the complete runtime desc was bound to a code-semantic slot through its Lua Effect object. `binding_missing` means the script uses a dynamic or unsupported form, so the system safely falls back to whole-card semantics instead of guessing. Stringid is diagnostic only and is no longer treated as a slot ordinal.",
                ))
                st.dataframe(pd.DataFrame(effect_rows), hide_index=True, **REPLAY_DATAFRAME_WIDTH)
            else:
                st.info(_("所选报告中尚无连锁效果记录。", "The selected reports contain no chain-effect observations."))

# ==========================================
# 🗃️ 模块五：资产与卡组管理
# ==========================================
elif menu == _("🗃️ 资产与卡组管理", "🗃️ Assets & Decks"):
    st.title(_("🗃️ 资产与卡组管理", "🗃️ Assets & Decks Manager"))
    
    tab_staples, tab_decks, tab_global, tab_virtual,tab_online= st.tabs([
        _("🃏 142 宣言追加池", "🃏 142 Announcement Add-on Pool"),
        _("📂 卡组与环境管理", "📂 Deck & Pool Manager"),
        _("⚖️ 动态环境权重调度", "⚖️ Dynamic Pool Weights"),
        _("🧠 虚拟环境构建器", "🧠 Virtual Mix Pool Builder"),
        _("🌐 在线动态环境构建", "🌐 Online Fetcher")
    ])
    
    # --- 1. Type 142 宣言追加池配置 ---
    with tab_staples:
        st.markdown(_(
            "为 Type 142 卡名宣言补充候选：自身主/额外卡组、已知手牌和公开区域的卡片会自动纳入，"
            "这里可以追加当前未见但可能需要宣言的卡片。所有候选仍须满足引擎的宣言条件；追加池不是白名单，也不保证优先选中。",
            "Adds candidates for Type 142 card-name announcements. Own Main/Extra cards, known hands, and public cards "
            "are included automatically; this pool adds cards that are not currently known but may be worth announcing. "
            "Every candidate must still meet Core's predicate. This is neither a whitelist nor a guarantee of selection.",
        ))
        st.caption(_(
            "配置保存在 meta_staples.json。合并候选筛选后仍为空时，系统才按相同条件扫描 cards.cdb 补全合法选项；"
            "这与追加池是两个不同机制。运行中的进程会缓存追加池，修改后需重启相关训练/对局进程。",
            "Stored in meta_staples.json. Only when the combined pool has no legal match does the system search cards.cdb "
            "under the same predicate. That fallback is separate from this add-on pool. Running processes cache the pool; "
            "restart the affected training/duel processes after edits.",
        ))
        
        staples_file = 'meta_staples.json'
        # 确保文件存在
        if not os.path.exists(staples_file):
            with open(staples_file, 'w', encoding='utf-8') as f: 
                json.dump([14558127, 23434538, 10045474, 24094653, 73642296, 32807846], f)
        
        with open(staples_file, 'r', encoding='utf-8') as f:
            staples_list = json.load(f)
            
        c_add, c_del = st.columns(2)
        with c_add:
            st.subheader(_("➕ 添加新卡", "Add New Card"))
            new_code = st.text_input(
                _("输入卡片密码", "Card Code"),
                placeholder="14558127",
                help=_("输入 cards.cdb 中存在的数字卡密，无需补足 8 位。", "Use a numeric code present in cards.cdb; eight-digit padding is not required."),
            )
            if st.button(_("添加到宣言追加池", "Add to Announcement Pool"), **REPLAY_BUTTON_WIDTH):
                if new_code.isdigit():
                    code_int = int(new_code)
                    if code_int in staples_list:
                        st.warning(_("该卡片已在池中！", "Card already in pool!"))
                    else:
                        c_name = card_db_ui.get_card_name(code_int)
                        if c_name.startswith("Code "):
                            st.error(_("数据库中查无此卡，请检查卡密！", "Card not found in database, check code!"))
                        else:
                            staples_list.append(code_int)
                            with open(staples_file, 'w', encoding='utf-8') as f:
                                json.dump(staples_list, f, indent=4)
                            st.success(_(f"✅ 成功添加: {c_name}", f"✅ Added: {c_name}"))
                            st.rerun()
                else:
                    st.error(_("请输入纯数字卡密！", "Please enter numeric code only!"))
                    
        with c_del:
            st.subheader(_("🗑️ 移除卡片", "Remove Card"))
            # 构建字典供选择
            options = {code: f"{card_db_ui.get_card_name(code)} ({code})" for code in staples_list}
            to_delete = st.multiselect(_("选择要移除的卡片", "Select cards to remove"), options=list(options.keys()), format_func=lambda x: options[x])
            if st.button(_("从宣言追加池移除", "Remove from Announcement Pool"), type="primary", **REPLAY_BUTTON_WIDTH):
                if to_delete:
                    staples_list = [c for c in staples_list if c not in to_delete]
                    with open(staples_file, 'w', encoding='utf-8') as f:
                        json.dump(staples_list, f, indent=4)
                    st.success(_("✅ 移除成功！", "✅ Removed successfully!"))
                    st.rerun()
                else:
                    st.warning(_("请先选择卡片！", "Please select cards first!"))
        
        st.divider()
        st.write(_("📜 当前宣言追加池：", "📜 Current Announcement Add-on Pool:"))
        # 用易读的格式展示
        display_list = [f"- **{card_db_ui.get_card_name(code)}** (`{code}`)" for code in staples_list]
        st.markdown("\n".join(display_list))

    # --- 2. 资产与卡组管理：全息构筑与环境池中枢 ---
    with tab_decks:
        import deck_utils
        deck_root = "./decks"
        os.makedirs(deck_root, exist_ok=True)

        with st.expander(_("🧪 卡组兼容性预检", "🧪 Deck Compatibility Preflight")):
            st.caption(_(
                "检查卡库、V4 词表及内核需要的 Lua 脚本。非灵摆通常怪兽可无脚本。主卡组或额外卡组缺少资源时退出 BO1 抽样，仅备牌缺少资源时仍可进行 BO1 对局",
                "Checks the card database, V4 vocabulary and Lua scripts required by the engine. Non-Pendulum Normal Monsters can be used without a script. Missing Main or Extra resources exclude the deck from BO1 sampling. Side-only issues allow BO1 play.",
            ))
            if st.button(_("扫描全部卡组", "Scan All Decks"), key="scan_deck_compatibility"):
                with st.spinner(_("正在扫描卡组...", "Scanning decks...")):
                    import sqlite3
                    try:
                        st.session_state["deck_compatibility_audit"] = scan_deck_compatibility(deck_root)
                    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                        st.session_state.pop("deck_compatibility_audit", None)
                        st.error(_("卡组预检失败", "Deck preflight failed") + f" · {error}")
            deck_audit = st.session_state.get("deck_compatibility_audit")
            if deck_audit is not None:
                invalid_decks = [record for record in deck_audit if not record["valid"]]
                side_warnings = [
                    record
                    for record in deck_audit
                    if record.get("unsupported_side_codes") or record.get("missing_side_script_codes")
                ]
                st.metric(
                    _("V4 可用卡组", "V4-compatible decks"),
                    f"{len(deck_audit) - len(invalid_decks)} / {len(deck_audit)}",
                )
                if invalid_decks:
                    display_records = []
                    for record in invalid_decks:
                        display_records.append(
                            {
                                _("物理池", "Pool"): record["pool"],
                                _("卡组", "Deck"): record["deck"],
                                _("主/额外", "Main/Extra"): (
                                    f"{record['main_count']}/{record['extra_count']}"
                                ),
                                _("未支持卡密", "Unsupported codes"): ", ".join(
                                    str(code) for code in record["unsupported_codes"]
                                ),
                                _("主/额外缺少脚本", "Missing Main/Extra scripts"): ", ".join(
                                    f"c{code}.lua" for code in record.get("missing_script_codes", [])
                                ),
                            }
                        )
                    st.warning(_(
                        f"发现 {len(invalid_decks)} 副暂不兼容卡组。",
                        f"Found {len(invalid_decks)} temporarily incompatible decks.",
                    ))
                    st.dataframe(display_records, width="stretch", hide_index=True)
                else:
                    st.success(_("全部卡组均可用于 BO1。", "All decks are BO1-compatible."))
                if side_warnings:
                    side_records = []
                    for record in side_warnings:
                        side_records.append(
                            {
                                _("物理池", "Pool"): record["pool"],
                                _("卡组", "Deck"): record["deck"],
                                _("Side 数量", "Side count"): record["side_count"],
                                _("Side 未支持卡密", "Unsupported Side codes"): ", ".join(
                                    str(code)
                                    for code in record["unsupported_side_codes"]
                                ),
                                _("备牌缺少脚本", "Missing Side scripts"): ", ".join(
                                    f"c{code}.lua" for code in record.get("missing_side_script_codes", [])
                                ),
                            }
                        )
                    st.info(_(
                        f"{len(side_warnings)} 副卡组的备牌缺少资源，BO1 可用性取决于主卡组和额外卡组",
                        f"{len(side_warnings)} decks have missing Side resources. BO1 eligibility depends on the Main and Extra Deck.",
                    ))
                    st.dataframe(side_records, width="stretch", hide_index=True)

        # 1. 环境池基础导航
        deck_root_real = os.path.realpath(deck_root)
        pools = []
        for dirname in os.listdir(deck_root):
            try:
                validate_local_asset_name(dirname)
            except ValueError:
                continue
            candidate = os.path.join(deck_root, dirname)
            resolved = os.path.realpath(candidate)
            if (
                os.path.isdir(candidate)
                and not os.path.islink(candidate)
                and os.path.commonpath([deck_root_real, resolved]) == deck_root_real
                and resolved != deck_root_real
            ):
                pools.append(dirname)
        pools.insert(0, ".")
        
        c_nav, c_del_pool = st.columns([3, 1])
        with c_nav:
            sel_pool = st.selectbox(_("📂 当前操作环境池 (文件夹)", "📂 Current Meta Pool"), pools, key="sel_p_nav")
            pool_path = deck_root if sel_pool == "." else os.path.join(deck_root, sel_pool)
        
        with c_del_pool:
            st.write(""); st.write("")
            if sel_pool != ".":
                if st.button("🗑️ " + _("删除环境池", "Delete Pool"), **REPLAY_BUTTON_WIDTH, help=_("注意：将删除该文件夹下所有卡组！", "Warning: This will delete all decks in this folder!")):
                    resolved_pool = os.path.realpath(pool_path)
                    if (
                        os.path.commonpath([deck_root_real, resolved_pool]) != deck_root_real
                        or resolved_pool == deck_root_real
                    ):
                        raise ValueError("环境池目录边界校验失败")
                    shutil.rmtree(resolved_pool)
                    st.toast(_("环境池已移除", "Pool removed"))
                    st.rerun()

        # 2. 快捷创建与上传区 (收纳进折叠面板)
        with st.expander(_("🛠️ 快速新建与上传", "🛠️ Quick Create & Upload")):
            m1, m2 = st.columns(2)
            with m1:
                st.caption(_("新建子环境池 (文件夹)", "Create Sub-Pool Folder"))
                new_p_name = st.text_input("Folder Name", placeholder="e.g. tier_1", label_visibility="collapsed", key="in_new_p")
                if st.button(_("确认创建文件夹", "Confirm Create Folder"), **REPLAY_BUTTON_WIDTH):
                    if new_p_name:
                        try:
                            safe_pool_name = validate_local_asset_name(new_p_name)
                            os.makedirs(os.path.join(deck_root, safe_pool_name), exist_ok=False)
                            st.success(_("文件夹创建成功", "Folder Created"))
                            st.rerun()
                        except Exception as error:
                            st.error(_(f"环境池创建失败: {error}", f"Pool creation failed: {error}"))
            with m2:
                st.caption(_("在此池中新建空白卡组 (.ydk)", "Create Empty Deck in this Pool"))
                new_d_name = st.text_input("Deck Name", placeholder="e.g. MyNewDeck", label_visibility="collapsed", key="in_new_d")
                if st.button(_("确认创建空白卡组", "Confirm Create Deck"), **REPLAY_BUTTON_WIDTH):
                    if new_d_name:
                        try:
                            deck_filename = validate_local_asset_name(
                                f"{new_d_name}.ydk",
                                required_suffix=".ydk",
                            )
                            new_f_path = os.path.join(pool_path, deck_filename)
                            with open(new_f_path, 'x', encoding='utf-8') as f:
                                f.write("#main\n#extra\n!side\n")
                            st.success(_("空白卡组已就绪", "Empty Deck Created"))
                            st.rerun()
                        except FileExistsError:
                            st.error(_("卡组已存在", "Deck already exists"))
                        except Exception as error:
                            st.error(_(f"卡组创建失败: {error}", f"Deck creation failed: {error}"))
            
            st.divider()
            uploaded_files = st.file_uploader(_("📤 上传本地 .ydk 文件", "📤 Upload local .ydk"), accept_multiple_files=True, type=['ydk'])
            if uploaded_files and st.button(_("💾 执行保存", "Execute Save"), **REPLAY_BUTTON_WIDTH):
                try:
                    for f in uploaded_files:
                        safe_upload_name = validate_local_asset_name(
                            f.name,
                            required_suffix=".ydk",
                        )
                        destination = os.path.join(pool_path, safe_upload_name)
                        f.seek(0)
                        with tempfile.NamedTemporaryFile(
                            prefix=f".{safe_upload_name}.",
                            suffix=".upload.tmp",
                            dir=pool_path,
                            delete=False,
                        ) as temporary_stream:
                            temporary_path = temporary_stream.name
                            shutil.copyfileobj(f, temporary_stream, length=1024 * 1024)
                        try:
                            os.replace(temporary_path, destination)
                        finally:
                            if os.path.exists(temporary_path):
                                os.remove(temporary_path)
                    st.success(_("上传成功", "Upload successful")); st.rerun()
                except Exception as error:
                    st.error(_(f"上传被拒绝: {error}", f"Upload rejected: {error}"))

        st.divider()

        # 3. 核心：全息构筑编辑器
        files = deck_utils.list_decks(pool_path)
        if files:
            st.subheader(_("👁️ 全息预览与构筑", "👁️ Holographic Editor"))
            view_deck_name = st.selectbox(_("选择要编辑/预览的卡组", "Select deck to edit/view"), ["None"] + files, key="sb_edit_deck")
            
            if view_deck_name != "None":
                deck_filename = validate_local_asset_name(
                    f"{view_deck_name}.ydk",
                    required_suffix=".ydk",
                )
                deck_full_path = os.path.join(pool_path, deck_filename)
                
                # 初始化/同步缓存
                if 'editor_content' not in st.session_state or st.session_state.get('active_deck_path') != deck_full_path:
                    try:
                        with open(deck_full_path, 'r', encoding='utf-8') as f:
                            st.session_state.editor_content = f.read()
                        st.session_state.active_deck_path = deck_full_path
                    except: st.error("File Error")

                # YDK 解析
                def parse_ydk_fast(txt):
                    m, e, s = [], [], []
                    curr = None
                    for line in txt.split('\n'):
                        l = line.strip()
                        if l == '#main': curr = m
                        elif l == '#extra': curr = e
                        elif l == '!side': curr = s
                        elif l.isdigit() and curr is not None: curr.append(l)
                    return m, e, s

                main_list, extra_list, side_list = parse_ydk_fast(st.session_state.editor_content)

                # 快速操作区
                op_c1, op_c2 = st.columns([1, 1])
                with op_c1:
                    st.write(_("➕ **添加卡片 (输入卡密)**", "➕ **Quick Add**"))
                    new_code = st.text_input("Passcode", placeholder="8位卡片密码", label_visibility="collapsed", key="ed_add")
                    if new_code and new_code.isdigit():
                        c_name = card_db_ui.get_card_name(int(new_code))
                        st.caption(f"✨ 识别: **{c_name}**" if c_name != "Unknown" else "❌ 未知卡片")
                        btn_c = st.columns(3)
                        if btn_c[0].button(_("主卡", "Main"), **REPLAY_BUTTON_WIDTH): main_list.append(new_code)
                        if btn_c[1].button(_("额外", "Extra"), **REPLAY_BUTTON_WIDTH): extra_list.append(new_code)
                        if btn_c[2].button(_("副卡", "Side"), **REPLAY_BUTTON_WIDTH): side_list.append(new_code)
                        st.session_state.editor_content = f"#main\n" + "\n".join(main_list) + f"\n#extra\n" + "\n".join(extra_list) + f"\n!side\n" + "\n".join(side_list)

                with op_c2:
                    st.write(_("💾 **保存修改**", "💾 **Save Config**"))
                    st.write("")
                    if st.button("🚀 " + _("将构筑写入 .ydk 文件", "Save to YDK File"), type="primary", **REPLAY_BUTTON_WIDTH):
                        with open(deck_full_path, 'w', encoding='utf-8') as f:
                            f.write(st.session_state.editor_content)
                        st.success(_("✅ 构筑已持久化保存！", "✅ Saved successfully!"))

                # 渲染卡组网格
                api_lang = "sc" if lang == "🇨🇳 中文" else "en"
                def render_deck_grid(card_list, title):
                    st.markdown(f"**{title} ({len(card_list)})**")
                    if not card_list: return
                    cols = st.columns(10)
                    for i, code in enumerate(card_list):
                        with cols[i % 10]:
                            img_url = f"https://cdn.233.momobako.com/ygoimg/{api_lang}/{code}.webp!half"
                            # 图片带查卡链接
                            st.markdown(f'<a href="https://ygocdb.com/card/{code}" target="_blank"><img src="{img_url}" style="width:100%; border-radius:3px; border: 1px solid #444;"></a>', unsafe_allow_html=True)
                            # 删除小按钮
                            if st.button("🗑️", key=f"d_{title}_{i}_{code}", help=_("移除", "Remove")):
                                card_list.pop(i)
                                st.session_state.editor_content = f"#main\n" + "\n".join(main_list) + f"\n#extra\n" + "\n".join(extra_list) + f"\n!side\n" + "\n".join(side_list)
                                st.rerun()

                render_deck_grid(main_list, _("📜 主卡组", "📜 Main"))
                render_deck_grid(extra_list, _("🎴 额外卡组", "🎴 Extra"))
                render_deck_grid(side_list, _("🃏 副卡组", "🃏 Side"))

            st.divider()

            # 4. 批量管理 (原功能保持)
            st.write(_(f"📑 批量管理 `{sel_pool}` 中的文件：", f"📑 Batch Manage in `{sel_pool}`:"))
            sel_files = st.multiselect(_("选择文件", "Select Files"), [f"{n}.ydk" for n in files])
            
            bm1, bm2 = st.columns(2)
            with bm1:
                target_p = st.selectbox(_("移动到...", "Move to..."), pools, key="mv_dest")
                if st.button(_("➡️ 执行移动", "Move Selected"), **REPLAY_BUTTON_WIDTH) and sel_files:
                    dest = deck_root if target_p == "." else os.path.join(deck_root, target_p)
                    for f in sel_files: shutil.move(os.path.join(pool_path, f), os.path.join(dest, f))
                    st.rerun()
            with bm2:
                st.write(""); st.write("")
                if st.button(_("🗑️ 批量删除选中卡组", "Delete Selected"), type="primary", **REPLAY_BUTTON_WIDTH) and sel_files:
                    for f in sel_files: os.remove(os.path.join(pool_path, f))
                    st.rerun()
        else:
            st.info(_("此文件夹暂无卡组，请使用上方面板新建或上传。", "No decks. Use the panel above to create or upload."))

    # --- 3. 全局环境调度 (Global Weights - 分类+大滑块版) ---
    with tab_global:
        pending = st.session_state.pop("config_preset_deck_pools_pending", None)
        if pending is not None:
            try:
                deck_utils.apply_deck_pool_preset("./decks", pending)
                load_arena_deck_catalog.clear()
                for name in list(st.session_state):
                    if name.startswith(("g_w_", "vsld_")):
                        del st.session_state[name]
                st.success(_("已保存卡池权重与虚拟池配方", "Saved pool weights and virtual pool recipes"))
            except (ValueError, TypeError, OSError) as error:
                st.error(str(error))
        config_presets.render_controls(st, _, "deck_pools", lambda: deck_utils.export_deck_pool_preset("./decks"))
        st.markdown("### ⚖️ " + _("全局训练环境调度台", "Global Training Environment Weights"))
        st.info(_("此面板控制 AI 最终遇到哪一个环境池。为了方便管理，已将环境按来源分类。上方的大滑块可一键覆盖同类别的所有权重。", "Control environment probabilities. Pools are grouped by source. Use master sliders to bulk apply weights."))
        
        deck_root = "./decks"
        os.makedirs(deck_root, exist_ok=True)
        subdirs = [os.path.basename(os.path.normpath(d)) for d in os.listdir(deck_root) if os.path.isdir(os.path.join(deck_root, d))]
        
        virtual_file = os.path.join(deck_root, "virtual_pools.json")
        v_pools = []
        if os.path.exists(virtual_file):
            try:
                with open(virtual_file, 'r', encoding='utf-8-sig') as f: v_pools = list(json.load(f).keys())
            except: pass
            
        all_candidates = subdirs + v_pools
        if not all_candidates:
            st.warning(_("暂无任何环境池。", "No pools available."))
        else:
            global_file = os.path.join(deck_root, "global_weights.json")
            current_g_weights = {}
            if os.path.exists(global_file):
                try:
                    with open(global_file, 'r', encoding='utf-8-sig') as f: current_g_weights = json.load(f)
                except: pass
            
            # 🌟 为池子分类
            online_pools = [c for c in all_candidates if c.startswith("ygopd_")]
            virtual_pools = [c for c in all_candidates if c in v_pools]
            local_pools = [c for c in all_candidates if c not in online_pools and c not in virtual_pools]
            
            new_g_weights = {}
            
            with st.form("global_weights_form"):
                # --- 分类 1: 在线抓取池 ---
                if online_pools:
                    with st.expander("🌐 " + _("在线动态抓取池 (Online Pools)", "Online Fetch Pools"), expanded=True):
                        c_bulk, c_btn = st.columns([3, 1])
                        bulk_val_online = c_bulk.number_input(_("批量设值 (Bulk Set)", "Bulk Set"), 0.0, 10.0, 1.0, 0.1, key="blk_on")
                        apply_online = c_btn.form_submit_button(_("⬇️ 向下应用", "Apply Below"), key="btn_app_on")
                        
                        # 🌟 核心修复：直接覆写 session_state 内存状态
                        if apply_online:
                            for c_name in online_pools:
                                st.session_state[f"g_w_{c_name}"] = bulk_val_online
                                
                        st.markdown("---")
                        for c_name in online_pools:
                            new_g_weights[c_name] = st.slider(f"☁️ {c_name}", 0.0, 10.0, float(current_g_weights.get(c_name, 1.0)), 0.1, key=f"g_w_{c_name}")
                
                # --- 分类 2: 虚拟拼装池 ---
                if virtual_pools:
                    with st.expander("🧬 " + _("虚拟拼装乱斗池 (Virtual Mix Pools)", "Virtual Mix Pools"), expanded=True):
                        c_bulk, c_btn = st.columns([3, 1])
                        bulk_val_virt = c_bulk.number_input(_("批量设值 (Bulk Set)", "Bulk Set"), 0.0, 10.0, 1.0, 0.1, key="blk_vi")
                        apply_virt = c_btn.form_submit_button(_("⬇️ 向下应用", "Apply Below"), key="btn_app_vi")
                        
                        # 🌟 核心修复
                        if apply_virt:
                            for c_name in virtual_pools:
                                st.session_state[f"g_w_{c_name}"] = bulk_val_virt
                                
                        st.markdown("---")
                        for c_name in virtual_pools:
                            new_g_weights[c_name] = st.slider(f"🧪 {c_name}", 0.0, 10.0, float(current_g_weights.get(c_name, 1.0)), 0.1, key=f"g_w_{c_name}")

                # --- 分类 3: 本地管理池 ---
                if local_pools:
                    with st.expander("📂 " + _("本地环境管理池 (Local Pools)", "Local Pools"), expanded=True):
                        c_bulk, c_btn = st.columns([3, 1])
                        bulk_val_loc = c_bulk.number_input(_("批量设值 (Bulk Set)", "Bulk Set"), 0.0, 10.0, 1.0, 0.1, key="blk_lo")
                        apply_loc = c_btn.form_submit_button(_("⬇️ 向下应用", "Apply Below"), key="btn_app_lo")
                        
                        # 🌟 核心修复
                        if apply_loc:
                            for c_name in local_pools:
                                st.session_state[f"g_w_{c_name}"] = bulk_val_loc
                                
                        st.markdown("---")
                        for c_name in local_pools:
                            new_g_weights[c_name] = st.slider(f"📁 {c_name}", 0.0, 10.0, float(current_g_weights.get(c_name, 1.0)), 0.1, key=f"g_w_{c_name}")

                st.write("")
                # 最终保存按钮
                if st.form_submit_button("💾 " + _("保存并应用全局权重", "Save Global Weights"), type="primary", **get_stretch_width_args(st.form_submit_button)):
                    with open(global_file, 'w', encoding='utf-8') as f:
                        json.dump(new_g_weights, f, indent=4)
                    st.toast(_("✅ 全局权重已更新！Worker 下局生效。", "✅ Global weights updated!"))

    # --- 4. 虚拟拼装池构建 (Virtual Mix Pools) ---
    with tab_virtual:
        st.markdown("### 🧠 " + _("虚拟拼装池制药厂", "Virtual Mix Pool Builder"))
        st.info(_("在这里配置特定的物理池混合配方。建好后，它会作为一个新环境出现在【全局环境权重】中供你调度！", 
                  "Create recipes mixing different physical pools. They will appear in Global Weights."))
        
        deck_root = "./decks"
        subdirs = [os.path.basename(os.path.normpath(d)) for d in os.listdir(deck_root) if os.path.isdir(os.path.join(deck_root, d))]
        
        if not subdirs:
            st.warning(_("无物理文件夹，无法拼装。", "No subfolders found."))
        else:
            v_file = os.path.join(deck_root, "virtual_pools.json")
            try:
                with open(v_file, 'r', encoding='utf-8') as f: all_v_pools = json.load(f)
            except: all_v_pools = {}

            with st.expander(_("➕ 创建新的拼装池", "Create New Mix Pool")):
                c_name, c_btn = st.columns([3, 1])
                new_pool_name = c_name.text_input(_("拼装池名称", "Pool Name"), placeholder="e.g. Meta_VS_Fun")
                if c_btn.button(_("创建配方", "Create Recipe"), **REPLAY_BUTTON_WIDTH):
                    if not new_pool_name.strip():
                        idx = 1
                        while f"Virtual_Mix_{idx}" in all_v_pools: idx += 1
                        new_pool_name = f"Virtual_Mix_{idx}"
                    
                    if new_pool_name in all_v_pools: st.error("已存在！")
                    else:
                        all_v_pools[new_pool_name] = {name: 0.0 for name in subdirs}
                        with open(v_file, 'w', encoding='utf-8') as f: json.dump(all_v_pools, f, indent=4)
                        st.success(f"✅ 创建成功！快去下方调配它吧！")
                        st.rerun()

            st.divider()
            
            if not all_v_pools:
                st.info(_("暂无虚拟拼装池。", "No virtual pools."))
            else:
                # 对所有物理池进行分类
                online_subdirs = [c for c in subdirs if c.startswith("ygopd_")]
                local_subdirs = [c for c in subdirs if not c.startswith("ygopd_")]
                
                for p_name in list(all_v_pools.keys()):
                    with st.container(border=True):
                        col_h, col_del = st.columns([8, 1])
                        col_h.subheader(f"🧪 配方: {p_name}")
                        if col_del.button(_("🗑️ 删除配方", "🗑️ Delete Recipe"), key=f"del_{p_name}"):
                            del all_v_pools[p_name]
                            with open(v_file, 'w', encoding='utf-8') as f: json.dump(all_v_pools, f, indent=4)
                            st.rerun()
                        
                        p_cfg = all_v_pools[p_name]
                        new_cfg = {}
                        
                        # --- 虚拟池配方分类: 在线池 ---
                        if online_subdirs:
                            with st.expander("🌐 " + _("混入在线抓取池", "Mix Online Pools"), expanded=True):
                                c_bulk, c_btn = st.columns([3, 1])
                                bulk_val_on = c_bulk.number_input(_("批量设值", "Bulk Set"), 0.0, 10.0, 0.0, 0.1, key=f"vb_on_{p_name}")
                                apply_on = c_btn.button(_("⬇️ 向下应用", "Apply"), key=f"va_on_{p_name}")
                                
                                # 🌟 核心修复：修改底层 session_state
                                if apply_on:
                                    for s_name in online_subdirs:
                                        st.session_state[f"vsld_{p_name}_{s_name}"] = bulk_val_on
                                        
                                st.markdown("---")
                                cols = st.columns(2)
                                for i, s_name in enumerate(online_subdirs):
                                    with cols[i % 2]:
                                        new_cfg[s_name] = st.slider(f"☁️ {s_name}", 0.0, 10.0, float(p_cfg.get(s_name, 0.0)), 0.1, key=f"vsld_{p_name}_{s_name}")
                        
                        # --- 虚拟池配方分类: 本地池 ---
                        if local_subdirs:
                            with st.expander("📂 " + _("混入本地环境池", "Mix Local Pools"), expanded=True):
                                c_bulk, c_btn = st.columns([3, 1])
                                bulk_val_loc = c_bulk.number_input(_("批量设值", "Bulk Set"), 0.0, 10.0, 0.0, 0.1, key=f"vb_lo_{p_name}")
                                apply_loc = c_btn.button(_("⬇️ 向下应用", "Apply"), key=f"va_lo_{p_name}")
                                
                                # 🌟 核心修复
                                if apply_loc:
                                    for s_name in local_subdirs:
                                        st.session_state[f"vsld_{p_name}_{s_name}"] = bulk_val_loc
                                        
                                st.markdown("---")
                                cols = st.columns(2)
                                for i, s_name in enumerate(local_subdirs):
                                    with cols[i % 2]:
                                        new_cfg[s_name] = st.slider(f"📁 {s_name}", 0.0, 10.0, float(p_cfg.get(s_name, 0.0)), 0.1, key=f"vsld_{p_name}_{s_name}")
                        
                        st.write("")
                        if st.button("💾 " + _("保存此混合配方", "Save Mix Recipe"), key=f"vsave_{p_name}", type="primary", **REPLAY_BUTTON_WIDTH):
                            all_v_pools[p_name] = new_cfg
                            with open(v_file, 'w', encoding='utf-8') as f: json.dump(all_v_pools, f, indent=4)
                            st.toast(f"✅ 【{p_name}】 配方已保存！")
    
    # --- 5. 在线动态环境与抓取引擎 ---
    with tab_online:
        st.markdown("### 🌐 " + _("在线动态环境构建与同步", "Online Meta Builder"))
        
        import threading
        tasks_file = os.path.join(PROJECT_ROOT, "decks", "fetch_tasks.json")
        daemon_status_file = "./decks/daemon_status.txt"
        
        # 🌟 UI 顶部：数据源声明与连通性测试
        c_source, c_test = st.columns([3, 1])
        with c_source:
            source = st.selectbox(_("🔌 数据源声明 (鸣谢)", "Data Source"), ["YGOProDeck (海外最大卡组库)", "萌卡 MyCard (国内) [待开发]"], disabled=True)
        with c_test:
            st.write(""); st.write("")
            if st.button("📡 " + _("探测数据源 API 状态", "Test Connection"), **REPLAY_BUTTON_WIDTH):
                import online_fetcher
                fetcher = online_fetcher.YGOProDeckFetcher()
                with st.spinner("正在发送探测封包..."):
                    succ, msg = fetcher.test_connection()
                    if succ: st.success(msg)
                    else: st.error(msg)
        
        st.divider()
        daemon_running = False
        if os.path.exists(daemon_status_file):
            with open(daemon_status_file, "r", encoding="utf-8") as f: d_status = f.read()
            if d_status.startswith("RUNNING"):
                daemon_running = True
                st.success("🔄 " + d_status)
        
        # 🌟 核心：映射官方真实底层 API 标签 (全量豪华版)
        api_tags = {
            # --- 🏆 比赛上位 (Tournament) ---
            "🏆 TCG 比赛上位 (Tournament TCG)": "Tournament Meta Decks",
            "🏆 OCG 比赛上位 (Tournament OCG)": "Tournament Meta Decks OCG",
            "🏆 OCG-CN 比赛上位 (Tournament OCG-CN)": "Tournament Meta Decks OCG-CN",
            "🏆 世界赛上位 (Tournament Worlds)": "Tournament Meta Decks World Championship",
            
            # --- ⚔️ 竞技环境 (Competitive) ---
            "⚔️ 竞技天梯 (Meta Decks)": "Meta Decks",
            "⚔️ 历届世界赛构筑 (World Championship)": "World Championship Decks",
            
            # --- 🎉 休闲与娱乐 (Casual) ---
            "🎉 非主流/绝活 (Non-Meta)": "Non-Meta Decks",
            "📺 动漫主题卡组 (Anime Decks)": "Anime Decks",
            "🎈 纯娱乐卡组 (Fun/Casual)": "Fun/Casual Decks",
            "🧠 构筑研讨 (Theorycrafting)": "Theorycrafting Decks",
            
            # --- 🎮 其他游戏与特殊赛制 ---
            "🎮 大师决斗 (Master Duel)": "Master Duel Decks",
            "🕰️ Edison 环境 (Edison Format)": "Edison Format",
            "🕰️ Goat 环境 (Goat Format)": "Goat Format",
            "🕰️ 疾速决斗 (Speed Duel)": "Speed Duel Decks",
            "🌍 全部分类无限制 (All)": "All"
        }

        # 1. 抓取与添加新卡池
        with st.expander(_("➕ 初始化/拉取新卡池", "Fetch New Pool"), expanded=True):
            f1, f2, f3, f4 = st.columns([4, 3, 2, 2])
            with f1: fetch_label = st.selectbox(_("选择目标卡组池标签 (API 映射)", "Select Target Pool Label"), list(api_tags.keys()), key="ftag")
            with f2: fetch_mode = st.radio(_("抓取深度模式", "Fetch Depth Mode"), [_("🆕 最新顺序", "🆕 Latest"), _("🌌 历史随机", "🌌 Random")], horizontal=True, key="fmode")
            with f3: fetch_limit = st.number_input(_("抓取数量", "Fetch Quantity"), min_value=5, max_value=200, value=30, step=10, key="flimit")
            with f4: pool_limit = st.number_input(_("单池上限", "Pool Limit"), min_value=5, max_value=10000, value=100, step=10, key="fpool_limit")
            
            real_api_tag = api_tags[fetch_label]
            is_rand = "🌌" in fetch_mode
            mode_tag = "Rand" if is_rand else "Latest"
            auto_folder_name = f"ygopd_{real_api_tag.replace(' ', '')}_{mode_tag}"
            
            if st.button("📥 " + _(f"抓取并添加到订阅清单: {auto_folder_name}", "Fetch & Add to List"), type="primary", **REPLAY_BUTTON_WIDTH):
                with st.spinner("正在突破天梯拉取数据..."):
                    import online_fetcher, random
                    fetcher = online_fetcher.YGOProDeckFetcher()
                    # 🌟 核心突破：强制将随机偏移量乘以 20，完美骗过 WordPress 的分页系统
                    offset = random.randint(1, 100) * 20 if is_rand else 0
                    
                    succ, msg = fetcher.fetch_decks(
                        limit=fetch_limit,
                        target_dir=resolve_online_pool_path(auto_folder_name),
                        api_category=real_api_tag,
                        offset=offset,
                        pool_limit=pool_limit,
                    )
                    
                    if succ:
                        try:
                            with open(tasks_file, 'r', encoding='utf-8') as f: tasks = json.load(f)
                        except: tasks = {}
                        
                        if auto_folder_name not in tasks:
                            tasks[auto_folder_name] = {
                                "api_category": real_api_tag, "is_rand": is_rand,
                                "base_limit": fetch_limit, "update_limit": fetch_limit, "auto_update": False,
                                "pool_limit": pool_limit,
                                "last_update": time.strftime("%m-%d %H:%M")
                            }
                        else:
                            tasks[auto_folder_name].update({
                                "api_category": real_api_tag,
                                "is_rand": is_rand,
                                "update_limit": fetch_limit,
                                "pool_limit": pool_limit,
                                "last_update": time.strftime("%m-%d %H:%M"),
                            })
                        
                        with open(tasks_file, 'w', encoding='utf-8') as f: json.dump(tasks, f, indent=4)
                        st.success(f"{msg} (偏移深度: {offset})")
                        time.sleep(1.5)
                        st.rerun()
                    else: st.error(msg)
        
        # 2. 全局守护进程控制器
        st.markdown("#### 🤖 " + _("后台自动更新守护进程", "Auto-Update Daemon"))
        col_int, col_btn = st.columns([3, 1])
        with col_int:
            global_interval = st.number_input(_("全局循环间隔 (小时) | 建议 0.5 ~ 24", "Global Interval (Hours)"), min_value=0.5, max_value=72.0, value=12.0, step=0.25)
            st.caption(_("守护进程会将下方【允许自动】的任务均匀分散到此时间段内执行，完美规避 API 封禁。", ""))
        
        with col_btn:
            st.write(""); st.write("")
            if daemon_running:
                if st.button("🛑 " + _("停止守护", "Stop Daemon"), type="primary", **REPLAY_BUTTON_WIDTH):
                    with open(daemon_status_file, "w", encoding="utf-8") as f: f.write("STOPPED")
                    st.rerun()
            else:
                if st.button("⚙️ " + _("启动后台守护", "Start Daemon"), type="secondary", **REPLAY_BUTTON_WIDTH):
                    with open(daemon_status_file, "w", encoding="utf-8") as f: f.write(f"RUNNING: 守护中 (全局间隔 {global_interval}H)")
                    
                    def bg_daemon_task(interval_hrs):
                        import online_fetcher, random, time
                        while True:
                            try:
                                with open(tasks_file, 'r', encoding='utf-8') as f:
                                    content = f.read()
                                    tasks = json.loads(content) if content else {}
                            except: tasks = {}
                            
                            active_tasks = [k for k, v in tasks.items() if v.get('auto_update', False)]
                            if not active_tasks:
                                for _ in range(60):
                                    if os.path.exists(daemon_status_file) and open(daemon_status_file, "r", encoding="utf-8").read().strip() == "STOPPED":
                                        os.remove(daemon_status_file); return
                                    time.sleep(1)
                                continue
                                
                            interval_sec = int(interval_hrs * 3600)
                            gap_sec = max(10, interval_sec // len(active_tasks)) 
                            
                            for task_name in active_tasks:
                                if os.path.exists(daemon_status_file) and open(daemon_status_file, "r", encoding="utf-8").read().strip() == "STOPPED":
                                    os.remove(daemon_status_file); return
                                
                                cfg = tasks[task_name]
                                try:
                                    fetcher = online_fetcher.YGOProDeckFetcher()
                                    offset = random.randint(1, 100) * 20 if cfg.get('is_rand') else 0
                                    success, _ = fetcher.fetch_decks(
                                        limit=cfg.get('update_limit', 10),
                                        target_dir=resolve_online_pool_path(task_name),
                                        api_category=cfg.get('api_category'),
                                        offset=offset,
                                        pool_limit=cfg.get('pool_limit', 100),
                                    )
                                    if success:
                                        tasks[task_name]['last_update'] = time.strftime("%m-%d %H:%M")
                                        with open(tasks_file, 'w', encoding='utf-8') as f: json.dump(tasks, f, indent=4)
                                except: pass
                                
                                for _ in range(gap_sec):
                                    if os.path.exists(daemon_status_file) and open(daemon_status_file, "r", encoding="utf-8").read().strip() == "STOPPED":
                                        os.remove(daemon_status_file); return
                                    time.sleep(1)
                                    
                    threading.Thread(target=bg_daemon_task, args=(global_interval,), daemon=True).start()
                    st.rerun()

        # 3. 缓存清单管理列表
        st.markdown("#### 📋 " + _("卡池更新管理列表", "Subscription List"))
        try:
            with open(tasks_file, 'r', encoding='utf-8') as f: current_tasks = json.load(f)
        except: current_tasks = {}
        
        if not current_tasks:
            st.info("暂无抓取记录。请在上方执行首次抓取！")
        else:
            for t_name, t_cfg in current_tasks.items():
                try:
                    task_pool_path = resolve_online_pool_path(t_name)
                except ValueError as error:
                    st.error(f"已忽略非法在线卡池任务 {t_name!r}: {error}")
                    continue
                with st.container(border=True):
                    col_name, col_mode, col_tog = st.columns([4, 2, 2])
                    col_name.write(f"🏷️ **{t_name}**\n\n<small>{_('上次:', 'Last Updated')}: {t_cfg.get('last_update', 'N/A')}</small>", unsafe_allow_html=True)
                    mode_options = [_("🆕 最新", "🆕 Latest"), _('🌌 随机', '🌌 Random')]
                    new_mode = col_mode.selectbox(
                        _('自动更新模式', 'Auto-Update Mode'),
                        mode_options,
                        index=1 if t_cfg.get('is_rand', False) else 0,
                        key=f"umode_{t_name}",
                    )
                    new_is_rand = new_mode == mode_options[1]
                    new_tog = col_tog.toggle(_("🔄 允许自动", "🔄 Allow Auto-Update"), value=t_cfg.get('auto_update', False), key=f"utog_{t_name}")

                    col_lim, col_cap, col_count, col_man, col_del = st.columns([2, 2, 2, 2, 1])
                    new_lim = col_lim.number_input(
                        _('更新量', 'Update Quantity'),
                        min_value=5,
                        max_value=200,
                        value=max(5, min(200, int(t_cfg.get('update_limit', 10)))),
                        step=5,
                        key=f"ulim_{t_name}",
                    )
                    configured_pool_limit = max(
                        5,
                        min(10000, int(t_cfg.get('pool_limit', 100))),
                    )
                    new_pool_limit = col_cap.number_input(
                        _('单池上限', 'Pool Limit'),
                        min_value=5,
                        max_value=10000,
                        value=configured_pool_limit,
                        step=10,
                        key=f"upool_{t_name}",
                    )
                    current_pool_size = 0
                    if os.path.isdir(task_pool_path) and not os.path.islink(task_pool_path):
                        current_pool_size = sum(
                            1
                            for name in os.listdir(task_pool_path)
                            if name.lower().endswith('.ydk')
                            and os.path.isfile(os.path.join(task_pool_path, name))
                            and not os.path.islink(os.path.join(task_pool_path, name))
                        )
                    col_count.metric(_('当前池', 'Current Pool'), f"{current_pool_size}/{new_pool_limit}")

                    if (
                        new_lim != t_cfg.get('update_limit')
                        or new_tog != t_cfg.get('auto_update')
                        or new_is_rand != t_cfg.get('is_rand', False)
                        or new_pool_limit != t_cfg.get('pool_limit', 100)
                        or 'pool_limit' not in t_cfg
                    ):
                        current_tasks[t_name]['update_limit'] = new_lim
                        current_tasks[t_name]['auto_update'] = new_tog
                        current_tasks[t_name]['is_rand'] = new_is_rand
                        current_tasks[t_name]['pool_limit'] = new_pool_limit
                        with open(tasks_file, 'w', encoding='utf-8') as f: json.dump(current_tasks, f, indent=4)
                    
                    if col_man.button("⚡ " + _("立即覆盖更新", "Force Update"), key=f"uman_{t_name}"):
                        import online_fetcher, random
                        with st.spinner(f"正在更新 {t_name}..."):
                            fetcher = online_fetcher.YGOProDeckFetcher()
                            offset = random.randint(1, 100) * 20 if new_is_rand else 0
                            succ, msg = fetcher.fetch_decks(
                                limit=new_lim,
                                target_dir=task_pool_path,
                                api_category=t_cfg.get('api_category'),
                                offset=offset,
                                pool_limit=new_pool_limit,
                            )
                            if succ:
                                current_tasks[t_name]['last_update'] = time.strftime("%m-%d %H:%M")
                                with open(tasks_file, 'w', encoding='utf-8') as f: json.dump(current_tasks, f, indent=4)
                                st.toast(f"✅ {t_name} 手动更新完毕：{msg}")
                            else: st.error(msg)
                            
                    if col_del.button("🗑️ " + _("删除任务", "Delete Task"), key=f"udel_{t_name}"):
                        del current_tasks[t_name]
                        with open(tasks_file, 'w', encoding='utf-8') as f: json.dump(current_tasks, f, indent=4)
                        st.rerun()

# ==========================================
# 📁 模块六：存储与日志仓库
# ==========================================
elif menu == _("📁 存储与日志仓库", "📁 Storage & Logs"):
    st.title(_("📁 存储与日志仓库", "📁 Storage & Logs Manager"))
    st.markdown(_("管理系统运行期间产生的所有日志、模型文件与 AI 心声记录。", 
                  "Manage all logs, models, and AI thoughts generated during system operation."))
    
    tab_logs, tab_audit_logs, tab_runtime_audits, tab_thoughts, tab_ingress, tab_models, tab_data, tab_tb = st.tabs([
        _("📜 系统日志", "📜 System Logs"),
        _("🛡️ V3 审计报告", "🛡️ V3 Audit Reports"),
        _("⏱️ 运行诊断", "⏱️ Runtime Diagnostics"),
        _("🧠 读心记录", "🧠 Thought Replays"),
        _("🧪 轨迹与模仿文件", "🧪 Trajectory & Imitation Files"),
        _("🤖 模型仓库", "🤖 Model Storage"),
        _("📊 对局大盘数据", "📊 Match Data"),
        _("📉 TensorBoard 数据", "📉 TensorBoard Runs"),
    ])
    
    # 🌟 定义一个通用的文件管理器模板函数，直接消灭重复代码
    def build_file_manager(folder_path, ext, title_str, allow_view=False, allow_upload=False):
        """按目录和文件后缀展示分类管理，并明确导出与删除的作用范围"""
        os.makedirs(folder_path, exist_ok=True)
        files = sorted(glob.glob(os.path.join(folder_path, f"*{ext}")), key=os.path.getmtime, reverse=True)
        file_names = [os.path.basename(f) for f in files]
        st.subheader(title_str)
        st.caption(_(
            f"目录：{folder_path} ｜ 文件类型：{ext} ｜ {len(files)} 个文件。只管理此目录下的此类文件，不递归删除，也不联动删除其他类别。",
            f"Directory: {folder_path} | Type: {ext} | {len(files)} files. Only this category in this directory is managed; no recursive or cross-category deletion.",
        ))
        
        # --- 导入/上传功能 ---
        if allow_upload:
            uploaded = st.file_uploader(_(f"📥 上传 {ext} 文件", f"📥 Upload {ext} file"), type=[ext.replace('.', '')], accept_multiple_files=True, key=f"up_{folder_path}")
            if uploaded and st.button(_("💾 保存上传", "Save Uploads"), key=f"save_{folder_path}"):
                try:
                    for f in uploaded:
                        safe_name = validate_local_asset_name(f.name, required_suffix=ext)
                        f.seek(0)
                        with open(os.path.join(folder_path, safe_name), "wb") as out:
                            shutil.copyfileobj(f, out, length=1024 * 1024)
                    st.success(_("✅ 上传成功！", "✅ Uploaded!"))
                    st.rerun()
                except Exception as error:
                    st.error(_(f"上传被拒绝: {error}", f"Upload rejected: {error}"))
            st.divider()

        if not files:
            st.info(_(f"{folder_path} 目录下暂无 {ext} 文件。", f"No {ext} files found in {folder_path}."))
            return

        # --- 导出/查看功能 ---
        sel_view = st.selectbox(
            _("🔍 选择文件操作 (查看/导出)", "🔍 Select file for View/Export"), file_names,
            key=f"view_{folder_path}",
            help=_("选择只用于查看或下载，不会转换、审查、训练或删除文件",
                   "Selection is for viewing/downloading only; it does not convert, audit, train or delete anything."),
        )
        if sel_view:
            file_to_read = os.path.join(folder_path, sel_view)
            with open(file_to_read, "rb") as f: file_bytes = f.read()
            
            st.download_button(_("⬇️ 导出 (下载) 此文件", "Export (Download) this file"), data=file_bytes,
                               file_name=sel_view, **get_stretch_width_args(st.download_button), key=f"dl_{folder_path}")
            
            if allow_view:
                with st.expander(_("👀 预览文件尾部内容", "Preview File Content (Tail)")):
                    try:
                        content = file_bytes.decode('utf-8', errors='replace')
                        # 日志太长会导致浏览器卡死，只展示最后 10000 个字符
                        display_content = content[-10000:] if len(content) > 10000 else content
                        if len(content) > 10000: st.caption("*(文件过长，仅展示尾部内容)*")
                        st.code(display_content, language="bash" if ext == ".log" else "json")
                    except Exception as e:
                        st.warning(_("无法预览此文件。", "Cannot preview this file."))
        st.divider()
        
        # --- 批量删除功能 ---
        c_del, c_clr = st.columns([2, 1])
        with c_del:
            st.markdown(f"**🗑️ {_('批量删除：', 'Batch Delete: ')}{title_str}**")
            sel_del = st.multiselect(
                _("勾选要删除的文件", "Select files to delete"), file_names, key=f"del_{folder_path}",
                help=_(f"仅删除 {folder_path} 中勾选的 {ext} 文件。删除不可在界面内撤销，请先下载备份。",
                       f"Deletes only selected {ext} files in {folder_path}. There is no UI undo; download backups first."),
            )
            if st.button(_(f"删除选中的{title_str}", f"Delete selected {title_str}"), key=f"btn_del_{folder_path}"):
                if sel_del:
                    for f in sel_del: os.remove(os.path.join(folder_path, f))
                    st.success(_("✅ 删除成功！", "✅ Deleted!"))
                    st.rerun()
                else:
                    st.warning(_("请先勾选文件！", "Please select files first!"))
                    
        # --- 安全清空功能 (双重确认锁) ---
        with c_clr:
            st.markdown(f"**🧨 {_('危险操作区', 'Danger Zone')}**")
            with st.expander(_(f"清空{title_str}…", f"Clear {title_str}…")):
                st.error(_(f"将删除 `{folder_path}` 下全部 {len(files)} 个 `{ext}` 文件；不会删除其他后缀或子目录中的文件。请先备份。",
                           f"Deletes all {len(files)} `{ext}` files in `{folder_path}`, not other extensions or subdirectories. Back up first."))
                confirm = st.checkbox(_(f"我确认清空{title_str}", f"I confirm clearing {title_str}"), key=f"chk_clr_{folder_path}")
                # 只有勾选了确认框，删除按钮才会解锁 (disabled=not confirm)
                if st.button(_(f"清空全部{title_str}", f"Clear all {title_str}"), type="primary", disabled=not confirm, key=f"btn_clr_{folder_path}"):
                    for f in files: os.remove(f)
                    st.success(_("✅ 已全部清空！", "✅ Cleared all!"))
                    st.rerun()

    # 渲染标签页的内容
    with tab_logs:
        build_file_manager("./system_logs", ".log", _("系统运行日志", "System Logs"), allow_view=True, allow_upload=False)
    with tab_audit_logs:
        st.caption(_(
            "管理训练、竞技场和 RuleBot 自检产生的 Model Protocol V3 诊断 JSON；正在采集的报告删除后可能在下次周期刷新时重新生成。",
            "Manage Model Protocol V3 diagnostic JSON reports produced by training, Arena, and RuleBot self-check. A report from an active run may be recreated at its next periodic flush.",
        ))
        build_file_manager(
            "./system_logs/protocol_v3_audit",
            ".json",
            _("V3 观测审计报告", "V3 Observation Audit Reports"),
            allow_view=True,
            allow_upload=False,
        )
    with tab_runtime_audits:
        st.caption(_("中央推理计时用于查找采集速度瓶颈；观测字段对照用于检查玩家端信息差异。在下方分别查看、导出或清理报告",
                     "Inference timings identify collection bottlenecks; observation comparisons show player-side information differences. View, export or clean up each report group below"))
        build_file_manager('./system_logs/inference_profiles', '.json', _("中央推理分段计时", "Central Inference Stage Timings"), allow_view=True)
        st.divider()
        build_file_manager('./system_logs/player_view_audit', '.json', _("原生 / 玩家观测字段对照", "Native / Player Observation Field Comparison"), allow_view=True)
    with tab_thoughts:
        build_file_manager("./ai_thoughts", ".json", _("AI 读心记录", "AI Thought Records"), allow_view=True, allow_upload=False)
        build_file_manager("./replays/core_trajectories", ".core.jsonl.gz", _("规范 Core 轨迹", "Canonical Core Trajectories"), allow_view=False, allow_upload=False)
    with tab_ingress:
        st.caption(_("录像检查、重建和学习数据准备已移至“启动与监控中枢 → 独立模仿学习 → 1. 采集 / 录像一站式准备”。此页仅查看、下载和清理文件。",
                     "Replay checks, reconstruction and demonstration preparation moved to Control & Logs → Independent Imitation → tab 1. This page only views, downloads and cleans up files."))
        st.subheader(_("按来源 / 批次选择文件", "Select Files by Source / Batch"))
        st.write(_("一次采集、准备或评测生成的捕获、轨迹、缓存、报告和日志归为同批；BC 检查点与对应 TensorBoard 归为同一实验批次。旧文件仅按记录中的直接来源关联，不按相似文件名猜测。",
                   "Captures, traces, caches, reports and logs from one collection/preparation/evaluation share a batch. BC checkpoints and matching TensorBoard files share an experiment batch. Legacy grouping uses direct recorded provenance, not similar filenames."))
        include_legacy = st.checkbox(_("同时索引旧版录像与轨迹报告", "Include Legacy Replays & Trace Reports"), value=True, key='imitation_files_legacy',
            help=_("读取旧捕获摘要和报告里的直接来源，以关联同一原文件的转换结果。不会重放、不加载模型；文件多时首次扫描会稍久。",
                   "Reads legacy digests and direct report references to associate converted copies with their source. No replay/model loading; large inventories take longer to scan."))
        if st.button(_("读取 / 刷新批次文件列表", "Read / Refresh Batch Files"), key='imitation_files_refresh',
            help=_("只扫描受管理目录；不会沿dataset.json去读取或删除外部来源。新增输出后点击刷新。", "Scans managed directories only, never following dataset.json into external sources. Refresh after generating outputs.")):
            from integrations.imitation.data import imitation_artifacts
            st.session_state.imitation_file_inventory = imitation_artifacts(PROJECT_ROOT, include_legacy=include_legacy)
        inventory = st.session_state.get('imitation_file_inventory', [])
        if inventory:
            category_names = {'source': _("原始录像", "Source Replay"), 'capture': _("原始捕获", "Raw Capture"),
                'trajectory': _("转换轨迹", "Converted Trace"), 'cache': _("示范缓存", "Example Cache"),
                'report': _("清单 / 报告", "Manifest / Report"), 'log': _("Bot日志", "Bot Log"),
                'model': _("BC检查点", "BC Checkpoint"), 'tensorboard': 'TensorBoard', 'replay': _("全息录像", "Holographic Replay")}
            groups = sorted({row['batch'] for row in inventory})
            batch_sources = {row['batch']: row.get('source', row['batch'].removeprefix('source/')) for row in inventory}
            selected_batches = st.multiselect(_("同一来源 / 工作批次", "Source / Workflow Batch"), groups, key='imitation_files_batches',
                format_func=lambda value: f"{batch_sources[value]} · {value}",
                help=_("选择一个或多个批次缩小范围；model/前缀表示BC实验，data/表示采集/准备/评测，source/表示旧来源关联。",
                       "Select batches to narrow scope. model/ means a BC experiment, data/ collection/preparation/evaluation, source/ a legacy provenance group."))
            categories = sorted({row['category'] for row in inventory})
            selected_categories = st.multiselect(_("文件类别", "File Categories"), categories, default=categories, key='imitation_files_categories',
                format_func=lambda value: category_names[value],
                help=_("默认全部；取消某类可只清理缓存或报告，保留捕获/模型。", "All by default; deselect categories to retain captures/models while clearing caches or reports."))
            visible_files = [row for row in inventory if (not selected_batches or row['batch'] in selected_batches)
                             and row['category'] in selected_categories]
            visible_paths = sorted(row['path'] for row in visible_files)
            st.caption(_(f"当前范围：{len(visible_paths)} 个文件，合计 {sum(row['bytes'] for row in visible_files)/1024**2:.1f} MiB。只操作列出的文件，不联动删除清单引用的外部来源。",
                         f"Current scope: {len(visible_paths)} files, {sum(row['bytes'] for row in visible_files)/1024**2:.1f} MiB. Operations affect listed files, not externally referenced sources."))
            st.session_state.imitation_files_selected = [path for path in st.session_state.get('imitation_files_selected', []) if path in visible_paths]
            if st.button(_("选中当前批次范围的全部文件", "Select All Files in the Current Batch Scope"), key='imitation_files_select_batch',
                disabled=not selected_batches or not visible_paths,
                help=_("把已选择批次中当前类别的全部文件加入下方待删除列表；这一步不会删除。", "Selects all visible categories in the chosen batches below; this action deletes nothing.")):
                st.session_state.imitation_files_selected = visible_paths
            selected_files = st.multiselect(_("待删除文件（可逐个调整）", "Files to Delete (Individually Adjustable)"), visible_paths,
                key='imitation_files_selected', help=_("先按批次全选，再取消要保留的文件。删除检查点或缓存会使引用它们的任务无法继续，删除操作不可撤销。",
                    "Select by batch, then deselect files to keep. Removing checkpoints/caches prevents their reuse; deletion cannot be undone."))
            busy_files = is_process_alive(st.session_state.running_pid, st.session_state.running_process_create_time)
            if st.button(_("删除所选批次文件", "Delete Selected Batch Files"), key='imitation_files_delete',
                disabled=not selected_files or busy_files,
                help=_("只删除上方明确选中的文件，并移除变空的批次子目录。托管任务运行时禁用；不修改任何网络或训练设置。",
                       "Deletes only explicitly selected files and empty batch subdirectories. Disabled during managed tasks; no network/training settings change.")):
                try:
                    from integrations.imitation.data import delete_imitation_artifacts, imitation_artifacts
                    deleted = delete_imitation_artifacts(selected_files, PROJECT_ROOT)
                    st.session_state.imitation_file_inventory = imitation_artifacts(PROJECT_ROOT, include_legacy=include_legacy)
                    st.success(_(f"已删除 {deleted} 个文件。", f"Deleted {deleted} files."))
                    st.rerun()
                except (ValueError, OSError) as error:
                    st.error(str(error))
            preview_file = st.selectbox(_("单文件查看 / 导出", "View / Export One File"), visible_paths, key='imitation_files_preview',
                help=_("仅从当前文件范围选择；点击下方按钮才读取内容，避免自动加载大型PTH/缓存。", "Choose within current scope; content loads only after clicking below, avoiding automatic large-checkpoint/cache reads."))
            if st.button(_("读取选中文件以预览 / 下载", "Load Selected File for Preview / Download"), key='imitation_files_load', disabled=not preview_file,
                help=_("文件内容会进入WebUI内存；大型检查点优先直接复制本地文件。", "Loads file contents into WebUI memory; copying large checkpoints locally is preferable.")):
                from pathlib import Path
                target = (Path(PROJECT_ROOT) / preview_file).resolve()
                if not target.is_relative_to(Path(PROJECT_ROOT).resolve()) or target.is_symlink():
                    st.error(_("文件路径已变化，请刷新列表。", "File path changed; refresh the inventory."))
                else:
                    with open(target, 'rb') as stream:
                        content = stream.read()
                    st.download_button(_("下载此文件", "Download This File"), content, file_name=target.name, key='imitation_files_download')
                    if target.suffix == '.json' and len(content) <= 1024*1024:
                        try:
                            st.json(json.loads(content))
                        except ValueError:
                            st.code(content.decode('utf-8', errors='replace')[-10000:])
        else:
            st.info(_("点击“读取 / 刷新批次文件列表”管理新模仿批次；下方仍可逐类管理旧文件。", "Read/refresh the inventory to manage imitation batches; legacy category managers remain below."))
        st.divider()
        st.subheader(_("旧版分类文件管理", "Legacy File Categories"))
        st.caption(_("以下入口仅管理各目录的指定文件，不执行转换、划分或专家重放。", "These managers only handle files; they perform no conversion, splitting or expert replay."))
        with st.expander(_("📡 Link 原始捕获", "📡 Link Raw Captures")):
            build_file_manager('./replays/link_captures', '.link.jsonl.gz', _("Link 原始捕获", "Link Raw Captures"))
        with st.expander(_("🎞️ 导入诊断轨迹", "🎞️ Imported Diagnostic Traces")):
            build_file_manager('./replays/imported_trajectories', '.core.jsonl.gz', _("导入诊断轨迹", "Imported Diagnostic Traces"))
        with st.expander(_("📋 旧入口诊断报告", "📋 Legacy Ingress Reports")):
            build_file_manager('./replay_data/ingest_reports', '.json', _("入口诊断报告", "Ingress Reports"), allow_view=True)
        with st.expander(_("🗂️ 旧数据质量清单", "🗂️ Legacy Dataset Manifests")):
            build_file_manager('./replay_data/datasets', '.json', _("数据质量清单", "Dataset Manifests"), allow_view=True)
        with st.expander(_("🧑‍🏫 旧专家样本报告", "🧑‍🏫 Legacy Expert Reports")):
            build_file_manager('./replay_data/expert_reports', '.json', _("专家样本报告", "Expert Reports"), allow_view=True)
    with tab_models:
        st.markdown("### 🧬 " + _("按模型 UUID 管理制品", "Artifacts grouped by model UUID"))
        st.caption(_(
            "PTH、ONNX 主图、ONNX 外置权重和轮次清单会按同一模型 UUID 与内置轮次归档。",
            "PTH, ONNX graphs, external ONNX data and iteration manifests are grouped by embedded UUID and iteration.",
        ))
        model_dir = st.selectbox(_("模型目录（含BC与PPO分支）", "Model Directory (BC & PPO Branches)"),
            model_repository_directories('./models'), key='storage_model_directory',
            format_func=lambda path: os.path.relpath(path, PROJECT_ROOT),
            help=_("自动发现模型所在子目录。BC与PPO分支按目录/UUID隔离，选择对应目录即可查看、下载、删除制品；不移动原文件。",
                   "Discovers model subdirectories. BC/PPO branches remain isolated by directory/UUID; choose a directory to view/export/delete artifacts without moving files."))
        os.makedirs(model_dir, exist_ok=True)

        uploaded_models = st.file_uploader(
            _("📥 上传模型制品（可一次选择完整 ONNX 制品组）", "📥 Upload model artifacts as a complete bundle"),
            type=["pth", "onnx", "data", "json"],
            accept_multiple_files=True,
            key="model_artifact_bundle_upload",
            help=_(
                "ONNX 使用外置权重时必须同时选择 .onnx 与对应 .onnx.data；轮次清单可一并上传。",
                "External-data ONNX uploads must include both .onnx and the referenced .onnx.data file; manifests may be uploaded too.",
            ),
        )
        if uploaded_models and st.button(_("💾 校验并保存模型制品", "💾 Validate and save artifacts"), key="save_model_artifact_bundle"):
            try:
                seen_upload_names = set()
                with tempfile.TemporaryDirectory(prefix=".web_model_upload_", dir=model_dir) as stage_dir:
                    for uploaded in uploaded_models:
                        safe_name = validate_model_artifact_filename(uploaded.name)
                        folded_name = safe_name.casefold()
                        if folded_name in seen_upload_names:
                            raise ValueError(f"上传文件名重复: {safe_name}")
                        seen_upload_names.add(folded_name)
                        uploaded.seek(0)
                        with open(os.path.join(stage_dir, safe_name), "xb") as output:
                            shutil.copyfileobj(uploaded, output, length=1024 * 1024)
                    installed = install_model_artifact_bundle(
                        stage_dir,
                        model_dir,
                        require_all_artifacts=True,
                    )
                load_model_repository.clear()
                st.success(_(
                    f"✅ 已安全导入 {len(installed['files'])} 个模型制品文件。",
                    f"✅ Safely imported {len(installed['files'])} model artifact files.",
                ))
                st.rerun()
            except Exception as error:
                st.error(_(f"模型制品导入被拒绝: {error}", f"Model artifact import rejected: {error}"))

        st.divider()
        repository = load_model_repository(
            model_dir,
            get_model_identity_signature(model_dir),
        )
        pools = repository["pools"]
        invalid_artifacts = repository["invalid"]

        if pools:
            pool_ids = sorted(
                pools,
                key=lambda model_id: (
                    ",".join(pools[model_id]["prefixes"]).casefold(),
                    model_id,
                ),
            )

            def format_model_pool(model_id):
                """把模型 UUID 池格式化为便于选择的前缀与轮次摘要"""
                pool = pools[model_id]
                iterations = sorted(pool["iterations"])
                latest_name = pool['artifacts'][-1].get('display_name', ', '.join(pool['prefixes']))
                return (
                    f"{latest_name} | {model_id} | "
                    f"{len(iterations)} {_('个保存版本', 'saved versions')}"
                )

            selected_pool_id = st.selectbox(
                _("先选择模型池（UUID）", "Select model pool (UUID) first"),
                pool_ids,
                format_func=format_model_pool,
                key="storage_model_pool",
            )
            selected_pool = pools[selected_pool_id]
            if len(selected_pool["prefixes"]) > 1:
                st.warning(_(
                    "同一模型 UUID 出现多个前缀，已标记为身份异常；打包前会再次拒绝校验。",
                    "This UUID uses multiple prefixes. It is an identity anomaly and packaging will reject it.",
                ))
            st.code(selected_pool_id, language=None)

            artifact_rows = []
            pool_files = set()
            for artifact in selected_pool["artifacts"]:
                pool_files.update(artifact["files"])
                artifact_rows.append(
                    {
                        _("轮次", "Iteration"): artifact.get('source_iteration', artifact["iteration"]),
                        _("阶段", "Stage"): artifact.get('training_stage', 'ppo'),
                        _("完整模型名", "Model Name"): artifact.get('display_name', artifact['primary']),
                        _("累计PPO", "Cumulative PPO"): (artifact.get('training_lineage') or {}).get('ppo_iteration', artifact['iteration']),
                        _("累计BC", "Cumulative BC"): (artifact.get('training_lineage') or {}).get('bc_epochs', 0),
                        _("格式", "Format"): artifact["format"],
                        _("主文件", "Primary"): artifact["primary"],
                        _("完整制品文件", "Artifact files"): ", ".join(artifact["files"]),
                    }
                )
            st.dataframe(artifact_rows, **REPLAY_DATAFRAME_WIDTH, hide_index=True)

            downloadable_files = sorted(pool_files, key=str.casefold)
            selected_download = st.selectbox(
                _("选择单个制品文件下载（包含 .onnx.data）", "Select an individual artifact to download (including .onnx.data)"),
                downloadable_files,
                key="storage_model_download",
            )
            download_path = os.path.join(model_dir, selected_download)
            download_size = os.path.getsize(download_path)
            if download_size <= 256 * 1024 * 1024:
                with open(download_path, "rb") as download_stream:
                    st.download_button(
                        _("⬇️ 下载所选制品", "⬇️ Download selected artifact"),
                        data=download_stream.read(),
                        file_name=selected_download,
                        key="download_model_artifact",
                        **get_stretch_width_args(st.download_button),
                    )
            else:
                st.info(_(
                    f"该文件为 {download_size / (1024 ** 3):.2f} GiB。为避免 WebUI 内存翻倍，请从本地路径复制：{download_path}",
                    f"This file is {download_size / (1024 ** 3):.2f} GiB. Copy it from {download_path} to avoid duplicating it in WebUI memory.",
                ))

            iteration_options = sorted(selected_pool["iterations"])
            delete_iterations = st.multiselect(
                _("选择要删除的完整轮次制品", "Select complete artifact iterations to delete"),
                iteration_options,
                key="storage_delete_model_iterations",
                format_func=lambda value: ' / '.join(sorted({row.get('display_name', row['primary'])
                    for row in selected_pool['iterations'][value]})),
            )
            confirm_delete_iterations = st.checkbox(
                _("确认删除所选轮次的 PTH、ONNX、外置权重及清单", "Confirm deleting PTH, ONNX, external data and manifests for selected iterations"),
                key="confirm_delete_model_iterations",
            )
            if st.button(
                _("🗑️ 删除所选完整轮次", "🗑️ Delete selected complete iterations"),
                disabled=not (delete_iterations and confirm_delete_iterations),
                key="delete_model_iterations",
            ):
                files_to_delete = set()
                for iteration in delete_iterations:
                    for artifact in selected_pool["iterations"][iteration]:
                        files_to_delete.update(artifact["files"])
                for filename in files_to_delete:
                    safe_name = validate_model_artifact_filename(filename)
                    candidate = os.path.join(model_dir, safe_name)
                    if os.path.isfile(candidate) and not os.path.islink(candidate):
                        os.remove(candidate)
                load_model_repository.clear()
                st.success(_("✅ 已删除所选完整轮次。", "✅ Selected complete iterations deleted."))
                st.rerun()
        else:
            st.info(_("模型仓库中暂无可验证的当前协议模型。", "No verifiable current-protocol model is available."))

        if invalid_artifacts:
            with st.expander(_(
                f"⚠️ 无法归档或孤立的制品（{len(invalid_artifacts)}）",
                f"⚠️ Invalid or orphan artifacts ({len(invalid_artifacts)})",
            )):
                st.dataframe(invalid_artifacts, **REPLAY_DATAFRAME_WIDTH, hide_index=True)
                invalid_names = [item["file"] for item in invalid_artifacts]
                delete_invalid = st.multiselect(
                    _("选择要删除的异常文件", "Select invalid files to delete"),
                    invalid_names,
                    key="delete_invalid_model_artifacts",
                )
                if st.button(
                    _("删除所选异常文件", "Delete selected invalid files"),
                    disabled=not delete_invalid,
                    key="delete_invalid_model_artifacts_button",
                ):
                    for filename in delete_invalid:
                        safe_name = validate_model_artifact_filename(filename)
                        candidate = os.path.join(model_dir, safe_name)
                        if os.path.isfile(candidate) and not os.path.islink(candidate):
                            os.remove(candidate)
                    load_model_repository.clear()
                    st.rerun()
    with tab_data: # <--- 新增
        st.caption(_("match_history_ 为普通卡池记录，windbot_history_ 为 WindBot 独立记录；同一运行标识对应同批训练。", "match_history_ contains ordinary pool data; windbot_history_ contains WindBot data. Matching run IDs belong to the same training run."))
        build_file_manager("./web_data", ".csv", _("训练对局数据（普通卡池与WindBot）", "Training Matches (Pools and WindBot)"), allow_view=True, allow_upload=False)
    # 🌟 修复：TensorBoard 专属多选删除与一键清空逻辑
    with tab_tb:
        st.markdown("### 📉 " + _("TensorBoard 运行记录管理", "TensorBoard Runs Management"))
        st.markdown(_("TensorBoard 日志为庞大的二进制流，此处提供分文件夹批量删除与一键清理功能。", 
                      "Manage TensorBoard event files. Support for batch deletion and one-click purging."))
        
        tb_dir = "./runs"
        os.makedirs(tb_dir, exist_ok=True)
        
        # 获取所有运行记录文件夹
        run_folders = sorted([f for f in os.listdir(tb_dir) if os.path.isdir(os.path.join(tb_dir, f))], reverse=True)
        
        # 实时容量统计
        tb_size = sum(os.path.getsize(os.path.join(dirpath, f)) for dirpath, _, filenames in os.walk(tb_dir) for f in filenames)
        st.info(f"**{_('当前 ./runs 目录占用空间', 'Current Disk Usage')}:** {tb_size / (1024 * 1024):.2f} MB")
        
        if run_folders:
            # 🌟 新增：批量多选删除区
            st.markdown("#### 📂 " + _("记录列表", "Run Records"))
            selected_runs = st.multiselect(_("选择要删除的特定记录", "Select specific runs to delete"), run_folders)
            if st.button(_("🗑️ 删除选中记录", "Delete Selected Runs"), type="secondary", disabled=not selected_runs):
                for folder in selected_runs:
                    shutil.rmtree(os.path.join(tb_dir, folder))
                st.success(_("✅ 指定记录已清理！", "✅ Selected runs cleared!"))
                st.rerun()

            # 原有的危险操作区
            with st.expander(_("🧨 危险操作区 (一键清空...)", "Danger Zone (Clear All...)")):
                st.error(_(f"将彻底删除 `{tb_dir}` 下所有文件！注意：这会重置所有历史训练曲线！", 
                           f"Will completely delete all files in `{tb_dir}`!"))
                confirm_tb = st.checkbox(_("我确认清空", "I confirm to clear"), key="chk_clr_runs")
                
                if st.button(_("彻底清空所有数据", "Clear ALL Data"), type="primary", disabled=not confirm_tb):
                    shutil.rmtree(tb_dir)
                    os.makedirs(tb_dir, exist_ok=True)
                    st.success(_("✅ 已全部清空记录！", "✅ Cleared all!"))
                    st.rerun()
        else:
            st.info(_("暂无运行记录", "No run records found."))

# ==========================================
# 👁️ 模块七：全息读心回放 (战术沙盘 V7.0)
# ==========================================
elif menu == _("👁️ 全息读心回放", "👁️ Holographic Replay"):
    import time
    import re
    
    st.title(_("👁️ 全息战术沙盘", "👁️ Holographic Tactical Board"))
    st.markdown(_("真实坐标系连线，沉浸式悬停状态窗，动态墓地/额外/除外实体渲染。", 
                  "True coordinate SVG tracking, immersive hover tooltips, and dynamic off-field rendering."))
    
    log_dir = "./ai_thoughts"
    os.makedirs(log_dir, exist_ok=True)
    json_files = sorted(set(glob.glob(os.path.join(log_dir, "*.json"))
        + glob.glob('./replay_data/imitation/**/replays/**/*.json', recursive=True)), key=os.path.getmtime, reverse=True)
    
    if not json_files:
        st.info(_("暂无录像文件。请先在竞技场生成对局。", "No replay files found."))
    else:
        c_file, c_play, c_speed = st.columns([4, 1, 2], vertical_alignment="bottom")
        previous_file = st.session_state.get("replay_loaded_file")
        if st.session_state.get("replay_file_picker") not in json_files:
            st.session_state.replay_file_picker = previous_file if previous_file in json_files else json_files[0]
        with c_file:
            sel_file = st.selectbox(_("📂 选择录像文件", "Select Replay File"), json_files,
                key="replay_file_picker", format_func=os.path.normpath,
                help=_("同时列出普通竞技场与独立模仿评测录像，路径区分批次及候选/基线。", "Includes ordinary Arena and independent imitation evaluation replays, distinguished by batch and candidate/baseline path."))
        
        file_stat = os.stat(sel_file)
        file_signature = (sel_file, file_stat.st_mtime_ns, file_stat.st_size)
        document = st.session_state.get("replay_document")
        if document is None or document["signature"] != file_signature:
            from decision_evaluation import replay_evaluation_summary
            with open(sel_file, encoding="utf-8") as replay_stream:
                try:
                    replay_data = json.load(replay_stream)
                except (ValueError, UnicodeError):
                    replay_data = {}
            if not isinstance(replay_data, dict):
                replay_data = {}
            retry_spans = greedy_replay_retry_spans(replay_data)
            skipped = {i for start, (end, _) in retry_spans.items() for i in range(start + 1, end)}
            document = {"signature": file_signature, "data": replay_data,
                        "summary": replay_evaluation_summary(replay_data), "retry_spans": retry_spans,
                        "visible_steps": [i for i in range(len(get_replay_frames(replay_data))) if i not in skipped]
                                         if retry_spans else ()}
            st.session_state.replay_document = document
        replay_data = document["data"]
        replay_frames = get_replay_frames(replay_data)
        max_steps = max(0, len(replay_frames) - 1)
        sync_replay_session(st.session_state, sel_file, max_steps)
        def on_speed_change():
            if st.session_state.is_playing:
                st.session_state.replay_tick_due = time.monotonic() + st.session_state.slider_play_speed

        speed = c_speed.slider(_("⏱️ 播放间隔（秒）", "⏱️ Playback interval (seconds)"), 0.5, 5.0, 1.5, 0.5,
                               key="slider_play_speed", on_change=on_speed_change)

        def toggle_play():
            """在主页面启停计时器，开始后立即推进，再按设定间隔播放"""
            at_end = st.session_state.replay_step == max_steps
            if not st.session_state.is_playing:
                if at_end:
                    set_replay_cursor(st.session_state, 0, max_steps)
                st.session_state.replay_tick_due = time.monotonic() + (speed if at_end else 0)
            st.session_state.is_playing = not st.session_state.is_playing

        play_label = _("⏸️ 暂停播放", "⏸️ Pause") if st.session_state.is_playing else _("▶️ 自动播放", "▶️ Play")
        c_play.button(play_label, type="primary" if st.session_state.is_playing else "secondary",
                      key="btn_toggle_play", disabled=max_steps == 0, on_click=toggle_play, **REPLAY_BUTTON_WIDTH)
        interval = speed if st.session_state.is_playing else None

        @st.fragment(run_every=interval)
        def render_replay_player():
            if not replay_frames:
                st.warning(_("录像格式过旧或损坏。", "Replay is empty or old format."))
                return
            # 手动跳转中断播放时，让页面撤销已注册的计时器
            if interval is not None and not st.session_state.is_playing:
                st.rerun()
            visible_steps = document["visible_steps"] if st.session_state.get("fold_replay_retries", True) else ()
            if interval is not None:
                now = time.monotonic()
                deadline = st.session_state.replay_tick_due
                if now + 0.025 >= deadline:
                    target = adjacent_replay_step(st.session_state.replay_step, 1, max_steps, visible_steps)
                    set_replay_cursor(st.session_state, target, max_steps)
                    st.session_state.replay_tick_due = max(deadline + interval, now + interval / 2)
                    if target == max_steps:
                        st.session_state.is_playing = False
                        st.rerun()

            # 定时片段可能更换执行线程，每次在当前线程打开卡库并在重绘结束时关闭
            replay_reader = CardReader(db_path=os.path.join(PROJECT_ROOT, 'cards.cdb'))
            try:
                render_replay_frame(replay_reader, visible_steps)
            finally:
                if replay_reader.conn is not None:
                    replay_reader.conn.close()

        def render_replay_frame(card_db_ui, visible_steps):
            # 提前注册透视开关状态，防止回收
            if "tgl_p1_hand" not in st.session_state: st.session_state.tgl_p1_hand = False
            if "tgl_p0_hand" not in st.session_state: st.session_state.tgl_p0_hand = True
            if "tgl_p1_set" not in st.session_state: st.session_state.tgl_p1_set = False
            if "tgl_p0_set" not in st.session_state: st.session_state.tgl_p0_set = True
            if "tgl_rotate_p1" not in st.session_state: st.session_state.tgl_rotate_p1 = True
            if "tgl_p1_confidence" not in st.session_state: st.session_state.tgl_p1_confidence = True

            st.markdown(f"**🤖 {_('模型', 'Model')}:** `{replay_data.get('model_name', 'Unknown')}` &nbsp;|&nbsp; **🏆 {_('胜者', 'Winner')}:** `P{replay_data.get('winner', '?')} ({replay_data.get('win_reason', '结束')})`")
            
            # --- 🎛️ 控制台 (绝对去重版) ---
            st.markdown("---")
            ctrl_prev, ctrl_next, ctrl_timeline = st.columns([1, 1, 7])
            
            def step_prev():
                """回退一帧并暂停，同步滑块与预测图游标。"""
                set_replay_cursor(st.session_state, adjacent_replay_step(st.session_state.replay_step, -1, max_steps, visible_steps), max_steps)
                st.session_state.is_playing = False
            def step_next():
                """前进一帧并暂停，同步滑块与预测图游标。"""
                set_replay_cursor(st.session_state, adjacent_replay_step(st.session_state.replay_step, 1, max_steps, visible_steps), max_steps)
                st.session_state.is_playing = False
            def on_slider():
                """跳转到滑块选定帧并暂停播放。"""
                st.session_state.replay_step = st.session_state.step_slider_widget
                st.session_state.is_playing = False

            ctrl_prev.button(_("⏮️ 上一步", "⏮️ Previous"), key="btn_prev_step", on_click=step_prev, **REPLAY_BUTTON_WIDTH)
            ctrl_next.button(_("⏭️ 下一步", "⏭️ Next"), key="btn_next_step", on_click=step_next, **REPLAY_BUTTON_WIDTH)
            if max_steps > 0:
                ctrl_timeline.slider(_("时间轴", "Timeline"), 0, max_steps, format=_("第 %d 步", "Step %d"), label_visibility="collapsed", key="step_slider_widget", on_change=on_slider)
            else:
                st.caption(_("该录像仅包含一个有效帧。", "This replay contains one frame."))
                
            t_col1, t_col2, t_col3, t_col4, t_col5, t_col6 = st.columns(6)
            t_col1.toggle("👁️ P1 手牌", key="tgl_p1_hand")
            t_col2.toggle("👁️ P0 手牌", key="tgl_p0_hand")
            t_col3.toggle("👁️ P1 盖卡", key="tgl_p1_set")
            t_col4.toggle("👁️ P0 盖卡", key="tgl_p0_set")
            t_col5.toggle("🔄 P1 翻转180°", key="tgl_rotate_p1")
            t_col6.toggle(_("📊 P1 置信度", "📊 P1 Confidence"), key="tgl_p1_confidence")

            if document["retry_spans"]:
                st.toggle(_("略过贪心回放中的重复回退", "Skip repeated greedy retries"), value=True, key="fold_replay_retries",
                          help=_("保留首次尝试与后续改选。拖动时间轴可查看任意原始帧。",
                                 "Keeps the first attempt and the changed choice. Seek to any raw frame on the timeline."))
                retry = document["retry_spans"].get(st.session_state.replay_step)
                if retry:
                    end, repeats = retry
                    start = st.session_state.replay_step + 1
                    st.caption(_(f"相同选择与回退又重复 {repeats} 次，共 {end - start} 步（原始第 {start}–{end - 1} 步）",
                                 f"Same choice and return repeated {repeats} more times across {end - start} steps (raw {start}–{end - 1})."))
            step_data = replay_frames[st.session_state.replay_step]
            from replay_evaluation_ui import render_replay_evaluations
            render_replay_evaluations(replay_data, st.session_state.replay_step, _, summary=document["summary"])
            state = get_replay_frame_state(replay_data, step_data)
            replay_decklists = get_replay_decklists(replay_data)
            api_lang = "sc" if lang == "🇨🇳 中文" else "en"

            frame_player = step_data.get("player")
            show_option_table = (
                frame_player != 1 or st.session_state.tgl_p1_confidence
            )
            preview_frame_id = f"{sel_file}:{st.session_state.replay_step}"
            if st.session_state.get("replay_preview_frame_id") != preview_frame_id:
                st.session_state.replay_preview_frame_id = preview_frame_id
                st.session_state.replay_preview_option_index = None
            preview_option_index = (
                st.session_state.get("replay_preview_option_index")
                if show_option_table
                else None
            )
            frame_visuals = get_frame_visuals(step_data, preview_option_index)
            chosen_opt = frame_visuals["chosen"]
            preview_opt = frame_visuals["preview"]
            action_desc = chosen_opt.get("desc", "")
            actor_data = frame_visuals["actor"]
            target_data = frame_visuals["targets"][0] if frame_visuals["targets"] else None
            target_keys = {
                (target.get("owner"), target.get("loc"), target.get("seq"))
                for target in frame_visuals["targets"]
                if target
            }
            event_data = frame_visuals["event"]

            css_style = """
            <style>
            .ygo-hand { display: flex; justify-content: center; gap: 5px; min-height: 90px; margin: 10px 0; background: rgba(0,0,0,0.2); padding: 5px; border-radius: 8px;}
            .ygo-board-wrapper { position: relative; width: max-content; margin: 0 auto; }
            .ygo-board {
                display: grid;
                grid-template-columns: 75px repeat(5, 75px) 75px;
                grid-template-rows: 106px 106px 106px 106px 106px;
                gap: 6px; justify-content: center;
                background: #1e1e1e; padding: 20px; border-radius: 12px; box-shadow: inset 0 0 20px #000;
            }
            .ygo-cell {
                width: 75px; height: 106px;
                border: 2px dashed #444; border-radius: 5px; display: flex; justify-content: center; align-items: center;
                background: rgba(0,0,0,0.4); position: relative;
            }
            .ygo-cell.empty-space { border: none; background: transparent; }
            
            .ygo-card-wrapper { transition: transform 0.2s; z-index: 10; display: flex; align-items: center; justify-content: center; height: 100%; width: 100%; position: relative;}
            .ygo-card-wrapper:hover { transform: scale(1.4); z-index: 999; }
            
            .ygo-card { width: 100%; height: auto; aspect-ratio: 59/86; object-fit: contain; border-radius: 4px; box-shadow: 2px 2px 5px rgba(0,0,0,0.6); pointer-events: auto;}
            .facedown { background: repeating-linear-gradient(45deg, #4a2e15, #4a2e15 10px, #36210f 10px, #36210f 20px); border: 2px solid #222; }
            
            /* 🌟 核心新增：透视幽灵特效 */
            @keyframes ghostPulse {
                0% { opacity: 0.5; box-shadow: 0 0 5px rgba(0, 255, 255, 0.4); }
                50% { opacity: 0.9; box-shadow: 0 0 15px rgba(0, 255, 255, 0.8); }
                100% { opacity: 0.5; box-shadow: 0 0 5px rgba(0, 255, 255, 0.4); }
            }
            .xray-ghost {
                animation: ghostPulse 2.5s infinite ease-in-out;
                border: 2px dashed rgba(0, 255, 255, 0.7) !important;
            }

            @keyframes pulseActor { 0% {box-shadow: 0 0 10px #0ff; border: 2px solid #0ff;} 50% {box-shadow: 0 0 25px #08f; border: 2px solid #08f;} 100% {box-shadow: 0 0 10px #0ff; border: 2px solid #0ff;} }
            .hl-actor { animation: pulseActor 1.5s infinite; border-radius: 4px;}
            @keyframes pulseTarget { 0% {box-shadow: 0 0 10px #f00; border: 2px solid #f00;} 50% {box-shadow: 0 0 25px #fa0; border: 2px solid #fa0;} 100% {box-shadow: 0 0 10px #f00; border: 2px solid #f00;} }
            .hl-target { animation: pulseTarget 1.5s infinite; border-radius: 4px;}
            
            .svg-overlay { position: absolute; top: 20px; left: 20px; width: calc(100% - 40px); height: calc(100% - 40px); pointer-events: none; z-index: 50; overflow: visible; }
            .dash-line { stroke-dasharray: 10; animation: dashAnim 1s linear infinite; }
            @keyframes dashAnim { to { stroke-dashoffset: -20; } }
            .deck-card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(52px, 1fr)); gap: 7px; padding: 8px 2px; }
            .deck-card-item { position: relative; min-width: 0; }
            .deck-card-item a { display: block; }
            .deck-card-count { position: absolute; right: -3px; bottom: -3px; min-width: 22px; padding: 1px 4px; border-radius: 10px; background: #00a9c7; color: white; font-size: 11px; font-weight: 700; text-align: center; box-shadow: 0 1px 4px #000; }
            .deck-list-empty { color: #888; padding: 12px; text-align: center; }
            [data-testid="column"] { padding: 0.2rem !important; }
            </style>
            """
            
            ATTR_MAP = {1:"地", 2:"水", 4:"炎", 8:"风", 16:"光", 32:"暗", 64:"神"}
            RACE_MAP = {1:"战士", 2:"魔法师", 4:"天使", 8:"恶魔", 16:"不死", 32:"机械", 64:"水", 128:"炎", 256:"岩石", 512:"鸟兽", 1024:"植物", 2048:"昆虫", 4096:"雷", 8192:"龙", 16384:"兽", 32768:"兽战士", 65536:"恐龙", 131072:"鱼", 262144:"海龙", 524288:"爬虫", 1048576:"念动力", 2097152:"幻神兽", 4194304:"创造神", 8388608:"幻龙", 16777216:"电子界", 33554432:"幻想魔"}

            def get_grid_pos(owner, loc, seq):
                if loc == 0x100:
                    return (3, 6) if owner == 0 else (3, 2)
                if owner == 0:
                    if loc == 0x04:
                        if seq < 5: return (4, seq + 2)
                        elif seq == 5: return (3, 3)
                        elif seq == 6: return (3, 5)
                    elif loc == 0x08:
                        if seq < 5: return (5, seq + 2)
                        elif seq == 5: return (4, 1)
                    elif loc == 0x10: return (4, 7)
                    elif loc == 0x20: return (3, 7)
                    elif loc == 0x40: return (5, 1)
                    elif loc == 0x01: return (5, 7)
                    elif loc == 0x02: return (6, 4)
                elif owner == 1:
                    if loc == 0x04:
                        if seq < 5: return (2, 6 - seq)
                        elif seq == 5: return (3, 5)
                        elif seq == 6: return (3, 3)
                    elif loc == 0x08:
                        if seq < 5: return (1, 6 - seq)
                        elif seq == 5: return (2, 7)
                    elif loc == 0x10: return (2, 1)
                    elif loc == 0x20: return (3, 1)
                    elif loc == 0x40: return (1, 7)
                    elif loc == 0x01: return (1, 1)
                    elif loc == 0x02: return (0, 4)
                return None

            def render_card(c, loc, owner, is_hand=False, force_faceup=False):
                if not c: return "" 
                code = c.get("code", 0)
                pos = c.get("pos", 0)
                seq = c.get("seq", 0)
                
                is_mine = (owner == 0)
                is_set = (pos in [0x2, 0x8, 0xa]) or (code == 0)
                
                should_hide = False
                if not force_faceup:
                    if is_hand: should_hide = not st.session_state.tgl_p0_hand if is_mine else not st.session_state.tgl_p1_hand
                    elif is_set: should_hide = not st.session_state.tgl_p0_set if is_mine else not st.session_state.tgl_p1_set
                
                is_def = pos in [0x4, 0x8, 0xa]
                is_monster_zone = (loc == 0x04) 
                
                rotation = 0
                if is_def and is_monster_zone:
                    rotation = 90 if is_mine else (-90 if st.session_state.tgl_rotate_p1 else 90)
                elif not is_mine and st.session_state.tgl_rotate_p1 and loc in [0x04, 0x08, 0x40, 0x10, 0x20]:
                    rotation = 180

                hl_class = ""
                if actor_data and actor_data.get('owner') == owner and actor_data.get('loc') == loc and actor_data.get('seq') == seq:
                    hl_class = " hl-actor"
                elif (owner, loc, seq) in target_keys:
                    hl_class = " hl-target"

                # 🌟 核心优化：透视特效仅作用于场上的里侧卡片 (排除手牌)
                # loc == 0x04 是怪兽区，loc == 0x08 是魔陷区
                is_on_field = (loc == 0x04 or loc == 0x08)
                xray_class = " xray-ghost" if (is_set and not should_hide and code != 0 and is_on_field) else ""

                c_name = card_db_ui.get_card_name(code) if code else "未知卡片"
                
                title = ""
                if is_set: title += "[面朝下] "
                elif is_hand: title += "[手牌] "
                title += f"【{c_name}】 ({code})"
                
                if code != 0:
                    stats = card_db_ui.get_full_stats(code)
                    t_race = RACE_MAP.get(stats[1], "未知")
                    t_attr = ATTR_MAP.get(stats[2], "未知")
                    if stats[8] > 0 or stats[9] > 0 or loc == 0x04: 
                        title += f"&#10;⚔️ ATK: {c.get('atk', stats[8])} | 🛡️ DEF: {c.get('def', stats[9])}"
                    if stats[3] > 0: title += f"&#10;⭐ 星级/阶级: {c.get('lvl', stats[3])}"
                    title += f"&#10;🧬 种族: {t_race} | 🔮 属性: {t_attr}"
                    if c.get("overlays", 0) > 0: title += f"&#10;💿 Xyz 素材数: {c.get('overlays', 0)}"
                    if c.get("counters", 0) > 0: title += f"&#10;🎲 指示物: {c.get('counters', 0)}"

                transform_style = f"transform: rotate({rotation}deg);" if rotation != 0 else ""
                
                if should_hide or code == 0:
                    return f'<div class="ygo-card-wrapper"><div class="ygo-card facedown{hl_class}" style="{transform_style}" title="{title}"></div></div>'
                else:
                    img_url = f"https://cdn.233.momobako.com/ygoimg/{api_lang}/{code}.webp!half"
                    # 🌟 注入幽灵特效类 xray_class
                    return f'<div class="ygo-card-wrapper"><a href="https://ygocdb.com/card/{code}" target="_blank" style="display:block; width:100%; height:100%;"><img src="{img_url}" class="ygo-card{hl_class}{xray_class}" style="{transform_style}" title="{title}"></a></div>'

            def render_carried_deck(codes):
                """把完整卡组按同名卡合并为带数量角标的卡图网格。"""
                cards_html = []
                for code, count in group_replay_card_codes(codes):
                    card_name = html.escape(
                        card_db_ui.get_card_name(code) or str(code),
                        quote=True,
                    )
                    img_url = f"https://cdn.233.momobako.com/ygoimg/{api_lang}/{code}.webp!half"
                    count_badge = (
                        f'<span class="deck-card-count">×{count}</span>'
                        if count > 1 else ""
                    )
                    cards_html.append(
                        '<div class="deck-card-item">'
                        f'<a href="https://ygocdb.com/card/{code}" target="_blank">'
                        f'<img src="{img_url}" class="ygo-card" loading="lazy" title="【{card_name}】 ({code}) ×{count}">'
                        f'</a>{count_badge}</div>'
                    )
                if not cards_html:
                    return '<div class="deck-list-empty">无卡片 / Empty</div>'
                return '<div class="deck-card-grid">' + "".join(cards_html) + '</div>'

            grid_html = { (r, c): '<div class="ygo-cell"></div>' for r in range(1, 6) for c in range(1, 8) }
            for c in [2, 4, 6]: grid_html[(3, c)] = '<div class="ygo-cell empty-space"></div>'

            to_play = state.get("to_play", 0)
            turn_str = "我方回合" if to_play == 0 else "敌方回合"
            grid_html[(3, 4)] = f'<div style="text-align:center;color:#fff;"><b>Turn {step_data.get("turn", "?")}</b><br><span style="color:#0ff">{step_data.get("phase", "?")}</span><br><span style="font-size:12px;color:#aaa;">({turn_str})</span></div>'

            # 🌟 修复 2：在空位注入双方 LP 显示 (行3列2为 P1_LP，行3列6为 P0_LP)
            grid_html[(3, 2)] = f'<div class="ygo-cell empty-space" style="display:flex; flex-direction:column; color:#ff4444; font-weight:bold; font-size:18px; text-shadow: 1px 1px 2px #000;"><span>P1 LP</span><span>{state.get("p1_lp", 8000)}</span></div>'
            grid_html[(3, 6)] = f'<div class="ygo-cell empty-space" style="display:flex; flex-direction:column; color:#44ff44; font-weight:bold; font-size:18px; text-shadow: 1px 1px 2px #000;"><span>P0 LP</span><span>{state.get("p0_lp", 8000)}</span></div>'

            occupied_cells = set()

            def fill_board(zone_list, owner, loc):
                """填充场地区卡片并记录已占用坐标。"""
                for c in zone_list:
                    rc = get_grid_pos(owner, loc, c['seq'])
                    if rc:
                        occupied_cells.add(rc)
                        grid_html[rc] = f'<div class="ygo-cell">{render_card(c, loc, owner)}</div>'
                    
            fill_board(state.get('p0_mzone', []), 0, 0x04); fill_board(state.get('p0_szone', []), 0, 0x08)
            fill_board(state.get('p1_mzone', []), 1, 0x04); fill_board(state.get('p1_szone', []), 1, 0x08)

            # 🌟 修复魔法区越界 Bug：强制检查 expected_seq
            def fixed_cell(r, c, label, count, loc_id, owner_id, expected_seq=-1):
                """绘制固定区域计数，并在事件命中时显示对应卡片。"""
                active_c = None
                for act_data in [actor_data] + frame_visuals["targets"]:
                    if act_data and act_data.get('loc') == loc_id and act_data.get('owner') == owner_id:
                        if expected_seq == -1 or act_data.get('seq') == expected_seq:
                            active_c = act_data
                            break
                if active_c:
                    content = render_card(active_c, loc_id, owner_id, force_faceup=True)
                else:
                    content = f'<div style="color:gray;font-weight:bold;text-align:center;width:100%;">{label}<br>{count}</div>'
                grid_html[(r, c)] = f'<div class="ygo-cell" style="border: 2px solid #555;">{content}</div>'

            # 🌟 修复 1：读取刚刚在 Logger 中增加的 _len 字段 (并保留旧日志兼容)
            fixed_cell(5, 7, "Deck", state.get("p0_deck_len", "?"), 0x01, 0)
            fixed_cell(1, 1, "Deck", state.get("p1_deck_len", "?"), 0x01, 1)
            fixed_cell(4, 7, "Grave", len(state.get('p0_grave', [])), 0x10, 0)
            fixed_cell(2, 1, "Grave", len(state.get('p1_grave', [])), 0x10, 1)
            fixed_cell(3, 7, "Removed", len(state.get('p0_removed', [])), 0x20, 0)
            fixed_cell(3, 1, "Removed", len(state.get('p1_removed', [])), 0x20, 1)
            
            # 使用 get 获取新加的 extra_len 字段，如果没有（读取老日志）则 fallback 退回读列表长度
            fixed_cell(5, 1, "Extra", state.get("p0_extra_len", len(state.get('p0_extra', []))), 0x40, 0)
            fixed_cell(1, 7, "Extra", state.get("p1_extra_len", len(state.get('p1_extra', []))), 0x40, 1)
            
            # 常驻场地魔法已由 SZONE seq=5 填入，只有空槽才绘制区域标签。
            if (4, 1) not in occupied_cells:
                fixed_cell(4, 1, "Field", "", 0x08, 0, expected_seq=5)
            if (2, 7) not in occupied_cells:
                fixed_cell(2, 7, "Field", "", 0x08, 1, expected_seq=5)

            # 离场移动后源卡已经不在快照中，使用事件幽灵卡保留移动起点。
            for event_card in [actor_data] + frame_visuals["targets"]:
                if not event_card or event_card.get("loc") not in (0x04, 0x08):
                    continue
                rc = get_grid_pos(
                    event_card.get("owner", -1),
                    event_card.get("loc", 0),
                    event_card.get("seq", 0),
                )
                if rc and rc not in occupied_cells:
                    grid_html[rc] = (
                        '<div class="ygo-cell" style="opacity:0.72;">'
                        + render_card(
                            event_card,
                            event_card.get("loc", 0),
                            event_card.get("owner", -1),
                            force_faceup=True,
                        )
                        + '</div>'
                    )

            # 🏹 按动作、连锁、攻击和移动类型绘制多目标有向箭头。
            svg_html = ""
            arrow_colors = {
                "move": "#00d4ff", "attack": "#ff3b30", "chain": "#c65cff",
                "equip": "#ffd60a", "card_target": "#ff9500", "action": "#ff3b30",
            }
            svg_lines = []
            svg_markers = []
            for arrow_index, arrow in enumerate(frame_visuals["arrows"]):
                source = arrow.get("from") or {}
                target = arrow.get("to") or {}
                arc = get_grid_pos(source.get('owner'), source.get('loc'), source.get('seq', 0))
                trc = get_grid_pos(target.get('owner'), target.get('loc'), target.get('seq', 0))
                if not arc or not trc or arc == trc:
                    continue
                color = arrow_colors.get(arrow.get("kind"), "#ff3b30")
                marker_id = f"arrowhead-{arrow_index}"
                ax = (arc[1] - 1) * 81 + 37.5; ay = (arc[0] - 1) * 112 + 53
                tx = (trc[1] - 1) * 81 + 37.5; ty = (trc[0] - 1) * 112 + 53
                svg_markers.append(
                    f'<marker id="{marker_id}" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">'
                    f'<polygon points="0 0, 10 3.5, 0 7" fill="{color}" /></marker>'
                )
                svg_lines.append(
                    f'<line x1="{ax}" y1="{ay}" x2="{tx}" y2="{ty}" stroke="{color}" '
                    f'stroke-width="4" class="dash-line" marker-end="url(#{marker_id})" />'
                )
            if svg_lines:
                svg_html = (
                    '<svg class="svg-overlay"><defs>'
                    + ''.join(svg_markers)
                    + '</defs>'
                    + ''.join(svg_lines)
                    + '</svg>'
                )

            board_html = '<div class="ygo-board-wrapper"><div class="ygo-board">'
            for r in range(1, 6):
                for c in range(1, 8): board_html += grid_html[(r, c)]
            board_html += '</div>' + svg_html + '</div>'

            p1_hand_html = '<div class="ygo-hand">' + "".join([f'<div style="width:60px;">{render_card(c, 0x02, 1, True)}</div>' for c in state.get('p1_hand', [])]) + '</div>'
            p0_hand_html = '<div class="ygo-hand">' + "".join([f'<div style="width:60px;">{render_card(c, 0x02, 0, True)}</div>' for c in state.get('p0_hand', [])]) + '</div>'

            st.markdown(css_style, unsafe_allow_html=True)
            c_left, c_right = st.columns([6, 4])
            
            with c_left:
                st.markdown(p1_hand_html, unsafe_allow_html=True)
                st.markdown(board_html, unsafe_allow_html=True)
                st.markdown(p0_hand_html, unsafe_allow_html=True)

                with st.expander("📚 " + _("查看双方完整卡组", "View Both Full Decks")):
                    st.caption(_(
                        "这里显示开局携带清单，仅用于赛后审计，不会进入模型观测。",
                        "Initial carried lists for post-game review only; they are not model observations.",
                    ))
                    if replay_decklists:
                        deck_tabs = []
                        deck_sections = []
                        for player in ("0", "1"):
                            deck_entry = replay_decklists.get(player, {})
                            deck_name = deck_entry.get("name") or _("未命名卡组", "Unnamed Deck")
                            for section, section_label in (
                                ("main", _("主卡组", "Main")),
                                ("extra", _("额外卡组", "Extra")),
                            ):
                                codes = deck_entry.get(section, [])
                                deck_tabs.append(
                                    f"P{player} {section_label} · {deck_name} ({len(codes)})"
                                )
                                deck_sections.append(codes)
                        for tab, codes in zip(st.tabs(deck_tabs), deck_sections):
                            with tab:
                                st.markdown(
                                    render_carried_deck(codes),
                                    unsafe_allow_html=True,
                                )
                    else:
                        st.info(_(
                            "这份旧录像没有保存开局卡组；重新录制的对局会自动包含该信息。",
                            "This older replay has no initial deck list; newly recorded games include it automatically.",
                        ))

                with st.expander("📂 " + _("展开查看 墓地 / 除外 / 额外 详情", "Expand Grave / Banished / Extra View")):
                    col_p1, col_p0 = st.columns(2)
                    with col_p1:
                        st.write("P1 墓地 Grave"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x10, 1, force_faceup=True)}</div>' for c in state.get('p1_grave', [])]) + '</div>', unsafe_allow_html=True)
                        st.write("P1 除外 Banished"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x20, 1, force_faceup=True)}</div>' for c in state.get('p1_removed', [])]) + '</div>', unsafe_allow_html=True)
                        st.write("P1 额外 Extra"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x40, 1, force_faceup=True)}</div>' for c in state.get('p1_extra', [])]) + '</div>', unsafe_allow_html=True)
                    with col_p0:
                        st.write("P0 墓地 Grave"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x10, 0, force_faceup=True)}</div>' for c in state.get('p0_grave', [])]) + '</div>', unsafe_allow_html=True)
                        st.write("P0 除外 Banished"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x20, 0, force_faceup=True)}</div>' for c in state.get('p0_removed', [])]) + '</div>', unsafe_allow_html=True)
                        st.write("P0 额外 Extra"); st.markdown('<div class="ygo-hand" style="flex-wrap:wrap;">' + "".join([f'<div style="width:50px;">{render_card(c, 0x40, 0, force_faceup=True)}</div>' for c in state.get('p0_extra', [])]) + '</div>', unsafe_allow_html=True)

            with c_right:
                frame_agent = step_data.get("agent") or (
                    replay_data.get("players", {}).get(str(frame_player), "Core")
                    if frame_player is not None else "Core"
                )
                st.caption(
                    f"Frame {st.session_state.replay_step + 1}/{len(replay_frames)} · "
                    f"{step_data.get('frame_type', 'decision')} · "
                    f"{('P' + str(frame_player) + ' / ') if frame_player is not None else ''}{frame_agent} · "
                    f"MsgType {step_data.get('msg_type', '?')}"
                )

                if event_data:
                    st.subheader("🎬 " + _("Core 事件", "Core Event"))
                    st.info(event_data.get("label", f"Core {event_data.get('msg_type', '?')}"))
                    if event_data.get("kind") == "lp":
                        lp_before = event_data.get("lp_before")
                        lp_after = event_data.get("lp_after")
                        lp_delta = event_data.get("lp_delta")
                        delta_text = f"{lp_delta:+d}" if isinstance(lp_delta, int) else None
                        st.metric(
                            f"P{event_data.get('player', '?')} LP",
                            lp_after,
                            delta=delta_text,
                        )
                        if lp_before is not None:
                            st.caption(f"{lp_before} → {lp_after}")

                chain_list = state.get("chain", [])
                hist_list = state.get("history", [])

                public_hints = state.get("public_hints", [])
                known_deck_cards = state.get("known_deck_cards", [])
                public_flags = state.get("public_state_flags", [])
                if public_hints or known_deck_cards or (public_flags and not public_flags[0]):
                    with st.expander(_("公开提示与已知卡组位置", "Public hints and known deck positions")):
                        st.caption(_("提示是 Core 通知事实，不代表效果必然生效；不会按猜测的期限清理。", "Hints are Core notifications, not guarantees of active effects; no guessed expiry is used."))
                        if public_flags and not public_flags[0]:
                            st.warning(_("提示状态不完整：发生过快照重建或无法追踪的实例重排。", "Hint state is incomplete after reload or an untrackable instance shuffle."))
                        if public_hints:
                            st.dataframe([{
                                "Player": f"P{hint['player']}", "Kind": hint['kind'],
                                "Location": hint['location'], "Value / Desc": hint['value'],
                                "References": hint['count'], "Since turn": hint['turn'],
                                "Lua source": card_db_ui.get_card_name(hint['semantic_source']) if hint.get('semantic_source') else "?",
                                "Slot (1-based)": hint.get('semantic_slot', -1) + 1 if hint.get('semantic_slot', -1) >= 0 else "?",
                                "Binding": {0: "unknown", 1: "exact", 2: "parent context"}.get(hint.get('semantic_binding', 0), "unknown"),
                            } for hint in public_hints], hide_index=True, width="stretch")
                        if known_deck_cards:
                            st.dataframe([{
                                "Player": f"P{card['player']}",
                                "Top offset": state.get(f"p{card['player']}_deck_len", 0) - 1 - card['sequence'],
                                "Card": card_db_ui.get_card_name(card['code']), "Face-up": card['faceup'],
                            } for card in known_deck_cards], hide_index=True, width="stretch")
                
                if chain_list or hist_list:
                    st.subheader("📜 " + _("场面态势与连锁", "Board History & Chain"))
                    if chain_list:
                        for ch in chain_list:
                            cname = card_db_ui.get_card_name(ch.get('code', 0))
                            st.warning(f"⚡ 连锁 {ch.get('ct', '?')}: {cname}")
                    if hist_list:
                        h_names = [card_db_ui.get_card_name(h.get('code', 0)) for h in hist_list[:5]]
                        st.caption(f"最近动作: {' ➡️ '.join(h_names)}")
                        
                st.subheader("🧠 " + _("双方决策与动作推演", "Both Players' Operations"))
                if action_desc:
                    arr_hint = " 🎯 [箭头方向：发起者 → 目标]" if svg_html else ""
                    player_label = f"P{frame_player}" if frame_player is not None else "AI"
                    st.info(f"👉 **{player_label} 最终决定:** {action_desc}{arr_hint}")
                    semantic_details = format_action_semantics(chosen_opt.get("semantic"))
                    if semantic_details:
                        st.caption(" ｜ ".join(semantic_details))

                if preview_option_index is not None and preview_opt:
                    preview_desc = preview_opt.get("desc", "") or _(
                        "未命名候选",
                        "Unnamed option",
                    )
                    st.info(_(
                        f"🔎 当前候选预览：[{preview_option_index}] {preview_desc}",
                        f"🔎 Candidate preview: [{preview_option_index}] {preview_desc}",
                    ))
                    preview_semantics = format_action_semantics(
                        preview_opt.get("semantic")
                    )
                    if preview_semantics:
                        st.caption(" ｜ ".join(preview_semantics))

                    # 候选涉及的卡片在表格下直接展示，同时在左侧棋盘标亮对应位置。
                    preview_cards = []
                    seen_preview_cards = set()
                    for role, card in [
                        (_("发起者", "Actor"), frame_visuals["actor"]),
                        *[
                            (_("目标/素材", "Target/Material"), target)
                            for target in frame_visuals["targets"]
                        ],
                    ]:
                        if not card:
                            continue
                        identity = (
                            card.get("owner"),
                            card.get("loc"),
                            card.get("seq"),
                            card.get("code"),
                        )
                        if identity in seen_preview_cards:
                            continue
                        seen_preview_cards.add(identity)
                        preview_cards.append((role, card))
                    if preview_cards:
                        preview_card_html = '<div class="ygo-hand" style="flex-wrap:wrap;">'
                        for role, card in preview_cards[:8]:
                            preview_card_html += (
                                '<div style="width:76px;text-align:center;color:#bbb;">'
                                f'<div style="font-size:11px;margin-bottom:3px;">{role}</div>'
                                + render_card(
                                    card,
                                    card.get("loc", 0),
                                    card.get("owner", -1),
                                    force_faceup=True,
                                )
                                + '</div>'
                            )
                        preview_card_html += '</div>'
                        st.markdown(preview_card_html, unsafe_allow_html=True)
                        if len(preview_cards) > 8:
                            st.caption(_(
                                f"另有 {len(preview_cards) - 8} 个目标/素材未展开。",
                                f"{len(preview_cards) - 8} more targets/materials are hidden.",
                            ))
                
                df_data = []
                for opt in step_data.get("options", []):
                    df_data.append({
                        _("采纳", "Action"): "✅" if opt.get("is_chosen") else "",
                        _("信心", "Confidence"): (_("不适用（外部/规则动作）", "N/A (external/rule action)")
                            if step_data.get('has_model_confidence') is False or opt.get('confidence') is None
                            else f"{opt.get('confidence', 0)*100:.1f}%"),
                        _("动作推演", "Operation Detail"): opt.get("desc", ""),
                        _("协议语义", "Protocol Semantics"): " ｜ ".join(
                            format_action_semantics(opt.get("semantic"))
                        ),
                    })
                
                df = pd.DataFrame(df_data)
                def highlight_row(row):
                    if row[_("采纳", "Action")] == "✅": return ['background-color: rgba(0, 255, 255, 0.2); font-weight: bold'] * len(row)
                    return [''] * len(row)
                
                if not df.empty and show_option_table:
                    option_table_key = (
                        f"replay_option_table::{sel_file}::"
                        f"{st.session_state.replay_step}"
                    )
                    def select_preview_option():
                        st.session_state.replay_preview_option_index = get_selected_replay_option_index(
                            st.session_state.get(option_table_key), len(df_data))
                        st.session_state.is_playing = False

                    st.dataframe(
                        df.style.apply(highlight_row, axis=1),
                        height=550,
                        hide_index=True,
                        key=option_table_key,
                        on_select=select_preview_option,
                        selection_mode="single-row",
                        **REPLAY_DATAFRAME_WIDTH,
                    )
                elif not df.empty and frame_player == 1:
                    st.caption(_(
                        "P1 候选置信度表已隐藏；可使用顶部开关重新显示。",
                        "P1 confidence table is hidden; use the top toggle to show it.",
                    ))

        render_replay_player()

# ==========================================
# 📉 模块 X：TensorBoard 训练流形图
# ==========================================
elif menu == _("📉 训练流形图", "📉 TensorBoard"):
    st.title(_("📉 TensorBoard 训练大盘", "📉 TensorBoard Dashboard"))
    st.markdown(_("在这里直接观测 AI 训练的 Loss 曲线、熵值(探索欲)、以及各卡组的胜率走势！", 
                  "View training curves, entropy, and win rates here directly!"))

    # 🌟 修复 1: 强制使用 127.0.0.1 替代 localhost，防止 IPv6 解析横跳导致的闪烁
    def is_tb_running(port=6006):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('127.0.0.1', port)) == 0

    def clear_tensorboard_registration():
        """清除当前 WebUI 会话登记的 TensorBoard 进程身份。"""
        st.session_state.tensorboard_pid = None
        st.session_state.tensorboard_process_create_time = None

    def launch_tensorboard_service(port=6006):
        """使用当前便携 Python 启动 TensorBoard，避免依赖系统 PATH。"""
        command = [
            sys.executable,
            "-m",
            "tensorboard.main",
            "--logdir",
            os.path.join(PROJECT_ROOT, "runs"),
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--samples_per_plugin",
            "scalars=500,images=0,audio=0",
            "--max_reload_threads",
            "1",
            "--reload_interval",
            "60",
        ]
        process_options = {
            "cwd": PROJECT_ROOT,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": build_managed_process_env(PROJECT_ROOT),
        }
        if os.name == "nt":
            process_options["creationflags"] = subprocess.CREATE_NO_WINDOW
        process = subprocess.Popen(command, **process_options)
        st.session_state.tensorboard_pid = process.pid
        try:
            st.session_state.tensorboard_process_create_time = psutil.Process(
                process.pid
            ).create_time()
        except psutil.Error:
            st.session_state.tensorboard_process_create_time = None
        return process

    def adopt_managed_tensorboard_service(port=6006):
        """重新登记同项目先前启动的 TensorBoard，兼容 WebUI 页面重连。"""
        port_text = str(port)
        for process in psutil.process_iter(["pid", "cmdline"]):
            if process.pid == os.getpid() or not process_matches_project(
                process,
                PROJECT_ROOT,
            ):
                continue
            try:
                command = list(process.cmdline())
                module_index = command.index("-m") if "-m" in command else -1
                port_index = command.index("--port") if "--port" in command else -1
                is_tensorboard = (
                    module_index >= 0
                    and module_index + 1 < len(command)
                    and command[module_index + 1] == "tensorboard.main"
                    and port_index >= 0
                    and port_index + 1 < len(command)
                    and command[port_index + 1] == port_text
                )
                if not is_tensorboard:
                    continue
                st.session_state.tensorboard_pid = process.pid
                st.session_state.tensorboard_process_create_time = process.create_time()
                return True
            except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                continue
        return False

    if not st.session_state.tensorboard_pid:
        adopt_managed_tensorboard_service(6006)

    registered_tb_alive = is_process_alive(
        st.session_state.tensorboard_pid,
        st.session_state.tensorboard_process_create_time,
    )
    if st.session_state.tensorboard_pid and not registered_tb_alive:
        clear_tensorboard_registration()

    tb_running = is_tb_running(6006)

    # 顶部的控制按钮 (去除了 use_container_width 以防后续版本报错)
    col1, col2, col3 = st.columns([2, 2, 6])
    with col1:
        if not tb_running:
            if st.button(_("🚀 启动 TensorBoard", "🚀 Start TensorBoard"), type="primary"):
                try:
                    process = launch_tensorboard_service(6006)
                    # 最多等待 5 秒，兼容首次扫描日志稍慢的机器。
                    for _ in range(20):
                        if process.poll() is not None or is_tb_running(6006):
                            break
                        time.sleep(0.25)
                    if process.poll() is not None or not is_tb_running(6006):
                        terminate_process(
                            st.session_state.tensorboard_pid,
                            st.session_state.tensorboard_process_create_time,
                        )
                        clear_tensorboard_registration()
                        st.error(_(
                            "TensorBoard 启动失败，请确认一键环境中的 tensorboard 依赖完整。",
                            "TensorBoard failed to start. Check the bundled tensorboard dependency.",
                        ))
                    else:
                        st.rerun()
                except (OSError, subprocess.SubprocessError) as error:
                    clear_tensorboard_registration()
                    st.error(_(
                        f"TensorBoard 启动失败：{error}",
                        f"TensorBoard failed to start: {error}",
                    ))
        else:
            if st.button(_("🛑 关闭 TensorBoard", "🛑 Stop TensorBoard")):
                if registered_tb_alive:
                    terminate_process(
                        st.session_state.tensorboard_pid,
                        st.session_state.tensorboard_process_create_time,
                    )
                    clear_tensorboard_registration()
                    time.sleep(1)
                    st.rerun()
                else:
                    st.warning(_(
                        "6006 端口上的服务不是由当前 WebUI 会话启动，已拒绝跨进程强制结束。",
                        "The service on port 6006 was not started by this WebUI session and will not be terminated.",
                    ))
    with col2:
        if tb_running:
            if st.button(_("🔄 刷新图表", "🔄 Refresh Charts")):
                st.rerun()

    st.divider()

    # 展示区
    if tb_running:
        st.success(_("🟢 TensorBoard 正在后台运行！", "🟢 TensorBoard is running!"))
        
        # 🌟 修复 3: 提供极强提示的外部链接作为兜底，这是最完美的浏览体验
        st.markdown(_("### 👉 **[点此在新标签页中全屏打开 TensorBoard](http://127.0.0.1:6006)**", "### 👉 **[Click here to open TensorBoard in a new tab](http://127.0.0.1:6006)**"))
        st.caption(_("如果下方内嵌窗口空白或闪烁，是因为部分浏览器严格拦截了本地端口的 iframe 嵌套，请直接点击上方链接使用浏览器原生标签页浏览。", "If the iframe below is blank, use the link above."))
        
        # 尝试嵌入，如果被拦截，用户还可以通过上面的链接走
        components.iframe("http://127.0.0.1:6006", height=850, scrolling=True)
    else:
        st.info(_("⚪ TensorBoard 尚未启动，请点击左上方按钮启动服务器。", "⚪ TensorBoard is not running. Click Start."))
    
# ==========================================
# 📦 模块八：模型部署与打包（本地封装与协议资产校验）
# ==========================================
elif menu == _("📦 模型部署与打包", "📦 Model Deployment"):
    import zipfile
    import shutil
    import time
    import platform
    import subprocess
    from model_artifacts import (
        DEPLOY_PACKAGE_FORMAT_VERSION,
        LEGACY_DEPLOY_PACKAGE_FORMAT_VERSION,
        create_deployment_package,
        discover_deployment_content,
        get_model_iteration_mismatch,
        install_model_artifact_bundle,
        install_deployment_content,
        plan_deployment_content_import,
        safe_extract_zip,
        validate_deployment_package,
        validate_deployment_package_filename,
        validate_package_name,
        validate_safe_filename,
    )
    
    st.title(_("📦 模型打包与发布工厂", "📦 Model Deployment Factory"))
    st.markdown(_(
        "将模型与配套协议资产在本地封装为 `.gkg` 部署包，无需通过浏览器上传模型。",
        "Package models and matching protocol assets into local `.gkg` files without uploading models through the browser.",
    ))
    st.caption(_(
        f"框架 v{LOCAL_VERSION} · 模型协议 V{MODEL_PROTOCOL_VERSION} · GKG {LEGACY_DEPLOY_PACKAGE_FORMAT_VERSION}/{DEPLOY_PACKAGE_FORMAT_VERSION}：无附件生成4，携带共享内容生成5，均可导入。包名不决定协议。",
        f"Framework v{LOCAL_VERSION} · Model Protocol V{MODEL_PROTOCOL_VERSION} · GKG {LEGACY_DEPLOY_PACKAGE_FORMAT_VERSION}/{DEPLOY_PACKAGE_FORMAT_VERSION}: no attachments writes4, shared content writes5; both can be imported. Filenames do not determine compatibility.",
    ))
    
    deploy_dir = os.path.abspath("./deploy_packages")
    unpack_dir = os.path.join(deploy_dir, "unpacked")
    os.makedirs(deploy_dir, exist_ok=True)
    os.makedirs(unpack_dir, exist_ok=True)
    
    # 跨平台打开文件夹辅助函数
    def open_local_folder(path):
        """按当前系统打开已经确定的本地目录"""
        try:
            if platform.system() == "Windows": os.startfile(path)
            elif platform.system() == "Darwin": subprocess.Popen(["open", path])
            else: subprocess.Popen(["xdg-open", path])
        except Exception as e:
            st.error(f"无法打开文件夹: {e}")

    def remove_staged_package_folder(path):
        """确认暂存目录没有越出部署暂存根目录后再删除"""
        stage_root = os.path.realpath(unpack_dir)
        target = os.path.realpath(path)
        if os.path.commonpath([stage_root, target]) != stage_root or target == stage_root:
            raise ValueError("暂存目录边界校验失败")
        shutil.rmtree(target)

    def list_safe_deployment_packages():
        """只列出通过单层安全文件名校验的本地部署包"""
        valid = []
        invalid = []
        for filename in os.listdir(deploy_dir):
            if not filename.casefold().endswith(".gkg"):
                continue
            try:
                validate_deployment_package_filename(filename)
                path = os.path.join(deploy_dir, filename)
                if os.path.isfile(path) and not os.path.islink(path):
                    valid.append(filename)
                else:
                    invalid.append(filename)
            except ValueError:
                invalid.append(filename)
        return sorted(valid, reverse=True), sorted(invalid, reverse=True)

    def list_safe_staged_folders():
        """只列出真实位于部署暂存根目录内的普通目录"""
        root = os.path.realpath(unpack_dir)
        valid = []
        for dirname in os.listdir(unpack_dir):
            try:
                validate_safe_filename(dirname)
            except ValueError:
                continue
            path = os.path.join(unpack_dir, dirname)
            resolved = os.path.realpath(path)
            if (
                os.path.isdir(path)
                and not os.path.islink(path)
                and resolved != root
                and os.path.commonpath([root, resolved]) == root
            ):
                valid.append(dirname)
        return sorted(valid, reverse=True)

    def deployment_stage_signature(stage_path):
        """生成暂存包文件签名，让安全验证仅在文件变化后重跑"""
        records = []
        for directory, folders, names in os.walk(stage_path, followlinks=False):
            for filename in [*folders, *names]:
                path = os.path.join(directory, filename)
                status = os.lstat(path)
                records.append((os.path.relpath(path, stage_path), status.st_mtime_ns, status.st_size, status.st_mode))
        return tuple(sorted(records))

    def render_deployment_content_picker(category, key, default_root, *, relative_prefix=''):
        """附件列表按目录或文件显式选择，复选框关闭后不扫描磁盘"""
        enabled = st.checkbox(_("携带这一类文件", "Include these files"), value=False, key=key + '_enabled',
            help=_("随模型共享的可选内容，不参与模型权重或输入协议。选择目录会包含其中符合类型的全部文件，子目录结构会保留；不会自动应用预设或把录像变成训练样本",
                   "Optional shared content, separate from model weights and input schemas. Selecting a directory includes supported files below it and retains relative paths. Presets are not applied and replays do not become training samples"))
        if not enabled:
            return {}
        source_root = st.text_input(_("本地来源目录", "Local Source Directory"), value=default_root, key=key + '_root',
            help=_("可输入其他本地目录，仅列出这一类支持的文件。说明文档中的相对链接需要同时选择目标文件和图片",
                   "Choose another local directory if needed. Only supported files for this category are listed. Select linked pages and images together to retain relative documentation links"))
        refresh = st.button(_("读取 / 刷新文件列表", "Read / Refresh Files"), key=key + '_refresh')
        if refresh or st.session_state.get(key + '_loaded_root') != source_root:
            try:
                st.session_state[key + '_catalog'] = discover_deployment_content(source_root, category)
                st.session_state[key + '_error'] = None
            except (OSError, ValueError) as error:
                st.session_state[key + '_catalog'] = {}
                st.session_state[key + '_error'] = str(error)
            st.session_state[key + '_loaded_root'] = source_root
        if st.session_state.get(key + '_error'):
            st.warning(_(f"暂不能读取目录: {st.session_state[key + '_error']}",
                         f"Directory unavailable: {st.session_state[key + '_error']}"))
            return {}
        catalog = st.session_state.get(key + '_catalog', {})
        if not catalog:
            st.info(_("目录中暂无支持的文件，可更换目录或添加文件后刷新", "No supported files found. Choose another directory or add files and refresh"))
            return {}
        directories = {'.': len(catalog)}
        for relative in catalog:
            parts = relative.split('/')
            for depth in range(1, len(parts)):
                parent = '/'.join(parts[:depth])
                directories[parent] = directories.get(parent, 0) + 1
        options = [f'directory:{name}' for name in sorted(directories)] + [f'file:{name}' for name in catalog]
        selection_key = key + '_selected'
        if selection_key in st.session_state:
            st.session_state[selection_key] = [item for item in st.session_state[selection_key] if item in options]
        def describe(value):
            kind, name = value.split(':', 1)
            return (_(f'目录｜{name}/（{directories[name]}个文件）', f'Directory | {name}/ ({directories[name]} files)')
                    if kind == 'directory' else _(f'文件｜{name}', f'File | {name}'))
        selections = st.multiselect(_("选择整目录或单个文件", "Select Directories or Individual Files"), options,
            key=selection_key, format_func=describe,
            help=_("“目录”会选入该目录下全部文件；“文件”只选入单个文件。重叠选择自动去重，默认不携带",
                   "A directory includes all files below it; a file includes only that file. Overlapping selections are deduplicated. Nothing is selected by default"))
        selected = set()
        for selection in selections:
            kind, name = selection.split(':', 1)
            if kind == 'file':
                selected.add(name)
            else:
                selected.update(relative for relative in catalog if name == '.' or relative.startswith(name + '/'))
        st.caption(_(f'已选择 {len(selected)} 个文件', f'{len(selected)} files selected'))
        return {(relative_prefix + '/' if relative_prefix else '') + name: catalog[name] for name in sorted(selected)}

    @st.cache_data(show_spinner=False)
    def load_staged_package_validation(stage_path, file_signature):
        """缓存完整部署包验证结果，避免 WebUI 重绘时重复加载 PTH"""
        del file_signature
        return validate_deployment_package(stage_path)

    tab_pack, tab_unpack = st.tabs([
        _("📥 封装部署文件 (Export)", "📥 Export Package"), 
        _("📤 解包与选择性导入 (Unpack & Import)", "📤 Unpack & Import")
    ])
    
    # --- 1. 打包导出 ---
    with tab_pack:
        col_form, col_list = st.columns([6, 4])
        
        with col_form:
            st.markdown("### 🔧 " + _("构建新的 .gkg 部署包", "Build new .gkg Package"))
            package_model_dir = st.selectbox(_("待打包模型目录", "Model Directory to Package"), model_repository_directories('./models'),
                key='deployment_model_directory', format_func=lambda path: os.path.relpath(path, PROJECT_ROOT),
                help=_("可选择BC实验或PPO分支目录；打包仍按同一UUID校验。", "Select a BC experiment or PPO branch; packaging still enforces one UUID."))
            package_repository = load_model_repository(
                package_model_dir,
                get_model_identity_signature(package_model_dir),
            )
            package_pools = package_repository["pools"]
            package_pool_ids = sorted(
                package_pools,
                key=lambda model_id: (
                    ",".join(package_pools[model_id]["prefixes"]).casefold(),
                    model_id,
                ),
            )
            selected_package_pool = None
            if package_pool_ids:
                selected_package_pool_id = st.selectbox(
                    _("① 选择模型池（UUID）", "① Select model pool (UUID)"),
                    package_pool_ids,
                    format_func=lambda model_id: (
                        f"{', '.join(package_pools[model_id]['prefixes'])} | "
                        f"{model_id} | {len(package_pools[model_id]['iterations'])} iterations"
                    ),
                    key="deployment_model_pool",
                )
                selected_package_pool = package_pools[selected_package_pool_id]
                artifact_by_primary = {
                    artifact["primary"]: artifact
                    for artifact in selected_package_pool["artifacts"]
                }
                sel_models = st.multiselect(
                    _("② 选择该模型池中的文件", "② Select files from this model pool"),
                    list(artifact_by_primary),
                    format_func=lambda name: (
                        f"iter {artifact_by_primary[name]['iteration']} | "
                        f"{artifact_by_primary[name]['format']} | {name}"
                    ),
                    key="deployment_model_files",
                )
                preview_records = [artifact_by_primary[name] for name in sel_models]
            else:
                sel_models = []
                preview_records = []
                st.warning(_(
                    "暂无可验证的模型池；仍可打包语义维护组件、宣言追加池或下方的共享内容。",
                    "No verified model pool is available; semantic maintenance assets, announcement add-ons or shared content below can still be packaged.",
                ))

            selection_warning = get_model_iteration_mismatch(preview_records)
            prefix_warning = (
                selected_package_pool is not None
                and len(selected_package_pool["prefixes"]) != 1
            )
            if selection_warning:
                st.warning(_(
                    f"⚠️ {selection_warning}。请补齐相同轮次的另一格式，或只选择一种格式。",
                    f"⚠️ {selection_warning}. Select matching iterations in both formats, or only one format.",
                ))
            if prefix_warning:
                st.error(_(
                    "同一 UUID 池出现多个模型前缀，身份异常，已禁止打包。",
                    "This UUID pool contains multiple prefixes; packaging is disabled.",
                ))
            if package_repository["invalid"]:
                st.caption(_(
                    f"另有 {len(package_repository['invalid'])} 个异常或孤立制品未进入可选池。",
                    f"{len(package_repository['invalid'])} invalid or orphan artifacts were excluded.",
                ))

            optional_files = {}
            with st.expander(_("📎 可选共享内容：卡组、重放、说明与预设", "📎 Optional Shared Content: Decks, Replays, Notes and Presets")):
                st.caption(_("全部默认不携带。选中附件时生成GKG5，保留中文名和相对路径；没有附件时仍生成GKG4。GKG5需要新版Core或对应的Link读取器，模型仍为V4",
                             "All content is optional and unselected by default. Attachments produce GKG5 with Unicode names and relative paths; otherwise GKG4 is retained. GKG5 requires an updated Core or Link package reader; the model protocol remains V4"))
                content_tabs = st.tabs([_("卡组", "Decks"), _("重放与轨迹", "Replays and Trajectories"),
                                        _("开发者 / 训练者说明", "Developer / Trainer Notes"), _("预设文件", "Preset Files")])
                with content_tabs[0]:
                    st.caption(_("携带YDK文件；导入后按原目录分别建立带包名前缀的物理池，不覆盖现有卡组。卡池权重配置如需共享，可作为预设文件携带",
                                 "Include YDK files. Import creates package-prefixed physical pools for the original directories without overwriting existing decks. Pool-weight configuration can be shared separately as preset files"))
                    optional_files['decks'] = render_deployment_content_picker('decks', 'gkg_content_decks', './decks')
                with content_tabs[1]:
                    st.markdown(_("**全息回放**", "**Holographic replays**"))
                    holographic_files = render_deployment_content_picker('replays', 'gkg_content_holographic', './ai_thoughts', relative_prefix='holographic')
                    st.markdown(_("**原始YRP录像与Core / Link轨迹**", "**Raw YRP replays and Core / Link trajectories**"))
                    raw_files = render_deployment_content_picker('replays', 'gkg_content_raw', './replays', relative_prefix='raw')
                    optional_files['replays'] = dict(holographic_files, **raw_files)
                    st.caption(_("全息JSON导入回放列表；原始录像和轨迹进入重放目录，后续仍走原有检查/模仿数据流程，导入不会启动学习",
                                 "Holographic JSON appears in the replay list. Raw recordings and trajectories enter replay storage and retain the existing inspection/imitation workflow. Import does not start learning"))
                with content_tabs[2]:
                    st.caption(_("支持Markdown、TXT、PDF及文档图片。请选择相对链接涉及的其他页面和图片；导入后的Markdown可在文档查看器互相跳转，嵌入HTML不执行",
                                 "Supports Markdown, TXT, PDF and documentation images. Include linked pages and images. Imported Markdown supports local cross-page navigation; embedded HTML is not executed"))
                    optional_files['documents'] = render_deployment_content_picker('documents', 'gkg_content_documents', './model_docs')
                with content_tabs[3]:
                    st.caption(_("从训练、竞技或全局环境权重页保存的 Core 配置可在接收方的同一页面应用。其他 JSON、YAML、TOML 预设可随包携带和查看",
                                 "Core settings saved from Training, Arena or Global Weights can be applied on the corresponding page after import. Other JSON, YAML or TOML presets can be included and viewed"))
                    optional_files['presets'] = render_deployment_content_picker('presets', 'gkg_content_presets', './presets')
            optional_files = {category: files for category, files in optional_files.items() if files}
            st.session_state['deploy_optional_files'] = optional_files
            optional_count = sum(len(files) for files in optional_files.values())
            selected_package_format = DEPLOY_PACKAGE_FORMAT_VERSION if optional_count else LEGACY_DEPLOY_PACKAGE_FORMAT_VERSION
            st.caption(_(f'共享附件 {optional_count} 个 · 本次生成GKG{selected_package_format}',
                         f'{optional_count} shared files · exports GKG{selected_package_format}'))

            with st.form("pack_form"):
                st.markdown(_("##### 🗂️ 协议资产与语义维护组件", "##### 🗂️ Protocol Assets and Semantic Maintenance"))
                st.caption(_(
                    "V4 精确卡片词表与编译静态语义运行表会作为必选协议资产自动打包。",
                    "The V4 exact card vocabulary and compiled static-semantic runtime table are always packaged as required protocol assets.",
                ))
                c1, c2, c3 = st.columns(3)
                with c1:
                    inc_semantic_bundle = st.checkbox(
                        _("包含 可接续语义源", "Include Resumable Semantic Sources"),
                        value=True,
                        help=_(
                            "knowledge_base.json + code_embeddings.npy + "
                            "code_embeddings_idx.json + 新版 code_embeddings_meta.json；用于继续生成语义，关闭后仍会自动携带运行表",
                            "Includes the knowledge base, code vectors, index and generation provenance for future semantic updates. The required compiled runtime table is included even when source files are omitted"
                        ),
                    )
                with c2:
                    inc_staples = st.checkbox(
                        _("包含 142 宣言追加池", "Include 142 Announcement Add-on Pool"),
                        value=True,
                        help=_("meta_staples.json：补充可宣言卡密，不替代引擎合法性筛选。", "meta_staples.json: additional announcement codes, still filtered by Core's predicate."),
                    )
                with c3: st.checkbox(_("包内容清单（必选）", "Contents Manifest (required)"), value=True, disabled=True,
                    help=_("自动记录模型身份、配套资产与附件列表，导入时用于检查缺失或不匹配的文件，无需手工编辑manifest.json",
                           "Automatically records model identity, required assets and optional files so import can detect missing or mismatched content. No manual editing of manifest.json is needed"))
                
                st.markdown("##### 🏷️ 包体信息")
                pkg_name = st.text_input(
                    _("自定义包名 (留空默认自动生成)", "Package Name (blank for automatic name)"),
                    placeholder=f"Galatea_V{MODEL_PROTOCOL_VERSION}_Full",
                    help=_(
                        f"留空生成 Galatea_V{MODEL_PROTOCOL_VERSION}_Pkg_<时间戳>.gkg；V{MODEL_PROTOCOL_VERSION} 指模型协议，不是框架版本。",
                        f"Blank generates Galatea_V{MODEL_PROTOCOL_VERSION}_Pkg_<timestamp>.gkg; V{MODEL_PROTOCOL_VERSION} refers to the model protocol, not the framework release.",
                    ),
                )
                
                if st.form_submit_button(
                    "🔨 " + _("原生极速打包 (.gkg)", "Generate .gkg Fast"),
                    type="primary",
                    **get_stretch_width_args(st.form_submit_button),
                    disabled=bool(selection_warning or prefix_warning),
                ):
                    missing = []
                    if inc_semantic_bundle:
                        for semantic_filename in (
                            "knowledge_base.json",
                            "code_embeddings.npy",
                            "code_embeddings_idx.json",
                        ):
                            if not os.path.exists(semantic_filename):
                                missing.append(semantic_filename)
                    if inc_staples and not os.path.exists("meta_staples.json"): missing.append("meta_staples.json")

                    if missing:
                        st.error(_(f"缺少勾选的组件: {', '.join(missing)}。请先生成或取消勾选！", f"Missing files: {', '.join(missing)}."))
                    elif not sel_models and not (inc_semantic_bundle or inc_staples or st.session_state.get('deploy_optional_files')):
                        st.error("包体不能为空，请至少选择一个模型或组件！")
                    else:
                        try:
                            with st.spinner("正在校验身份并进行本地封装..."):
                                final_name = pkg_name.strip() if pkg_name.strip() else f"Galatea_V{MODEL_PROTOCOL_VERSION}_Pkg_{int(time.time())}"
                                validate_package_name(final_name)
                                target_zip = os.path.join(deploy_dir, f"{final_name}.gkg")
                                extra_files = {}
                                if inc_semantic_bundle:
                                    extra_files["knowledge_base.json"] = "knowledge_base.json"
                                    if os.path.exists("hash_mapping_report.json"):
                                        extra_files["hash_mapping_report.json"] = "hash_mapping_report.json"
                                    extra_files["code_embeddings.npy"] = "code_embeddings.npy"
                                    extra_files["code_embeddings_idx.json"] = "code_embeddings_idx.json"
                                    if os.path.exists("code_embeddings_meta.json"):
                                        extra_files["code_embeddings_meta.json"] = "code_embeddings_meta.json"
                                if inc_staples: extra_files["meta_staples.json"] = "meta_staples.json"
                                create_deployment_package(
                                    target_zip,
                                    package_model_dir,
                                    sel_models,
                                    package_name=final_name,
                                    extra_files=extra_files,
                                    optional_files=st.session_state.get('deploy_optional_files', {}),
                                )
                            st.success(_(f"✅ 打包成功！文件位于 `{target_zip}`", f"✅ Successfully packaged to `{target_zip}`"))
                            time.sleep(1)
                            st.rerun()
                        except Exception as error:
                            st.error(_(f"部署包生成被拒绝: {error}", f"Package generation rejected: {error}"))

        with col_list:
            st.markdown("### 🗄️ " + _("本地部署包仓库", "Local Packages"))
            gkgs, invalid_gkgs = list_safe_deployment_packages()
            if invalid_gkgs:
                st.warning(_(
                    f"已忽略 {len(invalid_gkgs)} 个文件名不安全的 .gkg 文件。",
                    f"Ignored {len(invalid_gkgs)} .gkg files with unsafe names.",
                ))
            
            if st.button("📂 " + _("打开本地部署包文件夹", "Open Local Folder"), **REPLAY_BUTTON_WIDTH):
                open_local_folder(deploy_dir)
                
            st.divider()
            if gkgs:
                for gm in gkgs:
                    with st.container(border=True):
                        st.markdown(f"📦 **{gm}** `({os.path.getsize(os.path.join(deploy_dir, gm)) // (1024*1024)} MB)`")
                        if st.button("🗑️ " + _("删除该包", "Delete"), key=f"del_{gm}", **REPLAY_BUTTON_WIDTH):
                            os.remove(os.path.join(deploy_dir, gm))
                            st.rerun()
            else:
                st.info("暂无生成的部署包。")

    # --- 2. 解包与暂存库 ---
    with tab_unpack:
        col_up, col_mgr = st.columns([1, 1])

        # 【左侧：从本地读取解包】
        with col_up:
            st.markdown("### 📥 " + _("从本地读取并解压", "Read & Unpack Locally"))
            st.info("将外部获取的 `.gkg` 包拖入本地部署文件夹，然后在下方选择解压到暂存区。")
            
            if st.button("📂 " + _("打开本地文件夹放入 .gkg 包", "Drop .gkg here"), type="secondary", **REPLAY_BUTTON_WIDTH):
                open_local_folder(deploy_dir)
            
            st.write("")
            local_gkgs, invalid_local_gkgs = list_safe_deployment_packages()
            if invalid_local_gkgs:
                st.warning(_(
                    f"已忽略 {len(invalid_local_gkgs)} 个文件名不安全的 .gkg 文件。",
                    f"Ignored {len(invalid_local_gkgs)} .gkg files with unsafe names.",
                ))
            if not local_gkgs:
                st.warning("⚠️ 本地仓库未检测到 `.gkg` 包。请先点击上方按钮拖入文件。")
            else:
                sel_gkg = st.selectbox("选择要解压的本地部署包：", local_gkgs)
                if st.button("⚡ " + _("执行本地极速解包", "Unpack Fast"), type="primary", **REPLAY_BUTTON_WIDTH):
                    with st.spinner("正在进行本地原生解构，绕过所有上传限制..."):
                        target_extract_dir = None
                        try:
                            validate_deployment_package_filename(sel_gkg)
                            pkg_name_no_ext = os.path.splitext(sel_gkg)[0]
                            target_extract_dir = os.path.join(unpack_dir, f"{pkg_name_no_ext}_{int(time.time())}")
                            os.makedirs(target_extract_dir, exist_ok=False)
                            with zipfile.ZipFile(os.path.join(deploy_dir, sel_gkg), 'r') as gkg_zip:
                                safe_extract_zip(gkg_zip, target_extract_dir)
                            validated_package = validate_deployment_package(target_extract_dir)
                            st.success(f"✅ 解包成功！已存入暂存区：`{os.path.basename(target_extract_dir)}`")
                            st.caption(_(
                                f"模型池 UUID: {', '.join(sorted({record['model_id'] for record in validated_package['records']})) or '无模型'}",
                                f"Model pool UUID: {', '.join(sorted({record['model_id'] for record in validated_package['records']})) or 'No model'}",
                            ))
                            time.sleep(1.0)
                            st.rerun()
                        except Exception as e:
                            if target_extract_dir and os.path.isdir(target_extract_dir):
                                remove_staged_package_folder(target_extract_dir)
                            st.error(f"解压失败，包体可能损坏: {str(e)}")

        # 【右侧：暂存库与导入管理】
        with col_mgr:
            st.markdown("### 🚀 " + _("暂存库管理与导入", "Staging & Selective Import"))
            st.info("浏览解包后的暂存区，精准勾选需要导入的文件。")
            
            staged_folders = list_safe_staged_folders()
            
            if not staged_folders:
                st.warning("暂存区为空。请先在左侧解压一个 `.gkg` 包。")
            else:
                sel_stage = st.selectbox("📂 选择解压暂存目录", staged_folders)
                stage_path = os.path.join(unpack_dir, sel_stage)
                staged_files = os.listdir(stage_path)

                if not staged_files:
                    st.info("该暂存区为空。")
                else:
                    try:
                        stage_validation = load_staged_package_validation(
                            stage_path,
                            deployment_stage_signature(stage_path),
                        )
                    except Exception as error:
                        stage_validation = None
                        st.error(_(
                            f"该暂存包未通过安全与身份校验，禁止导入: {error}",
                            f"This staged package failed safety and identity validation: {error}",
                        ))

                    if stage_validation is not None:
                        manifest = stage_validation["manifest"]
                        models_in_stage = manifest["models_included"]
                        package_model_ids = sorted(
                            {record["model_id"] for record in stage_validation["records"]}
                        )
                        if package_model_ids:
                            st.caption(_(
                                f"已鉴权模型池 UUID: {package_model_ids[0]}",
                                f"Authenticated model pool UUID: {package_model_ids[0]}",
                            ))

                        with st.form("import_form"):
                            st.write("**勾选需要部署进当前系统的文件：**")
                            selected_stage_models = []
                            selected_root_files = []
                            selected_content_files = []
                            st.caption(_(
                                "词表和运行语义表会自动安装；包内兼容性记录会自动合并，无需单独勾选",
                                "The vocabulary and runtime semantics are installed automatically. Any compatibility records in the package are merged without a separate selection.",
                            ))

                            if models_in_stage:
                                st.markdown("🤖 **模型制品组（依赖文件将自动补齐）**")
                                record_by_primary = {
                                    record["primary"]: record
                                    for record in stage_validation["records"]
                                }
                                for model_name in models_in_stage:
                                    record = record_by_primary[model_name]
                                    label = (
                                        f"iter {record['iteration']} | {record['format']} | "
                                        f"{model_name}"
                                    )
                                    if st.checkbox(
                                        f"📄 {label}",
                                        value=True,
                                        key=f"chk_{sel_stage}_{model_name}",
                                    ):
                                        selected_stage_models.append(model_name)

                            root_file_groups = [
                                (
                                    "可接续语义源（知识库 + 向量 + 索引 + 新版生成清单 + 可选 Hash）",
                                    [
                                        filename
                                        for filename in (
                                            "knowledge_base.json",
                                            "code_embeddings.npy",
                                            "code_embeddings_idx.json",
                                            "hash_mapping_report.json",
                                            "code_embeddings_meta.json",
                                        )
                                        if filename in staged_files
                                    ],
                                ),
                                (
                                    _("142 宣言追加池", "142 Announcement Add-on Pool"),
                                    ["meta_staples.json"] if "meta_staples.json" in staged_files else [],
                                ),
                            ]
                            root_file_groups = [group for group in root_file_groups if group[1]]
                            if root_file_groups:
                                st.markdown("📝 **字典文件（将覆盖系统根目录同名文件）**")
                                for group_label, group_files in root_file_groups:
                                    if st.checkbox(
                                        f"⚙️ {group_label}: {', '.join(group_files)}",
                                        value=True,
                                        key=f"chk_{sel_stage}_{group_files[0]}",
                                    ):
                                        selected_root_files.extend(group_files)

                            content_rows = stage_validation.get('optional_files', [])
                            if content_rows:
                                st.markdown(_("📎 **可选共享内容（可单独导入）**", "📎 **Optional Shared Content (independent import)**"))
                                content_labels = {'decks': _("卡组YDK", "YDK Decks"), 'replays': _("重放与轨迹", "Replays and Trajectories"),
                                    'documents': _("开发者 / 训练者说明", "Developer / Trainer Notes"), 'presets': _("预设文件", "Preset Files")}
                                for category, label in content_labels.items():
                                    category_rows = [row for row in content_rows if row['category'] == category]
                                    if not category_rows:
                                        continue
                                    names = {row['path']: row['relative_path'] for row in category_rows}
                                    choices = st.multiselect(f'{label}（{len(names)}）', ['__all__', *names],
                                        format_func=lambda name, names=names: _("这一类全部文件", "All Files in This Category") if name == '__all__' else names[name],
                                        key=f'gkg_import_{sel_stage}_{category}',
                                        help=_("默认不导入；可选这一类全部文件，或逐个选择。附件不影响模型必需资产，也不会自动应用预设",
                                               "Nothing selected by default. Import the entire category or select individual files. Shared content is independent of required model assets and presets are never applied automatically"))
                                    selected_content_files.extend(names if '__all__' in choices else choices)
                                st.caption(_("卡组导入带包名前缀的新物理池，沿用当前卡池权重规则，可在资产管理中调整；全息JSON进入回放列表，原始录像进入重放目录。说明与预设进入独立目录，不覆盖已有文件",
                                             "Decks enter new package-prefixed physical pools and follow existing pool-weight rules, adjustable in Asset Management. Holographic JSON enters the replay list; raw recordings enter replay storage. Notes and presets use a separate directory without overwriting existing files"))

                            st.write("")
                            if st.form_submit_button("📥 " + _("执行精准导入", "Execute Import"), type="primary", **get_stretch_width_args(st.form_submit_button)):
                                if not selected_stage_models and not selected_root_files and not selected_content_files:
                                    st.warning("未勾选任何文件！")
                                elif (
                                    bool({
                                        "knowledge_base.json",
                                        "code_embeddings.npy",
                                        "code_embeddings_idx.json",
                                    }.intersection(selected_root_files))
                                    and not {
                                        "knowledge_base.json",
                                        "code_embeddings.npy",
                                        "code_embeddings_idx.json",
                                    }.issubset(selected_root_files)
                                ):
                                    st.warning(_(
                                        "接续语义源必须将知识库、代码向量和索引作为同一组导入。",
                                        "Import the knowledge base, code vectors and index as one semantic source bundle.",
                                    ))
                                else:
                                    try:
                                        needs_runtime = bool(selected_stage_models or selected_root_files)
                                        content_plan = plan_deployment_content_import(stage_path, PROJECT_ROOT, selected_paths=selected_content_files) if selected_content_files else None
                                        if content_plan and any(row['status'] == 'conflict' for row in content_plan['files']):
                                            raise FileExistsError('附件目标存在不同内容，未覆盖，请先处理导入目录中的冲突文件')
                                        if needs_runtime:
                                            from card_vocab import synchronize_authoritative_card_vocabulary, load_card_vocabulary
                                            from semantic_lookup import synchronize_semantic_compatibility_registry
                                            synchronize_semantic_compatibility_registry(stage_path, '.')
                                            vocabulary_result = synchronize_authoritative_card_vocabulary(
                                                os.path.join(stage_path, "card_vocab.json"),
                                                "card_vocab.json",
                                            )
                                            semantic_source_names = {
                                                "knowledge_base.json",
                                                "hash_mapping_report.json",
                                                "code_embeddings.npy",
                                                "code_embeddings_idx.json",
                                                "code_embeddings_meta.json",
                                            }
                                            if (
                                                vocabulary_result["status"] == "local_newer"
                                                and semantic_source_names.intersection(
                                                    selected_root_files
                                                )
                                            ):
                                                raise ValueError(
                                                    "包内词表旧于本机，不能用旧语义源覆盖本机新资产"
                                                )
                                            if selected_stage_models:
                                                install_model_artifact_bundle(
                                                    stage_path,
                                                    "./models",
                                                    selected_stage_models,
                                                    expected_model_id=(
                                                        package_model_ids[0]
                                                        if package_model_ids
                                                        else None
                                                    ),
                                                    card_vocabulary=load_card_vocabulary(os.path.join(stage_path, 'card_vocab.json')),
                                                    semantic_root=stage_path,
                                                )
                                            for filename in selected_root_files:
                                                source = os.path.join(stage_path, filename)
                                                destination = os.path.abspath(filename)
                                                with tempfile.NamedTemporaryFile(
                                                    prefix=f".{filename}.",
                                                    suffix=".import.tmp",
                                                    dir=os.path.dirname(destination),
                                                    delete=False,
                                                ) as temporary_stream:
                                                    temporary = temporary_stream.name
                                                try:
                                                    shutil.copy2(source, temporary)
                                                    os.replace(temporary, destination)
                                                finally:
                                                    if os.path.exists(temporary):
                                                        os.remove(temporary)
                                            if "knowledge_base.json" in selected_root_files and "code_embeddings_meta.json" not in staged_files and os.path.isfile("code_embeddings_meta.json"):
                                                os.remove("code_embeddings_meta.json")
                                            compiled_runtime_files = (
                                                "semantic_lookup_v1.npz",
                                                "semantic_lookup_v1.json",
                                            )
                                            if vocabulary_result["status"] == "local_newer":
                                                from semantic_lookup import ensure_static_semantic_assets

                                                ensure_static_semantic_assets(".")
                                            else:
                                                for filename in compiled_runtime_files:
                                                    source = os.path.join(stage_path, filename)
                                                    destination = os.path.abspath(filename)
                                                    with tempfile.NamedTemporaryFile(
                                                        prefix=f".{filename}.",
                                                        suffix=".import.tmp",
                                                        dir=os.path.dirname(destination),
                                                        delete=False,
                                                    ) as temporary_stream:
                                                        temporary = temporary_stream.name
                                                    try:
                                                        shutil.copy2(source, temporary)
                                                        os.replace(temporary, destination)
                                                    finally:
                                                        if os.path.exists(temporary):
                                                            os.remove(temporary)
                                            load_model_repository.clear()
                                        content_result = install_deployment_content(stage_path, PROJECT_ROOT, selected_paths=selected_content_files) if selected_content_files else None
                                        if content_result:
                                            st.session_state['gkg_content_last_import'] = content_result
                                        imported_count = content_result['installed'] if content_result else 0
                                        reused_count = content_result['reused'] if content_result else 0
                                        st.success(_(f'✅ 导入完成：模型主文件 {len(selected_stage_models)} 个，手选运行组件文件 {len(selected_root_files)} 个，附件新增 {imported_count} 个、复用 {reused_count} 个',
                                                     f'✅ Import complete: {len(selected_stage_models)} model primaries, {len(selected_root_files)} selected runtime component files, {imported_count} new and {reused_count} existing attachments'))
                                    except Exception as e:
                                        st.error(f"导入中途失败: {str(e)}")

                imported_content = st.session_state.get('gkg_content_last_import')
                if imported_content:
                    with st.expander(_("📖 最近导入的说明与预设", "📖 Recently Imported Notes and Presets")):
                        st.caption(_(f"导入清单：{imported_content['receipt']}", f"Import receipt: {imported_content['receipt']}"))
                        viewable = [row['destination'] for row in imported_content['files']
                            if row['category'] in {'documents', 'presets'} and Path(row['destination']).suffix.lower()
                            in {'.md', '.txt', '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg'}]
                        if viewable:
                            selected_text = st.selectbox(_("选择说明或预设文本", "Select a Note or Preset File"), viewable,
                                key=f'gkg_imported_text_{imported_content["group"]}',
                                format_func=lambda name: name.split('/' + imported_content['group'] + '/', 1)[-1],
                                help=_("查看 UTF-8 文本与 Markdown 相对链接。要应用 Core 配置，请在对应的训练、竞技或全局环境权重页选择此文件",
                                       "View UTF-8 text or follow local Markdown links. To apply a Core preset, select it on the Training, Arena or Global Weights page"))
                            if st.button(_("在文档查看器打开", "Open in Document Viewer"), key='gkg_open_imported_text'):
                                st.query_params['doc'] = selected_text
                                st.rerun()
                        if st.button(_("打开导入清单与附件目录", "Open Import Receipt and Notes Folder"), key='gkg_open_imported_folder'):
                            open_local_folder(os.path.join(PROJECT_ROOT, 'deploy_packages', 'imported', imported_content['group']))

                if st.button("🗑️ " + _("清空此暂存目录", "Delete this Staged Folder"), **REPLAY_BUTTON_WIDTH):
                    remove_staged_package_folder(stage_path)
                    st.rerun()
