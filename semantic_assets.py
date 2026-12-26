# 本文件统一校验、同步和安装语义知识库及代码语义向量资产

import json
import hashlib
import os
import shutil
import tempfile
import zipfile
import urllib.parse
import urllib.request
from pathlib import Path
from contextlib import contextmanager

import numpy as np

from effect_slot_binding import build_runtime_effect_binding_catalog
from public_hint_semantics import build_public_hint_catalog
from code_semantic_provenance import (
    CODE_EMBEDDINGS_META_FILENAME, compatible_encoder_identity, file_sha256,
    read_code_metadata, source_identity,
)


KNOWLEDGE_BASE_FILENAME = "knowledge_base.json"
HASH_MAPPING_FILENAME = "hash_mapping_report.json"
CODE_EMBEDDINGS_FILENAME = "code_embeddings.npy"
CODE_EMBEDDINGS_INDEX_FILENAME = "code_embeddings_idx.json"
STATIC_SEMANTIC_TABLE_FILENAME = "semantic_lookup_v1.npz"
STATIC_SEMANTIC_CATALOG_FILENAME = "semantic_lookup_v1.json"
SEMANTIC_COMPATIBILITY_FILENAME = "semantic_compatibility_v1.json"
STATIC_SEMANTIC_ASSET_FILENAMES = (
    STATIC_SEMANTIC_TABLE_FILENAME,
    STATIC_SEMANTIC_CATALOG_FILENAME,
)
CODE_SEMANTIC_FILENAMES = (
    CODE_EMBEDDINGS_FILENAME,
    CODE_EMBEDDINGS_INDEX_FILENAME,
)
SEMANTIC_ASSET_FILENAMES = (
    KNOWLEDGE_BASE_FILENAME,
    HASH_MAPPING_FILENAME,
    *CODE_SEMANTIC_FILENAMES,
    CODE_EMBEDDINGS_META_FILENAME,
    SEMANTIC_COMPATIBILITY_FILENAME,
)
DEFAULT_SEMANTIC_REPOSITORY_URL = "https://github.com/Noctfom/Galatea-Core.git"
MAX_CODE_EMBEDDINGS_BYTES = 2 * 1024 * 1024 * 1024
MAX_CODE_EMBEDDING_INDEX_BYTES = 256 * 1024 * 1024
MAX_KNOWLEDGE_BASE_BYTES = 512 * 1024 * 1024


@contextmanager
def staged_semantic_update(output_file):
    """在同盘副本完成提取、编码及编译，校验成功后才逐文件替换"""
    from semantic_lookup import load_static_semantic_assets

    output = Path(output_file).absolute()
    root = output.parent.resolve()
    names = (output.name, *SEMANTIC_ASSET_FILENAMES[1:], *STATIC_SEMANTIC_ASSET_FILENAMES)
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("knowledge base filename conflicts with another semantic asset")
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".semantic-build-"))
    backup = stage / "previous"
    keep_backup = False
    try:
        original = {}
        for name in names:
            path = root / name
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"invalid semantic asset path: {path}")
            if path.is_file():
                shutil.copyfile(path, stage / name)
                original[name] = file_sha256(stage / name)

        yield stage / output.name

        # 包括同步后接续提取的组合命令，远程基座也不能替换原有的编码器
        compiled = load_static_semantic_assets(stage, verify_source_files=True, verify_logical_hash=True)
        if CODE_EMBEDDINGS_META_FILENAME in original:
            previous = validate_code_semantic_assets(root, required=True)['metadata']
            if (compatible_encoder_identity(previous['encoder']) != compiled.code_encoder
                    or previous['policy'] != compiled.code_policy):
                raise ValueError('编码器或分块规则与原语义库不兼容，请在空目录独立构建')

        changes = []
        backup.mkdir()
        for name in names:
            path = root / name
            if path.is_symlink() or (file_sha256(path) if path.exists() else None) != original.get(name):
                raise RuntimeError(f'更新期间资产已被其他进程修改，取消覆盖: {path}')
            if file_sha256(stage / name) != original.get(name):
                if name in original:
                    shutil.copyfile(path, backup / name)
                changes.append(name)
        installed = []
        try:
            for name in changes:
                os.replace(stage / name, root / name)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                try:
                    if name in original:
                        os.replace(backup / name, root / name)
                    else:
                        (root / name).unlink()
                except OSError:
                    keep_backup = True
            if keep_backup:
                raise RuntimeError(f'语义资产恢复未完成，保留备份供恢复: {backup}')
            raise
    finally:
        if not keep_backup:
            shutil.rmtree(stage, ignore_errors=True)


def invalidate_static_semantic_assets(target_directory):
    """删除可重建的静态语义编译资产，避免源文件更新后继续使用旧表"""
    root = Path(target_directory).resolve()
    # 编译缓存可重建，稳定编号和已核验基座需跨清除保留
    if all((root / name).is_file() for name in STATIC_SEMANTIC_ASSET_FILENAMES):
        from semantic_lookup import load_static_semantic_assets, remember_semantic_compatibility
        try:
            lookup = load_static_semantic_assets(root)
        except (OSError, ValueError, zipfile.BadZipFile):
            lookup = None
        if lookup is not None:
            remember_semantic_compatibility(root, lookup)
    removed = []
    for filename in STATIC_SEMANTIC_ASSET_FILENAMES:
        path = root / filename
        if path.is_symlink():
            raise ValueError(f"static semantic asset must not be a symlink: {path}")
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    return removed


def semantic_sibling_url(base_url, filename):
    """把仓库或旧式 Raw 地址解析为指定语义资产的下载地址"""
    source = str(base_url or "").strip()
    parts = urllib.parse.urlsplit(source)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("semantic repository URL must use HTTP or HTTPS")
    if parts.username or parts.password:
        raise ValueError("semantic repository URL must not contain credentials")

    path_parts = [part for part in parts.path.split("/") if part]
    if parts.netloc.lower() == "github.com" and len(path_parts) >= 2:
        owner = path_parts[0]
        repository = path_parts[1]
        if repository.endswith(".git"):
            repository = repository[:-4]
        branch = "main"
        subdirectory = []
        if len(path_parts) >= 4 and path_parts[2] in {"tree", "blob"}:
            branch = path_parts[3]
            subdirectory = path_parts[4:]
            if path_parts[2] == "blob" and subdirectory:
                subdirectory = subdirectory[:-1]
        asset_path = "/".join([owner, repository, branch, *subdirectory, filename])
        return f"https://raw.githubusercontent.com/{asset_path}"

    known_filenames = set(SEMANTIC_ASSET_FILENAMES)
    if path_parts and path_parts[-1] in known_filenames:
        path_parts = path_parts[:-1]
    path = "/" + "/".join([*path_parts, filename])
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, path, parts.query, parts.fragment)
    )


def clear_local_semantic_assets(
    target_directory,
    *,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
):
    """物理删除本地语义资产，供明确选择的全量重建流程使用"""
    root = Path(target_directory).resolve()
    filenames = {
        knowledge_base_filename,
        HASH_MAPPING_FILENAME,
        *CODE_SEMANTIC_FILENAMES,
        CODE_EMBEDDINGS_META_FILENAME,
    }
    removed = invalidate_static_semantic_assets(root)
    for filename in filenames:
        path = root / filename
        if path.is_symlink():
            raise ValueError(f"semantic asset must not be a symbolic link: {path}")
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    return removed


def _rebuild_hash_mapping(knowledge_base):
    """从结构化语义中的自定义标签重建可接续的 Hash 映射"""
    mapping = {}
    for card_id, card_data in knowledge_base.items():
        if not isinstance(card_data, dict):
            continue
        for fallback_slot, effect in enumerate(card_data.get("effects", []), start=1):
            if not isinstance(effect, dict):
                continue
            slot = int(effect.get("slot", fallback_slot) or fallback_slot)
            card_label = f"{card_id}_E{slot}"
            for category in effect.get("categories", []):
                category = str(category)
                if not category.startswith("CUSTOM_HASH_"):
                    continue
                record = mapping.setdefault(
                    category,
                    {"cards": [], "sample_code": ""},
                )
                if card_label not in record["cards"]:
                    record["cards"].append(card_label)
    return mapping


def _write_json_atomically(payload, destination):
    """把 JSON 资产写入同目录临时文件后原子替换"""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{destination.name}.",
            suffix=".sync.tmp",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_json_object(path, *, max_bytes, label):
    """在大小限制内读取 JSON 对象，拒绝数组或其他顶层结构"""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if path.stat().st_size > max_bytes:
        raise ValueError(f"{label} exceeds the safety size limit")
    with open(path, "r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def validate_code_semantic_assets(directory, *, required=False):
    """校验代码语义向量与索引必须成对存在且映射完整"""
    root = Path(directory).resolve()
    embedding_path = root / CODE_EMBEDDINGS_FILENAME
    index_path = root / CODE_EMBEDDINGS_INDEX_FILENAME
    existing = (embedding_path.is_file(), index_path.is_file())
    if not any(existing):
        if required:
            raise FileNotFoundError("code semantic embedding assets are missing")
        return None
    if not all(existing):
        raise ValueError("code_embeddings.npy and code_embeddings_idx.json must appear together")
    if embedding_path.is_symlink() or index_path.is_symlink():
        raise ValueError("code semantic assets must not be symbolic links")
    if embedding_path.stat().st_size > MAX_CODE_EMBEDDINGS_BYTES:
        raise ValueError("code_embeddings.npy exceeds the 2 GiB safety limit")

    embeddings = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
    try:
        shape = tuple(embeddings.shape)
        dtype = embeddings.dtype
        if embeddings.ndim != 2:
            raise ValueError("code_embeddings.npy must be a two-dimensional matrix")
        if dtype not in (np.dtype("float16"), np.dtype("float32")):
            raise ValueError("code_embeddings.npy must use float16 or float32")
        if shape[0] > 1_000_000 or shape[1] > 4096:
            raise ValueError("code_embeddings.npy shape exceeds semantic safety limits")
        for start in range(0, shape[0], 4096):
            if not np.isfinite(embeddings[start:start + 4096]).all():
                raise ValueError('code embeddings contain nonfinite values')
    finally:
        mmap_handle = getattr(embeddings, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()

    index = _load_json_object(
        index_path,
        max_bytes=MAX_CODE_EMBEDDING_INDEX_BYTES,
        label=CODE_EMBEDDINGS_INDEX_FILENAME,
    )
    values = []
    for key, value in index.items():
        if not isinstance(key, str) or not key:
            raise ValueError("code embedding index keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("code embedding index values must be integers")
        values.append(value)
    if len(index) != shape[0]:
        raise ValueError("code embedding row count does not match its index")
    if sorted(values) != list(range(shape[0])):
        raise ValueError("code embedding index must map exactly onto every matrix row")
    metadata = read_code_metadata(root, index, shape)
    return {
        "shape": shape,
        "dtype": dtype,
        "index": index,
        "embedding_path": embedding_path,
        "index_path": index_path,
        "metadata": metadata,
    }


def build_expected_code_semantic_keys(knowledge_base):
    """从结构化知识库生成模型实际使用的卡号与效果槽键集合"""
    if not isinstance(knowledge_base, dict):
        raise ValueError("knowledge_base.json must be a JSON object")
    expected_keys = set()
    for raw_card_id, card_data in knowledge_base.items():
        card_id = str(raw_card_id)
        if not card_id.isdigit() or not isinstance(card_data, dict):
            raise ValueError(f"invalid knowledge-base card record: {raw_card_id!r}")
        effects = card_data.get("effects", [])
        if not isinstance(effects, list):
            raise ValueError(f"knowledge-base effects must be a list: {card_id}")
        seen_slots = set()
        for fallback_slot, effect in enumerate(effects, start=1):
            if not isinstance(effect, dict):
                raise ValueError(f"knowledge-base effect must be an object: {card_id}")
            raw_slot = effect.get("slot", fallback_slot)
            if isinstance(raw_slot, bool):
                raise ValueError(f"invalid semantic slot for card {card_id}: {raw_slot!r}")
            try:
                slot = int(raw_slot)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid semantic slot for card {card_id}: {raw_slot!r}"
                ) from error
            if slot < 1:
                raise ValueError(f"semantic slot must be positive for card {card_id}")
            if slot > 8:
                continue
            if slot in seen_slots:
                raise ValueError(f"duplicate semantic slot {slot} for card {card_id}")
            seen_slots.add(slot)
            expected_keys.add(f"{card_id}_{slot - 1}")
    return expected_keys


def validate_semantic_bundle(
    directory,
    *,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
    knowledge_base=None,
):
    """交叉校验知识库效果槽与代码向量索引必须完整且无过期项"""
    root = Path(directory).resolve()
    knowledge_base_path = root / knowledge_base_filename
    if knowledge_base is None:
        knowledge_base = _load_json_object(
            knowledge_base_path,
            max_bytes=MAX_KNOWLEDGE_BASE_BYTES,
            label=knowledge_base_filename,
        )
    elif not isinstance(knowledge_base, dict):
        raise ValueError("knowledge base must be a JSON object")

    code_assets = validate_code_semantic_assets(root, required=True)
    expected_keys = build_expected_code_semantic_keys(knowledge_base)
    # 运行时效果标识必须与 Lua 语义槽保持一对一，禁止歧义资产进入训练
    runtime_effect_bindings = build_runtime_effect_binding_catalog(knowledge_base)
    public_hint_bindings = build_public_hint_catalog(knowledge_base)
    actual_keys = set(code_assets["index"])
    missing_keys = sorted(expected_keys.difference(actual_keys))
    stale_keys = sorted(actual_keys.difference(expected_keys))
    if missing_keys or stale_keys:
        details = []
        if missing_keys:
            details.append(
                f"missing={len(missing_keys)} sample={missing_keys[:5]}"
            )
        if stale_keys:
            details.append(
                f"stale={len(stale_keys)} sample={stale_keys[:5]}"
            )
        raise ValueError(
            "knowledge base and code semantic index do not match: "
            + "; ".join(details)
        )
    metadata = code_assets['metadata']
    modern_source = any(card.get('code_source', {}).get('version') for card in knowledge_base.values())
    if modern_source and metadata is None:
        raise ValueError('new Lua sources require code_embeddings_meta.json; regenerate code vectors')
    if metadata is not None:
        for card_id, card in knowledge_base.items():
            for effect in card.get('effects', []):
                slot = int(effect.get('slot', 1)) - 1
                if 0 <= slot < 8:
                    identity = source_identity(effect)
                    if metadata['rows'][f'{card_id}_{slot}']['encoding_sha256'] != identity['encoding_sha256']:
                        raise ValueError(f'code semantic source changed without regeneration: {card_id}_{slot}')
    return {
        "knowledge_base": knowledge_base,
        "knowledge_base_path": knowledge_base_path,
        "effect_slot_count": len(expected_keys),
        "runtime_effect_binding_count": len(runtime_effect_bindings),
        "public_hint_binding_count": len(public_hint_bindings),
        **code_assets,
    }


def audit_code_semantic_quality(directory, *, knowledge_base_filename=KNOWLEDGE_BASE_FILENAME):
    """只读统计来源和重复向量质量，旧资产的结构一致不等于语义有效"""
    bundle = validate_semantic_bundle(directory, knowledge_base_filename=knowledge_base_filename)
    rows = bundle['shape'][0]
    vectors = np.load(bundle['embedding_path'], mmap_mode='r', allow_pickle=False)
    repeats = {}
    try:
        for vector in vectors:
            digest = hashlib.sha256(vector.tobytes()).digest()
            repeats[digest] = repeats.get(digest, 0) + 1
    finally:
        vectors._mmap.close()
    effects = [effect for card in bundle['knowledge_base'].values() for effect in card.get('effects', []) if 1 <= int(effect.get('slot', 1)) <= 8]
    missing = sum('raw_code' not in effect for effect in effects)
    empty = sum('raw_code' in effect and not str(effect['raw_code']).strip() for effect in effects)
    incomplete = sum(not effect.get('code_source', {}).get('complete', False) for effect in effects)
    metadata = bundle['metadata']
    warnings = []
    if metadata is None:
        warnings.append('legacy_unverified_generation: 文件一致，但没有可验证的代码生成清单')
    if missing or empty:
        warnings.append(f'missing_raw_source: {missing} 条缺源码、{empty} 条空源码；缺代码不能重新生成')
    largest = max(repeats.values(), default=0)
    if rows and largest / rows > 0.5:
        warnings.append('dominant_identical_vectors: 超过一半槽位具有同一向量，请核实输入来源，不能仅凭重复认定错误')
    if incomplete:
        warnings.append(f'partial_source_closure: {incomplete} 条来源未证明完整；公开原生API不等同于缺失Lua依赖')
    return {'directory': str(Path(directory).resolve()), 'shape': bundle['shape'], 'effect_slots': rows,
            'generation_verified': metadata is not None, 'missing_raw_code': missing, 'empty_raw_code': empty,
            'incomplete_sources': incomplete, 'distinct_vectors': len(repeats), 'largest_identical_group': largest,
            'multi_chunk_effects': sum(record['chunks'] > 1 for record in metadata['rows'].values()) if metadata else None,
            'total_chunks': sum(record['chunks'] for record in metadata['rows'].values()) if metadata else None,
            'encoder': metadata['encoder'] if metadata else None, 'policy': metadata['policy'] if metadata else None,
            'warnings': warnings}


def _download_to_path(url, target_path):
    """把远程资产流式下载到指定临时路径"""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with open(target_path, "wb") as stream:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)


def _replace_file_atomically(source, destination):
    """在目标目录生成临时副本后原子替换单个语义文件"""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".sync.tmp",
            dir=destination.parent,
            delete=False,
        ) as target_stream:
            temporary_path = Path(target_stream.name)
            with open(source, "rb") as source_stream:
                while True:
                    chunk = source_stream.read(1024 * 1024)
                    if not chunk:
                        break
                    target_stream.write(chunk)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def download_remote_semantic_bundle(remote_kb_url, target_directory, *, github_mirror="direct"):
    """下载同一远程目录的完整语义基座，并安装校验通过的向量对"""
    from update_tools import resolve_github_download_url
    target_root = Path(target_directory).resolve()
    with tempfile.TemporaryDirectory(prefix="galatea_semantic_sync_") as temp_dir:
        temp_root = Path(temp_dir)
        downloaded = {}
        errors = {}
        for filename in SEMANTIC_ASSET_FILENAMES:
            target = temp_root / filename
            try:
                _download_to_path(
                    resolve_github_download_url(semantic_sibling_url(remote_kb_url, filename), github_mirror),
                    target,
                )
                downloaded[filename] = target
            except Exception as error:
                errors[filename] = str(error)

        if KNOWLEDGE_BASE_FILENAME not in downloaded:
            raise RuntimeError(
                "remote knowledge base download failed: "
                + errors.get(KNOWLEDGE_BASE_FILENAME, "unknown error")
            )
        knowledge_base = _load_json_object(
            downloaded[KNOWLEDGE_BASE_FILENAME],
            max_bytes=MAX_CODE_EMBEDDINGS_BYTES,
            label=KNOWLEDGE_BASE_FILENAME,
        )

        hash_mapping = None
        if HASH_MAPPING_FILENAME in downloaded:
            hash_mapping = _load_json_object(
                downloaded[HASH_MAPPING_FILENAME],
                max_bytes=MAX_CODE_EMBEDDING_INDEX_BYTES,
                label=HASH_MAPPING_FILENAME,
            )

        if SEMANTIC_COMPATIBILITY_FILENAME in downloaded:
            from semantic_lookup import synchronize_semantic_compatibility_registry
            synchronize_semantic_compatibility_registry(temp_root, target_root)

        vector_names = set(CODE_SEMANTIC_FILENAMES)
        downloaded_vectors = vector_names.intersection(downloaded)
        if downloaded_vectors and downloaded_vectors != vector_names:
            for filename in downloaded_vectors:
                downloaded[filename].unlink(missing_ok=True)
            downloaded_vectors.clear()
            errors["code_semantic_pair"] = (
                "remote code semantic vectors were incomplete and were not installed"
            )
        if downloaded_vectors == vector_names:
            try:
                validate_semantic_bundle(
                    temp_root,
                    knowledge_base=knowledge_base,
                )
            except (OSError, ValueError) as error:
                downloaded_vectors.clear()
                errors["code_semantic_pair"] = str(error)
            else:
                for filename in CODE_SEMANTIC_FILENAMES:
                    _replace_file_atomically(
                        downloaded[filename],
                        target_root / filename,
                    )
                metadata_target = target_root / CODE_EMBEDDINGS_META_FILENAME
                if CODE_EMBEDDINGS_META_FILENAME in downloaded:
                    _replace_file_atomically(downloaded[CODE_EMBEDDINGS_META_FILENAME], metadata_target)
                elif metadata_target.exists():
                    metadata_target.unlink()

    return {
        "knowledge_base": knowledge_base,
        "hash_mapping": hash_mapping,
        "installed_code_semantics": downloaded_vectors == vector_names,
        "errors": errors,
    }


def synchronize_remote_semantic_bundle(
    remote_source,
    target_directory,
    *,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
    github_mirror="direct",
):
    """仅同步远程语义资产，不扫描本地 Lua，也不生成新向量"""
    target_root = Path(target_directory).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    remote_kb_url = semantic_sibling_url(
        remote_source,
        KNOWLEDGE_BASE_FILENAME,
    )
    bundle = download_remote_semantic_bundle(remote_kb_url, target_root, github_mirror=github_mirror)
    hash_mapping = bundle["hash_mapping"]
    rebuilt_hash_mapping = hash_mapping is None
    if rebuilt_hash_mapping:
        hash_mapping = _rebuild_hash_mapping(bundle["knowledge_base"])

    _write_json_atomically(
        bundle["knowledge_base"],
        target_root / knowledge_base_filename,
    )
    _write_json_atomically(
        hash_mapping,
        target_root / HASH_MAPPING_FILENAME,
    )

    if not bundle["installed_code_semantics"]:
        # 远程结构语义变化后不能继续沿用旧向量，避免静默错位。
        for filename in (*CODE_SEMANTIC_FILENAMES, CODE_EMBEDDINGS_META_FILENAME):
            path = target_root / filename
            if path.is_file() and not path.is_symlink():
                path.unlink()

    invalidate_static_semantic_assets(target_root)

    return {
        **bundle,
        "remote_knowledge_base_url": remote_kb_url,
        "rebuilt_hash_mapping": rebuilt_hash_mapping,
    }
