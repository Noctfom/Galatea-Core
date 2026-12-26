# -*- coding: utf-8 -*-
# 本文件把 Lua 静态语义编译为按精确卡片词表索引的模型侧查表，并维护可校验的语义身份

import hashlib
import json
import os
import re
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np

from card_reader import ATTRIBUTE_MASK, RACE_MASK, SETCODE_MASK
from card_vocab import FIRST_CARD_TOKEN_ID, get_default_card_vocabulary
from code_semantic_provenance import compatible_encoder_identity
from effect_slot_binding import build_runtime_effect_binding_catalog
from public_hint_semantics import (
    PUBLIC_HINT_BINDING_FORMAT_VERSION, build_public_hint_catalog,
    serialize_public_hint_catalog, deserialize_public_hint_catalog,
    register_public_hint_catalog,
)
from semantic_assets import (
    CODE_EMBEDDINGS_FILENAME,
    CODE_EMBEDDINGS_INDEX_FILENAME,
    KNOWLEDGE_BASE_FILENAME,
    HASH_MAPPING_FILENAME,
    STATIC_SEMANTIC_ASSET_FILENAMES,
    STATIC_SEMANTIC_CATALOG_FILENAME,
    STATIC_SEMANTIC_TABLE_FILENAME,
    SEMANTIC_COMPATIBILITY_FILENAME,
    validate_semantic_bundle,
)


# 逻辑合同用于观测和检查点。磁盘版本仅区分条件编号的存储宽度。
STATIC_SEMANTIC_LOOKUP_FORMAT_VERSION = 1
_REQUIREMENT_DISK_DTYPES = {1: np.dtype(np.int8), 2: np.dtype(np.int16)}
CARD_FEATURE_ENCODING = 2
SEMANTIC_EFFECT_SLOTS = 8
SEMANTIC_CATEGORY_SLOTS = 8
SEMANTIC_REQUIREMENT_SLOTS = 16
REQUIREMENT_VERSION = 2  # 知识库将普通数值与参考卡号分开记录
SEMANTIC_RELATION_SLOTS = 4
LEGACY_SEMANTIC_REQUIREMENT_CAPACITY = 128
SEMANTIC_REQUIREMENT_CAPACITY = 256
SEMANTIC_CATEGORY_CAPACITY = 4000
MAX_STATIC_SEMANTIC_TABLE_BYTES = 1024 * 1024 * 1024
MAX_STATIC_SEMANTIC_CATALOG_BYTES = 16 * 1024 * 1024


def _semantic_json_hash(value):
    """只对标签编号与编码器合同求指纹，不把效果内容更新视为网络结构变化"""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def _validate_semantic_labels(mapping, *, category, allow_gaps=False):
    """追加登记使用连续编号。读取旧分类表时仍允许原有的空号。"""
    capacity = SEMANTIC_CATEGORY_CAPACITY if category else SEMANTIC_REQUIREMENT_CAPACITY
    if not isinstance(mapping, dict) or len(mapping) > capacity:
        raise ValueError('semantic label registry exceeds network capacity')
    if any(not isinstance(k, str) or not k or type(v) is not int for k, v in mapping.items()):
        raise ValueError('invalid semantic label registry')
    if allow_gaps:
        ids = set(mapping.values())
        if len(ids) != len(mapping) or any(i < 0 or i >= capacity for i in ids):
            raise ValueError('invalid static semantic label indices')
    elif sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError('semantic label registry must be an append-only contiguous mapping')
    if category and (mapping.get('<PAD>') != 0 or mapping.get('<UNK>') != 1):
        raise ValueError('semantic label registry reserved slots changed')


def _table_storage_version(requirement_to_index):
    """原 128 项以内继续写旧版文件，首次追加高编号时切换到有符号 16 位"""
    _validate_semantic_labels(requirement_to_index, category=False)
    return 1 if len(requirement_to_index) <= LEGACY_SEMANTIC_REQUIREMENT_CAPACITY else 2


def _validate_requirement_values(array, requirement_to_index):
    """条件编号 0 是真实标签。仅 -1 留空，未登记的编号不得静默截断或回绕"""
    if array.dtype not in _REQUIREMENT_DISK_DTYPES.values():
        raise ValueError("static semantic requirement dtype must be int8 or int16")
    if array.size and (array.min() < -1 or array.max() >= len(requirement_to_index)):
        raise ValueError("static semantic requirement values are outside registered bounds")


def _validate_template_keys(registry):
    """完整模板指纹和类别一一对应。历史模板停用后也不能借其编号写入新含义。"""
    keys = registry.get('template_keys', {})
    if not isinstance(keys, dict) or any(
            not re.fullmatch(r'CUSTOM_HASH_[A-F0-9]{8}', tag) or tag not in registry['category_to_index']
            or not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key)
            for tag, key in keys.items()) or len(set(keys.values())) != len(keys):
        raise ValueError('invalid or conflicting Lua template identities')


def _remember_templates(registry, root):
    """保留小类合并和旧类拆分的承接关系，清理后全量重建仍能复用原编号。"""
    path = root / HASH_MAPPING_FILENAME
    if not path.is_file():
        return
    if path.is_symlink() or path.stat().st_size > MAX_STATIC_SEMANTIC_CATALOG_BYTES:
        raise ValueError('invalid Lua template report')
    report = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(report, dict):
        raise ValueError('invalid Lua template report')
    for tag, record in report.items():
        if tag not in registry['category_to_index'] or not isinstance(record, dict) or record.get('template_version') != 1:
            continue
        sample = record.get('sample_code')
        if not isinstance(sample, str) or not sample:
            raise ValueError('missing Lua template sample')
        digest = hashlib.sha256(sample.encode('utf8')).hexdigest()
        if registry.setdefault('template_keys', {}).setdefault(tag, digest) != digest:
            raise ValueError('Lua template identity changed for registered label')
    _validate_template_keys(registry)


def read_semantic_compatibility_registry(directory='.'):
    """只读稳定编号和已核验历史基座，不猜测未知旧检查点的语义来源"""
    path = Path(directory) / SEMANTIC_COMPATIBILITY_FILENAME
    if not path.exists():
        return None
    if path.is_symlink() or path.stat().st_size > MAX_STATIC_SEMANTIC_CATALOG_BYTES:
        raise ValueError('invalid semantic compatibility registry file')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('format_version') != 1 or not isinstance(data.get('bases'), dict):
        raise ValueError('invalid semantic compatibility registry format')
    _validate_semantic_labels(data.get('category_to_index'), category=True)
    _validate_semantic_labels(data.get('requirement_to_index'), category=False)
    _validate_template_keys(data)
    for identity, descriptor in data['bases'].items():
        if not isinstance(identity, str) or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('invalid historical semantic identity')
        if not isinstance(descriptor, dict) or descriptor.get('semantic_lookup_hash') != identity:
            raise ValueError('historical semantic identity disagrees with its descriptor')
    return data


def merge_semantic_compatibility_registries(existing, incoming):
    """同步只允许同一编号前缀扩展，不合并来自独立分支的编号冲突"""
    if existing is None:
        return incoming
    if incoming is None:
        return existing
    result = {'format_version': 1, 'bases': dict(existing['bases'])}
    for name in ('category_to_index', 'requirement_to_index'):
        left, right = existing[name], incoming[name]
        shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
        if any(longer.get(label) != index for label, index in shorter.items()):
            raise ValueError('semantic label registries have conflicting indices; cannot replace learned meanings')
        result[name] = dict(longer)
    for registry in (existing, incoming):
        for tag, key in registry.get('template_keys', {}).items():
            if result.setdefault('template_keys', {}).setdefault(tag, key) != key:
                raise ValueError('conflicting Lua template identities')
    _validate_template_keys(result)
    for identity, descriptor in incoming['bases'].items():
        prior = result['bases'].get(identity)
        if prior is not None and (
                compatible_encoder_identity(prior.get('encoder')) != compatible_encoder_identity(descriptor.get('encoder'))
                or any(prior.get(k) != descriptor.get(k) for k in
                       ('policy', 'card_count', 'card_vocab_hash', 'code_dimension'))):
            raise ValueError('conflicting semantic compatibility evidence')
        result['bases'].setdefault(identity, descriptor)
    return result


def semantic_compatibility_descriptor(lookup):
    """描述学习参数依赖的编号和向量坐标系，内容哈希继续单独留存"""
    if not lookup.code_encoder or not lookup.code_policy:
        return None
    return {'format_version': 1, 'semantic_lookup_hash': lookup.prefix_hash(),
        'card_vocab_hash': lookup.card_vocabulary.vocabulary_hash,
        'card_count': lookup.card_vocabulary.card_count,
        'category_count': len(lookup.category_to_index),
        'category_prefix_hash': _semantic_json_hash(lookup.category_to_index),
        'requirement_count': len(lookup.requirement_to_index),
        'requirement_prefix_hash': _semantic_json_hash(lookup.requirement_to_index),
        'encoder': lookup.code_encoder, 'policy': lookup.code_policy,
        'code_dimension': int(lookup.code_dictionary.shape[1])}


def synchronize_semantic_compatibility_registry(source_directory, target_directory='.'):
    """导入部署包或远程基座时合并编号证据，不用来源文件覆盖本地历史"""
    from semantic_assets import _write_json_atomically
    existing = read_semantic_compatibility_registry(target_directory)
    incoming = read_semantic_compatibility_registry(source_directory)
    merged = merge_semantic_compatibility_registries(existing, incoming)
    if incoming is not None and merged != existing:
        _write_json_atomically(merged, Path(target_directory) / SEMANTIC_COMPATIBILITY_FILENAME)
    return merged


def _lookup_compatibility_registry(lookup):
    """提取当前查表的稳定编号与已知来源"""
    incoming = {'format_version': 1, 'bases': {},
        'category_to_index': dict(lookup.category_to_index),
        'requirement_to_index': dict(lookup.requirement_to_index)}
    descriptor = semantic_compatibility_descriptor(lookup)
    if descriptor is not None:
        identity = descriptor['semantic_lookup_hash']
        incoming['bases'][identity] = descriptor
    return incoming


def remember_semantic_compatibility(directory, lookup):
    """保存可跨更新保留的编号合同，既有编号和历史证据不得被覆盖"""
    from semantic_assets import _write_json_atomically
    registry = merge_semantic_compatibility_registries(
        read_semantic_compatibility_registry(directory), _lookup_compatibility_registry(lookup)
    )
    target = Path(directory) / SEMANTIC_COMPATIBILITY_FILENAME
    if not target.exists() or json.loads(target.read_text(encoding='utf-8')) != registry:
        _write_json_atomically(registry, target)
    return registry


def validate_semantic_update_compatibility(container, lookup, *, directory='.'):
    """允许内容演进，但禁止卡密、效果标签或向量编码器坐标系被静默替换"""
    identity = container.get('semantic_lookup_hash')
    descriptor = container.get('semantic_compatibility')
    if descriptor is None and isinstance(container.get('net_config'), dict):
        descriptor = container['net_config'].get('semantic_compatibility')
    if descriptor is None:
        registry = read_semantic_compatibility_registry(directory)
        descriptor = registry['bases'].get(identity) if registry else None
    if not isinstance(descriptor, dict) or descriptor.get('format_version') != 1:
        raise ValueError('semantic content changed without verified compatibility evidence; preserve the original assets')
    if (descriptor.get('semantic_lookup_hash') != identity
            or descriptor.get('card_vocab_hash') != container.get('card_vocab_hash')
            or descriptor.get('card_count') != container.get('semantic_lookup_card_count')):
        raise ValueError('semantic compatibility descriptor does not match the checkpoint identity')
    for group, mapping in (('category', lookup.category_to_index), ('requirement', lookup.requirement_to_index)):
        count = descriptor.get(group + '_count')
        if type(count) is not int or not 0 <= count <= len(mapping):
            raise ValueError(f'semantic {group} prefix is incompatible')
        prefix = {label: index for label, index in mapping.items() if index < count}
        if _semantic_json_hash(prefix) != descriptor.get(group + '_prefix_hash'):
            raise ValueError(f'semantic {group} labels have been renumbered')
    if (not lookup.code_encoder or not lookup.code_policy
            or compatible_encoder_identity(descriptor.get('encoder')) != compatible_encoder_identity(lookup.code_encoder)
            or descriptor.get('policy') != lookup.code_policy
            or descriptor.get('code_dimension') != lookup.code_dictionary.shape[1]):
        raise ValueError('semantic vector encoder or chunk policy changed; weights require an explicit migration')
    return descriptor

# Lua 需求逐项列出常量，单个常量用从 1 开始的位号，全集另占一格，0 留给空槽
RACE_ALL_ID = RACE_MASK.bit_length() + 1
ATTRIBUTE_ALL_ID = ATTRIBUTE_MASK.bit_length() + 1
RACE_MAP = {
    "RACE_WARRIOR": 0x1,
    "RACE_SPELLCASTER": 0x2,
    "RACE_FAIRY": 0x4,
    "RACE_FIEND": 0x8,
    "RACE_ZOMBIE": 0x10,
    "RACE_MACHINE": 0x20,
    "RACE_AQUA": 0x40,
    "RACE_PYRO": 0x80,
    "RACE_ROCK": 0x100,
    "RACE_WINDBEAST": 0x200,
    "RACE_PLANT": 0x400,
    "RACE_INSECT": 0x800,
    "RACE_THUNDER": 0x1000,
    "RACE_DRAGON": 0x2000,
    "RACE_BEAST": 0x4000,
    "RACE_BEASTWARRIOR": 0x8000,
    "RACE_DINOSAUR": 0x10000,
    "RACE_FISH": 0x20000,
    "RACE_SEASERPENT": 0x40000,
    "RACE_REPTILE": 0x80000,
    "RACE_PSYCHO": 0x100000,
    "RACE_DIVINE": 0x200000,
    "RACE_DEVINE": 0x200000,
    "RACE_CREATORGOD": 0x400000,
    "RACE_WYRM": 0x800000,
    "RACE_CYBERSE": 0x1000000,
    "RACE_CYBERS": 0x1000000,
    "RACE_ILLUSION": 0x2000000,
    "RACE_ALL": RACE_MASK,
}
ATTR_MAP = {
    "ATTRIBUTE_EARTH": 0x01,
    "ATTRIBUTE_WATER": 0x02,
    "ATTRIBUTE_FIRE": 0x04,
    "ATTRIBUTE_WIND": 0x08,
    "ATTRIBUTE_LIGHT": 0x10,
    "ATTRIBUTE_DARK": 0x20,
    "ATTRIBUTE_DIVINE": 0x40,
    "ATTRIBUTE_DEVINE": 0x40,
    "ATTRIBUTE_ALL": ATTRIBUTE_MASK,
}
_RACE_IDS = {
    name: RACE_ALL_ID if value == RACE_MASK else value.bit_length()
    for name, value in RACE_MAP.items()
}
_ATTRIBUTE_IDS = {
    name: ATTRIBUTE_ALL_ID if value == ATTRIBUTE_MASK else value.bit_length()
    for name, value in ATTR_MAP.items()
}
REQUIREMENT_GROUPS = (
    "locations",
    "phases",
    "types",
    "summon_types",
    "reasons",
    "positions",
)


def _file_signature(path):
    """读取语义资产变化签名，使在线同步后自动失效旧查表缓存"""
    stat = Path(path).stat()
    return stat.st_mtime_ns, stat.st_size


def _canonical_array_bytes(array):
    """把数值数组转换为跨平台稳定的小端连续字节"""
    dtype = array.dtype
    if dtype.byteorder not in ("|", "<"):
        dtype = dtype.newbyteorder("<")
    return np.ascontiguousarray(array, dtype=dtype).tobytes(order="C")


def _sha256_file(path):
    """流式计算编译资产摘要，避免校验大表时制造额外整文件副本"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _compiled_asset_paths(directory):
    """返回静态语义数值表与轻量运行目录的固定路径"""
    root = Path(directory).resolve()
    return (
        root / STATIC_SEMANTIC_TABLE_FILENAME,
        root / STATIC_SEMANTIC_CATALOG_FILENAME,
    )


def _serialize_runtime_bindings(bindings):
    """把二元组键目录转成不依赖 pickle 的稳定 JSON 三元组。"""
    return [
        [int(card_code), int(runtime_desc), int(slot_index)]
        for (card_code, runtime_desc), slot_index in sorted(bindings.items())
    ]


def _deserialize_runtime_bindings(records):
    """严格还原运行时效果绑定，并拒绝重复键或越界槽位。"""
    if not isinstance(records, list):
        raise ValueError("static semantic runtime bindings must be a list")
    bindings = {}
    for record in records:
        if not isinstance(record, list) or len(record) != 3:
            raise ValueError("static semantic runtime binding must be a triple")
        card_code, runtime_desc, slot_index = record
        if any(isinstance(value, bool) or not isinstance(value, int) for value in record):
            raise ValueError("static semantic runtime binding values must be integers")
        if not 0 < card_code <= 0x7FFFFFFF or not 0 < runtime_desc <= 0xFFFFFFFF:
            raise ValueError("static semantic runtime binding identity is invalid")
        if not 0 <= slot_index < SEMANTIC_EFFECT_SLOTS:
            raise ValueError("static semantic runtime binding slot is invalid")
        key = (card_code, runtime_desc)
        if key in bindings:
            raise ValueError("static semantic runtime binding contains a duplicate key")
        bindings[key] = slot_index
    return bindings


def _deserialize_card_slots(records):
    """严格还原卡片到有效 Lua 效果槽的轻量审计目录"""
    if not isinstance(records, dict):
        raise ValueError("static semantic card slots must be an object")
    card_slots = {}
    for raw_card_code, raw_slots in records.items():
        if not str(raw_card_code).isdigit() or not isinstance(raw_slots, list):
            raise ValueError("static semantic card slot record is invalid")
        card_code = int(raw_card_code)
        slots = tuple(int(slot) for slot in raw_slots)
        if (
            card_code <= 0
            or any(isinstance(slot, bool) for slot in raw_slots)
            or tuple(sorted(set(slots))) != slots
            or any(not 0 <= slot < SEMANTIC_EFFECT_SLOTS for slot in slots)
        ):
            raise ValueError("static semantic card slot values are invalid")
        card_slots[card_code] = slots
    return card_slots


class LegacyCardFeatureEncoding(ValueError):
    """旧查表已丢失字段信息，只能用源语义重编"""


def _read_compiled_catalog(directory, card_vocabulary):
    """读取并校验轻量目录身份，不加载约 53 MiB 的模型侧数值表"""
    table_path, catalog_path = _compiled_asset_paths(directory)
    for path, size_limit in (
        (table_path, MAX_STATIC_SEMANTIC_TABLE_BYTES),
        (catalog_path, MAX_STATIC_SEMANTIC_CATALOG_BYTES),
    ):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"static semantic asset is missing: {path.name}")
        if path.stat().st_size <= 0 or path.stat().st_size > size_limit:
            raise ValueError(f"static semantic asset size is invalid: {path.name}")
    with open(catalog_path, "r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("static semantic catalog must be an object")
    storage_version = payload.get("format_version")
    if type(storage_version) is not int or storage_version not in _REQUIREMENT_DISK_DTYPES:
        raise ValueError("static semantic catalog format version mismatch")
    encoding = payload.get("card_feature_encoding")
    if "card_feature_encoding" not in payload:
        raise LegacyCardFeatureEncoding(
            "静态语义表仍使用旧卡片编码，缺少 card_feature_encoding 标记。"
            "完整知识库、代码向量和索引齐备时，加载模型或直接选择 PTH 更新 ONNX 即可自动重新编译。"
            "仅有编译表时请从新版本重新导出部署包"
        )
    if type(encoding) is not int or encoding != CARD_FEATURE_ENCODING:
        raise ValueError(
            "静态语义表的 card_feature_encoding 不匹配，请用完整知识库、代码向量、"
            "索引和对应元数据重新编译，或重新导出含新语义表的部署包"
        )
    if payload.get("table_file") != STATIC_SEMANTIC_TABLE_FILENAME:
        raise ValueError("static semantic catalog table filename mismatch")
    if payload.get("table_size") != table_path.stat().st_size:
        raise ValueError("static semantic table size does not match its catalog")
    if payload.get("card_vocab_hash") != card_vocabulary.vocabulary_hash:
        raise ValueError("static semantic catalog card vocabulary hash mismatch")
    if payload.get("card_vocab_size") != card_vocabulary.capacity:
        raise ValueError("static semantic catalog card vocabulary capacity mismatch")
    if payload.get("card_vocab_card_count") != card_vocabulary.card_count:
        raise ValueError("static semantic catalog card count mismatch")
    if storage_version != _table_storage_version(payload.get("requirement_to_index")):
        raise ValueError("static semantic requirement vocabulary and table format disagree")
    semantic_card_slots = _deserialize_card_slots(
        payload.get("semantic_card_slots")
    )
    runtime_effect_bindings = _deserialize_runtime_bindings(
        payload.get("runtime_effect_bindings")
    )
    if payload.get("public_hint_binding_format") != PUBLIC_HINT_BINDING_FORMAT_VERSION:
        raise ValueError("static semantic public hint catalog needs recompilation")
    hints = deserialize_public_hint_catalog(payload.get("public_hint_bindings"))
    return payload, semantic_card_slots, runtime_effect_bindings, hints


def _validate_static_npz_container(table_path, card_vocabulary, requirement_dtype):
    """限制 NPZ 内层成员与展开体积，拒绝嵌套压缩炸弹和额外载荷"""
    expected_names = {f"{name}.npy" for name in _COMPILED_ARRAY_NAMES}
    with zipfile.ZipFile(table_path, "r") as archive:
        members = archive.infolist()
        actual_names = {item.filename for item in members}
        if len(members) != len(expected_names) or actual_names != expected_names:
            raise ValueError("static semantic NPZ members are invalid")
        if any(
            item.is_dir()
            or "/" in item.filename
            or "\\" in item.filename
            or item.compress_type != zipfile.ZIP_STORED
            or item.flag_bits & 0x1
            for item in members
        ):
            raise ValueError("static semantic NPZ member encoding is unsafe")
        max_payload_bytes = (
            64 * 1024
            + card_vocabulary.capacity
            * SEMANTIC_EFFECT_SLOTS
            * (
                SEMANTIC_CATEGORY_SLOTS * np.dtype(np.int16).itemsize
                + SEMANTIC_REQUIREMENT_SLOTS * requirement_dtype.itemsize
                + SEMANTIC_RELATION_SLOTS
                * (
                    np.dtype(np.int16).itemsize * 2
                    + np.dtype(np.float16).itemsize
                    + np.dtype(np.int32).itemsize * 2
                )
                + np.dtype(np.int32).itemsize
                + np.dtype(np.bool_).itemsize
            )
            + (card_vocabulary.capacity * SEMANTIC_EFFECT_SLOTS + 1)
            * 512
            * np.dtype(np.float32).itemsize
        )
        if sum(item.file_size for item in members) > max_payload_bytes:
            raise ValueError("static semantic NPZ expanded size exceeds protocol bounds")


_REGISTERED_CATALOGS = None


def _register_lookup_catalogs(semantic_card_slots, runtime_effect_bindings, public_hint_bindings):
    """登记小型效果槽目录，确保 spawn Worker 与主进程看到同一语义"""
    global _REGISTERED_CATALOGS
    register_public_hint_catalog(public_hint_bindings)
    if (
        _REGISTERED_CATALOGS is not None
        and _REGISTERED_CATALOGS[0] is semantic_card_slots
        and _REGISTERED_CATALOGS[1] is runtime_effect_bindings
    ):
        return
    from effect_slot_binding import register_runtime_effect_binding_catalog
    from protocol_v3_audit import register_compiled_semantic_audit_catalog

    register_runtime_effect_binding_catalog(runtime_effect_bindings)
    register_compiled_semantic_audit_catalog(
        semantic_card_slots,
        runtime_effect_bindings,
    )
    _REGISTERED_CATALOGS = (semantic_card_slots, runtime_effect_bindings)


class StaticSemanticLookup:
    """保存按卡片 token 对齐的只读静态语义矩阵"""

    def __init__(
        self,
        *,
        card_vocabulary,
        category_to_index,
        requirement_to_index,
        category,
        requirement,
        setcode,
        number,
        reference,
        race,
        attribute,
        code_index,
        effect_mask,
        code_dictionary,
        semantic_card_slots,
        runtime_effect_bindings,
        public_hint_bindings=None,
        code_encoder=None,
        code_policy=None,
    ):
        self.card_vocabulary = card_vocabulary
        self.category_to_index = dict(category_to_index)
        self.requirement_to_index = dict(requirement_to_index)
        self.category = category
        self.requirement = requirement
        self.setcode = setcode
        self.number = number
        self.reference = reference
        self.race = race
        self.attribute = attribute
        self.code_index = code_index
        self.effect_mask = effect_mask
        self.code_dictionary = code_dictionary
        self.semantic_card_slots = semantic_card_slots
        self.runtime_effect_bindings = runtime_effect_bindings
        self.public_hint_bindings = public_hint_bindings or {}
        self.code_encoder = dict(compatible_encoder_identity(code_encoder)) if code_encoder else None
        self.code_policy = dict(code_policy) if code_policy else None
        self.separate_reference_overflow = True
        self._prefix_hashes = {}

    @property
    def table_arrays(self):
        """返回参与模型查表和语义身份计算的固定顺序数组"""
        return (
            self.category,
            self.requirement,
            self.setcode,
            self.number,
            self.reference,
            self.race,
            self.attribute,
            self.code_index,
            self.effect_mask,
        )

    def get_card_semantics(self, card_id):
        """按真实卡密返回旧编码器兼容的八组静态语义视图"""
        token_id = self.card_vocabulary.encode(card_id)
        return (
            self.category[token_id],
            self.requirement[token_id],
            self.setcode[token_id],
            self.number[token_id],
            self.reference[token_id],
            self.race[token_id],
            self.attribute[token_id],
            self.code_index[token_id],
        )

    def prefix_hash(self, card_count=None):
        """计算指定只追加词表前缀实际可见的逻辑语义指纹"""
        if card_count is None:
            card_count = self.card_vocabulary.card_count
        if isinstance(card_count, bool) or not isinstance(card_count, int):
            raise ValueError("semantic lookup card count must be an integer")
        if not 0 <= card_count <= self.card_vocabulary.card_count:
            raise ValueError("semantic lookup card count is outside the vocabulary")
        cached = self._prefix_hashes.get(card_count)
        if cached is not None:
            return cached
        identity = self._calculate_hash(card_count)
        self._prefix_hashes[card_count] = identity
        return identity

    def _calculate_hash(self, card_count, *, legacy_relations=None, legacy_numbers=None):
        """旧表只用于核对已登记的向量来源，旧身份不进入运行时前缀缓存"""
        prefix_vocabulary = self.card_vocabulary.prefix(card_count)
        token_limit = FIRST_CARD_TOKEN_ID + card_count
        used_categories = set(
            int(value)
            for value in np.unique(self.category[:token_limit])
            if int(value) > 0
        )
        used_requirements = set(
            int(value)
            for value in np.unique(self.requirement[:token_limit])
            if int(value) >= 0
        )
        category_labels = {
            label: index
            for label, index in self.category_to_index.items()
            if index in used_categories
        }
        requirement_labels = {
            label: index
            for label, index in self.requirement_to_index.items()
            if index in used_requirements
        }
        header = {
            "format_version": STATIC_SEMANTIC_LOOKUP_FORMAT_VERSION,
            "card_feature_encoding": CARD_FEATURE_ENCODING,
            "card_count": card_count,
            "card_mapping": prefix_vocabulary.cards,
            "category_labels": category_labels,
            "requirement_labels": requirement_labels,
            "effect_slots": SEMANTIC_EFFECT_SLOTS,
            "code_dimension": int(self.code_dictionary.shape[1]),
            "public_hint_binding_format": PUBLIC_HINT_BINDING_FORMAT_VERSION,
            "public_hint_bindings": serialize_public_hint_catalog({
                desc: record for desc, record in self.public_hint_bindings.items()
                if record[0] in prefix_vocabulary.cards
            }),
        }
        arrays = list(self.table_arrays[:-2])
        # 仅按当前前缀实际使用的编号确定逻辑字节。新卡用到高位时，旧前缀仍逐位一致。
        if max(used_requirements, default=-1) < LEGACY_SEMANTIC_REQUIREMENT_CAPACITY:
            arrays[1] = self.requirement[:token_limit].astype(np.int8, copy=False)
        if legacy_numbers is not None:
            arrays[3] = legacy_numbers
        if legacy_relations is not None:
            del header["card_feature_encoding"]
            setcode, race, attribute = legacy_relations
            arrays = (self.category, arrays[1], setcode, arrays[3],
                      self.reference, race, attribute)
        digest = hashlib.sha256(
            json.dumps(
                header,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        for array in arrays:
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(_canonical_array_bytes(array[:token_limit]))
        digest.update(_canonical_array_bytes(self.effect_mask[:token_limit]))

        # code_index 的物理行号可在增量生成时变化；身份按实际槽位向量计算。
        for start in range(0, token_limit, 64):
            indices = self.code_index[start : min(start + 64, token_limit)]
            vectors = self.code_dictionary[indices]
            digest.update(_canonical_array_bytes(vectors))

        return digest.hexdigest()


def _legacy_source_hash(lookup, knowledge_base, known_bases):
    """无向量元数据时复算旧版完整指纹，只允许从已登记的相同来源恢复编码器合同"""
    # 旧规则漏掉了正式拼写和全集，必须从原始常量区分当时是否实际写入
    legacy_races = {k: v % 30 for k, v in RACE_MAP.items()
                    if k not in ("RACE_DIVINE", "RACE_CYBERS", "RACE_ALL")}
    legacy_attrs = {k: v % 10 for k, v in ATTR_MAP.items()
                    if k not in ("ATTRIBUTE_DIVINE", "ATTRIBUTE_ALL")}
    race = np.zeros_like(lookup.race)
    attr = np.zeros_like(lookup.attribute)
    numbers = np.zeros_like(lookup.number)
    for card_id, token_id in lookup.card_vocabulary.cards.items():
        for fallback, effect in enumerate(knowledge_base.get(str(card_id), {}).get("effects", []), 1):
            try:
                slot = int(effect.get("slot", fallback)) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= slot < SEMANTIC_EFFECT_SLOTS:
                requirements = effect.get("requirements", {})
                # 仅为核验旧来源复算当时溢出的引用，绝不写入模型查表
                refs = count = 0
                for raw_number in requirements.get("custom_numbers", []):
                    try:
                        value = float(raw_number)
                    except (TypeError, ValueError):
                        continue
                    if value > 10000 and refs < SEMANTIC_RELATION_SLOTS:
                        refs += 1
                    elif count < SEMANTIC_RELATION_SLOTS:
                        numbers[token_id, slot, count] = value / 4000.0
                        count += 1
                for name, table, ids in (("races", race, legacy_races), ("attributes", attr, legacy_attrs)):
                    for i, label in enumerate(requirements.get(name, [])[:SEMANTIC_RELATION_SLOTS]):
                        table[token_id, slot, i] = ids.get(label, 0)
    size = lookup.card_vocabulary.card_count
    if not np.array_equal(lookup.number, numbers):
        identity = lookup._calculate_hash(size, legacy_numbers=numbers)
        if identity in known_bases:
            return identity
    setcode = (lookup.setcode & 0xFFF).astype(np.int16)
    return lookup._calculate_hash(size, legacy_relations=(setcode, race, attr), legacy_numbers=numbers)


def _build_index_vocabulary(knowledge_base, baseline=None):
    """按现有知识库稳定顺序生成分类与条件的离散编号"""
    category_to_index = dict(baseline['category_to_index']) if baseline else {"<PAD>": 0, "<UNK>": 1}
    requirement_to_index = dict(baseline['requirement_to_index']) if baseline else {}
    for card_data in knowledge_base.values():
        for effect in card_data.get("effects", []):
            for category in effect.get("categories", []):
                if category not in category_to_index:
                    category_to_index[category] = len(category_to_index)
            requirements = effect.get("requirements", {})
            for group in REQUIREMENT_GROUPS:
                for item in requirements.get(group, []):
                    if item not in requirement_to_index:
                        requirement_to_index[item] = len(requirement_to_index)
    if len(category_to_index) > SEMANTIC_CATEGORY_CAPACITY:
        raise ValueError("semantic category vocabulary exceeds network capacity")
    if len(requirement_to_index) > SEMANTIC_REQUIREMENT_CAPACITY:
        raise ValueError("semantic requirement vocabulary exceeds network capacity")
    return category_to_index, requirement_to_index


def _allocate_lookup_arrays(capacity):
    """一次性分配按卡片 token 对齐的紧凑静态语义数组"""
    return {
        "category": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_CATEGORY_SLOTS),
            dtype=np.int16,
        ),
        "requirement": np.full(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_REQUIREMENT_SLOTS),
            -1,
            dtype=np.int16,
        ),
        "setcode": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
            dtype=np.int32,
        ),
        "number": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
            dtype=np.float16,
        ),
        "reference": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
            dtype=np.int32,
        ),
        "race": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
            dtype=np.int16,
        ),
        "attribute": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
            dtype=np.int16,
        ),
        "code_index": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS), dtype=np.int32
        ),
        "effect_mask": np.zeros(
            (capacity, SEMANTIC_EFFECT_SLOTS), dtype=np.bool_
        ),
    }


def _populate_card_semantics(
    arrays,
    token_id,
    card_id,
    card_data,
    *,
    card_vocabulary,
    category_to_index,
    requirement_to_index,
    code_embedding_index,
):
    """把单卡 Lua 效果写入其精确 token 行"""
    semantic_slots = []
    requirement_version = card_data.get("requirement_version", 1)
    if type(requirement_version) is not int or requirement_version not in (1, REQUIREMENT_VERSION):
        raise ValueError(f"unsupported semantic requirement version for card {card_id}")
    for fallback_slot, effect in enumerate(card_data.get("effects", []), start=1):
        try:
            slot = int(effect.get("slot", fallback_slot)) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= slot < SEMANTIC_EFFECT_SLOTS:
            continue
        arrays["effect_mask"][token_id, slot] = True
        semantic_slots.append(slot)

        for index, category in enumerate(
            effect.get("categories", [])[:SEMANTIC_CATEGORY_SLOTS]
        ):
            arrays["category"][token_id, slot, index] = category_to_index.get(
                category, 1
            )

        requirements = effect.get("requirements", {})
        requirement_slot = 0
        for group in REQUIREMENT_GROUPS:
            for item in requirements.get(group, []):
                requirement_index = requirement_to_index.get(item)
                if (
                    requirement_index is not None
                    and requirement_index < SEMANTIC_REQUIREMENT_CAPACITY
                    and requirement_slot < SEMANTIC_REQUIREMENT_SLOTS
                ):
                    arrays["requirement"][
                        token_id, slot, requirement_slot
                    ] = requirement_index
                    requirement_slot += 1

        for index, raw_setcode in enumerate(
            requirements.get("setcodes", [])[:SEMANTIC_RELATION_SLOTS]
        ):
            try:
                text = str(raw_setcode).strip()
                value = int(text, 16) if text.lower().startswith("0x") else int(text)
            except (TypeError, ValueError):
                continue
            if not 0 <= value <= SETCODE_MASK:
                raise ValueError(f"Lua setcode 超出 16 位范围，卡号 {card_id}，值 {raw_setcode}")
            arrays["setcode"][token_id, slot, index] = value
        for index, race in enumerate(
            requirements.get("races", [])[:SEMANTIC_RELATION_SLOTS]
        ):
            arrays["race"][token_id, slot, index] = _RACE_IDS.get(race, 0)
        for index, attribute in enumerate(
            requirements.get("attributes", [])[:SEMANTIC_RELATION_SLOTS]
        ):
            arrays["attribute"][token_id, slot, index] = _ATTRIBUTE_IDS.get(attribute, 0)

        if requirement_version == REQUIREMENT_VERSION:
            numbers = requirements.get("numbers")
            references = effect.get("ref_codes")
            if (not isinstance(numbers, list) or not isinstance(references, list)
                    or any(type(n) is not int or not -(2**31) <= n < 2**31 for n in numbers)
                    or any(type(n) is not int or not 0 < n <= 0xffffffff for n in references)):
                raise ValueError(f"invalid typed semantic parameters for card {card_id}, slot {slot + 1}")
            # 零与填充在此通道等价。保留源库原值，查表保持旧量级。
            values = [n for n in numbers if n][:SEMANTIC_RELATION_SLOTS]
            for index, value in enumerate(values):
                arrays["number"][token_id, slot, index] = max(-10000, min(value, 10000)) / 4000.0
            for index, code in enumerate(references[:SEMANTIC_RELATION_SLOTS]):
                arrays["reference"][token_id, slot, index] = card_vocabulary.encode(code)
        else:
            # 旧知识库没有实参用途，只能沿用原来的编译规则以便复现。
            number_slot = 0
            reference_slot = 0
            for raw_number in requirements.get("custom_numbers", []):
                try:
                    value = float(raw_number)
                except (TypeError, ValueError):
                    continue
                if value > 10000:
                    # 参考卡号槽用尽后丢弃额外引用，不能挤占数值槽或放大数值投影
                    if reference_slot < SEMANTIC_RELATION_SLOTS:
                        arrays["reference"][token_id, slot, reference_slot] = card_vocabulary.encode(int(value))
                        reference_slot += 1
                    continue
                if number_slot < SEMANTIC_RELATION_SLOTS:
                    arrays["number"][token_id, slot, number_slot] = value / 4000.0
                    number_slot += 1

        code_key = f"{card_id}_{slot}"
        code_row = code_embedding_index.get(code_key)
        if code_row is None:
            raise ValueError(f"missing code semantic row for {code_key}")
        arrays["code_index"][token_id, slot] = int(code_row) + 1
    return tuple(sorted(set(semantic_slots)))


def build_static_semantic_lookup(
    directory=".",
    *,
    card_vocabulary=None,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
):
    """校验完整语义资产并编译为网络可直接注册的稠密查表"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    root = Path(directory).resolve()
    validated = validate_semantic_bundle(
        root,
        knowledge_base_filename=knowledge_base_filename,
    )
    knowledge_base = validated["knowledge_base"]
    registry = read_semantic_compatibility_registry(root)
    category_to_index, requirement_to_index = _build_index_vocabulary(knowledge_base, baseline=registry)
    arrays = _allocate_lookup_arrays(vocabulary.capacity)
    semantic_card_slots = {}
    for card_id, token_id in vocabulary.cards.items():
        card_data = knowledge_base.get(str(card_id))
        if card_data is None:
            continue
        semantic_card_slots[card_id] = _populate_card_semantics(
            arrays,
            token_id,
            card_id,
            card_data,
            card_vocabulary=vocabulary,
            category_to_index=category_to_index,
            requirement_to_index=requirement_to_index,
            code_embedding_index=validated["index"],
        )

    code_embeddings = np.load(
        validated["embedding_path"], allow_pickle=False
    ).astype(np.float32, copy=False)
    code_dictionary = np.zeros(
        (code_embeddings.shape[0] + 1, code_embeddings.shape[1]),
        dtype=np.float32,
    )
    code_dictionary[1:] = code_embeddings
    lookup = StaticSemanticLookup(
        card_vocabulary=vocabulary,
        category_to_index=category_to_index,
        requirement_to_index=requirement_to_index,
        category=arrays["category"],
        requirement=arrays["requirement"],
        setcode=arrays["setcode"],
        number=arrays["number"],
        reference=arrays["reference"],
        race=arrays["race"],
        attribute=arrays["attribute"],
        code_index=arrays["code_index"],
        effect_mask=arrays["effect_mask"],
        code_dictionary=code_dictionary,
        semantic_card_slots=semantic_card_slots,
        runtime_effect_bindings=build_runtime_effect_binding_catalog(
            knowledge_base
        ),
        public_hint_bindings=build_public_hint_catalog(knowledge_base),
        code_encoder=validated['metadata']['encoder'] if validated['metadata'] else None,
        code_policy=validated['metadata']['policy'] if validated['metadata'] else None,
    )
    if not lookup.code_encoder and registry and registry['bases']:
        descriptor = registry['bases'].get(lookup.prefix_hash())
        if descriptor is None and any(
            item.get('card_vocab_hash') == vocabulary.vocabulary_hash
            for item in registry['bases'].values()
        ):
            descriptor = registry['bases'].get(_legacy_source_hash(lookup, knowledge_base, registry['bases']))
        if descriptor and descriptor.get('card_vocab_hash') == vocabulary.vocabulary_hash:
            lookup.code_encoder = compatible_encoder_identity(descriptor.get('encoder'))
            lookup.code_policy = descriptor.get('policy')
    return lookup


_COMPILED_ARRAY_NAMES = (
    "category",
    "requirement",
    "setcode",
    "number",
    "reference",
    "race",
    "attribute",
    "code_index",
    "effect_mask",
    "code_dictionary",
)


def _lookup_array_mapping(lookup):
    """返回写入独立数值资产的固定数组集合"""
    return {
        "category": lookup.category,
        "requirement": lookup.requirement,
        "setcode": lookup.setcode,
        "number": lookup.number,
        "reference": lookup.reference,
        "race": lookup.race,
        "attribute": lookup.attribute,
        "code_index": lookup.code_index,
        "effect_mask": lookup.effect_mask,
        "code_dictionary": lookup.code_dictionary,
    }


def write_static_semantic_assets(
    source_directory=".",
    *,
    output_directory=None,
    card_vocabulary=None,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
    lookup=None,
):
    """把已编译语义表原子写成安全 NPZ 与轻量运行目录"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    source_root = Path(source_directory).resolve()
    output_root = Path(output_directory or source_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    compiled = lookup or build_static_semantic_lookup(
        source_root,
        card_vocabulary=vocabulary,
        knowledge_base_filename=knowledge_base_filename,
    )
    if compiled.card_vocabulary.vocabulary_hash != vocabulary.vocabulary_hash:
        raise ValueError("compiled semantic lookup vocabulary mismatch")
    storage_version = _table_storage_version(compiled.requirement_to_index)
    _validate_requirement_values(compiled.requirement, compiled.requirement_to_index)
    arrays = _lookup_array_mapping(compiled)
    arrays["requirement"] = compiled.requirement.astype(
        _REQUIREMENT_DISK_DTYPES[storage_version], copy=False
    )

    # 独立打包目录同样保留历史基座，先检查编号冲突再写入数值表
    registry = read_semantic_compatibility_registry(output_root)
    if output_root != source_root:
        registry = merge_semantic_compatibility_registries(
            registry, read_semantic_compatibility_registry(source_root)
        )
    registry = merge_semantic_compatibility_registries(registry, _lookup_compatibility_registry(compiled))

    _remember_templates(registry, source_root)
    table_path, catalog_path = _compiled_asset_paths(output_root)
    temporary_table = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{table_path.name}.",
            suffix=".compile.tmp",
            dir=output_root,
            delete=False,
        ) as stream:
            temporary_table = Path(stream.name)
            np.savez(stream, **arrays)
        os.replace(temporary_table, table_path)
        temporary_table = None
    finally:
        if temporary_table is not None and temporary_table.exists():
            temporary_table.unlink()

    source_records = {}
    from code_semantic_provenance import CODE_EMBEDDINGS_META_FILENAME
    source_names = [
        knowledge_base_filename,
        CODE_EMBEDDINGS_FILENAME,
        CODE_EMBEDDINGS_INDEX_FILENAME,
    ]
    if (source_root / CODE_EMBEDDINGS_META_FILENAME).is_file():
        source_names.append(CODE_EMBEDDINGS_META_FILENAME)
    for filename in source_names:
        source_path = source_root / filename
        stat = source_path.stat()
        source_records[filename] = {
            "size": stat.st_size,
            "sha256": _sha256_file(source_path),
        }
    catalog = {
        "format_version": storage_version,
        "card_feature_encoding": CARD_FEATURE_ENCODING,
        "separate_reference_overflow": compiled.separate_reference_overflow,
        "table_file": STATIC_SEMANTIC_TABLE_FILENAME,
        "table_size": table_path.stat().st_size,
        "table_sha256": _sha256_file(table_path),
        "card_vocab_hash": vocabulary.vocabulary_hash,
        "card_vocab_size": vocabulary.capacity,
        "card_vocab_card_count": vocabulary.card_count,
        "semantic_lookup_hash": compiled.prefix_hash(),
        "semantic_lookup_card_count": vocabulary.card_count,
        "category_to_index": compiled.category_to_index,
        "requirement_to_index": compiled.requirement_to_index,
        "arrays": {
            name: {
                "dtype": array.dtype.str,
                "shape": list(array.shape),
            }
            for name, array in arrays.items()
        },
        "semantic_card_slots": {
            str(card_code): list(slots)
            for card_code, slots in sorted(compiled.semantic_card_slots.items())
        },
        "runtime_effect_bindings": _serialize_runtime_bindings(
            compiled.runtime_effect_bindings
        ),
        "source_files": source_records,
        "public_hint_binding_format": PUBLIC_HINT_BINDING_FORMAT_VERSION,
        "public_hint_bindings": serialize_public_hint_catalog(compiled.public_hint_bindings),
        "code_encoder_contract": {'encoder': compiled.code_encoder, 'policy': compiled.code_policy},
    }
    temporary_catalog = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{catalog_path.name}.",
            suffix=".compile.tmp",
            dir=output_root,
            delete=False,
        ) as stream:
            temporary_catalog = Path(stream.name)
            json.dump(catalog, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
        os.replace(temporary_catalog, catalog_path)
        temporary_catalog = None
    finally:
        if temporary_catalog is not None and temporary_catalog.exists():
            temporary_catalog.unlink()
    existing = read_semantic_compatibility_registry(output_root)
    registry = merge_semantic_compatibility_registries(existing, registry)
    if existing != registry:
        from semantic_assets import _write_json_atomically
        _write_json_atomically(registry, output_root / SEMANTIC_COMPATIBILITY_FILENAME)
    return compiled, {
        STATIC_SEMANTIC_TABLE_FILENAME: table_path,
        STATIC_SEMANTIC_CATALOG_FILENAME: catalog_path,
    }


def load_static_semantic_assets(
    directory=".",
    *,
    card_vocabulary=None,
    verify_source_files=False,
    verify_logical_hash=False,
):
    """从独立资产恢复模型查表，并验证数值表、词表和逻辑语义身份"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    root = Path(directory).resolve()
    table_path, _ = _compiled_asset_paths(root)
    catalog, semantic_card_slots, runtime_effect_bindings, public_hint_bindings = _read_compiled_catalog(
        root,
        vocabulary,
    )
    if catalog.get("table_sha256") != _sha256_file(table_path):
        raise ValueError("static semantic table hash does not match its catalog")
    if verify_source_files:
        from code_semantic_provenance import CODE_EMBEDDINGS_META_FILENAME
        source_records = catalog.get("source_files")
        if not isinstance(source_records, dict):
            raise ValueError("static semantic source records are missing")
        source_names = set(source_records)
        if (
            len(source_names - {CODE_EMBEDDINGS_META_FILENAME}) != 3
            or CODE_EMBEDDINGS_FILENAME not in source_names
            or CODE_EMBEDDINGS_INDEX_FILENAME not in source_names
            or any(
                not isinstance(filename, str)
                or filename != Path(filename).name
                or filename in {"", ".", ".."}
                for filename in source_names
            )
        ):
            raise ValueError("static semantic source filename set is invalid")
        for filename, record in source_records.items():
            source_path = root / filename
            if source_path.is_symlink() or not source_path.is_file():
                raise FileNotFoundError(
                    f"static semantic source is missing: {filename}"
                )
            if (
                not isinstance(record, dict)
                or record.get("size") != source_path.stat().st_size
                or record.get("sha256") != _sha256_file(source_path)
            ):
                raise ValueError(
                    "semantic_lookup_hash source mismatch with compiled asset: "
                    f"{filename}"
                )

    expected_arrays = catalog.get("arrays")
    if not isinstance(expected_arrays, dict):
        raise ValueError("static semantic array manifest is missing")
    requirement_dtype = _REQUIREMENT_DISK_DTYPES[catalog["format_version"]]
    _validate_static_npz_container(table_path, vocabulary, requirement_dtype)
    with np.load(table_path, allow_pickle=False) as archive:
        if set(archive.files) != set(_COMPILED_ARRAY_NAMES):
            raise ValueError("static semantic table contains unexpected arrays")
        arrays = {}
        for name in _COMPILED_ARRAY_NAMES:
            array = np.asarray(archive[name])
            record = expected_arrays.get(name)
            if not isinstance(record, dict):
                raise ValueError(f"static semantic array record is missing: {name}")
            if record.get("dtype") != array.dtype.str or record.get("shape") != list(
                array.shape
            ):
                raise ValueError(f"static semantic array shape mismatch: {name}")
            if array.dtype.hasobject:
                raise ValueError(f"static semantic object array is not allowed: {name}")
            arrays[name] = np.array(array, copy=True)

    capacity = vocabulary.capacity
    expected_shapes = {
        "category": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_CATEGORY_SLOTS),
        "requirement": (
            capacity,
            SEMANTIC_EFFECT_SLOTS,
            SEMANTIC_REQUIREMENT_SLOTS,
        ),
        "setcode": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
        "number": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
        "reference": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
        "race": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
        "attribute": (capacity, SEMANTIC_EFFECT_SLOTS, SEMANTIC_RELATION_SLOTS),
        "code_index": (capacity, SEMANTIC_EFFECT_SLOTS),
        "effect_mask": (capacity, SEMANTIC_EFFECT_SLOTS),
    }
    expected_dtypes = {
        "category": np.dtype(np.int16),
        "requirement": requirement_dtype,
        "setcode": np.dtype(np.int32),
        "number": np.dtype(np.float16),
        "reference": np.dtype(np.int32),
        "race": np.dtype(np.int16),
        "attribute": np.dtype(np.int16),
        "code_index": np.dtype(np.int32),
        "effect_mask": np.dtype(np.bool_),
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape or arrays[name].dtype != expected_dtypes[name]:
            raise ValueError(f"static semantic array contract mismatch: {name}")
    code_dictionary = arrays["code_dictionary"]
    if (
        code_dictionary.ndim != 2
        or code_dictionary.dtype != np.float32
        or not 1 <= code_dictionary.shape[1] <= 512
        or code_dictionary.shape[0]
        > capacity * SEMANTIC_EFFECT_SLOTS + 1
    ):
        raise ValueError("static semantic code dictionary is invalid")
    if arrays["code_index"].size and (
        arrays["code_index"].min() < 0
        or arrays["code_index"].max() >= code_dictionary.shape[0]
    ):
        raise ValueError("static semantic code index exceeds its dictionary")

    category_to_index = catalog.get("category_to_index")
    requirement_to_index = catalog.get("requirement_to_index")
    _validate_semantic_labels(category_to_index, category=True, allow_gaps=True)
    _validate_requirement_values(arrays["requirement"], requirement_to_index)
    arrays["requirement"] = arrays["requirement"].astype(np.int16, copy=False)
    bounded_arrays = (
        (arrays["category"], 0, SEMANTIC_CATEGORY_CAPACITY, "category"),
        (arrays["setcode"], 0, SETCODE_MASK + 1, "setcode"),
        (arrays["reference"], 0, capacity, "reference"),
        (arrays["race"], 0, RACE_ALL_ID + 1, "race"),
        (arrays["attribute"], 0, ATTRIBUTE_ALL_ID + 1, "attribute"),
    )
    for array, lower_bound, upper_bound, label in bounded_arrays:
        if array.size and (
            array.min() < lower_bound or array.max() >= upper_bound
        ):
            raise ValueError(f"static semantic {label} values are outside bounds")
    if not np.isfinite(arrays["number"]).all() or not np.isfinite(
        code_dictionary
    ).all():
        raise ValueError("static semantic floating-point values must be finite")
    contract = catalog.get('code_encoder_contract') or {}
    if not isinstance(contract, dict) or any(
            value is not None and not isinstance(value, dict) for value in (
                contract.get('encoder'), contract.get('policy'))):
        raise ValueError('invalid static semantic encoder contract')
    if not contract.get('encoder'):
        from code_semantic_provenance import CODE_EMBEDDINGS_META_FILENAME
        metadata_path = root / CODE_EMBEDDINGS_META_FILENAME
        record = catalog.get('source_files', {}).get(CODE_EMBEDDINGS_META_FILENAME)
        if record and metadata_path.is_file() and _sha256_file(metadata_path) == record.get('sha256'):
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            contract = {'encoder': metadata.get('encoder'), 'policy': metadata.get('policy')}
    if not contract.get('encoder'):
        registry = read_semantic_compatibility_registry(root)
        descriptor = registry['bases'].get(catalog.get('semantic_lookup_hash')) if registry else None
        if descriptor:
            contract = {'encoder': descriptor.get('encoder'), 'policy': descriptor.get('policy')}
    lookup = StaticSemanticLookup(
        card_vocabulary=vocabulary,
        category_to_index=category_to_index,
        requirement_to_index=requirement_to_index,
        category=arrays["category"],
        requirement=arrays["requirement"],
        setcode=arrays["setcode"],
        number=arrays["number"],
        reference=arrays["reference"],
        race=arrays["race"],
        attribute=arrays["attribute"],
        code_index=arrays["code_index"],
        effect_mask=arrays["effect_mask"],
        code_dictionary=code_dictionary,
        semantic_card_slots=semantic_card_slots,
        runtime_effect_bindings=runtime_effect_bindings,
        public_hint_bindings=public_hint_bindings,
        code_encoder=contract.get('encoder'),
        code_policy=contract.get('policy'),
    )
    if catalog.get("semantic_lookup_card_count") != vocabulary.card_count:
        raise ValueError("static semantic lookup card count mismatch")
    logical_hash = catalog.get("semantic_lookup_hash")
    if (
        not isinstance(logical_hash, str)
        or len(logical_hash) != 64
        or any(char not in "0123456789abcdef" for char in logical_hash)
    ):
        raise ValueError("static semantic logical hash is invalid")
    if verify_logical_hash:
        if logical_hash != lookup.prefix_hash():
            raise ValueError("static semantic logical hash does not match its table")
    else:
        # 表文件摘要已验证，正常启动直接复用编译时逻辑身份，避免重复扫描向量
        lookup._prefix_hashes[vocabulary.card_count] = logical_hash
    _register_lookup_catalogs(semantic_card_slots, runtime_effect_bindings, public_hint_bindings)
    lookup.separate_reference_overflow = catalog.get('separate_reference_overflow') is True
    return lookup


def ensure_static_semantic_assets(
    directory=".",
    *,
    card_vocabulary=None,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
):
    """优先加载预编译资产；缺失时从完整源语义组一次性生成"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    root = Path(directory).resolve()
    source_paths = (
        root / knowledge_base_filename,
        root / CODE_EMBEDDINGS_FILENAME,
        root / CODE_EMBEDDINGS_INDEX_FILENAME,
    )
    has_complete_sources = all(
        path.is_file() and not path.is_symlink() for path in source_paths
    )
    try:
        cached = load_static_semantic_assets(
            root,
            card_vocabulary=vocabulary,
            verify_source_files=has_complete_sources,
        )
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
    ):
        if not has_complete_sources:
            raise
    else:
        if not has_complete_sources or cached.separate_reference_overflow:
            return cached
        # 老部署包仍可按原表读取。完整源组在首次使用时保存旧身份并重编
        remember_semantic_compatibility(root, cached)
    lookup = build_static_semantic_lookup(
        root,
        card_vocabulary=vocabulary,
        knowledge_base_filename=knowledge_base_filename,
    )
    write_static_semantic_assets(
        root,
        card_vocabulary=vocabulary,
        knowledge_base_filename=knowledge_base_filename,
        lookup=lookup,
    )
    _register_lookup_catalogs(
        lookup.semantic_card_slots,
        lookup.runtime_effect_bindings,
        lookup.public_hint_bindings,
    )
    return lookup


_RUNTIME_CATALOG_CACHE = {}


def register_static_semantic_runtime_catalog(
    directory=".",
    *,
    card_vocabulary=None,
):
    """仅加载约 0.55 MiB 的效果槽目录，供无模型 Worker 保留 V4 观测"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    root = Path(directory).resolve()
    table_path, catalog_path = _compiled_asset_paths(root)
    if not table_path.is_file() or not catalog_path.is_file():
        ensure_static_semantic_assets(root, card_vocabulary=vocabulary)
    cache_key = (
        str(root),
        vocabulary.vocabulary_hash,
        _file_signature(table_path),
        _file_signature(catalog_path),
    )
    cached = _RUNTIME_CATALOG_CACHE.get(cache_key)
    if cached is None:
        try:
            _, card_slots, runtime_bindings, hint_bindings = _read_compiled_catalog(
                root,
                vocabulary,
            )
        except (
            FileNotFoundError,
            OSError,
            ValueError,
            json.JSONDecodeError,
            zipfile.BadZipFile,
        ):
            ensure_static_semantic_assets(root, card_vocabulary=vocabulary)
            _, card_slots, runtime_bindings, hint_bindings = _read_compiled_catalog(
                root,
                vocabulary,
            )
        _RUNTIME_CATALOG_CACHE.clear()
        cached = (card_slots, runtime_bindings, hint_bindings)
        _RUNTIME_CATALOG_CACHE[cache_key] = cached
    _register_lookup_catalogs(*cached)
    return {
        "semantic_card_count": len(cached[0]),
        "runtime_effect_binding_count": len(cached[1]),
    }


_LOOKUP_CACHE = {}
_LOOKUP_CACHE_LOCK = threading.Lock()


def get_static_semantic_lookup(
    directory=".",
    *,
    card_vocabulary=None,
    knowledge_base_filename=KNOWLEDGE_BASE_FILENAME,
):
    """按资产签名复用模型侧查表，并在文件更新后自动重建"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    root = Path(directory).resolve()
    asset_paths = tuple(root / filename for filename in STATIC_SEMANTIC_ASSET_FILENAMES)
    if not all(path.is_file() for path in asset_paths):
        ensure_static_semantic_assets(
            root,
            card_vocabulary=vocabulary,
            knowledge_base_filename=knowledge_base_filename,
        )
    cache_key = (
        str(root),
        knowledge_base_filename,
        vocabulary.vocabulary_hash,
        tuple(_file_signature(path) for path in asset_paths),
        _file_signature(root / SEMANTIC_COMPATIBILITY_FILENAME) if (root / SEMANTIC_COMPATIBILITY_FILENAME).is_file() else None,
    )
    with _LOOKUP_CACHE_LOCK:
        lookup = _LOOKUP_CACHE.get(cache_key)
        if lookup is None:
            lookup = ensure_static_semantic_assets(
                root,
                card_vocabulary=vocabulary,
                knowledge_base_filename=knowledge_base_filename,
            )
            _LOOKUP_CACHE.clear()
            _LOOKUP_CACHE[cache_key] = lookup
        _register_lookup_catalogs(
            lookup.semantic_card_slots,
            lookup.runtime_effect_bindings,
            lookup.public_hint_bindings,
        )
        return lookup


def clear_static_semantic_lookup_cache():
    """清除进程内查表，供资产更新流程和隔离测试显式调用"""
    global _REGISTERED_CATALOGS
    with _LOOKUP_CACHE_LOCK:
        _LOOKUP_CACHE.clear()
    _RUNTIME_CATALOG_CACHE.clear()
    _REGISTERED_CATALOGS = None
