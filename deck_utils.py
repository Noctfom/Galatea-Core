'''
Deck 相关的工具函数 (增强版)
'''
import random
import os
import json
import time
import math
import sqlite3
from contextlib import closing
from functools import lru_cache
import tempfile
import threading
from pathlib import Path
from dataclasses import dataclass
from card_reader import card_db
from card_vocab import get_default_card_vocabulary
from deck_protocol import DeckSpec

_last_io_check = {'global': 0, 'virtual': 0}
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CDB_PATH = os.path.join(PROJECT_ROOT, "cards.cdb")
DEFAULT_CARD_VOCAB_PATH = os.path.join(PROJECT_ROOT, "card_vocab.json")
DEFAULT_SCRIPT_DIR = os.path.join(PROJECT_ROOT, "script")

class Deck:
    def __init__(self, name="Unknown"):
        self.name = name # [新增] 记录卡组名
        self.main = []
        self.extra = [] 
        self.side = []
        self.invalid_codes = []
        self.invalid_side_codes = []
        self.missing_script_codes = []
        self.missing_side_script_codes = []

    def to_spec(self, source=""):
        """转换为包含 Side Deck 的稳定外部卡组协议对象。"""
        return DeckSpec(
            main=tuple(self.main),
            extra=tuple(self.extra),
            side=tuple(self.side),
            name=self.name,
            source=source,
        )

    def duel_profile(self):
        """派生不含 Side Deck 的当前单局模型画像。"""
        return self.to_spec().duel_profile()


class DeckCompatibilityError(ValueError):
    """表示卡组包含当前 CDB/权威词表尚未支持的卡"""


ARENA_SOURCE_WEIGHTED = "weighted"
ARENA_SOURCE_PHYSICAL = "physical"
ARENA_SOURCE_VIRTUAL = "virtual"
ARENA_SOURCE_DECK = "deck"
ARENA_SOURCE_SAME_RANGE = "same_range"
ARENA_SOURCE_SAME_DECK = "same_deck"


@dataclass(frozen=True)
class ArenaDeckSource:
    """描述竞技场一侧的卡组选择方式"""

    kind: str
    value: str = ""


@dataclass
class ArenaDeckPick:
    """保存一次已解析的卡组、所属区间与安全文件位置"""

    range_kind: str
    range_name: str
    pool_name: str
    deck_name: str
    deck: Deck
    deck_path: str


@dataclass
class ArenaDeckPair:
    """保存逻辑 P0/P1 的完整卡组抽取结果"""

    p0: ArenaDeckPick
    p1: ArenaDeckPick

def list_decks(deck_dir):
    """获取目录下所有卡组的名字列表 (不含.ydk后缀)"""
    if not os.path.exists(deck_dir):
        return []
    return [f[:-4] for f in os.listdir(deck_dir) if f.endswith('.ydk')]


def _list_arena_decks(deck_dir):
    """仅为竞技场列出普通卡组文件，并排除目录和符号链接"""
    if not os.path.isdir(deck_dir):
        return []
    decks = []
    with os.scandir(deck_dir) as entries:
        for entry in entries:
            if (
                entry.name.endswith('.ydk')
                and entry.is_file(follow_symlinks=False)
            ):
                decks.append(entry.name[:-4])
    return decks


def _read_json_object(filepath):
    """读取卡组调度 JSON，异常内容按空对象处理"""
    try:
        with open(filepath, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _safe_weight(value):
    """把外部权重限制为有限非负浮点数"""
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return 0.0
    return weight if math.isfinite(weight) and weight > 0.0 else 0.0


_POOL_CONFIG_KEYS = ("virtual_pools", "global_weights")
_pool_preset_lock = threading.RLock()


def validate_deck_pool_preset(payload):
    """核对采集实际读取的两张配置表，允许保留尚未安装的卡池名称"""
    if not isinstance(payload, dict) or set(payload) != set(_POOL_CONFIG_KEYS):
        raise ValueError("卡池预设需要 global_weights 和 virtual_pools 两张表")

    def pool_name(name):
        if not isinstance(name, str) or not name.strip() or "\x00" in name:
            raise ValueError("卡池名称必须为非空文本")
        return name

    def weights(table):
        if not isinstance(table, dict):
            raise ValueError("卡池权重必须为名称和数值组成的表")
        result = {}
        for name, value in table.items():
            if type(value) not in (int, float) or not 0 <= value <= 10:
                raise ValueError(f"卡池 {name} 的权重必须在 0 到 10 之间")
            result[pool_name(name)] = float(value)
        return result

    recipes = payload["virtual_pools"]
    if not isinstance(recipes, dict):
        raise ValueError("虚拟卡池配方必须为名称和配方组成的表")
    return {"virtual_pools": {pool_name(name): weights(table) for name, table in recipes.items()},
            "global_weights": weights(payload["global_weights"])}


def _read_pool_config_files(deck_root):
    files = {}
    for key in _POOL_CONFIG_KEYS:
        path = Path(deck_root) / f"{key}.json"
        if path.is_symlink():
            raise ValueError(f"卡池配置不能指向符号链接：{path.name}")
        try:
            files[key] = path.read_bytes()
        except FileNotFoundError:
            files[key] = None
    return files


def export_deck_pool_preset(deck_root):
    """导出已保存的全局权重与虚拟池配方"""
    with _pool_preset_lock:
        files = _read_pool_config_files(deck_root)
        return validate_deck_pool_preset({
            key: json.loads(data.decode("utf-8-sig")) if data is not None else {}
            for key, data in files.items()})


def _replace_pool_config(path, data):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def apply_deck_pool_preset(deck_root, payload):
    """应用完整配置快照，写入失败时恢复已经替换的文件"""
    config = validate_deck_pool_preset(payload)
    root = Path(deck_root)
    root.mkdir(parents=True, exist_ok=True)
    with _pool_preset_lock:
        original = _read_pool_config_files(root)
        changed = {}
        try:
            for key in _POOL_CONFIG_KEYS:
                data = (json.dumps(config[key], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                if original[key] == data:
                    continue
                target = root / f"{key}.json"
                _replace_pool_config(target, data)
                changed[key] = data
        except OSError:
            for key, data in reversed(changed.items()):
                target = root / f"{key}.json"
                if target.read_bytes() == data:
                    if original[key] is None:
                        target.unlink()
                    else:
                        _replace_pool_config(target, original[key])
            raise


def discover_arena_deck_catalog(ydk_dir="./decks"):
    """扫描竞技场可选的物理池、虚拟池和单卡组标识"""
    root = os.path.realpath(ydk_dir)
    physical_pools = {}
    if not os.path.isdir(root):
        return {
            "root": root,
            "physical_pools": {},
            "virtual_pools": {},
            "global_weights": {},
            "weighted_ranges": [],
        }

    root_decks = sorted(_list_arena_decks(root), key=str.casefold)
    if root_decks:
        physical_pools["."] = root_decks

    subdir_names = []
    with os.scandir(root) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            names = sorted(_list_arena_decks(entry.path), key=str.casefold)
            if names:
                physical_pools[entry.name] = names
                subdir_names.append(entry.name)
    subdir_names.sort(key=str.casefold)

    virtual_payload = _read_json_object(os.path.join(root, "virtual_pools.json"))
    virtual_pools = {}
    for virtual_name, raw_config in virtual_payload.items():
        if not isinstance(virtual_name, str) or not isinstance(raw_config, dict):
            continue
        normalized = {
            pool_name: _safe_weight(raw_config.get(pool_name, 0.0))
            for pool_name in physical_pools
        }
        if any(weight > 0.0 for weight in normalized.values()):
            virtual_pools[virtual_name] = normalized

    global_weights = _read_json_object(os.path.join(root, "global_weights.json"))
    weighted_physical = subdir_names if subdir_names else (
        ["."] if root_decks else []
    )
    weighted_ranges = [
        {"kind": ARENA_SOURCE_PHYSICAL, "name": name}
        for name in weighted_physical
    ]
    weighted_ranges.extend(
        {"kind": ARENA_SOURCE_VIRTUAL, "name": name}
        for name in sorted(virtual_pools, key=str.casefold)
    )
    return {
        "root": root,
        "physical_pools": physical_pools,
        "virtual_pools": virtual_pools,
        "global_weights": global_weights,
        "weighted_ranges": weighted_ranges,
    }


def parse_arena_deck_source(value, *, allow_follow=False):
    """解析 CLI/WebUI 卡组来源，并拒绝未声明的模式"""
    if isinstance(value, ArenaDeckSource):
        source = value
    else:
        raw_value = str(value or ARENA_SOURCE_WEIGHTED).strip()
        kind, separator, detail = raw_value.partition(":")
        source = ArenaDeckSource(kind=kind, value=detail if separator else "")

    allowed = {
        ARENA_SOURCE_WEIGHTED,
        ARENA_SOURCE_PHYSICAL,
        ARENA_SOURCE_VIRTUAL,
        ARENA_SOURCE_DECK,
    }
    if allow_follow:
        allowed.update({ARENA_SOURCE_SAME_RANGE, ARENA_SOURCE_SAME_DECK})
    if source.kind not in allowed:
        raise ValueError(f"不支持的竞技场卡组来源: {source.kind!r}")
    if source.kind in {
        ARENA_SOURCE_PHYSICAL,
        ARENA_SOURCE_VIRTUAL,
        ARENA_SOURCE_DECK,
    } and not source.value:
        raise ValueError(f"竞技场卡组来源 {source.kind!r} 缺少选择值")
    if source.kind in {
        ARENA_SOURCE_WEIGHTED,
        ARENA_SOURCE_SAME_RANGE,
        ARENA_SOURCE_SAME_DECK,
    } and source.value:
        raise ValueError(f"竞技场卡组来源 {source.kind!r} 不接受附加值")
    return source


def format_arena_deck_source(source):
    """把卡组来源转换为稳定的 CLI 字符串"""
    parsed = parse_arena_deck_source(source, allow_follow=True)
    return parsed.kind if not parsed.value else f"{parsed.kind}:{parsed.value}"


def _load_arena_deck_pick(catalog, pool_name, deck_name, range_kind, range_name):
    """从已扫描目录中加载单一卡组，避免把用户字符串直接当路径"""
    available = catalog["physical_pools"].get(pool_name)
    if available is None or deck_name not in available:
        raise ValueError(f"竞技场卡组不存在: {pool_name}/{deck_name}")
    raw_pool_dir = (
        catalog["root"]
        if pool_name == "."
        else os.path.join(catalog["root"], pool_name)
    )
    if pool_name != "." and os.path.islink(raw_pool_dir):
        raise ValueError(f"竞技场物理池不能是符号链接: {pool_name}")
    pool_dir = os.path.realpath(raw_pool_dir)
    catalog_root = os.path.realpath(catalog["root"])
    if os.path.commonpath((catalog_root, pool_dir)) != catalog_root:
        raise ValueError("竞技场物理池路径越过卡组根目录")
    raw_deck_path = os.path.join(pool_dir, f"{deck_name}.ydk")
    if os.path.islink(raw_deck_path):
        raise ValueError(f"竞技场卡组不能是符号链接: {pool_name}/{deck_name}")
    deck_path = os.path.realpath(raw_deck_path)
    if os.path.commonpath((pool_dir, deck_path)) != pool_dir:
        raise ValueError("竞技场卡组路径越过所选物理池")
    if not os.path.isfile(deck_path):
        raise ValueError(f"竞技场卡组文件不可用: {pool_name}/{deck_name}")
    deck = load_deck(pool_dir, deck_name)
    if deck is None:
        raise ValueError(f"竞技场卡组加载失败: {pool_name}/{deck_name}")
    if not is_deck_compatible(deck):
        raise DeckCompatibilityError(
            f"竞技场卡组不可用: {pool_name}/{deck_name}，未支持卡密 {deck.invalid_codes[:8]}，"
            f"缺少脚本 {deck.missing_script_codes[:8]}"
        )
    return ArenaDeckPick(
        range_kind=range_kind,
        range_name=range_name,
        pool_name=pool_name,
        deck_name=deck_name,
        deck=deck,
        deck_path=deck_path,
    )


def _choose_arena_item(items, weights, rng):
    """按权重选择一项；全部为零时恢复均匀随机"""
    if not items:
        raise ValueError("竞技场卡组候选为空")
    safe_weights = [_safe_weight(weight) for weight in weights]
    if sum(safe_weights) <= 0.0:
        safe_weights = [1.0] * len(items)
    return rng.choices(items, weights=safe_weights, k=1)[0]


def _pick_from_physical(catalog, pool_name, rng, range_kind, range_name):
    """从指定物理池随机抽取一副卡组"""
    names = catalog["physical_pools"].get(pool_name)
    if not names:
        raise ValueError(f"竞技场物理池不存在或为空: {pool_name}")
    remaining = list(names)
    while remaining:
        deck_name = rng.choice(remaining)
        remaining.remove(deck_name)
        try:
            return _load_arena_deck_pick(
                catalog,
                pool_name,
                deck_name,
                range_kind,
                range_name,
            )
        except DeckCompatibilityError:
            continue
    raise DeckCompatibilityError(f"竞技场物理池没有可用卡组: {pool_name}")


def _pick_from_virtual(catalog, virtual_name, rng):
    """按虚拟池配方先抽物理池，再抽具体卡组"""
    config = catalog["virtual_pools"].get(virtual_name)
    if not config:
        raise ValueError(f"竞技场虚拟池不存在或无有效权重: {virtual_name}")
    pool_names = list(config)
    pool_name = _choose_arena_item(
        pool_names,
        [config[name] for name in pool_names],
        rng,
    )
    return _pick_from_physical(
        catalog,
        pool_name,
        rng,
        ARENA_SOURCE_VIRTUAL,
        virtual_name,
    )


def select_arena_deck(
    catalog,
    source,
    rng=None,
    *,
    p0_pick=None,
    allow_follow=False,
):
    """按来源选择一副卡组，并为 P1 处理跟随 P0 的两种模式"""
    rng = rng or random
    source = parse_arena_deck_source(source, allow_follow=allow_follow)

    if source.kind == ARENA_SOURCE_SAME_DECK:
        if p0_pick is None:
            raise ValueError("P1 跟随同一卡组时缺少 P0 抽取结果")
        copied_deck = Deck(name=p0_pick.deck.name)
        copied_deck.main = list(p0_pick.deck.main)
        copied_deck.extra = list(p0_pick.deck.extra)
        copied_deck.side = list(p0_pick.deck.side)
        copied_deck.invalid_codes = list(p0_pick.deck.invalid_codes)
        copied_deck.invalid_side_codes = list(p0_pick.deck.invalid_side_codes)
        copied_deck.missing_script_codes = list(p0_pick.deck.missing_script_codes)
        copied_deck.missing_side_script_codes = list(p0_pick.deck.missing_side_script_codes)
        return ArenaDeckPick(
            range_kind=p0_pick.range_kind,
            range_name=p0_pick.range_name,
            pool_name=p0_pick.pool_name,
            deck_name=p0_pick.deck_name,
            deck=copied_deck,
            deck_path=p0_pick.deck_path,
        )

    if source.kind == ARENA_SOURCE_SAME_RANGE:
        if p0_pick is None:
            raise ValueError("P1 跟随同一区间时缺少 P0 抽取结果")
        source = ArenaDeckSource(p0_pick.range_kind, p0_pick.range_name)

    if source.kind == ARENA_SOURCE_WEIGHTED:
        ranges = catalog["weighted_ranges"]
        range_item = _choose_arena_item(
            ranges,
            [
                catalog["global_weights"].get(item["name"], 1.0)
                for item in ranges
            ],
            rng,
        )
        source = ArenaDeckSource(range_item["kind"], range_item["name"])

    if source.kind == ARENA_SOURCE_PHYSICAL:
        return _pick_from_physical(
            catalog,
            source.value,
            rng,
            ARENA_SOURCE_PHYSICAL,
            source.value,
        )
    if source.kind == ARENA_SOURCE_VIRTUAL:
        return _pick_from_virtual(catalog, source.value, rng)
    if source.kind == ARENA_SOURCE_DECK:
        pool_name, separator, deck_name = source.value.partition("/")
        if not separator or not pool_name or not deck_name:
            raise ValueError("单一卡组来源必须使用 deck:<物理池>/<卡组名>")
        return _load_arena_deck_pick(
            catalog,
            pool_name,
            deck_name,
            ARENA_SOURCE_PHYSICAL,
            pool_name,
        )
    raise ValueError(f"竞技场卡组来源无法解析: {source.kind}")


def select_arena_deck_pair(
    ydk_dir="./decks",
    p0_source=ARENA_SOURCE_WEIGHTED,
    p1_source=ARENA_SOURCE_SAME_RANGE,
    rng=None,
    catalog=None,
):
    """为竞技场逻辑 P0/P1 解析一组卡组"""
    rng = rng or random
    catalog = catalog or discover_arena_deck_catalog(ydk_dir)
    p0_pick = select_arena_deck(catalog, p0_source, rng=rng)
    p1_pick = select_arena_deck(
        catalog,
        p1_source,
        rng=rng,
        p0_pick=p0_pick,
        allow_follow=True,
    )
    return ArenaDeckPair(p0=p0_pick, p1=p1_pick)

def missing_card_scripts(cdb_path=DEFAULT_CDB_PATH, script_dir=DEFAULT_SCRIPT_DIR):
    """按卡库和 Core 实际加载的两个脚本目录更新索引"""
    cdb, scripts = Path(cdb_path).resolve(), Path(script_dir).resolve()
    signature = []
    for path in (cdb, scripts, scripts / 'official'):
        try:
            info = path.stat()
            signature.append((info.st_ino, info.st_size, info.st_mtime_ns))
        except FileNotFoundError:
            signature.append(None)
    return _missing_card_scripts(cdb, scripts, tuple(signature))


@lru_cache(maxsize=4)
def _missing_card_scripts(cdb, scripts, signature):
    """按内核的原卡号与类型判定，为每张缺脚本的卡记录实际请求的脚本号"""
    with closing(sqlite3.connect(cdb.as_uri() + '?mode=ro', uri=True)) as connection:
        metadata = {code: (alias, card_type) for code, alias, card_type in
                    connection.execute('SELECT id, alias, type FROM datas')}
    available = set()
    for directory in (scripts, scripts / 'official'):
        if directory.is_dir():
            with os.scandir(directory) as entries:
                available.update(entry.name for entry in entries
                                 if entry.name.endswith('.lua') and entry.is_file())
    missing = {}
    for code, (alias, _) in metadata.items():
        # card_data::get_original_code 仅为相近异画号换名，混沌战士通常版是例外
        original = alias if alias and abs(code - alias) < 20 and code != 5405695 else code
        card_type = metadata.get(original, (0, 0))[1] or 0
        if original and (not card_type & 0x10 or card_type & 0x1000000):
            if f'c{original}.lua' not in available:
                missing[code] = original
    return missing


def load_deck(base_dir, deck_name, *, card_database=None, vocabulary=None, missing_scripts=None):
    """根据名字加载卡组"""
    filepath = os.path.join(base_dir, f"{deck_name}.ydk")
    d = Deck(name=deck_name)
    current_section = 'ignore' # 初始状态为忽略，直到碰到 #main
    
    if not os.path.exists(filepath):
        return None

    active_card_database = card_database or card_db
    active_vocabulary = vocabulary or get_default_card_vocabulary(
        DEFAULT_CARD_VOCAB_PATH
    )
    if missing_scripts is None:
        missing_scripts = missing_card_scripts() if card_database is None else {}

    # 使用 errors='ignore' 防止因为奇怪字符导致崩溃
    with open(filepath, 'r', encoding='utf-8-sig', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith('!'):
                current_section = 'side' if line.lower() == '!side' else 'ignore'
                continue
                
            # 核心修复：绝对白名单区域划分
            if line.startswith('#'):
                if line == '#main': current_section = 'main'
                elif line == '#extra': current_section = 'extra'
                elif line == '#side': current_section = 'side'
                else: current_section = 'ignore' # 屏蔽 #pickup, #case 等一切杂音
                continue
            
            # 如果处于被忽略的区域，直接跳过解析
            if current_section == 'ignore':
                continue
                
            try:
                raw_code = int(line)
                code = active_card_database.get_base_code(raw_code)
                if (
                    not active_card_database.has_card(raw_code)
                    or not active_vocabulary.contains(code)
                ):
                    if current_section == 'side':
                        d.invalid_side_codes.append(raw_code)
                    else:
                        d.invalid_codes.append(raw_code)
                scripts = d.missing_side_script_codes if current_section == 'side' else d.missing_script_codes
                if raw_code in missing_scripts:
                    scripts.append(missing_scripts[raw_code])
                if code != raw_code and code in missing_scripts:
                    scripts.append(missing_scripts[code])
                if current_section == 'main': d.main.append(code)
                elif current_section == 'extra': d.extra.append(code)
                elif current_section == 'side': d.side.append(code)
            except Exception:
                print(f"[Deck] ⚠️ 解析 {deck_name}.ydk 时遇到非整数行: {line}")
            
    d.invalid_codes = sorted(set(d.invalid_codes))
    d.invalid_side_codes = sorted(set(d.invalid_side_codes))
    d.missing_script_codes = sorted(set(d.missing_script_codes))
    d.missing_side_script_codes = sorted(set(d.missing_side_script_codes))
    return d


def is_deck_compatible(deck, *, include_side=False):
    """判断所需卡组分区是否可用；BO1 默认不因未使用的 Side Deck 阻断"""
    if not isinstance(deck, Deck) or deck.invalid_codes or deck.missing_script_codes:
        return False
    return not include_side or not (deck.invalid_side_codes or deck.missing_side_script_codes)


def _load_random_compatible_deck(base_dir, names, rng=random):
    """在同一范围内重抽卡组，自动跳过尚含新卡的文件"""
    remaining = list(names)
    while remaining:
        name = rng.choice(remaining)
        remaining.remove(name)
        try:
            deck = load_deck(base_dir, name)
        except (OSError, ValueError):
            continue
        if is_deck_compatible(deck) and deck.main:
            return name, deck
    return None


def audit_deck_directory(
    ydk_dir="./decks",
    *,
    cdb_path=DEFAULT_CDB_PATH,
    vocabulary_path=DEFAULT_CARD_VOCAB_PATH,
    script_dir=DEFAULT_SCRIPT_DIR,
):
    """扫描全部物理卡组，为 WebUI 返回新卡兼容性报告"""
    from card_reader import CardReader

    root = os.path.realpath(ydk_dir)
    records = []
    if not os.path.isdir(root):
        return records
    missing_scripts = missing_card_scripts(cdb_path, script_dir)
    audit_database = CardReader(db_path=os.path.abspath(cdb_path))
    audit_vocabulary = get_default_card_vocabulary(vocabulary_path)
    try:
        for current_dir, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                name
                for name in dirnames
                if not os.path.islink(os.path.join(current_dir, name))
            ]
            pool_name = os.path.relpath(current_dir, root).replace("\\", "/")
            for filename in sorted(filenames, key=str.casefold):
                if not filename.endswith(".ydk"):
                    continue
                path = os.path.join(current_dir, filename)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                deck_name = filename[:-4]
                deck = load_deck(
                    current_dir,
                    deck_name,
                    card_database=audit_database,
                    vocabulary=audit_vocabulary,
                    missing_scripts=missing_scripts,
                )
                records.append(
                    {
                        "pool": "." if pool_name == "." else pool_name,
                        "deck": deck_name,
                        "main_count": len(deck.main),
                        "extra_count": len(deck.extra),
                        "side_count": len(deck.side),
                        "valid": is_deck_compatible(deck),
                        "full_valid": is_deck_compatible(deck, include_side=True),
                        "unsupported_codes": list(deck.invalid_codes),
                        "unsupported_side_codes": list(deck.invalid_side_codes),
                        "missing_script_codes": deck.missing_script_codes,
                        "missing_side_script_codes": deck.missing_side_script_codes,
                    }
                )
    finally:
        if audit_database.conn is not None:
            audit_database.conn.close()
    return records

# --- 双通道零 IO 缓存系统 ---
_cache_dict = {'global': {}, 'virtual': {}}
_mtime_dict = {'global': 0, 'virtual': 0}
_source_dict = {'global': None, 'virtual': None}

def get_json_data(filepath, cache_key):
    if not os.path.exists(filepath): return {}
    source = os.path.abspath(filepath)
    try:
        now = time.time()
        # 冷却时间：10秒内绝不重新查询硬盘文件状态
        source_changed = _source_dict[cache_key] != source
        if source_changed or now - _last_io_check[cache_key] > 10.0:
            mtime = os.path.getmtime(filepath)
            _last_io_check[cache_key] = now
            if source_changed or mtime != _mtime_dict[cache_key]:
                with open(filepath, 'r', encoding='utf-8') as f:
                    _cache_dict[cache_key] = json.load(f)
                _mtime_dict[cache_key] = mtime
                _source_dict[cache_key] = source
        return _cache_dict[cache_key]
    except Exception:
        return _cache_dict[cache_key] if _source_dict[cache_key] == source else {}

def _weighted_training_candidates(items, weights, rng, *, uniform_when_zero=False):
    """按原权重逐次尝试，失败后只在仍启用的范围中重抽"""
    remaining = list(zip(items, map(_safe_weight, weights)))
    if uniform_when_zero and not any(weight > 0 for _, weight in remaining):
        remaining = [(item, 1.0) for item, _ in remaining]
    remaining = [(item, weight) for item, weight in remaining if weight > 0]
    while remaining:
        selected = rng.choices(range(len(remaining)), weights=[weight for _, weight in remaining], k=1)[0]
        item, _ = remaining.pop(selected)
        yield item


def _get_random_training_decks(ydk_dir, count, rng):
    """跳过空池与未兼容池，保留物理内战及虚拟池独立抽样的原有分布"""
    if not os.path.isdir(ydk_dir):
        return None
    subdirs = [os.path.join(ydk_dir, d) for d in os.listdir(ydk_dir) if os.path.isdir(os.path.join(ydk_dir, d))]

    if not subdirs:
        names = list_decks(ydk_dir)
        if not names:
            return None
        picks = [_load_random_compatible_deck(ydk_dir, names, rng) for _ in range(count)]
        if any(pick is None for pick in picks):
            return None
        return 'Root_Mix', picks

    global_file = os.path.join(ydk_dir, 'global_weights.json')
    virtual_file = os.path.join(ydk_dir, 'virtual_pools.json')
    global_weights = get_json_data(global_file, 'global')
    virtual_pools = get_json_data(virtual_file, 'virtual')
    subdir_names = [os.path.basename(os.path.normpath(d)) for d in subdirs]
    env_choices = subdir_names + list(virtual_pools.keys())
    weights = [global_weights.get(name, 1.0) for name in env_choices]
    unavailable = set()

    def pick_physical(directory):
        if directory in unavailable:
            return None
        pick = _load_random_compatible_deck(directory, list_decks(directory), rng)
        if pick is None:
            unavailable.add(directory)
        return pick

    for environment in _weighted_training_candidates(env_choices, weights, rng, uniform_when_zero=True):
        if environment in virtual_pools:
            recipe = virtual_pools[environment]
            if not isinstance(recipe, dict):
                continue
            picks = []
            for _ in range(count):
                pick = None
                for directory in _weighted_training_candidates(subdirs,
                        [recipe.get(name, 0.0) for name in subdir_names], rng):
                    pick = pick_physical(directory)
                    if pick is not None:
                        break
                if pick is None:
                    break
                picks.append(pick)
        else:
            directory = os.path.join(ydk_dir, environment)
            picks = []
            for _ in range(count):
                pick = pick_physical(directory)
                if pick is None:
                    break
                picks.append(pick)
        if len(picks) == count:
            return environment, picks
    return None


def get_random_deck_pair(ydk_dir='./decks', *, rng=None):
    """随机返回环境名和两副卡组，仅在启用范围全部不可用时返回空值"""
    result = _get_random_training_decks(ydk_dir, 2, rng or random)
    if result is None:
        return None
    environment, ((first_name, first), (second_name, second)) = result
    return environment, first_name, first, second_name, second


def get_random_training_deck(ydk_dir='./decks', *, rng=None):
    """外部固定对手只抽模型侧一副卡组，不加载未使用的另一侧"""
    result = _get_random_training_decks(ydk_dir, 1, rng or random)
    if result is None:
        return None
    environment, ((name, deck),) = result
    return environment, name, deck
