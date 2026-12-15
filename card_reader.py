'''
CardReader 模块
用于读取 cards.cdb 数据库，提供卡片名称和属性查询功能
'''


import sqlite3
import os
import threading
from contextlib import closing
from functools import cached_property
from pathlib import Path
from card_announcement import AnnouncementCard


# 对齐随包 script/constant.lua 的 RACE_ALL、ATTRIBUTE_ALL 和卡库的单个字段宽度
RACE_MASK = 0x3FFFFFF
ATTRIBUTE_MASK = 0x7F
SETCODE_MASK = 0xFFFF


def _unpack_setcodes(packed):
    """按卡库原位置解包，兼容最高位为一的有符号 SQLite 整数"""
    value = int(packed or 0)
    return tuple((value >> shift) & SETCODE_MASK for shift in (0, 16, 32, 48))


def model_card_metadata(race, attribute, setcodes):
    """保留同时生效的种族和属性位，每个字段独立保留系列和子系列"""
    if isinstance(setcodes, (list, tuple)):
        fields = tuple(int(value or 0) & SETCODE_MASK for value in setcodes[:4])
        fields += (0,) * (4 - len(fields))
    else:
        fields = _unpack_setcodes(setcodes)
    return int(race or 0) & RACE_MASK, int(attribute or 0) & ATTRIBUTE_MASK, fields


def read_deck_card_metadata(code):
    """实战余牌、开局画像和监督目标使用同一份静态特征"""
    stats = card_db.get_full_stats(code)
    return model_card_metadata(stats[1], stats[2], stats[10])


def original_script_code(code, alias):
    """按内核异画规则只取一跳，规则同名卡使用自己的脚本"""
    if alias and code != 5405695 and 0 < abs(code - alias) < 20:
        return alias
    return code


class CardReader:
    def __init__(self, db_path='cards.cdb', *, snapshot=False):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.cache = {}
        self.stats_cache = {}
        self.exists_cache = {}
        self.announcement_cache = {}
        self.announcement_catalog = None
        
        if os.path.exists(db_path):
            try:
                if snapshot:
                    # Windows 不允许替换仍有 SQLite 句柄的文件，长期读者持有一致的内存副本
                    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as source:
                        self.conn = sqlite3.connect(':memory:')
                        source.backup(self.conn)
                else:
                    self.conn = sqlite3.connect(db_path)
                self.cursor = self.conn.cursor()
            except sqlite3.Error:
                if self.conn is not None:
                    self.conn.close()
                    self.conn = None
                print("⚠️ 无法连接 cards.cdb")
        else:
            print("⚠️ 未找到 cards.cdb")

    @cached_property
    def artwork_sources(self):
        """在当前卡库中确认异画和原版都存在，保留原版自身的规则同名关系"""
        if not self.cursor:
            return {}
        rows = self.cursor.execute(
            'SELECT a.id, a.alias FROM datas a JOIN datas b ON b.id=a.alias WHERE a.alias>0'
        )
        return {code: alias for code, alias in rows if original_script_code(code, alias) != code}

    def get_base_code(self, code):
        """查询异画的原版卡号，不用于替换实际入局卡或宣言卡号"""
        return self.artwork_sources.get(code, code)

    def model_artwork_sources(self, vocabulary):
        """只为同一词表内的异画共享已学表示，词表外的卡仍按未知卡处理"""
        cards = getattr(vocabulary, 'cards', {})
        return {code: base for code, base in self.artwork_sources.items()
                if code in cards and base in cards}

    def has_card(self, code):
        """检查当前 cards.cdb 是否能为卡密提供完整数据"""
        try:
            normalized = int(code)
        except (TypeError, ValueError):
            return False
        if normalized in self.exists_cache:
            return self.exists_cache[normalized]
        if not self.cursor:
            return False
        try:
            self.cursor.execute("SELECT 1 FROM datas WHERE id=?", (normalized,))
            exists = self.cursor.fetchone() is not None
        except Exception:
            exists = False
        self.exists_cache[normalized] = exists
        return exists

    def _announcement_from_row(self, row):
        """缓存原始宣言字段，保留 alias 和完整类型位供 Core 合法性判断"""
        code, alias, card_type, race, attribute, packed_setcodes = row
        card = AnnouncementCard(
            int(code), int(alias or 0), int(card_type or 0), int(race or 0),
            int(attribute or 0),
            _unpack_setcodes(packed_setcodes),
        )
        self.announcement_cache[card.code] = card
        return card

    def get_announcement_card(self, code):
        """读取宣言专用元数据；不存在的卡返回 None，不伪造成合法零属性卡"""
        code = int(code)
        if code not in self.announcement_cache:
            row = self.cursor.execute(
                'SELECT id, alias, type, race, attribute, setcode FROM datas WHERE id=?',
                (code,),
            ).fetchone() if self.cursor else None
            self.announcement_cache[code] = self._announcement_from_row(row) if row else None
        return self.announcement_cache[code]

    def get_announcement_catalog(self):
        """仅在常识池无合法项时缓存完整卡库，仍须经过相同 RPN 过滤"""
        if self.announcement_catalog is None:
            rows = self.cursor.execute(
                'SELECT id, alias, type, race, attribute, setcode FROM datas ORDER BY id'
            ).fetchall() if self.cursor else ()
            self.announcement_catalog = tuple(self._announcement_from_row(row) for row in rows)
        return self.announcement_catalog

    def get_card_name(self, code):
        # ... (保持不变) ...
        if not self.cursor: return f"Code {code}"
        if code in self.cache: return self.cache[code]
        try:
            self.cursor.execute("SELECT name FROM texts WHERE id=?", (code,))
            row = self.cursor.fetchone()
            name = row[0] if row else f"Code {code}"
            self.cache[code] = name
            return name
        except: return f"Code {code}"

    def get_card_type(self, code):
        # ... (保持不变) ...
        if not self.cursor: return 0
        try:
            self.cursor.execute("SELECT type FROM datas WHERE id=?", (code,))
            row = self.cursor.fetchone()
            return row[0] if row else 0
        except: return 0

    def get_full_stats(self, code):
        """
        [V17.0 修复版] 严格对齐 gamestate.py 的索引期望！
        返回格式必须是 11 元素：
        0:type, 1:race, 2:attr, 3:level, 4:lscale, 5:rscale, 6:link_marker, 7:rank, 8:atk, 9:def, 10:tuple(setcodes)
        """
        # 绝对安全的兜底返回值
        safe_fallback = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (0, 0, 0, 0))
        
        if code == 0: return safe_fallback
        if code in self.stats_cache: return self.stats_cache[code]
        if not self.cursor: return safe_fallback
        
        try:
            self.cursor.execute("SELECT type, race, attribute, level, atk, def, setcode FROM datas WHERE id=?", (code,))
            row = self.cursor.fetchone()
            if not row: return safe_fallback
            
            raw_type, race, attr, raw_level, atk, defense, raw_setcode = row

            if atk < 0: atk = 0
            if defense < 0: defense = 0
            
            level = raw_level & 0xFFFF
            rank = 0; link = 0; link_marker = 0; lscale = 0; rscale = 0
            
            if raw_type & 0x4000000: # TYPE_LINK
                link = raw_level & 0xFFFF
                link_marker = defense 
                defense = 0 
            elif raw_type & 0x800000: # TYPE_XYZ
                rank = raw_level & 0xFFFF
            else:
                level = raw_level & 0xFFFF
                
            if raw_type & 0x1000000: # TYPE_PENDULUM
                lscale = (raw_level >> 24) & 0xFF
                rscale = (raw_level >> 16) & 0xFF
                
            setcodes = _unpack_setcodes(raw_setcode)
                
            # 严格按照 gamestate.py 的索引需求组装
            # [0]raw_type, [1]race, [2]attr, [3]level, [4]lscale, [5]rscale, 
            # [6]link_marker, [7]rank, [8]atk, [9]defense, [10]setcodes
            stats = (raw_type, race, attr, level, lscale, rscale, link_marker, rank, atk, defense, setcodes)
            self.stats_cache[code] = stats
            return stats
        
        except Exception as e:
            print(f"⚠️ get_full_stats 解析异常: {e} (code={code})")
            return safe_fallback

class _ThreadCardReader(CardReader, threading.local):
    """每个访问线程独立持有只读卡片数据和查询缓存"""


card_db = _ThreadCardReader(
    db_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cards.cdb"),
    snapshot=os.name == 'nt',
)
