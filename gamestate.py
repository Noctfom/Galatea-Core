'''
gamestate模块
用于维护和更新决斗状态，并生成全息数据快照
'''

import struct
import io
import traceback
import json
import os
from copy import copy, deepcopy
from functools import cache
from dataclasses import replace
from game_constants import LocationInfo, Position, Zone, Phases
from collections import defaultdict
from card_reader import card_db
from card_announcement import CardAnnouncementPredicate
from deck_protocol import DeckProfile
from core_message_protocol import (
    decision_player_from_message,
    CoreMessageProtocolError,
    is_empty_chain_prompt,
    parse_chain_prompt,
    parse_confirm_cards,
    confirm_visibility_mask,
    parse_card_hint,
    parse_hint,
    hint_visibility_mask,
    read_chain_prompt,
    read_confirm_cards,
    read_reload_field,
    parse_reload_field,
)
from data_types import (
    MAX_ACTIONS,
    ActionOperation,
    CardEntity,
    CardRelationType,
    GameAction,
    GameSnapshot,
    GlobalFeature,
    PublicChainFact,
    SummonMethod,
    TransitionBoundary,
)
from protocol_v3_audit import (
    record_protocol_chain,
    record_protocol_coverage,
    record_protocol_message,
)
from effect_slot_binding import resolve_runtime_effect_slot
from selection_protocol import PRIVATE_CARD_SELECTION_MSGS, project_selection_payload
from public_observation import PublicObservationState, location_key
from event_history import (
    TransitionEventRecorder,
    TransitionStateDigest,
    TRANSITION_ZONE_ORDER,
    validate_transition_history,
)

_META_STAPLES = None

# Idle Command 的六个列表顺序由 Core 协议固定，不从卡片类型反推操作
_IDLE_COMMAND_OPERATIONS = (
    ActionOperation.NORMAL_SUMMON,
    ActionOperation.SPECIAL_SUMMON,
    ActionOperation.CHANGE_POSITION,
    ActionOperation.MONSTER_SET,
    ActionOperation.SPELL_TRAP_SET,
    ActionOperation.ACTIVATE,
)
_IDLE_COMMAND_SUMMON_METHODS = (
    SummonMethod.NORMAL,
    SummonMethod.SPECIAL_UNKNOWN,
    SummonMethod.NONE,
    SummonMethod.NONE,
    SummonMethod.NONE,
    SummonMethod.NONE,
)
_IDLE_COMMAND_LABELS = (
    "Normal Summon",
    "Special Summon",
    "Change Position",
    "Monster Set",
    "Spell/Trap Set",
    "Activate",
)

_DECISION_MESSAGES = {
    10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    132, 140, 141, 142, 143,
}
_SELECT_HINT_PROMPTS = {15, 18, 20, 23, 24, 26}
_STATE_APPLIED_MESSAGES = {
    2,
    30, 31, 40, 41, 42, 50, 53, 56, 70, 71, 72, 73, 74, 75, 76, 83, 90, 91, 92, 93, 94, 95,
    96, 97, 100, 101, 102,
    32, 33, 36, 37, 38, 39, 55, 120, 160, 162, 165,
}
_QUERY_RECONCILED_MESSAGES = {
    34, 54, 60, 61, 62, 63, 64, 65,
    81, 110, 111, 112, 113, 114,
}
_KNOWN_OBSERVATION_GAPS = {35, 161}


def _protocol_coverage_category(msg_type):
    """把 Core 消息归入决策、显式状态、查询校准或待补观测类别"""
    if msg_type in _DECISION_MESSAGES:
        return "decision_parsed"
    if msg_type in _STATE_APPLIED_MESSAGES:
        return "state_applied"
    if msg_type in _QUERY_RECONCILED_MESSAGES:
        return "query_reconciled"
    if msg_type in _KNOWN_OBSERVATION_GAPS:
        return "known_observation_gap"
    return "informational_or_unclassified"

class MessageParser:
    # 基于源码的精确长度定义 (Payload长度)
    # -1: 变长消息，进入 calculate_dynamic_length
    MSG_LEN = {
        0:-1, 1: 0, 2: 6, 3: 0, 4: 0, 5: 2, 
        
        # --- 交互类 ---
        10: -1, 11: -1, 12: 13, 13: 5, 14: -1, 15: -1, 16: -1, 
        18: 6,  # PLACE (1+1+4) [已验证]
        19: 6, 20: -1, 21: -1, 22: -1, 23: -1,
        24: 6,  # DISFIELD (同18) [已验证]
        25: -1, 26: -1, 
        
        # --- 确认/展示类 ---
        30: -1, 31: -1, 32: 1, 33: -1, 34: -1, 
        35: 1, # SWAP_GRAVE_DECK
        36: -1, 37: 0, 38: 6, 39: -1,
        
        # --- 流程/数值 ---
        40: 1, 41: 2, 42: -1,
        
        # --- 动作类 ---
        50: 16, 53: 9, 54: 8, 55: 16, 56: 4, 
        
        # --- 召唤/连锁 ---
        60: 8, 
        61: 0, 63: 0, 65: 0, # SUMMONED [已验证 0字节]
        62: 8, 64: 8, 
        
        70: 16, 
        71: 1, 72: 1, 73: 1, # CHAINED [已验证 1字节]
        74: 0, # CHAIN_END [已验证 0字节]
        75: 1, 76: 1, # NEGATED [已验证 1字节]
        
        # --- 对象/指示物 ---
        81: -1, 83: -1, # BECOME_TARGET [已验证 变长]
        
        # --- 伤害/数值 ---
        90: -1, 91: 5, 92: 5, 93: 8, 94: 5,
        95: 4, # UNEQUIP：只发送解除装备的卡片位置
        96: 8, 97: 8, # CARD_TARGET [已验证 4+4]
        100: 5, # PAY_LPCOST [已验证 1+4]
        101: 7, 102: 7, # COUNTER [已验证 2+1+1+1+2]
        
        # --- 战斗 ---
        110: 8, 111: 26, 112: 0, 113: 0, 114: 0, 
        
        # --- 杂项 ---
        120: 8,
        130: -1, 131: -1, 132: 1, 133: 1,
        140: 6, 141: 6, 142: -1, 
        143: -1, # ANNOUNCE_NUMBER [已验证]
        160: 9, 
        161: -1, 162: -1, 
        163: -1, 164: -1, # AI_NAME / SHOW_HINT [已验证 字符串]
        165: 6, # PLAYER_HINT [已验证 1+1+4]
        170: 4
    }

    @staticmethod
    def calculate_dynamic_length(msg_type, stream):
        start_pos = stream.tell()
        length = 0

        # 固定随包 Core 布局；两类报文共享严格解码，不能吞掉截断
        if msg_type in (16, 31, 162):
            try:
                {16: read_chain_prompt, 31: read_confirm_cards, 162: read_reload_field}[msg_type](stream)
                return stream.tell() - start_pos
            finally:
                stream.seek(start_pos)
        
        try:
            # 11: IDLECMD
            if msg_type == 11: 
                stream.read(1); length += 1 # P
                for i in range(6): 
                    b = stream.read(1); length += 1
                    count = struct.unpack('<B', b)[0]
                    item_len = 11 if i == 5 else 7
                    stream.read(count * item_len); length += count * item_len
                stream.read(3); length += 3

            # 10: BATTLECMD
            elif msg_type == 10:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1
                c = struct.unpack('<B', b)[0]
                stream.read(c * 11); length += c * 11
                b = stream.read(1); length += 1
                c = struct.unpack('<B', b)[0]
                stream.read(c * 8); length += c * 8
                stream.read(2); length += 2

            # 14: SELECT_OPTION 
            elif msg_type == 14:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 4); length += count * 4

            # 15/20: SELECT_CARD / TRIBUTE
            elif msg_type in [15, 20]:
                stream.read(4); length += 4 # P, Cancel, Min, Max
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 8); length += count * 8

            # 18/24: PLACE / DISFIELD
            elif msg_type in [18, 24]:
                stream.read(6); length = 6

            # 21: SORT_CHAIN
            elif msg_type == 21:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 7); length += count * 7

            # 22: SELECT_COUNTER
            elif msg_type == 22:
                stream.read(5); length += 5 # P, type(2), qty(2)
                b = stream.read(1); length += 1 # Size
                size = struct.unpack('<B', b)[0]
                stream.read(size * 9); length += size * 9

            # 23: SELECT_SUM 
            elif msg_type == 23:
                stream.read(8); length += 8 # Header
                b = stream.read(1); length += 1 # Must_count
                must_c = struct.unpack('<B', b)[0]
                stream.read(must_c * 11); length += must_c * 11
                b = stream.read(1); length += 1 # Sel_count
                sel_c = struct.unpack('<B', b)[0]
                stream.read(sel_c * 11); length += sel_c * 11

            # 25: SORT_CARD
            elif msg_type == 25:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 7); length += count * 7

            # 26: SELECT_UNSELECT
            elif msg_type == 26:
                stream.read(5); length += 5 # Header 5 bytes
                b = stream.read(1); length += 1 # Size_A
                size_a = struct.unpack('<B', b)[0]
                stream.read(size_a * 8); length += size_a * 8
                b = stream.read(1); length += 1 # Size_B
                size_b = struct.unpack('<B', b)[0]
                stream.read(size_b * 8); length += size_b * 8

            # 30/34/42: CONFIRM
            elif msg_type in [30, 34, 42]:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 7); length += count * 7

            # 36: SHUFFLE_SET_CARD
            elif msg_type == 36:
                stream.read(1); length += 1 # Loc
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 8); length += count * 8

            # 33/39/81/90/142/143: 1P + 1Count + Count*4
            elif msg_type in [33, 39, 81, 90, 142, 143]:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 4); length += count * 4

            # 83: BECOME_TARGET
            elif msg_type == 83:
                b = stream.read(1); length += 1 # Count (无 P 字节)
                count = struct.unpack('<B', b)[0]
                stream.read(count * 4); length += count * 4

            # 130/131: TOSS_COIN/DICE
            elif msg_type in [130, 131]:
                stream.read(1); length += 1 # P
                b = stream.read(1); length += 1 # Count
                count = struct.unpack('<B', b)[0]
                stream.read(count * 1); length += count * 1

            # 161: TAG_SWAP
            elif msg_type == 161:
                stream.read(1); length += 1 # P
                b = stream.read(4); length += 4 # main, extra, extra_p, hand
                _, extra_len, _, hand_len = struct.unpack('<BBBB', b)
                stream.read(4); length += 4 # Deck top
                stream.read(hand_len * 4); length += hand_len * 4
                stream.read(extra_len * 4); length += extra_len * 4

            # 163/164: STRING MESSAGES
            elif msg_type in [163, 164]:
                b = stream.read(2); length += 2
                str_len = struct.unpack('<H', b)[0]
                stream.read(str_len + 1); length += str_len + 1

            else:
                stream.read()
                length = stream.tell() - start_pos

        except Exception as e:
            print(f"calculate_dynamic_length解析失败: {e}")
            stream.seek(start_pos)
            return -1
            
        stream.seek(start_pos)
        return length

    @staticmethod
    def parse(data):
        msgs = []
        stream = io.BytesIO(data)
        data_len = len(data)
        
        # 1. 严格白名单 (移除 0)
        VALID_MSGS = {
            1, 2, 3, 4, 5, 
            10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26,
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
            40, 41, 42,
            50, 53, 54, 55, 56, 
            60, 61, 62, 63, 64, 65,
            70, 71, 72, 73, 74, 75, 76, 
            81, 83, 
            90,
            91, 92, 93, 94, 95, 96, 97,
            100, 101, 102, 
            110, 111, 112, 113, 114, 
            120,
            130, 131, 132, 133, 
            140, 141, 142, 143, 
            160, 161, 162, 163, 164, 165, 170
        }
        
        # [探针] 记录最近 15 个成功解析的指令，看清乱码源头
        recent_msgs = []

        while stream.tell() < data_len:
            start_pos = stream.tell()
            b = stream.read(1)
            if not b: break
            msg_type = struct.unpack('<B', b)[0]

            # [异常拦截]
            if msg_type not in VALID_MSGS:
                print(f"\n👻 [Parser] 抓到幽灵: {msg_type} (Hex: {hex(msg_type)})!")
                print(f"🔍 坠机前15个指令: {recent_msgs}")
                
                # 🌟 终极杀手锏：打印整个数据包的十六进制字节流
                hex_dump = " ".join([f"{b:02X}" for b in data])
                print(f"📦 完整数据包Hex (总长度 {data_len}):\n{hex_dump}")
                
                # 计算当前出错在第几个字节
                error_pos = stream.tell() - 1
                print(f"📍 错位发生位置: 字节 {error_pos}")
                break

            # [虚假胜利拦截]
            if msg_type == 5:
                if stream.tell() < data_len:
                    wb = stream.read(1)
                    winner = struct.unpack('<B', wb)[0]
                    
                    reason = 0
                    if stream.tell() < data_len:
                        rb = stream.read(1)
                        reason = struct.unpack('<B', rb)[0]
                        
                    stream.seek(start_pos + 1)
                    
                    if winner > 2 or reason > 0x30: 
                        print(f"\n🛡️ [gamestate][Parser] 拦截到残存胜利! \n🔍 坠机前15个指令: {recent_msgs}")
                        break 

            # 计算长度
            length = MessageParser.MSG_LEN.get(msg_type, -1)
            
            if length == -1:
                try:
                    length = MessageParser.calculate_dynamic_length(msg_type, stream)
                except CoreMessageProtocolError as error:
                    raise CoreMessageProtocolError(
                        f'Core message {msg_type} at offset {start_pos}: {error}'
                    ) from error
                except Exception as e:
                    print(f"\n👻 [gamestate][Parser] 变长解析崩溃 (msg: {msg_type})! \n🔍 坠机前15个指令: {recent_msgs}")
                    break
            
            if length >= 0:
                if stream.tell() + length > data_len: break 
                payload = stream.read(length)
                msgs.append(bytes([msg_type]) + payload)
                
                # [探针记录] 保留 15 个
                recent_msgs.append(msg_type)
                if len(recent_msgs) > 15:
                    recent_msgs.pop(0)
            else:
                break
                
        return msgs
    
# ==================================================================================
#  DuelState V2.1 - 包含动作解析
# ==================================================================================

class DuelState:
    # [新增参数] 传入初始的主卡组和额外卡组
    def __init__(
        self,
        p0_main=None,
        p0_extra=None,
        p1_main=None,
        p1_extra=None,
        audit_enabled=True,
        retain_completed_transitions=False,
    ):
        """初始化单局状态；双状态镜像模式可关闭其中一份重复审计"""
        self.entities = {}
        self.current_valid_actions = []
        self.turn_player = -1
        self.starting_player = -1
        self.player_turn_counts = [0, 0]
        self.decision_player = -1
        
        # 初始化双边记牌器
        self.p0_deck_profile = DeckProfile(
            main=tuple(p0_main or ()),
            extra=tuple(p0_extra or ()),
        )
        self.p1_deck_profile = DeckProfile(
            main=tuple(p1_main or ()),
            extra=tuple(p1_extra or ()),
        )
        self.p0_initial_deck = list(self.p0_deck_profile.main)
        self.p0_initial_extra = list(self.p0_deck_profile.extra)
        self.p1_initial_deck = list(self.p1_deck_profile.main)
        self.p1_initial_extra = list(self.p1_deck_profile.extra)
        self.p0_deck = self.p0_initial_deck.copy()
        self.p0_extra = self.p0_initial_extra.copy()
        self.p1_deck = self.p1_initial_deck.copy()
        self.p1_extra = self.p1_initial_extra.copy()
        
        # 初始化基础状态
        self.loop_public_progress = 0
        self.turn = 0
        self.phase = 0
        self.my_lp = 8000
        self.op_lp = 8000
        self.active_player = 0
        self.disabled_field_mask = 0
        self.field_map = {0: defaultdict(dict), 1: defaultdict(dict)}

        self.chain_stack = []
        self.resolving_chain_index = 0
        self.recent_chain_targets = []
        self._chain_target_dirty_zones = set()
        self.history_stack = []
        self.turn_activations = {}
        self._reset_public_chain_facts()
        self._initial_deck_counts = (
            len(p0_main) if p0_main is not None else None,
            len(p1_main) if p1_main is not None else None,
        )
        self.public_observation = PublicObservationState(self._initial_deck_counts)
        if all(count is not None for count in self._initial_deck_counts):
            self.public_observation.hand_sizes = [0, 0]
        self._reload_counts = {}
        self.audit_enabled = bool(audit_enabled)
        self._reset_prompt_context()
        self.transition_recorder = TransitionEventRecorder(
            retain_completed_events=retain_completed_transitions
        )

    def reset(self):
        """重置动态对局状态，并从稳定初始画像恢复剩余卡组"""
        self.loop_public_progress = 0
        self.turn = 0
        self.phase = 0
        self.my_lp = 8000
        self.op_lp = 8000
        self.active_player = 0
        self.turn_player = -1
        self.starting_player = -1
        self.player_turn_counts = [0, 0]
        self.decision_player = -1
        self.disabled_field_mask = 0
        self.field_map = {0: defaultdict(dict), 1: defaultdict(dict)}
        
        # 当前挂起的合法动作列表
        # 每次收到交互消息 (IDLE, CHAIN, CARD...) 时更新
        self.current_valid_actions = [] 

        self.chain_stack = []
        self.resolving_chain_index = 0
        self.recent_chain_targets = []
        self._chain_target_dirty_zones = set()
        self.history_stack = []
        self.turn_activations = {}
        self._reset_public_chain_facts()
        self.transition_recorder.reset()
        self.p0_deck = self.p0_initial_deck.copy()
        self.p0_extra = self.p0_initial_extra.copy()
        self.p1_deck = self.p1_initial_deck.copy()
        self.p1_extra = self.p1_initial_extra.copy()

        self.public_observation = PublicObservationState(self._initial_deck_counts)
        if all(count is not None for count in self._initial_deck_counts):
            self.public_observation.hand_sizes = [0, 0]
        self._reload_counts = {}

        self._reset_prompt_context()

    def _restore_public_snapshot(self, restored):
        """原子恢复162可证明的状态，其未包含的身份/提示/历史保持未知"""
        new_field = {0: defaultdict(dict), 1: defaultdict(dict)}
        counts = {}
        for player, data in enumerate(restored['players']):
            for zone, cards in ((Zone.MZONE, data['monsters']), (Zone.SZONE, data['spells'])):
                for sequence, position, overlays in cards:
                    new_field[player][zone][sequence] = {
                        'code': 0, 'pos': position, 'owner': player,
                        'overlays': [0] * overlays,
                    }
            counts[player] = dict(zip(
                (Zone.DECK, Zone.HAND, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA),
                data['counts'][:5],
            ))
        chains = []
        for index, (code, raw, player, zone, sequence, desc) in enumerate(restored['chains'], 1):
            hc, hl, hs, hp = LocationInfo.decode(raw)
            slot = resolve_runtime_effect_slot(code, desc)
            chains.append({'code': code, 'hc': hc, 'hl': hl, 'hs': hs, 'hp': hp,
                           'c': player, 'l': zone, 's': sequence, 'desc': desc,
                           'effect_slot': slot if slot is not None else -1, 'ct': index,
                           **self._initial_chain_context(known=False)})
        # 快照边界不能把旧事件和不可验证的新实例串成一条因果历史
        self.transition_recorder.invalidate_context(self._transition_state_digest())
        self.field_map, self.chain_stack, self._reload_counts = new_field, chains, counts
        self.resolving_chain_index = 0
        self.recent_chain_targets = []
        self._chain_target_dirty_zones = set()
        self.my_lp, self.op_lp = (data['lp'] for data in restored['players'])
        self.history_stack = []
        self.turn_activations = {}
        self._reset_public_chain_facts()
        self.p0_deck, self.p1_deck, self.p0_extra, self.p1_extra = [], [], [], []
        self.public_observation = PublicObservationState((counts[0][Zone.DECK], counts[1][Zone.DECK]))
        self.public_observation.hand_sizes = [counts[p][Zone.HAND] for p in (0, 1)]
        self.public_observation.complete = False
        self.public_observation.reversal_known = False
        self.public_observation.remaining_composition_known = False
        self._reset_prompt_context()

    def _reset_prompt_context(self):
        """清空提示实例，重载缺少的选择用途不会沿用上一场景"""
        self.recent_chain_targets = []
        self._recent_chain_targets_presented = False
        self._select_hints = [None, None]
        self._hint_revision = 0
        self._prompt_kind = 0
        self._prompt_player = -1
        self._prompt_hint_revision = None
        self._prompt_response = None
        self._transition_prompt_type = 0
        self._transition_prompt_payload = b''
        self._transition_prompt_actions = ()
        self._selection_extra_codes = {}
        self._hint_notifications = {0: [], 1: []}

    def _update_prompt_context(self, msg_type, payload):
        """在决策生成前更新用途，响应仅暂记消费，重试仍保留原提示"""
        if msg_type in (5, 40, 41, 74):
            self._reset_prompt_context()
            return
        if msg_type == 1:
            self._prompt_response = None
            self._recent_chain_targets_presented = False
            return
        if msg_type == 2:
            subtype, wire_player, value = parse_hint(payload)
            if subtype == 3:
                self._hint_revision += 1
                self._select_hints[wire_player] = (self._hint_revision, value)
                return
            chain = int(getattr(self, 'resolving_chain_index', 0))
            if not chain and self.chain_stack:
                chain = int(self.chain_stack[-1]['ct'])
            visibility = hint_visibility_mask(subtype, wire_player)
            for viewer in (0, 1):
                if not visibility & (1 << viewer):
                    continue
                record = dict(kind=2, subtype=subtype, wire_player=wire_player,
                              value=value, visibility_mask=1 << viewer, chain=chain,
                              prompt_type=0, code=value if subtype in (8, 10) else 0)
                notices = self._hint_notifications[viewer]
                notices.append(record)
                # 无链通知只保留最近16项，链内公告保留到链结束
                unlinked = [item for item in notices if item['chain'] == 0]
                if len(unlinked) > 16:
                    notices.remove(unlinked[0])
            return
        if msg_type not in _DECISION_MESSAGES:
            return
        player = decision_player_from_message(msg_type, payload)
        # 无链公告只属于接下来的决策窗口，Retry 仍使用同一窗口
        if self._recent_chain_targets_presented:
            self.recent_chain_targets = []
        self._recent_chain_targets_presented = bool(self.recent_chain_targets)
        previous = self._prompt_response
        if previous is not None:
            old_player, old_kind, revision, finished = previous
            continuing = old_kind == 26 and msg_type == 26 and player == old_player and not finished
            old_hint = self._select_hints[old_player]
            if not continuing and old_hint is not None and old_hint[0] == revision:
                self._select_hints[old_player] = None
            self._prompt_response = None
        self._prompt_kind, self._prompt_player = int(msg_type), player
        hint = self._select_hints[player]
        self._prompt_hint_revision = hint[0] if hint is not None and msg_type in _SELECT_HINT_PROMPTS else None

    def _note_prompt_response(self, actor, msg_type, response, action):
        """成功发送不等于Core已接受，下一有效询问才最终消费原用途"""
        if msg_type not in _SELECT_HINT_PROMPTS or actor != self._prompt_player:
            return
        finished = getattr(action, 'operation_id', -1) in (ActionOperation.FINISH, ActionOperation.CANCEL)
        if isinstance(response, int):
            finished = finished or response == -1
        elif isinstance(response, (bytes, bytearray)):
            finished = finished or bytes(response[:4]) == b'\xff\xff\xff\xff'
        self._prompt_response = (actor, msg_type, self._prompt_hint_revision, finished)

    def _snapshot_prompt_context(self):
        """仅投影当前选择者可见的用途，公告保留原始子类型与投递角色"""
        result = [dict(item) for notices in self._hint_notifications.values() for item in notices]
        player = self._prompt_player
        if player in (0, 1) and self._prompt_kind in _SELECT_HINT_PROMPTS and self.decision_player == player:
            hint = self._select_hints[player]
            if hint is not None:
                result.append(dict(kind=2, subtype=3, wire_player=player, value=hint[1],
                                   visibility_mask=1 << player, chain=0, prompt_type=self._prompt_kind))
        return tuple(result)

    def _get_field_entry(self, raw_location):
        """按 Core 位置值查找当前镜像中的卡片条目"""
        controller, location, sequence, _ = LocationInfo.decode(raw_location)
        if controller not in (0, 1):
            return None
        return self.field_map[controller].get(location, {}).get(sequence)

    @staticmethod
    def carry_zone_entry(previous, current):
        """同席同区连续跟踪时，只继承能够确认的实例记录"""
        if not previous:
            return
        old_code = int(previous.get('code', 0)) & 0x7FFFFFFF
        new_code = int(current.get('code', 0)) & 0x7FFFFFFF
        # 里侧卡片翻开后仍在原区域，只有已知身份冲突时才丢弃时间
        if old_code and new_code and old_code != new_code:
            return
        if 'entered_zone_turn' in previous:
            current['entered_zone_turn'] = previous['entered_zone_turn']
        # 效果槽必须属于同一张已知卡，不能按未知卡号或相同位置推断
        if old_code and old_code == new_code and 'used_effect_mask' in previous:
            current['used_effect_mask'] = previous['used_effect_mask']

    @staticmethod
    def _forget_instance_facts(entry):
        """身份对应中断后丢弃实例记录，公开的同名发动事实仍保留"""
        entry.pop('entered_zone_turn', None)
        entry.pop('used_effect_mask', None)

    def _remap_field_entries(self, mapping):
        """按一次交换中的原位置同时读取，暗置重排无法确认去向时放弃入区时间"""
        transfers = []
        for (player, zone, sequence, _), destination in mapping.items():
            if player not in (0, 1) or zone not in (Zone.MZONE, Zone.SZONE):
                continue
            entry = self.field_map[player][zone].get(sequence)
            if not entry:
                continue
            owner, area, slot, _ = LocationInfo.decode(destination)
            if owner in (0, 1) and area in (Zone.MZONE, Zone.SZONE):
                moved = dict(entry, owner=owner)
                if (player, zone) != (owner, area):
                    moved['entered_zone_turn'] = self.turn
                transfers.append((owner, area, slot, moved))
            self._forget_instance_facts(entry)
        # 只有整组可复原时才互换，部分目标未公开时不能把一张卡同时放到两格
        if len(transfers) == len(mapping) and {location_key(raw) for raw in mapping.values()} == mapping.keys():
            for owner, area, slot, entry in transfers:
                self.field_map[owner][area][slot] = entry

    def selection_candidate_code(self, viewer, msg_type, raw_location, wire_code):
        """按询问接收者的证据取候选身份，暗手牌的无位置记忆不参与定位"""
        controller, zone, sequence, position = LocationInfo.decode(raw_location)
        if viewer not in (0, 1) or controller not in (0, 1):
            return 0
        if zone == Zone.GRAVE and self.public_observation.grave_blocked(viewer):
            return 0
        if controller == viewer:
            return int(wire_code) & 0x7fffffff
        if zone == Zone.DECK:
            known = self.public_observation.deck_cards[controller].get(sequence)
            return known.code if known and known.visibility & (1 << viewer) else 0
        if zone == Zone.EXTRA and (controller, sequence) in self._selection_extra_codes:
            return 0 if position & Position.FACEDOWN else self._selection_extra_codes[controller, sequence]
        base_zone = zone & ~Zone.OVERLAY
        if base_zone not in (Zone.MZONE, Zone.SZONE, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA):
            return 0
        if (controller, base_zone) in self._chain_target_dirty_zones:
            return 0
        entry = self.field_map[controller].get(base_zone, {}).get(sequence)
        if not entry:
            return 0
        if base_zone != Zone.GRAVE and not (entry.get('pos', 0) & Position.FACEUP):
            return 0
        if zone & Zone.OVERLAY:
            # 只有附着于可见宿主且有明确层号的素材才能按公开查询恢复
            materials = entry.get('overlay_codes', ())
            if msg_type == 20 or base_zone != Zone.MZONE or position >= len(materials):
                return 0
            return int(materials[position]) & 0x7fffffff
        if base_zone != Zone.GRAVE and position & Position.FACEDOWN:
            return 0
        return int(entry.get('code', 0)) & 0x7fffffff

    def refresh_selection_extra(self, query_card, *, reuse=False):
        """只校准本次询问涉及的对手额外区候选，额外库存不占用场面实体槽"""
        if self._transition_prompt_type not in PRIVATE_CARD_SELECTION_MSGS:
            return
        for action in self._transition_prompt_actions:
            if action.target_location_raw < 0:
                continue
            controller, zone, sequence, position = LocationInfo.decode(action.target_location_raw)
            if (controller != 1 - self.decision_player or zone != Zone.EXTRA or position & Position.FACEDOWN):
                continue
            if reuse and (controller, sequence) in self._selection_extra_codes:
                continue
            row = query_card(controller, zone, sequence) or {}
            faceup = row.get('pos', row.get('position', 0)) & Position.FACEUP
            self._selection_extra_codes[controller, sequence] = int(row.get('code', 0)) & 0x7fffffff if faceup else 0

    @staticmethod
    def _project_selection_action(action, viewer, msg_type, resolve_code):
        """用已校准的场面更新动作副本，原始回复和目标索引保持可提交"""
        if (action.target_location_raw >= 0 and
                action.operation_id in (ActionOperation.SELECT, ActionOperation.UNSELECT)):
            code = resolve_code(viewer, msg_type, action.target_location_raw, action.code)
            if code != action.code:
                action.code = code
                if msg_type == 20:
                    action.desc_str = f"Tribute {code} (value={action.context_value})"
                else:
                    verb = "Unselect" if action.operation_id == ActionOperation.UNSELECT else "Select"
                    action.desc_str = f"{verb} {code}"
        elif action.code:
            action.code = 0
        if action.macro_target_locations or action.macro_target_codes is not None:
            original_codes = action.macro_target_codes or ()
            action.macro_target_codes = [
                resolve_code(viewer, msg_type, location, original_codes[i] if i < len(original_codes) else 0)
                for i, location in enumerate(action.macro_target_locations or ())
            ]

    @staticmethod
    def _initial_chain_context(*, known=True):
        """区分从发动起完整接收的链节与中途重载后未包含的上下文"""
        return {
            'status_known': bool(known),
            'targets_known': bool(known),
            'confirmed': False,
            'solving': False,
            'solved': False,
            'activation_negated': False,
            'effect_disabled': False,
            'targets': [],
        }

    def _find_chain_context(self, chain_index):
        """按 Core 原始链号查找，已经处理的节点仍保留到连锁结束"""
        return next((item for item in self.chain_stack if item['ct'] == chain_index), None)

    def _reset_public_chain_facts(self):
        """重载只能恢复活动链，不能从当前区域倒推旧链的处理记录"""
        self.public_chain_facts = ((), ())
        self._resolving_moves = []
        self._pending_chain_facts = []

    def _publish_chain_facts(self):
        """链末发布处理窗口内的公开移动及明确无效，不推断效果成败或持续期"""
        self._resolving_moves.clear()
        if not self._pending_chain_facts:
            return
        rows = [{replace(row, count=1) if row.count != 1 else row: row.count for row in history}
                for history in self.public_chain_facts]
        for chain, audience, move in self._pending_chain_facts:
            source = chain['code'] & 0x7FFFFFFF
            if not source or chain['c'] not in (0, 1) or not chain['status_known']:
                continue
            flags = int(chain['solved']) | (int(chain['activation_negated']) << 1) | (int(chain['effect_disabled']) << 2)
            if move and flags != 1:
                continue
            fact = PublicChainFact(self.turn, chain['c'], source, chain['desc'], chain['effect_slot'], flags, *move)
            for seat, counts in enumerate(rows):
                if audience & (1 << seat):
                    # 同回合重复事实合并并移到末尾，旧快照持有不可变副本
                    counts[fact] = counts.pop(fact, 0) + 1
        self.public_chain_facts = tuple(
            tuple(fact if count == 1 else replace(fact, count=count) for fact, count in counts.items())
            for counts in rows
        )
        self._pending_chain_facts.clear()

    def _iter_chain_targets(self):
        """遍历活动链与最近公告的独立目标副本"""
        for item in self.chain_stack:
            yield from item.get('targets', ())
        yield from self.recent_chain_targets

    def _capture_chain_target(self, raw_location):
        """记录公告时的对象身份，可见性与后续位置分开保存"""
        controller, zone, sequence, position = LocationInfo.decode(raw_location)
        code = 0
        entry = None
        if controller in (0, 1) and (controller, zone & ~Zone.OVERLAY) not in self._chain_target_dirty_zones:
            entry = self.field_map[controller].get(zone & ~Zone.OVERLAY, {}).get(sequence)
            if entry is not None:
                if zone & Zone.OVERLAY:
                    overlays = entry.get('overlay_codes', entry.get('overlays', ()))
                    if 0 <= position < len(overlays):
                        code = int(overlays[position]) & 0x7FFFFFFF
                else:
                    code = int(entry.get('code', 0)) & 0x7FFFFFFF
        # 超量素材为公开信息，未知实体不从完整卡组构成反推身份
        public = bool(zone & Zone.OVERLAY) or self._is_public_event_location(raw_location)
        own_known = controller in (0, 1) and zone in (Zone.HAND, Zone.MZONE, Zone.SZONE, Zone.REMOVED, Zone.EXTRA)
        visibility = 0b11 if public else ((1 << controller) if own_known else 0)
        if zone == Zone.GRAVE:
            for viewer in (0, 1):
                if self.public_observation.grave_blocked(viewer):
                    visibility &= ~(1 << viewer)
        return {
            'announcement_location': int(raw_location),
            'current_location': int(raw_location),
            'code': code if visibility else 0,
            'visibility_mask': visibility if code else 0,
            'tracked': controller in (0, 1) and zone != 0,
        }

    def _refresh_chain_target_identities(self):
        """查询校准后补齐仍可追踪对象的可见身份，绝不从失联旧位置猜测"""
        for target in self._iter_chain_targets():
            if not target.get('tracked'):
                continue
            controller, zone, sequence, position = LocationInfo.decode(target['current_location'])
            base_zone = zone & ~Zone.OVERLAY
            if (controller, base_zone) in getattr(self, '_chain_target_queried_zones', ()):
                entry = self.field_map[controller].get(base_zone, {}).get(sequence)
                missing = entry is None
                if entry is not None and zone & Zone.OVERLAY:
                    missing = position >= len(entry.get('overlay_codes', entry.get('overlays', ())))
                if missing:
                    target['current_location'], target['tracked'] = -1, False
                    continue
            visible = self._capture_chain_target(target['current_location'])
            if visible['code']:
                if target['code'] and target['code'] != visible['code']:
                    # 查询只能证明现在的占位者，不能证明它继承旧对象的实例身份
                    target['current_location'], target['tracked'] = -1, False
                    continue
                target['code'] = visible['code']
                target['visibility_mask'] |= visible['visibility_mask']

    def _record_chain_targets(self, payload):
        """保存 MSG83 公开指示对象，不把 HintSelection 当作规则上的持久取对象关系"""
        if not payload or len(payload) != 1 + 4 * payload[0]:
            raise ValueError('invalid public chain target payload')
        locations = struct.unpack('<' + 'I' * payload[0], payload[1:])
        announced = [self._capture_chain_target(raw) for raw in locations]
        chain = self._find_chain_context(self.resolving_chain_index)
        if chain is None and self.chain_stack and not self.resolving_chain_index:
            chain = self.chain_stack[-1]
        if chain is None:
            # HintSelection 对组内卡片逐条公告，必须合并同一窗口内的 MSG83
            if self._recent_chain_targets_presented:
                self.recent_chain_targets = []
                self._recent_chain_targets_presented = False
            targets = self.recent_chain_targets
        else:
            self.recent_chain_targets = []
            targets = chain.setdefault('targets', [])
        for target in announced:
            # 重复公告同一可追踪实例只保留一份，失联旧对象不能与新占位者合并
            if any(old.get('tracked') and location_key(old['current_location']) == location_key(target['current_location'])
                   for old in targets):
                continue
            targets.append(target)

    def _invalidate_chain_target_zone(self, player, zone):
        """洗牌后保留曾公开的对象事实，停止断言它仍处在旧位置"""
        self._chain_target_dirty_zones.add((player, zone))
        for target in self._iter_chain_targets():
            if not target.get('tracked'):
                continue
            current = location_key(target['current_location'])
            if current[0] == player and current[1] == zone:
                target['current_location'] = -1
                target['tracked'] = False

    def _remap_chain_target_locations(self, mapping):
        """同时交换公开可追踪位置，空目标位置代表已经失联"""
        for target in self._iter_chain_targets():
            if not target.get('tracked'):
                continue
            raw = target['current_location']
            key = location_key(raw)
            for old, new_raw in mapping.items():
                material = key[:3] == (old[0], old[1] | Zone.OVERLAY, old[2]) and not old[1] & Zone.OVERLAY
                if key != old and not material:
                    continue
                if not new_raw:
                    target['current_location'] = -1
                    target['tracked'] = False
                elif material:
                    nc, nl, ns, _ = LocationInfo.decode(new_raw)
                    target['current_location'] = LocationInfo.encode(nc, nl | Zone.OVERLAY, ns, key[3])
                else:
                    target['current_location'] = int(new_raw)
                break

    def _move_chain_target_locations(self, old_raw, new_raw, *, code=0, public=False):
        """按公开移动平移目标位置，不把新占位卡继承为曾经公告的对象"""
        old, new = location_key(old_raw), location_key(new_raw)
        if old == new:
            return
        contiguous = (Zone.DECK, Zone.HAND, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA)
        # 连续区已平移的入区记录不能代替查询校准，期间不按序号补身份
        for key in (old, new):
            if key[0] in (0, 1) and key[1] in contiguous:
                self._chain_target_dirty_zones.add(key[:2])
        for target in self._iter_chain_targets():
            if not target.get('tracked'):
                continue
            raw = target['current_location']
            controller, zone, sequence, position = LocationInfo.decode(raw)
            key = location_key(raw)
            if key == old:
                if public and code:
                    target['code'] = int(code) & 0x7FFFFFFF
                    target['visibility_mask'] = 0b11
                # 原公告仍然有效，但它不能把一张已公开的牌持续钉在暗手牌或盖卡的新槽位
                hidden_exit = old[1] == Zone.HAND and (new[1] == Zone.DECK or
                    (new[1] in (Zone.MZONE, Zone.SZONE, Zone.EXTRA, Zone.REMOVED)
                     and not (int(new_raw) >> 24) & (Position.FACEUP | Position.REVEAL)))
                if new[1] == Zone.HAND or hidden_exit:
                    target['current_location'], target['tracked'] = -1, False
                    continue
                target['current_location'] = int(new_raw) if new[0] in (0, 1) and new[1] else -1
                target['tracked'] = target['current_location'] >= 0
                continue
            if not old[1] & Zone.OVERLAY and key[:3] == (old[0], old[1] | Zone.OVERLAY, old[2]):
                if new[0] in (0, 1) and new[1] in (Zone.MZONE, Zone.SZONE):
                    target['current_location'] = LocationInfo.encode(new[0], new[1] | Zone.OVERLAY, new[2], position)
                else:
                    target['current_location'], target['tracked'] = -1, False
                continue
            if old[1] & Zone.OVERLAY and key[:3] == old[:3] and position > old[3]:
                position -= 1
            elif old[1] in contiguous and key[:2] == old[:2] and sequence > old[2]:
                sequence -= 1
            if new[1] & Zone.OVERLAY and (controller, zone, sequence) == new[:3] and position >= new[3]:
                position += 1
            elif new[1] in contiguous and (controller, zone) == new[:2] and sequence >= new[2]:
                sequence += 1
            elif new[1] not in contiguous and key == new:
                target['current_location'], target['tracked'] = -1, False
                continue
            target['current_location'] = LocationInfo.encode(controller, zone, sequence, position)

    def _transition_state_digest(self):
        """生成事件边界使用的固定宽度公开资源摘要"""
        counts = []
        for player in (0, 1):
            for zone in TRANSITION_ZONE_ORDER:
                if zone == Zone.DECK:
                    value = self.public_observation.deck_counts[player]
                    if value is None:
                        value = len(self.p0_deck if player == 0 else self.p1_deck)
                elif zone == Zone.EXTRA:
                    value = self._reload_counts.get(player, {}).get(zone, len(self.p0_extra if player == 0 else self.p1_extra))
                elif zone == Zone.OVERLAY:
                    value = sum(
                        len(card.get('overlay_codes', card.get('overlays', [])))
                        for cards in self.field_map[player].values()
                        for card in cards.values()
                    )
                else:
                    value = self._reload_counts.get(player, {}).get(zone, len(self.field_map[player].get(zone, {})))
                counts.append(int(value))
        return TransitionStateDigest(
            lp_p0=int(self.my_lp),
            lp_p1=int(self.op_lp),
            zone_counts=tuple(counts),
            chain_depth=len(self.chain_stack),
        )

    def _is_public_event_location(self, raw_location):
        """判断动作位置是否已对双方公开，避免历史事件泄露隐藏卡"""
        if raw_location is None or int(raw_location) < 0:
            return False
        controller, location, sequence, position = LocationInfo.decode(
            int(raw_location)
        )
        location &= 0x7F
        if location == Zone.GRAVE:
            return True
        if location not in (Zone.MZONE, Zone.SZONE, Zone.REMOVED, Zone.EXTRA):
            return False
        entry = self.field_map.get(controller, {}).get(location, {}).get(sequence)
        if entry is not None:
            position = int(entry.get('pos', position))
        return bool(position & (Position.FACEUP | Position.REVEAL))

    @staticmethod
    def _response_matches_action(action, msg_type, response):
        """按 Core 缓冲合同比较响应，不把外部整数槽误当作多选字节槽"""
        from core_trajectory import canonical_response

        decision_bytes = bytes(getattr(action, 'decision_bytes', b'') or b'')
        try:
            if isinstance(response, memoryview):
                response = response.tobytes()
            if decision_bytes:
                expected = decision_bytes
            elif msg_type in (15, 20, 26):
                index = int(action.index)
                expected = -1 if index < 0 else bytes((1, index))
            elif msg_type in (18, 21, 22, 23, 24, 25):
                # 这些消息的基础候选不是可直接提交的完整响应
                return False
            elif getattr(action, 'decision_value', None) is not None:
                expected = int(action.decision_value)
            elif msg_type in (10, 11):
                expected = (int(action.index) << 16) | int(action.action_type)
            elif msg_type in (140, 141, 142):
                expected = int(action.desc_id)
            else:
                expected = int(action.index)
            return canonical_response(expected) == canonical_response(response)
        except (TypeError, ValueError, OverflowError, struct.error):
            return False

    def _selection_transition_action(self, msg_type, response):
        """从原询问直接恢复已提交的组合，只记录事件而不扩充策略候选池"""
        from core_trajectory import canonical_response
        from selection_protocol import CANCEL_RESPONSE, parse_selection_prompt, validate_selection_response

        payload = self._transition_prompt_payload
        try:
            raw = canonical_response(bytes(response) if isinstance(response, memoryview) else response)
            validate_selection_response(msg_type, payload, raw)
            visible_payload = project_selection_payload(msg_type, payload, self.selection_candidate_code)
            prompt = parse_selection_prompt(msg_type, visible_payload)
        except (TypeError, ValueError, OverflowError, struct.error):
            return None
        if raw[:4] == CANCEL_RESPONSE:
            return GameAction(action_type=msg_type, index=-1,
                              operation_id=int(ActionOperation.CANCEL),
                              cancelable=True, decision_bytes=CANCEL_RESPONSE)
        indices = list(raw[1:1 + raw[0]])
        if msg_type == 15:
            # 选卡是物理索引集合，重复卡仍保留不同索引，不扩展到排序消息
            indices.sort()
        mandatory = prompt.get('mandatory', [])
        cards = list(mandatory)
        cards.extend(prompt['candidates'][index] for index in indices[len(mandatory):])
        locations = [LocationInfo.encode(card['controller'], card['location'],
                                        card['sequence'], card.get('position', 0))
                     for card in cards]
        codes = [card['code'] & 0x7FFFFFFF for card in cards]
        values = [card.get('sum_value', card.get('release_value', 0)) for card in cards]
        return GameAction(
            action_type=msg_type, index=-1,
            operation_id=int(ActionOperation.MACRO_SELECT),
            target_location_raw=locations[0] if locations else -1,
            selection_min=prompt['minimum'], selection_max=prompt['maximum'],
            selection_count=len(cards), cancelable=prompt['cancelable'],
            context_value=prompt.get('target', 0), prompt_flags=prompt.get('mode', 0),
            prompt_value=len(mandatory),
            macro_targets=locations, macro_target_locations=locations,
            macro_target_codes=codes, macro_target_values=values,
            decision_bytes=bytes((raw[0],)) + bytes(indices),
        )

    def _resolve_transition_action(self, msg_type, response, action=None):
        """优先采用明确动作，外部响应按原询问恢复，歧义保持未知"""
        if action is not None:
            return action
        original_prompt = self._transition_prompt_type == int(msg_type)
        if original_prompt and msg_type in (15, 20, 23):
            recovered = self._selection_transition_action(msg_type, response)
            if recovered is not None:
                # 已记录候选的事件布局保持原样，精确重放不能改变目标排列
                matches = [candidate for candidate in self.current_valid_actions
                           if candidate.decision_bytes
                           and self._response_matches_action(candidate, msg_type, response)]
                if len(matches) == 1:
                    return matches[0]
                return recovered
            # 原选择约束不满足时不得借用裁剪池中的同形字节猜测身份
            candidate_pools = ()
        else:
            candidate_pools = ((self._transition_prompt_actions, self.current_valid_actions)
                               if original_prompt else (self.current_valid_actions,))
        for candidates in candidate_pools:
            matches = [candidate for candidate in candidates
                       if self._response_matches_action(candidate, msg_type, response)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                break
        prompt_operation = {
            15: ActionOperation.MACRO_SELECT,
            18: ActionOperation.PLACE,
            19: ActionOperation.SELECT,
            20: ActionOperation.MACRO_SELECT,
            21: ActionOperation.MACRO_SORT,
            22: ActionOperation.REMOVE_COUNTER,
            23: ActionOperation.MACRO_SELECT,
            24: ActionOperation.PLACE,
            25: ActionOperation.MACRO_SORT,
            26: ActionOperation.SELECT,
        }.get(int(msg_type), ActionOperation.DEFAULT)
        return GameAction(
            action_type=0,
            index=-1,
            operation_id=int(prompt_operation),
        )

    def begin_transition_event(self, actor, msg_type, response, action=None):
        """登记一个已经成功发给 Core 的模型、规则或外部动作"""
        if self.transition_recorder.has_pending_boundary:
            self.transition_recorder.finalize(self._transition_state_digest())
        resolved_action = self._resolve_transition_action(msg_type, response, action)
        if msg_type in PRIVATE_CARD_SELECTION_MSGS:
            resolved_action = copy(resolved_action)
            self._project_selection_action(resolved_action, actor, msg_type, self.selection_candidate_code)
        source_location = int(getattr(resolved_action, 'target_location_raw', -1))
        target_locations = list(
            getattr(resolved_action, 'macro_target_locations', None) or ()
        )
        if not target_locations and source_location >= 0:
            target_locations = [source_location]
        actor_mask = 1 << int(actor)
        source_visibility = (
            0b11 if self._is_public_event_location(source_location) else actor_mask
        )
        target_visibility = (
            0b11
            if target_locations
            and all(self._is_public_event_location(value) for value in target_locations)
            else actor_mask
        )
        event = self.transition_recorder.begin(
            actor=int(actor),
            turn_count=self.turn,
            phase_id=self.phase,
            prompt_type=int(msg_type),
            action=resolved_action,
            start_digest=self._transition_state_digest(),
            source_visibility_mask=source_visibility,
            target_visibility_mask=target_visibility,
        )
        self._note_prompt_response(int(actor), int(msg_type), response, resolved_action)
        return event

    def update(self, msg_type, msg_payload):
        """解析消息，更新状态 + 解析合法动作"""
        try:
            if self.audit_enabled:
                record_protocol_message(msg_type)
                record_protocol_coverage(
                    msg_type,
                    _protocol_coverage_category(msg_type),
                )
            stream = io.BytesIO(msg_payload)
            if msg_type != 1:
                self._selection_extra_codes.clear()
            self._update_prompt_context(msg_type, msg_payload)
            
            # --- 状态维护 ---
            if msg_type == 31:
                confirmation = parse_confirm_cards(msg_payload)
                visibility = confirm_visibility_mask(confirmation)
                shown = [{}, {}]
                for card in confirmation['cards']:
                    holder = card['controller']
                    if holder not in (0, 1):
                        continue
                    code = card['code'] & 0x7FFFFFFF
                    if card['location'] == Zone.DECK:
                        if code:
                            self.public_observation.set_deck_card(holder, card['sequence'], card['code'], visibility)
                    elif card['location'] == Zone.HAND and visibility & (1 << (1 - holder)):
                        # 序号仅在同一条展示消息内去重，绝不跨消息保存或关联手牌位置
                        shown[holder][card['sequence']] = code
                for holder in (0, 1):
                    self.public_observation.confirm_hand(holder, shown[holder].values())

            elif msg_type in [30, 42]:
                stream.read(1) # P
                count = struct.unpack('<B', stream.read(1))[0]
                for _ in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    c, l, s = struct.unpack('<BBB', stream.read(3))
                    if l == Zone.DECK:
                        self.public_observation.set_deck_card(c, s, code)

            elif msg_type == 32:
                player = msg_payload[0]
                self.public_observation.deck_cards[player].clear()
                self.public_observation.shuffle_hints(player, Zone.DECK)
                self._invalidate_chain_target_zone(player, Zone.DECK)
            elif msg_type in (33, 39):
                if msg_type == 33:
                    self.public_observation.set_hand_size(msg_payload[0], msg_payload[1])
                    # 洗牌破坏实例对应关系，同名副本也不能按旧位置继承入手时间
                    for card in self.field_map[msg_payload[0]].get(Zone.HAND, {}).values():
                        self._forget_instance_facts(card)
                else:
                    # 内核仅洗额外里侧区，不用报文中的卡密重建暗牌位置
                    zones = self.field_map[msg_payload[0]]
                    zones[Zone.EXTRA] = {
                        seq: card for seq, card in zones.get(Zone.EXTRA, {}).items()
                        if card.get('pos', 0) & Position.FACEUP
                    }
                self.public_observation.shuffle_hints(msg_payload[0], Zone.HAND if msg_type == 33 else Zone.EXTRA,
                                                     descriptions_reemitted=msg_type == 33)
                self._invalidate_chain_target_zone(msg_payload[0], Zone.HAND if msg_type == 33 else Zone.EXTRA)
            elif msg_type == 34:
                self.public_observation.deck_cards[msg_payload[0]].clear()
                self._invalidate_chain_target_zone(msg_payload[0], Zone.DECK)
            elif msg_type == 35:
                # 该特殊互换尚未维护完整状态，不能给旧位置保留确定的实例绑定
                self.public_observation.deck_cards[msg_payload[0]].clear()
                self.public_observation.deck_counts[msg_payload[0]] = None
                self._invalidate_chain_target_zone(msg_payload[0], Zone.DECK)
                self._invalidate_chain_target_zone(msg_payload[0], Zone.GRAVE)
                for card in self.field_map[msg_payload[0]].get(Zone.GRAVE, {}).values():
                    self._forget_instance_facts(card)
            elif msg_type == 161:
                # 换人后主卡组、额外及手牌来自新玩家，无法证明与原实体相同
                for zone in (Zone.HAND, Zone.EXTRA):
                    for card in self.field_map[msg_payload[0]].get(zone, {}).values():
                        self._forget_instance_facts(card)
            elif msg_type == 36:
                count = msg_payload[1]
                positions = struct.unpack('<' + 'I' * (2 * count), msg_payload[2:])
                self.public_observation.shuffle_set_hints(positions[:count], positions[count:])
                mapping = {location_key(old): new for old, new in zip(positions[:count], positions[count:])}
                self._remap_field_entries(mapping)
                self._remap_chain_target_locations(mapping)
                self._chain_target_dirty_zones.update(location_key(raw)[:2] for raw in positions if raw)
            elif msg_type == 37:
                self.public_observation.reverse_decks()
                self._invalidate_chain_target_zone(0, Zone.DECK)
                self._invalidate_chain_target_zone(1, Zone.DECK)
            elif msg_type == 38:
                self.public_observation.deck_top(*struct.unpack('<BBI', msg_payload))
            elif msg_type == 160:
                raw, kind, value, _ = parse_card_hint(msg_payload)
                self.public_observation.card_hint(raw, kind, value, self.turn)
            elif msg_type == 165:
                player, kind, desc = struct.unpack('<BBI', msg_payload)
                self.public_observation.player_hint(player, kind, desc, self.turn)
            elif msg_type == 120:
                # 只验证并交给事件历史；不增加人工奖励或伪造效果槽
                struct.unpack('<II', msg_payload)
            elif msg_type == 162:
                self._restore_public_snapshot(parse_reload_field(msg_payload))

            elif msg_type == 50: # MSG_MOVE (完美兼容超量素材)
                code, old_raw, new_raw, reason = struct.unpack('<IIII', stream.read(16))
                old_c, old_l, old_s, old_pos = LocationInfo.decode(old_raw)
                new_c, new_l, new_s, new_pos = LocationInfo.decode(new_raw)
                pure_code = code & 0x7FFFFFFF

                known_deck_card = self.public_observation.deck_cards[old_c].get(old_s) if old_c in (0, 1) and old_l == Zone.DECK else None
                self.public_observation.move_hints(old_raw, new_raw)

                # 暗目的地的全知线包可能仍有卡密，只能沿事前可证明的明来源恢复身份
                visible_code, audience = 0, 0
                faceup_zones = (Zone.MZONE, Zone.SZONE, Zone.REMOVED, Zone.EXTRA)
                grave_audience = (sum(1 << p for p in (0, 1) if not self.public_observation.grave_blocked(p))
                                  if Zone.GRAVE in (old_l, new_l) else 3)
                if pure_code and (new_l == Zone.GRAVE or new_l in faceup_zones and new_pos & Position.FACEUP):
                    visible_code, audience = pure_code, grave_audience if new_l == Zone.GRAVE else 3
                    # 仅记公开落点的效果移动，不以手牌真身、公告对象或旧位置反查卡密
                    if (self.resolving_chain_index and reason & 0x40 and grave_audience
                            and new_c in (0, 1) and not new_pos & Position.FACEDOWN):
                        chain = self._find_chain_context(self.resolving_chain_index)
                        if chain and chain['solving'] and not chain['solved'] and chain['status_known']:
                            old_seat = old_c if old_l and old_c in (0, 1) else -1
                            self._resolving_moves.append((chain, grave_audience, (pure_code, old_seat, old_l, new_c, new_l)))
                elif known_deck_card is not None:
                    visible_code, audience = known_deck_card.code, known_deck_card.visibility
                elif (old_c in (0, 1) and (old_c, old_l) not in self._chain_target_dirty_zones
                      and (old_l == Zone.GRAVE or old_l in faceup_zones and old_pos & (Position.FACEUP | Position.REVEAL))):
                    source = self.field_map[old_c].get(old_l, {}).get(old_s, {})
                    visible_code = int(source.get('code', 0)) & 0x7FFFFFFF
                    audience = grave_audience if old_l == Zone.GRAVE else 3
                self._move_chain_target_locations(old_raw, new_raw, code=visible_code, public=audience == 3)
                self.public_observation.move_deck_card(old_raw, new_raw, visible_code, bool(visible_code and audience), visibility=audience)
                if self._reload_counts:
                    for player, zone, delta in ((old_c, old_l, -1), (new_c, new_l, 1)):
                        if player in self._reload_counts and zone in self._reload_counts[player]:
                            self._reload_counts[player][zone] = max(0, self._reload_counts[player][zone] + delta)

                if (old_c, old_l) != (new_c, new_l):
                    self.loop_public_progress += 1
                    if old_l == Zone.HAND and old_c in (0, 1):
                        self.public_observation.leave_hand(old_c, visible_code if audience & (1 << (1 - old_c)) else 0)
                    if new_l == Zone.HAND and new_c in (0, 1):
                        self.public_observation.enter_hand(new_c, visible_code if audience & (1 << (1 - new_c)) else 0)

                # 以所在席位和区域界定入区，换格、翻面与同区排序不重新计时
                same_zone = (old_c, old_l) == (new_c, new_l)
                previous = self._get_field_entry(old_raw) if same_zone else None
                contiguous = (Zone.HAND, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA)

                # --- 1. 处理脱离旧位置 ---
                if old_l & 0x80: # 从超量素材区拔除
                    host_l = old_l & ~0x80
                    if old_c in [0, 1] and host_l != 0 and old_s in self.field_map[old_c][host_l]:
                        host = self.field_map[old_c][host_l][old_s]
                        # 素材层已移动，等待公开查询重建候选所用的层号和身份
                        host.pop('overlay_codes', None)
                        if 'overlays' in host and len(host['overlays']) > old_pos:
                            host['overlays'].pop(old_pos) # 拔除指定层的素材
                elif old_l in contiguous and old_c in (0, 1):
                    # 同名卡离场后按内核序号平移，稀疏区域移走未登记的牌也要处理
                    slots = self.field_map[old_c][old_l]
                    if slots:
                        self.field_map[old_c][old_l] = {
                            (seq - 1 if seq > old_s else seq): card
                            for seq, card in slots.items() if seq != old_s
                        }
                elif old_c in [0, 1] and old_l != 0 and old_s in self.field_map[old_c][old_l]:
                    del self.field_map[old_c][old_l][old_s] # 正常离场

                # --- 2. 处理进入新位置 ---
                if new_l & 0x80: # 塞入超量素材区 (底下的黑洞)
                    host_l = new_l & ~0x80
                    if new_c in [0, 1] and host_l != 0 and new_s in self.field_map[new_c][host_l]:
                        host = self.field_map[new_c][host_l][new_s]
                        host.pop('overlay_codes', None)
                        if 'overlays' not in host: host['overlays'] = []
                        host['overlays'].insert(new_pos, pure_code) # new_pos 被 C++ 挪用成了素材排序号
                elif new_c in [0, 1] and new_l != 0:
                    if new_l in contiguous:
                        # 通常在尾部追加，只有中间插入才需要给后续实例腾位
                        slots = self.field_map[new_c][new_l]
                        if slots and new_s <= max(slots):
                            self.field_map[new_c][new_l] = {
                                (seq + 1 if seq >= new_s else seq): card
                                for seq, card in slots.items()
                            }
                    entry = {
                        'code': code, 'pos': new_pos, 'owner': new_c,
                        'counters': 0, 'overlays': [], 'is_equipped': False # 附带三大盲区容器
                    }
                    if same_zone:
                        self.carry_zone_entry(previous, entry)
                    elif new_l != Zone.DECK:
                        entry['entered_zone_turn'] = self.turn
                    self.field_map[new_c][new_l][new_s] = entry

                # [上帝视角记牌器] 跟踪卡片进出卡组/额外
                # 剥离可能存在的异画/密码掩码，还原真实卡密
                pure_code = code & 0x7FFFFFFF
                if pure_code != 0:
                    # --- 主卡组变动 ---
                    if old_l == Zone.DECK and new_l != Zone.DECK:
                        target_deck = self.p0_deck if old_c == 0 else self.p1_deck
                        if pure_code in target_deck: target_deck.remove(pure_code)
                    elif new_l == Zone.DECK and old_l != Zone.DECK:
                        target_deck = self.p0_deck if new_c == 0 else self.p1_deck
                        target_deck.append(pure_code)
                    
                    # --- 额外卡组变动 ---
                    if old_l == Zone.EXTRA and new_l != Zone.EXTRA:
                        target_extra = self.p0_extra if old_c == 0 else self.p1_extra
                        if pure_code in target_extra: target_extra.remove(pure_code)
                    elif new_l == Zone.EXTRA and old_l != Zone.EXTRA:
                        target_extra = self.p0_extra if new_c == 0 else self.p1_extra
                        target_extra.append(pure_code)

            elif msg_type == 53: # POS_CHANGE
                code, c, l, s, prev, new_pos = struct.unpack('<IBBBB B', stream.read(9))
                if prev != new_pos and l in (Zone.MZONE, Zone.SZONE):
                    self.loop_public_progress += 1
                if s in self.field_map[c][l]: self.field_map[c][l][s]['pos'] = new_pos
                pure_code = code & 0x7FFFFFFF
                for target in self._iter_chain_targets():
                    if target.get('tracked') and location_key(target['current_location'])[:3] == (c, l, s):
                        target['current_location'] = LocationInfo.encode(c, l, s, new_pos)
                        if new_pos & (Position.FACEUP | Position.REVEAL) and pure_code:
                            target['code'], target['visibility_mask'] = pure_code, 0b11

            elif msg_type == 55: # SWAP：两张实例同时交换，不串行覆盖提示
                _, first, _, second = struct.unpack('<IIII', msg_payload)
                self.public_observation.remap_hints({location_key(first): location_key(second), location_key(second): location_key(first)})
                mapping = {location_key(first): second, location_key(second): first}
                self._remap_field_entries(mapping)
                self._remap_chain_target_locations(mapping)
                self._chain_target_dirty_zones.update((location_key(first)[:2], location_key(second)[:2]))

            elif msg_type == 56: # FIELD_DISABLED
                mask = struct.unpack('<I', stream.read(4))[0]
                self.loop_public_progress += int(mask != self.disabled_field_mask)
                self.disabled_field_mask = mask

            elif msg_type == 70: # MSG_CHAINING (严格匹配 C++ 的 16 字节)
                code = struct.unpack('<I', stream.read(4))[0]
                info_loc = struct.unpack('<I', stream.read(4))[0] # 卡片当前位置
                tc = struct.unpack('<B', stream.read(1))[0]      # 触发控制者
                tl = struct.unpack('<B', stream.read(1))[0]      # 触发区域
                ts = struct.unpack('<B', stream.read(1))[0]      # 触发编号
                desc = struct.unpack('<I', stream.read(4))[0]   # 效果描述
                ct = struct.unpack('<B', stream.read(1))[0]      # 连锁序号 (Chain Link X)
                hc, hl, hs, hp = LocationInfo.decode(info_loc)
                self.recent_chain_targets = []

                # 只接受 Lua 对象级精确绑定，desc 低位不是效果创建顺序
                effect_slot_idx = resolve_runtime_effect_slot(code, desc)
                if effect_slot_idx is not None:
                    # 已用标记属于效果处理卡当前实体，而不是可能已经不同的触发位置
                    if hc in [0, 1] and hs in self.field_map[hc].get(hl, {}):
                        current_mask = self.field_map[hc][hl][hs].get('used_effect_mask', 0)
                        self.field_map[hc][hl][hs]['used_effect_mask'] = current_mask | (1 << effect_slot_idx)
                
                # 公开的发动事实按触发席位登记，发动后离场或被无效均不抹去这次记录
                printed = code & 0x7FFFFFFF
                if printed and tc in (0, 1):
                    flags, slots = self.turn_activations.get((tc, printed), (0, 0))
                    flags |= 3 if flags & 1 else 1
                    if effect_slot_idx is not None and 0 <= effect_slot_idx < 8:
                        slots |= 1 << effect_slot_idx
                    else:
                        flags |= 4
                    self.turn_activations[tc, printed] = (flags, slots)

                # 压入堆栈记事本
                self.chain_stack.append({
                    'code': code,
                    'hc': hc,
                    'hl': hl,
                    'hs': hs,
                    'hp': hp,
                    'c': tc,
                    'l': tl,
                    's': ts,
                    'desc': desc,
                    'effect_slot': -1 if effect_slot_idx is None else effect_slot_idx,
                    'ct': ct,
                    **self._initial_chain_context(),
                })
                self.loop_public_progress += 1
                if self.audit_enabled:
                    record_protocol_chain(
                        code=code,
                        desc=desc,
                        chain_index=ct,
                        chain_depth=len(self.chain_stack),
                        handler_controller=hc,
                        handler_location=hl,
                        handler_sequence=hs,
                        trigger_controller=tc,
                        trigger_location=tl,
                        trigger_sequence=ts,
                    )
                # 压入历史记事本 (最近发生的在最前面)
                self.history_stack.insert(0, {
                    'code': code,
                    'effect_slot': -1 if effect_slot_idx is None else effect_slot_idx,
                })
                # 保持记忆容量为 8
                if len(self.history_stack) > 8:
                    self.history_stack.pop()

            elif msg_type in (71, 72, 73, 75, 76):
                chain_index, = struct.unpack('<B', msg_payload)
                chain = self._find_chain_context(chain_index)
                if msg_type == 72:
                    # 未等到对应 73 的移动不能串到下一链节
                    self._resolving_moves.clear()
                    self.resolving_chain_index = chain_index
                    for previous in self.chain_stack:
                        previous['solving'] = False
                if chain is not None:
                    # 75 和 76 指明被无效的链号，可能并非正在处理的链节，75 后也可能没有 73
                    if msg_type in (75, 76) and not (chain['activation_negated'] or chain['effect_disabled']):
                        self._pending_chain_facts.append((chain, 3, ()))
                    if msg_type == 71:
                        chain['confirmed'] = True
                    elif msg_type == 72:
                        chain['solving'] = True
                    elif msg_type == 73:
                        if chain['solving']:
                            self._pending_chain_facts.extend(self._resolving_moves)
                            self._resolving_moves.clear()
                        chain['solving'], chain['solved'] = False, True
                    elif msg_type == 75:
                        chain['activation_negated'] = True
                    else:
                        chain['effect_disabled'] = True

            elif msg_type == 74: # MSG_CHAIN_END (C++ 发送 0 字节，直接清空堆栈)
                self.transition_recorder.mark_resource_boundary(msg_type, self._transition_state_digest)
                self._publish_chain_facts()
                self.chain_stack.clear()
                self.resolving_chain_index = 0
                self.recent_chain_targets = []

            elif msg_type == 83:
                self._record_chain_targets(msg_payload)

            elif msg_type == 90: # DRAW (抽卡)
                #  [录像修复 B] 记录抽卡到手牌！
                p = struct.unpack('<B', stream.read(1))[0]
                count = struct.unpack('<B', stream.read(1))[0]
                if count:
                    self.loop_public_progress += 1
                    # 抽卡不逐张发送 MOVE，旧卡组位置不能继续绑定后来补入的卡
                    self._invalidate_chain_target_zone(p, Zone.DECK)
                hand_start = self._reload_counts.get(p, {}).get(Zone.HAND, len(self.field_map[p][Zone.HAND]))
                known_draws = self.public_observation.draw(p, count, hand_start)
                if self._reload_counts:
                    self._reload_counts[p][Zone.DECK] = max(0, self._reload_counts[p][Zone.DECK] - count)
                    self._reload_counts[p][Zone.HAND] += count
                for draw_index in range(count):
                    raw_code = struct.unpack('<I', stream.read(4))[0]
                    code = raw_code & 0x7FFFFFFF
                    previous = known_draws[draw_index] if draw_index < len(known_draws) else None
                    visible = code if raw_code & 0x80000000 else (
                        previous.code if previous is not None and previous.visibility & (1 << (1 - p)) else 0)
                    self.public_observation.enter_hand(p, visible)
                    # 起手在首个新回合消息前入手，记为第 0 回合，快照恢复后按已知手牌总数追加
                    self.field_map[p][Zone.HAND][hand_start + draw_index] = {
                        'code': code, 'pos': 0, 'owner': p, 'counters': 0, 'overlays': [],
                        'is_equipped': False, 'entered_zone_turn': self.turn,
                    }
                    
                    # [上帝视角记牌器] 抽卡等同于离开主卡组
                    pure_code = code & 0x7FFFFFFF
                    target_deck = self.p0_deck if p == 0 else self.p1_deck
                    if pure_code in target_deck:
                        target_deck.remove(pure_code)

            elif msg_type in [91, 92, 94, 100]: # 伤害 / 回复 / LP直接更新 / 支付LP
                # [录像修复 A] 加上 '<' 强制对齐，并监听 91 和 92！
                p, val = struct.unpack('<BI', stream.read(5))
                previous_lp = self.my_lp if p == 0 else self.op_lp
                if p == 0:
                    if msg_type == 91: self.my_lp = max(0, self.my_lp - val)
                    elif msg_type == 92: self.my_lp += val
                    elif msg_type == 100: self.my_lp = max(0, self.my_lp - val)
                    else: self.my_lp = val
                else:
                    if msg_type == 91: self.op_lp = max(0, self.op_lp - val)
                    elif msg_type == 92: self.op_lp += val
                    elif msg_type == 100: self.op_lp = max(0, self.op_lp - val)
                    else: self.op_lp = val
                self.loop_public_progress += int(previous_lp != (self.my_lp if p == 0 else self.op_lp))

            # [新增] 指示物雷达 (101: 加, 102: 减)
            elif msg_type == 101: 
                ctype, c, l, s, count = struct.unpack('<HBBBH', stream.read(7))
                self.loop_public_progress += int(count > 0)
                if c in [0,1] and s in self.field_map[c].get(l, {}):
                    self.field_map[c][l][s]['counters'] = self.field_map[c][l][s].get('counters', 0) + count

            elif msg_type == 102: 
                ctype, c, l, s, count = struct.unpack('<HBBBH', stream.read(7))
                self.loop_public_progress += int(count > 0)
                if c in [0,1] and s in self.field_map[c].get(l, {}):
                    self.field_map[c][l][s]['counters'] = max(0, self.field_map[c][l][s].get('counters', 0) - count)
                    
            # [修正] 真正的装备雷达 MSG_EQUIP (93)
            elif msg_type == 93:
                equip_raw = struct.unpack('<I', stream.read(4))[0] # 装备卡的位置
                tgt_raw = struct.unpack('<I', stream.read(4))[0]   # 被装备怪兽的位置
                equip_info = self._get_field_entry(equip_raw)
                target_info = self._get_field_entry(tgt_raw)
                if equip_info is not None:
                    equip_info['equip_target'] = tgt_raw
                if target_info is not None:
                    target_info['is_equipped'] = True

            elif msg_type == 95: # UNEQUIP
                equip_raw = struct.unpack('<I', stream.read(4))[0]
                equip_info = self._get_field_entry(equip_raw)
                if equip_info is not None:
                    equip_info['equip_target'] = 0

            elif msg_type in (96, 97): # CARD_TARGET / CANCEL_TARGET
                source_raw = struct.unpack('<I', stream.read(4))[0]
                target_raw = struct.unpack('<I', stream.read(4))[0]
                source_info = self._get_field_entry(source_raw)
                if source_info is not None:
                    targets = list(source_info.get('target_locations', []))
                    if msg_type == 96 and target_raw not in targets:
                        targets.append(target_raw)
                    elif msg_type == 97 and target_raw in targets:
                        targets.remove(target_raw)
                    source_info['target_locations'] = targets
            
            elif msg_type == 40:
                turn_player = struct.unpack('<B', stream.read(1))[0]
                if turn_player not in (0, 1):
                    raise ValueError(f"MSG_NEW_TURN player must be 0 or 1, got {turn_player}")
                self.transition_recorder.mark_resource_boundary(msg_type, self._transition_state_digest)
                self.turn += 1
                self.turn_activations.clear()
                self._resolving_moves.clear()
                self._pending_chain_facts.clear()
                self.public_chain_facts = tuple(
                    tuple(row for row in history if row.turn == self.turn - 1)
                    for history in self.public_chain_facts
                )
                self.turn_player = turn_player
                if self.starting_player == -1:
                    self.starting_player = turn_player
                self.player_turn_counts[turn_player] += 1
                # [新增] 换回合时，清空全场的一回合一次记忆
                for p in [0, 1]:
                    for loc in self.field_map[p]:
                        for seq in self.field_map[p][loc]:
                            self.field_map[p][loc][seq]['used_effect_mask'] = 0

            elif msg_type == 41:
                phase = struct.unpack('<H', stream.read(2))[0]
                self.loop_public_progress += int(phase != self.phase)
                self.phase = phase
            elif msg_type in (61, 63, 65, 110):
                # 召唤成功或实际攻击宣言是双方可见的进展，即使下次询问时场面相同
                self.loop_public_progress += 1

            # 决策边界先登记，普通 Core 消息则归入当前转移事件
            if msg_type == 1:
                self.transition_recorder.mark_boundary(TransitionBoundary.RETRY)
            elif msg_type == 5:
                self.transition_recorder.mark_boundary(TransitionBoundary.TERMINAL)
                self.transition_recorder.finalize(self._transition_state_digest())
            elif msg_type in _DECISION_MESSAGES:
                # 无候选询问只自动应答，不额外切分学习事件和折扣区间
                if not is_empty_chain_prompt(msg_type, msg_payload):
                    self.transition_recorder.mark_boundary(TransitionBoundary.NEXT_DECISION)
            else:
                self.transition_recorder.observe_message(
                    msg_type,
                    bytes(msg_payload),
                    len(self.chain_stack),
                )

            # --- 动作空间解析 (Action Parsing) ---
            # 如果是交互消息，解析出 valid_actions
            if msg_type in [10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 140, 141, 142, 143]:
                self.active_player = decision_player_from_message(msg_type, msg_payload)
                if self.active_player not in (0, 1):
                    raise ValueError(
                        f"interaction player must be 0 or 1, got {self.active_player}"
                    )
                self.decision_player = self.active_player
                self._parse_valid_actions(msg_type, stream)
                self._bind_action_effect_slots()
                # 基础动作独立保留，宏池裁剪和快照实体重映射不能改写已提交动作的来源
                self._transition_prompt_type = int(msg_type)
                self._transition_prompt_payload = bytes(msg_payload)
                self._transition_prompt_actions = tuple(copy(action) for action in self.current_valid_actions)
            # 绝对不要在收到 MSG_RETRY (1) 时清空动作列表
            # 否则重演时无法用上一次的选项去验证人类的修正点击
            elif msg_type != 1:
                self.current_valid_actions = []
                self.decision_player = -1
                self._transition_prompt_type = 0
                self._transition_prompt_payload = b''
                self._transition_prompt_actions = ()

        except Exception as e:
            print(f"⚠️ [GameState] update消息解析失败: {e}")
            # 抛出异常，击毙这局烂尾游戏
            raise RuntimeError(f"GameState 解析错位，拒绝产生幻觉: {e}")

    def _bind_action_effect_slots(self):
        """把带卡号与 desc 的合法动作绑定到 Lua 代码语义槽"""
        for action in self.current_valid_actions:
            slot_index = resolve_runtime_effect_slot(
                getattr(action, 'code', 0),
                getattr(action, 'desc_id', 0),
            )
            action.effect_slot = -1 if slot_index is None else slot_index

    def _parse_valid_actions(self, msg_type, stream):
        """
        解析交互消息，生成 GameAction 列表
        """
        self.current_valid_actions = []
        stream.seek(0)
        if msg_type in PRIVATE_CARD_SELECTION_MSGS:
            stream = io.BytesIO(project_selection_payload(msg_type, stream.read(), self.selection_candidate_code))
        
        try:
            # 1. MSG_SELECT_IDLECMD (11)
            if msg_type == 11:
                # 尝试读取 Player，读不到就直接退出
                b = stream.read(1)
                if not b: return 
                
                action_types = [0, 1, 2, 3, 4, 5]
                
                for at in action_types:
                    b = stream.read(1)
                    if not b: break # <--- [修改] 读不到就停，别报错
                    count = struct.unpack('<B', b)[0]
                    
                    need_bytes = 11 if at == 5 else 7
                    for i in range(count):
                        # 预读检查
                        raw_bytes = stream.read(need_bytes)
                        if len(raw_bytes) < need_bytes: break # <--- [修改] 数据不够也停
                        
                        # 手动解包
                        if at == 5:
                            code = struct.unpack('<I', raw_bytes[0:4])[0]
                            c = struct.unpack('<B', raw_bytes[4:5])[0]
                            l = struct.unpack('<B', raw_bytes[5:6])[0]
                            s = struct.unpack('<B', raw_bytes[6:7])[0]
                            desc = struct.unpack('<I', raw_bytes[7:11])[0]
                        else:
                            code = struct.unpack('<I', raw_bytes[0:4])[0]
                            c = struct.unpack('<B', raw_bytes[4:5])[0]
                            l = struct.unpack('<B', raw_bytes[5:6])[0]
                            s = struct.unpack('<B', raw_bytes[6:7])[0]
                            desc = 0

                        field_only = bool(code & 0x80000000)
                        code &= 0x7FFFFFFF
                        response_value = (i << 16) | at

                        loc_raw = LocationInfo.encode(c, l, s, 0)
                        self.current_valid_actions.append(
                            GameAction(
                                action_type=at,
                                index=i,
                                target_entity_idx=loc_raw,
                                desc_id=desc,
                                desc_str=f"{_IDLE_COMMAND_LABELS[at]} {code}",
                                code=code,
                                operation_id=int(_IDLE_COMMAND_OPERATIONS[at]),
                                summon_method_id=int(
                                    _IDLE_COMMAND_SUMMON_METHODS[at]
                                ),
                                response_value=response_value,
                                target_location_raw=loc_raw,
                                prompt_flags=int(field_only),
                            )
                        )
                
                # Phase Buttons (尝试读取)
                # 能读几个是几个，绝对不报错
                bp = 0; ep = 0
                b = stream.read(1)
                if b: bp = struct.unpack('<B', b)[0]
                
                b = stream.read(1)
                if b: ep = struct.unpack('<B', b)[0]
                
                b = stream.read(1)
                can_shuffle = struct.unpack('<B', b)[0] if b else 0

                # 在完整候选表中预留合法阶段出口，超额动作后移，内核编号不变
                if bp:
                    self.current_valid_actions.insert(MAX_ACTIONS - 1 - bool(ep), GameAction(
                        action_type=6,
                        index=0,
                        desc_str="To BP",
                        operation_id=int(ActionOperation.PHASE),
                        response_value=6,
                    ))
                if ep:
                    self.current_valid_actions.insert(MAX_ACTIONS - 1, GameAction(
                        action_type=7,
                        index=0,
                        desc_str="To EP",
                        operation_id=int(ActionOperation.PHASE),
                        response_value=7,
                    ))
                if can_shuffle:
                    self.current_valid_actions.append(GameAction(
                        action_type=8,
                        index=0,
                        desc_str="Shuffle Hand",
                        operation_id=int(ActionOperation.SHUFFLE),
                        response_value=8,
                    ))

            # 2. MSG_SELECT_CHAIN (16)
            elif msg_type == 16:
                prompt = parse_chain_prompt(stream.read())
                count = len(prompt['candidates'])
                spe_count = prompt['special_count']
                hint_timing = prompt['hint_timing']
                opponent_hint_timing = prompt['opponent_hint_timing']

                for i, candidate in enumerate(prompt['candidates']):
                    code = candidate['code']
                    loc_val = candidate['location']
                    desc = candidate['desc']
                    
                    act = GameAction(
                        action_type=16,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_id=desc,
                        desc_str=f"Chain {code}",
                        code=code,
                        operation_id=int(ActionOperation.CHAIN),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_count=count,
                        cancelable=False,
                        context_value=spe_count,
                        prompt_flags=(candidate['effect_mode']
                                      | (int(candidate['forced']) << 8)),
                        prompt_value=hint_timing,
                        prompt_value2=opponent_hint_timing,
                    )
                    self.current_valid_actions.append(act)

                # 随包 Core 仅在所有候选都非强制时接受 -1
                if not prompt['forced']:
                    for action in self.current_valid_actions:
                        action.cancelable = True
                    self.current_valid_actions.insert(MAX_ACTIONS - 1, GameAction(
                        action_type=16,
                        index=-1,
                        desc_str="Cancel",
                        operation_id=int(ActionOperation.CANCEL),
                        selection_count=count,
                        cancelable=True,
                        context_value=spe_count,
                        prompt_value=hint_timing,
                        prompt_value2=opponent_hint_timing,
                    ))
                
                return True

            # 3. MSG_SELECT_CARD (15)
            # 结构: P + Cancelable + Min + Max + Count + List(Code4+Loc4)
            elif msg_type == 15:
                stream.read(1) # P
                can_cancel = struct.unpack('<B', stream.read(1))[0]
                min_count = struct.unpack('<B', stream.read(1))[0]
                max_count = struct.unpack('<B', stream.read(1))[0]
                count = struct.unpack('<B', stream.read(1))[0]
                
                for i in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    loc_val = struct.unpack('<I', stream.read(4))[0]
                    
                    act = GameAction(
                        action_type=15,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=f"Select {code}",
                        code=code,
                        operation_id=int(ActionOperation.SELECT),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=1,
                        cancelable=bool(can_cancel),
                    )
                    self.current_valid_actions.append(act)

                if can_cancel:
                    self.current_valid_actions.append(GameAction(
                        action_type=15,
                        index=-1,
                        desc_str="Cancel",
                        operation_id=int(ActionOperation.CANCEL),
                        selection_min=min_count,
                        selection_max=max_count,
                        cancelable=bool(can_cancel),
                    ))

            # 4. MSG_SELECT_TRIBUTE (20)
            # 结构与 Type 15 同为 8 字节候选，但末字节是解放值而不是表示形式
            elif msg_type == 20:
                stream.read(1) # P
                can_cancel = struct.unpack('<B', stream.read(1))[0]
                min_value = struct.unpack('<B', stream.read(1))[0]
                max_count = struct.unpack('<B', stream.read(1))[0]
                count = struct.unpack('<B', stream.read(1))[0]

                for i in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    controller = struct.unpack('<B', stream.read(1))[0]
                    location = struct.unpack('<B', stream.read(1))[0]
                    sequence = struct.unpack('<B', stream.read(1))[0]
                    release_value = struct.unpack('<B', stream.read(1))[0]
                    loc_val = LocationInfo.encode(controller, location, sequence, 0)
                    self.current_valid_actions.append(GameAction(
                        action_type=20,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=f"Tribute {code} (value={release_value})",
                        code=code,
                        operation_id=int(ActionOperation.SELECT),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_min=min_value,
                        selection_max=max_count,
                        selection_count=1,
                        cancelable=bool(can_cancel),
                        context_value=release_value,
                        macro_target_values=[release_value],
                    ))

                if can_cancel:
                    self.current_valid_actions.append(GameAction(
                        action_type=20,
                        index=-1,
                        desc_str="Cancel",
                        operation_id=int(ActionOperation.CANCEL),
                        selection_min=min_value,
                        selection_max=max_count,
                        cancelable=True,
                    ))

            # 5. MSG_SELECT_SUM (23)
            # 必选卡由 Core 自动纳入结果，Pass1 只评价仍可选择的素材
            elif msg_type == 23:
                mode = struct.unpack('<B', stream.read(1))[0]
                stream.read(1) # P
                target_value = struct.unpack('<I', stream.read(4))[0]
                min_count = struct.unpack('<B', stream.read(1))[0]
                max_count = struct.unpack('<B', stream.read(1))[0]
                must_count = struct.unpack('<B', stream.read(1))[0]

                for _ in range(must_count):
                    stream.read(11)

                count = struct.unpack('<B', stream.read(1))[0]
                for i in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    controller = struct.unpack('<B', stream.read(1))[0]
                    location = struct.unpack('<B', stream.read(1))[0]
                    sequence = struct.unpack('<B', stream.read(1))[0]
                    sum_value = struct.unpack('<I', stream.read(4))[0]
                    loc_val = LocationInfo.encode(controller, location, sequence, 0)
                    self.current_valid_actions.append(GameAction(
                        action_type=23,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=f"Sum Material {code} (value={sum_value})",
                        code=code,
                        operation_id=int(ActionOperation.SELECT),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=1,
                        context_value=target_value,
                        prompt_flags=mode,
                        prompt_value=must_count,
                        macro_target_values=[sum_value],
                    ))
            
            # 6. MSG_SELECT_BATTLECMD (10)
            elif msg_type == 10:
                stream.read(1) # Player
                
                # --- A. Activatable (发动效果) ---
                # C++: write_buffer8(core.select_chains.size())
                count = struct.unpack('<B', stream.read(1))[0]
                
                for i in range(count):
                    # C++ 结构 (11 字节): 
                    # Code(4) + Controler(1) + Location(1) + Sequence(1) + Desc(4)
                    code = struct.unpack('<I', stream.read(4))[0]
                    c = struct.unpack('<B', stream.read(1))[0]
                    l = struct.unpack('<B', stream.read(1))[0]
                    s = struct.unpack('<B', stream.read(1))[0]
                    desc = struct.unpack('<I', stream.read(4))[0]
                    
                    # 编码位置 -> Entity ID
                    loc_raw = LocationInfo.encode(c, l, s, 0)
                    
                    # [修正] action_type 必须是 0 (C++ t=0)
                    self.current_valid_actions.append(
                        GameAction(
                            action_type=0,
                            index=i,
                            target_entity_idx=loc_raw,
                            desc_id=desc,
                            code=code,
                            operation_id=int(ActionOperation.ACTIVATE),
                            target_location_raw=loc_raw,
                        )
                    )

                # --- B. Attackable (攻击宣言) ---
                # C++: write_buffer8(core.attackable_cards.size())
                count_atk = struct.unpack('<B', stream.read(1))[0]
                
                for i in range(count_atk):
                    # C++ 结构 (8 字节):
                    # Code(4) + Controler(1) + Location(1) + Sequence(1) + Direct(1)
                    code = struct.unpack('<I', stream.read(4))[0]
                    c = struct.unpack('<B', stream.read(1))[0]
                    l = struct.unpack('<B', stream.read(1))[0]
                    s = struct.unpack('<B', stream.read(1))[0]
                    direct = struct.unpack('<B', stream.read(1))[0]
                    
                    # 编码位置 -> Entity ID
                    loc_raw = LocationInfo.encode(c, l, s, 0)
                    
                    # [修正] action_type 必须是 1 (C++ t=1)
                    desc_str = "Direct Attack" if direct else f"Attack {code}"
                    self.current_valid_actions.append(
                        GameAction(
                            action_type=1,
                            index=i,
                            target_entity_idx=loc_raw,
                            desc_str=desc_str,
                            code=code,
                            operation_id=int(
                                ActionOperation.DIRECT_ATTACK
                                if direct
                                else ActionOperation.ATTACK
                            ),
                            response_value=int(bool(direct)),
                            target_location_raw=loc_raw,
                        )
                    )

                # --- C. Phase Transition ---
                m2 = struct.unpack('<B', stream.read(1))[0]
                ep = struct.unpack('<B', stream.read(1))[0]
                
                # [修正] M2=2, EP=3 (C++ t=2, t=3)
                # 在完整候选表中预留合法阶段出口，超额动作后移，内核编号不变
                if m2:
                    self.current_valid_actions.insert(MAX_ACTIONS - 1 - bool(ep), GameAction(
                        action_type=2,
                        index=0,
                        desc_str="To M2",
                        operation_id=int(ActionOperation.PHASE),
                    ))
                if ep:
                    self.current_valid_actions.insert(MAX_ACTIONS - 1, GameAction(
                        action_type=3,
                        index=0,
                        desc_str="To EP",
                        operation_id=int(ActionOperation.PHASE),
                    ))

            # 5. MSG_SELECT_YESNO (13) / EFFECTYN (12)
            elif msg_type == 12:
                # 固定公开 Core 载荷为玩家、卡密、四字节位置和描述编号，共 13 字节
                _, code, c, l, s, _position, desc = struct.unpack(
                    '<BIBBBBI', stream.read(13)
                )
                
                # 关键：绑定卡片位置,让 AI 知道是哪张卡在问
                loc_raw = LocationInfo.encode(c, l, s, 0)
                
                # Index 1=Yes, 0=No
                self.current_valid_actions.append(
                    GameAction(
                        action_type=msg_type,
                        index=1,
                        target_entity_idx=loc_raw,
                        desc_id=desc,
                        desc_str="Yes",
                        code=code,
                        operation_id=int(ActionOperation.YES),
                        response_value=1,
                        target_location_raw=loc_raw,
                    )
                )
                self.current_valid_actions.append(
                    GameAction(
                        action_type=msg_type,
                        index=0,
                        target_entity_idx=loc_raw,
                        desc_id=desc,
                        desc_str="No",
                        code=code,
                        operation_id=int(ActionOperation.NO),
                        response_value=0,
                        target_location_raw=loc_raw,
                    )
                )

            elif msg_type == 13:
                # [C++源码证实] 无卡片实体，通用询问
                # 结构: P(1) + Desc(4)
                stream.read(1)
                desc = struct.unpack('<I', stream.read(4))[0]
                # target_entity_idx = -1
                self.current_valid_actions.append(GameAction(
                    action_type=msg_type,
                    index=1,
                    desc_id=desc,
                    desc_str="Yes",
                    operation_id=int(ActionOperation.YES),
                    response_value=1,
                ))
                self.current_valid_actions.append(GameAction(
                    action_type=msg_type,
                    index=0,
                    desc_id=desc,
                    desc_str="No",
                    operation_id=int(ActionOperation.NO),
                    response_value=0,
                ))

            # 6. MSG_SELECT_OPTION (14)
            elif msg_type == 14:
                stream.read(1) # P
                count = struct.unpack('<B', stream.read(1))[0]
                for i in range(count):
                    description = struct.unpack('<I', stream.read(4))[0]
                    self.current_valid_actions.append(GameAction(
                        action_type=14,
                        index=i,
                        desc_id=description,
                        desc_str=f"Option {i}: {description}",
                        operation_id=int(ActionOperation.OPTION),
                        response_value=i,
                        selection_count=count,
                    ))

            # 7. MSG_SELECT_POSITION (19)
            elif msg_type == 19:
                stream.read(1) # P
                code = struct.unpack('<I', stream.read(4))[0]
                mask = struct.unpack('<B', stream.read(1))[0]
                # 0x1:ATK, 0x2:ATK_down(N/A), 0x4:DEF, 0x8:DEF_down
                position_actions = (
                    (0x1, ActionOperation.POSITION_ATTACK, "ATK"),
                    (0x2, ActionOperation.POSITION_ATTACK_DOWN, "ATK_Down"),
                    (0x4, ActionOperation.POSITION_DEFENSE, "DEF"),
                    (0x8, ActionOperation.POSITION_SET, "Set"),
                )
                for position, operation, description in position_actions:
                    if mask & position:
                        self.current_valid_actions.append(GameAction(
                            action_type=19,
                            index=position,
                            desc_str=description,
                            code=code,
                            operation_id=int(operation),
                            response_value=position,
                        ))

            # 8. MSG_SELECT_PLACE (18) / DISFIELD (24)
            elif msg_type in [18, 24]:
                stream.read(1); count = struct.unpack('<B', stream.read(1))[0]
                mask = struct.unpack('<I', stream.read(4))[0]
                for i in range(32):
                    if not (mask & (1 << i)):
                        self.current_valid_actions.append(GameAction(
                            action_type=msg_type,
                            index=i,  # 修复：直接传 i
                            desc_id=i,
                            desc_str=f"Place Grid {i}",
                            operation_id=int(ActionOperation.PLACE),
                            response_value=i,
                            selection_min=count,
                            selection_max=count,
                            selection_count=1,
                        ))

            # 9. MSG_SORT_CHAIN (21) / MSG_SORT_CARD (25)
            elif msg_type in [21, 25]:
                stream.read(1) # P
                count = struct.unpack('<B', stream.read(1))[0]
                for i in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    controller = struct.unpack('<B', stream.read(1))[0]
                    location = struct.unpack('<B', stream.read(1))[0]
                    sequence = struct.unpack('<B', stream.read(1))[0]
                    loc_val = LocationInfo.encode(
                        controller, location, sequence, 0
                    )
                    self.current_valid_actions.append(GameAction(
                        action_type=msg_type,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=f"Sort Candidate {code}",
                        code=code,
                        operation_id=int(ActionOperation.MACRO_SORT),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_min=count,
                        selection_max=count,
                        selection_count=1,
                    ))

            # 10. MSG_SELECT_COUNTER (22)
            elif msg_type == 22:
                stream.read(1) # P
                counter_type = struct.unpack('<H', stream.read(2))[0]
                quantity = struct.unpack('<H', stream.read(2))[0]
                count = struct.unpack('<B', stream.read(1))[0]
                for i in range(count):
                    code = struct.unpack('<I', stream.read(4))[0]
                    controller = struct.unpack('<B', stream.read(1))[0]
                    location = struct.unpack('<B', stream.read(1))[0]
                    sequence = struct.unpack('<B', stream.read(1))[0]
                    available = struct.unpack('<H', stream.read(2))[0]
                    loc_val = LocationInfo.encode(
                        controller, location, sequence, 0
                    )
                    self.current_valid_actions.append(GameAction(
                        action_type=22,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=(
                            f"Remove Counter {code} "
                            f"(available={available})"
                        ),
                        code=code,
                        operation_id=int(ActionOperation.REMOVE_COUNTER),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_count=1,
                        context_value=quantity,
                        prompt_value=counter_type,
                        macro_target_values=[available],
                    ))
            
            # 11. MSG_SELECT_UNSELECT (26)
            elif msg_type == 26:
                stream.read(1) # P
                finishable = struct.unpack('<B', stream.read(1))[0]
                cancelable = struct.unpack('<B', stream.read(1))[0]
                min_count = struct.unpack('<B', stream.read(1))[0]
                max_count = struct.unpack('<B', stream.read(1))[0]

                # 可选卡片 (Select)
                count_sel = struct.unpack('<B', stream.read(1))[0]
                selectable_cards = []
                for i in range(count_sel):
                    code = struct.unpack('<I', stream.read(4))[0]
                    loc_val = struct.unpack('<I', stream.read(4))[0]
                    selectable_cards.append((code, loc_val))

                # 可取消卡片 (Unselect)
                count_unsel = struct.unpack('<B', stream.read(1))[0]
                selected_cards = []
                for i in range(count_unsel):
                    code = struct.unpack('<I', stream.read(4))[0]
                    loc_val = struct.unpack('<I', stream.read(4))[0]
                    selected_cards.append((code, loc_val))

                # Type 26 的返回索引只有一个字节，组合列表不得产生不可寻址动作
                if count_sel + count_unsel > 256:
                    raise RuntimeError(
                        "Type 26 候选总数超过单字节可寻址上限: "
                        f"select={count_sel}, unselect={count_unsel}"
                    )

                selected_codes = [code for code, _ in selected_cards]
                selected_locations = [location for _, location in selected_cards]
                for i, (code, loc_val) in enumerate(selectable_cards):
                    result_codes = selected_codes + [code]
                    result_locations = selected_locations + [loc_val]
                    self.current_valid_actions.append(GameAction(
                        action_type=26,
                        index=i,
                        target_entity_idx=loc_val,
                        desc_str=f"Select {code}",
                        code=code,
                        operation_id=int(ActionOperation.SELECT),
                        response_value=i,
                        target_location_raw=loc_val,
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=len(result_codes),
                        finishable=bool(finishable),
                        cancelable=bool(cancelable),
                        macro_targets=result_locations,
                        macro_target_locations=result_locations,
                        macro_target_codes=result_codes,
                    ))

                for i, (code, loc_val) in enumerate(selected_cards):
                    result_cards = selected_cards[:i] + selected_cards[i + 1:]
                    # 给 unselect 的 index 加上偏移量，方便动作翻译时区分
                    self.current_valid_actions.append(GameAction(
                        action_type=26,
                        index=i + count_sel,
                        target_entity_idx=loc_val,
                        desc_str=f"Unselect {code}",
                        code=code,
                        operation_id=int(ActionOperation.UNSELECT),
                        response_value=i + count_sel,
                        target_location_raw=loc_val,
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=len(result_cards),
                        finishable=bool(finishable),
                        cancelable=bool(cancelable),
                        macro_targets=[location for _, location in result_cards],
                        macro_target_locations=[location for _, location in result_cards],
                        macro_target_codes=[result_code for result_code, _ in result_cards],
                    ))

                terminal_action = None
                if finishable:
                    terminal_action = GameAction(
                        action_type=26,
                        index=-1,
                        desc_str="Finish",
                        operation_id=int(ActionOperation.FINISH),
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=len(selected_cards),
                        finishable=True,
                        cancelable=bool(cancelable),
                        macro_targets=selected_locations,
                        macro_target_locations=selected_locations,
                        macro_target_codes=selected_codes,
                    )
                elif cancelable:
                    terminal_action = GameAction(
                        action_type=26,
                        index=-1,
                        desc_str="Cancel",
                        operation_id=int(ActionOperation.CANCEL),
                        selection_min=min_count,
                        selection_max=max_count,
                        selection_count=len(selected_cards),
                        cancelable=True,
                        macro_targets=selected_locations,
                        macro_target_locations=selected_locations,
                        macro_target_codes=selected_codes,
                    )
                if terminal_action is not None:
                    # 控制动作固定置顶，候选超过网络上限时也不会丢失完成/取消出口
                    self.current_valid_actions.insert(0, terminal_action)

            # =================================================================
            # [阶段一追加] 9. 宣言类消息解析
            # =================================================================
            elif msg_type in [140, 141, 142, 143]:
                player = stream.read(1)[0]
                if player not in (0, 1):
                    raise CoreMessageProtocolError('announcement player must be 0 or 1')
                count = struct.unpack('<B', stream.read(1))[0]
                
                # 种族 (140) / 属性 (141)
                if msg_type in [140, 141]:
                    mask = struct.unpack('<I', stream.read(4))[0]
                    for i in range(32):
                        bit = 1 << i
                        if mask & bit:
                            self.current_valid_actions.append(GameAction(
                                action_type=msg_type,
                                index=i,
                                desc_id=bit,
                                desc_str=f"Announce Bit {i}",
                                operation_id=int(ActionOperation.ANNOUNCE),
                                response_value=bit,
                                selection_min=count,
                                selection_max=count,
                                selection_count=1,
                                context_value=count,
                            ))
                
                # 卡名 (142) / 数字 (143)
                elif msg_type == 142: # 卡名宣言：启动微型 RPN 虚拟机
                    
                    # 1. 获取引擎发来的 Opcodes (逆波兰表达式)
                    opcodes = []
                    for _ in range(count):
                        buf = stream.read(4)
                        if len(buf) != 4:
                            raise CoreMessageProtocolError('Type 142 opcode truncated')
                        opcodes.append(struct.unpack('<I', buf)[0])
                    if stream.read(1):
                        raise CoreMessageProtocolError('Type 142 has unexpected trailing bytes')
                    predicate = CardAnnouncementPredicate(opcodes)
                    
                    unique_codes = set()
                    
                    def add_valid_code(raw_code):
                        """只加入真实存在的卡，保留低位卡密及未被标记的完整编号"""
                        code = int(raw_code)
                        card = card_db.get_announcement_card(code)
                        if card is None and code & 0x80000000:
                            code &= 0x7FFFFFFF
                            card = card_db.get_announcement_card(code)
                        if card is not None:
                            unique_codes.add(code)
                    
                    # 仅 ISCODE 的字面参数是明确卡名，不把恒真1或属性掩码当作白名单
                    for code in predicate.literal_card_codes():
                        add_valid_code(code)

                    # 2. 收集自身卡组与公开情报
                    my_cards = (self.p0_deck + self.p0_extra) if player == 0 else (self.p1_deck + self.p1_extra)
                    for c in my_cards: add_valid_code(c)
                        
                    remembered = self.public_observation.hand_memory[1 - player]
                    for code in remembered: add_valid_code(code)
                    visible_counts = {}
                    for p in [0, 1]:
                        for loc in [Zone.MZONE, Zone.SZONE, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA]:
                            if loc == Zone.GRAVE and self.public_observation.grave_blocked(player):
                                continue
                            for info in self.field_map[p].get(loc, {}).values():
                                code = info.get('code', 0)
                                pos = info.get('pos', 0)
                                is_public = bool(
                                    pos & 0x1 or pos & 0x4 or pos & 0x20
                                )
                                if p != player and not is_public and loc != Zone.GRAVE:
                                    continue
                                if code:
                                    add_valid_code(code)
                                    if loc != Zone.EXTRA:
                                        pure_c = code & 0x7FFFFFFF
                                        visible_counts[pure_c] = visible_counts.get(pure_c, 0) + 1

                    # 3. 常识字典缓存
                    global _META_STAPLES
                    if _META_STAPLES is None:
                        try:
                            staples_path = os.path.join(os.path.dirname(__file__), 'meta_staples.json')
                            with open(staples_path, 'r') as f: _META_STAPLES = json.load(f)
                        except Exception:
                            _META_STAPLES = [14558127, 23434538, 10045474, 24094653, 73642296, 32807846]
                    for c in _META_STAPLES: add_valid_code(c)
                    
                    filtered_codes = [
                        code for code in unique_codes
                        if predicate.matches(card_db.get_announcement_card(code))
                    ]
                    if not filtered_codes:
                        # 小池未覆盖条件时只扩大搜索，不撤销 Core 的合法性约束
                        filtered_codes = [
                            card.code for card in card_db.get_announcement_catalog()
                            if predicate.matches(card)
                        ]
                        if not filtered_codes:
                            raise CoreMessageProtocolError(
                                f'Type 142 has no declarable card in cards.cdb: opcodes={opcodes}'
                            )
                        print(f"ℹ️ [卡名宣言] 常识池未命中条件，已从卡库补入 {len(filtered_codes)} 张合法候选。")
                    
                    def get_priority_score(c):
                        """保留原常识池优先级，只按已知或公开身份提升权重"""
                        score = 0
                        if c in my_cards: score += 100 # 自己卡组/额外里的卡最重要
                        if remembered.get(c, 0) > 0: score += 50
                        score += 50 * visible_counts.get(c, 0)
                        if c in _META_STAPLES: score += 10 # 泛用手坑保底分
                        return score

                    # 按得分从高到低排序，得分相同按卡密排序
                    filtered_codes.sort(key=lambda x: (-get_priority_score(x), x))
                        
                    self.announce_card_candidates = list(filtered_codes)
                    
                    # 响应仍是实际卡密；后续沿用既有候选上限与加权缩减。
                    for i, code in enumerate(self.announce_card_candidates):
                        self.current_valid_actions.append(GameAction(
                            action_type=142,
                            index=i,
                            desc_id=code,
                            desc_str=f"Announce_Blind_{code}",
                            code=code,
                            operation_id=int(ActionOperation.ANNOUNCE),
                            response_value=code,
                        ))
                
                elif msg_type == 143: # 数字宣言
                    for i in range(count):
                        buf = stream.read(4)
                        if len(buf) < 4: break
                        val = struct.unpack('<I', buf)[0]
                        self.current_valid_actions.append(GameAction(
                            action_type=msg_type,
                            index=i,
                            desc_id=val,
                            desc_str=f"Announce Val {val}",
                            operation_id=int(ActionOperation.ANNOUNCE),
                            response_value=val,
                        ))


        except Exception as e:
            print(f"❌ [gamestate][Parser Error] Failed to parse msg_type {msg_type}")
            traceback.print_exc() # <--- 关键！打印完整堆栈
            print(f"📦 Payload (Hex): {stream.getvalue().hex()}") # 打印原始数据
            
            raise RuntimeError(f"Failed to parse valid actions for msg_type {msg_type}: {e}")

    def get_snapshot(self, env=None) -> GameSnapshot:
        """
        生成快照 + 填充 Actions
        """

        # 在生成快照前，执行绝对真理覆写
        if env is not None:
            self.sync_active_field(env)
            self._refresh_chain_target_identities()
            if self._transition_prompt_type in PRIVATE_CARD_SELECTION_MSGS:
                self.refresh_selection_extra(env.query_card_state, reuse=True)

        # 查询校准可能补齐仅由 Core query 暴露的变化，必须在其后结算事件
        if self.transition_recorder.has_pending_boundary:
            self.transition_recorder.finalize(self._transition_state_digest())

        def count_zone(p, loc):
            """优先采用快照重建后的公开数量，缺失时读取实体镜像"""
            return self._reload_counts.get(p, {}).get(loc, len(self.field_map[p].get(loc, {})))

        def count_deck(p, fallback):
            """按消息维护公开张数，隐藏卡密缺失时也不依赖剩余身份列表"""
            count = self.public_observation.deck_counts[p]
            return fallback if count is None else count
        
        global_feat = GlobalFeature(
            turn_count=self.turn, phase_id=self.phase, to_play=self.active_player,
            my_lp=self.my_lp, op_lp=self.op_lp,
            my_hand_len=count_zone(0, Zone.HAND), op_hand_len=count_zone(1, Zone.HAND),
            
            # --- 修复：使用真实的列表长度，而不是通过 field_map 统计 ---
            my_deck_len=count_deck(0, len(self.p0_deck)),
            op_deck_len=count_deck(1, len(self.p1_deck)),
            
            my_grave_len=count_zone(0, Zone.GRAVE), op_grave_len=count_zone(1, Zone.GRAVE),
            my_removed_len=count_zone(0, Zone.REMOVED), op_removed_len=count_zone(1, Zone.REMOVED),
            
            # --- 修复：额外卡组同理 ---
            my_extra_len=count_zone(0, Zone.EXTRA) if self._reload_counts else len(self.p0_extra),
            op_extra_len=count_zone(1, Zone.EXTRA) if self._reload_counts else len(self.p1_extra),
            decision_player=self.decision_player,
            turn_player=self.turn_player,
            starting_player=self.starting_player,
            p0_turn_count=self.player_turn_counts[0],
            p1_turn_count=self.player_turn_counts[1],
            disabled_field_mask=self.disabled_field_mask,
        )

        entities = []
        # 构建查找表: (p, l, s) -> entity_index
        # 用于把 Action 里的 Loc 转换成 Entity Index
        loc_to_idx_map = {} 
        
        idx_counter = 0
        zones_order = [Zone.MZONE, Zone.SZONE, Zone.HAND, Zone.GRAVE, Zone.REMOVED, Zone.EXTRA]
        
        for player in [0, 1]:
            for zone in zones_order:
                card_dict = self.field_map[player].get(zone, {})
                sorted_seqs = sorted(card_dict.keys())
                
                for seq in sorted_seqs:
                    info = card_dict[seq]
                    code = info['code']
                    pos = info['pos']
                    # 🛡️ [防弹衣] 防止脏数据或衍生物(Token)导致崩溃
                    try:
                        stats = card_db.get_full_stats(code)
                    except Exception:
                        # 修复：必须是 11 个元素，且最后一个是 tuple
                        stats = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (0, 0, 0, 0)]
                    
                    # 记录位置映射
                    # LocationInfo: C | L<<8 | S<<16 | P<<24
                    # 这里的 Key 我们做一个简化的 Hash
                    loc_key = (player, zone, seq)
                    loc_to_idx_map[loc_key] = idx_counter

                    type_mask = stats[0]
                    race = stats[1]
                    attr = stats[2]
                    level = stats[3]
                    lscale = stats[4]
                    rscale = stats[5]
                    link_marker = stats[6]  # 直接从对齐好的数据库里拿，拒绝二次计算
                    base_atk = stats[8]
                    base_def = stats[9]
                    setcodes = stats[10] # 接收字段集合

                    # 查询存在时以 Core 动态值为准，0 级不会再被错误回填成阶级或连接值
                    query_flags = int(info.get('query_flags', 0))
                    current_atk = info.get('current_atk', base_atk)
                    current_def = info.get('current_def', base_def)
                    type_mask = info.get('current_type', stats[0]) if query_flags else stats[0]
                    race = info.get('current_race', stats[1]) if query_flags else stats[1]
                    attr = info.get('current_attr', stats[2]) if query_flags else stats[2]
                    level = info.get('current_level', stats[3]) if query_flags else stats[3]
                    rank = info.get('current_rank', stats[7]) if query_flags else stats[7]
                    link_rating = info.get('link_rating', 0) if query_flags else 0
                    lscale = info.get('lscale', stats[4]) if query_flags else stats[4]
                    rscale = info.get('rscale', stats[5]) if query_flags else stats[5]
                    link_marker = info.get('link_marker', stats[6]) if query_flags else stats[6]
                    base_atk = info.get('base_atk', base_atk) if query_flags else base_atk
                    base_def = info.get('base_def', base_def) if query_flags else base_def

                    counter_items = list(info.get('counter_items', []))
                    counters = info.get('counter_count', info.get('counters', 0))
                    overlays = list(info.get('overlay_codes', info.get('overlays', [])))
                    is_equipped = info.get('is_equipped', False)

                    top_overlay_code = overlays[0] if len(overlays) > 0 else 0
                    
                    entities.append(CardEntity(
                        code=code, owner=player, location=zone, sequence=seq, position=pos,
                        current_atk=current_atk, current_def=current_def,
                        type_mask=type_mask, race=race, attribute=attr, level=level,
                        base_atk=base_atk, base_def=base_def,
                        lscale=lscale, rscale=rscale, link_marker=link_marker, # 传入新参数
                        setcodes=setcodes, # 写入实体
                        is_public=bool(pos & 0x1 or pos & 0x4 or pos & 0x20),
                        counter_count=counters,
                        overlay_count=len(overlays),
                        is_equipped=is_equipped,
                        used_effect_mask=info.get('used_effect_mask', 0),
                        entered_zone_turn=info.get('entered_zone_turn', -1),
                        current_code=info.get('current_code', 0),
                        original_owner=info.get('original_owner', -1),
                        rank=rank,
                        link_rating=link_rating,
                        reason=info.get('reason', 0),
                        status_mask=info.get('status_mask', 0),
                        properly_summoned=bool(info.get('properly_summoned', False)),
                        is_disabled=bool(info.get('is_disabled', False)),
                        is_forbidden=bool(info.get('is_forbidden', False)),
                        is_equip_source=bool(info.get('is_equip_source', False)),
                        reason_card_location=info.get('reason_card', 0),
                        equip_target_location=info.get('equip_target', 0),
                        target_locations=list(info.get('target_locations', [])),
                        overlay_codes=overlays,
                        counter_items=counter_items,
                    ))
                    entities[-1].top_overlay_code = top_overlay_code
                    idx_counter += 1

        def append_relation(entity, relation_type, raw_location):
            """把公开 Core 位置关系映射为当前固定实体索引"""
            if not raw_location:
                return
            controller, location, sequence, _ = LocationInfo.decode(raw_location)
            target_index = loc_to_idx_map.get((controller, location, sequence))
            if target_index is None:
                return
            pair = (int(relation_type), int(target_index))
            existing = set(zip(entity.relation_types, entity.relation_indices))
            if pair not in existing:
                entity.relation_types.append(pair[0])
                entity.relation_indices.append(pair[1])

        # 查询先生成完整实体，再建立正向与装备反向关系，避免依赖遍历顺序
        for source_index, entity in enumerate(entities):
            append_relation(entity, CardRelationType.REASON_CARD, entity.reason_card_location)
            append_relation(entity, CardRelationType.EQUIP_TARGET, entity.equip_target_location)
            for raw_target in entity.target_locations:
                append_relation(entity, CardRelationType.EFFECT_TARGET, raw_target)
            if entity.equip_target_location:
                controller, location, sequence, _ = LocationInfo.decode(
                    entity.equip_target_location
                )
                target_index = loc_to_idx_map.get((controller, location, sequence))
                if target_index is not None:
                    target = entities[target_index]
                    target.is_equipped = True
                    inverse_pair = (int(CardRelationType.EQUIP_SOURCE), source_index)
                    if inverse_pair not in set(zip(target.relation_types, target.relation_indices)):
                        target.relation_types.append(inverse_pair[0])
                        target.relation_indices.append(inverse_pair[1])

        snap = GameSnapshot(
            global_data=global_feat,
            entities=entities,
            loop_public_progress=self.loop_public_progress,
            turn_activations=self.turn_activations.copy(),
            public_chain_facts=self.public_chain_facts,
            valid_actions=self._snapshot_actions(loc_to_idx_map),
            p0_deck_codes=self.p0_deck.copy(),
            p0_extra_codes=self.p0_extra.copy(),
            p1_deck_codes=self.p1_deck.copy(),
            p1_extra_codes=self.p1_extra.copy(),
            p0_initial_deck_codes=self.p0_initial_deck.copy(),
            p0_initial_extra_codes=self.p0_initial_extra.copy(),
            p1_initial_deck_codes=self.p1_initial_deck.copy(),
            p1_initial_extra_codes=self.p1_initial_extra.copy(),
        )
        # 动态外挂连锁堆栈
        snap.chain_stack = deepcopy(self.chain_stack)
        snap.resolving_chain_index = self.resolving_chain_index
        snap.recent_chain_targets = deepcopy(self.recent_chain_targets)
        snap.history_stack = self.history_stack.copy()
        snap.transition_history = self.transition_recorder.snapshot()
        snap._history_scope = self.transition_recorder.history_scope
        validate_transition_history(snap.transition_history)
        snap.opponent_hand_memory = self.public_observation.hand_snapshot()
        snap.public_hints, snap.known_deck_cards, snap.public_state_flags = self.public_observation.snapshot()
        snap.prompt_context = self._snapshot_prompt_context()
        return snap

    def refresh_snapshot_actions(self, snapshot):
        """同一询问只替换候选时，用本次快照的原始实体位置重新投影动作"""
        positions = {(entity.owner, entity.location, entity.sequence): index
                     for index, entity in enumerate(snapshot.entities)}
        snapshot.valid_actions = self._snapshot_actions(positions)

    def _snapshot_actions(self, loc_to_idx_map):
        """按当前决策席投影候选身份，将内核位置转换为未重排的实体索引"""
        final_actions = []
        # 同一快照中多个组合或撤选动作会重复引用同一物理素材
        selection_code = (cache(self.selection_candidate_code)
                          if self._transition_prompt_type in PRIVATE_CARD_SELECTION_MSGS else None)
        for act in self.current_valid_actions:
            # 浅拷贝保留完整动作协议字段，再单独复制可变列表
            new_act = copy(act)
            for list_field in (
                'macro_targets',
                'macro_places',
                'macro_target_codes',
                'macro_target_values',
                'macro_target_locations',
            ):
                value = getattr(act, list_field, None)
                setattr(new_act, list_field, list(value) if value is not None else None)

            if selection_code is not None and new_act.action_type == self._transition_prompt_type:
                self._project_selection_action(new_act, self.decision_player, new_act.action_type, selection_code)

            # 未找到宿主时沿用无实体标志，避免位置值直接进入模型
            if new_act.target_entity_idx >= 0 and new_act.index != -1:
                c, l, s, _ = LocationInfo.decode(new_act.target_entity_idx)
                new_act.target_entity_idx = loc_to_idx_map.get((c, l, s), -1)
            else:
                new_act.target_entity_idx = -1

            # 宏动作保留原始应答，单独映射每个素材的指针
            if act.macro_targets is not None:
                new_act.macro_targets = []
                for m_loc in act.macro_targets:
                    c, l, s, _ = LocationInfo.decode(m_loc)
                    new_act.macro_targets.append(loc_to_idx_map.get((c, l, s), -1))

            final_actions.append(new_act)
        return final_actions

    def sync_active_field(self, env):
        """用公开 Core 查询校准场、手牌、墓地和除外区的动态状态"""
        self._chain_target_queried_zones = set()
        zone_sizes = (
            (Zone.MZONE, 7, False),
            (Zone.SZONE, 8, False),
            (Zone.HAND, None, True),
            (Zone.GRAVE, None, True),
            (Zone.REMOVED, None, True),
        )

        for player in (0, 1):
            for zone, fixed_capacity, is_contiguous in zone_sizes:
                previous_zone = self.field_map[player].get(zone, {})
                reconciled_zone = {}
                query_count = getattr(env, 'query_zone_count', None)
                queried_count = (
                    query_count(player, zone)
                    if is_contiguous and callable(query_count)
                    else None
                )
                capacity = fixed_capacity
                if capacity is None:
                    if queried_count is None and zone in (Zone.GRAVE, Zone.REMOVED):
                        # 未提供公开计数接口时保留事件镜像，避免把可见历史区误清空
                        continue
                    capacity = queried_count if queried_count is not None else 120

                for sequence in range(capacity):
                    queried = env.query_card_state(player, zone, sequence)
                    if not queried:
                        if is_contiguous:
                            break
                        continue

                    merged = dict(queried)
                    merged.pop('entered_zone_turn', None)
                    previous = previous_zone.get(sequence)
                    if previous:
                        self.carry_zone_entry(previous, merged)

                    reconciled_zone[sequence] = merged

                self.field_map[player][zone] = reconciled_zone
                if zone == Zone.HAND and queried_count is not None:
                    self.public_observation.set_hand_size(player, queried_count)
                self._chain_target_queried_zones.add((player, zone))
                self._chain_target_dirty_zones.discard((player, zone))
                if self._reload_counts and queried_count is not None:
                    self._reload_counts[player][zone] = queried_count
