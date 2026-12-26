"""从单个 Lua 效果的注册和卡片回调提取静态特征。仅在编译知识库时使用。"""

from lua_numeric import extract_numeric_facts, integer_literal, iter_card_predicates, iter_lua_calls
from lua_semantic_source import LuaToken, _free_identifiers, tokenize_lua
from semantic_lookup import ATTR_MAP, RACE_MAP, REQUIREMENT_GROUPS, REQUIREMENT_VERSION


def _flags(prefix, names):
    """与内核 constant.lua 的位序一致，短横线保留未定义的位。"""
    return {prefix + '_' + name: 1 << bit for bit, name in enumerate(names.split()) if name != '-'}


_FLAGS = {
    'locations': {
        **_flags('LOCATION', 'DECK HAND MZONE SZONE GRAVE REMOVED EXTRA OVERLAY FZONE PZONE'),
        'LOCATION_ONFIELD': 0x0C,
    },
    'phases': _flags('PHASE', 'DRAW STANDBY MAIN1 BATTLE_START BATTLE_STEP DAMAGE DAMAGE_CAL BATTLE MAIN2 END'),
    'types': _flags('TYPE', 'MONSTER SPELL TRAP - NORMAL EFFECT FUSION RITUAL TRAPMONSTER SPIRIT UNION DUAL '
                    'TUNER SYNCHRO TOKEN - QUICKPLAY CONTINUOUS EQUIP FIELD COUNTER FLIP TOON XYZ '
                    'PENDULUM SPSUMMON LINK'),
    'summon_types': {
        'SUMMON_TYPE_NORMAL': 0x10000000, 'SUMMON_TYPE_ADVANCE': 0x11000000,
        'SUMMON_TYPE_DUAL': 0x12000000, 'SUMMON_TYPE_FLIP': 0x20000000,
        'SUMMON_TYPE_SPECIAL': 0x40000000, 'SUMMON_TYPE_FUSION': 0x43000000,
        'SUMMON_TYPE_RITUAL': 0x45000000, 'SUMMON_TYPE_SYNCHRO': 0x46000000,
        'SUMMON_TYPE_XYZ': 0x49000000, 'SUMMON_TYPE_PENDULUM': 0x4A000000,
        'SUMMON_TYPE_LINK': 0x4C000000,
    },
    'reasons': _flags('REASON', 'DESTROY RELEASE TEMPORARY MATERIAL SUMMON BATTLE EFFECT COST ADJUST '
                      'LOST_TARGET RULE SPSUMMON DISSUMMON FLIP DISCARD RDAMAGE RRECOVER RETURN FUSION '
                      'SYNCHRO RITUAL XYZ - - REPLACE DRAW REDIRECT REVEAL LINK LOST_OVERLAY MAINTENANCE ACTION'),
    'positions': {
        **_flags('POS', 'FACEUP_ATTACK FACEDOWN_ATTACK FACEUP_DEFENSE FACEDOWN_DEFENSE'),
        'POS_FACEUP': 5, 'POS_FACEDOWN': 10, 'POS_ATTACK': 3, 'POS_DEFENSE': 12,
    },
    'races': RACE_MAP,
    'attributes': ATTR_MAP,
}
_GROUP = {name: group for group, labels in _FLAGS.items() for name in labels}
# 这些名字是特殊去向或区域计数理由，不能按区域的低位拆开。
_GROUP.update(LOCATION_DECKBOT='locations', LOCATION_DECKSHF='locations',
              LOCATION_REASON_TOFIELD='reasons', LOCATION_REASON_CONTROL='reasons')
_ALIASES = {
    'RACE_CYBERS': 'RACE_CYBERSE',
    'POS_FACEUP_DEFENCE': 'POS_FACEUP_DEFENSE',
    'POS_FACEDOWN_DEFENCE': 'POS_FACEDOWN_DEFENSE',
}
_COMBINED_TYPES = {
    'TYPES_TOKEN_MONSTER': 0x4011,
    'TYPES_NORMAL_TRAP_MONSTER': 0x111,
    'TYPES_EFFECT_TRAP_MONSTER': 0x121,
}
_SET_PREDICATES = {
    'IsSetCard', 'IsPreviousSetCard', 'IsOriginalSetCard', 'IsFusionSetCard',
    'IsLinkSetCard', 'IsSpecialSummonSetCard',
}
_MASK_PREDICATES = {
    'IsType': 'types', 'IsAllTypes': 'types', 'IsFusionType': 'types', 'IsSynchroType': 'types',
    'IsXyzType': 'types', 'IsLinkType': 'types', 'IsRace': 'races', 'IsLinkRace': 'races',
    'IsAttribute': 'attributes', 'IsFusionAttribute': 'attributes', 'IsLinkAttribute': 'attributes',
    'IsReason': 'reasons', 'IsAllReasons': 'reasons', 'IsSummonType': 'summon_types',
    'IsPosition': 'positions', 'IsPreviousPosition': 'positions', 'IsLocation': 'locations',
    'IsPreviousLocation': 'locations', 'IsSummonLocation': 'locations',
}
# 下标从 0 起。SetTargetRange 可能传玩家标志，SetOperationInfo 的 info 随类别变化。
_LOCATION_ARGS = {
    ':SetRange': (0,), 'Duel.GetLocationCount': (1,),
    'Duel.GetMatchingGroup': (2, 3), 'Duel.GetMatchingGroupCount': (2, 3),
    'Duel.GetFirstMatchingCard': (2, 3), 'Duel.GetTargetCount': (2, 3),
    'Duel.IsExistingTarget': (2, 3), 'Duel.IsExistingMatchingCard': (2, 3),
    'Duel.SelectMatchingCard': (3, 4), 'Duel.SelectTarget': (3, 4),
    'Duel.GetFieldGroup': (1, 2), 'Duel.GetFieldGroupCount': (1, 2),
}
_API_NAMES = {'Card', 'Duel', 'Group', 'aux', 'Auxiliary'}


def _mask_labels(group, value):
    """先识别整值，再拆已知位。未定义位和无法确认的复合召唤类型不猜测。"""
    if value is None or value <= 0:
        return ()
    result = []
    remaining = value
    for name, bit in _FLAGS[group].items():
        if bit == value:
            return (name,)
        if group != 'summon_types' and bit & (bit - 1) == 0 and remaining & bit:
            remaining ^= bit
            result.append(name)
    return () if remaining else result


def _read_block(role, name, code):
    tokens = tokenize_lua(code)
    free = set(_free_identifiers(tokens))
    # 既检查直接 API，也检查传给筛选器的函数引用，避免形参 Card 冒充全局 Card。
    for i, token in enumerate(tokens):
        if token.text in _API_NAMES and i not in free:
            tokens[i] = LuaToken('<local>', token.start, token.end)
    calls = tuple(iter_lua_calls(tokens))
    return {'role': role, 'name': name, 'tokens': tokens, 'calls': calls, 'free': free}


def _read_mask(groups, group, arg):
    for label in _mask_labels(group, integer_literal(arg)):
        groups[group][label] = None


def _read_call(groups, call):
    args = call.args
    for i in _LOCATION_ARGS.get(call.name, ()):
        if i < len(args):
            _read_mask(groups, 'locations', args[i])
    if call.name == 'Duel.ChangePosition':
        for arg in args[1:5]:
            _read_mask(groups, 'positions', arg)
    if call.name == 'Duel.IsPlayerCanSpecialSummonMonster':
        # libduel.cpp 以 write_setcode 从低到高读取最多四个 16 位系列。
        packed = integer_literal(args[2]) if len(args) > 2 else None
        if packed is not None and 0 < packed < 1 << 64:
            while packed:
                if packed & 0xffff:
                    groups['setcodes'][hex(packed & 0xffff)] = None
                packed >>= 16
        for i, group in ((3, 'types'), (7, 'races'), (8, 'attributes'),
                         (9, 'positions'), (11, 'summon_types')):
            if i < len(args):
                _read_mask(groups, group, args[i])
    if call.name in ('aux.IsSetNameMonsterListed', 'Auxiliary.IsSetNameMonsterListed',
                     'aux.IsMaterialListSetCard', 'Auxiliary.IsMaterialListSetCard'):
        _read_setcodes(groups, args[1:2])
    for method, values in iter_card_predicates(call):
        if method in _SET_PREDICATES:
            _read_setcodes(groups, values)
        elif method in _MASK_PREDICATES and values:
            _read_mask(groups, _MASK_PREDICATES[method], values[0])


def _read_setcodes(groups, args):
    for arg in args:
        value = integer_literal(arg)
        if value is not None and 0 < value <= 0xFFFF:
            groups['setcodes'][hex(value)] = None


def extract_slot_requirements(effect, source_blocks):
    """保留本槽涉及的常量，不推断它们的布尔关系、时点或可用性。"""
    blocks = [_read_block(*item) for item in source_blocks]
    groups = {name: {} for name in (*REQUIREMENT_GROUPS, 'races', 'attributes', 'setcodes')}
    for block in blocks:
        tokens = block['tokens']
        for i in sorted(block['free']):
            word = _ALIASES.get(tokens[i].text, tokens[i].text)
            if i + 1 < len(tokens) and tokens[i + 1].text == '=':
                continue
            if word in _COMBINED_TYPES:
                for label in _mask_labels('types', _COMBINED_TYPES[word]):
                    groups['types'][label] = None
            elif word in _GROUP:
                groups[_GROUP[word]][word] = None
        for call in block['calls']:
            _read_call(groups, call)

    requirements = {name: list(items) for name, items in groups.items()}
    requirements['numbers'], effect['ref_codes'] = extract_numeric_facts(blocks)
    effect['requirements'] = requirements
