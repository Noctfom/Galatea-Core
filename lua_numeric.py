"""从 Lua 实参提取效果数值和关联卡号，仅在构建语义资产时运行。"""

import re
from typing import NamedTuple


class LuaCall(NamedTuple):
    name: str
    receiver: str
    start: int
    end: int
    args: tuple


def _arguments(tokens, opening):
    """切分最外层实参，跳过嵌套调用、表、索引及匿名函数内部的逗号。"""
    stack = [')']
    closures = {'(': ')', '[': ']', '{': '}'}
    args = []
    first = opening + 1
    for i in range(first, len(tokens)):
        token = tokens[i]
        if token.literal:
            continue
        value = token.text
        if len(stack) == 1 and value in (',', ')'):
            if first != i or args or value == ',':
                args.append(tuple(t.text for t in tokens[first:i]))
            if value == ')':
                return i + 1, tuple(args)
            first = i + 1
        elif value in closures:
            stack.append(closures[value])
        elif value in ('function', 'if', 'do', 'repeat'):
            stack.append('until' if value == 'repeat' else 'end')
        elif value in (')', ']', '}', 'end', 'until') and stack.pop() != value:
            break
    return None


_NAME = re.compile(r'[a-zA-Z_]\w*')


def iter_lua_calls(tokens):
    """按起始词元列出静态调用。保留方法调用与全局 API 的不同实参位置。"""
    for i in range(2, len(tokens)):
        if tokens[i].text != '(' or not _NAME.fullmatch(tokens[i - 1].text):
            continue
        name = tokens[i - 1].text
        receiver = ''
        if tokens[i - 2].text == ':':
            start = i - 2
            if i >= 3 and _NAME.fullmatch(tokens[i - 3].text):
                if i >= 4 and tokens[i - 4].text == 'function':
                    continue
                if i == 3 or tokens[i - 4].text not in ('.', ':'):
                    receiver = tokens[i - 3].text
            name = ':' + name
        elif tokens[i - 2].text == '.' and i >= 3 and _NAME.fullmatch(tokens[i - 3].text):
            start = i - 3
            if start and tokens[start - 1].text in ('function', '.', ':'):
                continue
            name = tokens[start].text + '.' + name
        else:
            continue
        parsed = _arguments(tokens, i)
        if parsed is not None:
            end, args = parsed
            yield LuaCall(name, receiver, start, end, args)


def integer_literal(arg):
    """只接受独立整数字面量。变量、运算和带引号的数字均不猜值。"""
    while len(arg) >= 3 and arg[0] == '(' and arg[-1] == ')':
        arg = arg[1:-1]
    negative = len(arg) == 2 and arg[0] == '-'
    if not negative and len(arg) != 1:
        return None
    text = arg[-1]
    if re.fullmatch(r'0[xX][0-9a-fA-F]{1,16}', text):
        value = int(text, 16)
    elif re.fullmatch(r'[0-9]{1,19}', text):
        value = int(text, 10)
    else:
        return None
    return -value if negative else value


# (筛选函数下标, 附加参数起点)，均从零计。Group 方法的隐式 self 不在 args 中。
# 这些位置取自本项目内核 libduel.cpp、libgroup.cpp 和 script/utility.lua。
_FILTER_ARGS = {
    'Duel.GetMatchingGroup': (0, 5), 'Duel.GetMatchingGroupCount': (0, 5),
    'Duel.GetFirstMatchingCard': (0, 5),
    'Duel.IsExistingMatchingCard': (0, 6), 'Duel.IsExistingTarget': (0, 6),
    'Duel.SelectMatchingCard': (1, 8), 'Duel.SelectTarget': (1, 8),
    'Duel.CheckReleaseGroup': (1, 4), 'Duel.SelectReleaseGroup': (1, 5),
    'Duel.CheckReleaseGroupEx': (1, 6), 'Duel.SelectReleaseGroupEx': (1, 7),
    'Duel.DiscardHand': (1, 6),
    ':IsExists': (0, 3), ':Filter': (0, 2), ':FilterCount': (0, 2),
    ':FilterSelect': (1, 5), ':Remove': (0, 2),
    'aux.FilterBoolFunction': (0, 1), 'aux.TargetBoolFunction': (0, 1),
    'Auxiliary.FilterBoolFunction': (0, 1), 'Auxiliary.TargetBoolFunction': (0, 1),
}


def iter_card_predicates(call):
    """还原显式 Card 筛选函数的实参。双卡筛选为两次独立调用，各取自身参数。"""
    name, args = call.name, call.args
    if name.startswith('Card.'):
        yield name[5:], args[1:]
        return
    if name.startswith('Group.'):
        name, args = ':' + name[6:], args[1:]
        if name not in _FILTER_ARGS:
            return
    if name in _FILTER_ARGS:
        index, first = _FILTER_ARGS[name]
        if len(args) > index and len(args[index]) == 3 and args[index][:2] == ('Card', '.'):
            yield args[index][2], args[first:]
    elif name in ('aux.gfcheck', 'Auxiliary.gfcheck', 'aux.gffcheck', 'Auxiliary.gffcheck'):
        # gfcheck(g,f,a,b) 与 gffcheck(g,f,a,f2,b) 的两个断言不能合成一次多参数调用。
        for i, j in ((1, 2), (1, 3) if name.endswith('.gfcheck') else (3, 4)):
            if len(args) > j and len(args[i]) == 3 and args[i][:2] == ('Card', '.'):
                yield args[i][2], (args[j],)
    elif name.startswith(':'):
        yield name[1:], args


# 只读取已确定用途的实参。跳过玩家编号、区域、原因、计数器标识、提示和登记键。
_NUMBER_ARGS = {
    'Duel.Draw': (1,), 'Duel.IsPlayerCanDraw': (1,),
    'Duel.DiscardDeck': (1,), 'Duel.IsPlayerCanDiscardDeck': (1,),
    'Duel.IsPlayerCanDiscardDeckAsCost': (1,), 'Duel.GetDecktopGroup': (1,),
    'Duel.ConfirmDecktop': (1,), 'Duel.DiscardHand': (2, 3),
    'Duel.Damage': (1,), 'Duel.Recover': (1,), 'Duel.ChangeBattleDamage': (1,),
    'Duel.CheckLPCost': (1,), 'Duel.PayLPCost': (1,), 'Duel.SetLP': (1,),
    'Duel.SelectMatchingCard': (5, 6), 'Duel.SelectTarget': (5, 6),
    'Duel.IsExistingMatchingCard': (4,), 'Duel.IsExistingTarget': (4,),
    'Duel.CheckReleaseGroup': (2,), 'Duel.SelectReleaseGroup': (2, 3),
    'Duel.CheckReleaseGroupEx': (2,), 'Duel.SelectReleaseGroupEx': (2, 3),
    'Duel.RemoveCounter': (4,), 'Duel.IsCanRemoveCounter': (4,),
    'Duel.IsPlayerCanSpecialSummonMonster': (4, 5, 6),
    ':IsExists': (1,), ':Select': (1, 2), ':FilterSelect': (2, 3), ':RandomSelect': (1,),
    ':CheckRemoveOverlayCard': (1,), ':RemoveOverlayCard': (1, 2),
    ':AddCounter': (1,), ':IsCanAddCounter': (1,),
    ':RemoveCounter': (2,), ':IsCanRemoveCounter': (2,),
}
_REFERENCE_ARGS = {
    'Duel.CreateToken': 1, 'Duel.IsPlayerCanSpecialSummonMonster': 1, 'Duel.IsEnvironment': 0,
    **{f'{scope}.{method}': 1 for scope in ('aux', 'Auxiliary')
       for method in ('IsCodeListed', 'IsCodeOrListed', 'IsMaterialListCode')},
}
_CODE_CHECKS = {'IsCode', 'IsOriginalCodeRule', 'IsFusionCode', 'IsLinkCode'}
_VALUE_CHECKS = {'IsLevel', 'IsRank', 'IsLink', 'IsAttack', 'IsDefense'}
_THRESHOLD_CHECKS = {v + suffix for v in _VALUE_CHECKS for suffix in ('Above', 'Below')}
_CODE_EFFECTS = {
    'EFFECT_ADD_CODE', 'EFFECT_CHANGE_CODE', 'EFFECT_ADD_FUSION_CODE',
    'EFFECT_ADD_LINK_CODE', 'EFFECT_CHANGE_ENVIRONMENT',
}
_NUMBER_EFFECTS = {
    'EFFECT_UPDATE_ATTACK', 'EFFECT_UPDATE_DEFENSE', 'EFFECT_SET_ATTACK', 'EFFECT_SET_DEFENSE',
    'EFFECT_SET_ATTACK_FINAL', 'EFFECT_SET_DEFENSE_FINAL', 'EFFECT_SET_BASE_ATTACK',
    'EFFECT_SET_BASE_DEFENSE', 'EFFECT_SET_BASE_ATTACK_FINAL', 'EFFECT_SET_BASE_DEFENSE_FINAL',
    'EFFECT_UPDATE_LEVEL', 'EFFECT_CHANGE_LEVEL', 'EFFECT_UPDATE_RANK', 'EFFECT_CHANGE_RANK',
    'EFFECT_UPDATE_LSCALE', 'EFFECT_UPDATE_RSCALE', 'EFFECT_CHANGE_LSCALE', 'EFFECT_CHANGE_RSCALE',
    'EFFECT_DRAW_COUNT', 'EFFECT_HAND_LIMIT', 'EFFECT_EXTRA_ATTACK', 'EFFECT_EXTRA_ATTACK_MONSTER',
    'EFFECT_SET_SUMMON_COUNT_LIMIT', 'EFFECT_SPSUMMON_COUNT_LIMIT',
}


def _value_code(tokens, calls, index):
    """仅在同一变量的连续设置中向前找 SetCode，不跨赋值、分支、回调或克隆推断。"""
    call = calls[index]
    if not call.receiver:
        return None
    for j in range(index - 1, -1, -1):
        prev = calls[j]
        if prev.receiver != call.receiver or not prev.name.startswith(':Set'):
            break
        if any(t.text != ';' for t in tokens[prev.end:call.start - 1]):
            break
        if prev.name == ':SetCode':
            if len(prev.args) == 1 and len(prev.args[0]) == 1:
                return prev.args[0][0]
            break
        call = prev
    return None


def extract_numeric_facts(blocks):
    """分别返回真实数值与卡号引用，按源码顺序去重。保留未缩放数值，槽容量由查表层处理。"""
    numbers, references = {}, {}

    def add(destination, arg):
        value = integer_literal(arg)
        if value is None:
            return
        if destination is references:
            if not 0 < value <= 0xffffffff:
                return
        elif not -(2**31) <= value < 2**31:
            return
        destination[value] = None

    for block in blocks:
        if block['role'] == 'context':
            continue
        tokens = block['tokens']
        calls = block.get('calls')
        if calls is None:
            calls = tuple(iter_lua_calls(tokens))
        for index, call in enumerate(calls):
            name, args = call.name, call.args
            for i in _NUMBER_ARGS.get(name, ()):
                if i < len(args):
                    add(numbers, args[i])
            if name in _REFERENCE_ARGS and _REFERENCE_ARGS[name] < len(args):
                add(references, args[_REFERENCE_ARGS[name]])
            if name == ':SetValue' and len(args) == 1:
                code = _value_code(tokens, calls, index)
                if code in _NUMBER_EFFECTS:
                    add(numbers, args[0])
                elif code in _CODE_EFFECTS:
                    add(references, args[0])
            for check, values in iter_card_predicates(call):
                if check in _CODE_CHECKS or check in _VALUE_CHECKS:
                    for arg in values:
                        add(references if check in _CODE_CHECKS else numbers, arg)
                elif check in _THRESHOLD_CHECKS and values:
                    add(numbers, values[0])
    return list(numbers), list(references)
