"""按 Lua 对象追踪直接注册、克隆与回调。仅在静态语义生成时使用。"""

import re
from dataclasses import dataclass, field

from lua_semantic_source import (
    _closing_parenthesis, _free_identifiers, _function_ranges, tokenize_lua,
)

CLASSIFICATION_VERSION = 4
_VARIABLE = re.compile(r'e\d*')
_SETTERS = {'SetType', 'SetCode', 'SetRange', 'SetDescription', 'SetCategory',
            'SetTarget', 'SetOperation', 'SetCost', 'SetCondition'}


@dataclass
class Registration:
    slot: int
    setters: dict = field(default_factory=dict)
    registered: bool = False
    granted: bool = False
    on_card: bool = False
    supplemental: bool = False

    def set(self, method, argument, conditional):
        # 条件赋值的实际分支未知，不用最后一个分支冒充确定结果。
        if conditional and self.setters.get(method) != argument:
            argument = None
        if method == 'SetType' and argument:
            flags = _flags(argument, 'EFFECT_TYPE_')
            # 内核 SetType 覆盖从 Clone 继承的区域或事件。保留脚本省略时的默认写法。
            if 'EFFECT_TYPE_ACTIVATE' in flags:
                self.setters.pop('SetRange', None)
            elif 'EFFECT_TYPE_FLIP' in flags:
                self.setters.pop('SetCode', None)
        self.setters[method] = argument


def _extra_effect(obj, card, effect_codes):
    """非标准名字只收直接注册到本卡的效果。事件编号本身不能证明有独立操作。"""
    if not obj.on_card:
        return False
    desc = description_id(obj, card)
    if desc and desc >> 4 == card:
        return True
    code = obj.setters.get('SetCode') or ''
    return bool(re.fullmatch(r'EFFECT_(?!(?:TYPE|FLAG2?|COUNT_CODE)_)[A-Z0-9_]+', code)
                and (effect_codes is None or code in effect_codes))


def scan_objects(tokens, on_fragment=None, *, card=0, effect_codes=None, listeners=None):
    """每个已建模 CreateEffect 拥有一槽，Clone 复制当时的字段，后续覆盖互不影响。"""
    groups, variables, frames = [], {}, []
    fragments = []
    words = [t.text for t in tokens]
    depths = {}

    def emit(obj, first, last):
        if on_fragment:
            fragments[obj.slot].append((first, last))

    def assign(name, obj, local):
        if frames and local:
            frames[-1].setdefault(name, variables.get(name))
        variables[name] = obj
        if obj is not None:
            depths[id(obj)] = len(frames)

    i = 0
    while i < len(words):
        word = words[i]
        part = words[i:i + 9]
        if word in ('then', 'do', 'repeat'):
            frames.append({})
        elif word in ('end', 'until', 'else', 'elseif') and frames:
            variables.update(frames.pop())
            if word == 'else':
                frames.append({})
        elif (len(part) == 9 and word == 'local' and part[1].isidentifier()
              and part[2:] == ['=', 'Effect', '.', 'CreateEffect', '(', 'c', ')']):
            obj = Registration(len(groups), supplemental=not _VARIABLE.fullmatch(part[1]))
            groups.append([obj])
            fragments.append([])
            assign(part[1], obj, True)
            emit(obj, i, i + 8)
            i += 9
            continue
        elif word == 'local' or (len(part) > 1 and part[1] == '='):
            local = int(word == 'local')
            statement = part[local:]
            if (len(statement) >= 7 and statement[1] == '=' and variables.get(statement[2])
                    and statement[3:7] == [':', 'Clone', '(', ')']):
                parent = variables[statement[2]]
                obj = Registration(parent.slot, parent.setters.copy())
                groups[obj.slot].append(obj)
                assign(statement[0], obj, local)
                emit(obj, i, i + local + 6)
                i += local + 7
                continue
            if statement and statement[0] in variables:
                assign(statement[0], None, local)
        elif len(part) >= 4 and part[3] == '(' and (part[1] == ':' or part[:3] == ['Duel', '.', 'RegisterEffect']):
            last = _closing_parenthesis(tokens, i + 3)
            obj = variables.get(word)
            if part[2] == 'RegisterEffect' and i + 4 < last:
                obj = variables.get(words[i + 4])
                if obj:
                    obj.registered = True
                    if word == 'c' and part[1] == ':' and (i == 0 or words[i - 1] not in ('.', ':')):
                        obj.on_card |= i + 5 == last or words[i + 5] == ','
            elif obj and part[2] in _SETTERS:
                arg = ''.join(words[i + 4:last])
                if i + 4 < last and words[i + 4] == 'function':
                    arg = ' '.join(words[i + 4:last])
                obj.set(part[2], arg, len(frames) > depths[id(obj)])
            elif obj and part[2] == 'SetLabelObject' and i + 5 == last:
                target = variables.get(words[i + 4])
                if target:
                    target.granted = True
            if obj and part[1] == ':':
                emit(obj, i, last)
            i = last + 1
            continue
        i += 1
    # 必须先收齐原有槽再追加。按出现顺序插入会改变后续旧槽的描述、向量与模型输入。
    ordered = [g for g in groups if not g[0].supplemental]
    for group in groups:
        root = group[0]
        if not root.supplemental:
            continue
        if any(_extra_effect(obj, card, effect_codes) for obj in group):
            ordered.append(group)
        elif (listeners is not None and root.on_card and len(group) == 1
              and 'EFFECT_TYPE_CONTINUOUS' in _flags(root.setters.get('SetType'), 'EFFECT_TYPE_')
              and _flags(root.setters.get('SetCode'), 'EVENT_')
              and not {'SetDescription', 'SetCategory', 'SetTarget', 'SetCost'} & root.setters.keys()):
            listeners.append((root.setters.get('SetOperation'), fragments[root.slot]))
    for slot, group in enumerate(ordered):
        if on_fragment:
            for first, last in fragments[group[0].slot]:
                on_fragment(slot, first, last)
        for obj in group:
            obj.slot = slot
    return ordered


def registration_groups(source, *, card=0, effect_codes=None):
    """从 initial_effect 独立重建描述绑定，排除注释、字符串及其他全局函数。"""
    tokens = tokenize_lua(source)
    initial = [(start, end) for name, start, end in _function_ranges(tokens)
               if name.endswith('.initial_effect')]
    if len(initial) != 1:
        return []
    first, last = initial[0]
    return scan_objects(tokens[first:last + 1], card=card, effect_codes=effect_codes)


def selected_objects(group):
    """同槽有实际注册时，未注册的原型不冒充生效变体。"""
    return [obj for obj in group if obj.registered or obj.granted] or group


def description_id(obj, card):
    """返回静态完整描述，0 表示没有绑定，None 表示调用存在但不能确认。"""
    expr = obj.setters.get('SetDescription', '')
    if not expr:
        return 0 if expr == '' else None
    match = re.fullmatch(r'(?:aux\.)?Stringid\((id|[0-9]+|0[xX][a-fA-F0-9]+),(\d+)\)', expr)
    if not match:
        return None
    value, offset = match[1], int(match[2])
    owner = card if value == 'id' else int(value, 16 if value.lower().startswith('0x') else 10)
    if 0 < owner <= 0x0FFFFFFF and 0 <= offset < 16:
        return (owner << 4) | offset
    return None


def _flags(expr, prefix):
    """只取显式注册的常量。字符串、条件选择以及其他调用参数不能作为确定声明。"""
    if not expr or not re.fullmatch(r'[\w()+|]+', expr):
        return []
    parts = re.split(r'[+|]', expr.replace('(', '').replace(')', ''))
    if not all(re.fullmatch(prefix + r'[A-Z0-9_]+', item) for item in parts):
        return []
    return list(dict.fromkeys(parts))


def _range(expr):
    if expr and re.fullmatch(r'(?:0[xX][0-9a-fA-F]{1,8}|[0-9]{1,10})', expr):
        from lua_requirements import _mask_labels
        return list(_mask_labels('locations', int(expr, 16 if expr.lower().startswith('0x') else 10)))
    return _flags(expr, 'LOCATION_')


def _metadata(obj, card, high_constants):
    fields = obj.setters
    code = fields.get('SetCode')
    desc = fields.get('SetDescription') or ''
    numeric_desc = int(desc) if re.fullmatch(r'[0-9]{1,9}', desc) else None
    # SetType 接受 uint32，保留真实低位类型。不能把越界位误读作效果分类。
    types = fields.get('SetType')
    if types and high_constants:
        types = re.sub(r'\+(CATEGORY_[A-Z_0-9]+)\b', lambda m: '' if m[1] in high_constants else m[0], types)
    return {
        'type': _flags(types, 'EFFECT_TYPE_'),
        'code': [code] if code else [],
        'range': _range(fields.get('SetRange')),
        'categories': _flags(fields.get('SetCategory'), 'CATEGORY_'),
        'description': numeric_desc if numeric_desc is not None else description_id(obj, card),
        'operation': fields.get('SetOperation', ''),
    }


def _callback(name, card, functions):
    if not name:
        return ''
    if name.startswith('function '):
        return name
    if name.startswith('s.'):
        name = f'c{card}.' + name[2:]
    return functions.get(name, '')


def _announced_categories(body):
    """只采纳当前效果向内核声明的操作，不把查询对方效果或新建效果的类别算进来。"""
    from lua_numeric import iter_lua_calls
    if 'OperationInfo' not in body:
        return
    tokens = tokenize_lua(body)
    free = set(_free_identifiers(tokens))
    nested = [(first, last) for _, first, last in _function_ranges(tokens) if first > 0]
    for call in iter_lua_calls(tokens):
        if (call.name in ('Duel.SetOperationInfo', 'Duel.SetPossibleOperationInfo')
                and len(call.args) >= 2 and call.start in free and call.args[0] == ('0',)
                and not any(a < call.start < b for a, b in nested)):
            yield from _flags(''.join(call.args[1]), 'CATEGORY_')


def classify_slot(effect, blocks, group, card, effect_codes, templates, high_constants=()):
    """先按对象读最终字段，再将同源克隆投影回旧槽。保留变体之间的字段对应关系。"""
    functions = {name: body for role, name, body in blocks if role == 'callback'}
    members = selected_objects(group)
    variants = [_metadata(obj, card, high_constants) for obj in members]
    if len(group) > 1:
        effect['registration_variants'] = variants
    for field_name in ('type', 'code', 'range'):
        effect[field_name] = list(dict.fromkeys(v for variant in variants for v in variant[field_name]))
    categories = []
    for obj, variant in zip(members, variants):
        official = variant['categories'].copy()
        for setter in ('SetTarget', 'SetOperation'):
            body = _callback(obj.setters.get(setter), card, functions)
            official.extend(_announced_categories(body))
        if official:
            categories.extend(official)
            continue
        operation = _callback(variant['operation'], card, functions)
        if operation:
            categories.append(templates.operation(operation, effect, card, functions))
        elif ('SetOperation' not in obj.setters and len(variant['code']) == 1
              and variant['code'][0] in effect_codes):
            categories.append(templates.passive(variant['code'][0], effect, card))
    effect['categories'] = list(dict.fromkeys(categories)) or ['CUSTOM_HASH_EMPTY']
