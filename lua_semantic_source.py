# 本文件静态提取 Lua 效果注册与回调代码来源，为向量接续提供内容摘要，不执行脚本

import hashlib
import re
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path


LUA_CODE_SOURCE_VERSION = 2
MAX_SOURCE_FUNCTIONS = 128
MAX_EFFECT_SOURCE_BYTES = 128 * 1024
_NATIVE_ROOTS = {'Duel', 'Card', 'Group', 'Effect', 'Debug', 'math', 'string', 'table', 'bit', 'bit32', 'coroutine'}
_LEX_TOKEN = re.compile(r'[A-Za-z_][A-Za-z_0-9]*|(?:0[xX][0-9A-Fa-f]+|\d+(?:\.\d+)?)|\.\.\.|==|~=|<=|>=|\.\.|.')


def text_sha256(text):
    """计算原始代码内容身份，不使用粗哈希或效果描述序号"""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class LuaToken:
    """保存词法位置，字符串和注释不会冒充函数及效果对象"""
    text: str
    start: int
    end: int
    literal: bool = False


def tokenize_lua(source):
    """跳过注释并完整读取字符串，保留代码片段的原始字符范围"""
    result, index = [], 0
    while index < len(source):
        if source[index].isspace():
            index += 1
            continue
        start = index
        comment = source.startswith('--', index)
        opening_at = index + 2 if comment else index
        opening = re.match(r'\[(=*)\[', source[opening_at:]) if source[opening_at:opening_at + 1] == '[' else None
        if opening:
            close = ']' + opening.group(1) + ']'
            end = source.find(close, opening_at + len(opening.group(0)))
            if end < 0:
                raise ValueError('unterminated Lua long string/comment')
            index = end + len(close)
            if not comment:
                result.append(LuaToken(source[start:index], start, index, True))
        elif comment:
            end = source.find('\n', opening_at)
            index = len(source) if end < 0 else end
        elif source[index] in "\"'":
            quote = source[index]
            index += 1
            while index < len(source):
                char = source[index]
                index += 1
                if char == '\\':
                    index += 1
                elif char == quote:
                    break
            else:
                raise ValueError('unterminated Lua quoted string')
            result.append(LuaToken(source[start:index], start, index, True))
        else:
            match = _LEX_TOKEN.match(source, index)
            index += len(match.group(0))
            result.append(LuaToken(match.group(0), start, index))
    return result


def _qualified_name(tokens, index):
    """读取静态函数/对象名字，不解析动态索引或调用表达式"""
    parts = []
    while index < len(tokens) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', tokens[index].text):
        parts.append(tokens[index].text)
        index += 1
        if index + 1 >= len(tokens) or tokens[index].text not in ('.', ':'):
            break
        parts.append(tokens[index].text)
        index += 1
    return ''.join(parts)


def _function_ranges(tokens, *, enclosing=None):
    """用块栈读取命名和匿名函数，正确处理嵌套if/循环/repeat"""
    stack, functions = [], []
    for index, token in enumerate(tokens):
        if token.literal:
            continue
        value = token.text
        if value in ('function', 'if', 'for', 'while', 'repeat'):
            name = _qualified_name(tokens, index + 1) if value == 'function' else ''
            if value == 'function' and not name and index >= 2 and tokens[index - 1].text == '=':
                first = index - 2
                while first >= 2 and tokens[first - 1].text in ('.', ':'):
                    first -= 2
                name = _qualified_name(tokens, first)
            stack.append([value, index, name, value in ('for', 'while')])
        elif value == 'do':
            if stack and stack[-1][3]:
                stack[-1][3] = False
            else:
                stack.append(['do', index, '', False])
        elif value in ('end', 'until'):
            if not stack:
                raise ValueError('unbalanced Lua block ending')
            block = stack.pop()
            if (value == 'until') != (block[0] == 'repeat'):
                raise ValueError('mismatched Lua repeat/end')
            if block[0] == 'function':
                functions.append((block[2], block[1], index))
                if stack and enclosing is not None:
                    enclosing[block[1]] = stack[-1][1]
    if stack:
        raise ValueError('unterminated Lua function/block')
    return functions


def _closing_parenthesis(tokens, opening):
    """寻找调用的配对括号，匿名函数和嵌套参数不会被提前截断"""
    depth = 0
    for index in range(opening, len(tokens)):
        if tokens[index].literal:
            continue
        if tokens[index].text == '(':
            depth += 1
        elif tokens[index].text == ')':
            depth -= 1
            if depth == 0:
                return index
    raise ValueError('unterminated Lua call')


def _free_identifiers(tokens):
    """扫描回调片段里的自由名字，函数形参和内部局部函数只遮蔽各自的词法块"""
    scopes = [set()]
    loop_variables = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        value = token.text
        index += 1
        if token.literal:
            continue
        if value == 'function':
            params = set()
            while index < len(tokens) and tokens[index].text != '(':
                if tokens[index].text == ':':
                    params.add('self')
                index += 1
            closing = _closing_parenthesis(tokens, index)
            params.update(param.text for param in tokens[index + 1:closing])
            scopes.append(params)
            index = closing + 1
        elif value in ('do', 'then', 'repeat'):
            scopes.append(loop_variables.pop(len(scopes), set()) if value == 'do' else set())
        elif value in ('end', 'until', 'elseif', 'else'):
            if len(scopes) > 1:
                scopes.pop()
            if value == 'else':
                scopes.append(set())
        elif value in ('local', 'for') and index < len(tokens):
            if tokens[index].text == 'function':
                if index + 1 >= len(tokens):
                    raise ValueError('missing Lua local function name')
                scopes[-1].add(tokens[index + 1].text)
            else:
                variables = set()
                while index < len(tokens):
                    variables.add(tokens[index].text)
                    index += 1
                    if index >= len(tokens) or tokens[index].text != ',':
                        break
                    index += 1
                if value == 'for':
                    loop_variables[len(scopes)] = variables
                else:
                    # local f=f 右侧仍然是外层的 f
                    if index + 1 < len(tokens) and tokens[index].text == '=':
                        rhs = tokens[index + 1].text
                        if rhs in variables and not any(rhs in s for s in scopes):
                            yield index + 1
                    scopes[-1].update(variables)
        elif (value[0].isalpha() or value[0] == '_') and not (index > 1 and tokens[index - 2].text in ('.', ':')):
            if not any(value in scope for scope in scopes):
                yield index - 1


# 引擎计数器的登记和读取可能位于不同回调，只连接可静态确认的本卡依赖。
_ACTIVITIES = {
    'ACTIVITY_SUMMON', 'ACTIVITY_NORMALSUMMON', 'ACTIVITY_SPSUMMON',
    'ACTIVITY_FLIPSUMMON', 'ACTIVITY_ATTACK', 'ACTIVITY_CHAIN',
}
_ACTIVITY_REGISTER = 'AddCustomActivityCounter'
_ACTIVITY_QUERY = 'GetCustomActivityCount'
_ACTIVITY_CONTROL = {'if', 'do', 'repeat', 'for', 'while', 'goto', 'return', 'function'}


def _activity_call(words, index):
    """仅认 Duel 的直接三参数调用，允许玩家表达式含嵌套调用"""
    if (index < 2 or words[index - 2:index] != ['Duel', '.']
            or index > 2 and words[index - 3] in ('.', ':', 'function')
            or words[index + 1:index + 2] != ['(']):
        return None
    args, depth, start = [], 0, index + 2
    for end in range(start, len(words)):
        value = words[end]
        if not depth and value in (',', ')'):
            if end == start:
                return None
            args.append(words[start:end])
            if value == ')':
                return (index - 2, end, args) if len(args) == 3 else None
            start = end + 1
        elif value in ('(', '{', '['):
            depth += 1
        elif value in (')', '}', ']'):
            depth -= 1
        elif value == 'function':
            return None
    return None


def _stable_activity_names(words, offset, functions, owners, members):
    """限定为没有遮蔽、重赋值或动态成员访问的常见脚本写法"""
    ends = {begin: end for ranges in functions.values() for begin, end in ranges}
    depth, parameters, body_end = 0, False, -1
    for i in range(offset, len(words)):
        word = words[i]
        if word in ('_ENV', '_G'):
            return False
        if word == 'function':
            if depth or i <= body_end or i not in ends:
                return False
            body_end = ends[i]
            parameters = True
        elif i > body_end and word in _ACTIVITY_CONTROL:
            return False
        elif word == '(':
            depth += 1
        elif word == ')':
            depth -= 1
            parameters = False
        elif word == 'Duel' or word in owners:
            if i + 3 >= len(words) or words[i + 1] != '.':
                return False
            if word in owners and words[i + 2] in members and words[i + 3] not in ('(', ')'):
                return False
            if word == 'Duel' and words[i + 2] in (_ACTIVITY_REGISTER, _ACTIVITY_QUERY) and _activity_call(words, i + 2) is None:
                return False
        elif word == 'id' or word in _ACTIVITIES:
            # 只接受实参中的键和活动类型，以及比较右值，拒绝形参、局部声明和赋值
            if parameters or not (depth and words[i - 1] in ('(', ',') or i and words[i - 1] == '~='):
                return False
    return True


def _activity_registrations(unit):
    """键限本卡卡密或文件开头 GetID() 的第二返回值，注册限本卡初始化中的直接调用"""
    card, tokens = unit['card'], unit['tokens']
    owner = f'c{card}'
    initial = unit['functions'].get(owner + '.initial_effect', [])
    if card is None or len(initial) != 1:
        return (), {}
    first, last = initial[0]
    words = [token.text for token in tokens]
    keys, owners, offset = {str(card)}, {owner}, 0
    for header in (['local', 's', ',', 'id'], ['local', 's', ',', 'id', ',', 'o']):
        prefix = header + ['=', 'GetID', '(', ')']
        if words[:len(prefix)] == prefix and words[len(prefix)] in ('function', 'local', ';'):
            keys.add('id')
            owners.add('s')
            offset = len(prefix)
            break
    result, members = {}, {'initial_effect'}
    for i, word in enumerate(words):
        if word != _ACTIVITY_REGISTER:
            continue
        call = _activity_call(words, i)
        if call is None:
            return (), {}
        begin, end, (key, activity, callback) = call
        if (not first < begin < end < last
                or words[begin - 1] not in (')', ';') or any(w in _ACTIVITY_CONTROL for w in words[first + 1:begin])
                or len(key) != 1 or key[0] not in keys
                or len(activity) != 1 or activity[0] not in _ACTIVITIES or activity[0] in result
                or len(callback) != 3 or callback[0] not in owners or callback[1] != '.'):
            return (), {}
        name = owner + '.' + callback[2]
        members.add(callback[2])
        result[activity[0]] = name, unit['source'][tokens[begin].start:tokens[end].end]
    for member in members:
        definitions = unit['functions'].get(owner + '.' + member, [])
        if len(definitions) != 1 or words[definitions[0][0] + 1] not in owners:
            return (), {}
    if not _stable_activity_names(words, offset, unit['functions'], owners, members):
        return (), {}
    return keys, result


def _activity_links(unit, tokens):
    """返回已核实的本卡过滤器与注册原文，动态或歧义路径返回未解析标记"""
    keys, registrations = _activity_registrations(unit)
    words = [token.text for token in tokens]
    for i, word in enumerate(words):
        if word != _ACTIVITY_QUERY:
            continue
        call = _activity_call(words, i)
        if call is not None:
            key, _, activity = call[2]
            if len(key) == len(activity) == 1 and key[0] in keys and activity[0] in registrations:
                yield registrations[activity[0]]
                continue
        yield 'activity_counter', None


def _state_fields(code, owner):
    """仅识别本卡脚本表的直接字段读写。忽略函数调用、动态字段和受遮蔽的局部名。"""
    tokens = tokenize_lua(code)
    reads, writes = set(), set()
    for i in _free_identifiers(tokens):
        if tokens[i].text not in ('s', owner) or i + 3 >= len(tokens) or tokens[i + 1].text != '.':
            continue
        name, after = tokens[i + 2].text, tokens[i + 3].text
        if name.isidentifier() and after not in ('(', ':', '.'):
            (writes if after == '=' else reads).add(name)
    return reads, writes


class LuaCodeSourceIndex:
    """缓存静态代码索引，辅助函数仅在被引用时加入效果来源"""

    def __init__(self, script_dir):
        """登记脚本目录，缓存仅用于一次提取，不参与模型推理"""
        self.root = Path(script_dir).resolve()
        self.units = OrderedDict()
        self.helpers = {}
        for filename in ('utility.lua', 'procedure.lua'):
            path = self.root / filename
            if path.is_file():
                unit = self._load(path)
                for name in unit['functions']:
                    self.helpers.setdefault(name, []).append(unit)

    @staticmethod
    def _canonical(name, card):
        """统一可证明的s/aux别名，不猜动态函数名"""
        if name.startswith('s.') and card is not None:
            return f'c{card}.' + name[2:]
        return 'Auxiliary.' + name[4:] if name.startswith('aux.') else name

    def _load(self, path, source=None):
        """读取并按词法构建函数索引，拒绝目录外的依赖路径"""
        path = Path(path)
        if path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError('Lua dependency must stay inside the script directory')
        path = path.resolve()
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        if path.name in self.units and self.units[path.name]['signature'] == signature and (source is None or text_sha256(source) == self.units[path.name]['sha256']):
            self.units.move_to_end(path.name)
            return self.units[path.name]
        source = source if source is not None else path.read_text(encoding='utf-8', errors='ignore')
        tokens = tokenize_lua(source)
        enclosing = {}
        ranges = _function_ranges(tokens, enclosing=enclosing)
        match = re.fullmatch(r'c(\d+)\.lua', path.name)
        card = int(match.group(1)) if match else None
        functions, local_callbacks = {}, {}
        for name, start, end in ranges:
            if name:
                if start in enclosing and '.' not in name and ':' not in name:
                    # 嵌套局部函数已随外层函数完整提取，禁止作为全文件公共回调
                    local_callbacks.setdefault(enclosing[start], {}).setdefault(name, []).append((start, end))
                    continue
                canonical = self._canonical(name, card)
                functions.setdefault(canonical, []).append((start, end))
        top_ranges = sorted((tokens[start].start, tokens[end].end) for _, start, end in ranges)
        context, cursor = [], 0
        for start, end in top_ranges:
            if start >= cursor:
                context.append(source[cursor:start])
            cursor = max(cursor, end)
        context.append(source[cursor:])
        # 移除纯注释，但保留字面量和顶层常量/别名，不引入卡面描述文本
        context_tokens = tokenize_lua('\n'.join(context))
        context_code = ' '.join(token.text for token in context_tokens)
        unit = {'filename': path.name, 'source': source, 'tokens': tokens, 'card': card,
                'local_callbacks': local_callbacks,
                'functions': functions, 'context': context_code, 'sha256': text_sha256(source), 'signature': signature}
        self.units[path.name] = unit
        while len(self.units) > 256:
            self.units.popitem(last=False)
        return unit

    def is_current(self, card_data, path):
        """同时核对提取版本、主脚本和实际依赖，缺来源的旧卡必须补提取"""
        identity = card_data.get('code_source', {})
        if identity.get('version') != LUA_CODE_SOURCE_VERSION:
            return False
        unit = self._load(path)
        dependencies = identity.get('files', {})
        if dependencies.get(unit['filename']) != unit['sha256']:
            return False
        for filename, digest in dependencies.items():
            target = self.root / filename
            if not target.is_file() or self._load(target)['sha256'] != digest:
                return False
        return all(effect.get('raw_code', '').strip() and effect.get('code_source', {}).get('sha256') == text_sha256(effect['raw_code'])
                   for effect in card_data.get('effects', [])[:8])

    def _resolve(self, name, unit):
        """只查找唯一静态函数，公开Core API不展开为私有实现"""
        name = self._canonical(name, unit['card'])
        if name in unit['functions']:
            return (unit, name) if len(unit['functions'][name]) == 1 else None
        owner = re.match(r'c(\d+)\.', name)
        if owner and (self.root / f'c{owner.group(1)}.lua').is_file():
            other = self._load(self.root / f'c{owner.group(1)}.lua')
            if len(other['functions'].get(name, [])) == 1:
                return other, name
        candidates = self.helpers.get(name, [])
        return (candidates[0], name) if len(candidates) == 1 and len(candidates[0]['functions'][name]) == 1 else None

    def _references(self, code, unit, local_callbacks=None, before=None):
        """读取函数引用和回调参数，去掉CreateEffect等原生API"""
        tokens = tokenize_lua(code)
        names = []
        for index in _free_identifiers(tokens):
            name = _qualified_name(tokens, index)
            if local_callbacks and name in local_callbacks and local_callbacks[name][0][0] < before:
                # 仅 initial_effect 直接定义且在本次引用前声明的局部回调可进入该注册
                locations = [r for r in local_callbacks[name] if r[0] < before]
                scoped = dict(unit, functions={name: locations}, module=unit)
                names.append((name, (scoped, name) if len(locations) == 1 else None))
                continue
            if '.' not in name and name not in unit['functions']:
                continue
            resolved = self._resolve(name, unit)
            if resolved is not None:
                names.append((name, resolved))
            elif name.split('.')[0] not in _NATIVE_ROOTS and re.match(r'(?:s|aux|Auxiliary|c\d+)\.', name):
                # Stringid/GetID和常量字段不是遗漏的效果回调
                following = index + len(re.findall(r'[A-Za-z_][A-Za-z_0-9]*|[.:]', name))
                is_constant = re.search(r'\b' + re.escape(name).replace(r'\.', r'\s*\.\s*') + r'\s*=', unit['context'])
                if following < len(tokens) and tokens[following].text in ('(', ')', ',') and not name.endswith('.Stringid') and not is_constant:
                    names.append((name, None))
        return names

    @staticmethod
    def _link_activity(code, unit, blocks, queue, unresolved):
        """计数查询和注册可分处两个函数，只追加静态可证的注册和过滤回调"""
        if 'GetCustomActivityCount' not in code:
            return
        for name, registration in _activity_links(unit, tokenize_lua(code)):
            if registration is None:
                unresolved.add(name)
                continue
            block = ('registration', name, registration)
            if block in blocks:
                continue
            if (len(blocks) >= 255 or sum(len(b[2].encode('utf-8')) for b in blocks)
                    + len(registration.encode('utf-8')) > MAX_EFFECT_SOURCE_BYTES):
                unresolved.add('source_capacity')
                continue
            blocks.append(block)
            queue.append((name, (unit, name)))

    def _link_recorders(self, unit, tokens, listeners, blocks, unresolved):
        """沿本卡回调读取的字段回溯监听器。只补向量来源，不把监听器注册当成可发动效果。"""
        owner = f"c{unit['card']}"
        needed = set()
        for role, name, code in blocks:
            if role == 'callback' and name.startswith(owner + '.'):
                needed.update(_state_fields(code, owner)[0])
        pending = {}
        for op, spans in listeners:
            if not op:
                continue
            name = self._canonical(op, unit['card'])
            locations = unit['functions'].get(name, ())
            if not name.startswith(owner + '.') or len(locations) != 1:
                continue
            a, b = locations[0]
            code = unit['source'][unit['tokens'][a].start:unit['tokens'][b].end]
            pending[name] = (*_state_fields(code, owner), spans, code)
        while pending:
            linked = [name for name, (_, writes, _, _) in pending.items() if writes & needed]
            if not linked:
                break
            for name in linked:
                reads, _, spans, code = pending.pop(name)
                registration = '\n'.join(unit['source'][tokens[a].start:tokens[b].end] for a, b in spans)
                extra = [('registration', name, registration), ('callback', name, code)]
                extra = [block for block in extra if block not in blocks]
                if (len(blocks) + len(extra) > 256
                        or sum(len(s.encode('utf8')) + 1 for _, _, s in blocks + extra) > MAX_EFFECT_SOURCE_BYTES):
                    unresolved.add('source_capacity')
                    return
                blocks.extend(extra)
                needed.update(reads)

    def augment(self, card_data, path, source=None, *, extract_slot=None, classify=None, effect_codes=None):
        """按创建对象补注册、克隆覆盖及回调闭包，结构字段与代码向量共用同一来源"""
        unit = self._load(path, source)
        initial = unit['functions'].get(f"c{card_data['id']}.initial_effect", [])
        if len(initial) != 1:
            raise ValueError(f"无法证明Lua initial_effect来源: {unit['filename']}")
        start, end = initial[0]
        callbacks = unit['local_callbacks'].get(start)
        scoped_references = {}
        tokens, registrations = unit['tokens'][start:end + 1], []
        registration_runs = []

        def register_fragment(owner, first, last):
            if owner == len(registrations):
                registrations.append([])
                registration_runs.append([])
            registrations[owner].append(unit['source'][tokens[first].start:tokens[last].end])
            # 旧代码向量仍沿用拼接文本。结构化参数不能跨过条件、赋值等中间语句绑定。
            runs = registration_runs[owner]
            if runs and all(t.text == ';' for t in tokens[runs[-1][1] + 1:first]):
                runs[-1][1] = last
            else:
                runs.append([first, last])

            if callbacks:
                refs = self._references(registrations[owner][-1], unit, callbacks, start + first)
                scoped_references.setdefault(owner, []).extend(refs)

        from lua_effects import scan_objects
        listeners = []
        groups = scan_objects(tokens, register_fragment, card=unit['card'], effect_codes=effect_codes,
                              listeners=listeners)
        if classify is not None:
            card_data['effects'] = [{'slot': slot + 1} for slot in range(len(groups))]
        if len(registrations) != len(card_data['effects']):
            raise ValueError(f"Lua代码来源槽数与结构解析不一致: {unit['filename']} ({len(registrations)}/{len(card_data['effects'])})")
        files = {unit['filename']: unit['sha256']}
        for slot, (effect, registration) in enumerate(zip(card_data['effects'], registrations)):
            blocks = [('context', unit['filename'], unit['context']), ('registration', f"slot{effect['slot']}", '\n'.join(registration))]
            queue = deque(scoped_references.get(slot, ()) if callbacks else self._references(blocks[-1][2], unit))
            # 只给结构化通道传卡片定义的回调。公共库仍完整参与代码向量。
            library_blocks = set()
            seen, unresolved = set(), set()
            self._link_activity(blocks[-1][2], unit, blocks, queue, unresolved)
            while queue:
                name, resolved = queue.popleft()
                if resolved is None:
                    unresolved.add(name)
                    continue
                target, canonical = resolved
                first, last = target['functions'][canonical][0]
                key = target['filename'], first
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > MAX_SOURCE_FUNCTIONS:
                    unresolved.add('function_capacity')
                    break
                code = target['source'][target['tokens'][first].start:target['tokens'][last].end]
                context = target['context'] if target is not unit and target['context'] and not any(block[0] == 'context' and block[1] == target['filename'] for block in blocks) else ''
                if (len(blocks) + bool(context) >= 256 or sum(len(block[2].encode('utf-8')) for block in blocks)
                        + len(code.encode('utf-8')) + len(context.encode('utf-8')) > MAX_EFFECT_SOURCE_BYTES):
                    unresolved.add('source_capacity')
                    continue
                if target['filename'] not in files:
                    files[target['filename']] = target['sha256']
                if context:
                    blocks.append(('context', target['filename'], context))
                if target['card'] is None:
                    library_blocks.add(len(blocks))
                blocks.append(('callback', canonical, code))
                if target.get('module', target) is unit:
                    self._link_activity(code, unit, blocks, queue, unresolved)
                elif 'GetCustomActivityCount' in code:
                    unresolved.add('activity_counter')
                if 'module' in target:
                    queue.extend(self._references(code, target['module'], callbacks, first + 1))
                else:
                    queue.extend(self._references(code, target))
            if extract_slot is not None or classify is not None:
                parts = [('registration', blocks[1][1], unit['source'][tokens[a].start:tokens[b].end])
                         for a, b in registration_runs[slot]]
                parts.extend(block for i, block in enumerate(blocks) if i > 1
                             and block[0] != 'context' and i not in library_blocks)
                if extract_slot is not None:
                    extract_slot(effect, parts)
                if classify is not None:
                    classify(effect, parts, groups[slot])
            if listeners and groups[slot][0].supplemental:
                self._link_recorders(unit, tokens, listeners, blocks, unresolved)
            text, spans = '', []
            for role, name, code in blocks:
                if not code.strip():
                    continue
                offset = len(text)
                text += code.strip() + '\n'
                spans.append({'role': role, 'name': name, 'start': offset, 'end': len(text) - 1})
            effect['raw_code'] = text.rstrip('\n')
            effect['code_source'] = {'version': LUA_CODE_SOURCE_VERSION, 'sha256': text_sha256(effect['raw_code']),
                                     'blocks': spans, 'complete': not unresolved, 'unresolved': sorted(unresolved)}
        card_data['code_source'] = {'version': LUA_CODE_SOURCE_VERSION, 'files': dict(sorted(files.items()))}
        return card_data
