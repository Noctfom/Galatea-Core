# 本文件负责把 Core 运行时效果标识精确绑定到 Lua 代码语义槽，不解析卡面描述文本

from collections import defaultdict
import sqlite3


MAX_MODELED_EFFECT_SLOTS = 8
RUNTIME_DESC_FIELD = "runtime_desc_ids"
_RUNTIME_EFFECT_SLOTS = {}


def inspect_card_description_links(card_code, card_data, reader, *, menu_slots=None):
    """单卡页只展示本卡唯一绑定的本地文本。跨卡借号、父级线索和无字条目保留原号。"""
    from public_hint_semantics import PUBLIC_HINT_PARENT_DESCS_FIELD

    card = int(card_code)
    owners = defaultdict(set)
    exact = set()
    for index, effect in enumerate(card_data.get('effects', ()), 1):
        slot = int(effect.get('slot', index))
        for field in (RUNTIME_DESC_FIELD, PUBLIC_HINT_PARENT_DESCS_FIELD):
            for desc in effect.get(field, ()):
                if type(desc) is int and 0 < desc <= 0xffffffff:
                    owners[desc].add(slot)
                    if field == RUNTIME_DESC_FIELD:
                        exact.add((desc, slot))
    links = defaultdict(list)
    for desc, slots in sorted(owners.items()):
        code, offset = divmod(desc, 16)
        for slot in sorted(slots):
            text = ''
            if menu_slots and any(other != slot for other in menu_slots.get(desc, ())):
                status = 'menu_overlap'
            elif len(slots) != 1:
                status = 'shared'
            elif (desc, slot) not in exact:
                status = 'context'
            elif code != card:
                status = 'foreign'
            else:
                try:
                    conn = getattr(reader, 'conn', None)
                    row = conn.execute(f'SELECT str{offset + 1} FROM texts WHERE id=?', (card,)).fetchone() if conn else None
                except sqlite3.Error:
                    row = None
                if row and isinstance(row[0], str) and row[0].strip() not in ('', '???'):
                    text = row[0].strip()
                status = 'reference' if text else 'missing'
            links[slot].append((desc, status, text))
    return dict(links)


def _option_id(arg, card):
    """只接受直接系统号或本卡的 Stringid，不把任意描述反解为效果来源。"""
    if len(arg) == 1 and arg[0].isdecimal() and 0 < int(arg[0]) < 2048:
        return int(arg[0])
    if arg[:2] in (('aux', '.'), ('Auxiliary', '.')):
        arg = arg[2:]
    if (len(arg) == 6 and arg[:2] == ('Stringid', '(') and arg[2] in ('id', str(card))
            and arg[3] == ',' and arg[4].isdecimal() and int(arg[4]) < 16 and arg[5] == ')'
            and 128 <= int(card) <= 0x0fffffff):
        return int(card) * 16 + int(arg[4])


def _local_options(words, name, card):
    """只读同一回调内新建的局部表。出现重赋值、别名或未知写入就放弃整组。"""
    found = []
    declared = False
    for i, word in enumerate(words):
        if word != name:
            continue
        tail = words[i+1:]
        paired_tables = (len(tail) >= 8 and tail[0] == ',' and tail[1].isidentifier()
                         and tail[2:8] == ('=', '{', '}', ',', '{', '}'))
        if not declared and i and words[i-1] == 'local' and (tail[:3] == ('=', '{', '}') or paired_tables):
            declared = True
            continue
        if not declared or tail[:1] != ('[',) or tail[2:4] != (']', '='):
            return ()
        for size in (1, 6, 8):
            if len(tail) < 4 + size:
                continue
            value = _option_id(tail[4:4+size], card)
            next_word = tail[4+size:5+size]
            if value and (not next_word or next_word[0] == ';' or (
                    next_word[0].isidentifier() and next_word[0] not in ('and', 'or'))):
                found.append(value)
                break
        else:
            return ()
    return tuple(found)


def _helper_label(arg):
    # aux.SelectFromOptions(tp, {条件, 显示编号, 返回值}, ...) 只显示第二项。
    if arg[:1] != ('{',) or arg[-1:] != ('}',):
        return ()
    depth, commas = 0, []
    for i, word in enumerate(arg):
        if word == ',' and depth == 1:
            commas.append(i)
        depth += (word in ('(', '[', '{')) - (word in (')', ']', '}'))
    if len(commas) in (1, 2):
        return arg[commas[0]+1:commas[1] if len(commas) == 2 else -1]
    return ()


def _shadows_card_id(words):
    """拒绝同名参数、局部声明、循环变量及多变量赋值中的 id。"""
    if 'id' not in words:
        return False
    if 'id' in words[:words.index(')')]:
        return True
    for i, name in enumerate(words):
        if name != 'id':
            continue
        left = right = i
        while left >= 2 and words[left - 1] == ',' and words[left - 2].isidentifier():
            left -= 2
        while right + 2 < len(words) and words[right + 1] == ',' and words[right + 2].isidentifier():
            right += 2
        if (left and words[left - 1] in ('local', 'for')) or words[right + 1:right + 2] in (('=',), ('in',)):
            return True
    return False


def inspect_option_menus(card_code, card_data):
    """只读诊断。返回 (槽号、回调、可能引用的描述号)，不写入运行时槽表。"""
    from lua_numeric import iter_lua_calls
    from lua_semantic_source import tokenize_lua

    for effect in card_data.get('effects', ()):
        source = effect.get('raw_code', '')
        for block in effect.get('code_source', {}).get('blocks', ()):
            callback = block.get('name', '')
            if block.get('role') != 'callback' or not callback.startswith(f'c{card_code}.'):
                continue
            body = source[block['start']:block['end']]
            if 'SelectOption' not in body and 'SelectFromOptions' not in body:
                continue
            tokens = tokenize_lua(body)
            words = tuple(t.text for t in tokens)
            if words.count('function') != 1 or ')' not in words:
                continue
            # id 也可能是本回调自己的形参或临时变量，此时不能断言它等于卡密。
            if _shadows_card_id(words):
                continue
            for call in iter_lua_calls(tokens):
                args = call.args[1:]
                if call.name in ('aux.SelectFromOptions', 'Auxiliary.SelectFromOptions'):
                    ids = tuple(_option_id(_helper_label(a), card_code) for a in args)
                elif call.name == 'Duel.SelectOption':
                    if (len(args) == 1 and len(args[0]) == 6 and args[0][-1] == ')'
                            and args[0][:4] == ('table', '.', 'unpack', '(')):
                        ids = _local_options(words[:call.start], args[0][4], card_code)
                    else:
                        ids = tuple(_option_id(a, card_code) for a in args)
                else:
                    continue
                if ids and all(ids):
                    yield effect['slot'], callback, ids


def extract_runtime_effect_bindings(lua_source, card_code, *, groups=None, effect_codes=None):
    """只采用实际对象的最终描述，含克隆覆盖。多槽同号连同超容量槽一并消歧。"""
    from lua_effects import description_id, registration_groups, selected_objects
    if groups is None:
        groups = registration_groups(str(lua_source or ""), card=int(card_code), effect_codes=effect_codes)
    desc_to_slots = defaultdict(set)
    unresolved_count = 0
    for slot_index, group in enumerate(groups):
        for obj in selected_objects(group):
            runtime_desc = description_id(obj, int(card_code))
            if runtime_desc is None:
                unresolved_count += 1
            elif runtime_desc:
                desc_to_slots[runtime_desc].add(slot_index)
    bindings = {}
    ambiguous_desc_ids = []
    for runtime_desc, slots in desc_to_slots.items():
        if len(slots) > 1:
            ambiguous_desc_ids.append(runtime_desc)
        elif min(slots) < MAX_MODELED_EFFECT_SLOTS:
            bindings[runtime_desc] = min(slots)
    return {
        "bindings": bindings,
        "ambiguous_desc_ids": tuple(sorted(ambiguous_desc_ids)),
        "unresolved_count": unresolved_count,
    }


def apply_runtime_effect_bindings(card_data, lua_source, card_code, *, groups=None, effect_codes=None):
    """把 Lua 对象绑定结果写回对应语义槽，返回内容是否发生变化"""
    if not isinstance(card_data, dict):
        return False
    effects = card_data.get("effects", [])
    if not isinstance(effects, list):
        return False
    extracted = extract_runtime_effect_bindings(lua_source, card_code, groups=groups, effect_codes=effect_codes)
    desc_ids_by_slot = defaultdict(list)
    for runtime_desc, slot_index in extracted["bindings"].items():
        desc_ids_by_slot[int(slot_index)].append(int(runtime_desc))

    changed = False
    for fallback_slot, effect in enumerate(effects, start=1):
        if not isinstance(effect, dict):
            continue
        try:
            slot_index = int(effect.get("slot", fallback_slot)) - 1
        except (TypeError, ValueError):
            continue
        desired = sorted(set(desc_ids_by_slot.get(slot_index, [])))
        previous = effect.get(RUNTIME_DESC_FIELD)
        if desired:
            if previous != desired:
                effect[RUNTIME_DESC_FIELD] = desired
                changed = True
        elif RUNTIME_DESC_FIELD in effect:
            del effect[RUNTIME_DESC_FIELD]
            changed = True
    return changed


def build_runtime_effect_binding_catalog(knowledge_base):
    """校验知识库中的运行时绑定，并构造卡号与完整 desc 到槽位的映射"""
    if not isinstance(knowledge_base, dict):
        raise ValueError("knowledge base must be a JSON object")
    catalog = {}
    for raw_card_code, card_data in knowledge_base.items():
        if not str(raw_card_code).isdigit() or not isinstance(card_data, dict):
            continue
        card_code = int(raw_card_code) & 0x7FFFFFFF
        effects = card_data.get("effects", [])
        if not isinstance(effects, list):
            continue
        for fallback_slot, effect in enumerate(effects, start=1):
            if not isinstance(effect, dict):
                continue
            try:
                slot_index = int(effect.get("slot", fallback_slot)) - 1
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid runtime effect slot for card {card_code}"
                ) from error
            raw_desc_ids = effect.get(RUNTIME_DESC_FIELD, [])
            if not isinstance(raw_desc_ids, list):
                raise ValueError(
                    f"{RUNTIME_DESC_FIELD} must be a list for card {card_code}"
                )
            if raw_desc_ids and not 0 <= slot_index < MAX_MODELED_EFFECT_SLOTS:
                raise ValueError(
                    f"runtime effect binding exceeds modeled slots for card {card_code}"
                )
            for raw_desc in raw_desc_ids:
                if isinstance(raw_desc, bool) or not isinstance(raw_desc, int):
                    raise ValueError(
                        f"runtime effect desc must be an integer for card {card_code}"
                    )
                runtime_desc = int(raw_desc)
                if not 0 < runtime_desc <= 0xFFFFFFFF:
                    raise ValueError(
                        f"runtime effect desc is outside uint32 for card {card_code}"
                    )
                key = (card_code, runtime_desc)
                previous_slot = catalog.get(key)
                if previous_slot is not None and previous_slot != slot_index:
                    raise ValueError(
                        f"runtime effect desc maps to multiple slots for card {card_code}: "
                        f"{runtime_desc}"
                    )
                catalog[key] = slot_index
    return catalog


def register_runtime_effect_bindings(knowledge_base):
    """登记当前知识库的运行时效果绑定，供 GameState 和编码器无 I/O 查询"""
    return register_runtime_effect_binding_catalog(
        build_runtime_effect_binding_catalog(knowledge_base)
    )


def register_runtime_effect_binding_catalog(catalog):
    """登记已经过静态语义编译器校验的运行时效果绑定。"""
    global _RUNTIME_EFFECT_SLOTS
    if not isinstance(catalog, dict):
        raise ValueError("runtime effect binding catalog must be a dictionary")
    _RUNTIME_EFFECT_SLOTS = dict(catalog)
    return len(_RUNTIME_EFFECT_SLOTS)


def resolve_runtime_effect_slot(card_code, runtime_desc):
    """返回已证明的零基语义槽；缺失、动态或歧义绑定返回 None"""
    try:
        key = (
            int(card_code) & 0x7FFFFFFF,
            int(runtime_desc) & 0xFFFFFFFF,
        )
    except (TypeError, ValueError):
        return None
    if key[1] == 0:
        return None
    # 异画运行原版 Lua，描述号仍须与脚本的完整绑定逐位相同
    from card_reader import card_db

    return _RUNTIME_EFFECT_SLOTS.get((card_db.get_base_code(key[0]), key[1]))
