"""语义知识库的只读浏览器。界面只在访问单卡或图鉴时读对应资产。"""

import json
import mmap
from pathlib import Path
import re
import sqlite3

import pandas as pd
import streamlit as st

from effect_slot_binding import inspect_card_description_links, inspect_option_menus
from replay_utils import replay_option_id, replay_option_text
from semantic_lookup import REQUIREMENT_GROUPS, SEMANTIC_RELATION_SLOTS


def semantic_navigation(_):
    """使用可由按钮切换的本页导航，兼容不支持受控 tabs 的 Streamlit。"""
    pages = {
        'build': _("⚙️ 执行中枢", "⚙️ Execution Hub"),
        'hash': _("🧬 特殊效果图鉴", "🧬 Custom Hash Explorer"),
        'card': _("🔍 单卡语义解剖", "🔍 Card Semantic Viewer"),
        'quality': _("📊 代码语义质量", "📊 Code Semantic Quality"),
        'audit': _("🧪 V3 观测审计", "🧪 V3 Observation Audit"),
    }
    # 保留未渲染一侧的筛选值。跳转回调在本轮控件创建之前执行。
    for key in ('semantic_query', 'semantic_tag', 'semantic_slot'):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    return st.radio(_("语义工具", "Semantic tools"), list(pages), horizontal=True,
                    format_func=pages.get, key='semantic_page', label_visibility='collapsed')


def _open_card(code, slot, tag):
    st.session_state.update(semantic_page='card', semantic_query=str(code),
                            semantic_slot=slot, semantic_origin=tag)


def _open_hash(tag, code, slot):
    st.session_state.update(semantic_page='hash', semantic_tag=tag,
                            semantic_member=f'{code}_E{slot}')


def _signature(path):
    s = path.stat()
    return str(path.resolve()), s.st_mtime_ns, s.st_size, s.st_ino


@st.cache_data(show_spinner=False, max_entries=32)
def _load_card(signature, code):
    """按提取器的紧凑格式定位一张卡，旧版缩进 JSON 和超长记录走标准读取。"""
    key = str(int(code))
    marker = f'"{key}":{{"id":{key},'.encode('ascii')
    with open(signature[0], 'rb') as f:
        if signature[2]:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                pos = data.find(marker)
                if pos < 0 and data.find(f'"{key}"'.encode('ascii')) < 0:
                    # 通常怪兽等没有记录，避免为一次空查询解析整份知识库。
                    return None
                if pos > 0 and data[pos - 1] in b'{,':
                    start = pos + len(key) + 3
                    try:
                        fragment = data[start:start + 256 * 1024].decode('utf-8', errors='surrogateescape')
                        card, _end = json.JSONDecoder().raw_decode(fragment)
                        if card.get('id') == int(code) and 'effects' in card:
                            return card
                    except json.JSONDecodeError:
                        pass
        return json.load(f).get(key)


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_catalog(signature):
    with open(signature[0], encoding='utf-8') as f:
        return json.load(f)


@st.cache_data(show_spinner=False, max_entries=2)
def _comments(signature):
    """只读本地常量的行末注释，不执行任何脚本。"""
    source = Path(signature[0]).read_text('utf-8', errors='replace')
    return {name: text.strip() for name, text in re.findall(
        r'(?m)^[ \t]*([A-Z][A-Z_0-9]*)[ \t]*=[^\r\n]*?--([^\r\n]+)', source
    ) if text.strip() and text.strip() != '(reserved)'}


def _condition_rows(effects, notes, reader, _):
    """每组每值仅一行，保留来源槽以及逐槽独立通道容量的限制。"""
    labels = {
        'locations': _('区域', 'Location'), 'phases': _('阶段', 'Phase'),
        'types': _('卡片类型', 'Card type'), 'summon_types': _('召唤方式', 'Summon'),
        'reasons': _('原因', 'Reason'), 'positions': _('表示形式', 'Position'),
        'races': _('种族', 'Race'), 'attributes': _('属性', 'Attribute'),
        'setcodes': _('系列码', 'Set code'), 'numbers': _('数值', 'Number'),
        'ref_codes': _('关联卡号', 'Card reference'),
    }
    for group, label in labels.items():
        sources = {}
        for index, effect in enumerate(effects, 1):
            slot = effect.get('slot', index)
            values = (effect if group == 'ref_codes' else effect.get('requirements', {})).get(group, [])
            count = 0
            for value in dict.fromkeys(values):
                mark = f'E{slot}'
                if group == 'numbers' and value == 0:
                    mark += _('（零值）', ' (zero)')
                elif group not in REQUIREMENT_GROUPS:
                    count += 1
                    if count > SEMANTIC_RELATION_SLOTS:
                        mark += _('（超位）', ' (overflow)')
                sources.setdefault(value, []).append(mark)
        for value, slots in sources.items():
            hint = notes.get(value, '')
            if group == 'ref_codes':
                hint = reader.get_card_name(value) if reader.has_card(value) else _('本地卡库未收录', 'No local record')
            elif group == 'numbers':
                hint = _('脚本原值', 'Script value')
            elif group == 'setcodes':
                hint = _('系列标识', 'Set identifier')
            yield {_('字段', 'Field'): label, _('原值', 'Value'): str(value),
                   _('说明', 'Note'): hint or '—', _('来源槽', 'Source slots'): ' · '.join(slots)}


def _card_text(reader, code):
    if reader.conn is None:
        return None
    return reader.conn.execute('SELECT name, desc FROM texts WHERE id=?', (code,)).fetchone()


def _menu_slots(code, card):
    refs = {}
    for slot, callback, ids in inspect_option_menus(code, card):
        for desc in ids:
            refs.setdefault(desc, {}).setdefault(slot, set()).add(callback)
    return refs


def menu_diagnostic(options, root, _):
    """只在回放当前 Type14 帧对照本地脚本。描述来源和真正发动卡可以不同。"""
    ids = [replay_option_id(item) for item in (options or ())]
    if not ids or not all(ids):
        return ''
    owners = {desc // 16 for desc in ids if desc >= 2048}
    if not owners:
        return _('只有系统选项号，无法从菜单确定来源卡或槽。', 'System option IDs alone do not identify a card or slot.')
    if len(owners) != 1:
        return ''
    code = owners.pop()
    try:
        card = _load_card(_signature(Path(root) / 'knowledge_base.json'), code)
        if not card or str(card.get('id', code)) != str(code):
            return ''
        slots = {slot for slot, _, menu in inspect_option_menus(code, card)
                 if all(desc in menu for desc in ids)}
    except (OSError, KeyError, ValueError, TypeError):
        return ''
    if len(slots) != 1:
        return ''
    slot = slots.pop()
    return _(f'本地脚本对照 · {code} 的 E{slot} 引用了本帧全部选项。仅供核对菜单来源。',
             f'Local script · E{slot} of {code} references all options in this frame. Menu reference only.')


def _select_card(reader, _):
    query = st.text_input(_('卡密或卡名', 'Card code or name'), key='semantic_query',
                          placeholder=_('例如 25311006 或 三战之才', 'e.g. 25311006')).strip()
    if not query:
        return None
    if query.isascii() and query.isdigit():
        if len(query) <= 10 and 0 < int(query) <= 0xffffffff:
            return int(query)
        st.warning(_('卡密超出范围。', 'Card code out of range.'))
        return None
    if reader.conn is None:
        st.warning(_('卡库不可用，请按卡密查询。', 'The database is unavailable. Search by code.'))
        return None
    matches = dict(reader.conn.execute(
        'SELECT id,name FROM texts WHERE instr(name,?)>0 ORDER BY name=? DESC,length(name),id LIMIT 51',
        (query, query)))
    if not matches:
        st.info(_('本地卡库没有匹配的卡名。', 'No matching name in the local database.'))
        return None
    if len(matches) > 50:
        st.caption(_('仅列出前 50 项，可输入更完整的卡名。', 'Showing the first 50 matches. Refine your search.'))
    return st.selectbox(_('卡片', 'Card'), list(matches)[:50], format_func=lambda c: f'{matches[c]} · {c}')


def _render_card(root, reader, _, width):
    code = _select_card(reader, _)
    if not code:
        return
    record = _card_text(reader, code)
    st.subheader(f'{record[0]} · {code}' if record else str(code))
    if record and (record[1] or '').strip():
        st.caption(_('本地 cards.cdb · 卡面文本', 'Local cards.cdb · Card text'))
        st.text(record[1].strip())
    else:
        st.caption(_('本地卡库没有这张卡的卡面文本。', 'No printed text in the local database.'))
    st.markdown(f'[YGOCDB ↗](https://ygocdb.com/card/{code})')
    base = reader.get_base_code(code)
    if base != code:
        st.caption(_(f'异画沿用原版 {base} 的 Lua 效果槽。', f'This artwork uses the Lua slots of {base}.'))
    card = _load_card(_signature(root / 'knowledge_base.json'), base)
    if not card or not card.get('effects'):
        st.info(_('此语义库未提取到独立效果槽。', 'No individual slots were extracted for this card.'))
        return
    if str(card.get('id', base)) != str(base):
        st.error(_('知识库记录与查询卡密不符。', 'Card code mismatch in the knowledge base.'))
        return
    effects = card['effects']
    slots = {e.get('slot', i): e for i, e in enumerate(effects, 1)}
    menus = _menu_slots(base, card)
    links = inspect_card_description_links(base, card, reader, menu_slots=menus)
    labels = {
        'shared': _('多槽共号', 'Shared ID'), 'foreign': _('引用其他卡片', 'Borrowed ID'),
        'context': _('父效果线索', 'Parent context'), 'missing': _('已绑定，卡库无文字', 'Bound, no local text'),
        'menu_overlap': _('另一个槽用作菜单项，短句存疑', 'Used in another slot’s menu, label uncertain'),
    }
    constants = root / 'script' / 'constant.lua'
    if not constants.is_file():
        constants = Path(__file__).with_name('script') / 'constant.lua'
    notes = _comments(_signature(constants)) if constants.is_file() else {}
    st.markdown('#### ' + _('效果槽与描述绑定', 'Slots and description bindings'))
    st.caption(_('E 号按 Lua 对象划分。卡面序号、描述号和临时菜单位置分别编号。没有描述号的持续效果仍可生效。',
                 'E numbers identify Lua slots. Text numbering, description IDs and menu positions are separate. A continuous effect may have no description ID.'))
    rows = []
    for slot, effect in slots.items():
        rows.append({
            _('槽位', 'Slot'): f'E{slot}',
            _('事件或效果码', 'Event or effect'): ' · '.join(effect.get('code', [])) or '—',
            _('作用区域', 'Range'): ' · '.join(effect.get('range', [])) or '—',
            _('分类', 'Categories'): ' · '.join(effect.get('categories', [])) or '—',
            _('描述号与卡库短句', 'ID and database label'): ' / '.join(
                f"{desc} · {text or labels.get(status, '—')}" for desc, status, text in links.get(slot, [])
            ) or '—',
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, **width)
    origin = st.session_state.pop('semantic_origin', None)
    previous = st.session_state.get('semantic_slot')
    if origin and origin not in slots.get(previous, {}).get('categories', []):
        st.warning(_('图鉴与当前卡槽的分类不一致，请核对两份语义资产。', 'The catalog and card slot disagree. Check both assets.'))
    if previous not in slots or (not origin and st.session_state.get('semantic_last_card') != code):
        st.session_state.semantic_slot = next(iter(slots))
    st.session_state.semantic_last_card = code
    custom = [(slot, tag) for slot, effect in slots.items()
              for tag in dict.fromkeys(effect.get('categories', [])) if tag.startswith('CUSTOM_HASH_')]
    if custom:
        st.caption(_('按槽打开特殊效果图鉴', 'Open a slot in the custom catalog'))
        columns = st.columns(min(2, len(custom)))
        for i, (slot, tag) in enumerate(custom):
            label = _('未归类', 'Unclassified') if tag == 'CUSTOM_HASH_EMPTY' else tag
            columns[i % len(columns)].button(f'E{slot} · {label} →', key=f'semantic_link_{slot}_{tag}',
                                            on_click=_open_hash, args=(tag, base, slot))
    focus = st.radio(_('查看槽位详情', 'Inspect slot'), list(slots), horizontal=True,
                     format_func=lambda n: f'E{n}', key='semantic_slot')
    selected = slots[focus]
    st.caption(' · '.join(selected.get('type', [])) or f'E{focus}')
    for desc, status, text in links.get(focus, []):
        st.text(f"{desc} · {text or labels.get(status, '—')}")
    for category in selected.get('categories', []):
        if not category.startswith('CUSTOM_HASH_'):
            st.text(' · '.join(filter(None, (category, notes.get(category)))))
    if menus:
        st.markdown('#### ' + _('脚本中的选项引用', 'Menu references in the script'))
        st.caption(_('这里只列能追踪的菜单引用。实际出现哪些项取决于当时的局面，回复序号可随菜单缩短而改变。',
                     'Only traceable references are shown. The game state determines which options appear and their response indices.'))
        st.dataframe(pd.DataFrame([{
            _('引用槽', 'Slots'): ' · '.join(f'E{s}' for s in sources),
            _('描述号', 'Description ID'): str(desc),
            _('文字位置', 'Text source'): f'str{desc % 16 + 1}' if desc >= 2048 else _('系统', 'System'),
            _('选项', 'Option'): replay_option_text(desc, reader) or '—',
            _('回调', 'Callbacks'): ' · '.join(sorted(set().union(*sources.values()))),
        } for desc, sources in menus.items()]), hide_index=True, **width)
    st.markdown('#### ' + _('全卡条件与参数', 'Conditions and parameters across this card'))
    st.caption(_('按字段和原值去重，原始常量的说明取自本地 constant.lua 注释。脚本还会提及目标、代价和结算条件，实际能否发动由内核判定。',
                 'Each value lists its source slots. Labels use local constant.lua comments. Scripts can mention targets, costs and resolution checks. The engine determines legality.'))
    facts = list(_condition_rows(effects, notes, reader, _))
    if facts:
        st.dataframe(pd.DataFrame(facts), hide_index=True, **width)
        st.caption(_('种族、属性、系列码、数值和关联卡号各有 4 个位置。超位项及数值 0 仅在此列出，不占对应查表位置。',
                     'Each slot has four entries per race, attribute, set code, number and card reference channel. Overflow and numeric zeros stay outside those entries.'))
    else:
        st.caption(_('未提取到条件或参数。', 'No conditions or parameters extracted.'))
    with st.expander(_(f'E{focus} 注册与回调代码', f'E{focus} registration and callbacks')):
        st.code(selected.get('raw_code', ''), language='lua')
    with st.expander(_('完整语义记录', 'Full semantic record')):
        st.json(card)


def _render_catalog(root, reader, _):
    catalog = _load_catalog(_signature(root / 'hash_mapping_report.json'))
    if not catalog:
        st.info(_('图鉴为空。', 'The catalog is empty.'))
        return
    tags = sorted(catalog, key=lambda key: -len(catalog[key]['cards']))
    member = st.session_state.pop('semantic_member', None)
    if st.session_state.get('semantic_tag') not in catalog:
        if member:
            st.warning(_('当前图鉴没有对应的分类，请核对所选语义目录。', 'The selected catalog lacks this category. Check the directory.'))
            return
        st.session_state.semantic_tag = tags[0]
    tag = st.selectbox(_('选择特殊类别', 'Custom category'), tags, key='semantic_tag',
                       format_func=lambda k: f"{k} · {len(catalog[k]['cards'])} " + _('槽', 'slots'))
    entry = catalog[tag]
    members = list(dict.fromkeys(entry['cards']))
    if not members or any(not re.fullmatch(r'[0-9]{1,10}_E[1-9][0-9]*', item) for item in members):
        st.warning(_('该类别缺少有效的卡密和槽号。', 'This category lacks valid card and slot IDs.'))
        return
    count = len({item.split('_')[0] for item in members})
    st.markdown('#### ' + _(f'{count} 张卡 · {len(members)} 个效果槽', f'{count} cards · {len(members)} slots'))
    if tag == 'CUSTOM_HASH_EMPTY':
        st.info(_('这些槽暂时缺少明确分类，彼此的效果可能完全不同。', 'These unclassified slots may have unrelated effects.'))
    else:
        st.caption(_('以下是归一化模板。相同模板仍可能带有不同代价、目标和条件。',
                     'The same normalized template can have different costs, targets and conditions.'))
        st.code(entry.get('sample_code', ''), language='lua')
    page_size = 16
    page_count = (len(members) + page_size - 1) // page_size
    page_key = f'semantic_batch_{tag}'
    if member:
        if member in members:
            st.session_state[page_key] = members.index(member) // page_size
        else:
            st.warning(_('当前图鉴缺少来源卡槽，请核对资产。', 'The source slot is absent from this catalog.'))
    page = 0
    if page_count > 1:
        page = st.selectbox(_('成员分页', 'Member page'), range(page_count), key=page_key,
                            format_func=lambda p: f'{p + 1} / {page_count}')
    for item in members[page * page_size:(page + 1) * page_size]:
        code, number = map(int, item.split('_E'))
        name = reader.get_card_name(code)
        left, right = st.columns([5, 1])
        left.button(f'{name} · {code} · E{number} →', key=f'semantic_go_{item}',
                    type='primary' if item == member else 'secondary',
                    on_click=_open_card, args=(code, number, tag))
        right.markdown(f'[YGOCDB ↗](https://ygocdb.com/card/{code})')


def render_semantic_browser(page, directory, reader, _, width):
    root = Path(directory)
    try:
        if page == 'card':
            _render_card(root, reader, _, width)
        else:
            _render_catalog(root, reader, _)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError) as error:
        st.warning(_(f'请检查语义目录及本地卡库。{error}', f'Check the semantic directory and local database. {error}'))
