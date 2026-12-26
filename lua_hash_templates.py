"""对照已登记的粗类别，按真实操作模板归并。只在静态提取时运行。"""

from collections import defaultdict
import hashlib
import re

from lua_semantic_source import _closing_parenthesis, tokenize_lua


def legacy_normalize(code_block):
    """只用于识别旧编号，不用旧有损模板判断新语义等价。"""
    clean_code = code_block
    clean_code = re.sub(r'\b1\s*-\s*tp\b', '<OPPO>', clean_code)
    clean_code = re.sub(r'\b(tp|ep|rp)\b', '<PLAYER>', clean_code)
    clean_code = re.sub(r'\b(?:c\d+|s)\.[a-zA-Z0-9_]+\b', '<FUNC>', clean_code)
    clean_code = re.sub(r'e:GetHandler\(\)', '<CARD>', clean_code)
    clean_code = re.sub(r'local\s+[a-zA-Z0-9_,\s]+\s*=', '=', clean_code)
    clean_code = re.sub(r'~=\s*nil', '', clean_code)
    clean_code = re.sub(r'==\s*true', '', clean_code)
    clean_code = re.sub(r'>\s*0', '', clean_code)
    clean_code = re.sub(r'\b(true|false)\b', '<BOOL>', clean_code)
    clean_code = re.sub(r'\b(tc|g|e|c|eg|ev|re|r|chk|chkc|mat|tg)\b', '<VAR>', clean_code)
    clean_code = re.sub(r'\b\d+\b', '<NUM>', clean_code)
    clean_code = re.sub(r'0x[0-9a-fA-F]+', '<HEX>', clean_code)
    clean_code = re.sub(r'(RACE|ATTRIBUTE|CATEGORY|LOCATION|TYPE|PHASE|POS)_[A-Z_]+', '<CONST>', clean_code)
    clean_code = re.sub(r'\s+', '', clean_code)
    return clean_code


def tag_for(sample):
    return 'CUSTOM_HASH_' + hashlib.md5(sample.encode('utf8')).hexdigest()[:8].upper()


def _local_names(tokens):
    """只归一可证的函数外层简单局部名。不改形参、表字段或初始化表达式中的外部名字。"""
    words = [t.text for t in tokens]
    if (words.count('function') != 1 or 'local' not in words
            or any(w in {'for', 'do', 'repeat', 'while', '{', '}', 'goto', '::'} for w in words)):
        return {}
    names = {}
    nested = 0
    for i, word in enumerate(words):
        if word == 'if':
            nested += 1
        elif word == 'end':
            nested -= 1
        elif word == 'local':
            if nested or i + 3 >= len(words) or words[i+2] != '=':
                return {}
            name = words[i+1]
            if not re.fullmatch(r'[a-z][a-zA-Z0-9_]*', name) or name in words[:i]:
                return {}
            # 只接受简单的对象或全局函数调用，且 RHS 内没有同名外层变量。
            j = i + 3
            if words[j+1:j+2] in (['.'], [':']):
                j += 2
            if words[j+1:j+2] != ['(']:
                return {}
            end = _closing_parenthesis(tokens, j+1)
            if (name in words[i+3:end+1] or end + 1 == len(words) or words[end+1] in ('and', 'or')
                    or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*|;', words[end+1])):
                return {}
            names[name] = f'<local{len(names)}>'
    return names


def operation_template(body, card, functions):
    """忽略排版、注释和私有命名，保留玩家、布尔、比较、区域和调用顺序。"""
    names = {}
    queue = [body]
    result = []
    for source in queue:
        tokens = tokenize_lua(source)
        names_local = _local_names(tokens)
        words = [names_local.get(t.text, t.text) if i == 0 or tokens[i-1].text not in ('.', ':')
                 else t.text for i, t in enumerate(tokens)]
        # 词元间保留边界。不同回调分别展开一次，避免把不同过滤器混成同一操作。
        i = 0
        if words[:1] == ['function'] and '(' in words:
            result.append('function')
            i = words.index('(')
        while i < len(words):
            word = words[i]
            if i + 2 < len(words) and words[i + 1] == '.' and (
                    word == 's' or re.fullmatch(r'c\d+', word)):
                name = (f'c{card}' if word == 's' else word) + '.' + words[i + 2]
                if name in functions:
                    if name not in names:
                        names[name] = len(names)
                        queue.append(functions[name])
                    result.append(f'<fn{names[name]}>')
                else:
                    result.append(name)
                i += 3
                continue
            if not tokens[i].literal and re.fullmatch(r'[2-9]|\d{2,}', word):
                word = '<NUM>'
            if word != ';':
                result.append(word)
            i += 1
    return ' '.join(result)


class TemplateRegistry:
    """以实参和回调生成完整模板，短标签只负责索引，不用短摘要决定能否合并。"""

    def __init__(self, previous=None, registry=None):
        self.previous = previous or {}
        self.reserved = (registry or {}).get('category_to_index', {})
        self.stable = {key: tag for tag, key in (registry or {}).get('template_keys', {}).items()}
        self.samples = {}
        self.votes = defaultdict(lambda: defaultdict(set))
        self.existing = {}
        for tag, record in self.previous.items():
            if record.get('template_version') == 1 and record.get('sample_code'):
                self.existing[record['sample_code']] = tag

    def _record(self, sample, effect, card, legacy=None):
        digest = hashlib.sha256(sample.encode('utf8')).hexdigest()
        tag = self.stable.get(digest, self.existing.get(sample, tag_for(sample)))
        if digest in self.stable:
            self.existing[sample] = tag
        elif tag in self.reserved and tag != self.existing.get(sample):
            raise ValueError(f'新模板与历史保留编号冲突 {tag}')
        if self.samples.setdefault(tag, sample) != sample:
            raise ValueError(f'不同 Lua 模板产生同一短标签 {tag}')
        if legacy:
            old_tag = tag_for(legacy)
            record = self.previous.get(old_tag, {})
            if (not record.get('template_version') and record.get('sample_code') == legacy
                    and f"{card}_E{effect['slot']}" in record.get('cards', ())):
                self.votes[tag][old_tag].add((card, effect['slot']))
        return tag

    def passive(self, code, effect, card):
        return self._record(f'SetCode({code})', effect, card)

    def operation(self, body, effect, card, functions):
        return self._record(operation_template(body, card, functions), effect, card, legacy_normalize(body))

    def finish(self, knowledge_base):
        """先续用完全相同的新模板。首次迁移按共有槽数降序一对一承接旧编号。"""
        remap = {}
        claimed = set(self.existing.values()) | set(self.stable.values())
        edges = [(-len(slots), old, new) for new, votes in self.votes.items()
                 for old, slots in votes.items()]
        for _, old, new in sorted(edges):
            if old not in claimed and new not in remap and new not in claimed:
                remap[new] = old
                claimed.add(old)
        mapping = {}
        for card, data in knowledge_base.items():
            for effect in data.get('effects', []):
                categories = effect.get('categories', [])
                for index, key in enumerate(categories):
                    if not key.startswith('CUSTOM_HASH_'):
                        continue
                    prev = self.previous.get(key, {})
                    fresh = key in self.samples
                    tag = remap.get(key, key)
                    sample = self.samples.get(key, prev.get('sample_code', ''))
                    if fresh and key in self.previous and self.existing.get(sample) != key:
                        raise ValueError(f'新模板与旧标签冲突 {key}')
                    categories[index] = tag
                    record = mapping.setdefault(tag, {'cards': [], 'sample_code': sample})
                    if record['sample_code'] != sample:
                        raise ValueError(f'同一类别绑定了不同模板 {tag}')
                    if fresh or prev.get('template_version') == 1:
                        record['template_version'] = 1
                    record['cards'].append(f"{card}_E{effect['slot']}")
        return mapping
