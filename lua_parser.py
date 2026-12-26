import os
import re
import json
from collections import defaultdict
from pathlib import Path

from semantic_assets import (
    CODE_SEMANTIC_FILENAMES,
    HASH_MAPPING_FILENAME,
    download_remote_semantic_bundle,
    invalidate_static_semantic_assets,
)
from effect_slot_binding import apply_runtime_effect_bindings
from public_hint_semantics import apply_public_hint_metadata
from lua_semantic_source import LuaCodeSourceIndex, text_sha256, tokenize_lua
from lua_effects import CLASSIFICATION_VERSION, classify_slot
from lua_hash_templates import TemplateRegistry, legacy_normalize, tag_for
from lua_requirements import REQUIREMENT_VERSION, extract_slot_requirements


def _stable_unique(values):
    """按首次出现顺序去重，保留旧工具的函数接口。"""
    return list(dict.fromkeys(values))


class YGOProLuaParser:
    def __init__(self, script_dir='./script'):
        self.script_dir = script_dir
        self.hash_registry = defaultdict(lambda: {"cards": [], "sample_code": ""})
        self._code_source_index = None
        self._templates = None
        self._load_effect_codes()

    def _load_effect_codes(self):
        """仅认本地常量表明确声明的效果码，排除事件、属性和计次标志。"""
        path = Path(self.script_dir) / 'constant.lua'
        source = path.read_text('utf8', errors='ignore') if path.is_file() else ''
        self._constant_digest = text_sha256(source)
        self._effect_codes, self._high_constants = set(), set()
        tokens = tokenize_lua(source)
        for i, token in enumerate(tokens[:-2]):
            if tokens[i+1].text != '=' or not re.fullmatch(r'(?:0[xX][0-9a-fA-F]+|[0-9]+)', tokens[i+2].text):
                continue
            name = token.text
            if re.fullmatch(r'EFFECT_(?!(?:TYPE|FLAG2?|COUNT_CODE)_)\w+', name):
                self._effect_codes.add(name)
            elif name.startswith('CATEGORY_') and int(tokens[i+2].text, 0) & 0xffffffff == 0:
                self._high_constants.add(name)

    def _get_code_source_index(self):
        """按一次批处理缓存来源索引，不在训练/推理进程读取或执行Lua"""
        if self._code_source_index is None:
            self._code_source_index = LuaCodeSourceIndex(self.script_dir)
        return self._code_source_index

    def _rebuild_hash_registry(self, knowledge_base):
        """从知识库中的自定义标签重建可供增量解析接续的 Hash 索引"""
        for card_id, card_data in knowledge_base.items():
            for effect in card_data.get("effects", []):
                slot = int(effect.get("slot", 1) or 1)
                card_label = f"{card_id}_E{slot}"
                for category in effect.get("categories", []):
                    if not str(category).startswith("CUSTOM_HASH_"):
                        continue
                    record = self.hash_registry[str(category)]
                    if card_label not in record["cards"]:
                        record["cards"].append(card_label)

    def _refresh_card_runtime_bindings(self, filepath, card_data, card_id):
        """只刷新已有卡片的 Lua 对象绑定，不重新生成哈希或代码语义"""
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as stream:
                lua_source = stream.read()
        except OSError:
            return False
        binding_changed = apply_runtime_effect_bindings(card_data, lua_source, card_id, effect_codes=self._effect_codes)
        hint_changed = apply_public_hint_metadata(card_data, card_id)
        return binding_changed or hint_changed

    def _hash_code_block(self, code_block, card_id, slot_idx):
        """兼容旧版模板对照工具，正式分类由 TemplateRegistry 生成。"""
        if not code_block: return "CUSTOM_HASH_EMPTY", {"numbers": [], "hexes": []}
        
        # 旧哈希接口的原始匹配结果仅供核对，不进入模型数值或条件通道。
        extracted_numbers = re.findall(r'\b\d+\b', code_block)
        extracted_hexes = re.findall(r'0x[0-9a-fA-F]+', code_block)
        extracted_constants = re.findall(r'(RACE|ATTRIBUTE|CATEGORY|LOCATION|TYPE|PHASE|POS)_[A-Z_]+', code_block)
        
        clean_code = legacy_normalize(code_block)
        tag_name = tag_for(clean_code)
        # 4. 登记到对照表
        card_label = f"{card_id}_E{slot_idx}"
        if card_label not in self.hash_registry[tag_name]["cards"]:
            self.hash_registry[tag_name]["cards"].append(card_label)
        if not self.hash_registry[tag_name]["sample_code"]:
            # 存下被极致压缩后的机器码，方便你在 JSON 里查阅它为什么碰撞
            self.hash_registry[tag_name]["sample_code"] = clean_code 
            
        return tag_name, {"numbers": extracted_numbers, "hexes": extracted_hexes, "constants": extracted_constants}

    def parse_file(self, filepath):
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
        filename = os.path.basename(filepath)
        match = re.search(r'c(\d+)\.lua', filename)
        if not match: return None
        card_id = int(match.group(1))
        
        card_data = {
            "id": card_id,
            "summon_conditions": [],
            "effects": []
        }
        
        # ==========================================
        # 1. 提取召唤条件 (Procedures) [修复嵌套括号截断]
        # ==========================================
        # 把 .*? 改成 .*，利用贪婪匹配直接吃到最外层的右括号
        proc_matches = re.finditer(r'aux\.Add(Fusion|Synchro|Xyz|Link|Ritual|Pendulum)[A-Za-z0-9_]*\((.*)\)', content)
        for m in proc_matches:
            proc_type = m.group(1) 
            proc_args = m.group(2)
            card_data["summon_conditions"].append({
                "type": proc_type.upper(),
                "raw_args": proc_args.strip()
            })

        # ==========================================
        if not re.search(r'\.\s*initial_effect\s*\(\s*c\s*\)', content):
            return card_data
        if self._templates is None:
            from semantic_lookup import read_semantic_compatibility_registry
            registry = read_semantic_compatibility_registry(Path(self.script_dir).resolve().parent)
            self._templates = TemplateRegistry(registry=registry)
        groups = []

        def classify(effect, blocks, group):
            groups.append(group)
            classify_slot(effect, blocks, group, card_id, self._effect_codes, self._templates, self._high_constants)

        self._get_code_source_index().augment(
            card_data, filepath, content, extract_slot=extract_slot_requirements, classify=classify,
            effect_codes=self._effect_codes,
        )
        card_data['requirement_version'] = REQUIREMENT_VERSION
        card_data['classification_version'] = CLASSIFICATION_VERSION
        card_data['constant_digest'] = self._constant_digest
        apply_runtime_effect_bindings(card_data, content, card_id, groups=groups)
        apply_public_hint_metadata(card_data, card_id)
        return card_data

    def run_batch(self, output_file='knowledge_base.json', clear_existing=False, remote_url=None, *, github_mirror="direct"):
        """批量处理所有脚本并导出 (支持 Github 同步、断点续传与物理清空)"""
        print(f"🚀 开始知识库构建任务...")
        knowledge_base = {}
        output_path = Path(output_file).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._code_source_index = None
        self._load_effect_codes()
        self.hash_registry.clear()
        mapping_file = output_path.with_name(HASH_MAPPING_FILENAME)
        
        # =======================================================
        # 1. 物理清空逻辑 (--clear)
        # =======================================================
        if clear_existing:
            print("🧨 [--clear] 清空指令触发，正在物理删除本地旧数据...")
            if output_path.exists(): output_path.unlink()
            if mapping_file.exists(): mapping_file.unlink()
            for filename in CODE_SEMANTIC_FILENAMES:
                semantic_path = output_path.with_name(filename)
                if semantic_path.exists():
                    semantic_path.unlink()
            knowledge_base = {}
            self.hash_registry.clear()
        else:
            # =======================================================
            # 2. Github 远程同步逻辑 (--sync)
            # =======================================================
            if remote_url:
                print(f"🌐 正在从 Github 获取完整语义基座: {remote_url}")
                try:
                    bundle = download_remote_semantic_bundle(
                        remote_url,
                        output_path.parent,
                        github_mirror=github_mirror,
                    )
                    knowledge_base = bundle["knowledge_base"]
                    remote_mapping = bundle["hash_mapping"]
                    if remote_mapping is not None:
                        for key, value in remote_mapping.items():
                            self.hash_registry[key] = value
                    else:
                        self._rebuild_hash_registry(knowledge_base)
                        print("⚠️ 远程仓库缺少 Hash 映射，已从知识库重建接续索引。")
                    if bundle["installed_code_semantics"]:
                        print("✅ 代码语义向量与索引已同步，可继续增量提取。")
                    else:
                        print("⚠️ 远程代码语义向量不完整，本次仅接续结构化语义。")
                    print(f"✅ 成功合并远程仓库数据: 包含 {len(knowledge_base)} 张卡片语义！")
                except Exception as e:
                    print(f"❌ 远程拉取失败: {e}，将退回本地模式...")

            # =======================================================
            # 3. 本地断点续传读取
            # =======================================================
            if not knowledge_base and output_path.exists():
                print(f"📂 检测到本地知识库 {output_path}，开启增量更新模式...")
                try:
                    with open(output_path, 'r', encoding='utf-8') as f:
                        knowledge_base = json.load(f)
                    print(f"✅ 已加载本地 {len(knowledge_base)} 张卡片数据，将补齐缺来源及内容变化的脚本。")
                    
                    if os.path.exists(mapping_file):
                        with open(mapping_file, 'r', encoding='utf-8') as f:
                            old_registry = json.load(f)
                            for k, v in old_registry.items():
                                self.hash_registry[k] = v
                except Exception as e:
                    print(f"⚠️ 本地读取失败: {e}，将重新解析...")

        previous = dict(self.hash_registry)
        from semantic_lookup import read_semantic_compatibility_registry
        registry = read_semantic_compatibility_registry(output_path.parent)
        self._templates = TemplateRegistry(previous, registry)
        if not os.path.exists(self.script_dir):
            print(f"❌ 找不到脚本目录 {self.script_dir}")
            return
            
        # =======================================================
        # 4. 增量扫描与解析
        # =======================================================
        print(f"🔍 扫描 {self.script_dir} 目录下的增量更新...")
        count = 0
        skip_count = 0
        binding_update_count = 0
        reparsed_count = 0
        
        for filename in sorted(os.listdir(self.script_dir)):
            if filename.endswith('.lua'):
                match = re.search(r'c(\d+)\.lua', filename)
                if not match: continue
                card_id = str(match.group(1)) 
                
                filepath = os.path.join(self.script_dir, filename)

                # 只有来源版本和全部依赖未变化时才复用，旧卡缺代码也会补提取
                if (card_id in knowledge_base
                        and knowledge_base[card_id].get('classification_version') == CLASSIFICATION_VERSION
                        and knowledge_base[card_id].get('constant_digest') == self._constant_digest
                        and knowledge_base[card_id].get('requirement_version') == REQUIREMENT_VERSION
                        and self._get_code_source_index().is_current(knowledge_base[card_id], filepath)):
                    if self._refresh_card_runtime_bindings(
                        filepath,
                        knowledge_base[card_id],
                        int(card_id),
                    ):
                        binding_update_count += 1
                    skip_count += 1
                    continue

                res = self.parse_file(filepath)
                if res is not None:
                    if card_id in knowledge_base:
                        reparsed_count += 1
                    if res['effects']:
                        knowledge_base[card_id] = res
                        count += 1
                        if count % 1000 == 0:
                            print(f"   ... 新增解析 {count} 张卡片")
                    else:
                        knowledge_base.pop(card_id, None)

        # =======================================================
        self.hash_registry = self._templates.finish(knowledge_base)
        added = self.hash_registry.keys() - previous.keys()
        retired = previous.keys() - self.hash_registry.keys()
        retained = self.hash_registry.keys() & previous.keys()
        moved = sum(len(set(self.hash_registry[k]['cards']) - set(previous[k]['cards'])) for k in retained)
        empty = len(self.hash_registry.get('CUSTOM_HASH_EMPTY', {}).get('cards', []))

        # =======================================================
        # 5. 覆写输出结果
        # =======================================================
        with open(output_path, 'w', encoding='utf-8') as f:
            # 大源码库紧凑保存仅去排版空白，UI仍可格式化查看；不改数据或逻辑身份
            json.dump(knowledge_base, f, ensure_ascii=False, separators=(',', ':'))

        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(self.hash_registry, f, indent=2, ensure_ascii=False)
        invalidate_static_semantic_assets(output_path.parent)

        # =======================================================
        # 6. 终极清晰报告
        # =======================================================
        print("\n==============================================")
        print("🏁 语义知识库 (Semantic Knowledge Base) 构建完成！")
        print("==============================================")
        print(f"📄 [卡片统计] 复用 {skip_count} 张，本次解析 {count} 张，其中来源补齐/变更 {reparsed_count} 张。")
        print(f"🔗 [效果绑定] 已刷新 {binding_update_count} 张既有卡的运行时标识映射。")
        print(f"📁 [卡片库总容量] 当前知识库共计 {len(knowledge_base)} 张卡片。")
        print("----------------------------------------------")
        
        print(f"🧩 [模板统计] 沿用 {len(retained)} 类，新增 {len(added)} 类，退出使用 {len(retired)} 类。")
        print(f"   既有类别新增关联 {moved} 项，缺少可确认模板的槽 {empty} 个。")
        print(f"📚 [特殊效果总容量] 当前映射含 {len(self.hash_registry)} 个标签。")
        print("==============================================\n")

if __name__ == "__main__":
    parser = YGOProLuaParser(script_dir='./script')
    
    # [测试模式] 先拿一张卡做手术
    test_file = './script/全量提取.lua'
    if os.path.exists(test_file):
        print("🔍 [单一测试]:")
        res = parser.parse_file(test_file)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print("⚠️ 找不到单卡测试文件，直接运行全量提取...")
        parser.run_batch()
