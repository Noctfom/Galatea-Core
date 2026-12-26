'''全息回放辅助工具：统一录像帧、时间轴游标、箭头和协议语义展示。'''

from collections import Counter
from bisect import bisect_left, bisect_right
from itertools import groupby
import json
import re
import sqlite3

from data_types import ActionOperation


# 仅使用随包脚本中能确认含义的系统编号，卡片描述引用不一定是发动来源
_OPTION_TEXTS = {
    60: "正面", 61: "反面",
    1056: "融合", 1057: "仪式", 1063: "同调", 1073: "超量", 1074: "灵摆",
    1152: "特殊召唤", 1153: "盖放", 1166: "连接召唤",
    1190: "加入手牌", 1191: "送去墓地", 1192: "除外",
    1213: "是（按当前提示）", 1214: "否（按当前提示）",
}


def replay_option_text(desc_id, reader):
    """按完整描述号读取选项原文，未知或缺失时留空"""
    if type(desc_id) is not int or not 0 < desc_id <= 0xFFFFFFFF:
        return ""
    if desc_id in _OPTION_TEXTS:
        return _OPTION_TEXTS[desc_id]
    code, slot = divmod(desc_id, 16)
    conn = getattr(reader, "conn", None)
    if desc_id < 2048 or conn is None:
        return ""
    try:
        row = conn.execute(
            f"SELECT name, str{slot + 1} FROM texts WHERE id=?", (code,)
        ).fetchone()
    except sqlite3.Error:
        return ""
    if not row or not isinstance(row[1], str) or row[1].strip() in ("", "???"):
        return ""
    return f"【{row[0] or code}】{row[1].strip()}"


def replay_option_id(option):
    """从 Type14 录像取描述号。旧格式必须能核对原始菜单索引。"""
    semantic = option.get("semantic") or {}
    if "option_desc_id" in semantic:
        value = semantic["option_desc_id"]
        return value if type(value) is int and 0 < value <= 0xffffffff else None
    match = re.fullmatch(r"Option ([0-9]{1,3}): ([0-9]{1,10})", str(option.get("desc", "")))
    if match and int(match[1]) == option.get("index", int(match[1])) and 0 < int(match[2]) <= 0xffffffff:
        return int(match[2])


def replay_action_description(option, msg_type, reader):
    """优先展示录制时的原文，旧录像按原始菜单编号回查本地卡库。"""
    desc = option.get("desc", "")
    if msg_type != 14 or not isinstance(desc, str):
        return desc
    semantic = option.get("semantic") or {}
    option_id = replay_option_id(option)
    if "option_desc_id" in semantic:
        text = semantic.get("option_text") or _OPTION_TEXTS.get(option_id)
    else:
        text = replay_option_text(option_id, reader)
    return f"{text}  ·  {desc}" if text else desc


def get_replay_frames(replay_data):
    """优先读取 V2 帧列表，并兼容只含 decisions 的早期录像。"""
    frames = replay_data.get("frames")
    if isinstance(frames, list) and frames:
        return frames
    decisions = replay_data.get("decisions", [])
    return decisions if isinstance(decisions, list) else []


def greedy_replay_retry_spans(replay):
    """在同一席连续决策中查找已取消或撤选、且完整原样重复的闭合路径"""
    metadata = replay.get("recording_metadata")
    if (not isinstance(metadata, dict) or metadata.get("policy_mode") != "greedy"
            or not isinstance(replay.get("states"), list) or not replay["states"]):
        return {}
    frames = get_replay_frames(replay)
    spans = {}

    def segment(frame):
        if (isinstance(frame, dict) and frame.get("frame_type") == "decision"
                and frame.get("source") == "model" and frame.get("player") in (0, 1)
                and isinstance(frame.get("msg_type"), int) and isinstance(frame.get("options"), list)
                and isinstance(frame.get("state_id"), int)
                and 0 <= frame["state_id"] < len(replay["states"])):
            return frame["player"], frame.get("turn"), frame.get("phase_id")
        return None

    for identity, group in groupby(enumerate(frames), key=lambda item: segment(item[1])):
        if identity is None:
            continue
        group = list(group)
        if len(group) < 3:
            continue
        actions = []
        menus = []
        backtracks = []
        for raw_step, frame in group:
            # 旧录像的候选按概率展示，回退后概率和候选排列都可能变化
            choices, selected = [], []
            operation = None
            for option in frame.get("options") or ():
                if not isinstance(option, dict):
                    continue
                signature = json.dumps({k: v for k, v in option.items()
                                        if k not in ("confidence", "is_chosen")},
                                       sort_keys=True, separators=(",", ":"))
                choices.append(signature)
                if option.get("is_chosen"):
                    selected.append(signature)
                    semantic = option.get("semantic")
                    operation = semantic.get("operation_id") if isinstance(semantic, dict) else None
            menu = (frame["state_id"], frame.get("msg_type"), tuple(sorted(choices)))
            menus.append(menu)
            complete = len(selected) == 1 and len(choices) == len(frame["options"])
            actions.append((menu, selected[0]) if complete else (raw_step,))
            backtracks.append(operation in (ActionOperation.CANCEL, ActionOperation.UNSELECT))
        start = 0
        while start + 2 < len(group):
            # 保留第一次完整尝试和最后返回的真实菜单，改选的分支逐步播放
            for size in range(1, min(256, (len(group) - start - 1) // 2) + 1):
                repeat = start + size
                if not backtracks[repeat - 1] or actions[repeat] != actions[start]:
                    continue
                path = actions[start:repeat]
                end = repeat
                while (end + size < len(group) and menus[end + size] == menus[start]
                       and actions[end:end + size] == path):
                    end += size
                if end > repeat:
                    spans[group[repeat - 1][0]] = (group[end][0], (end - repeat) // size)
                    start = end
                    break
            else:
                start += 1
    return spans


def adjacent_replay_step(current, direction, max_steps, visible_steps=()):
    """按播放方向跳过已折叠的重复步骤，时间轴仍使用原始帧号"""
    if not visible_steps:
        return min(max(current + direction, 0), max_steps)
    if direction > 0:
        return visible_steps[min(bisect_right(visible_steps, current), len(visible_steps) - 1)]
    return visible_steps[max(0, bisect_left(visible_steps, current) - 1)]


def get_replay_frame_state(replay_data, frame):
    """解析 V2 状态编号，并兼容旧帧内直接保存的完整状态。"""
    direct_state = frame.get("state")
    if isinstance(direct_state, dict):
        return direct_state
    state_id = frame.get("state_id")
    states = replay_data.get("states", [])
    if isinstance(state_id, int) and 0 <= state_id < len(states):
        state = states[state_id]
        return state if isinstance(state, dict) else {}
    return {}


def get_replay_decklists(replay_data):
    """读取录像内一次性保存的双方初始卡组，并过滤损坏字段。"""
    raw_decklists = replay_data.get("decklists", {})
    if not isinstance(raw_decklists, dict):
        return {}
    result = {}
    for player in ("0", "1"):
        raw_entry = raw_decklists.get(player)
        if not isinstance(raw_entry, dict):
            continue
        entry = {
            "name": str(raw_entry.get("name", "") or ""),
            "main": [],
            "extra": [],
        }
        for section in ("main", "extra"):
            values = raw_entry.get(section, [])
            if not isinstance(values, list):
                continue
            for value in values:
                try:
                    code = int(value) & 0x7FFFFFFF
                except (TypeError, ValueError):
                    continue
                if code > 0:
                    entry[section].append(code)
        result[player] = entry
    return result


def group_replay_card_codes(codes):
    """按首次出现顺序合并同名卡，供完整卡组视图显示数量。"""
    normalized = []
    for value in codes or []:
        try:
            code = int(value) & 0x7FFFFFFF
        except (TypeError, ValueError):
            continue
        if code > 0:
            normalized.append(code)
    counts = Counter(normalized)
    return [(code, counts[code]) for code in dict.fromkeys(normalized)]


def set_replay_cursor(session_state, step, max_steps):
    """同步按钮游标与 Streamlit 滑块状态。"""
    bounded_step = max(0, min(int(max_steps), int(step)))
    session_state["replay_step"] = bounded_step
    session_state["step_slider_widget"] = bounded_step
    return bounded_step


def queue_replay_cursor(session_state, step, max_steps):
    """安排下次重绘的回放游标，避免渲染后再次改写滑块控件状态。"""
    bounded_step = max(0, min(int(max_steps), int(step)))
    session_state["replay_step"] = bounded_step
    return bounded_step


def sync_replay_session(session_state, selected_file, max_steps):
    """切换录像时归零时间轴，并在同一录像内安全限制游标。"""
    if session_state.get("replay_loaded_file") != selected_file:
        session_state["replay_loaded_file"] = selected_file
        session_state["is_playing"] = False
        return set_replay_cursor(session_state, 0, max_steps)
    session_state.setdefault("is_playing", False)
    return set_replay_cursor(
        session_state,
        session_state.get("replay_step", 0),
        max_steps,
    )


def get_selected_replay_option_index(selection_state, option_count):
    """从 Streamlit 表格选择状态中提取安全的单行候选索引。"""
    if not selection_state:
        return None
    if isinstance(selection_state, dict):
        selection = selection_state.get("selection", {})
    else:
        selection = getattr(selection_state, "selection", {})
    if isinstance(selection, dict):
        rows = selection.get("rows", [])
    else:
        rows = getattr(selection, "rows", [])
    if not rows:
        return None
    index = int(rows[0])
    if 0 <= index < int(option_count):
        return index
    return None


def get_frame_visuals(frame, preview_option_index=None):
    """提取当前帧或点选候选的发起者、目标、多重移动和有向箭头。"""
    event = frame.get("event") or {}
    options = frame.get("options", [])
    chosen = next(
        (option for option in options if option.get("is_chosen")),
        {},
    )
    preview = chosen
    if (
        isinstance(preview_option_index, int)
        and 0 <= preview_option_index < len(options)
    ):
        preview = options[preview_option_index]
    actor = event.get("actor") or preview.get("actor")
    targets = list(event.get("targets") or preview.get("targets") or [])
    primary_target = event.get("target") or preview.get("target")
    if primary_target and primary_target not in targets:
        targets.insert(0, primary_target)

    arrows = []
    movements = list(event.get("movements") or [])
    for movement in movements:
        source = movement.get("from")
        target = movement.get("to")
        if source and target:
            arrows.append({"from": source, "to": target, "kind": "move"})
    if not arrows and actor:
        for target in targets:
            if target and target != actor:
                arrows.append({
                    "from": actor,
                    "to": target,
                    "kind": event.get("kind", "action"),
                })
    return {
        "event": event,
        "chosen": chosen,
        "preview": preview,
        "actor": actor,
        "targets": targets,
        "arrows": arrows,
    }


def format_action_semantics(semantic):
    """把动作协议 V2 的关键字段整理为紧凑的人类可读标签。"""
    if not isinstance(semantic, dict) or not semantic:
        return []
    details = []
    operation = semantic.get("operation")
    if operation:
        details.append(f"语义: {operation}")
    summon_method = semantic.get("summon_method")
    if summon_method:
        details.append(f"召唤方式: {summon_method}")
    card_name = semantic.get("card_name")
    if card_name:
        details.append(f"目标卡: {card_name}")
    selection_min = int(semantic.get("selection_min", 0) or 0)
    selection_max = int(semantic.get("selection_max", 0) or 0)
    selection_count = int(semantic.get("selection_count", 0) or 0)
    if semantic.get("operation_id") == int(ActionOperation.OPTION) and selection_count:
        details.append(f"菜单共 {selection_count} 项")
        option_id = semantic.get('option_desc_id')
        if type(option_id) is int and 0 < option_id <= 0xffffffff:
            if option_id >= 2048:
                card, offset = divmod(option_id, 16)
                details.append(f"选项引用 {card} · str{offset + 1}")
            else:
                details.append(f"系统选项 {option_id}")
    elif selection_min or selection_max or selection_count:
        details.append(f"选择: {selection_count}（要求 {selection_min}~{selection_max}）")
    if semantic.get("finishable"):
        details.append("允许完成")
    if semantic.get("cancelable"):
        details.append("允许取消")
    prompt_card = semantic.get('prompt_card')
    prompt_desc = semantic.get('prompt_desc_id')
    if type(prompt_card) is int and prompt_card > 0 and type(prompt_desc) is int:
        slot = semantic.get('prompt_effect_slot', -1)
        label = f"E{slot + 1}" if type(slot) is int and slot >= 0 else "未定位具体槽"
        details.append(f"询问卡片 {prompt_card} · {label}")
        if 0 < prompt_desc < 2048:
            details.append(f"系统提示 {prompt_desc}")
        elif prompt_desc >= 2048:
            ref, offset = divmod(prompt_desc, 16)
            details.append(f"描述引用 {ref} · str{offset + 1}（{prompt_desc}）")
    target_codes = semantic.get("target_codes") or []
    if target_codes:
        details.append(f"结果集合: {', '.join(str(code) for code in target_codes)}")
    target_values = semantic.get("target_values") or []
    if target_values:
        details.append(f"素材值: {', '.join(str(value) for value in target_values)}")
    prompt_flags = int(semantic.get("prompt_flags", 0) or 0)
    prompt_value = int(semantic.get("prompt_value", 0) or 0)
    prompt_value2 = int(semantic.get("prompt_value2", 0) or 0)
    if prompt_flags or prompt_value or prompt_value2:
        details.append(
            f"提示: flags=0x{prompt_flags:X}, value={prompt_value}, value2={prompt_value2}"
        )
    return details
