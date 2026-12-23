"""Core 配置预设的文件格式和 WebUI 映射"""

import json
from datetime import datetime
from pathlib import Path

import deck_utils
from training_validation import resolve_league_weights, validate_training_config


FORMAT = "galatea.core.config"
MAX_BYTES = 4 * 1024 * 1024
TRAIN_CACHE = ("steps", "batch", "mini", "workers", "timeout", "device", "gamma", "lr",
               "entropy", "gae", "clip", "ppo_epochs", "target_kl")
ARCH = ("d_model", "n_heads", "n_layers")
TRAIN_FLAGS = ("no_compile", "export_onnx", "protocol_audit", "inference_profile",
               "inference_cuda_graph", "sample_quota", "windbot_enabled")
TRAIN_FIELDS = (*TRAIN_FLAGS, "iteration_mode", "opponent_style_film", "inference_transport",
                "inference_profile_batches")
ARENA_FIELDS = ("mode", "policy_mode", "temperature", "games", "log_freq", "benchmark_plan_mode",
                "benchmark_seed", "benchmark_name", "record_trajectory", "record_evaluations", "protocol_audit")
WINDBOT_FIELDS = ("executor", "other", "second", "policy_mode", "policy_temperature", "games",
                  "seat", "same_deck", "random_seed", "seed", "timeout", "record", "evaluations", "verify")


def _fields(obj, keys, group):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"{group}: 字段不匹配 / unexpected or missing fields")


def _integer(obj, key, minimum, maximum=2**53-1):
    value = obj[key]
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key}: expected integer in [{minimum}, {maximum}]")


def _flags(obj, keys):
    for key in keys:
        if type(obj[key]) is not bool:
            raise ValueError(f"{key}: expected boolean")


def _choice(obj, key, options):
    if obj[key] not in options:
        raise ValueError(f"{key}: expected one of {options}")


def _validate_training(s):
    # 旧预设没有首遍确认字段，恢复时沿用采样判据
    if isinstance(s, dict) and "kl_first_pass" in s:
        _flags(s, ("kl_first_pass",))
        s = {k: v for k, v in s.items() if k != "kl_first_pass"}
    _fields(s, (*TRAIN_CACHE, *ARCH, *TRAIN_FIELDS, "windbot", "league_weights"), "training")
    _flags(s, TRAIN_FLAGS)
    _integer(s, "steps", 1)
    _integer(s, "workers", 1, 32)
    _integer(s, "timeout", 31)
    _integer(s, "inference_profile_batches", 1, 10000)
    for field in (*ARCH, "mini", "batch", "ppo_epochs"):
        _integer(s, field, 1)
    _choice(s, "iteration_mode", ("target", "additional"))
    _choice(s, "device", ("auto", "cpu", "cuda"))
    _choice(s, "opponent_style_film", ("inherit", "enable", "disable"))
    _choice(s, "inference_transport", ("packed", "fields"))
    validate_training_config(dict(vocab_size=20000, **{k: s[k] for k in ARCH}),
                             update_timesteps=s["batch"], mini_batch_size=s["mini"],
                             num_workers=s["workers"], training_device=s["device"],
                             worker_timeout=s["timeout"], gamma=s["gamma"], learning_rate=s["lr"],
                             entropy=s["entropy"], gae_lambda=s["gae"], clip_eps=s["clip"],
                             ppo_epochs=s["ppo_epochs"], target_kl=s["target_kl"], bind_protocol=False)
    weights = resolve_league_weights(s["league_weights"], windbot_enabled=s["windbot_enabled"])
    if not s["windbot_enabled"]:
        if s["windbot"] is not None:
            raise ValueError("WindBot 配置与开关不一致 / unexpected WindBot config")
        return
    wb = s["windbot"]
    _fields(wb, ("train", "holdouts", "mode", "mirror_percent"), "windbot")
    _choice(wb, "mode", ("mirror", "training-pool", "mixed"))
    _integer(wb, "mirror_percent", 0, 100)
    for key in ("train", "holdouts"):
        names = wb[key]
        if (not isinstance(names, list) or not all(isinstance(n, str) and n and len(n) <= 256 for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"windbot.{key}: expected unique executor names")
    if set(wb["train"]) & set(wb["holdouts"]) or (weights["windbot"] and not wb["train"]):
        raise ValueError("WindBot 训练与留出名单无效 / invalid WindBot training split")


def _validate_arena(s):
    _fields(s, (*ARENA_FIELDS, "p0_source", "p1_source"), "arena")
    _flags(s, ("record_trajectory", "record_evaluations", "protocol_audit"))
    _choice(s, "mode", ("normal", "benchmark"))
    _choice(s, "policy_mode", ("greedy", "training", "deployment"))
    _choice(s, "benchmark_plan_mode", ("new", "reuse"))
    _integer(s, "games", 1, 10000 if s["mode"] == "benchmark" else 100000)
    _integer(s, "log_freq", 0)
    _integer(s, "benchmark_seed", 0, 0xFFFFFFFF)
    if type(s["temperature"]) not in (int, float) or not 0.05 <= s["temperature"] <= 5.0:
        raise ValueError("temperature: expected 0.05–5.0")
    name = s["benchmark_name"]
    if not isinstance(name, str) or not 1 <= len(name) <= 64 or any(c in name for c in '/\\') or any(ord(c) < 32 for c in name):
        raise ValueError("benchmark_name: expected a display label without paths or control characters")
    if (s["record_evaluations"] or s["record_trajectory"]) and not s["log_freq"]:
        raise ValueError("录像频率须大于零 / recorded games need a positive log frequency")
    for seat in ("p0", "p1"):
        value = s[f"{seat}_source"]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{seat}: 卡组来源为空 / empty deck source")
        deck_utils.parse_arena_deck_source(value, allow_follow=seat == "p1")


def validate_settings(section, settings):
    if section == "deck_pools":
        return deck_utils.validate_deck_pool_preset(settings)
    if section == "training":
        _validate_training(settings)
    elif section == "arena":
        _validate_arena(settings)
    elif section == "windbot_arena":
        _fields(settings, (*WINDBOT_FIELDS, "native_source"), section)
        _choice(settings, "other", ("rule", "model", "windbot"))
        _choice(settings, "policy_mode", ("greedy", "training", "deployment"))
        _flags(settings, ("same_deck", "random_seed", "record", "evaluations", "verify"))
        _integer(settings, "games", 1, 100)
        _integer(settings, "seat", 0, 1)
        _integer(settings, "seed", 0, 4294967196)
        _integer(settings, "timeout", 1, 3600)
        if type(settings["policy_temperature"]) not in (int, float) or not 0.05 <= settings["policy_temperature"] <= 5:
            raise ValueError("policy_temperature: expected 0.05–5.0")
        for key in ("executor", "second"):
            if key == "second" and settings["other"] != "windbot" and settings[key] is None:
                continue
            if not isinstance(settings[key], str) or not 1 <= len(settings[key]) <= 256:
                raise ValueError(f"{key}: expected executor name")
        if settings["evaluations"] and (not settings["record"] or settings["other"] != "model"):
            raise ValueError("预测曲线需要模型录像 / prediction curves require a recorded model duel")
        if not isinstance(settings["native_source"], str) or not settings["native_source"]:
            raise ValueError("原生侧卡组来源为空 / empty native deck source")
        deck_utils.parse_arena_deck_source(settings["native_source"])
    else:
        raise ValueError("未知配置页 / unknown configuration section")
    return settings


def encode(section, settings):
    payload = dict(format=FORMAT, version=1, section=section, settings=validate_settings(section, settings))
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("配置超过 4 MiB / preset exceeds 4 MiB")
    return data


def decode(data, section):
    if len(data) > MAX_BYTES:
        raise ValueError("配置超过 4 MiB / preset exceeds 4 MiB")
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON 包含重复字段 / duplicate JSON key")
        return result
    obj = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    _fields(obj, ("format", "version", "section", "settings"), "preset")
    if obj["format"] != FORMAT or type(obj["version"]) is not int or obj["version"] != 1 or obj["section"] != section:
        raise ValueError(f"此页面需要 {FORMAT} v1 · {section} / incompatible format or section")
    return validate_settings(section, obj["settings"])


def training_snapshot(state, checkpoint):
    s = {k: state[f"widget_t_{k}"] for k in TRAIN_CACHE}
    s.update({k: state[f"arch_{k}_{checkpoint}"] for k in ARCH})
    s.update({k: state[f"training_{k}"] for k in TRAIN_FIELDS})
    if state.get("training_kl_first_pass", False):
        s["kl_first_pass"] = True
    s.update(windbot=None, league_weights=None)
    if s["windbot_enabled"]:
        s["windbot"] = {k: state[f"training_windbot_{k}_{checkpoint}"] for k in ("train", "holdouts", "mode")}
        s["windbot"]["mirror_percent"] = state[f"training_windbot_mirror_percent_saved_{checkpoint}"]
    if state[f"league_custom_{checkpoint}"]:
        suffix = f'{checkpoint}_{s["windbot_enabled"]}_True'
        s["league_weights"] = {k: state[f"league_{k}_{suffix}"] / 100 for k in ("rule", "windbot", "hist", "self")}
    return s


def training_updates(s, checkpoint, catalog):
    validate_settings("training", s)
    updates = {f"widget_t_{k}": s[k] for k in TRAIN_CACHE}
    if checkpoint == "None":
        updates.update({f"arch_{k}_{checkpoint}": s[k] for k in ARCH})
    updates.update({f"training_{k}": s[k] for k in TRAIN_FIELDS})
    updates["training_kl_first_pass"] = s.get("kl_first_pass", False)
    wb = s["windbot"]
    if wb:
        missing = (set(wb["train"]) | set(wb["holdouts"])) - catalog.keys()
        if missing:
            raise ValueError(f"本机缺少兼容执行器 / unavailable executors: {sorted(missing)}")
        for k in ("train", "holdouts", "mode"):
            key = f"training_windbot_{k}_{checkpoint}"
            updates[key] = wb[k]
            if k != "mode":
                updates[key + "_previous"] = wb[k]
        for prefix in ("mirror_percent", "mirror_percent_saved"):
            updates[f"training_windbot_{prefix}_{checkpoint}"] = wb["mirror_percent"]
    manual = s["league_weights"] is not None
    updates[f"league_custom_{checkpoint}"] = manual
    if manual:
        for k, value in s["league_weights"].items():
            updates[f'league_{k}_{checkpoint}_{s["windbot_enabled"]}_True'] = round(value * 100, 8)
    return updates


def arena_updates(s, catalog):
    validate_settings("arena", s)
    updates = {f"arena_{k}": s[k] for k in ARENA_FIELDS}
    updates["arena_temperature"] = float(s["temperature"])
    if s["mode"] == "benchmark" and s["benchmark_plan_mode"] == "reuse":
        return updates
    for seat in ("p0", "p1"):
        updates.update(_deck_source_widgets(s[f"{seat}_source"], catalog, seat))
    return updates


def _deck_source_widgets(value, catalog, seat):
    source = deck_utils.parse_arena_deck_source(value, allow_follow=seat == "p1")
    prefix = f"arena_{seat}_"
    updates = {prefix + "source_kind": source.kind}
    if source.kind in ("physical", "virtual"):
        if source.value not in catalog[f"{source.kind}_pools"]:
            raise ValueError(f"本机缺少卡池 / unavailable pool: {source.value}")
        updates[prefix + source.kind + "_pool"] = source.value
    if source.kind == "deck":
        pool, _, deck = source.value.partition("/")
        if deck not in catalog["physical_pools"].get(pool, ()):
            raise ValueError(f"本机缺少卡组 / unavailable deck: {source.value}")
        updates[prefix + "deck_pool"] = pool
        updates[prefix + "deck_name"] = deck
    return updates


def windbot_arena_updates(s, executors, catalog):
    validate_settings("windbot_arena", s)
    needed = {s["executor"]}
    if s["other"] == "windbot":
        needed.add(s["second"])
    missing = needed.difference(executors)
    if missing:
        raise ValueError(f"本机缺少执行器 / unavailable executors: {sorted(missing)}")
    updates = {f"wb_{k}": s[k] for k in WINDBOT_FIELDS if s[k] is not None}
    updates["wb_policy_temperature"] = float(s["policy_temperature"])
    if s["other"] != "windbot" and not s["same_deck"]:
        updates.update(_deck_source_widgets(s["native_source"], catalog, "wb"))
    return updates


def local_files():
    library = Path("presets")
    imports = Path("deploy_packages/imported")
    roots = [library, *imports.glob("*/presets")]
    return sorted((p for root in roots for p in root.rglob("*.json")
                   if p.is_file() and p.resolve() == p.absolute()), key=str)


def render_controls(st, tr, section, snapshot):
    prefix = f"config_preset_{section}"
    with st.expander(tr("导入 / 导出本页配置", "Import / export these settings")):
        if section == "deck_pools":
            st.caption(tr("导出已保存的物理池权重与虚拟池。应用配置会替换本机这两项设置。",
                          "Export saved pool weights and virtual pools. Applying a preset replaces both local settings."))
        else:
            st.caption(tr("应用到本页后可继续调整。模型、运行文件及已有基准赛程在本机选择。",
                          "Apply to this form and review the settings. Choose checkpoints, executables and existing benchmark plans locally."))
        if st.button(tr("保存当前配置到预设库", "Save current settings to preset library"), key=prefix + "_save"):
            try:
                data = encode(section, snapshot())
                root = Path("presets")
                if root.resolve() != root.absolute():
                    raise ValueError("预设目录指向其他位置 / redirected preset directory")
                root.mkdir(exist_ok=True)
                name = f'{section}-{datetime.now():%Y%m%d-%H%M%S-%f}.json'
                with (root / name).open("xb") as target:
                    target.write(data)
                st.session_state[prefix + "_saved"] = (name, data)
                st.success(tr(f"已保存到 presets/{name}，打包时可在 GKG 5 预设附件中选取",
                              f"Saved to presets/{name}. Select it under GKG 5 preset attachments when packing."))
            except (OSError, ValueError, TypeError, KeyError) as error:
                st.error(str(error))
        if prefix + "_saved" in st.session_state:
            name, data = st.session_state[prefix + "_saved"]
            st.download_button(tr("下载刚保存的 JSON", "Download saved JSON"), data, name, "application/json", key=prefix + "_download")
        source = st.selectbox(tr("从本地预设库或已导入的 GKG 5 选择", "Choose from local library or imported GKG 5"),
                              local_files(), index=None, format_func=str, key=prefix + "_choice")
        upload = st.file_uploader(tr("或上传配置 JSON", "Or upload a settings JSON"), type="json", key=prefix + "_upload")
        from_package = upload is None and source and Path("deploy_packages/imported") in source.parents
        if from_package and section in ("arena", "deck_pools", "windbot_arena"):
            st.caption(tr("应用时，本机缺少的原物理池可关联到同包安装的卡池。包仅携带部分卡组时，关联池仅包含这部分构筑。",
                          "Missing original pools can be matched to decks installed from this package. A partially packaged pool contains only the included builds."))
        if st.button(tr("应用所选配置", "Apply selected settings"), key=prefix + "_apply", disabled=not (source or upload)):
            try:
                if upload is not None:
                    data = upload.getbuffer()[:MAX_BYTES+1].tobytes()
                else:
                    if source.resolve() != source.absolute():
                        raise ValueError("预设已移动 / preset has moved")
                    with source.open("rb") as src:
                        data = src.read(MAX_BYTES + 1)
                settings = decode(data, section)
                if from_package:
                    from model_artifacts import remap_gkg_preset_sources
                    settings = validate_settings(section, remap_gkg_preset_sources(source, section, settings))
                st.session_state[prefix + "_pending"] = settings
                st.rerun()
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
                st.error(str(error))
