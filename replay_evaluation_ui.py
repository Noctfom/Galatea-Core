"""全息预测展示：本地化双视角曲线、持久显示开关、播放游标及预测覆盖诊断"""

from decision_evaluation import (OPPONENT_EVIDENCE_MODE, latest_replay_evaluations,
                                 replay_evaluation_summary, replay_evaluation_actual)
from replay_utils import get_replay_frames


def build_prediction_chart(points, step, frame_count, field, translate):
    """绘制真实预测点与零基播放游标，不向空白区延长曲线或伪造预测"""
    import altair as alt

    _ = translate
    style = field == 'opponent_style_mse'
    peak = max(point[field] for point in points)
    if style:
        title = _('对手构筑风格误差（MSE）', 'Opponent deck style error (MSE)')
        upper, axis_format, value_format = max(1e-6, peak * 1.05), '.3~g', '.4~g'
    elif field == 'win_probability':
        title = _('AI 预测胜利概率', 'AI-predicted win probability')
        upper, axis_format, value_format = 1, '.0%', '.1%'
    elif field == 'draw_probability':
        title = _('AI 预测平局概率', 'AI-predicted draw probability')
        upper = min(1, peak * 1.05) if peak else 1
        axis_format = value_format = '.2~p'
    else:
        title = _('预计剩余转移事件数', 'Estimated remaining transitions')
        upper, axis_format, value_format = max(1, peak * 1.05), ',.0f', ',.1f'
    sources = {'message_mirror': _('已消费消息的场面镜像', 'Consumed-message state mirror'),
               'decision_query': _('决策点查询校准', 'Query-corrected decision state'),
               'legacy_decision': _('旧决策记录', 'Legacy decision recording')}
    unknown_source = _('记录快照', 'Recorded snapshot')
    values, current, last_step, segment_start = [], {}, {}, {}
    for point in points:
        side, source_step = point['perspective'], point['frame'] - 1
        row = {'step': source_step, 'perspective': side, field: point[field],
               'observation_scope': sources.get(point.get('snapshot_source'), unknown_source)}
        if style:
            # 该席缺少风格值时断开曲线
            if last_step.get(side) != source_step - 1:
                segment_start[side] = source_step
            row['segment_start'] = segment_start[side]
            last_step[side] = source_step
        values.append(row)
        if source_step <= step and (side not in current or source_step > current[side]['step']):
            current[side] = row
    x = alt.X('step:Q', title=_('回放步数', 'Replay step'),
              scale=alt.Scale(domain=[0, max(1, frame_count - 1)], nice=False),
              axis=alt.Axis(tickCount=4, tickMinStep=1))
    y = alt.Y(f'{field}:Q', title=None, scale=alt.Scale(domain=[0, upper], nice=False),
              axis=alt.Axis(format=axis_format, tickCount=4))
    color = alt.Color('perspective:N', title=_('预测视角', 'Prediction perspective'),
                      scale=alt.Scale(domain=['P0', 'P1'], range=['#0072B2', '#E69F00']),
                      legend=alt.Legend(orient='bottom', direction='horizontal', title=None))
    tooltip = [
        alt.Tooltip('step:Q', title=_('来源步数', 'Source step'), format=',.0f'),
        alt.Tooltip('perspective:N', title=_('预测视角', 'Prediction perspective')),
        alt.Tooltip(f'{field}:Q', title=title, format=value_format),
        alt.Tooltip('observation_scope:N', title=_('快照来源', 'Snapshot source')),
    ]
    line = alt.Chart().mark_line(point=alt.OverlayMarkDef(size=20 if style else 8)).encode(
        x=x, y=y, color=color, order=alt.Order('step:Q'), tooltip=tooltip)
    if style:
        line = line.encode(detail=alt.Detail('segment_start:N'))
    highlights = alt.Chart(alt.Data(values=list(current.values()))).mark_point(size=65, filled=True).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    cursor = alt.Chart(alt.Data(values=[{'step': step}])).mark_rule(
        color='#D55E00', strokeDash=[5, 4], strokeWidth=2).encode(
        x=x, tooltip=[alt.Tooltip('step:Q', title=_('当前播放步数', 'Current replay step'), format=',.0f')])
    # 只拟合宽度，图例和坐标文字在绘图区之外布局，避免短图的纵轴被压成零像素
    return alt.layer(line, highlights, cursor, data=alt.Data(values=values)).properties(
        title=alt.TitleParams(text=title, anchor='start'), height=148,
        autosize=alt.AutoSizeParams(type='fit-x', contains='padding'),
        usermeta={'embedOptions': {'renderer': 'canvas'}})


def _render_prediction_charts(summary, style_points, latest, latest_styles, step, translate):
    """每份录像和语言只生成一份固定图表数据，播放时移动游标和双席来源点"""
    import inspect
    import pyarrow as pa
    import streamlit as st

    fields = {
        'win_probability': translate('胜利概率', 'Win probability'),
        'draw_probability': translate('平局概率', 'Draw probability'),
        'remaining_events': translate('剩余事件数', 'Remaining events'),
    }
    if style_points:
        fields['opponent_style_mse'] = translate('对手风格误差', 'Opponent style error')
    # 单独保存选择，切换到缺少风格数据的旧录像后仍能恢复偏好
    preferences = st.session_state.setdefault('replay_curve_visibility', {})
    visible = []
    for (field, label), control in zip(fields.items(), st.columns(len(fields))):
        preferences[field] = control.checkbox(label, value=preferences.get(field, True),
                                              key=f'replay_show_curve_{field}')
        if preferences[field]:
            visible.append(field)

    language = translate('zh', 'en')
    cached = summary.get('_chart_cache')
    if cached is None or cached[0] != language or not isinstance(cached[1], dict):
        summary['_chart_cache'] = language, {}
    charts = summary['_chart_cache'][1]
    chart_api = inspect.signature(st.vega_lite_chart).parameters
    size = {'width': 'stretch'} if 'width' in chart_api else {'use_container_width': True}
    for start in range(0, len(visible), 2):
        row = visible[start:start + 2]
        for field, container in zip(row, st.columns(len(row))):
            if field not in charts:
                points = style_points if field == 'opponent_style_mse' else summary['points']
                spec = build_prediction_chart(points, 0, summary['frame_count'], field, translate).to_dict()
                data = pa.Table.from_pylist(spec.pop('data')['values'])
                for name in ('perspective', 'observation_scope'):
                    index = data.schema.get_field_index(name)
                    data = data.set_column(index, name, data.column(index).dictionary_encode())
                spec['layer'][1].pop('data')
                charts[field] = data, spec
            data, spec = charts[field]
            current = latest_styles if field == 'opponent_style_mse' else latest
            positions = [{'and': [{'field': 'perspective', 'equal': side},
                                  {'field': 'step', 'equal': point['frame'] - 1}]}
                         for side, point in current.items() if point is not None]
            line, highlights, cursor = spec['layer']
            layers = [line, dict(highlights, transform=[{'filter': {'or': positions} if positions else 'false'}]),
                      dict(cursor, data={'values': [{'step': step}]})]
            key = {'key': f'replay_prediction_{field}'} if 'key' in chart_api else {}
            with container:
                st.vega_lite_chart(data, spec=dict(spec, layer=layers), **size, **key)


def render_replay_evaluations(replay, step, translate, *, summary=None):
    """持续展示双方最近预测及来源，暂停、步进和事件帧不隐藏面板"""
    import streamlit as st

    _ = translate
    # 使用带 key 的开关而不是每次重绘 expanded=False 的折叠框，兼容旧版 Streamlit
    if not st.toggle(_('📈 AI 预测曲线', '📈 AI prediction curves'), value=True,
                     key='replay_show_predictions', help=_(
                         '暂停或拖动时间轴不会关闭。圆点标出各方截至当前步的最近预测，虚线标出当前播放位置。',
                         'Stays open on pause or seek. Dots mark each side’s latest recorded prediction; the dashed line marks the current replay position.')):
        return
    if summary is None:
        summary = replay_evaluation_summary(replay)
    points = summary['points']
    style_points = [point for point in points if 'opponent_style_mse' in point]
    style_sides = {point['perspective'] for point in style_points}
    metadata = replay.get('recording_metadata') or {}
    continuous = isinstance(metadata, dict) and metadata.get('evaluation_sampling') == 'recorded_frames'
    st.caption(_(
        '蓝色为 P0，橙色为 P1。每席根据自己的可见信息预测。横轴从第 0 步开始，包含事件帧；剩余长度以转移事件计。',
        'Blue shows P0 and orange shows P1. Each seat predicts from its own visible information. The timeline starts at step 0 and includes events. Remaining length counts transitions.'))
    latest = latest_replay_evaluations(points, step + 1)
    latest_styles = latest_replay_evaluations(style_points, step + 1)
    evidence_sides = {p['perspective'] for p in style_points if p.get('opponent_style_input_mode') == OPPONENT_EVIDENCE_MODE}
    if evidence_sides:
        st.caption(_(f"{'、'.join(sorted(evidence_sides))} 根据本席可见的对手卡牌逐帧预测开局构筑。可见证据相同时，误差可保持不变。",
                     f"Per-frame predictions for {' and '.join(sorted(evidence_sides))} use visible opponent cards to infer the opening deck. Unchanged evidence can yield the same error."))
    decision_sides = sorted(style_sides - evidence_sides)
    if decision_sides:
        st.caption(_(f"{'、'.join(decision_sides)} 使用旧版预测头，仅在该席模型实际出招时记录风格误差。两次出招之间显示上次预测的步数。",
                     f"Legacy predictions for {' and '.join(decision_sides)} are recorded only at each seat’s own decisions. Between decisions, the reading shows the step of the last prediction."))
    if points:
        _render_prediction_charts(summary, style_points, latest, latest_styles, step, _)
    else:
        st.info(_('该录像没有有效状态预测。需在竞技场启用预测记录；旧录像不会自动补算。',
                  'No valid state predictions. Enable prediction recording in Arena; old replays are not retroactively evaluated.'))

    frames = get_replay_frames(replay)
    models = metadata.get('models', {}) if isinstance(metadata, dict) else {}
    for side, point in latest.items():
        st.markdown(f'**{side} ' + _('视角 · AI 预测', 'perspective · AI predictions') + '**')
        if point is None:
            model = models.get(side[1:], {}) if isinstance(models, dict) else {}
            if isinstance(model, dict) and model.get('kind') == 'windbot':
                st.caption(_('WindBot 是外部执行器，不提供模型预测。', 'WindBot is an external executor and provides no model predictions.'))
                continue
            is_rule = isinstance(model, dict) and model.get('kind') == 'rule'
            st.caption(_('RuleBot 不提供模型预测。', 'RuleBot does not provide model predictions.') if is_rule else _(
                '截至当前步还没有该方的有效预测，不使用未来值或另一方数据填充。',
                'No valid prediction for this side yet; future values and the other side’s data are not substituted.'))
            continue
        source_step = point['frame'] - 1
        age = step - source_step
        st.caption(_(f'胜平负和长度预测来自第 {source_step} 步' + ('（当前步）' if age == 0 else f'（距当前 {age} 帧）'),
                     f'Outcome and length predictions from step {source_step}' + (' (current step)' if age == 0 else f' ({age} frames ago)')))
        columns = st.columns(4 if style_points else 3)
        columns[0].metric(f'{side} ' + _('AI 预测胜利概率', 'AI-predicted win probability'), f"{point['win_probability']:.1%}")
        draw = point['draw_probability']
        draw_text = f'{draw * 100:.2g}%' if 0 < draw < 0.0005 else f'{draw:.1%}'
        columns[1].metric(f'{side} ' + _('AI 预测平局概率', 'AI-predicted draw probability'), draw_text)
        columns[2].metric(f'{side} ' + _('预计剩余转移事件', 'Estimated remaining transitions'), f"{point['remaining_events']:.1f}")
        style_point = latest_styles[side]
        if style_point:
            style_step = style_point['frame'] - 1
            if style_step != step:
                source = _(f'上次预测于第 {style_step} 步', f'last predicted at step {style_step}')
            elif style_point.get('opponent_style_input_mode') == OPPONENT_EVIDENCE_MODE:
                source = _(f'当前帧 · 第 {style_step} 步', f'current frame · step {style_step}')
            else:
                source = _(f'本步决策 · 第 {style_step} 步', f'current decision · step {style_step}')
            columns[3].metric(f'{side} ' + _(f'对手构筑风格误差（{source}）', f'Opponent style MSE ({source})'),
                              f"{style_point['opponent_style_mse']:.4g}")
        elif side in style_sides:
            columns[3].metric(f'{side} ' + _('对手构筑风格误差（尚无本席预测）', 'Opponent style MSE (no prediction yet)'), '—')
        actual = replay_evaluation_actual(frames[source_step], int(side[1:]))
        if isinstance(actual, dict):
            outcome = actual.get('outcome')
            result = {1: _('胜', 'win'), 0: _('平', 'draw'), -1: _('负', 'loss')}.get(outcome, _('未知', 'unknown'))
            st.caption(_(
                f"{side} 真实终局对照（不参与预测）：{result}；从来源步到终局实际剩余 {actual.get('remaining_events', '?')} 个转移事件。",
                f"{side} actual terminal reference (not a prediction): {result}; {actual.get('remaining_events', '?')} transitions remained from the source step."))

    with st.expander(_('ℹ️ 预测覆盖与曲线空白说明', 'ℹ️ Prediction coverage and gaps')):
        if style_points:
            st.caption(_('构筑误差比较该席在当前可见局面下的风格预测与同一模型编码的对手完整开局主卡组和额外卡组。逐维均方误差（MSE）越小，预测越接近该模型对实际构筑的表示。',
                         'Deck style error compares the prediction from this seat’s visible state with the same model’s encoding of the opponent’s opening Main and Extra Deck. A smaller mean squared error (MSE) means a closer match.'))
        if continuous:
            st.caption(_('本录像逐帧记录模型侧状态预测，未记录数统计该模型侧应有但缺失的帧；RuleBot/WindBot 侧不计算。不会用未来值或终局答案补曲线。',
                         'This replay records model-side state predictions per frame. Missing counts refer to expected but absent model-side frame predictions, excluding RuleBot/WindBot. Future values and actual outcomes never fill gaps.'))
        else:
            st.caption(_('旧录像只记录模型决策点，首尾留白及事件间隙不是丢失；未记录数只统计明确模型来源但缺预测的决策。不会倒填新预测。',
                         'Legacy replays record model decisions only; blank spans and events are not missing data. Missing counts cover explicitly model-sourced decisions without predictions. New predictions are not backfilled.'))
        for side, stats in summary['coverage'].items():
            span = (_('无', 'none') if stats['first_frame'] is None else
                    f"{stats['first_frame'] - 1}–{stats['last_frame'] - 1}")
            st.caption(_(
                f"{side}：有效预测 {stats['valid']} 个；来源步数 {span}；{'预测帧' if continuous else '模型决策'}未记录 {stats['missing']} 个；无效预测跳过 {stats['invalid']} 个。",
                f"{side}: {stats['valid']} valid predictions; source steps {span}; {stats['missing']} {'frames' if continuous else 'model decisions'} without predictions; {stats['invalid']} invalid predictions skipped."))
        style_status = metadata.get('opponent_style_status') if isinstance(metadata, dict) else None
        if isinstance(style_status, dict):
            unavailable = {
                'head_error': _('检查点的构筑预测头加载失败', 'checkpoint style head failed to load'),
                'no_trained_head': _('检查点缺少已按当期编码器训练的风格预测头', 'checkpoint has no style head trained against the current encoder'),
                'unknown_opening': _('对手开局牌表缺失或无法完整编码', 'opponent opening deck is missing or cannot be fully encoded'),
                'target_error': _('对手开局风格编码失败', 'opponent opening style encoding failed'),
            }
            for seat, status in style_status.items():
                if seat in ('0', '1') and isinstance(status, str) and status in unavailable:
                    st.caption(f'P{seat} · ' + _('缺少构筑曲线', 'Style curve unavailable') + ' · ' + unavailable[status])
        reason_labels = {'format': _('格式/单位不兼容', 'incompatible format/units'),
                         'perspective': _('玩家视角不匹配', 'player perspective mismatch'),
                         'numeric': _('概率/长度数值无效', 'invalid probabilities/length')}
        if summary['invalid_reasons']:
            st.warning(_('跳过原因：', 'Skipped because: ') + '；'.join(
                f'{reason_labels[reason]} × {count}' for reason, count in summary['invalid_reasons'].items()))
