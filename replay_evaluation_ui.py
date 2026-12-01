"""全息预测展示：本地化双视角曲线、持久显示开关、播放游标及预测覆盖诊断"""

from decision_evaluation import latest_replay_evaluations, replay_evaluation_summary, replay_evaluation_actual
from replay_utils import get_replay_frames


def build_prediction_chart(points, step, frame_count, field, translate):
    """绘制真实预测点与零基播放游标，不向空白区延长曲线或伪造预测"""
    import altair as alt

    _ = translate
    probability = field == 'win_probability'
    style = field == 'opponent_style_mse'
    if style:
        title = _('对手构筑风格误差（MSE）', 'Opponent deck style error (MSE)')
        upper = max(1e-6, max(point[field] for point in points) * 1.05)
        axis_format = '.3~g'
    elif probability:
        title = _('AI 预测胜利概率', 'AI-predicted win probability')
        upper, axis_format = 1, '.0%'
    else:
        title = _('预计剩余转移事件数', 'Estimated remaining transitions')
        upper = max(1, max(point[field] for point in points) * 1.05)
        axis_format = ',.0f'
    sources = {'message_mirror': _('已消费消息的场面镜像', 'Consumed-message state mirror'),
               'decision_query': _('决策点查询校准', 'Query-corrected decision state'),
               'legacy_decision': _('旧决策记录', 'Legacy decision recording')}
    values = [dict(point, step=point['frame'] - 1,
                   observation_scope=sources.get(point.get('snapshot_source'), _('记录快照', 'Recorded snapshot')))
              for point in points]
    if style:
        # 同一模型席只连接相邻录像帧，中途缺失风格预测的区间留白
        last_step = {}
        segment_start = {}
        for point in values:
            side, current_step = point['perspective'], point['step']
            if last_step.get(side) != current_step - 1:
                segment_start[side] = current_step
            point['segment_start'] = segment_start[side]
            last_step[side] = current_step
    current_sources = {(point['frame'], point['perspective'])
                       for point in latest_replay_evaluations(points, step + 1).values() if point}
    current = [point for point in values if (point['frame'], point['perspective']) in current_sources]
    x = alt.X('step:Q', title=_('回放步数（从 0 开始，包含事件帧）',
                                'Replay step (zero-based, including events)'),
              scale=alt.Scale(domain=[0, max(1, frame_count - 1)], nice=False))
    y = alt.Y(f'{field}:Q', title=title, scale=alt.Scale(domain=[0, upper], nice=False),
              axis=alt.Axis(format=axis_format))
    color = alt.Color('perspective:N', title=_('预测视角', 'Prediction perspective'),
                      scale=alt.Scale(domain=['P0', 'P1'], range=['#0072B2', '#E69F00']),
                      legend=alt.Legend(orient='bottom'))
    tooltip = [
        alt.Tooltip('step:Q', title=_('来源步数', 'Source step'), format=',.0f'),
        alt.Tooltip('perspective:N', title=_('预测视角', 'Prediction perspective')),
        alt.Tooltip('win_probability:Q', title=_('预测胜利', 'Predicted win'), format='.1%'),
        alt.Tooltip('draw_probability:Q', title=_('预测平局', 'Predicted draw'), format='.1%'),
        alt.Tooltip('loss_probability:Q', title=_('预测失败', 'Predicted loss'), format='.1%'),
        alt.Tooltip('remaining_events:Q', title=_('预计剩余事件', 'Estimated remaining events'), format=',.1f'),
        alt.Tooltip('observation_scope:N', title=_('快照来源', 'Snapshot source')),
    ]
    if style:
        tooltip.append(alt.Tooltip(f'{field}:Q', title=title, format='.4~g'))
    # 显式内联数据兼容超过 5,000 个预测点的长局，不修改 Altair 全局数据转换器
    line = alt.Chart(alt.Data(values=values)).mark_line(point=alt.OverlayMarkDef(size=10)).encode(
        x=x, y=y, color=color, order=alt.Order('step:Q'), tooltip=tooltip)
    if style:
        line = line.encode(detail=alt.Detail('segment_start:N'))
    highlights = alt.Chart(alt.Data(values=current)).mark_point(size=95, filled=True).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    cursor = alt.Chart(alt.Data(values=[{'step': step}])).mark_rule(
        color='#D55E00', strokeDash=[5, 4], strokeWidth=2).encode(
        x=x, tooltip=[alt.Tooltip('step:Q', title=_('当前播放步数', 'Current replay step'), format=',.0f')])
    return (line + highlights + cursor).properties(height=210 if probability else 170)


def render_replay_evaluations(replay, step, translate):
    """持续展示双方最近预测及来源，暂停、步进和事件帧不隐藏面板"""
    import inspect
    import streamlit as st

    _ = translate
    # 使用带 key 的开关而不是每次重绘 expanded=False 的折叠框，兼容旧版 Streamlit
    if not st.toggle(_('📈 AI 预测曲线', '📈 AI prediction curves'), value=True,
                     key='replay_show_predictions', help=_(
                         '暂停或拖动时间轴不会关闭。圆点标出各方截至当前步的最近预测，虚线标出当前播放位置。',
                         'Stays open on pause or seek. Dots mark each side’s latest recorded prediction; the dashed line marks the current replay position.')):
        return
    summary = replay_evaluation_summary(replay)
    points = summary['points']
    style_points = [point for point in points if 'opponent_style_mse' in point]
    metadata = replay.get('recording_metadata') or {}
    continuous = isinstance(metadata, dict) and metadata.get('evaluation_sampling') == 'recorded_frames'
    st.caption(_(
        'P0/P1 各按自己的可见信息预测，不是互补胜率。新录像对每个已记录事件/决策快照分别评估模型侧；事件点只用已消费消息维护的场面，不提前查询后续Core状态，动态属性以最近校准为准。旧录像仍只显示原有预测。剩余长度是动作转移事件数，不是回合数。',
        'P0/P1 use their own visible information, not complementary win rates. New recordings evaluate model sides on each recorded event/decision snapshot. Events use consumed-message mirrors without querying ahead; dynamic attributes retain the latest correction. Old replays retain their original predictions. Length counts action transitions, not turns.'))
    if points:
        chart_args = {'width': 'stretch'} if 'width' in inspect.signature(st.altair_chart).parameters else {'use_container_width': True}
        # 旧版 Streamlit 不支持图表 key；不为显示修补提高环境版本下限
        keyed_charts = 'key' in inspect.signature(st.altair_chart).parameters
        charts = [('win_probability', points), ('remaining_events', points)]
        if style_points:
            charts.append(('opponent_style_mse', style_points))
        for field, chart_points in charts:
            if field == 'opponent_style_mse':
                st.caption(_('每个点比较该席根据当时可见局面预测的风格向量，与同一模型从对手完整开局主卡组和额外卡组算出的风格向量。纵轴为逐维平方误差的平均值，越低表示越接近该模型的开局表示。不同模型的表示空间可能不同。',
                             'Each point compares the style predicted from this seat’s visible state with the same model’s encoding of the opponent’s opening Main and Extra Deck. Lower mean squared error means closer agreement within this model. Different models can have different representation spaces.'))
            key_args = {'key': f'replay_prediction_{field}'} if keyed_charts else {}
            st.altair_chart(build_prediction_chart(chart_points, step, summary['frame_count'], field, _),
                            **chart_args, **key_args)
    else:
        st.info(_('该录像没有有效状态预测。需在竞技场启用预测记录；旧录像不会自动补算。',
                  'No valid state predictions. Enable prediction recording in Arena; old replays are not retroactively evaluated.'))

    latest = latest_replay_evaluations(points, step + 1)
    latest_styles = latest_replay_evaluations(style_points, step + 1)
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
        st.caption(_(f'来源：第 {source_step} 步；' + ('当前步的预测。' if age == 0 else f'沿用此前预测，距当前 {age} 帧。'),
                     f'Source: step {source_step}; ' + ('prediction at this step.' if age == 0 else f'previous prediction, {age} frames ago.')))
        columns = st.columns(3)
        columns[0].metric(f'{side} ' + _('AI 预测胜利概率', 'AI-predicted win probability'), f"{point['win_probability']:.1%}")
        columns[1].metric(f'{side} ' + _('AI 预测平局概率', 'AI-predicted draw probability'), f"{point['draw_probability']:.1%}")
        columns[2].metric(f'{side} ' + _('预计剩余转移事件', 'Estimated remaining transitions'), f"{point['remaining_events']:.1f}")
        style_point = latest_styles[side]
        if style_point:
            style_step = style_point['frame'] - 1
            st.metric(f'{side} ' + _(f'对手构筑风格误差（第 {style_step} 步）',
                                     f'Opponent style MSE (step {style_step})'),
                      f"{style_point['opponent_style_mse']:.4g}")
        actual = replay_evaluation_actual(frames[source_step], int(side[1:]))
        if isinstance(actual, dict):
            outcome = actual.get('outcome')
            result = {1: _('胜', 'win'), 0: _('平', 'draw'), -1: _('负', 'loss')}.get(outcome, _('未知', 'unknown'))
            st.caption(_(
                f"{side} 真实终局对照（不参与预测）：{result}；从来源步到终局实际剩余 {actual.get('remaining_events', '?')} 个转移事件。",
                f"{side} actual terminal reference (not a prediction): {result}; {actual.get('remaining_events', '?')} transitions remained from the source step."))

    with st.expander(_('ℹ️ 预测覆盖与曲线空白说明', 'ℹ️ Prediction coverage and gaps')):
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
