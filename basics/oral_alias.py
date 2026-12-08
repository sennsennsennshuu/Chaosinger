"""口腔前端别名的单一公开合同；独立 ORT 配置层不依赖 Torch。

值域必须由用户显式声明，禁止从单个非负数值推断它属于 signed 或 unit。
该别名只覆盖既有 jaw_lip_aperture，不增加状态维数或改变导出图输入。
"""
MOUTH_OPENING_ALIAS_CONTRACT = {
    'alias': 'mouth_opening', 'target': 'jaw_lip_aperture',
    'default_range': 'signed', 'signed': [-1., 1.], 'unit': [0., 1.],
    'unit_requires_explicit_range': True,
    'unit_mapping': '2 * value - 1',
    'explicit_unit_example': {'range': 'unit', 'value': .4},
    'forms': ['scalar', 'frame_list', 'times_values_curve'],
    'conflict_policy': 'reject_alias_and_target_together',
}
