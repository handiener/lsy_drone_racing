# CF2 residual dataset

已盘点 175 条去重记录，保留 121 条原始 CF2 飞行，
导出 153 段不连续性已分开的序列。损失有效数据共 1080.36 秒。
覆盖 2026-11-24、12-01、12-03、12-07；按 CF2 身份筛选，不区分 MLP/LSTM policy。
28 条原始飞行含多段，包含触底/碰框后恢复的飞行。损失样本中仍保留 48 个高度低于 10 cm 的采样点。

## 查看检查结果

用浏览器打开同目录 `review.html`，有八页逐条总览和重点多传感器图。
`manifest.json` 逐条记录来源、原始日志 Git blob、入选/排除原因、接触证据、局部屏蔽区间、
时钟拟合、传感器一致性、片段边界、文件 SHA-256 和数据划分。
`visual_review.json` 记录 agent 实际查看过的八页总览和 11 个重点图；它不是人工用户签字。
复核图保存在同目录的 `review/`，随 dataset 一同上传；原始日志仍保留在 `../runs/`。

## 筛选原则与实际复核

- 低高度、靠近 gate、失败 rollout、较大的 sim-to-real 偏差本身都不是删除条件。
- 用 IMU 冲击与 Vicon 运动变化联合定位接触；接触附近局部屏蔽，并给平滑窗口留边界。
- 反弹后有干净自由飞行就另存一段，LSTM memory 重置，再有 200 ms 的上下文预热。
- `085908` 约 7.47 s 触底，9.45g 冲击与竖直速度反转；保留 7.70–17.02 s 的恢复。
- `094336` 约 14.73 s 触底后恢复，同样保留后续。
- `105731` 低至约 6.1 cm 的掠过没有足够接触证据，继续保留；高度只是绝对 Vicon z，不是机体底面净空。
- `101348` 触地后电机停止、姿态倒置、位置静止的尾段排除。
- `110018` 约 6.2 s 后持续冲击/贴地翻滚，以及 `111357` 撞框后卡住/受支撑的尾段，
  经过重点图复核后有明确记录的局部人工判断区间，不让自由飞行模型拟合这些外力。
- `090424` 虽然完成飞行，但存在单帧 Vicon 姿态跳变，不能等同于真实物理翻转。
  本次按用户偏好整体排除有未解释姿态跳变的 flight，其他可靠低空 failure 不受牵连。

没有录像或接触传感器，软接触仍可能有歧义；不把自动检测或平滑参考 state 宣称为完美真值。
模糊的低空掠过保留，所有原始日志未改动，可重做筛选。

## 时间与 state

Host 与 onboard 时钟按低延迟包络拟合 offset 和 drift，不能只减一个固定时间差。
Host 的 `transition.next_obs` 是发指令后立即采样的，不作为 20 ms target；使用下一控制周期和
统一时间轴上的观测。相对 gyro/Vicon lag 另外估计。5 点局部多项式与 SO(3) 平滑都只在清理后的
片段内部做，避免跨撞击混合。速度由 Vicon 导数得到，角速度来自对齐、平滑后的 gyro。
绝对 Vicon 延迟以及飞机实际收到/执行指令的时刻没有被辨识。当前按**主机记录的 command
发送时刻直接施加给 Crazyflow**，不额外加发送后延迟，也不按 MLP/LSTM 类型统一加固定延迟。
各 flight 日志原本的 observation→action→发送时间顺序保留；未知的下游响应差异由带历史的 residual 学习。
此前额外假设的 2 ms 及推导出的 wrapper 4 ms 默认值已撤销。2 ms 的物理积分步长仍保留，
它只决定数值计算的时间分辨率，不代表人为添加的通信延迟。wrapper command queue 默认值为 0 ms。
训练侧不优化 policy observation/filtering；以后加入显式延迟时需要重新验证，避免重复补偿。

只用训练集比较角速度输入通道得到相对 rate age 12 ms、低通时间常数 75 ms，
这仅作为诊断保存，不参与 residual 拟合，也不自动启用到 PPO wrapper；当前 IO 默认值全部为 0。
validation MSE 从 2.830 降至
0.087 rad²/s²。
这只支持两个测量通道之间的近似，不是绝对物理传感器模型。Pose age 暂为 0（未知，没有额外猜测）。后续 IO 实验需要显式配置，residual 权重不携带自动启用的 policy IO 设置。

## 序列字段

| 字段 | 说明 |
| --- | --- |
| time | 从本条原始 flight 首个 host observation 起的秒，50 Hz |
| pos / quat / vel | 世界坐标米、XYZW unit quaternion、世界速度 m/s |
| ang_vel | 对齐并平滑的 body gyro，rad/s |
| command | 本次控制周期请求的 roll/pitch/yaw rad + 总 thrust N |
| effective_command | 统一网格时刻按主机发送记录得到的指令；不声称是真机执行回执 |
| command_substeps | 每个 20 ms transition 内 10 个 2 ms 子步的主机发送时间顺序/ZOH 指令（不额外加延迟） |
| command_event_time / command_event | 片段内原始 command send 时间与指令 |
| loss_mask | 监督目标可用掩码，context warm-up 不计算 loss |
| acceleration / angular_acceleration | 平滑导数，仅供诊断，不直接当 noisy residual label |
| imu_specific_force | 对齐平滑后的 accelerometer specific force，m/s²，包含静止时约 1g |
| vbat / motor_pwm | 电池 V 和原始 motor PWM，保留审计/后续分析使用 |
| estimator_ang_vel | policy 实际收到的角速度通道，用于单独校准 observation 模型 |
| metadata_json | 来源、语义、对齐信息；不需要 pickle |

Yaw 是绝对角度，录制代码里 `yaw_rate_deg_s` 的名称不准确：firmware `stabModeYaw=1`。
训练输入是 body v、body omega、R、command、height 共 20 维；不输入 x/y、gate 或 phase。

## 数据划分与使用

Train 122 段 / validation 16 段 /
test 15 段。同一个原始 flight 的所有 recovery 段固定在同一个 split，
防止按窗口切分造成信息泄漏。归一化只用训练集。检查命令不训练：

```bash
pixi run -e gpu python -m lsy_drone_racing.control.rl_race.env_wrapper.sim_to_real_wrapper.train inspect
```

训练框架与将来的 `fit` 命令见
`../lsy_drone_racing/control/rl_race/env_wrapper/sim_to_real_wrapper/README.md`。
当前没有训练网络、没有 PPO 训练、没有真实 residual weights。

## 处理记录

本次一次性数据处理工具已按用户要求移除。对齐、平滑、接触判断和人工区间的参数及证据
保留在 `manifest.json` 与 `visual_review.json`。训练和加载数据所需的模块仍在新版 wrapper 内。

## Command 时序修订

`host_command_response_v2` 仅重新计算 command schedule 与对应文件哈希。实测 state、原始
command/发送时间戳、接触判断、loss mask、序列边界和 train/validation/test 划分均保持一致。
`manifest.json` 中的 `timing_revision` 记录旧 manifest 哈希和修订范围。

## 训练窗口与数据本身分离

当前训练功能默认每步使用实测 state 更新 LSTM 历史；可配置固定、递增或递减的预测窗口。
预测分支从真实历史 context 复制初始 memory，分支预测不会写回 context。窗口调度只改变
训练计算，不改这里的实测 state、command、mask 或数据划分。详见新版 wrapper README。
