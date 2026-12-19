"""共享的 ManiSkill3 批量环境构造核。

`lerobot_env.NeroSimEnv`（LeRobot 单环境评测口）与 `wrappers.state_rl_env` /
`wrappers.visual_rl_env`（RL 批量训练口）统一通过本函数调用 `gym.make`，
保证所有入口拿到的是同一份底层任务与机器人定义。
"""

from __future__ import annotations

import gymnasium as gym


def _make_maniskill(
    task: str,
    num_envs: int,
    obs_mode: str,
    sensor_width: int | None,
    sensor_height: int | None,
    render_mode: str,
    domain_randomization: bool = False,
    control_mode: str | None = None,
    max_episode_steps: int | None = None,
    sim_backend: str = "gpu",
    sim_config: dict | None = None,
):
    """构造原始（未包装）的 ManiSkill3 环境，首维恒为 `num_envs`。

    `sim_backend` 在单环境评测/录制路径默认 `"physx_cpu"`（避开 GPU PhysX 单环境
    kernel 启动开销导致跑不到 30 Hz）；批量 RL/并行采样路径走 `"gpu"`。
    """
    kwargs: dict = {}
    if control_mode is not None:
        kwargs["control_mode"] = control_mode
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    if (sensor_width is None) != (sensor_height is None):
        raise ValueError(
            "sensor_width 与 sensor_height 必须同时给或同时不给，"
            "单边覆盖会改变相机宽高比并破坏水平视场。"
        )
    if sensor_width is not None:
        kwargs["sensor_configs"] = {"width": sensor_width, "height": sensor_height}
    if sim_config is not None:
        kwargs["sim_config"] = sim_config

    return gym.make(
        task,
        num_envs=num_envs,
        obs_mode=obs_mode,
        sim_backend=sim_backend,
        render_mode=render_mode,
        domain_randomization=domain_randomization,
        **kwargs,
    )
