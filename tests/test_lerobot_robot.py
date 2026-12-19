"""NERO 仿真扮演 LeRobot Robot 与 DatasetPlayer 的接口与插件发现测试。"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("lerobot")

from nero_sim.config import TASK_BIMANUAL_HANDOVER, TASK_PICK_PLACE_BIN
from nero_sim.config_lerobot_robot import NeroSimRobotConfig
from nero_sim.config_lerobot_teleoperator import NeroDatasetPlayerConfig
from nero_sim.lerobot_robot import NeroSimRobot
from nero_sim.lerobot_teleoperator import NeroDatasetPlayer


@pytest.mark.parametrize(
    "task_id,move_key,expected_cams,expected_dim",
    [
        (TASK_PICK_PLACE_BIN, "joint1.pos", ("top", "wrist"), 8),
        (TASK_BIMANUAL_HANDOVER, "left_joint1.pos", ("top", "wrist_left", "wrist_right"), 16),
    ],
)
def test_robot_features_before_connect_and_reset_roundtrip(
    task_id, move_key, expected_cams, expected_dim
):
    robot = NeroSimRobot(NeroSimRobotConfig(task=task_id, seed=3))
    # connect() 之前必须能拿到完整相机与关节特征，否则 lerobot-record 会丢图像列。
    obs_ft = robot.observation_features
    act_ft = robot.action_features
    assert len(act_ft) == expected_dim
    for cam in expected_cams:
        assert cam in obs_ft and obs_ft[cam] == (240, 320, 3)

    robot.connect()
    try:
        assert robot.task_description
        assert robot.last_info == {}
        start = robot.get_observation()
        target = {k: start[k] for k in act_ft}
        target[move_key] += 0.15
        for _ in range(15):
            robot.send_action(target)
        assert "is_success" in robot.last_info
        moved = robot.get_observation()[move_key]
        assert abs(moved - start[move_key]) > 0.05

        robot.reset(seed=3)
        assert robot.last_info == {}
        again = robot.get_observation()[move_key]
        assert again == pytest.approx(start[move_key], abs=1e-5)
    finally:
        robot.disconnect()


def test_dataset_player_from_npy_and_source_validation(tmp_path):
    traj = np.zeros((5, 16), dtype=np.float32)
    traj[:, 0] = np.linspace(0.0, 0.2, 5)
    npy = tmp_path / "plan.npy"
    np.save(npy, traj)

    player = NeroDatasetPlayer(
        NeroDatasetPlayerConfig(task=TASK_BIMANUAL_HANDOVER, actions_path=str(npy))
    )
    assert len(player.action_features) == 16
    player.connect()
    try:
        assert player.n_frames == 5
        a0 = player.get_action()
        a1 = player.get_action()
        assert a0["left_joint1.pos"] == pytest.approx(0.0)
        assert a1["left_joint1.pos"] == pytest.approx(0.05)
    finally:
        player.disconnect()

    bad = NeroDatasetPlayer(NeroDatasetPlayerConfig(task=TASK_PICK_PLACE_BIN))
    with pytest.raises(ValueError, match="恰好给一个"):
        bad.connect()


def test_lerobot_subclass_registration():
    from lerobot.robots import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig

    assert RobotConfig.get_choice_class("nero_sim") is NeroSimRobotConfig
    assert TeleoperatorConfig.get_choice_class("nero_dataset_player") is NeroDatasetPlayerConfig
