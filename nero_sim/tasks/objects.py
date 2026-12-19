"""程序化桌面、工作垫、方块、料盒、交接垫与陶瓷圆盘构建器（零外部 USD 依赖）。"""

from __future__ import annotations

import math

import sapien
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.utils.structs.actor import Actor
from sapien.physx import PhysxMaterial
from sapien.render import RenderMaterial

from nero_sim.config import (
    BIN_BOTTOM_THICKNESS,
    BIN_OUTER_SIZE,
    BIN_WALL_THICKNESS,
    CUBE_HALF_SIZE,
    HANDOVER_PAD_HEIGHT,
    HANDOVER_PAD_RADIUS,
    HANDOVER_XY,
    MAT_HEIGHT,
    PLATE_BASE_HEIGHT,
    PLATE_RADIUS,
    PLATE_RIM_HEIGHT,
    PLATE_RIM_SEGMENTS,
    PLATE_RIM_THICKNESS,
    TABLE_THICKNESS,
)


def _physx_material(
    static_friction: float, dynamic_friction: float, restitution: float = 0.0
) -> PhysxMaterial:
    return PhysxMaterial(
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        restitution=restitution,
    )


def _render_material(
    rgba: tuple[float, float, float, float],
    roughness: float = 0.6,
    metallic: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
) -> RenderMaterial:
    mat = RenderMaterial(base_color=list(rgba), roughness=roughness, metallic=metallic)
    if emission is not None:
        mat.emission = list(emission)
    return mat


def build_studio_backdrop(scene: ManiSkillScene) -> Actor:
    """构建纯视觉浅色影棚背景墙与地面（零碰撞体，不影响物理，避免黑色机械臂融进黑背景）。"""
    wall_mat = _render_material(
        (0.91, 0.93, 0.96, 1.0), roughness=0.95, emission=(0.14, 0.15, 0.17, 1.0)
    )
    side_mat = _render_material(
        (0.87, 0.90, 0.94, 1.0), roughness=0.95, emission=(0.11, 0.12, 0.14, 1.0)
    )
    floor_mat = _render_material(
        (0.83, 0.86, 0.90, 1.0), roughness=0.95, emission=(0.08, 0.09, 0.10, 1.0)
    )

    builder = scene.create_actor_builder()
    # 地面（z = -0.75）
    builder.add_box_visual(
        pose=sapien.Pose(p=[0.40, 0.0, -0.75]),
        half_size=[1.90, 1.90, 0.01],
        material=floor_mat,
    )
    # 机械臂后方背景墙（x = -0.55）
    builder.add_box_visual(
        pose=sapien.Pose(p=[-0.55, 0.0, 0.55]),
        half_size=[0.02, 1.90, 1.35],
        material=wall_mat,
    )
    # 左右侧墙（y = ±1.85）
    for sign in (-1.0, 1.0):
        builder.add_box_visual(
            pose=sapien.Pose(p=[0.40, sign * 1.85, 0.55]),
            half_size=[1.90, 0.02, 1.35],
            material=side_mat,
        )
    builder.initial_pose = sapien.Pose()
    return builder.build_static(name="studio_backdrop")


def build_table_and_mat(
    scene: ManiSkillScene,
    table_size: tuple[float, float, float] = (1.00, 1.35, TABLE_THICKNESS),
    mat_size: tuple[float, float, float] = (0.56, 0.92, MAT_HEIGHT),
    center_x: float = 0.40,
) -> tuple[Actor, Actor]:
    """构建浅色影棚背景、静态桌面与深灰哑光工作垫（顶面 z = MAT_HEIGHT）。"""
    build_studio_backdrop(scene)

    table_builder = scene.create_actor_builder()
    table_half = [s / 2.0 for s in table_size]
    table_builder.add_box_collision(
        half_size=table_half, material=_physx_material(1.0, 0.8, 0.0)
    )
    table_builder.add_box_visual(
        half_size=table_half,
        material=_render_material((0.76, 0.70, 0.62, 1.0), roughness=0.75),
    )
    table_builder.initial_pose = sapien.Pose(p=[center_x, 0.0, -table_size[2] / 2.0])
    table = table_builder.build_static(name="table")

    mat_builder = scene.create_actor_builder()
    mat_half = [s / 2.0 for s in mat_size]
    mat_builder.add_box_collision(
        half_size=mat_half, material=_physx_material(1.1, 0.9, 0.0)
    )
    mat_builder.add_box_visual(
        half_size=mat_half,
        material=_render_material((0.24, 0.27, 0.31, 1.0), roughness=0.88),
    )
    mat_builder.initial_pose = sapien.Pose(p=[center_x, 0.0, mat_size[2] / 2.0])
    mat = mat_builder.build_static(name="work_mat")
    return table, mat


def build_cube(
    scene: ManiSkillScene,
    name: str = "cube",
    half_size: float = CUBE_HALF_SIZE,
    color: tuple[float, float, float, float] = (0.86, 0.14, 0.14, 1.0),
    mass: float = 0.07,
    friction: float = 1.5,
) -> Actor:
    """构建高摩擦可抓动态方块。"""
    volume = (2.0 * half_size) ** 3
    density = mass / volume
    builder = scene.create_actor_builder()
    builder.add_box_collision(
        half_size=[half_size, half_size, half_size],
        material=_physx_material(friction, max(friction - 0.3, 0.5), 0.0),
        density=density,
    )
    builder.add_box_visual(
        half_size=[half_size, half_size, half_size],
        material=_render_material(color, roughness=0.45),
    )
    builder.initial_pose = sapien.Pose(p=[0.40, 0.0, MAT_HEIGHT + half_size])
    return builder.build(name=name)


def build_bin(
    scene: ManiSkillScene,
    name: str = "target_bin",
    outer_size: tuple[float, float, float] = BIN_OUTER_SIZE,
    wall_t: float = BIN_WALL_THICKNESS,
    bottom_t: float = BIN_BOTTOM_THICKNESS,
) -> Actor:
    """构建 5 块凸碰撞体拼接而成的无盖矩形料盒（kinematic，便于逐集随机摆位）。"""
    sx, sy, sz = outer_size
    wall_h = sz - bottom_t
    mat_p = _physx_material(1.0, 0.8, 0.0)
    mat_v = _render_material((0.18, 0.34, 0.58, 1.0), roughness=0.55)
    mat_floor = _render_material((0.88, 0.90, 0.94, 1.0), roughness=0.60)

    builder = scene.create_actor_builder()
    # 底板
    builder.add_box_collision(
        pose=sapien.Pose(p=[0.0, 0.0, bottom_t / 2.0]),
        half_size=[sx / 2.0, sy / 2.0, bottom_t / 2.0],
        material=mat_p,
    )
    builder.add_box_visual(
        pose=sapien.Pose(p=[0.0, 0.0, bottom_t / 2.0]),
        half_size=[sx / 2.0, sy / 2.0, bottom_t / 2.0],
        material=mat_floor,
    )
    # 前后两壁（沿 X 端）
    z_wall = bottom_t + wall_h / 2.0
    for sign in (-1.0, 1.0):
        px = sign * (sx / 2.0 - wall_t / 2.0)
        builder.add_box_collision(
            pose=sapien.Pose(p=[px, 0.0, z_wall]),
            half_size=[wall_t / 2.0, sy / 2.0, wall_h / 2.0],
            material=mat_p,
        )
        builder.add_box_visual(
            pose=sapien.Pose(p=[px, 0.0, z_wall]),
            half_size=[wall_t / 2.0, sy / 2.0, wall_h / 2.0],
            material=mat_v,
        )
    # 左右两壁（沿 Y 端）
    inner_x = sx - 2.0 * wall_t
    for sign in (-1.0, 1.0):
        py = sign * (sy / 2.0 - wall_t / 2.0)
        builder.add_box_collision(
            pose=sapien.Pose(p=[0.0, py, z_wall]),
            half_size=[inner_x / 2.0, wall_t / 2.0, wall_h / 2.0],
            material=mat_p,
        )
        builder.add_box_visual(
            pose=sapien.Pose(p=[0.0, py, z_wall]),
            half_size=[inner_x / 2.0, wall_t / 2.0, wall_h / 2.0],
            material=mat_v,
        )

    builder.initial_pose = sapien.Pose(p=[0.38, -0.14, MAT_HEIGHT])
    return builder.build_kinematic(name=name)


def build_handover_pad(scene: ManiSkillScene, name: str = "handover_pad") -> Actor:
    """构建双臂中央交接垫（黄色薄圆盘，顶面 z = MAT_HEIGHT + HANDOVER_PAD_HEIGHT）。"""
    # SAPIEN cylinder 轴默认沿 X，绕 Y 转 90° 使轴沿 Z。
    q_x_to_z = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
    pose = sapien.Pose(p=[0.0, 0.0, 0.0], q=q_x_to_z)
    builder = scene.create_actor_builder()
    builder.add_cylinder_collision(
        pose=pose,
        radius=HANDOVER_PAD_RADIUS,
        half_length=HANDOVER_PAD_HEIGHT / 2.0,
        material=_physx_material(1.3, 1.0, 0.0),
    )
    builder.add_cylinder_visual(
        pose=pose,
        radius=HANDOVER_PAD_RADIUS,
        half_length=HANDOVER_PAD_HEIGHT / 2.0,
        material=_render_material((0.86, 0.66, 0.18, 1.0), roughness=0.60),
    )
    builder.initial_pose = sapien.Pose(
        p=[HANDOVER_XY[0], HANDOVER_XY[1], MAT_HEIGHT + HANDOVER_PAD_HEIGHT / 2.0]
    )
    return builder.build_static(name=name)


def build_ceramic_plate(scene: ManiSkillScene, name: str = "ceramic_plate") -> Actor:
    """构建白底钴蓝沿的 18 段凹沿陶瓷圆盘（kinematic 复合凸碰撞体）。"""
    q_x_to_z = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
    mat_p = _physx_material(1.1, 0.9, 0.0)
    white_v = _render_material((0.94, 0.94, 0.96, 1.0), roughness=0.25)
    blue_v = _render_material((0.14, 0.32, 0.68, 1.0), roughness=0.30)
    ring_v = _render_material((0.28, 0.48, 0.82, 1.0), roughness=0.35)

    builder = scene.create_actor_builder()
    # 1. 圆盘底面
    base_pose = sapien.Pose(p=[0.0, 0.0, PLATE_BASE_HEIGHT / 2.0], q=q_x_to_z)
    builder.add_cylinder_collision(
        pose=base_pose,
        radius=PLATE_RADIUS,
        half_length=PLATE_BASE_HEIGHT / 2.0,
        material=mat_p,
    )
    builder.add_cylinder_visual(
        pose=base_pose,
        radius=PLATE_RADIUS,
        half_length=PLATE_BASE_HEIGHT / 2.0,
        material=white_v,
    )
    # 2. 内装饰环（仅视觉）
    builder.add_cylinder_visual(
        pose=sapien.Pose(p=[0.0, 0.0, PLATE_BASE_HEIGHT + 0.0003], q=q_x_to_z),
        radius=0.056,
        half_length=0.0003,
        material=ring_v,
    )
    builder.add_cylinder_visual(
        pose=sapien.Pose(p=[0.0, 0.0, PLATE_BASE_HEIGHT + 0.0005], q=q_x_to_z),
        radius=0.050,
        half_length=0.0004,
        material=white_v,
    )
    # 3. 18 段抬升盘沿（凸盒碰撞）
    r_mid = PLATE_RADIUS - PLATE_RIM_THICKNESS / 2.0
    seg_len = 2.0 * r_mid * math.tan(math.pi / PLATE_RIM_SEGMENTS) * 1.08
    for i in range(PLATE_RIM_SEGMENTS):
        ang = 2.0 * math.pi * i / PLATE_RIM_SEGMENTS
        cx = r_mid * math.cos(ang)
        cy = r_mid * math.sin(ang)
        q_z = [math.cos(ang / 2.0), 0.0, 0.0, math.sin(ang / 2.0)]
        rim_pose = sapien.Pose(p=[cx, cy, PLATE_RIM_HEIGHT / 2.0], q=q_z)
        half = [PLATE_RIM_THICKNESS / 2.0, seg_len / 2.0, PLATE_RIM_HEIGHT / 2.0]
        builder.add_box_collision(pose=rim_pose, half_size=half, material=mat_p)
        builder.add_box_visual(pose=rim_pose, half_size=half, material=blue_v)

    builder.initial_pose = sapien.Pose(p=[0.40, -0.25, MAT_HEIGHT])
    return builder.build_kinematic(name=name)


def build_goal_sphere(
    scene: ManiSkillScene, name: str = "goal_site", radius: float = 0.025
) -> Actor:
    """构建无碰撞半透明绿色目标球（供 PickCube 显示目标点）。"""
    builder = scene.create_actor_builder()
    builder.add_sphere_visual(
        radius=radius,
        material=_render_material((0.12, 0.82, 0.25, 0.7), roughness=0.4),
    )
    builder.initial_pose = sapien.Pose(p=[0.40, 0.0, 0.18])
    return builder.build_kinematic(name=name)

