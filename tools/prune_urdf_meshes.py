"""从上游 NERO URDF 目录裁剪仅被引用的 visual(.dae) 与 collision(.stl) 网格。

用法：
    python tools/prune_urdf_meshes.py \
        --src /mnt/nas_datasets/.../agx_arm_urdf/nero/urdf/nero_gripper.urdf
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_DST_ASSETS = Path(__file__).resolve().parents[1] / "nero_sim" / "robots" / "assets"


def prune_urdf(src_urdf: Path, dst_assets: Path) -> tuple[int, int]:
    """复制 URDF 及其直接引用的网格到包内 assets/，把网格路径改为相对本目录。

    Args:
        src_urdf: 上游 nero_gripper.urdf 路径。
        dst_assets: 目标 assets 目录，内部生成 nero_gripper.urdf 与 meshes/{dae,stl}/。

    Returns:
        `(visual_count, collision_count)` 复制的文件数。
    """
    src_urdf = src_urdf.resolve()
    if not src_urdf.is_file():
        raise FileNotFoundError(f"找不到源 URDF：{src_urdf}")

    dae_dir = dst_assets / "meshes" / "dae"
    stl_dir = dst_assets / "meshes" / "stl"
    dae_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(src_urdf)
    root = tree.getroot()
    dae_seen: set[str] = set()
    stl_seen: set[str] = set()

    for mesh in root.iter("mesh"):
        raw = mesh.get("filename")
        if not raw:
            continue
        src_mesh = (src_urdf.parent / raw).resolve()
        if not src_mesh.is_file():
            raise FileNotFoundError(f"URDF 引用的网格不存在：{src_mesh}")

        suffix = src_mesh.suffix.lower()
        if suffix == ".dae":
            dst_mesh = dae_dir / src_mesh.name
            mesh.set("filename", f"meshes/dae/{src_mesh.name}")
            dae_seen.add(src_mesh.name)
        elif suffix == ".stl":
            dst_mesh = stl_dir / src_mesh.name
            mesh.set("filename", f"meshes/stl/{src_mesh.name}")
            stl_seen.add(src_mesh.name)
        else:
            raise ValueError(f"不支持的网格扩展名：{src_mesh}")
        shutil.copy2(src_mesh, dst_mesh)

    dst_urdf = dst_assets / "nero_gripper.urdf"
    tree.write(dst_urdf, encoding="utf-8", xml_declaration=True)
    return len(dae_seen), len(stl_seen)


def main() -> None:
    parser = argparse.ArgumentParser(description="裁剪 NERO URDF 资产到 nero_sim/robots/assets/")
    parser.add_argument("--src", type=Path, required=True, help="上游 nero_gripper.urdf 路径")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST_ASSETS, help="目标 assets 目录")
    args = parser.parse_args()
    n_dae, n_stl = prune_urdf(args.src, args.dst)
    print(f"已裁剪 NERO 资产到 {args.dst}：{n_dae} 个 visual(.dae) + {n_stl} 个 collision(.stl)")


if __name__ == "__main__":
    main()
