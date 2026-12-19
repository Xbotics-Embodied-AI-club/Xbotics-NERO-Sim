# 开发自检工具

| 脚本 | 用途 |
| --- | --- |
| `prune_urdf_meshes.py` | 从上游 NERO 描述目录裁剪仅被引用的 12 组 visual(.dae) 与 collision(.stl) 到 `nero_sim/robots/assets/` |
| `verify_ik_and_grasp.py` | 在 GPU worker 上实跑单臂「抓取入盒」与双臂「跨区接力放盘」脚本专家，验收抓取成功率并导出三视角关键帧预览图 |
