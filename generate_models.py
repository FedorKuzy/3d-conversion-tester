import math
import os
import numpy as np
import trimesh


def create_flange(r_max=25.0, r_min=10.0, height=12.0, n=64):
    z_bot = -height / 2
    z_top = height / 2

    ring_bot_out = []
    ring_bot_in = []
    ring_top_out = []
    ring_top_in = []

    for i in range(n):
        angle = 2 * math.pi * i / n
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        ring_bot_out.append([r_max * cos_a, r_max * sin_a, z_bot])
        ring_bot_in.append([r_min * cos_a, r_min * sin_a, z_bot])
        ring_top_out.append([r_max * cos_a, r_max * sin_a, z_top])
        ring_top_in.append([r_min * cos_a, r_min * sin_a, z_top])

    vertices = ring_bot_out + ring_bot_in + ring_top_out + ring_top_in

    faces = []
    for i in range(n):
        j = (i + 1) % n

        b_out_1, b_out_2 = i, j
        b_in_1, b_in_2 = n + i, n + j
        t_out_1, t_out_2 = 2 * n + i, 2 * n + j
        t_in_1, t_in_2 = 3 * n + i, 3 * n + j

        faces.append([b_out_1, b_out_2, t_out_2])
        faces.append([b_out_1, t_out_2, t_out_1])

        faces.append([b_in_1, t_in_2, b_in_2])
        faces.append([b_in_1, t_in_1, t_in_2])

        faces.append([t_out_1, t_out_2, t_in_2])
        faces.append([t_out_1, t_in_2, t_in_1])

        faces.append([b_out_1, b_in_2, b_out_2])
        faces.append([b_out_1, b_in_1, b_in_2])

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.fix_normals()
    return mesh


def generate_all():
    os.makedirs("models/orig", exist_ok=True)
    os.makedirs("models/valid", exist_ok=True)
    os.makedirs("models/defective", exist_ok=True)

    flange = create_flange()
    flange.export("models/orig/flange.obj")

    valid = flange.copy()
    np.random.seed(42)
    valid.vertices += np.random.normal(0, 0.0001, valid.vertices.shape)
    valid.export("models/valid/flange_valid.stl")
    valid.export("models/valid/flange_valid.ply")
    valid.export("models/valid/flange_valid.off")

    no_hole = trimesh.creation.cylinder(radius=25.0, height=12.0, sections=64)
    no_hole.export("models/defective/flange_no_hole.stl")

    micro = flange.copy()
    micro.apply_scale(0.001)
    micro.export("models/defective/flange_micro_scale.stl")

    broken = trimesh.Trimesh(vertices=flange.vertices, faces=flange.faces[:-12])
    broken.export("models/defective/flange_broken_mesh.stl")


if __name__ == "__main__":
    generate_all()
    print("Тестовые 3D-модели успешно созданы в папке models/")
