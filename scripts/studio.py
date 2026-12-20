"""Path trace the actual cut mesh in Blender. Run via blender -b --python ... -- ..."""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def solid(hexcode):
    c = np.array(list(bytes.fromhex(hexcode))) / 255.0
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


def material(name, color, rough=0.52, image=None, grain=0.0, side=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    links = m.node_tree.links
    bs = nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = solid(color)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = 0.235
    coords = nodes.new("ShaderNodeTexCoord")
    if image is not None:
        im = nodes.new("ShaderNodeTexImage")
        im.image = image
        im.extension = "EXTEND"
        links.new(coords.outputs["UV"], im.inputs["Vector"])
        links.new(im.outputs["Color"], bs.inputs["Base Color"])
    if grain:
        vec = nodes.new("ShaderNodeVectorMath")
        vec.operation = "MULTIPLY"
        vec.inputs[1].default_value = (105.0, 260.0, 1400.0) if side else (49.0, 680.0, 2.0)
        links.new(coords.outputs["Object"], vec.inputs[0])
        wave = nodes.new("ShaderNodeTexNoise")
        wave.inputs["Scale"].default_value = 1.0
        wave.inputs["Detail"].default_value = 3.0
        wave.inputs["Roughness"].default_value = 0.6
        wave.inputs["Distortion"].default_value = 0.48
        links.new(vec.outputs[0], wave.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        c = ramp.color_ramp
        c.elements[0].position = 0.24
        c.elements[0].color = (0.42, 0.34, 0.29, 1.0)
        c.elements[1].position = 0.8
        c.elements[1].color = (1.34, 1.27, 1.16, 1.0)
        links.new(wave.outputs[0], ramp.inputs[0])
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = grain
        if image is not None:
            links.new(im.outputs["Color"], mix.inputs[1])
        else:
            mix.inputs[1].default_value = solid(color)
        links.new(ramp.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], bs.inputs["Base Color"])
        bb = nodes.new("ShaderNodeBump")
        bb.inputs["Strength"].default_value = 0.18
        bb.inputs["Distance"].default_value = 0.000064
        links.new(wave.outputs[0], bb.inputs["Height"])
        links.new(bb.outputs[0], bs.inputs["Normal"])
    return m


sys.path.insert(0, str(Path(__file__).parent))
from composition import layout


def render(opts):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    if opts.gpu:
        devices = bpy.context.preferences.addons["cycles"].preferences
        devices.compute_device_type = "CUDA"
        devices.refresh_devices()
        for d in devices.devices:
            d.use = d.type == "CUDA"
        if not any(d.use for d in devices.devices):
            raise RuntimeError("No CUDA backend available")
        print([d.name for d in devices.devices if d.use])
        s.cycles.device = "GPU"
    s.cycles.samples = opts.samples
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = 0.035
    s.cycles.use_denoising = True
    if hasattr(s.cycles, "use_auto_tile"):
        s.cycles.use_auto_tile = True
        s.cycles.tile_size = 512
    if hasattr(s.cycles, "denoising_use_gpu"):
        s.cycles.denoising_use_gpu = False
    s.cycles.max_bounces = 4
    s.cycles.diffuse_bounces = 2
    s.cycles.glossy_bounces = 2
    s.render.resolution_percentage = 100
    s.render.resolution_x = opts.width
    s.render.resolution_y = int(opts.width / opts.aspect)
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.film_transparent = False
    s.render.filepath = str(opts.output.resolve())
    s.view_settings.view_transform = "Khronos PBR Neutral"
    s.view_settings.exposure = -1.26
    s.world = bpy.data.worlds.new("Cyclorama")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (0.85, 0.88, 1.0, 1.0)
    s.world.node_tree.nodes["Background"].inputs[1].default_value = 0.42

    z = np.load(opts.board.with_name(opts.board.name + "-scene.npz"), allow_pickle=False)
    v, tri, uv, m, ids, g, centers, pins = (
        z[k].copy() for k in ("v", "tri", "uv", "m", "ids", "g", "centers", "pins")
    )
    include, angle, azi, target, span, focus = layout(opts.shot, v, ids, g, centers, pins)
    keep = include[tri[:, 0]]
    tri = tri[keep]
    m = m[keep]
    uvloops = uv[tri.ravel()].ravel()
    remap = np.flatnonzero(include)
    index = np.full(len(v), -1, dtype="i")
    index[remap] = np.arange(len(remap))
    tri = index[tri]
    v = v[include] * 0.001
    model = bpy.data.meshes.new("Shared lines")
    model.vertices.add(len(v))
    model.vertices.foreach_set("co", v.ravel())
    model.loops.add(3 * len(tri))
    model.loops.foreach_set("vertex_index", tri.ravel())
    model.polygons.add(len(tri))
    model.polygons.foreach_set("loop_start", np.arange(0, 3 * len(tri), 3, dtype="i"))
    model.update(calc_edges=True)
    layer = model.uv_layers.new(name="Surface")
    layer.uv.foreach_set("vector", uvloops)
    obj = bpy.data.objects.new("Pieces", model)
    s.collection.objects.link(obj)
    image = bpy.data.images.load(str(opts.board.with_name(opts.board.name + "-ink.png").resolve()))
    model.materials.append(material("Pigment", "26345a", 0.58, image, 0.34))
    model.materials.append(material("End grain", "5a311e", 0.58, grain=0.94, side=True))
    model.materials.append(material("Singe", "502718", 0.48, grain=0.6, side=True))
    model.materials.append(material("Birch", "f6cf93", 0.48, grain=0.83))
    model.materials.append(material("Ash", "fee4a7", 0.51, grain=0.73))
    model.polygons.foreach_set("material_index", m)
    model.update()
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0.0, 0.0, -0.00001))
    plane = bpy.context.object
    card = "302d31" if opts.black else "dbd9d4"
    plane.data.materials.append(material("Table", card, 0.89))
    tar = Vector(target) * 0.001

    def light(label, power, delta, size, col):
        lamp = bpy.data.lights.new(label, type="AREA")
        lamp.shape = "DISK"
        lamp.energy = power
        lamp.size = size
        lamp.color = col
        obj = bpy.data.objects.new(label, lamp)
        s.collection.objects.link(obj)
        obj.location = tar + Vector(delta)
        obj.rotation_euler = (tar - obj.location).to_track_quat("-Z", "Y").to_euler()

    light("Window", 24, (-0.63, 0.59, 0.49), 0.32, (1.0, 0.959, 0.86))
    light("Bounce", 8, (0.45, -0.4, 0.74), 0.85, (0.83, 0.89, 1.0))
    camera = bpy.data.cameras.new("Camera")
    c = bpy.data.objects.new("Camera", camera)
    s.collection.objects.link(c)
    s.camera = c
    camera.lens = 135 if not focus else 98
    camera.clip_start = 0.01
    camera.clip_end = 25
    distance = span * 0.001 * camera.lens / 36.0
    r = math.radians(angle)
    t = math.radians(azi)
    c.location = (
        tar
        + Vector((math.sin(t) * math.sin(r), -math.cos(t) * math.sin(r), math.cos(r))) * distance
    )
    c.rotation_euler = (tar - c.location).to_track_quat("-Z", "Y").to_euler()
    if focus:
        camera.dof.use_dof = True
        camera.dof.focus_distance = distance
        camera.dof.aperture_fstop = 19.0
        camera.dof.aperture_blades = 9
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("board", type=Path)
    p.add_argument("shot")
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--aspect", type=float, default=1.2)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--black", action="store_true")
    p.add_argument("--gpu", action="store_true")
    render(p.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
