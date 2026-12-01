# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Headless Blender smoke for canonical USDShade MaterialX sources in Cycles.

The Blender node tree is deliberately red. The canonical USDA document assigned
through the SourceRegistry is green, so the rendered center pixel proves which
material source Cycles used. The USDA also carries a roughness multiply covered
by the C++ graph assertions.
"""

import bpy
import math
import os
import tempfile

import _cycles


MATERIAL_PATH = "/Looks/SourceMaterial"
SOURCE_USDA = """#usda 1.0

def Scope "Looks"
{
    def Material "SourceMaterial"
    {
        token outputs:mtlx:surface.connect = </Looks/SourceMaterial/OpenPBR.outputs:out>

        def Shader "OpenPBR"
        {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            color3f inputs:base_color.connect = </Looks/SourceMaterial/BaseColor.outputs:out>
            float inputs:specular_roughness.connect = </Looks/SourceMaterial/RoughnessMultiply.outputs:out>
            token outputs:out
        }

        def Shader "BaseColor"
        {
            uniform token info:id = "ND_constant_color3"
            color3f inputs:value = (0.02, 0.8, 0.08)
            color3f outputs:out
        }

        def Shader "RoughnessMultiply"
        {
            uniform token info:id = "ND_multiply_float"
            float inputs:in1.connect = </Looks/SourceMaterial/RoughnessFirst.outputs:out>
            float inputs:in2.connect = </Looks/SourceMaterial/RoughnessSecond.outputs:out>
            float outputs:out
        }

        def Shader "RoughnessFirst"
        {
            uniform token info:id = "ND_constant_float"
            float inputs:value = 0.8
            float outputs:out
        }

        def Shader "RoughnessSecond"
        {
            uniform token info:id = "ND_constant_float"
            float inputs:value = 0.9
            float outputs:out
        }
    }
}
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 16
scene.render.resolution_x = 32
scene.render.resolution_y = 32
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"
if scene.world is None:
    scene.world = bpy.data.worlds.new("MaterialXSourceWorld")
scene.world.color = (0.0, 0.0, 0.0)

render_path = os.path.join(tempfile.gettempdir(), "materialx_source_cycles_smoke.png")
if os.path.exists(render_path):
    os.remove(render_path)
scene.render.filepath = render_path

material = bpy.data.materials.new("CanonicalMaterialXSource")
material.use_nodes = True
nodes = material.node_tree.nodes
nodes.clear()
output = nodes.new("ShaderNodeOutputMaterial")
decoy = nodes.new("ShaderNodeEmission")
decoy.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
decoy.inputs["Strength"].default_value = 5.0
material.node_tree.links.new(decoy.outputs["Emission"], output.inputs["Surface"])

assigned = _cycles.materialx_assign_source(
    session_uid=material.session_uid, usda=SOURCE_USDA, material_path=MATERIAL_PATH)
require(assigned["ok"] is True,
        "SourceRegistry assignment was refused: " + assigned["error"])
require(assigned["phase"] == "assigned",
        "SourceRegistry assignment reported an unexpected phase: " + assigned["phase"])

bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
sphere = bpy.context.object
sphere.data.materials.append(material)
bpy.ops.object.shade_smooth()

bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0), rotation=(math.pi / 2.0, 0.0, 0.0))
scene.camera = bpy.context.object
bpy.ops.object.light_add(type="POINT", location=(1.5, -2.5, 2.0))
bpy.context.object.data.energy = 1000.0

bpy.ops.render.render(write_still=True)
require(os.path.exists(render_path), "Cycles did not write the source smoke render")

result = bpy.data.images.load(render_path, check_existing=False)
pixel_offset = ((16 * 32) + 16) * 4
require(tuple(result.size) == (32, 32), "Cycles did not produce the expected 32x32 render")
require(len(result.pixels) >= pixel_offset + 3, "Cycles render has no readable center pixel")
red, green, blue = result.pixels[pixel_offset : pixel_offset + 3]
print(
    "MATERIALX_CANONICAL_SOURCE_PIXEL "
    f"red={red:.6f} green={green:.6f} blue={blue:.6f}"
)
require(green > 0.02, "Canonical MaterialX source produced no visible green response")
require(
    green > red * 1.5 and green > blue * 1.5,
    "Cycles rendered the red Blender decoy instead of the canonical MaterialX source",
)

# A malformed document is refused at assignment time (phase "parse") and the
# registry keeps the last good assignment, so the render stays green.
refused_parse = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda="#usda 1.0\nthis is not parseable usda {",
    material_path=MATERIAL_PATH)
require(refused_parse["ok"] is False and refused_parse["phase"] == "parse",
        "Malformed USDA was not refused at the parse phase")

# A document without the named material is refused while the document is
# still being resolved (phase "parse"); an unreadable material graph is
# refused at the read phase.
refused_missing = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda=SOURCE_USDA,
    material_path="/Looks/NoSuchMaterial")
require(refused_missing["ok"] is False and refused_missing["phase"] == "parse",
        "A missing material prim was not refused at assignment")
UNREADABLE_USDA = """#usda 1.0

def Scope "Looks"
{
    def Material "SourceMaterial"
    {
        token outputs:mtlx:surface.connect = </Looks/SourceMaterial/Surface.outputs:out>

        def Shader "Surface"
        {
            uniform token info:id = "ND_not_a_real_nodedef"
            token outputs:out
        }
    }
}
"""
refused_read = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda=UNREADABLE_USDA,
    material_path=MATERIAL_PATH)
require(refused_read["ok"] is False and refused_read["phase"] == "read",
        "An unreadable material graph was not refused at the read phase")

material.update_tag()
retained_path = os.path.join(
    tempfile.gettempdir(), "materialx_source_cycles_retained_smoke.png"
)
if os.path.exists(retained_path):
    os.remove(retained_path)
scene.render.filepath = retained_path
bpy.ops.render.render(write_still=True)
retained = bpy.data.images.load(retained_path, check_existing=False)
retained_red, retained_green, retained_blue = retained.pixels[pixel_offset : pixel_offset + 3]
print(
    "MATERIALX_RETAINED_SOURCE_PIXEL "
    f"red={retained_red:.6f} green={retained_green:.6f} blue={retained_blue:.6f}"
)
require(
    retained_green > retained_red * 1.5 and retained_green > retained_blue * 1.5,
    "A refused assignment replaced the retained MaterialX source",
)

# Clearing the source deselects MaterialX: the next sync falls through to the
# red decoy node tree.
require(_cycles.materialx_clear_source(session_uid=material.session_uid) is True,
        "Clearing the assigned source did not report removal")
require(_cycles.materialx_clear_source(session_uid=material.session_uid) is False,
        "A repeated clear did not report absence")
material.update_tag()
cleared_path = os.path.join(
    tempfile.gettempdir(), "materialx_source_cycles_cleared_smoke.png"
)
if os.path.exists(cleared_path):
    os.remove(cleared_path)
scene.render.filepath = cleared_path
bpy.ops.render.render(write_still=True)
cleared = bpy.data.images.load(cleared_path, check_existing=False)
cleared_red, cleared_green, cleared_blue = cleared.pixels[pixel_offset : pixel_offset + 3]
print(
    "MATERIALX_CLEARED_SOURCE_PIXEL "
    f"red={cleared_red:.6f} green={cleared_green:.6f} blue={cleared_blue:.6f}"
)
require(
    cleared_red > cleared_green * 1.5 and cleared_red > cleared_blue * 1.5,
    "Cycles did not fall back to the node tree after the source was cleared",
)
print("MATERIALX_CANONICAL_SOURCE_CYCLES_SMOKE_PASS")
