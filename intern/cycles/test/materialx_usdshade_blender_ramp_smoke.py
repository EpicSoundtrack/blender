# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Headless source smoke for the exact MaterialX top-to-bottom color ramp."""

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
            color3f inputs:base_color.connect = </Looks/SourceMaterial/Ramp.outputs:out>
            token outputs:out
        }

        def Shader "UV"
        {
            uniform token info:id = "ND_geompropvalue_vector2"
            string inputs:geomprop = "st"
            float2 outputs:out
        }

        def Shader "UVShift"
        {
            uniform token info:id = "ND_constant_vector2"
            float2 inputs:value = (0.25, 0.5)
            float2 outputs:out
        }

        def Shader "ShiftedUV"
        {
            uniform token info:id = "ND_add_vector2"
            float2 inputs:in1.connect = </Looks/SourceMaterial/UV.outputs:out>
            float2 inputs:in2.connect = </Looks/SourceMaterial/UVShift.outputs:out>
            float2 outputs:out
        }

        def Shader "Ramp"
        {
            uniform token info:id = "ND_ramptb_color3"
            color3f inputs:valuet = (0.02, 0.08, 0.8)
            color3f inputs:valueb = (0.02, 0.8, 0.08)
            float2 inputs:texcoord.connect = </Looks/SourceMaterial/ShiftedUV.outputs:out>
            color3f outputs:out
        }
    }
}
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def render_pixel(scene, path):
    if os.path.exists(path):
        os.remove(path)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    require(os.path.exists(path), "Cycles did not write the ramp smoke render")
    image = bpy.data.images.load(path, check_existing=False)
    offset = ((16 * 32) + 16) * 4
    require(tuple(image.size) == (32, 32), "Cycles did not produce the expected 32x32 render")
    require(len(image.pixels) >= offset + 3, "Ramp render has no readable center pixel")
    return image.pixels[offset : offset + 3]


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
    scene.world = bpy.data.worlds.new("MaterialXRampSourceWorld")
scene.world.color = (0.0, 0.0, 0.0)

material = bpy.data.materials.new("CanonicalMaterialXRampSource")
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

bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
sphere = bpy.context.object
sphere.data.materials.append(material)
require(len(sphere.data.uv_layers) > 0, "UV sphere has no UV layer")
sphere.data.uv_layers.active.name = "st"
bpy.ops.object.shade_smooth()
bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0), rotation=(math.pi / 2.0, 0.0, 0.0))
scene.camera = bpy.context.object
bpy.ops.object.light_add(type="POINT", location=(1.5, -2.5, 2.0))
bpy.context.object.data.energy = 1000.0

canonical = render_pixel(scene, os.path.join(tempfile.gettempdir(), "materialx_ramp_canonical.png"))
print("MATERIALX_RAMP_CANONICAL_PIXEL red=%.6f green=%.6f blue=%.6f" % tuple(canonical))
require(max(canonical[1], canonical[2]) > canonical[0] * 1.5,
        "Cycles rendered the red Blender decoy instead of the canonical MaterialX ramp")

# A refused re-assignment keeps the retained ramp entry rendering.
refused = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda="#usda 1.0\nthis is not parseable usda {",
    material_path=MATERIAL_PATH)
require(refused["ok"] is False and refused["phase"] == "parse",
        "Malformed USDA was not refused at the parse phase")
material.update_tag()
retained = render_pixel(scene, os.path.join(tempfile.gettempdir(), "materialx_ramp_retained.png"))
print("MATERIALX_RAMP_RETAINED_PIXEL red=%.6f green=%.6f blue=%.6f" % tuple(retained))
require(max(retained[1], retained[2]) > retained[0] * 1.5,
        "A refused assignment replaced the retained MaterialX ramp source")

# Clearing the source deselects MaterialX: the next sync renders the decoy.
require(_cycles.materialx_clear_source(session_uid=material.session_uid) is True,
        "Clearing the assigned source did not report removal")
material.update_tag()
cleared = render_pixel(scene, os.path.join(tempfile.gettempdir(), "materialx_ramp_cleared.png"))
print("MATERIALX_RAMP_CLEARED_PIXEL red=%.6f green=%.6f blue=%.6f" % tuple(cleared))
require(cleared[0] > max(cleared[1], cleared[2]) * 1.5,
        "Cycles did not fall back to the node tree after the ramp source was cleared")
print("MATERIALX_RAMP_SOURCE_CYCLES_SMOKE_PASS")
