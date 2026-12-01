# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Headless end-to-end texture smoke for canonical USDShade MaterialX sources.

This deliberately uses a red Blender node graph as a decoy.  The render must
instead be dominated by the green image reached through the SourceRegistry
assigned USDShade document and its typed vector2/UV image path.
"""

import bpy
import math
import os
import tempfile

import _cycles


MATERIAL_PATH = "/Looks/SourceMaterial"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_green_texture(path):
    if os.path.exists(path):
        os.remove(path)

    image = bpy.data.images.new("USDShadeTextureSmokeGreen", width=1, height=1, alpha=False)
    image.pixels.foreach_set((0.02, 0.8, 0.08, 1.0))
    image.filepath_raw = path
    image.file_format = 'PNG'
    image.save()
    require(os.path.exists(path), "Could not create texture fixture for the USDShade smoke test")


def source_usda(texture_path):
    # USDA asset paths use forward slashes even when the test runs on Windows.
    asset_path = texture_path.replace("\\", "/")
    return f'''#usda 1.0

def Scope "Looks"
{{
    def Material "SourceMaterial"
    {{
        token outputs:mtlx:surface.connect = </Looks/SourceMaterial/OpenPBR.outputs:out>

        def Shader "OpenPBR"
        {{
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            color3f inputs:base_color.connect = </Looks/SourceMaterial/BaseColorImage.outputs:out>
            float inputs:base_metalness = 0
            float inputs:specular_roughness = 1
            token outputs:out
        }}

        def Shader "BaseColorImage"
        {{
            uniform token info:id = "ND_image_color3"
            asset inputs:file = @{asset_path}@
            float2 inputs:texcoord.connect = </Looks/SourceMaterial/UVMultiply.outputs:out>
            color3f outputs:out
        }}

        def Shader "UV"
        {{
            uniform token info:id = "ND_geompropvalue_vector2"
            string inputs:geomprop = "st"
            float2 outputs:out
        }}

        def Shader "UVScale"
        {{
            uniform token info:id = "ND_constant_vector2"
            float2 inputs:value = (1, 1)
            float2 outputs:out
        }}

        def Shader "UVMultiply"
        {{
            uniform token info:id = "ND_multiply_vector2"
            float2 inputs:in1.connect = </Looks/SourceMaterial/UV.outputs:out>
            float2 inputs:in2.connect = </Looks/SourceMaterial/UVScale.outputs:out>
            float2 outputs:out
        }}
    }}
}}
'''


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.render.resolution_x = 32
scene.render.resolution_y = 32
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.look = 'None'
scene.view_settings.view_transform = 'Standard'
if scene.world is None:
    scene.world = bpy.data.worlds.new("USDShadeTextureSmokeWorld")
scene.world.color = (0.0, 0.0, 0.0)

texture_path = os.path.join(tempfile.gettempdir(), "materialx_usdshade_texture_smoke.png")
render_path = os.path.join(tempfile.gettempdir(), "materialx_usdshade_texture_render.png")
write_green_texture(texture_path)
if os.path.exists(render_path):
    os.remove(render_path)
scene.render.filepath = render_path

source_usda_text = source_usda(texture_path)

material = bpy.data.materials.new("USDShadeTextureSourceMaterial")
material.use_nodes = True
nodes = material.node_tree.nodes
nodes.clear()
output = nodes.new("ShaderNodeOutputMaterial")
decoy = nodes.new("ShaderNodeEmission")
decoy.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
decoy.inputs["Strength"].default_value = 5.0
material.node_tree.links.new(decoy.outputs["Emission"], output.inputs["Surface"])

assigned = _cycles.materialx_assign_source(
    session_uid=material.session_uid, usda=source_usda_text, material_path=MATERIAL_PATH)
require(assigned["ok"] is True,
        "SourceRegistry assignment was refused: " + assigned["error"])

bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0)
sphere = bpy.context.object
sphere.data.materials.append(material)
require(len(sphere.data.uv_layers) > 0, "UV sphere has no UV layer")
sphere.data.uv_layers.active.name = "st"

bpy.ops.object.camera_add(location=(0.0, -3.0, 0.0), rotation=(math.pi / 2.0, 0.0, 0.0))
scene.camera = bpy.context.object
bpy.ops.object.light_add(type='POINT', location=(0.0, -3.0, 0.0))
bpy.context.object.data.energy = 800.0

bpy.ops.render.render(write_still=True)
require(os.path.exists(render_path), "Cycles did not write the texture smoke-test render")
result = bpy.data.images.load(render_path, check_existing=False)
pixel_offset = ((16 * 32) + 16) * 4
print(f"MATERIALX_USDSHADE_TEXTURE_RENDER_RESULT size={tuple(result.size)} pixels={len(result.pixels)}")
require(tuple(result.size) == (32, 32), "Cycles did not produce the expected 32x32 texture render")
require(len(result.pixels) >= pixel_offset + 3, "Texture render result has no readable pixel buffer")
red, green, blue = result.pixels[pixel_offset : pixel_offset + 3]
print(f"MATERIALX_USDSHADE_TEXTURE_PIXEL red={red:.6f} green={green:.6f} blue={blue:.6f}")
require(green > 0.05, "USDShade texture did not produce visible green base color")
require(green > red * 1.3 and green > blue * 1.3,
        "Cycles did not render the assigned USDShade image instead of the red Blender decoy")

# A malformed document and a missing material prim are refused at assignment
# (phase "parse"); the retained entry keeps rendering green either way.
refused_parse = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda="#usda 1.0\nthis is not parseable usda {",
    material_path=MATERIAL_PATH)
require(refused_parse["ok"] is False and refused_parse["phase"] == "parse",
        "Malformed USDA was not refused at the parse phase")
refused_missing = _cycles.materialx_assign_source(
    session_uid=material.session_uid,
    usda=source_usda_text,
    material_path="/Looks/NoSuchMaterial")
require(refused_missing["ok"] is False and refused_missing["phase"] == "parse",
        "A missing material prim was not refused at assignment")

material.update_tag()
retained_path = os.path.join(
    tempfile.gettempdir(), "materialx_usdshade_texture_retained_smoke.png"
)
if os.path.exists(retained_path):
    os.remove(retained_path)
scene.render.filepath = retained_path
bpy.ops.render.render(write_still=True)
retained = bpy.data.images.load(retained_path, check_existing=False)
retained_red, retained_green, retained_blue = retained.pixels[pixel_offset : pixel_offset + 3]
print(
    "MATERIALX_USDSHADE_TEXTURE_RETAINED_PIXEL "
    f"red={retained_red:.6f} green={retained_green:.6f} blue={retained_blue:.6f}"
)
require(
    retained_green > retained_red * 1.3 and retained_green > retained_blue * 1.3,
    "A refused assignment replaced the retained USDShade texture source",
)

# Clearing the source deselects MaterialX: the next sync renders the decoy.
require(_cycles.materialx_clear_source(session_uid=material.session_uid) is True,
        "Clearing the assigned source did not report removal")
material.update_tag()
cleared_path = os.path.join(
    tempfile.gettempdir(), "materialx_usdshade_texture_cleared_smoke.png"
)
if os.path.exists(cleared_path):
    os.remove(cleared_path)
scene.render.filepath = cleared_path
bpy.ops.render.render(write_still=True)
cleared = bpy.data.images.load(cleared_path, check_existing=False)
cleared_red, cleared_green, cleared_blue = cleared.pixels[pixel_offset : pixel_offset + 3]
print(
    "MATERIALX_USDSHADE_TEXTURE_CLEARED_PIXEL "
    f"red={cleared_red:.6f} green={cleared_green:.6f} blue={cleared_blue:.6f}"
)
require(
    cleared_red > cleared_green * 1.3 and cleared_red > cleared_blue * 1.3,
    "Cycles did not fall back to the node tree after the texture source was cleared",
)
print("MATERIALX_USDSHADE_CYCLES_TEXTURE_SMOKE_PASS")
