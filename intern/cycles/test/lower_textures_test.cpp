/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/color.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared graph-test scaffolding copied file-locally from
 * materialx_graph_test.cpp (the original stays there for the blur,
 * latlongimage and surface-model image tests): the TemporaryImage asset
 * helper. */
namespace {

class TemporaryImage {
 public:
  TemporaryImage()
      : path_(std::filesystem::temp_directory_path() / "cycles_materialx_graph_test.ppm")
  {
    std::ofstream file(path_, std::ios::binary);
    file << "P6\n1 1\n255\n";
    const char pixel[] = {0, static_cast<char>(255), 0};
    file.write(pixel, sizeof(pixel));
  }

  ~TemporaryImage()
  {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  string path() const
  {
    return path_.string();
  }

 private:
  std::filesystem::path path_;
};

}  // namespace

TEST(materialx_graph, lowers_image_color3_sampling_controls_to_image_texture)
{
  ColorSpaceManager::init_fallback_config();
  const TemporaryImage image_asset;
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "ColorImage";
  image.nodedef = "ND_image_color3";
  image.asset_inputs["file"] = image_asset.path();
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.color3_inputs["default"] = zero_float3();
  image.string_inputs["filtertype"] = "closest";
  image.string_inputs["addressmode"] = "periodic";
  image.string_inputs["colorspace"] = "srgb_texture";
  image.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{uv, image}}, &graph, &error)) << error;

  ShaderNode *uv_node = nullptr;
  ImageTextureNode *texture = nullptr;
  for (ShaderNode *node : graph.nodes) {
    uv_node = node->name == "UV" ? node : uv_node;
    texture = node->name == "ColorImage" ? dynamic_cast<ImageTextureNode *>(node) : texture;
  }
  ASSERT_NE(uv_node, nullptr);
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(texture->get_interpolation(), INTERPOLATION_CLOSEST);
  EXPECT_EQ(texture->get_extension(), EXTENSION_REPEAT);
  /* Exercise the actual image metadata/conform path, including the flag that
   * tells the kernel to decode compressed sRGB pixels. A socket enum alone
   * missed an inverse-transfer regression in the generic builtin-sRGB path. */
  ImageMetaData metadata;
  metadata.width = metadata.height = 1;
  metadata.channels = 4;
  metadata.type = IMAGE_DATA_TYPE_FLOAT4;
  metadata.colorspace = texture->get_colorspace();
  metadata.finalize(IMAGE_ALPHA_UNASSOCIATED);
  float pixel[4] = {0.5f, 0.25f, 0.75f, 1.0f};
  metadata.conform_pixels(pixel);
  const float3 sampled = metadata.is_compressible_as_srgb ?
                             make_float3(color_srgb_to_linear(pixel[0]), color_srgb_to_linear(pixel[1]), color_srgb_to_linear(pixel[2])) :
                             make_float3(pixel[0], pixel[1], pixel[2]);
  EXPECT_NEAR(sampled.x, 0.21404114f, 1e-5f);
  EXPECT_NEAR(sampled.y, 0.05087609f, 1e-5f);
  EXPECT_NEAR(sampled.z, 0.52252155f, 1e-5f);
  EXPECT_EQ(texture->input("Vector")->link, uv_node->output("UV"));

  image.string_inputs["filtertype"] = "linear";
  image.string_inputs["colorspace"] = "lin_rec709";
  ShaderGraph linear_graph;
  ASSERT_TRUE(materialx::lower({{uv, image}}, &linear_graph, &error)) << error;
  ImageTextureNode *linear_texture = nullptr;
  for (ShaderNode *node : linear_graph.nodes) {
    linear_texture = node->name == "ColorImage" ? dynamic_cast<ImageTextureNode *>(node) :
                                                  linear_texture;
  }
  ASSERT_NE(linear_texture, nullptr);
  EXPECT_EQ(linear_texture->get_interpolation(), INTERPOLATION_LINEAR);
  EXPECT_EQ(linear_texture->get_extension(), EXTENSION_REPEAT);
  EXPECT_EQ(linear_texture->get_colorspace(), u_colorspace_scene_linear);

  image.string_inputs["colorspace"] = "";
  ShaderGraph auto_graph;
  ASSERT_TRUE(materialx::lower({{uv, image}}, &auto_graph, &error)) << error;
  ImageTextureNode *auto_texture = nullptr;
  for (ShaderNode *node : auto_graph.nodes) {
    auto_texture = node->name == "ColorImage" ? dynamic_cast<ImageTextureNode *>(node) :
                                                auto_texture;
  }
  ASSERT_NE(auto_texture, nullptr);
  EXPECT_EQ(auto_texture->get_colorspace(), u_colorspace_auto);

  image.string_inputs["addressmode"] = "clamp";
  ShaderGraph clamp_graph;
  ASSERT_TRUE(materialx::lower({{uv, image}}, &clamp_graph, &error)) << error;
  ImageTextureNode *clamp_texture = nullptr;
  for (ShaderNode *node : clamp_graph.nodes) {
    clamp_texture = node->name == "ColorImage" ? dynamic_cast<ImageTextureNode *>(node) :
                                                 clamp_texture;
  }
  ASSERT_NE(clamp_texture, nullptr);
  EXPECT_EQ(clamp_texture->get_extension(), EXTENSION_EXTEND);
}

TEST(materialx_graph, rejects_unsupported_image_color3_controls_without_mutation)
{
  const TemporaryImage image_asset;
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "ColorImage";
  image.nodedef = "ND_image_color3";
  image.asset_inputs["file"] = image_asset.path();
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.color3_inputs["default"] = zero_float3();
  image.string_inputs["filtertype"] = "linear";
  image.string_inputs["addressmode"] = "periodic";
  image.string_inputs["colorspace"] = "raw";
  image.outputs["out"] = materialx::Type::Color3;

  const auto expect_rejected = [&](materialx::Node rejected_image) {
    EXPECT_FALSE(materialx::validate({{uv, rejected_image}}));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    string error;
    EXPECT_FALSE(materialx::lower({{uv, rejected_image}}, &graph, &error));
    EXPECT_NE(error.find("ColorImage"), string::npos) << error;
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node rejected = image;
  rejected.string_inputs["filtertype"] = "cubic";
  expect_rejected(rejected);

  rejected = image;
  rejected.string_inputs["filtertype"] = "smart";
  expect_rejected(rejected);

  /* "mirror" maps to EXTENSION_MIRROR; "constant"
   * with the zero default is EXTENSION_CLIP (see
   * image_constant_address_mode_is_clip_only_for_zero_default). */

  rejected = image;
  rejected.color3_inputs["default"] = make_float3(0.1f, 0.0f, 0.0f);
  expect_rejected(rejected);

  rejected = image;
  rejected.string_inputs["layer"] = "beauty";
  expect_rejected(rejected);
}

TEST(materialx_graph, lowers_flat_default_hextilednormalmap_to_native_normalize)
{
  materialx::Node hextiled;
  hextiled.name = "HexTiledNormalMap";
  hextiled.nodedef = "ND_hextilednormalmap_vector3";
  hextiled.asset_inputs["file"] = "";
  hextiled.vector3_inputs["default"] = make_float3(0.5f, 0.5f, 1.0f);
  hextiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  hextiled.vector2_inputs["tiling"] = make_float2(1.0f, 1.0f);
  hextiled.inputs["rotation"] = 1.0f;
  hextiled.vector2_inputs["rotationrange"] = make_float2(0.0f, 360.0f);
  hextiled.inputs["scale"] = 1.0f;
  hextiled.vector2_inputs["scalerange"] = make_float2(0.5f, 2.0f);
  hextiled.inputs["offset"] = 1.0f;
  hextiled.vector2_inputs["offsetrange"] = make_float2(0.0f, 1.0f);
  hextiled.inputs["falloff"] = 0.5f;
  hextiled.inputs["strength"] = 1.0f;
  hextiled.int_inputs["flip_g"] = 0;
  hextiled.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 2.0f);
  hextiled.vector3_inputs["tangent"] = make_float3(1.0f, 0.0f, 0.0f);
  hextiled.vector3_inputs["bitangent"] = make_float3(0.0f, 1.0f, 0.0f);
  hextiled.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{hextiled}}, &graph, &error)) << error;

  VectorMathNode *normal = nullptr;
  for (ShaderNode *node : graph.nodes) {
    normal = node->name == "HexTiledNormalMap" ? dynamic_cast<VectorMathNode *>(node) : normal;
  }
  ASSERT_NE(normal, nullptr);
  EXPECT_EQ(normal->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(normal->get_vector1(), make_float3(0.0f, 0.0f, 2.0f));
  EXPECT_EQ(normal->input("Vector1")->link, nullptr);
}

TEST(materialx_graph, lowers_bounded_color4_image_rgb_and_alpha_consumers)
{
  const TemporaryImage image_asset;

  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "Image";
  image.nodedef = "ND_image_color4";
  image.asset_inputs["file"] = image_asset.path();
  image.float4_inputs["default"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract;
  extract.name = "Alpha";
  extract.nodedef = "ND_extract_color4";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"Image", "out", materialx::Type::Color4};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node green;
  green.name = "Green";
  green.nodedef = "ND_extract_color4";
  green.int_inputs["index"] = 1;
  green.links["in"] = {"Image", "out", materialx::Type::Color4};
  green.outputs["out"] = materialx::Type::Float;

  materialx::Node convert;
  convert.name = "RGB";
  convert.nodedef = "ND_convert_color4_color3";
  convert.links["in"] = {"Image", "out", materialx::Type::Color4};
  convert.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"RGB", "out", materialx::Type::Color3};
  surface.links["specular_roughness"] = {"Alpha", "out", materialx::Type::Float};
  surface.links["base_metalness"] = {"Green", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {uv, image, extract, green, convert, surface};
  EXPECT_TRUE(materialx::validate(source));
  EXPECT_FLOAT_EQ(image.float4_inputs.at("default").w, 0.4f);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  UVMapNode *uv_map = nullptr;
  ImageTextureNode *image_texture = nullptr;
  SeparateColorNode *rgb = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    uv_map = uv_map ? uv_map : dynamic_cast<UVMapNode *>(node);
    image_texture = image_texture ? image_texture : dynamic_cast<ImageTextureNode *>(node);
    rgb = rgb ? rgb : dynamic_cast<SeparateColorNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(uv_map, nullptr);
  ASSERT_NE(image_texture, nullptr);
  ASSERT_NE(rgb, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(image_texture->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(image_texture->input("Vector")->link, uv_map->output("UV"));
  EXPECT_EQ(rgb->input("Color")->link, image_texture->output("Color"));
  EXPECT_EQ(graph.nodes.size(), 5);
  EXPECT_EQ(principled->input("Base Color")->link, image_texture->output("Color"));
  EXPECT_EQ(principled->input("Roughness")->link, image_texture->output("Alpha"));
  EXPECT_EQ(principled->input("Metallic")->link, rgb->output("Green"));

  extract.links["in"].type = materialx::Type::Color3;
  source.nodes[2] = extract;
  EXPECT_FALSE(materialx::validate(source));

  extract.links["in"].type = materialx::Type::Color4;
  extract.inputs["unexpected"] = 1.0f;
  source.nodes[2] = extract;
  EXPECT_FALSE(materialx::validate(source));

  materialx::Node non_image;
  non_image.name = "NotAnImage";
  non_image.nodedef = "ND_constant_float";
  non_image.inputs["value"] = 1.0f;
  non_image.float4_inputs["default"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  non_image.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{non_image}}));

  materialx::Node color3;
  color3.name = "Color3";
  color3.nodedef = "ND_constant_color3";
  color3.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color3.outputs["out"] = materialx::Type::Color3;
  convert.links["in"] = {"Color3", "out", materialx::Type::Color4};
  source.nodes = {color3, convert};
  EXPECT_FALSE(materialx::validate(source));
}

TEST(materialx_graph, rejects_missing_image_asset_before_mutating_destination)
{
  const string missing_path =
      (std::filesystem::temp_directory_path() / "cycles_materialx_missing_image.ppm").string();
  std::error_code error;
  std::filesystem::remove(missing_path, error);

  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "BaseColorImage";
  image.nodedef = "ND_image_color3";
  image.asset_inputs["file"] = missing_path;
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"BaseColorImage", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {uv, image, surface};

  ShaderGraph graph;
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);

}

TEST(materialx_graph, lowers_image_vector4_with_real_alpha_sidecar)
{
  const TemporaryImage image_asset;

  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "Vector4Image";
  image.nodedef = "ND_image_vector4";
  image.asset_inputs["file"] = image_asset.path();
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract_w;
  extract_w.name = "ExtractW";
  extract_w.nodedef = "ND_extract_vector4";
  extract_w.int_inputs["index"] = 3;
  extract_w.links["in"] = {"Vector4Image", "out", materialx::Type::Vector4};
  extract_w.outputs["out"] = materialx::Type::Float;

  materialx::Node add_w;
  add_w.name = "AddW";
  add_w.nodedef = "ND_add_float";
  add_w.links["in1"] = {"ExtractW", "out", materialx::Type::Float};
  add_w.inputs["in2"] = 0.0f;
  add_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{uv, image, extract_w, add_w}}, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ImageTextureNode *image_texture = dynamic_cast<ImageTextureNode *>(lowered["Vector4Image"]);
  ASSERT_NE(image_texture, nullptr);
  ASSERT_NE(lowered["Vector4Image.W"], nullptr);
  EXPECT_EQ(image_texture->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(image_texture->get_colorspace(), u_colorspace_data);
  EXPECT_EQ(image_texture->input("Vector")->link, lowered["UV"]->output("UV"));
  EXPECT_EQ(lowered["Vector4Image.W"]->input("Value1")->link, image_texture->output("Alpha"));
  EXPECT_EQ(lowered["AddW"]->input("Value1")->link, lowered["Vector4Image.W"]->output("Value"));
}

/* Evaluate the lowered hex-tiling coordinate network (math nodes
 * only, texcoord injected at the ".hextile.texcoord" separate) and compare the
 * three sample coordinates with an independent float transcription of
 * MaterialX 1.39 genglsl lib/mx_hextile.glsl mx_hextile_coord(). */
namespace {

float hextile_fract(const float x)
{
  return x - floorf(x);
}

void hextile_reference(const float u,
                       const float v,
                       const float2 tiling,
                       const float rotation,
                       const float2 rotation_range,
                       const float scale,
                       const float2 scale_range,
                       const float offset,
                       const float2 offset_range,
                       float2 coords[3])
{
  const float2 coord = make_float2(u * tiling.x, v * tiling.y);
  const float sqrt3_2 = sqrtf(3.0f) * 2.0f;
  const float2 st = make_float2(coord.x * sqrt3_2, coord.y * sqrt3_2);
  const float2 skewed = make_float2(1.0f * st.x + -0.57735027f * st.y,
                                    0.0f * st.x + 1.15470054f * st.y);
  const float fx = hextile_fract(skewed.x), fy = hextile_fract(skewed.y);
  const float z = 1.0f - fx - fy;
  const float s = (-z < 0.0f) ? 0.0f : 1.0f;
  const float bx = floorf(skewed.x), by = floorf(skewed.y);
  const float2 ids[3] = {make_float2(bx + s, by + s), make_float2(bx + s, by + 1.0f - s),
                         make_float2(bx + 1.0f - s, by + s)};
  for (int k = 0; k < 3; k++) {
    const float2 id = ids[k];
    const float2 ctr = make_float2((1.0f * id.x + 0.5f * id.y) / sqrt3_2,
                                   (0.0f * id.x + (1.0f / 1.15470054f) * id.y) / sqrt3_2);
    const float px = id.x + 0.12345f, py = id.y + 0.12345f;
    float3 p3 = make_float3(hextile_fract(px * 0.1031f), hextile_fract(py * 0.1030f),
                            hextile_fract(px * 0.0973f));
    const float d = p3.x * (p3.y + 33.33f) + p3.y * (p3.z + 33.33f) + p3.z * (p3.x + 33.33f);
    p3 = make_float3(p3.x + d, p3.y + d, p3.z + d);
    const float rx = hextile_fract((p3.x + p3.y) * p3.z);
    const float ry = hextile_fract((p3.x + p3.z) * p3.y);
    const float rr_x = rotation_range.x * (float(M_PI) / 180.0f);
    const float rr_y = rotation_range.y * (float(M_PI) / 180.0f);
    const float t = rx * rotation;
    const float rv = rr_x * (1.0f - t) + rr_y * t;
    const float inner = scale_range.x * (1.0f - ry) + scale_range.y * ry;
    const float tile_scale = 1.0f * (1.0f - scale) + inner * scale;
    const float ox = offset_range.x * (1.0f - rx * offset) + offset_range.y * (rx * offset);
    const float oy = offset_range.x * (1.0f - ry * offset) + offset_range.y * (ry * offset);
    const float dx = coord.x - ctr.x, dy = coord.y - ctr.y;
    const float r_x = dx * cosf(rv) + dy * -sinf(rv);
    const float r_y = dx * sinf(rv) + dy * cosf(rv);
    coords[k] = make_float2(r_x / tile_scale + ctr.x + ox, r_y / tile_scale + ctr.y + oy);
  }
}

float hextile_evaluate(ShaderOutput *output, ShaderNode *texcoord, const float u, const float v)
{
  ShaderNode *node = output->parent;
  if (node == texcoord) {
    return output->name() == "X" ? u : v;
  }
  auto *math = dynamic_cast<MathNode *>(node);
  if (math == nullptr) {
    ADD_FAILURE() << "unexpected node in hex coordinate network: " << node->type->name;
    return 0.0f;
  }
  const auto operand = [&](const char *name, const float value) {
    ShaderInput *input = math->input(name);
    return input->link ? hextile_evaluate(input->link, texcoord, u, v) : value;
  };
  const float a = operand("Value1", math->get_value1());
  const float b = operand("Value2", math->get_value2());
  const float c = operand("Value3", math->get_value3());
  switch (math->get_math_type()) {
    case NODE_MATH_ADD:
      return a + b;
    case NODE_MATH_SUBTRACT:
      return a - b;
    case NODE_MATH_MULTIPLY:
      return a * b;
    case NODE_MATH_MATERIALX_DIVIDE:
      return a / b;
    case NODE_MATH_FRACTION:
      return a - floorf(a);
    case NODE_MATH_FLOOR:
      return floorf(a);
    case NODE_MATH_GREATER_THAN:
      return a > b ? 1.0f : 0.0f;
    case NODE_MATH_LESS_THAN:
      return a < b ? 1.0f : 0.0f;
    case NODE_MATH_SINE:
      return sinf(a);
    case NODE_MATH_COSINE:
      return cosf(a);
    case NODE_MATH_MATERIALX_SINE:
      return sinf(a);
    case NODE_MATH_MATERIALX_COSINE:
      return cosf(a);
    case NODE_MATH_MULTIPLY_ADD:
      return a * b + c;
    default:
      ADD_FAILURE() << "unexpected math type";
      return 0.0f;
  }
}

}  // namespace

TEST(materialx_graph, hextiledimage_coordinate_network_matches_mx_hextile_coord)
{
  materialx::Node uv{"UV", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node hex{"Hex", "ND_hextiledimage_color3"};
  hex.asset_inputs["file"] = "/nonexistent/hextile.png";
  hex.string_inputs["colorspace"] = "";
  hex.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  hex.vector2_inputs = {{"tiling", make_float2(2.0f, 3.0f)},
                        {"rotationrange", make_float2(10.0f, 300.0f)},
                        {"scalerange", make_float2(0.5f, 2.0f)},
                        {"offsetrange", make_float2(0.0f, 1.0f)}};
  hex.inputs = {{"rotation", 0.75f},
                {"scale", 0.5f},
                {"offset", 0.25f},
                {"falloff", 0.5f},
                {"falloffcontrast", 0.5f}};
  hex.color3_inputs["lumacoeffs"] = make_float3(0.2722287f, 0.6740818f, 0.0536895f);
  hex.outputs["out"] = materialx::Type::Color3;
  ASSERT_TRUE(materialx::validate({{uv, hex}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, hex}}, &graph));
  ShaderNode *texcoord = nullptr;
  vector<ImageTextureNode *> images;
  for (ShaderNode *node : graph.nodes) {
    texcoord = node->name == "Hex.hextile.texcoord" ? node : texcoord;
    if (auto *image = dynamic_cast<ImageTextureNode *>(node)) {
      images.push_back(image);
    }
  }
  ASSERT_NE(texcoord, nullptr);
  ASSERT_EQ(images.size(), 3);
  for (const float2 sample : {make_float2(0.1f, 0.2f), make_float2(0.73f, 0.41f),
                              make_float2(-1.3f, 2.6f), make_float2(0.5f, 0.5f)})
  {
    SCOPED_TRACE(sample.x);
    float2 expected[3];
    hextile_reference(sample.x, sample.y, make_float2(2.0f, 3.0f), 0.75f,
                      make_float2(10.0f, 300.0f), 0.5f, make_float2(0.5f, 2.0f), 0.25f,
                      make_float2(0.0f, 1.0f), expected);
    for (int k = 0; k < 3; k++) {
      ShaderNode *combine = images[k]->input("Vector")->link->parent;
      /* Cycles inserts a vector->point convert in front of the image. */
      if (dynamic_cast<ConvertNode *>(combine) != nullptr) {
        combine = combine->inputs[0]->link->parent;
      }
      ASSERT_NE(dynamic_cast<CombineXYZNode *>(combine), nullptr);
      const float x = hextile_evaluate(combine->input("X")->link, texcoord, sample.x, sample.y);
      const float y = hextile_evaluate(combine->input("Y")->link, texcoord, sample.x, sample.y);
      /* The shadertoy hash fracts products near 1e4, so float re-association
       * (compiler contraction/fast-math in either evaluation) moves the
       * random terms by ~1e-3; a wiring error is O(1). */
      EXPECT_NEAR(x, expected[k].x, 5e-3f) << k;
      EXPECT_NEAR(y, expected[k].y, 5e-3f) << k;
    }
  }
}

/* ND_extract_color4 RGB channels of a ND_hextiledimage_color4 used to
 * connect lowered->output("Color"), which a hextiled VectorMathNode does
 * not have -> null ShaderOutput -> measured access violation in
 * ShaderGraph::connect. The RGB channel must be wired from the
 * hextile "Vector" result and the alpha channel from ".Alpha". */
TEST(materialx_graph, extract_color4_of_hextiledimage_color4_wires_rgb_and_alpha)
{
  materialx::Node uv{"UV", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node hex{"Hex", "ND_hextiledimage_color4"};
  hex.asset_inputs["file"] = "/nonexistent/hextile.png";
  hex.string_inputs["colorspace"] = "";
  hex.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  hex.vector2_inputs = {{"tiling", make_float2(1.0f, 1.0f)},
                        {"rotationrange", make_float2(0.0f, 360.0f)},
                        {"scalerange", make_float2(0.5f, 2.0f)},
                        {"offsetrange", make_float2(0.0f, 1.0f)}};
  hex.inputs = {{"rotation", 0.0f},
                {"scale", 0.0f},
                {"offset", 0.0f},
                {"falloff", 0.5f},
                {"falloffcontrast", 0.5f}};
  hex.color3_inputs["lumacoeffs"] = make_float3(0.2722287f, 0.6740818f, 0.0536895f);
  hex.outputs["out"] = materialx::Type::Color4;
  vector<materialx::Node> nodes = {uv, hex};
  for (int index = 0; index < 4; index++) {
    materialx::Node extract{"X" + std::to_string(index), "ND_extract_color4"};
    extract.links["in"] = {"Hex", "out", materialx::Type::Color4};
    extract.int_inputs["index"] = index;
    extract.outputs["out"] = materialx::Type::Float;
    nodes.push_back(extract);
  }
  materialx::Node combine{"Mask", "ND_combine3_color3"};
  combine.links["in1"] = {"X0", "out", materialx::Type::Float};
  combine.links["in2"] = {"X1", "out", materialx::Type::Float};
  combine.links["in3"] = {"X3", "out", materialx::Type::Float};
  combine.outputs["out"] = materialx::Type::Color3;
  nodes.push_back(combine);
  const materialx::Graph source{nodes};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  ShaderNode *hex_rgb = nullptr;
  ShaderNode *hex_alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    hex_alpha = node->name == "Hex.Alpha" ? node : hex_alpha;
  }
  ASSERT_NE(hex_alpha, nullptr);
  int separates = 0;
  for (ShaderNode *node : graph.nodes) {
    if (auto *separate = dynamic_cast<SeparateColorNode *>(node)) {
      ShaderInput *color = separate->input("Color");
      ASSERT_NE(color->link, nullptr) << node->name;
      ShaderNode *producer = color->link->parent;
      if (dynamic_cast<ConvertNode *>(producer) != nullptr) {
        producer = producer->inputs[0]->link->parent;
      }
      ASSERT_NE(dynamic_cast<VectorMathNode *>(producer), nullptr) << node->name;
      EXPECT_EQ(dynamic_cast<VectorMathNode *>(producer)->get_math_type(), NODE_VECTOR_MATH_ADD);
      hex_rgb = hex_rgb == nullptr ? producer : hex_rgb;
      EXPECT_EQ(producer, hex_rgb);
      separates++;
    }
  }
  EXPECT_EQ(separates, 3);
}

/* MaterialX "constant" address mode returns the default outside
 * [0, 1]; Cycles CLIP returns zero there, so it is admitted exactly when the
 * default is zero, and refused otherwise. */
TEST(materialx_graph, image_constant_address_mode_is_clip_only_for_zero_default)
{
  const TemporaryImage image_asset;
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  const auto lowered_texture = [&](const materialx::Node &image,
                                   ShaderGraph *graph) -> ImageTextureNode * {
    string error;
    if (!materialx::lower({{uv, image}}, graph, &error)) {
      return nullptr;
    }
    for (ShaderNode *node : graph->nodes) {
      if (node->name == image.name) {
        return dynamic_cast<ImageTextureNode *>(node);
      }
    }
    return nullptr;
  };

  materialx::Node color;
  color.name = "ColorImage";
  color.nodedef = "ND_image_color3";
  color.asset_inputs["file"] = image_asset.path();
  color.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  color.color3_inputs["default"] = zero_float3();
  color.string_inputs["addressmode"] = "constant";
  color.outputs["out"] = materialx::Type::Color3;
  EXPECT_TRUE(materialx::validate({{uv, color}}));
  ShaderGraph color_graph;
  ImageTextureNode *texture = lowered_texture(color, &color_graph);
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->get_extension(), EXTENSION_CLIP);

  materialx::Node vector;
  vector.name = "Vector4Image";
  vector.nodedef = "ND_image_vector4";
  vector.asset_inputs["file"] = image_asset.path();
  vector.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  vector.string_inputs["addressmode"] = "constant";
  vector.outputs["out"] = materialx::Type::Vector4;
  EXPECT_TRUE(materialx::validate({{uv, vector}}));
  ShaderGraph vector_graph;
  texture = lowered_texture(vector, &vector_graph);
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->get_extension(), EXTENSION_CLIP);

  vector.vector4_inputs["default"] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  EXPECT_FALSE(materialx::validate({{uv, vector}}));
  vector.string_inputs["addressmode"] = "clamp";
  EXPECT_TRUE(materialx::validate({{uv, vector}}));
}

/* ND_hextilednormalmap_vector3 with an empty file and a non-flat
 * default is a constant when all tiles share one rotation (rotation == 0 or a
 * degenerate rotationrange). Expected values are hand-derived from genglsl
 * mx_hextilednormalmap.glsl: N = +Z, T = +X, B = +Y, rotationrange.x = 90 deg,
 * mx_axis_rotation_matrix(N, -pi/2) (column-major) maps T -> +Y, B -> -X. */
TEST(materialx_graph, hextilednormalmap_non_flat_default_with_shared_rotation)
{
  const auto make = [](const float3 default_value, const float rotation,
                       const float2 rotation_range, const int flip_g) {
    materialx::Node hextiled;
    hextiled.name = "HexTiledNormalMap";
    hextiled.nodedef = "ND_hextilednormalmap_vector3";
    hextiled.asset_inputs["file"] = "";
    hextiled.vector3_inputs["default"] = default_value;
    hextiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
    hextiled.vector2_inputs["tiling"] = make_float2(1.0f, 1.0f);
    hextiled.inputs["rotation"] = rotation;
    hextiled.vector2_inputs["rotationrange"] = rotation_range;
    hextiled.inputs["scale"] = 1.0f;
    hextiled.vector2_inputs["scalerange"] = make_float2(0.5f, 2.0f);
    hextiled.inputs["offset"] = 1.0f;
    hextiled.vector2_inputs["offsetrange"] = make_float2(0.0f, 1.0f);
    hextiled.inputs["falloff"] = 0.5f;
    hextiled.inputs["strength"] = 1.0f;
    hextiled.int_inputs["flip_g"] = flip_g;
    hextiled.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 1.0f);
    hextiled.vector3_inputs["tangent"] = make_float3(1.0f, 0.0f, 0.0f);
    hextiled.vector3_inputs["bitangent"] = make_float3(0.0f, 1.0f, 0.0f);
    hextiled.outputs["out"] = materialx::Type::Vector3;
    return hextiled;
  };
  const float a = 0.4472136f, b = 0.8944272f;
  struct Case {
    float3 default_value;
    float rotation;
    float2 range;
    int flip_g;
    float3 expected;
  };
  const Case cases[] = {
      /* nm = (0.5, 0, 1): T' = +Y -> normalize(0, 0.5, 1) */
      {make_float3(0.75f, 0.5f, 1.0f), 0.0f, make_float2(90.0f, 360.0f), 0, make_float3(0, a, b)},
      /* degenerate range, any rotation */
      {make_float3(0.75f, 0.5f, 1.0f), 1.0f, make_float2(90.0f, 90.0f), 0, make_float3(0, a, b)},
      /* flip_g: d.y 0.25 -> 0.75, nm = (0, 0.5, 1): B' = -X -> normalize(-0.5, 0, 1) */
      {make_float3(0.5f, 0.25f, 1.0f), 0.0f, make_float2(90.0f, 360.0f), 1, make_float3(-a, 0, b)},
      /* no rotation: nm = (0.5, 0, 1) along T */
      {make_float3(0.75f, 0.5f, 1.0f), 0.0f, make_float2(0.0f, 360.0f), 0, make_float3(a, 0, b)},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.expected.x + 10.0f * c.expected.y);
    const materialx::Node hextiled = make(c.default_value, c.rotation, c.range, c.flip_g);
    ASSERT_TRUE(materialx::validate({{hextiled}}));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{hextiled}}, &graph, &error)) << error;
    VectorMathNode *normal = nullptr;
    for (ShaderNode *node : graph.nodes) {
      normal = node->name == "HexTiledNormalMap" ? dynamic_cast<VectorMathNode *>(node) : normal;
    }
    ASSERT_NE(normal, nullptr);
    EXPECT_EQ(normal->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
    EXPECT_NEAR(normal->get_vector1().x, c.expected.x, 1e-6f);
    EXPECT_NEAR(normal->get_vector1().y, c.expected.y, 1e-6f);
    EXPECT_NEAR(normal->get_vector1().z, c.expected.z, 1e-6f);
  }
  /* per-tile random rotation with a non-flat default varies per pixel: refused */
  EXPECT_FALSE(materialx::validate(
      {{make(make_float3(0.75f, 0.5f, 1.0f), 1.0f, make_float2(0.0f, 360.0f), 0)}}));
}

namespace {

/* Evaluates a hex coordinate network where named SeparateXYZ / pass-through
 * MathNode sockets are bound to sample values (linked controls). */
float hextile_linked_evaluate(ShaderOutput *output,
                              const std::unordered_map<const ShaderNode *, float2> &bound)
{
  ShaderNode *node = output->parent;
  if (const auto found = bound.find(node); found != bound.end()) {
    return output->name() == "Y" ? found->second.y : found->second.x;
  }
  auto *math = dynamic_cast<MathNode *>(node);
  if (math == nullptr) {
    ADD_FAILURE() << "unexpected node in hex coordinate network: " << node->type->name;
    return 0.0f;
  }
  const auto operand = [&](const char *name, const float value) {
    ShaderInput *input = math->input(name);
    return input->link ? hextile_linked_evaluate(input->link, bound) : value;
  };
  const float a = operand("Value1", math->get_value1());
  const float b = operand("Value2", math->get_value2());
  const float c = operand("Value3", math->get_value3());
  switch (math->get_math_type()) {
    case NODE_MATH_ADD:
      return a + b;
    case NODE_MATH_SUBTRACT:
      return a - b;
    case NODE_MATH_MULTIPLY:
      return a * b;
    case NODE_MATH_MATERIALX_DIVIDE:
      return a / b;
    case NODE_MATH_FRACTION:
      return a - floorf(a);
    case NODE_MATH_FLOOR:
      return floorf(a);
    case NODE_MATH_GREATER_THAN:
      return a > b ? 1.0f : 0.0f;
    case NODE_MATH_LESS_THAN:
      return a < b ? 1.0f : 0.0f;
    case NODE_MATH_SINE:
      return sinf(a);
    case NODE_MATH_COSINE:
      return cosf(a);
    case NODE_MATH_MATERIALX_SINE:
      return sinf(a);
    case NODE_MATH_MATERIALX_COSINE:
      return cosf(a);
    case NODE_MATH_MULTIPLY_ADD:
      return a * b + c;
    default:
      ADD_FAILURE() << "unexpected math type";
      return 0.0f;
  }
}

}  // namespace

/* Linked hex-tiling controls (tiling, rotationrange, rotation,
 * scale, offset) feed per-pixel operands; the coordinate network still
 * matches mx_hextile_coord at the bound control values. */
TEST(materialx_graph, hextiledimage_linked_controls_match_mx_hextile_coord)
{
  materialx::Node uv{"UV", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node tiling{"Tiling", "ND_geompropvalue_vector2"};
  tiling.string_inputs["geomprop"] = "hex_tiling";
  tiling.outputs["out"] = materialx::Type::Vector2;
  materialx::Node range{"Range", "ND_geompropvalue_vector2"};
  range.string_inputs["geomprop"] = "hex_rotationrange";
  range.outputs["out"] = materialx::Type::Vector2;
  std::vector<materialx::Node> scalars;
  for (const char *name : {"Rotation", "Scale", "Offset", "Falloff", "Contrast"}) {
    materialx::Node scalar{name, "ND_geompropvalue_float"};
    scalar.string_inputs["geomprop"] = string("hex_") + name;
    scalar.outputs["out"] = materialx::Type::Float;
    scalars.push_back(scalar);
  }
  materialx::Node luma{"Luma", "ND_geompropvalue_color3"};
  luma.string_inputs["geomprop"] = "hex_luma";
  luma.outputs["out"] = materialx::Type::Color3;
  materialx::Node hex{"Hex", "ND_hextiledimage_color3"};
  hex.asset_inputs["file"] = "/nonexistent/hextile.png";
  hex.string_inputs["colorspace"] = "";
  hex.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  hex.links["tiling"] = {"Tiling", "out", materialx::Type::Vector2};
  hex.links["rotationrange"] = {"Range", "out", materialx::Type::Vector2};
  hex.links["rotation"] = {"Rotation", "out", materialx::Type::Float};
  hex.links["scale"] = {"Scale", "out", materialx::Type::Float};
  hex.links["offset"] = {"Offset", "out", materialx::Type::Float};
  hex.links["falloff"] = {"Falloff", "out", materialx::Type::Float};
  hex.links["falloffcontrast"] = {"Contrast", "out", materialx::Type::Float};
  hex.links["lumacoeffs"] = {"Luma", "out", materialx::Type::Color3};
  hex.vector2_inputs = {{"scalerange", make_float2(0.5f, 2.0f)},
                        {"offsetrange", make_float2(0.0f, 1.0f)}};
  hex.outputs["out"] = materialx::Type::Color3;
  materialx::Graph source{{uv, tiling, range, luma, hex}};
  for (const materialx::Node &scalar : scalars) {
    source.nodes.push_back(scalar);
  }
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  std::unordered_map<string, ShaderNode *> named;
  vector<ImageTextureNode *> images;
  for (ShaderNode *node : graph.nodes) {
    named[node->name.string()] = node;
    if (auto *image = dynamic_cast<ImageTextureNode *>(node)) {
      images.push_back(image);
    }
  }
  ASSERT_EQ(images.size(), 3);
  for (const char *socket : {"Hex.hextile.texcoord", "Hex.hextile.tiling",
                             "Hex.hextile.rotationrange", "Hex.hextile.rotation",
                             "Hex.hextile.scale", "Hex.hextile.offset", "Hex.hextile.falloff",
                             "Hex.hextile.falloffcontrast", "Hex.hextile.lumacoeffs"})
  {
    ASSERT_NE(named[socket], nullptr) << socket;
  }
  /* Each pass-through socket is wired from its control's lowered producer. */
  EXPECT_NE(named["Hex.hextile.tiling"]->input("Vector")->link, nullptr);
  EXPECT_NE(named["Hex.hextile.rotation"]->input("Value1")->link, nullptr);
  EXPECT_NE(named["Hex.hextile.falloff"]->input("Value1")->link, nullptr);
  EXPECT_NE(named["Hex.hextile.lumacoeffs"]->input("Vector1")->link, nullptr);

  const float2 sample = make_float2(0.73f, 0.41f);
  const float2 tiling_value = make_float2(2.0f, 3.0f);
  const float2 range_value = make_float2(10.0f, 300.0f);
  const float rotation = 0.75f, scale = 0.5f, offset = 0.25f;
  const std::unordered_map<const ShaderNode *, float2> bound = {
      {named["Hex.hextile.texcoord"], sample},
      {named["Hex.hextile.tiling"], tiling_value},
      {named["Hex.hextile.rotationrange"], range_value},
      {named["Hex.hextile.rotation"], make_float2(rotation, rotation)},
      {named["Hex.hextile.scale"], make_float2(scale, scale)},
      {named["Hex.hextile.offset"], make_float2(offset, offset)}};
  float2 expected[3];
  hextile_reference(sample.x, sample.y, tiling_value, rotation, range_value, scale,
                    make_float2(0.5f, 2.0f), offset, make_float2(0.0f, 1.0f), expected);
  for (int k = 0; k < 3; k++) {
    ShaderNode *combine = images[k]->input("Vector")->link->parent;
    if (dynamic_cast<ConvertNode *>(combine) != nullptr) {
      combine = combine->inputs[0]->link->parent;
    }
    ASSERT_NE(dynamic_cast<CombineXYZNode *>(combine), nullptr);
    EXPECT_NEAR(hextile_linked_evaluate(combine->input("X")->link, bound), expected[k].x, 5e-3f);
    EXPECT_NEAR(hextile_linked_evaluate(combine->input("Y")->link, bound), expected[k].y, 5e-3f);
  }

  /* A control may not be both linked and literal. */
  materialx::Graph both = source;
  for (materialx::Node &node : both.nodes) {
    if (node.name == "Hex") {
      node.inputs["rotation"] = 1.0f;
    }
  }
  EXPECT_FALSE(materialx::validate(both));
}

/* ND_hextilednormalmap_vector3 over a linked texcoord. Evaluate the
 * whole lowered network on the CPU (texcoord injected at ".hextile.texcoord",
 * a synthetic texture f(uv) at every ImageTextureNode, or the 'default' for an
 * empty file) and compare with an independent float transcription of
 * MaterialX 1.39 genglsl mx_hextilednormalmap.glsl (mx_hextile_coord,
 * mx_axis_rotation_matrix as a column-major mat3, mx_gradient_blend_3_normals). */
namespace {

float hexnm_fract(const float x)
{
  return x - floorf(x);
}

float3 hexnm_texture(const float u, const float v)
{
  /* A smooth, non-flat synthetic normal-map texel in [0, 1]. */
  return make_float3(0.5f + 0.35f * sinf(3.0f * u + 1.0f),
                     0.5f + 0.3f * cosf(2.0f * v - 0.5f),
                     0.8f + 0.15f * sinf(u + v));
}

struct HexNormalParams {
  float2 tiling = make_float2(2.0f, 3.0f);
  float rotation = 0.75f;
  float2 rotation_range = make_float2(10.0f, 300.0f);
  float scale = 0.5f;
  float2 scale_range = make_float2(0.5f, 2.0f);
  float offset = 0.25f;
  float2 offset_range = make_float2(0.0f, 1.0f);
  float falloff = 0.5f;
  float strength = 0.8f;
  bool flip_g = false;
  bool textured = true;
  float3 default_value = make_float3(0.7f, 0.35f, 0.9f);
  float3 N = make_float3(0.1f, -0.2f, 0.97f);
  float3 T = make_float3(0.95f, 0.1f, -0.05f);
  float3 B = make_float3(-0.08f, 0.96f, 0.2f);
};

float3 hexnm_reference(const float u, const float v, const HexNormalParams &p)
{
  const float2 coord = make_float2(u * p.tiling.x, v * p.tiling.y);
  const float sqrt3_2 = sqrtf(3.0f) * 2.0f;
  const float2 st = make_float2(coord.x * sqrt3_2, coord.y * sqrt3_2);
  const float2 skewed = make_float2(st.x + -0.57735027f * st.y, 1.15470054f * st.y);
  const float fx = hexnm_fract(skewed.x), fy = hexnm_fract(skewed.y);
  const float z = 1.0f - fx - fy;
  const float s = (-z < 0.0f) ? 0.0f : 1.0f;
  const float s2 = 2.0f * s - 1.0f;
  float w[3] = {-z * s2, s - fy * s2, s - fx * s2};
  const float bx = floorf(skewed.x), by = floorf(skewed.y);
  const float2 ids[3] = {make_float2(bx + s, by + s),
                         make_float2(bx + s, by + 1.0f - s),
                         make_float2(bx + 1.0f - s, by + s)};
  float3 normals[3];
  for (int k = 0; k < 3; k++) {
    const float2 id = ids[k];
    const float2 ctr = make_float2((id.x + 0.5f * id.y) / sqrt3_2,
                                   ((1.0f / 1.15470054f) * id.y) / sqrt3_2);
    const float px = id.x + 0.12345f, py = id.y + 0.12345f;
    float3 p3 = make_float3(
        hexnm_fract(px * 0.1031f), hexnm_fract(py * 0.1030f), hexnm_fract(px * 0.0973f));
    const float d = p3.x * (p3.y + 33.33f) + p3.y * (p3.z + 33.33f) + p3.z * (p3.x + 33.33f);
    p3 = make_float3(p3.x + d, p3.y + d, p3.z + d);
    const float rx = hexnm_fract((p3.x + p3.y) * p3.z);
    const float ry = hexnm_fract((p3.x + p3.z) * p3.y);
    const float rr_x = p.rotation_range.x * (float(M_PI) / 180.0f);
    const float rr_y = p.rotation_range.y * (float(M_PI) / 180.0f);
    const float rv = rr_x * (1.0f - rx * p.rotation) + rr_y * (rx * p.rotation);
    const float inner = p.scale_range.x * (1.0f - ry) + p.scale_range.y * ry;
    const float tile_scale = 1.0f * (1.0f - p.scale) + inner * p.scale;
    const float ox = p.offset_range.x * (1.0f - rx * p.offset) +
                     p.offset_range.y * (rx * p.offset);
    const float oy = p.offset_range.x * (1.0f - ry * p.offset) +
                     p.offset_range.y * (ry * p.offset);
    const float dx = coord.x - ctr.x, dy = coord.y - ctr.y;
    const float r_x = dx * cosf(rv) + dy * -sinf(rv);
    const float r_y = dx * sinf(rv) + dy * cosf(rv);
    float3 nm = p.textured ?
                    hexnm_texture(r_x / tile_scale + ctr.x + ox, r_y / tile_scale + ctr.y + oy) :
                    p.default_value;
    if (p.flip_g) {
      nm.y = 1.0f - nm.y;
    }
    nm = 2.0f * nm - make_float3(1.0f, 1.0f, 1.0f);
    /* mat3 m = mx_axis_rotation_matrix(N, -rv); GLSL mat3(m0..m8) is
     * column-major: column j = (m[3j], m[3j+1], m[3j+2]). */
    const float3 a = p.N;
    const float r = -rv;
    const float sn = sinf(r), c = cosf(r), omc = 1.0f - c;
    const float m[9] = {a.x * a.x * omc + c,
                        a.x * a.y * omc - a.z * sn,
                        a.x * a.z * omc + a.y * sn,
                        a.y * a.x * omc + a.z * sn,
                        a.y * a.y * omc + c,
                        a.y * a.z * omc - a.x * sn,
                        a.z * a.x * omc - a.y * sn,
                        a.z * a.y * omc + a.x * sn,
                        a.z * a.z * omc + c};
    const auto mat_vec = [&](const float3 x) {
      return make_float3(m[0] * x.x + m[3] * x.y + m[6] * x.z,
                         m[1] * x.x + m[4] * x.y + m[7] * x.z,
                         m[2] * x.x + m[5] * x.y + m[8] * x.z);
    };
    const float3 Tk = mat_vec(p.T) * p.strength;
    const float3 Bk = mat_vec(p.B) * p.strength;
    normals[k] = normalize(Tk * nm.x + Bk * nm.y + p.N * nm.z);
    w[k] = powf(w[k], 7.0f);
  }
  const float sum = w[0] + w[1] + w[2];
  for (int k = 0; k < 3; k++) {
    w[k] /= sum;
  }
  if (p.falloff != 0.5f) {
    const float rr = clamp(p.falloff, 0.001f, 0.999f);
    for (int k = 0; k < 3; k++) {
      const float ga = (1.0f / rr - 2.0f) * (1.0f - 2.0f * w[k]);
      w[k] = (w[k] < 0.5f) ? w[k] / (ga + 1.0f) : (ga - w[k]) / (ga - 1.0f);
    }
    const float sum2 = w[0] + w[1] + w[2];
    for (int k = 0; k < 3; k++) {
      w[k] /= sum2;
    }
  }
  float3 gg = zero_float3();
  for (int k = 0; k < 3; k++) {
    const float d = dot(p.N, normals[k]);
    const float3 g = (d * p.N - normals[k]) / max(1e-8f, fabsf(d));
    gg += clamp(w[k], 0.0f, 1.0f) * g;
  }
  return normalize(p.N - gg);
}

/* Scalars are carried broadcast in all three lanes. */
float3 hexnm_evaluate(ShaderOutput *output, float u, float v);

float3 hexnm_input(ShaderNode *node, const char *name, const float u, const float v)
{
  ShaderInput *input = node->input(name);
  if (input == nullptr) {
    ADD_FAILURE() << "missing input " << name << " on " << node->type->name.string();
    return zero_float3();
  }
  if (input->link) {
    return hexnm_evaluate(input->link, u, v);
  }
  if (input->type() == SocketType::FLOAT) {
    const float value = node->get_float(input->socket_type);
    return make_float3(value, value, value);
  }
  return node->get_float3(input->socket_type);
}

float3 hexnm_evaluate(ShaderOutput *output, const float u, const float v)
{
  ShaderNode *node = output->parent;
  const string name = node->name.string();
  const string texcoord_suffix = ".hextile.texcoord";
  if (name.size() > texcoord_suffix.size() &&
      name.compare(name.size() - texcoord_suffix.size(), texcoord_suffix.size(), texcoord_suffix) == 0)
  {
    const float value = output->name() == "X" ? u : (output->name() == "Y" ? v : 0.0f);
    return make_float3(value, value, value);
  }
  if (dynamic_cast<ConvertNode *>(node) != nullptr) {
    return hexnm_evaluate(node->inputs[0]->link, u, v);
  }
  if (dynamic_cast<ImageTextureNode *>(node) != nullptr) {
    const float3 uv = hexnm_input(node, "Vector", u, v);
    return hexnm_texture(uv.x, uv.y);
  }
  if (dynamic_cast<SeparateXYZNode *>(node) != nullptr) {
    const float3 in = hexnm_input(node, "Vector", u, v);
    const float value = output->name() == "X" ? in.x : (output->name() == "Y" ? in.y : in.z);
    return make_float3(value, value, value);
  }
  if (dynamic_cast<CombineXYZNode *>(node) != nullptr) {
    return make_float3(hexnm_input(node, "X", u, v).x,
                       hexnm_input(node, "Y", u, v).x,
                       hexnm_input(node, "Z", u, v).x);
  }
  if (auto *math = dynamic_cast<MathNode *>(node)) {
    const float a = hexnm_input(node, "Value1", u, v).x;
    const float b = hexnm_input(node, "Value2", u, v).x;
    const float c = hexnm_input(node, "Value3", u, v).x;
    float r = 0.0f;
    switch (math->get_math_type()) {
      case NODE_MATH_ADD:
        r = a + b;
        break;
      case NODE_MATH_SUBTRACT:
        r = a - b;
        break;
      case NODE_MATH_MULTIPLY:
        r = a * b;
        break;
      case NODE_MATH_MATERIALX_DIVIDE:
        r = a / b;
        break;
      case NODE_MATH_FRACTION:
        r = a - floorf(a);
        break;
      case NODE_MATH_FLOOR:
        r = floorf(a);
        break;
      case NODE_MATH_GREATER_THAN:
        r = a > b ? 1.0f : 0.0f;
        break;
      case NODE_MATH_LESS_THAN:
        r = a < b ? 1.0f : 0.0f;
        break;
      case NODE_MATH_MATERIALX_SINE:
        r = sinf(a);
        break;
      case NODE_MATH_MATERIALX_COSINE:
        r = cosf(a);
        break;
      case NODE_MATH_POWER:
        r = powf(a, b);
        break;
      case NODE_MATH_MINIMUM:
        r = fminf(a, b);
        break;
      case NODE_MATH_MAXIMUM:
        r = fmaxf(a, b);
        break;
      case NODE_MATH_ABSOLUTE:
        r = fabsf(a);
        break;
      case NODE_MATH_MULTIPLY_ADD:
        r = a * b + c;
        break;
      default:
        ADD_FAILURE() << "unexpected math type " << int(math->get_math_type());
    }
    return make_float3(r, r, r);
  }
  if (auto *vmath = dynamic_cast<VectorMathNode *>(node)) {
    const float3 a = hexnm_input(node, "Vector1", u, v);
    const float3 b = hexnm_input(node, "Vector2", u, v);
    switch (vmath->get_math_type()) {
      case NODE_VECTOR_MATH_ADD:
        return a + b;
      case NODE_VECTOR_MATH_SUBTRACT:
        return a - b;
      case NODE_VECTOR_MATH_DIVIDE:
        return a / b;
      case NODE_VECTOR_MATH_SCALE:
        return a * hexnm_input(node, "Scale", u, v).x;
      case NODE_VECTOR_MATH_MULTIPLY_ADD:
        return a * b + hexnm_input(node, "Vector3", u, v);
      case NODE_VECTOR_MATH_CROSS_PRODUCT:
        return cross(a, b);
      case NODE_VECTOR_MATH_NORMALIZE:
        return normalize(a);
      case NODE_VECTOR_MATH_DOT_PRODUCT: {
        const float d = dot(a, b);
        return make_float3(d, d, d);
      }
      default:
        ADD_FAILURE() << "unexpected vector math type " << int(vmath->get_math_type());
    }
    return zero_float3();
  }
  ADD_FAILURE() << "unexpected node in hex normal network: " << node->type->name.string();
  return zero_float3();
}

materialx::Node hexnm_node(const HexNormalParams &p)
{
  materialx::Node hex{"Hex", "ND_hextilednormalmap_vector3"};
  hex.asset_inputs["file"] = p.textured ? "/nonexistent/hextile_normal.png" : "";
  hex.string_inputs["colorspace"] = "";
  hex.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  hex.vector2_inputs = {{"tiling", p.tiling},
                        {"rotationrange", p.rotation_range},
                        {"scalerange", p.scale_range},
                        {"offsetrange", p.offset_range}};
  hex.inputs = {{"rotation", p.rotation},
                {"scale", p.scale},
                {"offset", p.offset},
                {"falloff", p.falloff},
                {"strength", p.strength}};
  hex.int_inputs["flip_g"] = p.flip_g ? 1 : 0;
  hex.vector3_inputs = {
      {"default", p.default_value}, {"normal", p.N}, {"tangent", p.T}, {"bitangent", p.B}};
  hex.outputs["out"] = materialx::Type::Vector3;
  return hex;
}

materialx::Node hexnm_uv()
{
  materialx::Node uv{"UV", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  return uv;
}

}  // namespace

TEST(materialx_graph, hextilednormalmap_network_matches_mx_hextilednormalmap)
{
  for (const int variant : {0, 1, 2, 3}) {
    SCOPED_TRACE(variant);
    HexNormalParams p;
    p.textured = variant != 2;
    p.flip_g = variant == 1;
    p.falloff = variant == 3 ? 0.25f : 0.5f;
    p.strength = variant == 3 ? 1.0f : 0.8f;
    const materialx::Node uv = hexnm_uv();
    const materialx::Node hex = hexnm_node(p);
    ASSERT_TRUE(materialx::validate({{uv, hex}}));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{uv, hex}}, &graph, &error)) << error;
    ShaderNode *texcoord = nullptr;
    ShaderNode *result = nullptr;
    int images = 0;
    for (ShaderNode *node : graph.nodes) {
      texcoord = node->name == "Hex.hextile.texcoord" ? node : texcoord;
      result = node->name == "Hex" ? node : result;
      images += dynamic_cast<ImageTextureNode *>(node) != nullptr;
    }
    ASSERT_NE(texcoord, nullptr);
    ASSERT_NE(texcoord->input("Vector")->link, nullptr);
    ASSERT_NE(result, nullptr);
    ASSERT_NE(dynamic_cast<VectorMathNode *>(result), nullptr);
    EXPECT_EQ(images, p.textured ? 3 : 0);
    for (const float2 sample : {make_float2(0.1f, 0.2f),
                                make_float2(0.73f, 0.41f),
                                make_float2(-1.3f, 2.6f),
                                make_float2(0.5f, 0.5f),
                                make_float2(0.37f, 0.91f)})
    {
      SCOPED_TRACE(sample.x);
      const float3 expected = hexnm_reference(sample.x, sample.y, p);
      const float3 actual = hexnm_evaluate(result->output("Vector"), sample.x, sample.y);
      /* The shadertoy hash fracts products near 1e4 (see the hextiledimage
       * coordinate test): float re-association moves tile rotations and
       * offsets by ~1e-3; a wiring or sign error is O(0.1). */
      EXPECT_NEAR(actual.x, expected.x, 1e-2f);
      EXPECT_NEAR(actual.y, expected.y, 1e-2f);
      EXPECT_NEAR(actual.z, expected.z, 1e-2f);
      /* Guard against a degenerate fixture: the result is not just N. */
      EXPECT_GT(len(expected - normalize(p.N)), 2e-2f);
    }
  }
}

/* The textured form keeps every control a literal XOR a typed link;
 * a doubled or missing basis vector, a bad flip_g, a wrong-typed link or a
 * non-finite literal refuse. */
TEST(materialx_graph, hextilednormalmap_textured_validate_is_strict)
{
  materialx::Node n{"N", "ND_normal_vector3"};
  n.string_inputs["space"] = "world";
  n.outputs["out"] = materialx::Type::Vector3;
  const materialx::Node uv = hexnm_uv();
  materialx::Node hex = hexnm_node(HexNormalParams());
  hex.vector3_inputs.erase("normal");
  hex.links["normal"] = {"N", "out", materialx::Type::Vector3};
  EXPECT_TRUE(materialx::validate({{uv, n, hex}}));
  ShaderGraph graph;
  string error;
  EXPECT_TRUE(materialx::lower({{uv, n, hex}}, &graph, &error)) << error;

  materialx::Node both = hex;
  both.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 1.0f);
  EXPECT_FALSE(materialx::validate({{uv, n, both}}));
  materialx::Node missing = hex;
  missing.vector3_inputs.erase("tangent");
  EXPECT_FALSE(materialx::validate({{uv, n, missing}}));
  materialx::Node no_default = hex;
  no_default.vector3_inputs.erase("default");
  EXPECT_FALSE(materialx::validate({{uv, n, no_default}}));
  materialx::Node flip = hex;
  flip.int_inputs["flip_g"] = 2;
  EXPECT_FALSE(materialx::validate({{uv, n, flip}}));
  materialx::Node wrong_type = hex;
  wrong_type.inputs.erase("strength");
  wrong_type.links["strength"] = {"N", "out", materialx::Type::Vector3};
  EXPECT_FALSE(materialx::validate({{uv, n, wrong_type}}));
  materialx::Node nonfinite = hex;
  nonfinite.inputs["strength"] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::validate({{uv, n, nonfinite}}));
}

CCL_NAMESPACE_END
