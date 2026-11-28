/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CONVOLUTION family lowering tests, moved verbatim from
 * materialx_graph_test.cpp (phase 3.1 step-16 test carve-out):
 * zero-size blur identity and heighttonormal, including the
 * heighttonormal kernel-math oracle. Suite names are unchanged so
 * printed test names stay stable. */
#include "testing/testing.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "materialx/authority.h"
#include "materialx/graph.h"
#include "kernel/svm/noisetex.h"
#include "kernel/svm/voronoi.h"
#include "kernel/svm/white_noise.h"
#include "kernel/svm/materialx_blackbody.h"
#include "kernel/svm/materialx_cellnoise.h"
#include "kernel/svm/materialx_heighttonormal.h"
#include "kernel/svm/materialx_math.h"
#include "kernel/svm/materialx_noise.h"
#include "kernel/svm/map_range.h"
#include "kernel/svm/math.h"
#include "kernel/svm/color_util.h"
#include "device/device.h"
#include "scene/constant_fold.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/color.h"
#include "util/colorspace.h"
#include "util/image_metadata.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
void expect_materialx_color3_divide(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_divide_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

ShaderNode *materialx_multiply_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
void expect_materialx_color3_multiply(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_multiply_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_multiply_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

void expect_materialx_color3_component_edge(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b, NodeMathType operation)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_multiply_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_multiply_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), operation);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

/* FA lowering must retain each input component and the original scalar factor. */
void expect_materialx_vector_color_connection(ShaderInput *consumer, ShaderOutput *producer)
{
  ASSERT_NE(consumer->link, nullptr);
  auto *convert = dynamic_cast<ConvertNode *>(consumer->link->parent);
  ASSERT_NE(convert, nullptr);
  EXPECT_EQ(convert->special_type, SHADER_SPECIAL_TYPE_AUTOCONVERT);
  ASSERT_EQ(convert->inputs.size(), 1);
  ASSERT_EQ(convert->outputs.size(), 1);
  EXPECT_EQ(convert->inputs[0]->type(), SocketType::VECTOR);
  EXPECT_EQ(convert->outputs[0]->type(), SocketType::COLOR);
  EXPECT_EQ(convert->inputs[0]->link, producer);
  EXPECT_EQ(consumer->link, convert->outputs[0]);
}

void expect_materialx_vector_fa_multiply(ShaderGraph &graph, const string &name,
                                       const string &input_name, const int width,
                                       const float factor, const string &factor_source = "")
{
  auto *combine = dynamic_cast<CombineXYZNode *>(materialx_multiply_named_node(graph, name));
  auto *separate = dynamic_cast<SeparateXYZNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ShaderNode *input = materialx_multiply_named_node(graph, input_name);
  ASSERT_NE(combine, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(input, nullptr);
  expect_materialx_vector_color_connection(separate->input("Vector"), input->output("Vector"));
  for (int i = 0; i < width; ++i) {
    const char *axis = i == 0 ? "X" : i == 1 ? "Y" : "Z";
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + axis));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(math->input("Value1")->link, separate->output(axis));
    if (factor_source.empty()) {
      EXPECT_EQ(math->input("Value2")->link, nullptr);
      EXPECT_FLOAT_EQ(math->get_value2(), factor);
    }
    else {
      auto *scalar = dynamic_cast<ValueNode *>(materialx_multiply_named_node(graph, factor_source));
      ASSERT_NE(scalar, nullptr);
      EXPECT_FLOAT_EQ(scalar->get_value(), factor);
      EXPECT_EQ(math->input("Value2")->link, scalar->output("Value"));
    }
    EXPECT_EQ(combine->input(axis)->link, math->output("Value"));
  }
  if (width == 2) {
    EXPECT_EQ(combine->input("Z")->link, nullptr);
    EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
  }
}

/* Accurate MaterialX round is a source-preserving primitive graph. Check the
 * actual linked component result, rather than the retired native ROUND opcode. */
void expect_accurate_materialx_round_component(MathNode *result)
{
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(result->input("Value1")->link, nullptr);
  ASSERT_NE(result->input("Value2")->link, nullptr);
  MathNode *floor = dynamic_cast<MathNode *>(result->input("Value1")->link->parent);
  MathNode *step = dynamic_cast<MathNode *>(result->input("Value2")->link->parent);
  ASSERT_NE(floor, nullptr);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(result->input("Value1")->link, floor->output("Value"));
  EXPECT_EQ(result->input("Value2")->link, step->output("Value"));
  EXPECT_EQ(floor->name.string(), result->name.string() + ".nearest.floor");
  EXPECT_EQ(step->name.string(), result->name.string() + ".nearest.step");
  EXPECT_EQ(floor->get_math_type(), NODE_MATH_FLOOR);
  EXPECT_EQ(step->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(step->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(step->get_value1(), 1.0f);
  ASSERT_NE(step->input("Value2")->link, nullptr);
  MathNode *below = dynamic_cast<MathNode *>(step->input("Value2")->link->parent);
  ASSERT_NE(below, nullptr);
  EXPECT_EQ(step->input("Value2")->link, below->output("Value"));
  EXPECT_EQ(below->name.string(), result->name.string() + ".nearest.below_half");
  EXPECT_EQ(below->get_math_type(), NODE_MATH_LESS_THAN);
  EXPECT_EQ(below->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(below->get_value2(), 0.5f);
  ASSERT_NE(below->input("Value1")->link, nullptr);
  MathNode *fraction = dynamic_cast<MathNode *>(below->input("Value1")->link->parent);
  ASSERT_NE(fraction, nullptr);
  EXPECT_EQ(below->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(fraction->name.string(), result->name.string() + ".nearest.fraction");
  EXPECT_EQ(fraction->get_math_type(), NODE_MATH_FRACTION);
  EXPECT_EQ(floor->input("Value1")->link, fraction->input("Value1")->link);
  EXPECT_FLOAT_EQ(floor->get_value1(), fraction->get_value1());
  EXPECT_FLOAT_EQ(floor->get_value1(), result->get_value1());
}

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




TEST(materialx_graph, lowers_zero_size_blur_nodes_as_exact_identity)
{
  const TemporaryImage image_asset;
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_image_float";
  scalar.asset_inputs["file"] = image_asset.path();
  scalar.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4;
  color4.name = "Color4";
  color4.nodedef = "ND_image_color4";
  color4.asset_inputs["file"] = image_asset.path();
  color4.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector2;
  vector2.name = "Vector2";
  vector2.nodedef = "ND_constant_vector2";
  vector2.vector2_inputs["value"] = make_float2(0.4f, 0.5f);
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "Vector3";
  vector3.nodedef = "ND_constant_vector3";
  vector3.vector3_inputs["value"] = make_float3(0.6f, 0.7f, 0.8f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector4;
  vector4.name = "Vector4";
  vector4.nodedef = "ND_constant_vector4";
  vector4.vector4_inputs["value"] = make_float4(0.9f, 1.0f, 1.1f, 1.2f);
  vector4.outputs["out"] = materialx::Type::Vector4;

  struct Case {
    const char *name;
    const char *nodedef;
    const char *source;
    materialx::Type type;
  } cases[] = {{"BlurFloat", "ND_blur_float", "Scalar", materialx::Type::Float},
               {"BlurColor3", "ND_blur_color3", "Color", materialx::Type::Color3},
               {"BlurColor4", "ND_blur_color4", "Color4", materialx::Type::Color4},
               {"BlurVector2", "ND_blur_vector2", "Vector2", materialx::Type::Vector2},
               {"BlurVector3", "ND_blur_vector3", "Vector3", materialx::Type::Vector3},
               {"BlurVector4", "ND_blur_vector4", "Vector4", materialx::Type::Vector4}};

  materialx::Graph source;
  source.nodes = {uv, scalar, color, color4, vector2, vector3, vector4};
  for (const Case &test : cases) {
    materialx::Node blur;
    blur.name = test.name;
    blur.nodedef = test.nodedef;
    blur.links["in"] = {test.source, "out", test.type};
    blur.inputs["size"] = 0.0f;
    blur.string_inputs["filtertype"] = "gaussian";
    blur.outputs["out"] = test.type;
    source.nodes.push_back(std::move(blur));
  }

  materialx::Node color4_to_color3;
  color4_to_color3.name = "Color4ToColor3";
  color4_to_color3.nodedef = "ND_convert_color4_color3";
  color4_to_color3.links["in"] = {"BlurColor4", "out", materialx::Type::Color4};
  color4_to_color3.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(color4_to_color3));

  materialx::Node vector3_to_color3;
  vector3_to_color3.name = "Vector3ToColor3";
  vector3_to_color3.nodedef = "ND_convert_vector3_color3";
  vector3_to_color3.links["in"] = {"BlurVector3", "out", materialx::Type::Vector3};
  vector3_to_color3.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(vector3_to_color3));

  materialx::Node vector4_to_color3;
  vector4_to_color3.name = "Vector4ToColor3";
  vector4_to_color3.nodedef = "ND_convert_vector4_color3";
  vector4_to_color3.links["in"] = {"BlurVector4", "out", materialx::Type::Vector4};
  vector4_to_color3.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(vector4_to_color3));

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_weight"] = {"BlurFloat", "out", materialx::Type::Float};
  surface.links["base_color"] = {"BlurColor3", "out", materialx::Type::Color3};
  surface.links["emission_color"] = {"Vector3ToColor3", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  PrincipledBsdfNode *principled = dynamic_cast<PrincipledBsdfNode *>(lowered.at("Surface"));
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(lowered.find("Surface.base_weight_delta"), lowered.end());
  EXPECT_NE(principled->input("Base Weight")->link, nullptr);
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
  EXPECT_NE(principled->input("Base Color")->link, nullptr);
  EXPECT_NE(lowered.at("Vector3ToColor3.separate")->input("Vector")->link, nullptr);
  EXPECT_NE(lowered.at("Vector4ToColor3.separate")->input("Vector")->link, nullptr);
  EXPECT_EQ(lowered.find("BlurFloat"), lowered.end());
  EXPECT_EQ(lowered.find("BlurColor3"), lowered.end());
  EXPECT_EQ(lowered.find("BlurVector3"), lowered.end());
  EXPECT_EQ(lowered.find("BlurVector4"), lowered.end());
  EXPECT_TRUE(materialx::validate(source));
}

TEST(materialx_graph, validates_extract_vector4_w_from_zero_size_blur)
{
  materialx::Node vector4;
  vector4.name = "Vector4";
  vector4.nodedef = "ND_constant_vector4";
  vector4.vector4_inputs["value"] = make_float4(0.9f, 1.0f, 1.1f, 1.2f);
  vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node blur;
  blur.name = "BlurVector4";
  blur.nodedef = "ND_blur_vector4";
  blur.links["in"] = {"Vector4", "out", materialx::Type::Vector4};
  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract;
  extract.name = "BlurVector4W";
  extract.nodedef = "ND_extract_vector4";
  extract.links["in"] = {"BlurVector4", "out", materialx::Type::Vector4};
  extract.int_inputs["index"] = 3;
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {vector4, blur, extract};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  EXPECT_EQ(lowered.find("BlurVector4W"), lowered.end());
  EXPECT_NE(lowered.find("Vector4.W"), lowered.end());
  EXPECT_EQ(lowered.find("BlurVector4.W"), lowered.end());
}

TEST(materialx_graph, lowers_constant_heighttonormal_to_flat_normal)
{
  materialx::Node height;
  height.name = "HeightToNormal";
  height.nodedef = "ND_heighttonormal_vector3";
  height.inputs["in"] = 0.25f;
  height.inputs["scale"] = 2.0f;
  height.vector2_inputs["texcoord"] = make_float2(0.5f, 0.25f);
  height.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{height}}, &graph));

  CombineXYZNode *flat = nullptr;
  for (ShaderNode *node : graph.nodes) {
    flat = node->name == "HeightToNormal" ? dynamic_cast<CombineXYZNode *>(node) : flat;
  }
  ASSERT_NE(flat, nullptr);
  EXPECT_FLOAT_EQ(flat->get_x(), 0.5f);
  EXPECT_FLOAT_EQ(flat->get_y(), 0.5f);
  EXPECT_FLOAT_EQ(flat->get_z(), 1.0f);
}

TEST(materialx_graph, connected_fractal_heighttonormal_keeps_height_and_uv_derivatives)
{
  /* Countertop source motif: fractal height, an implicit UV0 coordinate, then
   * the encoded tangent-space normal consumed by ND_normalmap_float. A flat
   * CombineXYZ or a fixed-distance Bump is not equivalent on its UV mesh. */
  materialx::Node position{"Position", "ND_position_vector3"};
  position.string_inputs["space"] = "object";
  position.outputs["out"] = materialx::Type::Vector3;

  materialx::Node position_scale{"PositionScale", "ND_multiply_vector3"};
  position_scale.links["in1"] = {"Position", "out", materialx::Type::Vector3};
  position_scale.vector3_inputs["in2"] = make_float3(18.0f, 18.0f, 18.0f);
  position_scale.outputs["out"] = materialx::Type::Vector3;

  materialx::Node fractal{"Height", "ND_fractal3d_float"};
  fractal.links["position"] = {"PositionScale", "out", materialx::Type::Vector3};
  fractal.inputs["amplitude"] = 0.0002f;
  fractal.inputs["lacunarity"] = 2.0f;
  fractal.inputs["diminish"] = 0.5f;
  fractal.int_inputs["octaves"] = 7;
  fractal.outputs["out"] = materialx::Type::Float;

  materialx::Node uv{"UV0", "ND_texcoord_vector2"};
  uv.int_inputs["index"] = 0;
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"Height", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.inputs["scale"] = 1.0f;
  height.outputs["out"] = materialx::Type::Vector3;

  materialx::Node normalmap{"NormalMap", "ND_normalmap_float"};
  normalmap.links["in"] = {"HeightToNormal", "out", materialx::Type::Vector3};
  normalmap.inputs["scale"] = 1.0f;
  normalmap.outputs["out"] = materialx::Type::Vector3;

  materialx::Graph source{{position, position_scale, fractal, uv, height, normalmap}};
  ASSERT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  ShaderNode *lowered_height = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "HeightToNormal") {
      lowered_height = node;
    }
  }
  ASSERT_NE(lowered_height, nullptr);
  EXPECT_EQ(dynamic_cast<CombineXYZNode *>(lowered_height), nullptr);
  EXPECT_EQ(dynamic_cast<BumpNode *>(lowered_height), nullptr);
  auto *native_height = dynamic_cast<MaterialXHeightToNormalNode *>(lowered_height);
  ASSERT_NE(native_height, nullptr);
  EXPECT_FLOAT_EQ(native_height->get_scale(), 1.0f);
  ASSERT_NE(native_height->input("Height")->link, nullptr);
  EXPECT_EQ(native_height->input("Height")->link->parent->name, "Height");
  ASSERT_NE(native_height->input("Texcoord")->link, nullptr);
  ShaderNode *uv_conversion = native_height->input("Texcoord")->link->parent;
  EXPECT_EQ(uv_conversion->name, "convert_point_to_vector");
  ASSERT_NE(uv_conversion->inputs[0]->link, nullptr);
  EXPECT_EQ(uv_conversion->inputs[0]->link->parent->name, "UV0");
  /* The encoded heighttonormal normal is in UV axes, so the
   * normal map runs on the stock UV-tangent path (Tworld/Bworld), not the
   * barycentric dPdu/dPdv frame of the former MaterialX-only node. */
  NormalMapNode *native_normalmap = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "NormalMap") {
      native_normalmap = dynamic_cast<NormalMapNode *>(node);
    }
    EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
  }
  ASSERT_NE(native_normalmap, nullptr);
  EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_TRUE(native_normalmap->get_attribute().empty());
  EXPECT_FLOAT_EQ(native_normalmap->get_strength(), 1.0f);
  ASSERT_NE(native_normalmap->input("Color")->link, nullptr);
  ShaderNode *color_conversion = native_normalmap->input("Color")->link->parent;
  EXPECT_EQ(color_conversion->name, "convert_vector_to_color");
  ASSERT_NE(color_conversion->inputs[0]->link, nullptr);
  EXPECT_EQ(color_conversion->inputs[0]->link, native_height->output("Vector"));
}

TEST(materialx_graph, amber_two_unified_noises_lower_as_connected_heighttonormal)
{
  materialx::Node rest{"Rest", "ND_geompropvalue_vector3"};
  rest.string_inputs["geomprop"] = "rest";
  rest.fallback_vector3_inputs["out"] = zero_float3();
  rest.outputs["out"] = materialx::Type::Vector3;

  const auto noise = [](const char *name, const float frequency, const int octaves) {
    materialx::Node node{name, "ND_unifiednoise3d_float"};
    node.links["position"] = {"Rest", "out", materialx::Type::Vector3};
    node.inputs = {{"jitter", 1.0f},
                   {"outmin", 0.0f},
                   {"outmax", 1.0f},
                   {"lacunarity", 2.0f},
                   {"diminish", 0.5f}};
    node.int_inputs = {{"clampoutput", 0}, {"octaves", octaves}, {"type", 3}, {"style", 0}};
    node.vector3_inputs["freq"] = make_float3(frequency);
    node.vector3_inputs["offset"] = zero_float3();
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  materialx::Node fine = noise("Fine", 240.0f, 3);
  materialx::Node broad = noise("Broad", 5.0f, 4);
  materialx::Node fine_height{"FineHeight", "ND_multiply_float"};
  fine_height.links["in1"] = {"Fine", "out", materialx::Type::Float};
  fine_height.inputs["in2"] = 4.0e-7f;
  fine_height.outputs["out"] = materialx::Type::Float;
  materialx::Node broad_height{"BroadHeight", "ND_multiply_float"};
  broad_height.links["in1"] = {"Broad", "out", materialx::Type::Float};
  broad_height.inputs["in2"] = 3.0e-5f;
  broad_height.outputs["out"] = materialx::Type::Float;
  materialx::Node height_sum{"HeightSum", "ND_add_float"};
  height_sum.links["in1"] = {"FineHeight", "out", materialx::Type::Float};
  height_sum.links["in2"] = {"BroadHeight", "out", materialx::Type::Float};
  height_sum.outputs["out"] = materialx::Type::Float;
  materialx::Node uv{"UV0", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"HeightSum", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.inputs["scale"] = 1.0f;
  height.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normal{"NormalMap", "ND_normalmap_float"};
  normal.links["in"] = {"HeightToNormal", "out", materialx::Type::Vector3};
  normal.inputs["scale"] = 1.0f;
  normal.outputs["out"] = materialx::Type::Vector3;

  materialx::Graph source{{rest, fine, broad, fine_height, broad_height, height_sum, uv, height,
                           normal}};
  EXPECT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  string error;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MaterialXHeightToNormalNode *native_height = nullptr;
  NormalMapNode *native_normal = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_height = node->name == "HeightToNormal" ?
                        dynamic_cast<MaterialXHeightToNormalNode *>(node) :
                        native_height;
    native_normal = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) :
                                                  native_normal;
    EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
  }
  ASSERT_NE(native_height, nullptr);
  ASSERT_NE(native_normal, nullptr);
  /* Stock UV-tangent frame (see the countertop test above). */
  EXPECT_EQ(native_normal->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_TRUE(native_normal->get_attribute().empty());
  ASSERT_NE(native_height->input("Height")->link, nullptr);
  EXPECT_EQ(native_height->input("Height")->link->parent->name, "HeightSum");
}

TEST(materialx_graph, reader_shaped_fractal_heighttonormal_uses_implicit_uv0)
{
  /* USDShade reading rewrites both authored texcoord index 0 and an implicit
   * texcoord to geompropvalue with an empty name (the standard UV layer). */
  materialx::Node position{"Position", "ND_position_vector3"};
  position.string_inputs["space"] = "object";
  position.outputs["out"] = materialx::Type::Vector3;

  materialx::Node position_scale{"PositionScale", "ND_multiply_vector3"};
  position_scale.links["in1"] = {"Position", "out", materialx::Type::Vector3};
  position_scale.vector3_inputs["in2"] = make_float3(18.0f);
  position_scale.outputs["out"] = materialx::Type::Vector3;

  materialx::Node fractal{"Height", "ND_fractal3d_float"};
  fractal.links["position"] = {"PositionScale", "out", materialx::Type::Vector3};
  fractal.inputs["amplitude"] = 0.0002f;
  fractal.inputs["lacunarity"] = 2.0f;
  fractal.inputs["diminish"] = 0.5f;
  fractal.int_inputs["octaves"] = 7;
  fractal.outputs["out"] = materialx::Type::Float;

  materialx::Node uv{"UV0", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"Height", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.inputs["scale"] = 1.0f;
  height.outputs["out"] = materialx::Type::Vector3;

  materialx::Graph source{{position, position_scale, fractal, uv, height}};
  ASSERT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  MaterialXHeightToNormalNode *native_height = nullptr;
  UVMapNode *native_uv = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "HeightToNormal") {
      native_height = dynamic_cast<MaterialXHeightToNormalNode *>(node);
    }
    if (node->name == "UV0") {
      native_uv = dynamic_cast<UVMapNode *>(node);
    }
  }
  ASSERT_NE(native_height, nullptr);
  ASSERT_NE(native_uv, nullptr);
  EXPECT_EQ(native_uv->get_attribute(), ustring(""));
  ASSERT_NE(native_height->input("Height")->link, nullptr);
  EXPECT_EQ(native_height->input("Height")->link->parent->name, "Height");
  ASSERT_NE(native_height->input("Texcoord")->link, nullptr);
  ShaderNode *uv_conversion = native_height->input("Texcoord")->link->parent;
  ASSERT_NE(uv_conversion->inputs[0]->link, nullptr);
  EXPECT_EQ(uv_conversion->inputs[0]->link->parent, native_uv);
}

TEST(materialx_graph, heighttonormal_matches_materialx_cross_and_mirrored_uv_oracle)
{
  /* Analytic screen derivatives are used here so that this oracle tests the
   * MaterialX cross/flip/encode operation separately from fractal noise. */
  const float2 dH = make_float2(4.0f, 5.0f);
  const float2 dUVdx = make_float2(2.0f, 0.0f);
  const float2 dUVdy = make_float2(0.0f, 3.0f);
  const float3 positive = materialx_heighttonormal(dH, dUVdx, dUVdy, 2.0f);
  const float3 expected_positive =
      normalize(make_float3(-1.5f, -1.25f, 6.0f)) * 0.5f + make_float3(0.5f);
  EXPECT_NEAR(positive.x, expected_positive.x, 1.0e-6f);
  EXPECT_NEAR(positive.y, expected_positive.y, 1.0e-6f);
  EXPECT_NEAR(positive.z, expected_positive.z, 1.0e-6f);

  const float3 mirrored = materialx_heighttonormal(
      dH, make_float2(-2.0f, 0.0f), dUVdy, 2.0f);
  const float3 expected_mirrored =
      normalize(make_float3(1.5f, -1.25f, 6.0f)) * 0.5f + make_float3(0.5f);
  EXPECT_NEAR(mirrored.x, expected_mirrored.x, 1.0e-6f);
  EXPECT_NEAR(mirrored.y, expected_mirrored.y, 1.0e-6f);
  EXPECT_NEAR(mirrored.z, expected_mirrored.z, 1.0e-6f);

  EXPECT_EQ(materialx_heighttonormal(dH, zero_float2(), zero_float2(), 2.0f),
            make_float3(0.5f, 0.5f, 1.0f));

  /* MaterialX GenOSL's M_FLOAT_EPS is 1e-8. This Jacobian has a cross
   * magnitude between that threshold and C++ FLT_EPSILON. */
  const float3 near_degenerate = materialx_heighttonormal(
      make_float2(0.0008f, 0.0f),
      make_float2(0.00005f, 0.0f),
      make_float2(0.0f, 0.001f),
      1.0f);
  const float3 expected_near_degenerate =
      normalize(make_float3(-1.0f, 0.0f, 1.0f)) * 0.5f + make_float3(0.5f);
  EXPECT_NEAR(near_degenerate.x, expected_near_degenerate.x, 1.0e-6f);
  EXPECT_NEAR(near_degenerate.y, expected_near_degenerate.y, 1.0e-6f);
  EXPECT_NEAR(near_degenerate.z, expected_near_degenerate.z, 1.0e-6f);
}

TEST(materialx_graph, rejects_connected_height_without_supported_derivative_chain)
{
  /* A literal ND_constant_float height is now admitted (exact flat
   * normal); a varying source without a supported derivative chain is not. */
  materialx::Node value{"HeightValue", "ND_geompropvalue_float"};
  value.string_inputs["geomprop"] = "height";
  value.outputs["out"] = materialx::Type::Float;
  materialx::Node uv{"UV0", "ND_texcoord_vector2"};
  uv.int_inputs["index"] = 0;
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"HeightValue", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.inputs["scale"] = 1.0f;
  height.outputs["out"] = materialx::Type::Vector3;
  const materialx::Graph source{{value, uv, height}};
  EXPECT_FALSE(materialx::validate(source));

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t node_count = graph.nodes.size();
  string error;
  EXPECT_FALSE(materialx::lower(source, &graph, &error));
  EXPECT_EQ(graph.nodes.size(), node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  EXPECT_NE(error.find("HeightToNormal"), string::npos) << error;
}

TEST(materialx_graph, lowers_zero_size_literal_blurs_as_seeded_identity_nodes)
{
  materialx::Graph source;
  const auto add_blur = [&](const char *name, const char *nodedef, const materialx::Type type) {
    materialx::Node blur;
    blur.name = name;
    blur.nodedef = nodedef;
    blur.inputs["size"] = 0.0f;
    blur.string_inputs["filtertype"] = "box";
    blur.outputs["out"] = type;
    switch (type) {
      case materialx::Type::Float:
        blur.inputs["in"] = 0.25f;
        break;
      case materialx::Type::Color3:
        blur.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
        break;
      case materialx::Type::Color4:
        blur.float4_inputs["in"] = make_float4(0.4f, 0.5f, 0.6f, 0.7f);
        break;
      case materialx::Type::Vector2:
        blur.vector2_inputs["in"] = make_float2(0.8f, 0.9f);
        break;
      case materialx::Type::Vector3:
        blur.vector3_inputs["in"] = make_float3(1.0f, 1.1f, 1.2f);
        break;
      case materialx::Type::Vector4:
        blur.vector4_inputs["in"] = make_float4(1.3f, 1.4f, 1.5f, 1.6f);
        break;
      default:
        break;
    }
    source.nodes.push_back(std::move(blur));
  };
  add_blur("BlurFloat", "ND_blur_float", materialx::Type::Float);
  add_blur("BlurColor3", "ND_blur_color3", materialx::Type::Color3);
  add_blur("BlurColor4", "ND_blur_color4", materialx::Type::Color4);
  add_blur("BlurVector2", "ND_blur_vector2", materialx::Type::Vector2);
  add_blur("BlurVector3", "ND_blur_vector3", materialx::Type::Vector3);
  add_blur("BlurVector4", "ND_blur_vector4", materialx::Type::Vector4);

  EXPECT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_FLOAT_EQ(static_cast<ValueNode *>(nodes["BlurFloat"])->get_value(), 0.25f);
  EXPECT_FLOAT_EQ(static_cast<ColorNode *>(nodes["BlurColor3"])->get_value().z, 0.3f);
  EXPECT_FLOAT_EQ(static_cast<CombineColorNode *>(nodes["BlurColor4"])->get_b(), 0.6f);
  EXPECT_FLOAT_EQ(static_cast<ValueNode *>(nodes["BlurColor4.Alpha"])->get_value(), 0.7f);
  EXPECT_FLOAT_EQ(static_cast<CombineXYZNode *>(nodes["BlurVector2"])->get_y(), 0.9f);
  EXPECT_FLOAT_EQ(static_cast<CombineXYZNode *>(nodes["BlurVector3"])->get_z(), 1.2f);
  EXPECT_FLOAT_EQ(static_cast<CombineXYZNode *>(nodes["BlurVector4"])->get_z(), 1.5f);
  EXPECT_FLOAT_EQ(static_cast<ValueNode *>(nodes["BlurVector4.W"])->get_value(), 1.6f);
}

TEST(materialx_graph, lowers_extract_alpha_from_connected_zero_size_blur)
{
  materialx::Node constant;
  constant.name = "Color4Input";
  constant.nodedef = "ND_constant_color4";
  constant.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  constant.outputs["out"] = materialx::Type::Color4;

  materialx::Node blur;
  blur.name = "BlurColor4";
  blur.nodedef = "ND_blur_color4";
  blur.links["in"] = {"Color4Input", "out", materialx::Type::Color4};
  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract;
  extract.name = "ExtractAlpha";
  extract.nodedef = "ND_extract_color4";
  extract.links["in"] = {"BlurColor4", "out", materialx::Type::Color4};
  extract.int_inputs["index"] = 3;
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node consumer;
  consumer.name = "AlphaConsumer";
  consumer.nodedef = "ND_add_float";
  consumer.links["in1"] = {"ExtractAlpha", "out", materialx::Type::Float};
  consumer.inputs["in2"] = 0.25f;
  consumer.outputs["out"] = materialx::Type::Float;

  materialx::Graph source{{constant, blur, extract, consumer}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  ValueNode *source_alpha = nullptr;
  MathNode *add = nullptr;
  for (ShaderNode *node : graph.nodes) {
    source_alpha = node->name == "Color4Input.Alpha" ? dynamic_cast<ValueNode *>(node) :
                                                    source_alpha;
    add = node->name == "AlphaConsumer" ? dynamic_cast<MathNode *>(node) : add;
  }
  ASSERT_NE(source_alpha, nullptr);
  EXPECT_FLOAT_EQ(source_alpha->get_value(), 0.4f);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(add->input("Value1")->link, nullptr);
  EXPECT_EQ(add->input("Value1")->link->parent, source_alpha);
}

TEST(materialx_graph, rejects_nonzero_blur_and_heighttonormal_without_mutating_destination)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node blur;
  blur.name = "Blur";
  blur.nodedef = "ND_blur_float";
  blur.inputs["in"] = 0.25f;
  blur.inputs["size"] = 1.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = materialx::Type::Float;
  expect_rejected({{blur}});

  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "triangle";
  expect_rejected({{blur}});

  materialx::Node height_value;
  height_value.name = "HeightValue";
  height_value.nodedef = "ND_constant_float";
  height_value.inputs["value"] = 0.25f;
  height_value.outputs["out"] = materialx::Type::Float;

  materialx::Node height;
  height.name = "HeightToNormal";
  height.nodedef = "ND_heighttonormal_vector3";
  height.links["in"] = {"HeightValue", "out", materialx::Type::Float};
  height.inputs["scale"] = 1.0f;
  height.vector2_inputs["texcoord"] = make_float2(0.5f, 0.25f);
  height.outputs["out"] = materialx::Type::Vector3;
  expect_rejected({{height_value, height}});
}

/* Dynamic-observer contract: height is one UV0
 * component through ND_extract_vector2 and scale is a connected float. The
 * native node receives the live scale on its Scale socket and the height via
 * the derivative-capable SeparateXYZ of the UVMap. */
TEST(materialx_graph, heighttonormal_accepts_connected_scale_and_extracted_uv_height)
{
  materialx::Node uv{"UV0", "ND_texcoord_vector2"};
  uv.int_inputs["index"] = 0;
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node extract{"Component", "ND_extract_vector2"};
  extract.links["in"] = {"UV0", "out", materialx::Type::Vector2};
  extract.int_inputs["index"] = 0;
  extract.outputs["out"] = materialx::Type::Float;
  materialx::Node scale{"HeightScale", "ND_geompropvalue_float"};
  scale.string_inputs["geomprop"] = "height_scale";
  scale.outputs["out"] = materialx::Type::Float;
  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"Component", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.links["scale"] = {"HeightScale", "out", materialx::Type::Float};
  height.outputs["out"] = materialx::Type::Vector3;
  const materialx::Graph source{{uv, extract, scale, height}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  MaterialXHeightToNormalNode *native = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "HeightToNormal") {
      native = dynamic_cast<MaterialXHeightToNormalNode *>(node);
    }
  }
  ASSERT_NE(native, nullptr);
  ASSERT_NE(native->input("Scale")->link, nullptr);
  EXPECT_EQ(native->input("Scale")->link->parent->name, "HeightScale");
  ASSERT_NE(native->input("Height")->link, nullptr);
  EXPECT_EQ(native->input("Height")->link->parent->name, "Component");
  EXPECT_NE(dynamic_cast<SeparateXYZNode *>(native->input("Height")->link->parent), nullptr);
  EXPECT_EQ(native->input("Height")->link, native->input("Height")->link->parent->output("X"));

  /* Literal XOR link for scale; extract must read a UV0 node. */
  materialx::Node both = height;
  both.inputs["scale"] = 2.0f;
  EXPECT_FALSE(materialx::validate({{uv, extract, scale, both}}));
  materialx::Node other_extract = extract;
  other_extract.links["in"] = {"Other", "out", materialx::Type::Vector2};
  materialx::Node other{"Other", "ND_constant_vector2"};
  other.vector2_inputs["value"] = make_float2(0.5f, 0.5f);
  other.outputs["out"] = materialx::Type::Vector2;
  EXPECT_FALSE(materialx::validate({{uv, other, other_extract, scale, height}}));
}

CCL_NAMESPACE_END
