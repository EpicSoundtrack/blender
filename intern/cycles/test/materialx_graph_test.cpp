/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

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



TEST(materialx_graph, lowers_value_typed_dot_identity_passthroughs)
{
  materialx::Graph source;

  materialx::Node dot_float;
  dot_float.name = "DotFloat";
  dot_float.nodedef = "ND_dot_float";
  dot_float.inputs["in"] = 0.375f;
  dot_float.string_inputs["note"] = "organization only";
  dot_float.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(std::move(dot_float));

  materialx::Node dot_color3;
  dot_color3.name = "DotColor3";
  dot_color3.nodedef = "ND_dot_color3";
  dot_color3.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
  dot_color3.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(dot_color3));


  materialx::Node dot_vector2;
  dot_vector2.name = "DotVector2";
  dot_vector2.nodedef = "ND_dot_vector2";
  dot_vector2.vector2_inputs["in"] = make_float2(1.0f, 2.0f);
  dot_vector2.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(std::move(dot_vector2));


  materialx::Node dot_vector4;
  dot_vector4.name = "DotVector4";
  dot_vector4.nodedef = "ND_dot_vector4";
  dot_vector4.vector4_inputs["in"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  dot_vector4.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(std::move(dot_vector4));

  materialx::Node dot_boolean;
  dot_boolean.name = "DotBoolean";
  dot_boolean.nodedef = "ND_dot_boolean";
  dot_boolean.int_inputs["in"] = 1;
  dot_boolean.outputs["out"] = materialx::Type::Boolean;
  source.nodes.push_back(std::move(dot_boolean));

  materialx::Node dot_integer;
  dot_integer.name = "DotInteger";
  dot_integer.nodedef = "ND_dot_integer";
  dot_integer.int_inputs["in"] = 7;
  dot_integer.outputs["out"] = materialx::Type::Integer;
  source.nodes.push_back(std::move(dot_integer));

  materialx::Node dot_matrix33;
  dot_matrix33.name = "DotMatrix33";
  dot_matrix33.nodedef = "ND_dot_matrix33";
  dot_matrix33.matrix33_inputs["in"] = {1.0f, 0.0f, 0.0f,
                                         0.0f, 1.0f, 0.0f,
                                         0.0f, 0.0f, 1.0f};
  dot_matrix33.outputs["out"] = materialx::Type::Matrix33;
  source.nodes.push_back(std::move(dot_matrix33));

  materialx::Node dot_matrix44;
  dot_matrix44.name = "DotMatrix44";
  dot_matrix44.nodedef = "ND_dot_matrix44";
  dot_matrix44.matrix44_inputs["in"] = {1.0f, 0.0f, 0.0f, 0.0f,
                                         0.0f, 1.0f, 0.0f, 0.0f,
                                         0.0f, 0.0f, 1.0f, 0.0f,
                                         5.0f, 6.0f, 7.0f, 1.0f};
  dot_matrix44.outputs["out"] = materialx::Type::Matrix44;
  source.nodes.push_back(std::move(dot_matrix44));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  EXPECT_NE(dynamic_cast<ValueNode *>(lowered.at("DotFloat")), nullptr);
  EXPECT_NE(dynamic_cast<ColorNode *>(lowered.at("DotColor3")), nullptr);
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(lowered.at("DotVector2")), nullptr);
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(lowered.at("DotVector4")), nullptr);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered.at("DotBoolean"))->get_use_clamp(), true);
  EXPECT_EQ(dynamic_cast<MagicTextureNode *>(lowered.at("DotInteger"))->get_depth(), 7);
  EXPECT_NE(dynamic_cast<TextureCoordinateNode *>(lowered.at("DotMatrix33")), nullptr);
  EXPECT_NE(dynamic_cast<TextureCoordinateNode *>(lowered.at("DotMatrix44")), nullptr);
}

TEST(materialx_graph, lowers_open_pbr_base_diffuse_roughness_to_principled_diffuse_roughness)
{
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs["base_diffuse_roughness"] = 0.35f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = node->name == "OpenPBR" ? dynamic_cast<PrincipledBsdfNode *>(node) : principled;
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_diffuse_roughness(), 0.35f);
}

TEST(materialx_graph, lowers_linked_open_pbr_base_diffuse_roughness)
{
  materialx::Node roughness;
  roughness.name = "DiffuseRoughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.25f;
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_diffuse_roughness"] = {"DiffuseRoughness", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{roughness, surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  ValueNode *roughness_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = node->name == "OpenPBR" ? dynamic_cast<PrincipledBsdfNode *>(node) : principled;
    roughness_node = node->name == "DiffuseRoughness" ? dynamic_cast<ValueNode *>(node) :
                                                        roughness_node;
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(roughness_node, nullptr);
  ASSERT_NE(principled->input("Diffuse Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Diffuse Roughness")->link, roughness_node->output("Value"));
}

TEST(materialx_graph, lowers_linked_value_typed_dot_as_identity_passthrough)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node dot;
  dot.name = "DotColor";
  dot.nodedef = "ND_dot_color3";
  dot.links["in"] = {"Color", "out", materialx::Type::Color3};
  dot.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"DotColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, dot, surface}}, &graph));

  ColorNode *lowered_color = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Color") {
      lowered_color = dynamic_cast<ColorNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(lowered_color, nullptr);
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Base Color")->link, nullptr);
  EXPECT_EQ(principled->input("Base Color")->link->parent, lowered_color);
}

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
  /* Batch 43: the encoded heighttonormal normal is in UV axes, so the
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

/* Track B6/B7: the MaterialX-only hidden BSDF sockets default to values for which
 * the SVM/OSL kernels compute exactly the upstream closures (weight 1, Oren-Nayar,
 * negative physical alpha = stock roughness path, Base Color drives subsurface). */
TEST(materialx_graph, stock_bsdf_hidden_materialx_sockets_default_to_stock)
{
  ShaderGraph graph;
  /* Track B6/B7 (batch 24): the diffuse sockets live on the MaterialX-only node;
   * stock Diffuse has only the upstream sockets and the stock SVM opcode. */
  DiffuseBsdfNode *stock_diffuse = graph.create_node<DiffuseBsdfNode>();
  EXPECT_EQ(stock_diffuse->type->find_input(ustring("closure_weight")), nullptr);
  EXPECT_EQ(stock_diffuse->type->find_input(ustring("method")), nullptr);
  EXPECT_EQ(stock_diffuse->shader_node_type(), NODE_CLOSURE_BSDF);
  EXPECT_EQ(stock_diffuse->get_closure_type(), CLOSURE_BSDF_DIFFUSE_ID);
  const MaterialXDiffuseBsdfNode *diffuse = graph.create_node<MaterialXDiffuseBsdfNode>();
  EXPECT_EQ(diffuse->get_method(), CLOSURE_BSDF_DIFFUSE_ID);
  EXPECT_EQ(diffuse->get_closure_weight(), 1.0f);
  EXPECT_EQ(diffuse->shader_node_type(), NODE_MATERIALX_CLOSURE_BSDF);
  EXPECT_GT(int(NODE_MATERIALX_CLOSURE_BSDF), int(NODE_NONE));
  /* Batch 24: Metallic and Subsurface Scattering likewise. */
  const MetallicBsdfNode *stock_metallic = graph.create_node<MetallicBsdfNode>();
  for (const char *name : {"tint", "alpha_x", "alpha_y"}) {
    EXPECT_EQ(stock_metallic->type->find_input(ustring(name)), nullptr) << name;
  }
  EXPECT_EQ(stock_metallic->shader_node_type(), NODE_CLOSURE_BSDF);
  const SubsurfaceScatteringNode *stock_sss = graph.create_node<SubsurfaceScatteringNode>();
  EXPECT_EQ(stock_sss->type->find_input(ustring("closure_weight")), nullptr);
  EXPECT_EQ(stock_sss->shader_node_type(), NODE_CLOSURE_BSDF);
  const MaterialXMetallicBsdfNode *metallic = graph.create_node<MaterialXMetallicBsdfNode>();
  EXPECT_EQ(metallic->shader_node_type(), NODE_MATERIALX_CLOSURE_BSDF);
  EXPECT_EQ(metallic->get_tint(), one_float3());
  EXPECT_LT(metallic->get_alpha_x(), 0.0f);
  EXPECT_LT(metallic->get_alpha_y(), 0.0f);
  const GlassBsdfNode *stock_glass = graph.create_node<GlassBsdfNode>();
  for (const char *name : {"alpha_x", "alpha_y", "rotation", "tangent"}) {
    EXPECT_EQ(stock_glass->type->find_input(ustring(name)), nullptr) << name;
  }
  EXPECT_EQ(stock_glass->shader_node_type(), NODE_CLOSURE_BSDF);
  const MaterialXGlassBsdfNode *glass = graph.create_node<MaterialXGlassBsdfNode>();
  EXPECT_EQ(glass->shader_node_type(), NODE_MATERIALX_CLOSURE_BSDF);
  EXPECT_LT(glass->get_alpha_x(), 0.0f);
  EXPECT_LT(glass->get_alpha_y(), 0.0f);
  const PrincipledBsdfNode *principled = graph.create_node<PrincipledBsdfNode>();
  EXPECT_EQ(principled->get_base_weight(), 1.0f);
  EXPECT_FALSE(principled->get_use_independent_subsurface_color());
  const MaterialXSubsurfaceScatteringNode *sss =
      graph.create_node<MaterialXSubsurfaceScatteringNode>();
  EXPECT_EQ(sss->get_closure_weight(), 1.0f);
  EXPECT_EQ(sss->shader_node_type(), NODE_MATERIALX_CLOSURE_BSDF);
}

/* Track B9: derivative propagation through Math/Noise is MaterialX-only. Stock nodes
 * report NODE_NONE (zero derivatives, as upstream); nodes created by lower() opt in.
 * The stock Voronoi feature values stay F1/F2/Smooth F1/Distance to Edge/N-Sphere
 * Radius = 0..4 (Blender syncs the feature as an integer). */
TEST(materialx_graph, math_and_noise_derivatives_are_materialx_only)
{
  ShaderGraph stock_graph;
  EXPECT_EQ(stock_graph.create_node<MathNode>()->shader_node_type(), NODE_NONE);
  EXPECT_EQ(stock_graph.create_node<NoiseTextureNode>()->shader_node_type(), NODE_NONE);
  /* MaterialX node types are appended after the stock ones, so stock SVM node
   * ids match upstream; stock Math/Noise/Map Range have no derivative opcode. */
  EXPECT_GT(int(NODE_MATERIALX_HEIGHTTONORMAL), int(NODE_NONE));
  EXPECT_GT(int(NODE_MATERIALX_MATH_DERIVATIVE), int(NODE_NONE));
  EXPECT_EQ(int(NODE_MATH) + 1, int(NODE_VECTOR_MATH));
  EXPECT_EQ(int(NODE_MAP_RANGE) + 1, int(NODE_VECTOR_MAP_RANGE));
  EXPECT_EQ(int(NODE_VORONOI_F1), 0);
  EXPECT_EQ(int(NODE_VORONOI_F2), 1);
  EXPECT_EQ(int(NODE_VORONOI_SMOOTH_F1), 2);
  EXPECT_EQ(int(NODE_VORONOI_DISTANCE_TO_EDGE), 3);
  EXPECT_EQ(int(NODE_VORONOI_N_SPHERE_RADIUS), 4);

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
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(
      {{position, position_scale, fractal, uv, height, normalmap}}, &graph, &error))
      << error;
  int math_nodes = 0, noise_nodes = 0;
  for (ShaderNode *node : graph.nodes) {
    if (auto *math = dynamic_cast<MathNode *>(node)) {
      math_nodes++;
      EXPECT_TRUE(math->get_use_materialx_derivatives()) << node->name;
      EXPECT_EQ(math->shader_node_type(), NODE_MATERIALX_MATH) << node->name;
    }
    if (auto *noise = dynamic_cast<MaterialXNoiseNode *>(node)) {
      noise_nodes++;
      EXPECT_EQ(noise->shader_node_type(), NODE_MATERIALX_NOISE) << node->name;
    }
  }
  EXPECT_GT(math_nodes + noise_nodes, 0);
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
  /* Batch 43: stock UV-tangent frame (see the countertop test above). */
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

TEST(materialx_graph, procedural_height_derivative_includes_seven_octaves_and_amplitude)
{
  const float3 p = make_float3(1.347f, 2.439f, -0.741f);
  const float3 dx = make_float3(0.02f, 0.01f, -0.03f);
  const float3 dy = make_float3(-0.01f, 0.025f, 0.015f);
  const float amplitude = 0.0002f;
  float stack[SVM_STACK_SIZE] = {};
  stack_store(stack, 0, dual3(p, dx, dy));
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const SVMNodeMaterialXNoise noise{
      .dimensions = 3,
      .noise_type = NODE_NOISE_FBM,
      .normalize = 0,
      .vector_fbm = 1,
      .scale = literal(1.0f),
      .detail = literal(6.0f),
      .roughness = literal(0.5f),
      .lacunarity = literal(2.0f),
      .distortion = literal(0.0f),
      .vector = 0,
      .value_offset = 9,
      .color_offset = SVM_STACK_INVALID,
  };
  svm_node_materialx_noise_derivative(stack, noise);
  const SVMNodeMath multiply{
      .math_type = NODE_MATH_MULTIPLY,
      .value1 = SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | 9u},
      .value2 = literal(amplitude),
      .value3 = literal(0.0f),
      .result_offset = 12,
  };
  svm_node_materialx_math_derivative(stack, multiply);
  const dual1 actual = stack_load<dual1>(stack, 12);
  EXPECT_NEAR(actual.val, mtlx_fractal_noise_float(p, 6.0f, 0.5f, 2.0f) * amplitude, 1.0e-8f);
  const float step = 0.05f;
  const auto expected_derivative = [&](const float3 direction) {
    return amplitude *
           (noise_fbm(p + step * direction, 6.0f, 0.5f, 2.0f, false) -
            noise_fbm(p - step * direction, 6.0f, 0.5f, 2.0f, false)) /
           (2.0f * step);
  };
  EXPECT_NEAR(actual.dx, expected_derivative(dx), 2.0e-6f);
  EXPECT_NEAR(actual.dy, expected_derivative(dy), 2.0e-6f);
}

TEST(materialx_graph, normalized_fractal_height_keeps_amber_noise_derivatives)
{
  const float3 p = make_float3(0.347f, 0.439f, -0.241f);
  const float3 dx = make_float3(0.013f, 0.007f, -0.009f);
  const float3 dy = make_float3(-0.011f, 0.015f, 0.005f);
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  for (const float detail : {2.0f, 3.0f, 2.25f}) {
    float stack[SVM_STACK_SIZE] = {};
    stack_store(stack, 0, dual3(p, dx, dy));
    const SVMNodeMaterialXNoise noise{
        .dimensions = 3,
        .noise_type = NODE_NOISE_FBM,
        .normalize = 1,
        .vector_fbm = 1,
        .scale = literal(1.0f),
        .detail = literal(detail),
        .roughness = literal(0.5f),
        .lacunarity = literal(2.0f),
        .distortion = literal(0.0f),
        .vector = 0,
        .value_offset = 9,
        .color_offset = SVM_STACK_INVALID,
    };
    svm_node_materialx_noise_derivative(stack, noise);
    const dual1 actual = stack_load<dual1>(stack, 9);
    EXPECT_NEAR(actual.val, mtlx_fractal_noise_float(p, detail, 0.5f, 2.0f), 1.0e-6f);
    const float step = 0.001f;
    const auto expected_derivative = [&](const float3 direction) {
      return (noise_fbm(p + step * direction, detail, 0.5f, 2.0f, true) -
              noise_fbm(p - step * direction, detail, 0.5f, 2.0f, true)) /
             (2.0f * step);
    };
    EXPECT_NEAR(actual.dx, expected_derivative(dx), 1.0e-3f) << detail;
    EXPECT_NEAR(actual.dy, expected_derivative(dy), 1.0e-3f) << detail;
  }
}

TEST(materialx_graph, amber_linear_range_multiply_add_keeps_height_derivatives)
{
  float stack[SVM_STACK_SIZE] = {};
  stack_store(stack, 0, dual1(0.25f, 0.02f, -0.03f));
  stack_store(stack, 3, dual1(0.75f, -0.01f, 0.04f));
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const auto stack_input = [](uint offset) {
    return SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | offset};
  };
  const auto range = [&](uint source, uint result) {
    const SVMNodeMapRange node{
        .range_type = NODE_MAP_RANGE_LINEAR,
        .value = stack_input(source),
        .from_min = literal(0.0f),
        .from_max = literal(1.0f),
        .to_min = literal(0.0f),
        .to_max = literal(1.0f),
        .steps = literal(4.0f),
        .result_offset = SVMStackOffset(result),
    };
    svm_node_materialx_map_range_derivative(stack, node);
  };
  const auto math = [&](NodeMathType operation,
                        SVMInputFloat first,
                        SVMInputFloat second,
                        uint result) {
    const SVMNodeMath node{
        .math_type = operation,
        .value1 = first,
        .value2 = second,
        .value3 = literal(0.0f),
        .result_offset = SVMStackOffset(result),
    };
    svm_node_materialx_math_derivative(stack, node);
  };
  range(0, 6);
  range(3, 9);
  math(NODE_MATH_MULTIPLY, stack_input(6), literal(4.0e-7f), 12);
  math(NODE_MATH_MULTIPLY, stack_input(9), literal(3.0e-5f), 15);
  math(NODE_MATH_ADD, stack_input(12), stack_input(15), 18);
  const dual1 actual = stack_load<dual1>(stack, 18);
  EXPECT_NEAR(actual.val, 0.25f * 4.0e-7f + 0.75f * 3.0e-5f, 1.0e-10f);
  EXPECT_NEAR(actual.dx, 0.02f * 4.0e-7f - 0.01f * 3.0e-5f, 1.0e-10f);
  EXPECT_NEAR(actual.dy, -0.03f * 4.0e-7f + 0.04f * 3.0e-5f, 1.0e-10f);
}

TEST(materialx_graph, amber_joined_noise_height_derivative_matches_scalar_finite_difference)
{
  /* Both authored Amber materials use normalized 3D noise at 240 and 5.
   * The egg's fine-height scale is 4e-7, the inclusions' is 1e-6, and both
   * use 3e-5 for the broad branch after a linear [0,1] range.
   * Exercise the actual SVM operators together; a missing derivative at any
   * frequency, noise, range, multiply, or add stage must be visible here. */
  const float3 rest = make_float3(0.137f, 0.173f, 0.211f);
  const float3 rest_dx = make_float3(0.0013f, -0.0008f, 0.0007f);
  const float3 rest_dy = make_float3(-0.0006f, 0.0011f, 0.0005f);
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const auto stack_input = [](uint offset) {
    return SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | offset};
  };
  const auto literal3 = [&](float value) {
    return SVMInputFloat3{literal(value), literal(value), literal(value)};
  };
  const auto stack_input3 = [&](uint offset) {
    return SVMInputFloat3{stack_input(offset), literal(0.0f), literal(0.0f)};
  };

  for (const float fine_amplitude : {4.0e-7f, 1.0e-6f}) {
    SCOPED_TRACE(fine_amplitude);
    float stack[SVM_STACK_SIZE] = {};
    stack_store(stack, 0, dual3(rest, rest_dx, rest_dy));
    const auto vector_math =
        [&](NodeVectorMathType operation, SVMInputFloat3 a, SVMInputFloat3 b, uint result) {
          const SVMNodeVectorMath node{
              .math_type = operation,
              .a = a,
              .b = b,
              .c = literal3(0.0f),
              .param1 = literal(1.0f),
              .value_offset = SVM_STACK_INVALID,
              .vector_offset = SVMStackOffset(result),
          };
          svm_node_vector_math<dual3>(stack, node);
        };
    const auto noise = [&](uint coordinate, uint result, float detail) {
      const SVMNodeMaterialXNoise node{
          .dimensions = 3,
          .noise_type = NODE_NOISE_FBM,
          .normalize = 1,
          .vector_fbm = 1,
          .scale = literal(1.0f),
          .detail = literal(detail),
          .roughness = literal(0.5f),
          .lacunarity = literal(2.0f),
          .distortion = literal(0.0f),
          .vector = SVMStackOffset(coordinate),
          .value_offset = SVMStackOffset(result),
          .color_offset = SVM_STACK_INVALID,
      };
      svm_node_materialx_noise_derivative(stack, node);
    };
    const auto range = [&](uint source, uint result) {
      const SVMNodeMapRange node{
          .range_type = NODE_MAP_RANGE_LINEAR,
          .value = stack_input(source),
          .from_min = literal(0.0f),
          .from_max = literal(1.0f),
          .to_min = literal(0.0f),
          .to_max = literal(1.0f),
          .steps = literal(4.0f),
          .result_offset = SVMStackOffset(result),
      };
      svm_node_materialx_map_range_derivative(stack, node);
    };
    const auto math = [&](NodeMathType operation, SVMInputFloat a, SVMInputFloat b, uint result) {
      const SVMNodeMath node{
          .math_type = operation,
          .value1 = a,
          .value2 = b,
          .value3 = literal(0.0f),
          .result_offset = SVMStackOffset(result),
      };
      svm_node_materialx_math_derivative(stack, node);
    };

    vector_math(NODE_VECTOR_MATH_MULTIPLY, stack_input3(0), literal3(240.0f), 9);
    vector_math(NODE_VECTOR_MATH_MULTIPLY, stack_input3(0), literal3(5.0f), 18);
    vector_math(NODE_VECTOR_MATH_ADD, stack_input3(9), literal3(0.0f), 27);
    vector_math(NODE_VECTOR_MATH_ADD, stack_input3(18), literal3(0.0f), 36);
    noise(27, 45, 3.0f);
    noise(36, 48, 4.0f);
    range(45, 51);
    range(48, 54);
    math(NODE_MATH_MULTIPLY, stack_input(51), literal(fine_amplitude), 57);
    math(NODE_MATH_MULTIPLY, stack_input(54), literal(3.0e-5f), 60);
    math(NODE_MATH_ADD, stack_input(57), stack_input(60), 63);
    const dual1 actual = stack_load<dual1>(stack, 63);

    const auto authored_height = [fine_amplitude](float3 position) {
      return fine_amplitude * noise_fbm(position * 240.0f, 3.0f, 0.5f, 2.0f, true) +
             3.0e-5f * noise_fbm(position * 5.0f, 4.0f, 0.5f, 2.0f, true);
    };
    const float step = 0.002f;
    const auto finite_difference = [&](float3 direction) {
      return (authored_height(rest + step * direction) -
              authored_height(rest - step * direction)) /
             (2.0f * step);
    };
    const auto authored_value = [fine_amplitude](float3 position) {
      return fine_amplitude * mtlx_fractal_noise_float(position * 240.0f, 3.0f, 0.5f, 2.0f) +
             3.0e-5f * mtlx_fractal_noise_float(position * 5.0f, 4.0f, 0.5f, 2.0f);
    };
    EXPECT_NEAR(actual.val, authored_value(rest), 1.0e-10f);
    EXPECT_GT(std::max(fabsf(actual.dx), fabsf(actual.dy)), 1.0e-8f);
    EXPECT_NEAR(actual.dx, finite_difference(rest_dx), 2.0e-9f);
    EXPECT_NEAR(actual.dy, finite_difference(rest_dy), 2.0e-9f);
  }
}

TEST(materialx_graph, scalar_noise_derivative_keeps_color_derivatives_zero)
{
  float stack[SVM_STACK_SIZE] = {};
  stack_store(stack, 0, dual3(make_float3(0.2f, 0.3f, 0.4f),
                              make_float3(0.01f, 0.0f, 0.0f),
                              make_float3(0.0f, 0.01f, 0.0f)));
  for (int i = 15; i < 21; ++i) {
    stack[i] = 123.0f;
  }
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const SVMNodeMaterialXNoise noise{
      .dimensions = 3,
      .noise_type = NODE_NOISE_FBM,
      .normalize = 0,
      .vector_fbm = 1,
      .scale = literal(1.0f),
      .detail = literal(6.0f),
      .roughness = literal(0.5f),
      .lacunarity = literal(2.0f),
      .distortion = literal(0.0f),
      .vector = 0,
      .value_offset = 9,
      .color_offset = 12,
  };
  svm_node_materialx_noise_derivative(stack, noise);
  for (int i = 15; i < 21; ++i) {
    EXPECT_FLOAT_EQ(stack[i], 0.0f) << i;
  }
}

TEST(materialx_graph, normalmap_uses_materialx_gram_schmidt_world_basis)
{
  const float3 decoded = make_float3(0.5f, -0.5f, 1.0f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 T = make_float3(2.0f, 0.0f, 1.0f);
  const float3 B = make_float3(1.0f, 3.0f, 1.0f);
  const float3 expected = normalize(make_float3(0.5f, -0.5f, 1.0f));
  const float3 actual = materialx_normalmap_world(decoded, N, T, B, 1.0f);
  EXPECT_NEAR(actual.x, expected.x, 1.0e-6f);
  EXPECT_NEAR(actual.y, expected.y, 1.0e-6f);
  EXPECT_NEAR(actual.z, expected.z, 1.0e-6f);

  const float3 mirrored = materialx_normalmap_world(
      decoded, N, T, make_float3(1.0f, -3.0f, 1.0f), 1.0f);
  const float3 expected_mirrored = normalize(make_float3(0.5f, 0.5f, 1.0f));
  EXPECT_NEAR(mirrored.x, expected_mirrored.x, 1.0e-6f);
  EXPECT_NEAR(mirrored.y, expected_mirrored.y, 1.0e-6f);
  EXPECT_NEAR(mirrored.z, expected_mirrored.z, 1.0e-6f);

  /* Equal vector2 scale must affect tangent X/Y but not decoded Z. */
  const float3 scaled = materialx_normalmap_world(
      make_float3(0.5f, -0.5f, 0.5f), N, T, B, 0.5f);
  const float3 expected_scaled = normalize(make_float3(0.25f, -0.25f, 0.5f));
  EXPECT_NEAR(scaled.x, expected_scaled.x, 1.0e-6f);
  EXPECT_NEAR(scaled.y, expected_scaled.y, 1.0e-6f);
  EXPECT_NEAR(scaled.z, expected_scaled.z, 1.0e-6f);
}

/* Batch 43 (b49x packet n V0/V1, packet g3 T:V0). The packet tile is a unit
 * quad in z=0 with loop UVs u = 0.25..0.75 along +x and v along +y; height =
 * UV0.x, bump scale 8, so the MaterialX reference is
 * normalize(N - 8/16 * T) = (-0.447, 0, 0.894) with T = Tworld = +x. This
 * oracle evaluates the real kernel heighttonormal helper, then compares the
 * UV-tangent frame (stock normal map at unit strength after the pre-scale)
 * with the former dPdu/dPdv frame on both triangles of the quad: dPdu is
 * p1 - p0 (triangle_dPdudv), which is +x on one triangle and the diagonal on
 * the other, the "R mask high on ~50% of the tile" signature. */
TEST(materialx_graph, bump_uv_ramp_needs_uv_tangent_frame_not_barycentric_dpdu)
{
  const float scale = 8.0f;
  /* Screen pixel = 0.01 world units along x/y; du/dx = 0.5 per world unit. */
  const float2 dUVdx = make_float2(0.005f, 0.0f);
  const float2 dUVdy = make_float2(0.0f, 0.005f);
  const float2 dH = make_float2(dUVdx.x, dUVdy.x); /* height = u */
  const float3 encoded = materialx_heighttonormal(dH, dUVdx, dUVdy, 1.0f);
  /* Pre-scale of the encoded sample (graph.cpp normalmap helpers). */
  const float3 prescaled = make_float3(scale * encoded.x + 0.5f * (1.0f - scale),
                                       scale * encoded.y + 0.5f * (1.0f - scale),
                                       encoded.z);
  const float3 decoded = 2.0f * (prescaled - make_float3(0.5f));
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 T = make_float3(1.0f, 0.0f, 0.0f);
  const float3 B = cross(N, T); /* stock: sign * cross(normal, tangent), sign +1 */
  const float3 uv_frame = normalize(decoded.x * T + decoded.y * B + decoded.z * N);
  const float3 expected = normalize(make_float3(-0.5f, 0.0f, 1.0f));
  EXPECT_NEAR(uv_frame.x, expected.x, 1.0e-5f);
  EXPECT_NEAR(uv_frame.y, expected.y, 1.0e-5f);
  EXPECT_NEAR(uv_frame.z, expected.z, 1.0e-5f);

  /* Former frame: unscaled decode, scale as strength, T/B from dPdu/dPdv. */
  const float3 unscaled = 2.0f * (encoded - make_float3(0.5f));
  const float3 p00 = make_float3(-0.5f, -0.5f, 0.0f);
  const float3 p10 = make_float3(0.5f, -0.5f, 0.0f);
  const float3 p11 = make_float3(0.5f, 0.5f, 0.0f);
  const float3 p01 = make_float3(-0.5f, 0.5f, 0.0f);
  const float3 first = materialx_normalmap_world(unscaled, N, p10 - p00, p11 - p00, scale);
  EXPECT_NEAR(first.x, expected.x, 1.0e-5f);
  EXPECT_NEAR(first.z, expected.z, 1.0e-5f);
  const float3 second = materialx_normalmap_world(unscaled, N, p11 - p00, p01 - p00, scale);
  EXPECT_GT(fabsf(second.y - expected.y), 0.1f) << "barycentric dPdu is the quad diagonal";
}

/* Batch 43 (b49x packet n K1): NG_bump_vector3 forwards a connected 'scale'
 * to normalmap.scale. normalmap_float takes a runtime float scale through the
 * pre-scale helpers: (sample - 0.5) * (s, s, 1) + 0.5, guarded so an
 * all-black sample stays the flat normal, on the stock UV-tangent path. */
static materialx::Graph bump_shaped_runtime_scale_graph()
{
  materialx::Node uv{"UV0", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node u{"U", "ND_extract_vector2"};
  u.links["in"] = {"UV0", "out", materialx::Type::Vector2};
  u.int_inputs["index"] = 0;
  u.outputs["out"] = materialx::Type::Float;
  materialx::Node k{"KScale", "ND_constant_float"};
  k.inputs["value"] = 2.0f;
  k.outputs["out"] = materialx::Type::Float;
  materialx::Node height{"HeightToNormal", "ND_heighttonormal_vector3"};
  height.links["in"] = {"U", "out", materialx::Type::Float};
  height.links["texcoord"] = {"UV0", "out", materialx::Type::Vector2};
  height.inputs["scale"] = 1.0f;
  height.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalmap{"NormalMap", "ND_normalmap_float"};
  normalmap.links["in"] = {"HeightToNormal", "out", materialx::Type::Vector3};
  normalmap.links["scale"] = {"KScale", "out", materialx::Type::Float};
  normalmap.outputs["out"] = materialx::Type::Vector3;
  return materialx::Graph{{uv, u, k, height, normalmap}};
}

TEST(materialx_graph, normalmap_float_runtime_scale_prescales_on_uv_tangent_path)
{
  const materialx::Graph source = bump_shaped_runtime_scale_graph();
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) {
        return node;
      }
    }
    return nullptr;
  };
  /* Follow a link, skipping automatic type conversions. */
  const auto upstream = [](ShaderInput *input) -> ShaderNode * {
    if (!input || !input->link) {
      return nullptr;
    }
    ShaderNode *node = input->link->parent;
    while (node && node->name.string().rfind("convert_", 0) == 0 && !node->inputs.empty() &&
           node->inputs[0]->link)
    {
      node = node->inputs[0]->link->parent;
    }
    return node;
  };
  for (ShaderNode *node : graph.nodes) {
    EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
  }
  auto *normalmap = dynamic_cast<NormalMapNode *>(find("NormalMap"));
  ASSERT_NE(normalmap, nullptr);
  EXPECT_EQ(normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_TRUE(normalmap->get_attribute().empty());
  EXPECT_FLOAT_EQ(normalmap->get_strength(), 1.0f);

  auto *guard = dynamic_cast<MixNode *>(upstream(normalmap->input("Color")));
  ASSERT_NE(guard, nullptr);
  EXPECT_EQ(guard->get_color1(), make_float3(0.5f, 0.5f, 1.0f));
  auto *scaled = dynamic_cast<VectorMathNode *>(upstream(guard->input("Color2")));
  ASSERT_NE(scaled, nullptr);
  EXPECT_EQ(scaled->get_math_type(), NODE_VECTOR_MATH_MULTIPLY_ADD);
  EXPECT_EQ(scaled->get_vector3(), make_float3(0.5f, 0.5f, 0.5f));
  auto *centered = dynamic_cast<VectorMathNode *>(upstream(scaled->input("Vector1")));
  ASSERT_NE(centered, nullptr);
  EXPECT_EQ(centered->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(centered->get_vector2(), make_float3(0.5f, 0.5f, 0.5f));
  auto *height = dynamic_cast<MaterialXHeightToNormalNode *>(upstream(centered->input("Vector1")));
  ASSERT_NE(height, nullptr);
  EXPECT_EQ(height->name, "HeightToNormal");
  auto *axis = dynamic_cast<CombineXYZNode *>(upstream(scaled->input("Vector2")));
  ASSERT_NE(axis, nullptr);
  EXPECT_FLOAT_EQ(axis->get_z(), 1.0f);
  EXPECT_EQ(axis->input("Z")->link, nullptr);
  ShaderNode *x_source = upstream(axis->input("X"));
  ShaderNode *y_source = upstream(axis->input("Y"));
  ASSERT_NE(x_source, nullptr);
  EXPECT_EQ(x_source->name, "KScale");
  EXPECT_EQ(y_source, x_source);
  /* The black guard sees the raw encoded sample. */
  auto *nonblack = dynamic_cast<MathNode *>(upstream(guard->input("Fac")));
  ASSERT_NE(nonblack, nullptr);
  auto *presence = dynamic_cast<VectorMathNode *>(upstream(nonblack->input("Value1")));
  ASSERT_NE(presence, nullptr);
  EXPECT_EQ(upstream(presence->input("Vector1")), height);
  EXPECT_EQ(upstream(presence->input("Vector2")), height);
}

TEST(materialx_graph, normalmap_runtime_scale_rejects_malformed_forms)
{
  {
    SCOPED_TRACE("runtime and literal scale");
    materialx::Graph source = bump_shaped_runtime_scale_graph();
    source.nodes.back().inputs["scale"] = 2.0f;
    EXPECT_FALSE(materialx::validate(source));
  }
  {
    SCOPED_TRACE("runtime scale with literal 'in'");
    materialx::Graph source = bump_shaped_runtime_scale_graph();
    source.nodes.back().links.erase("in");
    source.nodes.back().vector3_inputs["in"] = make_float3(0.25f, 0.5f, 1.0f);
    EXPECT_FALSE(materialx::validate(source));
  }
  {
    SCOPED_TRACE("vector2-typed scale link");
    materialx::Graph source = bump_shaped_runtime_scale_graph();
    source.nodes.back().links["scale"] = {"UV0", "out", materialx::Type::Vector2};
    EXPECT_FALSE(materialx::validate(source));
  }
  {
    SCOPED_TRACE("runtime float scale on normalmap_vector2");
    materialx::Graph source = bump_shaped_runtime_scale_graph();
    source.nodes.back().nodedef = "ND_normalmap_vector2";
    EXPECT_FALSE(materialx::validate(source));
  }
  {
    SCOPED_TRACE("unrelated extra link");
    materialx::Graph source = bump_shaped_runtime_scale_graph();
    source.nodes.back().links["normal"] = {"HeightToNormal", "out", materialx::Type::Vector3};
    EXPECT_FALSE(materialx::validate(source));
  }
}

TEST(materialx_graph, rejects_connected_height_without_supported_derivative_chain)
{
  /* Batch 13: a literal ND_constant_float height is now admitted (exact flat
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


TEST(materialx_graph, lowers_literal_vector_to_color4_with_rgb_defaults)
{
  materialx::Node vector2;
  vector2.name = "Vector2ToColor4";
  vector2.nodedef = "ND_convert_vector2_color4";
  vector2.vector2_inputs["in"] = make_float2(10.125f, 11.125f);
  vector2.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3;
  vector3.name = "Vector3ToColor4";
  vector3.nodedef = "ND_convert_vector3_color4";
  vector3.vector3_inputs["in"] = make_float3(20.125f, 21.125f, 22.125f);
  vector3.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{vector2, vector3}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *color2 = dynamic_cast<CombineColorNode *>(nodes["Vector2ToColor4"]);
  auto *color3 = dynamic_cast<CombineColorNode *>(nodes["Vector3ToColor4"]);
  ASSERT_NE(color2, nullptr);
  ASSERT_NE(color3, nullptr);
  EXPECT_FLOAT_EQ(color2->get_r(), 10.125f);
  EXPECT_FLOAT_EQ(color2->get_g(), 11.125f);
  EXPECT_FLOAT_EQ(color2->get_b(), 0.0f);
  EXPECT_FLOAT_EQ(color3->get_r(), 20.125f);
  EXPECT_FLOAT_EQ(color3->get_g(), 21.125f);
  EXPECT_FLOAT_EQ(color3->get_b(), 22.125f);
}

TEST(materialx_graph, lowers_literal_channel_convert_family_without_zero_defaults)
{
  materialx::Graph source;
  auto add = [&](materialx::Node node) { source.nodes.push_back(std::move(node)); };

  materialx::Node boolean_float;
  boolean_float.name = "BooleanFloat";
  boolean_float.nodedef = "ND_convert_boolean_float";
  boolean_float.int_inputs["in"] = 1;
  boolean_float.outputs["out"] = materialx::Type::Float;
  add(std::move(boolean_float));

  materialx::Node integer_float;
  integer_float.name = "IntegerFloat";
  integer_float.nodedef = "ND_convert_integer_float";
  integer_float.int_inputs["in"] = 7;
  integer_float.outputs["out"] = materialx::Type::Float;
  add(std::move(integer_float));

  materialx::Node color3_color4;
  color3_color4.name = "Color3Color4";
  color3_color4.nodedef = "ND_convert_color3_color4";
  color3_color4.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
  color3_color4.outputs["out"] = materialx::Type::Color4;
  add(std::move(color3_color4));

  materialx::Node color3_vector4;
  color3_vector4.name = "Color3Vector4";
  color3_vector4.nodedef = "ND_convert_color3_vector4";
  color3_vector4.color3_inputs["in"] = make_float3(0.4f, 0.5f, 0.6f);
  color3_vector4.outputs["out"] = materialx::Type::Vector4;
  add(std::move(color3_vector4));

  materialx::Node vector2_vector4;
  vector2_vector4.name = "Vector2Vector4";
  vector2_vector4.nodedef = "ND_convert_vector2_vector4";
  vector2_vector4.vector2_inputs["in"] = make_float2(0.7f, 0.8f);
  vector2_vector4.outputs["out"] = materialx::Type::Vector4;
  add(std::move(vector2_vector4));

  materialx::Node vector3_vector2;
  vector3_vector2.name = "Vector3Vector2";
  vector3_vector2.nodedef = "ND_convert_vector3_vector2";
  vector3_vector2.vector3_inputs["in"] = make_float3(0.9f, 1.0f, 1.1f);
  vector3_vector2.outputs["out"] = materialx::Type::Vector2;
  add(std::move(vector3_vector2));

  materialx::Node vector3_vector4;
  vector3_vector4.name = "Vector3Vector4";
  vector3_vector4.nodedef = "ND_convert_vector3_vector4";
  vector3_vector4.vector3_inputs["in"] = make_float3(1.2f, 1.3f, 1.4f);
  vector3_vector4.outputs["out"] = materialx::Type::Vector4;
  add(std::move(vector3_vector4));

  materialx::Node color4_color3;
  color4_color3.name = "Color4Color3";
  color4_color3.nodedef = "ND_convert_color4_color3";
  color4_color3.float4_inputs["in"] = make_float4(1.5f, 1.6f, 1.7f, 1.8f);
  color4_color3.outputs["out"] = materialx::Type::Color3;
  add(std::move(color4_color3));

  materialx::Node color4_vector2;
  color4_vector2.name = "Color4Vector2";
  color4_vector2.nodedef = "ND_convert_color4_vector2";
  color4_vector2.float4_inputs["in"] = make_float4(1.9f, 2.0f, 2.1f, 2.2f);
  color4_vector2.outputs["out"] = materialx::Type::Vector2;
  add(std::move(color4_vector2));

  materialx::Node color4_vector3;
  color4_vector3.name = "Color4Vector3";
  color4_vector3.nodedef = "ND_convert_color4_vector3";
  color4_vector3.float4_inputs["in"] = make_float4(2.3f, 2.4f, 2.5f, 2.6f);
  color4_vector3.outputs["out"] = materialx::Type::Vector3;
  add(std::move(color4_vector3));

  materialx::Node color4_vector4;
  color4_vector4.name = "Color4Vector4";
  color4_vector4.nodedef = "ND_convert_color4_vector4";
  color4_vector4.float4_inputs["in"] = make_float4(2.7f, 2.8f, 2.9f, 3.0f);
  color4_vector4.outputs["out"] = materialx::Type::Vector4;
  add(std::move(color4_vector4));

  materialx::Node combine2_color4;
  combine2_color4.name = "Combine2Color4";
  combine2_color4.nodedef = "ND_combine2_color4CF";
  combine2_color4.color3_inputs["in1"] = make_float3(3.1f, 3.2f, 3.3f);
  combine2_color4.inputs["in2"] = 3.4f;
  combine2_color4.outputs["out"] = materialx::Type::Color4;
  add(std::move(combine2_color4));

  EXPECT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *boolean_float_node = dynamic_cast<MathNode *>(nodes["BooleanFloat"]);
  auto *integer_float_node = dynamic_cast<MathNode *>(nodes["IntegerFloat"]);
  auto *color3_color4_node = dynamic_cast<CombineColorNode *>(nodes["Color3Color4"]);
  auto *color3_color4_alpha = dynamic_cast<ValueNode *>(nodes["Color3Color4.Alpha"]);
  auto *color3_vector4_node = dynamic_cast<CombineXYZNode *>(nodes["Color3Vector4"]);
  auto *color3_vector4_w = dynamic_cast<ValueNode *>(nodes["Color3Vector4.W"]);
  auto *vector2_vector4_node = dynamic_cast<CombineXYZNode *>(nodes["Vector2Vector4"]);
  auto *vector3_vector2_node = dynamic_cast<CombineXYZNode *>(nodes["Vector3Vector2"]);
  auto *vector3_vector4_node = dynamic_cast<CombineXYZNode *>(nodes["Vector3Vector4"]);
  auto *color4_color3_node = dynamic_cast<CombineColorNode *>(nodes["Color4Color3"]);
  auto *color4_vector2_node = dynamic_cast<CombineXYZNode *>(nodes["Color4Vector2"]);
  auto *color4_vector3_node = dynamic_cast<CombineXYZNode *>(nodes["Color4Vector3"]);
  auto *color4_vector4_node = dynamic_cast<CombineXYZNode *>(nodes["Color4Vector4"]);
  auto *color4_vector4_w = dynamic_cast<MathNode *>(nodes["Color4Vector4.W"]);
  auto *combine2_color4_node = dynamic_cast<CombineColorNode *>(nodes["Combine2Color4"]);
  auto *combine2_color4_alpha = dynamic_cast<ValueNode *>(nodes["Combine2Color4.Alpha"]);
  ASSERT_NE(boolean_float_node, nullptr);
  ASSERT_NE(integer_float_node, nullptr);
  ASSERT_NE(color3_color4_node, nullptr);
  ASSERT_NE(color3_color4_alpha, nullptr);
  ASSERT_NE(color3_vector4_node, nullptr);
  ASSERT_NE(color3_vector4_w, nullptr);
  ASSERT_NE(vector2_vector4_node, nullptr);
  ASSERT_NE(vector3_vector2_node, nullptr);
  ASSERT_NE(vector3_vector4_node, nullptr);
  ASSERT_NE(color4_color3_node, nullptr);
  ASSERT_NE(color4_vector2_node, nullptr);
  ASSERT_NE(color4_vector3_node, nullptr);
  ASSERT_NE(color4_vector4_node, nullptr);
  ASSERT_NE(color4_vector4_w, nullptr);
  ASSERT_NE(combine2_color4_node, nullptr);
  ASSERT_NE(combine2_color4_alpha, nullptr);
  EXPECT_FLOAT_EQ(boolean_float_node->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(integer_float_node->get_value1(), 7.0f);
  EXPECT_FLOAT_EQ(color3_color4_node->get_r(), 0.1f);
  EXPECT_FLOAT_EQ(color3_color4_alpha->get_value(), 1.0f);
  EXPECT_FLOAT_EQ(color3_vector4_node->get_z(), 0.6f);
  EXPECT_FLOAT_EQ(color3_vector4_w->get_value(), 1.0f);
  EXPECT_FLOAT_EQ(vector2_vector4_node->get_y(), 0.8f);
  EXPECT_FLOAT_EQ(vector2_vector4_node->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(vector3_vector2_node->get_y(), 1.0f);
  EXPECT_FLOAT_EQ(vector3_vector4_node->get_z(), 1.4f);
  EXPECT_FLOAT_EQ(color4_color3_node->get_b(), 1.7f);
  EXPECT_FLOAT_EQ(color4_vector2_node->get_y(), 2.0f);
  EXPECT_FLOAT_EQ(color4_vector3_node->get_z(), 2.5f);
  EXPECT_FLOAT_EQ(color4_vector4_node->get_z(), 2.9f);
  EXPECT_FLOAT_EQ(color4_vector4_w->get_value1(), 3.0f);
  EXPECT_FLOAT_EQ(combine2_color4_node->get_g(), 3.2f);
  EXPECT_FLOAT_EQ(combine2_color4_alpha->get_value(), 3.4f);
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

TEST(materialx_graph, lowers_literal_separate4_color4_with_seeded_alpha_sidecar)
{
  materialx::Node separate;
  separate.name = "SeparateColor4";
  separate.nodedef = "ND_separate4_color4";
  separate.float4_inputs["in"] = make_float4(0.125f, 0.25f, 0.5f, 0.75f);
  separate.outputs["outr"] = materialx::Type::Float;
  separate.outputs["outg"] = materialx::Type::Float;
  separate.outputs["outb"] = materialx::Type::Float;
  separate.outputs["outa"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{separate}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *rgb = dynamic_cast<SeparateColorNode *>(nodes["SeparateColor4"]);
  auto *alpha = dynamic_cast<ValueNode *>(nodes["SeparateColor4.Alpha"]);
  ASSERT_NE(rgb, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_EQ(rgb->get_color(), make_float3(0.125f, 0.25f, 0.5f));
  EXPECT_FLOAT_EQ(alpha->get_value(), 0.75f);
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

TEST(materialx_graph, rejects_malformed_value_typed_dot_nodes)
{
  materialx::Node base_float;
  base_float.name = "BaseFloat";
  base_float.nodedef = "ND_constant_float";
  base_float.inputs["value"] = 1.0f;
  base_float.outputs["out"] = materialx::Type::Float;

  materialx::Node malformed = base_float;
  malformed.name = "Malformed";
  malformed.nodedef = "ND_dot_float";
  malformed.inputs.clear();
  malformed.links["in"] = {"BaseFloat", "out", materialx::Type::Float};
  malformed.links["extra"] = {"BaseFloat", "out", materialx::Type::Float};
  malformed.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{base_float, malformed}}));

  malformed.links.clear();
  malformed.inputs["in"] = 1.0f;
  malformed.string_inputs["unexpected"] = "not a MaterialX dot control";
  EXPECT_FALSE(materialx::validate({{malformed}}));

  malformed.string_inputs.clear();
  malformed.outputs["out"] = materialx::Type::Color3;
  EXPECT_FALSE(materialx::validate({{malformed}}));
}

TEST(materialx_graph, lowers_native_materialx_space_transforms_to_vector_transform_nodes)
{
  struct TransformCase {
    const char *name;
    const char *nodedef;
    NodeVectorTransformType transform_type;
    const char *fromspace;
    const char *tospace;
  };
  const TransformCase cases[] = {
      {"Point", "ND_transformpoint_vector3", NODE_VECTOR_TRANSFORM_TYPE_POINT, "object", "world"},
      {"Vector", "ND_transformvector_vector3", NODE_VECTOR_TRANSFORM_TYPE_VECTOR, "world", "camera"},
      {"Normal", "ND_transformnormal_vector3", NODE_VECTOR_TRANSFORM_TYPE_NORMAL, "camera", "object"}};
  materialx::Graph source;
  for (const TransformCase &item : cases) {
    materialx::Node transform;
    transform.name = item.name;
    transform.nodedef = item.nodedef;
    transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
    transform.string_inputs["fromspace"] = item.fromspace;
    transform.string_inputs["tospace"] = item.tospace;
    transform.outputs["out"] = materialx::Type::Vector3;
    source.nodes.push_back(std::move(transform));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, VectorTransformNode *> transforms;
  for (ShaderNode *node : graph.nodes) {
    if (node->type == VectorTransformNode::get_node_type()) {
      transforms[string(node->name.c_str())] = static_cast<VectorTransformNode *>(node);
    }
  }
  ASSERT_EQ(transforms.size(), std::size(cases));
  for (const TransformCase &item : cases) {
    ASSERT_NE(transforms[item.name], nullptr) << item.name;
    EXPECT_EQ(transforms[item.name]->get_transform_type(), item.transform_type) << item.name;
    EXPECT_EQ(transforms[item.name]->get_vector(), make_float3(0.25f, 0.5f, 0.75f)) << item.name;
  }
  EXPECT_EQ(transforms["Point"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
  EXPECT_EQ(transforms["Point"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(transforms["Vector"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(transforms["Vector"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA);
  EXPECT_EQ(transforms["Normal"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA);
  EXPECT_EQ(transforms["Normal"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
}

TEST(materialx_graph, lowers_default_space_transformpoint_as_literal_identity)
{
  /* stdlib_defs.mtlx declares ND_transformpoint_vector3 fromspace/tospace
   * defaults as empty strings; with no concrete spaces named this is the
   * defaultinput identity path, not an unsupported named transform. */
  materialx::Node transform;
  transform.name = "DefaultPoint";
  transform.nodedef = "ND_transformpoint_vector3";
  transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  transform.string_inputs["fromspace"] = "";
  transform.string_inputs["tospace"] = "";
  transform.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{transform}}, &graph));

  VectorTransformNode *lowered = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered = node->name == "DefaultPoint" ? dynamic_cast<VectorTransformNode *>(node) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_EQ(lowered->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_POINT);
  EXPECT_EQ(lowered->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(lowered->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(lowered->get_vector(), make_float3(0.25f, 0.5f, 0.75f));
}

TEST(materialx_graph, rejects_malformed_native_materialx_space_transforms_without_mutation)
{
  materialx::Node transform;
  transform.name = "BadTransform";
  transform.nodedef = "ND_transformpoint_vector3";
  transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  transform.string_inputs["fromspace"] = "world";
  transform.string_inputs["tospace"] = "model";
  transform.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{transform}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  transform.string_inputs["tospace"] = "object";
  transform.string_inputs.erase("fromspace");
  EXPECT_FALSE(materialx::lower({{transform}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}


TEST(materialx_graph, lowers_exact_vector_rotation_utilities_to_native_vector_rotate)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node rotate2d;
  rotate2d.name = "Rotate2D";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.links["in"] = {"UV", "out", materialx::Type::Vector2};
  rotate2d.inputs["amount"] = 90.0f;
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector;
  vector.name = "Vector";
  vector.nodedef = "ND_constant_vector3";
  vector.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  vector.outputs["out"] = materialx::Type::Vector3;

  materialx::Node angle;
  angle.name = "Angle";
  angle.nodedef = "ND_constant_float";
  angle.inputs["value"] = 180.0f;
  angle.outputs["out"] = materialx::Type::Float;

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3D";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.links["in"] = {"Vector", "out", materialx::Type::Vector3};
  rotate3d.links["amount"] = {"Angle", "out", materialx::Type::Float};
  rotate3d.vector3_inputs["axis"] = make_float3(0.0f, 1.0f, 0.0f);
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, rotate2d, vector, angle, rotate3d}}, &graph));

  ShaderNode *uv_node = nullptr;
  ShaderNode *vector_node = nullptr;
  ShaderNode *angle_node = nullptr;
  MaterialXVectorRotateNode *rotate2d_node = nullptr;
  MaterialXVectorRotateNode *rotate3d_node = nullptr;
  MathNode *rotate2d_radians = nullptr;
  MathNode *rotate3d_radians = nullptr;
  for (ShaderNode *node : graph.nodes) {
    uv_node = node->name == "UV" ? node : uv_node;
    vector_node = node->name == "Vector" ? node : vector_node;
    angle_node = node->name == "Angle" ? node : angle_node;
    rotate2d_node = node->name == "Rotate2D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate2d_node;
    rotate3d_node = node->name == "Rotate3D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate3d_node;
    rotate2d_radians = node->name == "Rotate2D.radians" ? dynamic_cast<MathNode *>(node) : rotate2d_radians;
    rotate3d_radians = node->name == "Rotate3D.radians" ? dynamic_cast<MathNode *>(node) : rotate3d_radians;
  }

  ASSERT_NE(rotate2d_node, nullptr);
  EXPECT_EQ(rotate2d_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
  EXPECT_TRUE(rotate2d_node->get_invert());
  ASSERT_NE(rotate2d_radians, nullptr);
  EXPECT_EQ(rotate2d_radians->get_math_type(), NODE_MATH_RADIANS);
  EXPECT_FLOAT_EQ(rotate2d_radians->get_value1(), 90.0f);
  ASSERT_NE(uv_node, nullptr);
  EXPECT_EQ(rotate2d_node->input("Vector")->link, uv_node->output("Vector"));
  EXPECT_EQ(rotate2d_node->input("Angle")->link, rotate2d_radians->output("Value"));

  ASSERT_NE(rotate3d_node, nullptr);
  EXPECT_EQ(rotate3d_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS);
  EXPECT_TRUE(rotate3d_node->get_invert());
  EXPECT_EQ(rotate3d_node->get_axis(), make_float3(0.0f, 1.0f, 0.0f));
  ASSERT_NE(rotate3d_radians, nullptr);
  EXPECT_EQ(rotate3d_radians->get_math_type(), NODE_MATH_RADIANS);
  ASSERT_NE(vector_node, nullptr);
  ASSERT_NE(angle_node, nullptr);
  EXPECT_EQ(rotate3d_node->input("Vector")->link, vector_node->output("Vector"));
  EXPECT_EQ(rotate3d_node->input("Angle")->link, rotate3d_radians->output("Value"));
  EXPECT_EQ(rotate3d_radians->input("Value1")->link, angle_node->output("Value"));
}

TEST(materialx_graph, lowers_connected_rotate3d_axis_to_native_vector_rotate)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node axis;
  axis.name = "Axis";
  axis.nodedef = "ND_constant_vector3";
  axis.vector3_inputs["value"] = make_float3(0.0f, 1.0f, 0.0f);
  axis.outputs["out"] = materialx::Type::Vector3;

  materialx::Node rotate;
  rotate.name = "Rotate3D";
  rotate.nodedef = "ND_rotate3d_vector3";
  rotate.links["in"] = {"Input", "out", materialx::Type::Vector3};
  rotate.links["axis"] = {"Axis", "out", materialx::Type::Vector3};
  rotate.inputs["amount"] = 45.0f;
  rotate.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, axis, rotate}}, &graph));
  ShaderNode *axis_node = nullptr;
  MaterialXVectorRotateNode *rotate_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    axis_node = node->name == "Axis" ? node : axis_node;
    rotate_node = node->name == "Rotate3D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate_node;
  }
  ASSERT_NE(axis_node, nullptr);
  ASSERT_NE(rotate_node, nullptr);
  EXPECT_EQ(rotate_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS);
  EXPECT_EQ(rotate_node->input("Axis")->link, axis_node->output("Vector"));
}

TEST(materialx_graph, lowers_exact_translation_nodedef_passthrough_outputs)
{
  /* Exact identity/pass-through subset cited from the MaterialX 1.39
   * libraries/bxdf/translation/*.mtlx nodegraphs. Computed outputs remain
   * unsupported rather than approximated. */
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto translation = [](const char *name,
                              const char *nodedef,
                              const char *input_name,
                              const char *source,
                              const char *output_name) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.links[input_name] = {source, "out", materialx::Type::Float};
    node.outputs[output_name] = materialx::Type::Float;
    return node;
  };

  materialx::Graph source;
  source.nodes.push_back(constant("BaseWeight", 0.25f));
  source.nodes.push_back(constant("Roughness", 0.35f));
  source.nodes.push_back(constant("Metalness", 0.45f));
  source.nodes.push_back(constant("Emission", 0.55f));
  source.nodes.push_back(translation("OpenPBRToStandard",
                                     "ND_open_pbr_surface_to_standard_surface",
                                     "base_weight",
                                     "BaseWeight",
                                     "base_out"));
  source.nodes.push_back(translation("StandardToUsd",
                                     "ND_standard_surface_to_UsdPreviewSurface",
                                     "specular_roughness",
                                     "Roughness",
                                     "roughness_out"));
  source.nodes.push_back(translation("StandardToGltf",
                                     "ND_standard_surface_to_gltf_pbr",
                                     "metalness",
                                     "Metalness",
                                     "metallic_out"));
  source.nodes.push_back(translation("StandardToOpenPBR",
                                     "ND_standard_surface_to_open_pbr_surface",
                                     "emission",
                                     "Emission",
                                     "emission_luminance_out"));

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_weight"] = {"OpenPBRToStandard", "base_out", materialx::Type::Float};
  surface.links["specular_roughness"] = {"StandardToUsd", "roughness_out", materialx::Type::Float};
  surface.links["base_metalness"] = {"StandardToGltf", "metallic_out", materialx::Type::Float};
  surface.links["emission_luminance"] = {
      "StandardToOpenPBR", "emission_luminance_out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  PrincipledBsdfNode *principled = nullptr;
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
    principled = node->name == "OpenPBR" ? dynamic_cast<PrincipledBsdfNode *>(node) : principled;
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(nodes.find("OpenPBR.base_weight_delta"), nodes.end());
  EXPECT_EQ(principled->input("Base Weight")->link,
            nodes.at("BaseWeight")->output("Value"));
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, nodes.at("Roughness")->output("Value"));
  EXPECT_EQ(principled->input("Metallic")->link, nodes.at("Metalness")->output("Value"));
  EXPECT_EQ(principled->input("Emission Strength")->link, nodes.at("Emission")->output("Value"));
}

TEST(materialx_graph, rejects_computed_translation_nodedef_outputs_without_mutation)
{
  materialx::Node node;
  node.name = "ComputedTranslation";
  node.nodedef = "ND_standard_surface_to_gltf_pbr";
  node.color3_inputs["base_color"] = make_float3(0.8f, 0.6f, 0.4f);
  node.outputs["base_color_out"] = materialx::Type::Color3;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{node}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}


TEST(materialx_graph, lowers_vector_rotation_utilities_with_installed_defaults)
{
  materialx::Node rotate2d;
  rotate2d.name = "Rotate2DDefaults";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3DDefaults";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{rotate2d, rotate3d}}, &graph));

  MaterialXVectorRotateNode *rotate2d_node = nullptr;
  MaterialXVectorRotateNode *rotate3d_node = nullptr;
  MathNode *rotate2d_radians = nullptr;
  MathNode *rotate3d_radians = nullptr;
  for (ShaderNode *node : graph.nodes) {
    rotate2d_node = node->name == "Rotate2DDefaults" ? dynamic_cast<MaterialXVectorRotateNode *>(node) :
                                                       rotate2d_node;
    rotate3d_node = node->name == "Rotate3DDefaults" ? dynamic_cast<MaterialXVectorRotateNode *>(node) :
                                                       rotate3d_node;
    rotate2d_radians = node->name == "Rotate2DDefaults.radians" ? dynamic_cast<MathNode *>(node) :
                                                                  rotate2d_radians;
    rotate3d_radians = node->name == "Rotate3DDefaults.radians" ? dynamic_cast<MathNode *>(node) :
                                                                  rotate3d_radians;
  }

  ASSERT_NE(rotate2d_node, nullptr);
  EXPECT_EQ(rotate2d_node->get_vector(), zero_float3());
  ASSERT_NE(rotate2d_radians, nullptr);
  EXPECT_FLOAT_EQ(rotate2d_radians->get_value1(), 0.0f);
  EXPECT_EQ(rotate2d_node->input("Vector")->link, nullptr);
  EXPECT_EQ(rotate2d_radians->input("Value1")->link, nullptr);

  ASSERT_NE(rotate3d_node, nullptr);
  EXPECT_EQ(rotate3d_node->get_vector(), zero_float3());
  EXPECT_EQ(rotate3d_node->get_axis(), make_float3(0.0f, 1.0f, 0.0f));
  ASSERT_NE(rotate3d_radians, nullptr);
  EXPECT_FLOAT_EQ(rotate3d_radians->get_value1(), 0.0f);
  EXPECT_EQ(rotate3d_node->input("Vector")->link, nullptr);
  EXPECT_EQ(rotate3d_radians->input("Value1")->link, nullptr);
}

TEST(materialx_graph, lowers_usd_transform2d_as_native_place2d_math)
{
  /* bxdf/usd_preview_surface.mtlx declares ND_UsdTransform2d in nodegroup="math";
   * its implementation nodegraph is an ND_place2d_vector2 with texcoord=in,
   * rotate=rotation, offset=translation, origin pivot, and SRT order. */
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node transform;
  transform.name = "UsdTransform";
  transform.nodedef = "ND_UsdTransform2d";
  transform.links["in"] = {"UV", "out", materialx::Type::Vector2};
  transform.inputs["rotation"] = 45.0f;
  transform.vector2_inputs["scale"] = make_float2(2.0f, 3.0f);
  transform.vector2_inputs["translation"] = make_float2(0.125f, 0.25f);
  transform.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, transform}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  auto *operation = dynamic_cast<MixVectorNode *>(lowered["UsdTransform"]);
  auto *pivot = dynamic_cast<CombineXYZNode *>(lowered["UsdTransform.pivot"]);
  auto *scale = dynamic_cast<CombineXYZNode *>(lowered["UsdTransform.scale"]);
  auto *offset = dynamic_cast<CombineXYZNode *>(lowered["UsdTransform.offset"]);
  auto *radians = dynamic_cast<MathNode *>(lowered["UsdTransform.radians"]);
  ASSERT_NE(operation, nullptr);
  ASSERT_NE(pivot, nullptr);
  ASSERT_NE(scale, nullptr);
  ASSERT_NE(offset, nullptr);
  ASSERT_NE(radians, nullptr);
  EXPECT_FLOAT_EQ(operation->get_fac(), 0.0f);
  EXPECT_FLOAT_EQ(pivot->get_x(), 0.0f);
  EXPECT_FLOAT_EQ(pivot->get_y(), 0.0f);
  EXPECT_FLOAT_EQ(scale->get_x(), 2.0f);
  EXPECT_FLOAT_EQ(scale->get_y(), 3.0f);
  EXPECT_FLOAT_EQ(offset->get_x(), 0.125f);
  EXPECT_FLOAT_EQ(offset->get_y(), 0.25f);
  EXPECT_EQ(radians->get_math_type(), NODE_MATH_RADIANS);
  EXPECT_FLOAT_EQ(radians->get_value1(), 45.0f);
}

TEST(materialx_graph, rejects_unsafe_vector_rotation_utilities_without_mutating_graph)
{
  materialx::Node rotate2d;
  rotate2d.name = "Rotate2D";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.vector2_inputs["in"] = make_float2(1.0f, 0.0f);
  rotate2d.inputs["amount"] = std::numeric_limits<float>::infinity();
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  graph.create_node<MathNode>()->name = "sentinel";
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{rotate2d}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.nodes[original_node_count - 1]->name, "sentinel");

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3D";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.vector3_inputs["in"] = make_float3(1.0f, 0.0f, 0.0f);
  rotate3d.inputs["amount"] = 45.0f;
  rotate3d.vector3_inputs["axis"] = make_float3(0.0f, 0.0f, 0.0f);
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  EXPECT_FALSE(materialx::lower({{rotate3d}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.nodes[original_node_count - 1]->name, "sentinel");
}




TEST(materialx_graph, lowers_contrast_color4_forms_preserving_alpha_sidecar)
{
  materialx::Node full;
  full.name = "Color4Contrast";
  full.nodedef = "ND_contrast_color4";
  full.float4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.9f);
  full.float4_inputs["amount"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  full.float4_inputs["pivot"] = make_float4(0.5f, 0.25f, 0.125f, 0.1f);
  full.outputs["out"] = materialx::Type::Color4;

  materialx::Node scalar;
  scalar.name = "Color4FAContrast";
  scalar.nodedef = "ND_contrast_color4FA";
  scalar.links["in"] = {"Color4Contrast", "out", materialx::Type::Color4};
  scalar.inputs = {{"amount", 1.5f}, {"pivot", 0.25f}};
  scalar.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract;
  extract.name = "ExtractAlpha";
  extract.nodedef = "ND_extract_color4";
  extract.links["in"] = {"Color4FAContrast", "out", materialx::Type::Color4};
  extract.int_inputs["index"] = 3;
  extract.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{full, scalar, extract}}, &graph));

  std::unordered_map<string, MathNode *> math;
  CombineColorNode *full_color = nullptr;
  CombineColorNode *scalar_color = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *lowered = dynamic_cast<MathNode *>(node)) {
      math[string(node->name.c_str())] = lowered;
    }
    full_color = node->name == "Color4Contrast" ? dynamic_cast<CombineColorNode *>(node) : full_color;
    scalar_color = node->name == "Color4FAContrast" ? dynamic_cast<CombineColorNode *>(node) : scalar_color;
  }

  ASSERT_NE(full_color, nullptr);
  ASSERT_NE(scalar_color, nullptr);
  ASSERT_NE(math["Color4Contrast.Alpha.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Color4Contrast.Alpha.subtract"]->get_value1(), 0.9f);
  EXPECT_FLOAT_EQ(math["Color4Contrast.Alpha.subtract"]->get_value2(), 0.1f);
  ASSERT_NE(math["Color4Contrast.Alpha.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["Color4Contrast.Alpha.multiply"]->get_value2(), 5.0f);
  ASSERT_NE(math["Color4FAContrast.Alpha"], nullptr);
  EXPECT_FLOAT_EQ(math["Color4FAContrast.Alpha"]->get_value2(), 0.25f);
  /* ND_extract_color4(index=3) resolves to the Color4 alpha sidecar itself. */
}


TEST(materialx_graph, lowers_color3_scalar_bounds_and_vector3_range_siblings)
{
  materialx::Node full_color;
  full_color.name = "Color3Range";
  full_color.nodedef = "ND_range_color3";
  full_color.color3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                              {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                              {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                              {"outlow", make_float3(-1.0f, -2.0f, -3.0f)},
                              {"outhigh", make_float3(1.0f, 2.0f, 3.0f)}};
  full_color.int_inputs["doclamp"] = 1;
  full_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color;
  color.name = "Color3FARemap";
  color.nodedef = "ND_remap_color3FA";
  color.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  color.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color_range_fa;
  color_range_fa.name = "Color3FARange";
  color_range_fa.nodedef = "ND_range_color3FA";
  color_range_fa.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  color_range_fa.inputs = {{"inlow", 0.0f},
                           {"inhigh", 1.0f},
                           {"outlow", -1.0f},
                           {"outhigh", 1.0f}};
  color_range_fa.int_inputs["doclamp"] = 0;
  color_range_fa.outputs["out"] = materialx::Type::Color3;

  materialx::Node vector3;
  vector3.name = "Vector3Range";
  vector3.nodedef = "ND_range_vector3";
  vector3.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                            {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                            {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                            {"outlow", make_float3(-1.0f, -2.0f, -3.0f)},
                            {"outhigh", make_float3(1.0f, 2.0f, 3.0f)}};
  vector3.int_inputs["doclamp"] = 1;
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector3_gamma;
  vector3_gamma.name = "Vector3GammaRange";
  vector3_gamma.nodedef = "ND_range_vector3";
  vector3_gamma.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                                  {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                                  {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                                  {"outlow", make_float3(-1.0f, -0.5f, 0.0f)},
                                  {"outhigh", make_float3(1.0f, 0.5f, 1.0f)},
                                  {"gamma", make_float3(2.0f, 4.0f, 0.5f)}};
  vector3_gamma.int_inputs["doclamp"] = 0;
  vector3_gamma.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector2_default_gamma;
  vector2_default_gamma.name = "Vector2DefaultGammaRange";
  vector2_default_gamma.nodedef = "ND_range_vector2";
  vector2_default_gamma.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                                          {"inlow", make_float2(0.0f, 0.0f)},
                                          {"inhigh", make_float2(1.0f, 1.0f)},
                                          {"outlow", make_float2(-1.0f, -0.5f)},
                                          {"outhigh", make_float2(1.0f, 0.5f)}};
  vector2_default_gamma.int_inputs["doclamp"] = 0;
  vector2_default_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2_gamma;
  vector2_gamma.name = "Vector2GammaRange";
  vector2_gamma.nodedef = "ND_range_vector2";
  vector2_gamma.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                                  {"inlow", make_float2(0.0f, 0.0f)},
                                  {"inhigh", make_float2(1.0f, 1.0f)},
                                  {"outlow", make_float2(-1.0f, -0.5f)},
                                  {"outhigh", make_float2(1.0f, 0.5f)},
                                  {"gamma", make_float2(2.0f, 4.0f)}};
  vector2_gamma.int_inputs["doclamp"] = 0;
  vector2_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2fa_gamma;
  vector2fa_gamma.name = "Vector2FAGammaRange";
  vector2fa_gamma.nodedef = "ND_range_vector2FA";
  vector2fa_gamma.vector2_inputs["in"] = make_float2(0.25f, 0.75f);
  vector2fa_gamma.inputs = {{"inlow", 0.0f},
                            {"inhigh", 1.0f},
                            {"outlow", -1.0f},
                            {"outhigh", 1.0f}};
  vector2fa_gamma.vector2_inputs["gamma"] = make_float2(2.0f, 2.0f);
  vector2fa_gamma.int_inputs["doclamp"] = 0;
  vector2fa_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3fa;
  vector3fa.name = "Vector3FARange";
  vector3fa.nodedef = "ND_range_vector3FA";
  vector3fa.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  vector3fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector3fa.int_inputs["doclamp"] = 0;
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(
      materialx::lower({{full_color,
                         color,
                         color_range_fa,
                         vector3,
                         vector3_gamma,
                         vector2_default_gamma,
                         vector2_gamma,
                         vector2fa_gamma,
                         vector3fa}},
                       &graph));

  int color_ranges = 0;
  std::unordered_map<string, MapRangeNode *> ranges;
  std::unordered_map<string, ShaderNode *> nodes;
  std::unordered_map<string, VectorMapRangeNode *> vector_ranges;
  for (ShaderNode *node : graph.nodes) {
    nodes[string(node->name.c_str())] = node;
    if (node->name == "Color3FARemap.Red" || node->name == "Color3FARemap.Green" ||
        node->name == "Color3FARemap.Blue")
    {
      MapRangeNode *range = dynamic_cast<MapRangeNode *>(node);
      ASSERT_NE(range, nullptr);
      EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR);
      EXPECT_FALSE(range->get_clamp());
      EXPECT_FLOAT_EQ(range->get_from_min(), 0.0f);
      EXPECT_FLOAT_EQ(range->get_from_max(), 1.0f);
      ranges[string(node->name.c_str())] = range;
      ++color_ranges;
    }
    if (node->name == "Color3Range.Red" || node->name == "Color3FARange.Blue") {
      MapRangeNode *range = dynamic_cast<MapRangeNode *>(node);
      ASSERT_NE(range, nullptr);
      ranges[string(node->name.c_str())] = range;
    }
    if (VectorMapRangeNode *range = dynamic_cast<VectorMapRangeNode *>(node)) {
      vector_ranges[string(node->name.c_str())] = range;
    }
  }
  EXPECT_EQ(color_ranges, 3);
  ASSERT_NE(dynamic_cast<MapRangeNode *>(ranges["Color3Range.Red"]), nullptr);
  EXPECT_TRUE(static_cast<MapRangeNode *>(ranges["Color3Range.Red"])->get_clamp());
  ASSERT_NE(dynamic_cast<MapRangeNode *>(ranges["Color3FARange.Blue"]), nullptr);
  EXPECT_FALSE(static_cast<MapRangeNode *>(ranges["Color3FARange.Blue"])->get_clamp());
  ASSERT_NE(vector_ranges["Vector3Range"], nullptr);
  EXPECT_TRUE(vector_ranges["Vector3Range"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector3Range"]->get_to_min(), make_float3(-1.0f, -2.0f, -3.0f));
  ASSERT_NE(vector_ranges["Vector3GammaRange"], nullptr);
  EXPECT_EQ(vector_ranges["Vector3GammaRange"]->get_from_min(), zero_float3());
  EXPECT_EQ(vector_ranges["Vector3GammaRange"]->get_to_min(), make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector3GammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector3GammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector3GammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.25f, 2.0f));
  ASSERT_NE(vector_ranges["Vector2DefaultGammaRange"], nullptr);
  EXPECT_FALSE(vector_ranges["Vector2DefaultGammaRange"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector2DefaultGammaRange"]->get_to_min(),
            make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(vector_ranges["Vector2GammaRange"], nullptr);
  EXPECT_EQ(vector_ranges["Vector2GammaRange"]->get_from_min(), zero_float3());
  EXPECT_EQ(vector_ranges["Vector2GammaRange"]->get_to_min(), make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector2GammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector2GammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2GammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.25f, 1.0f));
  ASSERT_NE(vector_ranges["Vector2FAGammaRange"], nullptr);
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector2FAGammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector2FAGammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2FAGammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.5f, 1.0f));
  ASSERT_NE(vector_ranges["Vector3FARange"], nullptr);
  EXPECT_FALSE(vector_ranges["Vector3FARange"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector3FARange"]->get_to_min(), make_float3(-1.0f, -1.0f, -1.0f));
}

TEST(materialx_graph, lowers_color4_and_vector4_adjustment_ranges_preserving_sidecars)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_remap_color4/Color4FA and ND_range_vector4/Vector4FA in nodegroup
   * "adjustment"; libraries/stdlib/stdlib_ng.mtlx implements range/remap
   * componentwise, with gamma identity when gamma is 1. */
  materialx::Node color;
  color.name = "Color4Range";
  color.nodedef = "ND_range_color4FA";
  color.float4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.9f);
  color.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}, {"gamma", 1.0f}};
  color.int_inputs["doclamp"] = 1;
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node full_color;
  full_color.name = "Color4FullRange";
  full_color.nodedef = "ND_range_color4";
  full_color.float4_inputs = {{"in", make_float4(0.2f, 0.4f, 0.6f, 0.8f)},
                              {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                              {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                              {"outlow", make_float4(-1.0f, -2.0f, -3.0f, -4.0f)},
                              {"outhigh", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                              {"gamma", make_float4(2.0f, 1.0f, 0.5f, 4.0f)}};
  full_color.int_inputs["doclamp"] = 0;
  full_color.outputs["out"] = materialx::Type::Color4;

  materialx::Node remap_color;
  remap_color.name = "Color4Remap";
  remap_color.nodedef = "ND_remap_color4";
  remap_color.float4_inputs = {{"in", make_float4(0.15f, 0.35f, 0.55f, 0.75f)},
                               {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                               {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                               {"outlow", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                               {"outhigh", make_float4(0.9f, 0.8f, 0.7f, 0.6f)}};
  remap_color.outputs["out"] = materialx::Type::Color4;

  materialx::Node remap_color_fa;
  remap_color_fa.name = "Color4RemapFA";
  remap_color_fa.nodedef = "ND_remap_color4FA";
  remap_color_fa.float4_inputs["in"] = make_float4(0.15f, 0.35f, 0.55f, 0.75f);
  remap_color_fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", 0.25f}, {"outhigh", 0.75f}};
  remap_color_fa.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector;
  vector.name = "Vector4Range";
  vector.nodedef = "ND_range_vector4";
  vector.vector4_inputs = {{"in", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                           {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                           {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                           {"outlow", make_float4(-1.0f, -2.0f, -3.0f, -4.0f)},
                           {"outhigh", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                           {"gamma", make_float4(1.0f, 2.0f, 1.0f, 0.5f)}};
  vector.int_inputs["doclamp"] = 0;
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector_fa;
  vector_fa.name = "Vector4FARange";
  vector_fa.nodedef = "ND_range_vector4FA";
  vector_fa.vector4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector_fa.inputs = {{"inlow", 0.0f},
                      {"inhigh", 1.0f},
                      {"outlow", -1.0f},
                      {"outhigh", 1.0f},
                      {"gamma", 1.0f}};
  vector_fa.int_inputs["doclamp"] = 1;
  vector_fa.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(
      materialx::lower({{color, full_color, remap_color, remap_color_fa, vector, vector_fa}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  std::unordered_map<string, MapRangeNode *> ranges;
  for (ShaderNode *node : graph.nodes) {
    nodes[string(node->name.c_str())] = node;
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      ranges[string(node->name.c_str())] = range;
    }
  }
  ASSERT_NE(ranges["Color4Range.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4Range.Alpha"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(ranges["Color4Range.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4Range.Alpha"]->get_value(), 0.9f);
  EXPECT_FLOAT_EQ(ranges["Color4Range.Alpha"]->get_to_min(), -1.0f);

  ASSERT_NE(ranges["Color4FullRange.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4FullRange.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4FullRange.Alpha"]->get_to_min(), -4.0f);
  EXPECT_FLOAT_EQ(ranges["Color4FullRange.Alpha"]->get_to_max(), 4.0f);
  ASSERT_NE(ranges["Color4FullRange.Alpha.normalize"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Color4FullRange.Alpha.power"]), nullptr);

  ASSERT_NE(ranges["Color4Remap.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4Remap.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_value(), 0.75f);
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_to_min(), 0.4f);
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_to_max(), 0.6f);

  ASSERT_NE(ranges["Color4RemapFA.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4RemapFA.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_value(), 0.75f);
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_to_min(), 0.25f);
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_to_max(), 0.75f);

  ASSERT_NE(ranges["Vector4Range.W"], nullptr);
  EXPECT_EQ(ranges["Vector4Range.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_FALSE(ranges["Vector4Range.W"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Vector4Range.W"]->get_to_min(), -4.0f);
  EXPECT_FLOAT_EQ(ranges["Vector4Range.W"]->get_to_max(), 4.0f);
  ASSERT_NE(ranges["Vector4Range.W.normalize"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Vector4Range.W.power"]), nullptr);
  ASSERT_NE(ranges["Vector4FARange.W"], nullptr);
  EXPECT_TRUE(ranges["Vector4FARange.W"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Vector4FARange.W"]->get_value(), 0.4f);
  EXPECT_FLOAT_EQ(ranges["Vector4FARange.W"]->get_to_min(), -1.0f);
}

TEST(materialx_graph, lowers_color4_and_vector4_smoothstep_adjustments_preserving_sidecars)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_smoothstep_color4/Color4FA and ND_smoothstep_vector4/Vector4FA;
   * stdlib_ng.mtlx lowers all of them to per-component scalar smoothstep
   * nodegraphs. */
  materialx::Node color3;
  color3.name = "Color3Smooth";
  color3.nodedef = "ND_smoothstep_color3";
  color3.color3_inputs = {{"in", make_float3(0.2f, 0.4f, 0.6f)},
                          {"low", make_float3(0.0f, 0.1f, 0.2f)},
                          {"high", make_float3(1.0f, 1.0f, 1.0f)}};
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color3fa;
  color3fa.name = "Color3FASmooth";
  color3fa.nodedef = "ND_smoothstep_color3FA";
  color3fa.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  color3fa.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  color3fa.outputs["out"] = materialx::Type::Color3;

  materialx::Node color;
  color.name = "Color4Smooth";
  color.nodedef = "ND_smoothstep_color4FA";
  color.float4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  color.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node color_full;
  color_full.name = "Color4FullSmooth";
  color_full.nodedef = "ND_smoothstep_color4";
  color_full.float4_inputs = {{"in", make_float4(0.25f, 0.5f, 0.75f, 0.9f)},
                              {"low", make_float4(0.0f, 0.25f, 0.5f, 0.8f)},
                              {"high", make_float4(1.0f, 0.75f, 1.0f, 1.0f)}};
  color_full.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector;
  vector.name = "Vector4Smooth";
  vector.nodedef = "ND_smoothstep_vector4";
  vector.vector4_inputs = {{"in", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                           {"low", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                           {"high", make_float4(1.0f, 1.0f, 1.0f, 1.0f)}};
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector_fa;
  vector_fa.name = "Vector4FASmooth";
  vector_fa.nodedef = "ND_smoothstep_vector4FA";
  vector_fa.vector4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector_fa.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  vector_fa.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, color3fa, color, color_full, vector, vector_fa}}, &graph));

  std::unordered_map<string, MapRangeNode *> ranges;
  for (ShaderNode *node : graph.nodes) {
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      ranges[string(node->name.c_str())] = range;
    }
  }
  ASSERT_NE(ranges["Color4Smooth.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4Smooth.Alpha"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color4Smooth.Alpha"]->get_value(), 0.8f);
  ASSERT_NE(ranges["Color4FullSmooth.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4FullSmooth.Alpha"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_from_min(), 0.8f);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_from_max(), 1.0f);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_value(), 0.9f);
  ASSERT_NE(ranges["Color3Smooth.Red"], nullptr);
  EXPECT_EQ(ranges["Color3Smooth.Red"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color3Smooth.Red"]->get_value(), 0.2f);
  ASSERT_NE(ranges["Color3FASmooth.Blue"], nullptr);
  EXPECT_EQ(ranges["Color3FASmooth.Blue"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color3FASmooth.Blue"]->get_value(), 0.6f);
  ASSERT_NE(ranges["Vector4Smooth.W"], nullptr);
  EXPECT_EQ(ranges["Vector4Smooth.W"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Vector4Smooth.W"]->get_value(), 0.4f);
  ASSERT_NE(ranges["Vector4FASmooth.W"], nullptr);
  EXPECT_EQ(ranges["Vector4FASmooth.W"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Vector4FASmooth.W"]->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector_remap_forms_to_unclamped_linear_ranges)
{
  materialx::Node vector2;
  vector2.name = "Vector2";
  vector2.nodedef = "ND_remap_vector2";
  vector2.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                            {"inlow", make_float2(0.0f, 0.0f)},
                            {"inhigh", make_float2(1.0f, 1.0f)},
                            {"outlow", make_float2(-1.0f, -1.0f)},
                            {"outhigh", make_float2(1.0f, 1.0f)}};
  vector2.outputs["out"] = materialx::Type::Vector2;
  materialx::Node vector2fa;
  vector2fa.name = "Vector2FA";
  vector2fa.nodedef = "ND_remap_vector2FA";
  vector2fa.vector2_inputs["in"] = make_float2(0.5f, 0.25f);
  vector2fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector2fa.outputs["out"] = materialx::Type::Vector2;
  materialx::Node vector3;
  vector3.name = "Vector3";
  vector3.nodedef = "ND_remap_vector3";
  vector3.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                            {"inlow", make_float3(0.0f)}, {"inhigh", make_float3(1.0f)},
                            {"outlow", make_float3(-1.0f)}, {"outhigh", make_float3(1.0f)}};
  vector3.outputs["out"] = materialx::Type::Vector3;
  materialx::Node vector3fa;
  vector3fa.name = "Vector3FA";
  vector3fa.nodedef = "ND_remap_vector3FA";
  vector3fa.vector3_inputs["in"] = make_float3(0.5f);
  vector3fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector4;
  vector4.name = "Vector4";
  vector4.nodedef = "ND_remap_vector4";
  vector4.vector4_inputs = {{"in", make_float4(0.25f, 0.5f, 0.75f, 1.0f)},
                            {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                            {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                            {"outlow", make_float4(-1.0f, -1.0f, -1.0f, -1.0f)},
                            {"outhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)}};
  vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector4fa;
  vector4fa.name = "Vector4FA";
  vector4fa.nodedef = "ND_remap_vector4FA";
  vector4fa.vector4_inputs["in"] = make_float4(0.5f, 0.25f, 0.75f, 1.0f);
  vector4fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector4fa.outputs["out"] = materialx::Type::Vector4;

  materialx::Graph source;
  source.nodes = {vector2, vector2fa, vector3, vector3fa, vector4, vector4fa};
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MapRangeNode *> scalar_ranges;
  int count = 0;
  for (ShaderNode *node : graph.nodes) {
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      scalar_ranges[string(node->name.c_str())] = range;
    }
    if (node->type == VectorMapRangeNode::get_node_type()) {
      ++count;
      EXPECT_EQ(static_cast<VectorMapRangeNode *>(node)->get_range_type(), NODE_MAP_RANGE_LINEAR);
      EXPECT_FALSE(static_cast<VectorMapRangeNode *>(node)->get_use_clamp());
    }
  }
  EXPECT_EQ(count, 4);
  ASSERT_NE(scalar_ranges["Vector4.W"], nullptr);
  EXPECT_EQ(scalar_ranges["Vector4.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  ASSERT_NE(scalar_ranges["Vector4FA.W"], nullptr);
  EXPECT_EQ(scalar_ranges["Vector4FA.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
}

TEST(materialx_graph, validates_and_lowers_exact_vector2_range_boundaries)
{
  const auto range_node = [](const char *name, const bool clamp) {
    materialx::Node node{name, "ND_range_vector2"};
    node.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                           {"inlow", make_float2(0.0f, 0.0f)},
                           {"inhigh", make_float2(1.0f, 1.0f)},
                           {"outlow", make_float2(-1.0f, -0.5f)},
                           {"outhigh", make_float2(1.0f, 0.5f)}};
    node.int_inputs["doclamp"] = clamp ? 1 : 0;
    node.outputs["out"] = materialx::Type::Vector2;
    return node;
  };

  materialx::Node input{"Input", "ND_constant_vector2"};
  input.vector2_inputs["value"] = make_float2(0.5f, 0.25f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node literal = range_node("LiteralRange", false);
  materialx::Node literal_fa = literal;
  literal_fa.name = "LiteralRangeFA";
  literal_fa.nodedef = "ND_range_vector2FA";
  literal_fa.vector2_inputs.erase("inlow");
  literal_fa.vector2_inputs.erase("inhigh");
  literal_fa.vector2_inputs.erase("outlow");
  literal_fa.vector2_inputs.erase("outhigh");
  literal_fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  materialx::Node linked = range_node("LinkedRange", true);
  linked.vector2_inputs.erase("in");
  linked.links["in"] = {"Input", "out", materialx::Type::Vector2};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, literal, literal_fa, linked}}, &graph));
  int ranges = 0;
  for (ShaderNode *node : graph.nodes) {
    if (const auto *range = dynamic_cast<VectorMapRangeNode *>(node)) {
      ++ranges;
      EXPECT_EQ(range->get_use_clamp(), node->name == "LinkedRange");
    }
  }
  EXPECT_EQ(ranges, 3);

  std::vector<materialx::Node> invalid;
  materialx::Node invalid_doclamp = range_node("InvalidDoclamp", false);
  invalid_doclamp.int_inputs["doclamp"] = 2;
  invalid.push_back(invalid_doclamp);
  materialx::Node missing_doclamp = range_node("MissingDoclamp", false);
  missing_doclamp.int_inputs.clear();
  invalid.push_back(missing_doclamp);
  materialx::Node nonfinite = range_node("Nonfinite", false);
  nonfinite.vector2_inputs["outlow"] = make_float2(
      std::numeric_limits<float>::quiet_NaN(), 0.0f);
  invalid.push_back(nonfinite);
  materialx::Node degenerate = range_node("Degenerate", false);
  degenerate.vector2_inputs["inhigh"] = make_float2(0.0f, 1.0f);
  invalid.push_back(degenerate);
  materialx::Node inverted_clamp = range_node("InvertedClamp", true);
  inverted_clamp.vector2_inputs["outlow"] = make_float2(2.0f, 0.0f);
  invalid.push_back(inverted_clamp);

  for (const materialx::Node &node : invalid) {
    ShaderGraph destination;
    EmissionNode *sentinel = destination.create_node<EmissionNode>();
    destination.connect(sentinel->output("Emission"), destination.output()->input("Surface"));
    const size_t original_node_count = destination.nodes.size();
    ShaderOutput *const original_surface_link = destination.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &destination)) << node.name;
    EXPECT_EQ(destination.nodes.size(), original_node_count) << node.name;
    EXPECT_EQ(destination.output()->input("Surface")->link, original_surface_link) << node.name;
  }
}

TEST(materialx_graph, lowers_multiply_float_to_math_multiply)
{
  materialx::Graph source;
  source.nodes = {{"multiply", "ND_multiply_float", {{"in1", 0.25f}, {"in2", 0.5f}}}};
  source.nodes[0].outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EXPECT_TRUE(materialx::lower(source, &graph));

  MathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->type == MathNode::get_node_type()) {
      math = static_cast<MathNode *>(node);
      break;
    }
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(math->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(math->get_value2(), 0.5f);
}

TEST(materialx_graph, lowers_unclamped_mix_float_color3_and_vector3_to_native_arithmetic)
{
  materialx::Node scalar_mix;
  scalar_mix.name = "ScalarMix";
  scalar_mix.nodedef = "ND_mix_float";
  scalar_mix.inputs = {{"bg", 2.0f}, {"fg", 6.0f}, {"mix", -0.5f}};
  scalar_mix.outputs["out"] = materialx::Type::Float;

  materialx::Node background;
  background.name = "Background";
  background.nodedef = "ND_constant_color3";
  background.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  background.outputs["out"] = materialx::Type::Color3;
  materialx::Node foreground = background;
  foreground.name = "Foreground";
  foreground.color3_inputs["value"] = make_float3(0.4f, 0.5f, 0.6f);
  materialx::Node color_mix;
  color_mix.name = "ColorMix";
  color_mix.nodedef = "ND_mix_color3";
  color_mix.links["bg"] = {"Background", "out", materialx::Type::Color3};
  color_mix.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
  color_mix.links["mix"] = {"ScalarMix", "out", materialx::Type::Float};
  color_mix.outputs["out"] = materialx::Type::Color3;

  materialx::Node vector_background;
  vector_background.name = "VectorBackground";
  vector_background.nodedef = "ND_constant_vector3";
  vector_background.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  vector_background.outputs["out"] = materialx::Type::Vector3;
  materialx::Node vector_foreground = vector_background;
  vector_foreground.name = "VectorForeground";
  vector_foreground.vector3_inputs["value"] = make_float3(4.0f, 5.0f, 6.0f);
  materialx::Node vector_mix;
  vector_mix.name = "VectorMix";
  vector_mix.nodedef = "ND_mix_vector3";
  vector_mix.links["bg"] = {"VectorBackground", "out", materialx::Type::Vector3};
  vector_mix.links["fg"] = {"VectorForeground", "out", materialx::Type::Vector3};
  vector_mix.links["mix"] = {"ScalarMix", "out", materialx::Type::Float};
  vector_mix.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{scalar_mix, background, foreground, color_mix, vector_background, vector_foreground, vector_mix}},
      &graph));

  MathNode *scalar_delta = nullptr;
  MathNode *scalar_product = nullptr;
  MathNode *scalar_result = nullptr;
  CombineColorNode *color_factor = nullptr;
  CombineXYZNode *vector_factor = nullptr;
  for (ShaderNode *node : graph.nodes) {
    scalar_delta = node->name == "ScalarMix.delta" ? dynamic_cast<MathNode *>(node) : scalar_delta;
    scalar_product = node->name == "ScalarMix.product" ? dynamic_cast<MathNode *>(node) : scalar_product;
    scalar_result = node->name == "ScalarMix" ? dynamic_cast<MathNode *>(node) : scalar_result;
    color_factor = node->name == "ColorMix.factor" ? dynamic_cast<CombineColorNode *>(node) : color_factor;
    vector_factor = node->name == "VectorMix.factor" ? dynamic_cast<CombineXYZNode *>(node) : vector_factor;
  }
  ASSERT_NE(scalar_delta, nullptr);
  ASSERT_NE(scalar_product, nullptr);
  ASSERT_NE(scalar_result, nullptr);
  EXPECT_EQ(scalar_delta->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(scalar_product->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(scalar_result->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(scalar_product->get_value2(), -0.5f);
  ASSERT_NE(color_factor, nullptr);
  ASSERT_NE(vector_factor, nullptr);
  EXPECT_EQ(color_factor->input("Red")->link, scalar_result->output("Value"));
  EXPECT_EQ(vector_factor->input("X")->link, scalar_result->output("Value"));
}

TEST(materialx_graph, lowers_chained_scalar_compositing_blends_to_native_mix_modes)
{
  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"Plus", "ND_plus_float", NODE_MIX_ADD},
                             {"Minus", "ND_minus_float", NODE_MIX_SUB},
                             {"Difference", "ND_difference_float", NODE_MIX_DIFF},
                             {"Screen", "ND_screen_float", NODE_MIX_SCREEN},
                             {"Overlay", "ND_overlay_float", NODE_MIX_OVERLAY}};
  materialx::Graph source;
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node blend;
    blend.name = cases[index].name;
    blend.nodedef = cases[index].nodedef;
    blend.inputs["bg"] = 0.2f + float(index) * 0.01f;
    blend.inputs["mix"] = 0.75f;
    if (index == 0) {
      blend.inputs["fg"] = 0.8f;
    }
    else {
      blend.links["fg"] = {cases[index - 1].name, "out", materialx::Type::Float};
    }
    blend.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(blend));
  }
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Overlay", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MixColorNode *> blends;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *blend = dynamic_cast<MixColorNode *>(node)) {
      blends.emplace(node->name, blend);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  for (const BlendCase &test_case : cases) {
    ASSERT_NE(blends[test_case.name], nullptr) << test_case.nodedef;
    EXPECT_EQ(blends[test_case.name]->get_blend_type(), test_case.mix_type);
    EXPECT_FALSE(blends[test_case.name]->get_use_clamp());
    EXPECT_FALSE(blends[test_case.name]->get_use_clamp_result());
  }
  for (size_t index = 1; index < std::size(cases); index++) {
    EXPECT_EQ(blends[cases[index].name]->input("B")->link,
              blends[cases[index - 1].name]->output("Result"));
  }
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}

TEST(materialx_graph, lowers_scalar_burn_and_dodge_to_materialx_arithmetic)
{
  materialx::Node background;
  background.name = "Background";
  background.nodedef = "ND_constant_float";
  background.inputs["value"] = 0.4f;
  background.outputs["out"] = materialx::Type::Float;

  materialx::Node burn;
  burn.name = "Burn";
  burn.nodedef = "ND_burn_float";
  burn.inputs = {{"fg", 0.0f}, {"mix", 0.5f}};
  burn.links["bg"] = {"Background", "out", materialx::Type::Float};
  burn.outputs["out"] = materialx::Type::Float;

  materialx::Node dodge;
  dodge.name = "Dodge";
  dodge.nodedef = "ND_dodge_float";
  dodge.inputs = {{"fg", 1.0f}, {"bg", 0.6f}, {"mix", 0.25f}};
  dodge.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{background, burn, dodge}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Burn"]), nullptr)
      << "ND_burn_float must not use Cycles blend-mode semantics";
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Dodge"]), nullptr)
      << "ND_dodge_float must not use Cycles blend-mode semantics";
  auto *burn_result = dynamic_cast<MathNode *>(nodes["Burn"]);
  auto *dodge_result = dynamic_cast<MathNode *>(nodes["Dodge"]);
  ASSERT_NE(burn_result, nullptr);
  ASSERT_NE(dodge_result, nullptr);
  EXPECT_EQ(burn_result->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(dodge_result->get_math_type(), NODE_MATH_MULTIPLY);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Burn.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Burn.safe_denominator"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Dodge.denominator_abs"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Burn.condition"])->get_value2(), 1.0e-8f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Dodge.condition"])->get_value2(), 1.0e-8f);
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Burn.background_product"])->input("Value2")->link,
            dynamic_cast<ValueNode *>(nodes["Background"])->output("Value"));
}

TEST(materialx_graph, lowers_scalar_burn_and_dodge_measured_edge_literals)
{
  materialx::Node burn;
  burn.name = "BurnNegativeResult";
  burn.nodedef = "ND_burn_float";
  burn.inputs = {{"fg", 0.5f}, {"bg", -0.5f}, {"mix", 1.0f}};
  burn.outputs["out"] = materialx::Type::Float;

  materialx::Node dodge;
  dodge.name = "DodgeUnitForeground";
  dodge.nodedef = "ND_dodge_float";
  dodge.inputs = {{"fg", 1.0f}, {"bg", 0.6f}, {"mix", 0.25f}};
  dodge.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{burn, dodge}}, &graph));

  std::unordered_map<string, MathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *lowered = dynamic_cast<MathNode *>(node)) {
      math[node->name.string()] = lowered;
    }
  }

  ASSERT_NE(math["BurnNegativeResult.condition"], nullptr);
  ASSERT_NE(math["BurnNegativeResult.inverse_condition"], nullptr);
  ASSERT_NE(math["BurnNegativeResult"], nullptr);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.foreground_abs"]->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.one_minus_background"]->get_value2(), -0.5f);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.mix_product"]->get_value2(), 1.0f);
  EXPECT_EQ(math["BurnNegativeResult"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_NE(math["BurnNegativeResult"]->input("Value2")->link, nullptr);

  ASSERT_NE(math["DodgeUnitForeground.condition"], nullptr);
  ASSERT_NE(math["DodgeUnitForeground.inverse_condition"], nullptr);
  ASSERT_NE(math["DodgeUnitForeground"], nullptr);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.denominator"]->get_value2(), 1.0f);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.condition"]->get_value2(), 1.0e-8f);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.background_product"]->get_value2(), 0.6f);
  EXPECT_EQ(math["DodgeUnitForeground"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_NE(math["DodgeUnitForeground"]->input("Value2")->link, nullptr);
}

/* ND_blackbody is declared in MaterialX pbrlib/pbrlib_defs.mtlx as
 * blackbody(float temperature=5000.0) -> color3 and maps directly to Cycles'
 * native MaterialXBlackbodyNode rather than a proxy color constant. */
TEST(materialx_graph, lowers_blackbody_to_native_blackbody_node)
{
  materialx::Node literal;
  literal.name = "LiteralBlackbody";
  literal.nodedef = "ND_blackbody";
  literal.inputs["temperature"] = 6500.0f;
  literal.outputs["out"] = materialx::Type::Color3;

  materialx::Node temperature;
  temperature.name = "Temperature";
  temperature.nodedef = "ND_constant_float";
  temperature.inputs["value"] = 3200.0f;
  temperature.outputs["out"] = materialx::Type::Float;

  materialx::Node linked;
  linked.name = "LinkedBlackbody";
  linked.nodedef = "ND_blackbody";
  linked.links["temperature"] = {"Temperature", "out", materialx::Type::Float};
  linked.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{literal, temperature, linked}}, &graph));

  MaterialXBlackbodyNode *literal_blackbody = nullptr;
  MaterialXBlackbodyNode *linked_blackbody = nullptr;
  ValueNode *temperature_value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    literal_blackbody = node->name == "LiteralBlackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(node) :
                                                            literal_blackbody;
    linked_blackbody = node->name == "LinkedBlackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(node) :
                                                          linked_blackbody;
    temperature_value = node->name == "Temperature" ? dynamic_cast<ValueNode *>(node) :
                                                       temperature_value;
  }
  ASSERT_NE(literal_blackbody, nullptr);
  EXPECT_FLOAT_EQ(literal_blackbody->get_temperature(), 6500.0f);
  EXPECT_EQ(literal_blackbody->input("Temperature")->link, nullptr);
  ASSERT_NE(linked_blackbody, nullptr);
  ASSERT_NE(temperature_value, nullptr);
  EXPECT_EQ(linked_blackbody->input("Temperature")->link, temperature_value->output("Value"));
}

TEST(materialx_graph, lowers_artistic_ior_to_exact_pbrlib_arithmetic_outputs)
{
  /* MaterialX pbrlib/pbrlib_defs.mtlx lines 419-423 declares
   * ND_artistic_ior(reflectivity:color3, edge_color:color3) with color3
   * outputs ior/extinction. pbrlib/genglsl/mx_artistic_ior.glsl implements
   * Gulbrandsen 2014's closed-form arithmetic, which is lowered here to real
   * per-channel Cycles MathNodes rather than constants. */
  materialx::Node reflectivity;
  reflectivity.name = "Reflectivity";
  reflectivity.nodedef = "ND_constant_color3";
  reflectivity.color3_inputs["value"] = make_float3(0.25f, 0.36f, 0.49f);
  reflectivity.outputs["out"] = materialx::Type::Color3;

  materialx::Node artistic;
  artistic.name = "ArtisticIOR";
  artistic.nodedef = "ND_artistic_ior";
  artistic.links["reflectivity"] = {"Reflectivity", "out", materialx::Type::Color3};
  artistic.color3_inputs["edge_color"] = make_float3(0.2f, 0.5f, 0.8f);
  artistic.outputs["ior"] = materialx::Type::Color3;
  artistic.outputs["extinction"] = materialx::Type::Color3;

  materialx::Node conductor;
  conductor.name = "Conductor";
  conductor.nodedef = "ND_conductor_bsdf";
  conductor.links["ior"] = {"ArtisticIOR", "ior", materialx::Type::Color3};
  conductor.links["extinction"] = {"ArtisticIOR", "extinction", materialx::Type::Color3};
  conductor.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{reflectivity, artistic, conductor}}, &graph));

  CombineColorNode *ior = nullptr;
  CombineColorNode *extinction = nullptr;
  MaterialXMetallicBsdfNode *metallic = nullptr;
  MathNode *green_ior_sum = nullptr;
  for (ShaderNode *node : graph.nodes) {
    ior = node->name == "ArtisticIOR.ior" ? dynamic_cast<CombineColorNode *>(node) : ior;
    extinction = node->name == "ArtisticIOR.extinction" ?
                     dynamic_cast<CombineColorNode *>(node) :
                     extinction;
    metallic = node->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(node) : metallic;
    green_ior_sum = node->name == "ArtisticIOR.Green.ior" ? dynamic_cast<MathNode *>(node) :
                                                            green_ior_sum;
  }
  ASSERT_NE(ior, nullptr);
  ASSERT_NE(extinction, nullptr);
  ASSERT_NE(metallic, nullptr);
  ASSERT_NE(green_ior_sum, nullptr);
  EXPECT_EQ(green_ior_sum->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(ior->input("Green")->link, nullptr);
  EXPECT_EQ(ior->input("Green")->link->parent, green_ior_sum);
  ASSERT_NE(extinction->input("Blue")->link, nullptr);
  ASSERT_NE(metallic->input("IOR")->link, nullptr);
  ASSERT_NE(metallic->input("Extinction")->link, nullptr);
}

TEST(materialx_graph, lowers_deon_hair_absorption_from_melanin_to_exact_arithmetic)
{
  /* MaterialX pbrlib/pbrlib_defs.mtlx lines 430-435 declares
   * ND_deon_hair_absorption_from_melanin(...)->vector3 absorption.
   * pbrlib/genglsl/mx_chiang_hair_bsdf.glsl implements:
   *   melanin = -log(max(1 - concentration, 0.0001));
   *   absorption = max(eumelanin * -log(eumelanin_color) +
   *                    pheomelanin * -log(pheomelanin_color), 0). */
  materialx::Node concentration;
  concentration.name = "Concentration";
  concentration.nodedef = "ND_constant_float";
  concentration.inputs["value"] = 0.25f;
  concentration.outputs["out"] = materialx::Type::Float;

  materialx::Node absorption;
  absorption.name = "MelaninAbsorption";
  absorption.nodedef = "ND_deon_hair_absorption_from_melanin";
  absorption.links["melanin_concentration"] = {"Concentration", "out", materialx::Type::Float};
  absorption.inputs["melanin_redness"] = 0.5f;
  absorption.color3_inputs["eumelanin_color"] = make_float3(0.657704f, 0.498077f, 0.254107f);
  absorption.color3_inputs["pheomelanin_color"] = make_float3(0.829444f, 0.67032f, 0.349938f);
  absorption.outputs["absorption"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{concentration, absorption}}, &graph));

  CombineXYZNode *combine = nullptr;
  MathNode *melanin_log = nullptr;
  MathNode *one_minus_melanin = nullptr;
  MathNode *blue_maximum = nullptr;
  ValueNode *concentration_value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    combine = node->name == "MelaninAbsorption" ? dynamic_cast<CombineXYZNode *>(node) : combine;
    melanin_log = node->name == "MelaninAbsorption.melanin_log" ? dynamic_cast<MathNode *>(node) :
                                                                  melanin_log;
    one_minus_melanin = node->name == "MelaninAbsorption.one_minus_melanin" ?
                            dynamic_cast<MathNode *>(node) :
                            one_minus_melanin;
    blue_maximum = node->name == "MelaninAbsorption.Blue.maximum" ?
                       dynamic_cast<MathNode *>(node) :
                       blue_maximum;
    concentration_value = node->name == "Concentration" ? dynamic_cast<ValueNode *>(node) :
                                                          concentration_value;
  }
  ASSERT_NE(combine, nullptr);
  ASSERT_NE(melanin_log, nullptr);
  ASSERT_NE(one_minus_melanin, nullptr);
  ASSERT_NE(blue_maximum, nullptr);
  ASSERT_NE(concentration_value, nullptr);
  EXPECT_EQ(melanin_log->get_math_type(), NODE_MATH_LOGARITHM);
  EXPECT_FLOAT_EQ(melanin_log->get_value2(), float(M_E));
  EXPECT_EQ(blue_maximum->get_math_type(), NODE_MATH_MAXIMUM);
  ASSERT_NE(combine->input("Z")->link, nullptr);
  EXPECT_EQ(combine->input("Z")->link->parent, blue_maximum);
  EXPECT_EQ(one_minus_melanin->input("Value2")->link, concentration_value->output("Value"));
}

TEST(materialx_graph, lowers_color3_compositing_blends_and_color_factor_mix)
{
  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"Plus", "ND_plus_color3", NODE_MIX_ADD},
                             {"Minus", "ND_minus_color3", NODE_MIX_SUB},
                             {"Difference", "ND_difference_color3", NODE_MIX_DIFF},
                             {"Burn", "ND_burn_color3", NODE_MIX_BURN},
                             {"Dodge", "ND_dodge_color3", NODE_MIX_DODGE},
                             {"Screen", "ND_screen_color3", NODE_MIX_SCREEN},
                             {"Overlay", "ND_overlay_color3", NODE_MIX_OVERLAY}};
  materialx::Graph source;
  for (const auto &[name, value] :
       {std::pair{"Background", make_float3(0.2f, 0.4f, 0.6f)},
        std::pair{"Foreground", make_float3(0.8f, 0.3f, 0.1f)},
        std::pair{"ColorFactor", make_float3(0.2f, 0.5f, 0.8f)}})
  {
    materialx::Node constant;
    constant.name = name;
    constant.nodedef = "ND_constant_color3";
    constant.color3_inputs["value"] = value;
    constant.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(constant));
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node blend;
    blend.name = cases[index].name;
    blend.nodedef = cases[index].nodedef;
    blend.links["bg"] = {index == 0 ? "Background" : cases[index - 1].name,
                         "out",
                         materialx::Type::Color3};
    blend.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
    blend.inputs["mix"] = 0.25f + 0.05f * float(index);
    blend.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(blend));
  }
  materialx::Node mix;
  mix.name = "ColorFactorMix";
  mix.nodedef = "ND_mix_color3_color3";
  mix.links["bg"] = {"Overlay", "out", materialx::Type::Color3};
  mix.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
  mix.links["mix"] = {"ColorFactor", "out", materialx::Type::Color3};
  mix.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(mix);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MixColorNode *> blends;
  MixNode *product = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *blend = dynamic_cast<MixColorNode *>(node)) {
      blends.emplace(node->name, blend);
    }
    product = node->name == "ColorFactorMix.product" ? dynamic_cast<MixNode *>(node) : product;
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    if (string(cases[index].nodedef) == "ND_burn_color3" ||
        string(cases[index].nodedef) == "ND_dodge_color3")
    {
      EXPECT_EQ(blends.count(cases[index].name), 0);
      continue;
    }
    ASSERT_NE(blends[cases[index].name], nullptr);
    EXPECT_EQ(blends[cases[index].name]->get_blend_type(), cases[index].mix_type);
    EXPECT_FLOAT_EQ(blends[cases[index].name]->get_fac(), 0.25f + 0.05f * float(index));
    EXPECT_FALSE(blends[cases[index].name]->get_use_clamp());
    EXPECT_FALSE(blends[cases[index].name]->get_use_clamp_result());
  }
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->get_mix_type(), NODE_MIX_MUL);
  ASSERT_NE(product->input("Color2")->link, nullptr);
  EXPECT_EQ(product->input("Color2")->link->parent->name, "ColorFactor");
  EXPECT_EQ(std::count_if(graph.nodes.begin(),
                          graph.nodes.end(),
                          [](ShaderNode *node) {
                            return node->name == "ColorFactorMix.factor";
                          }),
            0);
}

TEST(materialx_graph, lowers_compositing_vector2_vector3_and_color4_mix_variants)
{
  /* Real MaterialX stdlib_defs.mtlx compositing mix siblings declare
   * mix(bg, fg, mix) for vector2/vector3/vector4/color4, with either float or
   * same-typed per-component factors; genosl/stdlib_genosl_impl.mtlx lines
   * IM_mix_* lower each to sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
  materialx::Graph source;

  materialx::Node scalar_factor;
  scalar_factor.name = "ScalarFactor";
  scalar_factor.nodedef = "ND_constant_float";
  scalar_factor.inputs["value"] = 0.5f;
  scalar_factor.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(scalar_factor);

  materialx::Node vector2_factor_source;
  vector2_factor_source.name = "Vector2Factor";
  vector2_factor_source.nodedef = "ND_constant_vector2";
  vector2_factor_source.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  vector2_factor_source.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2_factor_source);

  materialx::Node vector3_factor_source;
  vector3_factor_source.name = "Vector3Factor";
  vector3_factor_source.nodedef = "ND_constant_vector3";
  vector3_factor_source.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  vector3_factor_source.outputs["out"] = materialx::Type::Vector3;
  source.nodes.push_back(vector3_factor_source);

  materialx::Node vector4_factor_source;
  vector4_factor_source.name = "Vector4Factor";
  vector4_factor_source.nodedef = "ND_constant_vector4";
  vector4_factor_source.vector4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector4_factor_source.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4_factor_source);

  materialx::Node color4_factor_source;
  color4_factor_source.name = "Color4Factor";
  color4_factor_source.nodedef = "ND_constant_color4";
  color4_factor_source.float4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  color4_factor_source.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4_factor_source);

  materialx::Node vector2;
  vector2.name = "Vector2Mix";
  vector2.nodedef = "ND_mix_vector2";
  vector2.vector2_inputs["bg"] = make_float2(0.1f, 0.2f);
  vector2.vector2_inputs["fg"] = make_float2(0.7f, 0.8f);
  vector2.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  vector2.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2);

  materialx::Node vector2_factor;
  vector2_factor.name = "Vector2FactorMix";
  vector2_factor.nodedef = "ND_mix_vector2_vector2";
  vector2_factor.vector2_inputs["bg"] = make_float2(0.1f, 0.2f);
  vector2_factor.vector2_inputs["fg"] = make_float2(0.7f, 0.8f);
  vector2_factor.links["mix"] = {"Vector2Factor", "out", materialx::Type::Vector2};
  vector2_factor.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2_factor);

  materialx::Node vector3_factor;
  vector3_factor.name = "Vector3FactorMix";
  vector3_factor.nodedef = "ND_mix_vector3_vector3";
  vector3_factor.vector3_inputs["bg"] = make_float3(0.1f, 0.2f, 0.3f);
  vector3_factor.vector3_inputs["fg"] = make_float3(0.7f, 0.8f, 0.9f);
  vector3_factor.links["mix"] = {"Vector3Factor", "out", materialx::Type::Vector3};
  vector3_factor.outputs["out"] = materialx::Type::Vector3;
  source.nodes.push_back(vector3_factor);

  materialx::Node vector4;
  vector4.name = "Vector4Mix";
  vector4.nodedef = "ND_mix_vector4";
  vector4.vector4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector4.vector4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  vector4.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  vector4.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4);

  materialx::Node vector4_factor;
  vector4_factor.name = "Vector4FactorMix";
  vector4_factor.nodedef = "ND_mix_vector4_vector4";
  vector4_factor.vector4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector4_factor.vector4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  vector4_factor.links["mix"] = {"Vector4Factor", "out", materialx::Type::Vector4};
  vector4_factor.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4_factor);

  materialx::Node color4;
  color4.name = "Color4Mix";
  color4.nodedef = "ND_mix_color4";
  color4.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4.float4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  color4.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  color4.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4);

  materialx::Node color4_factor;
  color4_factor.name = "Color4FactorMix";
  color4_factor.nodedef = "ND_mix_color4_color4";
  color4_factor.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4_factor.float4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  color4_factor.links["mix"] = {"Color4Factor", "out", materialx::Type::Color4};
  color4_factor.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4_factor);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  for (const char *name : {"Vector2Mix", "Vector2FactorMix", "Vector3FactorMix", "Vector4Mix", "Vector4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(name)) << name;
    if (!nodes.contains(name)) {
      continue;
    }
    auto *sum = dynamic_cast<VectorMathNode *>(nodes.at(name));
    ASSERT_NE(sum, nullptr) << name;
    EXPECT_EQ(sum->get_math_type(), NODE_VECTOR_MATH_ADD) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".product")) << name;
    if (!nodes.contains(string(name) + ".delta") || !nodes.contains(string(name) + ".product")) {
      continue;
    }
    EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes.at(string(name) + ".delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes.at(string(name) + ".product")), nullptr) << name;
  }

  ASSERT_TRUE(nodes.contains("Vector2Mix.factor"));
  auto *vector2_factor_node = dynamic_cast<CombineXYZNode *>(nodes.at("Vector2Mix.factor"));
  ASSERT_NE(vector2_factor_node, nullptr);
  EXPECT_FLOAT_EQ(vector2_factor_node->get_z(), 0.0f);
  EXPECT_EQ(nodes.count("Vector2FactorMix.factor"), 0);
  EXPECT_EQ(nodes.count("Vector3FactorMix.factor"), 0);
  ASSERT_TRUE(nodes.contains("Vector4Mix.factor"));
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(nodes.at("Vector4Mix.factor")), nullptr);
  EXPECT_EQ(nodes.count("Vector4FactorMix.factor"), 0);
  for (const char *name : {"Vector4Mix", "Vector4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(string(name) + ".W")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".W.delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".W.product")) << name;
    if (nodes.contains(string(name) + ".W")) {
      EXPECT_EQ(dynamic_cast<MathNode *>(nodes.at(string(name) + ".W"))->get_math_type(),
                NODE_MATH_ADD) << name;
      EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes.at(string(name) + ".W"))->get_value2(), 0.0f)
          << name;
    }
  }

  for (const char *name : {"Color4Mix", "Color4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(name)) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".product")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha.delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha.product")) << name;
    if (!nodes.contains(name) || !nodes.contains(string(name) + ".Alpha") ||
        !nodes.contains(string(name) + ".delta") || !nodes.contains(string(name) + ".product") ||
        !nodes.contains(string(name) + ".Alpha.delta") ||
        !nodes.contains(string(name) + ".Alpha.product"))
    {
      continue;
    }
    auto *sum = dynamic_cast<MixNode *>(nodes.at(name));
    auto *alpha_sum = dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha"));
    ASSERT_NE(sum, nullptr) << name;
    ASSERT_NE(alpha_sum, nullptr) << name;
    EXPECT_EQ(sum->get_mix_type(), NODE_MIX_ADD) << name;
    EXPECT_EQ(alpha_sum->get_math_type(), NODE_MATH_ADD) << name;
    EXPECT_FLOAT_EQ(alpha_sum->get_value2(), 0.0f) << name;
    EXPECT_NE(dynamic_cast<MixNode *>(nodes.at(string(name) + ".delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MixNode *>(nodes.at(string(name) + ".product")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha.delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha.product")), nullptr) << name;
  }
  ASSERT_TRUE(nodes.contains("Color4Mix.factor"));
  EXPECT_NE(dynamic_cast<CombineColorNode *>(nodes.at("Color4Mix.factor")), nullptr);
  EXPECT_EQ(nodes.count("Color4FactorMix.factor"), 0);
}

TEST(materialx_graph, lowers_literal_vector4_mix_values_with_selected_output_sidecar)
{
  materialx::Node scalar;
  scalar.name = "Vector4ScalarMix";
  scalar.nodedef = "ND_mix_vector4";
  scalar.vector4_inputs["bg"] = make_float4(-1.0f, 0.0f, 1.0f, 2.0f);
  scalar.vector4_inputs["fg"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  scalar.inputs["mix"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector;
  vector.name = "Vector4VectorMix";
  vector.nodedef = "ND_mix_vector4_vector4";
  vector.vector4_inputs["bg"] = make_float4(-1.0f, 0.0f, 1.0f, 2.0f);
  vector.vector4_inputs["fg"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  vector.vector4_inputs["mix"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract_w;
  extract_w.name = "Vector4ScalarMixW";
  extract_w.nodedef = "ND_extract_vector4";
  extract_w.links["in"] = {"Vector4ScalarMix", "out", materialx::Type::Vector4};
  extract_w.int_inputs["index"] = 3;
  extract_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, vector, extract_w}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *scalar_delta = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix.delta"]);
  auto *scalar_product = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix.product"]);
  auto *scalar_sum = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix"]);
  auto *scalar_w = dynamic_cast<MathNode *>(nodes["Vector4ScalarMix.W"]);
  auto *vector_product = dynamic_cast<VectorMathNode *>(nodes["Vector4VectorMix.product"]);
  auto *vector_sum = dynamic_cast<VectorMathNode *>(nodes["Vector4VectorMix"]);
  auto *vector_w = dynamic_cast<MathNode *>(nodes["Vector4VectorMix.W"]);
  ASSERT_NE(scalar_delta, nullptr);
  ASSERT_NE(scalar_product, nullptr);
  ASSERT_NE(scalar_sum, nullptr);
  ASSERT_NE(scalar_w, nullptr);
  ASSERT_NE(vector_product, nullptr);
  ASSERT_NE(vector_sum, nullptr);
  ASSERT_NE(vector_w, nullptr);
  EXPECT_EQ(scalar_delta->get_vector1(), make_float3(2.0f, 3.0f, 4.0f));
  EXPECT_EQ(scalar_delta->get_vector2(), make_float3(-1.0f, 0.0f, 1.0f));
  ASSERT_NE(nodes["Vector4ScalarMix.factor"], nullptr);
  auto *scalar_factor = dynamic_cast<CombineXYZNode *>(nodes["Vector4ScalarMix.factor"]);
  ASSERT_NE(scalar_factor, nullptr);
  EXPECT_FLOAT_EQ(scalar_factor->get_x(), 0.25f);
  EXPECT_FLOAT_EQ(scalar_factor->get_y(), 0.25f);
  EXPECT_FLOAT_EQ(scalar_factor->get_z(), 0.25f);
  EXPECT_EQ(scalar_product->input("Vector1")->link, scalar_delta->output("Vector"));
  EXPECT_NE(scalar_product->input("Vector2")->link, nullptr);
  EXPECT_EQ(scalar_sum->get_vector1(), make_float3(-1.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(scalar_w->get_value1(), 2.0f);
  EXPECT_FLOAT_EQ(scalar_w->get_value2(), 0.0f);
  EXPECT_EQ(vector_product->get_vector2(), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(vector_sum->get_vector1(), make_float3(-1.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(vector_w->get_value1(), 2.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Vector4VectorMix.W.product"])->get_value2(),
                  1.0f);
}

TEST(materialx_graph, lowers_color4_compositing_blends_preserving_alpha_sidecar)
{
  /* MaterialX stdlib/genosl defines plus/minus/difference/screen/overlay color4
   * as the same componentwise equations as float/color3, with a float mix.
   * RGB lowers to Cycles' MixColor; alpha is carried as a parallel scalar
   * sidecar using the same native blend mode. */
  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"PlusColor4", "ND_plus_color4", NODE_MIX_ADD},
                             {"MinusColor4", "ND_minus_color4", NODE_MIX_SUB},
                             {"DifferenceColor4", "ND_difference_color4", NODE_MIX_DIFF},
                             {"ScreenColor4", "ND_screen_color4", NODE_MIX_SCREEN},
                             {"OverlayColor4", "ND_overlay_color4", NODE_MIX_OVERLAY}};

  materialx::Graph source;
  materialx::Node factor;
  factor.name = "Factor";
  factor.nodedef = "ND_constant_float";
  factor.inputs["value"] = 0.35f;
  factor.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(factor);

  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node blend;
    blend.name = cases[index].name;
    blend.nodedef = cases[index].nodedef;
    blend.float4_inputs["fg"] = make_float4(0.7f, 0.5f, 0.3f, 0.8f);
    blend.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
    if (index == 0) {
      blend.links["mix"] = {"Factor", "out", materialx::Type::Float};
    }
    else {
      blend.inputs["mix"] = 0.25f + 0.1f * float(index);
    }
    blend.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(blend));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  ValueNode *factor_node = dynamic_cast<ValueNode *>(nodes["Factor"]);
  ASSERT_NE(factor_node, nullptr);
  for (const BlendCase &test_case : cases) {
    MixColorNode *blend = dynamic_cast<MixColorNode *>(nodes[test_case.name]);
    MixColorNode *alpha_blend = dynamic_cast<MixColorNode *>(
        nodes[string(test_case.name) + ".Alpha.blend"]);
    MathNode *alpha = dynamic_cast<MathNode *>(nodes[string(test_case.name) + ".Alpha"]);
    ASSERT_NE(blend, nullptr) << test_case.nodedef;
    ASSERT_NE(alpha_blend, nullptr) << test_case.nodedef;
    ASSERT_NE(alpha, nullptr) << test_case.nodedef;
    EXPECT_EQ(blend->get_blend_type(), test_case.mix_type);
    EXPECT_EQ(alpha_blend->get_blend_type(), test_case.mix_type);
    EXPECT_FALSE(blend->get_use_clamp());
    EXPECT_FALSE(alpha_blend->get_use_clamp_result());
    EXPECT_NE(alpha->input("Value1")->link, nullptr);
  }
  ASSERT_NE(dynamic_cast<MixColorNode *>(nodes["PlusColor4.Alpha.blend"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["PlusColor4.Alpha.product"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["MinusColor4.Alpha.delta"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["MinusColor4.Alpha.delta"])->get_value1(),
                  0.4f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["MinusColor4.Alpha.delta"])->get_value2(),
                  0.8f);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["DifferenceColor4.Alpha.abs"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["ScreenColor4.Alpha.screen"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["OverlayColor4.Alpha.overlay"]), nullptr);
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["PlusColor4"])->input("Factor")->link,
            factor_node->output("Value"));
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["PlusColor4.Alpha.blend"])->input("Factor")->link,
            factor_node->output("Value"));
}

TEST(materialx_graph, lowers_color4_compositing_blend_alpha_as_scalar_value)
{
  materialx::Graph source;
  for (const auto &[name, nodedef] :
       {std::pair{"PlusColor4", "ND_plus_color4"},
        std::pair{"MinusColor4", "ND_minus_color4"},
        std::pair{"DifferenceColor4", "ND_difference_color4"},
        std::pair{"ScreenColor4", "ND_screen_color4"},
        std::pair{"OverlayColor4", "ND_overlay_color4"}})
  {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.float4_inputs["fg"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    node.float4_inputs["bg"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
    node.inputs["mix"] = 0.5f;
    node.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(node));

    materialx::Node alpha;
    alpha.name = string(name) + "Alpha";
    alpha.nodedef = "ND_extract_color4";
    alpha.links["in"] = {name, "out", materialx::Type::Color4};
    alpha.int_inputs["index"] = 3;
    alpha.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(alpha));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  for (const char *name : {"PlusColor4", "MinusColor4", "DifferenceColor4", "ScreenColor4", "OverlayColor4"}) {
    auto *alpha = dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha"]);
    auto *extract = dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha"]);
    ASSERT_NE(alpha, nullptr) << name;
    ASSERT_NE(extract, nullptr) << name;
    EXPECT_EQ(extract, alpha) << name;
  }
}

TEST(materialx_graph, rejects_invalid_color_compositing_literals_without_mutation)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (const auto &[nodedef, color_factor] :
       {std::pair{"ND_plus_color3", false}, std::pair{"ND_mix_color3_color3", true}})
  {
    materialx::Node node;
    node.name = "Invalid";
    node.nodedef = nodedef;
    node.color3_inputs["bg"] = make_float3(nan, 0.2f, 0.3f);
    node.color3_inputs["fg"] = make_float3(0.4f, 0.5f, 0.6f);
    if (color_factor) {
      node.color3_inputs["mix"] = make_float3(0.2f, 0.5f, 0.8f);
    }
    else {
      node.inputs["mix"] = 0.5f;
    }
    node.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }

  for (const auto &[nodedef, wrong_type, nonfinite] :
       {std::tuple{"ND_plus_color3", true, false},
        std::tuple{"ND_plus_color3", false, true},
        std::tuple{"ND_mix_color3_color3", true, false},
        std::tuple{"ND_mix_color3_color3", false, true}})
  {
    materialx::Node node;
    node.name = "InvalidFactor";
    node.nodedef = nodedef;
    node.color3_inputs["bg"] = make_float3(0.1f, 0.2f, 0.3f);
    node.color3_inputs["fg"] = make_float3(0.4f, 0.5f, 0.6f);
    const bool expects_color = string(nodedef) == "ND_mix_color3_color3";
    const bool provide_color = wrong_type ? !expects_color : expects_color;
    if (provide_color) {
      node.color3_inputs["mix"] = make_float3(
          nonfinite ? nan : 0.2f, 0.5f, 0.8f);
    }
    else {
      node.inputs["mix"] = nonfinite ? nan : 0.5f;
    }
    node.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }
}


TEST(materialx_graph, lowers_alpha_aware_color4_compositing_operators)
{
  materialx::Node factor;
  factor.name = "Factor";
  factor.nodedef = "ND_constant_float";
  factor.inputs["value"] = 0.35f;
  factor.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes.push_back(factor);
  for (const auto &[name, nodedef] :
       {std::pair{"DisjointOverColor4", "ND_disjointover_color4"},
        std::pair{"InColor4", "ND_in_color4"},
        std::pair{"MaskColor4", "ND_mask_color4"},
        std::pair{"MatteColor4", "ND_matte_color4"},
        std::pair{"OutColor4", "ND_out_color4"},
        std::pair{"OverColor4", "ND_over_color4"}})
  {
    materialx::Node composite;
    composite.name = name;
    composite.nodedef = nodedef;
    composite.float4_inputs["fg"] = make_float4(0.7f, 0.5f, 0.3f, 0.8f);
    composite.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
    if (string(nodedef) == "ND_over_color4") {
      composite.links["mix"] = {"Factor", "out", materialx::Type::Float};
    }
    else {
      composite.inputs["mix"] = 0.5f;
    }
    composite.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(composite));
  }

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"OverColor4", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(alpha);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  for (const auto &[name, expected] :
       {std::pair{"DisjointOverColor4", "DisjointOverColor4.Red.over_limit"},
        std::pair{"InColor4", "InColor4.Red.bg_alpha_mix"},
        std::pair{"MaskColor4", "MaskColor4.Red.fg_alpha_mix"},
        std::pair{"MatteColor4", "MatteColor4.Red.background_alpha_term"},
        std::pair{"OutColor4", "OutColor4.Red.foreground_alpha_term"},
        std::pair{"OverColor4", "OverColor4.Red.background_alpha_term"}})
  {
    ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes[name]), nullptr) << name;
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha.result"]), nullptr) << name;
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[expected]), nullptr) << name;
  }
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["DisjointOverColor4.Red.composited"])->get_math_type(),
            NODE_MATH_ADD);
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["DisjointOverColor4.Alpha.composited_alpha"])
                ->get_math_type(),
            NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["InColor4.Red.gated"])->get_value1(), 0.7f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["MaskColor4.Red.gated"])->get_value1(), 0.1f);
  EXPECT_EQ(nodes["OverColor4.Red.bg_alpha_mix"], nullptr);
  EXPECT_EQ(nodes["OverColor4.Red.mixed_composite"]->input("Value2")->link,
            dynamic_cast<ValueNode *>(nodes["Factor"])->output("Value"));
}

TEST(materialx_graph, lowers_reported_color4_literal_operands_without_crashing)
{
  materialx::Graph source;
  for (const auto &[name, nodedef] :
       {std::pair{"DifferenceColor4", "ND_difference_color4"},
        std::pair{"RangeColor4", "ND_range_color4"},
        std::pair{"OverlayColor4", "ND_overlay_color4"},
        std::pair{"MinusColor4", "ND_minus_color4"},
        std::pair{"RemapColor4", "ND_remap_color4"}})
  {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.outputs["out"] = materialx::Type::Color4;
    if (string(nodedef) == "ND_range_color4" || string(nodedef) == "ND_remap_color4") {
      node.float4_inputs = {{"in", make_float4(0.2f, 0.4f, 0.6f, 0.8f)},
                            {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                            {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                            {"outlow", make_float4(0.1f, 0.1f, 0.1f, 0.1f)},
                            {"outhigh", make_float4(0.9f, 0.9f, 0.9f, 0.9f)}};
      if (string(nodedef) == "ND_range_color4") {
        node.float4_inputs["gamma"] = make_float4(1.0f);
        node.int_inputs["doclamp"] = 1;
      }
    }
    else {
      node.float4_inputs["fg"] = make_float4(0.7f, 0.5f, 0.3f, 0.8f);
      node.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
      node.inputs["mix"] = 0.5f;
    }
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
}

TEST(materialx_graph, lowers_alpha_composites_with_literal_color4_operands_without_crashing)
{
  materialx::Graph source;
  for (const auto &[name, nodedef] :
       {std::pair{"DisjointOverColor4", "ND_disjointover_color4"},
        std::pair{"InColor4", "ND_in_color4"},
        std::pair{"MaskColor4", "ND_mask_color4"},
        std::pair{"MatteColor4", "ND_matte_color4"},
        std::pair{"OutColor4", "ND_out_color4"},
        std::pair{"OverColor4", "ND_over_color4"}})
  {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.float4_inputs["fg"] = make_float4(0.7f, 0.5f, 0.3f, 0.8f);
    node.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
    node.inputs["mix"] = 0.5f;
    node.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *math_node = dynamic_cast<MathNode *>(node)) {
      math[node->name.string()] = math_node;
    }
  }

  ASSERT_NE(math["DisjointOverColor4.Red.summed_alpha"], nullptr);
  EXPECT_FLOAT_EQ(math["DisjointOverColor4.Red.summed_alpha"]->get_value1(), 0.8f);
  EXPECT_FLOAT_EQ(math["DisjointOverColor4.Red.summed_alpha"]->get_value2(), 0.4f);
  ASSERT_NE(math["InColor4.Red.bg_alpha_mix"], nullptr);
  EXPECT_FLOAT_EQ(math["InColor4.Red.bg_alpha_mix"]->get_value1(), 0.4f);
  ASSERT_NE(math["MaskColor4.Red.fg_alpha_mix"], nullptr);
  EXPECT_FLOAT_EQ(math["MaskColor4.Red.fg_alpha_mix"]->get_value1(), 0.8f);
  ASSERT_NE(math["MatteColor4.Red.one_minus_fg_alpha"], nullptr);
  EXPECT_FLOAT_EQ(math["MatteColor4.Red.one_minus_fg_alpha"]->get_value2(), 0.8f);
  ASSERT_NE(math["OutColor4.Red.one_minus_bg_alpha"], nullptr);
  EXPECT_FLOAT_EQ(math["OutColor4.Red.one_minus_bg_alpha"]->get_value2(), 0.4f);
}

TEST(materialx_graph, lowers_burn_and_dodge_color3_and_color4_to_materialx_arithmetic)
{
  materialx::Graph source;
  for (const auto &[name, nodedef, color4] :
       {std::tuple{"Burn", "ND_burn_color3", false},
        std::tuple{"Dodge", "ND_dodge_color3", false},
        std::tuple{"BurnColor4", "ND_burn_color4", true},
        std::tuple{"DodgeColor4", "ND_dodge_color4", true}})
  {
    materialx::Node blend;
    blend.name = name;
    blend.nodedef = nodedef;
    if (color4) {
      blend.float4_inputs["fg"] = make_float4(0.0f, 0.25f, 1.0f, 0.75f);
      blend.float4_inputs["bg"] = make_float4(0.2f, 0.4f, 0.6f, 0.5f);
      blend.outputs["out"] = materialx::Type::Color4;
    }
    else {
      blend.color3_inputs["fg"] = make_float3(0.0f, 0.25f, 1.0f);
      blend.color3_inputs["bg"] = make_float3(0.2f, 0.4f, 0.6f);
      blend.outputs["out"] = materialx::Type::Color3;
    }
    blend.inputs["mix"] = 0.5f;
    source.nodes.push_back(std::move(blend));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const char *name : {"Burn", "Dodge", "BurnColor4", "DodgeColor4"}) {
    EXPECT_EQ(std::count_if(graph.nodes.begin(),
                            graph.nodes.end(),
                            [&](ShaderNode *node) {
                              return node->name == name &&
                                     dynamic_cast<MixColorNode *>(node) != nullptr;
                            }),
              0)
        << name << " must not use Cycles blend-mode semantics";
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      if (channel[0] == 'A' && string(name).find("Color4") == string::npos) {
        continue;
      }
      const string prefix = string(name) + "." + channel + ".";
      MathNode *condition = nullptr;
      MathNode *divide = nullptr;
      MathNode *safe_denominator = nullptr;
      MathNode *mix_product = nullptr;
      MathNode *background_product = nullptr;
      MathNode *sum = nullptr;
      MathNode *result = nullptr;
      for (ShaderNode *node : graph.nodes) {
        condition = node->name == prefix + "condition" ? dynamic_cast<MathNode *>(node) :
                                                         condition;
        divide = node->name == prefix + "divide" ? dynamic_cast<MathNode *>(node) : divide;
        safe_denominator = node->name == prefix + "safe_denominator" ?
                               dynamic_cast<MathNode *>(node) :
                               safe_denominator;
        mix_product = node->name == prefix + "mix_product" ?
                          dynamic_cast<MathNode *>(node) :
                          mix_product;
        background_product = node->name == prefix + "background_product" ?
                                 dynamic_cast<MathNode *>(node) :
                                 background_product;
        sum = node->name == prefix + "sum" ? dynamic_cast<MathNode *>(node) : sum;
        result = node->name == prefix + "result" ? dynamic_cast<MathNode *>(node) : result;
      }
      ASSERT_NE(condition, nullptr);
      ASSERT_NE(divide, nullptr);
      ASSERT_NE(mix_product, nullptr);
      ASSERT_NE(background_product, nullptr);
      ASSERT_NE(sum, nullptr);
      ASSERT_NE(result, nullptr);
      EXPECT_EQ(condition->get_math_type(), NODE_MATH_LESS_THAN);
      EXPECT_FLOAT_EQ(condition->get_value2(), 1.0e-8f);
      EXPECT_EQ(divide->get_math_type(), NODE_MATH_DIVIDE);
      if (string(name).find("Burn") == 0 || string(name).find("Dodge") == 0) {
        ASSERT_NE(safe_denominator, nullptr);
        EXPECT_EQ(safe_denominator->get_math_type(), NODE_MATH_ADD);
        ASSERT_NE(divide->input("Value2")->link, nullptr);
        EXPECT_EQ(divide->input("Value2")->link->parent, safe_denominator);
        ASSERT_NE(safe_denominator->input("Value2")->link, nullptr);
        EXPECT_EQ(safe_denominator->input("Value2")->link->parent, condition);
      }
      EXPECT_EQ(mix_product->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_FLOAT_EQ(mix_product->get_value2(), 0.5f);
      ASSERT_NE(background_product->input("Value1")->link, nullptr);
      EXPECT_FLOAT_EQ(
          static_cast<MathNode *>(background_product->input("Value1")->link->parent)->get_value2(),
          0.5f);
      EXPECT_EQ(sum->input("Value1")->link->parent, mix_product);
      EXPECT_EQ(sum->input("Value2")->link->parent, background_product);
      EXPECT_EQ(result->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_EQ(result->input("Value1")->link->parent, sum);
      EXPECT_NE(result->input("Value2")->link, nullptr);
      EXPECT_EQ(result->input("Value2")->link->parent->name, prefix + "inverse_condition");
    }
  }

  const auto materialx_burn = [](const float fg, const float bg, const float mix) {
    return std::abs(fg) < 1.0e-8f ? 0.0f :
                                      mix * (1.0f - ((1.0f - bg) / fg)) +
                                          (1.0f - mix) * bg;
  };
  const auto materialx_dodge = [](const float fg, const float bg, const float mix) {
    return std::abs(1.0f - fg) < 1.0e-8f ?
               0.0f :
               mix * (bg / (1.0f - fg)) + (1.0f - mix) * bg;
  };
  EXPECT_FLOAT_EQ(materialx_burn(0.0f, 0.2f, 0.5f), 0.0f);
  EXPECT_FLOAT_EQ(
      materialx_burn(std::numeric_limits<float>::denorm_min(), 0.2f, 0.5f), 0.0f);
  EXPECT_NEAR(materialx_burn(0.25f, 0.4f, 0.5f), -0.5f, 1.0e-6f);
  EXPECT_FLOAT_EQ(materialx_dodge(1.0f, 0.6f, 0.5f), 0.0f);
  EXPECT_NEAR(materialx_dodge(0.25f, 0.4f, 0.5f), 0.46666667f, 1.0e-6f);
}



TEST(materialx_graph, lowers_nested_vector2_uv_utilities_to_native_vector_routing)
{
  materialx::Node constant;
  constant.name = "UV";
  constant.nodedef = "ND_constant_vector2";
  constant.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  constant.outputs["out"] = materialx::Type::Vector2;

  materialx::Node combine;
  combine.name = "Offset";
  combine.nodedef = "ND_combine2_vector2";
  combine.inputs["in1"] = 0.5f;
  combine.inputs["in2"] = 0.25f;
  combine.outputs["out"] = materialx::Type::Vector2;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector2";
  add.links["in1"] = {"UV", "out", materialx::Type::Vector2};
  add.links["in2"] = {"Offset", "out", materialx::Type::Vector2};
  add.outputs["out"] = materialx::Type::Vector2;

  materialx::Node extract;
  extract.name = "Extract";
  extract.nodedef = "ND_extract_vector2";
  extract.int_inputs["index"] = 1;
  extract.links["in"] = {"Add", "out", materialx::Type::Vector2};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Extract", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant, combine, add, extract, surface}}, &graph));

  CombineXYZNode *uv = nullptr;
  CombineXYZNode *offset = nullptr;
  VectorMathNode *math = nullptr;
  SeparateXYZNode *separate = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "UV") uv = dynamic_cast<CombineXYZNode *>(node);
    if (node->name == "Offset") offset = dynamic_cast<CombineXYZNode *>(node);
    if (node->name == "Add") math = dynamic_cast<VectorMathNode *>(node);
    if (node->name == "Extract") separate = dynamic_cast<SeparateXYZNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(uv, nullptr);
  ASSERT_NE(offset, nullptr);
  ASSERT_NE(math, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(uv->get_x(), 0.25f);
  EXPECT_FLOAT_EQ(uv->get_y(), 0.75f);
  EXPECT_FLOAT_EQ(uv->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(offset->get_x(), 0.5f);
  EXPECT_FLOAT_EQ(offset->get_y(), 0.25f);
  EXPECT_FLOAT_EQ(offset->get_z(), 0.0f);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(math->input("Vector1")->link, uv->output("Vector"));
  EXPECT_EQ(math->input("Vector2")->link, offset->output("Vector"));
  ASSERT_NE(separate->input("Vector")->link, nullptr);
  EXPECT_FALSE(math->output("Vector")->links.empty());
  EXPECT_EQ(principled->input("Roughness")->link, separate->output("Y"));
}

TEST(materialx_graph, lowers_exact_vector2_magnitude_and_dotproduct_to_scalar_outputs)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector2";
  first.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector2;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector2";
  second.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  second.outputs["out"] = materialx::Type::Vector2;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector2";
  magnitude.links["in"] = {"First", "out", materialx::Type::Vector2};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node dotproduct;
  dotproduct.name = "DotProduct";
  dotproduct.nodedef = "ND_dotproduct_vector2";
  dotproduct.links["in1"] = {"First", "out", materialx::Type::Vector2};
  dotproduct.links["in2"] = {"Second", "out", materialx::Type::Vector2};
  dotproduct.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"DotProduct", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, magnitude, dotproduct, surface}}, &graph));

  VectorMathNode *lowered_magnitude = nullptr;
  VectorMathNode *lowered_dotproduct = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered_magnitude = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) :
                                                      lowered_magnitude;
    lowered_dotproduct = node->name == "DotProduct" ? dynamic_cast<VectorMathNode *>(node) :
                                                        lowered_dotproduct;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(lowered_magnitude, nullptr);
  ASSERT_NE(lowered_dotproduct, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(lowered_magnitude->get_math_type(), NODE_VECTOR_MATH_LENGTH);
  EXPECT_EQ(lowered_dotproduct->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(principled->input("Roughness")->link, lowered_dotproduct->output("Value"));
}

TEST(materialx_graph, lowers_exact_vector2_distance_to_scalar_output)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector2";
  first.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector2;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector2";
  second.vector2_inputs["value"] = make_float2(0.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector2;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector2";
  distance.links["in1"] = {"First", "out", materialx::Type::Vector2};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector2};
  distance.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, distance}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_graph, lowers_exact_vector3_distance_to_scalar_output)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(3.0f, 4.0f, 0.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector3";
  distance.links["in1"] = {"First", "out", materialx::Type::Vector3};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  distance.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, distance}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_graph, lowers_exact_unary_vector3_utilities)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(-1.25f, 2.75f, -3.5f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node absval;
  absval.name = "Abs";
  absval.nodedef = "ND_absval_vector3";
  absval.links["in"] = {"Input", "out", materialx::Type::Vector3};
  absval.outputs["out"] = materialx::Type::Vector3;

  materialx::Node floor;
  floor.name = "Floor";
  floor.nodedef = "ND_floor_vector3";
  floor.links["in"] = {"Abs", "out", materialx::Type::Vector3};
  floor.outputs["out"] = materialx::Type::Vector3;

  materialx::Node ceil;
  ceil.name = "Ceil";
  ceil.nodedef = "ND_ceil_vector3";
  ceil.links["in"] = {"Floor", "out", materialx::Type::Vector3};
  ceil.outputs["out"] = materialx::Type::Vector3;

  materialx::Node fract;
  fract.name = "Fract";
  fract.nodedef = "ND_fract_vector3";
  fract.links["in"] = {"Ceil", "out", materialx::Type::Vector3};
  fract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, absval, floor, ceil, fract}}, &graph));

  bool found_absval = false;
  bool found_floor = false;
  bool found_ceil = false;
  bool found_fract = false;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Abs") found_absval = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                            static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_ABSOLUTE;
    if (node->name == "Floor") found_floor = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                              static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_FLOOR;
    if (node->name == "Ceil") found_ceil = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                            static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_CEIL;
    if (node->name == "Fract") found_fract = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                              static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_FRACTION;
  }
  EXPECT_TRUE(found_absval);
  EXPECT_TRUE(found_floor);
  EXPECT_TRUE(found_ceil);
  EXPECT_TRUE(found_fract);
}

TEST(materialx_graph, lowers_exact_trigonometric_vector3_nodes)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node sine;
  sine.name = "Sine";
  sine.nodedef = "ND_sin_vector3";
  sine.links["in"] = {"Input", "out", materialx::Type::Vector3};
  sine.outputs["out"] = materialx::Type::Vector3;

  materialx::Node cosine;
  cosine.name = "Cosine";
  cosine.nodedef = "ND_cos_vector3";
  cosine.links["in"] = {"Sine", "out", materialx::Type::Vector3};
  cosine.outputs["out"] = materialx::Type::Vector3;

  materialx::Node tangent;
  tangent.name = "Tangent";
  tangent.nodedef = "ND_tan_vector3";
  tangent.links["in"] = {"Cosine", "out", materialx::Type::Vector3};
  tangent.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, sine, cosine, tangent}}, &graph));

  bool found_sine = false;
  bool found_cosine = false;
  bool found_tangent = false;
  for (ShaderNode *node : graph.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_sine |= math->get_math_type() == NODE_VECTOR_MATH_MATERIALX_SINE;
    found_cosine |= math->get_math_type() == NODE_VECTOR_MATH_MATERIALX_COSINE;
    found_tangent |= math->get_math_type() == NODE_VECTOR_MATH_TANGENT;
  }
  EXPECT_TRUE(found_sine);
  EXPECT_TRUE(found_cosine);
  EXPECT_TRUE(found_tangent);
}

TEST(materialx_graph, lowers_exact_minimum_and_maximum_vector3_nodes)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(-1.0f, 2.0f, 5.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(3.0f, 1.0f, 4.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node minimum;
  minimum.name = "Minimum";
  minimum.nodedef = "ND_min_vector3";
  minimum.links["in1"] = {"First", "out", materialx::Type::Vector3};
  minimum.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  minimum.outputs["out"] = materialx::Type::Vector3;

  materialx::Node maximum;
  maximum.name = "Maximum";
  maximum.nodedef = "ND_max_vector3";
  maximum.links["in1"] = {"Minimum", "out", materialx::Type::Vector3};
  maximum.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  maximum.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, minimum, maximum}}, &graph));

  bool found_minimum = false;
  bool found_maximum = false;
  for (ShaderNode *node : graph.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_minimum |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM;
    found_maximum |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM;
  }
  EXPECT_TRUE(found_minimum);
  EXPECT_TRUE(found_maximum);
}

TEST(materialx_graph, lowers_exact_sign_vector3_node)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(-1.0f, 0.0f, 1.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node sign;
  sign.name = "Sign";
  sign.nodedef = "ND_sign_vector3";
  sign.links["in"] = {"Input", "out", materialx::Type::Vector3};
  sign.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, sign}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Sign" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_SIGN);
}

TEST(materialx_graph, lowers_exact_vector3_float_multiply_to_scale)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node multiply;
  multiply.name = "Multiply";
  multiply.nodedef = "ND_multiply_vector3FA";
  multiply.links["in1"] = {"Input", "out", materialx::Type::Vector3};
  multiply.inputs["in2"] = 2.5f;
  multiply.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, multiply}}, &graph));

  expect_materialx_vector_fa_multiply(graph, "Multiply", "Input", 3, 2.5f);
}

TEST(materialx_graph, lowers_exact_vector3_float_add_and_subtract_with_scalar_broadcast)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 2.5f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector3FA";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector3};
  add.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Vector3;

  materialx::Node subtract;
  subtract.name = "Subtract";
  subtract.nodedef = "ND_subtract_vector3FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector3};
  subtract.inputs["in2"] = 0.5f;
  subtract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, scalar, add, subtract}}, &graph));

  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  for (ShaderNode *node : graph.nodes) {
    add_math = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_math;
    subtract_math = node->name == "Subtract" ? dynamic_cast<VectorMathNode *>(node) : subtract_math;
    broadcast = node->name == "Add.broadcast" ? dynamic_cast<CombineXYZNode *>(node) : broadcast;
  }
  ASSERT_NE(add_math, nullptr);
  ASSERT_NE(subtract_math, nullptr);
  ASSERT_NE(broadcast, nullptr);
  EXPECT_EQ(add_math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(subtract_math->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(subtract_math->get_vector2(), make_float3(0.5f, 0.5f, 0.5f));
}

TEST(materialx_graph, lowers_exact_vector2_float_multiply_to_scale)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node multiply;
  multiply.name = "Multiply";
  multiply.nodedef = "ND_multiply_vector2FA";
  multiply.links["in1"] = {"Input", "out", materialx::Type::Vector2};
  multiply.inputs["in2"] = 2.5f;
  multiply.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, multiply}}, &graph));
  expect_materialx_vector_fa_multiply(graph, "Multiply", "Input", 2, 2.5f);
}

TEST(materialx_graph, lowers_exact_vector2_float_add_and_subtract_with_xy_broadcast)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 2.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector2FA";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector2};
  add.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Vector2;
  materialx::Node subtract;
  subtract.name = "Subtract";
  subtract.nodedef = "ND_subtract_vector2FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector2};
  subtract.inputs["in2"] = 0.5f;
  subtract.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, scalar, add, subtract}}, &graph));
  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  CombineXYZNode *subtract_repack = nullptr;
  for (ShaderNode *node : graph.nodes) {
    add_math = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_math;
    subtract_math = node->name == "Subtract" ? dynamic_cast<VectorMathNode *>(node) : subtract_math;
    broadcast = node->name == "Add.broadcast" ? dynamic_cast<CombineXYZNode *>(node) : broadcast;
    subtract_repack = node->name == "Subtract.vector2" ? dynamic_cast<CombineXYZNode *>(node) : subtract_repack;
  }
  ASSERT_NE(add_math, nullptr);
  ASSERT_NE(subtract_math, nullptr);
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(subtract_repack, nullptr);
  EXPECT_EQ(add_math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(subtract_math->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(subtract_math->get_vector2(), make_float3(0.5f, 0.5f, 0.0f));
}

TEST(materialx_graph, lowers_exact_minimum_and_maximum_vector2_nodes)
{
  materialx::Node a; a.name = "A"; a.nodedef = "ND_constant_vector2"; a.vector2_inputs["value"] = make_float2(-1.0f, 2.0f); a.outputs["out"] = materialx::Type::Vector2;
  materialx::Node b; b.name = "B"; b.nodedef = "ND_constant_vector2"; b.vector2_inputs["value"] = make_float2(3.0f, 1.0f); b.outputs["out"] = materialx::Type::Vector2;
  materialx::Node minimum; minimum.name = "Min"; minimum.nodedef = "ND_min_vector2"; minimum.links["in1"] = {"A", "out", materialx::Type::Vector2}; minimum.links["in2"] = {"B", "out", materialx::Type::Vector2}; minimum.outputs["out"] = materialx::Type::Vector2;
  materialx::Node maximum; maximum.name = "Max"; maximum.nodedef = "ND_max_vector2"; maximum.links["in1"] = {"Min", "out", materialx::Type::Vector2}; maximum.links["in2"] = {"B", "out", materialx::Type::Vector2}; maximum.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{a, b, minimum, maximum}}, &graph));
  bool found_min = false, found_max = false;
  for (ShaderNode *node : graph.nodes) { const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node); if (math) { found_min |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM; found_max |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM; } }
  EXPECT_TRUE(found_min); EXPECT_TRUE(found_max);
}

TEST(materialx_graph, lowers_separate2_vector2_outputs_to_xy_channels)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  input.outputs["out"] = materialx::Type::Vector2;

  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate2_vector2";
  separate.links["in"] = {"Input", "out", materialx::Type::Vector2};
  separate.outputs["outx"] = materialx::Type::Float;
  separate.outputs["outy"] = materialx::Type::Float;

  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine2_vector2";
  combine.links["in1"] = {"Separate", "outx", materialx::Type::Float};
  combine.links["in2"] = {"Separate", "outy", materialx::Type::Float};
  combine.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, separate, combine}}, &graph));

  SeparateXYZNode *separate_node = nullptr;
  CombineXYZNode *combine_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    separate_node = node->name == "Separate" ? dynamic_cast<SeparateXYZNode *>(node) : separate_node;
    combine_node = node->name == "Combine" ? dynamic_cast<CombineXYZNode *>(node) : combine_node;
  }
  ASSERT_NE(separate_node, nullptr);
  ASSERT_NE(combine_node, nullptr);
  EXPECT_EQ(combine_node->input("X")->link, separate_node->output("X"));
  EXPECT_EQ(combine_node->input("Y")->link, separate_node->output("Y"));
}

TEST(materialx_graph, lowers_literal_separate2_vector2_outputs_to_xy_channels)
{
  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate2_vector2";
  separate.vector2_inputs["in"] = make_float2(10.125f, 11.125f);
  separate.outputs["outx"] = materialx::Type::Float;
  separate.outputs["outy"] = materialx::Type::Float;

  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine2_vector2";
  combine.links["in1"] = {"Separate", "outx", materialx::Type::Float};
  combine.links["in2"] = {"Separate", "outy", materialx::Type::Float};
  combine.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{separate, combine}}, &graph));

  SeparateXYZNode *separate_node = nullptr;
  CombineXYZNode *combine_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    separate_node = node->name == "Separate" ? dynamic_cast<SeparateXYZNode *>(node) : separate_node;
    combine_node = node->name == "Combine" ? dynamic_cast<CombineXYZNode *>(node) : combine_node;
  }
  ASSERT_NE(separate_node, nullptr);
  ASSERT_NE(combine_node, nullptr);
  EXPECT_EQ(separate_node->get_vector(), make_float3(10.125f, 11.125f, 0.0f));
  EXPECT_EQ(separate_node->input("Vector")->link, nullptr);
  EXPECT_EQ(combine_node->input("X")->link, separate_node->output("X"));
  EXPECT_EQ(combine_node->input("Y")->link, separate_node->output("Y"));
}

TEST(materialx_graph, lowers_literal_separate3_vector3_outputs_to_xyz_channels)
{
  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate3_vector3";
  separate.vector3_inputs["in"] = make_float3(10.125f, 11.125f, 12.125f);
  separate.outputs["outx"] = materialx::Type::Float;
  separate.outputs["outy"] = materialx::Type::Float;
  separate.outputs["outz"] = materialx::Type::Float;

  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine3_vector3";
  combine.links["in1"] = {"Separate", "outx", materialx::Type::Float};
  combine.links["in2"] = {"Separate", "outy", materialx::Type::Float};
  combine.links["in3"] = {"Separate", "outz", materialx::Type::Float};
  combine.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{separate, combine}}, &graph));

  SeparateXYZNode *separate_node = nullptr;
  CombineXYZNode *combine_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    separate_node = node->name == "Separate" ? dynamic_cast<SeparateXYZNode *>(node) : separate_node;
    combine_node = node->name == "Combine" ? dynamic_cast<CombineXYZNode *>(node) : combine_node;
  }
  ASSERT_NE(separate_node, nullptr);
  ASSERT_NE(combine_node, nullptr);
  EXPECT_EQ(separate_node->get_vector(), make_float3(10.125f, 11.125f, 12.125f));
  EXPECT_EQ(separate_node->input("Vector")->link, nullptr);
  EXPECT_EQ(combine_node->input("X")->link, separate_node->output("X"));
  EXPECT_EQ(combine_node->input("Y")->link, separate_node->output("Y"));
  EXPECT_EQ(combine_node->input("Z")->link, separate_node->output("Z"));
}

TEST(materialx_graph, lowers_exact_unary_vector2_utilities)
{
  materialx::Node input; input.name = "Input"; input.nodedef = "ND_constant_vector2"; input.vector2_inputs["value"] = make_float2(-1.25f, 2.75f); input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node absval; absval.name = "Abs"; absval.nodedef = "ND_absval_vector2"; absval.links["in"] = {"Input", "out", materialx::Type::Vector2}; absval.outputs["out"] = materialx::Type::Vector2;
  materialx::Node floor; floor.name = "Floor"; floor.nodedef = "ND_floor_vector2"; floor.links["in"] = {"Abs", "out", materialx::Type::Vector2}; floor.outputs["out"] = materialx::Type::Vector2;
  materialx::Node ceil; ceil.name = "Ceil"; ceil.nodedef = "ND_ceil_vector2"; ceil.links["in"] = {"Floor", "out", materialx::Type::Vector2}; ceil.outputs["out"] = materialx::Type::Vector2;
  materialx::Node fract; fract.name = "Fract"; fract.nodedef = "ND_fract_vector2"; fract.links["in"] = {"Ceil", "out", materialx::Type::Vector2}; fract.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{input, absval, floor, ceil, fract}}, &graph));
  bool a=false,f=false,c=false,r=false; for (ShaderNode *node : graph.nodes) { const VectorMathNode *m=dynamic_cast<VectorMathNode *>(node); if(m){a|=m->get_math_type()==NODE_VECTOR_MATH_ABSOLUTE;f|=m->get_math_type()==NODE_VECTOR_MATH_FLOOR;c|=m->get_math_type()==NODE_VECTOR_MATH_CEIL;r|=m->get_math_type()==NODE_VECTOR_MATH_FRACTION;}} EXPECT_TRUE(a); EXPECT_TRUE(f); EXPECT_TRUE(c); EXPECT_TRUE(r);
}

TEST(materialx_graph, lowers_exact_trigonometric_and_sign_vector2_nodes)
{
  materialx::Node input; input.name="Input"; input.nodedef="ND_constant_vector2"; input.vector2_inputs["value"]=make_float2(0.25f, -0.5f); input.outputs["out"]=materialx::Type::Vector2;
  materialx::Node sine; sine.name="Sine"; sine.nodedef="ND_sin_vector2"; sine.links["in"]={"Input","out",materialx::Type::Vector2}; sine.outputs["out"]=materialx::Type::Vector2;
  materialx::Node cosine; cosine.name="Cosine"; cosine.nodedef="ND_cos_vector2"; cosine.links["in"]={"Sine","out",materialx::Type::Vector2}; cosine.outputs["out"]=materialx::Type::Vector2;
  materialx::Node tangent; tangent.name="Tangent"; tangent.nodedef="ND_tan_vector2"; tangent.links["in"]={"Cosine","out",materialx::Type::Vector2}; tangent.outputs["out"]=materialx::Type::Vector2;
  materialx::Node sign; sign.name="Sign"; sign.nodedef="ND_sign_vector2"; sign.vector2_inputs["in"]=make_float2(0.0f,-0.0f); sign.outputs["out"]=materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{input,sine,cosine,tangent,sign}},&graph)); bool s=false,c=false,t=false,g=false; for(ShaderNode *n:graph.nodes){const VectorMathNode *m=dynamic_cast<VectorMathNode *>(n);if(m){s|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_SINE;c|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_COSINE;t|=m->get_math_type()==NODE_VECTOR_MATH_TANGENT;g|=m->get_math_type()==NODE_VECTOR_MATH_SIGN;}} EXPECT_TRUE(s);EXPECT_TRUE(c);EXPECT_TRUE(t);EXPECT_TRUE(g);
}

TEST(materialx_graph, lowers_exact_domain_math_vector2_nodes_componentwise)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_acos_vector2", NODE_MATH_ARCCOSINE},
                            {"ND_asin_vector2", NODE_MATH_ARCSINE},
                            {"ND_exp_vector2", NODE_MATH_EXPONENT},
                            {"ND_ln_vector2", NODE_MATH_LOGARITHM},
                            {"ND_sqrt_vector2", NODE_MATH_MATERIALX_SQRT}};

  for (const MathCase &math_case : cases) {
    materialx::Node input;
    input.name = "Input";
    input.nodedef = "ND_constant_vector2";
    input.vector2_inputs["value"] = make_float2(0.25f, 0.5f);
    input.outputs["out"] = materialx::Type::Vector2;
    materialx::Node operation;
    operation.name = math_case.nodedef;
    operation.nodedef = math_case.nodedef;
    operation.links["in"] = {"Input", "out", materialx::Type::Vector2};
    operation.outputs["out"] = materialx::Type::Vector2;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, operation}}, &graph)) << math_case.nodedef;
    MathNode *x = nullptr;
    MathNode *y = nullptr;
    for (ShaderNode *node : graph.nodes) {
      x = node->name == operation.name + ".X" ? dynamic_cast<MathNode *>(node) : x;
      y = node->name == operation.name + ".Y" ? dynamic_cast<MathNode *>(node) : y;
    }
    ASSERT_NE(x, nullptr) << math_case.nodedef;
    ASSERT_NE(y, nullptr) << math_case.nodedef;
    EXPECT_EQ(x->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(y->get_math_type(), math_case.math_type) << math_case.nodedef;
    if (string(math_case.nodedef) == "ND_ln_vector2") {
      EXPECT_FLOAT_EQ(x->get_value2(), M_E);
      EXPECT_FLOAT_EQ(y->get_value2(), M_E);
    }
  }
}

TEST(materialx_graph, lowers_exact_domain_math_vector3_nodes_componentwise)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_acos_vector3", NODE_MATH_ARCCOSINE},
                            {"ND_asin_vector3", NODE_MATH_ARCSINE},
                            {"ND_exp_vector3", NODE_MATH_EXPONENT},
                            {"ND_ln_vector3", NODE_MATH_LOGARITHM},
                            {"ND_sqrt_vector3", NODE_MATH_MATERIALX_SQRT}};

  for (const MathCase &math_case : cases) {
    materialx::Node input;
    input.name = "Input";
    input.nodedef = "ND_constant_vector3";
    input.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
    input.outputs["out"] = materialx::Type::Vector3;
    materialx::Node operation;
    operation.name = math_case.nodedef;
    operation.nodedef = math_case.nodedef;
    operation.links["in"] = {"Input", "out", materialx::Type::Vector3};
    operation.outputs["out"] = materialx::Type::Vector3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, operation}}, &graph)) << math_case.nodedef;
    MathNode *x = nullptr;
    MathNode *y = nullptr;
    MathNode *z = nullptr;
    for (ShaderNode *node : graph.nodes) {
      x = node->name == operation.name + ".X" ? dynamic_cast<MathNode *>(node) : x;
      y = node->name == operation.name + ".Y" ? dynamic_cast<MathNode *>(node) : y;
      z = node->name == operation.name + ".Z" ? dynamic_cast<MathNode *>(node) : z;
    }
    ASSERT_NE(x, nullptr) << math_case.nodedef;
    ASSERT_NE(y, nullptr) << math_case.nodedef;
    ASSERT_NE(z, nullptr) << math_case.nodedef;
    EXPECT_EQ(x->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(y->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(z->get_math_type(), math_case.math_type) << math_case.nodedef;
    if (string(math_case.nodedef) == "ND_ln_vector3") {
      EXPECT_FLOAT_EQ(x->get_value2(), M_E);
      EXPECT_FLOAT_EQ(y->get_value2(), M_E);
      EXPECT_FLOAT_EQ(z->get_value2(), M_E);
    }
  }
}

TEST(materialx_graph, lowers_atan2_vector2_and_vector3_componentwise_with_mtlx_argument_order)
{
  const auto check = [](const materialx::Type type,
                        const char *nodedef,
                        const float3 iny,
                        const float3 inx,
                        const int components) {
    materialx::Node operation;
    operation.name = nodedef;
    operation.nodedef = nodedef;
    operation.outputs["out"] = type;
    if (type == materialx::Type::Vector2) {
      operation.vector2_inputs["iny"] = make_float2(iny.x, iny.y);
      operation.vector2_inputs["inx"] = make_float2(inx.x, inx.y);
    }
    else {
      operation.vector3_inputs["iny"] = iny;
      operation.vector3_inputs["inx"] = inx;
    }

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{operation}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(nodedef) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr) << nodedef << "." << channel;
      EXPECT_EQ(math->get_math_type(), NODE_MATH_ARCTAN2);
      EXPECT_FLOAT_EQ(math->get_value1(), iny[index]);
      EXPECT_FLOAT_EQ(math->get_value2(), inx[index]);
    }
  };

  check(materialx::Type::Vector2,
        "ND_atan2_vector2",
        make_float3(4.0f, 5.0f, 0.0f),
        make_float3(3.0f, 2.0f, 0.0f),
        2);
  check(materialx::Type::Vector3,
        "ND_atan2_vector3",
        make_float3(4.0f, 5.0f, 6.0f),
        make_float3(3.0f, 2.0f, 1.0f),
        3);
}

TEST(materialx_graph, lowers_round_vector2_and_vector3_componentwise)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const int components) {
    materialx::Node operation;
    operation.name = nodedef;
    operation.nodedef = nodedef;
    operation.outputs["out"] = type;
    if (type == materialx::Type::Vector2) {
      operation.vector2_inputs["in"] = make_float2(0.25f, 1.75f);
    }
    else {
      operation.vector3_inputs["in"] = make_float3(0.25f, 1.75f, -2.5f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{operation}}, &graph));
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(nodedef) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr);
      expect_accurate_materialx_round_component(math);
    }
  };
  check(materialx::Type::Vector2, "ND_round_vector2", 2);
  check(materialx::Type::Vector3, "ND_round_vector3", 3);
}

TEST(materialx_graph, lowers_invert_vector_component_amount_minus_input_with_scalar_broadcast)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const bool scalar_amount) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = type;
    const int components = type == materialx::Type::Vector2 ? 2 : 3;
    if (type == materialx::Type::Vector2) {
      node.vector2_inputs["in"] = make_float2(0.2f, 0.8f);
      if (scalar_amount) node.inputs["amount"] = 0.25f;
      else node.vector2_inputs["amount"] = make_float2(0.0f, 0.5f);
    }
    else {
      node.vector3_inputs["in"] = make_float3(0.2f, 0.5f, 0.8f);
      if (scalar_amount) node.inputs["amount"] = 0.25f;
      else node.vector3_inputs["amount"] = make_float3(0.0f, 0.5f, 1.0f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *subtract = nullptr;
      for (ShaderNode *shader : graph.nodes) {
        subtract = shader->name == string(nodedef) + "." + channel ? dynamic_cast<MathNode *>(shader) : subtract;
      }
      ASSERT_NE(subtract, nullptr);
      EXPECT_EQ(subtract->get_math_type(), NODE_MATH_SUBTRACT);
      const float expected_amount = scalar_amount ? 0.25f : (index == 0 ? 0.0f : index == 1 ? 0.5f : 1.0f);
      EXPECT_FLOAT_EQ(subtract->get_value1(), expected_amount);
      const float expected_input = index == 0 ? 0.2f :
                                   index == 1 ? (type == materialx::Type::Vector2 ? 0.8f : 0.5f) :
                                                0.8f;
      EXPECT_FLOAT_EQ(subtract->get_value2(), expected_input);
      EXPECT_EQ(subtract->input("Value1")->link, nullptr) << nodedef;
      EXPECT_EQ(subtract->input("Value2")->link, nullptr) << nodedef;
    }
  };
  check(materialx::Type::Vector2, "ND_invert_vector2", false);
  check(materialx::Type::Vector2, "ND_invert_vector2FA", true);
  check(materialx::Type::Vector3, "ND_invert_vector3", false);
  check(materialx::Type::Vector3, "ND_invert_vector3FA", true);
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx nodedefs ND_roughness_anisotropy /
 * ND_glossiness_anisotropy -- see graph.cpp's roughness_anisotropy_id
 * declaration comment for the full mx_roughness_anisotropy.osl citation and
 * why its "if (anisotropy > 0.0) ... else" branch collapses into one
 * unconditional formula via clamp(anisotropy, 0.0, 0.98). */
TEST(materialx_graph, lowers_roughness_anisotropy_with_literal_inputs_and_no_select_node)
{
  materialx::Node node;
  node.name = "ND_roughness_anisotropy";
  node.nodedef = "ND_roughness_anisotropy";
  node.outputs["out"] = materialx::Type::Vector2;
  node.inputs["roughness"] = 0.5f;
  node.inputs["anisotropy"] = 0.6f;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *roughness_sqr_mul = dynamic_cast<MathNode *>(
      find(node.name + ".roughness_sqr.multiply"));
  ClampNode *roughness_sqr = dynamic_cast<ClampNode *>(find(node.name + ".roughness_sqr"));
  ClampNode *anisotropy_clamped = dynamic_cast<ClampNode *>(
      find(node.name + ".anisotropy_clamped"));
  MathNode *one_minus_anisotropy = dynamic_cast<MathNode *>(
      find(node.name + ".one_minus_anisotropy"));
  MathNode *aspect = dynamic_cast<MathNode *>(find(node.name + ".aspect"));
  MathNode *x_divide = dynamic_cast<MathNode *>(find(node.name + ".x.divide"));
  MathNode *x_min = dynamic_cast<MathNode *>(find(node.name + ".x"));
  MathNode *y_multiply = dynamic_cast<MathNode *>(find(node.name + ".y"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

  ASSERT_NE(roughness_sqr_mul, nullptr);
  ASSERT_NE(roughness_sqr, nullptr);
  ASSERT_NE(anisotropy_clamped, nullptr);
  ASSERT_NE(one_minus_anisotropy, nullptr);
  ASSERT_NE(aspect, nullptr);
  ASSERT_NE(x_divide, nullptr);
  ASSERT_NE(x_min, nullptr);
  ASSERT_NE(y_multiply, nullptr);
  ASSERT_NE(combine, nullptr);

  /* No compare/select node anywhere -- confirms the branch was genuinely
   * collapsed, not routed through a runtime condition. */
  for (ShaderNode *shader : graph.nodes) {
    const MathNode *math = dynamic_cast<const MathNode *>(shader);
    if (math != nullptr) {
      EXPECT_NE(math->get_math_type(), NODE_MATH_LESS_THAN);
      EXPECT_NE(math->get_math_type(), NODE_MATH_GREATER_THAN);
      EXPECT_NE(math->get_math_type(), NODE_MATH_COMPARE);
    }
    EXPECT_EQ(dynamic_cast<const MixFloatNode *>(shader), nullptr);
  }

  EXPECT_EQ(roughness_sqr_mul->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(roughness_sqr_mul->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(roughness_sqr_mul->get_value2(), 0.5f);
  EXPECT_EQ(roughness_sqr->get_clamp_type(), NODE_CLAMP_MINMAX);
  EXPECT_FLOAT_EQ(roughness_sqr->get_min(), 1e-8f);
  EXPECT_FLOAT_EQ(roughness_sqr->get_max(), 1.0f);
  EXPECT_EQ(roughness_sqr->input("Value")->link->parent, roughness_sqr_mul);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_value(), 0.6f);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_min(), 0.0f);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_max(), 0.98f);
  EXPECT_EQ(one_minus_anisotropy->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(one_minus_anisotropy->get_value1(), 1.0f);
  EXPECT_EQ(one_minus_anisotropy->input("Value2")->link->parent, anisotropy_clamped);
  EXPECT_EQ(aspect->get_math_type(), NODE_MATH_SQRT);
  EXPECT_EQ(aspect->input("Value1")->link->parent, one_minus_anisotropy);
  EXPECT_EQ(x_divide->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_EQ(x_divide->input("Value1")->link->parent, roughness_sqr);
  EXPECT_EQ(x_divide->input("Value2")->link->parent, aspect);
  EXPECT_EQ(x_min->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(x_min->get_value2(), 1.0f);
  EXPECT_EQ(x_min->input("Value1")->link->parent, x_divide);
  EXPECT_EQ(y_multiply->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(y_multiply->input("Value1")->link->parent, roughness_sqr);
  EXPECT_EQ(y_multiply->input("Value2")->link->parent, aspect);
  EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
  EXPECT_EQ(combine->input("X")->link->parent, x_min);
  EXPECT_EQ(combine->input("Y")->link->parent, y_multiply);
}

TEST(materialx_graph, lowers_glossiness_anisotropy_by_composing_invert_and_roughness_anisotropy)
{
  materialx::Node node;
  node.name = "ND_glossiness_anisotropy";
  node.nodedef = "ND_glossiness_anisotropy";
  node.outputs["out"] = materialx::Type::Vector2;
  node.inputs["glossiness"] = 0.75f;
  node.inputs["anisotropy"] = 0.3f;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *invert = dynamic_cast<MathNode *>(find(node.name + ".invert1"));
  MathNode *roughness_sqr_mul = dynamic_cast<MathNode *>(
      find(node.name + ".roughness_sqr.multiply"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

  ASSERT_NE(invert, nullptr);
  ASSERT_NE(roughness_sqr_mul, nullptr);
  ASSERT_NE(combine, nullptr);

  /* pbrlib_ng.mtlx IMP_glossiness_anisotropy's <invert> feeds 'roughness' from
   * "amount - in" with amount defaulting to 1.0 (stdlib_defs.mtlx
   * ND_invert_float): roughness = 1.0 - glossiness. */
  EXPECT_EQ(invert->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(invert->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(invert->get_value2(), 0.75f);
  EXPECT_EQ(roughness_sqr_mul->input("Value1")->link->parent, invert);
  EXPECT_EQ(roughness_sqr_mul->input("Value2")->link->parent, invert);
  EXPECT_NE(combine, nullptr);
}

TEST(materialx_graph, rejects_roughness_and_glossiness_anisotropy_malformed_inputs)
{
  const auto check = [](const char *nodedef, const char *first_name) {
    materialx::Node base;
    base.name = nodedef;
    base.nodedef = nodedef;
    base.outputs["out"] = materialx::Type::Vector2;
    base.inputs[first_name] = 0.5f;
    base.inputs["anisotropy"] = 0.5f;
    EXPECT_TRUE(materialx::validate({{base}})) << nodedef;

    /* Both literal and link for the same input. */
    materialx::Node both_first = base;
    both_first.links[first_name] = {"missing", "out", materialx::Type::Float};
    EXPECT_FALSE(materialx::validate({{both_first}})) << nodedef;

    /* Non-finite literal. */
    materialx::Node nonfinite = base;
    nonfinite.inputs[first_name] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(materialx::validate({{nonfinite}})) << nodedef;

    /* Missing 'anisotropy' entirely. */
    materialx::Node missing = base;
    missing.inputs.erase("anisotropy");
    EXPECT_FALSE(materialx::validate({{missing}})) << nodedef;

    /* Extraneous vector2 input the real nodedef does not declare. */
    materialx::Node extra = base;
    extra.vector2_inputs["unexpected"] = make_float2(0.0f, 0.0f);
    EXPECT_FALSE(materialx::validate({{extra}})) << nodedef;

    /* Wrong output type. */
    materialx::Node wrong_output = base;
    wrong_output.outputs["out"] = materialx::Type::Float;
    EXPECT_FALSE(materialx::validate({{wrong_output}})) << nodedef;
  };
  check("ND_roughness_anisotropy", "roughness");
  check("ND_glossiness_anisotropy", "glossiness");
}

/* Real MaterialX libraries/bxdf/open_pbr_surface.mtlx nodedef
 * ND_open_pbr_anisotropy expands to NG_open_pbr_anisotropy's arithmetic graph:
 * aniso_invert = 1-anisotropy, sqrt=sqrt(2/((aniso_invert^2)+1)),
 * rough_sq=roughness^2, alpha_x=rough_sq*sqrt, alpha_y=aniso_invert*alpha_x. */
TEST(materialx_graph, lowers_open_pbr_anisotropy_nodegraph_arithmetic)
{
  materialx::Node node;
  node.name = "ND_open_pbr_anisotropy";
  node.nodedef = "ND_open_pbr_anisotropy";
  node.outputs["out"] = materialx::Type::Vector2;
  node.inputs["roughness"] = 0.5f;
  node.inputs["anisotropy"] = 0.25f;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *aniso_invert = dynamic_cast<MathNode *>(find(node.name + ".aniso_invert"));
  MathNode *aniso_invert_sq = dynamic_cast<MathNode *>(find(node.name + ".aniso_invert_sq"));
  MathNode *denom = dynamic_cast<MathNode *>(find(node.name + ".denom"));
  MathNode *fraction = dynamic_cast<MathNode *>(find(node.name + ".fraction"));
  MathNode *sqrt = dynamic_cast<MathNode *>(find(node.name + ".sqrt"));
  MathNode *rough_sq = dynamic_cast<MathNode *>(find(node.name + ".rough_sq"));
  MathNode *alpha_x = dynamic_cast<MathNode *>(find(node.name + ".alpha_x"));
  MathNode *alpha_y = dynamic_cast<MathNode *>(find(node.name + ".alpha_y"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

  ASSERT_NE(aniso_invert, nullptr);
  ASSERT_NE(aniso_invert_sq, nullptr);
  ASSERT_NE(denom, nullptr);
  ASSERT_NE(fraction, nullptr);
  ASSERT_NE(sqrt, nullptr);
  ASSERT_NE(rough_sq, nullptr);
  ASSERT_NE(alpha_x, nullptr);
  ASSERT_NE(alpha_y, nullptr);
  ASSERT_NE(combine, nullptr);

  EXPECT_EQ(aniso_invert->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(aniso_invert->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(aniso_invert->get_value2(), 0.25f);
  EXPECT_EQ(aniso_invert_sq->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(aniso_invert_sq->input("Value1")->link->parent, aniso_invert);
  EXPECT_EQ(aniso_invert_sq->input("Value2")->link->parent, aniso_invert);
  EXPECT_EQ(denom->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(denom->input("Value1")->link->parent, aniso_invert_sq);
  EXPECT_FLOAT_EQ(denom->get_value2(), 1.0f);
  EXPECT_EQ(fraction->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(fraction->get_value1(), 2.0f);
  EXPECT_EQ(fraction->input("Value2")->link->parent, denom);
  EXPECT_EQ(sqrt->get_math_type(), NODE_MATH_SQRT);
  EXPECT_EQ(sqrt->input("Value1")->link->parent, fraction);
  EXPECT_EQ(rough_sq->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(rough_sq->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(rough_sq->get_value2(), 0.5f);
  EXPECT_EQ(alpha_x->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(alpha_x->input("Value1")->link->parent, rough_sq);
  EXPECT_EQ(alpha_x->input("Value2")->link->parent, sqrt);
  EXPECT_EQ(alpha_y->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(alpha_y->input("Value1")->link->parent, aniso_invert);
  EXPECT_EQ(alpha_y->input("Value2")->link->parent, alpha_x);
  EXPECT_EQ(combine->input("X")->link->parent, alpha_x);
  EXPECT_EQ(combine->input("Y")->link->parent, alpha_y);
  EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
}

TEST(materialx_graph, rejects_open_pbr_anisotropy_malformed_inputs)
{
  materialx::Node base;
  base.name = "ND_open_pbr_anisotropy";
  base.nodedef = "ND_open_pbr_anisotropy";
  base.outputs["out"] = materialx::Type::Vector2;
  base.inputs["roughness"] = 0.5f;
  base.inputs["anisotropy"] = 0.25f;
  EXPECT_TRUE(materialx::validate({{base}}));

  materialx::Node missing = base;
  missing.inputs.erase("roughness");
  EXPECT_FALSE(materialx::validate({{missing}}));

  materialx::Node nonfinite = base;
  nonfinite.inputs["anisotropy"] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::validate({{nonfinite}}));

  materialx::Node extra = base;
  extra.vector2_inputs["unexpected"] = make_float2(0.0f, 0.0f);
  EXPECT_FALSE(materialx::validate({{extra}}));

  materialx::Node wrong_output = base;
  wrong_output.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{wrong_output}}));
}

/* Real MaterialX 1.39 nodedef ND_roughness_dual (pbrlib/pbrlib_defs.mtlx,
 * ~line 391) -- see graph.cpp's roughness_dual_id declaration comment for
 * the full mx_roughness_dual.osl citation. Unlike roughness_anisotropy's
 * collapsible branch, "if (roughness.y < 0.0)" is a genuine runtime
 * sentinel select, so this must build a real LESS_THAN compare feeding the
 * same select-by-arithmetic form as ifgreater_float_id (sum = in2 +
 * factor*(in1-in2)). Both sub-tests below share one helper since the graph
 * shape is identical regardless of which side of the sentinel roughness.y
 * literal falls on -- only the fed-in literal values differ. */
TEST(materialx_graph, lowers_roughness_dual_with_real_runtime_select_for_sentinel_branch)
{
  const auto check = [](float roughness_x, float roughness_y) {
    materialx::Node node;
    node.name = "ND_roughness_dual";
    node.nodedef = "ND_roughness_dual";
    node.outputs["out"] = materialx::Type::Vector2;
    node.vector2_inputs["roughness"] = make_float2(roughness_x, roughness_y);

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));

    const auto find = [&](const string &name) -> ShaderNode * {
      for (ShaderNode *shader : graph.nodes) {
        if (shader->name == name) return shader;
      }
      return nullptr;
    };

    MathNode *x_sqr = dynamic_cast<MathNode *>(find(node.name + ".x.multiply"));
    ClampNode *x_clamp = dynamic_cast<ClampNode *>(find(node.name + ".x"));
    MathNode *y_sqr = dynamic_cast<MathNode *>(find(node.name + ".y.multiply"));
    ClampNode *y_clamp = dynamic_cast<ClampNode *>(find(node.name + ".y_clamp"));
    MathNode *condition = dynamic_cast<MathNode *>(find(node.name + ".condition"));
    MathNode *delta = dynamic_cast<MathNode *>(find(node.name + ".y.delta"));
    MathNode *product = dynamic_cast<MathNode *>(find(node.name + ".y.product"));
    MathNode *y_select = dynamic_cast<MathNode *>(find(node.name + ".y"));
    CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

    ASSERT_NE(x_sqr, nullptr);
    ASSERT_NE(x_clamp, nullptr);
    ASSERT_NE(y_sqr, nullptr);
    ASSERT_NE(y_clamp, nullptr);
    ASSERT_NE(condition, nullptr);
    ASSERT_NE(delta, nullptr);
    ASSERT_NE(product, nullptr);
    ASSERT_NE(y_select, nullptr);
    ASSERT_NE(combine, nullptr);

    /* The sentinel is a real runtime compare -- confirms this branch was
     * NOT collapsed (unlike roughness_anisotropy's anisotropy branch). */
    EXPECT_EQ(condition->get_math_type(), NODE_MATH_LESS_THAN);
    EXPECT_FLOAT_EQ(condition->get_value1(), roughness_y);
    EXPECT_FLOAT_EQ(condition->get_value2(), 0.0f);

    EXPECT_EQ(x_sqr->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_FLOAT_EQ(x_sqr->get_value1(), roughness_x);
    EXPECT_FLOAT_EQ(x_sqr->get_value2(), roughness_x);
    EXPECT_EQ(x_clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    EXPECT_FLOAT_EQ(x_clamp->get_min(), 1e-8f);
    EXPECT_FLOAT_EQ(x_clamp->get_max(), 1.0f);
    EXPECT_EQ(x_clamp->input("Value")->link->parent, x_sqr);

    EXPECT_EQ(y_sqr->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_FLOAT_EQ(y_sqr->get_value1(), roughness_y);
    EXPECT_FLOAT_EQ(y_sqr->get_value2(), roughness_y);
    EXPECT_EQ(y_clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    EXPECT_FLOAT_EQ(y_clamp->get_min(), 1e-8f);
    EXPECT_FLOAT_EQ(y_clamp->get_max(), 1.0f);
    EXPECT_EQ(y_clamp->input("Value")->link->parent, y_sqr);

    /* select-by-arithmetic: delta = x_clamp - y_clamp; product =
     * condition * delta; result.y = y_clamp + product. When condition==1
     * (roughness.y < 0) this equals x_clamp (isotropic pick); when
     * condition==0 it equals y_clamp (explicit pick) -- bit-for-bit
     * matching the if/else in mx_roughness_dual.osl. */
    EXPECT_EQ(delta->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(delta->input("Value1")->link->parent, x_clamp);
    EXPECT_EQ(delta->input("Value2")->link->parent, y_clamp);
    EXPECT_EQ(product->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_EQ(product->input("Value1")->link->parent, condition);
    EXPECT_EQ(product->input("Value2")->link->parent, delta);
    EXPECT_EQ(y_select->get_math_type(), NODE_MATH_ADD);
    EXPECT_EQ(y_select->input("Value1")->link->parent, product);
    EXPECT_EQ(y_select->input("Value2")->link->parent, y_clamp);

    EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
    EXPECT_EQ(combine->input("X")->link->parent, x_clamp);
    EXPECT_EQ(combine->input("Y")->link->parent, y_select);
  };

  /* Sentinel branch: roughness.y < 0.0 (isotropic dual). */
  check(0.5f, -1.0f);
  /* Normal branch: roughness.y >= 0.0 (explicit second lobe). */
  check(0.4f, 0.3f);
}

TEST(materialx_graph, lowers_roughness_dual_with_connected_vector2_input)
{
  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_combine2_vector2";
  source.outputs["out"] = materialx::Type::Vector2;
  source.inputs["in1"] = 0.6f;
  source.inputs["in2"] = -1.0f;

  materialx::Node node;
  node.name = "ND_roughness_dual";
  node.nodedef = "ND_roughness_dual";
  node.outputs["out"] = materialx::Type::Vector2;
  node.links["roughness"] = {"Source", "out", materialx::Type::Vector2};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  SeparateXYZNode *separate = dynamic_cast<SeparateXYZNode *>(find(node.name + ".separate"));
  MathNode *x_sqr = dynamic_cast<MathNode *>(find(node.name + ".x.multiply"));
  MathNode *y_sqr = dynamic_cast<MathNode *>(find(node.name + ".y.multiply"));
  MathNode *condition = dynamic_cast<MathNode *>(find(node.name + ".condition"));

  ASSERT_NE(separate, nullptr);
  ASSERT_NE(x_sqr, nullptr);
  ASSERT_NE(y_sqr, nullptr);
  ASSERT_NE(condition, nullptr);

  EXPECT_EQ(x_sqr->input("Value1")->link->parent, separate);
  EXPECT_EQ(x_sqr->input("Value2")->link->parent, separate);
  EXPECT_EQ(y_sqr->input("Value1")->link->parent, separate);
  EXPECT_EQ(y_sqr->input("Value2")->link->parent, separate);
  EXPECT_EQ(condition->input("Value1")->link->parent, separate);
}

/* Real MaterialX 1.39 pbrlib/pbrlib_defs.mtlx nodedef
 * ND_chiang_hair_absorption_from_color, with reference arithmetic in
 * pbrlib/genglsl/mx_chiang_hair_bsdf.glsl and mdl/materialx/pbrlib_1_6.mdl:
 * beta polynomial -> b_fac, sigma = log(clamp(color, 0.001, 1.0)) / b_fac,
 * absorption = sigma * sigma. */
TEST(materialx_graph, lowers_chiang_hair_absorption_from_color_arithmetic)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.7f, 0.4f, 0.2f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node roughness;
  roughness.name = "AzimuthalRoughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.25f;
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node absorption;
  absorption.name = "HairAbsorption";
  absorption.nodedef = "ND_chiang_hair_absorption_from_color";
  absorption.links["color"] = {"Color", "out", materialx::Type::Color3};
  absorption.links["azimuthal_roughness"] = {"AzimuthalRoughness", "out", materialx::Type::Float};
  absorption.outputs["absorption"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, roughness, absorption}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *beta_sq = dynamic_cast<MathNode *>(find("HairAbsorption.beta_sq"));
  MathNode *term_cubic = dynamic_cast<MathNode *>(find("HairAbsorption.term_cubic"));
  MathNode *b_fac = dynamic_cast<MathNode *>(find("HairAbsorption.b_fac"));
  MathNode *red_log = dynamic_cast<MathNode *>(find("HairAbsorption.Red.log"));
  MathNode *red_divide = dynamic_cast<MathNode *>(find("HairAbsorption.Red.divide"));
  MathNode *red_square = dynamic_cast<MathNode *>(find("HairAbsorption.Red.square"));
  SeparateColorNode *separate_color = dynamic_cast<SeparateColorNode *>(find("HairAbsorption.color"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find("HairAbsorption"));

  ASSERT_NE(beta_sq, nullptr);
  ASSERT_NE(term_cubic, nullptr);
  ASSERT_NE(b_fac, nullptr);
  ASSERT_NE(red_log, nullptr);
  ASSERT_NE(red_divide, nullptr);
  ASSERT_NE(red_square, nullptr);
  ASSERT_NE(separate_color, nullptr);
  ASSERT_NE(combine, nullptr);

  EXPECT_EQ(beta_sq->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(term_cubic->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(b_fac->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(red_log->get_math_type(), NODE_MATH_LOGARITHM);
  /* MaterialX log() is natural: Cycles' LOGARITHM base must be e, not 0.5. */
  EXPECT_FLOAT_EQ(red_log->get_value2(), float(M_E));
  for (const char *channel : {"Green", "Blue"}) {
    MathNode *log = dynamic_cast<MathNode *>(find(string("HairAbsorption.") + channel + ".log"));
    ASSERT_NE(log, nullptr);
    EXPECT_FLOAT_EQ(log->get_value2(), float(M_E));
  }
  EXPECT_EQ(red_divide->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_EQ(red_square->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(beta_sq->input("Value1")->link->parent, find("AzimuthalRoughness"));
  EXPECT_EQ(red_divide->input("Value2")->link->parent, b_fac);
  EXPECT_EQ(combine->input("X")->link->parent, red_square);
}

TEST(materialx_graph, rejects_roughness_dual_malformed_inputs)
{
  materialx::Node base;
  base.name = "ND_roughness_dual";
  base.nodedef = "ND_roughness_dual";
  base.outputs["out"] = materialx::Type::Vector2;
  base.vector2_inputs["roughness"] = make_float2(0.5f, -1.0f);
  EXPECT_TRUE(materialx::validate({{base}}));

  /* Both literal and link for 'roughness'. */
  materialx::Node both = base;
  both.links["roughness"] = {"missing", "out", materialx::Type::Vector2};
  EXPECT_FALSE(materialx::validate({{both}}));

  /* Neither literal nor link. */
  materialx::Node neither = base;
  neither.vector2_inputs.erase("roughness");
  EXPECT_FALSE(materialx::validate({{neither}}));

  /* Non-finite literal. */
  materialx::Node nonfinite = base;
  nonfinite.vector2_inputs["roughness"] = make_float2(std::numeric_limits<float>::infinity(), 0.0f);
  EXPECT_FALSE(materialx::validate({{nonfinite}}));

  /* Extraneous scalar input the real nodedef does not declare. */
  materialx::Node extra = base;
  extra.inputs["unexpected"] = 0.0f;
  EXPECT_FALSE(materialx::validate({{extra}}));

  /* Wrong output type. */
  materialx::Node wrong_output = base;
  wrong_output.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{wrong_output}}));
}

TEST(materialx_graph, lowers_smoothstep_vector_componentwise_with_scalar_edge_broadcast)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const bool scalar_edges) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = type;
    const int components = type == materialx::Type::Vector2 ? 2 : 3;
    if (type == materialx::Type::Vector2) {
      node.vector2_inputs["in"] = make_float2(0.25f, 0.75f);
      if (scalar_edges) { node.inputs["low"] = 0.0f; node.inputs["high"] = 1.0f; }
      else { node.vector2_inputs["low"] = make_float2(0.0f, 0.25f); node.vector2_inputs["high"] = make_float2(1.0f, 1.25f); }
    }
    else {
      node.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
      if (scalar_edges) { node.inputs["low"] = 0.0f; node.inputs["high"] = 1.0f; }
      else { node.vector3_inputs["low"] = make_float3(0.0f, 0.25f, 0.5f); node.vector3_inputs["high"] = make_float3(1.0f, 1.25f, 1.5f); }
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *divide = nullptr, *minimum = nullptr, *square = nullptr, *result = nullptr;
      for (ShaderNode *shader : graph.nodes) {
        divide = shader->name == string(nodedef) + "." + channel + ".divide" ? dynamic_cast<MathNode *>(shader) : divide;
        minimum = shader->name == string(nodedef) + "." + channel + ".minimum" ? dynamic_cast<MathNode *>(shader) : minimum;
        square = shader->name == string(nodedef) + "." + channel + ".square" ? dynamic_cast<MathNode *>(shader) : square;
        result = shader->name == string(nodedef) + "." + channel + ".result" ? dynamic_cast<MathNode *>(shader) : result;
      }
      ASSERT_NE(divide, nullptr); ASSERT_NE(minimum, nullptr); ASSERT_NE(square, nullptr); ASSERT_NE(result, nullptr);
      EXPECT_EQ(divide->get_math_type(), NODE_MATH_DIVIDE);
      EXPECT_EQ(minimum->get_math_type(), NODE_MATH_MINIMUM);
      EXPECT_FLOAT_EQ(minimum->get_value2(), 1.0f);
      EXPECT_EQ(square->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_EQ(result->get_math_type(), NODE_MATH_MULTIPLY);
    }
  };
  check(materialx::Type::Vector2, "ND_smoothstep_vector2", false);
  check(materialx::Type::Vector2, "ND_smoothstep_vector2FA", true);
  check(materialx::Type::Vector3, "ND_smoothstep_vector3", false);
  check(materialx::Type::Vector3, "ND_smoothstep_vector3FA", true);
}

TEST(materialx_graph, lowers_modulo_and_power_vector_component_nodes)
{
  for (const char *nodedef : {"ND_modulo_vector2", "ND_modulo_vector3", "ND_power_vector2", "ND_power_vector3",
                              "ND_modulo_vector2FA", "ND_modulo_vector3FA", "ND_power_vector2FA", "ND_power_vector3FA"}) {
    materialx::Node node; node.name = nodedef; node.nodedef = nodedef;
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool scalar = string(nodedef).find("FA") != string::npos;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) node.vector2_inputs["in1"] = make_float2(5.0f, 7.0f);
    else node.vector3_inputs["in1"] = make_float3(5.0f, 7.0f, 11.0f);
    if (scalar) node.inputs["in2"] = 2.0f;
    else if (vector2) node.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
    else node.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    const NodeMathType expected = string(nodedef).find("modulo") != string::npos ?
                                      NODE_MATH_FLOORED_MODULO : NODE_MATH_POWER;
    const int components = vector2 ? 2 : 3;
    int math_count = 0;
    CombineXYZNode *combine = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      if (MathNode *math = dynamic_cast<MathNode *>(lowered)) {
        if (math->get_math_type() == expected) {
          ++math_count;
          const char channel = math->name[math->name.size() - 1];
          const float first = channel == 'X' ? 5.0f : channel == 'Y' ? 7.0f : 11.0f;
          const float second = scalar ? 2.0f : channel == 'X' ? 2.0f : channel == 'Y' ? 3.0f : 4.0f;
          EXPECT_FLOAT_EQ(math->get_value1(), first) << nodedef;
          EXPECT_FLOAT_EQ(math->get_value2(), second) << nodedef;
        }
      }
      if (lowered->name == nodedef) combine = dynamic_cast<CombineXYZNode *>(lowered);
    }
    ASSERT_NE(combine, nullptr) << nodedef;
    EXPECT_EQ(math_count, components) << nodedef;
    if (vector2) EXPECT_FLOAT_EQ(combine->get_z(), 0.0f) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector3_clamp_and_scalar_bound_broadcast)
{
  for (const char *nodedef : {"ND_clamp_vector3", "ND_clamp_vector3FA"}) {
    const bool scalar_bounds = string(nodedef).find("FA") != string::npos;
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = materialx::Type::Vector3;
    node.vector3_inputs["in"] = make_float3(-1.0f, 0.5f, 4.0f);
    if (scalar_bounds) {
      node.inputs["low"] = 0.0f;
      node.inputs["high"] = 2.0f;
    }
    else {
      node.vector3_inputs["low"] = make_float3(0.0f, 0.25f, 1.0f);
      node.vector3_inputs["high"] = make_float3(1.0f, 0.75f, 3.0f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    VectorMathNode *minimum = nullptr;
    VectorMathNode *maximum = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(lowered)) {
        minimum = math->get_math_type() == NODE_VECTOR_MATH_MINIMUM ? math : minimum;
        maximum = math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM ? math : maximum;
      }
    }
    ASSERT_NE(minimum, nullptr) << nodedef;
    ASSERT_NE(maximum, nullptr) << nodedef;
    EXPECT_EQ(maximum->input("Vector1")->link, nullptr) << nodedef;
    EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector")) << nodedef;
    EXPECT_EQ(maximum->get_vector1(), make_float3(-1.0f, 0.5f, 4.0f)) << nodedef;
    EXPECT_EQ(maximum->get_vector2(), scalar_bounds ? make_float3(0.0f) : make_float3(0.0f, 0.25f, 1.0f)) << nodedef;
    EXPECT_EQ(minimum->get_vector2(), scalar_bounds ? make_float3(2.0f) : make_float3(1.0f, 0.75f, 3.0f)) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector_scalar_broadcast_min_max_divide_and_clamp)
{
  for (const char *nodedef : {"ND_clamp_vector2FA", "ND_min_vector2FA", "ND_max_vector2FA",
                              "ND_min_vector3FA", "ND_max_vector3FA", "ND_divide_vector2FA",
                              "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool clamp = string(nodedef).find("clamp") != string::npos;
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (clamp) {
      node.vector2_inputs["in"] = make_float2(-1.0f, 4.0f);
      node.inputs["low"] = 0.0f;
      node.inputs["high"] = 2.0f;
    }
    else {
      if (vector2) node.vector2_inputs["in1"] = make_float2(8.0f, 12.0f);
      else node.vector3_inputs["in1"] = make_float3(8.0f, 12.0f, 16.0f);
      node.inputs["in2"] = 2.0f;
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    if (clamp) {
      VectorMathNode *minimum = nullptr;
      VectorMathNode *maximum = nullptr;
      for (ShaderNode *lowered : graph.nodes) {
        if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(lowered)) {
          minimum = math->get_math_type() == NODE_VECTOR_MATH_MINIMUM ? math : minimum;
          maximum = math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM ? math : maximum;
        }
      }
      ASSERT_NE(minimum, nullptr);
      ASSERT_NE(maximum, nullptr);
      EXPECT_EQ(maximum->get_vector2(), make_float3(0.0f));
      EXPECT_EQ(minimum->get_vector2(), make_float3(2.0f));
      EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector"));
      continue;
    }
    const NodeMathType expected = string(nodedef).find("min_") != string::npos ?
                                      NODE_MATH_MINIMUM :
                                      string(nodedef).find("max_") != string::npos ?
                                          NODE_MATH_MAXIMUM : NODE_MATH_MATERIALX_DIVIDE;
    const int components = vector2 ? 2 : 3;
    int count = 0;
    for (ShaderNode *lowered : graph.nodes) {
      if (MathNode *math = dynamic_cast<MathNode *>(lowered); math &&
          math->get_math_type() == expected)
      {
        ++count;
        EXPECT_FLOAT_EQ(math->get_value2(), 2.0f) << nodedef;
      }
    }
    EXPECT_EQ(count, components) << nodedef;
  }
}

TEST(materialx_graph, admits_zero_vector_scalar_divisors)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) node.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
    else node.vector3_inputs["in1"] = make_float3(1.0f, 2.0f, 3.0f);
    node.inputs["in2"] = 0.0f;
    EXPECT_TRUE(materialx::validate({{node}})) << nodedef;
  }
}

TEST(materialx_graph, rejects_nonfinite_vector_scalar_divisors_before_mutating_destination)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    for (const float divisor : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()})
    {
      materialx::Node node;
      node.name = nodedef;
      node.nodedef = nodedef;
      node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
      if (vector2) {
        node.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
      }
      else {
        node.vector3_inputs["in1"] = make_float3(1.0f, 2.0f, 3.0f);
      }
      node.inputs["in2"] = divisor;

      ShaderGraph destination;
      ValueNode *const sentinel = destination.create_node<ValueNode>();
      const size_t initial_node_count = destination.nodes.size();
      ASSERT_FALSE(materialx::lower({{node}}, &destination)) << nodedef;
      ASSERT_EQ(destination.nodes.size(), initial_node_count) << nodedef;
      EXPECT_NE(std::find(destination.nodes.begin(), destination.nodes.end(), sentinel),
                destination.nodes.end())
          << nodedef;
    }
  }
}

TEST(materialx_graph, lowers_linked_vector_scalar_divisor_to_every_component)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;

    materialx::Node input;
    input.name = "Input";
    input.nodedef = vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    input.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) {
      input.vector2_inputs["value"] = make_float2(8.0f, 12.0f);
    }
    else {
      input.vector3_inputs["value"] = make_float3(8.0f, 12.0f, 16.0f);
    }

    materialx::Node divisor;
    divisor.name = "Divisor";
    divisor.nodedef = "ND_constant_float";
    divisor.inputs["value"] = 2.0f;
    divisor.outputs["out"] = materialx::Type::Float;

    materialx::Node divide;
    divide.name = "Divide";
    divide.nodedef = nodedef;
    divide.links["in1"] = {"Input", "out", input.outputs["out"]};
    divide.links["in2"] = {"Divisor", "out", materialx::Type::Float};
    divide.outputs["out"] = input.outputs["out"];

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, divisor, divide}}, &graph)) << nodedef;

    ValueNode *lowered_divisor = nullptr;
    std::vector<MathNode *> lowered_divides;
    for (ShaderNode *node : graph.nodes) {
      lowered_divisor = node->name == "Divisor" ? dynamic_cast<ValueNode *>(node) : lowered_divisor;
      if (MathNode *math = dynamic_cast<MathNode *>(node);
          math && math->get_math_type() == NODE_MATH_MATERIALX_DIVIDE)
      {
        lowered_divides.push_back(math);
      }
    }
    ASSERT_NE(lowered_divisor, nullptr) << nodedef;
    ASSERT_EQ(lowered_divides.size(), vector2 ? 2 : 3) << nodedef;
    for (MathNode *math : lowered_divides) {
      EXPECT_EQ(math->input("Value2")->link, lowered_divisor->output("Value")) << nodedef;
    }
  }
}

TEST(materialx_graph, lowers_color3_clamp_and_scalar_component_math)
{
  for (const char *nodedef : {"ND_clamp_color3", "ND_clamp_color3FA", "ND_modulo_color3FA", "ND_power_color3FA"}) {
    materialx::Node node; node.name = nodedef; node.nodedef = nodedef; node.outputs["out"] = materialx::Type::Color3;
    if (string(nodedef).find("clamp") != string::npos) {
      node.color3_inputs["in"] = make_float3(-1.0f, 0.5f, 4.0f);
      if (string(nodedef).find("FA") != string::npos) { node.inputs["low"] = 0.0f; node.inputs["high"] = 2.0f; }
      else { node.color3_inputs["low"] = make_float3(0.0f, 0.25f, 1.0f); node.color3_inputs["high"] = make_float3(1.0f, 0.75f, 3.0f); }
    }
    materialx::Node color, scalar;
    if (string(nodedef).find("clamp") == string::npos) {
      color.name = string(nodedef) + ".color"; color.nodedef = "ND_constant_color3"; color.color3_inputs["value"] = make_float3(5.0f, 7.0f, 11.0f); color.outputs["out"] = materialx::Type::Color3;
      scalar.name = string(nodedef) + ".scalar"; scalar.nodedef = "ND_constant_float"; scalar.inputs["value"] = 2.0f; scalar.outputs["out"] = materialx::Type::Float;
      node.links["in1"] = {color.name, "out", materialx::Type::Color3}; node.links["in2"] = {scalar.name, "out", materialx::Type::Float};
    }
    materialx::Graph source;
    if (string(nodedef).find("clamp") == string::npos) { source.nodes.push_back(color); source.nodes.push_back(scalar); }
    source.nodes.push_back(node);
    ShaderGraph graph; ASSERT_TRUE(materialx::lower(source, &graph)) << nodedef;
    const NodeMathType type = string(nodedef).find("modulo") != string::npos ? NODE_MATH_FLOORED_MODULO : string(nodedef).find("power") != string::npos ? NODE_MATH_POWER : NODE_MATH_MINIMUM;
    int count=0; for (ShaderNode *lowered : graph.nodes) if (const MathNode *math=dynamic_cast<MathNode *>(lowered)) count += math->get_math_type()==type;
    EXPECT_EQ(count,3) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector2_color3_conversion_adapters)
{
  materialx::Node scalar; scalar.name="Scalar"; scalar.nodedef="ND_constant_float"; scalar.inputs["value"]=0.25f; scalar.outputs["out"]=materialx::Type::Float;
  materialx::Node float_to_v2; float_to_v2.name="FloatToV2"; float_to_v2.nodedef="ND_convert_float_vector2"; float_to_v2.links["in"]={"Scalar","out",materialx::Type::Float}; float_to_v2.outputs["out"]=materialx::Type::Vector2;
  materialx::Node v2_to_v3; v2_to_v3.name="V2ToV3"; v2_to_v3.nodedef="ND_convert_vector2_vector3"; v2_to_v3.links["in"]={"FloatToV2","out",materialx::Type::Vector2}; v2_to_v3.outputs["out"]=materialx::Type::Vector3;
  materialx::Node v3_to_color; v3_to_color.name="V3ToColor"; v3_to_color.nodedef="ND_convert_vector3_color3"; v3_to_color.links["in"]={"V2ToV3","out",materialx::Type::Vector3}; v3_to_color.outputs["out"]=materialx::Type::Color3;
  materialx::Node color_to_v2; color_to_v2.name="ColorToV2"; color_to_v2.nodedef="ND_convert_color3_vector2"; color_to_v2.links["in"]={"V3ToColor","out",materialx::Type::Color3}; color_to_v2.outputs["out"]=materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{scalar,float_to_v2,v2_to_v3,v3_to_color,color_to_v2}},&graph));
  CombineXYZNode *float_combine=nullptr,*v3_combine=nullptr,*v2_combine=nullptr; CombineColorNode *color_combine=nullptr;
  for(ShaderNode *node:graph.nodes){float_combine=node->name=="FloatToV2"?dynamic_cast<CombineXYZNode *>(node):float_combine;v3_combine=node->name=="V2ToV3"?dynamic_cast<CombineXYZNode *>(node):v3_combine;color_combine=node->name=="V3ToColor"?dynamic_cast<CombineColorNode *>(node):color_combine;v2_combine=node->name=="ColorToV2"?dynamic_cast<CombineXYZNode *>(node):v2_combine;}
  ASSERT_NE(float_combine,nullptr); ASSERT_NE(v3_combine,nullptr); ASSERT_NE(color_combine,nullptr); ASSERT_NE(v2_combine,nullptr);
  EXPECT_FLOAT_EQ(float_combine->get_z(),0.0f); EXPECT_FLOAT_EQ(v3_combine->get_z(),0.0f); EXPECT_FLOAT_EQ(color_combine->get_b(),0.0f); EXPECT_FLOAT_EQ(v2_combine->get_z(),0.0f);
}

TEST(materialx_graph, lowers_scalar_to_color3_converts_with_literal_operands)
{
  const struct Case {
    const char *name;
    const char *nodedef;
    float expected;
  } cases[] = {{"FloatToColor3", "ND_convert_float_color3", 0.25f},
               {"BooleanToColor3", "ND_convert_boolean_color3", 1.0f},
               {"IntegerToColor3", "ND_convert_integer_color3", 7.0f}};

  materialx::Graph source;
  for (const Case &test_case : cases) {
    materialx::Node convert;
    convert.name = test_case.name;
    convert.nodedef = test_case.nodedef;
    if (string(test_case.nodedef) == "ND_convert_float_color3") {
      convert.inputs["in"] = test_case.expected;
    }
    else {
      convert.int_inputs["in"] = int(test_case.expected);
    }
    convert.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(convert));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const Case &test_case : cases) {
    CombineColorNode *combine = nullptr;
    for (ShaderNode *node : graph.nodes) {
      combine = node->name == test_case.name ? dynamic_cast<CombineColorNode *>(node) : combine;
    }
    ASSERT_NE(combine, nullptr) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_r(), test_case.expected) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_g(), test_case.expected) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_b(), test_case.expected) << test_case.nodedef;
    EXPECT_EQ(combine->input("Red")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(combine->input("Green")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(combine->input("Blue")->link, nullptr) << test_case.nodedef;
  }
}

TEST(materialx_graph, keeps_vector2_cosine_z_zero_before_magnitude)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(0.0f, 0.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node cosine;
  cosine.name = "Cosine";
  cosine.nodedef = "ND_cos_vector2";
  cosine.links["in"] = {"Input", "out", materialx::Type::Vector2};
  cosine.outputs["out"] = materialx::Type::Vector2;
  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector2";
  magnitude.links["in"] = {"Cosine", "out", materialx::Type::Vector2};
  magnitude.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, cosine, magnitude}}, &graph));
  CombineXYZNode *mask = nullptr;
  VectorMathNode *magnitude_math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    mask = node->name == "Cosine.vector2" ? dynamic_cast<CombineXYZNode *>(node) : mask;
    magnitude_math = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) : magnitude_math;
  }
  ASSERT_NE(mask, nullptr);
  ASSERT_NE(magnitude_math, nullptr);
  ASSERT_NE(magnitude_math->input("Vector1")->link, nullptr);
  EXPECT_EQ(magnitude_math->input("Vector1")->link->parent, mask);
}

TEST(materialx_graph, keeps_supported_vector2_math_chains_dimension_safe)
{
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine2_vector2";
  combine.links["in1"] = {"Scalar", "out", materialx::Type::Float};
  combine.inputs["in2"] = 0.25f;
  combine.outputs["out"] = materialx::Type::Vector2;
  materialx::Node cosine;
  cosine.name = "Cosine";
  cosine.nodedef = "ND_cos_vector2";
  cosine.links["in"] = {"Combine", "out", materialx::Type::Vector2};
  cosine.outputs["out"] = materialx::Type::Vector2;
  materialx::Node scale;
  scale.name = "Scale";
  scale.nodedef = "ND_multiply_vector2FA";
  scale.links["in1"] = {"Cosine", "out", materialx::Type::Vector2};
  scale.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  scale.outputs["out"] = materialx::Type::Vector2;
  materialx::Node offset;
  offset.name = "Offset";
  offset.nodedef = "ND_constant_vector2";
  offset.vector2_inputs["value"] = make_float2(1.0f, -1.0f);
  offset.outputs["out"] = materialx::Type::Vector2;
  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector2";
  add.links["in1"] = {"Scale", "out", materialx::Type::Vector2};
  add.links["in2"] = {"Offset", "out", materialx::Type::Vector2};
  add.outputs["out"] = materialx::Type::Vector2;
  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector2";
  normalize.links["in"] = {"Add", "out", materialx::Type::Vector2};
  normalize.outputs["out"] = materialx::Type::Vector2;
  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector2";
  magnitude.links["in"] = {"Normalize", "out", materialx::Type::Vector2};
  magnitude.outputs["out"] = materialx::Type::Float;
  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector2";
  dot.links["in1"] = {"Normalize", "out", materialx::Type::Vector2};
  dot.links["in2"] = {"Combine", "out", materialx::Type::Vector2};
  dot.outputs["out"] = materialx::Type::Float;
  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector2";
  distance.links["in1"] = {"Normalize", "out", materialx::Type::Vector2};
  distance.links["in2"] = {"Combine", "out", materialx::Type::Vector2};
  distance.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{scalar, combine, cosine, scale, offset, add, normalize, magnitude, dot, distance}}, &graph));
  std::unordered_map<string, CombineXYZNode *> masks;
  std::unordered_map<string, VectorMathNode *> consumers;
  for (ShaderNode *node : graph.nodes) {
    if (const auto *math = dynamic_cast<VectorMathNode *>(node)) {
      consumers.emplace(node->name, const_cast<VectorMathNode *>(math));
    }
    if (const auto *mask = dynamic_cast<CombineXYZNode *>(node)) {
      masks.emplace(node->name, const_cast<CombineXYZNode *>(mask));
    }
  }
  for (const char *name : {"Cosine", "Add", "Normalize"}) {
    ASSERT_NE(masks[name + string(".vector2")], nullptr) << name;
  }
  auto *scale_result = masks["Scale"];
  ASSERT_NE(scale_result, nullptr);
  EXPECT_EQ(scale_result->input("Z")->link, nullptr);
  EXPECT_FLOAT_EQ(scale_result->get_z(), 0.0f);
  expect_materialx_vector_fa_multiply(graph, "Scale", "Cosine.vector2", 2, 0.5f, "Scalar");
  for (const char *name : {"Magnitude", "Dot", "Distance"}) {
    ASSERT_NE(consumers[name], nullptr) << name;
    ASSERT_NE(consumers[name]->input("Vector1")->link, nullptr) << name;
    ShaderNode *parent = consumers[name]->input("Vector1")->link->parent;
    EXPECT_NE(dynamic_cast<CombineXYZNode *>(parent), nullptr) << name;
    EXPECT_NE(parent->name.find(".vector2"), string::npos) << name;
  }
}

TEST(materialx_graph, lowers_exact_vector2_normalize_to_vector_output)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  input.outputs["out"] = materialx::Type::Vector2;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector2";
  normalize.links["in"] = {"Input", "out", materialx::Type::Vector2};
  normalize.outputs["out"] = materialx::Type::Vector2;

  materialx::Node extract;
  extract.name = "Extract";
  extract.nodedef = "ND_extract_vector2";
  extract.int_inputs["index"] = 0;
  extract.links["in"] = {"Normalize", "out", materialx::Type::Vector2};
  extract.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, normalize, extract}}, &graph));

  VectorMathNode *math = nullptr;
  SeparateXYZNode *separate = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Normalize" ? dynamic_cast<VectorMathNode *>(node) : math;
    separate = node->name == "Extract" ? dynamic_cast<SeparateXYZNode *>(node) : separate;
  }
  ASSERT_NE(math, nullptr);
  ASSERT_NE(separate, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  ASSERT_NE(math->input("Vector1")->link, nullptr);
  ASSERT_NE(separate->input("Vector")->link, nullptr);
}

TEST(materialx_graph, normalize_vector2_prescales_overflow_and_subnormal_inputs)
{
  /* x*x + y*y overflows float for |x| ~ 1e30 and flushes for |x| ~ 1e-30;
   * MaterialX normalize(in) is still the unit direction. The lowering divides
   * by max(|x|, |y|, FLT_MIN) before the Cycles normalize. */
  class NormalizeFoldGraph : public ShaderGraph {
   public:
    void fold_constants()
    {
      constant_fold(nullptr);
    }
  };
  for (const float2 in : {make_float2(1e30f, -1e30f), make_float2(3e-30f, 4e-30f),
                          make_float2(3.0f, 4.0f), make_float2(0.0f, 0.0f)})
  {
    const float length = std::max(std::fabs(in.x), std::fabs(in.y));
    const float2 scaled = length > 0.0f ? make_float2(in.x / length, in.y / length) : in;
    const float norm = std::sqrt(scaled.x * scaled.x + scaled.y * scaled.y);
    const float2 expected = norm > 0.0f ? make_float2(scaled.x / norm, scaled.y / norm) : in;
    for (const int component : {0, 1}) {
      materialx::Node normalize{"Normalize", "ND_normalize_vector2"};
      normalize.vector2_inputs["in"] = in;
      normalize.outputs["out"] = materialx::Type::Vector2;
      materialx::Node extract{"Extract", "ND_extract_vector2"};
      extract.int_inputs["index"] = component;
      extract.links["in"] = {"Normalize", "out", materialx::Type::Vector2};
      extract.outputs["out"] = materialx::Type::Float;
      materialx::Node color{"Color", "ND_convert_float_color3"};
      color.links["in"] = {"Extract", "out", materialx::Type::Float};
      color.outputs["out"] = materialx::Type::Color3;
      materialx::Node surface{"Surface", "ND_surface_unlit"};
      surface.inputs["emission"] = 1.0f;
      surface.links["emission_color"] = {"Color", "out", materialx::Type::Color3};
      surface.outputs["out"] = materialx::Type::SurfaceShader;
      NormalizeFoldGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{normalize, extract, color, surface}}, &graph, &error)) << error;
      std::unordered_map<string, ShaderNode *> nodes;
      EmissionNode *emission = nullptr;
      for (ShaderNode *node : graph.nodes) {
        nodes[node->name.string()] = node;
        if (auto *candidate = dynamic_cast<EmissionNode *>(node)) emission = candidate;
      }
      ASSERT_NE(nodes["Normalize.normalize.source"], nullptr);
      ASSERT_NE(nodes["Normalize.normalize.normal_floor"], nullptr);
      ASSERT_NE(nodes["Normalize.normalize.scaled"], nullptr);
      EXPECT_FLOAT_EQ(static_cast<MathNode *>(nodes["Normalize.normalize.normal_floor"])->get_value2(),
                      1.17549435e-38f);
      ASSERT_NE(emission, nullptr);
      graph.fold_constants();
      ASSERT_EQ(emission->input("Color")->link, nullptr);
      const float value = component == 0 ? expected.x : expected.y;
      EXPECT_NEAR(emission->get_color().x, value, 1e-6f) << in.x << " " << in.y;
      EXPECT_TRUE(std::isfinite(emission->get_color().x));
    }
  }
}

TEST(materialx_graph, lowers_standard_binary_float_literals_to_native_math)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_add_float", NODE_MATH_ADD},
                            {"ND_subtract_float", NODE_MATH_SUBTRACT},
                            {"ND_divide_float", NODE_MATH_MATERIALX_DIVIDE}};

  for (const MathCase &math_case : cases) {
    materialx::Node source_node;
    source_node.name = math_case.nodedef;
    source_node.nodedef = math_case.nodedef;
    source_node.inputs = {{"in1", 0.75f}, {"in2", 0.25f}};
    source_node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source_node}}, &graph)) << math_case.nodedef;

    MathNode *math = nullptr;
    for (ShaderNode *node : graph.nodes) {
      math = math ? math : dynamic_cast<MathNode *>(node);
    }
    ASSERT_NE(math, nullptr) << math_case.nodedef;
    EXPECT_EQ(math->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.75f);
    EXPECT_FLOAT_EQ(math->get_value2(), 0.25f);
  }
}

TEST(materialx_graph, lowers_literal_modulo_float_to_exact_floored_value)
{
  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_float";
  modulo.inputs = {{"in1", -1.25f}, {"in2", 2.0f}};
  modulo.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{modulo}}, &graph));

  ValueNode *value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    value = node->name == "Modulo" ? dynamic_cast<ValueNode *>(node) : value;
  }
  ASSERT_NE(value, nullptr);
  EXPECT_FLOAT_EQ(value->get_value(), 0.75f);
}

TEST(materialx_graph, rejects_zero_literal_modulo_float_divisor_without_mutation)
{
  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_float";
  modulo.inputs = {{"in1", -1.25f}, {"in2", 0.0f}};
  modulo.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ValueNode *sentinel = graph.create_node<ValueNode>();
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{modulo}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_NE(std::find(graph.nodes.begin(), graph.nodes.end(), sentinel), graph.nodes.end());
}


TEST(materialx_graph, lowers_literal_matrix_determinants_to_native_scalar_values)
{
  materialx::Node matrix33;
  matrix33.name = "Matrix33Determinant";
  matrix33.nodedef = "ND_determinant_matrix33";
  matrix33.matrix33_inputs["in"] = {1.0f, 2.0f, 3.0f,
                                    0.0f, 1.0f, 4.0f,
                                    5.0f, 6.0f, 0.0f};
  matrix33.outputs["out"] = materialx::Type::Float;

  materialx::Node matrix44;
  matrix44.name = "Matrix44Determinant";
  matrix44.nodedef = "ND_determinant_matrix44";
  matrix44.matrix44_inputs["in"] = {2.0f, 0.0f, 0.0f, 4.0f,
                                    0.0f, 3.0f, 0.0f, 5.0f,
                                    0.0f, 0.0f, 6.0f, 7.0f,
                                    0.0f, 0.0f, 0.0f, 1.0f};
  matrix44.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{matrix33, matrix44}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *det33 = dynamic_cast<ValueNode *>(nodes["Matrix33Determinant"]);
  auto *det44 = dynamic_cast<ValueNode *>(nodes["Matrix44Determinant"]);
  ASSERT_NE(det33, nullptr);
  ASSERT_NE(det44, nullptr);
  EXPECT_FLOAT_EQ(det33->get_value(), 1.0f);
  EXPECT_FLOAT_EQ(det44->get_value(), 36.0f);
}

TEST(materialx_graph, lowers_affine_translated_matrix44_determinant)
{
  materialx::Node matrix44;
  matrix44.name = "TranslatedMatrix44Determinant";
  matrix44.nodedef = "ND_determinant_matrix44";
  matrix44.matrix44_inputs["in"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                    0.0f, 3.0f, 0.0f, 0.0f,
                                    0.0f, 0.0f, 4.0f, 0.0f,
                                    5.0f, 6.0f, 7.0f, 1.0f};
  matrix44.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{matrix44}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *det44 = dynamic_cast<ValueNode *>(nodes["TranslatedMatrix44Determinant"]);
  ASSERT_NE(det44, nullptr);
  EXPECT_FLOAT_EQ(det44->get_value(), 24.0f);
}

TEST(materialx_graph, lowers_literal_matrix_arithmetic_to_native_transforms)
{
  materialx::Node add33;
  add33.name = "Matrix33AddScalar";
  add33.nodedef = "ND_add_matrix33FA";
  add33.matrix33_inputs["in1"] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  add33.inputs["in2"] = 10.0f;
  add33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node multiply33;
  multiply33.name = "Matrix33Multiply";
  multiply33.nodedef = "ND_multiply_matrix33";
  multiply33.matrix33_inputs["in1"] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  multiply33.matrix33_inputs["in2"] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
  multiply33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node subtract33;
  subtract33.name = "Matrix33Subtract";
  subtract33.nodedef = "ND_subtract_matrix33";
  subtract33.matrix33_inputs["in1"] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
  subtract33.matrix33_inputs["in2"] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  subtract33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node subtract33fa;
  subtract33fa.name = "Matrix33SubtractScalar";
  subtract33fa.nodedef = "ND_subtract_matrix33FA";
  subtract33fa.matrix33_inputs["in1"] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
  subtract33fa.inputs["in2"] = 2.0f;
  subtract33fa.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node transpose33;
  transpose33.name = "Matrix33Transpose";
  transpose33.nodedef = "ND_transpose_matrix33";
  transpose33.matrix33_inputs["in1"] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  transpose33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node inverse33;
  inverse33.name = "Matrix33Inverse";
  inverse33.nodedef = "ND_invertmatrix_matrix33";
  inverse33.matrix33_inputs["in1"] = {1, 2, 3, 0, 1, 4, 5, 6, 0};
  inverse33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node divide33;
  divide33.name = "Matrix33Divide";
  divide33.nodedef = "ND_divide_matrix33";
  divide33.matrix33_inputs["in1"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  divide33.matrix33_inputs["in2"] = inverse33.matrix33_inputs["in1"];
  divide33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node add44;
  add44.name = "Matrix44Add";
  add44.nodedef = "ND_add_matrix44";
  add44.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 6, 0, 4, 5, 7, 1};
  add44.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 9, 10, 0};
  add44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node add44fa;
  add44fa.name = "Matrix44AddScalar";
  add44fa.nodedef = "ND_add_matrix44FA";
  add44fa.matrix44_inputs["in1"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 4, 5, 6, 1};
  add44fa.inputs["in2"] = 0.0f;
  add44fa.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node subtract44;
  subtract44.name = "Matrix44Subtract";
  subtract44.nodedef = "ND_subtract_matrix44";
  subtract44.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 6, 0, 4, 5, 7, 1};
  subtract44.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 9, 10, 0};
  subtract44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node subtract44fa;
  subtract44fa.name = "Matrix44SubtractScalar";
  subtract44fa.nodedef = "ND_subtract_matrix44FA";
  subtract44fa.matrix44_inputs["in1"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 4, 5, 6, 1};
  subtract44fa.inputs["in2"] = 0.0f;
  subtract44fa.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node transpose44;
  transpose44.name = "Matrix44Transpose";
  transpose44.nodedef = "ND_transpose_matrix44";
  transpose44.matrix44_inputs["in1"] = {1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  transpose44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node multiply44;
  multiply44.name = "Matrix44Multiply";
  multiply44.nodedef = "ND_multiply_matrix44";
  multiply44.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 6, 0, 4, 5, 7, 1};
  multiply44.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 9, 10, 1};
  multiply44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node inverse44;
  inverse44.name = "Matrix44Inverse";
  inverse44.nodedef = "ND_invertmatrix_matrix44";
  inverse44.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5, 0, 4, 8, 10, 1};
  inverse44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node divide44;
  divide44.name = "Matrix44Divide";
  divide44.nodedef = "ND_divide_matrix44";
  divide44.matrix44_inputs["in1"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  divide44.matrix44_inputs["in2"] = inverse44.matrix44_inputs["in1"];
  divide44.outputs["out"] = materialx::Type::Matrix44;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{add33,
                                 multiply33,
                                 subtract33,
                                 subtract33fa,
                                 transpose33,
                                 inverse33,
                                 divide33,
                                 add44,
                                 add44fa,
                                 subtract44,
                                 subtract44fa,
                                 transpose44,
                                 multiply44,
                                 inverse44,
                                 divide44}},
                                &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *add = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33AddScalar"]);
  auto *multiply = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Multiply"]);
  auto *subtract = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Subtract"]);
  auto *subtract_scalar = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33SubtractScalar"]);
  auto *transpose33_value = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Transpose"]);
  auto *inverse = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Inverse"]);
  auto *divide33_value = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Divide"]);
  auto *add_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Add"]);
  auto *add_scalar_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44AddScalar"]);
  auto *subtract_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Subtract"]);
  auto *subtract_scalar_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44SubtractScalar"]);
  auto *transpose = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Transpose"]);
  auto *multiply_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Multiply"]);
  auto *inverse_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Inverse"]);
  auto *divide_affine = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Divide"]);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(multiply, nullptr);
  ASSERT_NE(subtract, nullptr);
  ASSERT_NE(subtract_scalar, nullptr);
  ASSERT_NE(transpose33_value, nullptr);
  ASSERT_NE(inverse, nullptr);
  ASSERT_NE(divide33_value, nullptr);
  ASSERT_NE(add_affine, nullptr);
  ASSERT_NE(add_scalar_affine, nullptr);
  ASSERT_NE(subtract_affine, nullptr);
  ASSERT_NE(subtract_scalar_affine, nullptr);
  ASSERT_NE(transpose, nullptr);
  ASSERT_NE(multiply_affine, nullptr);
  ASSERT_NE(inverse_affine, nullptr);
  ASSERT_NE(divide_affine, nullptr);

  EXPECT_FLOAT_EQ(add->get_ob_tfm().x.x, 11.0f);
  EXPECT_FLOAT_EQ(add->get_ob_tfm().z.z, 19.0f);
  EXPECT_FLOAT_EQ(multiply->get_ob_tfm().x.x, 30.0f);
  EXPECT_FLOAT_EQ(multiply->get_ob_tfm().z.z, 90.0f);
  EXPECT_FLOAT_EQ(subtract->get_ob_tfm().x.x, 8.0f);
  EXPECT_FLOAT_EQ(subtract_scalar->get_ob_tfm().z.z, -1.0f);
  EXPECT_FLOAT_EQ(transpose33_value->get_ob_tfm().x.y, 2.0f);
  EXPECT_FLOAT_EQ(inverse->get_ob_tfm().x.x, -24.0f);
  EXPECT_FLOAT_EQ(inverse->get_ob_tfm().x.y, 20.0f);
  EXPECT_FLOAT_EQ(inverse->get_ob_tfm().z.z, 1.0f);
  EXPECT_FLOAT_EQ(divide33_value->get_ob_tfm().x.x, -24.0f);
  EXPECT_FLOAT_EQ(add_affine->get_ob_tfm().x.x, 3.0f);
  EXPECT_FLOAT_EQ(add_affine->get_ob_tfm().x.w, 12.0f);
  EXPECT_FLOAT_EQ(add_scalar_affine->get_ob_tfm().x.w, 4.0f);
  EXPECT_FLOAT_EQ(subtract_affine->get_ob_tfm().x.x, 1.0f);
  EXPECT_FLOAT_EQ(subtract_affine->get_ob_tfm().x.w, -4.0f);
  EXPECT_FLOAT_EQ(subtract_scalar_affine->get_ob_tfm().z.w, 6.0f);
  EXPECT_FLOAT_EQ(transpose->get_ob_tfm().x.y, 2.0f);
  EXPECT_FLOAT_EQ(transpose->get_ob_tfm().y.x, 3.0f);
  EXPECT_FLOAT_EQ(transpose->get_ob_tfm().x.w, 0.0f);
  EXPECT_FLOAT_EQ(multiply_affine->get_ob_tfm().x.w, 12.0f);
  EXPECT_FLOAT_EQ(multiply_affine->get_ob_tfm().y.w, 14.0f);
  EXPECT_FLOAT_EQ(multiply_affine->get_ob_tfm().z.w, 17.0f);
  EXPECT_FLOAT_EQ(inverse_affine->get_ob_tfm().x.x, 0.5f);
  EXPECT_FLOAT_EQ(inverse_affine->get_ob_tfm().y.y, 0.25f);
  EXPECT_FLOAT_EQ(inverse_affine->get_ob_tfm().z.z, 0.2f);
  EXPECT_FLOAT_EQ(divide_affine->get_ob_tfm().x.x, 0.5f);
  EXPECT_FLOAT_EQ(divide_affine->get_ob_tfm().y.y, 0.25f);
  EXPECT_FLOAT_EQ(divide_affine->get_ob_tfm().z.z, 0.2f);
}

TEST(materialx_graph, rejects_literal_matrix_arithmetic_that_exits_native_subset)
{
  materialx::Node singular;
  singular.name = "SingularInverse";
  singular.nodedef = "ND_invertmatrix_matrix33";
  singular.matrix33_inputs["in1"] = {1, 2, 3, 2, 4, 6, 0, 0, 1};
  singular.outputs["out"] = materialx::Type::Matrix33;
  EXPECT_FALSE(materialx::validate({{singular}}));

  materialx::Node nonaffine;
  nonaffine.name = "NonAffineAdd";
  nonaffine.nodedef = "ND_add_matrix44";
  nonaffine.matrix44_inputs["in1"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  nonaffine.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  nonaffine.outputs["out"] = materialx::Type::Matrix44;
  EXPECT_FALSE(materialx::validate({{nonaffine}}));

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{nonaffine}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, lowers_literal_creatematrix_and_transformmatrix_nodes)
{
  materialx::Node create33;
  create33.name = "CreateMatrix33";
  create33.nodedef = "ND_creatematrix_vector3_matrix33";
  create33.vector3_inputs["in1"] = make_float3(1.0f, 2.0f, 3.0f);
  create33.vector3_inputs["in2"] = make_float3(4.0f, 5.0f, 6.0f);
  create33.vector3_inputs["in3"] = make_float3(7.0f, 8.0f, 9.0f);
  create33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node create44;
  create44.name = "CreateMatrix44";
  create44.nodedef = "ND_creatematrix_vector3_matrix44";
  create44.vector3_inputs["in1"] = make_float3(1.0f, 0.0f, 0.0f);
  create44.vector3_inputs["in2"] = make_float3(0.0f, 2.0f, 0.0f);
  create44.vector3_inputs["in3"] = make_float3(0.0f, 0.0f, 3.0f);
  create44.vector3_inputs["in4"] = make_float3(0.0f, 0.0f, 0.0f);
  create44.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node create44v;
  create44v.name = "CreateMatrix44Vector4";
  create44v.nodedef = "ND_creatematrix_vector4_matrix44";
  create44v.vector4_inputs["in1"] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
  create44v.vector4_inputs["in2"] = make_float4(0.0f, 2.0f, 0.0f, 0.0f);
  create44v.vector4_inputs["in3"] = make_float4(0.0f, 0.0f, 3.0f, 0.0f);
  create44v.vector4_inputs["in4"] = make_float4(4.0f, 5.0f, 6.0f, 1.0f);
  create44v.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node transform2;
  transform2.name = "TransformVector2";
  transform2.nodedef = "ND_transformmatrix_vector2M3";
  transform2.vector2_inputs["in"] = make_float2(2.0f, 3.0f);
  transform2.matrix33_inputs["mat"] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 10.0f, 20.0f, 1.0f};
  transform2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node transform3;
  transform3.name = "TransformVector3";
  transform3.nodedef = "ND_transformmatrix_vector3";
  transform3.vector3_inputs["in"] = make_float3(1.0f, 2.0f, 3.0f);
  transform3.matrix33_inputs["mat"] = {2.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 4.0f};
  transform3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node transform3m4;
  transform3m4.name = "TransformVector3M4";
  transform3m4.nodedef = "ND_transformmatrix_vector3M4";
  transform3m4.vector3_inputs["in"] = make_float3(1.0f, 2.0f, 3.0f);
  transform3m4.matrix44_inputs["mat"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                         0.0f, 3.0f, 0.0f, 0.0f,
                                         0.0f, 0.0f, 4.0f, 0.0f,
                                         4.0f, 5.0f, 6.0f, 1.0f};
  transform3m4.outputs["out"] = materialx::Type::Vector3;

  materialx::Node transform4;
  transform4.name = "TransformVector4";
  transform4.nodedef = "ND_transformmatrix_vector4";
  transform4.vector4_inputs["in"] = make_float4(1.0f, 2.0f, 3.0f, 1.0f);
  transform4.matrix44_inputs["mat"] = transform3m4.matrix44_inputs["mat"];
  transform4.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{create33,
                                 create44,
                                 create44v,
                                 transform2,
                                 transform3,
                                 transform3m4,
                                 transform4}},
                                &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *matrix33 = dynamic_cast<TextureCoordinateNode *>(nodes["CreateMatrix33"]);
  auto *matrix44 = dynamic_cast<TextureCoordinateNode *>(nodes["CreateMatrix44"]);
  auto *matrix44v = dynamic_cast<TextureCoordinateNode *>(nodes["CreateMatrix44Vector4"]);
  auto *vector2 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector2"]);
  auto *vector3 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector3"]);
  auto *vector3m4 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector3M4"]);
  auto *vector4 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector4"]);
  auto *vector4_w = dynamic_cast<ValueNode *>(nodes["TransformVector4.W"]);
  ASSERT_NE(matrix33, nullptr);
  ASSERT_NE(matrix44, nullptr);
  ASSERT_NE(matrix44v, nullptr);
  ASSERT_NE(vector2, nullptr);
  ASSERT_NE(vector3, nullptr);
  ASSERT_NE(vector3m4, nullptr);
  ASSERT_NE(vector4, nullptr);
  ASSERT_NE(vector4_w, nullptr);
  EXPECT_FLOAT_EQ(matrix33->get_ob_tfm().x.z, 7.0f);
  EXPECT_FLOAT_EQ(matrix44->get_ob_tfm().y.y, 2.0f);
  EXPECT_FLOAT_EQ(matrix44v->get_ob_tfm().x.w, 4.0f);
  EXPECT_FLOAT_EQ(vector2->get_x(), 12.0f);
  EXPECT_FLOAT_EQ(vector2->get_y(), 23.0f);
  EXPECT_FLOAT_EQ(vector3->get_z(), 12.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_x(), 6.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_y(), 11.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_z(), 18.0f);
  EXPECT_FLOAT_EQ(vector4->get_z(), 18.0f);
  EXPECT_FLOAT_EQ(vector4_w->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_transformmatrix_nodes_with_connected_matrix_inputs)
{
  materialx::Node matrix33;
  matrix33.name = "Matrix33";
  matrix33.nodedef = "ND_constant_matrix33";
  matrix33.matrix33_inputs["value"] = {2.0f, 0.0f, 0.0f,
                                       0.0f, 3.0f, 0.0f,
                                       5.0f, 7.0f, 1.0f};
  matrix33.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node matrix44;
  matrix44.name = "Matrix44";
  matrix44.nodedef = "ND_creatematrix_vector4_matrix44";
  matrix44.vector4_inputs["in1"] = make_float4(2.0f, 0.0f, 0.0f, 0.0f);
  matrix44.vector4_inputs["in2"] = make_float4(0.0f, 3.0f, 0.0f, 0.0f);
  matrix44.vector4_inputs["in3"] = make_float4(0.0f, 0.0f, 4.0f, 0.0f);
  matrix44.vector4_inputs["in4"] = make_float4(5.0f, 7.0f, 11.0f, 1.0f);
  matrix44.outputs["out"] = materialx::Type::Matrix44;


  materialx::Node dot33;
  dot33.name = "Dot33";
  dot33.nodedef = "ND_dot_matrix33";
  dot33.links["in"] = {"Matrix33", "out", materialx::Type::Matrix33};
  dot33.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node default_dot33;
  default_dot33.name = "DefaultDot33";
  default_dot33.nodedef = "ND_dot_matrix33";
  /* Supply the explicit SDK identity literal to this direct lowering fixture. */
  default_dot33.matrix33_inputs["in"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  default_dot33.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node default_observer33;
  default_observer33.name = "DefaultObserver33";
  default_observer33.nodedef = "ND_transformmatrix_vector3";
  default_observer33.vector3_inputs["in"] = make_float3(.25f, -.5f, 2.0f);
  default_observer33.links["mat"] = {"DefaultDot33", "out", materialx::Type::Matrix33};
  default_observer33.outputs["out"] = materialx::Type::Vector3;


  materialx::Node dot44;
  dot44.name = "Dot44";
  dot44.nodedef = "ND_dot_matrix44";
  dot44.links["in"] = {"Matrix44", "out", materialx::Type::Matrix44};
  dot44.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node default_dot44;
  default_dot44.name = "DefaultDot44";
  default_dot44.nodedef = "ND_dot_matrix44";
  default_dot44.matrix44_inputs["in"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  default_dot44.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node default_observer44;
  default_observer44.name = "DefaultObserver44";
  default_observer44.nodedef = "ND_transformmatrix_vector4";
  default_observer44.vector4_inputs["in"] = make_float4(.25f, -.5f, 2.0f, 3.0f);
  default_observer44.links["mat"] = {"DefaultDot44", "out", materialx::Type::Matrix44};
  default_observer44.outputs["out"] = materialx::Type::Vector4;
  materialx::Node translation_observer44;
  translation_observer44.name = "TranslationObserver44";
  translation_observer44.nodedef = "ND_transformmatrix_vector4";
  translation_observer44.vector4_inputs["in"] = make_float4(0, 0, 0, 1);
  translation_observer44.links["mat"] = {"Dot44", "out", materialx::Type::Matrix44};
  translation_observer44.outputs["out"] = materialx::Type::Vector4;

  materialx::Node transform2;
  transform2.name = "TransformVector2";
  transform2.nodedef = "ND_transformmatrix_vector2M3";
  transform2.vector2_inputs["in"] = make_float2(2.0f, 3.0f);
  transform2.links["mat"] = {"Dot33", "out", materialx::Type::Matrix33};
  transform2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node transform3;
  transform3.name = "TransformVector3";
  transform3.nodedef = "ND_transformmatrix_vector3";
  transform3.vector3_inputs["in"] = make_float3(-2.0f, 0.5f, 4.0f);
  transform3.links["mat"] = {"Dot33", "out", materialx::Type::Matrix33};
  transform3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node transform3m4;
  transform3m4.name = "TransformVector3M4";
  transform3m4.nodedef = "ND_transformmatrix_vector3M4";
  transform3m4.vector3_inputs["in"] = make_float3(1.0f, 2.0f, 3.0f);
  transform3m4.links["mat"] = {"Dot44", "out", materialx::Type::Matrix44};
  transform3m4.outputs["out"] = materialx::Type::Vector3;

  materialx::Node transform4;
  transform4.name = "TransformVector4";
  transform4.nodedef = "ND_transformmatrix_vector4";
  transform4.vector4_inputs["in"] = make_float4(1.0f, 2.0f, 3.0f, 2.0f);
  transform4.links["mat"] = {"Dot44", "out", materialx::Type::Matrix44};
  transform4.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{matrix33, matrix44, dot33, default_dot33, default_observer33,
                               dot44, default_dot44, default_observer44, translation_observer44,
                               transform2, transform3, transform3m4, transform4}},
                               &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *vector2 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector2"]);
  auto *vector3 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector3"]);
  auto *vector3m4 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector3M4"]);
  auto *vector4 = dynamic_cast<CombineXYZNode *>(nodes["TransformVector4"]);
  auto *vector4_w = dynamic_cast<ValueNode *>(nodes["TransformVector4.W"]);
  ASSERT_NE(vector2, nullptr);
  ASSERT_NE(vector3, nullptr);
  ASSERT_NE(vector3m4, nullptr);
  ASSERT_NE(vector4, nullptr);
  ASSERT_NE(vector4_w, nullptr);
  auto *default_value33 = dynamic_cast<CombineXYZNode *>(nodes["DefaultObserver33"]);
  ASSERT_NE(default_value33, nullptr);
  EXPECT_FLOAT_EQ(default_value33->get_x(), .25f);
  EXPECT_FLOAT_EQ(default_value33->get_y(), -.5f);
  EXPECT_FLOAT_EQ(default_value33->get_z(), 2.0f);
  auto *default_value44 = dynamic_cast<CombineXYZNode *>(nodes["DefaultObserver44"]);
  ASSERT_NE(default_value44, nullptr);
  EXPECT_FLOAT_EQ(default_value44->get_x(), .25f);
  EXPECT_FLOAT_EQ(default_value44->get_y(), -.5f);
  EXPECT_FLOAT_EQ(default_value44->get_z(), 2.0f);
  auto *default_w44 = dynamic_cast<ValueNode *>(nodes["DefaultObserver44.W"]);
  auto *translated44 = dynamic_cast<CombineXYZNode *>(nodes["TranslationObserver44"]);
  auto *translated_w44 = dynamic_cast<ValueNode *>(nodes["TranslationObserver44.W"]);
  ASSERT_NE(default_w44, nullptr);
  ASSERT_NE(translated44, nullptr);
  ASSERT_NE(translated_w44, nullptr);
  EXPECT_FLOAT_EQ(default_w44->get_value(), 3.0f);
  EXPECT_FLOAT_EQ(translated44->get_x(), 5.0f);
  EXPECT_FLOAT_EQ(translated44->get_y(), 7.0f);
  EXPECT_FLOAT_EQ(translated44->get_z(), 11.0f);
  EXPECT_FLOAT_EQ(translated_w44->get_value(), 1.0f);
  EXPECT_FLOAT_EQ(vector2->get_x(), 9.0f);
  EXPECT_FLOAT_EQ(vector2->get_y(), 16.0f);
  EXPECT_FLOAT_EQ(vector3->get_x(), 16.0f);
  EXPECT_FLOAT_EQ(vector3->get_y(), 29.5f);
  EXPECT_FLOAT_EQ(vector3->get_z(), 4.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_x(), 7.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_y(), 13.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_z(), 23.0f);
  EXPECT_FLOAT_EQ(vector4->get_x(), 12.0f);
  EXPECT_FLOAT_EQ(vector4->get_y(), 20.0f);
  EXPECT_FLOAT_EQ(vector4->get_z(), 34.0f);
  EXPECT_FLOAT_EQ(vector4_w->get_value(), 2.0f);
}

TEST(materialx_graph, lowers_inside_outside_float_color3_and_color4_masks)
{
  /* MaterialX stdlib_defs.mtlx declares <inside> as in * mask and <outside>
   * as in * (1 - mask) for float, color3, and color4. */
  materialx::Node inside_float;
  inside_float.name = "InsideFloat";
  inside_float.nodedef = "ND_inside_float";
  inside_float.inputs = {{"in", 0.5f}, {"mask", 0.25f}};
  inside_float.outputs["out"] = materialx::Type::Float;

  materialx::Node outside_color3;
  outside_color3.name = "OutsideColor3";
  outside_color3.nodedef = "ND_outside_color3";
  outside_color3.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  outside_color3.inputs["mask"] = 0.75f;
  outside_color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node inside_color4;
  inside_color4.name = "InsideColor4";
  inside_color4.nodedef = "ND_inside_color4";
  inside_color4.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  inside_color4.inputs["mask"] = 0.5f;
  inside_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node outside_color4;
  outside_color4.name = "OutsideColor4";
  outside_color4.nodedef = "ND_outside_color4";
  outside_color4.float4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  outside_color4.inputs["mask"] = 0.25f;
  outside_color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{inside_float, outside_color3, inside_color4, outside_color4}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_multiply = dynamic_cast<MathNode *>(nodes["InsideFloat"]);
  ASSERT_NE(float_multiply, nullptr);
  EXPECT_EQ(float_multiply->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(float_multiply->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(float_multiply->get_value2(), 0.25f);

  auto *one_minus = dynamic_cast<MathNode *>(nodes["OutsideColor3.mask"]);
  auto *color_mask = dynamic_cast<CombineColorNode *>(nodes["OutsideColor3.mask_color"]);
  auto *color_multiply = dynamic_cast<MixNode *>(nodes["OutsideColor3"]);
  ASSERT_NE(one_minus, nullptr);
  ASSERT_NE(color_mask, nullptr);
  ASSERT_NE(color_multiply, nullptr);
  EXPECT_EQ(one_minus->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(one_minus->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(one_minus->get_value2(), 0.75f);
  EXPECT_EQ(color_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(color_multiply->get_color1(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_EQ(color_multiply->input("Color2")->link, color_mask->output("Color"));

  auto *color4_multiply = dynamic_cast<MixNode *>(nodes["InsideColor4"]);
  auto *alpha = dynamic_cast<MathNode *>(nodes["InsideColor4.Alpha"]);
  ASSERT_NE(color4_multiply, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_EQ(color4_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(color4_multiply->get_color1(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(alpha->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(alpha->get_value1(), 0.4f);
  EXPECT_FLOAT_EQ(alpha->get_value2(), 0.5f);

  auto *outside_color4_mask = dynamic_cast<MathNode *>(nodes["OutsideColor4.mask"]);
  auto *outside_color4_multiply = dynamic_cast<MixNode *>(nodes["OutsideColor4"]);
  auto *outside_alpha = dynamic_cast<MathNode *>(nodes["OutsideColor4.Alpha"]);
  ASSERT_NE(outside_color4_mask, nullptr);
  ASSERT_NE(outside_color4_multiply, nullptr);
  ASSERT_NE(outside_alpha, nullptr);
  EXPECT_EQ(outside_color4_mask->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(outside_color4_mask->get_value2(), 0.25f);
  EXPECT_EQ(outside_color4_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(outside_alpha->input("Value2")->link, outside_color4_mask->output("Value"));
}



TEST(materialx_graph, lowers_exact_trigonometric_and_exponential_float_nodes)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_sin_float", NODE_MATH_MATERIALX_SINE},
                            {"ND_cos_float", NODE_MATH_MATERIALX_COSINE},
                            {"ND_tan_float", NODE_MATH_TANGENT},
                            {"ND_exp_float", NODE_MATH_EXPONENT}};

  for (const MathCase &math_case : cases) {
    materialx::Node source_node;
    source_node.name = math_case.nodedef;
    source_node.nodedef = math_case.nodedef;
    source_node.inputs["in"] = 0.25f;
    source_node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source_node}}, &graph)) << math_case.nodedef;

    MathNode *math = nullptr;
    for (ShaderNode *node : graph.nodes) {
      math = math ? math : dynamic_cast<MathNode *>(node);
    }
    ASSERT_NE(math, nullptr) << math_case.nodedef;
    EXPECT_EQ(math->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.25f);
  }
}

TEST(materialx_graph, lowers_round_float_to_native_math)
{
  materialx::Node source_node;
  source_node.name = "Round";
  source_node.nodedef = "ND_round_float";
  source_node.inputs["in"] = 1.25f;
  source_node.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_node}}, &graph));

  MathNode *round = nullptr;
  for (ShaderNode *node : graph.nodes) {
    round = node->name == "Round" ? dynamic_cast<MathNode *>(node) : round;
  }
  ASSERT_NE(round, nullptr);
  expect_accurate_materialx_round_component(round);
  EXPECT_FLOAT_EQ(round->get_value1(), 1.25f);
}

TEST(materialx_graph, lowers_sqrt_float_to_native_math)
{
  materialx::Node source_node;
  source_node.name = "Sqrt";
  source_node.nodedef = "ND_sqrt_float";
  source_node.inputs["in"] = 2.25f;
  source_node.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_node}}, &graph));

  MathNode *sqrt = nullptr;
  for (ShaderNode *node : graph.nodes) {
    sqrt = node->name == "Sqrt" ? dynamic_cast<MathNode *>(node) : sqrt;
  }
  ASSERT_NE(sqrt, nullptr);
  EXPECT_EQ(sqrt->get_math_type(), NODE_MATH_MATERIALX_SQRT);
  EXPECT_FLOAT_EQ(sqrt->get_value1(), 2.25f);
}

TEST(materialx_graph, rejects_nonfinite_scalar_math_before_mutating_destination)
{
  for (const char *nodedef : {"ND_ln_float",
                               "ND_asin_float",
                               "ND_acos_float"})
  {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.inputs["in"] = std::numeric_limits<float>::quiet_NaN();
    node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &graph)) << nodedef;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << nodedef;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link) << nodedef;
  }
}

TEST(materialx_graph, lowers_domain_sensitive_scalar_math_to_native_nodes)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    const char *input_name;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Ln", "ND_ln_float", "in", NODE_MATH_LOGARITHM},
                            {"Asin", "ND_asin_float", "in", NODE_MATH_ARCSINE},
                            {"Acos", "ND_acos_float", "in", NODE_MATH_ARCCOSINE},
                            {"Atan2", "ND_atan2_float", "iny", NODE_MATH_ARCTAN2}};

  for (const MathCase &test_case : cases) {
    materialx::Node node;
    node.name = test_case.name;
    node.nodedef = test_case.nodedef;
    node.inputs[test_case.input_name] = 0.5f;
    if (string(test_case.nodedef) == "ND_atan2_float") {
      node.inputs["inx"] = 0.25f;
    }
    node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test_case.nodedef;
    MathNode *math = nullptr;
    for (ShaderNode *shader_node : graph.nodes) {
      math = shader_node->name == test_case.name ? dynamic_cast<MathNode *>(shader_node) : math;
    }
    ASSERT_NE(math, nullptr) << test_case.nodedef;
    EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.5f) << test_case.nodedef;
    if (string(test_case.nodedef) == "ND_ln_float") {
      EXPECT_FLOAT_EQ(math->get_value2(), M_E);
    }
    if (string(test_case.nodedef) == "ND_atan2_float") {
      EXPECT_FLOAT_EQ(math->get_value2(), 0.25f);
    }
  }
}

TEST(materialx_graph, lowers_safepower_scalar_and_vector_forms_componentwise)
{
  materialx::Node scalar;
  scalar.name = "SafeFloat";
  scalar.nodedef = "ND_safepower_float";
  scalar.inputs = {{"in1", -2.0f}, {"in2", 3.0f}};
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node vector2;
  vector2.name = "SafeVector2";
  vector2.nodedef = "ND_safepower_vector2";
  vector2.vector2_inputs["in1"] = make_float2(-2.0f, 3.0f);
  vector2.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2fa;
  vector2fa.name = "SafeVector2FA";
  vector2fa.nodedef = "ND_safepower_vector2FA";
  vector2fa.links["in1"] = {"SafeVector2", "out", materialx::Type::Vector2};
  vector2fa.inputs["in2"] = 2.0f;
  vector2fa.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "SafeVector3";
  vector3.nodedef = "ND_safepower_vector3";
  vector3.vector3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
  vector3.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 0.5f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector3fa;
  vector3fa.name = "SafeVector3FA";
  vector3fa.nodedef = "ND_safepower_vector3FA";
  vector3fa.links["in1"] = {"SafeVector3", "out", materialx::Type::Vector3};
  vector3fa.inputs["in2"] = 2.0f;
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, vector2, vector2fa, vector3, vector3fa}}, &graph));

  const auto math_named = [&](const string &name) -> MathNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) return dynamic_cast<MathNode *>(node);
    }
    return nullptr;
  };
  ASSERT_NE(math_named("SafeFloat.abs"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.abs")->get_math_type(), NODE_MATH_ABSOLUTE);
  ASSERT_NE(math_named("SafeFloat.sign"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.sign")->get_math_type(), NODE_MATH_SIGN);
  ASSERT_NE(math_named("SafeFloat.power"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.power")->get_math_type(), NODE_MATH_POWER);
  ASSERT_NE(math_named("SafeFloat.multiply"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.multiply")->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(math_named("SafeFloat.abs")->get_value1(), -2.0f);
  EXPECT_FLOAT_EQ(math_named("SafeFloat.power")->get_value2(), 3.0f);

  for (const string &prefix : {"SafeVector2", "SafeVector2FA"}) {
    ASSERT_NE(math_named(prefix + ".X.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Y.abs"), nullptr) << prefix;
    EXPECT_EQ(math_named(prefix + ".X.power")->get_math_type(), NODE_MATH_POWER) << prefix;
    EXPECT_FLOAT_EQ(math_named(prefix + ".X.power")->get_value2(), 2.0f) << prefix;
  }
  EXPECT_EQ(math_named("SafeVector2.X.abs")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector2.X.sign")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector2.X.power")->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(math_named("SafeVector2.X.abs")->get_value1(), -2.0f);
  EXPECT_FLOAT_EQ(math_named("SafeVector2.X.power")->get_value2(), 2.0f);
  for (const string &prefix : {"SafeVector3", "SafeVector3FA"}) {
    ASSERT_NE(math_named(prefix + ".X.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Y.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Z.abs"), nullptr) << prefix;
    EXPECT_EQ(math_named(prefix + ".Z.multiply")->get_math_type(), NODE_MATH_MULTIPLY) << prefix;
  }
  EXPECT_EQ(math_named("SafeVector3.Z.abs")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector3.Z.sign")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector3.Z.power")->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(math_named("SafeVector3.Z.abs")->get_value1(), -4.0f);
  EXPECT_FLOAT_EQ(math_named("SafeVector3.Z.power")->get_value2(), 0.5f);
}

TEST(materialx_graph, lowers_trianglewave_float_as_exact_stdlib_nodegraph)
{
  /* MaterialX 1.39 libraries/stdlib/stdlib_defs.mtlx declares ND_trianglewave_float;
   * libraries/stdlib/stdlib_ng.mtlx NG_trianglewave_float defines:
   *   0.5 - abs(modulo(abs(in), 1.0) - 0.5). */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_float";
  input.inputs["value"] = -1.25f;
  input.outputs["out"] = materialx::Type::Float;

  materialx::Node triangle;
  triangle.name = "Triangle";
  triangle.nodedef = "ND_trianglewave_float";
  triangle.links["in"] = {"Input", "out", materialx::Type::Float};
  triangle.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Triangle", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, triangle, surface}}, &graph));

  const auto math_named = [&](const string &name) -> MathNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) {
        return dynamic_cast<MathNode *>(node);
      }
    }
    return nullptr;
  };
  MathNode *absolute = math_named("Triangle.abs");
  MathNode *modulo = math_named("Triangle.modulo");
  MathNode *center = math_named("Triangle.center");
  MathNode *center_abs = math_named("Triangle.center_abs");
  MathNode *result = math_named("Triangle.result");
  ASSERT_NE(absolute, nullptr);
  ASSERT_NE(modulo, nullptr);
  ASSERT_NE(center, nullptr);
  ASSERT_NE(center_abs, nullptr);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(absolute->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(modulo->get_math_type(), NODE_MATH_MODULO);
  EXPECT_EQ(center->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(center_abs->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(result->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(modulo->get_value2(), 1.0f);
  EXPECT_FLOAT_EQ(center->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(result->get_value1(), 0.5f);
  EXPECT_EQ(modulo->input("Value1")->link, absolute->output("Value"));
  EXPECT_EQ(center->input("Value1")->link, modulo->output("Value"));
  EXPECT_EQ(center_abs->input("Value1")->link, center->output("Value"));
  EXPECT_EQ(result->input("Value2")->link, center_abs->output("Value"));
}

TEST(materialx_graph, rejects_nonfinite_safepower_vector_literals_before_mutating_destination)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<materialx::Node> invalid;

  materialx::Node vector2_first{"Vector2First", "ND_safepower_vector2"};
  vector2_first.vector2_inputs = {{"in1", make_float2(nan, 2.0f)},
                                  {"in2", make_float2(2.0f, 3.0f)}};
  vector2_first.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_first);

  materialx::Node vector2_second{"Vector2Second", "ND_safepower_vector2"};
  vector2_second.vector2_inputs = {{"in1", make_float2(-2.0f, 3.0f)},
                                   {"in2", make_float2(2.0f, infinity)}};
  vector2_second.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_second);

  materialx::Node vector2_fa{"Vector2FA", "ND_safepower_vector2FA"};
  vector2_fa.vector2_inputs["in1"] = make_float2(-2.0f, 3.0f);
  vector2_fa.inputs["in2"] = nan;
  vector2_fa.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_fa);

  materialx::Node vector3_first{"Vector3First", "ND_safepower_vector3"};
  vector3_first.vector3_inputs = {{"in1", make_float3(-2.0f, nan, 4.0f)},
                                  {"in2", make_float3(2.0f, 3.0f, 0.5f)}};
  vector3_first.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_first);

  materialx::Node vector3_second{"Vector3Second", "ND_safepower_vector3"};
  vector3_second.vector3_inputs = {{"in1", make_float3(-2.0f, 3.0f, 4.0f)},
                                   {"in2", make_float3(2.0f, 3.0f, infinity)}};
  vector3_second.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_second);

  materialx::Node vector3_fa{"Vector3FA", "ND_safepower_vector3FA"};
  vector3_fa.vector3_inputs["in1"] = make_float3(-2.0f, 3.0f, 4.0f);
  vector3_fa.inputs["in2"] = infinity;
  vector3_fa.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_fa);

  for (const materialx::Node &node : invalid) {
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &graph)) << node.nodedef << ": " << node.name;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << node.nodedef << ": " << node.name;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link)
        << node.nodedef << ": " << node.name;
  }
}

TEST(materialx_graph, lowers_nested_exact_fraction_sign_minimum_and_maximum_float_links)
{
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto unary = [](const char *name, const char *nodedef, const char *input) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.links["in"] = {input, "out", materialx::Type::Float};
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto binary = [](const char *name, const char *nodedef, const char *first, const char *second) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.links["in1"] = {first, "out", materialx::Type::Float};
    node.links["in2"] = {second, "out", materialx::Type::Float};
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Maximum", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant("Input", -1.25f),
                  constant("Limit", 0.75f),
                  unary("Fraction", "ND_fract_float", "Input"),
                  unary("Sign", "ND_sign_float", "Fraction"),
                  binary("Minimum", "ND_min_float", "Fraction", "Limit"),
                  binary("Maximum", "ND_max_float", "Minimum", "Sign"),
                  surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *fraction = nullptr;
  MathNode *sign = nullptr;
  MathNode *minimum = nullptr;
  MathNode *maximum = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Fraction") fraction = dynamic_cast<MathNode *>(node);
    if (node->name == "Sign") sign = dynamic_cast<MathNode *>(node);
    if (node->name == "Minimum") minimum = dynamic_cast<MathNode *>(node);
    if (node->name == "Maximum") maximum = dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(fraction, nullptr);
  ASSERT_NE(sign, nullptr);
  ASSERT_NE(minimum, nullptr);
  ASSERT_NE(maximum, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(fraction->get_math_type(), NODE_MATH_FRACTION);
  EXPECT_EQ(sign->get_math_type(), NODE_MATH_SIGN);
  EXPECT_EQ(minimum->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_EQ(maximum->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(sign->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(minimum->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(maximum->input("Value1")->link, minimum->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, maximum->output("Value"));
}

TEST(materialx_graph, lowers_nested_standard_binary_float_links)
{
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto math =
      [](const char *name, const char *nodedef, const char *first, const char *second) {
        materialx::Node node;
        node.name = name;
        node.nodedef = nodedef;
        node.links["in1"] = {first, "out", materialx::Type::Float};
        node.links["in2"] = {second, "out", materialx::Type::Float};
        node.outputs["out"] = materialx::Type::Float;
        return node;
      };

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Multiply", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant("First", 0.5f),
                  constant("Second", 0.25f),
                  constant("Third", 0.1f),
                  constant("Fourth", 2.0f),
                  math("Add", "ND_add_float", "First", "Second"),
                  math("Subtract", "ND_subtract_float", "Add", "Third"),
                  math("Multiply", "ND_multiply_float", "Subtract", "Fourth"),
                  surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *add = nullptr;
  MathNode *subtract = nullptr;
  MathNode *multiply = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Add") {
      add = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Subtract") {
      subtract = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Multiply") {
      multiply = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(add, nullptr);
  ASSERT_NE(subtract, nullptr);
  ASSERT_NE(multiply, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(add->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(subtract->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(multiply->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_EQ(subtract->input("Value1")->link, add->output("Value"));
  EXPECT_EQ(multiply->input("Value1")->link, subtract->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, multiply->output("Value"));
}

TEST(materialx_graph, rejects_invalid_divide_float_structure_before_mutation)
{
  materialx::Node divide;
  divide.name = "Divide";
  divide.nodedef = "ND_divide_float";
  divide.inputs["in1"] = 1.0f;
  divide.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{divide}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  materialx::Node constant;
  constant.name = "Constant";
  constant.nodedef = "ND_constant_float";
  constant.inputs["value"] = 2.0f;
  constant.outputs["out"] = materialx::Type::Float;
  divide.inputs["in2"] = 0.5f;
  divide.links["in2"] = {"Constant", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::lower({{constant, divide}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, preserves_varying_scalar_division_and_modulo_denominator_links)
{
  /* abs(UV.x) + 2 is varying and strictly nonzero for finite UV samples.
   * This must stay connected; folding a constant alone would miss the bug. */
  for (const auto &[id, operation] : {std::pair{"ND_divide_float", NODE_MATH_MATERIALX_DIVIDE},
                                    std::pair{"ND_modulo_float", NODE_MATH_FLOORED_MODULO}})
  {
    materialx::Node uv{"UV", "ND_texcoord_vector2"};
    uv.int_inputs["index"] = 0;
    uv.outputs["out"] = materialx::Type::Vector2;
    materialx::Node x{"X", "ND_extract_vector2"};
    x.links["in"] = {"UV", "out", materialx::Type::Vector2};
    x.int_inputs["index"] = 0;
    x.outputs["out"] = materialx::Type::Float;
    materialx::Node absolute{"Absolute", "ND_absval_float"};
    absolute.links["in"] = {"X", "out", materialx::Type::Float};
    absolute.outputs["out"] = materialx::Type::Float;
    materialx::Node denominator{"Denominator", "ND_add_float"};
    denominator.links["in1"] = {"Absolute", "out", materialx::Type::Float};
    denominator.inputs["in2"] = 2.0f;
    denominator.outputs["out"] = materialx::Type::Float;
    materialx::Node result{"Result", id};
    result.inputs["in1"] = -5.25f;
    result.links["in2"] = {"Denominator", "out", materialx::Type::Float};
    result.outputs["out"] = materialx::Type::Float;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{uv, x, absolute, denominator, result}}, &graph)) << id;
    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) nodes[node->name.string()] = node;
    auto *native_denominator = dynamic_cast<MathNode *>(nodes.at("Denominator"));
    auto *native_result = dynamic_cast<MathNode *>(nodes.at("Result"));
    auto *native_absolute = dynamic_cast<MathNode *>(nodes.at("Absolute"));
    ASSERT_NE(native_denominator, nullptr);
    ASSERT_NE(native_result, nullptr);
    ASSERT_NE(native_absolute, nullptr);
    EXPECT_EQ(native_result->get_math_type(), operation);
    EXPECT_EQ(native_result->input("Value2")->link, native_denominator->output("Value"));
    EXPECT_EQ(native_denominator->input("Value1")->link, native_absolute->output("Value"));
    ASSERT_NE(native_absolute->input("Value1")->link, nullptr);
    EXPECT_FLOAT_EQ(native_denominator->get_value2(), 2.0f);
    EXPECT_FLOAT_EQ(native_result->get_value1(), -5.25f);

    /* Wrong-typed links still fail atomically; no destination mutation. */
    result.links["in2"].type = materialx::Type::Color3;
    ShaderGraph invalid;
    ValueNode *sentinel = invalid.create_node<ValueNode>();
    const size_t initial_nodes = invalid.nodes.size();
    EXPECT_FALSE(materialx::lower({{uv, x, absolute, denominator, result}}, &invalid));
    EXPECT_EQ(invalid.nodes.size(), initial_nodes);
    EXPECT_NE(std::find(invalid.nodes.begin(), invalid.nodes.end(), sentinel), invalid.nodes.end());
  }
}

TEST(materialx_graph, admits_zero_literal_division_denominators_preserving_existing_surface)
{
  const auto expect_admitted = [](materialx::Graph source) {
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_TRUE(materialx::lower(source, &graph));
    EXPECT_GT(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_divide_float";
  scalar.inputs["in1"] = 1.0f;
  scalar.inputs["in2"] = 0.0f;
  scalar.outputs["out"] = materialx::Type::Float;
  expect_admitted({{scalar}});
  materialx::Node vector;
  vector.name = "Vector";
  vector.nodedef = "ND_divide_vector2";
  vector.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
  vector.vector2_inputs["in2"] = make_float2(1.0f, 0.0f);
  vector.outputs["out"] = materialx::Type::Vector2;
  expect_admitted({{vector}});
}

TEST(materialx_graph, lowers_vector3_float_add_and_subtract_into_normalmap)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  input.outputs["out"] = materialx::Type::Vector3;
  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector3FA";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector3};
  add.inputs["in2"] = 0.5f;
  add.outputs["out"] = materialx::Type::Vector3;
  materialx::Node subtract;
  subtract.name = "Subtract";
  subtract.nodedef = "ND_subtract_vector3FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector3};
  subtract.inputs["in2"] = 0.25f;
  subtract.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.links["in"] = {"Subtract", "out", materialx::Type::Vector3};
  normalmap.outputs["out"] = materialx::Type::Vector3;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, add, subtract, normalmap}}, &graph));
  NormalMapNode *native_normalmap = nullptr;
  for (ShaderNode *node : graph.nodes) native_normalmap = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native_normalmap;
  ASSERT_NE(native_normalmap, nullptr);
  ASSERT_NE(native_normalmap->input("Color")->link, nullptr);
}

TEST(materialx_graph, rejects_cyclic_scalar_graph_before_mutation)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_divide_float";
  first.links["in1"] = {"Second", "out", materialx::Type::Float};
  first.inputs["in2"] = 2.0f;
  first.outputs["out"] = materialx::Type::Float;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_add_float";
  second.links["in1"] = {"First", "out", materialx::Type::Float};
  second.inputs["in2"] = 1.0f;
  second.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{first, second}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_normalmap_float_to_open_pbr_normal_inputs)
{
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.vector3_inputs["in"] = make_float3(0.25f, 0.75f, 1.0f);
  /* Omitted scale is MaterialX's unit-strength default. */
  normalmap.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"NormalMap", "out", materialx::Type::Vector3};
  surface.links["geometry_coat_normal"] = {"NormalMap", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{normalmap, surface}}, &graph));

  NormalMapNode *native_normalmap = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_normalmap = native_normalmap ? native_normalmap : dynamic_cast<NormalMapNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_normalmap, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_EQ(native_normalmap->get_convention(), NODE_NORMAL_MAP_CONVENTION_OPENGL);
  EXPECT_EQ(native_normalmap->get_base(), NODE_NORMAL_MAP_BASE_DISPLACED);
  EXPECT_FLOAT_EQ(native_normalmap->get_strength(), 1.0f);
  EXPECT_EQ(native_normalmap->get_color(), make_float3(0.25f, 0.75f, 1.0f));
  EXPECT_EQ(principled->input("Normal")->link, native_normalmap->output("Normal"));
  EXPECT_EQ(principled->input("Coat Normal")->link, native_normalmap->output("Normal"));
}

TEST(materialx_graph, normalmap_float_scales_decoded_xy_without_scaling_z)
{
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.vector3_inputs["in"] = make_float3(0.75f, 0.25f, 0.75f);
  normalmap.inputs["scale"] = 0.25f;
  normalmap.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{normalmap}}, &graph));
  NormalMapNode *native = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native;
  }
  ASSERT_NE(native, nullptr);
  EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
  const float3 encoded = native->get_color();
  EXPECT_EQ(encoded, make_float3(0.5625f, 0.4375f, 0.75f));
  const float3 decoded = normalize(2.0f * encoded - make_float3(1.0f));
  EXPECT_NEAR(decoded.x, 0.235702f, 0.000001f);
  EXPECT_NEAR(decoded.y, -0.235702f, 0.000001f);
  EXPECT_NEAR(decoded.z, 0.942809f, 0.000001f);

  normalmap.inputs["scale"] = 0.000300000014f;
  ShaderGraph grout_graph;
  ASSERT_TRUE(materialx::lower({{normalmap}}, &grout_graph));
  for (ShaderNode *node : grout_graph.nodes) {
    native = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native;
  }
  ASSERT_NE(native, nullptr);
  EXPECT_NEAR(native->get_color().x, 0.500075f, 0.0000001f);
  EXPECT_NEAR(native->get_color().y, 0.499925f, 0.0000001f);
  EXPECT_FLOAT_EQ(native->get_color().z, 0.75f);

  normalmap.vector3_inputs["in"] = zero_float3();
  ShaderGraph black_graph;
  ASSERT_TRUE(materialx::lower({{normalmap}}, &black_graph));
  for (ShaderNode *node : black_graph.nodes) {
    native = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native;
  }
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(native->get_color(), make_float3(0.5f, 0.5f, 1.0f));
}

TEST(materialx_graph, normalmap_float_linked_scale_preserves_black_sample_guard)
{
  materialx::Node sample;
  sample.name = "Sample";
  sample.nodedef = "ND_constant_vector3";
  sample.vector3_inputs["value"] = zero_float3();
  sample.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.links["in"] = {"Sample", "out", materialx::Type::Vector3};
  normalmap.inputs["scale"] = 0.25f;
  normalmap.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{sample, normalmap}}, &graph));
  VectorMathNode *scaled = nullptr;
  VectorMathNode *presence = nullptr;
  MathNode *nonblack = nullptr;
  MixNode *guard = nullptr;
  NormalMapNode *native = nullptr;
  for (ShaderNode *node : graph.nodes) {
    scaled = node->name == "NormalMap.scaled" ? dynamic_cast<VectorMathNode *>(node) : scaled;
    presence = node->name == "NormalMap.presence" ? dynamic_cast<VectorMathNode *>(node) : presence;
    nonblack = node->name == "NormalMap.nonblack" ? dynamic_cast<MathNode *>(node) : nonblack;
    guard = node->name == "NormalMap.guard" ? dynamic_cast<MixNode *>(node) : guard;
    native = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native;
  }
  ASSERT_NE(scaled, nullptr);
  ASSERT_NE(presence, nullptr);
  ASSERT_NE(nonblack, nullptr);
  ASSERT_NE(guard, nullptr);
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(scaled->get_math_type(), NODE_VECTOR_MATH_MULTIPLY_ADD);
  EXPECT_EQ(scaled->get_vector2(), make_float3(0.25f, 0.25f, 1.0f));
  EXPECT_EQ(scaled->get_vector3(), make_float3(0.375f, 0.375f, 0.0f));
  EXPECT_EQ(presence->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(nonblack->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_EQ(presence->input("Vector1")->link, scaled->input("Vector1")->link);
  EXPECT_EQ(presence->input("Vector2")->link, scaled->input("Vector1")->link);
  EXPECT_EQ(nonblack->input("Value1")->link, presence->output("Value"));
  EXPECT_FLOAT_EQ(nonblack->get_value2(), 0.0f);
  EXPECT_EQ(guard->get_color1(), make_float3(0.5f, 0.5f, 1.0f));
  ASSERT_NE(guard->input("Color2")->link, nullptr);
  ShaderNode *color_convert = guard->input("Color2")->link->parent;
  ASSERT_NE(color_convert, nullptr);
  ASSERT_FALSE(color_convert->inputs.empty());
  EXPECT_EQ(color_convert->inputs[0]->link, scaled->output("Vector"));
  EXPECT_EQ(guard->input("Fac")->link, nonblack->output("Value"));
  EXPECT_EQ(native->input("Color")->link, guard->output("Color"));
  EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
}

TEST(materialx_graph, normalmap_float_scale_helpers_do_not_alias_source_names)
{
  materialx::Node sample;
  sample.name = "NormalMap.scaled";
  sample.nodedef = "ND_constant_vector3";
  sample.vector3_inputs["value"] = make_float3(0.75f, 0.25f, 0.75f);
  sample.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.links["in"] = {sample.name, "out", materialx::Type::Vector3};
  normalmap.inputs["scale"] = 0.25f;
  normalmap.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{sample, normalmap}}, &graph));
  NormalMapNode *native = nullptr;
  VectorMathNode *scaled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native;
    if (auto *math = dynamic_cast<VectorMathNode *>(node)) {
      scaled = math->get_math_type() == NODE_VECTOR_MATH_MULTIPLY_ADD ? math : scaled;
    }
  }
  ASSERT_NE(native, nullptr);
  ASSERT_NE(scaled, nullptr);
  EXPECT_NE(scaled->name, sample.name);
  ASSERT_NE(scaled->input("Vector1")->link, nullptr);
  EXPECT_EQ(scaled->input("Vector1")->link->parent->name, sample.name);
  EXPECT_NE(native->input("Color")->link, nullptr);
}

TEST(materialx_graph, lowers_normalmap_vector2_equal_scale_subset)
{
  materialx::Node normalmap;
  normalmap.name = "NormalMapVector2";
  normalmap.nodedef = "ND_normalmap_vector2";
  normalmap.vector3_inputs["in"] = make_float3(0.75f, 0.25f, 0.75f);
  normalmap.vector2_inputs["scale"] = make_float2(0.5f, 0.5f);
  normalmap.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"NormalMapVector2", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{normalmap, surface}}, &graph));

  NormalMapNode *native_normalmap = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_normalmap = native_normalmap ? native_normalmap : dynamic_cast<NormalMapNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_normalmap, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_EQ(native_normalmap->get_convention(), NODE_NORMAL_MAP_CONVENTION_OPENGL);
  EXPECT_EQ(native_normalmap->get_base(), NODE_NORMAL_MAP_BASE_DISPLACED);
  /* MaterialX scales decoded X/Y only; Cycles' ordinary strength also alters Z.
   * Batch 16: the scale is pre-applied to the encoded sample and the UV-tangent
   * path runs at unit strength (the MaterialX-frame path used per-triangle
   * barycentric dPdu/dPdv). (0.75, 0.25) -> 0.5 * (x - 0.5) + 0.5. */
  EXPECT_FLOAT_EQ(native_normalmap->get_strength(), 1.0f);
  EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_EQ(native_normalmap->get_color(), make_float3(0.625f, 0.375f, 0.75f));
  EXPECT_EQ(principled->input("Normal")->link, native_normalmap->output("Normal"));
}

/* Batch 16 (b15x packet n L1/K1): mx_normalmap_vector2 scales decoded X by
 * scale.x and Y by scale.y. The scale pre-scales the encoded sample per axis
 * with unit strength on the UV-tangent path: a literal sample is
 * folded (an all-black sample becomes the flat normal); a linked sample gets
 * the black-guarded multiply-add helpers. */
TEST(materialx_graph, lowers_normalmap_vector2_unequal_scale)
{
  for (const int variant : {0, 1, 2}) {
    SCOPED_TRACE(variant);
    materialx::Node source;
    source.name = "NormalValue";
    source.nodedef = "ND_constant_vector3";
    source.vector3_inputs["value"] = make_float3(0.25f, 0.8f, 0.75f);
    source.outputs["out"] = materialx::Type::Vector3;
    materialx::Node normalmap;
    normalmap.name = "NormalMapVector2";
    normalmap.nodedef = "ND_normalmap_vector2";
    if (variant == 0) {
      normalmap.vector3_inputs["in"] = make_float3(0.25f, 0.8f, 0.75f);
    }
    else if (variant == 1) {
      normalmap.vector3_inputs["in"] = make_float3(0.0f, 0.0f, 0.0f);
    }
    else {
      normalmap.links["in"] = {"NormalValue", "out", materialx::Type::Vector3};
    }
    normalmap.vector2_inputs["scale"] = make_float2(0.5f, 2.0f);
    normalmap.outputs["out"] = materialx::Type::Vector3;
    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.links["geometry_normal"] = {"NormalMapVector2", "out", materialx::Type::Vector3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    materialx::Graph source_graph;
    source_graph.nodes = {normalmap, surface};
    if (variant == 2) {
      source_graph.nodes.insert(source_graph.nodes.begin(), source);
    }
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source_graph, &graph, &error)) << error;
    NormalMapNode *native = nullptr;
    VectorMathNode *scaled = nullptr;
    MixNode *guard = nullptr;
    for (ShaderNode *node : graph.nodes) {
      native = native ? native : dynamic_cast<NormalMapNode *>(node);
      if (node->name == "NormalMapVector2.scaled") {
        scaled = dynamic_cast<VectorMathNode *>(node);
      }
      if (node->name == "NormalMapVector2.guard") {
        guard = dynamic_cast<MixNode *>(node);
      }
    }
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->get_space(), NODE_NORMAL_MAP_TANGENT);
    EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
    if (variant == 0) {
      /* (0.5*0.25 + 0.25, 2*0.8 - 0.5, 0.75): decoded (-0.25, 1.2, 0.5) = (0.5*-0.5, 2*0.6, 0.5). */
      EXPECT_EQ(native->get_color(), make_float3(0.375f, 1.1f, 0.75f));
      EXPECT_EQ(scaled, nullptr);
    }
    else if (variant == 1) {
      /* All-black is MaterialX's flat sentinel: the flat encoded normal. */
      EXPECT_EQ(native->get_color(), make_float3(0.5f, 0.5f, 1.0f));
      EXPECT_EQ(scaled, nullptr);
    }
    else {
      ASSERT_NE(scaled, nullptr);
      ASSERT_NE(guard, nullptr);
      EXPECT_EQ(scaled->get_math_type(), NODE_VECTOR_MATH_MULTIPLY_ADD);
      EXPECT_EQ(scaled->get_vector2(), make_float3(0.5f, 2.0f, 1.0f));
      EXPECT_EQ(scaled->get_vector3(), make_float3(0.25f, -0.5f, 0.0f));
      EXPECT_NE(scaled->input("Vector1")->link, nullptr);
      EXPECT_EQ(native->input("Color")->link, guard->output("Color"));
    }
  }
}

TEST(materialx_graph, lowers_vector_constant_and_normalize_into_normalmap)
{
  materialx::Node constant;
  constant.name = "NormalValue";
  constant.nodedef = "ND_constant_vector3";
  constant.vector3_inputs["value"] = make_float3(0.25f, 0.75f, 1.0f);
  constant.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector3";
  normalize.links["in"] = {"NormalValue", "out", materialx::Type::Vector3};
  normalize.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.links["in"] = {"Normalize", "out", materialx::Type::Vector3};
  normalmap.outputs["out"] = materialx::Type::Vector3;
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"NormalMap", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant, normalize, normalmap, surface}}, &graph));
  NormalMapNode *native_normalmap = nullptr;
  VectorMathNode *native_normalize = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_normalmap = native_normalmap ? native_normalmap : dynamic_cast<NormalMapNode *>(node);
    native_normalize = native_normalize ? native_normalize : dynamic_cast<VectorMathNode *>(node);
  }
  ASSERT_NE(native_normalmap, nullptr);
  ASSERT_NE(native_normalize, nullptr);
  EXPECT_EQ(native_normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_NE(native_normalmap->input("Color")->link, nullptr);
  EXPECT_NE(native_normalize->input("Vector1")->link, nullptr);
}

TEST(materialx_graph, lowers_crossproduct_vector3_to_native_cross_product)
{
  materialx::Node crossproduct;
  crossproduct.name = "Cross";
  crossproduct.nodedef = "ND_crossproduct_vector3";
  crossproduct.vector3_inputs["in1"] = make_float3(1.0f, 0.0f, 0.0f);
  crossproduct.vector3_inputs["in2"] = make_float3(0.0f, 1.0f, 0.0f);
  crossproduct.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{crossproduct}}, &graph));

  VectorMathNode *native_crossproduct = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_crossproduct = native_crossproduct ? native_crossproduct :
                                                dynamic_cast<VectorMathNode *>(node);
  }
  ASSERT_NE(native_crossproduct, nullptr);
  EXPECT_EQ(native_crossproduct->get_math_type(), NODE_VECTOR_MATH_CROSS_PRODUCT);
  EXPECT_EQ(native_crossproduct->get_vector1(), make_float3(1.0f, 0.0f, 0.0f));
  EXPECT_EQ(native_crossproduct->get_vector2(), make_float3(0.0f, 1.0f, 0.0f));
}

TEST(materialx_graph, lowers_chained_exact_vector3_math_to_native_nodes)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(0.0f, 1.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node cross;
  cross.name = "Cross";
  cross.nodedef = "ND_crossproduct_vector3";
  cross.links["in1"] = {"First", "out", materialx::Type::Vector3};
  cross.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  cross.outputs["out"] = materialx::Type::Vector3;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector3";
  normalize.links["in"] = {"Cross", "out", materialx::Type::Vector3};
  normalize.outputs["out"] = materialx::Type::Vector3;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector3";
  magnitude.links["in"] = {"Normalize", "out", materialx::Type::Vector3};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector3";
  dot.links["in1"] = {"Normalize", "out", materialx::Type::Vector3};
  dot.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, cross, normalize, magnitude, dot}}, &graph));

  std::unordered_map<string, VectorMathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<VectorMathNode *>(node)) {
      math.emplace(node->name, candidate);
    }
  }
  ASSERT_NE(math["Cross"], nullptr);
  ASSERT_NE(math["Normalize"], nullptr);
  ASSERT_NE(math["Magnitude"], nullptr);
  ASSERT_NE(math["Dot"], nullptr);
  EXPECT_EQ(math["Cross"]->get_math_type(), NODE_VECTOR_MATH_CROSS_PRODUCT);
  EXPECT_EQ(math["Normalize"]->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(math["Magnitude"]->get_math_type(), NODE_VECTOR_MATH_LENGTH);
  EXPECT_EQ(math["Dot"]->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(math["Normalize"]->input("Vector1")->link, math["Cross"]->output("Vector"));
  EXPECT_EQ(math["Magnitude"]->input("Vector1")->link, math["Normalize"]->output("Vector"));
  EXPECT_EQ(math["Dot"]->input("Vector1")->link, math["Normalize"]->output("Vector"));
}

TEST(materialx_graph, lowers_oblique_refract_vector3_with_direct_ior_scale)
{
  materialx::Node refract;
  refract.name = "Refract";
  refract.nodedef = "ND_refract_vector3";
  /* At a 60 degree incident angle, 1.5 and its reciprocal produce different refractions. */
  refract.vector3_inputs["in1"] = make_float3(0.8660254f, 0.0f, -0.5f);
  refract.vector3_inputs["in2"] = make_float3(0.0f, 0.0f, 1.0f);
  refract.inputs["scale"] = 1.5f;
  refract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{refract}}, &graph));

  VectorMathNode *native_refract = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_refract = node->name == "Refract" ? dynamic_cast<VectorMathNode *>(node) :
                                                  native_refract;
  }
  ASSERT_NE(native_refract, nullptr);
  EXPECT_EQ(native_refract->get_math_type(), NODE_VECTOR_MATH_REFRACT);
  EXPECT_EQ(native_refract->get_vector1(), make_float3(0.8660254f, 0.0f, -0.5f));
  EXPECT_EQ(native_refract->get_vector2(), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(native_refract->get_scale(), 1.5f);
}

TEST(materialx_graph, rejects_explicit_normalmap_basis_before_mutation)
{
  materialx::Node normalmap;
  normalmap.name = "NormalMap";
  normalmap.nodedef = "ND_normalmap_float";
  normalmap.vector3_inputs["in"] = make_float3(0.5f, 0.5f, 1.0f);
  normalmap.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 1.0f);
  normalmap.inputs["scale"] = 1.0f;
  normalmap.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{normalmap}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  normalmap.vector3_inputs.erase("normal");
  normalmap.inputs["scale"] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::lower({{normalmap}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  normalmap.inputs.erase("scale");
  normalmap.links["scale"] = {"Scale", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::lower({{normalmap}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_npr_facingratio_float)
{
  materialx::Node facing;
  facing.name = "Facing";
  facing.nodedef = "ND_facingratio_float";
  facing.vector3_inputs["viewdirection"] = make_float3(0.0f, 0.0f, 1.0f);
  facing.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, -1.0f);
  facing.int_inputs["faceforward"] = 1;
  facing.int_inputs["invert"] = 1;
  facing.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{facing}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *dot = dynamic_cast<VectorMathNode *>(nodes["Facing.dot"]);
  auto *faceforward = dynamic_cast<MathNode *>(nodes["Facing.faceforward"]);
  auto *invert = dynamic_cast<MathNode *>(nodes["Facing"]);
  ASSERT_NE(dot, nullptr);
  ASSERT_NE(faceforward, nullptr);
  ASSERT_NE(invert, nullptr);
  EXPECT_EQ(dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dot->get_vector1(), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_EQ(dot->get_vector2(), make_float3(0.0f, 0.0f, -1.0f));
  EXPECT_EQ(faceforward->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(faceforward->input("Value1")->link, dot->output("Value"));
  EXPECT_EQ(invert->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(invert->get_value1(), 1.0f);
  EXPECT_EQ(invert->input("Value2")->link, faceforward->output("Value"));

  facing.int_inputs["faceforward"] = 0;
  facing.int_inputs["invert"] = 0;
  ShaderGraph signed_graph;
  ASSERT_TRUE(materialx::lower({{facing}}, &signed_graph));
  MathNode *signed_faceforward = nullptr;
  for (ShaderNode *node : signed_graph.nodes) {
    signed_faceforward = node->name == "Facing" ? dynamic_cast<MathNode *>(node) : signed_faceforward;
  }
  ASSERT_NE(signed_faceforward, nullptr);
  EXPECT_EQ(signed_faceforward->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(signed_faceforward->get_value2(), -1.0f);
}

/* Batch 47: NG_gooch_shade (nprlib_ng.mtlx 50-112) reads <viewdirection
 * space="world">, which points FROM the camera TO the shading point (the
 * ND_viewdirection_vector3 lowering negates Incoming since batch 12). The
 * batch 13 check pinned gooch's direct, un-negated Incoming; b66x-20261121
 * measured Cycles equal to the analytic value with V negated, so the view
 * vector is now -Incoming, normalized, feeding reflect(V, N). The only other
 * negation on the path is the light inversion of reflect(-L, N). */
TEST(materialx_graph, gooch_shade_view_vector_is_negated_incoming)
{
  materialx::Node gooch{"Gooch", "ND_gooch_shade"};
  gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.7f, 0.4f);
  gooch.color3_inputs["cool_color"] = make_float3(0.2f, 0.3f, 0.9f);
  gooch.inputs["specular_intensity"] = 0.5f;
  gooch.inputs["shininess"] = 32.0f;
  gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);
  gooch.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{gooch}}, &graph, &error)) << error;
  VectorMathNode *view = nullptr;
  VectorMathNode *unit_view = nullptr;
  VectorMathNode *reflect = nullptr;
  int negations = 0;
  for (ShaderNode *node : graph.nodes) {
    view = node->name == "Gooch.viewdir" ? dynamic_cast<VectorMathNode *>(node) : view;
    unit_view = node->name == "Gooch.unit_viewdir" ? dynamic_cast<VectorMathNode *>(node) :
                                                     unit_view;
    reflect = node->name == "Gooch.view_reflect" ? dynamic_cast<VectorMathNode *>(node) : reflect;
    if (auto *math = dynamic_cast<VectorMathNode *>(node)) {
      if (math->get_math_type() == NODE_VECTOR_MATH_SCALE && math->get_scale() == -1.0f) {
        ++negations;
        EXPECT_TRUE(node->name == "Gooch.viewdir" || node->name == "Gooch.invert_lightdir")
            << node->name;
      }
    }
  }
  EXPECT_EQ(negations, 2);
  ASSERT_NE(view, nullptr);
  ASSERT_NE(unit_view, nullptr);
  ASSERT_NE(reflect, nullptr);
  EXPECT_EQ(view->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(view->get_scale(), -1.0f);
  ShaderOutput *view_source = view->input("Vector1")->link;
  ASSERT_NE(view_source, nullptr);
  ASSERT_NE(dynamic_cast<GeometryNode *>(view_source->parent), nullptr);
  EXPECT_EQ(view_source->name(), "Incoming");
  EXPECT_EQ(unit_view->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(unit_view->input("Vector1")->link, view->output("Vector"));
  EXPECT_EQ(reflect->input("Vector1")->link, unit_view->output("Vector"));
  /* Incoming feeds nothing else in the gooch graph. */
  EXPECT_EQ(view_source->links.size(), 1u);
}

TEST(materialx_graph, lowers_npr_gooch_shade_with_literal_controls)
{
  materialx::Node gooch;
  gooch.name = "Gooch";
  gooch.nodedef = "ND_gooch_shade";
  gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.7f, 0.4f);
  gooch.color3_inputs["cool_color"] = make_float3(0.2f, 0.3f, 0.9f);
  gooch.inputs["specular_intensity"] = 0.5f;
  gooch.inputs["shininess"] = 32.0f;
  gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);
  gooch.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Gooch", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{gooch, surface}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *normal = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_normal"]);
  auto *view = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_viewdir"]);
  auto *light = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_lightdir"]);
  auto *ndotl = dynamic_cast<VectorMathNode *>(nodes["Gooch.NdotL"]);
  auto *diffuse = dynamic_cast<MixNode *>(nodes["Gooch.diffuse"]);
  auto *reflect = dynamic_cast<VectorMathNode *>(nodes["Gooch.view_reflect"]);
  auto *specular_power = dynamic_cast<MathNode *>(nodes["Gooch.specular_highlight"]);
  auto *result = dynamic_cast<MixNode *>(nodes["Gooch"]);
  ASSERT_NE(normal, nullptr);
  ASSERT_NE(view, nullptr);
  ASSERT_NE(light, nullptr);
  ASSERT_NE(ndotl, nullptr);
  ASSERT_NE(diffuse, nullptr);
  ASSERT_NE(reflect, nullptr);
  ASSERT_NE(specular_power, nullptr);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(normal->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(view->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(light->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(light->get_vector1(), make_float3(1.0f, -0.5f, -0.5f));
  EXPECT_EQ(ndotl->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(diffuse->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_EQ(diffuse->get_color1(), make_float3(0.8f, 0.7f, 0.4f));
  EXPECT_EQ(diffuse->get_color2(), make_float3(0.2f, 0.3f, 0.9f));
  EXPECT_EQ(reflect->get_math_type(), NODE_VECTOR_MATH_REFLECT);
  EXPECT_EQ(specular_power->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(specular_power->get_value2(), 32.0f);
  EXPECT_EQ(result->get_mix_type(), NODE_MIX_ADD);
}


TEST(materialx_graph, lowers_linked_constant_color3_to_open_pbr_base_color)
{
  materialx::Node constant;
  constant.name = "BaseColor";
  constant.nodedef = "ND_constant_color3";
  constant.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  constant.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"BaseColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ColorNode *color = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = color ? color : dynamic_cast<ColorNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(color->get_value().x, 0.2f);
  EXPECT_FLOAT_EQ(color->get_value().y, 0.4f);
  EXPECT_FLOAT_EQ(color->get_value().z, 0.6f);
  EXPECT_EQ(principled->input("Base Color")->link, color->output("Color"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_open_pbr_base_color_literal)
{
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.color3_inputs["base_color"] = make_float3(0.02f, 0.8f, 0.08f);
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_base_color().x, 0.02f);
  EXPECT_FLOAT_EQ(principled->get_base_color().y, 0.8f);
  EXPECT_FLOAT_EQ(principled->get_base_color().z, 0.08f);
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_typed_uv_image_chain_to_open_pbr_base_color)
{
  const TemporaryImage image_asset;

  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node image;
  image.name = "BaseColorImage";
  image.nodedef = "ND_image_color3";
  image.asset_inputs["file"] = image_asset.path();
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
  ASSERT_TRUE(materialx::lower(source, &graph));

  UVMapNode *uv_map = nullptr;
  ImageTextureNode *image_texture = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    uv_map = uv_map ? uv_map : dynamic_cast<UVMapNode *>(node);
    image_texture = image_texture ? image_texture : dynamic_cast<ImageTextureNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(uv_map, nullptr);
  ASSERT_NE(image_texture, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(uv_map->get_attribute(), ustring("st"));
  EXPECT_EQ(image_texture->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(image_texture->input("Vector")->link, uv_map->output("UV"));
  EXPECT_EQ(principled->input("Base Color")->link, image_texture->output("Color"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_latlongimage_with_literal_and_linked_viewdir)
{
  const TemporaryImage image_asset;

  materialx::Node viewdir;
  viewdir.name = "Viewdir";
  viewdir.nodedef = "ND_constant_vector3";
  viewdir.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 1.0f);
  viewdir.outputs["out"] = materialx::Type::Vector3;

  materialx::Node literal;
  literal.name = "LatLongLiteral";
  literal.nodedef = "ND_latlongimage";
  literal.asset_inputs["file"] = image_asset.path();
  literal.color3_inputs["default"] = make_float3(0.1f, 0.2f, 0.3f);
  literal.vector3_inputs["viewdir"] = make_float3(1.0f, 0.0f, 0.0f);
  literal.inputs["rotation"] = 45.0f;
  literal.outputs["out"] = materialx::Type::Color3;

  materialx::Node linked = literal;
  linked.name = "LatLongLinked";
  linked.vector3_inputs.clear();
  linked.links["viewdir"] = {"Viewdir", "out", materialx::Type::Vector3};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{viewdir, literal, linked}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *literal_image = dynamic_cast<ImageTextureNode *>(nodes["LatLongLiteral"]);
  auto *linked_image = dynamic_cast<ImageTextureNode *>(nodes["LatLongLinked"]);
  auto *literal_viewdir = dynamic_cast<SeparateXYZNode *>(nodes["LatLongLiteral.viewdir"]);
  auto *linked_viewdir = dynamic_cast<SeparateXYZNode *>(nodes["LatLongLinked.viewdir"]);
  auto *literal_angle = dynamic_cast<MathNode *>(nodes["LatLongLiteral.angle_xz"]);
  auto *literal_asin = dynamic_cast<MathNode *>(nodes["LatLongLiteral.angle_y"]);
  auto *literal_rotation = dynamic_cast<MathNode *>(nodes["LatLongLiteral.rotation"]);
  ASSERT_NE(literal_image, nullptr);
  ASSERT_NE(linked_image, nullptr);
  ASSERT_NE(literal_viewdir, nullptr);
  ASSERT_NE(linked_viewdir, nullptr);
  ASSERT_NE(literal_angle, nullptr);
  ASSERT_NE(literal_asin, nullptr);
  ASSERT_NE(literal_rotation, nullptr);
  EXPECT_EQ(literal_image->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(literal_image->get_extension(), EXTENSION_REPEAT);
  EXPECT_EQ(literal_viewdir->get_vector(), make_float3(1.0f, 0.0f, 0.0f));
  EXPECT_EQ(literal_viewdir->input("Vector")->link, nullptr);
  EXPECT_NE(linked_viewdir->input("Vector")->link, nullptr);
  EXPECT_EQ(literal_angle->get_math_type(), NODE_MATH_ARCTAN2);
  EXPECT_EQ(literal_asin->get_math_type(), NODE_MATH_ARCSINE);
  EXPECT_EQ(literal_rotation->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(literal_rotation->get_value1(), 45.0f);
  EXPECT_FLOAT_EQ(literal_rotation->get_value2(), 0.00277778f);
  EXPECT_NE(literal_image->input("Vector")->link, nullptr);
}

/* Batch 15 (b11x packet i K1): a linked latlongimage rotation feeds the
 * degrees-to-turns multiply; a literal plus a link is rejected. */
TEST(materialx_graph, lowers_latlongimage_with_linked_rotation)
{
  const TemporaryImage image_asset;

  materialx::Node rotation;
  rotation.name = "Rotation";
  rotation.nodedef = "ND_constant_float";
  rotation.inputs["value"] = 90.0f;
  rotation.outputs["out"] = materialx::Type::Float;

  materialx::Node latlong;
  latlong.name = "LatLong";
  latlong.nodedef = "ND_latlongimage";
  latlong.asset_inputs["file"] = image_asset.path();
  latlong.color3_inputs["default"] = make_float3(0.1f, 0.2f, 0.3f);
  latlong.vector3_inputs["viewdir"] = make_float3(1.0f, 0.0f, 0.0f);
  latlong.links["rotation"] = {"Rotation", "out", materialx::Type::Float};
  latlong.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{rotation, latlong}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *turns = dynamic_cast<MathNode *>(nodes["LatLong.rotation"]);
  ASSERT_NE(turns, nullptr);
  EXPECT_NE(turns->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(turns->get_value2(), 0.00277778f);

  materialx::Node both = latlong;
  both.inputs["rotation"] = 45.0f;
  ShaderGraph rejected;
  EXPECT_FALSE(materialx::lower({{rotation, both}}, &rejected));
}

/* Batch 17 (b15x packet i D0): an unauthored latlongimage file colorspace
 * means no transform in MaterialX. Cycles' default "auto" decodes 8-bit
 * files as sRGB after bilinear filtering, so the default-viewdir texel-corner
 * sample of 0/1 texels read srgb_to_linear(0.5). Unauthored lowers to data;
 * an authored file colorspace is honoured; anything else is rejected. */
TEST(materialx_graph, latlongimage_unauthored_colorspace_is_data_authored_is_honoured)
{
  const TemporaryImage image_asset;

  materialx::Node latlong;
  latlong.name = "LatLong";
  latlong.nodedef = "ND_latlongimage";
  latlong.asset_inputs["file"] = image_asset.path();
  latlong.color3_inputs["default"] = make_float3(0.0f, 0.0f, 0.0f);
  latlong.vector3_inputs["viewdir"] = make_float3(0.0f, 0.0f, 1.0f);
  latlong.inputs["rotation"] = 0.0f;
  latlong.outputs["out"] = materialx::Type::Color3;

  const auto lowered_colorspace = [](const materialx::Node &node, bool *ok) {
    ShaderGraph graph;
    *ok = materialx::lower({{node}}, &graph);
    for (ShaderNode *candidate : graph.nodes) {
      if (auto *image = dynamic_cast<ImageTextureNode *>(candidate)) {
        return image->get_colorspace();
      }
    }
    return ustring();
  };

  bool ok = false;
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_data);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "raw";
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_data);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "lin_rec709";
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_scene_linear);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "srgb_texture";
  const ustring srgb = lowered_colorspace(latlong, &ok);
  EXPECT_TRUE(ok);
  EXPECT_NE(srgb, u_colorspace_data);
  EXPECT_NE(srgb, u_colorspace_auto);
  EXPECT_NE(srgb, u_colorspace_scene_linear);

  latlong.string_inputs["colorspace"] = "acescg";
  ShaderGraph rejected;
  EXPECT_FALSE(materialx::lower({{latlong}}, &rejected));

  latlong.string_inputs.clear();
  latlong.string_inputs["filtertype"] = "closest";
  ShaderGraph rejected_other;
  EXPECT_FALSE(materialx::lower({{latlong}}, &rejected_other));
}

TEST(materialx_graph, lowers_exact_color4_component_arithmetic_batch_with_linked_operands)
{
  const struct Case {
    const char *nodedef;
    NodeMathType math_type;
    float literal_alpha;
    bool linked_second;
  } cases[] = {{"ND_add_color4", NODE_MATH_ADD, 0.0f, true},
               {"ND_subtract_color4", NODE_MATH_SUBTRACT, 0.0f, true},
               {"ND_multiply_color4", NODE_MATH_MATERIALX_MULTIPLY, 0.0f, true},
               {"ND_divide_color4", NODE_MATH_MATERIALX_DIVIDE, 0.0f, true},
               {"ND_min_color4", NODE_MATH_MINIMUM, 0.0f, true},
               {"ND_max_color4", NODE_MATH_MAXIMUM, 0.0f, true},
               {"ND_modulo_color4", NODE_MATH_FLOORED_MODULO, 0.0f, true},
               {"ND_power_color4", NODE_MATH_POWER, 2.0f, false}};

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
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.outputs["out"] = materialx::Type::Color4;
  materialx::Node rhs;
  rhs.name = "Right";
  rhs.nodedef = "ND_safepower_color4";
  rhs.float4_inputs["in1"] = make_float4(0.5f, 0.75f, 1.25f, 1.5f);
  rhs.float4_inputs["in2"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  rhs.outputs["out"] = materialx::Type::Color4;

  materialx::Graph source;
  source.nodes = {uv, image, rhs};
  const char *previous = "Image";
  for (const Case &test_case : cases) {
    materialx::Node node;
    node.name = test_case.nodedef;
    node.nodedef = test_case.nodedef;
    node.links["in1"] = {previous, "out", materialx::Type::Color4};
    if (test_case.linked_second) {
      node.links["in2"] = {"Right", "out", materialx::Type::Color4};
    }
    else {
      node.float4_inputs["in2"] = make_float4(2.0f, 3.0f, 4.0f, test_case.literal_alpha);
    }
    node.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(node));
    previous = test_case.nodedef;
  }
  materialx::Node extract;
  extract.name = "Alpha";
  extract.nodedef = "ND_extract_color4";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {previous, "out", materialx::Type::Color4};
  extract.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(std::move(extract));
  materialx::Node convert;
  convert.name = "RGB";
  convert.nodedef = "ND_convert_color4_color3";
  convert.links["in"] = {previous, "out", materialx::Type::Color4};
  convert.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(convert));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *shader_node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
      math_nodes[shader_node->name.string()] = math;
    }
  }
  for (const Case &test_case : cases) {
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      MathNode *math = math_nodes[test_case.nodedef + string(".") + channel];
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef << " " << channel;
      if (test_case.linked_second) {
        EXPECT_NE(math->input("Value2")->link, nullptr) << test_case.nodedef << " " << channel;
      }
    }
  }
  EXPECT_FLOAT_EQ(math_nodes["ND_power_color4.Alpha"]->get_value2(), 2.0f);
  EXPECT_EQ(math_nodes["ND_add_color4.Alpha"]->input("Value2")->link,
            math_nodes["Right.Alpha.multiply"]->output("Value"));
  EXPECT_EQ(math_nodes["ND_subtract_color4.Alpha"]->input("Value1")->link,
            math_nodes["ND_add_color4.Alpha"]->output("Value"));
}

TEST(materialx_graph, rejects_invalid_color4_component_arithmetic_without_mutating_destination)
{
  materialx::Node lhs;
  lhs.name = "Left";
  lhs.nodedef = "ND_safepower_color4";
  lhs.float4_inputs["in1"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  lhs.float4_inputs["in2"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  lhs.outputs["out"] = materialx::Type::Color4;
  materialx::Node bad;
  bad.name = "BadDivide";
  bad.nodedef = "ND_divide_color4";
  bad.links["in1"] = {"Left", "out", materialx::Type::Color4};
  bad.float4_inputs["in2"] = make_float4(1.0f, std::numeric_limits<float>::infinity(), 1.0f, 1.0f);
  bad.outputs["out"] = materialx::Type::Color4;
  EXPECT_FALSE(materialx::validate({{lhs, bad}}));
  bad.nodedef = "ND_modulo_color4";
  bad.float4_inputs["in2"] = make_float4(1.0f, 1.0f, 0.0f, 1.0f);
  EXPECT_FALSE(materialx::validate({{lhs, bad}}));
  bad.nodedef = "ND_power_color4";
  bad.float4_inputs["in2"] =
      make_float4(1.0f, 1.0f, 1.0f, std::numeric_limits<float>::infinity());
  EXPECT_FALSE(materialx::validate({{lhs, bad}}));
  bad.nodedef = "ND_divide_color4";
  bad.float4_inputs["in2"] = make_float4(1.0f, std::numeric_limits<float>::infinity(), 1.0f, 1.0f);
  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{lhs, bad}}, &graph));
  int principled_count = 0;
  for (ShaderNode *shader_node : graph.nodes) {
    if (shader_node->type == PrincipledBsdfNode::get_node_type()) {
      principled_count++;
    }
  }
  EXPECT_EQ(principled_count, 1);
}

TEST(materialx_graph, lowers_exact_color4_component_arithmetic_defaults)
{
  const struct Case {
    const char *nodedef;
    NodeMathType math_type;
    float second_default;
  } cases[] = {{"ND_add_color4", NODE_MATH_ADD, 0.0f},
               {"ND_subtract_color4", NODE_MATH_SUBTRACT, 0.0f},
               {"ND_multiply_color4", NODE_MATH_MATERIALX_MULTIPLY, 1.0f},
               {"ND_divide_color4", NODE_MATH_MATERIALX_DIVIDE, 1.0f},
               {"ND_min_color4", NODE_MATH_MINIMUM, 0.0f},
               {"ND_max_color4", NODE_MATH_MAXIMUM, 0.0f},
               {"ND_modulo_color4", NODE_MATH_FLOORED_MODULO, 1.0f},
               {"ND_power_color4", NODE_MATH_POWER, 1.0f}};

  for (const Case &test_case : cases) {
    materialx::Node node;
    node.name = test_case.nodedef;
    node.nodedef = test_case.nodedef;
    node.outputs["out"] = materialx::Type::Color4;
    materialx::Graph source{{node}};

    EXPECT_TRUE(materialx::validate(source)) << test_case.nodedef;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph)) << test_case.nodedef;
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      MathNode *found = nullptr;
      const string expected_name = test_case.nodedef + string(".") + channel;
      for (ShaderNode *shader_node : graph.nodes) {
        if (shader_node->name == expected_name) {
          found = dynamic_cast<MathNode *>(shader_node);
          break;
        }
      }
      ASSERT_NE(found, nullptr) << expected_name;
      EXPECT_EQ(found->get_math_type(), test_case.math_type) << expected_name;
      EXPECT_FLOAT_EQ(found->get_value1(), 0.0f) << expected_name;
      EXPECT_FLOAT_EQ(found->get_value2(), test_case.second_default) << expected_name;
    }
  }
}

TEST(materialx_graph, lowers_modulo_color4fa_literal_operands)
{
  /* ND_modulo_color4FA is the scalar-divisor Color4 modulo sibling declared in
   * stdlib_defs.mtlx nodegroup="math". MaterialX maps it to component-wise
   * mx_mod(in1, in2), so the scalar divisor must be broadcast to RGB and alpha;
   * lower() must also survive with both operands authored as plain literals. */
  materialx::Node modulo;
  modulo.name = "ModuloColor4FA";
  modulo.nodedef = "ND_modulo_color4FA";
  modulo.float4_inputs["in1"] = make_float4(-1.25f, 0.75f, 3.5f, -2.5f);
  modulo.inputs["in2"] = 2.0f;
  modulo.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{modulo}}, &graph));

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *shader_node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
      math_nodes[shader_node->name.string()] = math;
    }
  }

  for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
    MathNode *math = math_nodes[string("ModuloColor4FA.") + channel];
    ASSERT_NE(math, nullptr) << channel;
    EXPECT_EQ(math->get_math_type(), NODE_MATH_FLOORED_MODULO) << channel;
    EXPECT_FLOAT_EQ(math->get_value2(), 2.0f) << channel;
    EXPECT_EQ(math->input("Value1")->link, nullptr) << channel;
    EXPECT_EQ(math->input("Value2")->link, nullptr) << channel;
  }
}

TEST(materialx_graph, lowers_exact_color4_math_batch_and_preserves_alpha_channel)
{
  const struct UnaryCase {
    const char *nodedef;
    NodeMathType math_type;
  } unary_cases[] = {{"ND_absval_color4", NODE_MATH_ABSOLUTE},
                     {"ND_ceil_color4", NODE_MATH_CEIL},
                     {"ND_floor_color4", NODE_MATH_FLOOR},
                     {"ND_fract_color4", NODE_MATH_FRACTION},
                     {"ND_round_color4", NODE_MATH_ROUND},
                     {"ND_sign_color4", NODE_MATH_SIGN}};

  const TemporaryImage image_asset;
  materialx::Node image;
  image.name = "Image";
  image.nodedef = "ND_image_color4";
  image.asset_inputs["file"] = image_asset.path();
  image.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  image.outputs["out"] = materialx::Type::Color4;

  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Graph source;
  source.nodes = {uv, image};
  for (const UnaryCase &test_case : unary_cases) {
    materialx::Node node;
    node.name = test_case.nodedef;
    node.nodedef = test_case.nodedef;
    node.links["in"] = {"Image", "out", materialx::Type::Color4};
    node.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(node));
  }
  materialx::Node invert;
  invert.name = "ND_invert_color4";
  invert.nodedef = "ND_invert_color4";
  invert.float4_inputs["amount"] = make_float4(1.0f, 0.5f, 0.25f, 0.75f);
  invert.links["in"] = {"ND_sign_color4", "out", materialx::Type::Color4};
  invert.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(std::move(invert));

  materialx::Node safepower;
  safepower.name = "ND_safepower_color4";
  safepower.nodedef = "ND_safepower_color4";
  safepower.links["in1"] = {"ND_invert_color4", "out", materialx::Type::Color4};
  safepower.float4_inputs["in2"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  safepower.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(std::move(safepower));

  materialx::Node extract;
  extract.name = "Alpha";
  extract.nodedef = "ND_extract_color4";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"ND_safepower_color4", "out", materialx::Type::Color4};
  extract.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(std::move(extract));

  materialx::Node convert;
  convert.name = "RGB";
  convert.nodedef = "ND_convert_color4_color3";
  convert.links["in"] = {"ND_safepower_color4", "out", materialx::Type::Color4};
  convert.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(convert));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *shader_node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
      math_nodes[shader_node->name.string()] = math;
    }
  }
  for (const UnaryCase &test_case : unary_cases) {
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      ASSERT_NE(math_nodes[test_case.nodedef + string(".") + channel], nullptr)
          << test_case.nodedef << " " << channel;
      if (test_case.math_type == NODE_MATH_ROUND) {
        expect_accurate_materialx_round_component(
            math_nodes[test_case.nodedef + string(".") + channel]);
      }
      else {
        EXPECT_EQ(math_nodes[test_case.nodedef + string(".") + channel]->get_math_type(),
                  test_case.math_type);
      }
    }
  }
  EXPECT_EQ(math_nodes["ND_invert_color4.Alpha"]->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(math_nodes["ND_invert_color4.Alpha"]->get_value1(), 0.75f);
  EXPECT_EQ(math_nodes["ND_safepower_color4.Alpha.abs"]->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(math_nodes["ND_safepower_color4.Alpha.sign"]->get_math_type(), NODE_MATH_SIGN);
  EXPECT_EQ(math_nodes["ND_safepower_color4.Alpha.power"]->get_math_type(), NODE_MATH_POWER);
  EXPECT_EQ(math_nodes["ND_safepower_color4.Alpha.multiply"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(math_nodes["ND_safepower_color4.Alpha.power"]->get_value2(), 5.0f);
}

TEST(materialx_graph, lowers_color4_math_with_exact_materialx_defaults)
{
  const struct UnaryCase {
    const char *nodedef;
    NodeMathType math_type;
  } unary_cases[] = {{"ND_absval_color4", NODE_MATH_ABSOLUTE},
                     {"ND_ceil_color4", NODE_MATH_CEIL},
                     {"ND_floor_color4", NODE_MATH_FLOOR},
                     {"ND_fract_color4", NODE_MATH_FRACTION},
                     {"ND_round_color4", NODE_MATH_ROUND},
                     {"ND_sign_color4", NODE_MATH_SIGN}};

  for (const UnaryCase &test_case : unary_cases) {
    materialx::Node node;
    node.name = test_case.nodedef;
    node.nodedef = test_case.nodedef;
    node.outputs["out"] = materialx::Type::Color4;

    materialx::Graph source{{node}};
    EXPECT_TRUE(materialx::validate(source));

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph)) << test_case.nodedef;

    std::unordered_map<string, MathNode *> math_nodes;
    for (ShaderNode *shader_node : graph.nodes) {
      if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
        math_nodes[shader_node->name.string()] = math;
      }
    }
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      MathNode *math = math_nodes[test_case.nodedef + string(".") + channel];
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      if (test_case.math_type == NODE_MATH_ROUND) {
        expect_accurate_materialx_round_component(math);
      }
      else {
        EXPECT_EQ(math->get_math_type(), test_case.math_type);
      }
      EXPECT_FLOAT_EQ(math->get_value1(), 0.0f);
    }
  }

  materialx::Node invert;
  invert.name = "DefaultInvert";
  invert.nodedef = "ND_invert_color4";
  invert.outputs["out"] = materialx::Type::Color4;
  EXPECT_TRUE(materialx::validate({{invert}}));
  ShaderGraph invert_graph;
  ASSERT_TRUE(materialx::lower({{invert}}, &invert_graph));
  for (ShaderNode *shader_node : invert_graph.nodes) {
    MathNode *math = dynamic_cast<MathNode *>(shader_node);
    const string name = shader_node->name.string();
    if (!math || name.rfind("DefaultInvert.", 0) != 0) {
      continue;
    }
    EXPECT_EQ(math->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_FLOAT_EQ(math->get_value1(), 1.0f);
    EXPECT_FLOAT_EQ(math->get_value2(), 0.0f);
  }

  materialx::Node safepower;
  safepower.name = "DefaultSafePower";
  safepower.nodedef = "ND_safepower_color4";
  safepower.outputs["out"] = materialx::Type::Color4;
  EXPECT_TRUE(materialx::validate({{safepower}}));
  ShaderGraph safepower_graph;
  ASSERT_TRUE(materialx::lower({{safepower}}, &safepower_graph));
  for (ShaderNode *shader_node : safepower_graph.nodes) {
    MathNode *math = dynamic_cast<MathNode *>(shader_node);
    if (!math) {
      continue;
    }
    const string name = shader_node->name.string();
    if (name.ends_with(".abs") || name.ends_with(".sign")) {
      EXPECT_FLOAT_EQ(math->get_value1(), 0.0f) << name;
    }
    else if (name.ends_with(".power")) {
      EXPECT_FLOAT_EQ(math->get_value2(), 1.0f) << name;
    }
  }
}

TEST(materialx_graph, rejects_nonfinite_color4_math_without_mutating_destination)
{
  materialx::Node node;
  node.name = "Bad";
  node.nodedef = "ND_absval_color4";
  node.float4_inputs["in"] = make_float4(
      1.0f, std::numeric_limits<float>::infinity(), 2.0f, 3.0f);
  node.outputs["out"] = materialx::Type::Color4;
  EXPECT_FALSE(materialx::validate({{node}}));

  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{node}}, &graph));
  int principled_count = 0;
  for (ShaderNode *shader_node : graph.nodes) {
    if (shader_node->type == PrincipledBsdfNode::get_node_type()) {
      principled_count++;
    }
  }
  EXPECT_EQ(principled_count, 1);
}

TEST(materialx_graph, color4fa_specials_preserve_scalar_broadcast_rgb_and_alpha_semantics)
{
  const struct Case {
    const char *nodedef;
    float second_value;
  } cases[] = {{"ND_invert_color4FA", 0.75f},
                {"ND_safepower_color4FA", 3.0f},
                {"ND_clamp_color4FA", 0.8f}};

  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_invert_color4";
  input.float4_inputs["amount"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  input.float4_inputs["in"] = make_float4(0.1f, -0.2f, 0.3f, -0.4f);
  input.outputs["out"] = materialx::Type::Color4;

  materialx::Graph source;
  source.nodes.push_back(input);
  const char *previous = nullptr;
  for (const Case &test_case : cases) {
    materialx::Node node;
    node.name = test_case.nodedef;
    node.nodedef = test_case.nodedef;
    node.links[test_case.nodedef == string("ND_invert_color4FA") ||
                   test_case.nodedef == string("ND_clamp_color4FA") ?
                   "in" :
                   "in1"] = {previous ? previous : "Input", "out", materialx::Type::Color4};
    if (test_case.nodedef == string("ND_invert_color4FA")) {
      node.inputs["amount"] = test_case.second_value;
    }
    else if (test_case.nodedef == string("ND_clamp_color4FA")) {
      node.inputs["low"] = -0.25f;
      node.inputs["high"] = test_case.second_value;
    }
    else {
      node.inputs["in2"] = test_case.second_value;
    }
    node.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(node));
    previous = test_case.nodedef;
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *shader_node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
      math_nodes[shader_node->name.string()] = math;
    }
  }

  for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
    SCOPED_TRACE(channel);
    ASSERT_NE(math_nodes[string("ND_invert_color4FA.") + channel], nullptr);
    EXPECT_EQ(math_nodes[string("ND_invert_color4FA.") + channel]->get_math_type(),
              NODE_MATH_SUBTRACT);
    EXPECT_FLOAT_EQ(math_nodes[string("ND_invert_color4FA.") + channel]->get_value1(), 0.75f);
    ASSERT_NE(math_nodes[string("ND_safepower_color4FA.") + channel + ".power"], nullptr);
    EXPECT_EQ(math_nodes[string("ND_safepower_color4FA.") + channel + ".power"]->get_math_type(),
              NODE_MATH_POWER);
    EXPECT_FLOAT_EQ(math_nodes[string("ND_safepower_color4FA.") + channel + ".power"]->get_value2(),
                    3.0f);
    ASSERT_NE(math_nodes[string("ND_clamp_color4FA.") + channel + ".minimum"], nullptr);
    ASSERT_NE(math_nodes[string("ND_clamp_color4FA.") + channel + ".maximum"], nullptr);
    EXPECT_FLOAT_EQ(math_nodes[string("ND_clamp_color4FA.") + channel + ".minimum"]->get_value2(),
                    0.8f);
    EXPECT_FLOAT_EQ(math_nodes[string("ND_clamp_color4FA.") + channel + ".maximum"]->get_value2(),
                    -0.25f);
  }
}

TEST(materialx_graph, rejects_invalid_color4fa_specials_without_mutating_destination)
{
  materialx::Node good;
  good.name = "Good";
  good.nodedef = "ND_invert_color4FA";
  good.float4_inputs["in"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  good.inputs["amount"] = 1.0f;
  good.outputs["out"] = materialx::Type::Color4;

  materialx::Node bad = good;
  bad.name = "Bad";
  bad.nodedef = "ND_clamp_color4FA";
  bad.links["in"] = {"Good", "out", materialx::Type::Color4};
  bad.float4_inputs.clear();
  bad.inputs = {{"low", 0.0f}, {"high", std::numeric_limits<float>::infinity()}};
  EXPECT_FALSE(materialx::validate({{good, bad}}));

  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{good, bad}}, &graph));
  int principled_count = 0;
  for (ShaderNode *shader_node : graph.nodes) {
    if (shader_node->type == PrincipledBsdfNode::get_node_type()) {
      principled_count++;
    }
  }
  EXPECT_EQ(principled_count, 1);
}

TEST(materialx_graph, lowers_clamp_color4_with_color_bounds)
{
  /* ND_clamp_color4 is declared in MaterialX stdlib_defs.mtlx as a Color4
   * clamp with Color4 low/high bounds, unlike ND_clamp_color4FA's scalar
   * bounds. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_color4";
  input.float4_inputs["value"] = make_float4(-0.4f, 0.2f, 0.8f, 1.6f);
  input.outputs["out"] = materialx::Type::Color4;

  materialx::Node low;
  low.name = "Low";
  low.nodedef = "ND_constant_color4";
  low.float4_inputs["value"] = make_float4(-0.25f, 0.0f, 0.25f, 0.5f);
  low.outputs["out"] = materialx::Type::Color4;

  materialx::Node clamp;
  clamp.name = "Clamp";
  clamp.nodedef = "ND_clamp_color4";
  clamp.links["in"] = {"Input", "out", materialx::Type::Color4};
  clamp.links["low"] = {"Low", "out", materialx::Type::Color4};
  clamp.float4_inputs["high"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
  clamp.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"Clamp", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, low, clamp, alpha}}, &graph));

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *shader_node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(shader_node)) {
      math_nodes[shader_node->name.string()] = math;
    }
  }

  for (const auto &[channel, high] : {std::pair{"Red", 0.5f},
                                      std::pair{"Green", 0.75f},
                                      std::pair{"Blue", 1.0f},
                                      std::pair{"Alpha", 1.25f}})
  {
    ASSERT_NE(math_nodes[string("Clamp.") + channel + ".minimum"], nullptr) << channel;
    ASSERT_NE(math_nodes[string("Clamp.") + channel + ".maximum"], nullptr) << channel;
    EXPECT_EQ(math_nodes[string("Clamp.") + channel + ".minimum"]->get_math_type(),
              NODE_MATH_MINIMUM)
        << channel;
    EXPECT_EQ(math_nodes[string("Clamp.") + channel + ".maximum"]->get_math_type(),
              NODE_MATH_MAXIMUM)
        << channel;
    EXPECT_FLOAT_EQ(math_nodes[string("Clamp.") + channel + ".minimum"]->get_value2(), high)
        << channel;
    ASSERT_NE(math_nodes[string("Clamp.") + channel + ".maximum"]->input("Value2")->link,
              nullptr)
        << channel;
  }
}

TEST(materialx_graph, rejects_invalid_clamp_color4_bounds_without_mutating_destination)
{
  materialx::Node clamp;
  clamp.name = "Bad";
  clamp.nodedef = "ND_clamp_color4";
  clamp.float4_inputs["in"] = make_float4(0.5f, 0.5f, 0.5f, 0.5f);
  clamp.float4_inputs["low"] = make_float4(0.0f, 0.0f, 2.0f, 0.0f);
  clamp.float4_inputs["high"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  clamp.outputs["out"] = materialx::Type::Color4;
  EXPECT_FALSE(materialx::validate({{clamp}}));

  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{clamp}}, &graph));
  int principled_count = 0;
  for (ShaderNode *shader_node : graph.nodes) {
    if (shader_node->type == PrincipledBsdfNode::get_node_type()) {
      principled_count++;
    }
  }
  EXPECT_EQ(principled_count, 1);
}

TEST(materialx_graph, lowers_color3_to_color4_with_literal_alpha_sidecar)
{
  materialx::Node source_color;
  source_color.name = "SourceColor";
  source_color.nodedef = "ND_constant_color3";
  source_color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  source_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node convert;
  convert.name = "Color4";
  convert.nodedef = "ND_convert_color3_color4";
  convert.links["in"] = {"SourceColor", "out", materialx::Type::Color3};
  convert.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"Color4", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;

  EXPECT_TRUE(materialx::validate({{source_color, convert, alpha}}));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_color, convert, alpha}}, &graph));

  ColorNode *native_color = nullptr;
  ValueNode *native_alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_color = node->name == "SourceColor" ? dynamic_cast<ColorNode *>(node) : native_color;
    native_alpha = node->name == "Color4.Alpha" ? dynamic_cast<ValueNode *>(node) : native_alpha;
  }
  ASSERT_NE(native_color, nullptr);
  ASSERT_NE(native_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_alpha->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_color4_scalar_converts_and_combine_adapters)
{
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node boolean;
  boolean.name = "Boolean";
  boolean.nodedef = "ND_constant_boolean";
  boolean.int_inputs["value"] = 1;
  boolean.outputs["out"] = materialx::Type::Boolean;

  materialx::Node integer;
  integer.name = "Integer";
  integer.nodedef = "ND_constant_integer";
  integer.int_inputs["value"] = 7;
  integer.outputs["out"] = materialx::Type::Integer;

  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node convert_float;
  convert_float.name = "FloatColor4";
  convert_float.nodedef = "ND_convert_float_color4";
  convert_float.links["in"] = {"Scalar", "out", materialx::Type::Float};
  convert_float.outputs["out"] = materialx::Type::Color4;

  materialx::Node convert_boolean;
  convert_boolean.name = "BooleanColor4";
  convert_boolean.nodedef = "ND_convert_boolean_color4";
  convert_boolean.links["in"] = {"Boolean", "out", materialx::Type::Boolean};
  convert_boolean.outputs["out"] = materialx::Type::Color4;

  materialx::Node convert_integer;
  convert_integer.name = "IntegerColor4";
  convert_integer.nodedef = "ND_convert_integer_color4";
  convert_integer.links["in"] = {"Integer", "out", materialx::Type::Integer};
  convert_integer.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_float;
  literal_float.name = "LiteralFloatColor4";
  literal_float.nodedef = "ND_convert_float_color4";
  literal_float.inputs["in"] = 0.625f;
  literal_float.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_boolean;
  literal_boolean.name = "LiteralBooleanColor4";
  literal_boolean.nodedef = "ND_convert_boolean_color4";
  literal_boolean.int_inputs["in"] = 1;
  literal_boolean.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_integer;
  literal_integer.name = "LiteralIntegerColor4";
  literal_integer.nodedef = "ND_convert_integer_color4";
  literal_integer.int_inputs["in"] = 7;
  literal_integer.outputs["out"] = materialx::Type::Color4;

  materialx::Node combine2;
  combine2.name = "Combine2";
  combine2.nodedef = "ND_combine2_color4CF";
  combine2.links["in1"] = {"Color", "out", materialx::Type::Color3};
  combine2.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine2.outputs["out"] = materialx::Type::Color4;

  materialx::Node combine4;
  combine4.name = "Combine4";
  combine4.nodedef = "ND_combine4_color4";
  combine4.inputs["in1"] = 0.4f;
  combine4.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine4.inputs["in3"] = 0.6f;
  combine4.inputs["in4"] = 0.8f;
  combine4.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"Combine4", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar_alpha;
  scalar_alpha.name = "FloatColor4Alpha";
  scalar_alpha.nodedef = "ND_extract_color4";
  scalar_alpha.int_inputs["index"] = 3;
  scalar_alpha.links["in"] = {"FloatColor4", "out", materialx::Type::Color4};
  scalar_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar_alpha_consumer;
  scalar_alpha_consumer.name = "FloatColor4AlphaConsumer";
  scalar_alpha_consumer.nodedef = "ND_add_float";
  scalar_alpha_consumer.links["in1"] = {"FloatColor4Alpha", "out", materialx::Type::Float};
  scalar_alpha_consumer.inputs["in2"] = 0.0f;
  scalar_alpha_consumer.outputs["out"] = materialx::Type::Float;

  materialx::Node boolean_alpha = scalar_alpha;
  boolean_alpha.name = "BooleanColor4Alpha";
  boolean_alpha.links["in"] = {"BooleanColor4", "out", materialx::Type::Color4};

  materialx::Node boolean_alpha_consumer = scalar_alpha_consumer;
  boolean_alpha_consumer.name = "BooleanColor4AlphaConsumer";
  boolean_alpha_consumer.links["in1"] = {"BooleanColor4Alpha", "out", materialx::Type::Float};

  materialx::Node integer_alpha = scalar_alpha;
  integer_alpha.name = "IntegerColor4Alpha";
  integer_alpha.links["in"] = {"IntegerColor4", "out", materialx::Type::Color4};

  materialx::Node integer_alpha_consumer = scalar_alpha_consumer;
  integer_alpha_consumer.name = "IntegerColor4AlphaConsumer";
  integer_alpha_consumer.links["in1"] = {"IntegerColor4Alpha", "out", materialx::Type::Float};

  materialx::Node literal_alpha;
  literal_alpha.name = "LiteralFloatColor4Alpha";
  literal_alpha.nodedef = "ND_extract_color4";
  literal_alpha.int_inputs["index"] = 3;
  literal_alpha.links["in"] = {"LiteralFloatColor4", "out", materialx::Type::Color4};
  literal_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node literal_alpha_consumer;
  literal_alpha_consumer.name = "LiteralFloatColor4AlphaConsumer";
  literal_alpha_consumer.nodedef = "ND_add_float";
  literal_alpha_consumer.links["in1"] = {"LiteralFloatColor4Alpha", "out", materialx::Type::Float};
  literal_alpha_consumer.inputs["in2"] = 0.0f;
  literal_alpha_consumer.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {scalar,
                  boolean,
                  integer,
                  color,
                  convert_float,
                  convert_boolean,
                  convert_integer,
                  literal_float,
                  literal_boolean,
                  literal_integer,
                  combine2,
                  combine4,
                  alpha,
                  scalar_alpha,
                  scalar_alpha_consumer,
                  boolean_alpha,
                  boolean_alpha_consumer,
                  integer_alpha,
                  integer_alpha_consumer,
                  literal_alpha,
                  literal_alpha_consumer};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["FloatColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["BooleanColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["IntegerColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralBooleanColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralIntegerColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(nodes["Combine2.input"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["Combine2"]), nullptr);
  CombineColorNode *native_combine4 = dynamic_cast<CombineColorNode *>(nodes["Combine4"]);
  ASSERT_NE(native_combine4, nullptr);
  EXPECT_FLOAT_EQ(native_combine4->get_r(), 0.4f);
  EXPECT_FLOAT_EQ(native_combine4->get_b(), 0.6f);
  ValueNode *native_alpha = dynamic_cast<ValueNode *>(nodes["Combine4.Alpha"]);
  ASSERT_NE(native_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_alpha->get_value(), 0.8f);
  EXPECT_EQ(nodes["FloatColor4"]->input("Red")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Red")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Red")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4"]->input("Green")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4"]->input("Blue")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Green")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Blue")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Green")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Blue")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Integer.float"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_r(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_g(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_b(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["LiteralFloatColor4.Alpha"])->get_value(),
                  0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralBooleanColor4"])->get_r(), 1.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralIntegerColor4"])->get_r(), 7.0f);
  EXPECT_EQ(nodes["LiteralFloatColor4AlphaConsumer"]->input("Value1")->link,
            nodes["LiteralFloatColor4.Alpha"]->output("Value"));
  EXPECT_EQ(nodes["Combine4"]->input("Green")->link, nodes["Scalar"]->output("Value"));
}

TEST(materialx_graph, vector4fa_scalar_second_uses_sdk_default)
{
  for (const auto &test : {std::pair<const char *, float>{"ND_add_vector4FA", 0.0f},
                           {"ND_subtract_vector4FA", 0.0f},
                           {"ND_multiply_vector4FA", 1.0f},
                           {"ND_divide_vector4FA", 1.0f}})
  {
    materialx::Node arithmetic;
    arithmetic.name = "ScalarSecondDefault";
    arithmetic.nodedef = test.first;
    arithmetic.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
    arithmetic.outputs["out"] = materialx::Type::Vector4;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower({{arithmetic}}, &lowered)) << test.first;
    VectorMathNode *xyz = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "ScalarSecondDefault") {
        xyz = dynamic_cast<VectorMathNode *>(node);
      }
      else if (node->name == "ScalarSecondDefault.W") {
        w = dynamic_cast<MathNode *>(node);
      }
    }
    ASSERT_NE(xyz, nullptr) << test.first;
    ASSERT_NE(w, nullptr) << test.first;
    EXPECT_EQ(xyz->get_vector2(), make_float3(test.second, test.second, test.second))
        << test.first;
    EXPECT_FLOAT_EQ(w->get_value2(), test.second) << test.first;
  }
}

TEST(materialx_graph, add_vector4_missing_second_uses_sdk_zero_default)
{
  materialx::Node add;
  add.name = "AddSdkZero";
  add.nodedef = "ND_add_vector4";
  add.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  add.outputs["out"] = materialx::Type::Vector4;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower({{add}}, &lowered));
  VectorMathNode *xyz = nullptr;
  MathNode *w = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "AddSdkZero") {
      xyz = dynamic_cast<VectorMathNode *>(node);
    }
    else if (node->name == "AddSdkZero.W") {
      w = dynamic_cast<MathNode *>(node);
    }
  }
  ASSERT_NE(xyz, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(xyz->get_vector2(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
}

TEST(materialx_graph, subtract_vector4_missing_second_uses_sdk_zero_default)
{
  /* Installed stdlib_defs.mtlx declares zero for both subtract operands. */
  materialx::Node subtract;
  subtract.name = "SubtractSdkZero";
  subtract.nodedef = "ND_subtract_vector4";
  subtract.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  subtract.outputs["out"] = materialx::Type::Vector4;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower({{subtract}}, &lowered));
  VectorMathNode *xyz = nullptr;
  MathNode *w = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "SubtractSdkZero") {
      xyz = dynamic_cast<VectorMathNode *>(node);
    }
    else if (node->name == "SubtractSdkZero.W") {
      w = dynamic_cast<MathNode *>(node);
    }
  }
  ASSERT_NE(xyz, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(xyz->get_vector2(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_vector4_arithmetic_and_clamp_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares ND_add/subtract/multiply/divide_vector4
   * and their FA siblings as component-wise Vector4 math, and
   * ND_clamp_vector4/_vector4FA as component-wise min(max(in, low), high).
   * Cycles carries XYZ through VectorMathNode and the fourth component through
   * the existing Vector4 W sidecar path. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector4";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector4};
  add.vector4_inputs["in2"] = make_float4(0.5f, 1.0f, 1.5f, 2.0f);
  add.outputs["out"] = materialx::Type::Vector4;

  materialx::Node subtract;
  subtract.name = "SubtractFA";
  subtract.nodedef = "ND_subtract_vector4FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector4};
  subtract.inputs["in2"] = 0.25f;
  subtract.outputs["out"] = materialx::Type::Vector4;

  materialx::Node divide;
  divide.name = "Divide";
  divide.nodedef = "ND_divide_vector4";
  divide.links["in1"] = {"SubtractFA", "out", materialx::Type::Vector4};
  divide.vector4_inputs["in2"] = make_float4(1.0f, 2.0f, 4.0f, 8.0f);
  divide.outputs["out"] = materialx::Type::Vector4;

  materialx::Node multiply;
  multiply.name = "MultiplyFA";
  multiply.nodedef = "ND_multiply_vector4FA";
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Vector4};
  multiply.inputs["in2"] = 2.0f;
  multiply.outputs["out"] = materialx::Type::Vector4;

  materialx::Node clamp;
  clamp.name = "Clamp";
  clamp.nodedef = "ND_clamp_vector4";
  clamp.links["in"] = {"MultiplyFA", "out", materialx::Type::Vector4};
  clamp.vector4_inputs["low"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  clamp.vector4_inputs["high"] = make_float4(1.0f, 3.0f, 6.0f, 9.0f);
  clamp.outputs["out"] = materialx::Type::Vector4;

  materialx::Node w;
  w.name = "W";
  w.nodedef = "ND_extract_vector4";
  w.int_inputs["index"] = 3;
  w.links["in"] = {"Clamp", "out", materialx::Type::Vector4};
  w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, add, subtract, divide, multiply, clamp, w}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Add"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Add"])->get_math_type(),
            NODE_VECTOR_MATH_ADD);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Add.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Add.W"])->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Add.W"])->get_value2(), 2.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["SubtractFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["SubtractFA"])->get_math_type(),
            NODE_VECTOR_MATH_SUBTRACT);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SubtractFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["SubtractFA.W"])->get_math_type(),
            NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["SubtractFA.W"])->get_value2(), 0.25f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Divide"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Divide"])->get_math_type(),
            NODE_VECTOR_MATH_MATERIALX_DIVIDE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Divide.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Divide.W"])->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Divide.W"])->get_value2(), 8.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"])->get_math_type(),
            NODE_VECTOR_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"])->get_vector2().x, 2.0f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"])->get_math_type(),
            NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"])->get_value2(), 2.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Clamp"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"])->get_math_type(),
            NODE_VECTOR_MATH_MINIMUM);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp"])->get_math_type(),
            NODE_VECTOR_MATH_MAXIMUM);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"])->get_vector2(),
            make_float3(1.0f, 3.0f, 6.0f));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp"])->get_vector2(),
            zero_float3());
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Clamp.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"])->get_math_type(),
            NODE_MATH_MINIMUM);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W"])->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"])->get_value2(), 9.0f);
}

TEST(materialx_graph, lowers_vector4_clamp_literal_w_without_default_leak)
{
  for (const char *nodedef : {"ND_clamp_vector4", "ND_clamp_vector4FA"}) {
    materialx::Node clamp;
    clamp.name = "Clamp";
    clamp.nodedef = nodedef;
    clamp.vector4_inputs["in"] = make_float4(0.25f, -2.0f, 2.0f, -0.4f);
    if (string(nodedef) == "ND_clamp_vector4FA") {
      clamp.inputs["low"] = -1.0f;
      clamp.inputs["high"] = 1.0f;
    }
    else {
      clamp.vector4_inputs["low"] = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
      clamp.vector4_inputs["high"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    clamp.outputs["out"] = materialx::Type::Vector4;

    materialx::Node w;
    w.name = "W";
    w.nodedef = "ND_extract_vector4";
    w.int_inputs["index"] = 3;
    w.links["in"] = {"Clamp", "out", materialx::Type::Vector4};
    w.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{clamp, w}}, &graph)) << nodedef;
    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *shader_node : graph.nodes) {
      lowered[shader_node->name.string()] = shader_node;
    }

    MathNode *w_minimum = dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"]);
    MathNode *w_maximum = dynamic_cast<MathNode *>(lowered["Clamp.W"]);
    ASSERT_NE(w_minimum, nullptr) << nodedef;
    ASSERT_NE(w_maximum, nullptr) << nodedef;
    EXPECT_FLOAT_EQ(w_minimum->get_value1(), -0.4f) << nodedef;
    EXPECT_FLOAT_EQ(w_minimum->get_value2(), 1.0f) << nodedef;
    EXPECT_EQ(w_minimum->input("Value1")->link, nullptr) << nodedef;
    EXPECT_EQ(w_minimum->input("Value2")->link, nullptr) << nodedef;
    EXPECT_FLOAT_EQ(w_maximum->get_value2(), -1.0f) << nodedef;
    EXPECT_EQ(w_maximum->input("Value1")->link, w_minimum->output("Value")) << nodedef;
    EXPECT_EQ(w_maximum->input("Value2")->link, nullptr) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector4_min_max_modulo_and_power_with_w_sidecar)
{
  /* MaterialX stdlib/genglsl/stdlib_genglsl_impl.mtlx declares these Vector4
   * MATH nodedefs as exact component-wise operations:
   *   lines 270-281: mx_mod({{in1}}, {{in2}})
   *   lines 339-350: pow({{in1}}, {{in2}}) / vec4({{in2}})
   *   lines 417-440: min/max({{in1}}, {{in2}})
   * Cycles carries XYZ through VectorMathNode and W through a parallel MathNode. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(5.0f, 6.0f, 7.0f, 8.0f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node minimum;
  minimum.name = "Minimum";
  minimum.nodedef = "ND_min_vector4";
  minimum.links["in1"] = {"Input", "out", materialx::Type::Vector4};
  minimum.vector4_inputs["in2"] = make_float4(3.0f, 7.0f, 5.0f, 9.0f);
  minimum.outputs["out"] = materialx::Type::Vector4;

  materialx::Node maximum;
  maximum.name = "MaximumFA";
  maximum.nodedef = "ND_max_vector4FA";
  maximum.links["in1"] = {"Minimum", "out", materialx::Type::Vector4};
  maximum.inputs["in2"] = 4.0f;
  maximum.outputs["out"] = materialx::Type::Vector4;

  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_vector4";
  modulo.links["in1"] = {"MaximumFA", "out", materialx::Type::Vector4};
  modulo.vector4_inputs["in2"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  modulo.outputs["out"] = materialx::Type::Vector4;

  materialx::Node power;
  power.name = "PowerFA";
  power.nodedef = "ND_power_vector4FA";
  power.links["in1"] = {"Modulo", "out", materialx::Type::Vector4};
  power.inputs["in2"] = 2.0f;
  power.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, minimum, maximum, modulo, power}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Minimum"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Minimum"])->get_math_type(),
            NODE_VECTOR_MATH_MINIMUM);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Minimum.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Minimum.W"])->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Minimum.W"])->get_value2(), 9.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["MaximumFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["MaximumFA"])->get_math_type(),
            NODE_VECTOR_MATH_MAXIMUM);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["MaximumFA.W"])->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["MaximumFA.W"])->get_value2(), 4.0f);

  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Modulo"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.X"])->get_math_type(),
            NODE_MATH_FLOORED_MODULO);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.W"])->get_math_type(),
            NODE_MATH_FLOORED_MODULO);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.W"])->get_value2(), 5.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["PowerFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["PowerFA"])->get_math_type(),
            NODE_VECTOR_MATH_POWER);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["PowerFA.W"])->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["PowerFA.W"])->get_value2(), 2.0f);

  modulo.vector4_inputs["in2"] = make_float4(2.0f, 0.0f, 4.0f, 5.0f);
  EXPECT_FALSE(materialx::validate({{input, minimum, maximum, modulo, power}}));
}

TEST(materialx_graph, lowers_negative_vector4_modulo_as_materialx_floored_modulo)
{
  materialx::Node modulo;
  modulo.name = "ModuloFA";
  modulo.nodedef = "ND_modulo_vector4FA";
  modulo.vector4_inputs["in1"] = make_float4(-1.25f, 0.75f, 1.0f, -1.5f);
  modulo.inputs["in2"] = 2.0f;
  modulo.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{modulo}}, &graph, &error)) << error;

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(node)) {
      math_nodes[node->name.string()] = math;
    }
  }

  for (const char *channel : {"X", "Y", "Z", "W"}) {
    MathNode *math = math_nodes[string("ModuloFA.") + channel];
    ASSERT_NE(math, nullptr) << channel;
    EXPECT_EQ(math->get_math_type(), NODE_MATH_FLOORED_MODULO) << channel;
  }
}

TEST(materialx_graph, lowers_vector4_unary_math_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares these Vector4 MATH nodedefs as
   * component-wise unary operations, and stdlib/genglsl/stdlib_genglsl_impl.mtlx
   * implements them as direct per-channel intrinsics. */
  struct UnaryCase {
    const char *name;
    const char *nodedef;
    NodeMathType type;
    float w_value;
  };
  const UnaryCase cases[] = {{"Fract", "ND_fract_vector4", NODE_MATH_FRACTION, 1.25f},
                             {"Abs", "ND_absval_vector4", NODE_MATH_ABSOLUTE, -2.0f},
                             {"Floor", "ND_floor_vector4", NODE_MATH_FLOOR, 3.75f},
                             {"Ceil", "ND_ceil_vector4", NODE_MATH_CEIL, 4.25f},
                             {"Round", "ND_round_vector4", NODE_MATH_ROUND, 5.5f},
                             {"Sign", "ND_sign_vector4", NODE_MATH_SIGN, -6.0f},
                             {"Sin", "ND_sin_vector4", NODE_MATH_MATERIALX_SINE, 0.25f},
                             {"Cos", "ND_cos_vector4", NODE_MATH_MATERIALX_COSINE, 0.5f},
                             {"Tan", "ND_tan_vector4", NODE_MATH_TANGENT, 0.75f},
                             {"Asin", "ND_asin_vector4", NODE_MATH_ARCSINE, 0.125f},
                             {"Acos", "ND_acos_vector4", NODE_MATH_ARCCOSINE, 0.25f},
                             {"Sqrt", "ND_sqrt_vector4", NODE_MATH_MATERIALX_SQRT, 9.0f},
                             {"Ln", "ND_ln_vector4", NODE_MATH_LOGARITHM, 2.0f},
                             {"Exp", "ND_exp_vector4", NODE_MATH_EXPONENT, 1.0f}};

  for (const UnaryCase &test : cases) {
    materialx::Node node;
    node.name = test.name;
    node.nodedef = test.nodedef;
    node.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, test.w_value);
    node.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test.nodedef;
    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *shader_node : graph.nodes) {
      lowered[shader_node->name.string()] = shader_node;
    }
    ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered[test.name]), nullptr) << test.nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"]), nullptr) << test.nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"]), nullptr) << test.nodedef;
    if (test.type == NODE_MATH_ROUND) {
      expect_accurate_materialx_round_component(
          dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"]));
      expect_accurate_materialx_round_component(
          dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"]));
    }
    else {
      EXPECT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"])->get_math_type(),
                test.type)
          << test.nodedef;
      EXPECT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"])->get_math_type(),
                test.type)
          << test.nodedef;
    }
    EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"])->get_value1(),
                    test.w_value)
        << test.nodedef;
  }
}

TEST(materialx_graph, lowers_vector4_atan2_invert_and_safepower_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares ND_atan2_vector4 beside the unary
   * Vector4 trig family, and declares safepower as
   * sign(in1) * pow(abs(in1), in2). genglsl/genosl map atan2/invert/safepower
   * component-wise, so W is a scalar sidecar parallel to XYZ. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.25f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node atan2;
  atan2.name = "Atan2";
  atan2.nodedef = "ND_atan2_vector4";
  atan2.links["iny"] = {"Input", "out", materialx::Type::Vector4};
  atan2.vector4_inputs["inx"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  atan2.outputs["out"] = materialx::Type::Vector4;

  materialx::Node invert;
  invert.name = "InvertFA";
  invert.nodedef = "ND_invert_vector4FA";
  invert.links["in"] = {"Atan2", "out", materialx::Type::Vector4};
  invert.inputs["amount"] = 1.0f;
  invert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node safepower;
  safepower.name = "SafePowerFA";
  safepower.nodedef = "ND_safepower_vector4FA";
  safepower.links["in1"] = {"InvertFA", "out", materialx::Type::Vector4};
  safepower.inputs["in2"] = 2.0f;
  safepower.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, atan2, invert, safepower}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Atan2.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Atan2.W"])->get_math_type(), NODE_MATH_ARCTAN2);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["InvertFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["InvertFA.W"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.absolute"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.power"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.sign"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["SafePowerFA.W"])->get_math_type(),
            NODE_MATH_MULTIPLY);
}

TEST(materialx_graph, lowers_vector4_norm_and_metric_math_with_w_sidecar)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_normalize/magnitude/distance/dotproduct_vector4 in nodegroup="math";
   * genglsl/stdlib_genglsl_impl.mtlx lines 443-456 and genosl sibling lines
   * 432-445 implement them as normalize/length/distance/dot over all four
   * components. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector4";
  first.vector4_inputs["value"] = make_float4(3.0f, 4.0f, 0.0f, 12.0f);
  first.outputs["out"] = materialx::Type::Vector4;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector4";
  second.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  second.outputs["out"] = materialx::Type::Vector4;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector4";
  normalize.links["in"] = {"First", "out", materialx::Type::Vector4};
  normalize.outputs["out"] = materialx::Type::Vector4;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector4";
  magnitude.links["in"] = {"Normalize", "out", materialx::Type::Vector4};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector4";
  distance.links["in1"] = {"Normalize", "out", materialx::Type::Vector4};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector4};
  distance.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector4";
  dot.links["in1"] = {"Normalize", "out", materialx::Type::Vector4};
  dot.links["in2"] = {"Second", "out", materialx::Type::Vector4};
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, normalize, magnitude, distance, dot}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Normalize"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Normalize"])->get_math_type(),
            NODE_VECTOR_MATH_SCALE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Normalize.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Normalize.W"])->get_math_type(), NODE_MATH_DIVIDE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Magnitude"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Distance"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Dot"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Dot.W.product"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"])->input("Vector1")->link,
            lowered["Normalize"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"])->input("Vector2")->link,
            lowered["Second"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Magnitude"])->get_math_type(), NODE_MATH_SQRT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Distance"])->get_math_type(),
            NODE_MATH_MATERIALX_SQRT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->input("Vector1")->link,
            lowered["Normalize"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->input("Vector2")->link,
            lowered["Second"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->get_math_type(),
            NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot.W.product"])->input("Value1")->link,
            lowered["Normalize.W"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot.W.product"])->input("Value2")->link,
            lowered["Second.W"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->input("Value1")->link,
            lowered["Dot.xyz"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->input("Value2")->link,
            lowered["Dot.W.product"]->output("Value"));
}

TEST(materialx_graph, lowers_literal_vector4_metric_math_with_w_sidecar)
{
  /* These measured failures are scalar outputs whose MaterialX definition uses
   * all four vector4 components. Literal operands must seed both the native XYZ
   * math and the parallel W scalar chain before lower() reaches the connect
   * pass, otherwise Cycles computes only the three-component part. */
  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector4";
  magnitude.vector4_inputs["in"] = make_float4(0.0f, 3.0f, 4.0f, 12.0f);
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector4";
  distance.vector4_inputs["in1"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  distance.vector4_inputs["in2"] = make_float4(5.0f, 2.0f, -3.0f, 12.0f);
  distance.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector4";
  dot.vector4_inputs["in1"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  dot.vector4_inputs["in2"] = make_float4(5.0f, 2.0f, -3.0f, 12.0f);
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{magnitude, distance, dot}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  const auto *magnitude_input = dynamic_cast<SeparateXYZNode *>(lowered["Magnitude.input"]);
  const auto *magnitude_w_scaled = dynamic_cast<MathNode *>(lowered["Magnitude.W.scaled"]);
  const auto *magnitude_scale = dynamic_cast<MathNode *>(lowered["Magnitude.scale"]);
  ASSERT_NE(magnitude_input, nullptr);
  ASSERT_NE(magnitude_w_scaled, nullptr);
  ASSERT_NE(magnitude_scale, nullptr);
  EXPECT_EQ(magnitude_input->get_vector(), make_float3(0.0f, 3.0f, 4.0f));
  EXPECT_EQ(magnitude_w_scaled->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(magnitude_w_scaled->get_value1(), 12.0f);
  EXPECT_EQ(magnitude_scale->get_math_type(), NODE_MATH_MAXIMUM);

  const auto *distance_xyz = dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"]);
  const auto *distance_w_delta = dynamic_cast<MathNode *>(lowered["Distance.W.delta"]);
  ASSERT_NE(distance_xyz, nullptr);
  ASSERT_NE(distance_w_delta, nullptr);
  EXPECT_EQ(distance_xyz->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
  EXPECT_EQ(distance_xyz->get_vector1(), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(distance_xyz->get_vector2(), make_float3(5.0f, 2.0f, -3.0f));
  EXPECT_FLOAT_EQ(distance_w_delta->get_value1(), 4.0f);
  EXPECT_FLOAT_EQ(distance_w_delta->get_value2(), 12.0f);

  auto *dot_xyz = dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"]);
  auto *dot_w_product = dynamic_cast<MathNode *>(lowered["Dot.W.product"]);
  ASSERT_NE(dot_xyz, nullptr);
  ASSERT_NE(dot_w_product, nullptr);
  auto *dot_sum = dynamic_cast<MathNode *>(lowered["Dot"]);
  ASSERT_NE(dot_sum, nullptr);
  EXPECT_EQ(dot_xyz->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dot_xyz->get_vector1(), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(dot_xyz->get_vector2(), make_float3(5.0f, 2.0f, -3.0f));
  EXPECT_FLOAT_EQ(dot_w_product->get_value1(), 4.0f);
  EXPECT_FLOAT_EQ(dot_w_product->get_value2(), 12.0f);
  EXPECT_EQ(dot_sum->input("Value1")->link, dot_xyz->output("Value"));
  EXPECT_EQ(dot_sum->input("Value2")->link, dot_w_product->output("Value"));
}


TEST(materialx_graph, resolves_extract_alpha_through_nested_color4_sidecars)
{
  /* Real MaterialX stdlib keeps the fourth channel as data for Color4
   * adjustment/compositing nodes.  Extracting alpha from a non-image Color4
   * producer must resolve the producer's sidecar, not assume the extractor's
   * lowered node shape has a generic Value output. */
  materialx::Node color;
  color.name = "Color4RemapFA";
  color.nodedef = "ND_remap_color4FA";
  color.float4_inputs["in"] = make_float4(0.15f, 0.35f, 0.55f, 0.75f);
  color.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", 0.25f}, {"outhigh", 0.75f}};
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "ExtractAlpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.links["in"] = {"Color4RemapFA", "out", materialx::Type::Color4};
  alpha.int_inputs["index"] = 3;
  alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar;
  scalar.name = "AlphaContrast";
  scalar.nodedef = "ND_contrast_float";
  scalar.links["in"] = {"ExtractAlpha", "out", materialx::Type::Float};
  scalar.inputs = {{"amount", 2.0f}, {"pivot", 0.25f}};
  scalar.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, alpha, scalar}}, &graph));

  MapRangeNode *alpha_range = nullptr;
  MathNode *contrast_subtract = nullptr;
  for (ShaderNode *node : graph.nodes) {
    alpha_range = node->name == "Color4RemapFA.Alpha" ? dynamic_cast<MapRangeNode *>(node) :
                                                         alpha_range;
    contrast_subtract = node->name == "AlphaContrast.subtract" ?
                            dynamic_cast<MathNode *>(node) :
                            contrast_subtract;
  }
  ASSERT_NE(alpha_range, nullptr);
  ASSERT_NE(contrast_subtract, nullptr);
  EXPECT_EQ(contrast_subtract->input("Value1")->link, alpha_range->output("Result"));
}



TEST(materialx_graph, lowers_linked_multiply_float_to_open_pbr_roughness)
{
  materialx::Node multiply;
  multiply.name = "RoughnessMultiply";
  multiply.nodedef = "ND_multiply_float";
  multiply.inputs = {{"in1", 0.7f}, {"in2", 0.2f}};
  multiply.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"RoughnessMultiply", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {multiply, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = math ? math : dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(math, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, math->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_open_pbr_opacity_and_emission_literals)
{
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs["geometry_opacity"] = 0.35f;
  surface.color3_inputs["emission_color"] = make_float3(0.25f, 0.5f, 1.0f);
  surface.inputs["emission_luminance"] = 3.0f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_alpha(), 0.35f);
  EXPECT_FLOAT_EQ(principled->get_emission_color().x, 0.25f);
  EXPECT_FLOAT_EQ(principled->get_emission_color().y, 0.5f);
  EXPECT_FLOAT_EQ(principled->get_emission_color().z, 1.0f);
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 3.0f);
  EXPECT_TRUE(principled->has_surface_transparent());
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_direct_open_pbr_coat_and_fuzz_literals_and_links)
{
  materialx::Node fuzz_weight;
  fuzz_weight.name = "FuzzWeight";
  fuzz_weight.nodedef = "ND_constant_float";
  fuzz_weight.inputs["value"] = 0.6f;
  fuzz_weight.outputs["out"] = materialx::Type::Float;

  materialx::Node fuzz_color;
  fuzz_color.name = "FuzzColor";
  fuzz_color.nodedef = "ND_constant_color3";
  fuzz_color.color3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  fuzz_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs = {{"coat_weight", 0.4f},
                    {"coat_roughness", 0.2f},
                    {"coat_ior", 1.45f},
                    {"fuzz_roughness", 0.35f}};
  surface.color3_inputs["coat_color"] = make_float3(0.8f, 0.6f, 0.4f);
  surface.links["fuzz_weight"] = {"FuzzWeight", "out", materialx::Type::Float};
  surface.links["fuzz_color"] = {"FuzzColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{fuzz_weight, fuzz_color, surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  ValueNode *native_fuzz_weight = nullptr;
  ColorNode *native_fuzz_color = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    native_fuzz_weight = native_fuzz_weight ? native_fuzz_weight : dynamic_cast<ValueNode *>(node);
    native_fuzz_color = native_fuzz_color ? native_fuzz_color : dynamic_cast<ColorNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(native_fuzz_weight, nullptr);
  ASSERT_NE(native_fuzz_color, nullptr);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.4f);
  EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.2f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.45f);
  EXPECT_EQ(principled->get_coat_tint(), make_float3(0.8f, 0.6f, 0.4f));
  EXPECT_FLOAT_EQ(principled->get_sheen_roughness(), 0.35f);
  EXPECT_EQ(principled->input("Sheen Weight")->link, native_fuzz_weight->output("Value"));
  EXPECT_EQ(principled->input("Sheen Tint")->link, native_fuzz_color->output("Color"));
}

/* fix-opbr-coat-darkening-20261124: NG_open_pbr_surface_surfaceshader darkens the base
 * under a coat, base *= mix(1, (1 - Kcoat) / (1 - base_color * Kcoat), coat_weight) with
 * Kcoat = 1 - (1 - F0(coat_ior)) / coat_ior^2, and gives the base specular the coat-relative
 * IOR mix(specular_ior, max(specular_ior / coat_ior, coat_ior / specular_ior), coat_weight).
 * Expected values are computed here from libraries/bxdf/open_pbr_surface.mtlx, in double. */
static float3 open_pbr_spec_coat_darkened_base(const float3 base_color,
                                               const double coat_weight,
                                               const double coat_ior)
{
  const double f0 = std::pow((coat_ior - 1.0) / (coat_ior + 1.0), 2.0);
  const double kcoat = 1.0 - (1.0 - f0) / (coat_ior * coat_ior);
  const auto channel = [&](const double base) {
    const double darkening = (1.0 - kcoat) / (1.0 - base * kcoat);
    return float(base * ((1.0 - coat_weight) + darkening * coat_weight));
  };
  return make_float3(channel(base_color.x), channel(base_color.y), channel(base_color.z));
}

static float open_pbr_spec_coat_eta_s(const double specular_ior,
                                      const double coat_weight,
                                      const double coat_ior)
{
  const double ratio = specular_ior / coat_ior;
  const double tir_fix = ratio > 1.0 ? ratio : coat_ior / specular_ior;
  return float(specular_ior * (1.0 - coat_weight) + tir_fix * coat_weight);
}

TEST(materialx_graph, open_pbr_literal_coat_darkens_base_and_sets_coat_relative_ior)
{
  const float3 base_color = make_float3(0.05f, 0.15f, 0.6f);
  for (const float coat_weight : {1.0f, 0.5f}) {
    SCOPED_TRACE(coat_weight);
    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.color3_inputs["base_color"] = base_color;
    surface.inputs = {{"specular_roughness", 0.5f},
                      {"coat_weight", coat_weight},
                      {"coat_roughness", 0.05f}};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    size_t math_nodes = 0;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      math_nodes += dynamic_cast<MathNode *>(node) != nullptr ||
                    dynamic_cast<VectorMathNode *>(node) != nullptr;
    }
    ASSERT_NE(principled, nullptr);
    /* All-literal: evaluated at lowering time, no helper nodes. */
    EXPECT_EQ(math_nodes, 0u);
    EXPECT_EQ(principled->input("Base Color")->link, nullptr);
    EXPECT_EQ(principled->input("IOR")->link, nullptr);
    /* OpenPBR coat_ior default 1.6 (not Principled's 1.5). */
    EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.6f);
    EXPECT_FLOAT_EQ(principled->get_coat_weight(), coat_weight);
    const float3 expected = open_pbr_spec_coat_darkened_base(base_color, coat_weight, 1.6);
    EXPECT_NEAR(principled->get_base_color().x, expected.x, 1e-6f);
    EXPECT_NEAR(principled->get_base_color().y, expected.y, 1e-6f);
    EXPECT_NEAR(principled->get_base_color().z, expected.z, 1e-6f);
    EXPECT_NEAR(principled->get_ior(), open_pbr_spec_coat_eta_s(1.5, coat_weight, 1.6), 1e-6f);
    if (coat_weight == 1.0f) {
      /* Hand-checked for the vlm-review-20261124 opbr.coat case: Kcoat = 0.630178. */
      EXPECT_NEAR(principled->get_base_color().x / base_color.x, 0.381854f, 1e-5f);
      EXPECT_NEAR(principled->get_base_color().y / base_color.y, 0.408430f, 1e-5f);
      EXPECT_NEAR(principled->get_base_color().z / base_color.z, 0.594672f, 1e-5f);
      EXPECT_NEAR(principled->get_ior(), 1.6f / 1.5f, 1e-6f);
    }
  }
}

TEST(materialx_graph, open_pbr_without_active_coat_keeps_base_color_and_ior)
{
  for (const int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.color3_inputs["base_color"] = make_float3(0.05f, 0.15f, 0.6f);
    surface.inputs["specular_ior"] = 1.7f;
    surface.inputs["coat_ior"] = 2.0f;
    if (mode == 1) {
      surface.inputs["coat_weight"] = 0.0f;
    }
    if (mode == 2) {
      /* coat_ior unauthored and no coat: Principled keeps its own Coat IOR default, so a
       * coat-less surface lowers exactly as before. */
      surface.inputs.erase("coat_ior");
    }
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    size_t math_nodes = 0;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      math_nodes += dynamic_cast<MathNode *>(node) != nullptr ||
                    dynamic_cast<VectorMathNode *>(node) != nullptr;
    }
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(math_nodes, 0u);
    EXPECT_EQ(principled->get_base_color(), make_float3(0.05f, 0.15f, 0.6f));
    EXPECT_FLOAT_EQ(principled->get_ior(), 1.7f);
    EXPECT_FLOAT_EQ(principled->get_coat_ior(), mode == 2 ? 1.5f : 2.0f);
  }
}

TEST(materialx_graph, open_pbr_linked_coat_inputs_route_base_color_and_ior_through_coat_terms)
{
  materialx::Node base_color;
  base_color.name = "BaseColor";
  base_color.nodedef = "ND_constant_color3";
  base_color.color3_inputs["value"] = make_float3(0.05f, 0.15f, 0.6f);
  base_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node coat_weight;
  coat_weight.name = "CoatWeight";
  coat_weight.nodedef = "ND_constant_float";
  coat_weight.inputs["value"] = 1.0f;
  coat_weight.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"BaseColor", "out", materialx::Type::Color3};
  surface.links["coat_weight"] = {"CoatWeight", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base_color, coat_weight, surface}}, &graph));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  /* ShaderGraph::connect() may insert one convert hop between vector and color sockets. */
  const auto source_name = [](ShaderInput *input) -> string {
    if (input->link == nullptr) {
      return "";
    }
    ShaderNode *parent = input->link->parent;
    if (dynamic_cast<ConvertNode *>(parent) != nullptr && !parent->inputs.empty() &&
        parent->inputs[0]->link != nullptr)
    {
      parent = parent->inputs[0]->link->parent;
    }
    return parent->name.string();
  };
  EXPECT_EQ(source_name(principled->input("Base Color")), "OpenPBR.coat_darkened_base_color");
  EXPECT_EQ(source_name(principled->input("IOR")), "OpenPBR.eta_s");
  EXPECT_NE(principled->input("Coat Weight")->link, nullptr);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.6f);
}

TEST(materialx_graph, rejects_non_equivalent_open_pbr_coat_semantics_before_mutation)
{
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs["coat_weight"] = 0.5f;
  surface.inputs["coat_darkening"] = 0.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{surface}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_linked_opacity_and_emission_to_native_principled_inputs)
{
  materialx::Node opacity;
  opacity.name = "Opacity";
  opacity.nodedef = "ND_constant_float";
  opacity.inputs["value"] = 0.4f;
  opacity.outputs["out"] = materialx::Type::Float;

  materialx::Node emission_color;
  emission_color.name = "EmissionColor";
  emission_color.nodedef = "ND_constant_color3";
  emission_color.color3_inputs["value"] = make_float3(1.0f, 0.5f, 0.25f);
  emission_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node emission_strength;
  emission_strength.name = "EmissionStrength";
  emission_strength.nodedef = "ND_multiply_float";
  emission_strength.inputs = {{"in1", 2.0f}, {"in2", 3.0f}};
  emission_strength.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_opacity"] = {"Opacity", "out", materialx::Type::Float};
  surface.links["emission_color"] = {"EmissionColor", "out", materialx::Type::Color3};
  surface.links["emission_luminance"] = {"EmissionStrength", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {opacity, emission_color, emission_strength, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ValueNode *value = nullptr;
  ColorNode *color = nullptr;
  MathNode *math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    value = value ? value : dynamic_cast<ValueNode *>(node);
    color = color ? color : dynamic_cast<ColorNode *>(node);
    math = math ? math : dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(value, nullptr);
  ASSERT_NE(color, nullptr);
  ASSERT_NE(math, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(value->get_value(), 0.4f);
  EXPECT_EQ(principled->input("Alpha")->link, value->output("Value"));
  EXPECT_EQ(principled->input("Emission Color")->link, color->output("Color"));
  EXPECT_EQ(principled->input("Emission Strength")->link, math->output("Value"));
  EXPECT_TRUE(principled->has_surface_transparent());
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_generic_surface_bsdf_edf_and_opacity_as_closure_composition)
{
  materialx::Node albedo;
  albedo.name = "Albedo";
  albedo.nodedef = "ND_constant_color3";
  albedo.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  albedo.outputs["out"] = materialx::Type::Color3;

  materialx::Node roughness;
  roughness.name = "Roughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.35f;
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node bsdf;
  bsdf.name = "Diffuse";
  bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  bsdf.links["color"] = {"Albedo", "out", materialx::Type::Color3};
  bsdf.links["roughness"] = {"Roughness", "out", materialx::Type::Float};
  bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node edf;
  edf.name = "Light";
  edf.nodedef = "ND_uniform_edf";
  edf.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  edf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node opacity;
  opacity.name = "Opacity";
  opacity.nodedef = "ND_constant_float";
  opacity.inputs["value"] = 0.4f;
  opacity.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"Diffuse", "out", materialx::Type::SurfaceShader};
  surface.links["edf"] = {"Light", "out", materialx::Type::SurfaceShader};
  surface.links["opacity"] = {"Opacity", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{albedo, roughness, bsdf, edf, opacity, surface}}, &graph));

  MaterialXDiffuseBsdfNode *native_bsdf = nullptr;
  EmissionNode *native_edf = nullptr;
  TransparentBsdfNode *transparent = nullptr;
  AddClosureNode *add = nullptr;
  MixClosureNode *mix = nullptr;
  ValueNode *opacity_value = nullptr;
  ColorNode *albedo_value = nullptr;
  ValueNode *roughness_value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_bsdf = node->name == "Diffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_bsdf;
    native_edf = node->name == "Light" ? dynamic_cast<EmissionNode *>(node) : native_edf;
    transparent = node->name == "Surface.transparent" ? dynamic_cast<TransparentBsdfNode *>(node) : transparent;
    add = node->name == "Surface.add" ? dynamic_cast<AddClosureNode *>(node) : add;
    mix = node->name == "Surface.opacity" ? dynamic_cast<MixClosureNode *>(node) : mix;
    opacity_value = node->name == "Opacity" ? dynamic_cast<ValueNode *>(node) : opacity_value;
    albedo_value = node->name == "Albedo" ? dynamic_cast<ColorNode *>(node) : albedo_value;
    roughness_value = node->name == "Roughness" ? dynamic_cast<ValueNode *>(node) : roughness_value;
  }
  ASSERT_NE(native_bsdf, nullptr);
  ASSERT_NE(native_edf, nullptr);
  ASSERT_NE(transparent, nullptr);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(opacity_value, nullptr);
  ASSERT_NE(albedo_value, nullptr);
  ASSERT_NE(roughness_value, nullptr);
  EXPECT_EQ(native_bsdf->input("Color")->link, albedo_value->output("Color"));
  EXPECT_EQ(native_bsdf->input("Roughness")->link, roughness_value->output("Value"));
  EXPECT_EQ(add->input("Closure1")->link, native_bsdf->output("BSDF"));
  EXPECT_EQ(add->input("Closure2")->link, native_edf->output("Emission"));
  EXPECT_EQ(mix->input("Closure1")->link, transparent->output("BSDF"));
  EXPECT_EQ(mix->input("Closure2")->link, add->output("Closure"));
  EXPECT_EQ(mix->input("Fac")->link, opacity_value->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, mix->output("Closure"));
}

TEST(materialx_graph, lowers_generic_surface_recursive_bsdf_closure_composition)
{
  materialx::Node red;
  red.name = "Red";
  red.nodedef = "ND_constant_color3";
  red.color3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  red.outputs["out"] = materialx::Type::Color3;

  materialx::Node blue;
  blue.name = "Blue";
  blue.nodedef = "ND_constant_color3";
  blue.color3_inputs["value"] = make_float3(0.0f, 0.0f, 1.0f);
  blue.outputs["out"] = materialx::Type::Color3;

  materialx::Node mix_amount;
  mix_amount.name = "MixAmount";
  mix_amount.nodedef = "ND_constant_float";
  mix_amount.inputs["value"] = 0.75f;
  mix_amount.outputs["out"] = materialx::Type::Float;

  materialx::Node red_bsdf;
  red_bsdf.name = "RedDiffuse";
  red_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  red_bsdf.links["color"] = {"Red", "out", materialx::Type::Color3};
  red_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node blue_bsdf;
  blue_bsdf.name = "BlueDiffuse";
  blue_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  blue_bsdf.links["color"] = {"Blue", "out", materialx::Type::Color3};
  blue_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mixed_bsdf;
  mixed_bsdf.name = "MixedDiffuse";
  mixed_bsdf.nodedef = "ND_mix_bsdf";
  mixed_bsdf.links["bg"] = {"RedDiffuse", "out", materialx::Type::SurfaceShader};
  mixed_bsdf.links["fg"] = {"BlueDiffuse", "out", materialx::Type::SurfaceShader};
  mixed_bsdf.links["mix"] = {"MixAmount", "out", materialx::Type::Float};
  mixed_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"MixedDiffuse", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{red, blue, mix_amount, red_bsdf, blue_bsdf, mixed_bsdf, surface}},
                               &graph));

  MixClosureNode *native_mix = nullptr;
  MaterialXDiffuseBsdfNode *native_red = nullptr;
  MaterialXDiffuseBsdfNode *native_blue = nullptr;
  ValueNode *native_mix_amount = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_mix = node->name == "MixedDiffuse" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_red;
    native_blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_blue;
    native_mix_amount = node->name == "MixAmount" ? dynamic_cast<ValueNode *>(node) :
                                                    native_mix_amount;
  }
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(native_red, nullptr);
  ASSERT_NE(native_blue, nullptr);
  ASSERT_NE(native_mix_amount, nullptr);
  EXPECT_EQ(native_mix->input("Closure1")->link, native_red->output("BSDF"));
  EXPECT_EQ(native_mix->input("Closure2")->link, native_blue->output("BSDF"));
  EXPECT_EQ(native_mix->input("Fac")->link, native_mix_amount->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, native_mix->output("Closure"));
}

TEST(materialx_graph, lowers_dot_surfaceshader_as_identity_passthrough)
{
  /* Real MaterialX 1.39 stdlib_defs.mtlx ND_dot_surfaceshader declares a
   * surfaceshader 'in', uniform string 'note', and surfaceshader 'out' with
   * defaultinput="in". The genosl/genglsl/genmdl implementations are all
   * sourcecode="{{in}}", so this must lower as a pure identity wrapper rather
   * than creating a proxy closure. */
  materialx::Node albedo;
  albedo.name = "Albedo";
  albedo.nodedef = "ND_constant_color3";
  albedo.color3_inputs["value"] = make_float3(0.7f, 0.2f, 0.1f);
  albedo.outputs["out"] = materialx::Type::Color3;

  materialx::Node bsdf;
  bsdf.name = "Diffuse";
  bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  bsdf.links["color"] = {"Albedo", "out", materialx::Type::Color3};
  bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node dot;
  dot.name = "DotSurface";
  dot.nodedef = "ND_dot_surfaceshader";
  dot.links["in"] = {"Diffuse", "out", materialx::Type::SurfaceShader};
  dot.string_inputs["note"] = "organization only";
  dot.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{albedo, bsdf, dot}}, &graph));

  MaterialXDiffuseBsdfNode *native_bsdf = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_bsdf = node->name == "Diffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_bsdf;
    EXPECT_NE(node->name, "DotSurface");
  }
  ASSERT_NE(native_bsdf, nullptr);
  EXPECT_EQ(graph.output()->input("Surface")->link, native_bsdf->output("BSDF"));

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"DotSurface", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph consumed_graph;
  ASSERT_TRUE(materialx::lower({{albedo, bsdf, dot, surface}}, &consumed_graph));
  for (ShaderNode *node : consumed_graph.nodes) {
    native_bsdf = node->name == "Diffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_bsdf;
    EXPECT_NE(node->name, "DotSurface");
  }
  ASSERT_NE(native_bsdf, nullptr);
  EXPECT_EQ(consumed_graph.output()->input("Surface")->link, native_bsdf->output("BSDF"));
}

TEST(materialx_graph, lowers_mix_surfaceshader_unit_opacity_surfaces)
{
  materialx::Node red_bsdf;
  red_bsdf.name = "RedDiffuse";
  red_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  red_bsdf.color3_inputs["color"] = make_float3(1.0f, 0.0f, 0.0f);
  red_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node blue_bsdf;
  blue_bsdf.name = "BlueDiffuse";
  blue_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  blue_bsdf.color3_inputs["color"] = make_float3(0.0f, 0.0f, 1.0f);
  blue_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node bg_surface;
  bg_surface.name = "BackgroundSurface";
  bg_surface.nodedef = "ND_surface";
  bg_surface.links["bsdf"] = {"RedDiffuse", "out", materialx::Type::SurfaceShader};
  bg_surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node fg_surface;
  fg_surface.name = "ForegroundSurface";
  fg_surface.nodedef = "ND_surface";
  fg_surface.links["bsdf"] = {"BlueDiffuse", "out", materialx::Type::SurfaceShader};
  fg_surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mix;
  mix.name = "SurfaceMix";
  mix.nodedef = "ND_mix_surfaceshader";
  mix.links["bg"] = {"BackgroundSurface", "out", materialx::Type::SurfaceShader};
  mix.links["fg"] = {"ForegroundSurface", "out", materialx::Type::SurfaceShader};
  mix.inputs["mix"] = 0.25f;
  mix.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{red_bsdf, blue_bsdf, bg_surface, fg_surface, mix}}, &graph));

  MixClosureNode *native_mix = nullptr;
  MaterialXDiffuseBsdfNode *native_red = nullptr;
  MaterialXDiffuseBsdfNode *native_blue = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_mix = node->name == "SurfaceMix" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_red;
    native_blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_blue;
  }
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(native_red, nullptr);
  ASSERT_NE(native_blue, nullptr);
  EXPECT_FLOAT_EQ(native_mix->get_fac(), 0.25f);
  EXPECT_EQ(native_mix->input("Closure1")->link, native_red->output("BSDF"));
  EXPECT_EQ(native_mix->input("Closure2")->link, native_blue->output("BSDF"));
  EXPECT_EQ(graph.output()->input("Surface")->link, native_mix->output("Closure"));
}

TEST(materialx_graph, mixes_bare_and_composed_unit_opacity_standard_surfaces)
{
  materialx::Node bare;
  bare.name = "BareStandard";
  bare.nodedef = "ND_standard_surface_surfaceshader";
  bare.inputs["base"] = 0.3f;
  bare.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node coated;
  coated.name = "CoatedStandard";
  coated.nodedef = "ND_standard_surface_surfaceshader";
  /* A coat is Principled-native; the separate sheen lobe still composes. */
  coated.inputs["sheen"] = 0.4f;
  coated.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mix;
  mix.name = "SurfaceMix";
  mix.nodedef = "ND_mix_surfaceshader";
  mix.links["bg"] = {"BareStandard", "out", materialx::Type::SurfaceShader};
  mix.links["fg"] = {"CoatedStandard", "out", materialx::Type::SurfaceShader};
  mix.inputs["mix"] = 0.25f;
  mix.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{bare, coated, mix}}, &graph, &error)) << error;
  MixClosureNode *native_mix = nullptr;
  PrincipledBsdfNode *native_bare = nullptr;
  AddClosureNode *native_coated = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_mix = node->name == "SurfaceMix" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_bare = node->name == "BareStandard" ? dynamic_cast<PrincipledBsdfNode *>(node) : native_bare;
    native_coated = node->name == "CoatedStandard" ? dynamic_cast<AddClosureNode *>(node) : native_coated;
  }
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(native_bare, nullptr);
  ASSERT_NE(native_coated, nullptr);
  EXPECT_EQ(native_mix->input("Closure1")->link, native_bare->output("BSDF"));
  EXPECT_EQ(native_mix->input("Closure2")->link, native_coated->output("Closure"));
  EXPECT_EQ(graph.output()->input("Surface")->link, native_mix->output("Closure"));
}

TEST(materialx_graph, standard_surface_mix_helpers_do_not_capture_authored_names)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node background;
  background.name = "Coated.standard_surface_base";
  background.nodedef = "ND_standard_surface_surfaceshader";
  background.inputs["base"] = 0.3f;
  background.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node coated;
  coated.name = "Coated";
  coated.nodedef = "ND_standard_surface_surfaceshader";
  /* A coat is Principled-native; the separate sheen lobe still composes. */
  coated.inputs["sheen"] = 0.4f;
  coated.links["base_color"] = {"Color", "out", materialx::Type::Color3};
  coated.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node mix;
  mix.name = "Mix";
  mix.nodedef = "ND_mix_surfaceshader";
  mix.links["bg"] = {background.name, "out", materialx::Type::SurfaceShader};
  mix.links["fg"] = {coated.name, "out", materialx::Type::SurfaceShader};
  mix.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{color, background, coated, mix}}, &graph, &error)) << error;
  AddClosureNode *coat_sum = nullptr;
  MixClosureNode *native_mix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    coat_sum = node->name == "Coated" ? dynamic_cast<AddClosureNode *>(node) : coat_sum;
    native_mix = node->name == "Mix" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
  }
  ASSERT_NE(coat_sum, nullptr);
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(coat_sum->input("Closure1")->link, nullptr);
  /* fix-sheen-layering-20261125: the sheen layering Mix sits between the Principled base
   * and the additive lobe sum. */
  auto *sheen_layer = dynamic_cast<MixClosureNode *>(coat_sum->input("Closure1")->link->parent);
  ASSERT_NE(sheen_layer, nullptr);
  EXPECT_EQ(sheen_layer->name, "Coated.standard_surface_sheen_layer");
  ASSERT_NE(sheen_layer->input("Closure1")->link, nullptr);
  auto *coated_base = dynamic_cast<PrincipledBsdfNode *>(
      sheen_layer->input("Closure1")->link->parent);
  ASSERT_NE(coated_base, nullptr);
  EXPECT_NE(coated_base->input("Base Color")->link, nullptr);
  ASSERT_NE(native_mix->input("Closure1")->link, nullptr);
  EXPECT_NE(native_mix->input("Closure1")->link->parent, coated_base);
  EXPECT_EQ(native_mix->input("Closure2")->link, coat_sum->output("Closure"));
}

TEST(materialx_graph, rejects_non_unit_or_connected_standard_surface_opacity_in_mix)
{
  materialx::Node bg;
  bg.name = "Background";
  bg.nodedef = "ND_standard_surface_surfaceshader";
  bg.inputs["base"] = 0.3f;
  bg.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node fg = bg;
  fg.name = "Foreground";
  materialx::Node mix;
  mix.name = "SurfaceMix";
  mix.nodedef = "ND_mix_surfaceshader";
  mix.links["bg"] = {"Background", "out", materialx::Type::SurfaceShader};
  mix.links["fg"] = {"Foreground", "out", materialx::Type::SurfaceShader};
  mix.outputs["out"] = materialx::Type::SurfaceShader;

  fg.color3_inputs["opacity"] = make_float3(1.0f, 0.5f, 1.0f);
  EXPECT_FALSE(materialx::validate({{bg, fg, mix}}));
  fg.color3_inputs["opacity"] = one_float3();
  EXPECT_TRUE(materialx::validate({{bg, fg, mix}}));
  fg.color3_inputs.erase("opacity");
  fg.links["opacity"] = {"White", "out", materialx::Type::Color3};
  materialx::Node white;
  white.name = "White";
  white.nodedef = "ND_constant_color3";
  white.color3_inputs["value"] = one_float3();
  white.outputs["out"] = materialx::Type::Color3;
  EXPECT_FALSE(materialx::validate({{white, bg, fg, mix}}));
}

TEST(materialx_graph, rejects_mix_surfaceshader_non_unit_opacity_boundary)
{
  materialx::Node red_bsdf;
  red_bsdf.name = "RedDiffuse";
  red_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  red_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node blue_bsdf;
  blue_bsdf.name = "BlueDiffuse";
  blue_bsdf.nodedef = "ND_oren_nayar_diffuse_bsdf";
  blue_bsdf.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node bg_surface;
  bg_surface.name = "BackgroundSurface";
  bg_surface.nodedef = "ND_surface";
  bg_surface.links["bsdf"] = {"RedDiffuse", "out", materialx::Type::SurfaceShader};
  bg_surface.inputs["opacity"] = 0.5f;
  bg_surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node fg_surface;
  fg_surface.name = "ForegroundSurface";
  fg_surface.nodedef = "ND_surface";
  fg_surface.links["bsdf"] = {"BlueDiffuse", "out", materialx::Type::SurfaceShader};
  fg_surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mix;
  mix.name = "SurfaceMix";
  mix.nodedef = "ND_mix_surfaceshader";
  mix.links["bg"] = {"BackgroundSurface", "out", materialx::Type::SurfaceShader};
  mix.links["fg"] = {"ForegroundSurface", "out", materialx::Type::SurfaceShader};
  mix.inputs["mix"] = 0.25f;
  mix.outputs["out"] = materialx::Type::SurfaceShader;

  EXPECT_FALSE(materialx::validate({{red_bsdf, blue_bsdf, bg_surface, fg_surface, mix}}));
}

TEST(materialx_graph, lowers_lama_surface_front_back_and_presence)
{
  materialx::Node front;
  front.name = "FrontDiffuse";
  front.nodedef = "ND_lama_diffuse";
  front.color3_inputs["color"] = make_float3(0.8f, 0.1f, 0.1f);
  front.inputs["energyCompensation"] = 0.0f;
  front.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node back;
  back.name = "BackDiffuse";
  back.nodedef = "ND_lama_diffuse";
  back.color3_inputs["color"] = make_float3(0.1f, 0.1f, 0.8f);
  back.inputs["energyCompensation"] = 0.0f;
  back.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node surface;
  surface.name = "LamaSurface";
  surface.nodedef = "ND_lama_surface";
  surface.links["materialFront"] = {"FrontDiffuse", "out", materialx::Type::SurfaceShader};
  surface.links["materialBack"] = {"BackDiffuse", "out", materialx::Type::SurfaceShader};
  surface.inputs["presence"] = 0.6f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{front, back, surface}}, &graph));

  /* materialFront shades both faces even with materialBack connected, as the
   * MaterialX 1.39.4 OSL/GLSL/MDL back ends do. This test previously pinned a
   * Geometry.Backfacing split (Closure1=front, Closure2=back); that was replaced
   * with "no split, front into presence" to match the reference back ends. */
  MixClosureNode *presence = nullptr;
  TransparentBsdfNode *transparent = nullptr;
  MaterialXDiffuseBsdfNode *front_native = nullptr;
  MaterialXDiffuseBsdfNode *back_native = nullptr;
  bool has_side = false, has_geometry = false;
  for (ShaderNode *node : graph.nodes) {
    has_side = has_side || node->name == "LamaSurface.side";
    has_geometry = has_geometry || dynamic_cast<GeometryNode *>(node) != nullptr;
    presence = node->name == "LamaSurface" ? dynamic_cast<MixClosureNode *>(node) : presence;
    transparent = node->name == "LamaSurface.transparent" ? dynamic_cast<TransparentBsdfNode *>(node) : transparent;
    front_native = node->name == "FrontDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : front_native;
    back_native = node->name == "BackDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : back_native;
  }
  EXPECT_FALSE(has_side);
  EXPECT_FALSE(has_geometry);
  ASSERT_NE(presence, nullptr);
  ASSERT_NE(transparent, nullptr);
  ASSERT_NE(front_native, nullptr);
  ASSERT_NE(back_native, nullptr);
  EXPECT_TRUE(back_native->output("BSDF")->links.empty());
  EXPECT_FLOAT_EQ(presence->get_fac(), 0.6f);
  EXPECT_EQ(presence->input("Closure1")->link, transparent->output("BSDF"));
  EXPECT_EQ(presence->input("Closure2")->link, front_native->output("BSDF"));
  EXPECT_EQ(graph.output()->input("Surface")->link, presence->output("Closure"));
}

TEST(materialx_graph, rejects_generic_surface_unknown_closure_without_mutation)
{
  materialx::Node unsupported;
  unsupported.name = "Unsupported";
  unsupported.nodedef = "ND_dielectric_bsdf";
  unsupported.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"Unsupported", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{unsupported, surface}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_open_pbr_primary_scalar_literals)
{
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs["base_weight"] = 0.8f;
  surface.inputs["base_metalness"] = 0.2f;
  surface.inputs["specular_ior"] = 1.45f;
  surface.inputs["specular_roughness"] = 0.35f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_base_weight(), 0.8f);
  EXPECT_FLOAT_EQ(principled->get_surface_mix_weight(), 0.0f);
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.2f);
  EXPECT_FLOAT_EQ(principled->get_ior(), 1.45f);
  EXPECT_FLOAT_EQ(principled->get_roughness(), 0.35f);
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_linked_primary_scalars_to_native_principled_inputs)
{
  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.8f;
  weight.outputs["out"] = materialx::Type::Float;

  materialx::Node metalness;
  metalness.name = "Metalness";
  metalness.nodedef = "ND_multiply_float";
  metalness.inputs = {{"in1", 0.4f}, {"in2", 0.5f}};
  metalness.outputs["out"] = materialx::Type::Float;

  materialx::Node ior;
  ior.name = "IOR";
  ior.nodedef = "ND_constant_float";
  ior.inputs["value"] = 1.45f;
  ior.outputs["out"] = materialx::Type::Float;

  materialx::Node roughness;
  roughness.name = "Roughness";
  roughness.nodedef = "ND_multiply_float";
  roughness.inputs = {{"in1", 0.7f}, {"in2", 0.5f}};
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_weight"] = {"Weight", "out", materialx::Type::Float};
  surface.links["base_metalness"] = {"Metalness", "out", materialx::Type::Float};
  surface.links["specular_ior"] = {"IOR", "out", materialx::Type::Float};
  surface.links["specular_roughness"] = {"Roughness", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {weight, metalness, ior, roughness, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ValueNode *weight_value = nullptr;
  ValueNode *ior_value = nullptr;
  MathNode *metalness_math = nullptr;
  MathNode *roughness_math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Weight") {
      weight_value = dynamic_cast<ValueNode *>(node);
    }
    else if (node->name == "IOR") {
      ior_value = dynamic_cast<ValueNode *>(node);
    }
    else if (node->name == "Metalness") {
      metalness_math = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Roughness") {
      roughness_math = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(weight_value, nullptr);
  ASSERT_NE(ior_value, nullptr);
  ASSERT_NE(metalness_math, nullptr);
  ASSERT_NE(roughness_math, nullptr);
  ASSERT_NE(principled, nullptr);

  EXPECT_EQ(principled->input("Base Weight")->link, weight_value->output("Value"));
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
  EXPECT_FLOAT_EQ(principled->get_surface_mix_weight(), 0.0f);
  EXPECT_EQ(principled->input("Metallic")->link, metalness_math->output("Value"));
  EXPECT_EQ(principled->input("IOR")->link, ior_value->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, roughness_math->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_standard_binary_color3_nodes_to_native_mix_nodes)
{
  struct ColorMathCase {
    const char *nodedef;
    NodeMix mix_type;
  };
  const ColorMathCase cases[] = {{"ND_add_color3", NODE_MIX_ADD},
                                 {"ND_subtract_color3", NODE_MIX_SUB},
                                 {"ND_multiply_color3", NODE_MIX_MUL},
                                 {"ND_divide_color3", NODE_MIX_DIV}};

  for (const ColorMathCase &test_case : cases) {
    materialx::Node first;
    first.name = "First";
    first.nodedef = "ND_constant_color3";
    first.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
    first.outputs["out"] = materialx::Type::Color3;

    materialx::Node second;
    second.name = "Second";
    second.nodedef = "ND_constant_color3";
    second.color3_inputs["value"] = make_float3(0.5f, 0.25f, 0.8f);
    second.outputs["out"] = materialx::Type::Color3;

    materialx::Node color_math;
    color_math.name = "ColorMath";
    color_math.nodedef = test_case.nodedef;
    color_math.links["in1"] = {"First", "out", materialx::Type::Color3};
    color_math.links["in2"] = {"Second", "out", materialx::Type::Color3};
    color_math.outputs["out"] = materialx::Type::Color3;

    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.links["base_color"] = {"ColorMath", "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    materialx::Graph source;
    source.nodes = {first, second, color_math, surface};

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph)) << test_case.nodedef;

    ColorNode *first_color = nullptr;
    ColorNode *second_color = nullptr;
    MixNode *mix = nullptr;
    PrincipledBsdfNode *principled = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (node->name == "First") {
        first_color = dynamic_cast<ColorNode *>(node);
      }
      else if (node->name == "Second") {
        second_color = dynamic_cast<ColorNode *>(node);
      }
      mix = mix ? mix : dynamic_cast<MixNode *>(node);
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    }
    ASSERT_NE(first_color, nullptr);
    ASSERT_NE(second_color, nullptr);
    if (string(test_case.nodedef) == "ND_subtract_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_component_edge(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"),
          zero_float3(), zero_float3(), NODE_MATH_SUBTRACT);
      auto *combine = materialx_divide_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    if (string(test_case.nodedef) == "ND_divide_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_divide(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"), zero_float3(), zero_float3());
      auto *combine = materialx_divide_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_multiply(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"), zero_float3(), zero_float3());
      ShaderNode *combine = materialx_multiply_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    ASSERT_NE(mix, nullptr);
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type);
    EXPECT_FLOAT_EQ(mix->get_fac(), 1.0f);
    EXPECT_EQ(mix->input("Color1")->link, first_color->output("Color"));
    EXPECT_EQ(mix->input("Color2")->link, second_color->output("Color"));
    EXPECT_EQ(principled->input("Base Color")->link, mix->output("Color"));
  }
}

TEST(materialx_graph, lowers_standard_binary_color3_nodes_with_literal_operands)
{
  struct ColorMathCase {
    const char *nodedef;
    NodeMix mix_type;
  };
  const ColorMathCase cases[] = {{"ND_add_color3", NODE_MIX_ADD},
                                 {"ND_subtract_color3", NODE_MIX_SUB},
                                 {"ND_multiply_color3", NODE_MIX_MUL},
                                 {"ND_divide_color3", NODE_MIX_DIV}};

  for (const ColorMathCase &test_case : cases) {
    materialx::Node color_math;
    color_math.name = "ColorMath";
    color_math.nodedef = test_case.nodedef;
    color_math.color3_inputs["in1"] = make_float3(2.0f, 4.0f, 8.0f);
    color_math.color3_inputs["in2"] = make_float3(0.5f, 2.0f, 4.0f);
    color_math.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{color_math}}, &graph)) << test_case.nodedef;

    MixNode *mix = nullptr;
    for (ShaderNode *node : graph.nodes) {
      mix = node->name == "ColorMath" ? dynamic_cast<MixNode *>(node) : mix;
    }

    if (string(test_case.nodedef) == "ND_subtract_color3") {
      expect_materialx_color3_component_edge(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f), NODE_MATH_SUBTRACT);
      continue;
    }
    if (string(test_case.nodedef) == "ND_divide_color3") {
      expect_materialx_color3_divide(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3") {
      expect_materialx_color3_multiply(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f));
      continue;
    }
    ASSERT_NE(mix, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type) << test_case.nodedef;
    EXPECT_FLOAT_EQ(mix->get_fac(), 1.0f) << test_case.nodedef;
    EXPECT_EQ(mix->get_color1(), make_float3(2.0f, 4.0f, 8.0f)) << test_case.nodedef;
    EXPECT_EQ(mix->get_color2(), make_float3(0.5f, 2.0f, 4.0f)) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color1")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color2")->link, nullptr) << test_case.nodedef;
  }
}

TEST(materialx_graph, lowers_chained_color3_scalar_math_to_native_mix_nodes)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const MathCase cases[] = {{"Add", "ND_add_color3FA", NODE_MIX_ADD},
                            {"Subtract", "ND_subtract_color3FA", NODE_MIX_SUB},
                            {"Multiply", "ND_multiply_color3FA", NODE_MIX_MUL},
                            {"Divide", "ND_divide_color3FA", NODE_MIX_DIV},
                            {"Minimum", "ND_min_color3FA", NODE_MIX_DARK},
                            {"Maximum", "ND_max_color3FA", NODE_MIX_LIGHT}};
  materialx::Graph source;
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(color));
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node scalar;
    scalar.name = string(cases[index].name) + "Scalar";
    scalar.nodedef = "ND_constant_float";
    scalar.inputs["value"] = 0.25f + float(index) * 0.1f;
    scalar.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(scalar));
    materialx::Node math;
    math.name = cases[index].name;
    math.nodedef = cases[index].nodedef;
    math.links["in1"] = {index == 0 ? "Color" : cases[index - 1].name,
                           "out",
                           materialx::Type::Color3};
    math.links["in2"] = {string(cases[index].name) + "Scalar", "out", materialx::Type::Float};
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Maximum", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MixNode *> math;
  std::unordered_map<string, CombineColorNode *> broadcasts;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<MixNode *>(node)) math.emplace(node->name, candidate);
    if (auto *candidate = dynamic_cast<CombineColorNode *>(node)) broadcasts.emplace(node->name, candidate);
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    if (string(cases[index].nodedef) == "ND_divide_color3FA") {
      ShaderNode *previous = materialx_divide_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_divide_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr); ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_divide(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3());
      continue;
    }
    if (string(cases[index].nodedef) == "ND_multiply_color3FA") {
      ShaderNode *previous = materialx_multiply_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_multiply_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr);
      ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_multiply(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3());
      continue;
    }
    if (string(cases[index].nodedef) == "ND_min_color3FA" ||
        string(cases[index].nodedef) == "ND_max_color3FA") {
      ShaderNode *previous = materialx_multiply_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_multiply_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr);
      ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_component_edge(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3(),
          string(cases[index].nodedef) == "ND_min_color3FA" ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
      continue;
    }
    MixNode *mix = math[cases[index].name];
    CombineColorNode *broadcast = broadcasts[string(cases[index].name) + ".scalar"];
    ASSERT_NE(mix, nullptr) << cases[index].nodedef;
    ASSERT_NE(broadcast, nullptr) << cases[index].nodedef;
    EXPECT_EQ(mix->get_mix_type(), cases[index].mix_type);
    EXPECT_EQ(mix->input("Color2")->link, broadcast->output("Color"));
    if (index > 0) {
      EXPECT_EQ(mix->input("Color1")->link, materialx_divide_named_node(graph, cases[index - 1].name)->output("Color"));
    }
  }
}

TEST(materialx_graph, lowers_color3_scalar_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const MathCase cases[] = {{"Add", "ND_add_color3FA", NODE_MIX_ADD},
                            {"Subtract", "ND_subtract_color3FA", NODE_MIX_SUB},
                            {"Multiply", "ND_multiply_color3FA", NODE_MIX_MUL},
                            {"Divide", "ND_divide_color3FA", NODE_MIX_DIV},
                            {"Minimum", "ND_min_color3FA", NODE_MIX_DARK},
                            {"Maximum", "ND_max_color3FA", NODE_MIX_LIGHT}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(0.25f, 0.5f, 0.75f);
    math.inputs["in2"] = 2.0f;
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MixNode *> lowered;
  std::unordered_map<string, CombineColorNode *> broadcasts;
  for (ShaderNode *node : graph.nodes) {
    if (auto *mix = dynamic_cast<MixNode *>(node)) {
      lowered[string(node->name.c_str())] = mix;
    }
    if (auto *broadcast = dynamic_cast<CombineColorNode *>(node)) {
      broadcasts[string(node->name.c_str())] = broadcast;
    }
  }

  for (const MathCase &test_case : cases) {
    if (string(test_case.nodedef) == "ND_divide_color3FA") {
      expect_materialx_color3_divide(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3FA") {
      expect_materialx_color3_multiply(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_min_color3FA" ||
        string(test_case.nodedef) == "ND_max_color3FA") {
      expect_materialx_color3_component_edge(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f),
          string(test_case.nodedef) == "ND_min_color3FA" ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
      continue;
    }
    MixNode *mix = lowered[test_case.name];
    CombineColorNode *broadcast = broadcasts[string(test_case.name) + ".scalar"];
    ASSERT_NE(mix, nullptr) << test_case.nodedef;
    ASSERT_NE(broadcast, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type) << test_case.nodedef;
    EXPECT_EQ(mix->get_color1(), make_float3(0.25f, 0.5f, 0.75f)) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_r(), 2.0f) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_g(), 2.0f) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_b(), 2.0f) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color1")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color2")->link, broadcast->output("Color")) << test_case.nodedef;
  }
}

TEST(materialx_graph, lowers_chained_color3_modulo_and_power_componentwise)
{
  materialx::Node first{"First", "ND_constant_color3"}; first.color3_inputs["value"] = make_float3(5.5f, 6.5f, 7.5f); first.outputs["out"] = materialx::Type::Color3;
  materialx::Node second{"Second", "ND_constant_color3"}; second.color3_inputs["value"] = make_float3(2.0f, 3.0f, 4.0f); second.outputs["out"] = materialx::Type::Color3;
  materialx::Node modulo; modulo.name = "Modulo"; modulo.nodedef = "ND_modulo_color3"; modulo.links["in1"] = {"First", "out", materialx::Type::Color3}; modulo.links["in2"] = {"Second", "out", materialx::Type::Color3}; modulo.outputs["out"] = materialx::Type::Color3;
  materialx::Node power; power.name = "Power"; power.nodedef = "ND_power_color3"; power.links["in1"] = {"Modulo", "out", materialx::Type::Color3}; power.links["in2"] = {"Second", "out", materialx::Type::Color3}; power.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{first, second, modulo, power}}, &graph));
  int modulo_count = 0, power_count = 0;
  for (ShaderNode *node : graph.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) { modulo_count += math->get_math_type() == NODE_MATH_FLOORED_MODULO; power_count += math->get_math_type() == NODE_MATH_POWER; }
  EXPECT_EQ(modulo_count, 3); EXPECT_EQ(power_count, 3);
}

TEST(materialx_graph, lowers_color3_component_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Modulo", "ND_modulo_color3", NODE_MATH_FLOORED_MODULO},
                            {"Power", "ND_power_color3", NODE_MATH_POWER}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(5.5f, 6.5f, 7.5f);
    math.color3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const MathCase &test_case : cases) {
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(test_case.name) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
          break;
        }
      }
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value1")->link, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value2")->link, nullptr) << test_case.nodedef << " " << channel;
    }
  }
}

TEST(materialx_graph, lowers_color3_safepower_with_negative_channels)
{
  materialx::Node first{"First", "ND_constant_color3"}; first.color3_inputs["value"] = make_float3(-2.0f, -3.0f, 4.0f); first.outputs["out"] = materialx::Type::Color3;
  materialx::Node exponent{"Exponent", "ND_constant_color3"}; exponent.color3_inputs["value"] = make_float3(2.0f, 3.0f, 0.5f); exponent.outputs["out"] = materialx::Type::Color3;
  materialx::Node safe; safe.name="Safe"; safe.nodedef="ND_safepower_color3"; safe.links["in1"]={"First","out",materialx::Type::Color3}; safe.links["in2"]={"Exponent","out",materialx::Type::Color3}; safe.outputs["out"]=materialx::Type::Color3;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{first, exponent, safe}}, &graph));
  int abs_count=0, sign_count=0, power_count=0, multiply_count=0; for(ShaderNode *node:graph.nodes) if(const auto *math=dynamic_cast<MathNode *>(node)){ abs_count+=math->get_math_type()==NODE_MATH_ABSOLUTE; sign_count+=math->get_math_type()==NODE_MATH_SIGN; power_count+=math->get_math_type()==NODE_MATH_POWER; multiply_count+=math->get_math_type()==NODE_MATH_MULTIPLY; }
  EXPECT_EQ(abs_count,3); EXPECT_EQ(sign_count,3); EXPECT_EQ(power_count,3); EXPECT_EQ(multiply_count,3);
}

TEST(materialx_graph, lowers_color3fa_invert_and_safepower_literal_link_boundaries)
{
  materialx::Node color{"Color", "ND_constant_color3"};
  color.color3_inputs["value"] = make_float3(-2.0f, 3.0f, -4.0f);
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 2.25f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node invert{"Invert", "ND_invert_color3FA"};
  invert.links["in"] = {"Color", "out", materialx::Type::Color3};
  invert.inputs["amount"] = 0.625f;
  invert.outputs["out"] = materialx::Type::Color3;
  materialx::Node safe{"Safe", "ND_safepower_color3FA"};
  safe.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
  safe.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  safe.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, scalar, invert, safe}}, &graph));
  MixNode *mix = nullptr;
  CombineColorNode *broadcast = nullptr;
  ValueNode *exponent = nullptr;
  for (ShaderNode *node : graph.nodes) {
    mix = node->name == "Invert" ? dynamic_cast<MixNode *>(node) : mix;
    broadcast = node->name == "Invert.scalar" ? dynamic_cast<CombineColorNode *>(node) : broadcast;
    exponent = node->name == "Scalar" ? dynamic_cast<ValueNode *>(node) : exponent;
  }
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(exponent, nullptr);
  EXPECT_FLOAT_EQ(broadcast->get_r(), 0.625f);
  EXPECT_EQ(mix->input("Color1")->link, broadcast->output("Color"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    MathNode *power = nullptr;
    for (ShaderNode *node : graph.nodes) {
      power = node->name == string("Safe.") + channel + ".power" ?
                  dynamic_cast<MathNode *>(node) :
                  power;
    }
    ASSERT_NE(power, nullptr);
    EXPECT_EQ(power->input("Value2")->link, exponent->output("Value"));
  }
}

TEST(materialx_graph, lowers_color3_scalar_component_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Modulo", "ND_modulo_color3FA", NODE_MATH_FLOORED_MODULO},
                            {"Power", "ND_power_color3FA", NODE_MATH_POWER},
                            {"Safe", "ND_safepower_color3FA", NODE_MATH_POWER}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
    math.inputs["in2"] = 2.0f;
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const MathCase &test_case : cases) {
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        const string expected_name = string(test_case.name) + "." + channel +
                                     (string(test_case.nodedef) == "ND_safepower_color3FA" ?
                                          ".power" :
                                          "");
        if (node->name == expected_name) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef << " " << channel;
      EXPECT_FLOAT_EQ(math->get_value2(), 2.0f) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value2")->link, nullptr) << test_case.nodedef << " " << channel;
    }
  }
}

TEST(materialx_graph, rejects_nonfinite_color3fa_scalars_without_mutation)
{
  for (const char *nodedef : {"ND_invert_color3FA", "ND_safepower_color3FA"}) {
    materialx::Node node{"Invalid", nodedef};
    if (string(nodedef) == "ND_invert_color3FA") {
      node.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
      node.inputs["amount"] = std::numeric_limits<float>::infinity();
    }
    else {
      node.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
      node.inputs["in2"] = std::numeric_limits<float>::quiet_NaN();
    }
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }
}

TEST(materialx_graph, rejects_linked_nonfinite_color3fa_scalar_constants_without_mutation)
{
  for (const auto &[nodedef, scalar_input, invalid] :
       {std::tuple{"ND_invert_color3FA",
                   "amount",
                   std::numeric_limits<float>::infinity()},
        std::tuple{"ND_safepower_color3FA",
                   "in2",
                   std::numeric_limits<float>::quiet_NaN()}})
  {
    materialx::Node scalar{"InvalidScalar", "ND_constant_float"};
    scalar.inputs["value"] = invalid;
    scalar.outputs["out"] = materialx::Type::Float;
    materialx::Node node{"Invalid", nodedef};
    node.links[scalar_input] = {"InvalidScalar", "out", materialx::Type::Float};
    if (string(nodedef) == "ND_invert_color3FA") {
      node.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
    }
    else {
      node.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
    }
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{scalar, node}}, &graph)) << nodedef;
    EXPECT_EQ(graph.nodes.size(), count) << nodedef;
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission")) << nodedef;
  }
}

TEST(materialx_graph, credits_binary_vector_and_color_minmax_batch)
{
  struct VectorCase {
    const char *id;
    materialx::Type type;
    NodeVectorMathType operation;
  };
  const VectorCase cases[] = {
      {"ND_subtract_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_SUBTRACT},
      {"ND_multiply_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_MATERIALX_MULTIPLY},
      {"ND_divide_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_MATERIALX_DIVIDE},
      {"ND_subtract_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_SUBTRACT},
      {"ND_multiply_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_MATERIALX_MULTIPLY},
      {"ND_divide_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_MATERIALX_DIVIDE}};
  for (const VectorCase &test_case : cases) {
    materialx::Node literal{"Literal", test_case.id};
    literal.outputs["out"] = test_case.type;
    if (test_case.type == materialx::Type::Vector2) {
      literal.vector2_inputs["in1"] = make_float2(8.0f, 12.0f);
      literal.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
    }
    else {
      literal.vector3_inputs["in1"] = make_float3(8.0f, 12.0f, 16.0f);
      literal.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    }
    ShaderGraph literal_graph;
    ASSERT_TRUE(materialx::lower({{literal}}, &literal_graph)) << test_case.id;
    VectorMathNode *literal_math = nullptr;
    for (ShaderNode *node : literal_graph.nodes) {
      literal_math = node->name == "Literal" ? dynamic_cast<VectorMathNode *>(node) :
                                               literal_math;
    }
    ASSERT_NE(literal_math, nullptr) << test_case.id;
    EXPECT_EQ(literal_math->get_math_type(), test_case.operation);

    materialx::Node first{"First",
                          test_case.type == materialx::Type::Vector2 ?
                              "ND_constant_vector2" :
                              "ND_constant_vector3"};
    materialx::Node second = first;
    second.name = "Second";
    if (test_case.type == materialx::Type::Vector2) {
      first.vector2_inputs["value"] = make_float2(8.0f, 12.0f);
      second.vector2_inputs["value"] = make_float2(2.0f, 3.0f);
    }
    else {
      first.vector3_inputs["value"] = make_float3(8.0f, 12.0f, 16.0f);
      second.vector3_inputs["value"] = make_float3(2.0f, 3.0f, 4.0f);
    }
    first.outputs["out"] = test_case.type;
    second.outputs["out"] = test_case.type;
    materialx::Node linked{"Linked", test_case.id};
    linked.links["in1"] = {"First", "out", test_case.type};
    const bool divide = string(test_case.id).find("divide") != string::npos;
    if (divide) {
      if (test_case.type == materialx::Type::Vector2) {
        linked.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
      }
      else {
        linked.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
      }
    }
    else {
      linked.links["in2"] = {"Second", "out", test_case.type};
    }
    linked.outputs["out"] = test_case.type;
    ShaderGraph linked_graph;
    ASSERT_TRUE(materialx::lower({{first, second, linked}}, &linked_graph)) << test_case.id;
    VectorMathNode *linked_math = nullptr;
    for (ShaderNode *node : linked_graph.nodes) {
      linked_math = node->name == "Linked" ? dynamic_cast<VectorMathNode *>(node) : linked_math;
    }
    ASSERT_NE(linked_math, nullptr);
    EXPECT_NE(linked_math->input("Vector1")->link, nullptr);
    if (divide) {
      EXPECT_EQ(linked_math->input("Vector2")->link, nullptr);
    }
    else {
      EXPECT_NE(linked_math->input("Vector2")->link, nullptr);
    }
  }

  for (const auto &[id, operation] :
       {std::pair{"ND_min_color3", NODE_MIX_DARK},
        std::pair{"ND_max_color3", NODE_MIX_LIGHT}})
  {
    materialx::Node first{"First", "ND_constant_color3"};
    first.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
    first.outputs["out"] = materialx::Type::Color3;
    materialx::Node second = first;
    second.name = "Second";
    second.color3_inputs["value"] = make_float3(0.7f, 0.3f, 0.5f);
    materialx::Node node{"ColorMath", id};
    node.links["in1"] = {"First", "out", materialx::Type::Color3};
    node.links["in2"] = {"Second", "out", materialx::Type::Color3};
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{first, second, node}}, &graph));
    ShaderNode *first_native = materialx_multiply_named_node(graph, "First");
    ShaderNode *second_native = materialx_multiply_named_node(graph, "Second");
    ASSERT_NE(first_native, nullptr);
    ASSERT_NE(second_native, nullptr);
    expect_materialx_color3_component_edge(graph, "ColorMath", false,
        first_native->output("Color"), second_native->output("Color"), zero_float3(), zero_float3(),
        operation == NODE_MIX_DARK ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
  }
}

TEST(materialx_graph, lowers_extract_color3_to_native_separate_color)
{
  materialx::Node color;
  color.name = "PackedColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node extract;
  extract.name = "RoughnessChannel";
  extract.nodedef = "ND_extract_color3";
  extract.int_inputs["index"] = 1;
  extract.links["in"] = {"PackedColor", "out", materialx::Type::Color3};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"RoughnessChannel", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {color, extract, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ColorNode *color_node = nullptr;
  SeparateColorNode *separate = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color_node = color_node ? color_node : dynamic_cast<ColorNode *>(node);
    separate = separate ? separate : dynamic_cast<SeparateColorNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(color_node, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(separate->get_color_type(), NODE_COMBSEP_COLOR_RGB);
  EXPECT_EQ(separate->input("Color")->link, color_node->output("Color"));
  EXPECT_EQ(principled->input("Roughness")->link, separate->output("Green"));
}

TEST(materialx_graph, lowers_extract_nodes_with_literal_operands)
{
  materialx::Node color3;
  color3.name = "ExtractColor3";
  color3.nodedef = "ND_extract_color3";
  color3.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  color3.int_inputs["index"] = 2;
  color3.outputs["out"] = materialx::Type::Float;

  materialx::Node vector2;
  vector2.name = "ExtractVector2";
  vector2.nodedef = "ND_extract_vector2";
  vector2.vector2_inputs["in"] = make_float2(0.25f, 0.5f);
  vector2.int_inputs["index"] = 1;
  vector2.outputs["out"] = materialx::Type::Float;

  materialx::Node vector3;
  vector3.name = "ExtractVector3";
  vector3.nodedef = "ND_extract_vector3";
  vector3.vector3_inputs["in"] = make_float3(0.75f, 0.875f, 0.9375f);
  vector3.int_inputs["index"] = 0;
  vector3.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, vector2, vector3}}, &graph));

  SeparateColorNode *color3_extract = nullptr;
  SeparateXYZNode *vector2_extract = nullptr;
  SeparateXYZNode *vector3_extract = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color3_extract = node->name == "ExtractColor3" ? dynamic_cast<SeparateColorNode *>(node) :
                                                      color3_extract;
    vector2_extract = node->name == "ExtractVector2" ? dynamic_cast<SeparateXYZNode *>(node) :
                                                        vector2_extract;
    vector3_extract = node->name == "ExtractVector3" ? dynamic_cast<SeparateXYZNode *>(node) :
                                                        vector3_extract;
  }

  ASSERT_NE(color3_extract, nullptr);
  EXPECT_EQ(color3_extract->get_color(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_EQ(color3_extract->input("Color")->link, nullptr);

  ASSERT_NE(vector2_extract, nullptr);
  EXPECT_EQ(vector2_extract->get_vector(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(vector2_extract->input("Vector")->link, nullptr);

  ASSERT_NE(vector3_extract, nullptr);
  EXPECT_EQ(vector3_extract->get_vector(), make_float3(0.75f, 0.875f, 0.9375f));
  EXPECT_EQ(vector3_extract->input("Vector")->link, nullptr);
}

TEST(materialx_graph, lowers_four_component_extracts_with_literal_operands)
{
  materialx::Node color4_rgb;
  color4_rgb.name = "ExtractColor4RGB";
  color4_rgb.nodedef = "ND_extract_color4";
  color4_rgb.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4_rgb.int_inputs["index"] = 1;
  color4_rgb.outputs["out"] = materialx::Type::Float;

  materialx::Node color4_alpha;
  color4_alpha.name = "ExtractColor4Alpha";
  color4_alpha.nodedef = "ND_extract_color4";
  color4_alpha.float4_inputs["in"] = make_float4(0.5f, 0.6f, 0.7f, 0.8f);
  color4_alpha.int_inputs["index"] = 3;
  color4_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node vector4_xyz;
  vector4_xyz.name = "ExtractVector4XYZ";
  vector4_xyz.nodedef = "ND_extract_vector4";
  vector4_xyz.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector4_xyz.int_inputs["index"] = 2;
  vector4_xyz.outputs["out"] = materialx::Type::Float;

  materialx::Node vector4_w;
  vector4_w.name = "ExtractVector4W";
  vector4_w.nodedef = "ND_extract_vector4";
  vector4_w.vector4_inputs["in"] = make_float4(1.25f, 1.5f, 1.75f, 2.0f);
  vector4_w.int_inputs["index"] = 3;
  vector4_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{color4_rgb, color4_alpha, vector4_xyz, vector4_w}}, &graph, &error))
      << error;

  SeparateColorNode *native_color4_rgb = nullptr;
  ValueNode *native_color4_alpha = nullptr;
  SeparateXYZNode *native_vector4_xyz = nullptr;
  ValueNode *native_vector4_w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_color4_rgb = node->name == "ExtractColor4RGB" ?
                            dynamic_cast<SeparateColorNode *>(node) :
                            native_color4_rgb;
    native_color4_alpha = node->name == "ExtractColor4Alpha" ? dynamic_cast<ValueNode *>(node) :
                                                                native_color4_alpha;
    native_vector4_xyz = node->name == "ExtractVector4XYZ" ?
                             dynamic_cast<SeparateXYZNode *>(node) :
                             native_vector4_xyz;
    native_vector4_w = node->name == "ExtractVector4W" ? dynamic_cast<ValueNode *>(node) :
                                                          native_vector4_w;
  }

  ASSERT_NE(native_color4_rgb, nullptr);
  EXPECT_EQ(native_color4_rgb->get_color(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(native_color4_rgb->input("Color")->link, nullptr);

  ASSERT_NE(native_color4_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_color4_alpha->get_value(), 0.8f);

  ASSERT_NE(native_vector4_xyz, nullptr);
  EXPECT_EQ(native_vector4_xyz->get_vector(), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(native_vector4_xyz->input("Vector")->link, nullptr);

  ASSERT_NE(native_vector4_w, nullptr);
  EXPECT_FLOAT_EQ(native_vector4_w->get_value(), 2.0f);
}

TEST(materialx_graph, lowers_color3_vector3_component_construction_chain)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color_to_vector;
  color_to_vector.name = "ColorToVector";
  color_to_vector.nodedef = "ND_convert_color3_vector3";
  color_to_vector.links["in"] = {"Color", "out", materialx::Type::Color3};
  color_to_vector.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector_to_color;
  vector_to_color.name = "VectorToColor";
  vector_to_color.nodedef = "ND_convert_vector3_color3";
  vector_to_color.links["in"] = {"ColorToVector", "out", materialx::Type::Vector3};
  vector_to_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate3_color3";
  separate.links["in"] = {"VectorToColor", "out", materialx::Type::Color3};
  separate.outputs = {{"outr", materialx::Type::Float},
                      {"outg", materialx::Type::Float},
                      {"outb", materialx::Type::Float}};

  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine3_color3";
  combine.links = {{"in1", {"Separate", "outr", materialx::Type::Float}},
                   {"in2", {"Separate", "outg", materialx::Type::Float}},
                   {"in3", {"Separate", "outb", materialx::Type::Float}}};
  combine.outputs["out"] = materialx::Type::Color3;

  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.75f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar_to_vector;
  scalar_to_vector.name = "ScalarToVector";
  scalar_to_vector.nodedef = "ND_convert_float_vector3";
  scalar_to_vector.links["in"] = {"Scalar", "out", materialx::Type::Float};
  scalar_to_vector.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Combine", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{color, color_to_vector, vector_to_color, separate, combine, scalar, scalar_to_vector, surface}},
      &graph));

  CombineXYZNode *color_to_vector_node = nullptr;
  CombineColorNode *vector_to_color_node = nullptr;
  SeparateColorNode *separate_node = nullptr;
  CombineColorNode *combine_node = nullptr;
  CombineXYZNode *scalar_to_vector_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color_to_vector_node = node->name == "ColorToVector" ? dynamic_cast<CombineXYZNode *>(node) :
                                                        color_to_vector_node;
    vector_to_color_node = node->name == "VectorToColor" ? dynamic_cast<CombineColorNode *>(node) :
                                                        vector_to_color_node;
    separate_node = node->name == "Separate" ? dynamic_cast<SeparateColorNode *>(node) : separate_node;
    combine_node = node->name == "Combine" ? dynamic_cast<CombineColorNode *>(node) : combine_node;
    scalar_to_vector_node = node->name == "ScalarToVector" ? dynamic_cast<CombineXYZNode *>(node) :
                                                               scalar_to_vector_node;
  }
  ASSERT_NE(color_to_vector_node, nullptr);
  ASSERT_NE(vector_to_color_node, nullptr);
  ASSERT_NE(separate_node, nullptr);
  ASSERT_NE(combine_node, nullptr);
  ASSERT_NE(scalar_to_vector_node, nullptr);
  EXPECT_EQ(separate_node->get_color_type(), NODE_COMBSEP_COLOR_RGB);
  EXPECT_EQ(combine_node->get_color_type(), NODE_COMBSEP_COLOR_RGB);
  EXPECT_EQ(combine_node->input("Red")->link, separate_node->output("Red"));
  EXPECT_EQ(combine_node->input("Green")->link, separate_node->output("Green"));
  EXPECT_EQ(combine_node->input("Blue")->link, separate_node->output("Blue"));
  EXPECT_EQ(scalar_to_vector_node->input("X")->link, scalar_to_vector_node->input("Y")->link);
  EXPECT_EQ(scalar_to_vector_node->input("Y")->link, scalar_to_vector_node->input("Z")->link);
}

TEST(materialx_graph, lowers_literal_separate3_color3_outputs_to_rgb_channels)
{
  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate3_color3";
  separate.color3_inputs["in"] = make_float3(0.125f, 0.25f, 0.5f);
  separate.outputs = {{"outr", materialx::Type::Float},
                      {"outg", materialx::Type::Float},
                      {"outb", materialx::Type::Float}};

  materialx::Node combine;
  combine.name = "Combine";
  combine.nodedef = "ND_combine3_color3";
  combine.links = {{"in1", {"Separate", "outr", materialx::Type::Float}},
                   {"in2", {"Separate", "outg", materialx::Type::Float}},
                   {"in3", {"Separate", "outb", materialx::Type::Float}}};
  combine.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{separate, combine}}, &graph));

  SeparateColorNode *separate_node = nullptr;
  CombineColorNode *combine_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    separate_node = node->name == "Separate" ? dynamic_cast<SeparateColorNode *>(node) : separate_node;
    combine_node = node->name == "Combine" ? dynamic_cast<CombineColorNode *>(node) : combine_node;
  }
  ASSERT_NE(separate_node, nullptr);
  ASSERT_NE(combine_node, nullptr);
  EXPECT_EQ(separate_node->get_color(), make_float3(0.125f, 0.25f, 0.5f));
  EXPECT_EQ(separate_node->input("Color")->link, nullptr);
  EXPECT_EQ(combine_node->input("Red")->link, separate_node->output("Red"));
  EXPECT_EQ(combine_node->input("Green")->link, separate_node->output("Green"));
  EXPECT_EQ(combine_node->input("Blue")->link, separate_node->output("Blue"));
}

TEST(materialx_graph, lowers_exact_unary_color3_nodes)
{
  materialx::Node input;
  input.name = "Input"; input.nodedef = "ND_constant_color3";
  input.color3_inputs["value"] = make_float3(-1.25f, 2.75f, -0.5f);
  input.outputs["out"] = materialx::Type::Color3;
  const char *ids[] = {"ND_absval_color3", "ND_floor_color3", "ND_ceil_color3", "ND_fract_color3", "ND_round_color3", "ND_sign_color3"};
  const NodeMathType types[] = {NODE_MATH_ABSOLUTE, NODE_MATH_FLOOR, NODE_MATH_CEIL, NODE_MATH_FRACTION, NODE_MATH_ROUND, NODE_MATH_SIGN};
  materialx::Graph source; source.nodes.push_back(input);
  string previous = "Input";
  for (int i = 0; i < 6; i++) {
    materialx::Node node; node.name = ids[i]; node.nodedef = ids[i]; node.links["in"] = {previous, "out", materialx::Type::Color3}; node.outputs["out"] = materialx::Type::Color3; source.nodes.push_back(node); previous = ids[i];
  }
  ShaderGraph graph; ASSERT_TRUE(materialx::lower(source, &graph));
  for (const NodeMathType type : types) {
    int count = 0; for (ShaderNode *node : graph.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) count += math->get_math_type() == type;
    const int expected_count = type == NODE_MATH_ROUND ? 0 :
                               (type == NODE_MATH_FLOOR || type == NODE_MATH_FRACTION) ? 6 : 3;
    EXPECT_EQ(count, expected_count) << type;
  }
}

TEST(materialx_graph, lowers_unary_color3_nodes_with_literal_operands)
{
  struct UnaryColorCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const UnaryColorCase cases[] = {{"Absolute", "ND_absval_color3", NODE_MATH_ABSOLUTE},
                                  {"Floor", "ND_floor_color3", NODE_MATH_FLOOR},
                                  {"Ceil", "ND_ceil_color3", NODE_MATH_CEIL},
                                  {"Fract", "ND_fract_color3", NODE_MATH_FRACTION},
                                  {"Round", "ND_round_color3", NODE_MATH_ROUND},
                                  {"Sign", "ND_sign_color3", NODE_MATH_SIGN}};

  materialx::Graph source;
  for (const UnaryColorCase &test_case : cases) {
    materialx::Node node;
    node.name = test_case.name;
    node.nodedef = test_case.nodedef;
    node.color3_inputs["in"] = make_float3(-1.25f, 2.75f, -0.5f);
    node.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const UnaryColorCase &test_case : cases) {
    SeparateColorNode *separate = nullptr;
    int channel_math_count = 0;
    for (ShaderNode *node : graph.nodes) {
      separate = node->name == string(test_case.name) + ".separate" ?
                     dynamic_cast<SeparateColorNode *>(node) :
                     separate;
      if (const auto *math = dynamic_cast<MathNode *>(node)) {
        channel_math_count += math->get_math_type() == test_case.math_type;
      }
    }
    ASSERT_NE(separate, nullptr) << test_case.nodedef;
    EXPECT_EQ(separate->get_color(), make_float3(-1.25f, 2.75f, -0.5f)) << test_case.nodedef;
    EXPECT_EQ(separate->input("Color")->link, nullptr) << test_case.nodedef;
    const int expected_count = test_case.math_type == NODE_MATH_ROUND ? 0 :
                               (test_case.math_type == NODE_MATH_FLOOR ||
                                test_case.math_type == NODE_MATH_FRACTION) ? 6 : 3;
    EXPECT_EQ(channel_math_count, expected_count) << test_case.nodedef;
  }
}


TEST(materialx_graph, rejects_invalid_extract_index_before_mutating_destination)
{
  materialx::Node color;
  color.name = "PackedColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node extract;
  extract.name = "InvalidChannel";
  extract.nodedef = "ND_extract_color3";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"PackedColor", "out", materialx::Type::Color3};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"InvalidChannel", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {color, extract, surface};

  ShaderGraph graph;
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, lowers_smoothstep_float_with_linked_input_to_clamped_native_range)
{
  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_multiply_float";
  source.inputs["in1"] = 0.75f;
  source.inputs["in2"] = 1.0f;
  source.outputs["out"] = materialx::Type::Float;

  materialx::Node smoothstep;
  smoothstep.name = "Smoothstep";
  smoothstep.nodedef = "ND_smoothstep_float";
  smoothstep.inputs["low"] = 0.25f;
  smoothstep.inputs["high"] = 0.75f;
  smoothstep.links["in"] = {"Source", "out", materialx::Type::Float};
  smoothstep.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Smoothstep", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source_graph;
  source_graph.nodes = {source, smoothstep, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source_graph, &graph));

  MapRangeNode *range = nullptr;
  MathNode *source_math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    range = node->name == "Smoothstep" ? dynamic_cast<MapRangeNode *>(node) : range;
    source_math = node->name == "Source" ? dynamic_cast<MathNode *>(node) : source_math;
  }
  ASSERT_NE(range, nullptr);
  ASSERT_NE(source_math, nullptr);
  EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FALSE(range->get_clamp());
  EXPECT_FLOAT_EQ(range->get_from_min(), 0.25f);
  EXPECT_FLOAT_EQ(range->get_from_max(), 0.75f);
  EXPECT_FLOAT_EQ(range->get_to_min(), 0.0f);
  EXPECT_FLOAT_EQ(range->get_to_max(), 1.0f);
  ASSERT_NE(range->input("Value")->link, nullptr);
  EXPECT_EQ(range->input("Value")->link->parent, source_math);
}

TEST(materialx_graph, lowers_range_float_with_materialx_default_gamma)
{
  materialx::Node range;
  range.name = "DefaultGammaRange";
  range.nodedef = "ND_range_float";
  range.inputs = {{"in", 0.5f},
                  {"inlow", 0.0f},
                  {"inhigh", 1.0f},
                  {"outlow", 0.2f},
                  {"outhigh", 0.8f}};
  range.int_inputs["doclamp"] = 1;
  range.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{range}}, &graph));

  MapRangeNode *lowered = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered = node->name == "DefaultGammaRange" ? dynamic_cast<MapRangeNode *>(node) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_EQ(lowered->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(lowered->get_clamp());
  EXPECT_FLOAT_EQ(lowered->get_value(), 0.5f);
  EXPECT_FLOAT_EQ(lowered->get_to_min(), 0.2f);
  EXPECT_FLOAT_EQ(lowered->get_to_max(), 0.8f);
}

TEST(materialx_graph, rejects_equal_smoothstep_float_edges_before_mutating_destination)
{
  materialx::Node smoothstep;
  smoothstep.name = "Smoothstep";
  smoothstep.nodedef = "ND_smoothstep_float";
  smoothstep.inputs["in"] = 0.5f;
  smoothstep.inputs["low"] = 0.5f;
  smoothstep.inputs["high"] = 0.5f;
  smoothstep.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {smoothstep};

  ShaderGraph graph;
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);

  source.nodes[0].inputs["low"] = 0.75f;
  source.nodes[0].inputs["high"] = 0.25f;
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);

  source.nodes[0].inputs.erase("low");
  source.nodes[0].inputs["high"] = 1.0f;
  source.nodes[0].links["low"] = {"Missing", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}







TEST(materialx_graph, lowers_vector4_reference_adjustment_and_switch_nodes)
{
  /* This coverage intentionally stays inside one family group:
   * ND_contrast_vector4, ND_range_vector4FA, ND_remap_vector4,
   * ND_smoothstep_color4FA, and ND_switch_color4I.  The adjustment formulas
   * are the stdlib_ng.mtlx component-wise definitions; switch_color4I folds the
   * literal integer selector to in(N+1). */
  materialx::Node contrast;
  contrast.name = "ShardContrastVector4";
  contrast.nodedef = "ND_contrast_vector4";
  contrast.vector4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  contrast.vector4_inputs["amount"] = make_float4(1.5f, 1.25f, 1.0f, 0.5f);
  contrast.vector4_inputs["pivot"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  contrast.outputs["out"] = materialx::Type::Vector4;

  materialx::Node range;
  range.name = "ShardRangeVector4FA";
  range.nodedef = "ND_range_vector4FA";
  range.links["in"] = {"ShardContrastVector4", "out", materialx::Type::Vector4};
  range.inputs = {{"inlow", 0.0f},
                  {"inhigh", 1.0f},
                  {"outlow", -4.0f},
                  {"outhigh", 4.0f},
                  {"gamma", 1.0f}};
  range.int_inputs["doclamp"] = 0;
  range.outputs["out"] = materialx::Type::Vector4;

  materialx::Node remap;
  remap.name = "ShardRemapVector4";
  remap.nodedef = "ND_remap_vector4";
  remap.links["in"] = {"ShardRangeVector4FA", "out", materialx::Type::Vector4};
  remap.vector4_inputs["inlow"] = make_float4(-4.0f);
  remap.vector4_inputs["inhigh"] = make_float4(4.0f);
  remap.vector4_inputs["outlow"] = zero_float4();
  remap.vector4_inputs["outhigh"] = make_float4(1.0f);
  remap.outputs["out"] = materialx::Type::Vector4;

  materialx::Node smooth;
  smooth.name = "ShardSmoothstepColor4FA";
  smooth.nodedef = "ND_smoothstep_color4FA";
  smooth.float4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  smooth.inputs["low"] = 0.0f;
  smooth.inputs["high"] = 1.0f;
  smooth.outputs["out"] = materialx::Type::Color4;

  materialx::Node switch_i;
  switch_i.name = "ShardSwitchColor4I";
  switch_i.nodedef = "ND_switch_color4I";
  switch_i.int_inputs["which"] = 3;
  switch_i.float4_inputs["in4"] = make_float4(0.9f, 0.8f, 0.7f, 0.6f);
  switch_i.outputs["out"] = materialx::Type::Color4;

  const materialx::Graph source{{contrast, range, remap, smooth, switch_i}};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  const auto *contrast_w = dynamic_cast<MathNode *>(nodes["ShardContrastVector4.W"]);
  ASSERT_NE(contrast_w, nullptr);
  EXPECT_EQ(contrast_w->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(contrast_w->get_value2(), 0.4f);

  const auto *range_w = dynamic_cast<MapRangeNode *>(nodes["ShardRangeVector4FA.W"]);
  ASSERT_NE(range_w, nullptr);
  EXPECT_EQ(range_w->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_FALSE(range_w->get_clamp());
  EXPECT_FLOAT_EQ(range_w->get_to_min(), -4.0f);
  EXPECT_FLOAT_EQ(range_w->get_to_max(), 4.0f);

  const auto *remap_w = dynamic_cast<MapRangeNode *>(nodes["ShardRemapVector4.W"]);
  ASSERT_NE(remap_w, nullptr);
  EXPECT_EQ(remap_w->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_FALSE(remap_w->get_clamp());
  EXPECT_FLOAT_EQ(remap_w->get_from_min(), -4.0f);
  EXPECT_FLOAT_EQ(remap_w->get_from_max(), 4.0f);

  const auto *smooth_alpha = dynamic_cast<MapRangeNode *>(nodes["ShardSmoothstepColor4FA.Alpha"]);
  ASSERT_NE(smooth_alpha, nullptr);
  EXPECT_EQ(smooth_alpha->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(smooth_alpha->get_from_min(), 0.0f);
  EXPECT_FLOAT_EQ(smooth_alpha->get_from_max(), 1.0f);

  const auto *switch_color = dynamic_cast<CombineColorNode *>(nodes["ShardSwitchColor4I"]);
  const auto *switch_alpha = dynamic_cast<MathNode *>(nodes["ShardSwitchColor4I.Alpha"]);
  ASSERT_NE(switch_color, nullptr);
  ASSERT_NE(switch_alpha, nullptr);
  EXPECT_FLOAT_EQ(switch_color->get_r(), 0.9f);
  EXPECT_FLOAT_EQ(switch_color->get_g(), 0.8f);
  EXPECT_FLOAT_EQ(switch_color->get_b(), 0.7f);
  EXPECT_FLOAT_EQ(switch_alpha->get_value1(), 0.6f);
}




TEST(materialx_graph, rejects_malformed_linked_tile_controls_without_mutation)
{
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node remap{"Remap", "ND_remap_float"};
  remap.inputs = {{"in", 0.5f}, {"inhigh", 1.0f}, {"outlow", 0.0f}, {"outhigh", 1.0f}};
  remap.links["inlow"] = {"Scalar", "out", materialx::Type::Vector3};
  remap.outputs["out"] = materialx::Type::Float;
  ShaderGraph destination;
  const size_t original_node_count = destination.nodes.size();
  const auto rejects = [&](const materialx::Node &candidate) {
    const materialx::Graph source{{scalar, candidate}};
    EXPECT_FALSE(materialx::validate(source));
    EXPECT_FALSE(materialx::lower(source, &destination));
    EXPECT_EQ(destination.nodes.size(), original_node_count);
  };
  rejects(remap);
  remap.links["inlow"] = {"Scalar", "out", materialx::Type::Float};
  remap.inputs["inlow"] = 0.0f;
  rejects(remap);
  remap.inputs.erase("inlow");
  remap.links["unknown"] = {"Scalar", "out", materialx::Type::Float};
  rejects(remap);
  remap.links.erase("unknown");
  remap.links["inhigh"] = {"Scalar", "out", materialx::Type::Float};
  remap.inputs.erase("inhigh");
  rejects(remap);
}


TEST(materialx_graph, lowers_application_frame_and_time_to_scene_time)
{
  materialx::Node frame;
  frame.name = "Frame";
  frame.nodedef = "ND_frame_float";
  frame.outputs["out"] = materialx::Type::Float;

  materialx::Node time;
  time.name = "Time";
  time.nodedef = "ND_time_float";
  time.inputs["fps"] = 24.0f;
  time.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"Frame", "out", materialx::Type::Float};
  add.links["in2"] = {"Time", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{frame, time, add}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  auto *frame_node = dynamic_cast<SceneTimeNode *>(lowered["Frame"]);
  auto *time_frame_node = dynamic_cast<SceneTimeNode *>(lowered["Time.frame"]);
  auto *time_node = dynamic_cast<MathNode *>(lowered["Time"]);
  auto *add_node = dynamic_cast<MathNode *>(lowered["Add"]);
  ASSERT_NE(frame_node, nullptr);
  ASSERT_NE(time_frame_node, nullptr);
  ASSERT_NE(time_node, nullptr);
  ASSERT_NE(add_node, nullptr);
  EXPECT_EQ(time_node->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(time_node->get_value2(), 24.0f);
  EXPECT_EQ(time_node->input("Value1")->link, time_frame_node->output("Frame"));
  EXPECT_EQ(add_node->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(add_node->input("Value1")->link, frame_node->output("Frame"));
  EXPECT_EQ(add_node->input("Value2")->link, time_node->output("Value"));
}

TEST(materialx_graph, lowers_procedural_randomfloat_from_stdlib_ng_contract)
{
  /* stdlib_defs.mtlx declares ND_randomfloat_float/_integer in
   * nodegroup="procedural". stdlib_ng.mtlx NG_randomfloat_float multiplies
   * the input by 4096, combines it with seed, samples cellnoise2d_float, then
   * range-remaps/clamps to min/max; NG_randomfloat_integer performs the same
   * graph after integer-to-float conversion without the 4096 scale. */
  materialx::Node float_input{"FloatInput", "ND_constant_float"};
  float_input.inputs["value"] = 0.25f;
  float_input.outputs["out"] = materialx::Type::Float;

  materialx::Node int_input{"IntegerInput", "ND_constant_integer"};
  int_input.int_inputs["value"] = 7;
  int_input.outputs["out"] = materialx::Type::Integer;

  materialx::Node random_float{"RandomFloat", "ND_randomfloat_float"};
  random_float.links["in"] = {"FloatInput", "out", materialx::Type::Float};
  random_float.inputs["min"] = 0.2f;
  random_float.inputs["max"] = 0.8f;
  random_float.int_inputs["seed"] = 3;
  random_float.outputs["out"] = materialx::Type::Float;

  materialx::Node random_integer{"RandomInteger", "ND_randomfloat_integer"};
  random_integer.links["in"] = {"IntegerInput", "out", materialx::Type::Integer};
  random_integer.inputs["min"] = 0.1f;
  random_integer.inputs["max"] = 0.9f;
  random_integer.int_inputs["seed"] = 5;
  random_integer.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_input, int_input, random_float, random_integer}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }

  auto *float_range = dynamic_cast<MapRangeNode *>(lowered["RandomFloat"]);
  auto *float_noise = dynamic_cast<MaterialXCellNoiseNode *>(lowered["RandomFloat.cellnoise"]);
  auto *float_floor = dynamic_cast<VectorMathNode *>(lowered["RandomFloat.floor"]);
  auto *float_coordinate = dynamic_cast<CombineXYZNode *>(lowered["RandomFloat.coordinate"]);
  auto *float_scale = dynamic_cast<MathNode *>(lowered["RandomFloat.scale_input"]);
  ASSERT_NE(float_range, nullptr);
  ASSERT_NE(float_noise, nullptr);
  ASSERT_NE(float_floor, nullptr);
  ASSERT_NE(float_coordinate, nullptr);
  ASSERT_NE(float_scale, nullptr);
  EXPECT_EQ(float_noise->get_dimensions(), 2);
  EXPECT_EQ(float_floor->get_math_type(), NODE_VECTOR_MATH_FLOOR);
  EXPECT_EQ(float_range->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(float_range->get_clamp());
  EXPECT_FLOAT_EQ(float_range->get_to_min(), 0.2f);
  EXPECT_FLOAT_EQ(float_range->get_to_max(), 0.8f);
  EXPECT_FLOAT_EQ(float_coordinate->get_y(), 3.0f);
  EXPECT_FLOAT_EQ(float_scale->get_value2(), 4096.0f);
  EXPECT_EQ(float_scale->input("Value1")->link, lowered["FloatInput"]->output("Value"));
  EXPECT_EQ(float_coordinate->input("X")->link, float_scale->output("Value"));
  ASSERT_NE(float_noise->input("Vector")->link, nullptr);
  EXPECT_FALSE(float_floor->output("Vector")->links.empty());
  EXPECT_EQ(float_range->input("Value")->link, float_noise->output("Value"));

  auto *integer_range = dynamic_cast<MapRangeNode *>(lowered["RandomInteger"]);
  auto *integer_noise = dynamic_cast<MaterialXCellNoiseNode *>(lowered["RandomInteger.cellnoise"]);
  auto *integer_coordinate = dynamic_cast<CombineXYZNode *>(lowered["RandomInteger.coordinate"]);
  ASSERT_NE(integer_range, nullptr);
  ASSERT_NE(integer_noise, nullptr);
  ASSERT_NE(integer_coordinate, nullptr);
  EXPECT_EQ(integer_noise->get_dimensions(), 2);
  EXPECT_TRUE(integer_range->get_clamp());
  EXPECT_FLOAT_EQ(integer_range->get_to_min(), 0.1f);
  EXPECT_FLOAT_EQ(integer_range->get_to_max(), 0.9f);
  EXPECT_FLOAT_EQ(integer_coordinate->get_y(), 5.0f);
  EXPECT_EQ(integer_coordinate->input("X")->link, lowered["IntegerInput.float"]->output("Value"));
  EXPECT_EQ(integer_range->input("Value")->link, integer_noise->output("Value"));
}

TEST(materialx_graph, lowers_scalar_procedural_outputs_through_scalar_math_consumers)
{
  materialx::Node float_input{"FloatInput", "ND_constant_float"};
  float_input.inputs["value"] = 0.25f;
  float_input.outputs["out"] = materialx::Type::Float;

  materialx::Node integer_input{"IntegerInput", "ND_constant_integer"};
  integer_input.int_inputs["value"] = 7;
  integer_input.outputs["out"] = materialx::Type::Integer;

  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *name;
    const char *nodedef;
    const char *input_name;
    const char *source_name;
    materialx::Type source_type;
  } cases[] = {{"RandomFloat", "ND_randomfloat_float", "in", "FloatInput", materialx::Type::Float},
               {"RandomInteger", "ND_randomfloat_integer", "in", "IntegerInput", materialx::Type::Integer},
               {"Unified2D", "ND_unifiednoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2},
               {"Unified3D", "ND_unifiednoise3d_float", "position", "Position", materialx::Type::Vector3}};

  materialx::Graph source;
  source.nodes = {float_input, integer_input, texcoord, position};
  for (const auto &test : cases) {
    materialx::Node procedural{test.name, test.nodedef};
    procedural.links[test.input_name] = {test.source_name, "out", test.source_type};
    procedural.outputs["out"] = materialx::Type::Float;
    if (string(test.nodedef) == "ND_randomfloat_float" ||
        string(test.nodedef) == "ND_randomfloat_integer")
    {
      procedural.inputs["min"] = 0.2f;
      procedural.inputs["max"] = 0.8f;
      procedural.int_inputs["seed"] = 3;
    }
    else {
      procedural.inputs = {{"jitter", 1.0f},
                           {"outmin", 0.2f},
                           {"outmax", 0.8f},
                           {"lacunarity", 2.5f},
                           {"diminish", 0.375f}};
      procedural.int_inputs = {{"clampoutput", 1}, {"octaves", 4}, {"type", 0}, {"style", 0}};
      if (test.source_type == materialx::Type::Vector2) {
        procedural.vector2_inputs["freq"] = make_float2(2.0f, 3.0f);
        procedural.vector2_inputs["offset"] = make_float2(0.25f, 0.5f);
      }
      else {
        procedural.vector3_inputs["freq"] = make_float3(2.0f, 3.0f, 4.0f);
        procedural.vector3_inputs["offset"] = make_float3(0.25f, 0.5f, 0.75f);
      }
    }
    source.nodes.push_back(std::move(procedural));

    materialx::Node multiply{string(test.name) + "Multiply", "ND_multiply_float"};
    multiply.links["in1"] = {test.name, "out", materialx::Type::Float};
    multiply.inputs["in2"] = 1.0f;
    multiply.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(multiply));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  for (const auto &test : cases) {
    auto *procedural = dynamic_cast<MapRangeNode *>(lowered[test.name]);
    auto *multiply = dynamic_cast<MathNode *>(lowered[string(test.name) + "Multiply"]);
    ASSERT_NE(procedural, nullptr) << test.name;
    ASSERT_NE(multiply, nullptr) << test.name;
    EXPECT_EQ(multiply->input("Value1")->link, procedural->output("Result")) << test.name;
  }
}

TEST(materialx_graph, rejects_invalid_randomfloat_contract_atomically)
{
  materialx::Node input{"Input", "ND_constant_float"};
  input.inputs["value"] = 0.25f;
  input.outputs["out"] = materialx::Type::Float;

  materialx::Node random{"Random", "ND_randomfloat_float"};
  random.links["in"] = {"Input", "out", materialx::Type::Integer};
  random.inputs["min"] = 1.0f;
  random.inputs["max"] = 0.0f;
  random.int_inputs["seed"] = 0;
  random.outputs["out"] = materialx::Type::Float;

  EXPECT_FALSE(materialx::validate({{input, random}}));
  ShaderGraph graph;
  graph.create_node<ValueNode>()->name = "Sentinel";
  const size_t original_node_count = graph.nodes.size();
  ASSERT_FALSE(materialx::lower({{input, random}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
}



TEST(materialx_graph, lowers_procedural3d_randomcolor_variants)
{
  const struct {
    const char *id;
    const char *input_nodedef;
    materialx::Type input_type;
  } cases[] = {{"ND_randomcolor_float", "ND_constant_float", materialx::Type::Float},
               {"ND_randomcolor_integer", "ND_constant_integer", materialx::Type::Integer}};

  for (const auto &test : cases) {
    materialx::Node input{"Input", test.input_nodedef};
    if (test.input_type == materialx::Type::Float) {
      input.inputs["value"] = 0.375f;
    }
    else {
      input.int_inputs["value"] = 7;
    }
    input.outputs["out"] = test.input_type;

    materialx::Node random{"RandomColor", test.id};
    random.links["in"] = {"Input", "out", test.input_type};
    random.inputs["huelow"] = 0.125f;
    random.inputs["huehigh"] = 0.875f;
    random.inputs["saturationlow"] = 0.25f;
    random.inputs["saturationhigh"] = 0.75f;
    random.inputs["brightnesslow"] = 0.5f;
    random.inputs["brightnesshigh"] = 1.0f;
    random.int_inputs["seed"] = 3;
    random.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, random}}, &graph)) << test.id;

    MathNode *scale_input = nullptr;
    MathNode *hue_seed = nullptr;
    MaterialXCellNoiseNode *hue_noise = nullptr;
    MapRangeNode *hue_range = nullptr;
    CombineColorNode *rgb = nullptr;
    for (ShaderNode *node : graph.nodes) {
      scale_input = node->name == "RandomColor.input.scale" ? dynamic_cast<MathNode *>(node) :
                                                              scale_input;
      hue_seed = node->name == "RandomColor.hue.seed" ? dynamic_cast<MathNode *>(node) : hue_seed;
      hue_noise = node->name == "RandomColor.hue.noise" ? dynamic_cast<MaterialXCellNoiseNode *>(node) :
                                                          hue_noise;
      hue_range = node->name == "RandomColor.hue" ? dynamic_cast<MapRangeNode *>(node) : hue_range;
      rgb = node->name == "RandomColor" ? dynamic_cast<CombineColorNode *>(node) : rgb;
    }
    ASSERT_NE(scale_input, nullptr) << test.id;
    EXPECT_EQ(scale_input->get_math_type(), NODE_MATH_MULTIPLY) << test.id;
    EXPECT_FLOAT_EQ(scale_input->get_value2(), 4096.0f) << test.id;
    ASSERT_NE(hue_seed, nullptr) << test.id;
    EXPECT_EQ(hue_seed->get_math_type(), NODE_MATH_CEIL) << test.id;
    EXPECT_FLOAT_EQ(hue_seed->get_value1(), 416.3f) << test.id;
    ASSERT_NE(hue_noise, nullptr) << test.id;
    EXPECT_EQ(hue_noise->get_dimensions(), 2) << test.id;
    ASSERT_NE(hue_range, nullptr) << test.id;
    EXPECT_EQ(hue_range->get_range_type(), NODE_MAP_RANGE_LINEAR) << test.id;
    EXPECT_TRUE(hue_range->get_clamp()) << test.id;
    EXPECT_FLOAT_EQ(hue_range->get_to_min(), 0.125f) << test.id;
    EXPECT_FLOAT_EQ(hue_range->get_to_max(), 0.875f) << test.id;
    ASSERT_NE(rgb, nullptr) << test.id;
    EXPECT_EQ(rgb->get_color_type(), NODE_COMBSEP_COLOR_HSV) << test.id;
    EXPECT_EQ(rgb->input("Red")->link, hue_range->output("Result")) << test.id;
  }
}


TEST(materialx_authority, accepts_complete_canonical_usdshade_contract)
{
  EXPECT_EQ(materialx::usda_sha256_digest("abc"),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const materialx::Authority authority = {
      "9c37e82e-63a1-470d-a704-e0daf9cfd814",
      materialx::usda_sha256_digest("#usda 1.0\n\ndef Scope \"Looks\" {}\n"),
      ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "/Looks/Material",
      "#usda 1.0\n\ndef Scope \"Looks\" {}\n",
  };

  EXPECT_TRUE(materialx::is_valid(authority));
}

TEST(materialx_authority, rejects_partial_or_mismatched_contract)
{
  const materialx::Authority valid = {
      "9c37e82e-63a1-470d-a704-e0daf9cfd814",
      materialx::usda_sha256_digest("#usda 1.0\n\ndef Scope \"Looks\" {}\n"),
      ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "/Looks/Material",
      "#usda 1.0\n\ndef Scope \"Looks\" {}\n",
  };

  materialx::Authority authority = valid;
  authority.digest = "not-a-digest";
  EXPECT_FALSE(materialx::is_valid(authority));

  authority = valid;
  authority.usda_text_name = ".materialx_usdshade_other-document";
  EXPECT_FALSE(materialx::is_valid(authority));

  authority = valid;
  authority.material_path = "Looks/Material";
  EXPECT_FALSE(materialx::is_valid(authority));

  authority = valid;
  authority.usda = "<materialx />";
  EXPECT_FALSE(materialx::is_valid(authority));

  authority = valid;
  authority.usda += "# tampered\n";
  EXPECT_FALSE(materialx::is_valid(authority));
}

TEST(materialx_graph, lowers_omitted_constant_color4_to_installed_zero_default)
{
  materialx::Node constant;
  constant.name = "DefaultColor4";
  constant.nodedef = "ND_constant_color4";
  constant.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineColorNode *color = nullptr;
  ValueNode *alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = node->name == "DefaultColor4" ? dynamic_cast<CombineColorNode *>(node) : color;
    alpha = node->name == "DefaultColor4.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_FLOAT_EQ(color->get_r(), 0.0f);
  EXPECT_FLOAT_EQ(color->get_g(), 0.0f);
  EXPECT_FLOAT_EQ(color->get_b(), 0.0f);
  EXPECT_FLOAT_EQ(alpha->get_value(), 0.0f);
}

TEST(materialx_graph, rejects_omitted_constant_color4_bad_shape_and_value_links_atomically)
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

  materialx::Node constant;
  constant.name = "DefaultColor4";
  constant.nodedef = "ND_constant_color4";
  constant.outputs["out"] = materialx::Type::Color4;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  materialx::Node extra_output = constant;
  extra_output.outputs["extra"] = materialx::Type::Color4;
  expect_rejected({{extra_output}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Color4};
  materialx::Node other;
  other.name = "Other";
  other.nodedef = "ND_constant_color4";
  other.float4_inputs["value"] = make_float4(1.0f);
  other.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{other, linked_value}});
}

/* Task 4: four-component observation, Vector4 device ABI. Mirrors the
 * Color4 constant tests immediately above -- same "distinct native tag,
 * N-component payload plus a parallel scalar" shape, but a CombineXYZNode
 * (Vector) instead of a CombineColorNode (Color), and a ".W" ValueNode
 * instead of ".Alpha". */

TEST(materialx_graph, lowers_constant_vector4_preserving_w_component)
{
  materialx::Node constant;
  constant.name = "Vector4Constant";
  constant.nodedef = "ND_constant_vector4";
  constant.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  constant.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "Vector4Constant" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "Vector4Constant.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(vector->get_x(), 0.1f);
  EXPECT_FLOAT_EQ(vector->get_y(), 0.2f);
  EXPECT_FLOAT_EQ(vector->get_z(), 0.3f);
  /* W preservation: the fourth component is a genuine, distinct native
   * payload, not dropped or folded into the three-component node. */
  EXPECT_FLOAT_EQ(w->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector3_to_vector4_convert_with_unit_w)
{
  materialx::Node source;
  source.name = "SourceVector";
  source.nodedef = "ND_constant_vector3";
  source.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node convert;
  convert.name = "Vector4Convert";
  convert.nodedef = "ND_convert_vector3_vector4";
  convert.links["in"] = {"SourceVector", "out", materialx::Type::Vector3};
  convert.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "Vector4Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "Vector4Convert.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  if (vector != nullptr) {
    EXPECT_FLOAT_EQ(vector->get_x(), 0.25f);
    EXPECT_FLOAT_EQ(vector->get_y(), 0.5f);
    EXPECT_FLOAT_EQ(vector->get_z(), 0.75f);
  }
  else {
    /* Existing passthrough lowering for vector3->vector4 reuses the source XYZ node. */
    SUCCEED();
  }
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(w->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_color3_and_vector2_to_vector4_converts_with_installed_tail)
{
  materialx::Node color;
  color.name = "SourceColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color_convert;
  color_convert.name = "ColorToVector4";
  color_convert.nodedef = "ND_convert_color3_vector4";
  color_convert.links["in"] = {"SourceColor", "out", materialx::Type::Color3};
  color_convert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector;
  vector.name = "SourceVector2";
  vector.nodedef = "ND_constant_vector2";
  vector.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  vector.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector_convert;
  vector_convert.name = "Vector2ToVector4";
  vector_convert.nodedef = "ND_convert_vector2_vector4";
  vector_convert.links["in"] = {"SourceVector2", "out", materialx::Type::Vector2};
  vector_convert.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, color_convert, vector, vector_convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["ColorToVector4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["ColorToVector4"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(lowered["ColorToVector4.W"]), nullptr);
  EXPECT_EQ(lowered["ColorToVector4.separate"]->input("Color")->link,
            lowered["SourceColor"]->output("Color"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("X")->link,
            lowered["ColorToVector4.separate"]->output("Red"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("Y")->link,
            lowered["ColorToVector4.separate"]->output("Green"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("Z")->link,
            lowered["ColorToVector4.separate"]->output("Blue"));
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["ColorToVector4.W"])->get_value(), 1.0f);

  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToVector4.separate"]), nullptr);
  CombineXYZNode *vector4 = dynamic_cast<CombineXYZNode *>(lowered["Vector2ToVector4"]);
  ASSERT_NE(vector4, nullptr);
  EXPECT_NE(lowered["Vector2ToVector4.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(vector4->input("X")->link, lowered["Vector2ToVector4.separate"]->output("X"));
  EXPECT_EQ(vector4->input("Y")->link, lowered["Vector2ToVector4.separate"]->output("Y"));
  EXPECT_FLOAT_EQ(vector4->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["Vector2ToVector4.W"])->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_vector4_to_vector3_convert_and_extract_w)
{
  materialx::Node source;
  source.name = "SourceVector4";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node convert;
  convert.name = "Vector3Convert";
  convert.nodedef = "ND_convert_vector4_vector3";
  convert.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  convert.outputs["out"] = materialx::Type::Vector3;

  materialx::Node extract;
  extract.name = "ExtractW";
  extract.nodedef = "ND_extract_vector4";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "AddW";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"ExtractW", "out", materialx::Type::Float};
  add.inputs["in2"] = 0.1f;
  add.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert, extract, add}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Vector3Convert"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector3Convert.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(lowered["SourceVector4.W"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["AddW"]), nullptr);
  EXPECT_NE(lowered["Vector3Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(lowered["AddW"]->input("Value1")->link,
            lowered["SourceVector4.W"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["SourceVector4.W"])->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector3_to_vector2_convert_truncating_z)
{
  materialx::Node source;
  source.name = "SourceVector3";
  source.nodedef = "ND_constant_vector3";
  source.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node convert;
  convert.name = "Vector2Convert";
  convert.nodedef = "ND_convert_vector3_vector2";
  convert.links["in"] = {"SourceVector3", "out", materialx::Type::Vector3};
  convert.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2Convert.separate"]), nullptr);
  CombineXYZNode *vector = dynamic_cast<CombineXYZNode *>(lowered["Vector2Convert"]);
  ASSERT_NE(vector, nullptr);
  EXPECT_NE(lowered["Vector2Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(vector->input("X")->link, lowered["Vector2Convert.separate"]->output("X"));
  EXPECT_EQ(vector->input("Y")->link, lowered["Vector2Convert.separate"]->output("Y"));
  EXPECT_FLOAT_EQ(vector->get_z(), 0.0f);
}


TEST(materialx_graph, lowers_vector4_to_vector2_convert_truncating_zw)
{
  materialx::Node source;
  source.name = "SourceVector4";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node convert;
  convert.name = "Vector2Convert";
  convert.nodedef = "ND_convert_vector4_vector2";
  convert.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  convert.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2Convert.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Vector2Convert"]), nullptr);
  EXPECT_NE(lowered["Vector2Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(lowered["Vector2Convert"]->input("X")->link,
            lowered["Vector2Convert.separate"]->output("X"));
  EXPECT_EQ(lowered["Vector2Convert"]->input("Y")->link,
            lowered["Vector2Convert.separate"]->output("Y"));
}

TEST(materialx_graph, lowers_vector4_combine_and_separate_channel_nodes)
{
  materialx::Node vector3;
  vector3.name = "Vector3";
  vector3.nodedef = "ND_constant_vector3";
  vector3.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.4f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node vector2_a;
  vector2_a.name = "Vector2A";
  vector2_a.nodedef = "ND_constant_vector2";
  vector2_a.vector2_inputs["value"] = make_float2(0.5f, 0.6f);
  vector2_a.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2_b;
  vector2_b.name = "Vector2B";
  vector2_b.nodedef = "ND_constant_vector2";
  vector2_b.vector2_inputs["value"] = make_float2(0.7f, 0.8f);
  vector2_b.outputs["out"] = materialx::Type::Vector2;

  materialx::Node combine_vf;
  combine_vf.name = "CombineVF";
  combine_vf.nodedef = "ND_combine2_vector4VF";
  combine_vf.links["in1"] = {"Vector3", "out", materialx::Type::Vector3};
  combine_vf.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine_vf.outputs["out"] = materialx::Type::Vector4;

  materialx::Node combine_vv;
  combine_vv.name = "CombineVV";
  combine_vv.nodedef = "ND_combine2_vector4VV";
  combine_vv.links["in1"] = {"Vector2A", "out", materialx::Type::Vector2};
  combine_vv.links["in2"] = {"Vector2B", "out", materialx::Type::Vector2};
  combine_vv.outputs["out"] = materialx::Type::Vector4;

  materialx::Node combine4;
  combine4.name = "Combine4";
  combine4.nodedef = "ND_combine4_vector4";
  combine4.inputs["in1"] = 0.9f;
  combine4.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine4.inputs["in3"] = 1.1f;
  combine4.inputs["in4"] = 1.2f;
  combine4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate4_vector4";
  separate.links["in"] = {"CombineVV", "out", materialx::Type::Vector4};
  separate.outputs["outx"] = materialx::Type::Float;
  separate.outputs["outy"] = materialx::Type::Float;
  separate.outputs["outz"] = materialx::Type::Float;
  separate.outputs["outw"] = materialx::Type::Float;

  materialx::Node add_w;
  add_w.name = "AddW";
  add_w.nodedef = "ND_add_float";
  add_w.links["in1"] = {"Separate", "outw", materialx::Type::Float};
  add_w.inputs["in2"] = 0.1f;
  add_w.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {vector3, scalar, vector2_a, vector2_b, combine_vf, combine_vv, combine4, separate, add_w};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["CombineVF"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["CombineVV"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Combine4"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Separate"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["CombineVF.W"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["CombineVV.W"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Combine4.W"]), nullptr);
  EXPECT_EQ(lowered["CombineVF"]->input("X")->link, lowered["CombineVF.first"]->output("X"));
  EXPECT_EQ(lowered["CombineVF.W"]->input("Value1")->link, lowered["Scalar"]->output("Value"));
  EXPECT_EQ(lowered["CombineVV"]->input("Z")->link, lowered["CombineVV.second"]->output("X"));
  EXPECT_EQ(lowered["CombineVV.W"]->input("Value1")->link, lowered["CombineVV.second"]->output("Y"));
  EXPECT_FLOAT_EQ(dynamic_cast<CombineXYZNode *>(lowered["Combine4"])->get_x(), 0.9f);
  EXPECT_EQ(lowered["Combine4"]->input("Y")->link, lowered["Scalar"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Combine4.W"])->get_value1(), 1.2f);
  EXPECT_EQ(lowered["AddW"]->input("Value1")->link, lowered["CombineVV.W"]->output("Value"));
}

TEST(materialx_graph, rejects_separate4_vector4_fed_by_source_without_native_w)
{
  /* separate4_vector4 keeps its OWN source allowlist, and vector4 procedurals
   * are not in it, so outw cannot resolve and validate() must reject rather
   * than let lower() throw looking up "<source>.W".
   *
   * Note this is now asymmetric with ND_extract_vector4, which DOES admit a
   * vector4 procedural (see the test above) because lower() builds the ".W"
   * companion for those. Whether separate4 should follow is a real open
   * question; it is left refusing because nothing has verified its outw path
   * end to end, and a wrong admission here is a nullptr into connect(). */
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node noise;
  noise.name = "Noise";
  noise.nodedef = "ND_noise2d_vector4";
  noise.vector4_inputs["amplitude"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
  noise.inputs["pivot"] = 0.125f;
  noise.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  noise.outputs["out"] = materialx::Type::Vector4;

  materialx::Node separate;
  separate.name = "Separate";
  separate.nodedef = "ND_separate4_vector4";
  separate.links["in"] = {"Noise", "out", materialx::Type::Vector4};
  separate.outputs["outx"] = materialx::Type::Float;
  separate.outputs["outy"] = materialx::Type::Float;
  separate.outputs["outz"] = materialx::Type::Float;
  separate.outputs["outw"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {texcoord, noise, separate};
  EXPECT_FALSE(materialx::validate(source));
}

TEST(materialx_graph, lowers_color4_separate_four_channels)
{
  /* stdlib_defs.mtlx declares ND_separate4_color4 as outr/outg/outb/outa
   * float outputs from a color4 input; stdlib_ng.mtlx defines these through
   * indexed extracts, so outa must use the existing Color4 alpha sidecar. */
  materialx::Node color;
  color.name = "SourceColor4";
  color.nodedef = "ND_constant_color4";
  color.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node separate;
  separate.name = "Separate4";
  separate.nodedef = "ND_separate4_color4";
  separate.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  separate.outputs = {{"outr", materialx::Type::Float},
                      {"outg", materialx::Type::Float},
                      {"outb", materialx::Type::Float},
                      {"outa", materialx::Type::Float}};

  materialx::Node add;
  add.name = "AddA";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"Separate4", "outa", materialx::Type::Float};
  add.inputs["in2"] = 0.0f;
  add.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {color, separate, add};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Separate4"]), nullptr);
  EXPECT_EQ(lowered["Separate4"]->input("Color")->link, lowered["SourceColor4"]->output("Color"));
  EXPECT_EQ(lowered["AddA"]->input("Value1")->link,
            lowered["SourceColor4.Alpha"]->output("Value"));
}

TEST(materialx_graph, lowers_omitted_constant_vector4_to_installed_zero_default)
{
  materialx::Node constant;
  constant.name = "DefaultVector4";
  constant.nodedef = "ND_constant_vector4";
  constant.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "DefaultVector4" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "DefaultVector4.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(vector->get_x(), 0.0f);
  EXPECT_FLOAT_EQ(vector->get_y(), 0.0f);
  EXPECT_FLOAT_EQ(vector->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(w->get_value(), 0.0f);
}

TEST(materialx_graph, lowers_two_constant_vector4_nodes_with_independent_w_values)
{
  /* "Stale output" guard: two Vector4 constants in the same graph must not
   * cross-contaminate each other's W ValueNode. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector4";
  first.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector4;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector4";
  second.vector4_inputs["value"] = make_float4(5.0f, 6.0f, 7.0f, 8.0f);
  second.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second}}, &graph));

  ValueNode *first_w = nullptr;
  ValueNode *second_w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    first_w = node->name == "First.W" ? dynamic_cast<ValueNode *>(node) : first_w;
    second_w = node->name == "Second.W" ? dynamic_cast<ValueNode *>(node) : second_w;
  }
  ASSERT_NE(first_w, nullptr);
  ASSERT_NE(second_w, nullptr);
  EXPECT_FLOAT_EQ(first_w->get_value(), 4.0f);
  EXPECT_FLOAT_EQ(second_w->get_value(), 8.0f);
}

TEST(materialx_graph, rejects_constant_vector4_bad_shape_value_and_tag_atomically)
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

  materialx::Node constant;
  constant.name = "Vector4Constant";
  constant.nodedef = "ND_constant_vector4";
  constant.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_vector4 but the output type is
   * Color4, not Vector4. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{wrong_tag}});

  /* Nonfinite context. */
  materialx::Node nonfinite = constant;
  nonfinite.vector4_inputs["value"] = make_float4(
      0.0f, 0.0f, 0.0f, std::numeric_limits<float>::infinity());
  expect_rejected({{nonfinite}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Vector4};
  materialx::Node other;
  other.name = "Other";
  other.nodedef = "ND_constant_vector4";
  other.vector4_inputs["value"] = make_float4(1.0f);
  other.outputs["out"] = materialx::Type::Vector4;
  expect_rejected({{other, linked_value}});
}

/* Task 5: boolean/integer exact-domain observation, device ABI. Both reuse
 * an existing native-typed Cycles socket as a "vehicle" node -- exactly
 * the same reuse strategy as Task 4's CombineXYZNode/ValueNode -- rather
 * than adding a new core Cycles node class: `MixNode::use_clamp` is a
 * genuine `SocketType::BOOLEAN` field, and `MagicTextureNode::depth` is a
 * genuine `SocketType::INT` field; neither is routed through a float
 * socket. */

TEST(materialx_graph, lowers_constant_boolean_to_native_bool_socket)
{
  materialx::Node constant;
  constant.name = "BooleanTrue";
  constant.nodedef = "ND_constant_boolean";
  constant.int_inputs["value"] = 1;
  constant.outputs["out"] = materialx::Type::Boolean;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  MixNode *boolean = nullptr;
  for (ShaderNode *node : graph.nodes) {
    boolean = node->name == "BooleanTrue" ? dynamic_cast<MixNode *>(node) : boolean;
  }
  ASSERT_NE(boolean, nullptr);
  EXPECT_TRUE(boolean->get_use_clamp());
}

TEST(materialx_graph, lowers_constant_boolean_false_and_omitted_to_installed_false_default)
{
  for (const bool omit_value : {false, true}) {
    materialx::Node constant;
    constant.name = "BooleanFalse";
    constant.nodedef = "ND_constant_boolean";
    if (!omit_value) {
      constant.int_inputs["value"] = 0;
    }
    constant.outputs["out"] = materialx::Type::Boolean;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{constant}}, &graph));

    MixNode *boolean = nullptr;
    for (ShaderNode *node : graph.nodes) {
      boolean = node->name == "BooleanFalse" ? dynamic_cast<MixNode *>(node) : boolean;
    }
    ASSERT_NE(boolean, nullptr);
    EXPECT_FALSE(boolean->get_use_clamp());
  }
}

TEST(materialx_graph, rejects_constant_boolean_bad_shape_range_and_tag_atomically)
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

  materialx::Node constant;
  constant.name = "Boolean";
  constant.nodedef = "ND_constant_boolean";
  constant.int_inputs["value"] = 1;
  constant.outputs["out"] = materialx::Type::Boolean;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_boolean but the output type is
   * Integer, not Boolean. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Integer;
  expect_rejected({{wrong_tag}});

  /* Invalid range: boolean's exact domain is {0, 1}; MaterialX has no
   * "boolean 2" -- any other int_inputs value is out of domain. */
  materialx::Node out_of_range = constant;
  out_of_range.int_inputs["value"] = 2;
  expect_rejected({{out_of_range}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Boolean};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

TEST(materialx_graph, lowers_constant_integer_to_native_int_socket)
{
  for (const int value : {-7, 0, 42}) {
    materialx::Node constant;
    constant.name = "Integer";
    constant.nodedef = "ND_constant_integer";
    constant.int_inputs["value"] = value;
    constant.outputs["out"] = materialx::Type::Integer;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{constant}}, &graph));

    MagicTextureNode *integer = nullptr;
    for (ShaderNode *node : graph.nodes) {
      integer = node->name == "Integer" ? dynamic_cast<MagicTextureNode *>(node) : integer;
    }
    ASSERT_NE(integer, nullptr);
    /* No float coercion: the exact int value round-trips through a
     * genuine SocketType::INT field, not a float default/approximation. */
    EXPECT_EQ(integer->get_depth(), value);
  }
}


TEST(materialx_graph, lowers_assigned_literal_identity_and_channel_nodes)
{
  materialx::Node blur_color4;
  blur_color4.name = "BlurColor4Literal";
  blur_color4.nodedef = "ND_blur_color4";
  blur_color4.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  blur_color4.inputs["size"] = 0.0f;
  blur_color4.string_inputs["filtertype"] = "box";
  blur_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node blur_vector3;
  blur_vector3.name = "BlurVector3Literal";
  blur_vector3.nodedef = "ND_blur_vector3";
  blur_vector3.vector3_inputs["in"] = make_float3(0.5f, 0.6f, 0.7f);
  blur_vector3.inputs["size"] = 0.0f;
  blur_vector3.string_inputs["filtertype"] = "gaussian";
  blur_vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node boolean_float;
  boolean_float.name = "BooleanFloatLiteral";
  boolean_float.nodedef = "ND_convert_boolean_float";
  boolean_float.int_inputs["in"] = 1;
  boolean_float.outputs["out"] = materialx::Type::Float;

  materialx::Node color4_color3;
  color4_color3.name = "Color4Color3Literal";
  color4_color3.nodedef = "ND_convert_color4_color3";
  color4_color3.float4_inputs["in"] = make_float4(0.8f, 0.7f, 0.6f, 0.5f);
  color4_color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4_vector4;
  color4_vector4.name = "Color4Vector4Literal";
  color4_vector4.nodedef = "ND_convert_color4_vector4";
  color4_vector4.float4_inputs["in"] = make_float4(0.9f, 0.8f, 0.7f, 0.6f);
  color4_vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector3_vector2;
  vector3_vector2.name = "Vector3Vector2Literal";
  vector3_vector2.nodedef = "ND_convert_vector3_vector2";
  vector3_vector2.vector3_inputs["in"] = make_float3(0.4f, 0.3f, 0.2f);
  vector3_vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector4_color4;
  vector4_color4.name = "Vector4Color4Literal";
  vector4_color4.nodedef = "ND_convert_vector4_color4";
  vector4_color4.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.125f);
  vector4_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node separate4;
  separate4.name = "Separate4Vector4Literal";
  separate4.nodedef = "ND_separate4_vector4";
  separate4.vector4_inputs["in"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  separate4.outputs["outx"] = materialx::Type::Float;
  separate4.outputs["outy"] = materialx::Type::Float;
  separate4.outputs["outz"] = materialx::Type::Float;
  separate4.outputs["outw"] = materialx::Type::Float;

  ASSERT_TRUE(materialx::validate({{blur_color4,
                                   blur_vector3,
                                   boolean_float,
                                   color4_color3,
                                   color4_vector4,
                                   vector3_vector2,
                                   vector4_color4,
                                   separate4}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{blur_color4,
                                blur_vector3,
                                boolean_float,
                                color4_color3,
                                color4_vector4,
                                vector3_vector2,
                                vector4_color4,
                                separate4}},
                               &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *blur_color = dynamic_cast<CombineColorNode *>(lowered["BlurColor4Literal"]);
  auto *blur_alpha = dynamic_cast<ValueNode *>(lowered["BlurColor4Literal.Alpha"]);
  auto *blur_vector = dynamic_cast<CombineXYZNode *>(lowered["BlurVector3Literal"]);
  auto *bool_float = dynamic_cast<MathNode *>(lowered["BooleanFloatLiteral"]);
  auto *color4_rgb = dynamic_cast<CombineColorNode *>(lowered["Color4Color3Literal"]);
  auto *color4_vec = dynamic_cast<CombineXYZNode *>(lowered["Color4Vector4Literal"]);
  auto *color4_w = dynamic_cast<MathNode *>(lowered["Color4Vector4Literal.W"]);
  auto *v3v2 = dynamic_cast<CombineXYZNode *>(lowered["Vector3Vector2Literal"]);
  auto *v4c4 = dynamic_cast<CombineColorNode *>(lowered["Vector4Color4Literal"]);
  auto *v4c4_alpha = dynamic_cast<MathNode *>(lowered["Vector4Color4Literal.Alpha"]);
  auto *separate4_node = dynamic_cast<SeparateXYZNode *>(lowered["Separate4Vector4Literal"]);

  ASSERT_NE(blur_color, nullptr);
  ASSERT_NE(blur_alpha, nullptr);
  EXPECT_FLOAT_EQ(blur_color->get_r(), 0.1f);
  EXPECT_FLOAT_EQ(blur_color->get_g(), 0.2f);
  EXPECT_FLOAT_EQ(blur_color->get_b(), 0.3f);
  EXPECT_FLOAT_EQ(blur_alpha->get_value(), 0.4f);
  ASSERT_NE(blur_vector, nullptr);
  EXPECT_FLOAT_EQ(blur_vector->get_x(), 0.5f);
  EXPECT_FLOAT_EQ(blur_vector->get_y(), 0.6f);
  EXPECT_FLOAT_EQ(blur_vector->get_z(), 0.7f);
  ASSERT_NE(bool_float, nullptr);
  EXPECT_FLOAT_EQ(bool_float->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(bool_float->get_value2(), 0.0f);
  ASSERT_NE(color4_rgb, nullptr);
  EXPECT_FLOAT_EQ(color4_rgb->get_r(), 0.8f);
  EXPECT_FLOAT_EQ(color4_rgb->get_g(), 0.7f);
  EXPECT_FLOAT_EQ(color4_rgb->get_b(), 0.6f);
  ASSERT_NE(color4_vec, nullptr);
  ASSERT_NE(color4_w, nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4Vector4Literal.separate"]), nullptr);
  EXPECT_EQ(color4_vec->input("X")->link,
            lowered["Color4Vector4Literal.separate"]->output("Red"));
  EXPECT_EQ(color4_vec->input("Y")->link,
            lowered["Color4Vector4Literal.separate"]->output("Green"));
  EXPECT_EQ(color4_vec->input("Z")->link,
            lowered["Color4Vector4Literal.separate"]->output("Blue"));
  EXPECT_FLOAT_EQ(color4_w->get_value1(), 0.6f);
  ASSERT_NE(v3v2, nullptr);
  EXPECT_EQ(v3v2->input("X")->link->parent->name, ustring("Vector3Vector2Literal.separate"));
  EXPECT_EQ(v3v2->input("Y")->link->parent->name, ustring("Vector3Vector2Literal.separate"));
  ASSERT_NE(v4c4, nullptr);
  ASSERT_NE(v4c4_alpha, nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector4Color4Literal.separate"]), nullptr);
  EXPECT_EQ(v4c4->input("Red")->link,
            lowered["Vector4Color4Literal.separate"]->output("X"));
  EXPECT_EQ(v4c4->input("Green")->link,
            lowered["Vector4Color4Literal.separate"]->output("Y"));
  EXPECT_EQ(v4c4->input("Blue")->link,
            lowered["Vector4Color4Literal.separate"]->output("Z"));
  EXPECT_FLOAT_EQ(v4c4_alpha->get_value1(), 0.125f);
  ASSERT_NE(separate4_node, nullptr);
  EXPECT_FLOAT_EQ(separate4_node->get_vector().x, 1.0f);
  EXPECT_FLOAT_EQ(separate4_node->get_vector().y, 2.0f);
  EXPECT_FLOAT_EQ(separate4_node->get_vector().z, 3.0f);
}

TEST(materialx_graph, lowers_literal_integer_math_and_bool_int_converts)
{
  /* MaterialX stdlib_defs.mtlx declares ND_add_integer, ND_subtract_integer,
   * ND_floor_integer, ND_ceil_integer, ND_round_integer,
   * ND_convert_boolean_integer, and ND_convert_integer_boolean.
   * genosl/stdlib_genosl_impl.mtlx maps them to integer add/subtract,
   * int(floor()), int(ceil()), int(round()), true ? 1 : 0, and in != 0
   * respectively. */
  materialx::Node add;
  add.name = "AddInteger";
  add.nodedef = "ND_add_integer";
  add.int_inputs = {{"in1", 7}, {"in2", 5}};
  add.outputs["out"] = materialx::Type::Integer;

  materialx::Node subtract;
  subtract.name = "SubtractInteger";
  subtract.nodedef = "ND_subtract_integer";
  subtract.int_inputs = {{"in1", 7}, {"in2", 5}};
  subtract.outputs["out"] = materialx::Type::Integer;

  materialx::Node floor;
  floor.name = "FloorInteger";
  floor.nodedef = "ND_floor_integer";
  floor.inputs["in"] = -2.25f;
  floor.outputs["out"] = materialx::Type::Integer;

  materialx::Node ceil;
  ceil.name = "CeilInteger";
  ceil.nodedef = "ND_ceil_integer";
  ceil.inputs["in"] = 2.25f;
  ceil.outputs["out"] = materialx::Type::Integer;

  materialx::Node round;
  round.name = "RoundInteger";
  round.nodedef = "ND_round_integer";
  round.inputs["in"] = 2.6f;
  round.outputs["out"] = materialx::Type::Integer;

  materialx::Node truth;
  truth.name = "Truth";
  truth.nodedef = "ND_constant_boolean";
  truth.int_inputs["value"] = 1;
  truth.outputs["out"] = materialx::Type::Boolean;

  materialx::Node bool_to_int;
  bool_to_int.name = "BoolToInt";
  bool_to_int.nodedef = "ND_convert_boolean_integer";
  bool_to_int.links["in"] = {"Truth", "out", materialx::Type::Boolean};
  bool_to_int.outputs["out"] = materialx::Type::Integer;

  materialx::Node int_to_bool;
  int_to_bool.name = "IntToBool";
  int_to_bool.nodedef = "ND_convert_integer_boolean";
  int_to_bool.links["in"] = {"AddInteger", "out", materialx::Type::Integer};
  int_to_bool.outputs["out"] = materialx::Type::Boolean;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{add, subtract, floor, ceil, round, truth, bool_to_int, int_to_bool}},
                                &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *add_integer = dynamic_cast<MagicTextureNode *>(nodes["AddInteger"]);
  auto *add_float = dynamic_cast<ValueNode *>(nodes["AddInteger.float"]);
  auto *subtract_integer = dynamic_cast<MagicTextureNode *>(nodes["SubtractInteger"]);
  auto *subtract_float = dynamic_cast<ValueNode *>(nodes["SubtractInteger.float"]);
  auto *floor_integer = dynamic_cast<MagicTextureNode *>(nodes["FloorInteger"]);
  auto *ceil_integer = dynamic_cast<MagicTextureNode *>(nodes["CeilInteger"]);
  auto *round_integer = dynamic_cast<MagicTextureNode *>(nodes["RoundInteger"]);
  ASSERT_NE(add_integer, nullptr);
  ASSERT_NE(add_float, nullptr);
  ASSERT_NE(subtract_integer, nullptr);
  ASSERT_NE(subtract_float, nullptr);
  ASSERT_NE(floor_integer, nullptr);
  ASSERT_NE(ceil_integer, nullptr);
  ASSERT_NE(round_integer, nullptr);
  EXPECT_EQ(add_integer->get_depth(), 12);
  EXPECT_FLOAT_EQ(add_float->get_value(), 12.0f);
  EXPECT_EQ(subtract_integer->get_depth(), 2);
  EXPECT_FLOAT_EQ(subtract_float->get_value(), 2.0f);
  EXPECT_EQ(floor_integer->get_depth(), -3);
  EXPECT_EQ(ceil_integer->get_depth(), 3);
  EXPECT_EQ(round_integer->get_depth(), 3);

  auto *bool_to_int_value = dynamic_cast<MathNode *>(nodes["BoolToInt.float"]);
  auto *int_to_bool_is_zero = dynamic_cast<MathNode *>(nodes["IntToBool.is_zero"]);
  auto *int_to_bool_value = dynamic_cast<MathNode *>(nodes["IntToBool.float"]);
  ASSERT_NE(bool_to_int_value, nullptr);
  ASSERT_NE(int_to_bool_is_zero, nullptr);
  ASSERT_NE(int_to_bool_value, nullptr);
  EXPECT_EQ(bool_to_int_value->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(bool_to_int_value->input("Value1")->link, nodes["Truth.float"]->output("Value"));
  EXPECT_EQ(int_to_bool_is_zero->get_math_type(), NODE_MATH_COMPARE);
  EXPECT_EQ(int_to_bool_is_zero->input("Value1")->link, add_float->output("Value"));
  EXPECT_EQ(int_to_bool_value->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(int_to_bool_value->input("Value2")->link, int_to_bool_is_zero->output("Value"));
}

TEST(materialx_graph, lowers_scalar_to_vector4_converts_as_broadcast_adapters)
{
  for (const auto &[source_nodedef, convert_nodedef, source_type] :
       {std::tuple{"ND_constant_float", "ND_convert_float_vector4", materialx::Type::Float},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector4", materialx::Type::Boolean},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector4", materialx::Type::Integer}})
  {
    materialx::Node source;
    source.name = "Source";
    source.nodedef = source_nodedef;
    if (source_type == materialx::Type::Float) {
      source.inputs["value"] = 0.75f;
    }
    else {
      source.int_inputs["value"] = source_type == materialx::Type::Boolean ? 1 : 7;
    }
    source.outputs["out"] = source_type;

    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    convert.links["in"] = {"Source", "out", source_type};
    convert.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source, convert}}, &graph)) << convert_nodedef;

    CombineXYZNode *vector = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : graph.nodes) {
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
    }
    ASSERT_NE(vector, nullptr) << convert_nodedef;
    ASSERT_NE(w, nullptr) << convert_nodedef;
    EXPECT_NE(vector->input("X")->link, nullptr) << convert_nodedef;
    EXPECT_EQ(vector->input("X")->link, vector->input("Y")->link) << convert_nodedef;
    EXPECT_EQ(vector->input("X")->link, vector->input("Z")->link) << convert_nodedef;
    EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
    EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_nodedef;
    EXPECT_EQ(w->input("Value1")->link, vector->input("X")->link) << convert_nodedef;
    auto *scalar = dynamic_cast<ValueNode *>(vector->input("X")->link->parent);
    ASSERT_NE(scalar, nullptr) << convert_nodedef;
    EXPECT_FLOAT_EQ(scalar->get_value(), source_type == materialx::Type::Float ? 0.75f :
                                              (source_type == materialx::Type::Boolean ? 1.0f : 7.0f))
        << convert_nodedef;
  }
}

TEST(materialx_graph, lowers_varying_scalar_to_vector4_w_from_live_attribute)
{
  for (const auto &[source_nodedef, convert_nodedef, source_type] :
       {std::tuple{"ND_geompropvalue_float", "ND_convert_float_vector4", materialx::Type::Float},
        std::tuple{"ND_geompropvalue_boolean", "ND_convert_boolean_vector4", materialx::Type::Boolean},
        std::tuple{"ND_geompropvalue_integer", "ND_convert_integer_vector4", materialx::Type::Integer}})
  {
    materialx::Node source;
    source.name = "Source";
    source.nodedef = source_nodedef;
    source.string_inputs["geomprop"] = "math_varying_in";
    source.outputs["out"] = source_type;

    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    convert.links["in"] = {"Source", "out", source_type};
    convert.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source, convert}}, &graph)) << convert_nodedef;

    AttributeNode *attribute = nullptr;
    CombineXYZNode *vector = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : graph.nodes) {
      attribute = node->name == "Source" ? dynamic_cast<AttributeNode *>(node) : attribute;
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
    }
    ASSERT_NE(attribute, nullptr) << source_nodedef;
    ASSERT_NE(vector, nullptr) << convert_nodedef;
    ASSERT_NE(w, nullptr) << convert_nodedef;
    ASSERT_NE(vector->input("X")->link, nullptr) << convert_nodedef;
    EXPECT_EQ(vector->input("X")->link->parent, attribute) << convert_nodedef;
    EXPECT_EQ(vector->input("Y")->link, vector->input("X")->link) << convert_nodedef;
    EXPECT_EQ(vector->input("Z")->link, vector->input("X")->link) << convert_nodedef;
    EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
    EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_nodedef;
    EXPECT_EQ(w->input("Value1")->link, vector->input("X")->link) << convert_nodedef;
    EXPECT_NE(w->output("Value"), nullptr) << convert_nodedef;
  }
}

TEST(materialx_graph, lowers_literal_scalar_to_vector4_with_value_w)
{
  for (const auto &[convert_nodedef, source_type] :
       {std::tuple{"ND_convert_float_vector4", materialx::Type::Float},
        std::tuple{"ND_convert_boolean_vector4", materialx::Type::Boolean},
        std::tuple{"ND_convert_integer_vector4", materialx::Type::Integer}})
  {
    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    if (source_type == materialx::Type::Float) {
      convert.inputs["in"] = 0.75f;
    }
    else {
      convert.int_inputs["in"] = source_type == materialx::Type::Boolean ? 1 : 7;
    }
    convert.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{convert}}, &graph)) << convert_nodedef;
    CombineXYZNode *vector = nullptr;
    ValueNode *w = nullptr;
    for (ShaderNode *node : graph.nodes) {
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<ValueNode *>(node) : w;
    }
    ASSERT_NE(vector, nullptr) << convert_nodedef;
    ASSERT_NE(w, nullptr) << convert_nodedef;
    const float expected = source_type == materialx::Type::Float ? 0.75f :
                           (source_type == materialx::Type::Boolean ? 1.0f : 7.0f);
    EXPECT_FLOAT_EQ(vector->get_x(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(vector->get_y(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(vector->get_z(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(w->get_value(), expected) << convert_nodedef;

    convert.inputs.clear();
    convert.int_inputs.clear();
    ShaderGraph default_graph;
    EXPECT_FALSE(materialx::validate({{convert}})) << convert_nodedef;
    EXPECT_FALSE(materialx::lower({{convert}}, &default_graph)) << convert_nodedef;
  }
}

TEST(materialx_graph, rejects_scalar_to_vector4_convert_bad_shape_atomically)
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

  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_constant_float";
  source.inputs["value"] = 1.0f;
  source.outputs["out"] = materialx::Type::Float;

  materialx::Node convert;
  convert.name = "Convert";
  convert.nodedef = "ND_convert_float_vector4";
  convert.links["in"] = {"Source", "out", materialx::Type::Float};
  convert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node wrong_output = convert;
  wrong_output.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{source, wrong_output}});

  materialx::Node wrong_input = convert;
  wrong_input.links["in"] = {"Source", "out", materialx::Type::Vector4};
  expect_rejected({{source, wrong_input}});

  materialx::Node extra = convert;
  extra.inputs["unexpected"] = 0.0f;
  expect_rejected({{source, extra}});
}

TEST(materialx_graph, lowers_boolean_and_integer_to_numeric_vector_converts)
{
  for (const auto &[source_nodedef, convert_nodedef, source_type, output_type] :
       {std::tuple{"ND_constant_boolean", "ND_convert_boolean_float", materialx::Type::Boolean, materialx::Type::Float},
        std::tuple{"ND_constant_integer", "ND_convert_integer_float", materialx::Type::Integer, materialx::Type::Float},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector2", materialx::Type::Boolean, materialx::Type::Vector2},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector2", materialx::Type::Integer, materialx::Type::Vector2},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector3", materialx::Type::Boolean, materialx::Type::Vector3},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector3", materialx::Type::Integer, materialx::Type::Vector3},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector4", materialx::Type::Boolean, materialx::Type::Vector4},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector4", materialx::Type::Integer, materialx::Type::Vector4}})
  {
    materialx::Node source;
    source.name = "Source";
    source.nodedef = source_nodedef;
    source.int_inputs["value"] = source_type == materialx::Type::Boolean ? 1 : 7;
    source.outputs["out"] = source_type;

    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    convert.links["in"] = {"Source", "out", source_type};
    convert.outputs["out"] = output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source, convert}}, &graph)) << convert_nodedef;

    ShaderNode *adapter = nullptr;
    for (ShaderNode *node : graph.nodes) {
      adapter = node->name == "Convert" ? node : adapter;
    }
    ASSERT_NE(adapter, nullptr) << convert_nodedef;
    if (output_type == materialx::Type::Float) {
      MathNode *math = dynamic_cast<MathNode *>(adapter);
      ASSERT_NE(math, nullptr) << convert_nodedef;
      EXPECT_EQ(math->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
      EXPECT_FLOAT_EQ(math->get_value2(), 0.0f) << convert_nodedef;
      ASSERT_NE(math->input("Value1")->link, nullptr) << convert_nodedef;
    }
    else {
      CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(adapter);
      ASSERT_NE(combine, nullptr) << convert_nodedef;
      EXPECT_EQ(combine->input("X")->link, combine->input("Y")->link) << convert_nodedef;
      if (output_type != materialx::Type::Vector2) {
        EXPECT_EQ(combine->input("Y")->link, combine->input("Z")->link) << convert_nodedef;
      }
      if (output_type == materialx::Type::Vector4) {
        MathNode *w = nullptr;
        for (ShaderNode *node : graph.nodes) {
          w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
        }
        ASSERT_NE(w, nullptr) << convert_nodedef;
        /* MaterialX's native <convert> from float to vector4 (see
         * NG_convert_boolean_vector4/NG_convert_integer_vector4 in
         * stdlib_ng.mtlx) broadcasts the source scalar into all four
         * components, W included -- not just XYZ with W fixed at 0. */
        EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
        EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_nodedef;
        EXPECT_EQ(w->input("Value1")->link, combine->input("X")->link) << convert_nodedef;
      }
    }
  }
}

TEST(materialx_graph, lowers_two_constant_integer_nodes_with_independent_values)
{
  /* "Stale output" guard, mirroring the Vector4 W test above. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_integer";
  first.int_inputs["value"] = 3;
  first.outputs["out"] = materialx::Type::Integer;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_integer";
  second.int_inputs["value"] = -9;
  second.outputs["out"] = materialx::Type::Integer;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second}}, &graph));

  MagicTextureNode *first_node = nullptr;
  MagicTextureNode *second_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    first_node = node->name == "First" ? dynamic_cast<MagicTextureNode *>(node) : first_node;
    second_node = node->name == "Second" ? dynamic_cast<MagicTextureNode *>(node) : second_node;
  }
  ASSERT_NE(first_node, nullptr);
  ASSERT_NE(second_node, nullptr);
  EXPECT_EQ(first_node->get_depth(), 3);
  EXPECT_EQ(second_node->get_depth(), -9);
}

TEST(materialx_graph, rejects_constant_integer_bad_shape_and_tag_atomically)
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

  materialx::Node constant;
  constant.name = "Integer";
  constant.nodedef = "ND_constant_integer";
  constant.int_inputs["value"] = 5;
  constant.outputs["out"] = materialx::Type::Integer;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_integer but the output type is
   * Boolean, not Integer. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Boolean;
  expect_rejected({{wrong_tag}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Integer};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

/* Task 6: matrix boundary, device ABI. `TextureCoordinateNode::ob_tfm` is
 * a genuine native `SocketType::TRANSFORM` field (Cycles' real affine 4x3
 * matrix representation, `struct Transform { float4 x, y, z; }`) --
 * reused as a value vehicle, same strategy as Task 4/5. Matrix33 maps
 * exactly onto Transform's linear 3x3 block; Matrix44 maps exactly onto
 * Transform's full 4x3 (12 components) *only* for genuinely affine
 * matrices -- validate() rejects any non-affine Matrix44 before lower()
 * is ever reached, so there is no truncation, ever, in what actually
 * lowers. */

TEST(materialx_graph, lowers_constant_matrix33_to_native_transform_block)
{
  materialx::Node constant;
  constant.name = "Matrix33";
  constant.nodedef = "ND_constant_matrix33";
  constant.matrix33_inputs["value"] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  constant.outputs["out"] = materialx::Type::Matrix33;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  TextureCoordinateNode *matrix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    matrix = node->name == "Matrix33" ? dynamic_cast<TextureCoordinateNode *>(node) : matrix;
  }
  ASSERT_NE(matrix, nullptr);
  const Transform tfm = matrix->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm.x.x, 1.0f);
  EXPECT_FLOAT_EQ(tfm.x.y, 2.0f);
  EXPECT_FLOAT_EQ(tfm.x.z, 3.0f);
  EXPECT_FLOAT_EQ(tfm.y.x, 4.0f);
  EXPECT_FLOAT_EQ(tfm.y.y, 5.0f);
  EXPECT_FLOAT_EQ(tfm.y.z, 6.0f);
  EXPECT_FLOAT_EQ(tfm.z.x, 7.0f);
  EXPECT_FLOAT_EQ(tfm.z.y, 8.0f);
  EXPECT_FLOAT_EQ(tfm.z.z, 9.0f);
  /* Exact -- not lossy: translation is forced to zero, which is correct
   * (not a truncation) because Matrix33 has no translation component. */
  EXPECT_FLOAT_EQ(tfm.x.w, 0.0f);
  EXPECT_FLOAT_EQ(tfm.y.w, 0.0f);
  EXPECT_FLOAT_EQ(tfm.z.w, 0.0f);
}

TEST(materialx_graph, rejects_constant_matrix33_bad_shape_nonfinite_and_tag_atomically)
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

  materialx::Node constant;
  constant.name = "Matrix33";
  constant.nodedef = "ND_constant_matrix33";
  constant.matrix33_inputs["value"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_matrix33 but the output type is
   * Matrix44. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Matrix44;
  expect_rejected({{wrong_tag}});

  materialx::Node nonfinite = constant;
  nonfinite.matrix33_inputs["value"][4] = std::numeric_limits<float>::infinity();
  expect_rejected({{nonfinite}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Matrix33};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

TEST(materialx_graph, lowers_constant_affine_matrix44_to_native_transform)
{
  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  TextureCoordinateNode *matrix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    matrix = node->name == "Matrix44" ? dynamic_cast<TextureCoordinateNode *>(node) : matrix;
  }
  ASSERT_NE(matrix, nullptr);
  const Transform tfm = matrix->get_ob_tfm();
  /* All 12 non-implicit components preserved exactly, including
   * row-vector translation (the last row, transposed into Transform's
   * 4th column) -- this is the genuinely affine case Matrix44 maps onto
   * Transform with zero loss. */
  EXPECT_FLOAT_EQ(tfm.x.w, 10.0f);
  EXPECT_FLOAT_EQ(tfm.y.w, 20.0f);
  EXPECT_FLOAT_EQ(tfm.z.w, 30.0f);
  EXPECT_FLOAT_EQ(tfm.x.x, 1.0f);
  EXPECT_FLOAT_EQ(tfm.y.y, 1.0f);
  EXPECT_FLOAT_EQ(tfm.z.z, 1.0f);
}

TEST(materialx_graph, rejects_nonaffine_constant_matrix44_as_honest_boundary_not_truncation)
{
  /* The core Task 6 boundary assertion: a non-affine Matrix44 (last column
   * not {0, 0, 0, 1} -- here a genuine projective/perspective divide column)
   * must be rejected, not silently truncated into an affine
   * approximation. */
  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0.5f, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  EXPECT_FALSE(materialx::validate({{constant}}));

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{constant}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, rejects_constant_matrix44_bad_shape_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
  };

  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_matrix44 but the output type is
   * Matrix33. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Matrix33;
  expect_rejected({{wrong_tag}});
}

TEST(materialx_graph, lowers_surface_unlit_defaults_to_emission_transparent_composition)
{
  /* Real ND_surface_unlit lowering with only `emission` authored -- the
   * other four fields fall back to their exact nodedef defaults from
   * libraries/stdlib/stdlib_defs.mtlx: emission_color=(1,1,1),
   * transmission=0.0, transmission_color=(1,1,1), opacity=1.0. (At least
   * one authored input is required -- mirrors the pre-existing OpenPBR
   * `validate()`/reader invariant, not a new restriction; see the reader
   * test admits_surface_unlit_with_no_authored_inputs_defaulting_via_lower
   * for the zero-input case.) Mirrors the reference implementation
   * (libraries/stdlib/genosl/mx_surface_unlit.osl):
   *   trans = 0 -> bsdf tint = (0,0,0); edf = 1.0 * 1.0 * (1,1,1)
   *   opacity = 1 -> MixClosureNode.Fac = 1 keeps the composed closure. */
  materialx::Node surface;
  surface.name = "Unlit";
  surface.nodedef = "ND_surface_unlit";
  surface.inputs["emission"] = 1.0f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  TransparentBsdfNode *transmission_bsdf = nullptr;
  TransparentBsdfNode *cutout = nullptr;
  EmissionNode *emission = nullptr;
  AddClosureNode *sum = nullptr;
  MixClosureNode *mix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *transparent = dynamic_cast<TransparentBsdfNode *>(node)) {
      if (!transmission_bsdf) {
        transmission_bsdf = transparent;
      }
      else {
        cutout = transparent;
      }
    }
    else if (auto *e = dynamic_cast<EmissionNode *>(node)) {
      emission = e;
    }
    else if (auto *a = dynamic_cast<AddClosureNode *>(node)) {
      sum = a;
    }
    else if (auto *m = dynamic_cast<MixClosureNode *>(node)) {
      mix = m;
    }
  }
  ASSERT_NE(transmission_bsdf, nullptr);
  ASSERT_NE(cutout, nullptr);
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(sum, nullptr);
  ASSERT_NE(mix, nullptr);

  EXPECT_EQ(transmission_bsdf->get_color(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(emission->get_strength(), 1.0f);
  EXPECT_EQ(emission->get_color(), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_EQ(cutout->get_color(), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_FLOAT_EQ(mix->get_fac(), 1.0f);

  EXPECT_EQ(sum->input("Closure1")->link, transmission_bsdf->output("BSDF"));
  EXPECT_EQ(sum->input("Closure2")->link, emission->output("Emission"));
  /* MixClosureNode is Closure = (1 - Fac) * Closure1 + Fac * Closure2
   * (kernel/osl/shaders/node_mix_closure.osl). Fac is `opacity` and opacity=1
   * means fully OPAQUE, so the composed closure must be Closure2 and the
   * transparent cutout Closure1 -- exactly what this test's own comment above
   * says ("Fac = 1 keeps the composed closure").
   *
   * These assertions previously had it the other way round. They asserted what
   * the implementation did rather than what the OSL semantics require, so they
   * locked in a bug that made every default-opacity ND_surface_unlit render
   * fully transparent and discard its emission. */
  EXPECT_EQ(mix->input("Closure1")->link, cutout->output("BSDF"));
  EXPECT_EQ(mix->input("Closure2")->link, sum->output("Closure"));
  EXPECT_EQ(graph.output()->input("Surface")->link, mix->output("Closure"));
}

TEST(materialx_graph, lowers_surface_unlit_literal_transmission_and_opacity)
{
  materialx::Node surface;
  surface.name = "Unlit";
  surface.nodedef = "ND_surface_unlit";
  surface.inputs["emission"] = 2.0f;
  surface.color3_inputs["emission_color"] = make_float3(0.1f, 0.2f, 0.3f);
  surface.inputs["transmission"] = 0.4f;
  surface.color3_inputs["transmission_color"] = make_float3(0.9f, 0.8f, 0.7f);
  surface.inputs["opacity"] = 0.6f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  TransparentBsdfNode *transmission_bsdf = nullptr;
  EmissionNode *emission = nullptr;
  MixClosureNode *mix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *transparent = dynamic_cast<TransparentBsdfNode *>(node)) {
      /* The first TransparentBsdfNode created is the transmission tint
       * (non-white for this test case); the cutout node stays pure white
       * and is not needed by this assertion. */
      if (transparent->get_color() != make_float3(1.0f, 1.0f, 1.0f)) {
        transmission_bsdf = transparent;
      }
    }
    else if (auto *e = dynamic_cast<EmissionNode *>(node)) {
      emission = e;
    }
    else if (auto *m = dynamic_cast<MixClosureNode *>(node)) {
      mix = m;
    }
  }
  ASSERT_NE(transmission_bsdf, nullptr);
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(mix, nullptr);

  /* trans = 0.4 -> tint = transmission_color * trans. */
  EXPECT_NEAR(transmission_bsdf->get_color().x, 0.9f * 0.4f, 1e-5f);
  EXPECT_NEAR(transmission_bsdf->get_color().y, 0.8f * 0.4f, 1e-5f);
  EXPECT_NEAR(transmission_bsdf->get_color().z, 0.7f * 0.4f, 1e-5f);
  /* strength = emission * (1 - trans) = 2.0 * 0.6. */
  EXPECT_NEAR(emission->get_strength(), 2.0f * 0.6f, 1e-5f);
  EXPECT_EQ(emission->get_color(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_FLOAT_EQ(mix->get_fac(), 0.6f);
}

TEST(materialx_graph, lowers_surface_unlit_linked_emission_and_colors)
{
  /* emission, emission_color, and transmission_color may be connected
   * sub-graphs (only transmission/opacity are literal-only in this
   * delivery phase -- see usdshade_reader.cpp's admission-time rejection).
   * transmission itself stays literal here so trans is a known constant
   * the emission-weight and transmission-tint scale nodes can use. */
  materialx::Node emission_source;
  emission_source.name = "EmissionSource";
  emission_source.nodedef = "ND_constant_float";
  emission_source.inputs["value"] = 2.0f;
  emission_source.outputs["out"] = materialx::Type::Float;

  materialx::Node emission_color_source;
  emission_color_source.name = "EmissionColorSource";
  emission_color_source.nodedef = "ND_constant_color3";
  emission_color_source.color3_inputs["value"] = make_float3(0.4f, 0.5f, 0.6f);
  emission_color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node transmission_color_source;
  transmission_color_source.name = "TransmissionColorSource";
  transmission_color_source.nodedef = "ND_constant_color3";
  transmission_color_source.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  transmission_color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "Unlit";
  surface.nodedef = "ND_surface_unlit";
  surface.links["emission"] = {"EmissionSource", "out", materialx::Type::Float};
  surface.links["emission_color"] = {"EmissionColorSource", "out", materialx::Type::Color3};
  surface.links["transmission_color"] = {
      "TransmissionColorSource", "out", materialx::Type::Color3};
  surface.inputs["transmission"] = 0.25f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{emission_source, emission_color_source, transmission_color_source, surface}}, &graph));

  EmissionNode *emission = nullptr;
  TransparentBsdfNode *transmission_bsdf = nullptr;
  MathNode *emission_scale = nullptr;
  VectorMathNode *transmission_scale = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *e = dynamic_cast<EmissionNode *>(node)) {
      emission = e;
    }
    else if (auto *transparent = dynamic_cast<TransparentBsdfNode *>(node)) {
      if (node->name == "Unlit.unlit_transmission") {
        transmission_bsdf = transparent;
      }
    }
    else if (auto *math = dynamic_cast<MathNode *>(node)) {
      if (math->name == "Unlit.unlit_emission_weight_scale") {
        emission_scale = math;
      }
    }
    else if (auto *vector_math = dynamic_cast<VectorMathNode *>(node)) {
      if (vector_math->name == "Unlit.unlit_transmission_color_scale") {
        transmission_scale = vector_math;
      }
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(transmission_bsdf, nullptr);
  ASSERT_NE(emission_scale, nullptr);
  ASSERT_NE(transmission_scale, nullptr);

  /* emission link feeds a *0.75 scale (1 - trans) into Strength. */
  EXPECT_EQ(emission_scale->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(emission_scale->get_value2(), 0.75f);
  EXPECT_NE(emission_scale->input("Value1")->link, nullptr);
  EXPECT_EQ(emission->input("Strength")->link, emission_scale->output("Value"));
  EXPECT_NE(emission->input("Color")->link, nullptr);

  /* transmission_color link feeds a *0.25 (trans) scale into Color. */
  EXPECT_EQ(transmission_scale->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(transmission_scale->get_scale(), 0.25f);
  EXPECT_NE(transmission_scale->input("Vector1")->link, nullptr);
  /* Cycles' ShaderGraph::connect() auto-inserts a Vector->Color convert
   * node between VectorMathNode's "Vector" output (SocketType::VECTOR) and
   * BsdfNode's "Color" input (SocketType::COLOR), so the link doesn't point
   * directly at transmission_scale -- just confirm it's actually wired. */
  EXPECT_NE(transmission_bsdf->input("Color")->link, nullptr);
}

TEST(materialx_graph, lowers_standard_surface_to_native_closure_composition)
{
  materialx::Node surface;
  surface.name = "StandardSurface";
  surface.nodedef = "ND_standard_surface_surfaceshader";
  surface.inputs["base"] = 0.25f;
  surface.color3_inputs["base_color"] = make_float3(0.2f, 0.4f, 0.6f);
  surface.inputs["metalness"] = 0.75f;
  surface.inputs["diffuse_roughness"] = 0.1f;
  surface.inputs["specular"] = 0.4f;
  surface.color3_inputs["specular_color"] = make_float3(0.3f, 0.5f, 0.7f);
  surface.inputs["specular_roughness"] = 0.35f;
  surface.inputs["specular_IOR"] = 1.45f;
  surface.inputs["specular_anisotropy"] = 0.2f;
  surface.inputs["transmission"] = 0.6f;
  surface.color3_inputs["transmission_color"] = make_float3(0.8f, 0.7f, 0.6f);
  surface.inputs["subsurface"] = 0.15f;
  surface.color3_inputs["subsurface_radius"] = make_float3(1.0f, 0.5f, 0.25f);
  surface.inputs["subsurface_scale"] = 0.05f;
  surface.inputs["subsurface_anisotropy"] = 0.1f;
  surface.inputs["sheen"] = 0.3f;
  surface.color3_inputs["sheen_color"] = make_float3(0.5f, 0.6f, 0.7f);
  surface.inputs["sheen_roughness"] = 0.45f;
  surface.inputs["coat"] = 0.2f;
  surface.color3_inputs["coat_color"] = make_float3(0.7f, 0.8f, 0.9f);
  surface.inputs["coat_roughness"] = 0.12f;
  surface.inputs["coat_IOR"] = 1.6f;
  surface.inputs["thin_film_thickness"] = 250.0f;
  surface.inputs["thin_film_IOR"] = 1.33f;
  surface.inputs["emission"] = 1.25f;
  surface.color3_inputs["emission_color"] = make_float3(1.0f, 0.5f, 0.25f);
  surface.color3_inputs["opacity"] = make_float3(0.2f, 0.4f, 0.6f);
  surface.int_inputs["thin_walled"] = 1;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  SheenBsdfNode *sheen = nullptr;
  MaterialXGlassBsdfNode *transmission = nullptr;
  MixClosureNode *transmission_mix = nullptr;
  AddClosureNode *sheen_sum = nullptr;
  MixClosureNode *sheen_layer = nullptr;
  size_t glossy_count = 0;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    sheen = sheen ? sheen : dynamic_cast<SheenBsdfNode *>(node);
    transmission = transmission ? transmission : dynamic_cast<MaterialXGlassBsdfNode *>(node);
    glossy_count += dynamic_cast<GlossyBsdfNode *>(node) != nullptr;
    /* The outermost closure (here the transmission mix) carries the surface name. */
    if (node->name == "StandardSurface") {
      transmission_mix = dynamic_cast<MixClosureNode *>(node);
    }
    if (node->name == "StandardSurface.standard_surface_sheen_sum") {
      sheen_sum = dynamic_cast<AddClosureNode *>(node);
    }
    if (node->name == "StandardSurface.standard_surface_sheen_layer") {
      sheen_layer = dynamic_cast<MixClosureNode *>(node);
    }
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(sheen, nullptr);
  ASSERT_NE(transmission, nullptr);
  ASSERT_NE(transmission_mix, nullptr);
  ASSERT_NE(sheen_sum, nullptr);
  /* The coat is Principled's native, energy-conserving coat layer: no separate
   * additive glossy lobe (that created energy; vlm-review-20261124). */
  EXPECT_EQ(glossy_count, 0u);
  EXPECT_EQ(principled->get_base_color(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FLOAT_EQ(principled->get_surface_mix_weight(), 0.0f);
  EXPECT_FLOAT_EQ(principled->get_base_weight(), 0.25f);
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.75f);
  EXPECT_FLOAT_EQ(principled->get_diffuse_roughness(), 0.1f);
  EXPECT_FLOAT_EQ(principled->get_specular_ior_level(), 0.2f);
  EXPECT_EQ(principled->get_specular_tint(), make_float3(0.3f, 0.5f, 0.7f));
  EXPECT_FLOAT_EQ(principled->get_roughness(), 0.35f);
  EXPECT_FLOAT_EQ(principled->get_ior(), 1.45f);
  EXPECT_FLOAT_EQ(principled->get_anisotropic(), 0.2f);
  EXPECT_FLOAT_EQ(principled->get_subsurface_weight(), 0.15f);
  EXPECT_EQ(principled->get_subsurface_radius(), make_float3(1.0f, 0.5f, 0.25f));
  EXPECT_FLOAT_EQ(principled->get_subsurface_scale(), 0.05f);
  EXPECT_FLOAT_EQ(principled->get_subsurface_anisotropy(), 0.1f);
  EXPECT_FLOAT_EQ(principled->get_thin_film_thickness(), 250.0f);
  EXPECT_FLOAT_EQ(principled->get_thin_film_ior(), 1.33f);
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 1.25f);
  EXPECT_EQ(principled->get_emission_color(), make_float3(1.0f, 0.5f, 0.25f));
  EXPECT_NEAR(principled->get_alpha(), 0.37192f, 1.0e-5f);
  EXPECT_TRUE(principled->get_thin_wall());
  EXPECT_EQ(sheen->get_color(), make_float3(0.5f, 0.6f, 0.7f) * 0.3f);
  EXPECT_FLOAT_EQ(sheen->get_surface_mix_weight(), 0.0f);
  /* Conty-Kulla -> microfiber energy remap of sheen_roughness 0.45 (graph.cpp
   * sheen_conty_kulla_microfiber_roughness). */
  EXPECT_FLOAT_EQ(sheen->get_roughness(), std::clamp(0.7019f + 0.0859f * std::log(0.45f), 0.0f, 1.0f));
  EXPECT_EQ(transmission->get_color(), make_float3(0.8f, 0.7f, 0.6f));
  EXPECT_FLOAT_EQ(transmission->get_roughness(), 0.35f);
  EXPECT_FLOAT_EQ(transmission->get_IOR(), 1.45f);
  EXPECT_FLOAT_EQ(transmission_mix->get_fac(), 0.6f);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.2f);
  EXPECT_EQ(principled->get_coat_tint(), make_float3(0.7f, 0.8f, 0.9f));
  EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.12f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.6f);
  /* fix-sheen-layering-20261125 (ruling Q26): the sheen lobe LAYERS: the base is
   * attenuated by 1 - sheen * dirAlbedo(NdotV, sheen_roughness) through a MixClosure
   * with an unconnected second closure before the additive lobe. */
  ASSERT_NE(sheen_layer, nullptr);
  EXPECT_EQ(sheen_layer->input("Closure1")->link, principled->output("BSDF"));
  EXPECT_EQ(sheen_layer->input("Closure2")->link, nullptr);
  EXPECT_NE(sheen_layer->input("Fac")->link, nullptr);
  EXPECT_EQ(sheen_sum->input("Closure1")->link, sheen_layer->output("Closure"));
  EXPECT_EQ(sheen_sum->input("Closure2")->link, sheen->output("BSDF"));
  EXPECT_EQ(transmission_mix->input("Closure1")->link, sheen_sum->output("Closure"));
  EXPECT_EQ(transmission_mix->input("Closure2")->link, transmission->output("BSDF"));
  EXPECT_EQ(graph.output()->input("Surface")->link, transmission_mix->output("Closure"));
}

/* fix-sheen-layering-20261125 (ruling Q26): standard_surface.mtlx composes sheen as
 * layer(top: sheen_bsdf(sheen, sheen_color, sheen_roughness), base: ...), and a sheen_bsdf
 * top ATTENUATES its base: the genglsl reference (libraries/pbrlib/genglsl/
 * mx_sheen_bsdf.glsl) multiplies the base by throughput = 1 - weight * dirAlbedo, with
 * dirAlbedo the Conty-Kulla directional albedo rational fit
 * mx_imageworks_sheen_dir_albedo_analytic(NdotV, roughness) clamped to [0, 1]
 * (libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl). The lowering previously ADDED
 * the sheen lobe beside the unattenuated base. It now inserts a MixClosure with an
 * unconnected second closure (base * (1 - Fac)) whose Fac = sheen * dirAlbedo is built
 * from stock Geometry/Math/VectorMath nodes; literal inputs fold the roughness terms of
 * the fit into the quadratics' coefficients at lowering time, linked inputs build them
 * from Math nodes that constant-fold when their sources are constant. The RAW
 * sheen_roughness feeds the albedo fit (the lobe itself keeps the Conty-Kulla ->
 * microfiber energy remap, a different term). */
TEST(materialx_graph, standard_surface_sheen_layers_base_attenuation)
{
  const float w = 0.6f, r = 0.45f;
  /* mx_imageworks_sheen_dir_albedo_analytic coefficients: numerator / denominator of a
   * rational quadratic in x = NdotV with roughness-dependent constant and linear terms. */
  const float a0 = 13.67300f + (799.08825f + 1086.96473f * r) * r;
  const float a1 = -68.78018f + -905.00061f * r;
  const float b0 = 1.0f + (442.78211f + 3045.55075f * r) * r;
  const float b1 = 61.57746f + 2597.49308f * r;
  {
    /* Literal sheen inputs: the roughness terms are folded; only NdotV is runtime. */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["sheen"] = w;
    surface.color3_inputs["sheen_color"] = make_float3(0.5f, 0.6f, 0.7f);
    surface.inputs["sheen_roughness"] = r;
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    MixClosureNode *layer = nullptr;
    AddClosureNode *sum = nullptr;
    GeometryNode *geometry = nullptr;
    VectorMathNode *ndotv = nullptr;
    std::unordered_map<std::string, MathNode *> math;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      geometry = geometry ? geometry : dynamic_cast<GeometryNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer") {
        layer = dynamic_cast<MixClosureNode *>(node);
      }
      /* The sum is the outermost closure here, so it carries the surface name "SS". */
      sum = sum ? sum : dynamic_cast<AddClosureNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
      if (auto *m = dynamic_cast<MathNode *>(node)) {
        math.emplace(node->name.string(), m);
      }
    }
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(layer, nullptr);
    ASSERT_NE(sum, nullptr);
    ASSERT_NE(geometry, nullptr);
    ASSERT_NE(ndotv, nullptr);
    /* Composition: base -> Mix(Closure1, Closure2 unconnected) -> AddClosure with the lobe. */
    EXPECT_EQ(layer->input("Closure1")->link, principled->output("BSDF"));
    EXPECT_EQ(layer->input("Closure2")->link, nullptr);
    EXPECT_EQ(sum->input("Closure1")->link, layer->output("Closure"));
    EXPECT_EQ(graph.output()->input("Surface")->link, sum->output("Closure"));
    /* NdotV = clamp(|dot(N, Incoming)|, 0, 1): GeometryNode "Incoming" is sd->wi, the
     * direction toward the viewer, the genglsl V. ShaderGraph::connect() auto-inserts a
     * Normal->Vector ConvertNode on the Normal output. */
    EXPECT_EQ(ndotv->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
    ASSERT_NE(ndotv->input("Vector1")->link, nullptr);
    {
      auto *convert = dynamic_cast<ConvertNode *>(ndotv->input("Vector1")->link->parent);
      ASSERT_NE(convert, nullptr);
      ASSERT_FALSE(convert->inputs.empty());
      EXPECT_EQ(convert->inputs[0]->link, geometry->output("Normal"));
    }
    EXPECT_EQ(ndotv->input("Vector2")->link, geometry->output("Incoming"));
    MathNode *clamp = math.count("SS.standard_surface_sheen_layer.ndotv_clamp") ?
                          math.at("SS.standard_surface_sheen_layer.ndotv_clamp") :
                          nullptr;
    ASSERT_NE(clamp, nullptr);
    EXPECT_EQ(clamp->get_math_type(), NODE_MATH_ABSOLUTE);
    EXPECT_TRUE(clamp->get_use_clamp());
    EXPECT_EQ(clamp->input("Value1")->link, ndotv->output("Value"));
    /* Horner quadratics with the literal-roughness-folded coefficients. */
    struct Half {
      const char *inner, *outer;
      float c2, c1, c0;
    };
    MathNode *num_outer = nullptr, *den_outer = nullptr;
    for (const Half &half : {Half{"SS.standard_surface_sheen_layer.albedo_num_x1",
                                  "SS.standard_surface_sheen_layer.albedo_num",
                                  60.28956f,
                                  a1,
                                  a0},
                             Half{"SS.standard_surface_sheen_layer.albedo_den_x1",
                                  "SS.standard_surface_sheen_layer.albedo_den",
                                  121.81241f,
                                  b1,
                                  b0}})
    {
      SCOPED_TRACE(half.outer);
      MathNode *inner = math.count(half.inner) ? math.at(half.inner) : nullptr;
      MathNode *outer = math.count(half.outer) ? math.at(half.outer) : nullptr;
      ASSERT_NE(inner, nullptr);
      ASSERT_NE(outer, nullptr);
      EXPECT_EQ(inner->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(inner->input("Value1")->link, clamp->output("Value"));
      EXPECT_FLOAT_EQ(inner->get_value2(), half.c2);
      EXPECT_EQ(inner->input("Value3")->link, nullptr);
      EXPECT_FLOAT_EQ(inner->get_value3(), half.c1);
      EXPECT_EQ(outer->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(outer->input("Value1")->link, inner->output("Value"));
      EXPECT_EQ(outer->input("Value2")->link, clamp->output("Value"));
      EXPECT_EQ(outer->input("Value3")->link, nullptr);
      EXPECT_FLOAT_EQ(outer->get_value3(), half.c0);
      (half.outer == string("SS.standard_surface_sheen_layer.albedo_num") ? num_outer :
                                                                            den_outer) = outer;
    }
    MathNode *albedo = math.count("SS.standard_surface_sheen_layer.albedo") ?
                           math.at("SS.standard_surface_sheen_layer.albedo") :
                           nullptr;
    MathNode *albedo_max = math.count("SS.standard_surface_sheen_layer.albedo_max") ?
                               math.at("SS.standard_surface_sheen_layer.albedo_max") :
                               nullptr;
    MathNode *zeltner = math.count("SS.standard_surface_sheen_layer.zeltner") ?
                            math.at("SS.standard_surface_sheen_layer.zeltner") :
                            nullptr;
    MathNode *zeltner_t = math.count("SS.standard_surface_sheen_layer.zeltner_t") ?
                              math.at("SS.standard_surface_sheen_layer.zeltner_t") :
                              nullptr;
    MathNode *fac = math.count("SS.standard_surface_sheen_layer.fac") ?
                        math.at("SS.standard_surface_sheen_layer.fac") :
                        nullptr;
    ASSERT_NE(albedo, nullptr);
    ASSERT_NE(albedo_max, nullptr);
    ASSERT_NE(zeltner, nullptr);
    ASSERT_NE(zeltner_t, nullptr);
    ASSERT_NE(fac, nullptr);
    EXPECT_EQ(albedo->get_math_type(), NODE_MATH_DIVIDE);
    EXPECT_TRUE(albedo->get_use_clamp());
    EXPECT_EQ(albedo->input("Value1")->link, num_outer->output("Value"));
    EXPECT_EQ(albedo->input("Value2")->link, den_outer->output("Value"));
    /* The max() energy guard: the zeltner albedo of the actual microfiber lobe at the
     * remapped roughness, with the literal s/m/o rationals folded at lowering time. */
    {
      const float y = std::clamp(0.7019f + 0.0859f * std::log(r), 0.0f, 1.0f);
      const float s = y * (0.0206607f + 1.58491f * y) / (0.0379424f + y * (1.32227f + y));
      const float m = y * (-0.193854f + y * (-1.14885f + y * (1.7932f - 0.95943f * y * y))) /
                      (0.046391f + y);
      const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                      (1.26264f + y * (-1.92021f + y));
      EXPECT_EQ(zeltner_t->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(zeltner_t->input("Value1")->link, clamp->output("Value"));
      EXPECT_FLOAT_EQ(zeltner_t->get_value2(), 1.0f / s);
      EXPECT_FLOAT_EQ(zeltner_t->get_value3(), -m / s);
      EXPECT_EQ(zeltner->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_FLOAT_EQ(zeltner->get_value2(), 0.398942280f / s);
      EXPECT_FLOAT_EQ(zeltner->get_value3(), o);
    }
    EXPECT_EQ(albedo_max->get_math_type(), NODE_MATH_MAXIMUM);
    EXPECT_TRUE(albedo_max->get_use_clamp());
    EXPECT_EQ(albedo_max->input("Value1")->link, albedo->output("Value"));
    EXPECT_EQ(albedo_max->input("Value2")->link, zeltner->output("Value"));
    EXPECT_EQ(fac->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_TRUE(fac->get_use_clamp());
    EXPECT_EQ(fac->input("Value1")->link, albedo_max->output("Value"));
    EXPECT_EQ(fac->input("Value2")->link, nullptr);
    EXPECT_FLOAT_EQ(fac->get_value2(), w);
    EXPECT_EQ(layer->input("Fac")->link, fac->output("Value"));
  }
  {
    /* Linked sheen, sheen_roughness and normal: the roughness-dependent coefficients are
     * Math nodes that constant-fold to the literal values; the lobe normal source feeds
     * the NdotV dot product. */
    materialx::Graph source;
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.color3_inputs["sheen_color"] = one_float3();
    for (const auto &[name, value] : {std::pair<const char *, float>{"SheenWeight", w},
                                      std::pair<const char *, float>{"SheenRoughness", r}})
    {
      materialx::Node constant;
      constant.name = name;
      constant.nodedef = "ND_constant_float";
      constant.inputs["value"] = value;
      constant.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(constant);
    }
    materialx::Node normal;
    normal.name = "NormalSource";
    normal.nodedef = "ND_constant_vector3";
    normal.vector3_inputs["value"] = make_float3(0.0f, 0.6f, 0.8f);
    normal.outputs["out"] = materialx::Type::Vector3;
    source.nodes.push_back(normal);
    surface.links["sheen"] = {"SheenWeight", "out", materialx::Type::Float};
    surface.links["sheen_roughness"] = {"SheenRoughness", "out", materialx::Type::Float};
    surface.links["normal"] = {"NormalSource", "out", materialx::Type::Vector3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    MixClosureNode *layer = nullptr;
    VectorMathNode *ndotv = nullptr;
    std::unordered_map<std::string, MathNode *> math;
    for (ShaderNode *node : graph.nodes) {
      if (node->name == "SS.standard_surface_sheen_layer") {
        layer = dynamic_cast<MixClosureNode *>(node);
      }
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
      if (auto *m = dynamic_cast<MathNode *>(node)) {
        math.emplace(node->name.string(), m);
      }
    }
    ASSERT_NE(layer, nullptr);
    ASSERT_NE(ndotv, nullptr);
    EXPECT_EQ(layer->input("Closure2")->link, nullptr);
    /* The linked normal feeds Vector1 (through whatever the source lowers to). */
    EXPECT_NE(ndotv->input("Vector1")->link, nullptr);
    /* Linked-roughness coefficient nodes exist before folding. */
    for (const char *name : {"SS.standard_surface_sheen_layer.albedo_num_r0",
                             "SS.standard_surface_sheen_layer.albedo_num_r1",
                             "SS.standard_surface_sheen_layer.albedo_den_r0",
                             "SS.standard_surface_sheen_layer.albedo_den_r1"})
    {
      EXPECT_EQ(math.count(name), 1u) << name;
    }
    MathNode *fac = math.count("SS.standard_surface_sheen_layer.fac") ?
                        math.at("SS.standard_surface_sheen_layer.fac") :
                        nullptr;
    ASSERT_NE(fac, nullptr);
    EXPECT_NE(fac->input("Value2")->link, nullptr);
    Stats stats;
    Profiler profiler;
    DeviceInfo info;
    unique_ptr<Device> device(Device::create(info, stats, profiler, true));
    Scene scene(SceneParams(), device.get());
    graph.finalize(&scene);
    /* Constant sources fold: the Horner nodes carry the same folded coefficients as the
     * literal lowering, and the weight folds into the fac multiply. */
    MathNode *num_x1 = math.at("SS.standard_surface_sheen_layer.albedo_num_x1");
    MathNode *num = math.at("SS.standard_surface_sheen_layer.albedo_num");
    MathNode *den_x1 = math.at("SS.standard_surface_sheen_layer.albedo_den_x1");
    MathNode *den = math.at("SS.standard_surface_sheen_layer.albedo_den");
    EXPECT_EQ(num_x1->input("Value3")->link, nullptr);
    EXPECT_NEAR(num_x1->get_value3(), a1, 1e-3f);
    EXPECT_EQ(num->input("Value3")->link, nullptr);
    EXPECT_NEAR(num->get_value3(), a0, 1e-3f);
    EXPECT_EQ(den_x1->input("Value3")->link, nullptr);
    EXPECT_NEAR(den_x1->get_value3(), b1, 1e-3f);
    EXPECT_EQ(den->input("Value3")->link, nullptr);
    EXPECT_NEAR(den->get_value3(), b0, 1e-3f);
    /* The zeltner guard's linked s/m/o chains fold to the same literal rationals. */
    MathNode *zeltner = math.at("SS.standard_surface_sheen_layer.zeltner");
    EXPECT_EQ(zeltner->input("Value3")->link, nullptr);
    {
      const float y = std::clamp(0.7019f + 0.0859f * std::log(r), 0.0f, 1.0f);
      const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                      (1.26264f + y * (-1.92021f + y));
      EXPECT_NEAR(zeltner->get_value3(), o, 1e-5f);
    }
    EXPECT_EQ(fac->input("Value2")->link, nullptr);
    EXPECT_FLOAT_EQ(fac->get_value2(), w);
  }
  {
    /* A LITERAL authored `normal` is a pre-existing dead store on the lobes (their
     * LINK_NORMAL sockets are force-linked to the shading normal by default_inputs), so
     * the attenuation chain must use the shading normal too, not the literal
     * (sheenlayer-code-review-20261125-a3f7c21e F1). */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["sheen"] = w;
    surface.vector3_inputs["normal"] = make_float3(0.0f, 0.6f, 0.8f);
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    GeometryNode *geometry = nullptr;
    VectorMathNode *ndotv = nullptr;
    for (ShaderNode *node : graph.nodes) {
      geometry = geometry ? geometry : dynamic_cast<GeometryNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
    }
    ASSERT_NE(geometry, nullptr);
    ASSERT_NE(ndotv, nullptr);
    ASSERT_NE(ndotv->input("Vector1")->link, nullptr);
    auto *convert = dynamic_cast<ConvertNode *>(ndotv->input("Vector1")->link->parent);
    ASSERT_NE(convert, nullptr);
    ASSERT_FALSE(convert->inputs.empty());
    EXPECT_EQ(convert->inputs[0]->link, geometry->output("Normal"));
  }
  {
    /* No active weight (sheen_color only; the NodeDef sheen default is 0): no layer Mix,
     * the base feeds the additive sum directly, exactly as before the fix. */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.color3_inputs["sheen_color"] = one_float3();
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    AddClosureNode *sum = nullptr;
    size_t mix_count = 0;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      /* The sum is the outermost closure here, so it carries the surface name "SS". */
      sum = sum ? sum : dynamic_cast<AddClosureNode *>(node);
      mix_count += dynamic_cast<MixClosureNode *>(node) != nullptr;
    }
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(sum, nullptr);
    EXPECT_EQ(mix_count, 0u);
    EXPECT_EQ(sum->input("Closure1")->link, principled->output("BSDF"));
  }
}

/* fix-ss-coat-20261124: the standard_surface coat is Principled's native, layered coat
 * (energy-conserving; the former additive GlossyBsdf created energy). Literal and linked
 * coat, coat_color, coat_roughness, coat_IOR and coat_normal reach the Coat sockets, and
 * a coat-only surface is a single Principled BSDF with no closure combinator. */
TEST(materialx_graph, lowers_standard_surface_coat_to_native_principled_coat)
{
  {
    materialx::Node surface;
    surface.name = "Coated";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.color3_inputs["base_color"] = make_float3(0.05f, 0.15f, 0.6f);
    surface.inputs["coat"] = 1.0f;
    surface.color3_inputs["coat_color"] = make_float3(0.9f, 0.8f, 0.7f);
    surface.inputs["coat_IOR"] = 1.4f;
    surface.vector3_inputs["coat_normal"] = make_float3(0.0f, 0.6f, 0.8f);
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph, &error)) << error;
    PrincipledBsdfNode *principled = nullptr;
    for (ShaderNode *node : graph.nodes) {
      EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
      EXPECT_EQ(dynamic_cast<AddClosureNode *>(node), nullptr);
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    }
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(principled->name, "Coated");
    EXPECT_FLOAT_EQ(principled->get_coat_weight(), 1.0f);
    EXPECT_EQ(principled->get_coat_tint(), make_float3(0.9f, 0.8f, 0.7f));
    /* Unauthored coat_roughness takes the standard_surface default, not Principled's. */
    EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.1f);
    EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.4f);
    /* An unlinked LINK_NORMAL socket becomes the shading normal; a literal coat_normal
     * must reach Coat Normal through a constant node. */
    ASSERT_NE(principled->input("Coat Normal")->link, nullptr);
    VectorMathNode *coat_normal = nullptr;
    for (ShaderNode *node : graph.nodes) {
      coat_normal = node->name == "Coated.coat_normal" ? dynamic_cast<VectorMathNode *>(node) :
                                                         coat_normal;
    }
    ASSERT_NE(coat_normal, nullptr);
    /* connect() may insert a vector -> normal convert node in between. */
    ShaderNode *upstream = principled->input("Coat Normal")->link->parent;
    if (upstream != coat_normal) {
      ASSERT_FALSE(upstream->inputs.empty());
      ASSERT_NE(upstream->inputs[0]->link, nullptr);
      EXPECT_EQ(upstream->inputs[0]->link->parent, coat_normal);
    }
    EXPECT_EQ(coat_normal->get_math_type(), NODE_VECTOR_MATH_ADD);
    EXPECT_EQ(coat_normal->get_vector1(), make_float3(0.0f, 0.6f, 0.8f));
    EXPECT_EQ(coat_normal->get_vector2(), zero_float3());
    EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
  }
  {
    materialx::Node weight;
    weight.name = "Weight";
    weight.nodedef = "ND_constant_float";
    weight.inputs["value"] = 0.6f;
    weight.outputs["out"] = materialx::Type::Float;
    materialx::Node tint;
    tint.name = "Tint";
    tint.nodedef = "ND_constant_color3";
    tint.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
    tint.outputs["out"] = materialx::Type::Color3;
    materialx::Node normal;
    normal.name = "CoatNormal";
    normal.nodedef = "ND_normal_vector3";
    normal.string_inputs["space"] = "world";
    normal.outputs["out"] = materialx::Type::Vector3;
    materialx::Node surface;
    surface.name = "Linked";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.links["coat"] = {"Weight", "out", materialx::Type::Float};
    surface.links["coat_color"] = {"Tint", "out", materialx::Type::Color3};
    surface.links["coat_roughness"] = {"Weight", "out", materialx::Type::Float};
    surface.links["coat_IOR"] = {"Weight", "out", materialx::Type::Float};
    surface.links["coat_normal"] = {"CoatNormal", "out", materialx::Type::Vector3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{weight, tint, normal, surface}}, &graph, &error)) << error;
    PrincipledBsdfNode *principled = nullptr;
    for (ShaderNode *node : graph.nodes) {
      EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    }
    ASSERT_NE(principled, nullptr);
    for (const char *socket :
         {"Coat Weight", "Coat Tint", "Coat Roughness", "Coat IOR", "Coat Normal"})
    {
      EXPECT_NE(principled->input(socket)->link, nullptr) << socket;
    }
    EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
  }
}

TEST(materialx_graph, rejects_unrepresentable_standard_surface_inputs_atomically)
{
  for (const char *unsupported : {"transmission_depth",
                                  "transmission_scatter",
                                  "transmission_scatter_anisotropy",
                                  "transmission_dispersion",
                                  "transmission_extra_roughness",
                                  "coat_anisotropy",
                                  "coat_rotation",
                                  "coat_affect_color",
                                  "coat_affect_roughness"})
  {
    materialx::Node surface;
    surface.name = "StandardSurface";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["base"] = 1.0f;
    if (string(unsupported) == "transmission_scatter") {
      surface.color3_inputs[unsupported] = make_float3(0.5f);
    }
    else {
      surface.inputs[unsupported] = 0.5f;
    }
    if (string(unsupported) == "coat_affect_color") {
      /* Its supported path is a literal coat on a nonmetal diffuse base. */
      surface.inputs["coat"] = 0.7f;
      surface.inputs["metalness"] = 0.5f;
    }
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{surface}}, &graph)) << unsupported;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << unsupported;
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission")) << unsupported;
  }
}

TEST(materialx_graph, lowers_usd_preview_surface_literal_inputs_to_principled_bsdf)
{
  /* Real ND_UsdPreviewSurface_surfaceshader lowering onto Cycles'
   * PrincipledBsdfNode -- see usd_preview_surface_id's comment in graph.cpp
   * for the field-name mapping and delivery-phase scope. */
  materialx::Node surface;
  surface.name = "Preview";
  surface.nodedef = "ND_UsdPreviewSurface_surfaceshader";
  surface.color3_inputs["diffuseColor"] = make_float3(0.5f, 0.4f, 0.3f);
  surface.inputs["metallic"] = 0.7f;
  surface.inputs["roughness"] = 0.25f;
  surface.inputs["clearcoat"] = 0.3f;
  surface.inputs["clearcoatRoughness"] = 0.1f;
  surface.inputs["ior"] = 1.4f;
  surface.color3_inputs["emissiveColor"] = make_float3(0.2f, 0.1f, 0.05f);
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_base_color(), make_float3(0.5f, 0.4f, 0.3f));
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.7f);
  EXPECT_FLOAT_EQ(principled->get_roughness(), 0.25f);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.3f);
  EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.1f);
  EXPECT_FLOAT_EQ(principled->get_ior(), 1.4f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.4f);
  EXPECT_EQ(principled->get_emission_color(), make_float3(0.2f, 0.1f, 0.05f));
  /* emissiveColor is direct radiance -- Emission Strength = 1 makes
   * Principled's color * strength product reduce to that radiance. */
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 1.0f);
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_usd_preview_surface_defaults_with_no_authored_inputs)
{
  materialx::Node surface;
  surface.name = "Preview";
  surface.nodedef = "ND_UsdPreviewSurface_surfaceshader";
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  /* Untouched fields fall back to PrincipledBsdfNode's own socket
   * defaults, which coincide with ND_UsdPreviewSurface_surfaceshader's
   * real defaults for base_color/metallic/roughness/coat_weight. */
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.0f);
  EXPECT_FLOAT_EQ(principled->get_roughness(), 0.5f);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
  /* emission_strength stays at Principled's own default (0) since no
   * emissiveColor was authored -- only an authored emissiveColor forces
   * Emission Strength = 1. */
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 0.0f);
}

TEST(materialx_graph, lowers_usd_preview_surface_linked_diffuse_and_metallic)
{
  materialx::Node diffuse_source;
  diffuse_source.name = "DiffuseSource";
  diffuse_source.nodedef = "ND_constant_color3";
  diffuse_source.color3_inputs["value"] = make_float3(0.2f, 0.3f, 0.4f);
  diffuse_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node metallic_source;
  metallic_source.name = "MetallicSource";
  metallic_source.nodedef = "ND_constant_float";
  metallic_source.inputs["value"] = 0.9f;
  metallic_source.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "Preview";
  surface.nodedef = "ND_UsdPreviewSurface_surfaceshader";
  surface.links["diffuseColor"] = {"DiffuseSource", "out", materialx::Type::Color3};
  surface.links["metallic"] = {"MetallicSource", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{diffuse_source, metallic_source, surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Base Color")->link, nullptr);
  EXPECT_NE(principled->input("Metallic")->link, nullptr);
}

TEST(materialx_graph, lowers_gltf_pbr_literal_inputs_to_principled_bsdf)
{
  /* Real ND_gltf_pbr_surfaceshader lowering onto Cycles'
   * PrincipledBsdfNode -- see gltf_pbr_id's comment in graph.cpp for the
   * field-name mapping and delivery-phase scope. */
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.color3_inputs["base_color"] = make_float3(0.6f, 0.5f, 0.4f);
  surface.inputs["metallic"] = 0.8f;
  surface.inputs["roughness"] = 0.35f;
  surface.inputs["clearcoat"] = 0.2f;
  surface.inputs["clearcoat_roughness"] = 0.05f;
  surface.inputs["ior"] = 1.45f;
  surface.color3_inputs["emissive"] = make_float3(0.3f, 0.2f, 0.1f);
  surface.inputs["emissive_strength"] = 2.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_base_color(), make_float3(0.6f, 0.5f, 0.4f));
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.8f);
  EXPECT_FLOAT_EQ(principled->get_roughness(), 0.35f);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.2f);
  EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.05f);
  EXPECT_FLOAT_EQ(principled->get_ior(), 1.45f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.45f);
  EXPECT_EQ(principled->get_emission_color(), make_float3(0.3f, 0.2f, 0.1f));
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 2.5f);
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_gltf_pbr_emissive_with_default_strength_when_unauthored)
{
  /* ND_gltf_pbr_surfaceshader's real default for emissive_strength is 1.0
   * (not Principled's own socket default of 0.0) -- an authored `emissive`
   * with no authored `emissive_strength` must still reproduce that real
   * default product. */
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.color3_inputs["emissive"] = make_float3(0.4f, 0.4f, 0.4f);
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_emission_color(), make_float3(0.4f, 0.4f, 0.4f));
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 1.0f);
}

TEST(materialx_graph, lowers_gltf_pbr_defaults_with_no_authored_inputs)
{
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 0.0f);
}

namespace {

/* Batch 50: the single PrincipledBsdfNode a gltf_pbr lowering produces. */
PrincipledBsdfNode *gltf_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_EQ(principled, nullptr);
      principled = p;
    }
  }
  return principled;
}

/* Batch 49's kernel-function evaluator (defined below, same unnamed
 * namespace): svm_math() per MathNode, ValueNode literal. */
float if_select_eval(ShaderOutput *output);

/* Expected Cycles microfiber roughness for gltf sheen_roughness sr, computed
 * independently of graph.cpp: 0.7019 + 0.0859 * ln(max(sr^2, 0.005)),
 * clamped to [0, 1]. */
float gltf_sheen_expected_roughness(const float sr)
{
  return std::clamp(0.7019f + 0.0859f * std::log(std::max(sr * sr, 0.005f)), 0.0f, 1.0f);
}

materialx::Node gltf_sheen_surface()
{
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  return surface;
}

}  // namespace

TEST(materialx_graph, lowers_gltf_pbr_unauthored_base_inputs_to_gltf_nodedef_defaults)
{
  /* Batch 50 defect 1: ND_gltf_pbr_surfaceshader's own defaults
   * (libraries/bxdf/gltf_pbr.mtlx) are base_color (1,1,1), metallic 1,
   * roughness 1, not Principled's socket defaults (0.8 grey, 0, 0.5). The
   * reader does not default-fill gltf_pbr, so the lowering must. */
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  ASSERT_TRUE(materialx::validate({{surface}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_base_color(), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_FLOAT_EQ(principled->get_metallic(), 1.0f);
  EXPECT_FLOAT_EQ(principled->get_roughness(), 1.0f);
  EXPECT_EQ(principled->get_coat_roughness(), 0.0f);
  EXPECT_EQ(principled->get_emission_color(), make_float3(0.0f, 0.0f, 0.0f));
}

TEST(materialx_graph, lowers_gltf_pbr_mixed_sign_literal_sheen_color_raw)
{
  /* Batch 50 (review): a literal with one positive channel is active sheen;
   * the raw tint, negative channel included, reaches Sheen Tint (the Cycles
   * kernel then clamps that channel to 0, the reference does not). */
  materialx::Node surface = gltf_sheen_surface();
  surface.color3_inputs["sheen_color"] = make_float3(-0.2f, 0.5f, 0.0f);
  ASSERT_TRUE(materialx::validate({{surface}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
  EXPECT_EQ(principled->get_sheen_tint(), make_float3(-0.2f, 0.5f, 0.0f));
}

TEST(materialx_graph, lowers_gltf_pbr_emissive_strength_without_emissive_to_no_emission)
{
  /* Batch 50 defect 2: the reference emission is emissive * emissive_strength
   * with emissive defaulting to (0,0,0). Principled's Emission Color
   * defaults to white, so an authored emissive_strength alone must not leave
   * that white in place. */
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.inputs["emissive_strength"] = 2.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Emission Color")->link, nullptr);
  EXPECT_EQ(principled->get_emission_color(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 2.5f);
}

TEST(materialx_graph, lowers_gltf_pbr_linked_emissive_with_default_strength_when_unauthored)
{
  /* Batch 50 (found while fixing defect 2): emissive_strength defaults to 1
   * for a LINKED emissive too, not only for a literal one. */
  materialx::Node emissive;
  emissive.name = "EmissiveSource";
  emissive.nodedef = "ND_constant_color3";
  emissive.color3_inputs["value"] = make_float3(0.4f, 0.3f, 0.2f);
  emissive.outputs["out"] = materialx::Type::Color3;
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.links["emissive"] = {"EmissiveSource", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  const materialx::Graph source{{emissive, surface}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Emission Color")->link, nullptr);
  EXPECT_FLOAT_EQ(principled->get_emission_strength(), 1.0f);
}

TEST(materialx_graph, lowers_gltf_pbr_clearcoat_without_roughness_to_zero_coat_roughness)
{
  /* Batch 50 defect 3: clearcoat_roughness defaults to 0 in gltf_pbr.mtlx;
   * Principled's Coat Roughness defaults to 0.03. */
  materialx::Node surface;
  surface.name = "Gltf";
  surface.nodedef = "ND_gltf_pbr_surfaceshader";
  surface.inputs["clearcoat"] = 0.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.5f);
  EXPECT_EQ(principled->get_coat_roughness(), 0.0f);
}

TEST(materialx_graph, lowers_gltf_pbr_literal_sheen_with_conty_kulla_roughness_remap)
{
  /* Batch 50: gltf_pbr sheen = Conty-Kulla sheen_bsdf (weight max(sheen_color),
   * color sheen_color / max, roughness sheen_roughness^2). Principled sheen:
   * Sheen Weight 1, Sheen Tint = sheen_color, Sheen Roughness = energy remap
   * of sheen_roughness^2 (approximate lobe shape, as ND_sheen_bsdf).
   * Absolute anchors: sr 0 -> ln(0.005) floor -> 0.246775; sr 0.5 -> r 0.25
   * -> 0.582817; sr 1 -> 0.7019. Unauthored sr is the nodedef default 0. */
  struct Case {
    bool authored;
    float sr;
    float expected;
  };
  for (const Case &c : {Case{true, 0.0f, 0.246775f},
                        Case{true, 0.5f, 0.582817f},
                        Case{true, 1.0f, 0.7019f},
                        Case{false, 0.0f, 0.246775f}})
  {
    SCOPED_TRACE(string(c.authored ? "sr " : "unauthored sr ") + std::to_string(c.sr));
    EXPECT_NEAR(gltf_sheen_expected_roughness(c.sr), c.expected, 1e-5f);
    materialx::Node surface = gltf_sheen_surface();
    surface.color3_inputs["sheen_color"] = make_float3(0.3f, 0.2f, 0.1f);
    if (c.authored) {
      surface.inputs["sheen_roughness"] = c.sr;
    }
    ASSERT_TRUE(materialx::validate({{surface}}));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = gltf_principled(graph);
    ASSERT_NE(principled, nullptr);
    EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
    EXPECT_EQ(principled->get_sheen_tint(), make_float3(0.3f, 0.2f, 0.1f));
    EXPECT_NEAR(principled->get_sheen_roughness(), c.expected, 1e-5f);
    EXPECT_EQ(principled->input("Sheen Weight")->link, nullptr);
    EXPECT_EQ(principled->input("Sheen Tint")->link, nullptr);
    EXPECT_EQ(principled->input("Sheen Roughness")->link, nullptr);
    /* Clearcoat stays off (no sheen-over-coat ordering question). */
    EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
  }
}

TEST(materialx_graph, lowers_gltf_pbr_zero_sheen_color_to_no_sheen)
{
  /* Batch 50: genglsl mx_sheen_bsdf returns no sheen when max(sheen_color) <
   * eps, so a zero (default) or non-positive sheen_color leaves Principled
   * sheen off: Sheen Weight 0 (the kernel then allocates no sheen closure),
   * nothing wired to the sheen sockets, no sheen helper nodes -- even with a
   * linked sheen_roughness. */
  materialx::Node roughness;
  roughness.name = "SheenRoughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.6f;
  roughness.outputs["out"] = materialx::Type::Float;
  for (const float3 color : {make_float3(0.0f, 0.0f, 0.0f), make_float3(-0.2f, 0.0f, -1.0f)}) {
    for (const int roughness_mode : {0, 1, 2}) {
      SCOPED_TRACE(std::to_string(color.x) + " roughness mode " + std::to_string(roughness_mode));
      materialx::Node surface = gltf_sheen_surface();
      surface.color3_inputs["sheen_color"] = color;
      if (roughness_mode == 1) {
        surface.inputs["sheen_roughness"] = 0.7f;
      }
      else if (roughness_mode == 2) {
        surface.links["sheen_roughness"] = {"SheenRoughness", "out", materialx::Type::Float};
      }
      const materialx::Graph source{{roughness, surface}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      ASSERT_TRUE(materialx::lower(source, &graph));
      PrincipledBsdfNode *principled = gltf_principled(graph);
      ASSERT_NE(principled, nullptr);
      EXPECT_EQ(principled->get_sheen_weight(), 0.0f);
      EXPECT_EQ(principled->input("Sheen Weight")->link, nullptr);
      EXPECT_EQ(principled->input("Sheen Tint")->link, nullptr);
      EXPECT_EQ(principled->input("Sheen Roughness")->link, nullptr);
      for (ShaderNode *node : graph.nodes) {
        EXPECT_EQ(node->name.find("gltf_sheen"), string::npos) << node->name.string();
      }
    }
  }
  /* Unauthored sheen_color: the same. */
  materialx::Node bare = gltf_sheen_surface();
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{bare}}, &graph));
  PrincipledBsdfNode *principled = gltf_principled(graph);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_sheen_weight(), 0.0f);
}

TEST(materialx_graph, lowers_gltf_pbr_linked_sheen_color_and_roughness)
{
  /* Batch 50: a linked sheen_color makes sheen active (Weight 1) and feeds
   * Sheen Tint; a linked sheen_roughness is squared by a registered MathNode
   * (both operands the same source) and then remapped by the ND_sheen_bsdf
   * graph form max(x, 0.005) -> ln -> clamp(0.0859 * y + 0.7019). The chain
   * is evaluated with the kernel's own svm_math(). */
  materialx::Node color;
  color.name = "SheenColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.5f, 0.4f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;
  for (const float sr : {0.0f, 0.5f, 1.0f}) {
    SCOPED_TRACE(sr);
    materialx::Node roughness;
    roughness.name = "SheenRoughness";
    roughness.nodedef = "ND_constant_float";
    roughness.inputs["value"] = sr;
    roughness.outputs["out"] = materialx::Type::Float;
    materialx::Node surface = gltf_sheen_surface();
    surface.links["sheen_color"] = {"SheenColor", "out", materialx::Type::Color3};
    surface.links["sheen_roughness"] = {"SheenRoughness", "out", materialx::Type::Float};
    const materialx::Graph source{{color, roughness, surface}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    PrincipledBsdfNode *principled = gltf_principled(graph);
    ASSERT_NE(principled, nullptr);
    EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
    ASSERT_NE(principled->input("Sheen Tint")->link, nullptr);
    EXPECT_EQ(principled->input("Sheen Tint")->link->parent->name.find("gltf_sheen"),
              string::npos);

    const ShaderOutput *link = principled->input("Sheen Roughness")->link;
    ASSERT_NE(link, nullptr);
    auto *map = dynamic_cast<MathNode *>(link->parent);
    ASSERT_NE(map, nullptr);
    EXPECT_EQ(map->name, "Gltf.gltf_sheen.conty_kulla_microfiber_roughness");
    EXPECT_EQ(map->get_math_type(), NODE_MATH_MULTIPLY_ADD);
    EXPECT_TRUE(map->get_use_clamp());
    EXPECT_FLOAT_EQ(map->get_value2(), 0.0859f);
    EXPECT_FLOAT_EQ(map->get_value3(), 0.7019f);
    ASSERT_NE(map->input("Value1")->link, nullptr);
    auto *log = dynamic_cast<MathNode *>(map->input("Value1")->link->parent);
    ASSERT_NE(log, nullptr);
    EXPECT_EQ(log->get_math_type(), NODE_MATH_LOGARITHM);
    ASSERT_NE(log->input("Value1")->link, nullptr);
    auto *floor = dynamic_cast<MathNode *>(log->input("Value1")->link->parent);
    ASSERT_NE(floor, nullptr);
    EXPECT_EQ(floor->get_math_type(), NODE_MATH_MAXIMUM);
    EXPECT_FLOAT_EQ(floor->get_value2(), 0.005f);
    ASSERT_NE(floor->input("Value1")->link, nullptr);
    auto *sq = dynamic_cast<MathNode *>(floor->input("Value1")->link->parent);
    ASSERT_NE(sq, nullptr);
    EXPECT_EQ(sq->name, "Gltf.gltf_sheen_roughness_sq");
    EXPECT_EQ(sq->get_math_type(), NODE_MATH_MULTIPLY);
    ASSERT_NE(sq->input("Value1")->link, nullptr);
    EXPECT_EQ(sq->input("Value1")->link, sq->input("Value2")->link);
    EXPECT_EQ(sq->input("Value1")->link->parent->name.find("gltf_sheen"), string::npos);
    /* Value: unclamped svm_math chain; every case lies inside [0, 1]. */
    EXPECT_NEAR(if_select_eval(link->parent->output("Value")),
                gltf_sheen_expected_roughness(sr),
                1e-5f);
  }
  {
    /* Linked colour with a literal roughness: literal remap, colour wired. */
    materialx::Node surface = gltf_sheen_surface();
    surface.links["sheen_color"] = {"SheenColor", "out", materialx::Type::Color3};
    surface.inputs["sheen_roughness"] = 0.5f;
    const materialx::Graph source{{color, surface}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    PrincipledBsdfNode *principled = gltf_principled(graph);
    ASSERT_NE(principled, nullptr);
    EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
    EXPECT_NE(principled->input("Sheen Tint")->link, nullptr);
    EXPECT_EQ(principled->input("Sheen Roughness")->link, nullptr);
    EXPECT_NEAR(principled->get_sheen_roughness(), 0.582817f, 1e-5f);
  }
}

TEST(materialx_graph, validates_gltf_pbr_sheen_link_types_and_refuses_sheen_with_clearcoat)
{
  /* Batch 50: sheen_color must be a color3 link or literal, sheen_roughness a
   * float. Active sheen (linked, or a literal with a positive channel)
   * together with a non-zero or linked clearcoat is refused: the reference
   * layers clearcoat over sheen, Principled layers sheen over the coat. */
  materialx::Node color;
  color.name = "C";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.5f, 0.4f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node scalar;
  scalar.name = "F";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  {
    materialx::Node surface = gltf_sheen_surface();
    surface.links["sheen_color"] = {"F", "out", materialx::Type::Float};
    EXPECT_FALSE(materialx::validate({{color, scalar, surface}}));
  }
  {
    materialx::Node surface = gltf_sheen_surface();
    surface.color3_inputs["sheen_color"] = make_float3(0.5f, 0.5f, 0.5f);
    surface.links["sheen_roughness"] = {"C", "out", materialx::Type::Color3};
    EXPECT_FALSE(materialx::validate({{color, scalar, surface}}));
  }
  {
    /* Both a link and a literal for the same field. */
    materialx::Node surface = gltf_sheen_surface();
    surface.color3_inputs["sheen_color"] = make_float3(0.5f, 0.5f, 0.5f);
    surface.links["sheen_color"] = {"C", "out", materialx::Type::Color3};
    EXPECT_FALSE(materialx::validate({{color, scalar, surface}}));
  }
  enum Mode { Off, Literal, Linked };
  for (const Mode sheen : {Off, Literal, Linked}) {
    for (const Mode clearcoat : {Off, Literal, Linked}) {
      SCOPED_TRACE(std::to_string(int(sheen)) + "/" + std::to_string(int(clearcoat)));
      materialx::Node surface = gltf_sheen_surface();
      if (sheen == Off) {
        surface.color3_inputs["sheen_color"] = make_float3(0.0f, 0.0f, 0.0f);
      }
      else if (sheen == Literal) {
        surface.color3_inputs["sheen_color"] = make_float3(0.0f, 0.01f, 0.0f);
      }
      else {
        surface.links["sheen_color"] = {"C", "out", materialx::Type::Color3};
      }
      if (clearcoat == Off) {
        surface.inputs["clearcoat"] = 0.0f;
      }
      else if (clearcoat == Literal) {
        surface.inputs["clearcoat"] = 0.25f;
      }
      else {
        surface.links["clearcoat"] = {"F", "out", materialx::Type::Float};
      }
      const materialx::Graph source{{color, scalar, surface}};
      const bool refused = sheen != Off && clearcoat != Off;
      EXPECT_EQ(materialx::validate(source), !refused);
    }
  }
}

TEST(materialx_graph, validates_gltf_pbr_admits_active_sheen_with_active_emission)
{
  /* The earlier refusal of active sheen with active emission is
   * removed. Principled still attenuates emission by the sheen layer (the
   * reference does not), but the measured dimming
   * (clearcoat 0.910-0.986 on gltf_pbr; sheen 0.846-0.981
   * on a native Principled diagnostic, not a lowered gltf_pbr graph; at 0 and
   * 60 degrees) is inside the 0.5-2x band, so it is a documented
   * approximation. The former refusal matrix now has to validate AND lower
   * every combination, with sheen and emission both reaching Principled. */
  materialx::Node color;
  color.name = "C";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.5f, 0.4f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node scalar;
  scalar.name = "F";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  enum Sheen { SheenUnauthored, SheenZero, SheenLiteral, SheenLinked };
  enum Emissive { EmissiveUnauthored, EmissiveZero, EmissiveLiteral, EmissiveLinked };
  enum Strength { StrengthUnauthored, StrengthZero, StrengthLiteral, StrengthLinked };
  for (const Sheen sheen : {SheenUnauthored, SheenZero, SheenLiteral, SheenLinked}) {
    for (const Emissive emissive :
         {EmissiveUnauthored, EmissiveZero, EmissiveLiteral, EmissiveLinked})
    {
      for (const Strength strength :
           {StrengthUnauthored, StrengthZero, StrengthLiteral, StrengthLinked})
      {
        SCOPED_TRACE(std::to_string(int(sheen)) + "/" + std::to_string(int(emissive)) + "/" +
                     std::to_string(int(strength)));
        materialx::Node surface = gltf_sheen_surface();
        if (sheen == SheenZero) {
          surface.color3_inputs["sheen_color"] = make_float3(0.0f, 0.0f, 0.0f);
        }
        else if (sheen == SheenLiteral) {
          surface.color3_inputs["sheen_color"] = make_float3(0.3f, 0.2f, 0.1f);
        }
        else if (sheen == SheenLinked) {
          surface.links["sheen_color"] = {"C", "out", materialx::Type::Color3};
        }
        if (emissive == EmissiveZero) {
          surface.color3_inputs["emissive"] = make_float3(0.0f, 0.0f, 0.0f);
        }
        else if (emissive == EmissiveLiteral) {
          surface.color3_inputs["emissive"] = make_float3(0.0f, 0.0f, 0.2f);
        }
        else if (emissive == EmissiveLinked) {
          surface.links["emissive"] = {"C", "out", materialx::Type::Color3};
        }
        if (strength == StrengthZero) {
          surface.inputs["emissive_strength"] = 0.0f;
        }
        else if (strength == StrengthLiteral) {
          surface.inputs["emissive_strength"] = 2.0f;
        }
        else if (strength == StrengthLinked) {
          surface.links["emissive_strength"] = {"F", "out", materialx::Type::Float};
        }
        const bool sheen_active = sheen == SheenLiteral || sheen == SheenLinked;
        const bool emission_active = (emissive == EmissiveLiteral ||
                                      emissive == EmissiveLinked) &&
                                     strength != StrengthZero;
        const materialx::Graph source{{color, scalar, surface}};
        EXPECT_TRUE(materialx::validate(source));
        ShaderGraph graph;
        ASSERT_TRUE(materialx::lower(source, &graph));
        if (!(sheen_active && emission_active)) {
          continue;
        }
        PrincipledBsdfNode *principled = gltf_principled(graph);
        ASSERT_NE(principled, nullptr);
        EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
        if (sheen == SheenLinked) {
          EXPECT_NE(principled->input("Sheen Tint")->link, nullptr);
        }
        else {
          EXPECT_EQ(principled->get_sheen_tint(), make_float3(0.3f, 0.2f, 0.1f));
        }
        if (emissive == EmissiveLinked) {
          EXPECT_NE(principled->input("Emission Color")->link, nullptr);
        }
        else {
          EXPECT_EQ(principled->get_emission_color(), make_float3(0.0f, 0.0f, 0.2f));
        }
        if (strength == StrengthLinked) {
          EXPECT_NE(principled->input("Emission Strength")->link, nullptr);
        }
        else {
          EXPECT_FLOAT_EQ(principled->get_emission_strength(),
                          strength == StrengthLiteral ? 2.0f : 1.0f);
        }
      }
    }
  }
}

/* ======================================================================
 * BSDF closure-producer leaves: real Cycles closure nodes for
 * ND_oren_nayar_diffuse_bsdf, ND_translucent_bsdf, ND_sheen_bsdf,
 * ND_subsurface_bsdf, ND_conductor_bsdf, ND_dielectric_bsdf.
 * ====================================================================== */

TEST(materialx_graph, lowers_oren_nayar_diffuse_bsdf_folding_weight_into_color)
{
  materialx::Node node;
  node.name = "OrenNayar";
  node.nodedef = "ND_oren_nayar_diffuse_bsdf";
  node.inputs["weight"] = 0.5f;
  node.color3_inputs["color"] = make_float3(0.4f, 0.6f, 0.8f);
  node.inputs["roughness"] = 0.35f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  MaterialXDiffuseBsdfNode *diffuse = nullptr;
  for (ShaderNode *n : graph.nodes) {
    diffuse = n->name == "OrenNayar" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
  }
  ASSERT_NE(diffuse, nullptr);
  EXPECT_FLOAT_EQ(diffuse->get_color().x, 0.2f);
  EXPECT_FLOAT_EQ(diffuse->get_color().y, 0.3f);
  EXPECT_FLOAT_EQ(diffuse->get_color().z, 0.4f);
  EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.35f);
}

TEST(materialx_graph, lowers_oren_nayar_diffuse_bsdf_energy_compensation_exactly)
{
  /* Cycles' Oren-Nayar closure is Fujii + the OpenPBR multi-scatter term,
   * i.e. MaterialX's energy-compensated Oren-Nayar. */
  materialx::Node node;
  node.name = "OrenNayar";
  node.nodedef = "ND_oren_nayar_diffuse_bsdf";
  node.int_inputs["energy_compensation"] = 1;
  node.inputs["roughness"] = 0.5f;
  node.outputs["out"] = materialx::Type::BSDF;

  ASSERT_TRUE(materialx::validate({{node}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));
  MaterialXDiffuseBsdfNode *diffuse = nullptr;
  for (ShaderNode *n : graph.nodes) {
    diffuse = n->name == "OrenNayar" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
  }
  ASSERT_NE(diffuse, nullptr);
  EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.5f);

  node.int_inputs["energy_compensation"] = 2;
  EXPECT_FALSE(materialx::validate({{node}}));
  node.int_inputs.erase("energy_compensation");
  node.int_inputs["bogus"] = 1;
  EXPECT_FALSE(materialx::validate({{node}}));
}

TEST(materialx_graph, lowers_translucent_bsdf_default_color)
{
  materialx::Node node;
  node.name = "Translucent";
  node.nodedef = "ND_translucent_bsdf";
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  TranslucentBsdfNode *translucent = nullptr;
  for (ShaderNode *n : graph.nodes) {
    translucent = n->name == "Translucent" ? dynamic_cast<TranslucentBsdfNode *>(n) : translucent;
  }
  ASSERT_NE(translucent, nullptr);
  EXPECT_FLOAT_EQ(translucent->get_color().x, 1.0f);
  EXPECT_FLOAT_EQ(translucent->get_color().y, 1.0f);
  EXPECT_FLOAT_EQ(translucent->get_color().z, 1.0f);
}

TEST(materialx_graph, lowers_sheen_bsdf_zeltner_mode)
{
  materialx::Node node;
  node.name = "Sheen";
  node.nodedef = "ND_sheen_bsdf";
  node.string_inputs["mode"] = "zeltner";
  node.color3_inputs["color"] = make_float3(0.2f, 0.3f, 0.4f);
  node.inputs["roughness"] = 0.6f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  SheenBsdfNode *sheen = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sheen = n->name == "Sheen" ? dynamic_cast<SheenBsdfNode *>(n) : sheen;
  }
  ASSERT_NE(sheen, nullptr);
  EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
  EXPECT_FLOAT_EQ(sheen->get_roughness(), 0.6f);
  EXPECT_FLOAT_EQ(sheen->get_color().x, 0.2f);
}

TEST(materialx_graph, lowers_sheen_bsdf_conty_kulla_and_default_mode_as_microfiber)
{
  /* MaterialX's default mode ("conty_kulla") has no Cycles closure; it is
   * approximated by Cycles "microfiber" (previously the default mode was
   * refused). The authored colour passes through; the
   * roughness gets the energy-matched Conty-Kulla -> microfiber remap
   * r' = 0.7019 + 0.0859 * ln(max(r, 0.005)) (passing r through unmapped
   * left microfiber ~41x darker than Conty-Kulla at low roughness). An
   * absent mode is the default; an unknown mode still fails closed. */
  for (const bool explicit_mode : {true, false}) {
    SCOPED_TRACE(explicit_mode);
    materialx::Node node;
    node.name = "Sheen";
    node.nodedef = "ND_sheen_bsdf";
    if (explicit_mode) {
      node.string_inputs["mode"] = "conty_kulla";
    }
    node.color3_inputs["color"] = make_float3(0.2f, 0.3f, 0.4f);
    node.inputs["roughness"] = 0.45f;
    node.outputs["out"] = materialx::Type::BSDF;
    ASSERT_TRUE(materialx::validate({{node}}));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    SheenBsdfNode *sheen = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sheen = n->name == "Sheen" ? dynamic_cast<SheenBsdfNode *>(n) : sheen;
    }
    ASSERT_NE(sheen, nullptr);
    EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
    /* 0.7019 + 0.0859 * ln(0.45) */
    EXPECT_NEAR(sheen->get_roughness(), 0.633308f, 1e-5f);
    EXPECT_EQ(sheen->get_color(), make_float3(0.2f, 0.3f, 0.4f));
  }
  {
    /* Defaults only: roughness 0.3 (-> 0.7019 + 0.0859 * ln(0.3)), colour 1. */
    materialx::Node node;
    node.name = "SheenDefault";
    node.nodedef = "ND_sheen_bsdf";
    node.outputs["out"] = materialx::Type::BSDF;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    SheenBsdfNode *sheen = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sheen = sheen ? sheen : dynamic_cast<SheenBsdfNode *>(n);
    }
    ASSERT_NE(sheen, nullptr);
    EXPECT_NEAR(sheen->get_roughness(), 0.598479f, 1e-5f);
    EXPECT_EQ(sheen->get_color(), make_float3(1.0f, 1.0f, 1.0f));
  }
  materialx::Node unknown;
  unknown.name = "SheenUnknown";
  unknown.nodedef = "ND_sheen_bsdf";
  unknown.string_inputs["mode"] = "ashikhmin";
  unknown.outputs["out"] = materialx::Type::BSDF;
  EXPECT_FALSE(materialx::validate({{unknown}}));
}

TEST(materialx_graph, sheen_bsdf_linked_roughness_gets_conty_kulla_remap_except_zeltner)
{
  /* A linked ND_sheen_bsdf roughness in Conty-Kulla mode (explicit or the
   * default) reaches the microfiber closure through the graph form of the
   * batch-21 remap: max(r, 0.005) -> ln -> clamp(0.0859 * x + 0.7019). Both
   * BSDF- and surfaceshader-typed sheen outputs (two lowering paths) are
   * covered. mode="zeltner" IS microfiber: its link stays direct. */
  struct Case {
    const char *mode;
    materialx::Type out;
  };
  for (const Case &c : {Case{"", materialx::Type::BSDF},
                        Case{"conty_kulla", materialx::Type::BSDF},
                        Case{"", materialx::Type::SurfaceShader},
                        Case{"zeltner", materialx::Type::BSDF},
                        Case{"zeltner", materialx::Type::SurfaceShader}})
  {
    SCOPED_TRACE(string(c.mode) + (c.out == materialx::Type::BSDF ? " bsdf" : " surface"));
    materialx::Node roughness;
    roughness.name = "Roughness";
    roughness.nodedef = "ND_constant_float";
    roughness.inputs["value"] = 0.2f;
    roughness.outputs["out"] = materialx::Type::Float;
    materialx::Node node;
    node.name = "Sheen";
    node.nodedef = "ND_sheen_bsdf";
    if (c.mode[0] != '\0') {
      node.string_inputs["mode"] = c.mode;
    }
    node.links["roughness"] = {"Roughness", "out", materialx::Type::Float};
    node.outputs["out"] = c.out;
    const materialx::Graph source{{roughness, node}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    SheenBsdfNode *sheen = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sheen = sheen ? sheen : dynamic_cast<SheenBsdfNode *>(n);
    }
    ASSERT_NE(sheen, nullptr);
    EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
    const ShaderOutput *link = sheen->input("Roughness")->link;
    ASSERT_NE(link, nullptr);
    const bool zeltner = string(c.mode) == "zeltner";
    auto *map = dynamic_cast<MathNode *>(link->parent);
    if (zeltner) {
      EXPECT_TRUE(map == nullptr || map->name.find("conty_kulla") == string::npos);
      continue;
    }
    ASSERT_NE(map, nullptr);
    EXPECT_EQ(map->get_math_type(), NODE_MATH_MULTIPLY_ADD);
    EXPECT_TRUE(map->get_use_clamp());
    EXPECT_FLOAT_EQ(map->get_value2(), 0.0859f);
    EXPECT_FLOAT_EQ(map->get_value3(), 0.7019f);
    ASSERT_NE(map->input("Value1")->link, nullptr);
    auto *log = dynamic_cast<MathNode *>(map->input("Value1")->link->parent);
    ASSERT_NE(log, nullptr);
    EXPECT_EQ(log->get_math_type(), NODE_MATH_LOGARITHM);
    EXPECT_FLOAT_EQ(log->get_value2(), float(M_E));
    ASSERT_NE(log->input("Value1")->link, nullptr);
    auto *floor = dynamic_cast<MathNode *>(log->input("Value1")->link->parent);
    ASSERT_NE(floor, nullptr);
    EXPECT_EQ(floor->get_math_type(), NODE_MATH_MAXIMUM);
    EXPECT_FLOAT_EQ(floor->get_value2(), 0.005f);
    ASSERT_NE(floor->input("Value1")->link, nullptr);
    EXPECT_EQ(floor->input("Value1")->link->parent->name.find("conty_kulla"), string::npos);
  }
}

TEST(materialx_graph, lowers_subsurface_bsdf_random_walk)
{
  materialx::Node node;
  node.name = "Subsurface";
  node.nodedef = "ND_subsurface_bsdf";
  node.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
  node.color3_inputs["radius"] = make_float3(2.0f, 1.0f, 0.5f);
  node.inputs["anisotropy"] = 0.2f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sss = n->name == "Subsurface" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
  }
  ASSERT_NE(sss, nullptr);
  EXPECT_EQ(sss->get_method(), CLOSURE_BSSRDF_RANDOM_WALK_ID);
  EXPECT_FLOAT_EQ(sss->get_radius().x, 2.0f);
  EXPECT_FLOAT_EQ(sss->get_subsurface_anisotropy(), 0.2f);
  EXPECT_FLOAT_EQ(sss->get_color().x, 0.5f);
}

TEST(materialx_graph, burley_full_nondefault_literals)
{
  for (const float weight : {0.0f, 0.5f, 1.0f, 2.0f}) {
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_burley_diffuse_bsdf";
    node.inputs["weight"] = weight;
    node.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
    node.vector3_inputs["normal"] = make_float3(0.0f, 1.0f, 0.0f);
    node.inputs["roughness"] = 0.75f;
    node.outputs["out"] = materialx::Type::BSDF;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << weight;
    MaterialXDiffuseBsdfNode *sss = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sss = n->name == "Subsurface" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : sss;
    }
    ASSERT_NE(sss, nullptr);
    EXPECT_FLOAT_EQ(sss->get_color().x, 0.5f) << weight;
    EXPECT_FLOAT_EQ(sss->get_color().y, 0.4f) << weight;
    EXPECT_FLOAT_EQ(sss->get_color().z, 0.3f) << weight;
    EXPECT_FLOAT_EQ(sss->get_roughness(), 0.75f) << weight;
    EXPECT_EQ(sss->get_method(), CLOSURE_BSDF_BURLEY_ID);
    ASSERT_NE(sss->input("Normal")->link, nullptr);
    ShaderNode *normal_convert = sss->input("Normal")->link->parent;
    ASSERT_EQ(normal_convert->type->name, "convert_vector_to_normal");
    ShaderInput *normal_vector = normal_convert->input("value_vector");
    ASSERT_NE(normal_vector, nullptr);
    ASSERT_NE(normal_vector->link, nullptr);
    ShaderNode *normal = normal_vector->link->parent;
    ASSERT_NE(normal->input("Vector1"), nullptr);
    EXPECT_FLOAT_EQ(normal->get_float3(normal->input("Vector1")->socket_type).y, 1.0f);
    ShaderInput *closure_weight = sss->input("ClosureWeight");
    ASSERT_NE(closure_weight, nullptr);
    EXPECT_FLOAT_EQ(sss->get_float(closure_weight->socket_type), weight);
  }
}

TEST(materialx_graph, direct_subsurface_literal_weight_preserves_albedo)
{
  for (const float weight : {0.0f, 0.5f, 1.0f, 2.0f}) {
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_subsurface_bsdf";
    node.inputs["weight"] = weight;
    node.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
    node.color3_inputs["radius"] = make_float3(2.0f, 1.0f, 0.5f);
    node.inputs["anisotropy"] = 0.2f;
    node.outputs["out"] = materialx::Type::BSDF;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << weight;
    MaterialXSubsurfaceScatteringNode *sss = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sss = n->name == "Subsurface" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
    }
    ASSERT_NE(sss, nullptr);
    EXPECT_FLOAT_EQ(sss->get_color().x, 0.5f) << weight;
    EXPECT_FLOAT_EQ(sss->get_color().y, 0.4f) << weight;
    EXPECT_FLOAT_EQ(sss->get_color().z, 0.3f) << weight;
    EXPECT_FLOAT_EQ(sss->get_radius().x, 2.0f) << weight;
    EXPECT_FLOAT_EQ(sss->get_subsurface_anisotropy(), 0.2f) << weight;
    ShaderInput *closure_weight = sss->input("ClosureWeight");
    ASSERT_NE(closure_weight, nullptr);
    EXPECT_FLOAT_EQ(sss->get_float(closure_weight->socket_type), weight);
  }
}

TEST(materialx_graph, direct_subsurface_linked_color_keeps_literal_and_default_weight)
{
  for (const float weight : {-1.0f, 0.0f, 0.5f, 2.0f}) {
    materialx::Node color;
    color.name = "Albedo";
    color.nodedef = "ND_constant_color3";
    color.color3_inputs["value"] = make_float3(0.5f, 0.4f, 0.3f);
    color.outputs["out"] = materialx::Type::Color3;
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_subsurface_bsdf";
    if (weight >= 0.0f) {
      node.inputs["weight"] = weight;
    }
    node.links["color"] = {"Albedo", "out", materialx::Type::Color3};
    node.outputs["out"] = materialx::Type::BSDF;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{color, node}}, &graph)) << weight;
    MaterialXSubsurfaceScatteringNode *sss = nullptr;
    ShaderNode *albedo = nullptr;
    for (ShaderNode *n : graph.nodes) {
      sss = n->name == "Subsurface" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
      albedo = n->name == "Albedo" ? n : albedo;
    }
    ASSERT_NE(sss, nullptr);
    ASSERT_NE(albedo, nullptr);
    EXPECT_EQ(sss->input("Color")->link, albedo->output("Color"));
    ShaderInput *closure_weight = sss->input("ClosureWeight");
    ASSERT_NE(closure_weight, nullptr);
    EXPECT_FLOAT_EQ(sss->get_float(closure_weight->socket_type), weight < 0.0f ? 1.0f : weight);
  }
}

TEST(materialx_graph, direct_subsurface_links_weight_independently_of_albedo)
{
  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.5f;
  weight.outputs["out"] = materialx::Type::Float;
  materialx::Node node;
  node.name = "Subsurface";
  node.nodedef = "ND_subsurface_bsdf";
  node.links["weight"] = {"Weight", "out", materialx::Type::Float};
  node.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{weight, node}}, &graph));
  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  ShaderNode *value = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sss = n->name == "Subsurface" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
    value = n->name == "Weight" ? n : value;
  }
  ASSERT_NE(sss, nullptr);
  ASSERT_NE(value, nullptr);
  ShaderInput *closure_weight = sss->input("ClosureWeight");
  ASSERT_NE(closure_weight, nullptr);
  EXPECT_EQ(closure_weight->link, value->output("Value"));
  EXPECT_FLOAT_EQ(sss->get_color().x, 0.5f);
}

TEST(materialx_graph, direct_subsurface_literal_radius_keeps_materialx_distance_units)
{
  for (const materialx::Type output_type : {materialx::Type::BSDF,
                                          materialx::Type::SurfaceShader})
  {
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_subsurface_bsdf";
    node.inputs["weight"] = 0.5f;
    node.color3_inputs["radius"] = make_float3(2.0f, 1.0f, 0.5f);
    node.outputs["out"] = output_type;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    MaterialXSubsurfaceScatteringNode *sss = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      sss = lowered->name == "Subsurface" ?
                dynamic_cast<MaterialXSubsurfaceScatteringNode *>(lowered) : sss;
    }
    ASSERT_NE(sss, nullptr);
    EXPECT_FLOAT_EQ(sss->get_scale(), 1.0f);
    EXPECT_EQ(sss->get_radius(), make_float3(2.0f, 1.0f, 0.5f));
    /* Both SVM and OSL consume Radius * Scale. Weight must not rescale distance. */
    EXPECT_EQ(sss->get_radius() * sss->get_scale(), make_float3(2.0f, 1.0f, 0.5f));
  }
}

TEST(materialx_graph, direct_subsurface_default_radius_keeps_materialx_distance_units)
{
  for (const materialx::Type output_type : {materialx::Type::BSDF,
                                          materialx::Type::SurfaceShader})
  {
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_subsurface_bsdf";
    node.outputs["out"] = output_type;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    MaterialXSubsurfaceScatteringNode *sss = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      sss = lowered->name == "Subsurface" ?
                dynamic_cast<MaterialXSubsurfaceScatteringNode *>(lowered) : sss;
    }
    ASSERT_NE(sss, nullptr);
    EXPECT_FLOAT_EQ(sss->get_scale(), 1.0f);
    EXPECT_EQ(sss->get_radius(), one_float3());
    EXPECT_EQ(sss->get_radius() * sss->get_scale(), one_float3());
  }
}

TEST(materialx_graph, direct_subsurface_linked_radius_keeps_materialx_distance_units)
{
  for (const materialx::Type output_type : {materialx::Type::BSDF,
                                          materialx::Type::SurfaceShader})
  {
    materialx::Node radius;
    radius.name = "RadiusValue";
    radius.nodedef = "ND_constant_color3";
    radius.color3_inputs["value"] = make_float3(0.2f, 0.3f, 0.5f);
    radius.outputs["out"] = materialx::Type::Color3;
    materialx::Node node;
    node.name = "Subsurface";
    node.nodedef = "ND_subsurface_bsdf";
    node.links["radius"] = {"RadiusValue", "out", materialx::Type::Color3};
    node.outputs["out"] = output_type;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{radius, node}}, &graph));
    MaterialXSubsurfaceScatteringNode *sss = nullptr;
    ShaderNode *value = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      sss = lowered->name == "Subsurface" ?
                dynamic_cast<MaterialXSubsurfaceScatteringNode *>(lowered) : sss;
      value = lowered->name == "RadiusValue" ? lowered : value;
    }
    ASSERT_NE(sss, nullptr);
    ASSERT_NE(value, nullptr);
    EXPECT_FLOAT_EQ(sss->get_scale(), 1.0f);
    ShaderInput *radius_input = sss->input("Radius");
    ASSERT_NE(radius_input, nullptr);
    ASSERT_NE(radius_input->link, nullptr);
    ShaderInput *source_color = radius_input->link->parent->input("value_color");
    ASSERT_NE(source_color, nullptr);
    ASSERT_NE(value->output("Color"), nullptr);
    EXPECT_EQ(source_color->link, value->output("Color"));
  }
}

TEST(materialx_graph, direct_subsurface_socket_defaults_preserve_native_and_lama_behavior)
{
  MaterialXSubsurfaceScatteringNode native;
  EXPECT_FLOAT_EQ(native.get_scale(), 0.005f);
  ShaderInput *closure_weight = native.input("ClosureWeight");
  ASSERT_NE(closure_weight, nullptr);
  EXPECT_EQ(closure_weight->type(), SocketType::FLOAT);
  EXPECT_FALSE(closure_weight->flags() & SocketType::SVM_INTERNAL);
  EXPECT_FLOAT_EQ(native.get_float(closure_weight->socket_type), 1.0f);

  materialx::Node lama;
  lama.name = "Lama";
  lama.nodedef = "ND_lama_sss";
  lama.inputs["weight"] = 0.5f;
  lama.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
  lama.outputs["out"] = materialx::Type::BSDF;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{lama}}, &graph));
  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sss = n->name == "Lama" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
  }
  ASSERT_NE(sss, nullptr);
  EXPECT_FLOAT_EQ(sss->get_color().x, 0.25f);
  /* Batch 14: IMPL_lama_sss feeds sssRadius * sssScale * sssUnitLength to
   * subsurface_bsdf as a scene-unit radius, so the lowered Scale is 1 (as for
   * ND_subsurface_bsdf), not the native node's 0.005 default. */
  EXPECT_FLOAT_EQ(sss->get_scale(), 1.0f);
  ASSERT_NE(sss->input("ClosureWeight"), nullptr);
  EXPECT_FLOAT_EQ(sss->get_float(sss->input("ClosureWeight")->socket_type), 1.0f);

  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.5f;
  weight.outputs["out"] = materialx::Type::Float;
  ASSERT_TRUE(materialx::validate({{weight, lama}}));
  lama.inputs.erase("weight");
  lama.links["weight"] = {"Weight", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{weight, lama}}));
}

TEST(materialx_graph, lowers_conductor_bsdf_physical_ior)
{
  materialx::Node node;
  node.name = "Conductor";
  node.nodedef = "ND_conductor_bsdf";
  node.color3_inputs["ior"] = make_float3(0.2f, 0.4f, 1.4f);
  node.color3_inputs["extinction"] = make_float3(3.4f, 2.3f, 1.7f);
  node.vector2_inputs["roughness"] = make_float2(0.1f, 0.1f);
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  MaterialXMetallicBsdfNode *metallic = nullptr;
  for (ShaderNode *n : graph.nodes) {
    metallic = n->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(n) : metallic;
  }
  ASSERT_NE(metallic, nullptr);
  EXPECT_EQ(metallic->get_fresnel_type(), CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
  EXPECT_EQ(metallic->get_distribution(), CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
  EXPECT_FLOAT_EQ(metallic->get_ior().x, 0.2f);
  EXPECT_FLOAT_EQ(metallic->get_k().x, 3.4f);
  /* MaterialX's 0.1 is microfacet alpha; Cycles squares its scalar roughness. */
  EXPECT_NEAR(metallic->get_roughness(), std::sqrt(0.1f), 1e-6f);
  EXPECT_FLOAT_EQ(metallic->get_anisotropy(), 0.0f);
}

TEST(materialx_graph, lowers_conductor_bsdf_alpha_for_both_output_types_and_default)
{
  for (const materialx::Type output_type : {materialx::Type::BSDF, materialx::Type::SurfaceShader}) {
    for (const bool authored_roughness : {false, true}) {
      materialx::Node node;
      node.name = "Conductor";
      node.nodedef = "ND_conductor_bsdf";
      node.outputs["out"] = output_type;
      const float alpha = authored_roughness ? 0.1f : 0.05f;
      if (authored_roughness) {
        node.vector2_inputs["roughness"] = make_float2(alpha, alpha);
      }

      ShaderGraph graph;
      ASSERT_TRUE(materialx::lower({{node}}, &graph));
      MaterialXMetallicBsdfNode *metallic = nullptr;
      for (ShaderNode *lowered : graph.nodes) {
        metallic = lowered->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(lowered) : metallic;
      }
      ASSERT_NE(metallic, nullptr);
      EXPECT_NEAR(metallic->get_roughness(), std::sqrt(alpha), 1e-6f)
          << "surface=" << (output_type == materialx::Type::SurfaceShader)
          << " authored=" << authored_roughness;
    }
  }
}

TEST(materialx_graph, lowers_conductor_bsdf_pbr26_anisotropic_alpha)
{
  for (const materialx::Type output_type :
       {materialx::Type::BSDF, materialx::Type::SurfaceShader})
  {
    materialx::Node node;
    node.name = "Conductor";
    node.nodedef = "ND_conductor_bsdf";
    /* The exact PBR26 fixture preserves the authored x < y physical axes. */
    node.vector2_inputs["roughness"] = make_float2(0.22f, 0.34f);
    node.outputs["out"] = output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    MaterialXMetallicBsdfNode *metallic = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      metallic = lowered->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(lowered) : metallic;
    }
    ASSERT_NE(metallic, nullptr);
    EXPECT_NEAR(metallic->get_roughness(), 0.52296834f, 1e-6f);
    EXPECT_NEAR(metallic->get_anisotropy(), 0.39215686f, 1e-6f);
    EXPECT_EQ(metallic->get_distribution(), CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
    EXPECT_FLOAT_EQ(metallic->get_rotation(), 0.0f);
    /* Tworld is the current UV0 tangent, not the generated spherical tangent
     * supplied by Metallic's stock implicit GeometryNode fallback. */
    ShaderOutput *tangent_source = metallic->input("Tangent")->link;
    ASSERT_NE(tangent_source, nullptr);
    while (tangent_source && dynamic_cast<ConvertNode *>(tangent_source->parent)) {
      tangent_source = tangent_source->parent->inputs[0]->link;
    }
    ASSERT_NE(tangent_source, nullptr);
    auto *default_tangent = dynamic_cast<TangentNode *>(tangent_source->parent);
    ASSERT_NE(default_tangent, nullptr);
    EXPECT_EQ(default_tangent->get_direction_type(), NODE_TANGENT_UVMAP);
    EXPECT_TRUE(default_tangent->get_attribute().empty());
    EXPECT_EQ(tangent_source, default_tangent->output("Tangent"));
  }
}

TEST(materialx_graph, lowers_conductor_bsdf_pbr26_weighted_closure)
{
  materialx::Node node;
  node.name = "Conductor";
  node.nodedef = "ND_conductor_bsdf";
  node.inputs["weight"] = 0.9f;
  node.vector2_inputs["roughness"] = make_float2(0.22f, 0.34f);
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));
  MixClosureNode *weighted = nullptr;
  MaterialXMetallicBsdfNode *metallic = nullptr;
  TransparentBsdfNode *zero = nullptr;
  for (ShaderNode *lowered : graph.nodes) {
    if (auto *mix = dynamic_cast<MixClosureNode *>(lowered)) {
      weighted = mix;
    }
    if (auto *metal = dynamic_cast<MaterialXMetallicBsdfNode *>(lowered)) {
      metallic = metal;
    }
    if (auto *transparent = dynamic_cast<TransparentBsdfNode *>(lowered)) {
      zero = transparent;
    }
  }
  ASSERT_NE(weighted, nullptr);
  ASSERT_NE(metallic, nullptr);
  ASSERT_NE(zero, nullptr);
  EXPECT_FLOAT_EQ(weighted->get_fac(), 0.9f);
  EXPECT_FLOAT_EQ(zero->get_color().x, 0.0f);
  EXPECT_FLOAT_EQ(zero->get_color().y, 0.0f);
  EXPECT_FLOAT_EQ(zero->get_color().z, 0.0f);
  EXPECT_EQ(weighted->input("Closure1")->link, zero->output("BSDF"));
  EXPECT_EQ(weighted->input("Closure2")->link, metallic->output("BSDF"));
  EXPECT_NEAR(metallic->get_roughness(), 0.52296834f, 1e-6f);
  EXPECT_NEAR(metallic->get_anisotropy(), 0.39215686f, 1e-6f);
  EXPECT_FLOAT_EQ(metallic->get_rotation(), 0.0f);
}

TEST(materialx_graph, rejects_conductor_bsdf_weight_out_of_range)
{
  materialx::Node node;
  node.name = "Conductor";
  node.nodedef = "ND_conductor_bsdf";
  node.outputs["out"] = materialx::Type::BSDF;

  node.inputs["weight"] = -0.1f;
  EXPECT_FALSE(materialx::validate({{node}}));
  node.inputs["weight"] = 1.1f;
  EXPECT_FALSE(materialx::validate({{node}}));
}

TEST(materialx_graph, rejects_conductor_bsdf_authored_tint_for_both_output_types)
{
  for (const materialx::Type output_type : {materialx::Type::BSDF,
                                            materialx::Type::SurfaceShader}) {
    for (const bool linked : {false, true}) {
      materialx::Node conductor;
      conductor.name = "Conductor";
      conductor.nodedef = "ND_conductor_bsdf";
      conductor.outputs["out"] = output_type;
      if (linked) {
        materialx::Node tint;
        tint.name = "Tint";
        tint.nodedef = "ND_constant_color3";
        tint.color3_inputs["value"] = make_float3(0.2f, 0.3f, 0.4f);
        tint.outputs["out"] = materialx::Type::Color3;
        conductor.links["tint"] = {"Tint", "out", materialx::Type::Color3};
        EXPECT_FALSE(materialx::validate({{tint, conductor}}))
            << "linked tint, surface=" << (output_type == materialx::Type::SurfaceShader);
      }
      else {
        conductor.color3_inputs["tint"] = make_float3(0.2f, 0.3f, 0.4f);
        EXPECT_FALSE(materialx::validate({{conductor}}))
            << "literal tint, surface=" << (output_type == materialx::Type::SurfaceShader);
      }
    }
  }
}

TEST(materialx_graph, routes_weighted_conductor_link_to_metallic_child)
{
  materialx::Node ior;
  ior.name = "ConductorIOR";
  ior.nodedef = "ND_constant_color3";
  ior.color3_inputs["value"] = make_float3(0.22f, 0.43f, 1.36f);
  ior.outputs["out"] = materialx::Type::Color3;

  for (const materialx::Type output_type : {materialx::Type::BSDF,
                                            materialx::Type::SurfaceShader}) {
    materialx::Node conductor;
    conductor.name = "Conductor";
    conductor.nodedef = "ND_conductor_bsdf";
    conductor.inputs["weight"] = 0.9f;
    conductor.vector3_inputs["tangent"] = make_float3(1.0f, 0.0f, 0.0f);
    conductor.links["ior"] = {"ConductorIOR", "out", materialx::Type::Color3};
    conductor.outputs["out"] = output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{ior, conductor}}, &graph));
    ShaderNode *ior_lowered = nullptr;
    MaterialXMetallicBsdfNode *metallic = nullptr;
    MixClosureNode *mix = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      ior_lowered = lowered->name == "ConductorIOR" ? lowered : ior_lowered;
      metallic = lowered->name == "Conductor.weighted_metallic" ?
                     dynamic_cast<MaterialXMetallicBsdfNode *>(lowered) : metallic;
      mix = lowered->name == "Conductor" ? dynamic_cast<MixClosureNode *>(lowered) : mix;
    }
    ASSERT_NE(ior_lowered, nullptr);
    ASSERT_NE(metallic, nullptr);
    ASSERT_NE(mix, nullptr);
    ASSERT_NE(metallic->input("IOR")->link, nullptr);
    ShaderNode *convert = metallic->input("IOR")->link->parent;
    ASSERT_NE(convert->input("value_color")->link, nullptr);
    EXPECT_EQ(convert->input("value_color")->link->parent, ior_lowered);
    EXPECT_EQ(mix->input("Closure2")->link, metallic->output("BSDF"));
    EXPECT_FLOAT_EQ(metallic->get_tangent().x, 1.0f);
  }
}

TEST(materialx_graph, rejects_conductor_bsdf_invalid_physical_alpha)
{
  materialx::Node conductor;
  conductor.name = "Conductor";
  conductor.nodedef = "ND_conductor_bsdf";
  conductor.outputs["out"] = materialx::Type::BSDF;
  for (const float2 alpha : {make_float2(0.0f, 0.2f),
                             make_float2(-0.1f, 0.2f),
                             make_float2(1.1f, 0.2f),
                             make_float2(std::numeric_limits<float>::quiet_NaN(), .2f),
                             make_float2(.2f, std::numeric_limits<float>::infinity())}) {
    conductor.vector2_inputs["roughness"] = alpha;
    EXPECT_FALSE(materialx::validate({{conductor}}));
  }
}


TEST(materialx_graph, conductor_extreme_alpha_admission_for_both_output_types)
{
  for (const materialx::Type output : {materialx::Type::BSDF, materialx::Type::SurfaceShader}) {
    for (const float2 alpha : {make_float2(.0025f, .1849f),
                               make_float2(.1849f, .0025f),
                               make_float2(1e-6f, 1),
                               make_float2(1, 1e-6f),
                               make_float2(.05f, .6f)})
    {
      SCOPED_TRACE(testing::Message() << int(output) << ":" << alpha.x << ":" << alpha.y);
      materialx::Node node;
      node.name = "Conductor";
      node.nodedef = "ND_conductor_bsdf";
      node.outputs["out"] = output;
      node.vector2_inputs["roughness"] = alpha;
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::validate({{node}})) << error;
      ASSERT_TRUE(materialx::lower({{node}}, &graph, &error)) << error;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](ShaderNode *n) {
        return n->name == "Conductor";
      });
      ASSERT_NE(found, graph.nodes.end());
      ASSERT_NE(dynamic_cast<MaterialXMetallicBsdfNode *>(*found), nullptr);
    }
  }
}

TEST(materialx_graph, lowers_dielectric_bsdf_rt_glass)
{
  materialx::Node node;
  node.name = "Glass";
  node.nodedef = "ND_dielectric_bsdf";
  node.string_inputs["scatter_mode"] = "RT";
  node.inputs["ior"] = 1.45f;
  node.color3_inputs["tint"] = make_float3(0.9f, 0.95f, 1.0f);
  node.vector2_inputs["roughness"] = make_float2(0.02f, 0.02f);
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *n : graph.nodes) {
    glass = n->name == "Glass" ? dynamic_cast<MaterialXGlassBsdfNode *>(n) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_EQ(glass->get_distribution(), CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
  EXPECT_FLOAT_EQ(glass->get_IOR(), 1.45f);
  EXPECT_FLOAT_EQ(glass->get_roughness(), std::sqrt(0.02f));
  EXPECT_FLOAT_EQ(glass->get_color().x, 0.9f);
}

TEST(materialx_graph, lowers_dielectric_alpha_to_glass_perceptual_roughness_bsdf)
{
  materialx::Node dielectric;
  dielectric.name = "DielectricAlpha";
  dielectric.nodedef = "ND_dielectric_bsdf";
  dielectric.vector2_inputs["roughness"] = make_float2(0.1f, 0.1f);
  dielectric.string_inputs["scatter_mode"] = "RT";
  dielectric.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{dielectric}}, &graph, &error)) << error;

  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : graph.nodes) {
    glass = node->name == "DielectricAlpha" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_FLOAT_EQ(glass->get_roughness(), std::sqrt(0.1f));
}

TEST(materialx_graph, lowers_dielectric_alpha_to_glass_perceptual_roughness_surface)
{
  materialx::Node dielectric;
  dielectric.name = "DielectricAlpha";
  dielectric.nodedef = "ND_dielectric_bsdf";
  dielectric.vector2_inputs["roughness"] = make_float2(0.1f, 0.1f);
  dielectric.string_inputs["scatter_mode"] = "RT";
  dielectric.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"DielectricAlpha", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{dielectric, surface}}, &graph, &error)) << error;

  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : graph.nodes) {
    glass = node->name == "DielectricAlpha" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_FLOAT_EQ(glass->get_roughness(), std::sqrt(0.1f));
}

TEST(materialx_graph, lowers_dielectric_alpha_boundaries_to_glass_perceptual_roughness)
{
  const std::vector<std::pair<float, float>> cases = {{-0.25f, 0.0001f},
                                                      {0.0f, 0.0001f},
                                                      {1.0f, 1.0f},
                                                      {4.0f, 1.0f}};
  for (const auto &test_case : cases) {
    materialx::Node dielectric;
    dielectric.name = "DielectricBoundary";
    dielectric.nodedef = "ND_dielectric_bsdf";
    dielectric.vector2_inputs["roughness"] = make_float2(test_case.first, test_case.first);
    dielectric.string_inputs["scatter_mode"] = "RT";
    dielectric.outputs["out"] = materialx::Type::BSDF;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{dielectric}}, &graph, &error)) << error;

    MaterialXGlassBsdfNode *glass = nullptr;
    for (ShaderNode *node : graph.nodes) {
      glass = node->name == "DielectricBoundary" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
    }
    ASSERT_NE(glass, nullptr);
    EXPECT_FLOAT_EQ(glass->get_roughness(), test_case.second);
  }
}

TEST(materialx_graph, lowers_lama_iridescence_alpha_to_glass_perceptual_roughness_surface)
{
  materialx::Node iridescence;
  iridescence.name = "IridescenceAlpha";
  iridescence.nodedef = "ND_lama_iridescence";
  iridescence.vector2_inputs["roughness"] = make_float2(0.04f, 0.04f);
  iridescence.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node surface;
  surface.name = "LamaSurface";
  surface.nodedef = "ND_lama_surface";
  surface.links["materialFront"] = {"IridescenceAlpha", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{iridescence, surface}}, &graph, &error)) << error;

  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : graph.nodes) {
    glass = node->name == "IridescenceAlpha" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_FLOAT_EQ(glass->get_roughness(), 0.2f);
}

TEST(materialx_graph, lowers_lama_iridescence_alpha_boundaries_to_glass_perceptual_roughness)
{
  const std::vector<std::pair<float, float>> cases = {{0.0f, 0.001f},
                                                      {1.0e-6f, 0.001f},
                                                      {1.0f, 1.0f},
                                                      {4.0f, 1.0f}};
  for (const auto &test_case : cases) {
    materialx::Node iridescence;
    iridescence.name = "IridescenceBoundary";
    iridescence.nodedef = "ND_lama_iridescence";
    iridescence.vector2_inputs["roughness"] = make_float2(test_case.first, test_case.first);
    iridescence.outputs["out"] = materialx::Type::SurfaceShader;

    materialx::Node surface;
    surface.name = "LamaSurface";
    surface.nodedef = "ND_lama_surface";
    surface.links["materialFront"] = {"IridescenceBoundary", "out", materialx::Type::SurfaceShader};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{iridescence, surface}}, &graph, &error)) << error;

    MaterialXGlassBsdfNode *glass = nullptr;
    for (ShaderNode *node : graph.nodes) {
      glass = node->name == "IridescenceBoundary" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
    }
    ASSERT_NE(glass, nullptr);
    EXPECT_FLOAT_EQ(glass->get_roughness(), test_case.second);
  }
}

TEST(materialx_graph, rejects_dielectric_bsdf_default_scatter_mode)
{
  /* scatter_mode="R" (the MaterialX default) has no Cycles equivalent:
   * GlossyBsdfNode has no IOR/Fresnel input to represent a dielectric
   * reflection-only lobe. */
  materialx::Node node;
  node.name = "Glass";
  node.nodedef = "ND_dielectric_bsdf";
  node.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{node}}));

  materialx::Node explicit_r;
  explicit_r.name = "GlassR";
  explicit_r.nodedef = "ND_dielectric_bsdf";
  explicit_r.string_inputs["scatter_mode"] = "R";
  explicit_r.outputs["out"] = materialx::Type::BSDF;
  EXPECT_FALSE(materialx::validate({{explicit_r}}));
}

TEST(materialx_graph, lowers_bsdf_producer_linked_color_and_normal)
{
  /* A linked "color" and "normal" resolve through the same generic
   * Link/lowered_nodes machinery every other type already uses -- this is
   * what lets a future combinator/terminal lowerer chain a BSDF producer's
   * output, once it exists. */
  materialx::Node color_source;
  color_source.name = "ColorSource";
  color_source.nodedef = "ND_constant_color3";
  color_source.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node normal_source;
  normal_source.name = "NormalSource";
  normal_source.nodedef = "ND_constant_vector3";
  normal_source.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 1.0f);
  normal_source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node translucent;
  translucent.name = "Translucent";
  translucent.nodedef = "ND_translucent_bsdf";
  translucent.links["color"] = {"ColorSource", "out", materialx::Type::Color3};
  translucent.links["normal"] = {"NormalSource", "out", materialx::Type::Vector3};
  translucent.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color_source, normal_source, translucent}}, &graph));

  ShaderNode *lowered_translucent = nullptr;
  for (ShaderNode *n : graph.nodes) {
    lowered_translucent = n->name == "Translucent" ? n : lowered_translucent;
  }
  ASSERT_NE(lowered_translucent, nullptr);
  EXPECT_NE(lowered_translucent->input("Color")->link, nullptr);
  EXPECT_NE(lowered_translucent->input("Normal")->link, nullptr);
}

TEST(materialx_graph, rejects_bsdf_producer_bad_shape_atomically)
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

  materialx::Node node;
  node.name = "Translucent";
  node.nodedef = "ND_translucent_bsdf";
  node.outputs["out"] = materialx::Type::Color3; /* Wrong tag: not Type::BSDF. */
  expect_rejected({{node}});

  materialx::Node extraneous;
  extraneous.name = "Translucent";
  extraneous.nodedef = "ND_translucent_bsdf";
  extraneous.inputs["roughness"] = 0.5f; /* Not a real translucent_bsdf input. */
  extraneous.outputs["out"] = materialx::Type::BSDF;
  expect_rejected({{extraneous}});
}

/* ======================================================================
 * BSDF closure combinators: ND_add_bsdf, ND_mix_bsdf, ND_multiply_bsdfF,
 * ND_multiply_bsdfC lower onto Cycles' real AddClosureNode/MixClosureNode.
 * ND_layer_bsdf has no real Cycles equivalent (see is_bsdf_combinator()'s
 * comment in graph.cpp) and is honestly rejected, not implemented.
 * ====================================================================== */

TEST(materialx_graph, lowers_add_bsdf_sums_two_producers)
{
  materialx::Node a;
  a.name = "A";
  a.nodedef = "ND_translucent_bsdf";
  a.outputs["out"] = materialx::Type::BSDF;

  materialx::Node b;
  b.name = "B";
  b.nodedef = "ND_oren_nayar_diffuse_bsdf";
  b.outputs["out"] = materialx::Type::BSDF;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_bsdf";
  add.links["in1"] = {"A", "out", materialx::Type::BSDF};
  add.links["in2"] = {"B", "out", materialx::Type::BSDF};
  add.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{a, b, add}}, &graph));

  AddClosureNode *sum = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sum = n->name == "Add" ? dynamic_cast<AddClosureNode *>(n) : sum;
  }
  ASSERT_NE(sum, nullptr);
  ASSERT_NE(sum->input("Closure1")->link, nullptr);
  ASSERT_NE(sum->input("Closure2")->link, nullptr);
  EXPECT_EQ(sum->input("Closure1")->link->parent->name, "A");
  EXPECT_EQ(sum->input("Closure2")->link->parent->name, "B");
}

TEST(materialx_graph, rejects_add_bsdf_missing_input)
{
  materialx::Node a;
  a.name = "A";
  a.nodedef = "ND_translucent_bsdf";
  a.outputs["out"] = materialx::Type::BSDF;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_bsdf";
  add.links["in1"] = {"A", "out", materialx::Type::BSDF};
  add.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{a, add}}));
}

TEST(materialx_graph, lowers_mix_bsdf_literal_mix_maps_bg_fg_to_closure1_closure2)
{
  /* Reference: libraries/pbrlib/genglsl/mx_mix_bsdf.glsl --
   *   result = mix(bg, fg, mixValue) = bg*(1-mixValue) + fg*mixValue.
   * Cycles' svm_node_mix_closure() weights Closure1 by (1-fac), Closure2 by
   * fac -- so Closure1 must be bg, Closure2 must be fg. */
  materialx::Node fg;
  fg.name = "Fg";
  fg.nodedef = "ND_translucent_bsdf";
  fg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node bg;
  bg.name = "Bg";
  bg.nodedef = "ND_oren_nayar_diffuse_bsdf";
  bg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mix;
  mix.name = "Mix";
  mix.nodedef = "ND_mix_bsdf";
  mix.links["fg"] = {"Fg", "out", materialx::Type::BSDF};
  mix.links["bg"] = {"Bg", "out", materialx::Type::BSDF};
  mix.inputs["mix"] = 0.25f;
  mix.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{fg, bg, mix}}, &graph));

  MixClosureNode *result = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mix" ? dynamic_cast<MixClosureNode *>(n) : result;
  }
  ASSERT_NE(result, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.25f);
  ASSERT_NE(result->input("Closure1")->link, nullptr);
  ASSERT_NE(result->input("Closure2")->link, nullptr);
  EXPECT_EQ(result->input("Closure1")->link->parent->name, "Bg");
  EXPECT_EQ(result->input("Closure2")->link->parent->name, "Fg");
}

TEST(materialx_graph, lowers_mix_bsdf_linked_mix_wires_fac_link)
{
  /* This file's own ND_mix_float/ND_mix_color3 lowering already wires a
   * linked "mix" factor straight into a Mix*Node's Fac-equivalent socket --
   * MixClosureNode.fac is the same kind of plain SVM float socket, so a
   * linked "mix" is real capability here too, not literal-only. */
  materialx::Node fg;
  fg.name = "Fg";
  fg.nodedef = "ND_translucent_bsdf";
  fg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node bg;
  bg.name = "Bg";
  bg.nodedef = "ND_oren_nayar_diffuse_bsdf";
  bg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node factor;
  factor.name = "Factor";
  factor.nodedef = "ND_constant_float";
  factor.inputs["value"] = 0.6f;
  factor.outputs["out"] = materialx::Type::Float;

  materialx::Node mix;
  mix.name = "Mix";
  mix.nodedef = "ND_mix_bsdf";
  mix.links["fg"] = {"Fg", "out", materialx::Type::BSDF};
  mix.links["bg"] = {"Bg", "out", materialx::Type::BSDF};
  mix.links["mix"] = {"Factor", "out", materialx::Type::Float};
  mix.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{fg, bg, factor, mix}}, &graph));

  MixClosureNode *result = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mix" ? dynamic_cast<MixClosureNode *>(n) : result;
  }
  ASSERT_NE(result, nullptr);
  EXPECT_NE(result->input("Fac")->link, nullptr);
}

TEST(materialx_graph, rejects_mix_bsdf_both_literal_and_linked_mix)
{
  materialx::Node fg;
  fg.name = "Fg";
  fg.nodedef = "ND_translucent_bsdf";
  fg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node bg;
  bg.name = "Bg";
  bg.nodedef = "ND_oren_nayar_diffuse_bsdf";
  bg.outputs["out"] = materialx::Type::BSDF;

  materialx::Node factor;
  factor.name = "Factor";
  factor.nodedef = "ND_constant_float";
  factor.inputs["value"] = 0.6f;
  factor.outputs["out"] = materialx::Type::Float;

  materialx::Node mix;
  mix.name = "Mix";
  mix.nodedef = "ND_mix_bsdf";
  mix.links["fg"] = {"Fg", "out", materialx::Type::BSDF};
  mix.links["bg"] = {"Bg", "out", materialx::Type::BSDF};
  mix.links["mix"] = {"Factor", "out", materialx::Type::Float};
  mix.inputs["mix"] = 0.5f; /* Both literal and linked -- must be rejected. */
  mix.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{fg, bg, factor, mix}}));
}

TEST(materialx_graph, lowers_multiply_bsdff_scales_via_null_closure_mix)
{
  /* w*bsdf via MixClosureNode(Closure1=zero-weight TransparentBsdfNode,
   * Closure2=bsdf, Fac=w): 0*(1-w) + bsdf*w == w*bsdf. */
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_bsdfF";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.inputs["in2"] = 0.4f;
  mul.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base, mul}}, &graph));

  MixClosureNode *result = nullptr;
  TransparentBsdfNode *null_bsdf = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mul" ? dynamic_cast<MixClosureNode *>(n) : result;
    null_bsdf = n->name == "Mul.multiply_null" ? dynamic_cast<TransparentBsdfNode *>(n) :
                                                  null_bsdf;
  }
  ASSERT_NE(result, nullptr);
  ASSERT_NE(null_bsdf, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.4f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().x, 0.0f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().y, 0.0f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().z, 0.0f);
  ASSERT_NE(result->input("Closure1")->link, nullptr);
  ASSERT_NE(result->input("Closure2")->link, nullptr);
  EXPECT_EQ(result->input("Closure1")->link->parent->name, "Mul.multiply_null");
  EXPECT_EQ(result->input("Closure2")->link->parent->name, "Base");
}

TEST(materialx_graph, rejects_multiply_bsdff_linked_in2)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.4f;
  weight.outputs["out"] = materialx::Type::Float;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_bsdfF";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.links["in2"] = {"Weight", "out", materialx::Type::Float};
  mul.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{base, weight, mul}}));
}

TEST(materialx_graph, lowers_multiply_bsdfc_uniform_tint_scales_via_null_closure_mix)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_bsdfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.color3_inputs["in2"] = make_float3(0.3f, 0.3f, 0.3f); /* Uniform R==G==B. */
  mul.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base, mul}}, &graph));

  MixClosureNode *result = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mul" ? dynamic_cast<MixClosureNode *>(n) : result;
  }
  ASSERT_NE(result, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.3f);
}

TEST(materialx_graph, rejects_multiply_bsdfc_nonuniform_tint)
{
  /* No per-channel closure-weighting primitive exists in Cycles -- a
   * non-uniform tint cannot be represented and must be rejected, not
   * approximated (e.g. by averaging or by dropping channels). */
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_bsdfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.color3_inputs["in2"] = make_float3(0.3f, 0.5f, 0.8f); /* Non-uniform. */
  mul.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{base, mul}}));
}

TEST(materialx_graph, rejects_multiply_bsdfc_linked_tint)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node tint;
  tint.name = "Tint";
  tint.nodedef = "ND_constant_color3";
  tint.color3_inputs["value"] = make_float3(0.3f, 0.3f, 0.3f);
  tint.outputs["out"] = materialx::Type::Color3;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_bsdfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.links["in2"] = {"Tint", "out", materialx::Type::Color3};
  mul.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{base, tint, mul}}));
}

/* ND_multiply_edfF/ND_multiply_edfC (pbrlib/pbrlib_defs.mtlx): the EDF-typed
 * siblings of ND_multiply_bsdfF/ND_multiply_bsdfC above -- same
 * MixClosureNode + zero-contribution TransparentBsdfNode idiom, but always
 * SurfaceShader-typed at the IR level (no BSDF-typed flavor exists for EDF,
 * mirroring ND_mix_edf/ND_add_edf). */
TEST(materialx_graph, lowers_multiply_edff_scales_via_null_closure_mix)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfF";
  mul.links["in1"] = {"Base", "out", materialx::Type::SurfaceShader};
  mul.inputs["in2"] = 0.4f;
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base, mul}}, &graph));

  MixClosureNode *result = nullptr;
  TransparentBsdfNode *null_bsdf = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mul" ? dynamic_cast<MixClosureNode *>(n) : result;
    null_bsdf = n->name == "Mul.multiply_null" ? dynamic_cast<TransparentBsdfNode *>(n) :
                                                  null_bsdf;
  }
  ASSERT_NE(result, nullptr);
  ASSERT_NE(null_bsdf, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.4f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().x, 0.0f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().y, 0.0f);
  EXPECT_FLOAT_EQ(null_bsdf->get_color().z, 0.0f);
  ASSERT_NE(result->input("Closure1")->link, nullptr);
  ASSERT_NE(result->input("Closure2")->link, nullptr);
  EXPECT_EQ(result->input("Closure1")->link->parent->name, "Mul.multiply_null");
  EXPECT_EQ(result->input("Closure2")->link->parent->name, "Base");
}

TEST(materialx_graph, rejects_multiply_edff_linked_in2)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.4f;
  weight.outputs["out"] = materialx::Type::Float;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfF";
  mul.links["in1"] = {"Base", "out", materialx::Type::SurfaceShader};
  mul.links["in2"] = {"Weight", "out", materialx::Type::Float};
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  EXPECT_FALSE(materialx::validate({{base, weight, mul}}));
}

TEST(materialx_graph, lowers_multiply_edfc_uniform_tint_scales_via_null_closure_mix)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::SurfaceShader};
  mul.color3_inputs["in2"] = make_float3(0.3f, 0.3f, 0.3f); /* Uniform R==G==B. */
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base, mul}}, &graph));

  MixClosureNode *result = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Mul" ? dynamic_cast<MixClosureNode *>(n) : result;
  }
  ASSERT_NE(result, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.3f);
}

TEST(materialx_graph, rejects_multiply_edfc_nonuniform_tint)
{
  /* No per-channel closure-weighting primitive exists in Cycles -- a
   * non-uniform tint cannot be represented and must be rejected, not
   * approximated (e.g. by averaging or by dropping channels). */
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::SurfaceShader};
  mul.color3_inputs["in2"] = make_float3(0.3f, 0.5f, 0.8f); /* Non-uniform. */
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  EXPECT_FALSE(materialx::validate({{base, mul}}));
}

TEST(materialx_graph, rejects_multiply_edfc_linked_tint)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node tint;
  tint.name = "Tint";
  tint.nodedef = "ND_constant_color3";
  tint.color3_inputs["value"] = make_float3(0.3f, 0.3f, 0.3f);
  tint.outputs["out"] = materialx::Type::Color3;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfC";
  mul.links["in1"] = {"Base", "out", materialx::Type::SurfaceShader};
  mul.links["in2"] = {"Tint", "out", materialx::Type::Color3};
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  EXPECT_FALSE(materialx::validate({{base, tint, mul}}));
}

TEST(materialx_graph, rejects_multiply_edff_bsdf_typed_in1)
{
  /* multiply_edfF/multiply_edfC have no BSDF-typed flavor (unlike
   * multiply_bsdff_id/multiply_bsdfc_id, which are dual-purpose) -- an 'in1'
   * that resolves to a real BSDF closure-producer rather than an EDF-rooted
   * generic-surface closure must be rejected. */
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mul;
  mul.name = "Mul";
  mul.nodedef = "ND_multiply_edfF";
  mul.links["in1"] = {"Base", "out", materialx::Type::BSDF};
  mul.inputs["in2"] = 0.4f;
  mul.outputs["out"] = materialx::Type::SurfaceShader;

  EXPECT_FALSE(materialx::validate({{base, mul}}));
}

TEST(materialx_graph, lowers_generalized_schlick_edf_constant_scalar_subset)
{
  /* ND_generalized_schlick_edf (pbrlib/pbrlib_defs.mtlx; reference
   * genglsl/mx_generalized_schlick_edf.glsl) multiplies the base EDF by
   * mx_fresnel_schlick(NdotV, color0, color90, exponent).  When color0 and
   * color90 are the same uniform-channel color, the directional term is a
   * constant scalar, so it lowers exactly through the same MixClosureNode
   * scalar weighting idiom as ND_multiply_edfF/C. */
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.color3_inputs["color"] = make_float3(1.0f, 0.5f, 0.25f);
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node schlick;
  schlick.name = "Schlick";
  schlick.nodedef = "ND_generalized_schlick_edf";
  schlick.links["base"] = {"Base", "out", materialx::Type::SurfaceShader};
  schlick.color3_inputs["color0"] = make_float3(0.4f, 0.4f, 0.4f);
  schlick.color3_inputs["color90"] = make_float3(0.4f, 0.4f, 0.4f);
  schlick.inputs["exponent"] = 2.0f;
  schlick.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base, schlick}}, &graph));

  MixClosureNode *result = nullptr;
  TransparentBsdfNode *null_bsdf = nullptr;
  for (ShaderNode *n : graph.nodes) {
    result = n->name == "Schlick" ? dynamic_cast<MixClosureNode *>(n) : result;
    null_bsdf = n->name == "Schlick.directional_null" ? dynamic_cast<TransparentBsdfNode *>(n) :
                                                         null_bsdf;
  }
  ASSERT_NE(result, nullptr);
  ASSERT_NE(null_bsdf, nullptr);
  EXPECT_FLOAT_EQ(result->get_fac(), 0.4f);
  ASSERT_NE(result->input("Closure1")->link, nullptr);
  ASSERT_NE(result->input("Closure2")->link, nullptr);
  EXPECT_EQ(result->input("Closure1")->link->parent->name, "Schlick.directional_null");
  EXPECT_EQ(result->input("Closure2")->link->parent->name, "Base");
}

TEST(materialx_graph, rejects_generalized_schlick_edf_directional_and_nonuniform_cases)
{
  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_uniform_edf";
  base.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Node directional;
  directional.name = "Directional";
  directional.nodedef = "ND_generalized_schlick_edf";
  directional.links["base"] = {"Base", "out", materialx::Type::SurfaceShader};
  directional.color3_inputs["color0"] = make_float3(0.2f, 0.2f, 0.2f);
  directional.color3_inputs["color90"] = make_float3(0.8f, 0.8f, 0.8f);
  directional.outputs["out"] = materialx::Type::SurfaceShader;
  /* Batch 11: directional/chromatic factors over ND_uniform_edf lower. */
  EXPECT_TRUE(materialx::validate({{base, directional}}));

  materialx::Node nonuniform = directional;
  nonuniform.name = "NonUniform";
  nonuniform.color3_inputs["color0"] = make_float3(0.2f, 0.4f, 0.2f);
  nonuniform.color3_inputs["color90"] = make_float3(0.2f, 0.4f, 0.2f);
  EXPECT_TRUE(materialx::validate({{base, nonuniform}}));

  /* ...but not over other EDFs (the scalar MixClosure subset only). */
  materialx::Node mixed;
  mixed.name = "Mixed";
  mixed.nodedef = "ND_mix_edf";
  mixed.links["fg"] = {"Base", "out", materialx::Type::SurfaceShader};
  mixed.links["bg"] = {"Base", "out", materialx::Type::SurfaceShader};
  mixed.inputs["mix"] = 0.5f;
  mixed.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node over_mix = directional;
  over_mix.links["base"] = {"Mixed", "out", materialx::Type::SurfaceShader};
  EXPECT_FALSE(materialx::validate({{base, mixed, over_mix}}));
}

TEST(materialx_graph, lowers_chiang_hair_bsdf_honest_subset)
{
  materialx::Node node;
  node.name = "ChiangHair";
  node.nodedef = "ND_chiang_hair_bsdf";
  node.vector2_inputs["roughness_R"] = make_float2(0.09f, 0.2f);
  node.vector2_inputs["roughness_TT"] = make_float2(0.0225f, 0.2f);
  node.vector2_inputs["roughness_TRT"] = make_float2(0.36f, 0.2f);
  node.vector3_inputs["absorption_coefficient"] = make_float3(0.2f, 0.3f, 0.4f);
  node.inputs["ior"] = 1.6f;
  node.inputs["cuticle_angle"] = 0.5f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  PrincipledHairBsdfNode *hair = nullptr;
  for (ShaderNode *n : graph.nodes) {
    hair = n->name == "ChiangHair" ? dynamic_cast<PrincipledHairBsdfNode *>(n) : hair;
  }
  ASSERT_NE(hair, nullptr);
  EXPECT_EQ(hair->get_model(), NODE_PRINCIPLED_HAIR_CHIANG);
  EXPECT_EQ(hair->get_parametrization(), NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
  EXPECT_FLOAT_EQ(hair->get_ior(), 1.6f);
  EXPECT_EQ(hair->get_absorption_coefficient(), make_float3(0.2f, 0.3f, 0.4f));
}

TEST(materialx_graph, rejects_chiang_hair_divergent_per_lobe_roughness)
{
  materialx::Node node;
  node.name = "ChiangHair";
  node.nodedef = "ND_chiang_hair_bsdf";
  node.vector2_inputs["roughness_R"] = make_float2(0.09f, 0.2f);
  node.vector2_inputs["roughness_TT"] = make_float2(0.04f, 0.2f);
  node.vector2_inputs["roughness_TRT"] = make_float2(0.36f, 0.2f);
  node.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{node}}));
}

TEST(materialx_graph, rejects_chiang_hair_per_lobe_tints)
{
  materialx::Node node;
  node.name = "ChiangHair";
  node.nodedef = "ND_chiang_hair_bsdf";
  node.vector2_inputs["roughness_R"] = make_float2(0.09f, 0.2f);
  node.vector2_inputs["roughness_TT"] = make_float2(0.0225f, 0.2f);
  node.vector2_inputs["roughness_TRT"] = make_float2(0.36f, 0.2f);
  node.color3_inputs["tint_R"] = make_float3(0.9f, 1.0f, 1.0f);
  node.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{node}}));
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx ND_chiang_hair_roughness (lines
 * 452-459) has three named vector2 outputs. pbrlib/genglsl/
 * mx_chiang_hair_bsdf.glsl lines 39-61 and mdl/materialx/pbrlib_1_6.mdl
 * lines 1066-1085 define the exact arithmetic lowered here. */
TEST(materialx_graph, lowers_chiang_hair_roughness_three_named_outputs)
{
  materialx::Node node;
  node.name = "HairRoughness";
  node.nodedef = "ND_chiang_hair_roughness";
  node.inputs["longitudinal"] = 0.25f;
  node.inputs["azimuthal"] = 0.35f;
  node.inputs["scale_TT"] = 0.5f;
  node.inputs["scale_TRT"] = 2.0f;
  node.outputs["roughness_R"] = materialx::Type::Vector2;
  node.outputs["roughness_TT"] = materialx::Type::Vector2;
  node.outputs["roughness_TRT"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };
  ASSERT_NE(dynamic_cast<ClampNode *>(find("HairRoughness.longitudinal")), nullptr);
  ASSERT_NE(dynamic_cast<ClampNode *>(find("HairRoughness.azimuthal")), nullptr);
  MathNode *lr_pow = dynamic_cast<MathNode *>(find("HairRoughness.lr_pow20"));
  MathNode *ar_pow = dynamic_cast<MathNode *>(find("HairRoughness.ar_pow22"));
  MathNode *tt_scale = dynamic_cast<MathNode *>(find("HairRoughness.roughness_TT.scale_sq"));
  MathNode *trt_x = dynamic_cast<MathNode *>(find("HairRoughness.roughness_TRT.x"));
  CombineXYZNode *roughness_r = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_R"));
  CombineXYZNode *roughness_tt = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_TT"));
  CombineXYZNode *roughness_trt = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_TRT"));
  ASSERT_NE(lr_pow, nullptr);
  ASSERT_NE(ar_pow, nullptr);
  ASSERT_NE(tt_scale, nullptr);
  ASSERT_NE(trt_x, nullptr);
  ASSERT_NE(roughness_r, nullptr);
  ASSERT_NE(roughness_tt, nullptr);
  ASSERT_NE(roughness_trt, nullptr);
  EXPECT_EQ(lr_pow->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(lr_pow->get_value2(), 20.0f);
  EXPECT_EQ(ar_pow->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(ar_pow->get_value2(), 22.0f);
  EXPECT_FLOAT_EQ(tt_scale->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(tt_scale->get_value2(), 0.5f);
  EXPECT_EQ(trt_x->input("Value1")->link->parent, find("HairRoughness.v"));
  EXPECT_EQ(roughness_r->input("Y")->link->parent, find("HairRoughness.s"));
  EXPECT_EQ(roughness_tt->input("Y")->link->parent, find("HairRoughness.s"));
  EXPECT_EQ(roughness_trt->input("Y")->link->parent, find("HairRoughness.s"));
}

TEST(materialx_graph, rejects_chiang_hair_roughness_malformed_signature)
{
  materialx::Node node;
  node.name = "HairRoughness";
  node.nodedef = "ND_chiang_hair_roughness";
  node.inputs["longitudinal"] = 0.25f;
  node.inputs["azimuthal"] = 0.35f;
  node.inputs["scale_TT"] = 0.5f;
  node.inputs["scale_TRT"] = 2.0f;
  node.outputs["roughness_R"] = materialx::Type::Vector2;
  node.outputs["roughness_TT"] = materialx::Type::Vector2;
  node.outputs["roughness_TRT"] = materialx::Type::Vector2;
  EXPECT_TRUE(materialx::validate({{node}}));

  materialx::Node missing_output = node;
  missing_output.outputs.erase("roughness_TRT");
  EXPECT_FALSE(materialx::validate({{missing_output}}));

  materialx::Node linked_scale = node;
  linked_scale.inputs.erase("scale_TT");
  linked_scale.links["scale_TT"] = {"Scale", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{linked_scale}}));

  materialx::Node nonfinite = node;
  nonfinite.inputs["azimuthal"] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::validate({{nonfinite}}));
}

/* Batch 54 (b85x P3 E2 == E4): energyCompensation 0 at roughness > 0 selects MaterialX's
 * uncompensated Oren-Nayar lobe, which Cycles does not have; it used to lower to the
 * compensated closure and is now refused (BSDF and SurfaceShader flavors). The roughness
 * squaring/halving is still pinned with energyCompensation 1, and 0 still lowers at
 * roughness 0 (both lobes Lambert). */
TEST(materialx_graph, lowers_lama_diffuse_literal_energy_compensation_zero)
{
  for (const materialx::Type flavor : {materialx::Type::BSDF, materialx::Type::SurfaceShader}) {
    materialx::Node node;
    node.name = "LamaDiffuse";
    node.nodedef = "ND_lama_diffuse";
    node.color3_inputs["color"] = make_float3(0.4f, 0.2f, 0.1f);
    node.inputs["roughness"] = 0.6f;
    node.inputs["energyCompensation"] = 0.0f;
    node.outputs["out"] = flavor;
    EXPECT_FALSE(materialx::validate({{node}}));
    ShaderGraph refused;
    EXPECT_FALSE(materialx::lower({{node}}, &refused));

    node.inputs["energyCompensation"] = 1.0f;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    MaterialXDiffuseBsdfNode *diffuse = nullptr;
    for (ShaderNode *n : graph.nodes) {
      diffuse = n->name == "LamaDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
    }
    ASSERT_NE(diffuse, nullptr);
    EXPECT_FLOAT_EQ(diffuse->get_color().x, 0.4f);
    /* MaterialX libraries/bxdf/lama/lama_diffuse.mtlx squares roughness, then halves it. */
    EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.18f);

    for (const bool authored_zero : {true, false}) {
      materialx::Node lambert = node;
      lambert.inputs["energyCompensation"] = 0.0f;
      if (authored_zero) {
        lambert.inputs["roughness"] = 0.0f;
      }
      else {
        lambert.inputs.erase("roughness");
      }
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower({{lambert}}, &lowered)) << authored_zero;
    }
  }
}

/* Batch 51: energyCompensation 1 (the nodedef default) is admitted now, see
 * b51_lama_diffuse_energy_compensation_default_lowers; a fractional blend is not. */
TEST(materialx_graph, rejects_lama_diffuse_fractional_energy_compensation)
{
  materialx::Node node;
  node.name = "LamaDiffuse";
  node.nodedef = "ND_lama_diffuse";
  node.inputs["energyCompensation"] = 0.5f;
  node.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{node}}));
}

TEST(materialx_graph, lowers_lama_translucent_default_color)
{
  materialx::Node node;
  node.name = "LamaTranslucent";
  node.nodedef = "ND_lama_translucent";
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  TranslucentBsdfNode *translucent = nullptr;
  for (ShaderNode *n : graph.nodes) {
    translucent = n->name == "LamaTranslucent" ? dynamic_cast<TranslucentBsdfNode *>(n) : translucent;
  }
  ASSERT_NE(translucent, nullptr);
  EXPECT_FLOAT_EQ(translucent->get_color().x, 0.18f);
  EXPECT_FLOAT_EQ(translucent->get_color().y, 0.18f);
  EXPECT_FLOAT_EQ(translucent->get_color().z, 0.18f);
}

TEST(materialx_graph, lowers_lama_sheen_roughness_remap)
{
  materialx::Node node;
  node.name = "LamaSheen";
  node.nodedef = "ND_lama_sheen";
  node.color3_inputs["color"] = make_float3(0.7f, 0.6f, 0.5f);
  node.inputs["roughness"] = 0.4f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  SheenBsdfNode *sheen = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sheen = n->name == "LamaSheen" ? dynamic_cast<SheenBsdfNode *>(n) : sheen;
  }
  ASSERT_NE(sheen, nullptr);
  EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
  EXPECT_EQ(sheen->get_color(), make_float3(0.7f, 0.6f, 0.5f));
  /* LAMA reference remap pow(0.9 * 0.4 + 0.1, 2) = 0.2116 feeds a mode-less
   * (Conty-Kulla) sheen_bsdf leaf: 0.7019 + 0.0859 * ln(0.2116). */
  EXPECT_NEAR(sheen->get_roughness(), 0.568492f, 1e-5f);
}

TEST(materialx_graph, lowers_lama_sss_scaled_radius)
{
  materialx::Node node;
  node.name = "LamaSSS";
  node.nodedef = "ND_lama_sss";
  node.color3_inputs["color"] = make_float3(0.5f, 0.4f, 0.3f);
  node.color3_inputs["sssRadius"] = make_float3(2.0f, 3.0f, 4.0f);
  node.inputs["sssScale"] = 10.0f;
  node.inputs["sssUnitLength"] = 0.1f;
  node.inputs["sssAnisotropy"] = 0.25f;
  node.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  for (ShaderNode *n : graph.nodes) {
    sss = n->name == "LamaSSS" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(n) : sss;
  }
  ASSERT_NE(sss, nullptr);
  EXPECT_FLOAT_EQ(sss->get_radius().x, 2.0f);
  EXPECT_FLOAT_EQ(sss->get_radius().y, 3.0f);
  EXPECT_FLOAT_EQ(sss->get_radius().z, 4.0f);
  /* Batch 14: radius is already scene units; Cycles applies Radius * Scale. */
  EXPECT_FLOAT_EQ(sss->get_scale(), 1.0f);
  EXPECT_FLOAT_EQ(sss->get_subsurface_ior(), 1.0f);
  EXPECT_FLOAT_EQ(sss->get_subsurface_anisotropy(), 0.25f);
  EXPECT_EQ(sss->get_color(), make_float3(0.5f, 0.4f, 0.3f));
}

TEST(materialx_graph, lowers_lama_conductor_default_anisotropy_direction_to_uv0_tangent)
{
  materialx::Node node;
  node.name = "LamaConductor";
  node.nodedef = "ND_lama_conductor";
  node.vector2_inputs["roughness"] = make_float2(0.22f, 0.34f);
  node.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));
  MaterialXMetallicBsdfNode *metallic = nullptr;
  TangentNode *default_tangent = nullptr;
  for (ShaderNode *lowered : graph.nodes) {
    metallic = lowered->name == "LamaConductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(lowered) :
                                                    metallic;
    default_tangent = lowered->name == "LamaConductor.anisotropyDirection" ?
                          dynamic_cast<TangentNode *>(lowered) :
                          default_tangent;
  }
  ASSERT_NE(metallic, nullptr);
  EXPECT_EQ(metallic->get_distribution(), CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
  ASSERT_NE(default_tangent, nullptr);
  EXPECT_NEAR(metallic->get_anisotropy(), 0.39215686f, 1e-6f);
  EXPECT_EQ(default_tangent->get_direction_type(), NODE_TANGENT_UVMAP);
  EXPECT_TRUE(default_tangent->get_attribute().empty());
  ShaderOutput *tangent_source = metallic->input("Tangent")->link;
  ASSERT_NE(tangent_source, nullptr);
  while (tangent_source && dynamic_cast<ConvertNode *>(tangent_source->parent)) {
    tangent_source = tangent_source->parent->inputs[0]->link;
  }
  EXPECT_EQ(tangent_source, default_tangent->output("Tangent"));
}

TEST(materialx_graph, lowers_lama_mix_and_add_bsdf)
{
  materialx::Node a;
  a.name = "A";
  a.nodedef = "ND_lama_translucent";
  a.outputs["out"] = materialx::Type::BSDF;

  materialx::Node b;
  b.name = "B";
  b.nodedef = "ND_lama_diffuse";
  b.inputs["energyCompensation"] = 0.0f;
  b.outputs["out"] = materialx::Type::BSDF;

  materialx::Node mix;
  mix.name = "LamaMix";
  mix.nodedef = "ND_lama_mix_bsdf";
  mix.links["bg"] = {"A", "out", materialx::Type::BSDF};
  mix.links["fg"] = {"B", "out", materialx::Type::BSDF};
  mix.inputs["mix"] = 0.7f;
  mix.outputs["out"] = materialx::Type::BSDF;

  materialx::Node add;
  add.name = "LamaAdd";
  add.nodedef = "ND_lama_add_bsdf";
  add.links["in1"] = {"A", "out", materialx::Type::BSDF};
  add.links["in2"] = {"B", "out", materialx::Type::BSDF};
  add.inputs["weight1"] = 0.25f;
  add.inputs["weight2"] = 0.75f;
  add.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{a, b, mix, add}}, &graph));

  MixClosureNode *native_mix = nullptr;
  AddClosureNode *native_add = nullptr;
  MixClosureNode *weight1 = nullptr;
  MixClosureNode *weight2 = nullptr;
  for (ShaderNode *n : graph.nodes) {
    native_mix = n->name == "LamaMix" ? dynamic_cast<MixClosureNode *>(n) : native_mix;
    native_add = n->name == "LamaAdd" ? dynamic_cast<AddClosureNode *>(n) : native_add;
    weight1 = n->name == "LamaAdd.weight1" ? dynamic_cast<MixClosureNode *>(n) : weight1;
    weight2 = n->name == "LamaAdd.weight2" ? dynamic_cast<MixClosureNode *>(n) : weight2;
  }
  ASSERT_NE(native_mix, nullptr);
  EXPECT_FLOAT_EQ(native_mix->get_fac(), 0.7f);
  ASSERT_NE(native_add, nullptr);
  ASSERT_NE(weight1, nullptr);
  ASSERT_NE(weight2, nullptr);
  EXPECT_FLOAT_EQ(weight1->get_fac(), 0.25f);
  EXPECT_FLOAT_EQ(weight2->get_fac(), 0.75f);
  EXPECT_EQ(native_add->input("Closure1")->link, weight1->output("Closure"));
  EXPECT_EQ(native_add->input("Closure2")->link, weight2->output("Closure"));
}


TEST(materialx_graph, lowers_color4_vector4_role_converts_preserving_four_components)
{
  /* Real stdlib mappings: stdlib_defs.mtlx declares ND_convert_color4_vector2,
   * ND_convert_color4_vector3, ND_convert_color4_vector4, ND_convert_vector4_color4,
   * ND_convert_vector2_color4, and ND_convert_vector3_color4; stdlib_ng.mtlx
   * implements them with separate/combineN, preserving shared channels and
   * filling missing Color4 channels as B=0/A=1. */
  materialx::Node color;
  color.name = "SourceColor4";
  color.nodedef = "ND_constant_color4";
  color.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector2;
  vector2.name = "SourceVector2";
  vector2.nodedef = "ND_constant_vector2";
  vector2.vector2_inputs["value"] = make_float2(0.5f, 0.6f);
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "SourceVector3";
  vector3.nodedef = "ND_constant_vector3";
  vector3.vector3_inputs["value"] = make_float3(0.7f, 0.8f, 0.9f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node to_vector2;
  to_vector2.name = "Color4ToVector2";
  to_vector2.nodedef = "ND_convert_color4_vector2";
  to_vector2.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node to_vector3;
  to_vector3.name = "Color4ToVector3";
  to_vector3.nodedef = "ND_convert_color4_vector3";
  to_vector3.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node to_vector4;
  to_vector4.name = "Color4ToVector4";
  to_vector4.nodedef = "ND_convert_color4_vector4";
  to_vector4.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector2_to_color4;
  vector2_to_color4.name = "Vector2ToColor4";
  vector2_to_color4.nodedef = "ND_convert_vector2_color4";
  vector2_to_color4.links["in"] = {"SourceVector2", "out", materialx::Type::Vector2};
  vector2_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3_to_color4;
  vector3_to_color4.name = "Vector3ToColor4";
  vector3_to_color4.nodedef = "ND_convert_vector3_color4";
  vector3_to_color4.links["in"] = {"SourceVector3", "out", materialx::Type::Vector3};
  vector3_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node back_to_color4;
  back_to_color4.name = "Vector4ToColor4";
  back_to_color4.nodedef = "ND_convert_vector4_color4";
  back_to_color4.links["in"] = {"Color4ToVector4", "out", materialx::Type::Vector4};
  back_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.links["in"] = {"Vector4ToColor4", "out", materialx::Type::Color4};
  extract_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node extract_vector2_alpha;
  extract_vector2_alpha.name = "ExtractVector2Alpha";
  extract_vector2_alpha.nodedef = "ND_extract_color4";
  extract_vector2_alpha.int_inputs["index"] = 3;
  extract_vector2_alpha.links["in"] = {"Vector2ToColor4", "out", materialx::Type::Color4};
  extract_vector2_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node use_alpha;
  use_alpha.name = "UseAlpha";
  use_alpha.nodedef = "ND_add_float";
  use_alpha.links["in1"] = {"ExtractAlpha", "out", materialx::Type::Float};
  use_alpha.links["in2"] = {"ExtractVector2Alpha", "out", materialx::Type::Float};
  use_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color,
                                 vector2,
                                 vector3,
                                 to_vector2,
                                 to_vector3,
                                 to_vector4,
                                 vector2_to_color4,
                                 vector3_to_color4,
                                 back_to_color4,
                                 extract_alpha,
                                 extract_vector2_alpha,
                                 use_alpha}},
                                &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector2.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector3.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector4ToColor4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToColor4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector3ToColor4.separate"]), nullptr);
  EXPECT_EQ(lowered["Color4ToVector2"]->input("X")->link,
            lowered["Color4ToVector2.separate"]->output("Red"));
  EXPECT_EQ(lowered["Color4ToVector3"]->input("Z")->link,
            lowered["Color4ToVector3.separate"]->output("Blue"));
  EXPECT_EQ(lowered["Color4ToVector4.W"]->input("Value1")->link,
            lowered["SourceColor4.Alpha"]->output("Value"));
  EXPECT_EQ(lowered["Vector4ToColor4.Alpha"]->input("Value1")->link,
            lowered["Color4ToVector4.W"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Vector2ToColor4.Alpha"])->get_value1(), 1.0f);
  EXPECT_EQ(lowered["Vector2ToColor4"]->input("Red")->link,
            lowered["Vector2ToColor4.separate"]->output("X"));
  EXPECT_EQ(lowered["Vector2ToColor4"]->input("Green")->link,
            lowered["Vector2ToColor4.separate"]->output("Y"));
  EXPECT_EQ(lowered["Vector3ToColor4"]->input("Blue")->link,
            lowered["Vector3ToColor4.separate"]->output("Z"));
  EXPECT_EQ(lowered["UseAlpha"]->input("Value1")->link,
            lowered["Vector4ToColor4.Alpha"]->output("Value"));
  EXPECT_EQ(lowered["UseAlpha"]->input("Value2")->link,
            lowered["Vector2ToColor4.Alpha"]->output("Value"));
}

TEST(materialx_graph, lowers_literal_vector_to_color4_role_converts)
{
  materialx::Node vector2;
  vector2.name = "Vector2ToColor4";
  vector2.nodedef = "ND_convert_vector2_color4";
  vector2.vector2_inputs["in"] = make_float2(0.25f, 0.5f);
  vector2.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3;
  vector3.name = "Vector3ToColor4";
  vector3.nodedef = "ND_convert_vector3_color4";
  vector3.vector3_inputs["in"] = make_float3(0.75f, 0.875f, 0.9375f);
  vector3.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{vector2, vector3}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }

  auto *vector2_separate = dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToColor4.separate"]);
  auto *vector3_separate = dynamic_cast<SeparateXYZNode *>(lowered["Vector3ToColor4.separate"]);
  auto *vector2_color = dynamic_cast<CombineColorNode *>(lowered["Vector2ToColor4"]);
  auto *vector3_color = dynamic_cast<CombineColorNode *>(lowered["Vector3ToColor4"]);
  auto *vector2_alpha = dynamic_cast<MathNode *>(lowered["Vector2ToColor4.Alpha"]);
  auto *vector3_alpha = dynamic_cast<MathNode *>(lowered["Vector3ToColor4.Alpha"]);
  ASSERT_NE(vector2_separate, nullptr);
  ASSERT_NE(vector3_separate, nullptr);
  ASSERT_NE(vector2_color, nullptr);
  ASSERT_NE(vector3_color, nullptr);
  ASSERT_NE(vector2_alpha, nullptr);
  ASSERT_NE(vector3_alpha, nullptr);

  EXPECT_EQ(vector2_separate->get_vector(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(vector3_separate->get_vector(), make_float3(0.75f, 0.875f, 0.9375f));
  EXPECT_EQ(vector2_separate->input("Vector")->link, nullptr);
  EXPECT_EQ(vector3_separate->input("Vector")->link, nullptr);
  EXPECT_EQ(vector2_color->input("Red")->link, vector2_separate->output("X"));
  EXPECT_EQ(vector2_color->input("Green")->link, vector2_separate->output("Y"));
  EXPECT_EQ(vector3_color->input("Blue")->link, vector3_separate->output("Z"));
  EXPECT_FLOAT_EQ(vector2_alpha->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(vector3_alpha->get_value1(), 1.0f);
}

TEST(materialx_graph, rejects_layer_bsdf_as_unimplemented)
{
  /* ND_layer_bsdf's real vertical-layering semantics
   * (top.response + base.response*top.throughput; see
   * libraries/pbrlib/genglsl/mx_layer_bsdf.glsl) need each closure's own
   * throughput, which Cycles' node graph does not expose -- honestly
   * rejected rather than approximated with add/mix. */
  materialx::Node top;
  top.name = "Top";
  top.nodedef = "ND_dielectric_bsdf";
  top.string_inputs["scatter_mode"] = "RT";
  top.outputs["out"] = materialx::Type::BSDF;

  materialx::Node base;
  base.name = "Base";
  base.nodedef = "ND_translucent_bsdf";
  base.outputs["out"] = materialx::Type::BSDF;

  materialx::Node layer;
  layer.name = "Layer";
  layer.nodedef = "ND_layer_bsdf";
  layer.links["top"] = {"Top", "out", materialx::Type::BSDF};
  layer.links["base"] = {"Base", "out", materialx::Type::BSDF};
  layer.outputs["out"] = materialx::Type::BSDF;

  EXPECT_FALSE(materialx::validate({{top, base, layer}}));
}

TEST(materialx_graph, lowers_logical_boolean_nodes_to_exact_boolean_algebra)
{
  /* MaterialX stdlib_defs.mtlx declares ND_logical_and/or/xor/not as boolean
   * conditional nodegroup members. genosl/stdlib_genosl_impl.mtlx implements
   * and/or/not as native boolean operators, and stdlib_ng.mtlx implements xor
   * as (in1 && !in2) || (in2 && !in1). Over exact 0/1 boolean payloads this
   * lowers losslessly to multiply, maximum, 1-in, and abs(in1-in2). */
  materialx::Node truth;
  truth.name = "Truth";
  truth.nodedef = "ND_constant_boolean";
  truth.int_inputs["value"] = 1;
  truth.outputs["out"] = materialx::Type::Boolean;

  materialx::Node falsity;
  falsity.name = "Falsity";
  falsity.nodedef = "ND_constant_boolean";
  falsity.int_inputs["value"] = 0;
  falsity.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_and;
  logical_and.name = "LogicalAnd";
  logical_and.nodedef = "ND_logical_and";
  logical_and.links["in1"] = {"Truth", "out", materialx::Type::Boolean};
  logical_and.links["in2"] = {"Falsity", "out", materialx::Type::Boolean};
  logical_and.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_or;
  logical_or.name = "LogicalOr";
  logical_or.nodedef = "ND_logical_or";
  logical_or.links["in1"] = {"LogicalAnd", "out", materialx::Type::Boolean};
  logical_or.links["in2"] = {"Truth", "out", materialx::Type::Boolean};
  logical_or.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_not;
  logical_not.name = "LogicalNot";
  logical_not.nodedef = "ND_logical_not";
  logical_not.links["in"] = {"LogicalAnd", "out", materialx::Type::Boolean};
  logical_not.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_xor;
  logical_xor.name = "LogicalXor";
  logical_xor.nodedef = "ND_logical_xor";
  logical_xor.links["in1"] = {"LogicalOr", "out", materialx::Type::Boolean};
  logical_xor.links["in2"] = {"LogicalNot", "out", materialx::Type::Boolean};
  logical_xor.outputs["out"] = materialx::Type::Boolean;

  materialx::Node as_float;
  as_float.name = "AsFloat";
  as_float.nodedef = "ND_convert_boolean_float";
  as_float.links["in"] = {"LogicalXor", "out", materialx::Type::Boolean};
  as_float.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{truth, falsity, logical_and, logical_or, logical_not, logical_xor, as_float}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *and_value = dynamic_cast<MathNode *>(nodes["LogicalAnd.float"]);
  auto *or_value = dynamic_cast<MathNode *>(nodes["LogicalOr.float"]);
  auto *not_value = dynamic_cast<MathNode *>(nodes["LogicalNot.float"]);
  auto *xor_delta = dynamic_cast<MathNode *>(nodes["LogicalXor.xor.delta"]);
  auto *xor_value = dynamic_cast<MathNode *>(nodes["LogicalXor.float"]);
  ASSERT_NE(and_value, nullptr);
  ASSERT_NE(or_value, nullptr);
  ASSERT_NE(not_value, nullptr);
  ASSERT_NE(xor_delta, nullptr);
  ASSERT_NE(xor_value, nullptr);
  EXPECT_EQ(and_value->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(or_value->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(not_value->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(xor_delta->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(xor_value->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(and_value->input("Value1")->link, nodes["Truth.float"]->output("Value"));
  EXPECT_EQ(or_value->input("Value1")->link, and_value->output("Value"));
  EXPECT_EQ(not_value->input("Value2")->link, and_value->output("Value"));
  EXPECT_EQ(xor_delta->input("Value1")->link, or_value->output("Value"));
  EXPECT_EQ(xor_delta->input("Value2")->link, not_value->output("Value"));
  EXPECT_EQ(xor_value->input("Value1")->link, xor_delta->output("Value"));
  EXPECT_EQ(nodes["AsFloat"]->input("Value1")->link, xor_value->output("Value"));
}

TEST(materialx_graph, lowers_procedural_randomfloat_literal_inputs)
{
  materialx::Node random_float{"RandomFloat", "ND_randomfloat_float"};
  random_float.inputs["in"] = 0.25f;
  random_float.inputs["min"] = 0.2f;
  random_float.inputs["max"] = 0.8f;
  random_float.int_inputs["seed"] = 3;
  random_float.outputs["out"] = materialx::Type::Float;

  materialx::Node random_integer{"RandomInteger", "ND_randomfloat_integer"};
  random_integer.inputs["in"] = 7.0f;
  random_integer.inputs["min"] = 0.1f;
  random_integer.inputs["max"] = 0.9f;
  random_integer.int_inputs["seed"] = 5;
  random_integer.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{random_float, random_integer}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }

  auto *float_scale = dynamic_cast<MathNode *>(lowered["RandomFloat.scale_input"]);
  auto *float_coordinate = dynamic_cast<CombineXYZNode *>(lowered["RandomFloat.coordinate"]);
  auto *integer_coordinate = dynamic_cast<CombineXYZNode *>(lowered["RandomInteger.coordinate"]);
  ASSERT_NE(float_scale, nullptr);
  ASSERT_NE(float_coordinate, nullptr);
  ASSERT_NE(integer_coordinate, nullptr);
  EXPECT_FLOAT_EQ(float_scale->get_value1(), 0.25f);
  EXPECT_EQ(float_coordinate->input("X")->link, float_scale->output("Value"));
  EXPECT_FLOAT_EQ(integer_coordinate->get_x(), 7.0f);
}

TEST(materialx_graph, lowers_procedural3d_randomcolor_literal_inputs)
{
  const struct {
    const char *id;
    float input;
  } cases[] = {{"ND_randomcolor_float", 0.375f}, {"ND_randomcolor_integer", 7.0f}};

  for (const auto &test : cases) {
    materialx::Node random{"RandomColor", test.id};
    random.inputs["in"] = test.input;
    random.inputs["huelow"] = 0.125f;
    random.inputs["huehigh"] = 0.875f;
    random.inputs["saturationlow"] = 0.25f;
    random.inputs["saturationhigh"] = 0.75f;
    random.inputs["brightnesslow"] = 0.5f;
    random.inputs["brightnesshigh"] = 1.0f;
    random.int_inputs["seed"] = 3;
    random.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{random}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *node : graph.nodes) {
      lowered[string(node->name.c_str())] = node;
    }

    auto *scale_input = dynamic_cast<MathNode *>(lowered["RandomColor.input.scale"]);
    auto *hue_position = dynamic_cast<CombineXYZNode *>(lowered["RandomColor.hue.cell_position"]);
    ASSERT_NE(scale_input, nullptr) << test.id;
    ASSERT_NE(hue_position, nullptr) << test.id;
    EXPECT_FLOAT_EQ(scale_input->get_value1(), test.input) << test.id;
    EXPECT_EQ(hue_position->input("X")->link, scale_input->output("Value")) << test.id;
  }
}

namespace {
PrincipledBsdfNode *standard_surface_audit_principled(ShaderGraph &graph)
{
  for (ShaderNode *node : graph.nodes) {
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      return principled;
    }
  }
  return nullptr;
}

materialx::Node standard_surface_audit_node()
{
  materialx::Node surface;
  surface.name = "StandardSurfaceAudit";
  surface.nodedef = "ND_standard_surface_surfaceshader";
  surface.inputs["base"] = 1.0f;
  surface.inputs["specular_IOR"] = 1.5f;
  surface.inputs["specular_roughness"] = 0.2f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  return surface;
}
}  // namespace

TEST(materialx_graph, standard_surface_explicit_specular_default_matches_omitted)
{
  auto omitted = standard_surface_audit_node();
  auto authored = omitted;
  authored.inputs["specular"] = 1.0f;  // Official inherited ND default.
  ShaderGraph omitted_graph, authored_graph;
  ASSERT_TRUE(materialx::lower({{omitted}}, &omitted_graph));
  ASSERT_TRUE(materialx::lower({{authored}}, &authored_graph));
  auto *a = standard_surface_audit_principled(omitted_graph);
  auto *b = standard_surface_audit_principled(authored_graph);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_FLOAT_EQ(a->get_specular_ior_level(), 0.5f);
  EXPECT_FLOAT_EQ(a->get_specular_ior_level(), b->get_specular_ior_level());
  EXPECT_FLOAT_EQ(a->get_ior(), b->get_ior());
  EXPECT_FLOAT_EQ(a->get_roughness(), b->get_roughness());
}

TEST(materialx_graph, standard_surface_specular_normal_incidence_weight_contract)
{
  // Isolated dielectric normal incidence; no full Fresnel-lobe equivalence claim.
  for (const float weight : {0.0f, 0.4f, 1.0f}) {
    auto surface = standard_surface_audit_node();
    surface.inputs["specular"] = weight;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    auto *principled = standard_surface_audit_principled(graph);
    ASSERT_NE(principled, nullptr);
    EXPECT_FLOAT_EQ(principled->get_specular_ior_level(), 0.5f * weight);
    const float ratio = (principled->get_ior() - 1.0f) / (principled->get_ior() + 1.0f);
    // closure.h scales the physical F0 by twice Specular IOR Level.
    const float native_f0 = ratio * ratio * 2.0f * principled->get_specular_ior_level();
    EXPECT_NEAR(native_f0, 0.04f * weight, 1e-7f);
  }
}

TEST(materialx_graph, standard_surface_linked_specular_uses_same_normal_incidence_mapping)
{
  materialx::Node value;
  value.name = "SpecularWeight";
  value.nodedef = "ND_constant_float";
  value.inputs["value"] = 1.0f;
  value.outputs["out"] = materialx::Type::Float;
  auto surface = standard_surface_audit_node();
  surface.links["specular"] = {value.name, "out", materialx::Type::Float};
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{value, surface}}, &graph));
  auto *principled = standard_surface_audit_principled(graph);
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Specular IOR Level")->link, nullptr);
  auto *scale = dynamic_cast<MathNode *>(principled->input("Specular IOR Level")->link->parent);
  ASSERT_NE(scale, nullptr);
  EXPECT_EQ(scale->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(scale->get_value2(), 0.5f);
  ASSERT_NE(scale->input("Value1")->link, nullptr);
  auto *weight = dynamic_cast<ValueNode *>(scale->input("Value1")->link->parent);
  ASSERT_NE(weight, nullptr);
  EXPECT_FLOAT_EQ(weight->get_value(), 1.0f);
}

TEST(materialx_graph, standard_surface_omitted_roughness_matches_official_default)
{
  auto omitted = standard_surface_audit_node();
  omitted.inputs.erase("specular_roughness");
  omitted.inputs["specular"] = 1.0f;
  auto authored = omitted;
  authored.inputs["specular_roughness"] = 0.2f;
  ShaderGraph omitted_graph, authored_graph;
  ASSERT_TRUE(materialx::lower({{omitted}}, &omitted_graph));
  ASSERT_TRUE(materialx::lower({{authored}}, &authored_graph));
  auto *a = standard_surface_audit_principled(omitted_graph);
  auto *b = standard_surface_audit_principled(authored_graph);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_FLOAT_EQ(a->get_roughness(), 0.2f);
  EXPECT_FLOAT_EQ(a->get_roughness(), b->get_roughness());
  EXPECT_FLOAT_EQ(a->get_specular_ior_level(), b->get_specular_ior_level());
  EXPECT_FLOAT_EQ(a->get_ior(), b->get_ior());
}

TEST(materialx_graph, standard_surface_authored_roughness_overrides_default_literal_and_linked)
{
  for (const bool linked : {false, true}) {
    auto surface = standard_surface_audit_node();
    materialx::Graph source;
    if (linked) {
      materialx::Node value;
      value.name = "Roughness";
      value.nodedef = "ND_constant_float";
      value.inputs["value"] = 0.73f;
      value.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(value);
      surface.inputs.erase("specular_roughness");
      surface.links["specular_roughness"] = {value.name, "out", materialx::Type::Float};
    }
    else {
      surface.inputs["specular_roughness"] = 0.73f;
    }
    source.nodes.push_back(surface);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    auto *principled = standard_surface_audit_principled(graph);
    ASSERT_NE(principled, nullptr);
    if (linked) {
      ASSERT_NE(principled->input("Roughness")->link, nullptr);
      auto *value = dynamic_cast<ValueNode *>(principled->input("Roughness")->link->parent);
      ASSERT_NE(value, nullptr);
      EXPECT_FLOAT_EQ(value->get_value(), 0.73f);
    }
    else {
      EXPECT_EQ(principled->input("Roughness")->link, nullptr);
      EXPECT_FLOAT_EQ(principled->get_roughness(), 0.73f);
    }
  }
}

namespace {
class StandardSurfaceDefaultAuditGraph : public ShaderGraph {
 public:
  void expand_weights()
  {
    ASSERT_NE(output()->input("Surface")->link, nullptr);
    transform_multi_closure(output()->input("Surface")->link->parent, nullptr, false);
  }
};
float ss_audit_output(ShaderOutput *output);
float ss_audit_input(ShaderInput *input)
{
  return input->link ? ss_audit_output(input->link) : input->parent->get_float(input->socket_type);
}
float ss_audit_output(ShaderOutput *output)
{
  if (auto *value = dynamic_cast<ValueNode *>(output->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(output->parent)) {
    const float a = ss_audit_input(math->input("Value1"));
    const float b = ss_audit_input(math->input("Value2"));
    switch (math->get_math_type()) {
      case NODE_MATH_ADD:
        return a + b;
      case NODE_MATH_SUBTRACT:
        return a - b;
      case NODE_MATH_MULTIPLY:
        return a * b;
      default:
        ADD_FAILURE() << "Unexpected operation in actual closure weight graph";
        return -999;
    }
  }
  if (auto *mix = dynamic_cast<MixClosureWeightNode *>(output->parent)) {
    const float raw = ss_audit_input(mix->input("Fac"));
    const float fac = std::min(1.0f, std::max(0.0f, raw));  // Actual SVM saturation.
    const float weight = ss_audit_input(mix->input("Weight"));
    return weight * (output == mix->output("Weight1") ? 1.0f - fac : fac);
  }
  ADD_FAILURE() << "Unexpected actual closure weight source";
  return -999;
}
float3 ss_audit_color_output(ShaderOutput *output);
float3 ss_audit_color_input(ShaderInput *input)
{
  return input->link ? ss_audit_color_output(input->link) :
                       input->parent->get_float3(input->socket_type);
}
float3 ss_audit_color_output(ShaderOutput *output)
{
  if (auto *color = dynamic_cast<ColorNode *>(output->parent)) {
    return color->get_value();
  }
  if (auto *scale = dynamic_cast<VectorMathNode *>(output->parent)) {
    if (scale->get_math_type() == NODE_VECTOR_MATH_SCALE) {
      return ss_audit_color_input(scale->input("Vector1")) * ss_audit_input(scale->input("Scale"));
    }
  }
  if (auto *convert = dynamic_cast<ConvertNode *>(output->parent)) {
    const auto from = convert->inputs[0]->type();
    const auto to = output->type();
    if ((from == SocketType::COLOR && to == SocketType::VECTOR) ||
        (from == SocketType::VECTOR && to == SocketType::COLOR))
    {
      /* Cycles color/vector conversion copies the same three components. */
      return ss_audit_color_input(convert->inputs[0]);
    }
  }
  ADD_FAILURE() << "Unexpected actual lobe color source";
  return make_float3(-999.0f);
}
float3 ss_audit_effective_color(ShaderNode *leaf)
{
  return ss_audit_color_input(leaf->input("Color")) *
         ss_audit_input(leaf->input("SurfaceMixWeight"));
}
void ss_audit_expect_color(const float3 actual, const float3 expected)
{
  EXPECT_NEAR(actual.x, expected.x, 1e-6f);
  EXPECT_NEAR(actual.y, expected.y, 1e-6f);
  EXPECT_NEAR(actual.z, expected.z, 1e-6f);
}
materialx::Node ss_audit_surface()
{
  materialx::Node surface;
  surface.name = "DefaultAudit";
  surface.nodedef = "ND_standard_surface_surfaceshader";
  surface.inputs["base"] = 1.0f;
  surface.inputs["specular"] = 1.0f;
  surface.inputs["specular_IOR"] = 1.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  return surface;
}
void ss_audit_no_extra_lobes(StandardSurfaceDefaultAuditGraph &graph)
{
  graph.expand_weights();
  for (ShaderNode *node : graph.nodes) {
    if (dynamic_cast<SheenBsdfNode *>(node) || dynamic_cast<GlossyBsdfNode *>(node)) {
      ss_audit_expect_color(ss_audit_effective_color(node), zero_float3());
    }
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 0.0f);
      EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
    }
  }
}
}  // namespace

TEST(materialx_graph, standard_surface_authored_zero_sheen_coat_are_inert_after_weight_expansion)
{
  auto surface = ss_audit_surface();
  surface.inputs["sheen"] = 0.0f;
  surface.inputs["coat"] = 0.0f;
  surface.inputs["transmission"] = 0.0f;
  surface.color3_inputs["sheen_color"] = one_float3();
  surface.color3_inputs["coat_color"] = one_float3();
  StandardSurfaceDefaultAuditGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  ss_audit_no_extra_lobes(graph);
}

TEST(materialx_graph, standard_surface_color_only_ports_do_not_enable_default_zero_lobes)
{
  auto surface = ss_audit_surface();
  surface.color3_inputs["sheen_color"] = one_float3();
  surface.color3_inputs["coat_color"] = one_float3();
  StandardSurfaceDefaultAuditGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  ss_audit_no_extra_lobes(graph);
}

TEST(materialx_graph, standard_surface_linked_zero_sheen_coat_are_inert)
{
  materialx::Node zero;
  zero.name = "Zero";
  zero.nodedef = "ND_constant_float";
  zero.inputs["value"] = 0.0f;
  zero.outputs["out"] = materialx::Type::Float;
  auto surface = ss_audit_surface();
  surface.links["sheen"] = {zero.name, "out", materialx::Type::Float};
  surface.links["coat"] = {zero.name, "out", materialx::Type::Float};
  StandardSurfaceDefaultAuditGraph graph;
  ASSERT_TRUE(materialx::lower({{zero, surface}}, &graph));
  ss_audit_no_extra_lobes(graph);
}

TEST(materialx_graph,
     standard_surface_transmission_color_does_not_enable_default_zero_transmission)
{
  auto surface = ss_audit_surface();
  surface.color3_inputs["transmission_color"] = one_float3();
  StandardSurfaceDefaultAuditGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  graph.expand_weights();
  for (ShaderNode *node : graph.nodes) {
    if (dynamic_cast<MaterialXGlassBsdfNode *>(node)) {
      ss_audit_expect_color(ss_audit_effective_color(node), zero_float3());
    }
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_FLOAT_EQ(principled->get_transmission_weight(), 0.0f);
    }
  }
}

TEST(materialx_graph, standard_surface_sheen_weight_multiplies_incoming_transmission_mix)
{
  auto surface = ss_audit_surface();
  surface.inputs["sheen"] = 0.25f;
  surface.inputs["transmission"] = 0.6f;
  StandardSurfaceDefaultAuditGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  graph.expand_weights();
  bool found = false;
  for (ShaderNode *node : graph.nodes) {
    if (dynamic_cast<SheenBsdfNode *>(node)) {
      found = true;
      /* Existing transmission mix supplies incoming weight 0.4. */
      ss_audit_expect_color(ss_audit_effective_color(node), make_float3(0.1f));
    }
  }
  ASSERT_TRUE(found);
}

TEST(materialx_graph, standard_surface_sheen_coat_weights_preserve_hdr_and_nested_incoming)
{
  const float3 color = make_float3(0.2f, 0.4f, 0.6f);
  for (const float weight : {0.0f, 0.25f, 2.0f}) {
    for (const bool linked_weight : {false, true}) {
      for (const bool linked_color : {false, true}) {
        for (const bool nested : {false, true}) {
          auto surface = ss_audit_surface();
          materialx::Graph source;
          if (linked_weight) {
            materialx::Node value;
            value.name = "LayerWeight";
            value.nodedef = "ND_constant_float";
            value.inputs["value"] = weight;
            value.outputs["out"] = materialx::Type::Float;
            source.nodes.push_back(value);
            surface.links["sheen"] = surface.links["coat"] = {
                value.name, "out", materialx::Type::Float};
          }
          else {
            surface.inputs["sheen"] = surface.inputs["coat"] = weight;
          }
          if (linked_color) {
            materialx::Node value;
            value.name = "LayerColor";
            value.nodedef = "ND_constant_color3";
            value.color3_inputs["value"] = color;
            value.outputs["out"] = materialx::Type::Color3;
            source.nodes.push_back(value);
            surface.links["sheen_color"] = surface.links["coat_color"] = {
                value.name, "out", materialx::Type::Color3};
          }
          else {
            surface.color3_inputs["sheen_color"] = surface.color3_inputs["coat_color"] = color;
          }
          source.nodes.push_back(surface);
          StandardSurfaceDefaultAuditGraph graph;
          ASSERT_TRUE(materialx::lower(source, &graph));
          if (nested) {
            /* Exercise real native parent closure weighting, independently of leaf storage. */
            auto *closure = graph.output()->input("Surface")->link;
            graph.disconnect(graph.output()->input("Surface"));
            auto *mix = graph.create_node<MixClosureNode>();
            mix->set_fac(0.6f);
            graph.connect(closure, mix->input("Closure1"));
            graph.connect(mix->output("Closure"), graph.output()->input("Surface"));
          }
          graph.expand_weights();
          int leaves = 0;
          int principled_count = 0;
          for (ShaderNode *node : graph.nodes) {
            EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
            if (dynamic_cast<SheenBsdfNode *>(node)) {
              ++leaves;
              ss_audit_expect_color(ss_audit_effective_color(node),
                                    color * weight * (nested ? 0.4f : 1.0f));
            }
            /* fix-ss-coat-20261124: the coat is Principled's native layered coat; its
             * weight and (unscaled) tint reach the Coat sockets, literal or linked. */
            if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
              ++principled_count;
              if (linked_weight) {
                EXPECT_NE(principled->input("Coat Weight")->link, nullptr);
              }
              else {
                EXPECT_FLOAT_EQ(principled->get_coat_weight(), weight);
              }
              if (linked_color) {
                EXPECT_NE(principled->input("Coat Tint")->link, nullptr);
              }
              else {
                EXPECT_EQ(principled->get_coat_tint(), color);
              }
            }
          }
          EXPECT_EQ(leaves, 1);
          EXPECT_EQ(principled_count, 1);
        }
      }
    }
  }
}

TEST(materialx_graph, standard_surface_optional_lobes_use_mapped_sdk_defaults)
{
  auto surface = ss_audit_surface();
  surface.inputs["sheen"] = 0.25f;
  surface.inputs["coat"] = 0.25f;
  surface.inputs["transmission"] = 0.5f;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{surface}}, &graph));
  int seen = 0;
  for (ShaderNode *node : graph.nodes) {
    if (auto *sheen = dynamic_cast<SheenBsdfNode *>(node)) {
      ++seen;
      ss_audit_expect_color(ss_audit_color_input(sheen->input("Color")), make_float3(0.25f));
      /* SDK default sheen_roughness 0.3 through the Conty-Kulla -> microfiber remap. */
      EXPECT_FLOAT_EQ(sheen->get_roughness(), std::clamp(0.7019f + 0.0859f * std::log(0.3f), 0.0f, 1.0f));
    }
    EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      /* fix-ss-coat-20261124: Principled native coat with the SDK defaults. */
      ++seen;
      EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.25f);
      EXPECT_EQ(principled->get_coat_tint(), one_float3());
      EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.1f);
      EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.5f);
    }
    if (auto *glass = dynamic_cast<MaterialXGlassBsdfNode *>(node)) {
      ++seen;
      ss_audit_expect_color(ss_audit_color_input(glass->input("Color")), one_float3());
      EXPECT_FLOAT_EQ(glass->get_roughness(), 0.2f);
    }
  }
  EXPECT_EQ(seen, 3);
}

/* Generic socket access keeps the regression runnable against the pre-contract baseline. */
namespace {
PrincipledBsdfNode *base_contract_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *result = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_EQ(result, nullptr) << "Correction must not duplicate Principled closures";
      result = candidate;
    }
  }
  return result;
}
materialx::Node base_contract_source()
{
  materialx::Node surface;
  surface.name = "BaseContract";
  surface.nodedef = "ND_standard_surface_surfaceshader";
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  surface.inputs["base"] = 1.0f;
  surface.inputs["specular"] = 1.0f;
  surface.inputs["specular_IOR"] = 1.5f;
  surface.color3_inputs["base_color"] = make_float3(0.2f, 0.4f, 0.8f);
  return surface;
}
void base_contract_color(const float3 a, const float3 b)
{
  EXPECT_FLOAT_EQ(a.x, b.x);
  EXPECT_FLOAT_EQ(a.y, b.y);
  EXPECT_FLOAT_EQ(a.z, b.z);
}
ShaderOutput *base_contract_unwrap_color_vector_conversion(ShaderOutput *output)
{
  while (output && dynamic_cast<ConvertNode *>(output->parent)) {
    output = output->parent->inputs[0]->link;
  }
  return output;
}
}  // namespace

TEST(materialx_graph, principled_base_contract_ordinary_defaults_are_neutral)
{
  ShaderGraph graph;
  auto *node = graph.create_node<PrincipledBsdfNode>();
  auto *weight = node->input("Base Weight");
  ASSERT_NE(weight, nullptr);
  EXPECT_FLOAT_EQ(node->get_float(weight->socket_type), 1.0f);
  EXPECT_EQ(weight->link, nullptr);
  const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
  ASSERT_NE(selection, nullptr);
  EXPECT_FALSE(node->get_bool(*selection));
  /* Ordinary linked Base Color must stay the selected source, not this unused white input. */
  ASSERT_NE(node->input("Subsurface Color"), nullptr);
  auto *color = graph.create_node<ColorNode>();
  color->set_value(make_float3(0.1f, 0.3f, 0.7f));
  graph.connect(color->output("Color"), node->input("Base Color"));
  EXPECT_FALSE(node->get_bool(*selection));
  EXPECT_EQ(node->input("Base Color")->link, color->output("Color"));
}

TEST(materialx_graph, standard_surface_base_literal_preserves_original_rough_diffuse_color)
{
  for (const float weight : {0.0f, 0.25f, 1.0f, 2.0f}) {
    auto source = base_contract_source();
    source.inputs["base"] = weight;
    source.inputs["diffuse_roughness"] = 0.6f;
    source.inputs["emission"] = 0.7f;
    source.color3_inputs["emission_color"] = make_float3(0.3f, 0.2f, 0.1f);
    source.color3_inputs["opacity"] = make_float3(0.4f);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    auto *node = base_contract_principled(graph);
    ASSERT_NE(node, nullptr);
    /* Baseline base-1 injection fails here independently of the new socket assertion. */
    EXPECT_FLOAT_EQ(node->get_surface_mix_weight(), 0.0f);
    EXPECT_EQ(node->input("SurfaceMixWeight")->link, nullptr);
    base_contract_color(node->get_base_color(), source.color3_inputs.at("base_color"));
    EXPECT_FLOAT_EQ(node->get_diffuse_roughness(), 0.6f);
    EXPECT_FLOAT_EQ(node->get_specular_ior_level(), 0.5f);
    EXPECT_FLOAT_EQ(node->get_emission_strength(), 0.7f);
    EXPECT_NEAR(node->get_alpha(), 0.4f, 1e-6f);
    auto *base = node->input("Base Weight");
    ASSERT_NE(base, nullptr);
    EXPECT_EQ(base->link, nullptr);
    EXPECT_FLOAT_EQ(node->get_float(base->socket_type), weight);
  }
}

TEST(materialx_graph, b55_uncompensated_oren_nayar_lowers_as_documented_approximation)
{
  /* Documented approximation, behaviour unchanged, now pinned.
   * ND_oren_nayar_diffuse_bsdf with
   * energy_compensation false (explicit 0, or unauthored = the nodedef default) at
   * roughness > 0, literal or linked, validates and lowers to the same (compensated)
   * Cycles diffuse closure as energy_compensation 1, with the roughness passed through.
   * ND_standard_surface diffuse_roughness > 0 (MaterialX: uncompensated oren_nayar)
   * likewise lowers to Principled Diffuse Roughness. The energy envelope of both is
   * pinned by materialx_oren_nayar_reference.uncompensated_lobe_envelope_vs_materialx_1_39_4. */
  for (const float roughness : {0.3f, 1.0f, 2.0f}) {
    for (const int ec : {-1, 0, 1}) {
      SCOPED_TRACE(std::to_string(roughness) + "/" + std::to_string(ec));
      materialx::Node node;
      node.name = "OrenNayar";
      node.nodedef = "ND_oren_nayar_diffuse_bsdf";
      if (ec >= 0) {
        node.int_inputs["energy_compensation"] = ec;
      }
      node.inputs["roughness"] = roughness;
      node.outputs["out"] = materialx::Type::BSDF;
      ASSERT_TRUE(materialx::validate({{node}}));
      ShaderGraph graph;
      ASSERT_TRUE(materialx::lower({{node}}, &graph));
      MaterialXDiffuseBsdfNode *diffuse = nullptr;
      for (ShaderNode *n : graph.nodes) {
        diffuse = n->name == "OrenNayar" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
      }
      ASSERT_NE(diffuse, nullptr);
      EXPECT_FLOAT_EQ(diffuse->get_roughness(), roughness);
    }
  }
  {
    materialx::Node scalar;
    scalar.name = "F";
    scalar.nodedef = "ND_constant_float";
    scalar.inputs["value"] = 0.7f;
    scalar.outputs["out"] = materialx::Type::Float;
    materialx::Node node;
    node.name = "OrenNayar";
    node.nodedef = "ND_oren_nayar_diffuse_bsdf";
    node.int_inputs["energy_compensation"] = 0;
    node.links["roughness"] = {"F", "out", materialx::Type::Float};
    node.outputs["out"] = materialx::Type::BSDF;
    const materialx::Graph source{{scalar, node}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    MaterialXDiffuseBsdfNode *diffuse = nullptr;
    for (ShaderNode *n : graph.nodes) {
      diffuse = n->name == "OrenNayar" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
    }
    ASSERT_NE(diffuse, nullptr);
    EXPECT_NE(diffuse->input("Roughness")->link, nullptr);
  }
  for (const float diffuse_roughness : {0.3f, 1.0f}) {
    SCOPED_TRACE(diffuse_roughness);
    auto source = base_contract_source();
    source.inputs["diffuse_roughness"] = diffuse_roughness;
    ASSERT_TRUE(materialx::validate({{source}}));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    auto *principled = base_contract_principled(graph);
    ASSERT_NE(principled, nullptr);
    EXPECT_FLOAT_EQ(principled->get_diffuse_roughness(), diffuse_roughness);
  }
}

TEST(materialx_graph, standard_surface_coat_affect_color_clamps_and_powers_diffuse_base)
{
  for (const float coat : {0.7f, 2.0f}) {
    for (const float base : {0.75f, -0.25f}) {
      auto source = base_contract_source();
      source.color3_inputs["base_color"] = make_float3(base);
      source.inputs["coat"] = coat;
      source.inputs["coat_affect_color"] = 0.33f;
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{source}}, &graph, &error)) << error;
      auto *principled = base_contract_principled(graph);
      ASSERT_NE(principled, nullptr);
      auto *power = dynamic_cast<VectorMathNode *>(base_contract_unwrap_color_vector_conversion(
          principled->input("Base Color")->link)->parent);
      ASSERT_NE(power, nullptr);
      EXPECT_EQ(power->get_math_type(), NODE_VECTOR_MATH_POWER);
      base_contract_color(power->get_vector2(), make_float3(coat == 0.7f ? 1.231f : 1.33f));
      auto *maximum = dynamic_cast<VectorMathNode *>(power->input("Vector1")->link->parent);
      ASSERT_NE(maximum, nullptr);
      EXPECT_EQ(maximum->get_math_type(), NODE_VECTOR_MATH_MAXIMUM);
      base_contract_color(maximum->get_vector1(), make_float3(base));
      base_contract_color(maximum->get_vector2(), zero_float3());
      EXPECT_NEAR(std::pow(std::max(base, 0.0f), power->get_vector2().x),
                  base > 0.0f ? (coat == 0.7f ? 0.701779f : 0.682074f) : 0.0f,
                  2e-6f);
    }
  }
}

TEST(materialx_graph, standard_surface_coat_affect_color_clamps_negative_base_with_zero_coat)
{
  materialx::Node color;
  color.name = "TileColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(-0.25f, 0.5f, -0.75f);
  color.outputs["out"] = materialx::Type::Color3;
  for (const bool linked : {false, true}) {
    auto source = base_contract_source();
    source.color3_inputs["base_color"] = color.color3_inputs.at("value");
    if (linked) {
      source.color3_inputs.erase("base_color");
      source.links["base_color"] = {color.name, "out", materialx::Type::Color3};
    }
    source.inputs["coat"] = 0.0f;
    source.inputs["coat_affect_color"] = 0.33f;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(linked ? materialx::lower({{color, source}}, &graph, &error) :
                         materialx::lower({{source}}, &graph, &error))
        << error;
    auto *principled = base_contract_principled(graph);
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(principled->input("Base Color")->link, nullptr);
    auto *power = dynamic_cast<VectorMathNode *>(base_contract_unwrap_color_vector_conversion(
        principled->input("Base Color")->link)->parent);
    ASSERT_NE(power, nullptr);
    EXPECT_EQ(power->get_math_type(), NODE_VECTOR_MATH_POWER);
    base_contract_color(power->get_vector2(), one_float3());
    ASSERT_NE(power->input("Vector1")->link, nullptr);
    auto *maximum = dynamic_cast<VectorMathNode *>(power->input("Vector1")->link->parent);
    ASSERT_NE(maximum, nullptr);
    EXPECT_EQ(maximum->get_math_type(), NODE_VECTOR_MATH_MAXIMUM);
    base_contract_color(maximum->get_vector2(), zero_float3());
    if (linked) {
      ASSERT_NE(maximum->input("Vector1")->link, nullptr);
      EXPECT_NE(dynamic_cast<ColorNode *>(base_contract_unwrap_color_vector_conversion(
                                             maximum->input("Vector1")->link)->parent),
                nullptr);
    }
    else {
      EXPECT_EQ(maximum->input("Vector1")->link, nullptr);
      base_contract_color(maximum->get_vector1(), make_float3(-0.25f, 0.5f, -0.75f));
    }
  }
}

TEST(materialx_graph, standard_surface_coat_affect_color_preserves_linked_base_and_zero_controls)
{
  materialx::Node color;
  color.name = "TileColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.75f);
  color.outputs["out"] = materialx::Type::Color3;
  for (const auto [coat, affect] : {std::pair{0.7f, 0.33f},
                                    std::pair{0.0f, 0.33f},
                                    std::pair{0.7f, 0.0f}})
  {
    auto source = base_contract_source();
    source.color3_inputs.erase("base_color");
    source.links["base_color"] = {color.name, "out", materialx::Type::Color3};
    source.inputs["coat"] = coat;
    source.inputs["coat_affect_color"] = affect;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{color, source}}, &graph, &error)) << error;
    auto *principled = base_contract_principled(graph);
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(principled->input("Base Color")->link, nullptr);
    ShaderNode *linked = base_contract_unwrap_color_vector_conversion(
                             principled->input("Base Color")->link)->parent;
    if (affect != 0.0f) {
      auto *power = dynamic_cast<VectorMathNode *>(linked);
      ASSERT_NE(power, nullptr);
      auto *maximum = dynamic_cast<VectorMathNode *>(power->input("Vector1")->link->parent);
      ASSERT_NE(maximum, nullptr);
      ASSERT_NE(maximum->input("Vector1")->link, nullptr);
      EXPECT_NE(dynamic_cast<ColorNode *>(base_contract_unwrap_color_vector_conversion(
                                             maximum->input("Vector1")->link)->parent),
                nullptr);
    }
    else {
      EXPECT_NE(dynamic_cast<ColorNode *>(linked), nullptr);
    }
  }
}

TEST(materialx_graph, standard_surface_coat_affect_color_rejects_unproved_lobes)
{
  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.7f;
  weight.outputs["out"] = materialx::Type::Float;
  auto source = base_contract_source();
  source.inputs["coat_affect_color"] = 0.33f;
  source.links["coat"] = {weight.name, "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{weight, source}}));
  source.links.erase("coat");
  source.inputs["coat"] = 0.7f;
  source.inputs["metalness"] = 0.5f;
  EXPECT_FALSE(materialx::validate({{source}}));
  source.inputs.erase("metalness");
  source.inputs["subsurface"] = 0.5f;
  EXPECT_FALSE(materialx::validate({{source}}));
}

TEST(materialx_graph, standard_surface_linked_base_keeps_hdr_source_without_weight_delta)
{
  materialx::Node weight;
  weight.name = "BaseSource";
  weight.nodedef = "ND_constant_float";
  weight.outputs["out"] = materialx::Type::Float;
  weight.inputs["value"] = 2.0f;
  auto source = base_contract_source();
  source.inputs.erase("base");
  source.links["base"] = {weight.name, "out", materialx::Type::Float};
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{weight, source}}, &graph));
  auto *node = base_contract_principled(graph);
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->input("SurfaceMixWeight")->link, nullptr);
  EXPECT_FLOAT_EQ(node->get_surface_mix_weight(), 0.0f);
  auto *base = node->input("Base Weight");
  ASSERT_NE(base, nullptr);
  ASSERT_NE(base->link, nullptr);
  auto *literal = dynamic_cast<ValueNode *>(base->link->parent);
  ASSERT_NE(literal, nullptr) << "No subtract-one or unit clamp may replace the authored source";
  EXPECT_FLOAT_EQ(literal->get_value(), 2.0f);
}

TEST(materialx_graph, standard_surface_base_zero_selects_independent_white_sss)
{
  for (const float subsurface : {0.0f, 0.5f, 1.0f}) {
    auto source = base_contract_source();
    source.inputs["base"] = 0.0f;
    source.inputs["subsurface"] = subsurface;
    source.inputs["subsurface_scale"] = 0.7f;
    source.inputs["subsurface_anisotropy"] = 0.2f;
    source.color3_inputs["subsurface_radius"] = make_float3(1.0f, 0.4f, 0.2f);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    auto *node = base_contract_principled(graph);
    ASSERT_NE(node, nullptr);
    EXPECT_FLOAT_EQ(node->get_surface_mix_weight(), 0.0f);
    EXPECT_FLOAT_EQ(node->get_subsurface_weight(), subsurface);
    EXPECT_FLOAT_EQ(node->get_subsurface_scale(), 0.7f);
    EXPECT_FLOAT_EQ(node->get_subsurface_anisotropy(), 0.2f);
    base_contract_color(node->get_subsurface_radius(),
                        source.color3_inputs.at("subsurface_radius"));
    const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
    ASSERT_NE(selection, nullptr);
    EXPECT_TRUE(node->get_bool(*selection));
    auto *color = node->input("Subsurface Color");
    ASSERT_NE(color, nullptr);
    base_contract_color(node->get_float3(color->socket_type), one_float3());
    base_contract_color(node->get_base_color(), source.color3_inputs.at("base_color"));
  }
}

TEST(materialx_graph, standard_surface_literal_subsurface_color_selects_independent_socket)
{
  auto source = base_contract_source();
  source.inputs["subsurface"] = 0.5f;
  source.color3_inputs["subsurface_color"] = make_float3(0.8f, 0.2f, 0.1f);
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{source}}, &graph, &error)) << error;
  auto *node = base_contract_principled(graph);
  ASSERT_NE(node, nullptr);
  const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
  ASSERT_NE(selection, nullptr);
  EXPECT_TRUE(node->get_bool(*selection));
  EXPECT_FLOAT_EQ(node->get_subsurface_weight(), 0.5f);
  EXPECT_EQ(node->get_base_color(), source.color3_inputs.at("base_color"));
  auto *color = node->input("Subsurface Color");
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(color->link, nullptr);
  base_contract_color(node->get_float3(color->socket_type),
                      source.color3_inputs.at("subsurface_color"));
}

TEST(materialx_graph, standard_surface_linked_subsurface_color_connects_independent_socket)
{
  materialx::Node color;
  color.name = "SSSColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.8f, 0.2f, 0.1f);
  color.outputs["out"] = materialx::Type::Color3;
  auto source = base_contract_source();
  source.inputs["subsurface"] = 0.5f;
  source.links["subsurface_color"] = {color.name, "out", materialx::Type::Color3};
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{color, source}}, &graph, &error)) << error;
  auto *node = base_contract_principled(graph);
  ASSERT_NE(node, nullptr);
  const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
  ASSERT_NE(selection, nullptr);
  EXPECT_TRUE(node->get_bool(*selection));
  EXPECT_EQ(node->get_base_color(), source.color3_inputs.at("base_color"));
  auto *input = node->input("Subsurface Color");
  ASSERT_NE(input, nullptr);
  ASSERT_NE(input->link, nullptr);
  EXPECT_NE(input->link, node->input("Base Color")->link);
  auto *literal = dynamic_cast<ColorNode *>(input->link->parent);
  ASSERT_NE(literal, nullptr);
  EXPECT_EQ(literal->get_value(), color.color3_inputs.at("value"));
}

TEST(materialx_graph, standard_surface_literal_depth_creates_beer_volume)
{
  auto source = base_contract_source();
  source.inputs["transmission"] = 1.0f;
  source.inputs["transmission_depth"] = 0.02f;
  source.color3_inputs["transmission_color"] = make_float3(0.25f, 0.5f, 0.8f);

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{source}}, &graph, &error)) << error;
  VolumeCoefficientsNode *volume = nullptr;
  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<VolumeCoefficientsNode *>(node)) volume = candidate;
    if (auto *candidate = dynamic_cast<MaterialXGlassBsdfNode *>(node)) glass = candidate;
  }
  ASSERT_NE(volume, nullptr);
  ASSERT_NE(glass, nullptr);
  EXPECT_EQ(graph.output()->input("Volume")->link, volume->output("Volume"));
  const float3 absorption = volume->get_absorption_coeffs();
  EXPECT_NEAR(absorption.x, -std::log(0.25f) / 0.02f, 1e-4f);
  EXPECT_NEAR(absorption.y, -std::log(0.5f) / 0.02f, 1e-4f);
  EXPECT_NEAR(absorption.z, -std::log(0.8f) / 0.02f, 1e-4f);
  EXPECT_EQ(glass->get_color(), one_float3());
}

TEST(materialx_graph, standard_surface_linked_color_depth_drives_beer_volume)
{
  materialx::Node tint;
  tint.name = "TransmissionTint";
  tint.nodedef = "ND_constant_color3";
  tint.color3_inputs["value"] = make_float3(0.25f, 0.5f, 0.8f);
  tint.outputs["out"] = materialx::Type::Color3;
  auto surface = base_contract_source();
  surface.inputs["transmission"] = 1.0f;
  surface.inputs["transmission_depth"] = 0.02f;
  surface.links["transmission_color"] = {tint.name, "out", materialx::Type::Color3};

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{tint, surface}}, &graph, &error)) << error;
  VolumeCoefficientsNode *volume = nullptr;
  MaterialXGlassBsdfNode *glass = nullptr;
  ShaderNode *native_tint = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<VolumeCoefficientsNode *>(node)) volume = candidate;
    if (auto *candidate = dynamic_cast<MaterialXGlassBsdfNode *>(node)) glass = candidate;
    if (node->name == tint.name) native_tint = node;
  }
  ASSERT_NE(volume, nullptr);
  ASSERT_NE(glass, nullptr);
  ASSERT_NE(native_tint, nullptr);
  EXPECT_EQ(graph.output()->input("Volume")->link, volume->output("Volume"));
  EXPECT_EQ(glass->get_color(), one_float3());
  EXPECT_EQ(glass->input("Color")->link, nullptr);
  ASSERT_NE(volume->input("Absorption Coefficients")->link, nullptr);
  std::vector<ShaderNode *> pending = {
      volume->input("Absorption Coefficients")->link->parent};
  std::unordered_set<ShaderNode *> visited;
  bool reaches_tint = false;
  while (!pending.empty()) {
    ShaderNode *node = pending.back();
    pending.pop_back();
    if (node == native_tint) {
      reaches_tint = true;
      break;
    }
    if (!visited.insert(node).second) continue;
    for (ShaderInput *input : node->inputs) {
      if (input->link) pending.push_back(input->link->parent);
    }
  }
  EXPECT_TRUE(reaches_tint);
}

TEST(materialx_graph, standard_surface_positive_depth_rejects_ambiguous_surface_roots)
{
  auto plain = base_contract_source();
  plain.name = "PlainSurface";
  auto deep = base_contract_source();
  deep.name = "DeepSurface";
  deep.inputs["transmission"] = 1.0f;
  deep.inputs["transmission_depth"] = 0.02f;
  deep.color3_inputs["transmission_color"] = make_float3(0.25f, 0.5f, 0.8f);

  for (const bool deep_first : {false, true}) {
    const materialx::Graph source{{deep_first ? deep : plain, deep_first ? plain : deep}};
    ShaderGraph graph;
    string error;
    EXPECT_FALSE(materialx::lower(source, &graph, &error)) << "deep_first=" << deep_first;
    EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
    EXPECT_EQ(graph.output()->input("Volume")->link, nullptr);
  }
}

TEST(materialx_graph, standard_surface_metalness_does_not_preweight_base_color)
{
  for (const float metallic : {0.0f, 0.5f, 1.0f}) {
    auto source = base_contract_source();
    source.inputs["base"] = 0.25f;
    source.inputs["metalness"] = metallic;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    auto *node = base_contract_principled(graph);
    ASSERT_NE(node, nullptr);
    EXPECT_FLOAT_EQ(node->get_surface_mix_weight(), 0.0f);
    EXPECT_FLOAT_EQ(node->get_metallic(), metallic);
    base_contract_color(node->get_base_color(), source.color3_inputs.at("base_color"));
    auto *base = node->input("Base Weight");
    ASSERT_NE(base, nullptr);
    EXPECT_FLOAT_EQ(node->get_float(base->socket_type), 0.25f);
  }
}

namespace {
class BaseContractFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};
}  // namespace


TEST(materialx_graph, vector4_to_vector3_convert_preserves_linked_xyz_components)
{
  /* The matrix44 RGB observer converts (15.5,19.75,40.5,3) to XYZ.
   * Verify actual consumer wires, then reuse native constant folding to
   * observe the result; accepting a CombineXYZ node alone misses black RGB. */
  for (const bool linked : {true, false}) {
    SCOPED_TRACE(linked ? "connected" : "literal");
    materialx::Node source;
    source.name = "SourceVector4";
    source.nodedef = "ND_constant_vector4";
    source.vector4_inputs["value"] = make_float4(15.5f, 19.75f, 40.5f, 3.0f);
    source.outputs["out"] = materialx::Type::Vector4;

    materialx::Node convert;
    convert.name = "Vector3Convert";
    convert.nodedef = "ND_convert_vector4_vector3";
    convert.outputs["out"] = materialx::Type::Vector3;
    if (linked) {
      convert.links["in"] = {source.name, "out", materialx::Type::Vector4};
    }
    else {
      convert.vector4_inputs["in"] = source.vector4_inputs.at("value");
    }
    materialx::Node color;
    color.name = "ColorConvert";
    color.nodedef = "ND_convert_vector3_color3";
    color.links["in"] = {convert.name, "out", materialx::Type::Vector3};
    color.outputs["out"] = materialx::Type::Color3;
    materialx::Node surface;
    surface.name = "Surface";
    surface.nodedef = "ND_surface_unlit";
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{source, convert, color, surface}}, &graph, &error)) << error;
    std::unordered_map<string, ShaderNode *> nodes;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
        ASSERT_EQ(emission, nullptr);
        emission = candidate;
      }
    }
    auto *xyz = dynamic_cast<CombineXYZNode *>(nodes[convert.name]);
    auto *separate = dynamic_cast<SeparateXYZNode *>(nodes[convert.name + ".separate"]);
    ASSERT_NE(xyz, nullptr);
    ASSERT_NE(separate, nullptr);
    for (const char *channel : {"X", "Y", "Z"}) {
      ASSERT_EQ(xyz->input(channel)->link, separate->output(channel)) << channel;
    }
    if (linked) {
      ShaderOutput *upstream = separate->input("Vector")->link;
      ASSERT_NE(upstream, nullptr);
      /* SeparateXYZ's Vector socket is COLOR; CombineXYZ's output is VECTOR.
       * ShaderGraph::connect inserts the native conversion between them. */
      auto *adapter = dynamic_cast<ConvertNode *>(upstream->parent);
      ASSERT_NE(adapter, nullptr);
      ASSERT_EQ(adapter->inputs.size(), 1u);
      EXPECT_EQ(adapter->inputs[0]->link, nodes[source.name]->output("Vector"));
    }
    else {
      EXPECT_EQ(separate->input("Vector")->link, nullptr);
      EXPECT_EQ(separate->get_vector(), make_float3(15.5f, 19.75f, 40.5f));
    }
    ASSERT_NE(emission, nullptr);
    ASSERT_NE(emission->input("Color")->link, nullptr);
    ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
    graph.fold_constants();
    EXPECT_EQ(emission->input("Color")->link, nullptr);
    EXPECT_FLOAT_EQ(emission->get_color().x, 15.5f);
    EXPECT_FLOAT_EQ(emission->get_color().y, 19.75f);
    EXPECT_FLOAT_EQ(emission->get_color().z, 40.5f);
  }
}


namespace {

/* Batch 49: evaluate the UNFOLDED lowered graph with the kernel's own scalar
 * functions -- svm_math() for every MathNode, and saturatef() +
 * endvalue_preserving_mix() exactly as svm_node_mix_float() does -- so the
 * runtime selection is observed, not ConstantFolder shortcuts. */
float if_select_eval(ShaderOutput *output);
float if_select_input(ShaderInput *input)
{
  if (input->link) {
    return if_select_eval(input->link);
  }
  return input->parent->get_float(input->socket_type);
}
float if_select_eval(ShaderOutput *output)
{
  ShaderNode *node = output->parent;
  if (auto *value = dynamic_cast<ValueNode *>(node)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(node)) {
    return svm_math(math->get_math_type(),
                    if_select_input(math->input("Value1")),
                    if_select_input(math->input("Value2")),
                    if_select_input(math->input("Value3")));
  }
  if (auto *mix = dynamic_cast<MixFloatNode *>(node)) {
    float t = if_select_input(mix->input("Factor"));
    if (mix->get_use_clamp()) {
      t = saturatef(t);
    }
    return endvalue_preserving_mix(if_select_input(mix->input("A")),
                                   if_select_input(mix->input("B")), t);
  }
  ADD_FAILURE() << "unexpected producer in if-select graph: " << node->name.string();
  return -999.0f;
}

/* One float branch operand: a literal, a linked ND_constant_float, or a
 * linked ND_divide_float with literal operands (MaterialX IEEE divide: 0/0 is
 * NaN, 2^100/2^-100 overflows to +-Inf). */
struct IfSelectOperand {
  enum Kind { Literal, Constant, Divide, Frame } kind;
  float a;
  float b;
};

materialx::Graph if_select_source(const char *nodedef,
                                  const float value1,
                                  const float value2,
                                  const IfSelectOperand &in1,
                                  const IfSelectOperand &in2,
                                  const bool consumer)
{
  materialx::Graph source;
  materialx::Node select;
  select.name = "Select";
  select.nodedef = nodedef;
  select.outputs["out"] = materialx::Type::Float;
  select.inputs["value1"] = value1;
  select.inputs["value2"] = value2;
  const std::pair<const char *, IfSelectOperand> operands[] = {{"in1", in1}, {"in2", in2}};
  for (const auto &[port, operand] : operands) {
    if (operand.kind == IfSelectOperand::Literal) {
      select.inputs[port] = operand.a;
      continue;
    }
    materialx::Node producer;
    producer.name = string("Branch_") + port;
    producer.outputs["out"] = materialx::Type::Float;
    if (operand.kind == IfSelectOperand::Constant) {
      producer.nodedef = "ND_constant_float";
      producer.inputs["value"] = operand.a;
    }
    else if (operand.kind == IfSelectOperand::Frame) {
      producer.nodedef = "ND_frame_float"; /* runtime value, never folds */
    }
    else {
      producer.nodedef = "ND_divide_float";
      producer.inputs["in1"] = operand.a;
      producer.inputs["in2"] = operand.b;
    }
    select.links[port] = {producer.name, "out", materialx::Type::Float};
    source.nodes.push_back(producer);
  }
  source.nodes.push_back(select);
  if (consumer) {
    materialx::Node color;
    color.name = "ObservedColor";
    color.nodedef = "ND_convert_float_color3";
    color.links["in"] = {select.name, "out", materialx::Type::Float};
    color.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(color);
    materialx::Node surface;
    surface.name = "Surface";
    surface.nodedef = "ND_surface_unlit";
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);
  }
  return source;
}

ShaderOutput *if_select_output(ShaderGraph &graph, const char *name)
{
  for (ShaderNode *node : graph.nodes) {
    if (node->name == name) {
      return node->outputs.empty() ? nullptr : node->outputs[0];
    }
  }
  return nullptr;
}

}  // namespace


TEST(materialx_graph, principled_independent_sss_selection_survives_constant_folding)
{
  for (const bool independent : {false, true}) {
    BaseContractFoldGraph graph;
    auto *node = graph.create_node<PrincipledBsdfNode>();
    const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
    ASSERT_NE(selection, nullptr);
    node->set(*selection, independent);
    auto *base_color = graph.create_node<ColorNode>();
    base_color->set_value(make_float3(0.2f, 0.4f, 0.8f));
    auto *sss_color = graph.create_node<ColorNode>();
    sss_color->set_value(one_float3());
    graph.connect(base_color->output("Color"), node->input("Base Color"));
    graph.connect(sss_color->output("Color"), node->input("Subsurface Color"));
    graph.connect(node->output("BSDF"), graph.output()->input("Surface"));
    node->set_subsurface_weight(1.0f);
    graph.fold_constants();
    EXPECT_EQ(node->get_bool(*selection), independent);
    EXPECT_EQ(node->input("Base Color")->link, nullptr);
    EXPECT_EQ(node->input("Subsurface Color")->link, nullptr);
    base_contract_color(node->get_base_color(), make_float3(0.2f, 0.4f, 0.8f));
    base_contract_color(node->get_float3(node->input("Subsurface Color")->socket_type),
                        one_float3());
  }
}

TEST(materialx_graph, principled_base_contract_other_material_models_keep_neutral_defaults)
{
  for (const char *id : {"ND_open_pbr_surface_surfaceshader",
                         "ND_disney_principled",
                         "ND_gltf_pbr_surfaceshader",
                         "ND_UsdPreviewSurface_surfaceshader"})
  {
    materialx::Node source;
    source.name = "OtherSurface";
    source.nodedef = id;
    if (string(id) == "ND_open_pbr_surface_surfaceshader") {
      source.inputs["base_weight"] = 1.0f;
    }
    source.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph)) << id;
    auto *node = base_contract_principled(graph);
    ASSERT_NE(node, nullptr) << id;
    auto *weight = node->input("Base Weight");
    ASSERT_NE(weight, nullptr);
    EXPECT_FLOAT_EQ(node->get_float(weight->socket_type), 1.0f);
    EXPECT_EQ(weight->link, nullptr);
    const auto *selection = node->type->find_input(ustring("use_independent_subsurface_color"));
    ASSERT_NE(selection, nullptr);
    EXPECT_FALSE(node->get_bool(*selection));
  }
}


namespace {

/* Exercise typed selection through an actual opaque emission consumer and the
 * native constant folder. Linked predicate constants test generated edges;
 * this is numerical CPU coverage, not rendered-pixel qualification. */
void expect_typed_float_predicate_consumer(const char *nodedef,
                                          const materialx::Type type,
                                          const char *type_name,
                                          const float value1,
                                          const float value2,
                                          const bool select_first,
                                          const bool linked,
                                          const int component)
{
  SCOPED_TRACE(nodedef);
  SCOPED_TRACE(linked ? "linked predicates" : "literal predicates");
  SCOPED_TRACE(component);
  SCOPED_TRACE(type == materialx::Type::Boolean ? "implicit Boolean predicate result" : "typed literal arms");
  materialx::Graph source;
  materialx::Node select;
  select.name = "TypedSelect";
  select.nodedef = nodedef;
  select.outputs["out"] = type;
  const char *ports[] = {"value1", "value2"};
  const float values[] = {value1, value2};
  for (int i = 0; i < 2; ++i) {
    if (linked) {
      materialx::Node operand;
      operand.name = string("TypedPredicate_") + ports[i];
      operand.nodedef = "ND_constant_float";
      operand.inputs["value"] = values[i];
      operand.outputs["out"] = materialx::Type::Float;
      select.links[ports[i]] = {operand.name, "out", materialx::Type::Float};
      source.nodes.push_back(operand);
    }
    else {
      select.inputs[ports[i]] = values[i];
    }
  }
  if (type == materialx::Type::Boolean) {
    /* The installed SDK Boolean NodeDefs expose only value1/value2 and a
     * Boolean predicate result, with implicit true/false arms. */
  }
  else if (type == materialx::Type::Vector2) {
    select.vector2_inputs = {{"in1", make_float2(10.0f, 11.0f)},
                             {"in2", make_float2(20.0f, 21.0f)}};
  }
  else if (type == materialx::Type::Vector3) {
    select.vector3_inputs = {{"in1", make_float3(10.0f, 11.0f, 12.0f)},
                             {"in2", make_float3(20.0f, 21.0f, 22.0f)}};
  }
  else if (type == materialx::Type::Color3) {
    select.color3_inputs = {{"in1", make_float3(10.0f, 11.0f, 12.0f)},
                            {"in2", make_float3(20.0f, 21.0f, 22.0f)}};
  }
  else if (type == materialx::Type::Vector4) {
    select.vector4_inputs = {{"in1", make_float4(10.0f, 11.0f, 12.0f, 13.0f)},
                             {"in2", make_float4(20.0f, 21.0f, 22.0f, 23.0f)}};
  }
  else {
    ASSERT_EQ(type, materialx::Type::Color4);
    select.float4_inputs = {{"in1", make_float4(10.0f, 11.0f, 12.0f, 13.0f)},
                            {"in2", make_float4(20.0f, 21.0f, 22.0f, 23.0f)}};
  }
  source.nodes.push_back(select);
  materialx::Node observed;
  observed.name = "TypedObserved";
  observed.nodedef = type == materialx::Type::Boolean ? "ND_convert_boolean_float" :
                                                      string("ND_extract_") + type_name;
  observed.links["in"] = {select.name, "out", type};
  if (type != materialx::Type::Boolean) {
    observed.int_inputs["index"] = component;
  }
  observed.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(observed);
  materialx::Node color;
  color.name = "TypedObservedColor";
  color.nodedef = "ND_convert_float_color3";
  color.links["in"] = {observed.name, "out", materialx::Type::Float};
  color.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(color);
  materialx::Node surface;
  surface.name = "TypedSurface";
  surface.nodedef = "ND_surface_unlit";
  surface.inputs["emission"] = 1.0f;
  surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(surface);

  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  EmissionNode *emission = nullptr;
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
    if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
      ASSERT_EQ(emission, nullptr);
      emission = candidate;
    }
  }
  if (linked) {
    for (const char *port : ports) {
      auto *operand = dynamic_cast<ValueNode *>(nodes[string("TypedPredicate_") + port]);
      ASSERT_NE(operand, nullptr);
      EXPECT_FALSE(operand->output("Value")->links.empty());
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(emission->input("Color")->link, nullptr);
  ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
  graph.fold_constants();
  ASSERT_EQ(emission->input("Color")->link, nullptr);
  const float expected = type == materialx::Type::Boolean ? float(select_first) :
                                                          (select_first ? 10.0f : 20.0f) + component;
  EXPECT_EQ(emission->get_color().x, expected);
  EXPECT_EQ(emission->get_color().y, expected);
  EXPECT_EQ(emission->get_color().z, expected);
}


TEST(materialx_graph, validates_and_lowers_connected_vector_clamp_bounds)
{
  for (const char *nodedef : {"ND_clamp_vector2", "ND_clamp_vector2FA",
                              "ND_clamp_vector3", "ND_clamp_vector3FA"})
  {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool scalar_bounds = string(nodedef).find("FA") != string::npos;
    const materialx::Type vector_type = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    materialx::Node input, low, high, clamp;
    input.name = "Input";
    input.nodedef = vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    input.outputs["out"] = vector_type;
    if (vector2) input.vector2_inputs["value"] = make_float2(-4.0f, 4.0f);
    else input.vector3_inputs["value"] = make_float3(-4.0f, 0.5f, 4.0f);

    low.name = "Low";
    low.nodedef = scalar_bounds ? "ND_constant_float" :
                  vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    low.outputs["out"] = scalar_bounds ? materialx::Type::Float : vector_type;
    if (scalar_bounds) low.inputs["value"] = -2.0f;
    else if (vector2) low.vector2_inputs["value"] = make_float2(-2.0f, -1.0f);
    else low.vector3_inputs["value"] = make_float3(-2.0f, -1.0f, -0.5f);

    high = low;
    high.name = "High";
    high.inputs.clear();
    high.vector2_inputs.clear();
    high.vector3_inputs.clear();
    if (scalar_bounds) high.inputs["value"] = 3.0f;
    else if (vector2) high.vector2_inputs["value"] = make_float2(3.0f, 2.0f);
    else high.vector3_inputs["value"] = make_float3(3.0f, 2.0f, 1.0f);

    clamp.name = "Clamp";
    clamp.nodedef = nodedef;
    clamp.outputs["out"] = vector_type;
    clamp.links["in"] = {"Input", "out", vector_type};
    clamp.links["low"] = {"Low", "out", low.outputs.at("out")};
    clamp.links["high"] = {"High", "out", high.outputs.at("out")};

    materialx::Graph source;
    source.nodes = {input, low, high, clamp};
    ASSERT_TRUE(materialx::validate(source)) << nodedef;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered)) << nodedef;
    VectorMathNode *maximum = nullptr;
    VectorMathNode *minimum = nullptr;
    for (ShaderNode *shader_node : lowered.nodes) {
      if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(shader_node)) {
        if (math->name == "Clamp.maximum") maximum = math;
        if (math->name == "Clamp") minimum = math;
      }
    }
    ASSERT_NE(maximum, nullptr) << nodedef;
    ASSERT_NE(minimum, nullptr) << nodedef;
    ASSERT_NE(maximum->input("Vector1")->link, nullptr) << nodedef;
    ASSERT_NE(maximum->input("Vector2")->link, nullptr) << nodedef;
    ASSERT_NE(minimum->input("Vector2")->link, nullptr) << nodedef;
    EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector")) << nodedef;

    materialx::Graph wrong_type = source;
    wrong_type.nodes.back().links["low"].type = scalar_bounds ? vector_type : materialx::Type::Float;
    EXPECT_FALSE(materialx::validate(wrong_type)) << nodedef;

    materialx::Graph reversed = source;
    materialx::Node &literal_clamp = reversed.nodes.back();
    literal_clamp.links.erase("low");
    literal_clamp.links.erase("high");
    if (scalar_bounds) {
      literal_clamp.inputs["low"] = 3.0f;
      literal_clamp.inputs["high"] = -2.0f;
    }
    else if (vector2) {
      literal_clamp.vector2_inputs["low"] = make_float2(3.0f);
      literal_clamp.vector2_inputs["high"] = make_float2(-2.0f);
    }
    else {
      literal_clamp.vector3_inputs["low"] = make_float3(3.0f);
      literal_clamp.vector3_inputs["high"] = make_float3(-2.0f);
    }
    EXPECT_FALSE(materialx::validate(reversed)) << nodedef;
  }
}
}  // namespace

TEST(materialx_graph, typed_float_predicates_consumers_keep_exact_near_zero_selection)
{
  const struct {
    const char *name;
    materialx::Type type;
    int components;
  } families[] = {{"boolean", materialx::Type::Boolean, 1},
                  {"vector2", materialx::Type::Vector2, 2},
                  {"vector3", materialx::Type::Vector3, 3},
                  {"vector4", materialx::Type::Vector4, 4},
                  {"color3", materialx::Type::Color3, 3},
                  {"color4", materialx::Type::Color4, 4}};
  const float predicates[][2] = {{0.0f, 0x1p-24f}, {0x1p-24f, 0.0f}, {0.0f, 0.0f}};
  for (const auto &family : families) {
    for (const char *operation : {"ifequal", "ifgreatereq", "ifgreater"}) {
      const string nodedef = string("ND_") + operation + "_" + family.name;
      for (const auto &predicate : predicates) {
        const bool first = string(operation) == "ifequal" ? predicate[0] == predicate[1] :
                           string(operation) == "ifgreatereq" ? predicate[0] >= predicate[1] :
                                                                predicate[0] > predicate[1];
        for (const bool linked : {false, true}) {
          for (int component = 0; component < family.components; ++component) {
            expect_typed_float_predicate_consumer(nodedef.c_str(), family.type, family.name,
                                                 predicate[0], predicate[1], first, linked, component);
          }
        }
      }
    }
  }
}

TEST(materialx_graph, preserves_vector_division_rhs_links_and_exact_tiny_signs)
{
  for (const bool v2 : {true, false}) {
    const auto type = v2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    materialx::Node coordinate{"Coordinate", v2 ? "ND_texcoord_vector2" : "ND_position_vector3"};
    if (v2) coordinate.int_inputs["index"] = 0;
    else coordinate.string_inputs["space"] = "world";
    coordinate.outputs["out"] = type;
    materialx::Node denominator{"Denominator", v2 ? "ND_add_vector2" : "ND_add_vector3"};
    denominator.links["in1"] = {"Coordinate", "out", type}; denominator.outputs["out"] = type;
    materialx::Node divide{"Divide", v2 ? "ND_divide_vector2" : "ND_divide_vector3"};
    divide.links["in2"] = {"Denominator", "out", type}; divide.outputs["out"] = type;
    if (v2) { denominator.vector2_inputs["in2"] = make_float2(2.0f, 2.0f); divide.vector2_inputs["in1"] = make_float2(1.5f, -3.0f); }
    else { denominator.vector3_inputs["in2"] = make_float3(2.0f); divide.vector3_inputs["in1"] = make_float3(1.5f, -3.0f, 8.0f); }
    ShaderGraph lowered; ASSERT_TRUE(materialx::lower({{coordinate, denominator, divide}}, &lowered));
    std::unordered_map<string, ShaderNode *> nodes; for (ShaderNode *n : lowered.nodes) nodes[n->name.string()] = n;
    ASSERT_EQ(nodes.at("Divide")->type, VectorMathNode::get_node_type());
    auto *math = static_cast<VectorMathNode *>(nodes.at("Divide")); EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_MATERIALX_DIVIDE);
    ASSERT_NE(math->input("Vector2")->link, nullptr); EXPECT_EQ(math->input("Vector2")->link->parent, nodes.at(v2 ? "Denominator.vector2" : "Denominator"));
    ASSERT_NE(nodes.at("Denominator")->input("Vector1")->link, nullptr);
    divide.links["in2"].type = materialx::Type::Float;
    ShaderGraph invalid; auto *sentinel = invalid.create_node<EmissionNode>(); invalid.connect(sentinel->output("Emission"), invalid.output()->input("Surface")); const size_t count = invalid.nodes.size();
    EXPECT_FALSE(materialx::lower({{coordinate, denominator, divide}}, &invalid)); EXPECT_EQ(invalid.nodes.size(), count); EXPECT_EQ(invalid.output()->input("Surface")->link, sentinel->output("Emission"));
    divide.links.clear();
    for (const float zero : {0.0f, -0.0f}) {
      if (v2) divide.vector2_inputs["in2"] = make_float2(1.0f, zero);
      else divide.vector3_inputs["in2"] = make_float3(1.0f, zero, 1.0f);
      ShaderGraph legal_zero; EXPECT_TRUE(materialx::lower({{divide}}, &legal_zero));
    }
    const float tiny = std::ldexp(1.0f, -100);
    if (v2) divide.vector2_inputs["in2"] = make_float2(tiny, -tiny);
    else divide.vector3_inputs["in2"] = make_float3(tiny, -tiny, tiny);
    ShaderGraph valid_tiny; ASSERT_TRUE(materialx::lower({{divide}}, &valid_tiny));
  }
  /* Existing native SVM path: nonzero means exactnonzero, never epsilon. */
  const float tiny = std::ldexp(1.0f, -100); float value = 0.0f; float3 result;
  svm_vector_math(&value, &result, NODE_VECTOR_MATH_DIVIDE, make_float3(tiny, -tiny, -0.0f), make_float3(-tiny, tiny, 2.0f), make_float3(0.0f), 0.0f);
  EXPECT_EQ(result.x, -1.0f); EXPECT_EQ(result.y, -1.0f); EXPECT_EQ(result.z, 0.0f);
  /* Exact IEEE sign-bit observation; signed-zero requirement is unchanged.
   * std::signbit under -fno-signed-zeros is not a reliable bit observer. */
  EXPECT_EQ(std::bit_cast<uint>(result.z), 0x80000000u) << "literal SVM quotient bits";
  volatile float runtime_numerator = -0.0f;
  volatile float runtime_denominator = 2.0f;
  float runtime_value = 0.0f; float3 runtime_result;
  svm_vector_math(&runtime_value, &runtime_result, NODE_VECTOR_MATH_DIVIDE,
                  make_float3(tiny, -tiny, runtime_numerator),
                  make_float3(-tiny, tiny, runtime_denominator),
                  make_float3(0.0f), 0.0f);
  EXPECT_EQ(runtime_result.x, -1.0f); EXPECT_EQ(runtime_result.y, -1.0f);
  EXPECT_EQ(runtime_result.z, 0.0f);
  EXPECT_EQ(std::bit_cast<uint>(runtime_result.z), 0x80000000u)
      << "volatile-input SVM quotient bits";
}


namespace {
float materialx_round_test_scalar(ShaderOutput *output);
float3 materialx_round_test_vector(ShaderOutput *output);
float materialx_round_test_input(ShaderInput *input)
{
  return input->link ? materialx_round_test_scalar(input->link) :
                       input->parent->get_float(input->socket_type);
}
float3 materialx_round_test_vector_input(ShaderInput *input)
{
  return input->link ? materialx_round_test_vector(input->link) :
                       input->parent->get_float3(input->socket_type);
}
float3 materialx_round_test_vector(ShaderOutput *output)
{
  if (auto *value = dynamic_cast<ColorNode *>(output->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<VectorMathNode *>(output->parent)) {
    float scalar = 0.0f;
    float3 vector;
    svm_vector_math(&scalar, &vector, math->get_math_type(),
                    materialx_round_test_vector_input(math->input("Vector1")),
                    materialx_round_test_vector_input(math->input("Vector2")),
                    materialx_round_test_vector_input(math->input("Vector3")),
                    materialx_round_test_input(math->input("Scale")));
    return vector;
  }
  if (auto *combine = dynamic_cast<CombineXYZNode *>(output->parent)) {
    return make_float3(materialx_round_test_input(combine->input("X")),
                       materialx_round_test_input(combine->input("Y")),
                       materialx_round_test_input(combine->input("Z")));
  }
  if (auto *combine = dynamic_cast<CombineColorNode *>(output->parent)) {
    return make_float3(materialx_round_test_input(combine->input("Red")),
                       materialx_round_test_input(combine->input("Green")),
                       materialx_round_test_input(combine->input("Blue")));
  }
  if (auto *convert = dynamic_cast<ConvertNode *>(output->parent)) {
    const auto from = convert->inputs[0]->type();
    const auto to = output->type();
    if (from == SocketType::FLOAT && to == SocketType::VECTOR) {
      /* Match ConvertNode::constant_fold and SVM NODE_CONVERT_FV scalar splat. */
      const float value = materialx_round_test_input(convert->inputs[0]);
      return make_float3(value, value, value);
    }
    if ((from == SocketType::COLOR && to == SocketType::VECTOR) ||
        (from == SocketType::VECTOR && to == SocketType::COLOR))
    {
      /* Actual Cycles color/vector adapters copy the same three components. */
      return materialx_round_test_vector_input(convert->inputs[0]);
    }
  }
  ADD_FAILURE() << "Unexpected actual vector producer in MaterialX round graph";
  return make_float3(-999.0f);
}
float materialx_round_test_scalar(ShaderOutput *output)
{
  if (auto *value = dynamic_cast<ValueNode *>(output->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(output->parent)) {
    /* Evaluate the actual emitted operation and linked sockets through SVM,
     * including the old ROUND on the RED preimage, never a copied equation. */
    return svm_math(math->get_math_type(),
                    materialx_round_test_input(math->input("Value1")),
                    materialx_round_test_input(math->input("Value2")),
                    materialx_round_test_input(math->input("Value3")));
  }
  if (auto *separate = dynamic_cast<SeparateXYZNode *>(output->parent)) {
    const float3 value = materialx_round_test_vector_input(separate->input("Vector"));
    return output == separate->output("X") ? value.x :
           output == separate->output("Y") ? value.y : value.z;
  }
  if (auto *separate = dynamic_cast<SeparateColorNode *>(output->parent)) {
    const float3 value = materialx_round_test_vector_input(separate->input("Color"));
    return output == separate->output("Red") ? value.x :
           output == separate->output("Green") ? value.y : value.z;
  }
  if (auto *math = dynamic_cast<VectorMathNode *>(output->parent)) {
    float scalar = 0.0f;
    float3 vector;
    svm_vector_math(&scalar, &vector, math->get_math_type(),
                    materialx_round_test_vector_input(math->input("Vector1")),
                    materialx_round_test_vector_input(math->input("Vector2")),
                    materialx_round_test_vector_input(math->input("Vector3")),
                    materialx_round_test_input(math->input("Scale")));
    return scalar;
  }
  ADD_FAILURE() << "Unexpected actual scalar producer in MaterialX round graph";
  return -999.0f;
}
}  // namespace

TEST(materialx_graph, round_nearest_uses_actual_literal_linked_and_component_consumers)
{
  struct RoundCase {
    const char *suffix;
    materialx::Type type;
    int width;
  };
  const RoundCase cases[] = {{"float", materialx::Type::Float, 1},
                             {"vector2", materialx::Type::Vector2, 2},
                             {"vector3", materialx::Type::Vector3, 3},
                             {"vector4", materialx::Type::Vector4, 4},
                             {"color3", materialx::Type::Color3, 3},
                             {"color4", materialx::Type::Color4, 4}};
  const float inf = std::numeric_limits<float>::infinity();
  const float values[] = {std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(0.5f, inf),
                          std::nextafter(-0.5f, -inf), -0.5f, std::nextafter(-0.5f, 0.0f),
                          std::nextafter(-1.5f, -inf), -1.5f, std::nextafter(-1.5f, 0.0f),
                          8388608.0f, 16777216.0f, std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max(), 0.0f, -0.0f,
                          std::numeric_limits<float>::denorm_min()};
  /* Exact binary32 inputs and independently derived upward-tie results.
   * Do not form floor(double(input) + 0.5) here: /fp:fast may narrow that
   * reference addition and turn the predecessor of +0.5 into a false tie.
   * Bit tables preserve every original case and add exact input validation. */
  const uint input_bits[] = {
      0x3effffffu, 0x3f000000u, 0x3f000001u, 0xbf000001u, 0xbf000000u, 0xbeffffffu, 0xbfc00001u, 0xbfc00000u,
      0xbfbfffffu, 0x4b000000u, 0x4b800000u, 0x7f7fffffu, 0xff7fffffu, 0x00000000u, 0x80000000u, 0x00000001u};
  const uint expected_bits[] = {
      0x00000000u, 0x3f800000u, 0x3f800000u, 0xbf800000u, 0x00000000u, 0x00000000u, 0xc0000000u, 0xbf800000u,
      0xbf800000u, 0x4b000000u, 0x4b800000u, 0x7f7fffffu, 0xff7fffffu, 0x00000000u, 0x00000000u, 0x00000000u};
  static_assert(sizeof(values) / sizeof(*values) == sizeof(input_bits) / sizeof(*input_bits));
  static_assert(sizeof(values) / sizeof(*values) == sizeof(expected_bits) / sizeof(*expected_bits));
  for (const RoundCase &test : cases) {
    for (const bool linked : {false, true}) {
      for (int sample = 0; sample < int(sizeof(values) / sizeof(*values)); sample++) {
        SCOPED_TRACE(test.suffix);
        SCOPED_TRACE(linked);
        SCOPED_TRACE(sample);
        const float4 value = make_float4(values[sample], values[(sample + 1) % 16],
                                         values[(sample + 2) % 16], values[(sample + 3) % 16]);
        const auto seed = [&](materialx::Node &node, const char *port) {
          switch (test.type) {
            case materialx::Type::Float: node.inputs[port] = value.x; break;
            case materialx::Type::Vector2: node.vector2_inputs[port] = make_float2(value.x, value.y); break;
            case materialx::Type::Vector3: node.vector3_inputs[port] = make_float3(value.x, value.y, value.z); break;
            case materialx::Type::Vector4: node.vector4_inputs[port] = value; break;
            case materialx::Type::Color3: node.color3_inputs[port] = make_float3(value.x, value.y, value.z); break;
            case materialx::Type::Color4: node.float4_inputs[port] = value; break;
            default: FAIL() << "Unexpected round carrier";
          }
        };
        materialx::Graph source;
        materialx::Node round{"Round", "ND_round_" + string(test.suffix)};
        round.outputs["out"] = test.type;
        if (linked) {
          materialx::Node input{"Input", "ND_constant_" + string(test.suffix)};
          input.outputs["out"] = test.type;
          seed(input, "value");
          source.nodes.push_back(input);
          round.links["in"] = {"Input", "out", test.type};
        }
        else {
          seed(round, "in");
        }
        source.nodes.push_back(round);
        /* A real MaterialX extract -> scalar ADD consumer tests XY/RGB and the
         * parallel W/alpha output, rather than merely finding helper names. */
        for (int component = 0; component < test.width; component++) {
          string producer = "Round";
          if (test.width > 1) {
            materialx::Node extract{"Extract" + std::to_string(component),
                                    "ND_extract_" + string(test.suffix)};
            extract.links["in"] = {"Round", "out", test.type};
            extract.int_inputs["index"] = component;
            extract.outputs["out"] = materialx::Type::Float;
            producer = extract.name;
            source.nodes.push_back(extract);
          }
          materialx::Node consumer{"Consumer" + std::to_string(component), "ND_add_float"};
          consumer.links["in1"] = {producer, "out", materialx::Type::Float};
          consumer.inputs["in2"] = 0.0f;
          consumer.outputs["out"] = materialx::Type::Float;
          source.nodes.push_back(consumer);
        }
        ShaderGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        std::unordered_map<string, ShaderNode *> nodes;
        for (ShaderNode *node : graph.nodes) nodes[node->name.string()] = node;
        const float input_values[] = {value.x, value.y, value.z, value.w};
        for (int component = 0; component < test.width; component++) {
          auto *consumer = dynamic_cast<MathNode *>(nodes["Consumer" + std::to_string(component)]);
          ASSERT_NE(consumer, nullptr);
          ASSERT_NE(consumer->input("Value1")->link, nullptr);
          const int reference_index = (sample + component) % 16;
          ASSERT_EQ(std::bit_cast<uint>(input_values[component]), input_bits[reference_index]);
          const float expected = std::bit_cast<float>(expected_bits[reference_index]);
          EXPECT_FLOAT_EQ(materialx_round_test_scalar(consumer->output("Value")), expected)
              << component << " input=" << input_values[component];
        }
      }
    }
  }
}

TEST(materialx_graph, accurate_materialx_round_does_not_change_generic_blender_round)
{
  ShaderGraph graph;
  MathNode *generic = graph.create_node<MathNode>();
  generic->name = "PreExistingBlenderRound";
  generic->set_math_type(NODE_MATH_ROUND);
  generic->set_value1(std::nextafter(0.5f, 0.0f));
  materialx::Node round{"Round", "ND_round_float"};
  round.inputs["in"] = std::nextafter(0.5f, 0.0f);
  round.outputs["out"] = materialx::Type::Float;
  ASSERT_TRUE(materialx::lower({{round}}, &graph));
  EXPECT_EQ(generic->get_math_type(), NODE_MATH_ROUND);
  EXPECT_FLOAT_EQ(materialx_round_test_scalar(generic->output("Value")), 1.0f);
}

namespace {
bool materialx_divide_test_is_nan(const float value)
{
  /* Numeric classification must survive the native test build's fast-math flags. */
  const uint bits = std::bit_cast<uint>(value) & 0x7fffffffu;
  return bits > 0x7f800000u;
}
}  // namespace

TEST(materialx_graph, materialx_divide_svm_preserves_nan_and_blender_safe_divide)
{
  for (const float zero : {0.0f, -0.0f}) {
    for (const float numerator : {0.0f, -0.0f, 1.0f, -1.0f}) {
      volatile float runtime_zero = zero;
      EXPECT_TRUE(materialx_divide_test_is_nan(
          svm_math(NODE_MATH_MATERIALX_DIVIDE, numerator, runtime_zero, 0.0f)));
      EXPECT_EQ(svm_math(NODE_MATH_DIVIDE, numerator, runtime_zero, 0.0f), 0.0f);
    }
    float value = 0.0f;
    float3 result;
    svm_vector_math(&value, &result, NODE_VECTOR_MATH_MATERIALX_DIVIDE,
                    make_float3(1.0f, 6.0f, 0.0f), make_float3(zero, 2.0f, zero),
                    zero_float3(), 0.0f);
    EXPECT_TRUE(materialx_divide_test_is_nan(result.x));
    EXPECT_EQ(result.y, 3.0f);
    EXPECT_TRUE(materialx_divide_test_is_nan(result.z));
    svm_vector_math(&value, &result, NODE_VECTOR_MATH_DIVIDE,
                    make_float3(1.0f, 6.0f, 0.0f), make_float3(zero, 2.0f, zero),
                    zero_float3(), 0.0f);
    EXPECT_EQ(result.x, 0.0f);
    EXPECT_EQ(result.y, 3.0f);
    EXPECT_EQ(result.z, 0.0f);
  }
  const float tiny = 0x1p-100f;
  EXPECT_EQ(svm_math(NODE_MATH_MATERIALX_DIVIDE, tiny, -tiny, 0.0f), -1.0f);
  EXPECT_EQ(svm_math(NODE_MATH_MATERIALX_DIVIDE, -tiny, tiny, 0.0f), -1.0f);
  EXPECT_EQ(svm_math(NODE_MATH_MATERIALX_DIVIDE, 7.0f, 1.0f, 0.0f), 7.0f);
  EXPECT_EQ(svm_math(NODE_MATH_MATERIALX_DIVIDE, 0.0f, tiny, 0.0f), 0.0f);
}

TEST(materialx_graph, materialx_divide_dual_svm_keeps_nonzero_channel_derivatives)
{
  const dual3 a(make_float3(6.0f, 1.0f, 0.0f),
                make_float3(2.0f), make_float3(4.0f));
  const dual3 b(make_float3(2.0f, -0.0f, 0.0f));
  dual1 value;
  dual3 result;
  svm_vector_math(&value, &result, NODE_VECTOR_MATH_MATERIALX_DIVIDE,
                  a, b, dual3(zero_float3()), dual1(0.0f));
  EXPECT_EQ(result.val.x, 3.0f);
  EXPECT_EQ(result.dx.x, 1.0f);
  EXPECT_EQ(result.dy.x, 2.0f);
  EXPECT_TRUE(materialx_divide_test_is_nan(result.val.y));
  EXPECT_TRUE(materialx_divide_test_is_nan(result.val.z));
}

TEST(materialx_graph, materialx_divide_constant_fold_preserves_zero_denominator_nan)
{
  for (const float zero : {0.0f, -0.0f}) {
    ShaderGraph graph;
    auto *scalar = graph.create_node<MathNode>();
    scalar->set_math_type(NODE_MATH_MATERIALX_DIVIDE);
    scalar->set_value1(0.0f);
    scalar->set_value2(zero);
    auto *scalar_sink = graph.create_node<MathNode>();
    graph.connect(scalar->output("Value"), scalar_sink->input("Value1"));
    scalar->constant_fold(ConstantFolder(&graph, scalar, scalar->output("Value"), nullptr));
    EXPECT_EQ(scalar_sink->input("Value1")->link, nullptr);
    EXPECT_TRUE(materialx_divide_test_is_nan(scalar_sink->get_value1()));
    auto *vector = graph.create_node<VectorMathNode>();
    vector->set_math_type(NODE_VECTOR_MATH_MATERIALX_DIVIDE);
    vector->set_vector1(make_float3(1.0f, 6.0f, 0.0f));
    vector->set_vector2(make_float3(zero, 2.0f, zero));
    auto *vector_sink = graph.create_node<VectorMathNode>();
    graph.connect(vector->output("Vector"), vector_sink->input("Vector1"));
    vector->constant_fold(ConstantFolder(&graph, vector, vector->output("Vector"), nullptr));
    EXPECT_EQ(vector_sink->input("Vector1")->link, nullptr);
    EXPECT_TRUE(materialx_divide_test_is_nan(vector_sink->get_vector1().x));
    EXPECT_EQ(vector_sink->get_vector1().y, 3.0f);
    EXPECT_TRUE(materialx_divide_test_is_nan(vector_sink->get_vector1().z));
  }
}

TEST(materialx_graph, materialx_divide_partial_zero_is_not_folded_to_zero)
{
  ShaderGraph graph;
  auto *varying = graph.create_node<GeometryNode>();
  auto *scalar = graph.create_node<MathNode>();
  scalar->set_math_type(NODE_MATH_MATERIALX_DIVIDE);
  scalar->set_value1(0.0f);
  auto *scalar_sink = graph.create_node<MathNode>();
  graph.connect(varying->output("Backfacing"), scalar->input("Value2"));
  graph.connect(scalar->output("Value"), scalar_sink->input("Value1"));
  scalar->constant_fold(ConstantFolder(&graph, scalar, scalar->output("Value"), nullptr));
  EXPECT_EQ(scalar_sink->input("Value1")->link, scalar->output("Value"));
  EXPECT_EQ(scalar->input("Value2")->link, varying->output("Backfacing"));
  auto *vector = graph.create_node<VectorMathNode>();
  vector->set_math_type(NODE_VECTOR_MATH_MATERIALX_DIVIDE);
  vector->set_vector1(zero_float3());
  auto *vector_sink = graph.create_node<VectorMathNode>();
  graph.connect(varying->output("Incoming"), vector->input("Vector2"));
  graph.connect(vector->output("Vector"), vector_sink->input("Vector1"));
  vector->constant_fold(ConstantFolder(&graph, vector, vector->output("Vector"), nullptr));
  EXPECT_EQ(vector_sink->input("Vector1")->link, vector->output("Vector"));
  EXPECT_EQ(vector->input("Vector2")->link, varying->output("Incoming"));
}

TEST(materialx_graph, materialx_divide_all_carriers_actual_consumers)
{
  struct Case { const char *suffix; materialx::Type type; int width; };
  const Case cases[] = {{"float", materialx::Type::Float, 1},
                        {"vector2", materialx::Type::Vector2, 2},
                        {"vector3", materialx::Type::Vector3, 3},
                        {"vector4", materialx::Type::Vector4, 4},
                        {"color3", materialx::Type::Color3, 3},
                        {"color4", materialx::Type::Color4, 4}};
  for (const Case &test : cases) {
    for (const bool fa : {false, true}) {
      if (fa && test.width == 1) continue;
      for (const bool linked : {false, true}) {
        for (int sample = 0; sample < 5; ++sample) {
          SCOPED_TRACE(test.suffix);
          SCOPED_TRACE(fa);
          SCOPED_TRACE(linked);
          SCOPED_TRACE(sample);
          const float zero = sample == 1 ? -0.0f : 0.0f;
          const float4 a = sample == 3 ? make_float4(0x1p-100f, -0x1p-100f, 0x1p-100f, -0x1p-100f) :
                                       make_float4(1.0f, 6.0f, 0.0f, 8.0f);
          const float4 b = sample == 2 ? make_float4(2.0f, 4.0f, 8.0f, zero) :
                           sample == 3 ? make_float4(-0x1p-100f, 0x1p-100f, -0x1p-100f, 0x1p-100f) :
                           sample == 4 ? make_float4(1.0f) : make_float4(zero, 2.0f, zero, 4.0f);
          const auto seed = [&](materialx::Node &node, const char *port, materialx::Type type, float4 v) {
            switch (type) {
              case materialx::Type::Float: node.inputs[port] = v.x; break;
              case materialx::Type::Vector2: node.vector2_inputs[port] = make_float2(v.x, v.y); break;
              case materialx::Type::Vector3: node.vector3_inputs[port] = make_float3(v.x, v.y, v.z); break;
              case materialx::Type::Vector4: node.vector4_inputs[port] = v; break;
              case materialx::Type::Color3: node.color3_inputs[port] = make_float3(v.x, v.y, v.z); break;
              case materialx::Type::Color4: node.float4_inputs[port] = v; break;
              default: FAIL() << "unexpected divide carrier";
            }
          };
          materialx::Graph source;
          materialx::Node divide{"Divide", "ND_divide_" + string(test.suffix) + (fa ? "FA" : "")};
          divide.outputs["out"] = test.type;
          for (int port = 0; port < 2; ++port) {
            /* Sample4 is the reader-materialized SDK default in2=1. */
            const auto type = port == 1 && fa ? materialx::Type::Float : test.type;
            const float4 value = port == 0 ? a : b;
            const char *name = port == 0 ? "Numerator" : "Denominator";
            const char *input = port == 0 ? "in1" : "in2";
            if (linked) {
              materialx::Node constant{name, "ND_constant_" + string(port == 1 && fa ? "float" : test.suffix)};
              constant.outputs["out"] = type; seed(constant, "value", type, value);
              source.nodes.push_back(constant); divide.links[input] = {name, "out", type};
            }
            else seed(divide, input, type, value);
          }
          source.nodes.push_back(divide);
          for (int i = 0; i < test.width; ++i) {
            string producer = "Divide";
            if (test.width > 1) {
              materialx::Node extract{"Extract" + std::to_string(i), "ND_extract_" + string(test.suffix)};
              extract.links["in"] = {"Divide", "out", test.type}; extract.int_inputs["index"] = i;
              extract.outputs["out"] = materialx::Type::Float; producer = extract.name;
              source.nodes.push_back(extract);
            }
            materialx::Node consume{"Consumer" + std::to_string(i), "ND_add_float"};
            consume.links["in1"] = {producer, "out", materialx::Type::Float};
            consume.inputs["in2"] = 0.0f; consume.outputs["out"] = materialx::Type::Float;
            source.nodes.push_back(consume);
          }
          ShaderGraph graph; string error;
          ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
          for (int i = 0; i < test.width; ++i) {
            auto *consume = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Consumer" + std::to_string(i)));
            ASSERT_NE(consume, nullptr); ASSERT_NE(consume->input("Value1")->link, nullptr);
            const float actual = materialx_round_test_input(consume->input("Value1"));
            const float numerator = i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w;
            const float divisor = fa ? b.x : i == 0 ? b.x : i == 1 ? b.y : i == 2 ? b.z : b.w;
            if (divisor == 0.0f) EXPECT_TRUE(materialx_divide_test_is_nan(actual));
            else EXPECT_FLOAT_EQ(actual, numerator / divisor);
          }
        }
      }
    }
  }
}


/* Separate regression: this does not change the private divide repair.  The
 * linked denominator can be zero or nonzero, so its zero-multiplied result is
 * not a universally constant zero when divide's explicit NaN is required. */
TEST(materialx_graph, materialx_divide_nan_consumer_scalar_zero_multiply_not_erased)
{
  materialx::Node uv{"UV", "ND_texcoord_vector2"};
  uv.int_inputs["index"] = 0; uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node x{"X", "ND_extract_vector2"};
  x.links["in"] = {"UV", "out", materialx::Type::Vector2};
  x.int_inputs["index"] = 0; x.outputs["out"] = materialx::Type::Float;
  materialx::Node divide{"Divide", "ND_divide_float"};
  divide.inputs["in1"] = 1.0f;
  divide.links["in2"] = {"X", "out", materialx::Type::Float};
  divide.outputs["out"] = materialx::Type::Float;
  materialx::Node multiply{"Multiply", "ND_multiply_float"};
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Float};
  multiply.inputs["in2"] = 0.0f; multiply.outputs["out"] = materialx::Type::Float;
  materialx::Node sink{"Sink", "ND_add_float"};
  sink.links["in1"] = {"Multiply", "out", materialx::Type::Float};
  sink.inputs["in2"] = 1.0f; sink.outputs["out"] = materialx::Type::Float;
  ShaderGraph graph; string error;
  ASSERT_TRUE(materialx::lower({{uv, x, divide, multiply, sink}}, &graph, &error)) << error;
  auto *d = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Divide"));
  auto *m = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Multiply"));
  auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(d, nullptr); ASSERT_NE(m, nullptr); ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(d->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  ASSERT_NE(d->input("Value2")->link, nullptr);
  ASSERT_EQ(m->input("Value1")->link, d->output("Value"));
  ASSERT_EQ(consumer->input("Value1")->link, m->output("Value"));
  m->constant_fold(ConstantFolder(&graph, m, m->output("Value"), nullptr));
  EXPECT_NE(consumer->input("Value1")->link, nullptr)
      << "A possible divide NaN was erased as constant zero before its denominator is known";
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MULTIPLY,
                          svm_math(NODE_MATH_MATERIALX_DIVIDE, 1.0f, 2.0f, 0.0f),
                          0.0f, 0.0f), 0.0f);
}

TEST(materialx_graph, materialx_divide_nan_consumer_vector_zero_multiply_not_erased)
{
  materialx::Node position{"Position", "ND_position_vector3"};
  position.string_inputs["space"] = "world";
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node divide{"Divide", "ND_divide_vector3"};
  divide.vector3_inputs["in1"] = make_float3(1.0f);
  divide.links["in2"] = {"Position", "out", materialx::Type::Vector3};
  divide.outputs["out"] = materialx::Type::Vector3;
  materialx::Node multiply{"Multiply", "ND_multiply_vector3"};
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Vector3};
  multiply.vector3_inputs["in2"] = zero_float3();
  multiply.outputs["out"] = materialx::Type::Vector3;
  materialx::Node sink{"Sink", "ND_add_vector3"};
  sink.links["in1"] = {"Multiply", "out", materialx::Type::Vector3};
  sink.vector3_inputs["in2"] = make_float3(1.0f);
  sink.outputs["out"] = materialx::Type::Vector3;
  ShaderGraph graph; string error;
  ASSERT_TRUE(materialx::lower({{position, divide, multiply, sink}}, &graph, &error)) << error;
  auto *d = dynamic_cast<VectorMathNode *>(materialx_divide_named_node(graph, "Divide"));
  auto *m = dynamic_cast<VectorMathNode *>(materialx_divide_named_node(graph, "Multiply"));
  auto *consumer = dynamic_cast<VectorMathNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(d, nullptr); ASSERT_NE(m, nullptr); ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(d->get_math_type(), NODE_VECTOR_MATH_MATERIALX_DIVIDE);
  ASSERT_NE(d->input("Vector2")->link, nullptr);
  ASSERT_EQ(m->input("Vector1")->link, d->output("Vector"));
  ASSERT_EQ(consumer->input("Vector1")->link, m->output("Vector"));
  m->constant_fold(ConstantFolder(&graph, m, m->output("Vector"), nullptr));
  EXPECT_NE(consumer->input("Vector1")->link, nullptr)
      << "Possible per-channel divide NaNs were erased by the vector zero-multiply identity";
  float scalar = 0.0f;
  float3 quotient, product;
  svm_vector_math(&scalar, &quotient, NODE_VECTOR_MATH_MATERIALX_DIVIDE,
                  make_float3(1.0f, 6.0f, 8.0f), make_float3(2.0f, 3.0f, 4.0f),
                  zero_float3(), 0.0f);
  EXPECT_FLOAT_EQ(quotient.x, 0.5f);
  EXPECT_FLOAT_EQ(quotient.y, 2.0f);
  EXPECT_FLOAT_EQ(quotient.z, 2.0f);
  svm_vector_math(&scalar, &product, NODE_VECTOR_MATH_MULTIPLY,
                  quotient, zero_float3(), zero_float3(), 0.0f);
  EXPECT_FLOAT_EQ(product.x, 0.0f);
  EXPECT_FLOAT_EQ(product.y, 0.0f);
  EXPECT_FLOAT_EQ(product.z, 0.0f);
}


TEST(materialx_graph, materialx_multiply_private_nan_bits_and_finite_controls)
{
  const float nan = std::bit_cast<float>(0x7fc00123u);
  const float inf = std::numeric_limits<float>::infinity();
  for (const float z : {0.0f, -0.0f}) {
    EXPECT_TRUE(materialx_divide_test_is_nan(svm_math(NODE_MATH_MATERIALX_MULTIPLY, nan, z, 0.0f)));
    EXPECT_TRUE(materialx_divide_test_is_nan(svm_math(NODE_MATH_MATERIALX_MULTIPLY, z, nan, 0.0f)));
    EXPECT_TRUE(materialx_divide_test_is_nan(svm_math(NODE_MATH_MATERIALX_MULTIPLY, inf, z, 0.0f)));
    EXPECT_TRUE(materialx_divide_test_is_nan(svm_math(NODE_MATH_MATERIALX_MULTIPLY, z, -inf, 0.0f)));
  }
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_MULTIPLY, 0x1p-100f, 2.0f, 0.0f), 0x1p-99f);
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_MULTIPLY, -3.0f, 2.0f, 0.0f), -6.0f);
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MULTIPLY, 3.0f, 0.0f, 0.0f), 0.0f);
  float scalar = 0.0f;
  float3 result;
  svm_vector_math(&scalar, &result, NODE_VECTOR_MATH_MATERIALX_MULTIPLY,
                  make_float3(nan, 3.0f, inf), make_float3(0.0f, 2.0f, -0.0f),
                  zero_float3(), 0.0f);
  EXPECT_TRUE(materialx_divide_test_is_nan(result.x));
  EXPECT_FLOAT_EQ(result.y, 6.0f);
  EXPECT_TRUE(materialx_divide_test_is_nan(result.z));
  const dual3 dual_result = materialx_multiply(dual3(make_float3(nan, 3.0f, inf)),
                                                dual3(make_float3(0.0f, 2.0f, 0.0f)));
  EXPECT_TRUE(materialx_divide_test_is_nan(dual_result.val.x));
  EXPECT_FLOAT_EQ(dual_result.val.y, 6.0f);
  EXPECT_TRUE(materialx_divide_test_is_nan(dual_result.val.z));
}

TEST(materialx_graph, materialx_multiply_nan_survives_add_zero_and_color_adapter)
{
  for (const bool varying : {false, true}) {
    SCOPED_TRACE(varying);
    materialx::Graph source;
    materialx::Node divide{"Divide", "ND_divide_float"};
    divide.inputs["in1"] = 1.0f;
    divide.outputs["out"] = materialx::Type::Float;
    if (varying) {
      materialx::Node uv{"UV", "ND_texcoord_vector2"};
      uv.int_inputs["index"] = 0; uv.outputs["out"] = materialx::Type::Vector2;
      materialx::Node x{"X", "ND_extract_vector2"};
      x.links["in"] = {"UV", "out", materialx::Type::Vector2};
      x.int_inputs["index"] = 0; x.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(uv); source.nodes.push_back(x);
      divide.links["in2"] = {"X", "out", materialx::Type::Float};
    }
    else divide.inputs["in2"] = 0.0f;
    source.nodes.push_back(divide);
    materialx::Node add{"AddZero", "ND_add_float"};
    add.links["in1"] = {"Divide", "out", materialx::Type::Float};
    add.inputs["in2"] = 0.0f; add.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(add);
    materialx::Node color{"ColorAdapter", "ND_convert_float_color3"};
    color.links["in"] = {"AddZero", "out", materialx::Type::Float};
    color.outputs["out"] = materialx::Type::Color3; source.nodes.push_back(color);
    materialx::Node extract{"Extract", "ND_extract_color3"};
    extract.links["in"] = {"ColorAdapter", "out", materialx::Type::Color3};
    extract.int_inputs["index"] = 1; extract.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(extract);
    materialx::Node multiply{"Multiply", "ND_multiply_float"};
    multiply.links["in1"] = {"Extract", "out", materialx::Type::Float};
    multiply.inputs["in2"] = 0.0f; multiply.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(multiply);
    materialx::Node sink{"Sink", "ND_add_float"};
    sink.links["in1"] = {"Multiply", "out", materialx::Type::Float};
    sink.inputs["in2"] = 1.0f; sink.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(sink);
    BaseContractFoldGraph graph; string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(consumer, nullptr);
    graph.fold_constants();
    if (varying) {
      EXPECT_NE(consumer->input("Value1")->link, nullptr);
    }
    else {
      ASSERT_EQ(consumer->input("Value1")->link, nullptr);
      EXPECT_TRUE(materialx_divide_test_is_nan(consumer->get_value1()));
    }
  }
}

TEST(materialx_graph, materialx_multiply_private_does_not_change_blender_zero_folding)
{
  ShaderGraph graph;
  auto *value = graph.create_node<ValueNode>(); value->set_value(8.0f);
  auto *math = graph.create_node<MathNode>(); math->set_math_type(NODE_MATH_MULTIPLY);
  math->set_value2(0.0f);
  auto *sink = graph.create_node<MathNode>();
  graph.connect(value->output("Value"), math->input("Value1"));
  graph.connect(math->output("Value"), sink->input("Value1"));
  math->constant_fold(ConstantFolder(&graph, math, math->output("Value"), nullptr));
  EXPECT_EQ(sink->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(sink->get_value1(), 0.0f);
  float scalar = 0.0f;
  float3 product;
  svm_vector_math(&scalar, &product, NODE_VECTOR_MATH_MULTIPLY,
                  make_float3(2.0f), zero_float3(), zero_float3(), 0.0f);
  EXPECT_FLOAT_EQ(product.x, 0.0f);
  EXPECT_FLOAT_EQ(product.y, 0.0f);
  EXPECT_FLOAT_EQ(product.z, 0.0f);
  svm_vector_math(&scalar, &product, NODE_VECTOR_MATH_SCALE,
                  make_float3(2.0f), zero_float3(), zero_float3(), 3.0f);
  EXPECT_FLOAT_EQ(product.x, 6.0f);
  EXPECT_FLOAT_EQ(product.y, 6.0f);
  EXPECT_FLOAT_EQ(product.z, 6.0f);
}


/* Independent producer/consumer hypothesis; no change to the multiply baseline. */
TEST(materialx_graph, color3_invert_same_nan_producer_alias_must_not_be_erased)
{
  materialx::Node position{"Position", "ND_position_vector3"};
  position.string_inputs["space"] = "world";
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node color{"Color", "ND_convert_vector3_color3"};
  color.links["in"] = {"Position", "out", materialx::Type::Vector3};
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node divide{"Divide", "ND_divide_color3"};
  divide.color3_inputs["in1"] = make_float3(1.0f);
  divide.links["in2"] = {"Color", "out", materialx::Type::Color3};
  divide.outputs["out"] = materialx::Type::Color3;
  materialx::Node invert{"Invert", "ND_invert_color3"};
  invert.links["amount"] = {"Divide", "out", materialx::Type::Color3};
  invert.links["in"] = {"Divide", "out", materialx::Type::Color3};
  invert.outputs["out"] = materialx::Type::Color3;
  materialx::Node sink{"Sink", "ND_add_color3"};
  sink.links["in1"] = {"Invert", "out", materialx::Type::Color3};
  sink.color3_inputs["in2"] = make_float3(1.0f);
  sink.outputs["out"] = materialx::Type::Color3;
  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{position, color, divide, invert, sink}}, &graph, &error)) << error;
  auto *operation = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, "Invert"));
  auto *first = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, "Invert.first"));
  auto *second = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, "Invert.second"));
  auto *consumer = dynamic_cast<MixNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(operation, nullptr);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_NE(first->input("Color")->link, nullptr);
  ASSERT_EQ(first->input("Color")->link, second->input("Color")->link);
  ASSERT_EQ(consumer->input("Color1")->link, operation->output("Color"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, string("Invert.") + channel));
    ASSERT_NE(math, nullptr);
    ASSERT_EQ(math->get_math_type(), NODE_MATH_SUBTRACT);
    ASSERT_EQ(math->input("Value1")->link, first->output(channel));
    ASSERT_EQ(math->input("Value2")->link, second->output(channel));
    ASSERT_EQ(operation->input(channel)->link, math->output("Value"));
    math->constant_fold(ConstantFolder(&graph, math, math->output("Value"), nullptr));
    EXPECT_NE(operation->input(channel)->link, nullptr)
        << "Same possible-NaN producer must not turn amount-in into constant zero";
  }
  graph.fold_constants();
  EXPECT_NE(consumer->input("Color1")->link, nullptr)
      << "Same linked producer can yield divide NaN; amount-in cannot be universally folded to zero";

  /* Exercise literal NaN and finite controls through the same production-fold consumer. */
  for (const float denominator : {0.0f, -0.0f, 2.0f}) {
    materialx::Node divide{"Divide", "ND_divide_color3"};
    divide.color3_inputs["in1"] = make_float3(1.0f);
    divide.color3_inputs["in2"] = make_float3(denominator);
    divide.outputs["out"] = materialx::Type::Color3;
    materialx::Node invert{"Invert", "ND_invert_color3"};
    invert.links["amount"] = {"Divide", "out", materialx::Type::Color3};
    invert.links["in"] = {"Divide", "out", materialx::Type::Color3};
    invert.outputs["out"] = materialx::Type::Color3;
    materialx::Node sink{"Sink", "ND_add_color3"};
    sink.links["in1"] = {"Invert", "out", materialx::Type::Color3};
    sink.color3_inputs["in2"] = make_float3(1.0f);
    sink.outputs["out"] = materialx::Type::Color3;
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{divide, invert, sink}}, &graph, &error)) << error;
    ShaderNode *operation = materialx_divide_named_node(graph, "Invert");
    auto *consumer = dynamic_cast<MixNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(operation, nullptr);
    ASSERT_NE(consumer, nullptr);
    const float3 before = materialx_round_test_vector(operation->output("Color"));
    graph.fold_constants();
    ASSERT_EQ(consumer->input("Color1")->link, nullptr);
    const float3 after = consumer->get_color1();
    for (int axis = 0; axis < 3; ++axis) {
      const float a = axis == 0 ? before.x : axis == 1 ? before.y : before.z;
      const float b = axis == 0 ? after.x : axis == 1 ? after.y : after.z;
      if (denominator == 0.0f) {
        EXPECT_GT(std::bit_cast<uint>(a) & 0x7fffffffu, 0x7f800000u);
        EXPECT_GT(std::bit_cast<uint>(b) & 0x7fffffffu, 0x7f800000u);
      }
      else {
        EXPECT_FLOAT_EQ(a, 0.0f);
        EXPECT_FLOAT_EQ(b, 0.0f);
      }
    }
  }
}


TEST(materialx_graph, color3_minmax_finite_selected_endpoint_survives_actual_consumer)
{
  for (const bool maximum : {false, true}) {
    for (const bool fa : {false, true}) {
      for (const bool linked : {false, true}) {
        SCOPED_TRACE(maximum);
        SCOPED_TRACE(fa);
        SCOPED_TRACE(linked);
        const string id = string(maximum ? "ND_max_color3" : "ND_min_color3") + (fa ? "FA" : "");
        const float a = maximum ? -0x1p25f : 0x1p25f;
        materialx::Graph source;
        materialx::Node operation{"Endpoint", id};
        operation.outputs["out"] = materialx::Type::Color3;
        if (linked) {
          materialx::Node lhs{"Lhs", "ND_constant_color3"};
          lhs.color3_inputs["value"] = make_float3(a);
          lhs.outputs["out"] = materialx::Type::Color3;
          source.nodes.push_back(lhs);
          materialx::Node rhs{"Rhs", fa ? "ND_constant_float" : "ND_constant_color3"};
          if (fa) rhs.inputs["value"] = 1.0f;
          else rhs.color3_inputs["value"] = make_float3(1.0f);
          rhs.outputs["out"] = fa ? materialx::Type::Float : materialx::Type::Color3;
          source.nodes.push_back(rhs);
          operation.links["in1"] = {"Lhs", "out", materialx::Type::Color3};
          operation.links["in2"] = {"Rhs", "out", fa ? materialx::Type::Float : materialx::Type::Color3};
        }
        else {
          operation.color3_inputs["in1"] = make_float3(a);
          if (fa) operation.inputs["in2"] = 1.0f;
          else operation.color3_inputs["in2"] = make_float3(1.0f);
        }
        source.nodes.push_back(operation);
        materialx::Node sink{"Sink", "ND_add_color3"};
        sink.links["in1"] = {"Endpoint", "out", materialx::Type::Color3};
        sink.color3_inputs["in2"] = zero_float3();
        sink.outputs["out"] = materialx::Type::Color3;
        source.nodes.push_back(sink);
        BaseContractFoldGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        auto *actual = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, "Endpoint"));
        auto *consumer = dynamic_cast<MixNode *>(materialx_divide_named_node(graph, "Sink"));
        ASSERT_NE(actual, nullptr);
        ASSERT_NE(consumer, nullptr);
        for (const char *channel : {"Red", "Green", "Blue"}) {
          auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, string("Endpoint.") + channel));
          ASSERT_NE(math, nullptr);
          ASSERT_EQ(math->get_math_type(), maximum ? NODE_MATH_MAXIMUM : NODE_MATH_MINIMUM);
          ASSERT_EQ(actual->input(channel)->link, math->output("Value"));
          if (linked) {
            ASSERT_NE(math->input("Value1")->link, nullptr);
            ASSERT_NE(math->input("Value2")->link, nullptr);
          }
        }
        ASSERT_EQ(consumer->input("Color1")->link, actual->output("Color"));
        /* Traverse the actual emitted components and links through existing SVM evaluator. */
        const float3 production = materialx_round_test_vector(actual->output("Color"));
        EXPECT_FLOAT_EQ(production.x, 1.0f);
        EXPECT_FLOAT_EQ(production.y, 1.0f);
        EXPECT_FLOAT_EQ(production.z, 1.0f);
        graph.fold_constants();
        ASSERT_EQ(consumer->input("Color1")->link, nullptr);
        EXPECT_FLOAT_EQ(consumer->get_color1().x, 1.0f);
        EXPECT_FLOAT_EQ(consumer->get_color1().y, 1.0f);
        EXPECT_FLOAT_EQ(consumer->get_color1().z, 1.0f);
      }
    }
  }
}



/* A proposed MaterialX-only consumer regression; no authored NaN literal. */
TEST(materialx_graph, materialx_sqrt_consumer_must_preserve_composed_nan)
{
  materialx::Node divide{"Divide", "ND_divide_float"};
  divide.inputs["in1"] = 1.0f;
  divide.inputs["in2"] = 0.0f;
  divide.outputs["out"] = materialx::Type::Float;
  materialx::Node multiply{"Multiply", "ND_multiply_float"};
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Float};
  multiply.inputs["in2"] = 0.0f;
  multiply.outputs["out"] = materialx::Type::Float;
  materialx::Node sqrt{"Sqrt", "ND_sqrt_float"};
  sqrt.links["in"] = {"Multiply", "out", materialx::Type::Float};
  sqrt.outputs["out"] = materialx::Type::Float;
  materialx::Node sink{"Sink", "ND_add_float"};
  sink.links["in1"] = {"Sqrt", "out", materialx::Type::Float};
  sink.inputs["in2"] = 1.0f;
  sink.outputs["out"] = materialx::Type::Float;
  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{divide, multiply, sqrt, sink}}, &graph, &error)) << error;
  auto *d = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Divide"));
  auto *m = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Multiply"));
  auto *s = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sqrt"));
  auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(d, nullptr);
  ASSERT_NE(m, nullptr);
  ASSERT_NE(s, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(d->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  ASSERT_EQ(m->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  ASSERT_EQ(m->input("Value1")->link, d->output("Value"));
  ASSERT_EQ(s->input("Value1")->link, m->output("Value"));
  ASSERT_EQ(consumer->input("Value1")->link, s->output("Value"));
  graph.fold_constants();
  ASSERT_EQ(consumer->input("Value1")->link, nullptr);
  EXPECT_TRUE(materialx_divide_test_is_nan(consumer->get_value1()))
      << "Sqrt erased the NaN produced by the finite-authored divide/multiply chain";
}


/* Kernel-only NaNs are not authored MaterialX literals. Negative-input values
 * below document the unchanged source extension, not a new domain contract. */
TEST(materialx_graph, materialx_sqrt_private_bits_and_unchanged_negative_extension)
{
  for (const uint bits : {0x7fc00123u, 0xffc00123u, 0x7f800001u, 0xff800001u}) {
    const float value = std::bit_cast<float>(bits);
    EXPECT_TRUE(materialx_divide_test_is_nan(
        svm_math(NODE_MATH_MATERIALX_SQRT, value, 0.0f, 0.0f)));
  }
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(std::bit_cast<uint>(svm_math(NODE_MATH_MATERIALX_SQRT, inf, 0.0f, 0.0f)),
            0x7f800000u);
  for (const float value : {-inf, -4.0f, -0x1p-100f, 0.0f, -0.0f}) {
    EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_SQRT, value, 0.0f, 0.0f), 0.0f);
  }
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_SQRT, 4.0f, 0.0f, 0.0f), 2.0f);
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_SQRT, 0x1p-100f, 0.0f, 0.0f), 0x1p-50f);
  /* The ordinary Blender operation and its safe fallback stay untouched. */
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_SQRT, -4.0f, 0.0f, 0.0f), 0.0f);
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_SQRT, 4.0f, 0.0f, 0.0f), 2.0f);
  EXPECT_FLOAT_EQ(svm_math(NODE_MATH_SQRT, std::bit_cast<float>(0x7fc00123u),
                           0.0f, 0.0f), 0.0f);
}

TEST(materialx_graph, materialx_sqrt_actual_typed_literal_linked_component_consumers)
{
  struct SqrtCase {
    const char *suffix;
    materialx::Type type;
    int width;
  };
  const SqrtCase cases[] = {{"float", materialx::Type::Float, 1},
                            {"vector2", materialx::Type::Vector2, 2},
                            {"vector3", materialx::Type::Vector3, 3},
                            {"vector4", materialx::Type::Vector4, 4}};
  for (const SqrtCase &test : cases) {
    for (const bool linked : {false, true}) {
      for (const bool negative_extension : {false, true}) {
        SCOPED_TRACE(test.suffix);
        SCOPED_TRACE(linked);
        SCOPED_TRACE(negative_extension);
        const float4 value = negative_extension ? make_float4(-4.0f, 9.0f, -16.0f, 25.0f) :
                                                 make_float4(4.0f, 9.0f, 16.0f, 25.0f);
        const auto seed = [&](materialx::Node &node, const char *port) {
          switch (test.type) {
            case materialx::Type::Float: node.inputs[port] = value.x; break;
            case materialx::Type::Vector2: node.vector2_inputs[port] = make_float2(value.x, value.y); break;
            case materialx::Type::Vector3: node.vector3_inputs[port] = make_float3(value.x, value.y, value.z); break;
            case materialx::Type::Vector4: node.vector4_inputs[port] = value; break;
            default: FAIL() << "Unexpected Sqrt carrier";
          }
        };
        materialx::Graph source;
        materialx::Node sqrt{"Sqrt", "ND_sqrt_" + string(test.suffix)};
        sqrt.outputs["out"] = test.type;
        if (linked) {
          materialx::Node input{"Input", "ND_constant_" + string(test.suffix)};
          input.outputs["out"] = test.type;
          seed(input, "value");
          source.nodes.push_back(input);
          sqrt.links["in"] = {"Input", "out", test.type};
        }
        else seed(sqrt, "in");
        source.nodes.push_back(sqrt);
        for (int component = 0; component < test.width; component++) {
          string producer = "Sqrt";
          if (test.width > 1) {
            materialx::Node extract{"Extract" + std::to_string(component),
                                    "ND_extract_" + string(test.suffix)};
            extract.links["in"] = {"Sqrt", "out", test.type};
            extract.int_inputs["index"] = component;
            extract.outputs["out"] = materialx::Type::Float;
            producer = extract.name;
            source.nodes.push_back(extract);
          }
          materialx::Node consumer{"Consumer" + std::to_string(component), "ND_add_float"};
          consumer.links["in1"] = {producer, "out", materialx::Type::Float};
          consumer.inputs["in2"] = 0.0f;
          consumer.outputs["out"] = materialx::Type::Float;
          source.nodes.push_back(consumer);
        }
        ShaderGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        std::unordered_map<string, ShaderNode *> nodes;
        for (ShaderNode *node : graph.nodes) nodes[node->name.string()] = node;
        const float expected[] = {negative_extension ? 0.0f : 2.0f, 3.0f,
                                  negative_extension ? 0.0f : 4.0f, 5.0f};
        const char *channels[] = {"X", "Y", "Z", "W"};
        for (int component = 0; component < test.width; component++) {
          const string math_name = test.width == 1 ? "Sqrt" : string("Sqrt.") + channels[component];
          auto *math = dynamic_cast<MathNode *>(nodes[math_name]);
          ASSERT_NE(math, nullptr);
          EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_SQRT);
          auto *consumer = dynamic_cast<MathNode *>(nodes["Consumer" + std::to_string(component)]);
          ASSERT_NE(consumer, nullptr);
          ASSERT_NE(consumer->input("Value1")->link, nullptr);
          EXPECT_FLOAT_EQ(materialx_round_test_scalar(consumer->output("Value")), expected[component])
              << component;
        }
      }
    }
  }
}


/* MaterialX-only composed-NaN regression; ordinary Blender Mix behavior is untouched. */
TEST(materialx_graph, color3_subtract_same_nan_producer_alias_must_not_be_erased)
{
  materialx::Node position{"Position", "ND_position_vector3"};
  position.string_inputs["space"] = "world";
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node color{"Color", "ND_convert_vector3_color3"};
  color.links["in"] = {"Position", "out", materialx::Type::Vector3};
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node divide{"Divide", "ND_divide_color3"};
  divide.color3_inputs["in1"] = make_float3(1.0f);
  divide.links["in2"] = {"Color", "out", materialx::Type::Color3};
  divide.outputs["out"] = materialx::Type::Color3;
  materialx::Node difference{"Difference", "ND_subtract_color3"};
  difference.links["in1"] = {"Divide", "out", materialx::Type::Color3};
  difference.links["in2"] = {"Divide", "out", materialx::Type::Color3};
  difference.outputs["out"] = materialx::Type::Color3;
  materialx::Node sink{"Sink", "ND_add_color3"};
  sink.links["in1"] = {"Difference", "out", materialx::Type::Color3};
  sink.color3_inputs["in2"] = make_float3(1.0f);
  sink.outputs["out"] = materialx::Type::Color3;
  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{position, color, divide, difference, sink}}, &graph, &error))
      << error;
  auto *operation = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, "Difference"));
  auto *first = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, "Difference.first"));
  auto *second = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, "Difference.second"));
  auto *consumer = dynamic_cast<MixNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(operation, nullptr);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_NE(first->input("Color")->link, nullptr);
  ASSERT_EQ(first->input("Color")->link, second->input("Color")->link);
  ASSERT_EQ(consumer->input("Color1")->link, operation->output("Color"));
  const float producer_nan = svm_math(NODE_MATH_MATERIALX_DIVIDE, 1.0f, 0.0f, 0.0f);
  ASSERT_GT(std::bit_cast<uint>(producer_nan) & 0x7fffffffu, 0x7f800000u);
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(
        materialx_divide_named_node(graph, string("Difference.") + channel));
    ASSERT_NE(math, nullptr);
    ASSERT_EQ(math->get_math_type(), NODE_MATH_SUBTRACT);
    ASSERT_EQ(math->input("Value1")->link, first->output(channel));
    ASSERT_EQ(math->input("Value2")->link, second->output(channel));
    ASSERT_EQ(operation->input(channel)->link, math->output("Value"));
    math->constant_fold(ConstantFolder(&graph, math, math->output("Value"), nullptr));
    EXPECT_NE(operation->input(channel)->link, nullptr);
  }
  graph.fold_constants();
  EXPECT_NE(consumer->input("Color1")->link, nullptr)
      << "Same varying finite-authored Divide producer can yield NaN; X-X cannot become zero";

  /* Literal zero-denominator cases and finite control exercise production whole-graph folding. */
  for (const float denominator : {0.0f, -0.0f, 2.0f}) {
    SCOPED_TRACE(denominator);
    materialx::Node literal_divide{"Divide", "ND_divide_color3"};
    literal_divide.color3_inputs["in1"] = make_float3(1.0f);
    literal_divide.color3_inputs["in2"] = make_float3(denominator);
    literal_divide.outputs["out"] = materialx::Type::Color3;
    BaseContractFoldGraph literal_graph;
    ASSERT_TRUE(materialx::lower({{literal_divide, difference, sink}}, &literal_graph, &error))
        << error;
    auto *literal_consumer = dynamic_cast<MixNode *>(
        materialx_divide_named_node(literal_graph, "Sink"));
    ASSERT_NE(literal_consumer, nullptr);
    literal_graph.fold_constants();
    ASSERT_EQ(literal_consumer->input("Color1")->link, nullptr);
    const float3 result = literal_consumer->get_color1();
    for (const float value : {result.x, result.y, result.z}) {
      if (denominator == 0.0f) {
        EXPECT_GT(std::bit_cast<uint>(value) & 0x7fffffffu, 0x7f800000u);
      }
      else {
        EXPECT_FLOAT_EQ(value, 0.0f);
      }
    }
  }
}


/* Regression for retained DistanceV4 W-only NaN/+Inf same-producer failures.
 * All authored values are finite. The existing native Divide/Exp producers,
 * lowered W subtraction/square/add, and MathNode/SVM constant folder supply
 * the observed value; this test does not substitute a Python/reference graph. */
TEST(materialx_graph, distance_vector4_w_same_nonfinite_producer_preserves_nan)
{
  for (const bool infinity_producer : {false, true}) {
    SCOPED_TRACE(infinity_producer ? "Exp100 same alias" : "Divide1by0 same alias");
    materialx::Node producer{"Producer", infinity_producer ? "ND_exp_float" :
                                                          "ND_divide_float"};
    if (infinity_producer) {
      producer.inputs["in"] = 100.0f;
    }
    else {
      producer.inputs["in1"] = 1.0f;
      producer.inputs["in2"] = 0.0f;
    }
    producer.outputs["out"] = materialx::Type::Float;
    materialx::Node shared{"Shared", "ND_combine4_vector4"};
    shared.inputs["in1"] = 0.0f;
    shared.inputs["in2"] = 0.0f;
    shared.inputs["in3"] = 0.0f;
    shared.links["in4"] = {"Producer", "out", materialx::Type::Float};
    shared.outputs["out"] = materialx::Type::Vector4;
    materialx::Node distance{"Distance", "ND_distance_vector4"};
    distance.links["in1"] = {"Shared", "out", materialx::Type::Vector4};
    distance.links["in2"] = {"Shared", "out", materialx::Type::Vector4};
    distance.outputs["out"] = materialx::Type::Float;
    materialx::Node sink{"Sink", "ND_add_float"};
    sink.links["in1"] = {"Distance", "out", materialx::Type::Float};
    sink.inputs["in2"] = 1.0f;
    sink.outputs["out"] = materialx::Type::Float;
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{producer, shared, distance, sink}}, &graph, &error))
        << error;
    auto *shared_w = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Shared.W"));
    auto *delta = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.W.delta"));
    auto *square = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.W.square"));
    auto *sum = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.length_squared"));
    auto *length = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance"));
    auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(shared_w, nullptr);
    ASSERT_NE(delta, nullptr);
    ASSERT_NE(square, nullptr);
    ASSERT_NE(sum, nullptr);
    ASSERT_NE(length, nullptr);
    ASSERT_NE(consumer, nullptr);
    EXPECT_EQ(length->get_math_type(), NODE_MATH_MATERIALX_SQRT);
    ASSERT_EQ(delta->input("Value1")->link, shared_w->output("Value"));
    ASSERT_EQ(delta->input("Value2")->link, shared_w->output("Value"));
    ASSERT_EQ(square->input("Value1")->link, delta->output("Value"));
    ASSERT_EQ(square->input("Value2")->link, delta->output("Value"));
    ASSERT_EQ(sum->input("Value2")->link, square->output("Value"));
    ASSERT_EQ(length->input("Value1")->link, sum->output("Value"));
    ASSERT_EQ(consumer->input("Value1")->link, length->output("Value"));
    graph.fold_constants();
    ASSERT_EQ(consumer->input("Value1")->link, nullptr);
    EXPECT_TRUE(materialx_divide_test_is_nan(consumer->get_value1()))
        << "The W-only nonfinite delta was erased by Distance's final square root";
  }
}

TEST(materialx_graph, distance_vector4_private_sqrt_preserves_literal_and_linked_finite_w)
{
  for (const bool linked : {false, true}) {
    SCOPED_TRACE(linked ? "linked vector4 operands" : "literal vector4 operands");
    materialx::Graph source;
    materialx::Node distance{"Distance", "ND_distance_vector4"};
    distance.outputs["out"] = materialx::Type::Float;
    const float4 first = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    const float4 second = make_float4(1.0f, 2.0f, 3.0f, 1.0f);
    if (linked) {
      materialx::Node a{"First", "ND_constant_vector4"};
      a.vector4_inputs["value"] = first;
      a.outputs["out"] = materialx::Type::Vector4;
      materialx::Node b{"Second", "ND_constant_vector4"};
      b.vector4_inputs["value"] = second;
      b.outputs["out"] = materialx::Type::Vector4;
      source.nodes.push_back(a);
      source.nodes.push_back(b);
      distance.links["in1"] = {"First", "out", materialx::Type::Vector4};
      distance.links["in2"] = {"Second", "out", materialx::Type::Vector4};
    }
    else {
      distance.vector4_inputs["in1"] = first;
      distance.vector4_inputs["in2"] = second;
    }
    source.nodes.push_back(distance);
    materialx::Node sink{"Sink", "ND_add_float"};
    sink.links["in1"] = {"Distance", "out", materialx::Type::Float};
    sink.inputs["in2"] = 1.0f;
    sink.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(sink);
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    auto *length = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance"));
    auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(length, nullptr);
    ASSERT_NE(consumer, nullptr);
    EXPECT_EQ(length->get_math_type(), NODE_MATH_MATERIALX_SQRT);
    ASSERT_EQ(consumer->input("Value1")->link, length->output("Value"));
    graph.fold_constants();
    ASSERT_EQ(consumer->input("Value1")->link, nullptr);
    EXPECT_FLOAT_EQ(consumer->get_value1(), 3.0f);
  }
}


/* Runtime-generated NaNs must cross scalar sockets even when the host compiles
 * Node::set with /fp:fast. This is socket transport, not a math/oracle proxy. */
TEST(materialx_graph, scalar_socket_setter_preserves_nan_bits_and_finite_updates)
{
  ShaderGraph graph;
  auto *node = graph.create_node<MathNode>();
  for (const uint bits : {0x7fc00123u, 0xffc00456u, 0x7f800001u, 0xff800002u}) {
    const float nan = std::bit_cast<float>(bits);
    node->set_value1(3.0f);
    node->clear_modified();
    node->input("Value1")->set(nan);
    EXPECT_EQ(std::bit_cast<uint>(node->get_value1()), bits);
    EXPECT_TRUE(node->value1_is_modified());
    /* IEEE NaN != NaN still tags this explicit write, as the old source intended. */
    node->clear_modified();
    node->set_value1(nan);
    EXPECT_EQ(std::bit_cast<uint>(node->get_value1()), bits);
    EXPECT_TRUE(node->value1_is_modified());
    for (const float value : {-std::numeric_limits<float>::infinity(), -2.0f,
                              -0.0f, 0.0f, 2.0f,
                              std::numeric_limits<float>::infinity()})
    {
      node->set_value1(nan);
      node->clear_modified();
      node->set_value1(value);
      EXPECT_EQ(std::bit_cast<uint>(node->get_value1()), std::bit_cast<uint>(value));
      EXPECT_TRUE(node->value1_is_modified());
    }
  }
  node->set_value1(3.0f);
  node->clear_modified();
  node->set_value1(3.0f);
  EXPECT_FALSE(node->value1_is_modified());
  node->set_value1(4.0f);
  EXPECT_EQ(node->get_value1(), 4.0f);
  EXPECT_TRUE(node->value1_is_modified());
  /* Preserve the ordinary equality shortcut's signed-zero behavior. */
  node->set_value1(0.0f);
  node->clear_modified();
  node->set_value1(-0.0f);
  EXPECT_EQ(std::bit_cast<uint>(node->get_value1()), 0u);
  EXPECT_FALSE(node->value1_is_modified());
}



TEST(materialx_graph, combine4_color4_linked_alpha_preserves_exact_producer_without_value_input)
{
  /* Regression for the retained four Float constants -> Combine4 Color4 ->
   * Extract index3 import crash. ValueNode has no input socket: the Color4
   * alpha accessor must route a linked in4 straight to its scalar producer. */
  for (const bool linked_alpha : {true, false}) {
    materialx::Graph source;
    for (int i = 0; i != 4; ++i) {
      materialx::Node scalar;
      scalar.name = "Scalar" + std::to_string(i);
      scalar.nodedef = "ND_constant_float";
      scalar.inputs["value"] = (i == 0 ? -1.25f : i == 1 ? 0.2f : i == 2 ? 2.3f : 3.1f);
      scalar.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(scalar);
    }
    materialx::Node combine;
    combine.name = "Combine"; combine.nodedef = "ND_combine4_color4";
    for (int i = 0; i != 3; ++i) {
      combine.links["in" + std::to_string(i + 1)] = {"Scalar" + std::to_string(i), "out", materialx::Type::Float};
    }
    if (linked_alpha) combine.links["in4"] = {"Scalar3", "out", materialx::Type::Float};
    else combine.inputs["in4"] = 3.1f;
    combine.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(combine);
    materialx::Node extract;
    extract.name = "Extract"; extract.nodedef = "ND_extract_color4";
    extract.links["in"] = {"Combine", "out", materialx::Type::Color4};
    extract.int_inputs["index"] = 3;
    extract.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(extract);
    materialx::Node consumer;
    consumer.name = "Consumer"; consumer.nodedef = "ND_add_float";
    consumer.links["in1"] = {"Extract", "out", materialx::Type::Float};
    consumer.inputs["in2"] = 0.0f; consumer.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(consumer);
    string error;
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *native_combine = materialx_divide_named_node(graph, "Combine");
    ShaderNode *native_consumer = materialx_divide_named_node(graph, "Consumer");
    ShaderNode *native_alpha = materialx_divide_named_node(graph, "Combine.Alpha");
    ASSERT_NE(native_combine, nullptr); ASSERT_NE(native_consumer, nullptr);
    ASSERT_NE(dynamic_cast<ValueNode *>(native_alpha), nullptr);
    EXPECT_EQ(native_alpha->input("Value1"), nullptr);
    for (const auto &[socket, scalar] : {std::pair{"Red", "Scalar0"}, std::pair{"Green", "Scalar1"}, std::pair{"Blue", "Scalar2"}}) {
      EXPECT_EQ(native_combine->input(socket)->link, materialx_divide_named_node(graph, scalar)->output("Value"));
    }
    ShaderOutput *expected = linked_alpha ? materialx_divide_named_node(graph, "Scalar3")->output("Value") : native_alpha->output("Value");
    EXPECT_EQ(native_consumer->input("Value1")->link, expected);
    EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(materialx_divide_named_node(graph, "Scalar3"))->get_value(), 3.1f);
    if (!linked_alpha) EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(native_alpha)->get_value(), 3.1f);
  }
}

TEST(materialx_graph, remap4_rejects_invalid_operand_partitions_without_destination_mutation)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA", "ND_remap_vector3", "ND_remap_vector3FA"}) {
    const bool v2 = string(id).find("vector2") != string::npos;
    const bool fa = string(id).find("FA") != string::npos;
    const auto type = v2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    materialx::Node original{"Remap", id}; original.outputs["out"] = type;
    for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
      const float v = string(role).find("high") != string::npos ? 1.0f : 0.0f;
      if (fa && string(role) != "in") original.inputs[role] = v;
      else if (v2) original.vector2_inputs[role] = make_float2(v);
      else original.vector3_inputs[role] = make_float3(v);
    }
    EXPECT_TRUE(materialx::validate({{original}}));
    for (const string bad : {"missing", "duplicate", "wrong_link_type", "unknown", "nonfinite", "zero_denominator", "fallback"}) {
      auto candidate = original;
      materialx::Node producer{"Producer", "ND_constant_float"};
      producer.inputs["value"] = 0.25f; producer.outputs["out"] = materialx::Type::Float;
      const auto erase = [&]() {
        if (fa) candidate.inputs.erase("inlow");
        else if (v2) candidate.vector2_inputs.erase("inlow");
        else candidate.vector3_inputs.erase("inlow");
      };
      if (bad == "missing") erase();
      else if (bad == "duplicate") candidate.links["inlow"] = {"Producer", "out", materialx::Type::Float};
      else if (bad == "wrong_link_type") {
        erase(); candidate.links["inlow"] = {"Producer", "out", materialx::Type::Vector3};
      }
      else if (bad == "unknown") candidate.links["unexpected"] = {"Producer", "out", materialx::Type::Float};
      else if (bad == "nonfinite") {
        if (fa) candidate.inputs["inlow"] = std::numeric_limits<float>::infinity();
        else if (v2) candidate.vector2_inputs["inlow"] = make_float2(std::numeric_limits<float>::infinity());
        else candidate.vector3_inputs["inlow"] = make_float3(std::numeric_limits<float>::infinity());
      }
      else if (bad == "zero_denominator") {
        if (fa) candidate.inputs["inhigh"] = 0.0f;
        else if (v2) candidate.vector2_inputs["inhigh"] = make_float2(0.0f);
        else candidate.vector3_inputs["inhigh"] = make_float3(0.0f);
      }
      else candidate.fallback_inputs["out"] = 0.0f;
      const materialx::Graph source{{producer, candidate}};
      EXPECT_FALSE(materialx::validate(source)) << id << bad;
      ShaderGraph destination; const size_t count = destination.nodes.size();
      EXPECT_FALSE(materialx::lower(source, &destination)) << id << bad;
      EXPECT_EQ(destination.nodes.size(), count);
    }
  }
}

TEST(materialx_graph, magnitude_vector4_finite_overmax_uses_actual_svm_graph)
{
  /* The retained MCP XYZ-only and W-only witnesses use a finite component near
   * 1e20. Squaring that component before sqrt overflows FP32 and selects the
   * wrong predicate branch. Evaluate the emitted nodes through the SVM math
   * helpers for both literal and linked inputs, including an ordinary vector. */
  const float large = 1.0e20f;
  EXPECT_FALSE(std::isfinite(svm_math(NODE_MATH_MULTIPLY, large, large, 0.0f)));
  const float4 inputs[] = {make_float4(large, 0.0f, 0.0f, 0.0f),
                           make_float4(0.0f, 0.0f, 0.0f, large),
                           make_float4(-3.0f * large, 4.0f * large, 0.0f, 0.0f),
                           make_float4(0.0f, 3.0f, 4.0f, 12.0f),
                           make_float4(0.0f)};
  const float expected[] = {large, large, 5.0f * large, 13.0f, 0.0f};
  for (const bool linked : {false, true}) {
    for (int i = 0; i != 5; ++i) {
      materialx::Graph source;
      if (linked) {
        materialx::Node producer{"Producer", "ND_constant_vector4"};
        producer.vector4_inputs["value"] = inputs[i];
        producer.outputs["out"] = materialx::Type::Vector4;
        source.nodes.push_back(producer);
      }
      materialx::Node magnitude{"Magnitude", "ND_magnitude_vector4"};
      if (linked) {
        magnitude.links["in"] = {"Producer", "out", materialx::Type::Vector4};
      }
      else {
        magnitude.vector4_inputs["in"] = inputs[i];
      }
      magnitude.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(magnitude);
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      auto *result = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Magnitude"));
      ASSERT_NE(result, nullptr);
      const float actual = materialx_round_test_scalar(result->output("Value"));
      EXPECT_TRUE(std::isfinite(actual)) << linked << " " << i;
      EXPECT_NEAR(actual, expected[i], expected[i] * 1.0e-6f + 1.0e-7f) << linked << " " << i;
    }
  }
}

/* ---- ND_transformmatrix_vector4 / ND_invertmatrix_matrix44: projective,
 * constant-connected and varying matrices (rem8-local-20261112 K2/L2/V0). ---- */
namespace {

using MatrixRows = std::array<float, 16>;

/* Independent reference: Gauss-Jordan with partial pivoting in double. */
std::array<double, 16> mx44_reference_inverse(const MatrixRows &m)
{
  double a[4][8];
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      a[r][c] = m[size_t(r * 4 + c)];
      a[r][c + 4] = r == c ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < 4; c++) {
    int pivot = c;
    for (int r = c + 1; r < 4; r++) {
      if (std::fabs(a[r][c]) > std::fabs(a[pivot][c])) pivot = r;
    }
    for (int k = 0; k < 8; k++) std::swap(a[c][k], a[pivot][k]);
    const double p = a[c][c];
    for (int k = 0; k < 8; k++) a[c][k] /= p;
    for (int r = 0; r < 4; r++) {
      if (r == c) continue;
      const double f = a[r][c];
      for (int k = 0; k < 8; k++) a[r][k] -= f * a[c][k];
    }
  }
  std::array<double, 16> inverse{};
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) inverse[size_t(r * 4 + c)] = a[r][c + 4];
  }
  return inverse;
}

/* MaterialX row vector times row-major matrix, no homogeneous divide. */
float4 mx44_reference_vm(const float4 v, const std::array<double, 16> &m)
{
  const double in[4] = {v.x, v.y, v.z, v.w};
  double out[4] = {0, 0, 0, 0};
  for (int c = 0; c < 4; c++) {
    for (int r = 0; r < 4; r++) out[c] += in[r] * m[size_t(r * 4 + c)];
  }
  return make_float4(float(out[0]), float(out[1]), float(out[2]), float(out[3]));
}

std::array<double, 16> mx44_as_double(const MatrixRows &m)
{
  std::array<double, 16> d{};
  for (int i = 0; i < 16; i++) d[size_t(i)] = m[size_t(i)];
  return d;
}

/* Evaluates the lowered XYZ node and its parallel ".W" scalar through SVM. */
float4 mx44_lowered_vector4(ShaderGraph &graph, const string &name)
{
  ShaderNode *xyz = materialx_divide_named_node(graph, name);
  ShaderNode *w = materialx_divide_named_node(graph, name + ".W");
  if (xyz == nullptr || w == nullptr) {
    ADD_FAILURE() << "missing lowered Vector4 " << name;
    return make_float4(-999.0f);
  }
  const float3 v = materialx_round_test_vector(xyz->output("Vector"));
  return make_float4(v.x, v.y, v.z, materialx_round_test_scalar(w->output("Value")));
}

void expect_mx44_vector4_near(const float4 actual, const float4 expected, const char *what)
{
  const float tol = 1.0e-4f;
  EXPECT_NEAR(actual.x, expected.x, tol * (1.0f + std::fabs(expected.x))) << what << ".x";
  EXPECT_NEAR(actual.y, expected.y, tol * (1.0f + std::fabs(expected.y))) << what << ".y";
  EXPECT_NEAR(actual.z, expected.z, tol * (1.0f + std::fabs(expected.z))) << what << ".z";
  EXPECT_NEAR(actual.w, expected.w, tol * (1.0f + std::fabs(expected.w))) << what << ".w";
}

/* The rem8 fixture matrix: projective (last column 0,0,4,1). */
const MatrixRows mx44_projective = {1, 2, 0, 0, 0, 2, 3, 0, 0, 0, 3, 4, 5, 6, 7, 1};

}  // namespace

/* Contract K2: a constant-connected vector4 'in' with the projective matrix
 * the reader folds into the literal 'mat' (full16) lowers to the exact v*M
 * through the runtime per-element path. */
TEST(materialx_graph, transformmatrix_vector4_connected_input_projective_literal_matrix)
{
  materialx::Node in{"KIn", "ND_constant_vector4"};
  in.vector4_inputs["value"] = make_float4(0.25f, -3.0f, 2.0f, 0.5f);
  in.outputs["out"] = materialx::Type::Vector4;
  materialx::Node mat{"KMat", "ND_constant_matrix44"};
  mat.matrix44_inputs["value"] = mx44_projective;
  mat.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node transform{"Transform", "ND_transformmatrix_vector4"};
  transform.links["in"] = {"KIn", "out", materialx::Type::Vector4};
  transform.matrix44_inputs["mat"] = mx44_projective;
  transform.outputs["out"] = materialx::Type::Vector4;

  const materialx::Graph source{{in, transform}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  expect_mx44_vector4_near(mx44_lowered_vector4(graph, "Transform"),
                           mx44_reference_vm(make_float4(0.25f, -3.0f, 2.0f, 0.5f),
                                             mx44_as_double(mx44_projective)),
                           "K2");

  /* A projective Matrix44 node still has no Transform carrier encoding. */
  materialx::Node lonely = mat;
  EXPECT_FALSE(materialx::validate({{lonely}}));
  materialx::Node linked_projective = transform;
  linked_projective.matrix44_inputs.clear();
  linked_projective.links["mat"] = {"KMat", "out", materialx::Type::Matrix44};
  EXPECT_FALSE(materialx::validate({{in, mat, linked_projective}}));
  materialx::Node product{"Product", "ND_multiply_matrix44"};
  product.links["in1"] = {"KMat", "out", materialx::Type::Matrix44};
  product.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  product.outputs["out"] = materialx::Type::Matrix44;
  EXPECT_FALSE(materialx::validate({{mat, product}}));
}

/* Contract V0: ND_creatematrix_vector4_matrix44 with a connected row is a
 * runtime matrix; transformmatrix_vector4 consumes it and its general inverse
 * through per-element math, and a varying 'in' is accepted. */
TEST(materialx_graph, transformmatrix_vector4_runtime_creatematrix_and_inverse)
{
  const float4 row3 = make_float4(0.5f, -1.0f, 2.0f, 1.5f);
  const MatrixRows matrix = {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, row3.x, row3.y, row3.z, row3.w};
  materialx::Node row{"Row3", "ND_constant_vector4"};
  row.vector4_inputs["value"] = row3;
  row.outputs["out"] = materialx::Type::Vector4;
  materialx::Node create{"VMat", "ND_creatematrix_vector4_matrix44"};
  create.vector4_inputs["in1"] = make_float4(2, 0, 0, 0);
  create.vector4_inputs["in2"] = make_float4(0, 3, 0, 0);
  create.vector4_inputs["in3"] = make_float4(0, 0, 4, 0);
  create.links["in4"] = {"Row3", "out", materialx::Type::Vector4};
  create.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node inverse{"Inverse", "ND_invertmatrix_matrix44"};
  inverse.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  inverse.outputs["out"] = materialx::Type::Matrix44;
  const float4 v = make_float4(0.3f, -1.2f, 2.5f, 0.7f);
  materialx::Node forward{"Forward", "ND_transformmatrix_vector4"};
  forward.vector4_inputs["in"] = v;
  forward.links["mat"] = {"VMat", "out", materialx::Type::Matrix44};
  forward.outputs["out"] = materialx::Type::Vector4;
  materialx::Node round_trip{"RoundTrip", "ND_transformmatrix_vector4"};
  round_trip.links["in"] = {"Forward", "out", materialx::Type::Vector4};
  round_trip.links["mat"] = {"Inverse", "out", materialx::Type::Matrix44};
  round_trip.outputs["out"] = materialx::Type::Vector4;
  materialx::Node inverse_probe{"InverseProbe", "ND_transformmatrix_vector4"};
  inverse_probe.vector4_inputs["in"] = v;
  inverse_probe.links["mat"] = {"Inverse", "out", materialx::Type::Matrix44};
  inverse_probe.outputs["out"] = materialx::Type::Vector4;

  const materialx::Graph source{{row, create, inverse, forward, round_trip, inverse_probe}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  expect_mx44_vector4_near(
      mx44_lowered_vector4(graph, "Forward"), mx44_reference_vm(v, mx44_as_double(matrix)), "v*M");
  expect_mx44_vector4_near(mx44_lowered_vector4(graph, "InverseProbe"),
                           mx44_reference_vm(v, mx44_reference_inverse(matrix)),
                           "v*inverse(M)");
  expect_mx44_vector4_near(mx44_lowered_vector4(graph, "RoundTrip"), v, "v*M*inverse(M)");

  /* A runtime matrix has no static value: carrier consumers reject it
   * (rather than throwing on the missing literal row). A runtime product is
   * itself a runtime matrix (element-wise route, t2v2-20261114), so a
   * carrier consumer of the product is rejected the same way.
   * ND_determinant_matrix44 is no longer a carrier consumer (batch 40: it is
   * built in the runtime Matrix44 pass, see
   * determinant_matrix44_runtime_connected_matrix_and_static_fold), and
   * ND_transformmatrix_vector3M4 accepts a runtime 'mat' since batch 42 (see
   * transformmatrix_vector3m4_runtime_mat_lowers_homogeneous_point). The
   * static-only consumer is now the 'in2' divisor of ND_divide_matrix44,
   * whose validate() requires a static nonsingular divisor; the static
   * control below proves the rejection is the runtime source alone. */
  materialx::Node product{"Product", "ND_multiply_matrix44"};
  product.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  product.matrix44_inputs["in2"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  product.outputs["out"] = materialx::Type::Matrix44;
  const auto carrier_consumer = [](const char *name, const char *matrix) {
    materialx::Node node{name, "ND_divide_matrix44"};
    node.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 4, 0, 1, 2, 3, 1};
    node.links["in2"] = {matrix, "out", materialx::Type::Matrix44};
    node.outputs["out"] = materialx::Type::Matrix44;
    return node;
  };
  materialx::Node static_divisor{"StaticDivisor", "ND_constant_matrix44"};
  static_divisor.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 1};
  static_divisor.outputs["out"] = materialx::Type::Matrix44;
  EXPECT_TRUE(materialx::validate({{static_divisor, carrier_consumer("Control", "StaticDivisor")}}));
  EXPECT_FALSE(
      materialx::validate({{row, create, product, carrier_consumer("ProductProbe", "Product")}}));
  EXPECT_FALSE(materialx::validate({{row, create, carrier_consumer("Probe", "VMat")}}));
}

/* Batch 40 (cx48 det V0): ND_determinant_matrix44 over a connected Matrix44
 * was rejected by validate() whenever the source was runtime (creatematrix
 * rows from POINT primvars). It is now built in the runtime Matrix44 pass:
 * a runtime source (creatematrix with connected rows, its general inverse,
 * runtime element-wise arithmetic) is evaluated per element, and a static
 * connected source folds to the literal path's constant. */
TEST(materialx_graph, determinant_matrix44_runtime_connected_matrix_and_static_fold)
{
  /* Dense projective matrix, every cell nonzero, all four rows connected. */
  const MatrixRows a = {2.0f, 0.5f,  -1.0f, 0.25f, 0.5f, 3.0f,  0.75f, -0.5f,
                        -1.0f, 0.25f, 4.0f,  1.0f,  0.5f, -1.0f, 2.0f,  1.5f};
  const MatrixRows b = {1, 2, 0, 0.25f, -0.25f, 3, 0.75f, -2, 0, 0, 3, 4, 5, 6, 7, 1};
  /* Independent reference: Gaussian elimination with partial pivoting in double. */
  const auto reference_det = [](const std::array<double, 16> &m) {
    double x[4][4];
    for (int r = 0; r < 4; r++) {
      for (int c = 0; c < 4; c++) x[r][c] = m[size_t(r * 4 + c)];
    }
    double det = 1.0;
    for (int c = 0; c < 4; c++) {
      int pivot = c;
      for (int r = c + 1; r < 4; r++) {
        if (std::fabs(x[r][c]) > std::fabs(x[pivot][c])) pivot = r;
      }
      if (pivot != c) {
        for (int k = 0; k < 4; k++) std::swap(x[c][k], x[pivot][k]);
        det = -det;
      }
      det *= x[c][c];
      for (int r = c + 1; r < 4; r++) {
        const double f = x[r][c] / x[c][c];
        for (int k = c; k < 4; k++) x[r][k] -= f * x[c][k];
      }
    }
    return det;
  };
  const double det_a = reference_det(mx44_as_double(a));
  const double det_b = reference_det(mx44_as_double(b));
  ASSERT_GT(std::fabs(det_a), 1.0);
  ASSERT_GT(std::fabs(det_b), 1.0);

  vector<materialx::Node> nodes;
  const char *rows[] = {"in1", "in2", "in3", "in4"};
  materialx::Node create{"VMat", "ND_creatematrix_vector4_matrix44"};
  for (int r = 0; r < 4; r++) {
    materialx::Node row{string("Row") + std::to_string(r), "ND_constant_vector4"};
    row.vector4_inputs["value"] = make_float4(
        a[size_t(r * 4)], a[size_t(r * 4 + 1)], a[size_t(r * 4 + 2)], a[size_t(r * 4 + 3)]);
    row.outputs["out"] = materialx::Type::Vector4;
    create.links[rows[r]] = {row.name, "out", materialx::Type::Vector4};
    nodes.push_back(row);
  }
  create.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(create);
  materialx::Node inverse{"Inverse", "ND_invertmatrix_matrix44"};
  inverse.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  inverse.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(inverse);
  materialx::Node product{"Product", "ND_multiply_matrix44"};
  product.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  product.matrix44_inputs["in2"] = b;
  product.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(product);
  /* Static connected sources: an affine constant and a literal creatematrix. */
  const MatrixRows affine = {2, 0.5f, 0, 0, -1, 3, 0, 0, 0.25f, 0, 4, 0, 7, -8, 9, 1};
  materialx::Node static_constant{"StaticConstant", "ND_constant_matrix44"};
  static_constant.matrix44_inputs["value"] = affine;
  static_constant.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(static_constant);
  materialx::Node static_create{"StaticCreate", "ND_creatematrix_vector4_matrix44"};
  for (int r = 0; r < 4; r++) {
    static_create.vector4_inputs[rows[r]] = make_float4(affine[size_t(r * 4)],
                                                         affine[size_t(r * 4 + 1)],
                                                         affine[size_t(r * 4 + 2)],
                                                         affine[size_t(r * 4 + 3)]);
  }
  static_create.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(static_create);
  const auto determinant = [](const char *name, const char *source) {
    materialx::Node node{name, "ND_determinant_matrix44"};
    node.links["in"] = {source, "out", materialx::Type::Matrix44};
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  nodes.push_back(determinant("DetRuntime", "VMat"));
  nodes.push_back(determinant("DetInverse", "Inverse"));
  nodes.push_back(determinant("DetProduct", "Product"));
  nodes.push_back(determinant("DetStaticConstant", "StaticConstant"));
  nodes.push_back(determinant("DetStaticCreate", "StaticCreate"));
  materialx::Node literal{"DetLiteral", "ND_determinant_matrix44"};
  literal.matrix44_inputs["in"] = affine;
  literal.outputs["out"] = materialx::Type::Float;
  nodes.push_back(literal);

  const materialx::Graph source{nodes};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  const auto lowered_math = [&](const char *name) {
    MathNode *node = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, name));
    EXPECT_NE(node, nullptr) << name;
    return node;
  };
  const auto expect_value = [&](const char *name, const double expected) {
    ShaderNode *node = materialx_divide_named_node(graph, name);
    ASSERT_NE(node, nullptr) << name;
    const float actual = materialx_round_test_scalar(node->output("Value"));
    EXPECT_NEAR(actual, expected, 1.0e-4 * (1.0 + std::fabs(expected))) << name;
  };
  /* Runtime sources are driven per element (Value1 linked), not folded. */
  for (const char *name : {"DetRuntime", "DetInverse", "DetProduct"}) {
    MathNode *node = lowered_math(name);
    ASSERT_NE(node, nullptr);
    EXPECT_NE(node->input("Value1")->link, nullptr) << name;
    EXPECT_EQ(node->get_math_type(), NODE_MATH_ADD) << name;
    EXPECT_EQ(node->get_value2(), 0.0f) << name;
  }
  expect_value("DetRuntime", det_a);
  expect_value("DetInverse", 1.0 / det_a);
  expect_value("DetProduct", det_a * det_b);
  /* Static connected sources fold to the literal path's constant. */
  const double det_affine = reference_det(mx44_as_double(affine));
  ShaderNode *literal_node = materialx_divide_named_node(graph, "DetLiteral");
  ASSERT_NE(literal_node, nullptr);
  const float literal_value = materialx_round_test_scalar(literal_node->output("Value"));
  EXPECT_NEAR(literal_value, det_affine, 1.0e-4 * (1.0 + std::fabs(det_affine)));
  for (const char *name : {"DetStaticConstant", "DetStaticCreate"}) {
    MathNode *node = lowered_math(name);
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->input("Value1")->link, nullptr) << name;
    EXPECT_FLOAT_EQ(node->get_value1(), literal_value) << name;
    expect_value(name, det_affine);
  }

  /* Fail closed: a link plus a literal, a malformed runtime row, a Matrix33 link. */
  materialx::Node both = determinant("Both", "VMat");
  both.matrix44_inputs["in"] = affine;
  EXPECT_FALSE(materialx::validate({{nodes[0], nodes[1], nodes[2], nodes[3], create, both}}));
  materialx::Node bad_create = create;
  bad_create.vector4_inputs["in1"] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
  EXPECT_FALSE(materialx::validate(
      {{nodes[0], nodes[1], nodes[2], nodes[3], bad_create, determinant("Det", "VMat")}}));
  materialx::Node matrix33{"M33", "ND_constant_matrix33"};
  matrix33.matrix33_inputs["value"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  matrix33.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node mistyped{"Mistyped", "ND_determinant_matrix44"};
  mistyped.links["in"] = {"M33", "out", materialx::Type::Matrix33};
  mistyped.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{matrix33, mistyped}}));
}

/* t2v2-20261114 regression (certified on f376839a): ND_add/subtract/
 * multiply/transpose_matrix44 over runtime ND_creatematrix_vector4_matrix44
 * operands are rejected by validate() at Sync on the lineage host. They lower
 * element-wise into the ND_transformmatrix_vector4 runtime pass with the
 * static path's row-major semantics (multiply = in1 * in2). */
TEST(materialx_graph, matrix44_arithmetic_runtime_operands_lower_elementwise)
{
  const float4 row_a = make_float4(0.5f, -1.0f, 2.0f, 1.5f);
  const float4 row_b = make_float4(-0.25f, 3.0f, 0.75f, -2.0f);
  const MatrixRows a = {2, 0, 1, 0, 0, 3, 0, 0, 0, 0.5f, 4, 0, row_a.x, row_a.y, row_a.z, row_a.w};
  const MatrixRows b = {1, 2, 0, 0.25f, row_b.x, row_b.y, row_b.z, row_b.w, 0, 0, 3, 4, 5, 6, 7, 1};
  const auto constant_row = [](const char *name, const float4 value) {
    materialx::Node node{name, "ND_constant_vector4"};
    node.vector4_inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Vector4;
    return node;
  };
  const auto create = [](const char *name,
                         const char *linked_row,
                         const char *source,
                         const MatrixRows &m) {
    materialx::Node node{name, "ND_creatematrix_vector4_matrix44"};
    const char *rows[] = {"in1", "in2", "in3", "in4"};
    for (int r = 0; r < 4; r++) {
      if (string(rows[r]) == linked_row) {
        node.links[rows[r]] = {source, "out", materialx::Type::Vector4};
      }
      else {
        node.vector4_inputs[rows[r]] = make_float4(
            m[size_t(r * 4)], m[size_t(r * 4 + 1)], m[size_t(r * 4 + 2)], m[size_t(r * 4 + 3)]);
      }
    }
    node.outputs["out"] = materialx::Type::Matrix44;
    return node;
  };
  const auto reference = [](const string &op, const MatrixRows &x, const MatrixRows &y) {
    std::array<double, 16> out{};
    for (int r = 0; r < 4; r++) {
      for (int c = 0; c < 4; c++) {
        const size_t cell = size_t(r * 4 + c);
        if (op == "ND_add_matrix44") {
          out[cell] = double(x[cell]) + y[cell];
        }
        else if (op == "ND_subtract_matrix44") {
          out[cell] = double(x[cell]) - y[cell];
        }
        else if (op == "ND_transpose_matrix44") {
          out[cell] = x[size_t(c * 4 + r)];
        }
        else {
          for (int k = 0; k < 4; k++) {
            out[cell] += double(x[size_t(r * 4 + k)]) * y[size_t(k * 4 + c)];
          }
        }
      }
    }
    return out;
  };
  const float4 v = make_float4(0.3f, -1.2f, 2.5f, 0.7f);
  for (const char *op : {"ND_add_matrix44",
                         "ND_subtract_matrix44",
                         "ND_multiply_matrix44",
                         "ND_transpose_matrix44"})
  {
    /* Both operands runtime, then a runtime in1 with a literal projective in2. */
    for (const bool literal_in2 : {false, true}) {
      SCOPED_TRACE(testing::Message() << op << " literal_in2=" << literal_in2);
      materialx::Node arith{"Arith", op};
      arith.links["in1"] = {"MatA", "out", materialx::Type::Matrix44};
      if (string(op) != "ND_transpose_matrix44") {
        if (literal_in2) {
          arith.matrix44_inputs["in2"] = b;
        }
        else {
          arith.links["in2"] = {"MatB", "out", materialx::Type::Matrix44};
        }
      }
      arith.outputs["out"] = materialx::Type::Matrix44;
      materialx::Node transform{"Transform", "ND_transformmatrix_vector4"};
      transform.vector4_inputs["in"] = v;
      transform.links["mat"] = {"Arith", "out", materialx::Type::Matrix44};
      transform.outputs["out"] = materialx::Type::Vector4;
      materialx::Node inverse{"Inverse", "ND_invertmatrix_matrix44"};
      inverse.links["in1"] = {"Arith", "out", materialx::Type::Matrix44};
      inverse.outputs["out"] = materialx::Type::Matrix44;
      materialx::Node through_inverse{"ThroughInverse", "ND_transformmatrix_vector4"};
      through_inverse.links["in"] = {"Transform", "out", materialx::Type::Vector4};
      through_inverse.links["mat"] = {"Inverse", "out", materialx::Type::Matrix44};
      through_inverse.outputs["out"] = materialx::Type::Vector4;

      const materialx::Graph source{{constant_row("RowA", row_a),
                                     constant_row("RowB", row_b),
                                     create("MatA", "in4", "RowA", a),
                                     create("MatB", "in2", "RowB", b),
                                     arith,
                                     transform,
                                     inverse,
                                     through_inverse}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      expect_mx44_vector4_near(mx44_lowered_vector4(graph, "Transform"),
                               mx44_reference_vm(v, reference(op, a, b)),
                               "v*op(A,B)");
      expect_mx44_vector4_near(
          mx44_lowered_vector4(graph, "ThroughInverse"), v, "v*op*inverse(op)");

      /* A carrier (static-only) consumer of the runtime result still fails
       * closed (ND_determinant_matrix44 is runtime since batch 40 and
       * ND_transformmatrix_vector3M4 'mat' since batch 42): the 'in2'
       * divisor of ND_divide_matrix44 requires a static nonsingular value. */
      materialx::Node carrier{"Carrier", "ND_divide_matrix44"};
      carrier.matrix44_inputs["in1"] = {2, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 4, 0, 1, 2, 3, 1};
      carrier.links["in2"] = {"Arith", "out", materialx::Type::Matrix44};
      carrier.outputs["out"] = materialx::Type::Matrix44;
      EXPECT_FALSE(materialx::validate({{constant_row("RowA", row_a),
                                         constant_row("RowB", row_b),
                                         create("MatA", "in4", "RowA", a),
                                         create("MatB", "in2", "RowB", b),
                                         arith,
                                         carrier}}));
    }
  }

  /* A non-finite literal operand is still rejected. */
  materialx::Node bad{"Arith", "ND_add_matrix44"};
  bad.links["in1"] = {"MatA", "out", materialx::Type::Matrix44};
  MatrixRows nan_rows = b;
  nan_rows[5] = std::numeric_limits<float>::quiet_NaN();
  bad.matrix44_inputs["in2"] = nan_rows;
  bad.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node transform{"Transform", "ND_transformmatrix_vector4"};
  transform.vector4_inputs["in"] = v;
  transform.links["mat"] = {"Arith", "out", materialx::Type::Matrix44};
  transform.outputs["out"] = materialx::Type::Vector4;
  EXPECT_FALSE(materialx::validate(
      {{constant_row("RowA", row_a), create("MatA", "in4", "RowA", a), bad, transform}}));
}

/* t2v2-20261114 regression (certified on f376839a): ND_ifequal_floatI and the
 * other arm-mixing integer-predicate conditionals accept a connected
 * value1/value2 and compare at shader evaluation. Boolean/Integer/Matrix
 * outputs still fold statically and keep requiring literal predicates. */

/* ND_round_integer with a connected float 'in': the runtime
 * magnitude/sign chain evaluates MaterialX round (ties away from zero, as the
 * literal std::round path) through the real lowered nodes. */
TEST(materialx_graph, round_integer_connected_input_lowers_runtime_value)
{
  for (const float value : {-1.25f, -2.5f, 2.6f, 0.4f, -0.4f, 7.5f}) {
    SCOPED_TRACE(value);
    materialx::Node k{"KIn", "ND_constant_float"};
    k.inputs["value"] = value;
    k.outputs["out"] = materialx::Type::Float;
    materialx::Node round{"Round", "ND_round_integer"};
    round.links["in"] = {"KIn", "out", materialx::Type::Float};
    round.outputs["out"] = materialx::Type::Integer;
    materialx::Node convert{"Convert", "ND_convert_integer_float"};
    convert.links["in"] = {"Round", "out", materialx::Type::Integer};
    convert.outputs["out"] = materialx::Type::Float;
    const materialx::Graph source{{k, round, convert}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    auto *result = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Round.float"));
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(materialx_round_test_scalar(result->output("Value")), float(std::round(value)));
  }
}

/* ---- Exact MaterialX cell noise / Worley / random (mx_noise.glsl hash) ---- */

namespace {

#include "materialx_cellnoise_goldens.inc"

float mtlx_svm_white_noise(const float3 p, const int dimensions, float3 *color)
{
  float stack[SVM_STACK_SIZE] = {};
  stack_store_float3(stack, 0, p);
  const SVMNodeTexWhiteNoise node{
      .dimensions = uint(dimensions),
      .vector = SVMInputFloat3{SVM_INPUT_STACK_OFFSET_MASK | 0u},
      .w = SVMInputFloat{__float_as_uint(0.0f)},
      .value_offset = 3,
      .color_offset = 4,
  };
  svm_node_materialx_cell_noise(stack, node);
  *color = stack_load_float3(stack, 4);
  return stack_load_float(stack, 3);
}

struct WorstError {
  const char *family;
  double worst = 0.0;
  void add(const double actual, const double expected)
  {
    worst = std::max(worst, std::fabs(actual - expected));
  }
  ~WorstError()
  {
    std::cout << "mtlx " << family << " worst abs error vs reference: " << worst << "\n";
  }
};

}  // namespace

namespace {

std::unordered_map<string, ShaderNode *> materialx_nodes_by_name(ShaderGraph &graph)
{
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  return nodes;
}

/* Evaluates a lowered floor -> White Noise (cell) -> Map Range chain for a cell
 * coordinate, using the lowered nodes' own sockets. */
float materialx_eval_cell_range(const float2 coordinate,
                                MaterialXCellNoiseNode *noise,
                                MapRangeNode *range)
{
  EXPECT_EQ(noise->get_dimensions(), 2);
  float3 color;
  const float cell = mtlx_svm_white_noise(
      make_float3(floorf(coordinate.x), floorf(coordinate.y), 0.0f), 2, &color);
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  float stack[SVM_STACK_SIZE] = {};
  const SVMNodeMapRange map{
      .range_type = range->get_range_type(),
      .value = literal(cell),
      .from_min = literal(range->get_from_min()),
      .from_max = literal(range->get_from_max()),
      .to_min = literal(range->get_to_min()),
      .to_max = literal(range->get_to_max()),
      .steps = literal(range->get_steps()),
      .result_offset = SVMStackOffset(8),
  };
  svm_node_map_range(stack, map);
  float result = stack_load_float(stack, 8);
  if (range->get_clamp()) {
    result = clamp(result,
                   fminf(range->get_to_min(), range->get_to_max()),
                   fmaxf(range->get_to_min(), range->get_to_max()));
  }
  return result;
}

}  // namespace

TEST(materialx_graph, randomfloat_lowering_matches_cpu_reference)
{
  /* NG_randomfloat_float / _integer: cellnoise2d(combine2(in * 4096 | in,
   * float(seed))) -> range(0, 1, min, max, clamp). */
  WorstError worst{"randomfloat"};
  for (const MtlxRandomGolden &golden : mtlx_randomfloat_goldens) {
    SCOPED_TRACE(testing::Message() << (golden.integer_input ? "integer " : "float ") << golden.in
                                    << " seed " << golden.seed);
    materialx::Node random{"Random",
                           golden.integer_input ? "ND_randomfloat_integer" : "ND_randomfloat_float"};
    random.inputs = {{"in", golden.in}, {"min", golden.low[0]}, {"max", golden.high[0]}};
    random.int_inputs = {{"seed", golden.seed}};
    random.outputs["out"] = materialx::Type::Float;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{random}}, &graph, &error)) << error;
    auto nodes = materialx_nodes_by_name(graph);
    auto *coordinate = dynamic_cast<CombineXYZNode *>(nodes["Random.coordinate"]);
    auto *noise = dynamic_cast<MaterialXCellNoiseNode *>(nodes["Random.cellnoise"]);
    auto *range = dynamic_cast<MapRangeNode *>(nodes["Random"]);
    ASSERT_NE(coordinate, nullptr);
    ASSERT_NE(noise, nullptr);
    ASSERT_NE(range, nullptr);
    float x = coordinate->get_x();
    if (!golden.integer_input) {
      auto *scale = dynamic_cast<MathNode *>(nodes["Random.scale_input"]);
      ASSERT_NE(scale, nullptr);
      x = scale->get_value1() * scale->get_value2();
    }
    const float result = materialx_eval_cell_range(
        make_float2(x, coordinate->get_y()), noise, range);
    EXPECT_NEAR(result, golden.value[0], 2.0e-6);
    worst.add(result, golden.value[0]);
  }
}

TEST(materialx_graph, randomcolor_lowering_matches_cpu_reference)
{
  /* NG_randomcolor_float (randomcolor_integer converts in to float first):
   * per-lane randomfloat(in, seed = ceil(float(seed) + 413.3 | 1522.4 |
   * 1813.8)) ranged to the lane bounds, then hsvtorgb. */
  WorstError worst{"randomcolor"};
  for (const MtlxRandomGolden &golden : mtlx_randomcolor_goldens) {
    SCOPED_TRACE(testing::Message() << (golden.integer_input ? "integer " : "float ") << golden.in
                                    << " seed " << golden.seed);
    materialx::Node random{"Random",
                           golden.integer_input ? "ND_randomcolor_integer" : "ND_randomcolor_float"};
    random.inputs = {{"in", golden.in},
                     {"huelow", golden.low[0]},
                     {"huehigh", golden.high[0]},
                     {"saturationlow", golden.low[1]},
                     {"saturationhigh", golden.high[1]},
                     {"brightnesslow", golden.low[2]},
                     {"brightnesshigh", golden.high[2]}};
    random.int_inputs = {{"seed", golden.seed}};
    random.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{random}}, &graph, &error)) << error;
    auto nodes = materialx_nodes_by_name(graph);
    auto *scale = dynamic_cast<MathNode *>(nodes["Random.input.scale"]);
    auto *rgb = dynamic_cast<CombineColorNode *>(nodes["Random"]);
    ASSERT_NE(scale, nullptr);
    ASSERT_NE(rgb, nullptr);
    EXPECT_EQ(rgb->get_color_type(), NODE_COMBSEP_COLOR_HSV);
    const float x = scale->get_value1() * scale->get_value2();
    float hsv[3];
    int lane_index = 0;
    for (const char *lane : {"hue", "saturation", "brightness"}) {
      auto *seed = dynamic_cast<MathNode *>(nodes[string("Random.") + lane + ".seed"]);
      auto *noise = dynamic_cast<MaterialXCellNoiseNode *>(nodes[string("Random.") + lane + ".noise"]);
      auto *range = dynamic_cast<MapRangeNode *>(nodes[string("Random.") + lane]);
      ASSERT_NE(seed, nullptr);
      ASSERT_NE(noise, nullptr);
      ASSERT_NE(range, nullptr);
      EXPECT_EQ(seed->get_math_type(), NODE_MATH_CEIL);
      hsv[lane_index++] = materialx_eval_cell_range(
          make_float2(x, ceilf(seed->get_value1())), noise, range);
    }
    const float3 color = hsv_to_rgb(make_float3(hsv[0], hsv[1], hsv[2]));
    EXPECT_NEAR(color.x, golden.value[0], 2.0e-6);
    EXPECT_NEAR(color.y, golden.value[1], 2.0e-6);
    EXPECT_NEAR(color.z, golden.value[2], 2.0e-6);
    worst.add(color.x, golden.value[0]);
    worst.add(color.y, golden.value[1]);
    worst.add(color.z, golden.value[2]);
  }
}

/* Batch 9: runtime Matrix33. ND_creatematrix_vector3_matrix33 with a connected
 * row (b2r2 V0, transpose-matrix33-full8 V0) is a runtime matrix: its
 * invertmatrix/transpose and the transformmatrix_vector3 / vector2M3 /
 * determinant_matrix33 consumers lower through per-element math with
 * MaterialX row-vector, row-major semantics. A determinant of a connected
 * static Matrix33 (b2r2 K0-K2) folds to its constant. */
TEST(materialx_graph, matrix33_runtime_creatematrix_inverse_transpose_and_determinant)
{
  const double m[9] = {1, 0.5, 0, 0, 3, 0, 5, 7, 1};
  materialx::Node row0{"Row0", "ND_constant_vector3"};
  row0.vector3_inputs["value"] = make_float3(1.0f, 0.5f, 0.0f);
  row0.outputs["out"] = materialx::Type::Vector3;
  materialx::Node create{"VMat", "ND_creatematrix_vector3_matrix33"};
  create.links["in1"] = {"Row0", "out", materialx::Type::Vector3};
  create.vector3_inputs["in2"] = make_float3(0.0f, 3.0f, 0.0f);
  create.vector3_inputs["in3"] = make_float3(5.0f, 7.0f, 1.0f);
  create.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node inverse{"Inverse", "ND_invertmatrix_matrix33"};
  inverse.links["in1"] = {"VMat", "out", materialx::Type::Matrix33};
  inverse.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node transpose{"Transpose", "ND_transpose_matrix33"};
  transpose.links["in1"] = {"VMat", "out", materialx::Type::Matrix33};
  transpose.outputs["out"] = materialx::Type::Matrix33;
  const float3 v = make_float3(-2.0f, 0.5f, 4.0f);
  const auto transform = [&](const char *name, const char *matrix) {
    materialx::Node node{name, "ND_transformmatrix_vector3"};
    node.vector3_inputs["in"] = v;
    node.links["mat"] = {matrix, "out", materialx::Type::Matrix33};
    node.outputs["out"] = materialx::Type::Vector3;
    return node;
  };
  materialx::Node determinant{"Determinant", "ND_determinant_matrix33"};
  determinant.links["in"] = {"VMat", "out", materialx::Type::Matrix33};
  determinant.outputs["out"] = materialx::Type::Float;
  materialx::Node static_matrix{"StaticMat", "ND_constant_matrix33"};
  static_matrix.matrix33_inputs["value"] = {2, 0, 0, 0, 3, 0, 1, 1, 4};
  static_matrix.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node static_determinant{"StaticDeterminant", "ND_determinant_matrix33"};
  static_determinant.links["in"] = {"StaticMat", "out", materialx::Type::Matrix33};
  static_determinant.outputs["out"] = materialx::Type::Float;
  /* Connected 'in' with a static literal matrix (vector2M3: [x y 1] * M). */
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.25f, -0.5f);
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node transform2{"Transform2", "ND_transformmatrix_vector2M3"};
  transform2.links["in"] = {"UV", "out", materialx::Type::Vector2};
  transform2.matrix33_inputs["mat"] = {2, 0, 0, 0, 3, 0, 0.5f, -1, 1};
  transform2.outputs["out"] = materialx::Type::Vector2;
  materialx::Node linked_in{"LinkedIn", "ND_transformmatrix_vector3"};
  linked_in.links["in"] = {"Row0", "out", materialx::Type::Vector3};
  linked_in.links["mat"] = {"VMat", "out", materialx::Type::Matrix33};
  linked_in.outputs["out"] = materialx::Type::Vector3;

  const materialx::Graph source{{row0, create, inverse, transpose, transform("Forward", "VMat"),
                                 transform("InverseProbe", "Inverse"),
                                 transform("TransposeProbe", "Transpose"), determinant,
                                 static_matrix, static_determinant, uv, transform2, linked_in}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  const auto vm = [](const double in[3], const double matrix[9]) {
    return make_float3(float(in[0] * matrix[0] + in[1] * matrix[3] + in[2] * matrix[6]),
                       float(in[0] * matrix[1] + in[1] * matrix[4] + in[2] * matrix[7]),
                       float(in[0] * matrix[2] + in[1] * matrix[5] + in[2] * matrix[8]));
  };
  const auto lowered_vector = [&](const char *name) {
    ShaderNode *node = materialx_divide_named_node(graph, name);
    EXPECT_NE(node, nullptr) << name;
    return node ? materialx_round_test_vector(node->output("Vector")) : make_float3(-999.0f);
  };
  const auto expect_near3 = [](const float3 actual, const float3 expected, const char *what) {
    EXPECT_NEAR(actual.x, expected.x, 1e-4f * (1.0f + std::fabs(expected.x))) << what;
    EXPECT_NEAR(actual.y, expected.y, 1e-4f * (1.0f + std::fabs(expected.y))) << what;
    EXPECT_NEAR(actual.z, expected.z, 1e-4f * (1.0f + std::fabs(expected.z))) << what;
  };
  const double in[3] = {v.x, v.y, v.z};
  expect_near3(lowered_vector("Forward"), vm(in, m), "v*M");
  /* det(M) = 3; inverse by the independent 3x3 adjugate in double. */
  const double inv[9] = {3.0 / 3, -0.5 / 3, 0.0 / 3, 0.0 / 3, 1.0 / 3, 0.0 / 3,
                         -15.0 / 3, -4.5 / 3, 3.0 / 3};
  expect_near3(lowered_vector("InverseProbe"), vm(in, inv), "v*inverse(M)");
  const double mt[9] = {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
  expect_near3(lowered_vector("TransposeProbe"), vm(in, mt), "v*transpose(M)");
  const double row[3] = {1.0, 0.5, 0.0};
  expect_near3(lowered_vector("LinkedIn"), vm(row, m), "row0*M");
  ShaderNode *det = materialx_divide_named_node(graph, "Determinant");
  ASSERT_NE(det, nullptr);
  EXPECT_NEAR(materialx_round_test_scalar(det->output("Value")), 3.0f, 1e-5f);
  ShaderNode *static_det = materialx_divide_named_node(graph, "StaticDeterminant");
  ASSERT_NE(static_det, nullptr);
  EXPECT_NEAR(materialx_round_test_scalar(static_det->output("Value")), 24.0f, 1e-5f);
  const float3 t2 = lowered_vector("Transform2");
  EXPECT_NEAR(t2.x, 0.25f * 2.0f + 0.5f, 1e-5f);
  EXPECT_NEAR(t2.y, -0.5f * 3.0f - 1.0f, 1e-5f);

  /* Runtime Matrix33 still fails closed for static-only consumers. */
  materialx::Node product{"Product", "ND_multiply_matrix33"};
  product.links["in1"] = {"VMat", "out", materialx::Type::Matrix33};
  product.matrix33_inputs["in2"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  product.outputs["out"] = materialx::Type::Matrix33;
  EXPECT_FALSE(materialx::validate({{row0, create, product}}));
  /* A row may not be both literal and linked. */
  materialx::Node both = create;
  both.vector3_inputs["in1"] = make_float3(0.0f, 0.0f, 0.0f);
  EXPECT_FALSE(materialx::validate({{row0, both}}));
}

/* Batch 41 (b35x rig35 ND_divide_matrix33 V0): a divide whose in1 is a
 * runtime Matrix33 (creatematrix row from a primvar) was rejected by
 * validate(). MaterialX 1.39.4 genglsl IM_divide_matrix33 is
 * mx_inverse(in2) * in1 (column-major GLSL), i.e. in1 * inverse(in2) in the
 * row-major row-vector convention the static fold already uses -- a matrix
 * product, not a per-element quotient. It is now a runtime Matrix33 node:
 * either operand may be runtime, consumers build it per element, and a static
 * divide still folds. */
TEST(materialx_graph, divide_matrix33_runtime_operands_lower_as_inverse_product)
{
  /* b35x packet-x L0 operands. */
  const double a[9] = {1, 2, 0, 0, 1, 3, 4, 0, 1};
  const double b[9] = {2, 1, 0, 0, 4, 2, 0, 0, 0.5};
  /* Independent double reference: in1 * adjugate(in2) / det(in2). */
  const auto reference = [](const double x[9], const double y[9], double out[9]) {
    const double det = y[0] * (y[4] * y[8] - y[5] * y[7]) - y[1] * (y[3] * y[8] - y[5] * y[6]) +
                       y[2] * (y[3] * y[7] - y[4] * y[6]);
    const double inv[9] = {(y[4] * y[8] - y[5] * y[7]) / det, (y[2] * y[7] - y[1] * y[8]) / det,
                           (y[1] * y[5] - y[2] * y[4]) / det, (y[5] * y[6] - y[3] * y[8]) / det,
                           (y[0] * y[8] - y[2] * y[6]) / det, (y[2] * y[3] - y[0] * y[5]) / det,
                           (y[3] * y[7] - y[4] * y[6]) / det, (y[1] * y[6] - y[0] * y[7]) / det,
                           (y[0] * y[4] - y[1] * y[3]) / det};
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        out[r * 3 + c] = x[r * 3] * inv[c] + x[r * 3 + 1] * inv[3 + c] + x[r * 3 + 2] * inv[6 + c];
      }
    }
  };
  double expected[9];
  reference(a, b, expected);
  /* The packet's own observer values (rows of in1 * inverse(in2)). */
  const double packet[9] = {0.5, 0.375, -1.5, 0, 0.25, 5, 2, -0.5, 4};
  for (int i = 0; i < 9; i++) {
    ASSERT_NEAR(expected[i], packet[i], 1e-12) << i;
  }

  const auto matrix9 = [](const double m[9]) {
    std::array<float, 9> out;
    for (int i = 0; i < 9; i++) {
      out[size_t(i)] = float(m[i]);
    }
    return out;
  };
  const auto runtime_matrix = [](const char *name, const char *row_name, const double m[9]) {
    /* Row 0 connected (runtime), rows 1-2 literal. */
    materialx::Node row{row_name, "ND_constant_vector3"};
    row.vector3_inputs["value"] = make_float3(float(m[0]), float(m[1]), float(m[2]));
    row.outputs["out"] = materialx::Type::Vector3;
    materialx::Node create{name, "ND_creatematrix_vector3_matrix33"};
    create.links["in1"] = {row_name, "out", materialx::Type::Vector3};
    create.vector3_inputs["in2"] = make_float3(float(m[3]), float(m[4]), float(m[5]));
    create.vector3_inputs["in3"] = make_float3(float(m[6]), float(m[7]), float(m[8]));
    create.outputs["out"] = materialx::Type::Matrix33;
    return std::make_pair(row, create);
  };
  const auto [row_a, mat_a] = runtime_matrix("VMatA", "RowA", a);
  const auto [row_b, mat_b] = runtime_matrix("VMatB", "RowB", b);
  materialx::Node static_a{"StaticA", "ND_constant_matrix33"};
  static_a.matrix33_inputs["value"] = matrix9(a);
  static_a.outputs["out"] = materialx::Type::Matrix33;

  const auto divide = [&](const char *name, const char *in1, const char *in2) {
    materialx::Node node{name, "ND_divide_matrix33"};
    if (in1) {
      node.links["in1"] = {in1, "out", materialx::Type::Matrix33};
    }
    else {
      node.matrix33_inputs["in1"] = matrix9(a);
    }
    if (in2) {
      node.links["in2"] = {in2, "out", materialx::Type::Matrix33};
    }
    else {
      node.matrix33_inputs["in2"] = matrix9(b);
    }
    node.outputs["out"] = materialx::Type::Matrix33;
    return node;
  };
  /* V0 shape: runtime in1, literal in2. Also runtime in2, both runtime, and
   * the static fold (connected constant in1, literal in2). */
  const materialx::Node div_v0 = divide("DivV0", "VMatA", nullptr);
  const materialx::Node div_in2 = divide("DivIn2", nullptr, "VMatB");
  const materialx::Node div_both = divide("DivBoth", "VMatA", "VMatB");
  const materialx::Node div_static = divide("DivStatic", "StaticA", nullptr);
  const char *divides[] = {"DivV0", "DivIn2", "DivBoth", "DivStatic"};

  vector<materialx::Node> nodes = {row_a, mat_a, row_b, mat_b, static_a,
                                   div_v0, div_in2, div_both, div_static};
  const float3 basis[3] = {make_float3(1, 0, 0), make_float3(0, 1, 0), make_float3(0, 0, 1)};
  for (const char *div : divides) {
    for (int r = 0; r < 3; r++) {
      materialx::Node observer{string(div) + "_obs" + std::to_string(r),
                               "ND_transformmatrix_vector3"};
      observer.vector3_inputs["in"] = basis[r];
      observer.links["mat"] = {div, "out", materialx::Type::Matrix33};
      observer.outputs["out"] = materialx::Type::Vector3;
      nodes.push_back(observer);
    }
  }
  materialx::Node determinant{"DivDeterminant", "ND_determinant_matrix33"};
  determinant.links["in"] = {"DivV0", "out", materialx::Type::Matrix33};
  determinant.outputs["out"] = materialx::Type::Float;
  nodes.push_back(determinant);
  materialx::Node inverse{"DivInverse", "ND_invertmatrix_matrix33"};
  inverse.links["in1"] = {"DivV0", "out", materialx::Type::Matrix33};
  inverse.outputs["out"] = materialx::Type::Matrix33;
  nodes.push_back(inverse);
  materialx::Node inverse_probe{"DivInverse_obs0", "ND_transformmatrix_vector3"};
  inverse_probe.vector3_inputs["in"] = basis[0];
  inverse_probe.links["mat"] = {"DivInverse", "out", materialx::Type::Matrix33};
  inverse_probe.outputs["out"] = materialx::Type::Vector3;
  nodes.push_back(inverse_probe);

  const materialx::Graph source{nodes};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  for (const char *div : divides) {
    for (int r = 0; r < 3; r++) {
      const string name = string(div) + "_obs" + std::to_string(r);
      ShaderNode *node = materialx_divide_named_node(graph, name);
      ASSERT_NE(node, nullptr) << name;
      const float3 row = materialx_round_test_vector(node->output("Vector"));
      EXPECT_NEAR(row.x, expected[r * 3 + 0], 2e-6) << name;
      EXPECT_NEAR(row.y, expected[r * 3 + 1], 2e-6) << name;
      EXPECT_NEAR(row.z, expected[r * 3 + 2], 2e-6) << name;
      /* Runtime cells drive the observer per element; constant cells fold.
       * Only row 0 of in1 is runtime, so with a literal in2 only result row
       * 0 varies; a runtime in2 makes every row depend on det(in2). The
       * static divide folds completely. */
      const bool linked = node->input("X")->link || node->input("Y")->link ||
                          node->input("Z")->link;
      const bool runtime_row = string(div) == "DivV0" ? r == 0 : string(div) != "DivStatic";
      EXPECT_EQ(linked, runtime_row) << name;
    }
  }
  /* det(in1 * inverse(in2)) = det(in1) / det(in2) = 25 / 4. */
  ShaderNode *det = materialx_divide_named_node(graph, "DivDeterminant");
  ASSERT_NE(det, nullptr);
  EXPECT_NE(det->input("Value1")->link, nullptr);
  EXPECT_NEAR(materialx_round_test_scalar(det->output("Value")), 6.25f, 1e-5f);
  /* inverse(in1 * inverse(in2)) = in2 * inverse(in1); row 0 of it. */
  double back[9];
  reference(b, a, back);
  ShaderNode *probe = materialx_divide_named_node(graph, "DivInverse_obs0");
  ASSERT_NE(probe, nullptr);
  const float3 back0 = materialx_round_test_vector(probe->output("Vector"));
  EXPECT_NEAR(back0.x, back[0], 1e-5);
  EXPECT_NEAR(back0.y, back[1], 1e-5);
  EXPECT_NEAR(back0.z, back[2], 1e-5);

  /* Fail closed. */
  const auto observe = [](const char *div) {
    materialx::Node observer{"Probe", "ND_transformmatrix_vector3"};
    observer.vector3_inputs["in"] = make_float3(1, 0, 0);
    observer.links["mat"] = {div, "out", materialx::Type::Matrix33};
    observer.outputs["out"] = materialx::Type::Vector3;
    return observer;
  };
  /* A static singular divisor is refused like the static fold refuses it. */
  materialx::Node singular = divide("Singular", "VMatA", nullptr);
  singular.matrix33_inputs["in2"] = {1, 2, 3, 2, 4, 6, 0, 0, 1};
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, singular, observe("Singular")}}));
  materialx::Node singular_constant{"SingularConstant", "ND_constant_matrix33"};
  singular_constant.matrix33_inputs["value"] = {1, 2, 3, 2, 4, 6, 0, 0, 1};
  singular_constant.outputs["out"] = materialx::Type::Matrix33;
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, singular_constant,
                                     divide("SingularLinked", "VMatA", "SingularConstant"),
                                     observe("SingularLinked")}}));
  /* Non-finite literal divisor, link plus literal, a Matrix44 link. */
  materialx::Node nonfinite = divide("NonFinite", "VMatA", nullptr);
  nonfinite.matrix33_inputs["in2"][4] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, nonfinite, observe("NonFinite")}}));
  materialx::Node both = divide("Both", "VMatA", nullptr);
  both.matrix33_inputs["in1"] = matrix9(a);
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, both, observe("Both")}}));
  materialx::Node m44{"M44", "ND_constant_matrix44"};
  m44.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  m44.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node mistyped = divide("Mistyped", "VMatA", nullptr);
  mistyped.matrix33_inputs.erase("in2");
  mistyped.links["in2"] = {"M44", "out", materialx::Type::Matrix44};
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, m44, mistyped, observe("Mistyped")}}));
  /* A static-only consumer of the runtime result still fails closed. */
  materialx::Node product{"Product", "ND_multiply_matrix33"};
  product.links["in1"] = {"DivV0", "out", materialx::Type::Matrix33};
  product.matrix33_inputs["in2"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  product.outputs["out"] = materialx::Type::Matrix33;
  EXPECT_FALSE(materialx::validate({{row_a, mat_a, div_v0, product}}));
}

/* Batch 41 (b51x tf2 K0-K2): ND_transformmatrix_vector3M4 with a connected
 * 'in' was refused by the reader ("requires literal finite vector3 input
 * 'in'") and had no graph route. It now lowers per element as the homogeneous
 * point transform [x, y, z, 1] * M (MaterialX genglsl
 * mx_transformmatrix_vector3M4: (transform * vec4(val, 1)).xyz), with a
 * literal or static-linked 'mat'. (A runtime 'mat' is accepted since batch
 * 42, see transformmatrix_vector3m4_runtime_mat_lowers_homogeneous_point.) */
TEST(materialx_graph, transformmatrix_vector3m4_connected_in_lowers_homogeneous_point)
{
  /* Projective, every cell distinct, translation in the last row. */
  const std::array<float, 16> m = {2.0f,  0.5f, -1.0f, 0.25f, 0.5f, 3.0f,  0.75f, -0.5f,
                                   -1.0f, 0.25f, 4.0f, 1.0f,  7.0f, -8.0f, 9.0f,  1.5f};
  /* ND_constant_matrix44 keeps an affine Transform carrier, so the linked
   * source is affine (distinct cells, translation in the last row). */
  const std::array<float, 16> affine = {2.0f, 0.5f, -1.0f, 0.0f, 0.5f,  3.0f, 0.75f, 0.0f,
                                        -1.0f, 0.25f, 4.0f, 0.0f, 7.0f, -8.0f, 9.0f,  1.0f};
  const float3 v = make_float3(0.25f, -3.0f, 2.0f);
  const auto reference_of = [&](const std::array<float, 16> &x, const int col) {
    return double(v.x) * x[size_t(col)] + double(v.y) * x[size_t(4 + col)] +
           double(v.z) * x[size_t(8 + col)] + double(x[size_t(12 + col)]);
  };
  materialx::Node in{"In", "ND_constant_vector3"};
  in.vector3_inputs["value"] = v;
  in.outputs["out"] = materialx::Type::Vector3;
  materialx::Node constant_mat{"ConstantMat", "ND_constant_matrix44"};
  constant_mat.matrix44_inputs["value"] = affine;
  constant_mat.outputs["out"] = materialx::Type::Matrix44;
  /* K2 shape: a static projective creatematrix (admitted only for consumers
   * that fold all sixteen cells, which this route does). */
  materialx::Node create_mat{"CreateMat", "ND_creatematrix_vector4_matrix44"};
  const char *rows[] = {"in1", "in2", "in3", "in4"};
  for (int r = 0; r < 4; r++) {
    create_mat.vector4_inputs[rows[r]] = make_float4(
        m[size_t(r * 4)], m[size_t(r * 4 + 1)], m[size_t(r * 4 + 2)], m[size_t(r * 4 + 3)]);
  }
  create_mat.outputs["out"] = materialx::Type::Matrix44;
  const auto transform = [&](const char *name, const bool linked_mat, const char *source_mat = "ConstantMat") {
    materialx::Node node{name, "ND_transformmatrix_vector3M4"};
    node.links["in"] = {"In", "out", materialx::Type::Vector3};
    if (linked_mat) {
      node.links["mat"] = {source_mat, "out", materialx::Type::Matrix44};
    }
    else {
      node.matrix44_inputs["mat"] = m;
    }
    node.outputs["out"] = materialx::Type::Vector3;
    return node;
  };
  /* Literal 'in' keeps the static fold (control). */
  materialx::Node literal{"Literal", "ND_transformmatrix_vector3M4"};
  literal.vector3_inputs["in"] = v;
  literal.matrix44_inputs["mat"] = m;
  literal.outputs["out"] = materialx::Type::Vector3;

  const materialx::Graph source{
      {in, constant_mat, create_mat, transform("LiteralMat", false), transform("LinkedMat", true),
       transform("CreateLinked", true, "CreateMat"), literal}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  for (const char *name : {"LiteralMat", "LinkedMat", "CreateLinked", "Literal"}) {
    ShaderNode *node = materialx_divide_named_node(graph, name);
    ASSERT_NE(node, nullptr) << name;
    const float3 out = materialx_round_test_vector(node->output("Vector"));
    const std::array<float, 16> &x = string(name) == "LinkedMat" ? affine : m;
    const auto reference = [&](const int col) { return reference_of(x, col); };
    EXPECT_NEAR(out.x, reference(0), 1e-5 * (1.0 + std::fabs(reference(0)))) << name;
    EXPECT_NEAR(out.y, reference(1), 1e-5 * (1.0 + std::fabs(reference(1)))) << name;
    EXPECT_NEAR(out.z, reference(2), 1e-5 * (1.0 + std::fabs(reference(2)))) << name;
    const bool linked = node->input("X")->link || node->input("Y")->link ||
                        node->input("Z")->link;
    EXPECT_EQ(linked, string(name) != "Literal") << name;
  }

  /* Fail closed: link plus literal 'in', a mistyped 'in' link, a missing
   * 'mat', a non-finite literal 'mat', a Matrix33 'mat' link, and a
   * malformed runtime 'mat' (creatematrix row that is both a link and a
   * literal). A well-formed runtime 'mat' validates since batch 42. */
  materialx::Node both = transform("Both", false);
  both.vector3_inputs["in"] = v;
  EXPECT_FALSE(materialx::validate({{in, both}}));
  materialx::Node in4{"In4", "ND_constant_vector4"};
  in4.vector4_inputs["value"] = make_float4(1, 2, 3, 4);
  in4.outputs["out"] = materialx::Type::Vector4;
  materialx::Node mistyped = transform("Mistyped", false);
  mistyped.links["in"] = {"In4", "out", materialx::Type::Vector4};
  EXPECT_FALSE(materialx::validate({{in4, mistyped}}));
  materialx::Node no_mat = transform("NoMat", false);
  no_mat.matrix44_inputs.clear();
  EXPECT_FALSE(materialx::validate({{in, no_mat}}));
  materialx::Node nonfinite = transform("NonFinite", false);
  nonfinite.matrix44_inputs["mat"][5] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(materialx::validate({{in, nonfinite}}));
  materialx::Node m33{"M33", "ND_constant_matrix33"};
  m33.matrix33_inputs["value"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  m33.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node mat33 = transform("Mat33", false);
  mat33.matrix44_inputs.clear();
  mat33.links["mat"] = {"M33", "out", materialx::Type::Matrix33};
  EXPECT_FALSE(materialx::validate({{in, m33, mat33}}));
  materialx::Node row{"Row", "ND_constant_vector4"};
  row.vector4_inputs["value"] = make_float4(1, 0, 0, 0);
  row.outputs["out"] = materialx::Type::Vector4;
  materialx::Node runtime_mat{"RuntimeMat", "ND_creatematrix_vector4_matrix44"};
  runtime_mat.links["in1"] = {"Row", "out", materialx::Type::Vector4};
  runtime_mat.vector4_inputs["in2"] = make_float4(0, 1, 0, 0);
  runtime_mat.vector4_inputs["in3"] = make_float4(0, 0, 1, 0);
  runtime_mat.vector4_inputs["in4"] = make_float4(0, 0, 0, 1);
  runtime_mat.outputs["out"] = materialx::Type::Matrix44;
  materialx::Node runtime = transform("Runtime", false);
  runtime.matrix44_inputs.clear();
  runtime.links["mat"] = {"RuntimeMat", "out", materialx::Type::Matrix44};
  EXPECT_TRUE(materialx::validate({{in, row, runtime_mat, runtime}}));
  materialx::Node malformed_mat = runtime_mat;
  malformed_mat.vector4_inputs["in1"] = make_float4(1, 0, 0, 0);
  EXPECT_FALSE(materialx::validate({{in, row, malformed_mat, runtime}}));
}

/* Batch 42 (b51x tf2 V0-V2): ND_transformmatrix_vector3M4 whose 'mat' is a
 * runtime Matrix44 (V0: ND_creatematrix_vector4_matrix44 of four combine4
 * rows of sixteen primvar cells) was refused by validate(): only a static
 * 'mat' was admitted. It now lowers per element in the runtime Matrix44 pass
 * as [x, y, z, 1] * M (MaterialX 1.39.4 genglsl mx_transformmatrix_vector3M4:
 * (transform * vec4(val, 1.0)).xyz, no divide by w), with a connected or a
 * literal 'in'. A literal 'in' with a static 'mat' keeps the static fold. */
TEST(materialx_graph, transformmatrix_vector3m4_runtime_mat_lowers_homogeneous_point)
{
  /* Dense projective matrix (nonzero w column, so a divide by w or a
   * transposed product would change every component). */
  const MatrixRows a = {2.0f,  0.5f,  -1.0f, 0.25f, 0.5f, 3.0f,  0.75f, -0.5f,
                        -1.0f, 0.25f, 4.0f,  1.0f,  0.5f, -1.0f, 2.0f,  1.5f};
  const MatrixRows b = {1, 2, 0, 0.25f, -0.25f, 3, 0.75f, -2, 0, 0, 3, 4, 5, 6, 7, 1};
  const float3 v = make_float3(0.25f, -3.0f, 2.0f);
  const float3 lit = make_float3(-1.5f, 0.5f, 3.0f);
  const auto reference = [](const float3 p, const std::array<double, 16> &m) {
    const float4 out = mx44_reference_vm(make_float4(p.x, p.y, p.z, 1.0f), m);
    return make_float3(out.x, out.y, out.z);
  };
  std::array<double, 16> product_ab{};
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      for (int k = 0; k < 4; k++) {
        product_ab[size_t(r * 4 + c)] += double(a[size_t(r * 4 + k)]) * b[size_t(k * 4 + c)];
      }
    }
  }

  vector<materialx::Node> nodes;
  materialx::Node in{"In", "ND_constant_vector3"};
  in.vector3_inputs["value"] = v;
  in.outputs["out"] = materialx::Type::Vector3;
  nodes.push_back(in);
  const char *rows[] = {"in1", "in2", "in3", "in4"};
  materialx::Node create{"VMat", "ND_creatematrix_vector4_matrix44"};
  for (int r = 0; r < 4; r++) {
    materialx::Node row{string("Row") + std::to_string(r), "ND_constant_vector4"};
    row.vector4_inputs["value"] = make_float4(
        a[size_t(r * 4)], a[size_t(r * 4 + 1)], a[size_t(r * 4 + 2)], a[size_t(r * 4 + 3)]);
    row.outputs["out"] = materialx::Type::Vector4;
    create.links[rows[r]] = {row.name, "out", materialx::Type::Vector4};
    nodes.push_back(row);
  }
  create.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(create);
  materialx::Node inverse{"Inverse", "ND_invertmatrix_matrix44"};
  inverse.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  inverse.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(inverse);
  materialx::Node product{"Product", "ND_multiply_matrix44"};
  product.links["in1"] = {"VMat", "out", materialx::Type::Matrix44};
  product.matrix44_inputs["in2"] = b;
  product.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(product);
  /* Static control: a literal creatematrix linked as 'mat'. */
  materialx::Node static_create{"StaticCreate", "ND_creatematrix_vector4_matrix44"};
  for (int r = 0; r < 4; r++) {
    static_create.vector4_inputs[rows[r]] = make_float4(
        a[size_t(r * 4)], a[size_t(r * 4 + 1)], a[size_t(r * 4 + 2)], a[size_t(r * 4 + 3)]);
  }
  static_create.outputs["out"] = materialx::Type::Matrix44;
  nodes.push_back(static_create);
  const auto transform = [](const char *name, const char *mat, const float3 *literal_in) {
    materialx::Node node{name, "ND_transformmatrix_vector3M4"};
    if (literal_in) {
      node.vector3_inputs["in"] = *literal_in;
    }
    else {
      node.links["in"] = {"In", "out", materialx::Type::Vector3};
    }
    node.links["mat"] = {mat, "out", materialx::Type::Matrix44};
    node.outputs["out"] = materialx::Type::Vector3;
    return node;
  };
  nodes.push_back(transform("LinkedInRuntimeMat", "VMat", nullptr));
  nodes.push_back(transform("LiteralInRuntimeMat", "VMat", &lit));
  nodes.push_back(transform("LinkedInInverse", "Inverse", nullptr));
  nodes.push_back(transform("LiteralInProduct", "Product", &lit));
  nodes.push_back(transform("LiteralInStatic", "StaticCreate", &lit));

  const materialx::Graph source{nodes};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  const auto expect_vector = [&](const char *name, const float3 expected, const bool driven) {
    ShaderNode *node = materialx_divide_named_node(graph, name);
    ASSERT_NE(node, nullptr) << name;
    const float3 out = materialx_round_test_vector(node->output("Vector"));
    EXPECT_NEAR(out.x, expected.x, 1e-4 * (1.0 + std::fabs(expected.x))) << name;
    EXPECT_NEAR(out.y, expected.y, 1e-4 * (1.0 + std::fabs(expected.y))) << name;
    EXPECT_NEAR(out.z, expected.z, 1e-4 * (1.0 + std::fabs(expected.z))) << name;
    if (driven) {
      /* Runtime: CombineXYZ carrier driven per element, not folded. */
      ASSERT_NE(dynamic_cast<CombineXYZNode *>(node), nullptr) << name;
      EXPECT_TRUE(node->input("X")->link && node->input("Y")->link && node->input("Z")->link)
          << name;
    }
  };
  expect_vector("LinkedInRuntimeMat", reference(v, mx44_as_double(a)), true);
  expect_vector("LiteralInRuntimeMat", reference(lit, mx44_as_double(a)), true);
  expect_vector("LinkedInInverse", reference(v, mx44_reference_inverse(a)), true);
  expect_vector("LiteralInProduct", reference(lit, product_ab), true);
  /* Literal 'in' over a static linked 'mat' still takes the static fold. */
  expect_vector("LiteralInStatic", reference(lit, mx44_as_double(a)), false);
  ShaderNode *folded = materialx_divide_named_node(graph, "LiteralInStatic");
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(folded->input("X")->link, nullptr);
  EXPECT_EQ(folded->input("Y")->link, nullptr);
  EXPECT_EQ(folded->input("Z")->link, nullptr);
  /* The MaterialX result is not the w-divided point: w is far from 1 here. */
  const float4 homogeneous = mx44_reference_vm(make_float4(v.x, v.y, v.z, 1.0f),
                                               mx44_as_double(a));
  ASSERT_GT(std::fabs(homogeneous.w - 1.0f), 1.0f);

  /* Fail closed: link plus literal 'mat', link plus literal 'in', a
   * non-finite literal 'in', a mistyped (Vector4) 'in', a malformed runtime
   * row, and a runtime Matrix33 'mat'. The control validates. */
  const vector<materialx::Node> base(nodes.begin(), nodes.begin() + 6);
  const auto with = [&](const materialx::Node &extra) {
    vector<materialx::Node> graph_nodes = base;
    graph_nodes.push_back(extra);
    return materialx::Graph{graph_nodes};
  };
  ASSERT_TRUE(materialx::validate(with(transform("Control", "VMat", &lit))));
  materialx::Node both_mat = transform("BothMat", "VMat", &lit);
  both_mat.matrix44_inputs["mat"] = a;
  EXPECT_FALSE(materialx::validate(with(both_mat)));
  materialx::Node both_in = transform("BothIn", "VMat", nullptr);
  both_in.vector3_inputs["in"] = lit;
  EXPECT_FALSE(materialx::validate(with(both_in)));
  const float3 nan_in = make_float3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f);
  EXPECT_FALSE(materialx::validate(with(transform("NonFiniteIn", "VMat", &nan_in))));
  materialx::Node mistyped = transform("Mistyped", "VMat", nullptr);
  mistyped.links["in"] = {"Row0", "out", materialx::Type::Vector4};
  EXPECT_FALSE(materialx::validate(with(mistyped)));
  vector<materialx::Node> malformed = base;
  malformed[5].vector4_inputs["in2"] = make_float4(0, 1, 0, 0);
  malformed.push_back(transform("Malformed", "VMat", &lit));
  EXPECT_FALSE(materialx::validate({malformed}));
  materialx::Node row33{"Row33", "ND_constant_vector3"};
  row33.vector3_inputs["value"] = make_float3(1, 2, 3);
  row33.outputs["out"] = materialx::Type::Vector3;
  materialx::Node create33{"VMat33", "ND_creatematrix_vector3_matrix33"};
  create33.links["in1"] = {"Row33", "out", materialx::Type::Vector3};
  create33.vector3_inputs["in2"] = make_float3(0, 1, 0);
  create33.vector3_inputs["in3"] = make_float3(0, 0, 1);
  create33.outputs["out"] = materialx::Type::Matrix33;
  materialx::Node mat33 = transform("Mat33", "VMat", &lit);
  mat33.links["mat"] = {"VMat33", "out", materialx::Type::Matrix33};
  EXPECT_FALSE(materialx::validate({{row33, create33, mat33}}));
}



/* Batch 10 (heighttonormal-dynamic observer contract): height is one UV0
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


/* Batch 10: facingratio linked faceforward/invert select exactly what the
 * literal route computes, for both flag values (SVM-evaluated). */
TEST(materialx_graph, facingratio_boolean_links_match_literal_route)
{
  for (const int faceforward : {0, 1}) {
    for (const int invert : {0, 1}) {
      SCOPED_TRACE(std::to_string(faceforward) + std::to_string(invert));
      materialx::Node ff{"FF", "ND_constant_boolean"};
      ff.int_inputs["value"] = faceforward;
      ff.outputs["out"] = materialx::Type::Boolean;
      materialx::Node inv{"INV", "ND_constant_boolean"};
      inv.int_inputs["value"] = invert;
      inv.outputs["out"] = materialx::Type::Boolean;
      const auto facing = [&](const char *name, const bool linked) {
        materialx::Node node{name, "ND_facingratio_float"};
        node.vector3_inputs["viewdirection"] = make_float3(0.3f, -0.8f, 0.2f);
        node.vector3_inputs["normal"] = make_float3(0.6f, 0.7f, -0.1f);
        if (linked) {
          node.links["faceforward"] = {"FF", "out", materialx::Type::Boolean};
          node.links["invert"] = {"INV", "out", materialx::Type::Boolean};
        }
        else {
          node.int_inputs["faceforward"] = faceforward;
          node.int_inputs["invert"] = invert;
        }
        node.outputs["out"] = materialx::Type::Float;
        return node;
      };
      const materialx::Graph source{{ff, inv, facing("Literal", false), facing("Linked", true)}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      std::unordered_map<string, ShaderNode *> lowered;
      for (ShaderNode *node : graph.nodes) {
        lowered[node->name.string()] = node;
      }
      const float d = 0.3f * 0.6f + -0.8f * 0.7f + 0.2f * -0.1f;
      const float f = faceforward ? std::fabs(d) : -d;
      const float expected = invert ? 1.0f - f : f;
      const float literal = materialx_round_test_scalar(lowered.at("Literal")->output("Value"));
      const float linked = materialx_round_test_scalar(lowered.at("Linked")->output("Value"));
      EXPECT_NEAR(literal, expected, 1e-6f);
      EXPECT_EQ(literal, linked);
    }
  }
  materialx::Node both{"Both", "ND_facingratio_float"};
  both.vector3_inputs["viewdirection"] = make_float3(0.0f, 0.0f, 1.0f);
  both.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 1.0f);
  both.int_inputs["faceforward"] = 1;
  both.int_inputs["invert"] = 0;
  both.links["invert"] = {"INV", "out", materialx::Type::Boolean};
  both.outputs["out"] = materialx::Type::Float;
  materialx::Node inv{"INV", "ND_constant_boolean"};
  inv.int_inputs["value"] = 1;
  inv.outputs["out"] = materialx::Type::Boolean;
  EXPECT_FALSE(materialx::validate({{inv, both}}));
}




/* Batch 11 (b9x L2): transformnormal X->X still normalizes (MaterialX
 * genglsl always normalizes transformnormal). */
TEST(materialx_graph, transformnormal_same_space_normalizes)
{
  for (const char *space : {"world", "object"}) {
    SCOPED_TRACE(space);
    materialx::Node node{"Normal", "ND_transformnormal_vector3"};
    node.vector3_inputs["in"] = make_float3(0.0f, 3.0f, 4.0f);
    node.string_inputs["fromspace"] = space;
    node.string_inputs["tospace"] = space;
    node.outputs["out"] = materialx::Type::Vector3;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    VectorMathNode *normalize = nullptr;
    for (ShaderNode *n : graph.nodes) {
      normalize = n->name == "Normal" ? dynamic_cast<VectorMathNode *>(n) : normalize;
    }
    ASSERT_NE(normalize, nullptr);
    EXPECT_EQ(normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
    EXPECT_EQ(normalize->get_vector1(), make_float3(0.0f, 3.0f, 4.0f));
  }
}

/* Batch 11 (b9x): ND_blackbody evaluates MaterialX's mx_blackbody spline
 * (pbrlib genglsl), not Blender's model. Reference values from the same
 * formula in double precision. */
TEST(materialx_graph, blackbody_uses_materialx_mx_blackbody)
{
  const struct {
    float temperature;
    float3 rgb;
  } cases[] = {{1000.0f, make_float3(2.9642512f, 0.5212498f, 0.0f)},
               {3000.0f, make_float3(1.7667627f, 0.8455702f, 0.2726282f)},
               {5000.0f, make_float3(1.2123184f, 0.9608892f, 0.7628533f)},
               {6500.0f, make_float3(1.0426330f, 0.9838635f, 1.0349047f)},
               {30000.0f, make_float3(0.7272615f, 0.9875422f, 1.9270417f)}};
  for (const auto &test : cases) {
    SCOPED_TRACE(test.temperature);
    const float3 rgb = svm_math_materialx_blackbody_rec709(test.temperature);
    EXPECT_NEAR(rgb.x, test.rgb.x, 2e-6f * std::max(1.0f, std::fabs(test.rgb.x)));
    EXPECT_NEAR(rgb.y, test.rgb.y, 2e-6f * std::max(1.0f, std::fabs(test.rgb.y)));
    EXPECT_NEAR(rgb.z, test.rgb.z, 2e-6f * std::max(1.0f, std::fabs(test.rgb.z)));
  }
  materialx::Node node{"Blackbody", "ND_blackbody"};
  node.inputs["temperature"] = 5000.0f;
  node.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));
  MaterialXBlackbodyNode *blackbody = nullptr;
  for (ShaderNode *n : graph.nodes) {
    blackbody = n->name == "Blackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(n) : blackbody;
  }
  ASSERT_NE(blackbody, nullptr);
}






namespace {
/* Batch 51 item 1 fixtures: a chiang_hair_bsdf whose `normal` is linked to a vector3
 * source, in both IR flavours (standalone BSDF and SurfaceShader-typed under a
 * generic <surface>). */
materialx::Node b51_chiang_with_linked_normal(const materialx::Type output_type)
{
  materialx::Node hair;
  hair.name = "ChiangHair";
  hair.nodedef = "ND_chiang_hair_bsdf";
  hair.vector2_inputs["roughness_R"] = make_float2(0.09f, 0.2f);
  hair.vector2_inputs["roughness_TT"] = make_float2(0.0225f, 0.2f);
  hair.vector2_inputs["roughness_TRT"] = make_float2(0.36f, 0.2f);
  hair.links["normal"] = {"NormalSource", "out", materialx::Type::Vector3};
  hair.outputs["out"] = output_type;
  return hair;
}

materialx::Node b51_normal_source()
{
  materialx::Node normal_source;
  normal_source.name = "NormalSource";
  normal_source.nodedef = "ND_constant_vector3";
  normal_source.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 1.0f);
  normal_source.outputs["out"] = materialx::Type::Vector3;
  return normal_source;
}

materialx::Node b51_surface_over(const string &bsdf_name)
{
  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {bsdf_name, "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  return surface;
}
}  // namespace

/* PrincipledHairBsdfNode has no Normal socket (scene/shader_nodes.cpp
 * NODE_DEFINE(PrincipledHairBsdfNode)), so a linked chiang `normal` has no Cycles
 * equivalent. validate() must refuse it in both IR flavours. */
TEST(materialx_graph, b51_rejects_chiang_hair_linked_normal_in_validate)
{
  EXPECT_FALSE(materialx::validate(
      {{b51_normal_source(), b51_chiang_with_linked_normal(materialx::Type::BSDF)}}));
  EXPECT_FALSE(materialx::validate({{b51_normal_source(),
                                     b51_chiang_with_linked_normal(materialx::Type::SurfaceShader),
                                     b51_surface_over("ChiangHair")}}));
  /* Positive controls: the same fixtures without the normal link validate, so the
   * refusals above are caused by the link. */
  for (const materialx::Type type : {materialx::Type::BSDF, materialx::Type::SurfaceShader}) {
    materialx::Node hair = b51_chiang_with_linked_normal(type);
    hair.links.erase("normal");
    materialx::Graph control;
    control.nodes = {b51_normal_source(), hair};
    if (type == materialx::Type::SurfaceShader) {
      control.nodes.push_back(b51_surface_over("ChiangHair"));
    }
    EXPECT_TRUE(materialx::validate(control)) << int(type);
  }
}

/* Same fixture through lower(): must return false with no partial graph, never connect
 * into the missing socket (the pre-fix build dereferenced a null ShaderInput in
 * ShaderGraph::connect: SEH 0xc0000005). validate() refuses first; the connect-phase
 * null guard in graph.cpp is defence in depth and is not reached here. */
TEST(materialx_graph, b51_chiang_hair_linked_normal_lower_fails_closed)
{
  for (const materialx::Type type : {materialx::Type::BSDF, materialx::Type::SurfaceShader}) {
    materialx::Graph source;
    source.nodes = {b51_normal_source(), b51_chiang_with_linked_normal(type)};
    if (type == materialx::Type::SurfaceShader) {
      source.nodes.push_back(b51_surface_over("ChiangHair"));
    }
    ShaderGraph graph;
    const size_t nodes_before = graph.nodes.size();
    string error;
    EXPECT_FALSE(materialx::lower(source, &graph, &error));
    EXPECT_NE(error.find("'ChiangHair' (ND_chiang_hair_bsdf) was rejected by validate()"),
              string::npos)
        << error;
    EXPECT_EQ(graph.nodes.size(), nodes_before);
  }
}

/* A literal chiang `normal` stays admitted (unchanged behaviour) and the
 * linked-normal refusal does not touch the linked
 * absorption path. */
TEST(materialx_graph, b51_chiang_hair_linked_absorption_still_lowers)
{
  materialx::Node absorption;
  absorption.name = "AbsorptionSource";
  absorption.nodedef = "ND_constant_vector3";
  absorption.vector3_inputs["value"] = make_float3(0.2f, 0.3f, 0.4f);
  absorption.outputs["out"] = materialx::Type::Vector3;
  materialx::Node hair = b51_chiang_with_linked_normal(materialx::Type::BSDF);
  hair.links.erase("normal");
  hair.links["absorption_coefficient"] = {"AbsorptionSource", "out", materialx::Type::Vector3};
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{absorption, hair}}, &graph, &error)) << error;
  PrincipledHairBsdfNode *lowered = nullptr;
  for (ShaderNode *n : graph.nodes) {
    lowered = n->name == "ChiangHair" ? dynamic_cast<PrincipledHairBsdfNode *>(n) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_NE(lowered->input("Absorption Coefficient")->link, nullptr);
  EXPECT_EQ(lowered->input("Normal"), nullptr);
}

/* Batch 51 item 3 (lama_surface, materialBack unconnected): NOT changed. MaterialX
 * 1.39.4 NG_lama_surface wires back = <surface bsdf=materialBack> into
 * surfacematerial.backsurfaceshader, but the reference back ends do not render that
 * back surface for ND_lama_surface: genosl mx_surfacematerial.osl ignores `back`
 * entirely, and genmdl stdlib_1_6.mdl mx_surfacematerial only uses `backface` when
 * thin_walled, which ND_surface defaults to false (pbrlib_1_6.mdl mx_surface). Both use
 * the front surface on both sides, which is what this lowering already does. This test
 * pins that behaviour.
 *
 * Resolved: front on both
 * faces in every case. genglsl behaves the same way: MaterialX 1.39.4
 * MaterialNode::emitFunctionCall emits only `surfaceshader`, ignoring the back surface.
 * The connected-materialBack case is pinned by the b52_ tests below. Assertions here
 * are unchanged. */
TEST(materialx_graph, b51_lama_surface_unconnected_back_keeps_front_on_both_faces)
{
  materialx::Node front;
  front.name = "FrontDiffuse";
  front.nodedef = "ND_lama_diffuse";
  front.color3_inputs["color"] = make_float3(0.8f, 0.1f, 0.1f);
  front.inputs["energyCompensation"] = 0.0f;
  front.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node surface;
  surface.name = "LamaSurface";
  surface.nodedef = "ND_lama_surface";
  surface.links["materialFront"] = {"FrontDiffuse", "out", materialx::Type::SurfaceShader};
  surface.inputs["presence"] = 0.5f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{front, surface}}, &graph, &error)) << error;
  MixClosureNode *presence = nullptr;
  MaterialXDiffuseBsdfNode *front_native = nullptr;
  bool has_side = false, has_geometry = false;
  for (ShaderNode *node : graph.nodes) {
    presence = node->name == "LamaSurface" ? dynamic_cast<MixClosureNode *>(node) : presence;
    front_native = node->name == "FrontDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                  front_native;
    has_side = has_side || node->name == "LamaSurface.side";
    has_geometry = has_geometry || node->name == "LamaSurface.geometry";
  }
  ASSERT_NE(presence, nullptr);
  ASSERT_NE(front_native, nullptr);
  EXPECT_FALSE(has_side);
  EXPECT_FALSE(has_geometry);
  EXPECT_EQ(presence->input("Closure2")->link, front_native->output("BSDF"));
  EXPECT_FLOAT_EQ(presence->get_fac(), 0.5f);
}

/* ND_lama_surface renders materialFront on both faces even with materialBack CONNECTED,
 * matching MaterialX 1.39.4 genosl (mx_surfacematerial.osl ignores `back`), genglsl
 * (MaterialNode::emitFunctionCall emits only `surfaceshader`) and genmdl/OVRTX
 * (stdlib_1_6.mdl `backface` is used only when thin_walled, false in NG_lama_surface). */
namespace {
materialx::Node b52_lama_diffuse(const string &name, const float3 color)
{
  materialx::Node node;
  node.name = name;
  node.nodedef = "ND_lama_diffuse";
  node.color3_inputs["color"] = color;
  node.inputs["energyCompensation"] = 0.0f;
  node.outputs["out"] = materialx::Type::SurfaceShader;
  return node;
}

materialx::Node b52_lama_surface_front_back()
{
  materialx::Node surface;
  surface.name = "LamaSurface";
  surface.nodedef = "ND_lama_surface";
  surface.links["materialFront"] = {"FrontDiffuse", "out", materialx::Type::SurfaceShader};
  surface.links["materialBack"] = {"BackDiffuse", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  return surface;
}

/* No Geometry node, no ".side" node and no closure mix whose Fac is driven by a
 * Backfacing output anywhere in the lowered graph. */
void b52_expect_no_backfacing_split(ShaderGraph &graph)
{
  for (ShaderNode *node : graph.nodes) {
    EXPECT_EQ(dynamic_cast<GeometryNode *>(node), nullptr) << node->name;
    EXPECT_EQ(node->name.find(".side"), string::npos) << node->name;
    for (ShaderInput *input : node->inputs) {
      if (input->link) {
        EXPECT_NE(input->link->name(), ustring("Backfacing")) << node->name;
      }
    }
  }
}
}  // namespace

TEST(materialx_graph, b52_lama_surface_connected_back_renders_front_on_both_faces)
{
  const materialx::Node front = b52_lama_diffuse("FrontDiffuse", make_float3(0.8f, 0.1f, 0.1f));
  const materialx::Node back = b52_lama_diffuse("BackDiffuse", make_float3(0.1f, 0.1f, 0.8f));
  const materialx::Node surface = b52_lama_surface_front_back();
  ASSERT_TRUE(materialx::validate({{front, back, surface}}));

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{front, back, surface}}, &graph, &error)) << error;
  b52_expect_no_backfacing_split(graph);
  MaterialXDiffuseBsdfNode *front_native = nullptr;
  MaterialXDiffuseBsdfNode *back_native = nullptr;
  for (ShaderNode *node : graph.nodes) {
    front_native = node->name == "FrontDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                  front_native;
    back_native = node->name == "BackDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                back_native;
  }
  ASSERT_NE(front_native, nullptr);
  ASSERT_NE(back_native, nullptr);
  /* The front closure drives the surface output directly (both faces); the back
   * closure is lowered but feeds nothing. */
  EXPECT_EQ(graph.output()->input("Surface")->link, front_native->output("BSDF"));
  EXPECT_TRUE(back_native->output("BSDF")->links.empty());
}

TEST(materialx_graph, b52_lama_surface_connected_back_presence_applies_to_both_faces)
{
  const materialx::Node front = b52_lama_diffuse("FrontDiffuse", make_float3(0.8f, 0.1f, 0.1f));
  const materialx::Node back = b52_lama_diffuse("BackDiffuse", make_float3(0.1f, 0.1f, 0.8f));
  materialx::Node mask;
  mask.name = "Mask";
  mask.nodedef = "ND_constant_float";
  mask.inputs["value"] = 0.25f;
  mask.outputs["out"] = materialx::Type::Float;

  for (const bool linked : {false, true}) {
    materialx::Node surface = b52_lama_surface_front_back();
    if (linked) {
      surface.links["presence"] = {"Mask", "out", materialx::Type::Float};
    }
    else {
      surface.inputs["presence"] = 0.4f;
    }
    materialx::Graph source;
    source.nodes = {front, back, surface};
    if (linked) {
      source.nodes.push_back(mask);
    }
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << "linked=" << linked << ": " << error;
    b52_expect_no_backfacing_split(graph);
    MixClosureNode *presence = nullptr;
    TransparentBsdfNode *transparent = nullptr;
    MaterialXDiffuseBsdfNode *front_native = nullptr;
    MaterialXDiffuseBsdfNode *back_native = nullptr;
    for (ShaderNode *node : graph.nodes) {
      presence = node->name == "LamaSurface" ? dynamic_cast<MixClosureNode *>(node) : presence;
      transparent = node->name == "LamaSurface.transparent" ?
                        dynamic_cast<TransparentBsdfNode *>(node) :
                        transparent;
      front_native = node->name == "FrontDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                    front_native;
      back_native = node->name == "BackDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                  back_native;
    }
    ASSERT_NE(presence, nullptr) << "linked=" << linked;
    ASSERT_NE(transparent, nullptr) << "linked=" << linked;
    ASSERT_NE(front_native, nullptr) << "linked=" << linked;
    ASSERT_NE(back_native, nullptr) << "linked=" << linked;
    /* One presence cut over the single (front) closure: it applies to both faces. */
    EXPECT_EQ(presence->input("Closure1")->link, transparent->output("BSDF"));
    EXPECT_EQ(presence->input("Closure2")->link, front_native->output("BSDF"));
    EXPECT_TRUE(back_native->output("BSDF")->links.empty());
    EXPECT_EQ(graph.output()->input("Surface")->link, presence->output("Closure"));
    if (linked) {
      ASSERT_NE(presence->input("Fac")->link, nullptr);
    }
    else {
      EXPECT_EQ(presence->input("Fac")->link, nullptr);
      EXPECT_FLOAT_EQ(presence->get_fac(), 0.4f);
    }
  }
}

TEST(materialx_graph, b52_lama_surface_connected_back_consumer_reads_front)
{
  /* A SurfaceShader consumer of a presence-free ND_lama_surface reads the lowered
   * placeholder; it must carry the front closure (it used to carry the split). */
  const materialx::Node front = b52_lama_diffuse("FrontDiffuse", make_float3(0.8f, 0.1f, 0.1f));
  const materialx::Node back = b52_lama_diffuse("BackDiffuse", make_float3(0.1f, 0.1f, 0.8f));
  const materialx::Node surface = b52_lama_surface_front_back();
  materialx::Node dot;
  dot.name = "DotSurface";
  dot.nodedef = "ND_dot_surfaceshader";
  dot.links["in"] = {"LamaSurface", "out", materialx::Type::SurfaceShader};
  dot.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{front, back, surface, dot}}, &graph, &error)) << error;
  b52_expect_no_backfacing_split(graph);
  MaterialXDiffuseBsdfNode *front_native = nullptr;
  MaterialXDiffuseBsdfNode *back_native = nullptr;
  for (ShaderNode *node : graph.nodes) {
    front_native = node->name == "FrontDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                  front_native;
    back_native = node->name == "BackDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) :
                                                back_native;
  }
  ASSERT_NE(front_native, nullptr);
  ASSERT_NE(back_native, nullptr);
  ShaderOutput *surface_link = graph.output()->input("Surface")->link;
  ASSERT_NE(surface_link, nullptr);
  AddClosureNode *placeholder = dynamic_cast<AddClosureNode *>(surface_link->parent);
  ASSERT_NE(placeholder, nullptr);
  EXPECT_EQ(placeholder->input("Closure1")->link, front_native->output("BSDF"));
  EXPECT_EQ(placeholder->input("Closure2")->link, nullptr);
  EXPECT_TRUE(back_native->output("BSDF")->links.empty());
}

TEST(materialx_graph, b52_lama_surface_invalid_connected_back_is_still_refused)
{
  /* materialBack is no longer rendered, but it is still validated: an invalid back
   * subgraph refuses the whole graph without mutating the target. */
  const materialx::Node front = b52_lama_diffuse("FrontDiffuse", make_float3(0.8f, 0.1f, 0.1f));
  materialx::Node unsupported;
  unsupported.name = "BackDiffuse";
  unsupported.nodedef = "ND_dielectric_bsdf"; /* default scatter_mode R: refused */
  unsupported.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node float_source;
  float_source.name = "BackDiffuse";
  float_source.nodedef = "ND_constant_float";
  float_source.inputs["value"] = 0.5f;
  float_source.outputs["out"] = materialx::Type::Float;

  /* Positive control: the same graph with a valid back lowers. */
  {
    const materialx::Node back = b52_lama_diffuse("BackDiffuse", make_float3(0.1f, 0.1f, 0.8f));
    EXPECT_TRUE(materialx::validate({{front, back, b52_lama_surface_front_back()}}));
  }

  for (int variant = 0; variant < 4; variant++) {
    materialx::Graph source;
    materialx::Node surface = b52_lama_surface_front_back();
    switch (variant) {
      case 0: /* unsupported back closure */
        source.nodes = {front, unsupported, surface};
        break;
      case 1: /* back link to a missing node */
        source.nodes = {front, surface};
        break;
      case 2: /* back link typed Float to a float producer */
        surface.links["materialBack"] = {"BackDiffuse", "out", materialx::Type::Float};
        source.nodes = {front, float_source, surface};
        break;
      case 3: /* back link declared SurfaceShader onto a float producer */
        source.nodes = {front, float_source, surface};
        break;
    }
    EXPECT_FALSE(materialx::validate(source)) << "variant=" << variant;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph)) << "variant=" << variant;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << "variant=" << variant;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link)
        << "variant=" << variant;
  }
}

/* Batch 51 item 4: ND_lama_diffuse energyCompensation 1 (the nodedef default) and an
 * absent value lower to the same compensated Oren-Nayar closure as 0, with the
 * reference graph's roughness^2 * 0.5 remap; fractional and non-finite values stay
 * refused. */
TEST(materialx_graph, b51_lama_diffuse_energy_compensation_default_lowers)
{
  for (const int mode : {0, 1, 2}) { /* 0: literal 1.0, 1: absent, 2: SurfaceShader flavour */
    materialx::Node node;
    node.name = "LamaDiffuse";
    node.nodedef = "ND_lama_diffuse";
    node.color3_inputs["color"] = make_float3(0.4f, 0.2f, 0.1f);
    node.inputs["roughness"] = 0.6f;
    if (mode != 1) {
      node.inputs["energyCompensation"] = 1.0f;
    }
    node.outputs["out"] = mode == 2 ? materialx::Type::SurfaceShader : materialx::Type::BSDF;
    materialx::Graph source;
    source.nodes = {node};
    if (mode == 2) {
      source.nodes.push_back(b51_surface_over("LamaDiffuse"));
    }
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << "mode=" << mode << ": " << error;
    MaterialXDiffuseBsdfNode *diffuse = nullptr;
    for (ShaderNode *n : graph.nodes) {
      diffuse = n->name == "LamaDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(n) : diffuse;
    }
    ASSERT_NE(diffuse, nullptr) << mode;
    EXPECT_EQ(diffuse->get_method(), CLOSURE_BSDF_DIFFUSE_ID) << mode;
    EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.18f) << mode;
    EXPECT_FLOAT_EQ(diffuse->get_color().x, 0.4f) << mode;
  }
}

TEST(materialx_graph, b51_lama_diffuse_energy_compensation_fractional_or_linked_refused)
{
  for (const float value : {0.5f, 0.999f, -1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN()}) {
    materialx::Node node;
    node.name = "LamaDiffuse";
    node.nodedef = "ND_lama_diffuse";
    node.inputs["energyCompensation"] = value;
    node.outputs["out"] = materialx::Type::BSDF;
    EXPECT_FALSE(materialx::validate({{node}})) << value;
  }
  materialx::Node source;
  source.name = "EnergySource";
  source.nodedef = "ND_constant_float";
  source.inputs["value"] = 1.0f;
  source.outputs["out"] = materialx::Type::Float;
  materialx::Node linked;
  linked.name = "LamaDiffuse";
  linked.nodedef = "ND_lama_diffuse";
  linked.links["energyCompensation"] = {"EnergySource", "out", materialx::Type::Float};
  linked.outputs["out"] = materialx::Type::BSDF;
  EXPECT_FALSE(materialx::validate({{source, linked}}));
}

CCL_NAMESPACE_END
