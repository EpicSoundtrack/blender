/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CLOSURES+LAMA family graph tests, moved verbatim from
 * materialx_graph_test.cpp (phase3m step 13): the leaf BSDF/EDF
 * producers, the add/mix/multiply combinators, the generic-surface
 * composition nodes and the LAMA family (which migrated with the
 * closure surface as one unit). Suite names are unchanged so the
 * fail-set names stay stable. */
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
