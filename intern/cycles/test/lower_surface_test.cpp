/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* SURFACE MODELS family graph tests, moved verbatim from
 * materialx_graph_test.cpp (phase3n step 14): standard_surface,
 * open_pbr_surface (+anisotropy), gltf_pbr, UsdPreviewSurface,
 * disney_principled, surface_unlit and the cross-model translation
 * rewrites. Suite names are unchanged so the fail-set names stay
 * stable. */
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

float if_select_eval(ShaderOutput *output);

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

static PrincipledBsdfNode *base_contract_principled(ShaderGraph &graph)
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

static materialx::Node base_contract_source()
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
      /* Hand-checked for the 2026-11-24 OpenPBR coat review case: Kcoat = 0.630178. */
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
   * additive glossy lobe (that created energy; found in the 2026-11-24 review). */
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
  /* Sheen-layering review, 2026-11-25: the sheen lobe LAYERS: the base is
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

/* Coat review, 2026-11-24: the standard_surface coat is Principled's native, layered coat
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

TEST(materialx_graph, lowers_gltf_pbr_unauthored_base_inputs_to_gltf_nodedef_defaults)
{
  /* Measured defect (2026-11): ND_gltf_pbr_surfaceshader's own defaults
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
  /* Review finding (2026-11): a literal with one positive channel is active sheen;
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
  /* Measured defect (2026-11): the reference emission is emissive * emissive_strength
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
  /* Found during the emission fix (2026-11): emissive_strength defaults to 1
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
  /* Measured defect (2026-11): clearcoat_roughness defaults to 0 in gltf_pbr.mtlx;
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
  /* Measured (2026-11): gltf_pbr sheen = Conty-Kulla sheen_bsdf (weight max(sheen_color),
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
  /* Measured (2026-11): genglsl mx_sheen_bsdf returns no sheen when max(sheen_color) <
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
  /* Measured (2026-11): a linked sheen_color makes sheen active (Weight 1) and feeds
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
  /* Measured (2026-11): sheen_color must be a color3 link or literal, sheen_roughness a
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
            /* Coat review, 2026-11-24: the coat is Principled's native layered coat; its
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
      /* Coat review, 2026-11-24: Principled native coat with the SDK defaults. */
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

CCL_NAMESPACE_END
