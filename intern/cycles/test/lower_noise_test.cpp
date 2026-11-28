/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "kernel/svm/noisetex.h"
#include "kernel/svm/voronoi.h"
#include "kernel/svm/white_noise.h"
#include "kernel/svm/materialx_cellnoise.h"
#include "kernel/svm/materialx_noise.h"
#include "kernel/svm/map_range.h"
#include "kernel/svm/math.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

/* ---- Exact MaterialX Perlin (mx_noise.glsl) for noise3d / fractal3d ---- */

namespace {

#include "materialx_perlin_goldens.inc"

/* Runs the real SVM node (not just the helper) in MaterialX mode, so the
 * octave/diminish clamp relaxation and the Fac dispatch are covered. */
struct MtlxNoiseEval {
  float fac;
  float3 color;
};

MtlxNoiseEval mtlx_eval_svm_noise(const float3 p,
                                  const int dimensions,
                                  const int octaves,
                                  const float lacunarity,
                                  const float diminish,
                                  const bool fbm,
                                  const bool vector2_fbm)
{
  float stack[SVM_STACK_SIZE] = {};
  stack_store_float3(stack, 0, p);
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const SVMNodeMaterialXNoise node{
      .dimensions = uint(dimensions),
      .noise_type = NODE_NOISE_FBM,
      .normalize = 0,
      .vector_fbm = uint(fbm),
      .vector2_fbm = uint(vector2_fbm),
      .scale = literal(1.0f),
      .detail = literal(float(octaves - 1)),
      .roughness = literal(diminish),
      .lacunarity = literal(lacunarity),
      .distortion = literal(0.0f),
      .vector = 0,
      .value_offset = 3,
      .color_offset = 4,
  };
  svm_node_materialx_noise(stack, node);
  return {stack_load_float(stack, 3), stack_load_float3(stack, 4)};
}

void expect_float3_near(const float3 actual, const float3 expected, const float tolerance)
{
  EXPECT_NEAR(actual.x, expected.x, tolerance);
  EXPECT_NEAR(actual.y, expected.y, tolerance);
  EXPECT_NEAR(actual.z, expected.z, tolerance);
}

}  // namespace

/* ---- unifiednoise2d/3d Perlin and Fractal branches vs the MaterialX CPU reference ---- */

namespace {

struct UnifiedNoiseGolden {
  const char *id;
  bool is_3d;
  int type;
  float3 coordinate;
  float3 freq;
  float3 offset;
  int octaves;
  float lacunarity;
  float diminish;
  float outmin;
  float outmax;
  int clampoutput;
  double reference;
};

/* reference: NG_unifiednoise2d/3d_float evaluated in float64 by a port of
 * mx_noise.glsl (the same reference as the golden .inc generators) after
 * the fp32 coordinate ops p = f32(f32(coordinate * freq) + offset). The
 * first 14 mirror the existing
 * Perlin/Fractal contracts (re-derived, |diff| < 1e-9); X0..X4 add a lattice
 * beyond 1e5, 9 octaves with negative diminish, diminish > 1, an inverted
 * range and a single octave. */
const UnifiedNoiseGolden unifiednoise_goldens[] = {
    {"ND_unifiednoise2d_float:L0", false, 0, make_float3(0.3709999918937683f, 1.2369999885559082f, 0.0f), make_float3(1.7000000476837158f, 0.6000000238418579f, 0.0f), make_float3(0.25f, -1.5f, 0.0f), 3, 2.0f, 0.5f, -0.20000000298023224f, 1.2999999523162842f, 1, 0.878246812380455},
    {"ND_unifiednoise2d_float:L1", false, 3, make_float3(2.61299991607666f, -0.45899999141693115f, 0.0f), make_float3(1.2999999523162842f, 2.0999999046325684f, 0.0f), make_float3(-0.75f, 0.4000000059604645f, 0.0f), 4, 2.369999885559082f, 0.6000000238418579f, 0.10000000149011612f, 0.8999999761581421f, 0, 0.4066981800241909},
    {"ND_unifiednoise2d_float:K0", false, 0, make_float3(0.9169999957084656f, 0.2879999876022339f, 0.0f), make_float3(0.800000011920929f, 1.4500000476837158f, 0.0f), make_float3(2.5f, -0.30000001192092896f, 0.0f), 3, 2.0f, 0.5f, 0.3499999940395355f, -0.800000011920929f, 0, -0.4321858460750302},
    {"ND_unifiednoise2d_float:K1", false, 3, make_float3(5.433000087738037f, 2.7190001010894775f, 0.0f), make_float3(1.0499999523162842f, 0.949999988079071f, 0.0f), make_float3(0.0f, 1.5f, 0.0f), 2, 1.7300000190734863f, 1.149999976158142f, -0.5f, 0.5f, 0, -0.44459923563214016},
    {"ND_unifiednoise2d_float:V0", false, 0, make_float3(3.302000045776367f, 4.870999813079834f, 0.0f), make_float3(1.0f, 1.0f, 0.0f), make_float3(0.0f, 0.0f, 0.0f), 3, 2.0f, 0.5f, 0.0f, 1.600000023841858f, 0, 1.1004075691282849},
    {"ND_unifiednoise2d_float:V1", false, 3, make_float3(-1.8819999694824219f, 3.1410000324249268f, 0.0f), make_float3(0.6000000238418579f, 1.399999976158142f, 0.0f), make_float3(0.5f, -0.5f, 0.0f), 3, 1.899999976158142f, 0.5f, 0.0f, 1.0f, 0, 0.062488816028914},
    {"ND_unifiednoise2d_float:D1", false, 0, make_float3(1.4140000343322754f, 0.5770000219345093f, 0.0f), make_float3(1.0f, 1.0f, 0.0f), make_float3(0.0f, 0.0f, 0.0f), 3, 2.0f, 0.5f, 0.0f, 1.0f, 1, 0.42172735692682856},
    {"ND_unifiednoise3d_float:L0", true, 0, make_float3(0.3709999918937683f, 1.2369999885559082f, -0.6129999756813049f), make_float3(1.7000000476837158f, 0.6000000238418579f, 1.100000023841858f), make_float3(0.25f, -1.5f, 0.75f), 3, 2.0f, 0.5f, -0.20000000298023224f, 1.2999999523162842f, 1, 0.578718725624381},
    {"ND_unifiednoise3d_float:L1", true, 3, make_float3(2.61299991607666f, -0.45899999141693115f, 1.8839999437332153f), make_float3(1.2999999523162842f, 2.0999999046325684f, 0.8999999761581421f), make_float3(-0.75f, 0.4000000059604645f, 0.10000000149011612f), 4, 2.369999885559082f, 0.6000000238418579f, 0.10000000149011612f, 0.8999999761581421f, 0, -0.3136977380958344},
    {"ND_unifiednoise3d_float:K0", true, 0, make_float3(0.9169999957084656f, 0.2879999876022339f, 2.4030001163482666f), make_float3(0.800000011920929f, 1.4500000476837158f, 1.2000000476837158f), make_float3(2.5f, -0.30000001192092896f, -1.25f), 3, 2.0f, 0.5f, 0.3499999940395355f, -0.800000011920929f, 0, -0.3911457728138914},
    {"ND_unifiednoise3d_float:K1", true, 3, make_float3(5.433000087738037f, 2.7190001010894775f, -1.1660000085830688f), make_float3(1.0499999523162842f, 0.949999988079071f, 1.5f), make_float3(0.0f, 1.5f, 0.5f), 2, 1.7300000190734863f, 1.149999976158142f, -0.5f, 0.5f, 0, -0.625042326246984},
    {"ND_unifiednoise3d_float:V0", true, 0, make_float3(3.302000045776367f, 4.870999813079834f, -2.2079999446868896f), make_float3(1.0f, 1.0f, 1.0f), make_float3(0.0f, 0.0f, 0.0f), 3, 2.0f, 0.5f, 0.0f, 1.600000023841858f, 0, 0.4590502261057939},
    {"ND_unifiednoise3d_float:V1", true, 3, make_float3(-1.8819999694824219f, 3.1410000324249268f, 0.25699999928474426f), make_float3(0.6000000238418579f, 1.399999976158142f, 0.800000011920929f), make_float3(0.5f, -0.5f, 0.25f), 3, 1.899999976158142f, 0.5f, 0.0f, 1.0f, 0, 0.03709491838124911},
    {"ND_unifiednoise3d_float:D1", true, 0, make_float3(1.4140000343322754f, 0.5770000219345093f, 0.7329999804496765f), make_float3(1.0f, 1.0f, 1.0f), make_float3(0.0f, 0.0f, 0.0f), 3, 2.0f, 0.5f, 0.0f, 1.0f, 1, 0.29947075499829845},
    {"X0", true, 0, make_float3(123456.703125f, -98765.3984375f, 54321.25f), make_float3(1.0f, 1.0f, 1.0f), make_float3(0.0f, 0.0f, 0.0f), 3, 2.0f, 0.5f, 0.0f, 1.0f, 0, 0.4597905890719023},
    {"X1", true, 3, make_float3(-7.25f, 13.5f, 0.375f), make_float3(1.100000023841858f, 0.699999988079071f, 1.899999976158142f), make_float3(0.30000001192092896f, -0.20000000298023224f, 0.10000000149011612f), 9, 2.7100000381469727f, -0.6000000238418579f, -1.0f, 2.0f, 0, -2.273180602751774},
    {"X2", false, 3, make_float3(17.125f, -3.75f, 0.0f), make_float3(0.8999999761581421f, 1.2999999523162842f, 0.0f), make_float3(-2.0f, 4.0f, 0.0f), 6, 1.3700000047683716f, 1.2000000476837158f, 0.25f, -0.75f, 0, 0.03283472839740481},
    {"X3", false, 0, make_float3(-41.29999923706055f, 77.9000015258789f, 0.0f), make_float3(2.5f, 0.4000000059604645f, 0.0f), make_float3(1.0f, -1.0f, 0.0f), 1, 2.0f, 0.5f, 1.0f, -1.0f, 0, -0.42666529210825166},
    {"X4", true, 3, make_float3(0.5f, 0.25f, -0.125f), make_float3(3.0f, 3.0f, 3.0f), make_float3(0.0f, 0.0f, 0.0f), 1, 2.0f, 0.5f, 0.0f, 1.0f, 0, -0.2930633188486099},
};

}  // namespace

/* ---- Exact MaterialX cell noise / Worley (mx_noise.glsl hash) ---- */

namespace {

/* The goldens .inc also carries the randomfloat/randomcolor references, so
 * the remaining god test TU keeps its own include of the same file; each
 * family's tests read only their own tables. The white-noise runner,
 * WorstError and materialx_nodes_by_name are shared with the
 * randomfloat/randomcolor tests and are copied file-locally (the originals
 * stay in materialx_graph_test.cpp). */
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

float mtlx_svm_worley(const float3 p,
                      const int dimensions,
                      const float jitter,
                      const int mode,
                      const int component,
                      float3 *color)
{
  float stack[SVM_STACK_SIZE] = {};
  stack_store_float3(stack, 0, p);
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  const SVMNodeMaterialXWorley node{
      .dimensions = uint(dimensions),
      .component = uint(component),
      .mode = uint(mode),
      .scale = literal(1.0f),
      .jitter = literal(jitter),
      .coord = SVMInputFloat3{SVM_INPUT_STACK_OFFSET_MASK | 0u},
      .distance_offset = 3,
      .color_offset = 4,
  };
  svm_node_materialx_worley(stack, node);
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

std::unordered_map<string, ShaderNode *> materialx_nodes_by_name(ShaderGraph &graph)
{
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  return nodes;
}

}  // namespace

TEST(materialx_graph, linked_float_noise_controls_accept_dynamic_float_sources)
{
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.125f, 0.25f);
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.25f, 0.5f);
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node a{"A", "ND_constant_float"};
  a.inputs["value"] = 0.25f;
  a.outputs["out"] = materialx::Type::Float;
  materialx::Node b{"B", "ND_constant_float"};
  b.inputs["value"] = 0.5f;
  b.outputs["out"] = materialx::Type::Float;
  materialx::Node control{"DynamicAmplitude", "ND_add_float"};
  control.links["in1"] = {"A", "out", materialx::Type::Float};
  control.links["in2"] = {"B", "out", materialx::Type::Float};
  control.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {uv, position, a, b, control};
  const auto add_float_node = [&](const char *name,
                                  const char *nodedef,
                                  const char *coordinate,
                                  const char *coordinate_node,
                                  const materialx::Type coordinate_type,
                                  const bool fractal) {
    materialx::Node node{name, nodedef};
    node.links[coordinate] = {coordinate_node, "out", coordinate_type};
    node.links["amplitude"] = {"DynamicAmplitude", "out", materialx::Type::Float};
    if (fractal) {
      node.int_inputs["octaves"] = 4;
      node.inputs["lacunarity"] = 2.0f;
      node.inputs["diminish"] = 0.5f;
    }
    else {
      node.links["pivot"] = {"DynamicAmplitude", "out", materialx::Type::Float};
    }
    node.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(node));
  };
  add_float_node("Noise2D", "ND_noise2d_float", "texcoord", "UV",
                 materialx::Type::Vector2, false);
  add_float_node("Noise3D", "ND_noise3d_float", "position", "Position",
                 materialx::Type::Vector3, false);
  add_float_node("Fractal2D", "ND_fractal2d_float", "texcoord", "UV",
                 materialx::Type::Vector2, true);
  add_float_node("Fractal3D", "ND_fractal3d_float", "position", "Position",
                 materialx::Type::Vector3, true);
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  auto *dynamic = dynamic_cast<MathNode *>(lowered.at("DynamicAmplitude"));
  ASSERT_NE(dynamic, nullptr);
  EXPECT_EQ(dynamic->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(dynamic->input("Value1")->link->parent->name, "A");
  EXPECT_EQ(dynamic->input("Value2")->link->parent->name, "B");
  for (const char *name : {"Noise2D", "Noise3D", "Fractal2D", "Fractal3D"}) {
    const bool is_fractal = string(name).find("Fractal") == 0;
    const string multiply_name = is_fractal ? name : string(name) + ".amplitude";
    auto *multiply = dynamic_cast<MathNode *>(lowered.at(multiply_name));
    ASSERT_NE(multiply, nullptr) << name;
    EXPECT_EQ(multiply->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_EQ(multiply->input("Value2")->link, dynamic->output("Value")) << name;
    ASSERT_NE(multiply->input("Value1")->link, nullptr) << name;
    EXPECT_EQ(multiply->input("Value1")->link->parent->name, string(name) + ".noise") << name;
  }
  for (const char *name : {"Noise2D", "Noise3D"}) {
    auto *add = dynamic_cast<MathNode *>(lowered.at(name));
    ASSERT_NE(add, nullptr) << name;
    EXPECT_EQ(add->get_math_type(), NODE_MATH_ADD);
    EXPECT_EQ(add->input("Value1")->link,
              lowered.at(string(name) + ".amplitude")->output("Value"));
    EXPECT_EQ(add->input("Value2")->link, dynamic->output("Value")) << name;
  }

  materialx::Node literal_noise{"LiteralNoise", "ND_noise2d_float"};
  literal_noise.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  literal_noise.inputs["amplitude"] = 0.75f;
  literal_noise.inputs["pivot"] = -0.125f;
  literal_noise.outputs["out"] = materialx::Type::Float;
  materialx::Node literal_fractal{"LiteralFractal", "ND_fractal3d_float"};
  literal_fractal.links["position"] = {"Position", "out", materialx::Type::Vector3};
  literal_fractal.inputs["amplitude"] = 0.625f;
  literal_fractal.inputs["lacunarity"] = 2.0f;
  literal_fractal.inputs["diminish"] = 0.5f;
  literal_fractal.int_inputs["octaves"] = 3;
  literal_fractal.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(literal_noise);
  source.nodes.push_back(literal_fractal);
  ShaderGraph literal_graph;
  ASSERT_TRUE(materialx::lower(source, &literal_graph));
  MathNode *literal_noise_amplitude = nullptr;
  MathNode *literal_noise_pivot = nullptr;
  MathNode *literal_fractal_amplitude = nullptr;
  for (ShaderNode *node : literal_graph.nodes) {
    literal_noise_amplitude = node->name == "LiteralNoise.amplitude" ?
                                  dynamic_cast<MathNode *>(node) : literal_noise_amplitude;
    literal_noise_pivot = node->name == "LiteralNoise" ? dynamic_cast<MathNode *>(node) :
                                                          literal_noise_pivot;
    literal_fractal_amplitude = node->name == "LiteralFractal" ?
                                    dynamic_cast<MathNode *>(node) : literal_fractal_amplitude;
  }
  ASSERT_NE(literal_noise_amplitude, nullptr);
  EXPECT_FLOAT_EQ(literal_noise_amplitude->get_value2(), 0.75f);
  ASSERT_NE(literal_noise_pivot, nullptr);
  EXPECT_FLOAT_EQ(literal_noise_pivot->get_value2(), -0.125f);
  ASSERT_NE(literal_fractal_amplitude, nullptr);
  EXPECT_FLOAT_EQ(literal_fractal_amplitude->get_value2(), 0.625f);
}

TEST(materialx_graph, rejects_linked_fractal_pivot_and_wrong_float_control_type)
{
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.25f, 0.5f);
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node vector{"Vector", "ND_constant_vector3"};
  vector.vector3_inputs["value"] = make_float3(1.0f);
  vector.outputs["out"] = materialx::Type::Vector3;
  materialx::Node fractal{"Fractal", "ND_fractal3d_float"};
  fractal.links["position"] = {"Position", "out", materialx::Type::Vector3};
  fractal.links["amplitude"] = {"Scalar", "out", materialx::Type::Float};
  fractal.links["pivot"] = {"Scalar", "out", materialx::Type::Float};
  fractal.int_inputs["octaves"] = 4;
  fractal.inputs["lacunarity"] = 2.0f;
  fractal.inputs["diminish"] = 0.5f;
  fractal.outputs["out"] = materialx::Type::Float;
  const materialx::Graph pivot_source{{position, scalar, fractal}};
  EXPECT_FALSE(materialx::validate(pivot_source));
  ShaderGraph unchanged;
  ShaderNode *sentinel = unchanged.create_node<MathNode>();
  sentinel->name = "sentinel";
  const std::vector<ShaderNode *> original_nodes(unchanged.nodes.begin(), unchanged.nodes.end());
  EXPECT_FALSE(materialx::lower(pivot_source, &unchanged));
  ASSERT_EQ(unchanged.nodes.size(), original_nodes.size());
  for (size_t i = 0; i < original_nodes.size(); ++i) {
    EXPECT_EQ(unchanged.nodes[i], original_nodes[i]);
  }
  EXPECT_TRUE(std::any_of(unchanged.nodes.begin(), unchanged.nodes.end(), [](ShaderNode *node) {
    return node->name == "sentinel";
  }));

  fractal.links.erase("pivot");
  fractal.links["amplitude"] = {"Vector", "out", materialx::Type::Vector3};
  const materialx::Graph wrong_type{{position, scalar, vector, fractal}};
  EXPECT_FALSE(materialx::validate(wrong_type));
  EXPECT_FALSE(materialx::lower(wrong_type, &unchanged));
  ASSERT_EQ(unchanged.nodes.size(), original_nodes.size());
  for (size_t i = 0; i < original_nodes.size(); ++i) {
    EXPECT_EQ(unchanged.nodes[i], original_nodes[i]);
  }
}

TEST(materialx_graph, lowers_noise3d_contract_forms_with_post_noise_transforms)
{
  materialx::Node position{"Position", "ND_constant_vector3"}; position.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f); position.outputs["out"] = materialx::Type::Vector3;
  const struct { const char *id; materialx::Type type; bool vector_amplitude; } cases[] = {{"ND_noise3d_float", materialx::Type::Float, false}, {"ND_noise3d_color3", materialx::Type::Color3, true}, {"ND_noise3d_color3FA", materialx::Type::Color3, false}};
  for (const auto &test : cases) {
    materialx::Node noise{"Noise", test.id}; noise.inputs["pivot"] = 0.25f; if (test.vector_amplitude) noise.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f); else noise.inputs["amplitude"] = 0.5f; noise.links["position"] = {"Position", "out", materialx::Type::Vector3}; noise.outputs["out"] = test.type;
    ShaderGraph graph; ASSERT_TRUE(materialx::lower({{position, noise}}, &graph)) << test.id;
    MaterialXNoiseNode *texture = nullptr; for (ShaderNode *node : graph.nodes) texture = texture ? texture : dynamic_cast<MaterialXNoiseNode *>(node);
    ASSERT_NE(texture, nullptr) << test.id; EXPECT_EQ(texture->get_dimensions(), 3) << test.id;
    EXPECT_FALSE(texture->get_use_normalize()) << test.id;
    EXPECT_FLOAT_EQ(texture->get_detail(), 0.0f) << test.id;
  }
}

TEST(materialx_graph, wires_linked_scalar_noise3d_controls_and_remap_bounds)
{
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node high{"High", "ND_constant_float"};
  high.inputs["value"] = 0.75f;
  high.outputs["out"] = materialx::Type::Float;
  materialx::Node remap{"Remap", "ND_remap_float"};
  remap.inputs["in"] = 0.5f;
  remap.inputs["outlow"] = -0.8f;
  remap.links["inlow"] = {"Scalar", "out", materialx::Type::Float};
  remap.links["inhigh"] = {"High", "out", materialx::Type::Float};
  remap.links["outhigh"] = {"High", "out", materialx::Type::Float};
  remap.outputs["out"] = materialx::Type::Float;
  materialx::Node noise{"Noise", "ND_noise3d_float"};
  noise.links["position"] = {"Position", "out", materialx::Type::Vector3};
  noise.links["amplitude"] = {"Remap", "out", materialx::Type::Float};
  noise.links["pivot"] = {"Scalar", "out", materialx::Type::Float};
  noise.outputs["out"] = materialx::Type::Float;
  const materialx::Graph source{{position, scalar, high, remap, noise}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MapRangeNode *range = nullptr;
  MathNode *amplitude = nullptr;
  MathNode *pivot = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    range = node->name == "Remap" ? dynamic_cast<MapRangeNode *>(node) : range;
    amplitude = node->name == "Noise.amplitude" ? dynamic_cast<MathNode *>(node) : amplitude;
    pivot = node->name == "Noise" ? dynamic_cast<MathNode *>(node) : pivot;
  }
  ASSERT_NE(range, nullptr);
  ASSERT_NE(amplitude, nullptr);
  ASSERT_NE(pivot, nullptr);
  ASSERT_NE(range->input("From Min")->link, nullptr);
  EXPECT_EQ(range->input("From Min")->link->parent->name, "Scalar");
  ASSERT_NE(range->input("From Max")->link, nullptr);
  EXPECT_EQ(range->input("From Max")->link->parent->name, "High");
  ASSERT_NE(range->input("To Max")->link, nullptr);
  EXPECT_EQ(range->input("To Max")->link->parent->name, "High");
  ASSERT_NE(amplitude->input("Value2")->link, nullptr);
  EXPECT_EQ(amplitude->input("Value2")->link->parent->name, "Remap");
  ASSERT_NE(pivot->input("Value2")->link, nullptr);
  EXPECT_EQ(pivot->input("Value2")->link->parent->name, "Scalar");
}

TEST(materialx_graph, lowers_multichannel_noise_with_materialx_channel_hashes)
{
  /* MaterialX uses real vector Perlin noise for the first three channels, not
   * extra scalar samples at arbitrary coordinate offsets. Its genosl helpers
   * implement noise2d_vector2/vector3 as mx_noise("snoise", x, y), while MDL /
   * GLSL route those nodedefs through mx_perlin_noise_float3(); only
   * four-channel noise adds a fourth scalar sample at (19, 73)/(19, 73, 29).
   */
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    const char *coordinate_name;
    const char *coordinate_node;
    materialx::Type coordinate_type;
    materialx::Type output_type;
    int dimensions;
    bool vector2;
    bool four_channel;
  } cases[] = {{"ND_noise2d_vector2", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Vector2, 2, true, false},
               {"ND_noise2d_vector3", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Vector3, 2, false, false},
               {"ND_noise2d_vector4", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Vector4, 2, false, true},
               {"ND_noise3d_vector2", "position", "Position", materialx::Type::Vector3, materialx::Type::Vector2, 3, true, false},
               {"ND_noise3d_vector3", "position", "Position", materialx::Type::Vector3, materialx::Type::Vector3, 3, false, false},
               {"ND_noise3d_vector4", "position", "Position", materialx::Type::Vector3, materialx::Type::Vector4, 3, false, true}};

  for (const auto &test : cases) {
    materialx::Node noise{"Noise", test.id};
    noise.inputs["pivot"] = 0.25f;
    if (test.vector2) {
      noise.vector2_inputs["amplitude"] = make_float2(0.5f, 0.75f);
    }
    else if (test.four_channel) {
      noise.vector4_inputs["amplitude"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
    }
    else {
      noise.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f);
    }
    noise.links[test.coordinate_name] = {test.coordinate_node, "out", test.coordinate_type};
    noise.outputs["out"] = test.output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, position, noise}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *node : graph.nodes) {
      lowered[node->name.string()] = node;
    }

    auto *noise_texture = dynamic_cast<MaterialXNoiseNode *>(lowered["Noise.noise"]);
    auto *separate = dynamic_cast<SeparateColorNode *>(lowered["Noise.separate"]);
    ASSERT_NE(noise_texture, nullptr) << test.id;
    ASSERT_NE(separate, nullptr) << test.id;
    EXPECT_EQ(noise_texture->get_dimensions(), test.dimensions) << test.id;
    EXPECT_FALSE(noise_texture->get_use_materialx_vector_fbm()) << test.id;
    EXPECT_EQ(separate->input("Color")->link, noise_texture->output("Color")) << test.id;

    auto *x_amplitude = dynamic_cast<MathNode *>(lowered["Noise.X.amplitude"]);
    auto *y_amplitude = dynamic_cast<MathNode *>(lowered["Noise.Y.amplitude"]);
    ASSERT_NE(x_amplitude, nullptr) << test.id;
    ASSERT_NE(y_amplitude, nullptr) << test.id;
    EXPECT_EQ(separate->output("Red")->links[0], x_amplitude->input("Value1")) << test.id;
    EXPECT_EQ(separate->output("Green")->links[0], y_amplitude->input("Value1")) << test.id;
    if (test.vector2) {
      EXPECT_EQ(lowered.find("Noise.Z.amplitude"), lowered.end()) << test.id;
    }
    else {
      auto *z_amplitude = dynamic_cast<MathNode *>(lowered["Noise.Z.amplitude"]);
      ASSERT_NE(z_amplitude, nullptr) << test.id;
      EXPECT_EQ(separate->output("Blue")->links[0], z_amplitude->input("Value1")) << test.id;
    }

    if (test.four_channel) {
      auto *fourth_noise = dynamic_cast<MaterialXNoiseNode *>(lowered["Noise.W.noise"]);
      auto *w_offset = dynamic_cast<VectorMathNode *>(lowered["Noise.W.offset"]);
      ASSERT_NE(fourth_noise, nullptr) << test.id;
      ASSERT_NE(w_offset, nullptr) << test.id;
      EXPECT_EQ(w_offset->get_math_type(), NODE_VECTOR_MATH_ADD) << test.id;
      EXPECT_EQ(w_offset->get_vector2(),
                test.dimensions == 2 ? make_float3(19.0f, 73.0f, 0.0f) :
                                       make_float3(19.0f, 73.0f, 29.0f))
          << test.id;
      ASSERT_NE(fourth_noise->input("Vector")->link, nullptr) << test.id;
    }
  }
}

TEST(materialx_graph, materialx_vector_fbm_sums_vector_perlin_octaves)
{
  const float2 point2 = make_float2(0.125f, 0.875f);
  const float3 octave2_0 = mtlx_perlin_noise_float3(point2);
  const float3 octave2_1 = mtlx_perlin_noise_float3(2.75f * point2);
  const float3 octave2_2 = mtlx_perlin_noise_float3(2.75f * 2.75f * point2);
  const float3 f2 = mtlx_fbm_float3(point2, 2.0f, 0.625f, 2.75f);
  const float3 expected2 = octave2_0 + 0.625f * octave2_1 + 0.625f * 0.625f * octave2_2;
  EXPECT_NEAR(f2.x, expected2.x, 1.0e-6f);
  EXPECT_NEAR(f2.y, expected2.y, 1.0e-6f);
  EXPECT_NEAR(f2.z, expected2.z, 1.0e-6f);
  EXPECT_GT(len(f2 - octave2_0), 1.0e-4f);

  const float3 point3 = make_float3(0.125f, 0.5f, 0.875f);
  const float3 octave3_0 = mtlx_perlin_noise_float3(point3);
  const float3 octave3_1 = mtlx_perlin_noise_float3(2.25f * point3);
  const float3 octave3_2 = mtlx_perlin_noise_float3(2.25f * 2.25f * point3);
  const float3 octave3_3 = mtlx_perlin_noise_float3(2.25f * 2.25f * 2.25f * point3);
  const float3 f3 = mtlx_fbm_float3(point3, 3.0f, 0.375f, 2.25f);
  const float3 expected3 = octave3_0 + 0.375f * octave3_1 + 0.375f * 0.375f * octave3_2 +
                           0.375f * 0.375f * 0.375f * octave3_3;
  EXPECT_NEAR(f3.x, expected3.x, 1.0e-6f);
  EXPECT_NEAR(f3.y, expected3.y, 1.0e-6f);
  EXPECT_NEAR(f3.z, expected3.z, 1.0e-6f);
  EXPECT_GT(len(f3 - octave3_0), 1.0e-4f);
}

TEST(materialx_graph, materialx_fractal_vector2_uses_scalar_offset_second_channel)
{
  /* MaterialX's plain vector2 noise takes XY from the vector-valued Perlin
   * result, but fractal vector2 does not: genosl/include/mx_funcs.h defines
   * vector2 mx_fbm(point) as scalar mx_fbm(position) plus scalar mx_fbm at
   * position + point(19, 193, 17). */
  const float detail = 2.0f;
  const float diminish = 0.375f;
  const float lacunarity = 2.75f;
  const float3 point = make_float3(0.125f, 0.5f, 0.875f);
  const float3 vector_fbm = mtlx_fbm_float3(point, detail, diminish, lacunarity);
  const float3 vector2_fbm = mtlx_fbm_vector2_float3(point, detail, diminish, lacunarity);
  const float x = mtlx_fractal_noise_float(point, detail, diminish, lacunarity);
  const float y = mtlx_fractal_noise_float(
      point + make_float3(19.0f, 193.0f, 17.0f), detail, diminish, lacunarity);

  EXPECT_NEAR(vector2_fbm.x, x, 1.0e-6f);
  EXPECT_NEAR(vector2_fbm.y, y, 1.0e-6f);
  EXPECT_FLOAT_EQ(vector2_fbm.z, 0.0f);
  EXPECT_GT(fabsf(vector2_fbm.y - vector_fbm.y), 1.0e-4f);
}

TEST(materialx_graph, materialx_fractal2d_vector2_matches_reference_iterative_lacunarity)
{
  /* nb4 contract K1 (ND_fractal2d_vector2 / vector2FA at texcoord (5.433,
   * 2.719), octaves 4, lacunarity 2.37, diminish 0.6) rendered outside its
   * 4e-6 window in Cycles: channel Y was evaluated by Blender's noise_fbm at
   * lacunarity^i * p, while mx_fractal2d_noise_float rescales p each octave.
   * At this point the two orders differ by 1.57e-5. Expected values are the
   * MaterialX CPU reference (a float64 port of mx_noise.glsl evaluated on
   * fp32 inputs, the same reference as the golden .inc generators), unscaled
   * by amplitude. */
  const struct {
    float2 p;
    int octaves;
    float lacunarity;
    float diminish;
    float x;
    float y;
  } cases[] = {
      {make_float2(5.433f, 2.719f), 4, 2.37f, 0.6f, 0.205581298f, -0.315175246f},
      {make_float2(2.613f, -0.459f), 4, 2.37f, 0.6f, -0.6501807f, -0.253383134f},
      {make_float2(-1.882f, 3.141f), 7, 2.71f, -0.8f, 0.0173306487f, -0.142812021f},
      {make_float2(11.25f, -7.5f), 3, 1.83f, 1.25f, -0.442145833f, -0.453338551f},
  };
  for (const auto &test : cases) {
    const float3 value = mtlx_fbm_vector2_float3(
        test.p, float(test.octaves - 1), test.diminish, test.lacunarity);
    EXPECT_NEAR(value.x, test.x, 2.0e-6f) << test.p.x << "," << test.p.y;
    EXPECT_NEAR(value.y, test.y, 2.0e-6f) << test.p.x << "," << test.p.y;
    EXPECT_FLOAT_EQ(value.z, 0.0f);
  }
  /* The old evaluation order is measurably outside the contract window here,
   * so this test fails if the vector2 path regresses to noise_fbm. */
  const float2 k1 = make_float2(5.433f, 2.719f) + make_float2(19.0f, 193.0f);
  EXPECT_GT(fabsf(noise_fbm(k1, 3.0f, 0.6f, 2.37f, false) - -0.315175246f), 1.0e-5f);
}

TEST(materialx_graph, lowers_homogeneous_fractal2d_contracts)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  const struct {
    const char *id;
    materialx::Type type;
    bool scalar_amplitude;
    int components;
  } cases[] = {{"ND_fractal2d_float", materialx::Type::Float, true, 1},
               {"ND_fractal2d_color3", materialx::Type::Color3, false, 3},
               {"ND_fractal2d_color3FA", materialx::Type::Color3, true, 3},
               {"ND_fractal2d_vector2", materialx::Type::Vector2, false, 2},
               {"ND_fractal2d_vector2FA", materialx::Type::Vector2, true, 2},
               {"ND_fractal2d_vector3", materialx::Type::Vector3, false, 3},
               {"ND_fractal2d_vector3FA", materialx::Type::Vector3, true, 3}};

  for (const auto &test : cases) {
    materialx::Node fractal{"Fractal", test.id};
    fractal.int_inputs["octaves"] = 5;
    fractal.inputs["lacunarity"] = 2.75f;
    fractal.inputs["diminish"] = 0.625f;
    if (test.scalar_amplitude) {
      fractal.inputs["amplitude"] = 0.5f;
    }
    else if (test.components == 2) {
      fractal.vector2_inputs["amplitude"] = make_float2(0.5f, 0.75f);
    }
    else {
      fractal.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f);
    }
    fractal.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
    fractal.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, fractal}}, &graph)) << test.id;
    MaterialXNoiseNode *texture = nullptr;
    ShaderNode *lowered = nullptr;
    MixNode *color_amplitude = nullptr;
    SeparateColorNode *vector_separate = nullptr;
    for (ShaderNode *node : graph.nodes) {
      texture = texture ? texture : dynamic_cast<MaterialXNoiseNode *>(node);
      lowered = node->name == "Fractal" ? node : lowered;
      color_amplitude = node->name == "Fractal.amplitude" ? dynamic_cast<MixNode *>(node) :
                                                             color_amplitude;
      vector_separate = node->name == "Fractal.separate" ? dynamic_cast<SeparateColorNode *>(node) :
                                                            vector_separate;
    }
    ASSERT_NE(texture, nullptr) << test.id;
    ASSERT_NE(lowered, nullptr) << test.id;
    EXPECT_EQ(texture->get_dimensions(), 2) << test.id;
    EXPECT_EQ(texture->get_type(), NODE_NOISE_FBM) << test.id;
    EXPECT_FALSE(texture->get_use_normalize()) << test.id;
    EXPECT_FLOAT_EQ(texture->get_detail(), 4.0f) << test.id;
    EXPECT_FLOAT_EQ(texture->get_lacunarity(), 2.75f) << test.id;
    EXPECT_FLOAT_EQ(texture->get_roughness(), 0.625f) << test.id;
    /* The scalar variant too: Fac is the exact MaterialX scalar fractal. */
    EXPECT_TRUE(texture->get_use_materialx_vector_fbm()) << test.id;
    EXPECT_EQ(texture->get_use_materialx_vector2_fbm(), test.type == materialx::Type::Vector2)
        << test.id;
    ASSERT_NE(texture->input("Vector")->link, nullptr) << test.id;
    EXPECT_NE(texture->input("Vector")->link->parent, nullptr) << test.id;

    if (test.type == materialx::Type::Float) {
      MathNode *amplitude = dynamic_cast<MathNode *>(lowered);
      ASSERT_NE(amplitude, nullptr) << test.id;
      EXPECT_EQ(amplitude->get_math_type(), NODE_MATH_MULTIPLY) << test.id;
      EXPECT_FLOAT_EQ(amplitude->get_value2(), 0.5f) << test.id;
      EXPECT_EQ(texture->output("Fac")->links[0], amplitude->input("Value1")) << test.id;
      continue;
    }
    if (test.type == materialx::Type::Color3) {
      color_amplitude = dynamic_cast<MixNode *>(lowered);
      ASSERT_NE(color_amplitude, nullptr) << test.id;
      EXPECT_EQ(texture->output("Color")->links[0], color_amplitude->input("Color1")) << test.id;
      EXPECT_EQ(color_amplitude->get_color2(), test.scalar_amplitude ? make_float3(0.5f) :
                                                                       make_float3(0.5f, 0.75f, 1.0f))
          << test.id;
      continue;
    }

    ASSERT_NE(vector_separate, nullptr) << test.id;
    EXPECT_EQ(texture->output("Color")->links[0], vector_separate->input("Color")) << test.id;
    for (const auto &[channel, source, expected_amplitude] :
         {std::tuple{"X", "Red", 0.5f},
          std::tuple{"Y", "Green", test.scalar_amplitude ? 0.5f : 0.75f},
          std::tuple{"Z", "Blue", test.scalar_amplitude ? 0.5f : 1.0f}})
    {
      if (test.components == 2 && channel[0] == 'Z') {
        EXPECT_EQ(lowered->input("Z")->link, nullptr) << test.id;
        continue;
      }
      MathNode *amplitude = nullptr;
      for (ShaderNode *node : graph.nodes) {
        amplitude = node->name == string("Fractal.") + channel + ".amplitude" ?
                        dynamic_cast<MathNode *>(node) :
                        amplitude;
      }
      ASSERT_NE(amplitude, nullptr) << test.id << "." << channel;
      EXPECT_EQ(amplitude->get_math_type(), NODE_MATH_MULTIPLY) << test.id;
      EXPECT_FLOAT_EQ(amplitude->get_value2(), expected_amplitude) << test.id;
      EXPECT_EQ(vector_separate->output(source)->links[0], amplitude->input("Value1")) << test.id;
      EXPECT_EQ(amplitude->output("Value")->links[0], lowered->input(channel)) << test.id;
    }
  }
}

TEST(materialx_graph, rejects_invalid_fractal2d_contracts_atomically)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  const struct {
    const char *id;
    bool vector2;
  } cases[] = {{"ND_fractal2d_float", false},
               {"ND_fractal2d_color3", false},
               {"ND_fractal2d_color3FA", false},
               {"ND_fractal2d_vector2", true},
               {"ND_fractal2d_vector2FA", true},
               {"ND_fractal2d_vector3", false},
               {"ND_fractal2d_vector3FA", false}};

  for (const auto &test : cases) {
    materialx::Node fractal{"Fractal", test.id};
    fractal.int_inputs["octaves"] = 0;
    fractal.inputs["lacunarity"] = std::numeric_limits<float>::infinity();
    fractal.inputs["diminish"] = 0.5f;
    const bool scalar_amplitude = string(test.id).find("FA") != string::npos ||
                                  string(test.id).find("float") != string::npos;
    if (scalar_amplitude) {
      fractal.inputs["amplitude"] = 1.0f;
    }
    else if (test.vector2) {
      fractal.vector2_inputs["amplitude"] = make_float2(1.0f, 1.0f);
    }
    else {
      fractal.vector3_inputs["amplitude"] = make_float3(1.0f, 1.0f, 1.0f);
    }
    fractal.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
    fractal.outputs["out"] = string(test.id).find("float") != string::npos ? materialx::Type::Float :
                              string(test.id).find("color3") != string::npos ? materialx::Type::Color3 :
                              test.vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;

    EXPECT_FALSE(materialx::validate({{texcoord, fractal}})) << test.id;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{texcoord, fractal}}, &graph)) << test.id;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << test.id;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link) << test.id;
  }
}

TEST(materialx_graph, lowers_cellnoise_family_to_native_white_noise)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node position;
  position.name = "Position";
  position.nodedef = "ND_constant_vector3";
  position.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    const char *input_name;
    const char *source_name;
    materialx::Type input_type;
    int dimensions;
  } cases[] = {{"ND_cellnoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, 2},
               {"ND_cellnoise3d_float", "position", "Position", materialx::Type::Vector3, 3}};

  for (const auto &test : cases) {
    materialx::Node cellnoise;
    cellnoise.name = "CellNoise";
    cellnoise.nodedef = test.id;
    cellnoise.links[test.input_name] = {test.source_name, "out", test.input_type};
    cellnoise.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, position, cellnoise}}, &graph)) << test.id;

    MaterialXCellNoiseNode *white_noise = nullptr;
    for (ShaderNode *node : graph.nodes) {
      white_noise = node->name == "CellNoise" ? dynamic_cast<MaterialXCellNoiseNode *>(node) :
                                                white_noise;
    }
    ASSERT_NE(white_noise, nullptr) << test.id;
    EXPECT_EQ(white_noise->get_dimensions(), test.dimensions) << test.id;
    ASSERT_NE(white_noise->input("Vector")->link, nullptr) << test.id;
    VectorMathNode *floor = nullptr;
    for (ShaderNode *node : graph.nodes) {
      floor = node->name == "CellNoise.floor" ? dynamic_cast<VectorMathNode *>(node) : floor;
    }
    ASSERT_NE(floor, nullptr) << test.id;
    EXPECT_EQ(floor->get_math_type(), NODE_VECTOR_MATH_FLOOR) << test.id;
    ASSERT_NE(floor->input("Vector1")->link, nullptr) << test.id;
  }
}

TEST(materialx_graph, lowers_cellnoise_family_with_literal_coordinates)
{
  const struct {
    const char *id;
    const char *input_name;
    materialx::Type input_type;
    int dimensions;
  } cases[] = {{"ND_cellnoise2d_float", "texcoord", materialx::Type::Vector2, 2},
               {"ND_cellnoise3d_float", "position", materialx::Type::Vector3, 3}};

  for (const auto &test : cases) {
    materialx::Node cellnoise;
    cellnoise.name = "CellNoise";
    cellnoise.nodedef = test.id;
    if (test.input_type == materialx::Type::Vector2) {
      cellnoise.vector2_inputs[test.input_name] = make_float2(0.125f, 0.875f);
    }
    else {
      cellnoise.vector3_inputs[test.input_name] = make_float3(0.25f, 0.5f, 0.75f);
    }
    cellnoise.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{cellnoise}}, &graph)) << test.id;

    MaterialXCellNoiseNode *white_noise = nullptr;
    VectorMathNode *floor = nullptr;
    for (ShaderNode *node : graph.nodes) {
      white_noise = node->name == "CellNoise" ? dynamic_cast<MaterialXCellNoiseNode *>(node) :
                                                white_noise;
      floor = node->name == "CellNoise.floor" ? dynamic_cast<VectorMathNode *>(node) : floor;
    }
    ASSERT_NE(white_noise, nullptr) << test.id;
    ASSERT_NE(floor, nullptr) << test.id;
    EXPECT_EQ(floor->get_math_type(), NODE_VECTOR_MATH_FLOOR) << test.id;
    EXPECT_EQ(floor->input("Vector1")->link, nullptr) << test.id;
    EXPECT_EQ(floor->get_vector1(), test.input_type == materialx::Type::Vector2 ?
                                      make_float3(0.125f, 0.875f, 0.0f) :
                                      make_float3(0.25f, 0.5f, 0.75f))
        << test.id;
    EXPECT_EQ(white_noise->get_dimensions(), test.dimensions) << test.id;
    EXPECT_NE(white_noise->input("Vector")->link, nullptr) << test.id;
  }
}

TEST(materialx_graph, lowers_worleynoise_distance_subset_to_native_voronoi)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node position;
  position.name = "Position";
  position.nodedef = "ND_constant_vector3";
  position.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    const char *input_name;
    const char *source_name;
    materialx::Type input_type;
    materialx::Type output_type;
    int dimensions;
  } cases[] = {{"ND_worleynoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Float, 2},
               {"ND_worleynoise3d_float", "position", "Position", materialx::Type::Vector3, materialx::Type::Float, 3},
               {"ND_worleynoise2d_vector2", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Vector2, 2},
               {"ND_worleynoise3d_vector2", "position", "Position", materialx::Type::Vector3, materialx::Type::Vector2, 3},
               {"ND_worleynoise2d_vector3", "texcoord", "Texcoord", materialx::Type::Vector2, materialx::Type::Vector3, 2},
               {"ND_worleynoise3d_vector3", "position", "Position", materialx::Type::Vector3, materialx::Type::Vector3, 3}};

  for (const auto &test : cases) {
    materialx::Node worley;
    worley.name = "Worley";
    worley.nodedef = test.id;
    worley.links[test.input_name] = {test.source_name, "out", test.input_type};
    worley.inputs["jitter"] = 0.625f;
    worley.int_inputs["style"] = 0;
    worley.outputs["out"] = test.output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, position, worley}}, &graph)) << test.id;

    std::vector<MaterialXWorleyNode *> voronoi_nodes;
    ShaderNode *lowered = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(node)) {
        voronoi_nodes.push_back(voronoi);
      }
      lowered = node->name == "Worley" ? node : lowered;
    }
    ASSERT_NE(lowered, nullptr) << test.id;
    ASSERT_EQ(voronoi_nodes.size(), test.output_type == materialx::Type::Float ? 1 :
                                     test.output_type == materialx::Type::Vector2 ? 2 : 3)
        << test.id;
    for (MaterialXWorleyNode *voronoi : voronoi_nodes) {
      EXPECT_EQ(voronoi->get_dimensions(), test.dimensions) << test.id;
      EXPECT_FLOAT_EQ(voronoi->get_randomness(), 0.625f) << test.id;
      EXPECT_FLOAT_EQ(voronoi->get_scale(), 1.0f) << test.id;
      ASSERT_NE(voronoi->input("Vector")->link, nullptr) << test.id;
    }
    if (test.output_type == materialx::Type::Vector2 || test.output_type == materialx::Type::Vector3) {
      EXPECT_NE(dynamic_cast<CombineXYZNode *>(lowered), nullptr) << test.id;
      EXPECT_EQ(voronoi_nodes[0]->output("Distance")->links[0], lowered->input("X")) << test.id;
      EXPECT_EQ(voronoi_nodes[1]->output("Distance")->links[0], lowered->input("Y")) << test.id;
      if (test.output_type == materialx::Type::Vector3) {
        EXPECT_EQ(voronoi_nodes[2]->name, "Worley.f3") << test.id;
        EXPECT_EQ(voronoi_nodes[2]->output("Distance")->links[0], lowered->input("Z")) << test.id;
      }
    }
    else {
      EXPECT_EQ(lowered, voronoi_nodes[0]) << test.id;
    }
  }
}

TEST(materialx_graph, lowers_worleynoise_distance_subset_with_literal_coordinates)
{
  const struct {
    const char *id;
    const char *input_name;
    materialx::Type input_type;
    materialx::Type output_type;
    int dimensions;
  } cases[] = {{"ND_worleynoise2d_float", "texcoord", materialx::Type::Vector2, materialx::Type::Float, 2},
               {"ND_worleynoise3d_float", "position", materialx::Type::Vector3, materialx::Type::Float, 3},
               {"ND_worleynoise2d_vector2", "texcoord", materialx::Type::Vector2, materialx::Type::Vector2, 2},
               {"ND_worleynoise3d_vector2", "position", materialx::Type::Vector3, materialx::Type::Vector2, 3},
               {"ND_worleynoise2d_vector3", "texcoord", materialx::Type::Vector2, materialx::Type::Vector3, 2},
               {"ND_worleynoise3d_vector3", "position", materialx::Type::Vector3, materialx::Type::Vector3, 3}};

  for (const auto &test : cases) {
    materialx::Node worley{"Worley", test.id};
    if (test.input_type == materialx::Type::Vector2) {
      worley.vector2_inputs[test.input_name] = make_float2(0.125f, 0.875f);
    }
    else {
      worley.vector3_inputs[test.input_name] = make_float3(0.25f, 0.5f, 0.75f);
    }
    worley.inputs["jitter"] = 0.625f;
    worley.int_inputs["style"] = 0;
    worley.outputs["out"] = test.output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{worley}}, &graph)) << test.id;

    std::vector<MaterialXWorleyNode *> voronoi_nodes;
    for (ShaderNode *node : graph.nodes) {
      if (auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(node)) {
        voronoi_nodes.push_back(voronoi);
      }
    }
    ASSERT_EQ(voronoi_nodes.size(), test.output_type == materialx::Type::Float ? 1 :
                                     test.output_type == materialx::Type::Vector2 ? 2 : 3)
        << test.id;
    for (MaterialXWorleyNode *voronoi : voronoi_nodes) {
      EXPECT_EQ(voronoi->get_dimensions(), test.dimensions) << test.id;
      EXPECT_FLOAT_EQ(voronoi->get_randomness(), 0.625f) << test.id;
      /* b7x L0/L1: an unlinked Vector is LINK_TEXTURE_GENERATED, so
       * ShaderGraph::default_inputs() would replace a set_vector() literal by
       * the default geometry. The literal must arrive through a link. */
      EXPECT_TRUE(voronoi->input("Vector")->flags() & SocketType::LINK_TEXTURE_GENERATED);
      ASSERT_NE(voronoi->input("Vector")->link, nullptr) << test.id;
      ShaderNode *producer = voronoi->input("Vector")->link->parent;
      if (dynamic_cast<ConvertNode *>(producer) != nullptr) {
        ASSERT_NE(producer->inputs[0]->link, nullptr);
        producer = producer->inputs[0]->link->parent; /* vector -> point */
      }
      auto *carrier = dynamic_cast<CombineXYZNode *>(producer);
      ASSERT_NE(carrier, nullptr) << test.id;
      EXPECT_EQ(make_float3(carrier->get_x(), carrier->get_y(), carrier->get_z()),
                test.input_type == materialx::Type::Vector2 ? make_float3(0.125f, 0.875f, 0.0f) :
                                                              make_float3(0.25f, 0.5f, 0.75f))
          << test.id;
    }
  }
}

TEST(materialx_graph, rejects_invalid_worleynoise_distance_subset_atomically)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node worley{"Worley", "ND_worleynoise2d_float"};
  worley.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  worley.inputs["jitter"] = 1.25f;
  worley.int_inputs["style"] = 1;
  worley.outputs["out"] = materialx::Type::Float;

  EXPECT_FALSE(materialx::validate({{texcoord, worley}}));
  ShaderGraph graph;
  graph.create_node<ValueNode>()->name = "Sentinel";
  const size_t original_node_count = graph.nodes.size();
  ASSERT_FALSE(materialx::lower({{texcoord, worley}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, rejects_invalid_cellnoise_before_mutating_destination)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node cellnoise;
  cellnoise.name = "CellNoise";
  cellnoise.nodedef = "ND_cellnoise3d_float";
  cellnoise.links["position"] = {"Texcoord", "out", materialx::Type::Vector2};
  cellnoise.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  graph.create_node<ValueNode>()->name = "Sentinel";
  const size_t original_node_count = graph.nodes.size();
  ASSERT_FALSE(materialx::lower({{texcoord, cellnoise}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
  bool sentinel_seen = false;
  for (ShaderNode *node : graph.nodes) {
    sentinel_seen |= node->name == "Sentinel";
  }
  EXPECT_TRUE(sentinel_seen);
}

TEST(materialx_graph, lowers_unifiednoise_literal_type_branches)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    const char *input_name;
    const char *source_name;
    materialx::Type input_type;
    int type;
    int noise_dimensions;
  } cases[] = {{"ND_unifiednoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, 0, 2},
               {"ND_unifiednoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, 1, 2},
               {"ND_unifiednoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, 2, 2},
               {"ND_unifiednoise2d_float", "texcoord", "Texcoord", materialx::Type::Vector2, 3, 3},
               {"ND_unifiednoise3d_float", "position", "Position", materialx::Type::Vector3, 0, 3},
               {"ND_unifiednoise3d_float", "position", "Position", materialx::Type::Vector3, 1, 3},
               {"ND_unifiednoise3d_float", "position", "Position", materialx::Type::Vector3, 2, 3},
               {"ND_unifiednoise3d_float", "position", "Position", materialx::Type::Vector3, 3, 3}};

  for (const auto &test : cases) {
    materialx::Node noise{"Unified", test.id};
    noise.links[test.input_name] = {test.source_name, "out", test.input_type};
    noise.inputs = {{"jitter", 0.625f},
                    {"outmin", 0.2f},
                    {"outmax", 0.8f},
                    {"lacunarity", 2.5f},
                    {"diminish", 0.375f}};
    noise.int_inputs = {{"clampoutput", 1}, {"octaves", 4}, {"type", test.type}, {"style", 0}};
    if (test.input_type == materialx::Type::Vector2) {
      noise.vector2_inputs["freq"] = make_float2(2.0f, 3.0f);
      noise.vector2_inputs["offset"] = make_float2(0.25f, 0.5f);
    }
    else {
      noise.vector3_inputs["freq"] = make_float3(2.0f, 3.0f, 4.0f);
      noise.vector3_inputs["offset"] = make_float3(0.25f, 0.5f, 0.75f);
    }
    if (test.type == 0 || test.type == 1 || test.type == 3) {
      noise.inputs["jitter"] = 1.0f;
    }
    noise.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, position, noise}}, &graph)) << test.id << ":" << test.type;

    MapRangeNode *range = nullptr;
    VectorMathNode *frequency = nullptr;
    VectorMathNode *offset = nullptr;
    ShaderNode *sample = nullptr;
    for (ShaderNode *node : graph.nodes) {
      range = node->name == "Unified" ? dynamic_cast<MapRangeNode *>(node) : range;
      frequency = node->name == "Unified.frequency" ? dynamic_cast<VectorMathNode *>(node) :
                                                       frequency;
      offset = node->name == "Unified.offset" ? dynamic_cast<VectorMathNode *>(node) : offset;
      if (test.type == 0) {
        sample = node->name == "Unified.perlin" ? node : sample;
      }
      else if (test.type == 1) {
        sample = node->name == "Unified.cell" ? node : sample;
      }
      else if (test.type == 2) {
        sample = node->name == "Unified.worley" ? node : sample;
      }
      else {
        sample = node->name == "Unified.fractal" ? node : sample;
      }
    }
    ASSERT_NE(range, nullptr) << test.id << ":" << test.type;
    EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR) << test.id << ":" << test.type;
    EXPECT_TRUE(range->get_clamp()) << test.id << ":" << test.type;
    EXPECT_FLOAT_EQ(range->get_to_min(), 0.2f) << test.id << ":" << test.type;
    EXPECT_FLOAT_EQ(range->get_to_max(), 0.8f) << test.id << ":" << test.type;
    ASSERT_NE(frequency, nullptr) << test.id << ":" << test.type;
    ASSERT_NE(offset, nullptr) << test.id << ":" << test.type;
    EXPECT_EQ(frequency->get_math_type(), NODE_VECTOR_MATH_MULTIPLY) << test.id << ":"
                                                                     << test.type;
    EXPECT_EQ(offset->get_math_type(), NODE_VECTOR_MATH_ADD) << test.id << ":" << test.type;
    EXPECT_EQ(frequency->get_vector2(), test.input_type == materialx::Type::Vector2 ?
                                             make_float3(2.0f, 3.0f, 0.0f) :
                                             make_float3(2.0f, 3.0f, 4.0f))
        << test.id << ":" << test.type;
    EXPECT_EQ(offset->get_vector2(), test.input_type == materialx::Type::Vector2 ?
                                          make_float3(0.25f, 0.5f, 0.0f) :
                                          make_float3(0.25f, 0.5f, 0.75f))
        << test.id << ":" << test.type;
    ASSERT_NE(sample, nullptr) << test.id << ":" << test.type;
    if (auto *noise_node = dynamic_cast<MaterialXNoiseNode *>(sample)) {
      EXPECT_EQ(noise_node->get_dimensions(), test.noise_dimensions) << test.id << ":" << test.type;
      /* Both dimensions evaluate MaterialX's raw Perlin / fractal. */
      EXPECT_FALSE(noise_node->get_use_normalize()) << test.id << ":" << test.type;
      if (test.type == 0) {
        EXPECT_FLOAT_EQ(noise_node->get_detail(), 0.0f) << test.id << ":" << test.type;
      }
      if (test.type == 3) {
        EXPECT_EQ(noise_node->get_type(), NODE_NOISE_FBM) << test.id << ":" << test.type;
        EXPECT_TRUE(noise_node->get_use_materialx_vector_fbm()) << test.id << ":" << test.type;
        /* detail = octaves - 1 (4 octaves) in 2D and 3D alike. */
        EXPECT_FLOAT_EQ(noise_node->get_detail(), 3.0f)
            << test.id << ":" << test.type;
        EXPECT_FLOAT_EQ(noise_node->get_lacunarity(), 2.5f) << test.id << ":" << test.type;
        EXPECT_FLOAT_EQ(noise_node->get_roughness(), 0.375f) << test.id << ":" << test.type;
      }
    }
    else if (auto *white_noise = dynamic_cast<MaterialXCellNoiseNode *>(sample)) {
      EXPECT_EQ(white_noise->get_dimensions(), test.noise_dimensions) << test.id << ":" << test.type;
    }
    else {
      auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(sample);
      ASSERT_NE(voronoi, nullptr) << test.id << ":" << test.type;
      EXPECT_EQ(voronoi->get_dimensions(), test.noise_dimensions) << test.id << ":" << test.type;
      EXPECT_FLOAT_EQ(voronoi->get_randomness(), 0.625f) << test.id << ":" << test.type;
    }
  }
}

TEST(materialx_graph, lowers_unifiednoise_with_literal_coordinates)
{
  const struct {
    const char *id;
    const char *coordinate_name;
    materialx::Type coordinate_type;
  } cases[] = {{"ND_unifiednoise2d_float", "texcoord", materialx::Type::Vector2},
               {"ND_unifiednoise3d_float", "position", materialx::Type::Vector3}};

  for (const auto &test : cases) {
    materialx::Node noise{"Unified", test.id};
    noise.inputs = {{"jitter", 1.0f},
                    {"outmin", 0.2f},
                    {"outmax", 0.8f},
                    {"lacunarity", 2.5f},
                    {"diminish", 0.375f}};
    noise.int_inputs = {{"clampoutput", 1}, {"octaves", 4}, {"type", 0}, {"style", 0}};
    if (test.coordinate_type == materialx::Type::Vector2) {
      noise.vector2_inputs[test.coordinate_name] = make_float2(0.125f, 0.875f);
      noise.vector2_inputs["freq"] = make_float2(2.0f, 3.0f);
      noise.vector2_inputs["offset"] = make_float2(0.25f, 0.5f);
    }
    else {
      noise.vector3_inputs[test.coordinate_name] = make_float3(0.25f, 0.5f, 0.75f);
      noise.vector3_inputs["freq"] = make_float3(2.0f, 3.0f, 4.0f);
      noise.vector3_inputs["offset"] = make_float3(0.25f, 0.5f, 0.75f);
    }
    noise.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{noise}}, &graph)) << test.id;

    VectorMathNode *frequency = nullptr;
    MaterialXNoiseNode *perlin = nullptr;
    for (ShaderNode *node : graph.nodes) {
      frequency = node->name == "Unified.frequency" ? dynamic_cast<VectorMathNode *>(node) : frequency;
      perlin = node->name == "Unified.perlin" ? dynamic_cast<MaterialXNoiseNode *>(node) : perlin;
    }
    ASSERT_NE(frequency, nullptr) << test.id;
    ASSERT_NE(perlin, nullptr) << test.id;
    EXPECT_EQ(frequency->get_math_type(), NODE_VECTOR_MATH_MULTIPLY) << test.id;
    EXPECT_EQ(frequency->input("Vector1")->link, nullptr) << test.id;
    EXPECT_EQ(frequency->get_vector1(), test.coordinate_type == materialx::Type::Vector2 ?
                                            make_float3(0.125f, 0.875f, 0.0f) :
                                            make_float3(0.25f, 0.5f, 0.75f))
        << test.id;
    EXPECT_EQ(perlin->get_dimensions(), test.coordinate_type == materialx::Type::Vector2 ? 2 : 3)
        << test.id;
    if (string(test.id) == "ND_unifiednoise2d_float") {
      EXPECT_FALSE(perlin->get_use_normalize()) << test.id;
      EXPECT_FLOAT_EQ(perlin->get_detail(), 0.0f) << test.id;
    }
  }
}

TEST(materialx_graph, rejects_invalid_unifiednoise_contract_atomically)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node noise{"Unified", "ND_unifiednoise2d_float"};
  noise.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  noise.vector2_inputs["freq"] = make_float2(1.0f, 1.0f);
  noise.vector2_inputs["offset"] = make_float2(0.0f, 0.0f);
  noise.inputs = {{"jitter", 0.5f},
                  {"outmin", 1.0f},
                  {"outmax", 0.0f},
                  {"lacunarity", 2.0f},
                  {"diminish", 0.5f}};
  noise.int_inputs = {{"clampoutput", 1}, {"octaves", 3}, {"type", 2}, {"style", 1}};
  noise.outputs["out"] = materialx::Type::Float;

  EXPECT_FALSE(materialx::validate({{texcoord, noise}}));
  ShaderGraph graph;
  graph.create_node<ValueNode>()->name = "Sentinel";
  const size_t original_node_count = graph.nodes.size();
  ASSERT_FALSE(materialx::lower({{texcoord, noise}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, unifiednoise_controls_are_literal_xor_link_and_jitter_links_only_in_worley)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;

  const auto make_noise = [](const int type) {
    materialx::Node noise{"Unified", "ND_unifiednoise2d_float"};
    noise.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
    noise.links["freq"] = {"Texcoord", "out", materialx::Type::Vector2};
    noise.vector2_inputs["offset"] = make_float2(0.0f, 0.0f);
    noise.inputs = {{"jitter", 1.0f}, {"outmin", 0.0f}, {"diminish", 0.5f}};
    noise.links["outmax"] = {"Scalar", "out", materialx::Type::Float};
    noise.links["lacunarity"] = {"Scalar", "out", materialx::Type::Float};
    noise.int_inputs = {{"clampoutput", 1}, {"octaves", 3}, {"type", type}, {"style", 0}};
    noise.outputs["out"] = materialx::Type::Float;
    return noise;
  };
  for (const int type : {0, 1, 2, 3}) {
    EXPECT_TRUE(materialx::validate({{texcoord, scalar, make_noise(type)}})) << type;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, scalar, make_noise(type)}}, &graph)) << type;
  }

  /* Both a literal and a link for one control. */
  materialx::Node both = make_noise(3);
  both.inputs["lacunarity"] = 2.0f;
  EXPECT_FALSE(materialx::validate({{texcoord, scalar, both}}));
  /* Neither. */
  materialx::Node neither = make_noise(3);
  neither.links.erase("outmax");
  EXPECT_FALSE(materialx::validate({{texcoord, scalar, neither}}));
  /* A linked jitter is only meaningful (Voronoi Randomness) for Worley. */
  materialx::Node jitter = make_noise(2);
  jitter.inputs.erase("jitter");
  jitter.links["jitter"] = {"Scalar", "out", materialx::Type::Float};
  EXPECT_TRUE(materialx::validate({{texcoord, scalar, jitter}}));
  jitter.int_inputs["type"] = 3;
  EXPECT_FALSE(materialx::validate({{texcoord, scalar, jitter}}));
  /* A mistyped link is refused atomically. */
  materialx::Node mistyped = make_noise(0);
  mistyped.links["freq"] = {"Scalar", "out", materialx::Type::Float};
  ShaderGraph graph;
  graph.create_node<ValueNode>()->name = "Sentinel";
  const size_t original_node_count = graph.nodes.size();
  ASSERT_FALSE(materialx::lower({{texcoord, scalar, mistyped}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, lowers_homogeneous_fractal3d_contracts)
{
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.5f, 0.875f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    materialx::Type type;
    bool scalar_amplitude;
    int components;
  } cases[] = {{"ND_fractal3d_float", materialx::Type::Float, true, 1},
               {"ND_fractal3d_color3", materialx::Type::Color3, false, 3},
               {"ND_fractal3d_color3FA", materialx::Type::Color3, true, 3},
               {"ND_fractal3d_vector2", materialx::Type::Vector2, false, 2},
               {"ND_fractal3d_vector2FA", materialx::Type::Vector2, true, 2},
               {"ND_fractal3d_vector3", materialx::Type::Vector3, false, 3},
               {"ND_fractal3d_vector3FA", materialx::Type::Vector3, true, 3}};

  for (const auto &test : cases) {
    materialx::Node fractal{"Fractal", test.id};
    fractal.int_inputs["octaves"] = 5;
    fractal.inputs["lacunarity"] = 2.75f;
    fractal.inputs["diminish"] = 0.375f;
    if (test.scalar_amplitude) {
      fractal.inputs["amplitude"] = 0.5f;
    }
    else if (test.components == 2) {
      fractal.vector2_inputs["amplitude"] = make_float2(0.5f, 0.75f);
    }
    else {
      fractal.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f);
    }
    fractal.links["position"] = {"Position", "out", materialx::Type::Vector3};
    fractal.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{position, fractal}}, &graph)) << test.id;
    MaterialXNoiseNode *texture = nullptr;
    ShaderNode *lowered = nullptr;
    for (ShaderNode *node : graph.nodes) {
      texture = texture ? texture : dynamic_cast<MaterialXNoiseNode *>(node);
      lowered = node->name == "Fractal" ? node : lowered;
    }
    ASSERT_NE(texture, nullptr) << test.id;
    ASSERT_NE(lowered, nullptr) << test.id;
    EXPECT_EQ(texture->get_dimensions(), 3) << test.id;
    EXPECT_EQ(texture->get_type(), NODE_NOISE_FBM) << test.id;
    EXPECT_FALSE(texture->get_use_normalize()) << test.id;
    EXPECT_FLOAT_EQ(texture->get_detail(), 4.0f) << test.id;
    EXPECT_FLOAT_EQ(texture->get_lacunarity(), 2.75f) << test.id;
    EXPECT_FLOAT_EQ(texture->get_roughness(), 0.375f) << test.id;
    /* The scalar variant too: Fac is the exact MaterialX scalar fractal. */
    EXPECT_TRUE(texture->get_use_materialx_vector_fbm()) << test.id;
    EXPECT_EQ(texture->get_use_materialx_vector2_fbm(), test.type == materialx::Type::Vector2)
        << test.id;
    EXPECT_NE(lowered->output(test.type == materialx::Type::Float ? "Value" :
                               test.type == materialx::Type::Color3 ? "Color" : "Vector"),
              nullptr)
        << test.id;
  }
}

TEST(materialx_graph, lowers_four_channel_noise_and_fractal_contracts)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.5f, 0.875f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    materialx::Type type;
    bool scalar_amplitude;
    bool fractal;
    bool dimensional_3d;
  } cases[] = {{"ND_noise2d_color4", materialx::Type::Color4, false, false, false},
               {"ND_noise2d_color4FA", materialx::Type::Color4, true, false, false},
               {"ND_noise2d_vector4", materialx::Type::Vector4, false, false, false},
               {"ND_noise2d_vector4FA", materialx::Type::Vector4, true, false, false},
               {"ND_noise3d_color4", materialx::Type::Color4, false, false, true},
               {"ND_noise3d_color4FA", materialx::Type::Color4, true, false, true},
               {"ND_noise3d_vector4", materialx::Type::Vector4, false, false, true},
               {"ND_noise3d_vector4FA", materialx::Type::Vector4, true, false, true},
               {"ND_fractal2d_color4", materialx::Type::Color4, false, true, false},
               {"ND_fractal2d_color4FA", materialx::Type::Color4, true, true, false},
               {"ND_fractal2d_vector4", materialx::Type::Vector4, false, true, false},
               {"ND_fractal2d_vector4FA", materialx::Type::Vector4, true, true, false},
               {"ND_fractal3d_color4", materialx::Type::Color4, false, true, true},
               {"ND_fractal3d_color4FA", materialx::Type::Color4, true, true, true},
               {"ND_fractal3d_vector4", materialx::Type::Vector4, false, true, true},
               {"ND_fractal3d_vector4FA", materialx::Type::Vector4, true, true, true}};

  for (const auto &test : cases) {
    materialx::Node procedural{"Procedural", test.id};
    if (test.scalar_amplitude) {
      procedural.inputs["amplitude"] = 0.5f;
    }
    else {
      procedural.vector4_inputs["amplitude"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
    }
    if (test.fractal) {
      procedural.int_inputs["octaves"] = 4;
      procedural.inputs["lacunarity"] = 2.25f;
      procedural.inputs["diminish"] = 0.625f;
    }
    else {
      procedural.inputs["pivot"] = 0.125f;
    }
    procedural.links[test.dimensional_3d ? "position" : "texcoord"] =
        {test.dimensional_3d ? "Position" : "Texcoord",
         "out",
         test.dimensional_3d ? materialx::Type::Vector3 : materialx::Type::Vector2};
    procedural.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, position, procedural}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *rgb_noise = dynamic_cast<MaterialXNoiseNode *>(nodes["Procedural.noise"]);
    auto *w_noise = dynamic_cast<MaterialXNoiseNode *>(nodes["Procedural.W.noise"]);
    auto *offset = dynamic_cast<VectorMathNode *>(nodes["Procedural.W.offset"]);
    auto *w_amplitude = dynamic_cast<MathNode *>(nodes["Procedural.W.amplitude"]);
    ASSERT_NE(rgb_noise, nullptr) << test.id;
    ASSERT_NE(w_noise, nullptr) << test.id;
    ASSERT_NE(offset, nullptr) << test.id;
    ASSERT_NE(w_amplitude, nullptr) << test.id;
    EXPECT_EQ(rgb_noise->get_dimensions(), test.dimensional_3d ? 3 : 2) << test.id;
    EXPECT_EQ(w_noise->get_dimensions(), test.dimensional_3d ? 3 : 2) << test.id;
    EXPECT_FALSE(rgb_noise->get_use_normalize()) << test.id;
    EXPECT_FALSE(w_noise->get_use_normalize()) << test.id;
    EXPECT_FLOAT_EQ(w_amplitude->get_value2(), test.scalar_amplitude ? 0.5f : 1.25f)
        << test.id;
    if (test.fractal) {
      EXPECT_EQ(rgb_noise->get_type(), NODE_NOISE_FBM) << test.id;
      EXPECT_EQ(w_noise->get_type(), NODE_NOISE_FBM) << test.id;
      EXPECT_FLOAT_EQ(rgb_noise->get_detail(), 3.0f) << test.id;
      EXPECT_FLOAT_EQ(w_noise->get_detail(), 3.0f) << test.id;
      EXPECT_FLOAT_EQ(w_noise->get_lacunarity(), 2.25f) << test.id;
      EXPECT_FLOAT_EQ(w_noise->get_roughness(), 0.625f) << test.id;
      EXPECT_EQ(nodes.count(test.type == materialx::Type::Color4 ? "Procedural.Alpha" :
                                                               "Procedural.W"),
                0)
          << test.id;
    }
    else {
      EXPECT_FLOAT_EQ(rgb_noise->get_detail(), 0.0f) << test.id;
      EXPECT_FLOAT_EQ(w_noise->get_detail(), 0.0f) << test.id;
      auto *w_pivot = dynamic_cast<MathNode *>(nodes[test.type == materialx::Type::Color4 ?
                                                         "Procedural.Alpha" :
                                                         "Procedural.W"]);
      ASSERT_NE(w_pivot, nullptr) << test.id;
      EXPECT_EQ(w_pivot->get_math_type(), NODE_MATH_ADD) << test.id;
      EXPECT_FLOAT_EQ(w_pivot->get_value2(), 0.125f) << test.id;
    }
  }
}

TEST(materialx_graph, rejects_invalid_four_channel_noise_amplitude_atomically)
{
  materialx::Node texcoord{"Texcoord", "ND_constant_vector2"};
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node noise{"Noise", "ND_noise2d_color4"};
  noise.vector3_inputs["amplitude"] = make_float3(1.0f, 1.0f, 1.0f);
  noise.inputs["pivot"] = 0.0f;
  noise.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  noise.outputs["out"] = materialx::Type::Color4;

  EXPECT_FALSE(materialx::validate({{texcoord, noise}}));
  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{texcoord, noise}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, rejects_invalid_fractal3d_contracts_atomically)
{
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.5f, 0.875f);
  position.outputs["out"] = materialx::Type::Vector3;

  const struct {
    const char *id;
    bool vector2;
  } cases[] = {{"ND_fractal3d_float", false},
               {"ND_fractal3d_color3", false},
               {"ND_fractal3d_color3FA", false},
               {"ND_fractal3d_vector2", true},
               {"ND_fractal3d_vector2FA", true},
               {"ND_fractal3d_vector3", false},
               {"ND_fractal3d_vector3FA", false}};

  for (const auto &test : cases) {
    materialx::Node fractal{"Fractal", test.id};
    fractal.int_inputs["octaves"] = 0;
    fractal.inputs["lacunarity"] = 2.0f;
    fractal.inputs["diminish"] = 0.5f;
    if (string(test.id).find("FA") != string::npos || string(test.id).find("float") != string::npos) {
      fractal.inputs["amplitude"] = 0.5f;
    }
    else if (test.vector2) {
      fractal.vector2_inputs["amplitude"] = make_float2(0.5f, 0.75f);
    }
    else {
      fractal.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f);
    }
    fractal.links["position"] = {"Position", "out", materialx::Type::Vector3};
    fractal.outputs["out"] = test.vector2 ? materialx::Type::Vector2 :
        string(test.id).find("float") != string::npos ? materialx::Type::Float :
        string(test.id).find("color3") != string::npos ? materialx::Type::Color3 :
                                                          materialx::Type::Vector3;

    EXPECT_FALSE(materialx::validate({{position, fractal}})) << test.id;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{position, fractal}}, &graph)) << test.id;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << test.id;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link) << test.id;
  }
}

TEST(materialx_graph, extracts_w_from_a_vector4_noise_through_the_surface_terminal)
{
  /* ND_convert_vector4_surfaceshader builds an internal ND_extract_vector4 for
   * its opacity, so the TERMINAL itself was refused when the extract's source
   * was a vector4 procedural:
   *
   *     MaterialX node '_det_surface.opacity' (ND_extract_vector4)
   *     was rejected by validate()
   *
   * That made all eight vector4 noise/fractal nodes unreachable by the value
   * oracle, while the same nodes lowered fine with ANY node in between --
   * because then the extract's source was that node instead. Measured
   * 2026-09-16 by the consumption sweep, which flagged exactly those eight.
   *
   * lower() does build the ".W" companion for every vector4 noise and fractal
   * (the is_color4 || is_vector4 branch emplaces it as the fractal's
   * ".W.amplitude" or, for plain noise, a ".W" pivot add), and
   * lowered_vector4_w_output() already returned it. Only validate() was
   * missing them. */
  /* texcoord is CONNECTED, not authored as a literal. A literal texcoord is
   * refused on its own account (the literal-operand class) and would make this
   * test fail for a reason that has nothing to do with the W channel. */
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.3125f, 0.6875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node noise;
  noise.name = "Noise";
  noise.nodedef = "ND_noise2d_vector4";
  noise.vector4_inputs["amplitude"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
  noise.inputs["pivot"] = 0.125f;
  noise.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  noise.outputs["out"] = materialx::Type::Vector4;

  materialx::Node alpha;
  alpha.name = "Opacity";
  alpha.nodedef = "ND_extract_vector4";
  alpha.links["in"] = {"Noise", "out", materialx::Type::Vector4};
  alpha.int_inputs["index"] = 3;
  alpha.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {texcoord, noise, alpha};
  ASSERT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  /* The W really comes off the noise's own companion, not a fabricated
   * constant -- a defaulted channel would pass validate() and be wrong. */
  ShaderNode *companion = nullptr;
  for (ShaderNode *node : graph.nodes) {
    companion = node->name == "Noise.W" ? node : companion;
  }
  ASSERT_NE(companion, nullptr);
}

TEST(materialx_graph, mtlx_perlin3d_kernel_matches_cpu_reference)
{
  /* |p| < 2, < 12, < 400 and points beyond 1e5, where Blender's snoise_3d
   * wraps the lattice at fmod(100000) and MaterialX does not. */
  float worst = 0.0f;
  for (const auto &golden : mtlx_noise3d_goldens) {
    SCOPED_TRACE(testing::Message() << golden.p.x << "," << golden.p.y << "," << golden.p.z);
    const float f = mtlx_perlin_noise_float(golden.p);
    const float3 v = mtlx_perlin_noise_float3(golden.p);
    const float w = mtlx_perlin_noise_float(golden.p + make_float3(19.0f, 73.0f, 29.0f));
    EXPECT_NEAR(f, golden.f, 2.0e-6f);
    expect_float3_near(v, golden.v, 2.0e-6f);
    EXPECT_NEAR(w, golden.w, 2.0e-6f);
    /* Channel x of the vector form is the scalar noise, bit for bit. */
    EXPECT_EQ(v.x, f);
    const MtlxNoiseEval svm = mtlx_eval_svm_noise(golden.p, 3, 1, 2.0f, 0.5f, false, false);
    EXPECT_EQ(svm.fac, f);
    EXPECT_EQ(svm.color.x, v.x);
    EXPECT_EQ(svm.color.y, v.y);
    EXPECT_EQ(svm.color.z, v.z);
    worst = fmaxf(worst, fmaxf(fabsf(f - golden.f), fabsf(w - golden.w)));
    worst = fmaxf(worst, fmaxf(fabsf(v.y - golden.v.y), fabsf(v.z - golden.v.z)));
  }
  /* Informational printout only; the gate is the per-point 2e-6 above. */
  std::cout << "mtlx noise3d worst abs error vs reference: " << worst << "\n";
}

TEST(materialx_graph, mtlx_fractal3d_kernel_matches_cpu_reference)
{
  /* Octaves 0..20 (beyond Cycles' 16-octave clamp), lacunarity 1.37..3.1 and
   * diminish -0.8..1.25 (outside Cycles' [0,1] clamp). */
  float worst = 0.0f;
  for (const auto &golden : mtlx_fractal3d_goldens) {
    SCOPED_TRACE(testing::Message() << golden.p.x << "," << golden.p.y << "," << golden.p.z
                                    << " octaves " << golden.octaves << " lacunarity "
                                    << golden.lacunarity << " diminish " << golden.diminish);
    const float detail = float(golden.octaves - 1);
    const float f = mtlx_fractal_noise_float(golden.p, detail, golden.diminish, golden.lacunarity);
    const float3 v = mtlx_fbm_float3(golden.p, detail, golden.diminish, golden.lacunarity);
    const float3 v2 = mtlx_fbm_vector2_float3(
        golden.p, detail, golden.diminish, golden.lacunarity);
    EXPECT_NEAR(f, golden.f, 2.0e-6f);
    expect_float3_near(v, golden.v, 2.0e-6f);
    EXPECT_NEAR(v2.x, golden.f, 2.0e-6f);
    EXPECT_NEAR(v2.y, golden.y, 2.0e-6f);

    const MtlxNoiseEval scalar = mtlx_eval_svm_noise(
        golden.p, 3, golden.octaves, golden.lacunarity, golden.diminish, true, false);
    EXPECT_NEAR(scalar.fac, golden.f, 2.0e-6f);
    expect_float3_near(scalar.color, golden.v, 2.0e-6f);
    const MtlxNoiseEval vector2 = mtlx_eval_svm_noise(
        golden.p, 3, golden.octaves, golden.lacunarity, golden.diminish, true, true);
    EXPECT_NEAR(vector2.fac, golden.f, 2.0e-6f);
    EXPECT_NEAR(vector2.color.x, golden.f, 2.0e-6f);
    EXPECT_NEAR(vector2.color.y, golden.y, 2.0e-6f);
    worst = fmaxf(worst, fmaxf(fabsf(f - golden.f), fabsf(v2.y - golden.y)));
    worst = fmaxf(worst, fmaxf(fabsf(v.y - golden.v.y), fabsf(v.z - golden.v.z)));
  }
  std::cout << "mtlx fractal3d worst abs error vs reference: " << worst << "\n";
}

TEST(materialx_graph, mtlx_fractal2d_scalar_kernel_matches_cpu_reference)
{
  for (const auto &golden : mtlx_fractal2d_goldens) {
    SCOPED_TRACE(testing::Message() << golden.p.x << "," << golden.p.y << " octaves "
                                    << golden.octaves << " lacunarity " << golden.lacunarity
                                    << " diminish " << golden.diminish);
    const float detail = float(golden.octaves - 1);
    EXPECT_NEAR(mtlx_fractal_noise_float(golden.p, detail, golden.diminish, golden.lacunarity),
                golden.f,
                2.0e-6f);
    const MtlxNoiseEval svm = mtlx_eval_svm_noise(make_float3(golden.p.x, golden.p.y, 0.0f),
                                                  2,
                                                  golden.octaves,
                                                  golden.lacunarity,
                                                  golden.diminish,
                                                  true,
                                                  true);
    EXPECT_NEAR(svm.fac, golden.f, 2.0e-6f);
    EXPECT_NEAR(svm.color.x, golden.f, 2.0e-6f);
    EXPECT_NEAR(svm.color.y, golden.y, 2.0e-6f);
  }
}

TEST(materialx_graph, mtlx_perlin_scalar_equals_vector_channel_x_over_many_points)
{
  /* mx_hash_vec3 channel x is byte 0 of the lattice hash and the gradient uses
   * only its low 3/4 bits, so the scalar and vector forms share one value. A
   * dense sweep (20000 points per dimension) ties the scalar 2D/3D kernel
   * functions to the vector ones the goldens pin. */
  uint state = 20261113u;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return (float(state >> 8) / float(1u << 24)) * 64.0f - 32.0f;
  };
  for (int i = 0; i < 20000; i++) {
    const float3 p3 = make_float3(next(), next(), next());
    ASSERT_EQ(mtlx_perlin_noise_float(p3), mtlx_perlin_noise_float3(p3).x) << i;
    const float2 p2 = make_float2(p3.x, p3.y);
    ASSERT_EQ(mtlx_perlin_noise_float(p2), mtlx_perlin_noise_float3(p2).x) << i;
  }
}

TEST(materialx_graph, lowers_every_noise3d_and_fractal3d_through_mtlx_perlin)
{
  materialx::Node position{"Position", "ND_constant_vector3"};
  position.vector3_inputs["value"] = make_float3(0.125f, 0.5f, 0.875f);
  position.outputs["out"] = materialx::Type::Vector3;

  const char *ids[] = {"ND_noise3d_float",       "ND_noise3d_color3",
                       "ND_noise3d_color3FA",    "ND_noise3d_color4",
                       "ND_noise3d_color4FA",    "ND_noise3d_vector2",
                       "ND_noise3d_vector2FA",   "ND_noise3d_vector3",
                       "ND_noise3d_vector3FA",   "ND_noise3d_vector4",
                       "ND_noise3d_vector4FA",   "ND_fractal3d_float",
                       "ND_fractal3d_color3",    "ND_fractal3d_color3FA",
                       "ND_fractal3d_color4",    "ND_fractal3d_color4FA",
                       "ND_fractal3d_vector2",   "ND_fractal3d_vector2FA",
                       "ND_fractal3d_vector3",   "ND_fractal3d_vector3FA",
                       "ND_fractal3d_vector4",   "ND_fractal3d_vector4FA"};
  for (const char *id : ids) {
    const string nodedef = id;
    const bool fractal = nodedef.find("fractal") != string::npos;
    const bool is_float = nodedef.find("_float") != string::npos;
    const bool scalar_amplitude = is_float || nodedef.back() == 'A';
    const bool vector2 = nodedef.find("vector2") != string::npos;
    const bool color3 = nodedef.find("color3") != string::npos;
    const bool color4 = nodedef.find("color4") != string::npos;
    const bool vector4 = nodedef.find("vector4") != string::npos;
    const bool four = color4 || vector4;
    materialx::Type type = materialx::Type::Vector3;
    if (is_float) {
      type = materialx::Type::Float;
    }
    else if (color3) {
      type = materialx::Type::Color3;
    }
    else if (color4) {
      type = materialx::Type::Color4;
    }
    else if (vector2) {
      type = materialx::Type::Vector2;
    }
    else if (vector4) {
      type = materialx::Type::Vector4;
    }
    materialx::Node noise{"Noise", nodedef};
    if (fractal) {
      noise.int_inputs["octaves"] = 20;
      noise.inputs["lacunarity"] = 2.37f;
      noise.inputs["diminish"] = -0.8f;
    }
    else {
      noise.inputs["pivot"] = 0.25f;
    }
    if (scalar_amplitude) {
      noise.inputs["amplitude"] = 0.5f;
    }
    else if (vector2) {
      noise.vector2_inputs["amplitude"] = make_float2(0.5f, 0.75f);
    }
    else if (four) {
      noise.vector4_inputs["amplitude"] = make_float4(0.5f, 0.75f, 1.0f, 1.25f);
    }
    else {
      noise.vector3_inputs["amplitude"] = make_float3(0.5f, 0.75f, 1.0f);
    }
    noise.links["position"] = {"Position", "out", materialx::Type::Vector3};
    noise.outputs["out"] = type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{position, noise}}, &graph)) << id;
    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *node : graph.nodes) {
      lowered[node->name.string()] = node;
    }
    for (const string name : {string("Noise.noise"), string("Noise.W.noise")}) {
      const bool w = name == "Noise.W.noise";
      if (w && !four) {
        EXPECT_EQ(lowered.find(name), lowered.end()) << id;
        continue;
      }
      auto *texture = dynamic_cast<MaterialXNoiseNode *>(lowered[name]);
      ASSERT_NE(texture, nullptr) << id << " " << name;
      EXPECT_EQ(texture->get_dimensions(), 3) << id << " " << name;
      EXPECT_FALSE(texture->get_use_normalize()) << id << " " << name;
      EXPECT_EQ(texture->get_use_materialx_vector_fbm(), fractal) << id << " " << name;
      EXPECT_EQ(texture->get_use_materialx_vector2_fbm(), vector2 && fractal && !w)
          << id << " " << name;
      EXPECT_FLOAT_EQ(texture->get_detail(), fractal ? 19.0f : 0.0f) << id << " " << name;
      if (fractal) {
        EXPECT_FLOAT_EQ(texture->get_lacunarity(), 2.37f) << id << " " << name;
        EXPECT_FLOAT_EQ(texture->get_roughness(), -0.8f) << id << " " << name;
      }
    }
  }
}

TEST(materialx_graph, unifiednoise_perlin_and_fractal_lowering_matches_cpu_reference)
{
  /* Lowers each case with literal controls, then evaluates the lowered
   * nodes' own socket values through the real SVM noise and map-range
   * kernels. An earlier revision's 3D Perlin branch was Blender's normalized
   * 3-octave noise and its 3D fractal ran octaves + 1 normalized octaves,
   * so every unifiednoise3d contract was off by far more than 2e-6. */
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  float worst = 0.0f;
  for (const UnifiedNoiseGolden &golden : unifiednoise_goldens) {
    SCOPED_TRACE(golden.id);
    materialx::Node noise{"Unified",
                          golden.is_3d ? "ND_unifiednoise3d_float" : "ND_unifiednoise2d_float"};
    noise.inputs = {{"jitter", 1.0f},
                    {"outmin", golden.outmin},
                    {"outmax", golden.outmax},
                    {"lacunarity", golden.lacunarity},
                    {"diminish", golden.diminish}};
    noise.int_inputs = {{"clampoutput", golden.clampoutput},
                        {"octaves", golden.octaves},
                        {"type", golden.type},
                        {"style", 0}};
    if (golden.is_3d) {
      noise.vector3_inputs["position"] = golden.coordinate;
      noise.vector3_inputs["freq"] = golden.freq;
      noise.vector3_inputs["offset"] = golden.offset;
    }
    else {
      noise.vector2_inputs["texcoord"] = make_float2(golden.coordinate.x, golden.coordinate.y);
      noise.vector2_inputs["freq"] = make_float2(golden.freq.x, golden.freq.y);
      noise.vector2_inputs["offset"] = make_float2(golden.offset.x, golden.offset.y);
    }
    noise.outputs["out"] = materialx::Type::Float;
    ASSERT_TRUE(materialx::validate({{noise}}));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{noise}}, &graph, &error)) << error;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *frequency = dynamic_cast<VectorMathNode *>(nodes["Unified.frequency"]);
    auto *offset = dynamic_cast<VectorMathNode *>(nodes["Unified.offset"]);
    auto *range = dynamic_cast<MapRangeNode *>(nodes["Unified"]);
    auto *sample = dynamic_cast<MaterialXNoiseNode *>(
        nodes[golden.type == 0 ? "Unified.perlin" : "Unified.fractal"]);
    ASSERT_NE(frequency, nullptr);
    ASSERT_NE(offset, nullptr);
    ASSERT_NE(range, nullptr);
    ASSERT_NE(sample, nullptr);
    EXPECT_EQ(sample->get_use_materialx_vector_fbm(), golden.type == 3);
    EXPECT_FALSE(sample->get_use_materialx_vector2_fbm());
    EXPECT_FALSE(sample->get_use_normalize());
    EXPECT_FLOAT_EQ(sample->get_detail(), golden.type == 3 ? float(golden.octaves - 1) : 0.0f);
    EXPECT_EQ(range->get_clamp(), golden.clampoutput != 0);

    /* Coordinate: VectorMath multiply then add, in float, as the kernel does. */
    float3 p = frequency->get_vector1() * frequency->get_vector2();
    p = p + offset->get_vector2();
    if (golden.type == 3 && !golden.is_3d) {
      auto *combine = dynamic_cast<CombineXYZNode *>(nodes["Unified.fractal.coordinate"]);
      ASSERT_NE(combine, nullptr);
      p = make_float3(p.x, p.y, combine->get_z());
    }

    float stack[SVM_STACK_SIZE] = {};
    stack_store_float3(stack, 0, p);
    const SVMNodeMaterialXNoise tex{
        .dimensions = uint(sample->get_dimensions()),
        .noise_type = sample->get_type(),
        .normalize = uint(sample->get_use_normalize()),
        .vector_fbm = uint(sample->get_use_materialx_vector_fbm()),
        .vector2_fbm = uint(sample->get_use_materialx_vector2_fbm()),
        .scale = literal(sample->get_scale()),
        .detail = literal(sample->get_detail()),
        .roughness = literal(sample->get_roughness()),
        .lacunarity = literal(sample->get_lacunarity()),
        .distortion = literal(sample->get_distortion()),
        .vector = 0,
        .value_offset = 3,
        .color_offset = 4,
    };
    svm_node_materialx_noise(stack, tex);
    float value = stack_load_float(stack, 3);
    if (golden.type == 0) {
      auto *amplitude = dynamic_cast<MathNode *>(nodes["Unified.perlin.amplitude"]);
      auto *pivot = dynamic_cast<MathNode *>(nodes["Unified.perlin.pivot"]);
      ASSERT_NE(amplitude, nullptr);
      ASSERT_NE(pivot, nullptr);
      value = value * amplitude->get_value2();
      value = value + pivot->get_value2();
    }
    const SVMNodeMapRange map{
        .range_type = range->get_range_type(),
        .value = literal(value),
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
      /* MapRangeNode expands Clamp to a clamp(min, max) node; every clamped
       * golden keeps the result strictly inside [outmin, outmax]. */
      result = clamp(result, range->get_to_min(), range->get_to_max());
    }
    EXPECT_NEAR(result, golden.reference, 2.0e-6);
    worst = std::max(worst, float(std::fabs(double(result) - golden.reference)));
  }
  std::cout << "unifiednoise worst abs error vs reference: " << worst << "\n";
}

TEST(materialx_graph, unifiednoise_inverted_range_is_exact_without_clamp_and_refused_with_clamp)
{
  for (const int clampoutput : {0, 1}) {
    materialx::Node noise{"Unified", "ND_unifiednoise3d_float"};
    noise.inputs = {{"jitter", 1.0f},
                    {"outmin", 0.35f},
                    {"outmax", -0.8f},
                    {"lacunarity", 2.0f},
                    {"diminish", 0.5f}};
    noise.int_inputs = {{"clampoutput", clampoutput}, {"octaves", 3}, {"type", 0}, {"style", 0}};
    noise.vector3_inputs["position"] = make_float3(0.25f, 0.5f, 0.75f);
    noise.vector3_inputs["freq"] = make_float3(1.0f);
    noise.vector3_inputs["offset"] = make_float3(0.0f);
    noise.outputs["out"] = materialx::Type::Float;
    EXPECT_EQ(materialx::validate({{noise}}), clampoutput == 0) << clampoutput;
  }
}

TEST(materialx_graph, mtlx_cellnoise_kernel_matches_cpu_reference)
{
  /* mx_cell_noise_float / mx_cell_noise_vec3, 2D and 3D, |p| < 40 and up to
   * 3e4, through the kernel helpers and the real svm_node_tex_white_noise in
   * MaterialX mode. */
  for (const int dim : {2, 3}) {
    WorstError worst{dim == 2 ? "cellnoise2d" : "cellnoise3d"};
    const auto check = [&](const MtlxCellGolden &golden) {
      SCOPED_TRACE(testing::Message() << dim << "d " << golden.p.x << "," << golden.p.y << ","
                                      << golden.p.z);
      const float f = dim == 2 ? mtlx_cell_noise_float(make_float2(golden.p.x, golden.p.y)) :
                                 mtlx_cell_noise_float(golden.p);
      const float3 v = dim == 2 ? mtlx_cell_noise_float3(make_float2(golden.p.x, golden.p.y)) :
                                  mtlx_cell_noise_float3(golden.p);
      EXPECT_NEAR(f, golden.f, 2.0e-6);
      EXPECT_NEAR(v.x, golden.v[0], 2.0e-6);
      EXPECT_NEAR(v.y, golden.v[1], 2.0e-6);
      EXPECT_NEAR(v.z, golden.v[2], 2.0e-6);
      float3 color;
      const float svm = mtlx_svm_white_noise(golden.p, dim, &color);
      EXPECT_EQ(svm, f);
      EXPECT_EQ(color.x, v.x);
      EXPECT_EQ(color.y, v.y);
      EXPECT_EQ(color.z, v.z);
      worst.add(f, golden.f);
      worst.add(v.x, golden.v[0]);
      worst.add(v.y, golden.v[1]);
      worst.add(v.z, golden.v[2]);
    };
    if (dim == 2) {
      for (const MtlxCellGolden &golden : mtlx_cell2d_goldens) {
        check(golden);
      }
    }
    else {
      for (const MtlxCellGolden &golden : mtlx_cell3d_goldens) {
        check(golden);
      }
    }
  }
}

TEST(materialx_graph, mtlx_worley_kernel_matches_cpu_reference)
{
  /* mx_worley_noise_float / _vec2 / _vec3 for 2D and 3D, all four metrics
   * (0 Euclidean, 1 distance^2, 2 Manhattan, 3 Chebyshev), style 0 (distance)
   * and 1 (solid), jitter 1, 0.6 and 0. The metric-0 cases (the only metric
   * the stdlib worleynoise nodes pass) also run the real svm_node_tex_voronoi
   * in MaterialX mode for every output feature. */
  for (const int dim : {2, 3}) {
    WorstError worst{dim == 2 ? "worley2d" : "worley3d"};
    const auto check = [&](const MtlxWorleyGolden &golden) {
      SCOPED_TRACE(testing::Message() << dim << "d " << golden.p.x << "," << golden.p.y << ","
                                      << golden.p.z << " jitter " << golden.jitter << " style "
                                      << golden.style << " metric " << golden.metric);
      const float3 scalar = dim == 2 ? mtlx_worley_noise(make_float2(golden.p.x, golden.p.y),
                                                         golden.jitter,
                                                         golden.style,
                                                         golden.metric,
                                                         false) :
                                       mtlx_worley_noise(
                                           golden.p, golden.jitter, golden.style, golden.metric, false);
      const float3 vector = dim == 2 ? mtlx_worley_noise(make_float2(golden.p.x, golden.p.y),
                                                         golden.jitter,
                                                         golden.style,
                                                         golden.metric,
                                                         true) :
                                       mtlx_worley_noise(
                                           golden.p, golden.jitter, golden.style, golden.metric, true);
      EXPECT_NEAR(scalar.x, golden.f, 2.0e-6);
      EXPECT_NEAR(vector.x, golden.v[0], 2.0e-6);
      EXPECT_NEAR(vector.y, golden.v[1], 2.0e-6);
      EXPECT_NEAR(vector.z, golden.v[2], 2.0e-6);
      worst.add(scalar.x, golden.f);
      worst.add(vector.x, golden.v[0]);
      worst.add(vector.y, golden.v[1]);
      worst.add(vector.z, golden.v[2]);
      if (golden.metric == 0) {
        const int solid = golden.style == 1 ? 2 : 0;
        float3 color;
        EXPECT_EQ(mtlx_svm_worley(golden.p, dim, golden.jitter, 1 | solid, 0, &color),
                  scalar.x);
        for (int k = 0; k < 3; k++) {
          EXPECT_EQ(mtlx_svm_worley(golden.p, dim, golden.jitter, 1 | solid | 4, k, &color),
                    k == 0 ? vector.x : (k == 1 ? vector.y : vector.z));
        }
      }
    };
    if (dim == 2) {
      for (const MtlxWorleyGolden &golden : mtlx_worley2d_goldens) {
        check(golden);
      }
    }
    else {
      for (const MtlxWorleyGolden &golden : mtlx_worley3d_goldens) {
        check(golden);
      }
    }
  }
}

TEST(materialx_graph, unifiednoise_cell_and_worley_lowering_matches_cpu_reference)
{
  /* NG_unifiednoise2d/3d types 1 (cellnoise) and 2 (worleynoise, style 0 and
   * 1, jitter 1 or (0, 1) for Worley), unclamped, including an inverted range. */
  WorstError worst{"unifiednoise cell/worley"};
  const auto literal = [](float value) { return SVMInputFloat{__float_as_uint(value)}; };
  for (const MtlxUnifiedCellGolden &golden : mtlx_unified_cell_goldens) {
    SCOPED_TRACE(testing::Message() << (golden.is_3d ? "3d" : "2d") << " type " << golden.type
                                    << " style " << golden.style << " jitter " << golden.jitter);
    materialx::Node noise{"Unified",
                          golden.is_3d ? "ND_unifiednoise3d_float" : "ND_unifiednoise2d_float"};
    noise.inputs = {{"jitter", golden.jitter},
                    {"outmin", golden.outmin},
                    {"outmax", golden.outmax},
                    {"lacunarity", 2.0f},
                    {"diminish", 0.5f}};
    noise.int_inputs = {
        {"clampoutput", 0}, {"octaves", 3}, {"type", golden.type}, {"style", golden.style}};
    if (golden.is_3d) {
      noise.vector3_inputs["position"] = golden.coordinate;
      noise.vector3_inputs["freq"] = golden.freq;
      noise.vector3_inputs["offset"] = golden.offset;
    }
    else {
      noise.vector2_inputs["texcoord"] = make_float2(golden.coordinate.x, golden.coordinate.y);
      noise.vector2_inputs["freq"] = make_float2(golden.freq.x, golden.freq.y);
      noise.vector2_inputs["offset"] = make_float2(golden.offset.x, golden.offset.y);
    }
    noise.outputs["out"] = materialx::Type::Float;
    ASSERT_TRUE(materialx::validate({{noise}}));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{noise}}, &graph, &error)) << error;
    auto nodes = materialx_nodes_by_name(graph);
    auto *frequency = dynamic_cast<VectorMathNode *>(nodes["Unified.frequency"]);
    auto *offset = dynamic_cast<VectorMathNode *>(nodes["Unified.offset"]);
    auto *range = dynamic_cast<MapRangeNode *>(nodes["Unified"]);
    ASSERT_NE(frequency, nullptr);
    ASSERT_NE(offset, nullptr);
    ASSERT_NE(range, nullptr);
    float3 p = frequency->get_vector1() * frequency->get_vector2();
    p = p + offset->get_vector2();
    const int dim = golden.is_3d ? 3 : 2;
    float value;
    float3 color;
    if (golden.type == 1) {
      auto *cell = dynamic_cast<MaterialXCellNoiseNode *>(nodes["Unified.cell"]);
      ASSERT_NE(cell, nullptr);
      EXPECT_EQ(cell->get_dimensions(), dim);
      value = mtlx_svm_white_noise(
          make_float3(floorf(p.x), floorf(p.y), golden.is_3d ? floorf(p.z) : floorf(p.z)), dim, &color);
    }
    else {
      auto *worley = dynamic_cast<MaterialXWorleyNode *>(nodes["Unified.worley"]);
      ASSERT_NE(worley, nullptr);
      EXPECT_EQ(worley->get_mode(), 1 | (golden.style == 1 ? 2 : 0));
      EXPECT_EQ(worley->get_dimensions(), dim);
      EXPECT_FLOAT_EQ(worley->get_scale(), 1.0f);
      value = mtlx_svm_worley(p,
                              dim,
                              worley->get_randomness(),
                              worley->get_mode(),
                              worley->get_component(),
                              &color);
    }
    float stack[SVM_STACK_SIZE] = {};
    const SVMNodeMapRange map{
        .range_type = range->get_range_type(),
        .value = literal(value),
        .from_min = literal(range->get_from_min()),
        .from_max = literal(range->get_from_max()),
        .to_min = literal(range->get_to_min()),
        .to_max = literal(range->get_to_max()),
        .steps = literal(range->get_steps()),
        .result_offset = SVMStackOffset(8),
    };
    svm_node_map_range(stack, map);
    const float result = stack_load_float(stack, 8);
    EXPECT_FALSE(range->get_clamp());
    EXPECT_NEAR(result, golden.reference, 2.0e-6);
    worst.add(result, golden.reference);
  }
}

TEST(materialx_graph, worleynoise_lowers_both_styles_to_exact_materialx_worley)
{
  /* Every worleynoise nodedef, style 0 and 1: each Voronoi feature node
   * carries the MaterialX Worley mode (bit 1 solid, bit 2 vector output). */
  const struct {
    const char *id;
    materialx::Type coordinate_type;
    materialx::Type output_type;
    int features;
  } cases[] = {{"ND_worleynoise2d_float", materialx::Type::Vector2, materialx::Type::Float, 1},
               {"ND_worleynoise2d_vector2", materialx::Type::Vector2, materialx::Type::Vector2, 2},
               {"ND_worleynoise2d_vector3", materialx::Type::Vector2, materialx::Type::Vector3, 3},
               {"ND_worleynoise3d_float", materialx::Type::Vector3, materialx::Type::Float, 1},
               {"ND_worleynoise3d_vector2", materialx::Type::Vector3, materialx::Type::Vector2, 2},
               {"ND_worleynoise3d_vector3", materialx::Type::Vector3, materialx::Type::Vector3, 3}};
  for (const auto &test : cases) {
    for (const int style : {0, 1}) {
      SCOPED_TRACE(testing::Message() << test.id << " style " << style);
      materialx::Node worley{"Worley", test.id};
      worley.inputs["jitter"] = 0.75f;
      worley.int_inputs["style"] = style;
      if (test.coordinate_type == materialx::Type::Vector2) {
        worley.vector2_inputs["texcoord"] = make_float2(1.25f, -3.5f);
      }
      else {
        worley.vector3_inputs["position"] = make_float3(1.25f, -3.5f, 0.5f);
      }
      worley.outputs["out"] = test.output_type;
      ASSERT_TRUE(materialx::validate({{worley}}));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{worley}}, &graph, &error)) << error;
      const int expected_mode = 1 | (style == 1 ? 2 : 0) |
                                (test.output_type == materialx::Type::Float ? 0 : 4);
      int voronoi_count = 0;
      for (ShaderNode *node : graph.nodes) {
        if (auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(node)) {
          ++voronoi_count;
          EXPECT_EQ(voronoi->get_mode(), expected_mode);
          EXPECT_FLOAT_EQ(voronoi->get_randomness(), 0.75f);
        }
      }
      EXPECT_EQ(voronoi_count, test.features);
    }
    materialx::Node bad{"Worley", test.id};
    bad.inputs["jitter"] = 0.75f;
    bad.int_inputs["style"] = 2;
    if (test.coordinate_type == materialx::Type::Vector2) {
      bad.vector2_inputs["texcoord"] = make_float2(1.25f, -3.5f);
    }
    else {
      bad.vector3_inputs["position"] = make_float3(1.25f, -3.5f, 0.5f);
    }
    bad.outputs["out"] = test.output_type;
    EXPECT_FALSE(materialx::validate({{bad}})) << test.id;
  }
}
CCL_NAMESPACE_END
