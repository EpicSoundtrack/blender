/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* RANDOM family lowering tests, moved verbatim from
 * materialx_graph_test.cpp (phase 3.1 step-16 test carve-out):
 * randomfloat/randomcolor contract, literal and CPU-reference
 * coverage. Suite names are unchanged so printed test names stay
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




/* Helper island copied from materialx_graph_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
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
}  // namespace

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

CCL_NAMESPACE_END
