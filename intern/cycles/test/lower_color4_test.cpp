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
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared graph-test scaffolding copied file-locally from
 * materialx_graph_test.cpp (the originals stay there for the remaining
 * round/image consumers). */
namespace {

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

CCL_NAMESPACE_END
