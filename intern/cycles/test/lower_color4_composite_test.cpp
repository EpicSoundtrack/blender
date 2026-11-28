/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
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

CCL_NAMESPACE_END
