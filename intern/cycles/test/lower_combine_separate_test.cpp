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
CCL_NAMESPACE_END
