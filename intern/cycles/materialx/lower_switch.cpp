/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX switch selectors (see lower_conditionals.cpp and
 * lower_conditionals_predicate.cpp for the family's if* siblings): a literal
 * or connected selected arm picked by a literal float/integer 'which', in
 * every result carrier. A connected 'which' never validates on the lowering
 * side (the reader folds it or rejects it), so the lowering is the selected
 * arm's value or passthrough. */
constexpr const char *switch_float_id = "ND_switch_float";
constexpr const char *switch_color3_id = "ND_switch_color3";
constexpr const char *switch_color4_id = "ND_switch_color4";
constexpr const char *switch_vector2_id = "ND_switch_vector2";
constexpr const char *switch_vector3_id = "ND_switch_vector3";
constexpr const char *switch_vector4_id = "ND_switch_vector4";
constexpr const char *switch_matrix33_id = "ND_switch_matrix33";
constexpr const char *switch_matrix44_id = "ND_switch_matrix44";
constexpr const char *switch_float_i_id = "ND_switch_floatI";
constexpr const char *switch_color3_i_id = "ND_switch_color3I";
constexpr const char *switch_color4_i_id = "ND_switch_color4I";
constexpr const char *switch_vector2_i_id = "ND_switch_vector2I";
constexpr const char *switch_vector3_i_id = "ND_switch_vector3I";
constexpr const char *switch_vector4_i_id = "ND_switch_vector4I";
constexpr const char *switch_matrix33_i_id = "ND_switch_matrix33I";
constexpr const char *switch_matrix44_i_id = "ND_switch_matrix44I";

/* Family-local copies: graph.cpp keeps its own switch predicates and
 * selector/index helpers for matrix44_node_value(), which folds literal
 * matrix switch PRODUCERS while evaluating matrix consumers of any nodedef,
 * and for the shared vector4/float4 literal-payload admission allow-lists. */
bool is_switch(const string &nodedef)
{
  return nodedef == switch_float_id || nodedef == switch_color3_id ||
         nodedef == switch_color4_id || nodedef == switch_vector2_id ||
         nodedef == switch_vector3_id || nodedef == switch_vector4_id ||
         nodedef == switch_matrix33_id || nodedef == switch_matrix44_id ||
         nodedef == switch_float_i_id || nodedef == switch_color3_i_id ||
         nodedef == switch_color4_i_id || nodedef == switch_vector2_i_id ||
         nodedef == switch_vector3_i_id || nodedef == switch_vector4_i_id ||
         nodedef == switch_matrix33_i_id || nodedef == switch_matrix44_i_id;
}

bool switch_uses_integer_selector(const string &nodedef)
{
  return nodedef == switch_float_i_id || nodedef == switch_color3_i_id ||
         nodedef == switch_color4_i_id || nodedef == switch_vector2_i_id ||
         nodedef == switch_vector3_i_id || nodedef == switch_vector4_i_id ||
         nodedef == switch_matrix33_i_id || nodedef == switch_matrix44_i_id;
}

Type switch_output_type(const string &nodedef)
{
  if (nodedef == switch_color3_id || nodedef == switch_color3_i_id) {
    return Type::Color3;
  }
  if (nodedef == switch_color4_id || nodedef == switch_color4_i_id) {
    return Type::Color4;
  }
  if (nodedef == switch_vector2_id || nodedef == switch_vector2_i_id) {
    return Type::Vector2;
  }
  if (nodedef == switch_vector3_id || nodedef == switch_vector3_i_id) {
    return Type::Vector3;
  }
  if (nodedef == switch_vector4_id || nodedef == switch_vector4_i_id) {
    return Type::Vector4;
  }
  if (nodedef == switch_matrix33_id || nodedef == switch_matrix33_i_id) {
    return Type::Matrix33;
  }
  if (nodedef == switch_matrix44_id || nodedef == switch_matrix44_i_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

int selected_switch_input_index_from_float(const float which)
{
  for (int input = 1; input <= 10; input++) {
    if (float(input) > which) {
      return input;
    }
  }
  return 0;
}

int selected_switch_input_index_from_integer(const int which)
{
  for (int input = 1; input <= 10; input++) {
    if (input > which) {
      return input;
    }
  }
  return 0;
}

string switch_input_name(const int index)
{
  return string("in") + std::to_string(index);
}

/* Family-local copies of graph.cpp's matrix literal encoders (the originals
 * stay for the matrix-family arithmetic fold): MaterialX is v*M, Cycles'
 * Transform is three rows of M*v, so both transpose. */
Transform transform_from_matrix33(const std::array<float, 9> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[3], value[6], 0.0f);
  transform.y = make_float4(value[1], value[4], value[7], 0.0f);
  transform.z = make_float4(value[2], value[5], value[8], 0.0f);
  return transform;
}

Transform transform_from_matrix44(const std::array<float, 16> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[4], value[8], value[12]);
  transform.y = make_float4(value[1], value[5], value[9], value[13]);
  transform.z = make_float4(value[2], value[6], value[10], value[14]);
  return transform;
}

bool finite_matrix44_value(const std::array<float, 16> &m)
{
  return std::all_of(
      m.begin(), m.end(), [](const float component) { return std::isfinite(component); });
}

bool validate_switch(const Node &node, const ValidateContext &ctx)
{
  const Type output_type = switch_output_type(node.nodedef);
  const bool integer_selector = switch_uses_integer_selector(node.nodedef);
  const float *which_float = ValidateContext::find(node.inputs, "which");
  const int *which_integer = ValidateContext::find(node.int_inputs, "which");
  const bool has_float_selector = which_float != nullptr;
  const bool has_integer_selector = which_integer != nullptr;
  if (output_type == Type::Vector4) {
    const int selected = integer_selector ?
                             (has_integer_selector ? selected_switch_input_index_from_integer(
                                                         *which_integer) :
                                                     0) :
                             (has_float_selector ?
                                  selected_switch_input_index_from_float(*which_float) :
                                  0);
    const bool zero_selected = selected == 0;
    const string selected_name = zero_selected ? string() : switch_input_name(selected);
    const float4 *selected_literal = zero_selected ?
                                         nullptr :
                                         ValidateContext::find(node.vector4_inputs, selected_name);
    const Link *selected_link = zero_selected ? nullptr :
                                                ValidateContext::find(node.links, selected_name);
    const auto output = node.outputs.find("out");
    if (has_float_selector == integer_selector || has_integer_selector != integer_selector ||
        (has_float_selector && !std::isfinite(*which_float)) ||
        (!zero_selected && (selected_literal == nullptr) == (selected_link == nullptr)) ||
        (selected_literal != nullptr && !ctx.finite(*selected_literal)) ||
        (selected_link != nullptr && !ctx.valid_link(*selected_link, Type::Vector4)) ||
        node.outputs.size() != 1 || output == node.outputs.end() ||
        output->second != Type::Vector4 || node.inputs.size() != size_t(has_float_selector) ||
        node.int_inputs.size() != size_t(has_integer_selector) || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() ||
        node.vector4_inputs.size() != size_t(selected_literal != nullptr) ||
        node.links.size() != size_t(selected_link != nullptr) ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  const auto output = node.outputs.find("out");
  if (has_float_selector == integer_selector || has_integer_selector != integer_selector ||
      (has_float_selector && !std::isfinite(*which_float)) || node.outputs.size() != 1 ||
      output == node.outputs.end() || output->second != output_type ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  const auto valid_float = [&](const char *name) {
    const float *value = ValidateContext::find(node.inputs, name);
    return value != nullptr && std::isfinite(*value);
  };
  const auto valid_color3 = [&](const char *name) {
    const float3 *value = ValidateContext::find(node.color3_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto valid_color4 = [&](const char *name) {
    const float4 *value = ValidateContext::find(node.float4_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto valid_vector2 = [&](const char *name) {
    const float2 *value = ValidateContext::find(node.vector2_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto valid_vector3 = [&](const char *name) {
    const float3 *value = ValidateContext::find(node.vector3_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto valid_vector4 = [&](const char *name) {
    const float4 *value = ValidateContext::find(node.vector4_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto valid_matrix33 = [&](const char *name) {
    const auto value = node.matrix33_inputs.find(name);
    return value != node.matrix33_inputs.end() &&
           std::all_of(value->second.begin(), value->second.end(), [](const float component) {
             return std::isfinite(component);
           });
  };
  const auto valid_matrix44 = [&](const char *name) {
    const auto value = node.matrix44_inputs.find(name);
    return value != node.matrix44_inputs.end() && finite_matrix44_value(value->second);
  };
  const int selected = integer_selector ?
                           selected_switch_input_index_from_integer(*which_integer) :
                           selected_switch_input_index_from_float(*which_float);
  const bool zero_selected = selected == 0;
  const string selected_name = zero_selected ? string() : switch_input_name(selected);
  const Link *selected_link = zero_selected ? nullptr :
                                              ValidateContext::find(node.links, selected_name);
  const bool selected_float_literal = !zero_selected && output_type == Type::Float &&
                                      valid_float(selected_name.c_str());
  const bool selected_color3_literal = !zero_selected && output_type == Type::Color3 &&
                                       valid_color3(selected_name.c_str());
  const bool selected_color4_literal = !zero_selected && output_type == Type::Color4 &&
                                       valid_color4(selected_name.c_str());
  const bool selected_vector2_literal = !zero_selected && output_type == Type::Vector2 &&
                                        valid_vector2(selected_name.c_str());
  const bool selected_vector3_literal = !zero_selected && output_type == Type::Vector3 &&
                                        valid_vector3(selected_name.c_str());
  const bool selected_vector4_literal = !zero_selected && output_type == Type::Vector4 &&
                                        valid_vector4(selected_name.c_str());
  const bool valid_selected_name = zero_selected ||
                                   (selected_name == "in1" || selected_name == "in2" ||
                                    selected_name == "in3" || selected_name == "in4" ||
                                    selected_name == "in5" || selected_name == "in6" ||
                                    selected_name == "in7" || selected_name == "in8" ||
                                    selected_name == "in9" || selected_name == "in10");
  const bool default_matrix33_arm = output_type == Type::Matrix33 && !zero_selected &&
                                    !node.matrix33_inputs.contains(selected_name);
  bool ok = valid_selected_name;
  if (output_type == Type::Float) {
    ok = ok && (zero_selected ||
                (selected_float_literal != (selected_link != nullptr) &&
                 (selected_float_literal || ctx.valid_link(*selected_link, Type::Float))));
  }
  else if (output_type == Type::Color3) {
    ok = ok && (zero_selected ||
                (selected_color3_literal != (selected_link != nullptr) &&
                 (selected_color3_literal || ctx.valid_link(*selected_link, Type::Color3))));
  }
  else if (output_type == Type::Color4) {
    ok = ok && (zero_selected ||
                (selected_color4_literal != (selected_link != nullptr) &&
                 (selected_color4_literal || ctx.valid_link(*selected_link, Type::Color4))));
  }
  else if (output_type == Type::Vector2) {
    ok = ok && (zero_selected ||
                (selected_vector2_literal != (selected_link != nullptr) &&
                 (selected_vector2_literal || ctx.valid_link(*selected_link, Type::Vector2))));
  }
  else if (output_type == Type::Vector3) {
    ok = ok && (zero_selected ||
                (selected_vector3_literal != (selected_link != nullptr) &&
                 (selected_vector3_literal || ctx.valid_link(*selected_link, Type::Vector3))));
  }
  else if (output_type == Type::Vector4) {
    ok = ok && (zero_selected ||
                (selected_vector4_literal != (selected_link != nullptr) &&
                 (selected_vector4_literal || ctx.valid_link(*selected_link, Type::Vector4))));
  }
  else if (output_type == Type::Matrix33) {
    ok = ok && selected_link == nullptr &&
         (zero_selected || default_matrix33_arm || valid_matrix33(selected_name.c_str()));
  }
  else {
    ok = ok && selected_link == nullptr &&
         (zero_selected || valid_matrix44(selected_name.c_str()));
  }
  if (!ok || node.inputs.size() != size_t(has_float_selector) + size_t(selected_float_literal) ||
      node.int_inputs.size() != size_t(has_integer_selector) ||
      node.color3_inputs.size() != size_t(selected_color3_literal) ||
      node.float4_inputs.size() != size_t(selected_color4_literal) ||
      node.vector2_inputs.size() != size_t(selected_vector2_literal) ||
      node.vector3_inputs.size() != size_t(selected_vector3_literal) ||
      node.vector4_inputs.size() != size_t(selected_vector4_literal) ||
      node.matrix33_inputs.size() !=
          size_t(output_type == Type::Matrix33 && !zero_selected && !default_matrix33_arm) ||
      node.matrix44_inputs.size() != size_t(output_type == Type::Matrix44 && !zero_selected) ||
      node.links.size() != size_t(selected_link != nullptr))
  {
    return false;
  }
  return true;
}

/* The literal/connected selected-arm lowering, moved whole from graph.cpp
 * (its only caller was the family's creation branch). A connected arm gets a
 * passthrough node the creation handler wires immediately below. */
bool lower_literal_switch(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Type output_type = switch_output_type(node.nodedef);
  const bool integer_selector = switch_uses_integer_selector(node.nodedef);
  const int *which_integer = integer_selector ? ctx.require(node.int_inputs, "which", node,
                                                            "input") :
                                                nullptr;
  const float *which_float = integer_selector ? nullptr :
                                                ctx.require(node.inputs, "which", node, "input");
  if (integer_selector ? which_integer == nullptr : which_float == nullptr) {
    return false;
  }
  const int selected = integer_selector ?
                           selected_switch_input_index_from_integer(*which_integer) :
                           selected_switch_input_index_from_float(*which_float);
  const bool zero_selected = selected == 0;
  const string selected_name = zero_selected ? string() : switch_input_name(selected);

  if (output_type == Type::Float) {
    if (!zero_selected && node.links.contains(selected_name)) {
      MathNode *value = graph->create_node<MathNode>();
      value->set_math_type(NODE_MATH_ADD);
      value->set_value2(0.0f);
      value->name = node.name;
      ctx.lowered_nodes.emplace(node.name, value);
    }
    else {
      const float *literal = zero_selected ?
                                 nullptr :
                                 ctx.require(node.inputs, selected_name, node, "input");
      if (!zero_selected && literal == nullptr) {
        return false;
      }
      ValueNode *value = graph->create_node<ValueNode>();
      value->set_value(zero_selected ? 0.0f : *literal);
      value->name = node.name;
      ctx.lowered_nodes.emplace(node.name, value);
    }
    return true;
  }
  if (output_type == Type::Color3) {
    if (!zero_selected && node.links.contains(selected_name)) {
      MixNode *color = graph->create_node<MixNode>();
      color->set_mix_type(NODE_MIX_BLEND);
      color->set_fac(1.0f);
      color->name = node.name;
      ctx.lowered_nodes.emplace(node.name, color);
    }
    else {
      const float3 *literal = zero_selected ?
                                  nullptr :
                                  ctx.require(node.color3_inputs, selected_name, node, "input");
      if (!zero_selected && literal == nullptr) {
        return false;
      }
      ColorNode *color = graph->create_node<ColorNode>();
      color->set_value(zero_selected ? zero_float3() : *literal);
      color->name = node.name;
      ctx.lowered_nodes.emplace(node.name, color);
    }
    return true;
  }
  if (output_type == Type::Color4) {
    if (!zero_selected && node.links.contains(selected_name)) {
      MixNode *color = graph->create_node<MixNode>();
      color->set_mix_type(NODE_MIX_BLEND);
      color->set_fac(1.0f);
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      alpha->set_value2(0.0f);
      ctx.lowered_nodes.emplace(alpha->name, alpha);
      color->name = node.name;
      ctx.lowered_nodes.emplace(node.name, color);
      return true;
    }
    const float4 *literal = zero_selected ?
                                nullptr :
                                ctx.require(node.float4_inputs, selected_name, node, "input");
    if (!zero_selected && literal == nullptr) {
      return false;
    }
    const float4 value = zero_selected ? zero_float4() : *literal;
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    color->set_r(value.x);
    color->set_g(value.y);
    color->set_b(value.z);
    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_ADD);
    alpha->set_value1(value.w);
    alpha->set_value2(0.0f);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    color->name = node.name;
    ctx.lowered_nodes.emplace(node.name, color);
    return true;
  }
  if (output_type == Type::Vector2 || output_type == Type::Vector3 || output_type == Type::Vector4)
  {
    if (!zero_selected && node.links.contains(selected_name)) {
      VectorMathNode *vector = graph->create_node<VectorMathNode>();
      vector->name = node.name;
      vector->set_math_type(NODE_VECTOR_MATH_ADD);
      vector->set_vector2(zero_float3());
      if (output_type == Type::Vector4) {
        MathNode *w = graph->create_node<MathNode>();
        w->name = node.name + ".W";
        w->set_math_type(NODE_MATH_ADD);
        w->set_value2(0.0f);
        ctx.lowered_nodes.emplace(w->name, w);
      }
      ctx.lowered_nodes.emplace(node.name, vector);
      return true;
    }
    const float2 *literal_vector2 = output_type == Type::Vector2 && !zero_selected ?
                                        ctx.require(node.vector2_inputs, selected_name, node,
                                                    "input") :
                                        nullptr;
    const float3 *literal_vector3 = output_type == Type::Vector3 && !zero_selected ?
                                        ctx.require(node.vector3_inputs, selected_name, node,
                                                    "input") :
                                        nullptr;
    const float4 *literal_vector4 = output_type == Type::Vector4 && !zero_selected ?
                                        ctx.require(node.vector4_inputs, selected_name, node,
                                                    "input") :
                                        nullptr;
    if (!zero_selected && literal_vector2 == nullptr && literal_vector3 == nullptr &&
        literal_vector4 == nullptr)
    {
      return false;
    }
    const float3 vector = output_type == Type::Vector2 ?
                              (zero_selected ? zero_float3() :
                                               make_float3(*literal_vector2, 0.0f)) :
                          output_type == Type::Vector3 ?
                              (zero_selected ? zero_float3() : *literal_vector3) :
                              (zero_selected ? zero_float3() : make_float3(*literal_vector4));
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_x(vector.x);
    combine->set_y(vector.y);
    combine->set_z(vector.z);
    if (output_type == Type::Vector4) {
      const float4 value = zero_selected ? zero_float4() : *literal_vector4;
      ValueNode *w = graph->create_node<ValueNode>();
      w->name = node.name + ".W";
      w->set_value(value.w);
      ctx.lowered_nodes.emplace(w->name, w);
    }
    combine->name = node.name;
    ctx.lowered_nodes.emplace(node.name, combine);
    return true;
  }
  TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
  if (output_type == Type::Matrix33) {
    const auto selected_value = node.matrix33_inputs.find(selected_name);
    matrix->set_ob_tfm(transform_from_matrix33(
        (zero_selected || selected_value == node.matrix33_inputs.end()) ?
            std::array<float, 9>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f} :
            selected_value->second));
  }
  else {
    const std::array<float, 16> *literal = zero_selected ?
                                               nullptr :
                                               ctx.require(node.matrix44_inputs, selected_name,
                                                           node, "input");
    if (!zero_selected && literal == nullptr) {
      return false;
    }
    matrix->set_ob_tfm(transform_from_matrix44(zero_selected ?
                                                   std::array<float, 16>{0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         0.0f,
                                                                         1.0f} :
                                                   *literal));
  }
  matrix->name = node.name;
  ctx.lowered_nodes.emplace(node.name, matrix);
  return true;
}

/* The creation branch wired the selected linked arm immediately (there is no
 * switch branch in the connection pass), so this handler keeps both steps. */
bool lower_create_switch(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (!lower_literal_switch(node, ctx)) {
    return false;
  }
  const Type switch_type = switch_output_type(node.nodedef);
  if (switch_type == Type::Float || switch_type == Type::Color3 || switch_type == Type::Color4 ||
      switch_type == Type::Vector2 || switch_type == Type::Vector3 ||
      switch_type == Type::Vector4)
  {
    const bool integer_selector = switch_uses_integer_selector(node.nodedef);
    const int *which_integer = integer_selector ?
                                   ctx.require(node.int_inputs, "which", node, "input") :
                                   nullptr;
    const float *which_float = integer_selector ?
                                   nullptr :
                                   ctx.require(node.inputs, "which", node, "input");
    if (integer_selector ? which_integer == nullptr : which_float == nullptr) {
      return false;
    }
    const int selected = integer_selector ?
                             selected_switch_input_index_from_integer(*which_integer) :
                             selected_switch_input_index_from_float(*which_float);
    if (selected != 0) {
      const string selected_name = switch_input_name(selected);
      if (const auto link = node.links.find(selected_name); link != node.links.end()) {
        ShaderNode *switch_node = ctx.require_lowered(node.name, node);
        if (switch_node == nullptr) {
          return false;
        }
        if (switch_type == Type::Float) {
          graph->connect(ctx.resolve_output(link->second), switch_node->input("Value1"));
        }
        else if (switch_type == Type::Color3 || switch_type == Type::Color4) {
          graph->connect(ctx.resolve_output(link->second), switch_node->input("Color2"));
          if (switch_type == Type::Color4) {
            ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
            if (alpha == nullptr) {
              return false;
            }
            graph->connect(ctx.resolve_color4_alpha(link->second), alpha->input("Value1"));
          }
        }
        else {
          graph->connect(ctx.resolve_output(link->second), switch_node->input("Vector1"));
          if (switch_type == Type::Vector4) {
            ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
            if (w == nullptr) {
              return false;
            }
            graph->connect(ctx.resolve_vector4_w(link->second), w->input("Value1"));
          }
        }
      }
    }
  }
  return true;
}

/* Per (id, link.type) exactly what the old lowered_output() chain returned
 * for switch producers: the Float section tail "Value", the Color3 section
 * tail "Color", the Vector2 section tail "Vector", the Vector3/Vector4
 * membership terms "Vector" (the Vector4 section's noise-named "vector4"
 * substring catch-all above the switch membership returned the same
 * "Vector"), the Color4 membership "Color", and the unconditional
 * Matrix33/Matrix44 section "Object" (switch matrices lower to
 * TextureCoordinateNode carriers). Any other link type fell through to the
 * function's trailing nullptr. */
ShaderOutput *resolve_switch_output(const Link &link,
                                    const Node & /*source*/,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  switch (link.type) {
    case Type::Float:
      return lowered->output("Value");
    case Type::Color3:
    case Type::Color4:
      return lowered->output("Color");
    case Type::Vector2:
    case Type::Vector3:
    case Type::Vector4:
      return lowered->output("Vector");
    case Type::Matrix33:
    case Type::Matrix44:
      return lowered->output("Object");
    default:
      return nullptr;
  }
}

/* Replaces the switch terms of graph.cpp's sidecar chains: every Color4
 * switch creates a ".Alpha" companion and every Vector4 switch a ".W"
 * companion in lower_literal_switch(). */
ShaderOutput *lowered_switch_color4_alpha(const Link &link,
                                          const Node & /*source*/,
                                          const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_switch_vector4_w(const Link &link,
                                       const Node & /*source*/,
                                       const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_switch_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_switch, lower_create_switch, nullptr, resolve_switch_output};
  for (const char *id : {switch_float_id,
                         switch_color3_id,
                         switch_vector2_id,
                         switch_vector3_id,
                         switch_matrix33_id,
                         switch_matrix44_id,
                         switch_float_i_id,
                         switch_color3_i_id,
                         switch_vector2_i_id,
                         switch_vector3_i_id,
                         switch_matrix33_i_id,
                         switch_matrix44_i_id})
  {
    registry.add(id, handlers);
  }
  /* The Color4 switches own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_switch_color4_alpha;
  for (const char *id : {switch_color4_id, switch_color4_i_id}) {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_color4_alpha = nullptr;
  /* The Vector4 switches own their W sidecar. */
  handlers.lowered_vector4_w = lowered_switch_vector4_w;
  for (const char *id : {switch_vector4_id, switch_vector4_i_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
