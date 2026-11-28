/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX geometric/primvar readers: the stdlib geometric nodegroup's typed
 * geompropvalue attribute readers, the position/normal/tangent/texcoord
 * geometry sources, the nprlib viewdirection source, and the
 * usd_preview_surface.mtlx UsdPrimvarReader family that shares the same
 * AttributeNode lowering. */
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";
constexpr const char *geompropvalue_color3_id = "ND_geompropvalue_color3";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *geompropvalue_boolean_id = "ND_geompropvalue_boolean";
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *geompropvalue_vector4_id = "ND_geompropvalue_vector4";
constexpr const char *geompropvalue_vector3_id = "ND_geompropvalue_vector3";
constexpr const char *geompropvalue_color4_id = "ND_geompropvalue_color4";
constexpr const char *normal_vector3_id = "ND_normal_vector3";
constexpr const char *position_vector3_id = "ND_position_vector3";
constexpr const char *tangent_vector3_id = "ND_tangent_vector3";
constexpr const char *texcoord_vector2_id = "ND_texcoord_vector2";
constexpr const char *texcoord_vector3_id = "ND_texcoord_vector3";
constexpr const char *viewdirection_vector3_id = "ND_viewdirection_vector3";
constexpr const char *usdprimvarreader_float_id = "ND_UsdPrimvarReader_float";
constexpr const char *usdprimvarreader_vector2_id = "ND_UsdPrimvarReader_vector2";
constexpr const char *usdprimvarreader_vector3_id = "ND_UsdPrimvarReader_vector3";
constexpr const char *usd_primvar_reader_boolean_id = "ND_UsdPrimvarReader_boolean";
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";
constexpr const char *usd_primvar_reader_vector4_id = "ND_UsdPrimvarReader_vector4";

/* ND_tangent_vector3's internal space tag: Cycles' normal-transformed,
 * N-orthogonalized UV tangent basis, emitted only by the reader's
 * ND_bitangent_vector3 expansion. */
constexpr const char *tangent_cycles_normal_basis_space = "__cycles_normal_basis";

/* ND_position_vector3/ND_normal_vector3 "model" space is the geometry's local
 * space before local deformation; Cycles shades the evaluated mesh and has no
 * separate pre-deformation coordinate, so it lowers exactly like "object"
 * (identical for undeformed geometry). */
bool geometric_space_is_object(const string &space)
{
  return space == "object" || space == "model";
}

string texcoord_attribute_name(const int index)
{
  return index == 0 ? string() : string("st") + std::to_string(index);
}

/* Family-local copy: graph.cpp keeps its own (shared validate admissions and
 * finite_value overloads use it for every node, registered or not). */
bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

template<typename T> bool finite_fallback_value(const T &value)
{
  if constexpr (std::is_same_v<T, float>) {
    return std::isfinite(value);
  }
  else if constexpr (std::is_same_v<T, float2>) {
    return std::isfinite(value.x) && std::isfinite(value.y);
  }
  else if constexpr (std::is_same_v<T, float3>) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
  }
  else if constexpr (std::is_same_v<T, float4>) {
    return color4_has_finite_components(value);
  }
  else {
    return true;
  }
}

template<typename Map> bool fallback_map_has_only_finite_values(const Map &values)
{
  for (const auto &item : values) {
    if (!finite_fallback_value(item.second)) {
      return false;
    }
  }
  return true;
}

/* Family-local copy: graph.cpp keeps its own for the heighttonormal and
 * linear-range shared admission checks, which inspect neighbor nodes of any
 * nodedef. */
bool fallback_maps_are_empty(const Node &node)
{
  return node.fallback_inputs.empty() && node.fallback_int_inputs.empty() &&
         node.fallback_color3_inputs.empty() && node.fallback_float4_inputs.empty() &&
         node.fallback_vector2_inputs.empty() && node.fallback_vector3_inputs.empty() &&
         node.fallback_vector4_inputs.empty();
}

bool fallback_maps_are_finite(const Node &node)
{
  return fallback_map_has_only_finite_values(node.fallback_inputs) &&
         fallback_map_has_only_finite_values(node.fallback_color3_inputs) &&
         fallback_map_has_only_finite_values(node.fallback_float4_inputs) &&
         fallback_map_has_only_finite_values(node.fallback_vector2_inputs) &&
         fallback_map_has_only_finite_values(node.fallback_vector3_inputs) &&
         fallback_map_has_only_finite_values(node.fallback_vector4_inputs);
}

void erase_fallback(Node *node, const Type type, const char *name)
{
  switch (type) {
    case Type::Float:
      node->fallback_inputs.erase(name);
      break;
    case Type::Vector2:
      node->fallback_vector2_inputs.erase(name);
      break;
    case Type::Vector3:
      node->fallback_vector3_inputs.erase(name);
      break;
    case Type::Color3:
      node->fallback_color3_inputs.erase(name);
      break;
    case Type::Color4:
      node->fallback_float4_inputs.erase(name);
      break;
    case Type::Vector4:
      node->fallback_vector4_inputs.erase(name);
      break;
    case Type::Boolean:
    case Type::Integer:
      node->fallback_int_inputs.erase(name);
      break;
    default:
      break;
  }
}

bool only_named_fallback(const Node &node, const Type type, const char *name)
{
  if (!fallback_maps_are_finite(node)) {
    return false;
  }
  Node copy = node;
  erase_fallback(&copy, type, name);
  return fallback_maps_are_empty(copy);
}

/* Family-local copy: graph.cpp keeps its own for the heighttonormal neighbor
 * checks. */
bool has_typed_fallback(const Node &node, const Type type, const char *name = "out")
{
  switch (type) {
    case Type::Float:
      return node.fallback_inputs.contains(name);
    case Type::Vector2:
      return node.fallback_vector2_inputs.contains(name);
    case Type::Vector3:
      return node.fallback_vector3_inputs.contains(name);
    case Type::Color3:
      return node.fallback_color3_inputs.contains(name);
    case Type::Color4:
      return node.fallback_float4_inputs.contains(name);
    case Type::Vector4:
      return node.fallback_vector4_inputs.contains(name);
    case Type::Boolean:
    case Type::Integer:
      return node.fallback_int_inputs.contains(name);
    default:
      return false;
  }
}

Type primary_output_type(const Node &node)
{
  const auto output = node.outputs.find("out");
  return output == node.outputs.end() ? Type::Float : output->second;
}

bool is_fallback_attribute_reader(const Node &node)
{
  const Type type = primary_output_type(node);
  if (!has_typed_fallback(node, type)) {
    return false;
  }
  return node.nodedef == geompropvalue_float_id || node.nodedef == geompropvalue_color3_id ||
         node.nodedef == geompropvalue_color4_id || node.nodedef == geompropvalue_vector2_id ||
         node.nodedef == geompropvalue_vector3_id || node.nodedef == geompropvalue_vector4_id ||
         node.nodedef == geompropvalue_boolean_id || node.nodedef == geompropvalue_integer_id ||
         node.nodedef == usdprimvarreader_float_id ||
         node.nodedef == usdprimvarreader_vector2_id ||
         node.nodedef == usdprimvarreader_vector3_id ||
         node.nodedef == usd_primvar_reader_vector4_id ||
         node.nodedef == usd_primvar_reader_boolean_id ||
         node.nodedef == usd_primvar_reader_integer_id;
}

/* A named-attribute reader whose 'default'/'fallback' is a typed link.
 * Family-local copy: graph.cpp keeps its own because the ND_extract_color4
 * connection pass names it for its (unregistered) source nodes. */
bool is_linked_attribute_fallback(const Node &node)
{
  if (!node.links.contains("fallback")) {
    return false;
  }
  return node.nodedef == usdprimvarreader_float_id ||
         node.nodedef == usdprimvarreader_vector2_id ||
         node.nodedef == usdprimvarreader_vector3_id ||
         node.nodedef == usd_primvar_reader_vector4_id || node.nodedef == geompropvalue_float_id ||
         node.nodedef == geompropvalue_vector2_id || node.nodedef == geompropvalue_color3_id ||
         node.nodedef == geompropvalue_color4_id || node.nodedef == geompropvalue_vector3_id ||
         node.nodedef == geompropvalue_vector4_id;
}

/* The original read each "out" fallback-map entry unconditionally; here the
 * reads are checked. Every fallback value was authenticated by validate()'s
 * has_typed_fallback admission, so a missing entry is unreachable and fails
 * closed. */
bool set_attribute_fallback(const Node &node,
                            const Type type,
                            AttributeNode *attribute,
                            const LowerContext &ctx)
{
  attribute->set_use_fallback(true);
  switch (type) {
    case Type::Float: {
      const float *fallback = ctx.require(node.fallback_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(make_float3(*fallback));
      attribute->set_fallback_alpha(*fallback);
      break;
    }
    case Type::Vector2: {
      const float2 *fallback = ctx.require(node.fallback_vector2_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(make_float3(fallback->x, fallback->y, 0.0f));
      attribute->set_fallback_alpha(1.0f);
      break;
    }
    case Type::Vector3: {
      const float3 *fallback = ctx.require(node.fallback_vector3_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(*fallback);
      attribute->set_fallback_alpha(1.0f);
      break;
    }
    case Type::Color3: {
      const float3 *fallback = ctx.require(node.fallback_color3_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(*fallback);
      attribute->set_fallback_alpha(1.0f);
      break;
    }
    case Type::Color4: {
      const float4 *fallback = ctx.require(node.fallback_float4_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(make_float3(fallback->x, fallback->y, fallback->z));
      attribute->set_fallback_alpha(fallback->w);
      break;
    }
    case Type::Vector4: {
      const float4 *fallback = ctx.require(node.fallback_vector4_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(make_float3(fallback->x, fallback->y, fallback->z));
      attribute->set_fallback_alpha(fallback->w);
      break;
    }
    case Type::Boolean:
    case Type::Integer: {
      const int *fallback = ctx.require(node.fallback_int_inputs, "out", node, "fallback");
      if (fallback == nullptr) {
        return false;
      }
      attribute->set_fallback_color(make_float3(float(*fallback)));
      attribute->set_fallback_alpha(float(*fallback));
      break;
    }
    default:
      break;
  }
  return true;
}

bool is_exact_sha256_text(const string &text)
{
  return text.size() == 64 && std::all_of(text.begin(), text.end(), [](const char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

/* An Integer reader the add-on's private Int32 projection attests as an
 * ND_add_integer leaf ("mx_private_words_out" + provenance). It reads its
 * exact (high, low) word attribute, never the one-Float32 attribute.
 * Family-local copy: graph.cpp keeps its own for the ND_add_integer validate
 * and word-operand consumer checks on neighbor nodes. */
bool is_integer_word_leaf(const Node &node)
{
  return (node.nodedef == geompropvalue_integer_id ||
          node.nodedef == usd_primvar_reader_integer_id) &&
         node.string_inputs.contains("mx_private_words_out");
}

bool integer_word_leaf_descriptor_valid(const Node &node)
{
  const char *name = node.nodedef == geompropvalue_integer_id ? "geomprop" : "varname";
  const auto original = node.string_inputs.find(name);
  const auto declared = node.string_inputs.find("mx_public_geomprop_out");
  const auto alias = node.string_inputs.find("mx_private_words_out");
  const auto graph_sha = node.string_inputs.find("mx_public_graph_sha256");
  const auto descriptor_sha = node.string_inputs.find("mx_projection_descriptor_sha256");
  return node.string_inputs.size() == 5 && original != node.string_inputs.end() &&
         !original->second.empty() && declared != node.string_inputs.end() &&
         declared->second == original->second && alias != node.string_inputs.end() &&
         alias->second.rfind("__mx_private_i32_words_", 0) == 0 &&
         graph_sha != node.string_inputs.end() && is_exact_sha256_text(graph_sha->second) &&
         descriptor_sha != node.string_inputs.end() &&
         is_exact_sha256_text(descriptor_sha->second) && !node.fallback_int_inputs.contains("out");
}

/* Replaces this family's validate() chain branches in graph.cpp, in the
 * chain's original dispatch order: the linked-attribute-fallback admission,
 * then the per-nodedef shape checks. */
bool validate_geometric(const Node &node, const ValidateContext &ctx)
{
  if (is_linked_attribute_fallback(node)) {
    const bool geomprop = node.nodedef == geompropvalue_float_id ||
                          node.nodedef == geompropvalue_vector2_id ||
                          node.nodedef == geompropvalue_color3_id ||
                          node.nodedef == geompropvalue_color4_id ||
                          node.nodedef == geompropvalue_vector3_id ||
                          node.nodedef == geompropvalue_vector4_id;
    const Type type = primary_output_type(node);
    const auto output = node.outputs.find("out");
    const auto name_value = node.string_inputs.find(geomprop ? "geomprop" : "varname");
    const Link *fallback_link = ctx.find(node.links, "fallback");
    if (fallback_link == nullptr || node.links.size() != 1 || output == node.outputs.end() ||
        node.outputs.size() != 1 || name_value == node.string_inputs.end() ||
        name_value->second.empty() || node.string_inputs.size() != 1 ||
        !ctx.valid_link(*fallback_link, type) || !fallback_maps_are_empty(node) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_vector4_id || node.nodedef == usd_primvar_reader_vector4_id) {
    const char *name = node.nodedef == geompropvalue_vector4_id ? "geomprop" : "varname";
    const auto geomprop = node.string_inputs.find(name);
    const auto output = node.outputs.find("out");
    if (geomprop == node.string_inputs.end() || geomprop->second.empty() ||
        output == node.outputs.end() || output->second != Type::Vector4 ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.asset_inputs.empty() || !only_named_fallback(node, Type::Vector4, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_vector2_id || node.nodedef == texcoord_vector2_id) {
    const bool texcoord = node.nodedef == texcoord_vector2_id;
    const auto geomprop = node.string_inputs.find("geomprop");
    const auto index = node.int_inputs.find("index");
    const auto output = node.outputs.find("out");
    if ((texcoord ? (index == node.int_inputs.end() || index->second < 0 ||
                     !node.string_inputs.empty()) :
                    (geomprop == node.string_inputs.end() || node.int_inputs.size() != 0)) ||
        output == node.outputs.end() || output->second != Type::Vector2 ||
        node.string_inputs.size() != size_t(!texcoord) || node.outputs.size() != 1 ||
        !node.inputs.empty() || node.int_inputs.size() != size_t(texcoord) ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.asset_inputs.empty() || !node.links.empty() ||
        (texcoord ? !fallback_maps_are_empty(node) :
                    !only_named_fallback(node, Type::Vector2, "out")))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_float_id || node.nodedef == geompropvalue_color3_id) {
    const auto geomprop = node.string_inputs.find("geomprop");
    const auto output = node.outputs.find("out");
    const Type output_type = node.nodedef == geompropvalue_float_id ? Type::Float : Type::Color3;
    if (geomprop == node.string_inputs.end() || geomprop->second.empty() ||
        output == node.outputs.end() || output->second != output_type ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.asset_inputs.empty() || !node.links.empty() ||
        !only_named_fallback(node, output_type, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_color4_id) {
    /* Re-admitted 2026-09-15 after the render crash was root-caused to
     * lower()'s ND_extract_color4 alpha alias, not to this node -- see
     * color4_alpha_is_on_lowered_node(). Same clause 274a5d78ee00 removed. */
    const auto geomprop = node.string_inputs.find("geomprop");
    const auto output = node.outputs.find("out");
    if (geomprop == node.string_inputs.end() || geomprop->second.empty() ||
        output == node.outputs.end() || output->second != Type::Color4 ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.asset_inputs.empty() || !node.links.empty() ||
        !only_named_fallback(node, Type::Color4, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_vector3_id) {
    const auto geomprop = node.string_inputs.find("geomprop");
    const auto output = node.outputs.find("out");
    if (geomprop == node.string_inputs.end() ||
        (!has_typed_fallback(node, Type::Vector3) && geomprop->second != "Nworld") ||
        geomprop->second.empty() || output == node.outputs.end() ||
        output->second != Type::Vector3 || node.string_inputs.size() != 1 ||
        node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.asset_inputs.empty() || !node.links.empty() ||
        !only_named_fallback(node, Type::Vector3, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == normal_vector3_id || node.nodedef == position_vector3_id ||
      node.nodedef == viewdirection_vector3_id || node.nodedef == tangent_vector3_id)
  {
    const auto space = node.string_inputs.find("space");
    const auto output = node.outputs.find("out");
    /* normal/position admit space="object" as well as "world": lower() chains
     * a VectorTransformNode (world->object) onto GeometryNode, exactly as
     * is_space_transform already does. ND_viewdirection stays world-only --
     * GeometryNode's "Incoming" is the incident ray direction and an
     * object-space view vector is not the same quantity. "model" (USD
     * bind-pose local space) has no Cycles equivalent in any case. */
    /* viewdirection/tangent admit exactly "object" (a world->object vector
     * transform of the world quantity); "model" stays refused. */
    const bool space_ok = space != node.string_inputs.end() &&
                          (space->second == "world" ||
                           (node.nodedef == tangent_vector3_id &&
                            space->second == tangent_cycles_normal_basis_space) ||
                           ((node.nodedef == viewdirection_vector3_id ||
                             node.nodedef == tangent_vector3_id) ?
                                space->second == "object" :
                                geometric_space_is_object(space->second)));
    const auto tangent_index = node.int_inputs.find("index");
    if (!space_ok || output == node.outputs.end() || output->second != Type::Vector3 ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 || !node.inputs.empty() ||
        node.int_inputs.size() != size_t(node.nodedef == tangent_vector3_id) ||
        (node.nodedef == tangent_vector3_id &&
         (tangent_index == node.int_inputs.end() || tangent_index->second < 0)) ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.asset_inputs.empty() || !node.links.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == usdprimvarreader_float_id || node.nodedef == usdprimvarreader_vector2_id ||
      node.nodedef == usdprimvarreader_vector3_id)
  {
    const auto varname = node.string_inputs.find("varname");
    const auto output = node.outputs.find("out");
    const Type output_type = node.nodedef == usdprimvarreader_float_id   ? Type::Float :
                             node.nodedef == usdprimvarreader_vector2_id ? Type::Vector2 :
                                                                           Type::Vector3;
    if (varname == node.string_inputs.end() || varname->second.empty() ||
        output == node.outputs.end() || output->second != output_type ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.asset_inputs.empty() || !node.links.empty() ||
        !only_named_fallback(node, output_type, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == texcoord_vector3_id) {
    const auto geomprop = node.string_inputs.find("geomprop");
    const auto output = node.outputs.find("out");
    if (geomprop == node.string_inputs.end() || output == node.outputs.end() ||
        output->second != Type::Vector3 || node.string_inputs.size() != 1 ||
        node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.asset_inputs.empty() || !node.links.empty())
    {
      return false;
    }
    return true;
  }

  /* Boolean/integer exact-domain observation. Both share the existing
   * `int_inputs` storage (already used elsewhere for internal node
   * parameters like "octaves"/"doclamp"/"index") -- distinguished by the
   * node's own nodedef/output tag, exactly like the Color3/Color4
   * float4_inputs-sharing precedent. */
  if (node.nodedef == geompropvalue_boolean_id || node.nodedef == usd_primvar_reader_boolean_id) {
    const char *name = node.nodedef == geompropvalue_boolean_id ? "geomprop" : "varname";
    const auto geomprop = node.string_inputs.find(name);
    const auto output = node.outputs.find("out");
    /* A Boolean-linked fallback replaces the literal one. */
    const auto fallback_link = node.links.find("fallback");
    if (fallback_link != node.links.end() &&
        (node.links.size() != 1 || !node.fallback_int_inputs.empty() ||
         !ctx.valid_link(fallback_link->second, Type::Boolean)))
    {
      return false;
    }
    if (geomprop == node.string_inputs.end() || geomprop->second.empty() ||
        output == node.outputs.end() || output->second != Type::Boolean ||
        node.string_inputs.size() != 1 || node.outputs.size() != 1 ||
        node.links.size() != size_t(fallback_link != node.links.end()) || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.asset_inputs.empty() ||
        !only_named_fallback(node, Type::Boolean, "out"))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == geompropvalue_integer_id || node.nodedef == usd_primvar_reader_integer_id) {
    const char *name = node.nodedef == geompropvalue_integer_id ? "geomprop" : "varname";
    const auto geomprop = node.string_inputs.find(name);
    const auto output = node.outputs.find("out");
    const bool word_leaf = is_integer_word_leaf(node);
    if (geomprop == node.string_inputs.end() || geomprop->second.empty() ||
        output == node.outputs.end() || output->second != Type::Integer ||
        (word_leaf ? !integer_word_leaf_descriptor_valid(node) :
                     node.string_inputs.size() != 1) ||
        node.outputs.size() != 1 || !node.links.empty() || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.asset_inputs.empty() ||
        !only_named_fallback(node, Type::Integer, "out"))
    {
      return false;
    }
    return true;
  }

  /* Every family id is admitted by exactly one branch above; an id reaching
   * this point is a registration error and fails closed. */
  return false;
}

/* Replaces this family's lower_nodes() creation branches: the hoisted
 * Vector4/Color4 adapter region's boolean-linked-fallback,
 * linked-attribute-fallback, fallback-attribute-reader and integer-word-leaf
 * branches (in their original hoisted dispatch order), then the main chain's
 * AttributeNode/UVMapNode/GeometryNode branches. The main chain's shared
 * name-and-register tail (`lowered->name = node.name;
 * lowered_nodes.emplace(...)`) is explicit in each arm here. */
bool lower_create_geometric(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;

  if ((node.nodedef == geompropvalue_boolean_id ||
       node.nodedef == usd_primvar_reader_boolean_id) &&
      node.links.contains("fallback"))
  {
    /* Per-point fallback select without a presence output. Two readers of
     * the same primvar with constant fallbacks 0 and 1 agree wherever it
     * exists and differ by exactly 1 where it is absent, so
     *   out = A0 + (A1 - A0) * fallback
     * is the primvar value when present and the linked fallback when not. */
    const char *name_input = node.nodedef == geompropvalue_boolean_id ? "geomprop" : "varname";
    const string *attribute_name = ctx.require(node.string_inputs, name_input, node, "input");
    if (attribute_name == nullptr) {
      return false;
    }
    AttributeNode *readers[2];
    for (int i = 0; i < 2; i++) {
      AttributeNode *attribute = graph->create_node<AttributeNode>();
      attribute->set_use_materialx_exact(true);
      attribute->name = i == 0 ? node.name : node.name + ".fallback_one";
      attribute->set_attribute(ustring(*attribute_name));
      attribute->set_use_fallback(true);
      attribute->set_fallback_color(make_float3(float(i)));
      attribute->set_fallback_alpha(float(i));
      lowered_nodes.emplace(attribute->name, attribute);
      readers[i] = attribute;
    }
    MathNode *absent = graph->create_node<MathNode>();
    absent->name = node.name + ".fallback_absent";
    absent->set_math_type(NODE_MATH_SUBTRACT);
    graph->connect(readers[1]->output("Fac"), absent->input("Value1"));
    graph->connect(readers[0]->output("Fac"), absent->input("Value2"));
    MathNode *selected = graph->create_node<MathNode>();
    selected->name = node.name + ".fallback_selected";
    selected->set_math_type(NODE_MATH_MULTIPLY);
    graph->connect(absent->output("Value"), selected->input("Value1"));
    MathNode *result = graph->create_node<MathNode>();
    result->name = node.name + ".fallback_result";
    result->set_math_type(NODE_MATH_ADD);
    graph->connect(readers[0]->output("Fac"), result->input("Value1"));
    graph->connect(selected->output("Value"), result->input("Value2"));
    for (MathNode *math : {absent, selected, result}) {
      lowered_nodes.emplace(math->name, math);
    }
    return true;
  }

  if (is_linked_attribute_fallback(node)) {
    /* Per-point fallback select without a presence output, as the Boolean
     * form above: two readers of the same attribute with constant fallbacks
     * 0 and 1 agree wherever it exists; their Alpha differs by exactly 1
     * where it is absent, so
     *   out = A0 + absent * fallback
     * is the attribute value when present and the linked fallback when not.
     * (The earlier private candidate used a stock AttributeNode "Exists"
     * output; this form keeps stock files unchanged.) */
    const Type type = primary_output_type(node);
    const bool geomprop = node.nodedef == geompropvalue_float_id ||
                          node.nodedef == geompropvalue_vector2_id ||
                          node.nodedef == geompropvalue_color3_id ||
                          node.nodedef == geompropvalue_color4_id ||
                          node.nodedef == geompropvalue_vector3_id ||
                          node.nodedef == geompropvalue_vector4_id;
    const string *attribute_name = ctx.require(
        node.string_inputs, geomprop ? "geomprop" : "varname", node, "input");
    if (attribute_name == nullptr) {
      return false;
    }
    for (int i = 0; i < 2; i++) {
      AttributeNode *attribute = graph->create_node<AttributeNode>();
      attribute->set_use_materialx_exact(true);
      attribute->name = i == 0 ? node.name : node.name + ".fallback_one";
      attribute->set_attribute(ustring(*attribute_name));
      attribute->set_use_fallback(true);
      attribute->set_fallback_color(make_float3(float(i)));
      attribute->set_fallback_alpha(float(i));
      lowered_nodes.emplace(attribute->name, attribute);
    }
    MathNode *absent = graph->create_node<MathNode>();
    absent->name = node.name + ".fallback_absent";
    absent->set_math_type(NODE_MATH_SUBTRACT);
    lowered_nodes.emplace(absent->name, absent);
    if (type == Type::Float) {
      for (const auto &[suffix, math_type] :
           {std::pair{".fallback_selected", NODE_MATH_MULTIPLY},
            std::pair{".fallback_result", NODE_MATH_ADD}})
      {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + suffix;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
      }
    }
    else {
      for (const auto &[suffix, math_type] :
           {std::pair{".fallback_selected", NODE_VECTOR_MATH_MULTIPLY},
            std::pair{".fallback_result", NODE_VECTOR_MATH_ADD}})
      {
        VectorMathNode *math = graph->create_node<VectorMathNode>();
        math->name = node.name + suffix;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
      }
      if (type == Type::Color4 || type == Type::Vector4) {
        for (const auto &[suffix, math_type] :
             {std::pair{".fallback_selected_w", NODE_MATH_MULTIPLY},
              std::pair{".fallback_result_w", NODE_MATH_ADD}})
        {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + suffix;
          math->set_math_type(math_type);
          lowered_nodes.emplace(math->name, math);
        }
      }
    }
    return true;
  }

  if (is_fallback_attribute_reader(node)) {
    const Type type = primary_output_type(node);
    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_use_materialx_exact(true);
    const bool geomprop = node.nodedef == geompropvalue_float_id ||
                          node.nodedef == geompropvalue_color3_id ||
                          node.nodedef == geompropvalue_color4_id ||
                          node.nodedef == geompropvalue_vector2_id ||
                          node.nodedef == geompropvalue_vector3_id ||
                          node.nodedef == geompropvalue_vector4_id ||
                          node.nodedef == geompropvalue_boolean_id ||
                          node.nodedef == geompropvalue_integer_id;
    attribute->name = node.name;
    const string *attribute_name = ctx.require(
        node.string_inputs, geomprop ? "geomprop" : "varname", node, "input");
    if (attribute_name == nullptr) {
      return false;
    }
    attribute->set_attribute(ustring(*attribute_name));
    if (!set_attribute_fallback(node, type, attribute, ctx)) {
      return false;
    }
    lowered_nodes.emplace(node.name, attribute);
    return true;
  }

  if (is_integer_word_leaf(node)) {
    /* An Int32 never passes through one Float32. Each value is the pair
     * (high, low), high = floor(v / 65536) in [-32768, 32767] and low in
     * [0, 65535], both exact in Float32, exposed as "<name>.i32.high" /
     * "<name>.i32.low" (MathNode "Value"). A word leaf reads the add-on's
     * private float3 word attribute (x = high, y = low). The typed Integer
     * holder is metadata; Float consumers use ".float" = 65536 high + low,
     * the single rounding of the completed sum. (The varying ND_add_integer
     * word-sum sibling of this branch stays in graph.cpp with the math
     * family.) */
    const auto make_math = [&](const string &suffix, const NodeMathType type) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + suffix;
      math->set_math_type(type);
      math->set_use_clamp(false);
      lowered_nodes.emplace(math->name, math);
      return math;
    };
    const string *words_attribute = ctx.require(
        node.string_inputs, "mx_private_words_out", node, "input");
    if (words_attribute == nullptr) {
      return false;
    }
    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_use_materialx_exact(true);
    attribute->name = node.name;
    attribute->set_attribute(ustring(*words_attribute));
    lowered_nodes.emplace(node.name, attribute);
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".i32.separate";
    lowered_nodes.emplace(separate->name, separate);
    graph->connect(attribute->output("Vector"), separate->input("Vector"));
    MathNode *high = make_math(".i32.high", NODE_MATH_ADD);
    high->set_value2(0.0f);
    graph->connect(separate->output("X"), high->input("Value1"));
    MathNode *low = make_math(".i32.low", NODE_MATH_ADD);
    low->set_value2(0.0f);
    graph->connect(separate->output("Y"), low->input("Value1"));
    MathNode *scale = make_math(".i32.float_high", NODE_MATH_MULTIPLY);
    scale->set_value2(65536.0f);
    graph->connect(high->output("Value"), scale->input("Value1"));
    MathNode *as_float = make_math(".float", NODE_MATH_ADD);
    graph->connect(scale->output("Value"), as_float->input("Value1"));
    graph->connect(low->output("Value"), as_float->input("Value2"));
    return true;
  }

  ShaderNode *lowered = nullptr;
  if (node.nodedef == geompropvalue_boolean_id || node.nodedef == geompropvalue_integer_id ||
      node.nodedef == geompropvalue_vector4_id ||
      node.nodedef == usd_primvar_reader_boolean_id ||
      node.nodedef == usd_primvar_reader_integer_id ||
      node.nodedef == usd_primvar_reader_vector4_id)
  {
    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_use_materialx_exact(true);
    const char *input_name = (node.nodedef == geompropvalue_boolean_id ||
                              node.nodedef == geompropvalue_integer_id ||
                              node.nodedef == geompropvalue_vector4_id) ?
                                 "geomprop" :
                                 "varname";
    const string *attribute_name = ctx.require(node.string_inputs, input_name, node, "input");
    if (attribute_name == nullptr) {
      return false;
    }
    attribute->set_attribute(ustring(*attribute_name));
    lowered = attribute;
  }
  else if (node.nodedef == geompropvalue_vector2_id || node.nodedef == texcoord_vector2_id) {
    UVMapNode *uv_map = graph->create_node<UVMapNode>();
    if (node.nodedef == texcoord_vector2_id) {
      const int *index = ctx.require(node.int_inputs, "index", node, "input");
      if (index == nullptr) {
        return false;
      }
      uv_map->set_attribute(ustring(texcoord_attribute_name(*index)));
    }
    else {
      const string *geomprop = ctx.require(node.string_inputs, "geomprop", node, "input");
      if (geomprop == nullptr) {
        return false;
      }
      uv_map->set_attribute(ustring(*geomprop));
    }
    lowered = uv_map;
  }
  else if (node.nodedef == geompropvalue_float_id || node.nodedef == geompropvalue_color3_id ||
           node.nodedef == geompropvalue_color4_id)
  {
    /* AttributeNode natively exposes both "Color" and "Alpha" on the one
     * named attribute (see NODE_DEFINE(AttributeNode), scene/shader_nodes.cpp)
     * -- Color4's alpha channel is resolved straight off this same node by
     * the lowered_color4_alpha hook below, no separate literal/
     * CombineColorNode needed. */
    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_use_materialx_exact(true);
    const string *geomprop = ctx.require(node.string_inputs, "geomprop", node, "input");
    if (geomprop == nullptr) {
      return false;
    }
    attribute->set_attribute(ustring(*geomprop));
    lowered = attribute;
  }
  else if (node.nodedef == geompropvalue_vector3_id) {
    lowered = graph->create_node<GeometryNode>();
  }
  else if (node.nodedef == normal_vector3_id || node.nodedef == position_vector3_id) {
    /* Geometric-source observation. GeometryNode's Position/Normal outputs are world space;
     * TextureCoordinateNode's Object/Normal outputs are object space.
     *
     * Use the direct TextureCoordinateNode object-space sockets rather than
     * a post GeometryNode transform so the compiled node records a distinct
     * space-specific producer. */
    const auto space = node.string_inputs.find("space");
    if (space != node.string_inputs.end() && geometric_space_is_object(space->second)) {
      lowered = graph->create_node<TextureCoordinateNode>();
    }
    else {
      lowered = graph->create_node<GeometryNode>();
    }
  }
  else if (node.nodedef == viewdirection_vector3_id) {
    /* MaterialX viewdirection is the direction FROM the camera TO the
     * shading point: genglsl normalize(P_world - u_viewPosition), and OSL's
     * I (OSL spec: "pointing from the viewing position to P"), which
     * NG_facingratio_float negates (-dot(V, N) > 0 on a front face).
     * Cycles' GeometryNode "Incoming" is sd->wi, pointing from the shading
     * point TOWARD the viewer (Cycles' own OSL also binds I = sd->wi, which
     * is why genosl looked sign-free), so V = -Incoming.
     * space="object": world->object vector transform (linear part, no
     * normalization) of -Incoming. */
    GeometryNode *geometry = graph->create_node<GeometryNode>();
    geometry->name = node.name + ".world";
    lowered_nodes.emplace(geometry->name, geometry);
    VectorMathNode *negate = graph->create_node<VectorMathNode>();
    negate->name = node.name + ".negate";
    negate->set_math_type(NODE_VECTOR_MATH_SCALE);
    negate->set_scale(-1.0f);
    graph->connect(geometry->output("Incoming"), negate->input("Vector1"));
    const string *space = ctx.require(node.string_inputs, "space", node, "input");
    if (space == nullptr) {
      return false;
    }
    if (*space == "object") {
      lowered_nodes.emplace(negate->name, negate);
      VectorTransformNode *transform = graph->create_node<VectorTransformNode>();
      transform->set_transform_type(NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
      transform->set_convert_from(NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
      transform->set_convert_to(NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
      graph->connect(negate->output("Vector"), transform->input("Vector"));
      lowered = transform;
    }
    else {
      lowered = negate;
    }
  }
  else if (node.nodedef == tangent_vector3_id) {
    /* MaterialX's tangent (measured under non-uniform object scale) is the
     * mesh (MikkTSpace) tangent transformed as a DIRECTION and normalized --
     * genglsl normalize(u_worldMatrix * vec4(T, 0)) for space="world",
     * normalize(T) for "object". Cycles' TangentNode applies the NORMAL
     * transform (inverse transpose) and re-orthogonalizes against N, which
     * differs under non-uniform scale. Read the raw object-space
     * "<uv>.tangent" attribute (which also requests the MikkTSpace
     * generation), then VectorTransform(VECTOR, object->world) for world
     * space, then normalize. Cycles keeps the tangent attribute in object
     * space even when static transforms are applied to the mesh, and its
     * object transform is not reset, so this holds in both cases. */
    const int *index = ctx.require(node.int_inputs, "index", node, "input");
    const string *space = ctx.require(node.string_inputs, "space", node, "input");
    if (index == nullptr || space == nullptr) {
      return false;
    }
    if (*space == tangent_cycles_normal_basis_space) {
      /* Internal (reader ND_bitangent_vector3 expansion only): Cycles'
       * normal-transformed, N-orthogonalized UV tangent. cross(N, T) of two
       * normal-transformed vectors is the direction-transformed MikkTSpace
       * bitangent, so the bitangent keeps this basis (measured PASS 9/9). */
      TangentNode *tangent = graph->create_node<TangentNode>();
      tangent->set_direction_type(NODE_TANGENT_UVMAP);
      tangent->set_attribute(ustring(texcoord_attribute_name(*index)));
      lowered = tangent;
    }
    else {
      AttributeNode *attribute = graph->create_node<AttributeNode>();
      attribute->set_use_materialx_exact(true);
      attribute->name = node.name + ".attribute";
      /* Index 0 is the default UV set: its tangent is the standard
       * ATTR_STD_UV_TANGENT ("tangent"), as TangentNode with no attribute. */
      const string uv_name = texcoord_attribute_name(*index);
      attribute->set_attribute(
          ustring(uv_name.empty() ? string("tangent") : uv_name + ".tangent"));
      lowered_nodes.emplace(attribute->name, attribute);
      ShaderOutput *direction = attribute->output("Vector");
      if (*space != "object") {
        VectorTransformNode *transform = graph->create_node<VectorTransformNode>();
        transform->name = node.name + ".world";
        transform->set_transform_type(NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
        transform->set_convert_from(NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
        transform->set_convert_to(NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
        lowered_nodes.emplace(transform->name, transform);
        graph->connect(direction, transform->input("Vector"));
        direction = transform->output("Vector");
      }
      VectorMathNode *normalize = graph->create_node<VectorMathNode>();
      normalize->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
      graph->connect(direction, normalize->input("Vector1"));
      lowered = normalize;
    }
  }
  else if (node.nodedef == usdprimvarreader_float_id ||
           node.nodedef == usdprimvarreader_vector2_id ||
           node.nodedef == usdprimvarreader_vector3_id)
  {
    /* Generic named-primvar read -- the same AttributeNode used for
     * ND_geompropvalue_float/_color3/_color4 above, just addressed by the
     * nodedef's own literal 'varname' rather than 'geomprop'. */
    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_use_materialx_exact(true);
    const string *varname = ctx.require(node.string_inputs, "varname", node, "input");
    if (varname == nullptr) {
      return false;
    }
    attribute->set_attribute(ustring(*varname));
    lowered = attribute;
  }
  else if (node.nodedef == texcoord_vector3_id) {
    UVMapNode *uv_map = graph->create_node<UVMapNode>();
    const string *geomprop = ctx.require(node.string_inputs, "geomprop", node, "input");
    if (geomprop == nullptr) {
      return false;
    }
    uv_map->set_attribute(ustring(*geomprop));
    lowered = uv_map;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): not a geometric nodedef");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection branches: the
 * linked-attribute-fallback select wiring and the Boolean linked-fallback
 * feed. Every other family node is a source with no links, for which the old
 * connection chain had no branch (machine-verified when this family moved). */
bool lower_connect_geometric(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (is_linked_attribute_fallback(node)) {
    const Type type = primary_output_type(node);
    const auto at = [&](const char *suffix) {
      return ctx.require_lowered(node.name + suffix, node);
    };
    ShaderNode *zero = ctx.require_lowered(node.name, node);
    ShaderNode *one = at(".fallback_one");
    ShaderNode *absent = at(".fallback_absent");
    ShaderNode *selected = at(".fallback_selected");
    ShaderNode *selected_result = at(".fallback_result");
    if (zero == nullptr || one == nullptr || absent == nullptr || selected == nullptr ||
        selected_result == nullptr)
    {
      return false;
    }
    graph->connect(one->output("Alpha"), absent->input("Value1"));
    graph->connect(zero->output("Alpha"), absent->input("Value2"));
    const Link *fallback_link = ctx.require(node.links, "fallback", node, "link");
    if (fallback_link == nullptr) {
      return false;
    }
    ShaderOutput *fallback = ctx.resolve_output(*fallback_link);
    if (type == Type::Float) {
      graph->connect(fallback, selected->input("Value1"));
      graph->connect(absent->output("Value"), selected->input("Value2"));
      graph->connect(zero->output("Fac"), selected_result->input("Value1"));
      graph->connect(selected->output("Value"), selected_result->input("Value2"));
      return true;
    }
    const bool color = type == Type::Color3 || type == Type::Color4;
    graph->connect(fallback, selected->input("Vector1"));
    graph->connect(absent->output("Value"), selected->input("Vector2"));
    graph->connect(zero->output(color ? "Color" : "Vector"),
                   selected_result->input("Vector1"));
    graph->connect(selected->output("Vector"), selected_result->input("Vector2"));
    if (type == Type::Color4 || type == Type::Vector4) {
      ShaderNode *selected_w = at(".fallback_selected_w");
      ShaderNode *result_w = at(".fallback_result_w");
      if (selected_w == nullptr || result_w == nullptr) {
        return false;
      }
      graph->connect(type == Type::Color4 ? ctx.resolve_color4_alpha(*fallback_link) :
                                            ctx.resolve_vector4_w(*fallback_link),
                     selected_w->input("Value1"));
      graph->connect(absent->output("Value"), selected_w->input("Value2"));
      graph->connect(zero->output("Alpha"), result_w->input("Value1"));
      graph->connect(selected_w->output("Value"), result_w->input("Value2"));
    }
    return true;
  }

  if ((node.nodedef == geompropvalue_boolean_id ||
       node.nodedef == usd_primvar_reader_boolean_id) &&
      node.links.contains("fallback"))
  {
    const Link *fallback_link = ctx.require(node.links, "fallback", node, "link");
    ShaderNode *selected = ctx.require_lowered(node.name + ".fallback_selected", node);
    if (fallback_link == nullptr || selected == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*fallback_link), selected->input("Value2"));
    return true;
  }

  /* The remaining family nodes are pure geometry/attribute sources with no
   * links; the old connection chain had no branch for them. */
  return true;
}

/* Replaces this family's lowered_output() branches in graph.cpp: the
 * linked-attribute-fallback ".fallback_result" resolution above the typed
 * sections, the Float section's "Fac" attribute reads and its "Value" tail,
 * the Color3 section's generic "Color" tail, the Vector2 and Vector3
 * sections' per-source branches and the Vector2 "Vector" tail, the Color4
 * and Vector4 membership-list terms ("Color"/"Vector"), and the Boolean and
 * Integer sections' attribute terms. A link type with no family producer was
 * unreachable past validate() and keeps the chains' trailing-nullptr
 * convention. The family's alpha/W sidecars are the hooks below. */
ShaderOutput *resolve_geometric_output(const Link &link,
                                       const Node &source,
                                       const ResolveContext &ctx)
{
  if (is_linked_attribute_fallback(source)) {
    ShaderNode *const *fallback_result = ctx.find(ctx.lowered_nodes,
                                                  link.source_node + ".fallback_result");
    if (fallback_result == nullptr) {
      return nullptr;
    }
    return (*fallback_result)
        ->output(primary_output_type(source) == Type::Float ? "Value" : "Vector");
  }
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  switch (link.type) {
    case Type::Float:
      if (source.nodedef == geompropvalue_float_id) {
        return lowered->output("Fac");
      }
      if (source.nodedef == usdprimvarreader_float_id) {
        return lowered->output("Fac");
      }
      return lowered->output("Value");
    case Type::Color3:
      return lowered->output("Color");
    case Type::Vector2:
      if (source.nodedef == geompropvalue_vector2_id) {
        return has_typed_fallback(source, Type::Vector2) ? lowered->output("Vector") :
                                                           lowered->output("UV");
      }
      if (source.nodedef == texcoord_vector2_id) {
        return lowered->output("UV");
      }
      if (source.nodedef == usdprimvarreader_vector2_id) {
        return lowered->output("Vector");
      }
      return lowered->output("Vector");
    case Type::Vector3: {
      if (source.nodedef == geompropvalue_vector3_id) {
        return has_typed_fallback(source, Type::Vector3) ? lowered->output("Vector") :
                                                           lowered->output("Normal");
      }
      if (source.nodedef == normal_vector3_id || source.nodedef == position_vector3_id) {
        /* space="object" lowers through TextureCoordinateNode's object-space
         * sockets; space="world" is a bare GeometryNode. */
        const auto space = source.string_inputs.find("space");
        if (space != source.string_inputs.end() && geometric_space_is_object(space->second)) {
          return lowered->output(source.nodedef == normal_vector3_id ? "Normal" : "Object");
        }
        return lowered->output(source.nodedef == normal_vector3_id ? "Normal" : "Position");
      }
      const string *space = ctx.find(source.string_inputs, "space");
      if ((source.nodedef == viewdirection_vector3_id ||
           source.nodedef == tangent_vector3_id) &&
          space != nullptr && *space == "object")
      {
        return lowered->output("Vector");
      }
      if (source.nodedef == viewdirection_vector3_id) {
        /* -Incoming (VectorMath scale -1). */
        return lowered->output("Vector");
      }
      if (source.nodedef == tangent_vector3_id) {
        /* Normalized direction-transformed MikkTSpace tangent; the internal
         * bitangent basis keeps the native TangentNode. */
        if (space == nullptr) {
          return nullptr;
        }
        return *space == tangent_cycles_normal_basis_space ? lowered->output("Tangent") :
                                                             lowered->output("Vector");
      }
      if (source.nodedef == usdprimvarreader_vector3_id) {
        return lowered->output("Vector");
      }
      if (source.nodedef == texcoord_vector3_id) {
        return lowered->output("UV");
      }
      return nullptr;
    }
    case Type::Color4:
      if (source.nodedef == geompropvalue_color4_id) {
        return lowered->output("Color");
      }
      return nullptr;
    case Type::Vector4:
      if (source.nodedef == geompropvalue_vector4_id ||
          source.nodedef == usd_primvar_reader_vector4_id)
      {
        return lowered->output("Vector");
      }
      return nullptr;
    case Type::Boolean:
      if (source.nodedef == geompropvalue_boolean_id ||
          source.nodedef == usd_primvar_reader_boolean_id)
      {
        if (source.links.contains("fallback")) {
          ShaderNode *const *fallback_result = ctx.find(ctx.lowered_nodes,
                                                        link.source_node + ".fallback_result");
          return fallback_result == nullptr ? nullptr : (*fallback_result)->output("Value");
        }
        return lowered->output("Fac");
      }
      return nullptr;
    case Type::Integer:
      if (source.nodedef == geompropvalue_integer_id ||
          source.nodedef == usd_primvar_reader_integer_id)
      {
        if (is_integer_word_leaf(source)) {
          ShaderNode *const *as_float = ctx.find(ctx.lowered_nodes,
                                                 link.source_node + ".float");
          return as_float == nullptr ? nullptr : (*as_float)->output("Value");
        }
        return lowered->output("Fac");
      }
      return nullptr;
    default:
      return nullptr;
  }
}

/* Replaces this family's terms in graph.cpp's lowered_color4_alpha_output()
 * chain: a linked-'default' ND_geompropvalue_color4's alpha is the
 * ".fallback_result_w" companion of its fallback-select network; the plain
 * reader's "Alpha" output is a genuine per-element read of the same named
 * attribute as "Color" (see the AttributeNode lowering above). */
ShaderOutput *lowered_geometric_color4_alpha(const Link &link,
                                             const Node &source,
                                             const ResolveContext &ctx)
{
  if (is_linked_attribute_fallback(source)) {
    ShaderNode *const *result_w = ctx.find(ctx.lowered_nodes,
                                           link.source_node + ".fallback_result_w");
    return result_w == nullptr ? nullptr : (*result_w)->output("Value");
  }
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  return lowered == nullptr ? nullptr : (*lowered)->output("Alpha");
}

/* Replaces this family's terms in graph.cpp's lowered_vector4_w_output()
 * chain, the mirror of the alpha hook: the linked-fallback
 * ".fallback_result_w" select, else the AttributeNode's real "Alpha" (the
 * fourth component read of the named attribute). */
ShaderOutput *lowered_geometric_vector4_w(const Link &link,
                                          const Node &source,
                                          const ResolveContext &ctx)
{
  if (is_linked_attribute_fallback(source)) {
    ShaderNode *const *result_w = ctx.find(ctx.lowered_nodes,
                                           link.source_node + ".fallback_result_w");
    return result_w == nullptr ? nullptr : (*result_w)->output("Value");
  }
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  return lowered == nullptr ? nullptr : (*lowered)->output("Alpha");
}

}  // namespace

void register_geometric_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_geometric,
                           lower_create_geometric,
                           lower_connect_geometric,
                           resolve_geometric_output};
  /* The seventeen ids without a four-component sidecar. */
  for (const char *id : {geompropvalue_float_id,
                         geompropvalue_color3_id,
                         geompropvalue_vector2_id,
                         geompropvalue_boolean_id,
                         geompropvalue_integer_id,
                         geompropvalue_vector3_id,
                         normal_vector3_id,
                         position_vector3_id,
                         tangent_vector3_id,
                         texcoord_vector2_id,
                         texcoord_vector3_id,
                         viewdirection_vector3_id,
                         usdprimvarreader_float_id,
                         usdprimvarreader_vector2_id,
                         usdprimvarreader_vector3_id,
                         usd_primvar_reader_boolean_id,
                         usd_primvar_reader_integer_id})
  {
    registry.add(id, handlers);
  }
  /* The color4 reader owns its alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_geometric_color4_alpha;
  registry.add(geompropvalue_color4_id, handlers);
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_color4_alpha = nullptr;
  /* The two vector4 readers own their W sidecar. */
  handlers.lowered_vector4_w = lowered_geometric_vector4_w;
  for (const char *id : {geompropvalue_vector4_id, usd_primvar_reader_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
