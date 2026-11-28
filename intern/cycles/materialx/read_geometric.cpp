/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX geometric/primvar readers (see lower_geometric.cpp for the
 * family's lowering): the stdlib geometric nodegroup's typed geompropvalue
 * attribute readers, the position/normal/tangent/bitangent/texcoord/geomcolor
 * geometry sources, the nprlib viewdirection source, and the
 * usd_preview_surface.mtlx UsdPrimvarReader family.
 *
 * ND_bump_vector3 is also a geometric-nodegroup id, but its reader is
 * read_default_basis_bump_output(), a shared service of the surface-terminal
 * readers that needs the vector3 chain's own input/manifest-selection locals;
 * its chain branch stays in usdshade_reader.cpp, unregistered, and keeps
 * dispatching exactly as before. */
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";
constexpr const char *geompropvalue_color3_id = "ND_geompropvalue_color3";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *geompropvalue_vector3_id = "ND_geompropvalue_vector3";
constexpr const char *geompropvalue_boolean_id = "ND_geompropvalue_boolean";
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *geompropvalue_vector4_id = "ND_geompropvalue_vector4";
constexpr const char *geompropvalue_color4_id = "ND_geompropvalue_color4";
constexpr const char *geomcolor_float_id = "ND_geomcolor_float";
constexpr const char *geomcolor_color3_id = "ND_geomcolor_color3";
constexpr const char *geomcolor_color4_id = "ND_geomcolor_color4";
constexpr const char *normal_vector3_id = "ND_normal_vector3";
constexpr const char *position_vector3_id = "ND_position_vector3";
constexpr const char *tangent_vector3_id = "ND_tangent_vector3";
constexpr const char *bitangent_vector3_id = "ND_bitangent_vector3";
constexpr const char *texcoord_vector2_id = "ND_texcoord_vector2";
constexpr const char *texcoord_vector3_id = "ND_texcoord_vector3";
constexpr const char *viewdirection_vector3_id = "ND_viewdirection_vector3";
constexpr const char *usdprimvarreader_float_id = "ND_UsdPrimvarReader_float";
constexpr const char *usdprimvarreader_vector2_id = "ND_UsdPrimvarReader_vector2";
constexpr const char *usdprimvarreader_vector3_id = "ND_UsdPrimvarReader_vector3";
constexpr const char *usd_primvar_reader_boolean_id = "ND_UsdPrimvarReader_boolean";
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";
constexpr const char *usd_primvar_reader_vector4_id = "ND_UsdPrimvarReader_vector4";
/* Family-local copies of ids the moved bodies reference on nodes they
 * create or authenticate; usdshade_reader.cpp keeps its own. */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_boolean_id = "ND_constant_boolean";
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *constant_vector3_id = "ND_constant_vector3";
constexpr const char *normalize_vector3_id = "ND_normalize_vector3";
constexpr const char *crossproduct_vector3_id = "ND_crossproduct_vector3";
constexpr const char *transformvector_vector3_id = "ND_transformvector_vector3";

/**
 * ND_geomcolor_* (stdlib_defs.mtlx) have no 'geomprop' input -- only a
 * uniform integer "index" (default 0). Cycles' AttributeNode lowering
 * (reused via ND_geompropvalue_{float,color3,color4}, see graph.cpp) needs a
 * named geomprop, so this maps "index" to the geomprop name Blender's USD
 * importer assigns vertex-color primvars: "displayColor" is the primary
 * color set (index 0); additional sets are disambiguated by appending the
 * index, matching how e.g. "displayColor1" would name a second set.
 */
string geomcolor_attribute_name(const int index)
{
  return index == 0 ? string("displayColor") : string("displayColor") + std::to_string(index);
}

bool read_literal_fallback_input(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const char *input_name,
                                 const Type type,
                                 Node *node,
                                 string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  /* A dangling authored connection must not become a literal or NodeDef
   * default merely because HasConnectedSource() cannot resolve its target. */
  if (core_composed_connection_count(input.GetAttr()) != 0) {
    core_set_error(error_message, nodedef + " requires a literal '" + input_name + "' fallback");
    return false;
  }
  /* The three USD primvar readers declare zero-valued fallback defaults in
   * usd_preview_surface.mtlx. A typed but unassigned USD input has that same
   * semantic value as a fully omitted input. Validate its type first. */
  if (!input.GetAttr().HasAuthoredValueOpinion() &&
      (nodedef == usdprimvarreader_float_id || nodedef == usdprimvarreader_vector2_id ||
       nodedef == usdprimvarreader_vector3_id))
  {
    const bool type_matches = type == Type::Float ?
                                  input.GetTypeName() == pxr::SdfValueTypeNames->Float :
                              type == Type::Vector2 ?
                                  input.GetTypeName() == pxr::SdfValueTypeNames->Float2 :
                              type == Type::Vector3 ?
                                  core_is_usd_vector3_type(input.GetTypeName()) :
                                  false;
    if (!type_matches) {
      core_set_error(error_message,
                     nodedef + " requires correctly typed fallback '" + input_name + "'");
      return false;
    }
    return true;
  }
  switch (type) {
    case Type::Float: {
      float value = 0.0f;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || !input.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires finite float fallback '" + input_name + "'");
        return false;
      }
      node->fallback_inputs["out"] = value;
      return true;
    }
    case Type::Vector2: {
      pxr::GfVec2f value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || !input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]))
      {
        core_set_error(error_message,
                       nodedef + " requires finite vector2 fallback '" + input_name + "'");
        return false;
      }
      node->fallback_vector2_inputs["out"] = make_float2(value[0], value[1]);
      return true;
    }
    case Type::Vector3: {
      pxr::GfVec3f value;
      if (!core_is_usd_vector3_type(input.GetTypeName()) || !input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires finite vector3 fallback '" + input_name + "'");
        return false;
      }
      node->fallback_vector3_inputs["out"] = make_float3(value[0], value[1], value[2]);
      return true;
    }
    case Type::Color3: {
      pxr::GfVec3f value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f || !input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires finite color3 fallback '" + input_name + "'");
        return false;
      }
      node->fallback_color3_inputs["out"] = make_float3(value[0], value[1], value[2]);
      return true;
    }
    case Type::Color4: {
      pxr::GfVec4f value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f || !input.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires finite color4 fallback '" + input_name + "'");
        return false;
      }
      node->fallback_float4_inputs["out"] = make_float4(value[0], value[1], value[2], value[3]);
      return true;
    }
    case Type::Vector4: {
      pxr::GfVec4f value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float4 || !input.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires finite vector4 fallback '" + input_name + "'");
        return false;
      }
      node->fallback_vector4_inputs["out"] = make_float4(value[0], value[1], value[2], value[3]);
      return true;
    }
    case Type::Boolean: {
      bool value = false;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Bool || !input.Get(&value)) {
        core_set_error(error_message,
                       nodedef + " requires boolean fallback '" + input_name + "'");
        return false;
      }
      node->fallback_int_inputs["out"] = value ? 1 : 0;
      return true;
    }
    case Type::Integer: {
      int value = 0;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Int || !input.Get(&value)) {
        core_set_error(error_message,
                       nodedef + " requires integer fallback '" + input_name + "'");
        return false;
      }
      node->fallback_int_inputs["out"] = value;
      return true;
    }
    default:
      return true;
  }
}

/* An attribute-reader name that names no primvar -- unvalued (the NodeDef
 * default "") or an authored literal "". The reader's result is its
 * fallback. */
bool attribute_reader_name_is_empty(const pxr::UsdShadeInput &name_input)
{
  if (!name_input.GetAttr().HasAuthoredValueOpinion()) {
    return true;
  }
  string name;
  return name_input.Get(&name) && name.empty();
}

bool read_attribute_reader_name_input(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const char *canonical_name,
                                      string *value,
                                      string *error_message)
{
  pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(canonical_name));
  const char *input_name = canonical_name;
  if (!input) {
    input = source.GetInput(pxr::TfToken("attribute"));
    input_name = "attribute";
  }
  return core_read_string_value_input(input, nodedef, input_name, true, value, error_message);
}

bool read_four_component_attribute_fallback_input(const pxr::UsdShadeShader &source,
                                                  const string &nodedef,
                                                  const char *canonical_name,
                                                  const Type type,
                                                  Node *node,
                                                  string *error_message)
{
  const pxr::UsdShadeInput canonical = source.GetInput(pxr::TfToken(canonical_name));
  const pxr::SdfValueTypeName expected_type = type == Type::Color4 ?
                                                  pxr::SdfValueTypeNames->Color4f :
                                                  pxr::SdfValueTypeNames->Float4;
  if (canonical && canonical.GetTypeName() == expected_type) {
    return read_literal_fallback_input(source, nodedef, canonical_name, type, node, error_message);
  }

  const pxr::UsdShadeInput fallback = source.GetInput(pxr::TfToken("fallback"));
  if (!fallback) {
    if (!canonical) {
      /* No default authored under either spelling: the result for an absent
       * primvar is the NodeDef default, (0, 0, 0, 0) for ND_geompropvalue_color4
       * and ND_geompropvalue_vector4 (stdlib_defs.mtlx 1.39.4) and for
       * ND_UsdPrimvarReader_vector4 (usd_preview_surface.mtlx). Without an
       * explicit fallback the AttributeNode reads Cycles' missing-attribute
       * sentinel, whose "Alpha" (the fourth component) is 1
       * (kernel/svm/attribute.h svm_node_attr_surface_eval,
       * NODE_ATTR_OUTPUT_FLOAT_ALPHA). A present primvar is unaffected: the
       * fallback applies only when the attribute is not found. */
      if (type == Type::Color4) {
        node->fallback_float4_inputs["out"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      else {
        node->fallback_vector4_inputs["out"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    return true;
  }
  if (fallback.HasConnectedSource()) {
    core_set_error(error_message, nodedef + " requires a literal 'fallback' fallback");
    return false;
  }

  float value = 0.0f;
  if (fallback.GetTypeName() != pxr::SdfValueTypeNames->Float || !fallback.Get(&value) ||
      !std::isfinite(value))
  {
    return read_literal_fallback_input(source, nodedef, "fallback", type, node, error_message);
  }

  if (type == Type::Color4) {
    node->fallback_float4_inputs["out"] = make_float4(value);
  }
  else {
    node->fallback_vector4_inputs["out"] = make_float4(value);
  }
  return true;
}

bool read_connected_attribute_fallback(const pxr::UsdShadeShader &source,
                                       const string &nodedef,
                                       const char *canonical_name,
                                       const Type type,
                                       Graph *graph,
                                       Node *node,
                                       int depth,
                                       bool *handled,
                                       string *error_message)
{
  *handled = false;
  pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(canonical_name));
  if (!input && (type == Type::Color4 || type == Type::Vector4)) {
    input = source.GetInput(pxr::TfToken("fallback"));
  }
  if (!input || !input.HasConnectedSource()) {
    return true;
  }
  const pxr::SdfValueTypeName expected = type == Type::Float   ? pxr::SdfValueTypeNames->Float :
                                         type == Type::Vector2 ? pxr::SdfValueTypeNames->Float2 :
                                         type == Type::Color3  ? pxr::SdfValueTypeNames->Color3f :
                                         type == Type::Color4  ? pxr::SdfValueTypeNames->Color4f :
                                                                 pxr::SdfValueTypeNames->Float4;
  if (type == Type::Vector3 ? !core_is_usd_vector3_type(input.GetTypeName()) :
                              input.GetTypeName() != expected)
  {
    core_set_error(error_message, nodedef + " requires a correctly typed connected fallback");
    return false;
  }
  std::unordered_set<string> active_shaders;
  std::unordered_map<string, string> emitted_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  Link link;
  bool valid = false;
  switch (type) {
    case Type::Float:
      valid = core_read_float_output(input,
                                     graph,
                                     &link,
                                     &active_shaders,
                                     &emitted_shaders,
                                     &emitted_color4_shaders,
                                     depth + 1,
                                     error_message);
      break;
    case Type::Vector2:
      valid = core_read_vector2_output(
          input, graph, &link, &active_shaders, depth + 1, error_message);
      break;
    case Type::Vector3:
      valid = core_read_vector3_output(
          input, graph, &link, &active_shaders, depth + 1, error_message);
      break;
    case Type::Color3:
      valid = core_read_color_output(
          input, graph, &link, &active_shaders, &emitted_color4_shaders, depth + 1, error_message);
      break;
    case Type::Color4:
      valid = core_read_color4_output(
          input, graph, &link, &active_shaders, &emitted_shaders, depth + 1, error_message);
      break;
    case Type::Vector4:
      valid = core_read_vector4_output(
          input, graph, &link, &active_shaders, &emitted_shaders, depth + 1, error_message);
      break;
    default:
      core_set_error(error_message, nodedef + " has no connected fallback form");
      return false;
  }
  if (!valid || link.type != type) {
    if (valid) {
      core_set_error(error_message, nodedef + " connected fallback has wrong output type");
    }
    return false;
  }
  node->links["fallback"] = link;
  *handled = true;
  return true;
}

bool read_geometric_space_input(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                string *space,
                                string *error_message)
{
  const pxr::UsdShadeInput space_input = shader.GetInput(pxr::TfToken("space"));
  if (!space_input) {
    return true;
  }
  string value;
  if (space_input.GetTypeName() != pxr::SdfValueTypeNames->String ||
      !core_read_string_value_input(space_input, nodedef, "space", false, &value, error_message))
  {
    core_set_error(error_message, nodedef + " requires a literal string 'space' input");
    return false;
  }
  if (!value.empty()) {
    *space = value;
  }
  return true;
}

bool read_geomcolor_index(const pxr::UsdShadeInput &index_input,
                          const string &nodedef,
                          int *index,
                          string *error_message)
{
  *index = 0;
  if (!index_input) {
    return true;
  }
  if (index_input.HasConnectedSource() ||
      core_composed_connection_count(index_input.GetAttr()) != 0)
  {
    if (index_input.GetAttr().GetNumTimeSamples() != 0 ||
        !core_read_integer_b_constant_arm(index_input, nodedef, "index", index, error_message) ||
        *index < 0)
    {
      core_set_error(error_message,
                     nodedef + " linked index requires exact uniform non-negative ConstantInteger");
      return false;
    }
    return true;
  }
  if (index_input.GetTypeName() != pxr::SdfValueTypeNames->Int || !index_input.Get(index) ||
      *index < 0)
  {
    core_set_error(error_message, nodedef + " 'index' must be a literal non-negative integer");
    return false;
  }
  return true;
}

/* Replaces the family's read_vector4_output() branch: the four-component
 * attribute readers. */
bool read_vector4_geometric_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const char *input_name = nodedef == geompropvalue_vector4_id ? "geomprop" : "varname";
  const char *fallback_name = nodedef == geompropvalue_vector4_id ? "default" : "fallback";
  string value;
  Node attribute;
  bool linked_fallback = false;
  if (!read_attribute_reader_name_input(
          source_shader, nodedef, input_name, &value, error_message) ||
      !source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4 ||
      !read_connected_attribute_fallback(source_shader,
                                         nodedef,
                                         fallback_name,
                                         Type::Vector4,
                                         graph,
                                         &attribute,
                                         ctx.depth,
                                         &linked_fallback,
                                         error_message) ||
      (!linked_fallback &&
       !read_four_component_attribute_fallback_input(
           source_shader, nodedef, fallback_name, Type::Vector4, &attribute, error_message)))
  {
    return false;
  }
  attribute.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  attribute.nodedef = nodedef;
  attribute.string_inputs[input_name] = value;
  attribute.outputs["out"] = Type::Vector4;
  *result = {attribute.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, attribute.name);
  graph->nodes.push_back(std::move(attribute));
  return true;
}

/* Replaces the family's read_boolean_output() branch: the Boolean attribute
 * readers, with their linked-fallback and empty-name constant forms. */
bool read_boolean_geometric_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const char *input_name = nodedef == geompropvalue_boolean_id ? "geomprop" : "varname";
  const char *fallback_name = nodedef == geompropvalue_boolean_id ? "default" : "fallback";
  /* A connected fallback/default (e.g. ND_constant_boolean,
   * or a varying ND_geompropvalue_boolean) is read as a Boolean link; graph.cpp
   * selects it per shading point where the primvar is absent. An unvalued or
   * empty name (the NodeDef default "") names no primvar, so the result is
   * the fallback itself. */
  const pxr::UsdShadeInput fallback_input = source_shader.GetInput(pxr::TfToken(fallback_name));
  const bool linked_fallback = fallback_input &&
                               fallback_input.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
                               core_composed_connection_count(fallback_input.GetAttr()) == 1 &&
                               fallback_input.HasConnectedSource();
  Link fallback_link;
  if (linked_fallback && !core_read_boolean_output(fallback_input,
                                                   graph,
                                                   &fallback_link,
                                                   ctx.active_shaders,
                                                   ctx.emitted_shaders,
                                                   ctx.depth + 1,
                                                   error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput name_input = source_shader.GetInput(pxr::TfToken(input_name));
  if (name_input && name_input.GetTypeName() == pxr::SdfValueTypeNames->String &&
      core_composed_connection_count(name_input.GetAttr()) == 0 &&
      name_input.GetAttr().GetNumTimeSamples() == 0 &&
      attribute_reader_name_is_empty(name_input) &&
      source_shader.GetOutput(pxr::TfToken("out")) &&
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() == pxr::SdfValueTypeNames->Bool)
  {
    if (linked_fallback) {
      *result = fallback_link;
      ctx.emitted_shaders->emplace(shader_path, fallback_link.source_node);
      return true;
    }
    Node fallback_only;
    if (!read_literal_fallback_input(
            source_shader, nodedef, fallback_name, Type::Boolean, &fallback_only, error_message))
    {
      return false;
    }
    Node constant;
    constant.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    constant.nodedef = constant_boolean_id;
    const auto fallback_value = fallback_only.fallback_int_inputs.find("out");
    constant.int_inputs["value"] = fallback_value != fallback_only.fallback_int_inputs.end() ?
                                       fallback_value->second :
                                       0;
    constant.outputs["out"] = Type::Boolean;
    *result = {constant.name, "out", Type::Boolean};
    ctx.emitted_shaders->emplace(shader_path, constant.name);
    graph->nodes.push_back(std::move(constant));
    return true;
  }
  string value;
  Node attribute;
  if (linked_fallback) {
    attribute.links["fallback"] = fallback_link;
  }
  if (!core_read_string_value_input(source_shader.GetInput(pxr::TfToken(input_name)),
                                    nodedef,
                                    input_name,
                                    true,
                                    &value,
                                    error_message) ||
      !source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Bool ||
      (!linked_fallback &&
       !read_literal_fallback_input(
           source_shader, nodedef, fallback_name, Type::Boolean, &attribute, error_message)))
  {
    return false;
  }
  attribute.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  attribute.nodedef = nodedef;
  attribute.string_inputs[input_name] = value;
  attribute.outputs["out"] = Type::Boolean;
  *result = {attribute.name, "out", Type::Boolean};
  ctx.emitted_shaders->emplace(shader_path, attribute.name);
  graph->nodes.push_back(std::move(attribute));
  return true;
}

/* Replaces the family's read_integer_output() branch: the Integer attribute
 * readers, with the empty-name constant form and the attested private Int32
 * word-leaf descriptor. */
bool read_integer_geometric_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const char *input_name = nodedef == geompropvalue_integer_id ? "geomprop" : "varname";
  const char *fallback_name = nodedef == geompropvalue_integer_id ? "default" : "fallback";
  const pxr::UsdShadeInput name_input = source_shader.GetInput(pxr::TfToken(input_name));
  if (name_input && name_input.GetTypeName() == pxr::SdfValueTypeNames->String &&
      core_composed_connection_count(name_input.GetAttr()) == 0 &&
      name_input.GetAttr().GetNumTimeSamples() == 0 &&
      attribute_reader_name_is_empty(name_input) &&
      source_shader.GetOutput(pxr::TfToken("out")) &&
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() == pxr::SdfValueTypeNames->Int)
  {
    /* No primvar is named, so the result is the literal fallback (as the
     * Boolean reader). */
    Node fallback_only;
    if (!read_literal_fallback_input(
            source_shader, nodedef, fallback_name, Type::Integer, &fallback_only, error_message))
    {
      return false;
    }
    Node constant;
    constant.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    constant.nodedef = constant_integer_id;
    const auto fallback_value = fallback_only.fallback_int_inputs.find("out");
    constant.int_inputs["value"] = fallback_value != fallback_only.fallback_int_inputs.end() ?
                                       fallback_value->second :
                                       0;
    constant.outputs["out"] = Type::Integer;
    *result = {constant.name, "out", Type::Integer};
    ctx.emitted_shaders->emplace(shader_path, constant.name);
    graph->nodes.push_back(std::move(constant));
    return true;
  }
  string value;
  Node attribute;
  if (!core_read_string_value_input(source_shader.GetInput(pxr::TfToken(input_name)),
                                    nodedef,
                                    input_name,
                                    true,
                                    &value,
                                    error_message) ||
      !source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Int ||
      !read_literal_fallback_input(
          source_shader, nodedef, fallback_name, Type::Integer, &attribute, error_message))
  {
    return false;
  }
  attribute.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  attribute.nodedef = nodedef;
  attribute.string_inputs[input_name] = value;
  if (source_shader.GetInput(pxr::TfToken("mx_private_words_out"))) {
    /* An ND_add_integer leaf the add-on's private Int32 projection attests
     * (native_cycles_i21_projection _integer_add_plan) is read from its exact
     * 16-bit word attribute. The projection creates no word attribute where
     * the source is absent, which reads (0, 0), so only the NodeDef default 0
     * is exact there. */
    for (const char *key : {"mx_private_words_out",
                            "mx_public_geomprop_out",
                            "mx_public_graph_sha256",
                            "mx_projection_descriptor_sha256"})
    {
      const pxr::UsdShadeInput field = source_shader.GetInput(pxr::TfToken(key));
      string text;
      if (!field || field.GetTypeName() != pxr::SdfValueTypeNames->String ||
          field.GetAttr().GetNumTimeSamples() != 0 || field.HasConnectedSource() ||
          core_composed_connection_count(field.GetAttr()) != 0 || !field.Get(&text) ||
          text.empty())
      {
        core_set_error(error_message,
                       nodedef + " has an invalid private Int32 word leaf descriptor");
        return false;
      }
      attribute.string_inputs[key] = text;
    }
    const auto declared = attribute.string_inputs.find("mx_public_geomprop_out");
    const auto alias = attribute.string_inputs.find("mx_private_words_out");
    if (declared == attribute.string_inputs.end() || declared->second != value ||
        alias == attribute.string_inputs.end() ||
        alias->second.rfind("__mx_private_i32_words_", 0) != 0)
    {
      core_set_error(error_message, nodedef + " private Int32 word leaf owner/name mismatch");
      return false;
    }
    const auto leaf_fallback = attribute.fallback_int_inputs.find("out");
    if (leaf_fallback != attribute.fallback_int_inputs.end() && leaf_fallback->second != 0) {
      core_set_error(error_message, nodedef + " private Int32 word leaf requires default 0");
      return false;
    }
    attribute.fallback_int_inputs.erase("out");
  }
  attribute.outputs["out"] = Type::Integer;
  *result = {attribute.name, "out", Type::Integer};
  ctx.emitted_shaders->emplace(shader_path, attribute.name);
  graph->nodes.push_back(std::move(attribute));
  return true;
}

/* Replaces the family's read_color4_output() branches: the color4 attribute
 * reader and the geomcolor index-to-displayColor mapping onto it. */
bool read_color4_geompropvalue_shader(const pxr::UsdShadeShader &source_shader,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  string value;
  Node color;
  bool linked_fallback = false;
  if (!read_attribute_reader_name_input(
          source_shader, nodedef, "geomprop", &value, error_message) ||
      !read_connected_attribute_fallback(source_shader,
                                         nodedef,
                                         "default",
                                         Type::Color4,
                                         graph,
                                         &color,
                                         ctx.depth,
                                         &linked_fallback,
                                         error_message) ||
      (!linked_fallback &&
       !read_four_component_attribute_fallback_input(
           source_shader, nodedef, "default", Type::Color4, &color, error_message)))
  {
    return false;
  }

  color.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  color.nodedef = geompropvalue_color4_id;
  color.string_inputs["geomprop"] = value;
  color.outputs["out"] = Type::Color4;
  *result = {color.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, color.name);
  graph->nodes.push_back(std::move(color));
  return true;
}

bool read_color4_geomcolor_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  int index = 0;
  if (!read_geomcolor_index(
          source_shader.GetInput(pxr::TfToken("index")), nodedef, &index, error_message))
  {
    return false;
  }

  Node color;
  color.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  /* Reuses the ND_geompropvalue_color4 Cycles lowering -- see
   * geomcolor_color3 below for the same index-to-geomprop-name mapping.
   * graph.cpp lowers this to one AttributeNode whose "Color" and "Alpha"
   * outputs are both real reads of the named attribute.
   *
   * Absent color set: stdlib_defs.mtlx (1.39.4) declares ND_geomcolor_color4
   * output "out" default="0.0, 0.0, 0.0, 0.0". Without an explicit
   * fallback the AttributeNode reads Cycles' missing-attribute sentinel,
   * whose "Alpha" is 1 (kernel/svm/attribute.h svm_node_attr_surface_eval,
   * NODE_ATTR_OUTPUT_FLOAT_ALPHA), so record the nodedef default as the
   * ND_geompropvalue_color4 'default' -- the same fallback_float4_inputs
   * path an authored geompropvalue default takes. A present set still
   * passes its full RGBA through (the fallback applies only when the
   * attribute is not found). */
  color.nodedef = geompropvalue_color4_id;
  color.string_inputs["geomprop"] = geomcolor_attribute_name(index);
  color.fallback_float4_inputs["out"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  color.outputs["out"] = Type::Color4;
  *result = {color.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, color.name);
  graph->nodes.push_back(std::move(color));
  return true;
}

/* Replaces the family's read_color_output() branches. The color3 chain does
 * not record into any emitted map at these branches (measured at the
 * split base), so neither do these handlers. */
bool read_color3_geompropvalue_shader(const pxr::UsdShadeShader &source_shader,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  string value;
  Node color;
  bool linked_fallback = false;
  if (!core_read_string_value_input(source_shader.GetInput(pxr::TfToken("geomprop")),
                                    nodedef,
                                    "geomprop",
                                    true,
                                    &value,
                                    error_message) ||
      !read_connected_attribute_fallback(source_shader,
                                         nodedef,
                                         "default",
                                         Type::Color3,
                                         graph,
                                         &color,
                                         ctx.depth,
                                         &linked_fallback,
                                         error_message) ||
      (!linked_fallback &&
       !read_literal_fallback_input(
           source_shader, nodedef, "default", Type::Color3, &color, error_message)))
  {
    return false;
  }

  color.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  color.nodedef = geompropvalue_color3_id;
  color.string_inputs["geomprop"] = value;
  color.outputs["out"] = Type::Color3;
  *result = {color.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(color));
  return true;
}

bool read_color3_geomcolor_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  int index = 0;
  if (!read_geomcolor_index(
          source_shader.GetInput(pxr::TfToken("index")), nodedef, &index, error_message))
  {
    return false;
  }

  Node color;
  color.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  /* Reuses the existing ND_geompropvalue_color3 Cycles lowering (see
   * graph.cpp's AttributeNode case) -- geomcolor's index is resolved to a
   * geomprop name here rather than adding a parallel lowering path for an
   * id-only shape difference. */
  color.nodedef = geompropvalue_color3_id;
  color.string_inputs["geomprop"] = geomcolor_attribute_name(index);
  color.outputs["out"] = Type::Color3;
  *result = {color.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(color));
  return true;
}

/* Replaces the family's read_vector2_output() branches: the vector2
 * attribute readers and the texcoord index-to-UV-set mapping. */
bool read_vector2_geometric_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (nodedef == geompropvalue_vector2_id) {
    string value;
    bool linked_fallback = false;
    if (!core_read_string_value_input(source.GetInput(pxr::TfToken("geomprop")),
                                      nodedef,
                                      "geomprop",
                                      true,
                                      &value,
                                      error_message) ||
        !read_connected_attribute_fallback(source,
                                           nodedef,
                                           "default",
                                           Type::Vector2,
                                           graph,
                                           &node,
                                           ctx.depth,
                                           &linked_fallback,
                                           error_message) ||
        (!linked_fallback && !read_literal_fallback_input(
                                 source, nodedef, "default", Type::Vector2, &node, error_message)))
    {
      return false;
    }
    node.string_inputs["geomprop"] = value;
  }
  else if (nodedef == texcoord_vector2_id) {
    int index = 0;
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (index_input) {
      if (index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
          index_input.HasConnectedSource() || !index_input.Get(&index) || index < 0)
      {
        core_set_error(error_message,
                       "ND_texcoord_vector2 'index' must be a literal non-negative integer");
        return false;
      }
    }
    /* Reuses the existing ND_geompropvalue_vector2 Cycles lowering (UVMapNode)
     * -- see the geomcolor_float case in the float reader below for the same
     * index-to-primvar-name reuse pattern. */
    node.nodedef = geompropvalue_vector2_id;
    node.string_inputs["geomprop"] = core_texcoord_attribute_name(index);
  }
  else {
    string value;
    bool linked_fallback = false;
    if (!core_read_string_value_input(source.GetInput(pxr::TfToken("varname")),
                                      nodedef,
                                      "varname",
                                      true,
                                      &value,
                                      error_message) ||
        !read_connected_attribute_fallback(source,
                                           nodedef,
                                           "fallback",
                                           Type::Vector2,
                                           graph,
                                           &node,
                                           ctx.depth,
                                           &linked_fallback,
                                           error_message) ||
        (!linked_fallback &&
         !read_literal_fallback_input(
             source, nodedef, "fallback", Type::Vector2, &node, error_message)))
    {
      return false;
    }
    node.string_inputs["varname"] = value;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the family's read_float_output() branches, which sit in the float
 * chain's recorded else-if section: on success the produced node is memoized
 * under the chain's emitted key exactly as the recorded section's shared
 * tail did (ReadContext float_* members). */
bool read_float_geometric_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (nodedef == geompropvalue_float_id) {
    string value;
    bool linked_fallback = false;
    bool projected_uniform = false;
    if (!core_read_projected_uniform_float_name(
            source, &value, &projected_uniform, error_message) ||
        (!projected_uniform &&
         !core_read_string_value_input(source.GetInput(pxr::TfToken("geomprop")),
                                       nodedef,
                                       "geomprop",
                                       false,
                                       &value,
                                       error_message)) ||
        !read_connected_attribute_fallback(source,
                                           nodedef,
                                           "default",
                                           Type::Float,
                                           graph,
                                           &node,
                                           ctx.depth,
                                           &linked_fallback,
                                           error_message) ||
        (!linked_fallback && !read_literal_fallback_input(
                                 source, nodedef, "default", Type::Float, &node, error_message)))
    {
      return false;
    }
    if (value.empty()) {
      /* SDK geomprop lookup with no name returns its typed default. */
      node.nodedef = constant_float_id;
      const auto fallback = node.fallback_inputs.find("out");
      node.inputs["value"] = fallback == node.fallback_inputs.end() ? 0.0f : fallback->second;
      node.fallback_inputs.clear();
    }
    else {
      node.string_inputs["geomprop"] = value;
    }
  }
  else if (nodedef == geomcolor_float_id) {
    int index = 0;
    if (!read_geomcolor_index(
            source.GetInput(pxr::TfToken("index")), nodedef, &index, error_message))
    {
      return false;
    }
    /* Reuses the existing ND_geompropvalue_float Cycles lowering -- see the
     * geomcolor_color3 reader above for the same index-to-geomprop-name
     * mapping. */
    node.nodedef = geompropvalue_float_id;
    node.string_inputs["geomprop"] = geomcolor_attribute_name(index);
  }
  else {
    string value;
    bool linked_fallback = false;
    if (!core_read_string_value_input(source.GetInput(pxr::TfToken("varname")),
                                      nodedef,
                                      "varname",
                                      true,
                                      &value,
                                      error_message) ||
        !read_connected_attribute_fallback(source,
                                           nodedef,
                                           "fallback",
                                           Type::Float,
                                           graph,
                                           &node,
                                           ctx.depth,
                                           &linked_fallback,
                                           error_message) ||
        (!linked_fallback && !read_literal_fallback_input(
                                 source, nodedef, "fallback", Type::Float, &node, error_message)))
    {
      return false;
    }
    node.string_inputs["varname"] = value;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  if (ctx.float_emitted_shaders && ctx.float_emitted_key) {
    ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  }
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the family's read_vector3_output() branches: the vector3
 * attribute reader, the geometry sources, and the bitangent expansion onto
 * already-native-lowered nodes. */
bool read_vector3_geometric_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (nodedef == geompropvalue_vector3_id) {
    const pxr::UsdShadeInput geomprop = source.GetInput(pxr::TfToken("geomprop"));
    string value;
    /* The name may be a uniform ND_constant_string link
     * (core_read_string_value_input, as the other attribute readers) and
     * 'default' may be linked (the linked attribute fallback); an empty name
     * names no primvar, so the result is the literal 'default'. */
    if (geomprop && geomprop.GetTypeName() == pxr::SdfValueTypeNames->String &&
        core_composed_connection_count(geomprop.GetAttr()) == 0 &&
        geomprop.GetAttr().GetNumTimeSamples() == 0 && attribute_reader_name_is_empty(geomprop))
    {
      Node fallback_only;
      const pxr::UsdShadeInput fallback = source.GetInput(pxr::TfToken("default"));
      if (!fallback || core_composed_connection_count(fallback.GetAttr()) != 0 ||
          !read_literal_fallback_input(
              source, nodedef, "default", Type::Vector3, &fallback_only, error_message) ||
          !fallback_only.fallback_vector3_inputs.contains("out"))
      {
        core_set_error(
            error_message,
            "ND_geompropvalue_vector3 with an empty geomprop requires a literal 'default'");
        return false;
      }
      node.nodedef = constant_vector3_id;
      const auto fallback_value = fallback_only.fallback_vector3_inputs.find("out");
      if (fallback_value == fallback_only.fallback_vector3_inputs.end()) {
        return false;
      }
      node.vector3_inputs["value"] = fallback_value->second;
    }
    else {
      bool linked_fallback = false;
      if (!geomprop || geomprop.GetTypeName() != pxr::SdfValueTypeNames->String ||
          !core_read_string_value_input(geomprop, nodedef, "geomprop", true, &value, error_message))
      {
        core_set_error(error_message, "ND_geompropvalue_vector3 requires a literal geomprop");
        return false;
      }
      if (!read_connected_attribute_fallback(source,
                                             nodedef,
                                             "default",
                                             Type::Vector3,
                                             graph,
                                             &node,
                                             ctx.depth,
                                             &linked_fallback,
                                             error_message) ||
          (!linked_fallback &&
           !read_literal_fallback_input(
               source, nodedef, "default", Type::Vector3, &node, error_message)))
      {
        return false;
      }
      if (linked_fallback) {
        node.string_inputs["geomprop"] = value;
      }
      else {
        if (value != "Nworld" &&
            node.fallback_vector3_inputs.find("out") == node.fallback_vector3_inputs.end())
        {
          core_set_error(error_message,
                         "ND_geompropvalue_vector3 requires literal geomprop 'Nworld' unless a "
                         "fallback is authored");
          return false;
        }
        node.string_inputs["geomprop"] = value;
      }
    }
  }
  else if (nodedef == normal_vector3_id || nodedef == position_vector3_id) {
    /* Geometric-source observation: space="world" is a bare GeometryNode;
     * space="object" and space="model" lower through TextureCoordinateNode's
     * object-space sockets in graph.cpp. */
    const pxr::UsdShadeInput space_input = source.GetInput(pxr::TfToken("space"));
    string space = "object";
    if (space_input) {
      if (space_input.GetTypeName() != pxr::SdfValueTypeNames->String ||
          space_input.HasConnectedSource() || !space_input.Get(&space))
      {
        core_set_error(error_message, nodedef + " requires a literal string 'space' input");
        return false;
      }
    }
    /* MaterialX 1.39 enumerates space as model/object/world. "model" is the
     * geometry's local space before local deformation, "object" the same local
     * space after deformation. Cycles shades the evaluated (deformed) mesh and
     * has no pre-deformation coordinate, and MaterialX's own hardware
     * generators emit the object-space position/normal for both, so "model" is
     * kept verbatim and lowered as object space (exact for undeformed meshes). */
    if (space != "world" && space != "object" && space != "model") {
      core_set_error(error_message,
                     nodedef + " space '" + space +
                         "' is not a MaterialX geometric space (model, object, world)");
      return false;
    }
    node.string_inputs["space"] = space;
  }
  else if (nodedef == usdprimvarreader_vector3_id) {
    string value;
    bool linked_fallback = false;
    if (!core_read_string_value_input(source.GetInput(pxr::TfToken("varname")),
                                      nodedef,
                                      "varname",
                                      true,
                                      &value,
                                      error_message) ||
        !read_connected_attribute_fallback(source,
                                           nodedef,
                                           "fallback",
                                           Type::Vector3,
                                           graph,
                                           &node,
                                           ctx.depth,
                                           &linked_fallback,
                                           error_message) ||
        (!linked_fallback &&
         !read_literal_fallback_input(
             source, nodedef, "fallback", Type::Vector3, &node, error_message)))
    {
      return false;
    }
    node.string_inputs["varname"] = value;
  }
  else if (nodedef == texcoord_vector3_id) {
    int index = 0;
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (index_input) {
      if (index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
          index_input.HasConnectedSource() || !index_input.Get(&index) || index < 0)
      {
        core_set_error(error_message,
                       "ND_texcoord_vector3 'index' must be a literal non-negative integer");
        return false;
      }
    }
    node.string_inputs["geomprop"] = core_texcoord_attribute_name(index);
  }
  else if (nodedef == viewdirection_vector3_id) {
    /* Geometric-source observation: genosl transform({{space}}, I). "world"
     * is GeometryNode Incoming; "object" is the same vector through a
     * world->object VectorTransform (vector type, no normalization), exactly
     * OSL's transform("object", I). The uniform space may come through
     * ND_constant_string. space="model" lowers as "object", the same
     * decision as ND_position/ND_normal: MaterialX's hardware generators
     * treat every non-world space identically (world-inverse transform), and
     * Cycles shades the evaluated mesh with no separate pre-deformation
     * space, so the result is exact for undeformed meshes. */
    string space = "world";
    if (!read_geometric_space_input(source, nodedef, &space, error_message)) {
      return false;
    }
    if (space == "model") {
      space = "object";
    }
    if (space != "world" && space != "object") {
      core_set_error(error_message,
                     nodedef + " space '" + space +
                         "' has no honest native Cycles equivalent in this pass "
                         "(only space=\"world\" and \"object\" are supported)");
      return false;
    }
    node.string_inputs["space"] = space;
  }
  else if (nodedef == tangent_vector3_id) {
    /* Uniform space/index may come through ND_constant_string /
     * ND_constant_integer. "object" lowers the world UV tangent through a
     * world->object vector transform (genosl transform({{space}}, T)). */
    string space = "object";
    if (!read_geometric_space_input(source, nodedef, &space, error_message)) {
      return false;
    }
    if (space == "model") {
      /* "model" lowers as "object" (see ND_viewdirection above). */
      space = "object";
    }
    if (space != "world" && space != "object") {
      core_set_error(error_message,
                     nodedef + " space '" + space +
                         "' has no honest native Cycles equivalent in this pass "
                         "(only space=\"world\" and \"object\" are supported)");
      return false;
    }
    int index = 0;
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (index_input &&
        !core_read_uniform_integer_selector(index_input, nodedef, "index", &index, error_message))
    {
      return false;
    }
    node.string_inputs["space"] = space;
    node.int_inputs["index"] = index;
  }
  else if (nodedef == bitangent_vector3_id) {
    /* B = normalize(cross(N, T)) * sign, the MikkTSpace bitangent. Cycles'
     * TangentNode exposes the UV-map tangent T but no bitangent; the
     * handedness is the per-corner MikkTSpace sign Cycles itself computes for
     * its normal-map node and exposes as the named attribute
     * "<uvmap>.tangent_sign" ("tangent_sign" for the default map), which an
     * AttributeNode reads (AttributeNode::add_named_attribute_request also
     * requests the UV map). This is the same basis Cycles' own normal map
     * uses and the MDL backend's state::texture_tangent_v; OSL's
     * normalize(dPdv) is the un-orthogonalized parametric direction and can
     * differ by the UV shear. space="object" (and "model", as for tangent)
     * transforms the world bitangent as a vector, like genosl
     * transform(space, B). Expanded onto existing native-lowered nodes. */
    string space = "object";
    if (!read_geometric_space_input(source, nodedef, &space, error_message)) {
      return false;
    }
    if (space == "model") {
      space = "object";
    }
    if (space != "world" && space != "object") {
      core_set_error(error_message,
                     nodedef + " space '" + space +
                         "' has no honest native Cycles equivalent in this pass "
                         "(only space=\"world\", \"object\" and \"model\" are supported)");
      return false;
    }
    int index = 0;
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (index_input &&
        !core_read_uniform_integer_selector(index_input, nodedef, "index", &index, error_message))
    {
      return false;
    }
    const auto helper = [&](const char *suffix, const char *helper_nodedef, const Type type) {
      Node helper_node;
      helper_node.name = core_unique_node_name(*graph, node.name + suffix, path + suffix);
      helper_node.nodedef = helper_nodedef;
      helper_node.outputs["out"] = type;
      return helper_node;
    };
    Node tangent = helper(".tangent", tangent_vector3_id, Type::Vector3);
    /* The internal Cycles normal-basis tangent (graph.cpp), not the
     * direction-transformed ND_tangent_vector3 world result. */
    tangent.string_inputs["space"] = "__cycles_normal_basis";
    tangent.int_inputs["index"] = index;
    Node normal = helper(".normal", normal_vector3_id, Type::Vector3);
    normal.string_inputs["space"] = "world";
    Node cross = helper(".cross", crossproduct_vector3_id, Type::Vector3);
    cross.links["in1"] = {normal.name, "out", Type::Vector3};
    cross.links["in2"] = {tangent.name, "out", Type::Vector3};
    Node unit = helper(".unit", normalize_vector3_id, Type::Vector3);
    unit.links["in"] = {cross.name, "out", Type::Vector3};
    Node sign = helper(".sign", geompropvalue_float_id, Type::Float);
    sign.string_inputs["geomprop"] = index == 0 ? string("tangent_sign") :
                                                  core_texcoord_attribute_name(index) +
                                                      ".tangent_sign";
    Node scaled = helper(".scaled", "ND_multiply_vector3FA", Type::Vector3);
    scaled.links["in1"] = {unit.name, "out", Type::Vector3};
    scaled.links["in2"] = {sign.name, "out", Type::Float};
    if (space == "world") {
      node.nodedef = "ND_multiply_vector3FA";
      node.links = scaled.links;
    }
    else {
      node.nodedef = transformvector_vector3_id;
      node.links["in"] = {scaled.name, "out", Type::Vector3};
      node.string_inputs["fromspace"] = "world";
      node.string_inputs["tospace"] = "object";
    }
    for (Node *created : {&tangent, &normal, &cross, &unit, &sign}) {
      graph->nodes.push_back(std::move(*created));
    }
    if (space != "world") {
      graph->nodes.push_back(std::move(scaled));
    }
  }
  else {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 24 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains). */
bool read_geometric(const pxr::UsdShadeShader &source,
                    const string &nodedef,
                    const string &shader_path,
                    const Type output_type,
                    const ReadContext &ctx,
                    Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (nodedef == geompropvalue_vector4_id || nodedef == usd_primvar_reader_vector4_id) {
        return read_vector4_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (nodedef == geompropvalue_color4_id) {
        return read_color4_geompropvalue_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == geomcolor_color4_id) {
        return read_color4_geomcolor_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == geompropvalue_color3_id) {
        return read_color3_geompropvalue_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == geomcolor_color3_id) {
        return read_color3_geomcolor_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == geompropvalue_vector2_id || nodedef == texcoord_vector2_id ||
          nodedef == usdprimvarreader_vector2_id)
      {
        return read_vector2_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == geompropvalue_float_id || nodedef == geomcolor_float_id ||
          nodedef == usdprimvarreader_float_id)
      {
        return read_float_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == geompropvalue_vector3_id || nodedef == normal_vector3_id ||
          nodedef == position_vector3_id || nodedef == usdprimvarreader_vector3_id ||
          nodedef == texcoord_vector3_id || nodedef == viewdirection_vector3_id ||
          nodedef == tangent_vector3_id || nodedef == bitangent_vector3_id)
      {
        return read_vector3_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Boolean:
      if (nodedef == geompropvalue_boolean_id || nodedef == usd_primvar_reader_boolean_id) {
        return read_boolean_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      if (nodedef == geompropvalue_integer_id || nodedef == usd_primvar_reader_integer_id) {
        return read_integer_geometric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Matrix33:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix33 node '" + nodedef +
                         "' is not a supported native Matrix33 lowerer (only "
                         "ND_constant_matrix33, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Matrix44:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix44 node '" + nodedef +
                         "' is not a supported native Matrix44 lowerer (only "
                         "ND_constant_matrix44, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    default:
      /* Only the ten typed chains dispatch through the reader registry;
       * any other output type is unreachable. */
      return false;
  }
}

}  // namespace

void register_geometric_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_geometric};
  for (const char *id : {geompropvalue_float_id,
                         geompropvalue_color3_id,
                         geompropvalue_vector2_id,
                         geompropvalue_vector3_id,
                         geompropvalue_boolean_id,
                         geompropvalue_integer_id,
                         geompropvalue_vector4_id,
                         geompropvalue_color4_id,
                         geomcolor_float_id,
                         geomcolor_color3_id,
                         geomcolor_color4_id,
                         normal_vector3_id,
                         position_vector3_id,
                         tangent_vector3_id,
                         bitangent_vector3_id,
                         texcoord_vector2_id,
                         texcoord_vector3_id,
                         viewdirection_vector3_id,
                         usdprimvarreader_float_id,
                         usdprimvarreader_vector2_id,
                         usdprimvarreader_vector3_id,
                         usd_primvar_reader_boolean_id,
                         usd_primvar_reader_integer_id,
                         usd_primvar_reader_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
