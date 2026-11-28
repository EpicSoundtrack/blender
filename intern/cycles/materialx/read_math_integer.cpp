/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <climits>
#include <cmath>
#include <cstdint>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX boolean/integer exact-domain readers: the logical boolean
 * operators, the boolean/integer constants and cross-converts, and the
 * exact-int32 integer math (the attested word-leaf readers of the private
 * Int32 transport live in read_geometric.cpp). */
constexpr const char *logical_and_id = "ND_logical_and";
constexpr const char *logical_or_id = "ND_logical_or";
constexpr const char *logical_xor_id = "ND_logical_xor";
constexpr const char *logical_not_id = "ND_logical_not";
constexpr const char *constant_boolean_id = "ND_constant_boolean";
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *convert_integer_boolean_id = "ND_convert_integer_boolean";
constexpr const char *convert_boolean_integer_id = "ND_convert_boolean_integer";
constexpr const char *add_integer_id = "ND_add_integer";
constexpr const char *subtract_integer_id = "ND_subtract_integer";
constexpr const char *floor_integer_id = "ND_floor_integer";
constexpr const char *ceil_integer_id = "ND_ceil_integer";
constexpr const char *round_integer_id = "ND_round_integer";
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";
constexpr const char *dot_integer_id = "ND_dot_integer";

/* Family-domain predicate copies (the usdshade_reader.cpp originals moved
 * with this family; read_conditionals.cpp keeps its own, as before). */
bool is_logical_boolean(const string &nodedef)
{
  return nodedef == logical_and_id || nodedef == logical_or_id || nodedef == logical_xor_id ||
         nodedef == logical_not_id;
}

bool logical_boolean_is_unary(const string &nodedef)
{
  return nodedef == logical_not_id;
}

bool integer_add_wrap(const int a, const int b, int *result)
{
  const uint32_t bits = uint32_t(a) + uint32_t(b);
  *result = int32_t(bits);
  return true;
}

/* Checked map read (nullptr when absent), the family files' replacement for
 * the raw throwing map lookup idiom. */
template<class Map>
const typename Map::mapped_type *map_find(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

bool read_logical_boolean_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  Node logical;
  logical.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  logical.nodedef = nodedef;
  const bool unary = logical_boolean_is_unary(nodedef);
  for (const char *name : {"in1", "in2"}) {
    if (unary) {
      break;
    }
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Bool) {
      core_set_error(ctx.error_message, nodedef + " requires boolean input '" + name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_boolean_output(operand,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      logical.links[name] = link;
    }
    else {
      bool value = false;
      if (!operand.Get(&value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean input '" + name + "'");
        return false;
      }
      logical.int_inputs[name] = value ? 1 : 0;
    }
  }
  if (unary) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Bool) {
      core_set_error(ctx.error_message, nodedef + " requires boolean input 'in'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_boolean_output(operand,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      logical.links["in"] = link;
    }
    else {
      bool value = false;
      if (!operand.Get(&value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean input 'in'");
        return false;
      }
      logical.int_inputs["in"] = value ? 1 : 0;
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Bool ||
      source_shader.GetInputs().size() != size_t(unary ? 1 : 2) ||
      source_shader.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message, nodedef + " requires exact boolean logical signature");
    return false;
  }
  logical.outputs["out"] = Type::Boolean;
  *result = {logical.name, "out", Type::Boolean};
  emitted_shaders->emplace(shader_path, logical.name);
  graph->nodes.push_back(std::move(logical));
  return true;
}

bool read_convert_integer_boolean_shader(const pxr::UsdShadeShader &source_shader,
                                         const string & /*nodedef*/,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
  bool sdk_default = false;
  if (!core_inspect_convert3_sdk_default(
          source_shader, convert_integer_boolean_id, &sdk_default, ctx.error_message))
  {
    return false;
  }
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = convert_integer_boolean_id;
  if (sdk_default) {
    convert.int_inputs["in"] = 0;
  }
  else if (operand.HasConnectedSource()) {
    Link value;
    std::unordered_set<string> active_integer_shaders;
    std::unordered_map<string, string> emitted_integer_shaders;
    if (!core_read_integer_output(operand,
                                  graph,
                                  &value,
                                  &active_integer_shaders,
                                  &emitted_integer_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    convert.links["in"] = value;
  }
  else if (!operand.Get(&convert.int_inputs["in"])) {
    core_set_error(ctx.error_message,
                   "ND_convert_integer_boolean requires literal or connected Int input 'in'");
    return false;
  }
  convert.outputs["out"] = Type::Boolean;
  *result = {convert.name, "out", Type::Boolean};
  emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_constant_boolean_shader(const pxr::UsdShadeShader &source_shader,
                                  const string & /*nodedef*/,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
  const size_t input_count = source_shader.GetInputs().size();
  const size_t output_count = source_shader.GetOutputs().size();
  bool literal = false;
  if ((value_input && (value_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                       value_input.HasConnectedSource() || !value_input.Get(&literal))) ||
      input_count != size_t(value_input ? 1 : 0) || output_count != 1 ||
      !source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Bool)
  {
    core_set_error(ctx.error_message, "ND_constant_boolean requires a literal 'value' input");
    return false;
  }
  Node constant;
  constant.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  constant.nodedef = constant_boolean_id;
  constant.int_inputs["value"] = literal ? 1 : 0;
  constant.outputs["out"] = Type::Boolean;
  *result = {constant.name, "out", Type::Boolean};
  emitted_shaders->emplace(shader_path, constant.name);
  graph->nodes.push_back(std::move(constant));
  return true;
}

bool read_integer_math_shader(const pxr::UsdShadeShader &source_shader,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  Node integer;
  integer.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  integer.nodedef = nodedef;
  const bool binary_int = nodedef == add_integer_id || nodedef == subtract_integer_id;
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Int ||
      (nodedef == add_integer_id ?
           source_shader.GetInputs().size() > 2 :
           source_shader.GetInputs().size() !=
               size_t(binary_int ? 2 : (source_shader.GetInput(pxr::TfToken("in")) ? 1 : 0))) ||
      source_shader.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message, nodedef + " requires exact integer math signature");
    return false;
  }
  if (nodedef == add_integer_id) {
    /* Absent or unvalued operands are the NodeDef default 0, a connected
     * operand folds a direct static ND_constant_integer or an all-literal
     * ND_add_integer, and the Int32 sum wraps (two's complement). Attested
     * private Int32 word leaves and varying adds stay linked. */
    for (const auto &port : source_shader.GetInputs()) {
      const string port_name = port.GetBaseName().GetString();
      if (port_name != "in1" && port_name != "in2") {
        core_set_error(ctx.error_message, nodedef + " has an unexpected input");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      integer.int_inputs[name] = 0;
      if (!operand) {
        continue;
      }
      if (operand.GetTypeName() != pxr::SdfValueTypeNames->Int ||
          operand.GetAttr().GetNumTimeSamples() != 0)
      {
        core_set_error(ctx.error_message, nodedef + " requires unsampled Int operands");
        return false;
      }
      if (operand.HasConnectedSource() ||
          core_composed_connection_count(operand.GetAttr()) != 0) {
        pxr::UsdShadeShader producer;
        pxr::TfToken producer_id;
        if (core_composed_connection_count(operand.GetAttr()) != 1 ||
            !core_connected_shader(operand, nullptr, &producer, ctx.error_message) ||
            !producer.GetShaderId(&producer_id))
        {
          return false;
        }
        if (producer_id.GetString() == constant_integer_id) {
          if (!core_read_integer_b_constant_arm(
                  operand, nodedef, name, &integer.int_inputs[name], ctx.error_message))
          {
            return false;
          }
          continue;
        }
        /* A varying operand is an attested private Int32 word leaf
         * (ND_geompropvalue_integer / ND_UsdPrimvarReader_integer carrying
         * "mx_private_words_out") or a varying ND_add_integer over them; it
         * stays linked and lowers to the exact word carry network. */
        const string producer_name = producer_id.GetString();
        Link link;
        if ((producer_name != add_integer_id && producer_name != geompropvalue_integer_id &&
             producer_name != usd_primvar_reader_integer_id &&
             producer_name != dot_integer_id) ||
            !core_read_integer_output(operand,
                                      graph,
                                      &link,
                                      ctx.active_shaders,
                                      emitted_shaders,
                                      ctx.depth + 1,
                                      ctx.error_message))
        {
          core_set_error(ctx.error_message,
                         nodedef + " connected '" + name +
                             "' must be a static ND_constant_integer, ND_add_integer or attested "
                             "private Int32 word reader");
          return false;
        }
        bool folded = false;
        bool linked = false;
        for (const Node &upstream : graph->nodes) {
          if (upstream.name != link.source_node) {
            continue;
          }
          if (upstream.nodedef == add_integer_id && upstream.links.empty()) {
            const int *in1 = map_find(upstream.int_inputs, "in1");
            const int *in2 = map_find(upstream.int_inputs, "in2");
            if (in1 == nullptr || in2 == nullptr) {
              core_set_error(ctx.error_message,
                             nodedef + " connected '" + name +
                                 "' resolves to an ND_add_integer without literal words");
              return false;
            }
            folded = integer_add_wrap(*in1, *in2, &integer.int_inputs[name]);
          }
          else if (upstream.nodedef == constant_integer_id && upstream.links.empty()) {
            const int *value = map_find(upstream.int_inputs, "value");
            integer.int_inputs[name] = value != nullptr ? *value : 0;
            folded = true;
          }
          else if (upstream.nodedef == add_integer_id ||
                   ((upstream.nodedef == geompropvalue_integer_id ||
                     upstream.nodedef == usd_primvar_reader_integer_id) &&
                    upstream.string_inputs.contains("mx_private_words_out")))
          {
            linked = true;
          }
          break;
        }
        if (linked) {
          integer.int_inputs.erase(name);
          integer.links[name] = link;
          continue;
        }
        if (!folded) {
          core_set_error(ctx.error_message,
                         nodedef + " connected '" + name +
                             "' is neither foldable nor an attested private Int32 word operand");
          return false;
        }
        continue;
      }
      int value = 0;
      if (!operand.Get(&value) && operand.GetAttr().HasAuthoredValueOpinion()) {
        core_set_error(ctx.error_message, nodedef + " has an invalid Integer literal");
        return false;
      }
      integer.int_inputs[name] = value;
    }
  }
  else if (binary_int) {
    for (const char *name : {"in1", "in2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Int ||
          operand.HasConnectedSource() || !operand.Get(&integer.int_inputs[name]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal integer input '" + name + "'");
        return false;
      }
    }
    const int *in1 = map_find(integer.int_inputs, "in1");
    const int *in2 = map_find(integer.int_inputs, "in2");
    const long long a = static_cast<long long>(in1 != nullptr ? *in1 : 0);
    const long long b = static_cast<long long>(in2 != nullptr ? *in2 : 0);
    const long long value = nodedef == add_integer_id ? a + b : a - b;
    if (value < INT_MIN || value > INT_MAX) {
      core_set_error(ctx.error_message, nodedef + " result is outside supported 32-bit range");
      return false;
    }
  }
  else {
    /* Only the three Float-to-Integer unary NodeDefs declare SDK in=0.
     * Do not broaden Add/SubtractInteger or substitute an authored value. */
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
    if (!operand) {
      integer.inputs["in"] = 0.0f;
    }
    else {
      const pxr::UsdAttribute attr = operand.GetAttr();
      pxr::SdfPathVector connections;
      pxr::VtValue authored;
      if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          attr.GetNumTimeSamples() != 0 ||
          (!attr.GetConnections(&connections) && attr.HasAuthoredConnections()) ||
          (!connections.empty() && (connections.size() != 1 || !operand.HasConnectedSource())) ||
          (attr.HasAuthoredValueOpinion() && !attr.Get(&authored)))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal, default, or connected Float 'in'");
        return false;
      }
      if (connections.empty() && !attr.HasAuthoredValueOpinion()) {
        integer.inputs["in"] = 0.0f;
      }
      else {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        std::unordered_map<string, string> emitted_color4_shaders;
        if (!core_read_float_operand(source_shader,
                                     nodedef,
                                     "in",
                                     graph,
                                     &integer,
                                     &active_float_shaders,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     ctx.depth + 1,
                                     ctx.error_message))
        {
          return false;
        }
      }
    }
    if (integer.links.empty()) {
      const float *in = map_find(integer.inputs, "in");
      const double value = double(in != nullptr ? *in : 0.0f);
      const double rounded = nodedef == floor_integer_id ? std::floor(value) :
                             nodedef == ceil_integer_id  ? std::ceil(value) :
                                                           std::round(value);
      if (!std::isfinite(value) || rounded < INT_MIN || rounded > INT_MAX) {
        core_set_error(ctx.error_message, nodedef + " result is outside supported 32-bit range");
        return false;
      }
    }
  }
  integer.outputs["out"] = Type::Integer;
  *result = {integer.name, "out", Type::Integer};
  emitted_shaders->emplace(shader_path, integer.name);
  graph->nodes.push_back(std::move(integer));
  return true;
}

bool read_convert_boolean_integer_shader(const pxr::UsdShadeShader &source_shader,
                                         const string & /*nodedef*/,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
  bool sdk_default = false;
  if (!core_inspect_convert3_sdk_default(
          source_shader, convert_boolean_integer_id, &sdk_default, ctx.error_message))
  {
    return false;
  }
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = convert_boolean_integer_id;
  if (sdk_default) {
    convert.int_inputs["in"] = 0;
  }
  else if (operand.HasConnectedSource()) {
    Link value;
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_output(operand,
                                  graph,
                                  &value,
                                  &active_boolean_shaders,
                                  &emitted_boolean_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    convert.links["in"] = value;
  }
  else {
    bool value = false;
    if (!operand.Get(&value)) {
      core_set_error(ctx.error_message,
                     "ND_convert_boolean_integer requires literal or connected Bool input 'in'");
      return false;
    }
    convert.int_inputs["in"] = value ? 1 : 0;
  }
  convert.outputs["out"] = Type::Integer;
  *result = {convert.name, "out", Type::Integer};
  emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_constant_integer_shader(const pxr::UsdShadeShader &source_shader,
                                  const string & /*nodedef*/,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
  const size_t input_count = source_shader.GetInputs().size();
  const size_t output_count = source_shader.GetOutputs().size();
  int literal = 0;
  if ((value_input && (value_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
                       value_input.HasConnectedSource() || !value_input.Get(&literal))) ||
      input_count != size_t(value_input ? 1 : 0) || output_count != 1 ||
      !source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Int)
  {
    core_set_error(ctx.error_message, "ND_constant_integer requires a literal 'value' input");
    return false;
  }
  Node constant;
  constant.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  constant.nodedef = constant_integer_id;
  constant.int_inputs["value"] = literal;
  constant.outputs["out"] = Type::Integer;
  *result = {constant.name, "out", Type::Integer};
  emitted_shaders->emplace(shader_path, constant.name);
  graph->nodes.push_back(std::move(constant));
  return true;
}

bool read_math_integer_family(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const Type output_type,
                              const ReadContext &ctx,
                              Link *result)
{
  switch (output_type) {
    case Type::Boolean:
      if (is_logical_boolean(nodedef)) {
        return read_logical_boolean_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_integer_boolean_id) {
        return read_convert_integer_boolean_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == constant_boolean_id) {
        return read_constant_boolean_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      if (nodedef == add_integer_id || nodedef == subtract_integer_id ||
          nodedef == floor_integer_id || nodedef == ceil_integer_id ||
          nodedef == round_integer_id)
      {
        return read_integer_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_boolean_integer_id) {
        return read_convert_boolean_integer_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == constant_integer_id) {
        return read_constant_integer_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Float:
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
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

void register_math_integer_reader_nodedefs(ReaderRegistry &registry)
{
  ReaderHandlers handlers;
  handlers.read = read_math_integer_family;
  for (const char *id : {logical_and_id,
                         logical_or_id,
                         logical_xor_id,
                         logical_not_id,
                         constant_boolean_id,
                         constant_integer_id,
                         convert_integer_boolean_id,
                         convert_boolean_integer_id,
                         add_integer_id,
                         subtract_integer_id,
                         floor_integer_id,
                         ceil_integer_id,
                         round_integer_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
