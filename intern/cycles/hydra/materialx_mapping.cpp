/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* MaterialX-specific helpers for the Hydra material delegate, moved verbatim
 * out of hydra/material.cpp so the stock file keeps only the upstream code
 * plus the HdCyclesMaterial member functions. */

#include "hydra/materialx_mapping.h"
#include "hydra/node_util.h"
#include "scene/shader_nodes.h"

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/imaging/hd/materialConnectionSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>

#include <array>
#include <climits>
#include <cmath>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>

HDCYCLES_NAMESPACE_OPEN_SCOPE

/* Defined in hydra/material.cpp (stock helper, given external linkage so this
 * translation unit can share it). */
SdfPath MaterialNodeNameToSdfPath(const TfToken &nodeName);

bool IsMaterialXColor4UnaryMath(const TfToken &nodeTypeIdToken)
{
  return nodeTypeIdToken == TfToken("ND_absval_color4") ||
         nodeTypeIdToken == TfToken("ND_ceil_color4") ||
         nodeTypeIdToken == TfToken("ND_floor_color4") ||
         nodeTypeIdToken == TfToken("ND_fract_color4") ||
         nodeTypeIdToken == TfToken("ND_round_color4") ||
         nodeTypeIdToken == TfToken("ND_sign_color4");
}

bool IsMaterialXColor4FAScalarMath(const TfToken &nodeTypeIdToken)
{
  return nodeTypeIdToken == TfToken("ND_add_color4FA") ||
         nodeTypeIdToken == TfToken("ND_subtract_color4FA") ||
         nodeTypeIdToken == TfToken("ND_multiply_color4FA") ||
         nodeTypeIdToken == TfToken("ND_divide_color4FA") ||
         nodeTypeIdToken == TfToken("ND_min_color4FA") ||
         nodeTypeIdToken == TfToken("ND_max_color4FA") ||
         nodeTypeIdToken == TfToken("ND_modulo_color4FA") ||
         nodeTypeIdToken == TfToken("ND_power_color4FA");
}

static bool IsMaterialXColor4Operation(const TfToken &nodeTypeIdToken)
{
  return IsMaterialXColor4UnaryMath(nodeTypeIdToken) || IsMaterialXColor4FAScalarMath(nodeTypeIdToken) ||
         nodeTypeIdToken == TfToken("ND_invert_color4") ||
         nodeTypeIdToken == TfToken("ND_safepower_color4");
}

bool GetFiniteMaterialXColor4Value(const VtValue &value, GfVec4f *result)
{
  VtValue color4_value = value;
  if (!color4_value.IsHolding<GfVec4f>()) {
    if (!color4_value.CanCast<GfVec4f>()) {
      return false;
    }
    color4_value = VtValue::Cast<GfVec4f>(color4_value);
  }
  if (!color4_value.IsHolding<GfVec4f>()) {
    return false;
  }
  const GfVec4f &color4 = color4_value.UncheckedGet<GfVec4f>();
  if (!std::isfinite(color4[0]) || !std::isfinite(color4[1]) || !std::isfinite(color4[2]) ||
      !std::isfinite(color4[3]))
  {
    return false;
  }
  if (result) {
    *result = color4;
  }
  return true;
}

static bool GetFiniteFloatValue(const VtValue &value)
{
  VtValue float_value = value;
  if (!float_value.IsHolding<float>()) {
    if (!float_value.CanCast<float>()) {
      return false;
    }
    float_value = VtValue::Cast<float>(float_value);
  }
  return float_value.IsHolding<float>() && std::isfinite(float_value.UncheckedGet<float>());
}

/* MaterialX vector2 values written to Cycles float3 sockets become (x, y, 0). Stock USD nodes
 * keep the upstream SetNodeValue conversion, which has no vector2 -> float3 widening. */
void SetMaterialXNodeValue(Node *node, const SocketType &socket, const VtValue &value)
{
  const bool float3_socket = socket.type == SocketType::COLOR ||
                             socket.type == SocketType::VECTOR ||
                             socket.type == SocketType::POINT ||
                             socket.type == SocketType::NORMAL;
  if (float3_socket && !value.CanCast<GfVec3f>() && value.CanCast<GfVec2f>()) {
    const GfVec2f vector2 = VtValue::Cast<GfVec2f>(value).UncheckedGet<GfVec2f>();
    SetNodeValue(node, socket, VtValue(GfVec3f(vector2[0], vector2[1], 0.0f)));
    return;
  }
  SetNodeValue(node, socket, value);
}

bool ValidateMaterialXColor4Network(const HdMaterialNetworkSchema &network)
{
  HdMaterialNodeContainerSchema nodes = network.GetNodes();
  for (const TfToken &nodeName : nodes.GetNames()) {
    HdMaterialNodeSchema nodeSchema = nodes.Get(nodeName);
    const TfToken nodeTypeIdToken = nodeSchema.GetNodeIdentifier() ?
                                        nodeSchema.GetNodeIdentifier()->GetTypedValue(0.0f) :
                                        TfToken();
    if (!IsMaterialXColor4Operation(nodeTypeIdToken)) {
      continue;
    }

    HdMaterialNodeParameterContainerSchema params = nodeSchema.GetParameters();
    HdMaterialConnectionVectorContainerSchema conns = nodeSchema.GetInputConnections();
    const bool unary = IsMaterialXColor4UnaryMath(nodeTypeIdToken);
    const bool color4fa = IsMaterialXColor4FAScalarMath(nodeTypeIdToken);
    const bool invert = nodeTypeIdToken == TfToken("ND_invert_color4");
    const std::array<TfToken, 2> operand_names = {
        TfToken(unary ? "in" : (invert ? "amount" : "in1")), TfToken(invert ? "in" : "in2")};
    const int operand_count = unary ? 1 : 2;

    for (const TfToken &paramName : params.GetNames()) {
      bool expected = false;
      for (int i = 0; i < operand_count; i++) {
        expected = expected || paramName == operand_names[i];
      }
      if (!expected) {
        TF_WARN("Rejecting MaterialX color4 node '%s': unexpected parameter '%s'",
                nodeName.GetText(),
                paramName.GetText());
        return false;
      }
    }
    for (const TfToken &connName : conns.GetNames()) {
      bool expected = false;
      for (int i = 0; i < operand_count; i++) {
        expected = expected || connName == operand_names[i];
      }
      if (!expected || conns.Get(connName).GetNumElements() != 1) {
        TF_WARN("Rejecting MaterialX color4 node '%s': invalid connection on '%s'",
                nodeName.GetText(),
                connName.GetText());
        return false;
      }
    }
    for (int i = 0; i < operand_count; i++) {
      const TfToken &operand = operand_names[i];
      const HdMaterialNodeParameterSchema param = params.Get(operand);
      const bool has_param = param && param.GetValue();
      const HdMaterialConnectionVectorSchema conn = conns.Get(operand);
      const bool has_conn = conn && conn.GetNumElements() > 0;
      if (has_param == has_conn) {
        TF_WARN("Rejecting MaterialX color4 node '%s': operand '%s' must be exactly one literal or link",
                nodeName.GetText(),
                operand.GetText());
        return false;
      }
      if (has_param) {
        const VtValue value = param.GetValue()->GetValue(0.0f);
        const bool finite = color4fa && operand == TfToken("in2") ?
                                GetFiniteFloatValue(value) :
                                GetFiniteMaterialXColor4Value(value, nullptr);
        if (!finite) {
          TF_WARN("Rejecting MaterialX color4 node '%s': operand '%s' is not finite",
                  nodeName.GetText(),
                  operand.GetText());
          return false;
        }
      }
    }
  }
  return true;
}

bool MaterialXIntegerLiteralParameter(HdMaterialNodeParameterContainerSchema params,
                                      const TfToken &name,
                                      int *value)
{
  const HdMaterialNodeParameterSchema param = params.Get(name);
  if (!param) {
    return false;
  }
  const auto data = param.GetValue();
  if (!data) {
    return false;
  }
  const VtValue vt_value = data->GetValue(0.0f);
  if (!vt_value.IsHolding<int>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<int>();
  return true;
}

bool MaterialXBooleanLiteralParameter(HdMaterialNodeParameterContainerSchema params,
                                      const TfToken &name,
                                      bool *value)
{
  const HdMaterialNodeParameterSchema param = params.Get(name);
  if (!param) {
    return false;
  }
  const auto data = param.GetValue();
  if (!data) {
    return false;
  }
  const VtValue vt_value = data->GetValue(0.0f);
  if (!vt_value.IsHolding<bool>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<bool>();
  return true;
}

bool MaterialXFloatLiteralParameter(HdMaterialNodeParameterContainerSchema params,
                                    const TfToken &name,
                                    float *value)
{
  const HdMaterialNodeParameterSchema param = params.Get(name);
  if (!param) {
    return false;
  }
  const auto data = param.GetValue();
  if (!data) {
    return false;
  }
  const VtValue vt_value = data->GetValue(0.0f);
  if (!vt_value.IsHolding<float>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<float>();
  return std::isfinite(*value);
}

bool MaterialXHasInputConnection(HdMaterialConnectionVectorContainerSchema connections,
                                 const TfToken &name)
{
  if (!connections) {
    return false;
  }
  const HdMaterialConnectionVectorSchema conn_vec = connections.Get(name);
  return conn_vec && conn_vec.GetNumElements() > 0;
}

bool MaterialXIntegerLiteralResult(const TfToken &node_type,
                                   HdMaterialNodeParameterContainerSchema params,
                                   HdMaterialConnectionVectorContainerSchema connections,
                                   int *result)
{
  const bool binary = node_type == TfToken("ND_add_integer") ||
                      node_type == TfToken("ND_subtract_integer");
  const bool unary = node_type == TfToken("ND_ceil_integer") ||
                     node_type == TfToken("ND_floor_integer") ||
                     node_type == TfToken("ND_round_integer");
  if (!binary && !unary) {
    return false;
  }

  if (binary) {
    if (MaterialXHasInputConnection(connections, TfToken("in1")) ||
        MaterialXHasInputConnection(connections, TfToken("in2")))
    {
      TF_RUNTIME_ERROR(
          "MaterialX integer node '%s' requires literal integer inputs; linked inputs are unsupported",
          node_type.GetText());
      return false;
    }
    int in1 = 0;
    int in2 = 0;
    if (!MaterialXIntegerLiteralParameter(params, TfToken("in1"), &in1) ||
        !MaterialXIntegerLiteralParameter(params, TfToken("in2"), &in2))
    {
      TF_RUNTIME_ERROR("MaterialX integer node '%s' requires literal integer in1 and in2 parameters",
                       node_type.GetText());
      return false;
    }
    if (node_type == TfToken("ND_add_integer")) {
      const long long sum = static_cast<long long>(in1) + static_cast<long long>(in2);
      if (sum < INT_MIN || sum > INT_MAX) {
        TF_RUNTIME_ERROR("MaterialX integer add result is outside supported 32-bit range");
        return false;
      }
      *result = int(sum);
      return true;
    }
    const long long difference = static_cast<long long>(in1) - static_cast<long long>(in2);
    if (difference < INT_MIN || difference > INT_MAX) {
      TF_RUNTIME_ERROR("MaterialX integer subtract result is outside supported 32-bit range");
      return false;
    }
    *result = int(difference);
    return true;
  }

  if (MaterialXHasInputConnection(connections, TfToken("in"))) {
    TF_RUNTIME_ERROR(
        "MaterialX integer node '%s' requires a literal float input; linked inputs are unsupported",
        node_type.GetText());
    return false;
  }
  float input = 0.0f;
  if (!MaterialXFloatLiteralParameter(params, TfToken("in"), &input)) {
    TF_RUNTIME_ERROR("MaterialX integer node '%s' requires a finite literal float in parameter",
                     node_type.GetText());
    return false;
  }
  const double rounded = node_type == TfToken("ND_floor_integer") ? std::floor(input) :
                         node_type == TfToken("ND_ceil_integer")  ? std::ceil(input) :
                                                                   std::round(input);
  if (rounded < INT_MIN || rounded > INT_MAX) {
    TF_RUNTIME_ERROR("MaterialX integer rounding result is outside supported 32-bit range");
    return false;
  }
  *result = int(rounded);
  return true;
}

bool MaterialXIntegerIsExactlyRepresentableAsFloat(const int value)
{
  return double(float(value)) == double(value);
}


bool MaterialXColor3MathType(const TfToken &nodeTypeIdToken, NodeMathType *math_type)
{
  if (nodeTypeIdToken == TfToken("ND_add_color3")) *math_type = NODE_MATH_ADD;
  else if (nodeTypeIdToken == TfToken("ND_subtract_color3")) *math_type = NODE_MATH_SUBTRACT;
  else if (nodeTypeIdToken == TfToken("ND_multiply_color3")) *math_type = NODE_MATH_MULTIPLY;
  else if (nodeTypeIdToken == TfToken("ND_divide_color3")) *math_type = NODE_MATH_DIVIDE;
  else if (nodeTypeIdToken == TfToken("ND_min_color3")) *math_type = NODE_MATH_MINIMUM;
  else if (nodeTypeIdToken == TfToken("ND_max_color3")) *math_type = NODE_MATH_MAXIMUM;
  else if (nodeTypeIdToken == TfToken("ND_modulo_color3")) *math_type = NODE_MATH_MODULO;
  else if (nodeTypeIdToken == TfToken("ND_power_color3")) *math_type = NODE_MATH_POWER;
  else return false;
  return true;
}

bool MaterialXColor3FloatMathType(const TfToken &nodeTypeIdToken, NodeMathType *math_type)
{
  if (nodeTypeIdToken == TfToken("ND_add_color3FA")) *math_type = NODE_MATH_ADD;
  else if (nodeTypeIdToken == TfToken("ND_subtract_color3FA")) *math_type = NODE_MATH_SUBTRACT;
  else if (nodeTypeIdToken == TfToken("ND_multiply_color3FA")) *math_type = NODE_MATH_MULTIPLY;
  else if (nodeTypeIdToken == TfToken("ND_divide_color3FA")) *math_type = NODE_MATH_DIVIDE;
  else if (nodeTypeIdToken == TfToken("ND_min_color3FA")) *math_type = NODE_MATH_MINIMUM;
  else if (nodeTypeIdToken == TfToken("ND_max_color3FA")) *math_type = NODE_MATH_MAXIMUM;
  else if (nodeTypeIdToken == TfToken("ND_modulo_color3FA")) *math_type = NODE_MATH_MODULO;
  else if (nodeTypeIdToken == TfToken("ND_power_color3FA")) *math_type = NODE_MATH_POWER;
  else return false;
  return true;
}

float MaterialXColor3FloatMathDefaultIn2(const TfToken &nodeTypeIdToken)
{
  if (nodeTypeIdToken == TfToken("ND_multiply_color3FA") ||
      nodeTypeIdToken == TfToken("ND_divide_color3FA") ||
      nodeTypeIdToken == TfToken("ND_modulo_color3FA") ||
      nodeTypeIdToken == TfToken("ND_power_color3FA"))
  {
    return 1.0f;
  }
  return 0.0f;
}

bool MaterialXColor3BlendType(const TfToken &nodeTypeIdToken, NodeMix *blend_type)
{
  if (nodeTypeIdToken == TfToken("ND_plus_color3")) *blend_type = NODE_MIX_ADD;
  else if (nodeTypeIdToken == TfToken("ND_minus_color3")) *blend_type = NODE_MIX_SUB;
  else if (nodeTypeIdToken == TfToken("ND_difference_color3")) *blend_type = NODE_MIX_DIFF;
  else if (nodeTypeIdToken == TfToken("ND_burn_color3")) *blend_type = NODE_MIX_BURN;
  else if (nodeTypeIdToken == TfToken("ND_dodge_color3")) *blend_type = NODE_MIX_DODGE;
  else if (nodeTypeIdToken == TfToken("ND_screen_color3")) *blend_type = NODE_MIX_SCREEN;
  else if (nodeTypeIdToken == TfToken("ND_overlay_color3")) *blend_type = NODE_MIX_OVERLAY;
  else return false;
  return true;
}

HdMaterialNodeSchema MaterialXGetNodeSchema(HdMaterialNodeContainerSchema nodes,
                                            const TfToken &node_name)
{
  HdMaterialNodeSchema schema = nodes.Get(node_name);
  const SdfPath path = MaterialNodeNameToSdfPath(node_name);
  if (!schema && path.IsAbsoluteRootOrPrimPath()) {
    schema = nodes.Get(TfToken(path.GetName()));
  }
  return schema;
}

bool MaterialXColor4GetConnection(HdMaterialConnectionVectorContainerSchema connections,
                                  const TfToken &input_name,
                                  HdMaterialConnectionSchema *connection)
{
  if (!connections || !connections.Get(input_name) ||
      connections.Get(input_name).GetNumElements() == 0)
  {
    return false;
  }
  *connection = connections.Get(input_name).GetElement(0);
  return true;
}

bool MaterialXFloatParameterValue(HdMaterialNodeSchema node_schema,
                                  const TfToken &parameter_name,
                                  float *value)
{
  const HdMaterialNodeParameterSchema parameter = node_schema.GetParameters().Get(parameter_name);
  const auto data = parameter ? parameter.GetValue() : nullptr;
  const VtValue vt_value = data ? data->GetValue(0.0f) : VtValue();
  if (!vt_value.IsHolding<float>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<float>();
  return true;
}

bool MaterialXFloatConstantValue(HdMaterialNodeSchema node_schema, float *value)
{
  if (!node_schema) {
    return false;
  }
  const auto identifier = node_schema.GetNodeIdentifier();
  if (!identifier || identifier->GetTypedValue(0.0f) != TfToken("ND_constant_float")) {
    return false;
  }
  const HdMaterialNodeParameterSchema parameter = node_schema.GetParameters().Get(TfToken("value"));
  const auto data = parameter ? parameter.GetValue() : nullptr;
  const VtValue vt_value = data ? data->GetValue(0.0f) : VtValue();
  if (!vt_value.IsHolding<float>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<float>();
  return std::isfinite(*value);
}

bool MaterialXFloatConnectedConstantValue(HdMaterialNodeContainerSchema nodes,
                                          HdMaterialConnectionVectorContainerSchema connections,
                                          const TfToken &input_name,
                                          float *value)
{
  HdMaterialConnectionSchema connection(nullptr);
  if (!MaterialXColor4GetConnection(connections, input_name, &connection)) {
    return false;
  }
  const TfToken upstream_node = connection.GetUpstreamNodePath() ?
                                    connection.GetUpstreamNodePath()->GetTypedValue(0.0f) :
                                    TfToken();
  return MaterialXFloatConstantValue(MaterialXGetNodeSchema(nodes, upstream_node), value);
}

bool MaterialXColor3ConnectionIsWellFormed(HdMaterialConnectionVectorContainerSchema connections,
                                           const TfToken &nodeTypeIdToken,
                                           const TfToken &input_name)
{
  if (!connections || !connections.Get(input_name) || connections.Get(input_name).GetNumElements() != 1) {
    TF_RUNTIME_ERROR("MaterialX color3 node '%s' requires a well-formed connection on input '%s'",
                     nodeTypeIdToken.GetText(),
                     input_name.GetText());
    return false;
  }
  const HdMaterialConnectionSchema connection = connections.Get(input_name).GetElement(0);
  if (!connection || !connection.GetUpstreamNodePath() ||
      !connection.GetUpstreamNodeOutputName() ||
      connection.GetUpstreamNodePath()->GetTypedValue(0.0f).IsEmpty() ||
      connection.GetUpstreamNodeOutputName()->GetTypedValue(0.0f).IsEmpty())
  {
    TF_RUNTIME_ERROR("MaterialX color3 node '%s' requires a well-formed connection on input '%s'",
                     nodeTypeIdToken.GetText(),
                     input_name.GetText());
    return false;
  }
  return true;
}

bool MaterialXColor3IsFinite(const pxr::GfVec3f &value)
{
  return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

bool MaterialXColor3HasOnlyExpectedNames(HdMaterialNodeSchema node_schema,
                                          HdMaterialConnectionVectorContainerSchema connections,
                                          const TfToken &nodeTypeIdToken,
                                          const std::unordered_set<TfToken, TfToken::HashFunctor> &expected)
{
  bool valid = true;
  if (connections) {
    for (const TfToken &name : connections.GetNames()) {
      if (!expected.contains(name)) {
        TF_RUNTIME_ERROR("MaterialX color3 node '%s' has unexpected input '%s'",
                         nodeTypeIdToken.GetText(),
                         name.GetText());
        valid = false;
      }
    }
  }
  const HdMaterialNodeParameterContainerSchema parameters = node_schema.GetParameters();
  if (parameters) {
    for (const TfToken &name : parameters.GetNames()) {
      if (!expected.contains(name)) {
        TF_RUNTIME_ERROR("MaterialX color3 node '%s' has unexpected parameter '%s'",
                         nodeTypeIdToken.GetText(),
                         name.GetText());
        valid = false;
        continue;
      }
      const HdMaterialNodeParameterSchema parameter = parameters.Get(name);
      const auto data = parameter ? parameter.GetValue() : nullptr;
      const VtValue value = data ? data->GetValue(0.0f) : VtValue();
      if (value.IsHolding<float>()) {
        valid &= std::isfinite(value.UncheckedGet<float>());
      }
      else if (value.IsHolding<pxr::GfVec3f>()) {
        valid &= MaterialXColor3IsFinite(value.UncheckedGet<pxr::GfVec3f>());
      }
      else if (value.IsHolding<int>()) {
        valid &= MaterialXIntegerIsExactlyRepresentableAsFloat(value.UncheckedGet<int>());
      }
      else if (!value.IsHolding<bool>()) {
        TF_RUNTIME_ERROR("MaterialX color3 node '%s' parameter '%s' has unsupported value type",
                         nodeTypeIdToken.GetText(),
                         name.GetText());
        valid = false;
      }
      if (!valid) {
        TF_RUNTIME_ERROR("MaterialX color3 node '%s' requires finite/exact parameter '%s'",
                         nodeTypeIdToken.GetText(),
                         name.GetText());
      }
    }
  }
  return valid;
}

bool MaterialXColor3HasZeroComponent(const pxr::GfVec3f &value)
{
  return value[0] == 0.0f || value[1] == 0.0f || value[2] == 0.0f;
}

bool MaterialXColor3HasZeroBaseNonpositiveExponent(const pxr::GfVec3f &base,
                                                   const pxr::GfVec3f &exponent)
{
  for (int component = 0; component < 3; component++) {
    if (base[component] == 0.0f && exponent[component] <= 0.0f) {
      return true;
    }
  }
  return false;
}

bool MaterialXColor3ParameterValue(HdMaterialNodeSchema node_schema,
                                   const TfToken &parameter_name,
                                   pxr::GfVec3f *value)
{
  const HdMaterialNodeParameterSchema parameter = node_schema.GetParameters().Get(parameter_name);
  const auto data = parameter ? parameter.GetValue() : nullptr;
  const VtValue vt_value = data ? data->GetValue(0.0f) : VtValue();
  if (!vt_value.IsHolding<pxr::GfVec3f>()) {
    return false;
  }
  *value = vt_value.UncheckedGet<pxr::GfVec3f>();
  return true;
}

bool MaterialXColor3ConnectedConstantValue(HdMaterialNodeContainerSchema nodes,
                                           HdMaterialConnectionVectorContainerSchema connections,
                                           const TfToken &input_name,
                                           pxr::GfVec3f *value)
{
  HdMaterialConnectionSchema connection(nullptr);
  if (!MaterialXColor4GetConnection(connections, input_name, &connection)) {
    return false;
  }
  const TfToken upstream_node = connection.GetUpstreamNodePath() ?
                                    connection.GetUpstreamNodePath()->GetTypedValue(0.0f) :
                                    TfToken();
  HdMaterialNodeSchema upstream_schema = MaterialXGetNodeSchema(nodes, upstream_node);
  const auto identifier = upstream_schema && upstream_schema.GetNodeIdentifier() ?
                              upstream_schema.GetNodeIdentifier()->GetTypedValue(0.0f) : TfToken();
  if (identifier != TfToken("ND_constant_color3")) {
    return false;
  }
  return MaterialXColor3ParameterValue(upstream_schema, TfToken("value"), value);
}

bool MaterialXColor3RequiredConnectionsAreWellFormed(HdMaterialConnectionVectorContainerSchema connections,
                                                    const TfToken &nodeTypeIdToken,
                                                    std::initializer_list<TfToken> names)
{
  bool valid = true;
  for (const TfToken &name : names) {
    HdMaterialConnectionSchema unused_connection(nullptr);
    if (MaterialXColor4GetConnection(connections, name, &unused_connection)) {
      valid &= MaterialXColor3ConnectionIsWellFormed(connections, nodeTypeIdToken, name);
    }
  }
  return valid;
}

bool MaterialXColor3RejectsDivisorDomain(HdMaterialNodeContainerSchema nodes,
                                         HdMaterialNodeSchema node_schema,
                                         HdMaterialConnectionVectorContainerSchema connections,
                                         const TfToken &nodeTypeIdToken,
                                         const bool scalar_second_input)
{
  if (!(nodeTypeIdToken == TfToken("ND_divide_color3") ||
        nodeTypeIdToken == TfToken("ND_modulo_color3") ||
        nodeTypeIdToken == TfToken("ND_divide_color3FA") ||
        nodeTypeIdToken == TfToken("ND_modulo_color3FA")))
  {
    return false;
  }
  if (scalar_second_input) {
    float second_value = MaterialXColor3FloatMathDefaultIn2(nodeTypeIdToken);
    HdMaterialConnectionSchema unused_connection(nullptr);
    const bool has_second_value =
        MaterialXFloatConnectedConstantValue(nodes, connections, TfToken("in2"), &second_value) ||
        MaterialXFloatParameterValue(node_schema, TfToken("in2"), &second_value) ||
        !MaterialXColor4GetConnection(connections, TfToken("in2"), &unused_connection);
    if (has_second_value && (!std::isfinite(second_value) || second_value == 0.0f)) {
      TF_RUNTIME_ERROR("MaterialX color3 node '%s' rejects literal zero or non-finite divisor components",
                       nodeTypeIdToken.GetText());
      return true;
    }
  }
  else {
    pxr::GfVec3f second_value;
    if ((MaterialXColor3ConnectedConstantValue(nodes, connections, TfToken("in2"), &second_value) ||
         MaterialXColor3ParameterValue(node_schema, TfToken("in2"), &second_value)) &&
        (!MaterialXColor3IsFinite(second_value) || MaterialXColor3HasZeroComponent(second_value)))
    {
      TF_RUNTIME_ERROR("MaterialX color3 node '%s' rejects literal zero or non-finite divisor components",
                       nodeTypeIdToken.GetText());
      return true;
    }
  }
  return false;
}

bool MaterialXColor3RejectsSafePowerDomain(HdMaterialNodeContainerSchema nodes,
                                           HdMaterialNodeSchema node_schema,
                                           HdMaterialConnectionVectorContainerSchema connections,
                                           const TfToken &nodeTypeIdToken)
{
  const bool scalar_exponent = nodeTypeIdToken == TfToken("ND_safepower_color3FA");
  if (!(nodeTypeIdToken == TfToken("ND_safepower_color3") || scalar_exponent)) {
    return false;
  }
  pxr::GfVec3f base;
  const bool has_base = MaterialXColor3ConnectedConstantValue(nodes, connections, TfToken("in1"), &base) ||
                        MaterialXColor3ParameterValue(node_schema, TfToken("in1"), &base);
  if (!has_base || !MaterialXColor3IsFinite(base)) {
    return false;
  }
  if (scalar_exponent) {
    float exponent = MaterialXColor3FloatMathDefaultIn2(nodeTypeIdToken);
    if ((MaterialXFloatConnectedConstantValue(nodes, connections, TfToken("in2"), &exponent) ||
         MaterialXFloatParameterValue(node_schema, TfToken("in2"), &exponent)) &&
        std::isfinite(exponent) &&
        MaterialXColor3HasZeroBaseNonpositiveExponent(base, pxr::GfVec3f(exponent, exponent, exponent)))
    {
      TF_RUNTIME_ERROR("MaterialX color3 safepower rejects literal zero base with nonpositive exponent");
      return true;
    }
  }
  else {
    pxr::GfVec3f exponent;
    if ((MaterialXColor3ConnectedConstantValue(nodes, connections, TfToken("in2"), &exponent) ||
         MaterialXColor3ParameterValue(node_schema, TfToken("in2"), &exponent)) &&
        MaterialXColor3IsFinite(exponent) && MaterialXColor3HasZeroBaseNonpositiveExponent(base, exponent))
    {
      TF_RUNTIME_ERROR("MaterialX color3 safepower rejects literal zero base with nonpositive exponent");
      return true;
    }
  }
  return false;
}

bool MaterialXParameterHasValue(const HdMaterialNodeParameterContainerSchema &parameters,
                                const TfToken &input_name)
{
  return parameters && parameters.Get(input_name) && parameters.Get(input_name).GetValue();
}

bool MaterialXNetworkHasNodeDef(HdMaterialNodeContainerSchema node_schemas)
{
  for (const TfToken &node_name : node_schemas.GetNames()) {
    const HdMaterialNodeSchema node_schema = node_schemas.Get(node_name);
    if (node_schema.GetNodeIdentifier() &&
        node_schema.GetNodeIdentifier()->GetTypedValue(0.0f).GetString().starts_with("ND_"))
    {
      return true;
    }
  }
  return false;
}

bool MaterialXNetworkHasCycle(HdMaterialNodeContainerSchema node_schemas)
{
  enum class VisitState { Visiting, Done };
  std::unordered_map<SdfPath, HdMaterialNodeSchema, SdfPath::Hash> schemas_by_path;
  std::unordered_map<SdfPath, VisitState, SdfPath::Hash> states;

  for (const TfToken &node_name : node_schemas.GetNames()) {
    schemas_by_path.emplace(MaterialNodeNameToSdfPath(node_name), node_schemas.Get(node_name));
  }

  const std::function<bool(const SdfPath &, HdMaterialNodeSchema)> visit =
      [&](const SdfPath &node_path, HdMaterialNodeSchema node_schema) -> bool {
    const auto state_it = states.find(node_path);
    if (state_it != states.end()) {
      if (state_it->second == VisitState::Visiting) {
        TF_RUNTIME_ERROR("MaterialX material network contains a cycle at node '%s'",
                         node_path.GetText());
        return false;
      }
      return true;
    }

    states.emplace(node_path, VisitState::Visiting);

    const HdMaterialConnectionVectorContainerSchema connections = node_schema.GetInputConnections();
    if (connections) {
      for (const TfToken &input_name : connections.GetNames()) {
        const HdMaterialConnectionVectorSchema connection_vector = connections.Get(input_name);
        if (!connection_vector) {
          continue;
        }
        for (size_t i = 0; i < connection_vector.GetNumElements(); i++) {
          const HdMaterialConnectionSchema connection = connection_vector.GetElement(i);
          const SdfPath upstream_path =
              connection.GetUpstreamNodePath() ?
                  MaterialNodeNameToSdfPath(connection.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
                  SdfPath();
          if (upstream_path.IsEmpty()) {
            continue;
          }
          const auto schema_it = schemas_by_path.find(upstream_path);
          if (schema_it != schemas_by_path.end() && !visit(upstream_path, schema_it->second)) {
            return false;
          }
        }
      }
    }

    states[node_path] = VisitState::Done;
    return true;
  };

  for (const TfToken &node_name : node_schemas.GetNames()) {
    const SdfPath node_path = MaterialNodeNameToSdfPath(node_name);
    if (!visit(node_path, node_schemas.Get(node_name))) {
      return false;
    }
  }
  return true;
}

enum class MaterialXEndpointType {
  Invalid,
  Float,
  Int,
  Bool,
  String,
  Vector2,
  Vector3,
  Vector4
};

bool IsMaterialXVector23FASafeArithmetic(const TfToken &node_type)
{
  return node_type == TfToken("ND_add_vector2FA") ||
         node_type == TfToken("ND_add_vector3FA") ||
         node_type == TfToken("ND_subtract_vector2FA") ||
         node_type == TfToken("ND_subtract_vector3FA") ||
         node_type == TfToken("ND_multiply_vector2FA") ||
         node_type == TfToken("ND_multiply_vector3FA");
}

bool IsMaterialXVector4FABinaryMath(const TfToken &node_type)
{
  return node_type == TfToken("ND_add_vector4FA") ||
         node_type == TfToken("ND_subtract_vector4FA") ||
         node_type == TfToken("ND_multiply_vector4FA") ||
         node_type == TfToken("ND_divide_vector4FA") ||
         node_type == TfToken("ND_min_vector4FA") ||
         node_type == TfToken("ND_max_vector4FA") ||
         node_type == TfToken("ND_modulo_vector4FA") ||
         node_type == TfToken("ND_power_vector4FA");
}

bool IsMaterialXTrueVector4UnaryMath(const TfToken &node_type)
{
  return node_type == TfToken("ND_absval_vector4") || node_type == TfToken("ND_acos_vector4") ||
         node_type == TfToken("ND_asin_vector4") || node_type == TfToken("ND_ceil_vector4") ||
         node_type == TfToken("ND_cos_vector4") || node_type == TfToken("ND_exp_vector4") ||
         node_type == TfToken("ND_floor_vector4") || node_type == TfToken("ND_fract_vector4") ||
         node_type == TfToken("ND_ln_vector4") || node_type == TfToken("ND_round_vector4") ||
         node_type == TfToken("ND_sign_vector4") || node_type == TfToken("ND_sin_vector4") ||
         node_type == TfToken("ND_sqrt_vector4");
}

bool IsMaterialXTrueVector4HomogeneousMath(const TfToken &node_type)
{
  return IsMaterialXTrueVector4UnaryMath(node_type) ||
         node_type == TfToken("ND_invert_vector4") ||
         node_type == TfToken("ND_safepower_vector4");
}

bool IsMaterialXNoise2D(const TfToken &node_type)
{
  return node_type == TfToken("ND_noise2d_float") ||
         node_type == TfToken("ND_noise2d_color3") ||
         node_type == TfToken("ND_noise2d_color3FA");
}

bool IsMaterialXFloatProducer(const TfToken &node_type)
{
  return node_type == TfToken("ND_constant_float") || node_type == TfToken("ND_absval_float") ||
         node_type == TfToken("ND_acos_float") || node_type == TfToken("ND_add_float") ||
         node_type == TfToken("ND_asin_float") || node_type == TfToken("ND_atan2_float") ||
         node_type == TfToken("ND_ceil_float") || node_type == TfToken("ND_clamp_float") ||
         node_type == TfToken("ND_cos_float") || node_type == TfToken("ND_divide_float") ||
         node_type == TfToken("ND_exp_float") || node_type == TfToken("ND_extract_vector4") ||
         node_type == TfToken("ND_floor_float") || node_type == TfToken("ND_fract_float") ||
         node_type == TfToken("ND_ln_float") || node_type == TfToken("ND_max_float") ||
         node_type == TfToken("ND_min_float") || node_type == TfToken("ND_modulo_float") ||
         node_type == TfToken("ND_multiply_float") || node_type == TfToken("ND_power_float") ||
         node_type == TfToken("ND_round_float") || node_type == TfToken("ND_sign_float") ||
         node_type == TfToken("ND_sin_float") || node_type == TfToken("ND_sqrt_float") ||
         node_type == TfToken("ND_subtract_float") || node_type == TfToken("ND_tan_float");
}

bool IsMaterialXTrueVector4Producer(const TfToken &node_type)
{
  return IsMaterialXVector4FABinaryMath(node_type) || IsMaterialXTrueVector4HomogeneousMath(node_type) ||
         node_type == TfToken("ND_add_vector4") || node_type == TfToken("ND_clamp_vector4") ||
         node_type == TfToken("ND_subtract_vector4");
}

MaterialXEndpointType MaterialXOutputType(const TfToken &node_type, const TfToken &output_name)
{
  if (IsMaterialXFloatProducer(node_type)) {
    return output_name == TfToken("out") ? MaterialXEndpointType::Float :
                                           MaterialXEndpointType::Invalid;
  }
  if ((node_type == TfToken("ND_constant_vector2") ||
       node_type == TfToken("ND_combine2_vector2") ||
       node_type == TfToken("ND_convert_vector3_vector2") ||
       node_type == TfToken("ND_place2d_vector2") ||
       node_type == TfToken("ND_add_vector2FA") ||
       node_type == TfToken("ND_subtract_vector2FA") ||
       node_type == TfToken("ND_multiply_vector2FA")) &&
      output_name == TfToken("out"))
  {
    return MaterialXEndpointType::Vector2;
  }
  if ((node_type == TfToken("ND_constant_vector3") ||
       node_type == TfToken("ND_add_vector3FA") ||
       node_type == TfToken("ND_subtract_vector3FA") ||
       node_type == TfToken("ND_multiply_vector3FA")) &&
      output_name == TfToken("out"))
  {
    return MaterialXEndpointType::Vector3;
  }
  if (IsMaterialXTrueVector4Producer(node_type)) {
    if (output_name == TfToken("out")) {
      return MaterialXEndpointType::Vector4;
    }
    if (output_name == TfToken("outx") || output_name == TfToken("outy") ||
        output_name == TfToken("outz") || output_name == TfToken("outw"))
    {
      return MaterialXEndpointType::Float;
    }
  }
  if (node_type == TfToken("ND_separate2_vector2")) {
    if (output_name == TfToken("outx") || output_name == TfToken("outy")) {
      return MaterialXEndpointType::Float;
    }
    return MaterialXEndpointType::Invalid;
  }
  if (node_type == TfToken("ND_separate3_vector3")) {
    if (output_name == TfToken("outx") || output_name == TfToken("outy") ||
        output_name == TfToken("outz"))
    {
      return MaterialXEndpointType::Float;
    }
    return MaterialXEndpointType::Invalid;
  }
  if (output_name != TfToken("out")) {
    return MaterialXEndpointType::Invalid;
  }
  if (node_type == TfToken("ND_constant_integer") || node_type == TfToken("ND_add_integer") ||
      node_type == TfToken("ND_subtract_integer") || node_type == TfToken("ND_floor_integer") ||
      node_type == TfToken("ND_ceil_integer") || node_type == TfToken("ND_round_integer") ||
      node_type == TfToken("ND_convert_boolean_integer") ||
      node_type == TfToken("ND_ifequal_integerB") ||
      node_type == TfToken("ND_ifgreater_integer") || node_type == TfToken("ND_ifgreatereq_integer") ||
      node_type == TfToken("ND_ifequal_integer") || node_type == TfToken("ND_ifgreater_integerI") ||
      node_type == TfToken("ND_ifgreatereq_integerI") || node_type == TfToken("ND_ifequal_integerI") ||
      node_type == TfToken("ND_dot_integer"))
  {
    return MaterialXEndpointType::Int;
  }
  if (node_type == TfToken("ND_constant_boolean") || node_type == TfToken("ND_convert_integer_boolean") ||
      node_type == TfToken("ND_ifgreater_boolean") || node_type == TfToken("ND_ifgreatereq_boolean") ||
      node_type == TfToken("ND_ifequal_boolean") || node_type == TfToken("ND_ifgreater_booleanI") ||
      node_type == TfToken("ND_ifgreatereq_booleanI") || node_type == TfToken("ND_ifequal_booleanI") ||
      node_type == TfToken("ND_ifequal_booleanB") || node_type == TfToken("ND_logical_and") ||
      node_type == TfToken("ND_logical_or") || node_type == TfToken("ND_logical_xor") ||
      node_type == TfToken("ND_logical_not") || node_type == TfToken("ND_dot_boolean"))
  {
    return MaterialXEndpointType::Bool;
  }
  if (node_type == TfToken("ND_convert_boolean_float") || node_type == TfToken("ND_convert_integer_float") ||
      node_type == TfToken("ND_ifgreater_floatI") || node_type == TfToken("ND_ifgreatereq_floatI") ||
      node_type == TfToken("ND_ifequal_floatI") || node_type == TfToken("ND_ifequal_floatB") ||
      node_type == TfToken("ND_dot_float"))
  {
    return MaterialXEndpointType::Float;
  }
  return MaterialXEndpointType::Invalid;
}

using MaterialXInputTypeMap = std::unordered_map<TfToken,
                                                MaterialXEndpointType,
                                                TfToken::HashFunctor>;

bool MaterialXSupportedProducerInputTypes(const TfToken &node_type, MaterialXInputTypeMap *inputs)
{
  if (IsMaterialXVector23FASafeArithmetic(node_type)) {
    *inputs = {{TfToken("in1"), (node_type == TfToken("ND_add_vector2FA") ||
                                 node_type == TfToken("ND_subtract_vector2FA") ||
                                 node_type == TfToken("ND_multiply_vector2FA")) ?
                                    MaterialXEndpointType::Vector2 :
                                    MaterialXEndpointType::Vector3},
               {TfToken("in2"), MaterialXEndpointType::Float}};
    return true;
  }
  if (node_type == TfToken("ND_extract_vector4")) {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Vector4},
               {TfToken("index"), MaterialXEndpointType::Int}};
    return true;
  }
  if (node_type == TfToken("ND_add_vector4") || node_type == TfToken("ND_subtract_vector4") ||
      IsMaterialXVector4FABinaryMath(node_type))
  {
    *inputs = {{TfToken("in1"), MaterialXEndpointType::Vector4},
               {TfToken("in2"), IsMaterialXVector4FABinaryMath(node_type) ?
                                    MaterialXEndpointType::Float :
                                    MaterialXEndpointType::Vector4}};
    return true;
  }
  if (node_type == TfToken("ND_clamp_vector4")) {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Vector4},
               {TfToken("low"), MaterialXEndpointType::Vector4},
               {TfToken("high"), MaterialXEndpointType::Vector4}};
    return true;
  }
  if (IsMaterialXTrueVector4UnaryMath(node_type)) {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Vector4}};
    return true;
  }
  if (node_type == TfToken("ND_invert_vector4")) {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Vector4},
               {TfToken("amount"), MaterialXEndpointType::Vector4}};
    return true;
  }
  if (node_type == TfToken("ND_safepower_vector4")) {
    *inputs = {{TfToken("in1"), MaterialXEndpointType::Vector4},
               {TfToken("in2"), MaterialXEndpointType::Vector4}};
    return true;
  }
  if (node_type == TfToken("ND_constant_integer")) {
    *inputs = {{TfToken("value"), MaterialXEndpointType::Int}};
    return true;
  }
  if (node_type == TfToken("ND_constant_boolean")) {
    *inputs = {{TfToken("value"), MaterialXEndpointType::Bool}};
    return true;
  }
  if (node_type == TfToken("ND_add_integer") || node_type == TfToken("ND_subtract_integer")) {
    *inputs = {{TfToken("in1"), MaterialXEndpointType::Int},
               {TfToken("in2"), MaterialXEndpointType::Int}};
    return true;
  }
  if (node_type == TfToken("ND_floor_integer") || node_type == TfToken("ND_ceil_integer") ||
      node_type == TfToken("ND_round_integer"))
  {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Float}};
    return true;
  }
  if (node_type == TfToken("ND_convert_boolean_float") ||
      node_type == TfToken("ND_convert_boolean_integer"))
  {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Bool}};
    return true;
  }
  if (node_type == TfToken("ND_convert_integer_float") ||
      node_type == TfToken("ND_convert_integer_boolean"))
  {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Int}};
    return true;
  }
  if (node_type == TfToken("ND_dot_float") || node_type == TfToken("ND_dot_integer") ||
      node_type == TfToken("ND_dot_boolean"))
  {
    *inputs = {{TfToken("in"),
                node_type == TfToken("ND_dot_float")   ? MaterialXEndpointType::Float :
                node_type == TfToken("ND_dot_integer") ? MaterialXEndpointType::Int :
                                                         MaterialXEndpointType::Bool},
               {TfToken("note"), MaterialXEndpointType::String}};
    return true;
  }
  if (node_type == TfToken("ND_logical_not")) {
    *inputs = {{TfToken("in"), MaterialXEndpointType::Bool}};
    return true;
  }
  if (node_type == TfToken("ND_logical_and") || node_type == TfToken("ND_logical_or") ||
      node_type == TfToken("ND_logical_xor"))
  {
    *inputs = {{TfToken("in1"), MaterialXEndpointType::Bool},
               {TfToken("in2"), MaterialXEndpointType::Bool}};
    return true;
  }
  const bool float_compare = node_type == TfToken("ND_ifgreater_integer") ||
                             node_type == TfToken("ND_ifgreatereq_integer") ||
                             node_type == TfToken("ND_ifequal_integer") ||
                             node_type == TfToken("ND_ifgreater_boolean") ||
                             node_type == TfToken("ND_ifgreatereq_boolean") ||
                             node_type == TfToken("ND_ifequal_boolean");
  const bool int_compare = node_type == TfToken("ND_ifgreater_floatI") ||
                           node_type == TfToken("ND_ifgreatereq_floatI") ||
                           node_type == TfToken("ND_ifequal_floatI") ||
                           node_type == TfToken("ND_ifgreater_integerI") ||
                           node_type == TfToken("ND_ifgreatereq_integerI") ||
                           node_type == TfToken("ND_ifequal_integerI") ||
                           node_type == TfToken("ND_ifgreater_booleanI") ||
                           node_type == TfToken("ND_ifgreatereq_booleanI") ||
                           node_type == TfToken("ND_ifequal_booleanI");
  const bool bool_compare = node_type == TfToken("ND_ifequal_floatB") ||
                            node_type == TfToken("ND_ifequal_integerB") ||
                            node_type == TfToken("ND_ifequal_booleanB");
  if (float_compare || int_compare || bool_compare) {
    const bool boolean_output = node_type.GetString().find("_boolean") != std::string::npos;
    const bool integer_output = node_type.GetString().find("_integer") != std::string::npos;
    const MaterialXEndpointType compare_type = float_compare ? MaterialXEndpointType::Float :
                                               int_compare   ? MaterialXEndpointType::Int :
                                                               MaterialXEndpointType::Bool;
    *inputs = {{TfToken("value1"), compare_type}, {TfToken("value2"), compare_type}};
    if (!boolean_output) {
      const MaterialXEndpointType result_type = integer_output ? MaterialXEndpointType::Int :
                                                                 MaterialXEndpointType::Float;
      inputs->emplace(TfToken("in1"), result_type);
      inputs->emplace(TfToken("in2"), result_type);
    }
    return true;
  }
  return false;
}
bool MaterialXParameterMatchesType(const HdMaterialNodeParameterSchema &param,
                                   const MaterialXEndpointType expected_type)
{
  if (!param) {
    return false;
  }
  const HdSampledDataSourceHandle value_ds = param.GetValue();
  if (!value_ds) {
    return false;
  }
  const VtValue value = value_ds->GetValue(0.0f);
  switch (expected_type) {
    case MaterialXEndpointType::Float:
      return value.IsHolding<float>();
    case MaterialXEndpointType::Int:
      return value.IsHolding<int>();
    case MaterialXEndpointType::Bool:
      return value.IsHolding<bool>();
    case MaterialXEndpointType::String:
      return value.IsHolding<std::string>();
    case MaterialXEndpointType::Vector2:
      return value.IsHolding<GfVec2f>();
    case MaterialXEndpointType::Vector3:
      return value.IsHolding<GfVec3f>();
    case MaterialXEndpointType::Vector4:
      return value.IsHolding<GfVec4f>();
    case MaterialXEndpointType::Invalid:
      return false;
  }
  return false;
}

bool MaterialXVector4InputHasNodeDefDefault(const TfToken &node_type, const TfToken &input_name)
{
  if (node_type == TfToken("ND_extract_vector4")) {
    return input_name == TfToken("index");
  }
  if (node_type == TfToken("ND_add_vector4") || node_type == TfToken("ND_subtract_vector4")) {
    return input_name == TfToken("in1") || input_name == TfToken("in2");
  }
  if (IsMaterialXVector4FABinaryMath(node_type)) {
    return input_name == TfToken("in1") || input_name == TfToken("in2");
  }
  if (node_type == TfToken("ND_clamp_vector4")) {
    return input_name == TfToken("in") || input_name == TfToken("low") ||
           input_name == TfToken("high");
  }
  if (IsMaterialXTrueVector4UnaryMath(node_type)) {
    return input_name == TfToken("in");
  }
  if (node_type == TfToken("ND_invert_vector4")) {
    return input_name == TfToken("in") || input_name == TfToken("amount");
  }
  if (node_type == TfToken("ND_safepower_vector4")) {
    return input_name == TfToken("in1") || input_name == TfToken("in2");
  }
  return false;
}

bool IsMaterialXGuardedTrueVector4UnaryMath(const TfToken &node_type)
{
  return node_type == TfToken("ND_acos_vector4") || node_type == TfToken("ND_asin_vector4") ||
         node_type == TfToken("ND_ln_vector4") || node_type == TfToken("ND_sqrt_vector4");
}

GfVec4f MaterialXVector4DefaultValue(const TfToken &node_type, const TfToken &input_name)
{
  if ((node_type == TfToken("ND_ln_vector4") && input_name == TfToken("in")) ||
      input_name == TfToken("high") ||
      (node_type == TfToken("ND_invert_vector4") && input_name == TfToken("amount")) ||
      (node_type == TfToken("ND_safepower_vector4") && input_name == TfToken("in2")))
  {
    return GfVec4f(1.0f);
  }
  return GfVec4f(0.0f);
}

float MaterialXVector4FADefaultValue(const TfToken &node_type, const TfToken &input_name)
{
  if (input_name == TfToken("in2") &&
      (node_type == TfToken("ND_multiply_vector4FA") ||
       node_type == TfToken("ND_divide_vector4FA") ||
       node_type == TfToken("ND_modulo_vector4FA") ||
       node_type == TfToken("ND_power_vector4FA")))
  {
    return 1.0f;
  }
  return 0.0f;
}

bool ValidateMaterialXExactInputs(HdMaterialNodeSchema node_schema,
                                  const SdfPath &node_path,
                                  const std::unordered_set<TfToken, TfToken::HashFunctor> &allowed_inputs)
{
  if (const HdMaterialNodeParameterContainerSchema parameters = node_schema.GetParameters()) {
    for (const TfToken &param_name : parameters.GetNames()) {
      if (!allowed_inputs.contains(param_name)) {
        TF_RUNTIME_ERROR("MaterialX vector4 math input has unexpected parameter: %s.%s",
                         node_path.GetText(),
                         param_name.GetText());
        return false;
      }
    }
  }
  if (const HdMaterialConnectionVectorContainerSchema connections = node_schema.GetInputConnections()) {
    for (const TfToken &connection_name : connections.GetNames()) {
      if (!allowed_inputs.contains(connection_name)) {
        TF_RUNTIME_ERROR("MaterialX vector4 math input has unexpected connection: %s.%s",
                         node_path.GetText(),
                         connection_name.GetText());
        return false;
      }
    }
  }
  return true;
}

bool ValidateMaterialXInputType(const std::unordered_map<SdfPath, TfToken, SdfPath::Hash> &node_types,
                                HdMaterialNodeSchema node_schema,
                                const SdfPath &node_path,
                                const TfToken &node_type,
                                const TfToken &input_name,
                                const MaterialXEndpointType expected_type)
{
  const HdMaterialConnectionVectorContainerSchema connections = node_schema.GetInputConnections();
  if (connections) {
    const HdMaterialConnectionVectorSchema connection_vector = connections.Get(input_name);
    if (connection_vector) {
      if (connection_vector.GetNumElements() != 1) {
        TF_RUNTIME_ERROR("MaterialX vector4 math input has invalid connection arity: %s.%s",
                         node_path.GetText(),
                         input_name.GetText());
        return false;
      }
      const HdMaterialConnectionSchema connection = connection_vector.GetElement(0);
      const SdfPath upstream_path =
          connection.GetUpstreamNodePath() ?
              MaterialNodeNameToSdfPath(connection.GetUpstreamNodePath()->GetTypedValue(0.0f)) :
              SdfPath();
      const TfToken upstream_output = connection.GetUpstreamNodeOutputName() ?
                                          connection.GetUpstreamNodeOutputName()->GetTypedValue(0.0f) :
                                          TfToken();
      const auto type_it = node_types.find(upstream_path);
      if (type_it == node_types.end()) {
        TF_RUNTIME_ERROR("MaterialX vector4 math link has missing upstream node: %s.%s",
                         node_path.GetText(),
                         input_name.GetText());
        return false;
      }
      const MaterialXEndpointType upstream_type = MaterialXOutputType(type_it->second, upstream_output);
      if (upstream_type != expected_type) {
        TF_RUNTIME_ERROR(
            "MaterialX vector4 math link has wrong input type: %s.%s",
            node_path.GetText(),
            input_name.GetText());
        return false;
      }
      return true;
    }
  }

  const HdMaterialNodeParameterContainerSchema parameters = node_schema.GetParameters();
  if (parameters) {
    const HdMaterialNodeParameterSchema parameter = parameters.Get(input_name);
    if (parameter) {
      if (MaterialXParameterMatchesType(parameter, expected_type)) {
        return true;
      }
      TF_RUNTIME_ERROR(
          "MaterialX vector4 math input has missing or wrong-typed inputs: %s.%s",
          node_path.GetText(),
          input_name.GetText());
      return false;
    }
  }
  if (MaterialXVector4InputHasNodeDefDefault(node_type, input_name)) {
    return true;
  }
  TF_RUNTIME_ERROR(
      "MaterialX vector4 math input has missing or wrong-typed inputs: %s.%s",
      node_path.GetText(),
      input_name.GetText());
  return false;
}

bool ValidateMaterialXOptionalInputType(
    const std::unordered_map<SdfPath, TfToken, SdfPath::Hash> &node_types,
    HdMaterialNodeSchema node_schema,
    const SdfPath &node_path,
    const TfToken &node_type,
    const TfToken &input_name,
    const MaterialXEndpointType expected_type)
{
  const HdMaterialConnectionVectorContainerSchema connections = node_schema.GetInputConnections();
  if (connections && connections.Get(input_name)) {
    return ValidateMaterialXInputType(
        node_types, node_schema, node_path, node_type, input_name, expected_type);
  }
  const HdMaterialNodeParameterContainerSchema parameters = node_schema.GetParameters();
  if (parameters && parameters.Get(input_name)) {
    return ValidateMaterialXInputType(
        node_types, node_schema, node_path, node_type, input_name, expected_type);
  }
  return true;
}

bool ValidateMaterialXNoise2DInputs(
    const std::unordered_map<SdfPath, TfToken, SdfPath::Hash> &node_types,
    HdMaterialNodeSchema node_schema,
    const SdfPath &node_path,
    const TfToken &node_type)
{
  if (!ValidateMaterialXExactInputs(
          node_schema,
          node_path,
          {TfToken("amplitude"), TfToken("pivot"), TfToken("texcoord")}))
  {
    return false;
  }
  if (!ValidateMaterialXOptionalInputType(node_types,
                                          node_schema,
                                          node_path,
                                          node_type,
                                          TfToken("pivot"),
                                          MaterialXEndpointType::Float) ||
      !ValidateMaterialXOptionalInputType(node_types,
                                          node_schema,
                                          node_path,
                                          node_type,
                                          TfToken("texcoord"),
                                          MaterialXEndpointType::Vector2))
  {
    return false;
  }
  const MaterialXEndpointType amplitude_type = node_type == TfToken("ND_noise2d_color3") ?
                                                   MaterialXEndpointType::Vector3 :
                                                   MaterialXEndpointType::Float;
  return ValidateMaterialXOptionalInputType(node_types,
                                            node_schema,
                                            node_path,
                                            node_type,
                                            TfToken("amplitude"),
                                            amplitude_type);
}

bool ValidateMaterialXProducerInputs(
    const std::unordered_map<SdfPath, TfToken, SdfPath::Hash> &node_types,
    HdMaterialNodeSchema node_schema,
    const SdfPath &node_path,
    const TfToken &node_type,
    const MaterialXInputTypeMap &input_types)
{
  std::unordered_set<TfToken, TfToken::HashFunctor> allowed_inputs;
  for (const auto &[input_name, input_type] : input_types) {
    allowed_inputs.insert(input_name);
  }
  if (!ValidateMaterialXExactInputs(node_schema, node_path, allowed_inputs)) {
    return false;
  }
  for (const auto &[input_name, input_type] : input_types) {
    if (!ValidateMaterialXInputType(node_types, node_schema, node_path, node_type, input_name, input_type)) {
      return false;
    }
  }
  return true;
}

bool ValidateMaterialXFiniteLiteralInputs(
    HdMaterialNodeSchema node_schema,
    const SdfPath &node_path,
    const std::unordered_set<TfToken, TfToken::HashFunctor> &input_names)
{
  const HdMaterialNodeParameterContainerSchema parameters = node_schema.GetParameters();
  if (!parameters) {
    return true;
  }
  for (const TfToken &input_name : input_names) {
    const HdMaterialNodeParameterSchema parameter = parameters.Get(input_name);
    if (!parameter || !parameter.GetValue()) {
      continue;
    }
    const VtValue value = parameter.GetValue()->GetValue(0.0f);
    bool finite = true;
    if (value.IsHolding<float>()) {
      finite = std::isfinite(value.UncheckedGet<float>());
    }
    else if (value.IsHolding<GfVec2f>()) {
      const GfVec2f vector = value.UncheckedGet<GfVec2f>();
      finite = std::isfinite(vector[0]) && std::isfinite(vector[1]);
    }
    else if (value.IsHolding<GfVec3f>()) {
      const GfVec3f vector = value.UncheckedGet<GfVec3f>();
      finite = std::isfinite(vector[0]) && std::isfinite(vector[1]) && std::isfinite(vector[2]);
    }
    if (!finite) {
      TF_RUNTIME_ERROR("MaterialX vector2/vector3 scalar-broadcast input is non-finite: %s.%s",
                       node_path.GetText(),
                       input_name.GetText());
      return false;
    }
  }
  return true;
}

bool ValidateMaterialXVector4InputTypes(HdMaterialNodeContainerSchema node_schemas)
{
  std::unordered_map<SdfPath, TfToken, SdfPath::Hash> node_types;
  for (const TfToken &node_name : node_schemas.GetNames()) {
    const HdMaterialNodeSchema node_schema = node_schemas.Get(node_name);
    const TfToken node_type = node_schema.GetNodeIdentifier() ?
                                  node_schema.GetNodeIdentifier()->GetTypedValue(0.0f) :
                                  TfToken();
    node_types.emplace(MaterialNodeNameToSdfPath(node_name), node_type);
  }

  for (const TfToken &node_name : node_schemas.GetNames()) {
    const HdMaterialNodeSchema node_schema = node_schemas.Get(node_name);
    const SdfPath node_path = MaterialNodeNameToSdfPath(node_name);
    const auto type_it = node_types.find(node_path);
    if (type_it == node_types.end()) {
      continue;
    }
    const TfToken &node_type = type_it->second;
    MaterialXInputTypeMap supported_inputs;
    if (MaterialXSupportedProducerInputTypes(node_type, &supported_inputs)) {
      if (!ValidateMaterialXProducerInputs(
              node_types, node_schema, node_path, node_type, supported_inputs))
      {
        return false;
      }
      if (IsMaterialXVector23FASafeArithmetic(node_type) &&
          !ValidateMaterialXFiniteLiteralInputs(
              node_schema, node_path, {TfToken("in1"), TfToken("in2")}))
      {
        return false;
      }
    }
    if (IsMaterialXNoise2D(node_type) &&
        !ValidateMaterialXNoise2DInputs(node_types, node_schema, node_path, node_type))
    {
      return false;
    }
    if (node_type == TfToken("ND_constant_integer")) {
      int value = 0;
      if (!MaterialXIntegerLiteralParameter(
              node_schema.GetParameters(), TfToken("value"), &value) ||
          !MaterialXIntegerIsExactlyRepresentableAsFloat(value))
      {
        TF_RUNTIME_ERROR("MaterialX constant integer is not exactly representable by Cycles Value");
        return false;
      }
    }
    if (node_type == TfToken("ND_add_integer") || node_type == TfToken("ND_subtract_integer") ||
        node_type == TfToken("ND_floor_integer") || node_type == TfToken("ND_ceil_integer") ||
        node_type == TfToken("ND_round_integer"))
    {
      const HdMaterialConnectionVectorContainerSchema connections =
          node_schema.GetInputConnections();
      const bool has_links = MaterialXHasInputConnection(connections, TfToken("in")) ||
                             MaterialXHasInputConnection(connections, TfToken("in1")) ||
                             MaterialXHasInputConnection(connections, TfToken("in2"));
      if (!has_links) {
        int result = 0;
        if (!MaterialXIntegerLiteralResult(
                node_type, node_schema.GetParameters(), connections, &result) ||
            !MaterialXIntegerIsExactlyRepresentableAsFloat(result))
        {
          TF_RUNTIME_ERROR(
              "MaterialX integer literal result is outside the exact Cycles Value range");
          return false;
        }
      }
    }
    if (IsMaterialXVector4FABinaryMath(node_type)) {
      if (!ValidateMaterialXExactInputs(node_schema,
                                        node_path,
                                        {TfToken("in1"), TfToken("in2")}))
      {
        return false;
      }
      if (!ValidateMaterialXInputType(node_types,
                                      node_schema,
                                      node_path,
                                      node_type,
                                      TfToken("in1"),
                                      MaterialXEndpointType::Vector4) ||
          !ValidateMaterialXInputType(node_types,
                                      node_schema,
                                      node_path,
                                      node_type,
                                      TfToken("in2"),
                                      MaterialXEndpointType::Float))
      {
        return false;
      }
    }
    else if (IsMaterialXTrueVector4UnaryMath(node_type)) {
      if (!ValidateMaterialXExactInputs(node_schema, node_path, {TfToken("in")})) {
        return false;
      }
      if (IsMaterialXGuardedTrueVector4UnaryMath(node_type)) {
        const HdMaterialConnectionVectorContainerSchema connections = node_schema.GetInputConnections();
        if (connections && connections.Get(TfToken("in"))) {
          TF_RUNTIME_ERROR("MaterialX vector4 guarded unary input is unverifiable: %s",
                           node_type.GetText());
          return false;
        }
      }
      if (!ValidateMaterialXInputType(node_types,
                                      node_schema,
                                      node_path,
                                      node_type,
                                      TfToken("in"),
                                      MaterialXEndpointType::Vector4))
      {
        return false;
      }
    }
    else if (node_type == TfToken("ND_invert_vector4") || node_type == TfToken("ND_safepower_vector4")) {
      const TfToken first_input = node_type == TfToken("ND_invert_vector4") ? TfToken("in") : TfToken("in1");
      const TfToken second_input = node_type == TfToken("ND_invert_vector4") ? TfToken("amount") : TfToken("in2");
      if (!ValidateMaterialXExactInputs(node_schema, node_path, {first_input, second_input})) {
        return false;
      }
      if (!ValidateMaterialXInputType(node_types,
                                      node_schema,
                                      node_path,
                                      node_type,
                                      first_input,
                                      MaterialXEndpointType::Vector4) ||
          !ValidateMaterialXInputType(node_types,
                                      node_schema,
                                      node_path,
                                      node_type,
                                      second_input,
                                      MaterialXEndpointType::Vector4))
      {
        return false;
      }
    }
  }
  return true;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
