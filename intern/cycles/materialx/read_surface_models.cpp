/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {


/* The standard_surface -> UsdPreviewSurface / -> gltf_pbr translation
 * rewrites and the ND_open_pbr_anisotropy vector2 helper. The rewrite
 * bodies and the anisotropy branch move verbatim from usdshade_reader.cpp;
 * the typed color3/float/vector3/vector2 chains dispatch here through the
 * registry, and every other typed chain reproduces its tail rejection. */
constexpr const char *standard_surface_to_usd_id = "ND_standard_surface_to_UsdPreviewSurface";
constexpr const char *standard_surface_to_gltf_pbr_id = "ND_standard_surface_to_gltf_pbr";
constexpr const char *open_pbr_anisotropy_id = "ND_open_pbr_anisotropy";
/* Ids the rewrites synthesize operand nodes against (the same file-scope
 * spellings as the main reader; those families own their branches). */
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *convert_float_vector3_id = "ND_convert_float_vector3";
constexpr const char *divide_float_id = "ND_divide_float";
constexpr const char *dotproduct_vector3_id = "ND_dotproduct_vector3";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *multiply_color3_fa_id = "ND_multiply_color3FA";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *multiply_vector3_fa_id = "ND_multiply_vector3FA";
constexpr const char *subtract_vector3_fa_id = "ND_subtract_vector3FA";

/* Exact MaterialX standard_surface_to_open_pbr.mtlx, all36 named outputs.
 * Source target/input opinions remain authored; emit only the selected SDK DAG. */
bool read_standard_surface_to_gltf_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = standard_surface_to_gltf_pbr_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"base_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_rotation", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_roughness", Type::Float, make_float3(0.2f, 0.2f, 0.2f)},
      {"transmission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"sheen_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"coat", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_roughness", Type::Float, make_float3(0.1f, 0.1f, 0.1f)},
      {"emission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_color_out", Type::Color3, nullptr},
      {"metallic_out", Type::Float, nullptr},
      {"roughness_out", Type::Float, nullptr},
      {"anisotropy_strength_out", Type::Float, nullptr},
      {"anisotropy_rotation_out", Type::Float, nullptr},
      {"transmission_out", Type::Float, nullptr},
      {"thickness_out", Type::Float, nullptr},
      {"attenuation_color_out", Type::Color3, nullptr},
      {"sheen_color_out", Type::Color3, nullptr},
      {"sheen_roughness_out", Type::Float, nullptr},
      {"clearcoat_out", Type::Float, nullptr},
      {"clearcoat_roughness_out", Type::Float, nullptr},
      {"emissive_out", Type::Color3, nullptr},
  };
  const OutputSpec *selected = nullptr;
  for (const auto &spec : output_specs) {
    if (output_name == spec.name) {
      selected = &spec;
      break;
    }
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!selected || !output ||
      (selected->type == Type::Float && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (selected->type == Type::Color3 &&
       (output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
        !output.GetAttr().GetColorSpace().IsEmpty())) ||
      (selected->type == Type::Boolean && output.GetTypeName() != pxr::SdfValueTypeNames->Bool))
  {
    core_set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float, local_color4, local_boolean;
  auto *floats = emitted_float_shaders ? emitted_float_shaders : &local_float;
  auto *colors4 = emitted_color4_shaders ? emitted_color4_shaders : &local_color4;
  auto *booleans = emitted_boolean_shaders ? emitted_boolean_shaders : &local_boolean;
  const auto read_operand = [&](const char *name) {
    const InputSpec *spec = nullptr;
    for (const auto &entry : input_specs) {
      if (string(name) == entry.name) {
        spec = &entry;
        break;
      }
    }
    if (!spec) {
      core_set_error(error_message, nodedef + " has unknown SDK operand");
      return false;
    }
    const auto value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = spec->type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                spec->type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Bool;
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (spec->type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        core_set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (spec->type == Type::Float)
        operands.inputs[name] = spec->fallback.x;
      else if (spec->type == Type::Color3)
        operands.color3_inputs[name] = spec->fallback;
      else
        operands.int_inputs[name] = spec->fallback.x != 0.0f ? 1 : 0;
      return true;
    }
    if (spec->type == Type::Float) {
      return core_read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                floats,
                                colors4,
                                depth + 1,
                                error_message);
    }
    if (spec->type == Type::Color3) {
      return core_read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 colors4,
                                 depth + 1,
                                 error_message);
    }
    if (value.HasConnectedSource()) {
      Link link;
      if (!core_read_boolean_output(
              value, graph, &link, active_shaders, booleans, depth + 1, error_message))
        return false;
      operands.links[name] = link;
      return true;
    }
    bool literal;
    if (!value.Get(&literal)) {
      core_set_error(error_message,
                nodedef + " requires literal or connected boolean input '" + name + "'");
      return false;
    }
    operands.int_inputs[name] = literal ? 1 : 0;
    return true;
  };
  const auto copy = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end())
      node.links[port] = link->second;
    else if (type == Type::Float)
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.inputs.find(name);
      if (operand_value != operands.inputs.end()) {
        node.inputs[port] = operand_value->second;
      }
    }
    else if (type == Type::Color3)
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.color3_inputs.find(name);
      if (operand_value != operands.color3_inputs.end()) {
        node.color3_inputs[port] = operand_value->second;
      }
    }
    else
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.int_inputs.find(name);
      if (operand_value != operands.int_inputs.end()) {
        node.int_inputs[port] = operand_value->second;
      }
    }
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = core_unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (output_name == "base_color_out") {
    if (!read_operand("transmission") || !read_operand("transmission_depth") ||
        !read_operand("transmission_color") || !read_operand("coat_color") ||
        !read_operand("base_color") || !read_operand("base") || !read_operand("coat"))
      return false;
    Node node_transmissionBaseColor;
    copy(node_transmissionBaseColor, "value1", "transmission_depth", Type::Float);
    node_transmissionBaseColor.inputs["value2"] = 0.0f;
    node_transmissionBaseColor.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(node_transmissionBaseColor, "in2", "transmission_color", Type::Color3);
    const Link link_transmissionBaseColor = emit(
        node_transmissionBaseColor, "ND_ifgreater_color3", "transmissionBaseColor", Type::Color3);
    Node node_coatColorVector;
    copy(node_coatColorVector, "in", "coat_color", Type::Color3);
    const Link link_coatColorVector = emit(
        node_coatColorVector, "ND_convert_color3_vector3", "coatColorVector", Type::Vector3);
    Node node_hasCoatColor;
    node_hasCoatColor.links["in1"] = link_coatColorVector;
    node_hasCoatColor.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_hasCoatColor = emit(
        node_hasCoatColor, "ND_dotproduct_vector3", "hasCoatColor", Type::Float);
    Node node_scaledBaseColor;
    copy(node_scaledBaseColor, "in1", "base_color", Type::Color3);
    copy(node_scaledBaseColor, "in2", "base", Type::Float);
    const Link link_scaledBaseColor = emit(
        node_scaledBaseColor, "ND_multiply_color3FA", "scaledBaseColor", Type::Color3);
    Node node_coatAttenuation;
    copy(node_coatAttenuation, "fg", "coat_color", Type::Color3);
    node_coatAttenuation.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(node_coatAttenuation, "mix", "coat", Type::Float);
    const Link link_coatAttenuation = emit(
        node_coatAttenuation, "ND_mix_color3", "coatAttenuation", Type::Color3);
    Node node_mixedBaseColor;
    node_mixedBaseColor.links["in1"] = link_scaledBaseColor;
    node_mixedBaseColor.links["in2"] = link_coatAttenuation;
    const Link link_mixedBaseColor = emit(
        node_mixedBaseColor, "ND_multiply_color3", "mixedBaseColor", Type::Color3);
    Node node_baseColor;
    node_baseColor.links["value1"] = link_hasCoatColor;
    node_baseColor.inputs["value2"] = 0.0f;
    node_baseColor.links["in1"] = link_scaledBaseColor;
    node_baseColor.links["in2"] = link_mixedBaseColor;
    const Link link_baseColor = emit(
        node_baseColor, "ND_ifequal_color3", "baseColor", Type::Color3);
    Node node_base_color;
    copy(node_base_color, "value1", "transmission", Type::Float);
    node_base_color.inputs["value2"] = 0.0f;
    node_base_color.links["in1"] = link_transmissionBaseColor;
    node_base_color.links["in2"] = link_baseColor;
    const Link link_base_color = emit(
        node_base_color, "ND_ifgreater_color3", "base_color", Type::Color3);
    *result = link_base_color;
    return true;
  }
  if (output_name == "metallic_out") {
    if (!read_operand("metalness"))
      return false;
    Node node_metallic;
    copy(node_metallic, "in", "metalness", Type::Float);
    const Link link_metallic = emit(node_metallic, "ND_dot_float", "metallic", Type::Float);
    *result = link_metallic;
    return true;
  }
  if (output_name == "roughness_out") {
    if (!read_operand("specular_roughness") || !read_operand("specular_anisotropy"))
      return false;
    Node node_roughness_anisotropy;
    copy(node_roughness_anisotropy, "roughness", "specular_roughness", Type::Float);
    copy(node_roughness_anisotropy, "anisotropy", "specular_anisotropy", Type::Float);
    const Link link_roughness_anisotropy = emit(node_roughness_anisotropy,
                                                "ND_roughness_anisotropy",
                                                "roughness_anisotropy",
                                                Type::Vector2);
    Node node_separate_roughness;
    node_separate_roughness.links["in"] = link_roughness_anisotropy;
    node_separate_roughness.name = core_unique_node_name(
        *graph,
        source.GetPrim().GetName().GetString() + "." + output_name + ".separate_roughness",
        path + "." + output_name + ".separate_roughness");
    node_separate_roughness.nodedef = "ND_separate2_vector2";
    node_separate_roughness.outputs["outx"] = Type::Float;
    node_separate_roughness.outputs["outy"] = Type::Float;
    const string name_separate_roughness = node_separate_roughness.name;
    graph->nodes.push_back(std::move(node_separate_roughness));
    Node node_roughness;
    node_roughness.links["in"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_roughness = emit(node_roughness, "ND_sqrt_float", "roughness", Type::Float);
    *result = link_roughness;
    return true;
  }
  if (output_name == "anisotropy_strength_out") {
    if (!read_operand("specular_roughness") || !read_operand("specular_anisotropy"))
      return false;
    Node node_roughness_anisotropy;
    copy(node_roughness_anisotropy, "roughness", "specular_roughness", Type::Float);
    copy(node_roughness_anisotropy, "anisotropy", "specular_anisotropy", Type::Float);
    const Link link_roughness_anisotropy = emit(node_roughness_anisotropy,
                                                "ND_roughness_anisotropy",
                                                "roughness_anisotropy",
                                                Type::Vector2);
    Node node_separate_roughness;
    node_separate_roughness.links["in"] = link_roughness_anisotropy;
    node_separate_roughness.name = core_unique_node_name(
        *graph,
        source.GetPrim().GetName().GetString() + "." + output_name + ".separate_roughness",
        path + "." + output_name + ".separate_roughness");
    node_separate_roughness.nodedef = "ND_separate2_vector2";
    node_separate_roughness.outputs["outx"] = Type::Float;
    node_separate_roughness.outputs["outy"] = Type::Float;
    const string name_separate_roughness = node_separate_roughness.name;
    graph->nodes.push_back(std::move(node_separate_roughness));
    Node node_denumerator;
    node_denumerator.inputs["in1"] = 1.0f;
    node_denumerator.links["in2"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_denumerator = emit(
        node_denumerator, "ND_subtract_float", "denumerator", Type::Float);
    Node node_numerator;
    node_numerator.links["in1"] = Link{name_separate_roughness, "outx", Type::Float};
    node_numerator.links["in2"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_numerator = emit(
        node_numerator, "ND_subtract_float", "numerator", Type::Float);
    Node node_anisotropy_sq;
    node_anisotropy_sq.links["in1"] = link_numerator;
    node_anisotropy_sq.links["in2"] = link_denumerator;
    const Link link_anisotropy_sq = emit(
        node_anisotropy_sq, "ND_divide_float", "anisotropy_sq", Type::Float);
    Node node_anisotropy;
    node_anisotropy.links["in"] = link_anisotropy_sq;
    const Link link_anisotropy = emit(node_anisotropy, "ND_sqrt_float", "anisotropy", Type::Float);
    Node node_anisotropy_strength;
    node_anisotropy_strength.inputs["value1"] = 0.0f;
    node_anisotropy_strength.links["value2"] = link_denumerator;
    node_anisotropy_strength.inputs["in1"] = 0.0f;
    node_anisotropy_strength.links["in2"] = link_anisotropy;
    const Link link_anisotropy_strength = emit(
        node_anisotropy_strength, "ND_ifgreatereq_float", "anisotropy_strength", Type::Float);
    *result = link_anisotropy_strength;
    return true;
  }
  if (output_name == "anisotropy_rotation_out") {
    if (!read_operand("specular_rotation"))
      return false;
    Node node_negativeTwoPI;
    node_negativeTwoPI.inputs["value"] = -6.283f;
    const Link link_negativeTwoPI = emit(
        node_negativeTwoPI, "ND_constant_float", "negativeTwoPI", Type::Float);
    Node node_anisotropy_rotation;
    copy(node_anisotropy_rotation, "in1", "specular_rotation", Type::Float);
    node_anisotropy_rotation.links["in2"] = link_negativeTwoPI;
    const Link link_anisotropy_rotation = emit(
        node_anisotropy_rotation, "ND_multiply_float", "anisotropy_rotation", Type::Float);
    *result = link_anisotropy_rotation;
    return true;
  }
  if (output_name == "transmission_out") {
    if (!read_operand("transmission"))
      return false;
    Node node_transmission;
    copy(node_transmission, "in", "transmission", Type::Float);
    const Link link_transmission = emit(
        node_transmission, "ND_dot_float", "transmission", Type::Float);
    *result = link_transmission;
    return true;
  }
  if (output_name == "thickness_out") {
    if (!read_operand("transmission_depth"))
      return false;
    Node node_thickness;
    copy(node_thickness, "in", "transmission_depth", Type::Float);
    const Link link_thickness = emit(node_thickness, "ND_dot_float", "thickness", Type::Float);
    *result = link_thickness;
    return true;
  }
  if (output_name == "attenuation_color_out") {
    if (!read_operand("transmission") || !read_operand("transmission_depth") ||
        !read_operand("transmission_color"))
      return false;
    Node node_transmissionAttenuationColor;
    copy(node_transmissionAttenuationColor, "value1", "transmission_depth", Type::Float);
    node_transmissionAttenuationColor.inputs["value2"] = 0.0f;
    copy(node_transmissionAttenuationColor, "in1", "transmission_color", Type::Color3);
    node_transmissionAttenuationColor.color3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_transmissionAttenuationColor = emit(node_transmissionAttenuationColor,
                                                        "ND_ifgreater_color3",
                                                        "transmissionAttenuationColor",
                                                        Type::Color3);
    Node node_attenuation_color;
    copy(node_attenuation_color, "value1", "transmission", Type::Float);
    node_attenuation_color.inputs["value2"] = 0.0f;
    node_attenuation_color.links["in1"] = link_transmissionAttenuationColor;
    node_attenuation_color.color3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_attenuation_color = emit(
        node_attenuation_color, "ND_ifgreater_color3", "attenuation_color", Type::Color3);
    *result = link_attenuation_color;
    return true;
  }
  if (output_name == "sheen_color_out") {
    if (!read_operand("sheen_color") || !read_operand("sheen"))
      return false;
    Node node_sheen_color;
    copy(node_sheen_color, "in1", "sheen_color", Type::Color3);
    copy(node_sheen_color, "in2", "sheen", Type::Float);
    const Link link_sheen_color = emit(
        node_sheen_color, "ND_multiply_color3FA", "sheen_color", Type::Color3);
    *result = link_sheen_color;
    return true;
  }
  if (output_name == "sheen_roughness_out") {
    if (!read_operand("sheen") || !read_operand("sheen_roughness"))
      return false;
    Node node_sheen_roughness;
    copy(node_sheen_roughness, "value1", "sheen", Type::Float);
    node_sheen_roughness.inputs["value2"] = 0.0f;
    copy(node_sheen_roughness, "in1", "sheen_roughness", Type::Float);
    node_sheen_roughness.inputs["in2"] = 0.0f;
    const Link link_sheen_roughness = emit(
        node_sheen_roughness, "ND_ifgreater_float", "sheen_roughness", Type::Float);
    *result = link_sheen_roughness;
    return true;
  }
  if (output_name == "clearcoat_out") {
    if (!read_operand("coat_color") || !read_operand("coat"))
      return false;
    Node node_coatColorVector;
    copy(node_coatColorVector, "in", "coat_color", Type::Color3);
    const Link link_coatColorVector = emit(
        node_coatColorVector, "ND_convert_color3_vector3", "coatColorVector", Type::Vector3);
    Node node_hasCoatColor;
    node_hasCoatColor.links["in1"] = link_coatColorVector;
    node_hasCoatColor.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_hasCoatColor = emit(
        node_hasCoatColor, "ND_dotproduct_vector3", "hasCoatColor", Type::Float);
    Node node_coatColorScaled;
    copy(node_coatColorScaled, "in1", "coat_color", Type::Color3);
    copy(node_coatColorScaled, "in2", "coat", Type::Float);
    const Link link_coatColorScaled = emit(
        node_coatColorScaled, "ND_multiply_color3FA", "coatColorScaled", Type::Color3);
    Node node_coatColorScaledVector;
    node_coatColorScaledVector.links["in"] = link_coatColorScaled;
    const Link link_coatColorScaledVector = emit(node_coatColorScaledVector,
                                                 "ND_convert_color3_vector3",
                                                 "coatColorScaledVector",
                                                 Type::Vector3);
    Node node_constantOneThird;
    node_constantOneThird.inputs["in1"] = 1.0f;
    node_constantOneThird.inputs["in2"] = 3.0f;
    const Link link_constantOneThird = emit(
        node_constantOneThird, "ND_divide_float", "constantOneThird", Type::Float);
    Node node_constantOneThirdVector;
    node_constantOneThirdVector.links["in"] = link_constantOneThird;
    const Link link_constantOneThirdVector = emit(node_constantOneThirdVector,
                                                  "ND_convert_float_vector3",
                                                  "constantOneThirdVector",
                                                  Type::Vector3);
    Node node_weightedCoat;
    node_weightedCoat.links["in1"] = link_coatColorScaledVector;
    node_weightedCoat.links["in2"] = link_constantOneThirdVector;
    const Link link_weightedCoat = emit(
        node_weightedCoat, "ND_dotproduct_vector3", "weightedCoat", Type::Float);
    Node node_clearcoat;
    node_clearcoat.links["value1"] = link_hasCoatColor;
    node_clearcoat.inputs["value2"] = 0.0f;
    copy(node_clearcoat, "in1", "coat", Type::Float);
    node_clearcoat.links["in2"] = link_weightedCoat;
    const Link link_clearcoat = emit(node_clearcoat, "ND_ifequal_float", "clearcoat", Type::Float);
    *result = link_clearcoat;
    return true;
  }
  if (output_name == "clearcoat_roughness_out") {
    if (!read_operand("coat_roughness"))
      return false;
    Node node_clearcoat_roughness;
    copy(node_clearcoat_roughness, "in", "coat_roughness", Type::Float);
    const Link link_clearcoat_roughness = emit(
        node_clearcoat_roughness, "ND_dot_float", "clearcoat_roughness", Type::Float);
    *result = link_clearcoat_roughness;
    return true;
  }
  if (output_name == "emissive_out") {
    if (!read_operand("emission_color") || !read_operand("emission"))
      return false;
    Node node_emissive;
    copy(node_emissive, "in1", "emission_color", Type::Color3);
    copy(node_emissive, "in2", "emission", Type::Float);
    const Link link_emissive = emit(
        node_emissive, "ND_multiply_color3FA", "emissive", Type::Color3);
    *result = link_emissive;
    return true;
  }
  core_set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

/* Exact MaterialX 1.39 standard_surface_to_usd.mtlx named-output expansion.
 * Called inside the typed reader's active-shader/depth guard. Only operands
 * used by the selected output are read; authored graphs remain unchanged. */
bool read_standard_surface_to_usd_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = standard_surface_to_usd_id;
  const string path = source.GetPath().GetString();
  const bool color = output_name == "diffuseColor_out" || output_name == "emissiveColor_out";
  const bool vector = output_name == "normal_out";
  const char *identity_input = output_name == "metallic_out"           ? "metalness" :
                               output_name == "roughness_out"          ? "specular_roughness" :
                               output_name == "clearcoatRoughness_out" ? "coat_roughness" :
                               output_name == "ior_out"                ? "specular_IOR" :
                                                                         nullptr;
  if (!color && !vector && !identity_input && output_name != "clearcoat_out" &&
      output_name != "opacity_out")
  {
    core_set_error(error_message, nodedef + " has unsupported output '" + output_name + "'");
    return false;
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!output || (color && output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) ||
      (vector && !core_is_usd_vector3_type(output.GetTypeName())) ||
      (!color && !vector && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (color && !output.GetAttr().GetColorSpace().IsEmpty()))
  {
    core_set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float_shaders;
  std::unordered_map<string, string> local_color4_shaders;
  auto *float_shaders = emitted_float_shaders ? emitted_float_shaders : &local_float_shaders;
  auto *color4_shaders = emitted_color4_shaders ? emitted_color4_shaders : &local_color4_shaders;
  const auto read_operand = [&](const char *name, const Type type, const float3 fallback) {
    const pxr::UsdShadeInput value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    core_is_usd_vector3_type(value.GetTypeName());
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        core_set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    /* Missing/typed-unvalued ports use SDK defaults; explicit blocks do not. */
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (type == Type::Float) {
        operands.inputs[name] = fallback.x;
      }
      else if (type == Type::Color3) {
        operands.color3_inputs[name] = fallback;
      }
      else {
        operands.vector3_inputs[name] = fallback;
      }
      return true;
    }
    if (type == Type::Float) {
      return core_read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                float_shaders,
                                color4_shaders,
                                depth + 1,
                                error_message);
    }
    if (type == Type::Color3) {
      return core_read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 color4_shaders,
                                 depth + 1,
                                 error_message);
    }
    return core_read_vector3_operand(
        source, nodedef, name, graph, &operands, active_shaders, depth + 1, error_message);
  };
  const auto scalar = [&](const char *name, const float fallback) {
    return read_operand(name, Type::Float, make_float3(fallback, fallback, fallback));
  };
  const auto color_input = [&](const char *name, const float fallback) {
    return read_operand(name, Type::Color3, make_float3(fallback, fallback, fallback));
  };
  const auto copy_operand = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end()) {
      node.links[port] = link->second;
    }
    else if (type == Type::Float) {
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.inputs.find(name);
      if (operand_value != operands.inputs.end()) {
        node.inputs[port] = operand_value->second;
      }
    }
    }
    else if (type == Type::Color3) {
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.color3_inputs.find(name);
      if (operand_value != operands.color3_inputs.end()) {
        node.color3_inputs[port] = operand_value->second;
      }
    }
    }
    else {
      {
      /* Checked replacement for the raw map read: read_operand filled
       * every spec name before copy runs, so a miss is unreachable; it now
       * leaves the port at its downstream default instead of throwing. */
      const auto operand_value = operands.vector3_inputs.find(name);
      if (operand_value != operands.vector3_inputs.end()) {
        node.vector3_inputs[port] = operand_value->second;
      }
    }
    }
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = core_unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (identity_input) {
    const float fallback = output_name == "roughness_out"          ? 0.2f :
                           output_name == "clearcoatRoughness_out" ? 0.1f :
                           output_name == "ior_out"                ? 1.5f :
                                                                     0.0f;
    if (!scalar(identity_input, fallback)) {
      return false;
    }
    /* The existing graph TranslationPassthroughSpec covers these four exact
     * identities and validates/lowerers their named output unchanged. */
    Node identity;
    identity.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
    identity.nodedef = nodedef;
    copy_operand(identity, identity_input, identity_input, Type::Float);
    identity.outputs[output_name] = Type::Float;
    *result = {identity.name, output_name, Type::Float};
    graph->nodes.push_back(std::move(identity));
    return true;
  }
  if (color) {
    if (!scalar("coat", 0.0f) || !color_input("coat_color", 1.0f)) {
      return false;
    }
    const bool diffuse = output_name == "diffuseColor_out";
    if (diffuse ? (!scalar("base", 1.0f) || !color_input("base_color", 0.8f) ||
                   !scalar("subsurface", 0.0f) || !color_input("subsurface_color", 1.0f)) :
                  (!scalar("emission", 0.0f) || !color_input("emission_color", 1.0f)))
    {
      return false;
    }
    Node scaled;
    copy_operand(scaled, "in1", diffuse ? "base_color" : "emission_color", Type::Color3);
    copy_operand(scaled, "in2", diffuse ? "base" : "emission", Type::Float);
    Link surface = emit(scaled,
                        multiply_color3_fa_id,
                        diffuse ? "scaledBaseColor" : "scaledEmissionColor",
                        Type::Color3);
    if (diffuse) {
      Node base_subsurface;
      copy_operand(base_subsurface, "fg", "subsurface_color", Type::Color3);
      base_subsurface.links["bg"] = surface;
      copy_operand(base_subsurface, "mix", "subsurface", Type::Float);
      surface = emit(base_subsurface, mix_color3_id, "baseSubsurfaceColor", Type::Color3);
    }
    Node coat;
    copy_operand(coat, "fg", "coat_color", Type::Color3);
    coat.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy_operand(coat, "mix", "coat", Type::Float);
    const Link attenuation = emit(coat, mix_color3_id, "coatAttenuation", Type::Color3);
    Node final_color;
    final_color.links["in1"] = surface;
    final_color.links["in2"] = attenuation;
    *result = emit(
        final_color, multiply_color3_id, diffuse ? "diffuseColor" : "emissiveColor", Type::Color3);
    return true;
  }
  if (vector) {
    if (!read_operand("normal", Type::Vector3, make_float3(0.5f, 0.5f, 1.0f))) {
      return false;
    }
    Node bias;
    copy_operand(bias, "in1", "normal", Type::Vector3);
    bias.inputs["in2"] = 0.5f;
    const Link bias_link = emit(bias, subtract_vector3_fa_id, "biasNormal", Type::Vector3);
    Node normal;
    normal.links["in1"] = bias_link;
    normal.inputs["in2"] = 2.0f;
    *result = emit(normal, multiply_vector3_fa_id, "normal", Type::Vector3);
    return true;
  }
  const bool clearcoat = output_name == "clearcoat_out";
  if (clearcoat ? (!scalar("coat", 0.0f) || !color_input("coat_color", 1.0f)) :
                  !color_input("opacity", 1.0f))
  {
    return false;
  }
  /* Preserve the SDK 1 / 3 -> Float-to-Vector3 route and operation order;
   * these are component means, not luminance or clamped physical weights. */
  Node third;
  third.inputs["in1"] = 1.0f;
  third.inputs["in2"] = 3.0f;
  const Link third_link = emit(third, divide_float_id, "constantOneThird", Type::Float);
  Node third_vector;
  third_vector.links["in"] = third_link;
  const Link third_vector_link = emit(
      third_vector, convert_float_vector3_id, "constantOneThirdVector", Type::Vector3);
  Node color_vector;
  if (clearcoat) {
    Node scaled_coat;
    copy_operand(scaled_coat, "in1", "coat_color", Type::Color3);
    copy_operand(scaled_coat, "in2", "coat", Type::Float);
    color_vector.links["in"] = emit(
        scaled_coat, multiply_color3_fa_id, "scaledCoatColor", Type::Color3);
  }
  else {
    copy_operand(color_vector, "in", "opacity", Type::Color3);
  }
  const Link color_vector_link = emit(color_vector,
                                      convert_color3_vector3_id,
                                      clearcoat ? "coatColorVector" : "opacityVector",
                                      Type::Vector3);
  Node average;
  average.links["in1"] = color_vector_link;
  average.links["in2"] = third_vector_link;
  *result = emit(average, dotproduct_vector3_id, clearcoat ? "clearcoat" : "opacity", Type::Float);
  return true;
}

/* The vector2 chain's ND_open_pbr_anisotropy branch, with the chain's shared
 * node/result tail. */
bool read_open_pbr_anisotropy_vector2(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const int depth = ctx.depth;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;

  if (nodedef == open_pbr_anisotropy_id) {
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(error_message, "ND_open_pbr_anisotropy requires vector2 output 'out'");
      return false;
    }
    for (const char *name : {"roughness", "anisotropy"}) {
      const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
      if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(error_message,
                  "ND_open_pbr_anisotropy requires float input '" + string(name) + "'");
        return false;
      }
      if (value_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!core_read_float_output(value_input,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return false;
        }
        node.links[name] = link;
      }
      else {
        float value;
        if (!value_input.Get(&value) || !std::isfinite(value)) {
          core_set_error(error_message,
                    "ND_open_pbr_anisotropy requires literal finite or connected float input '" +
                        string(name) + "'");
          return false;
        }
        node.inputs[name] = value;
      }
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The typed chains' per-id branches for the three ids; every other typed
 * chain reproduces its tail rejection. */
bool read_surface_models(const pxr::UsdShadeShader &source,
                         const string &nodedef,
                         const string &shader_path,
                         const Type output_type,
                         const ReadContext &ctx,
                         Link *result)
{
  const bool anisotropy = nodedef == open_pbr_anisotropy_id;
  switch (output_type) {
    case Type::Color3:
      /* The color3 chain's gltf arm, conditional usd arm and the chain's
       * translation-output rejection the conditional fell through to. */
      if (nodedef == standard_surface_to_gltf_pbr_id) {
        return read_standard_surface_to_gltf_output(source,
                                                    *ctx.source_output,
                                                    ctx.graph,
                                                    result,
                                                    ctx.active_shaders,
                                                    ctx.color_float_emitted_shaders,
                                                    ctx.emitted_color4_shaders,
                                                    nullptr,
                                                    ctx.depth,
                                                    ctx.error_message);
      }
      if (nodedef == standard_surface_to_usd_id &&
          (*ctx.source_output == "diffuseColor_out" || *ctx.source_output == "emissiveColor_out"))
      {
        return read_standard_surface_to_usd_output(source,
                                                   *ctx.source_output,
                                                   ctx.graph,
                                                   result,
                                                   ctx.active_shaders,
                                                   ctx.color_float_emitted_shaders,
                                                   ctx.emitted_color4_shaders,
                                                   ctx.depth,
                                                   ctx.error_message);
      }
      if (nodedef == standard_surface_to_usd_id) {
        core_set_error(ctx.error_message,
                       nodedef + " output '" + *ctx.source_output +
                           "' is not an exact supported translation passthrough");
        return false;
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      /* The float chain's gltf and usd arms (dispatched before the chain's
       * recorded section; they did not record a memo entry). */
      if (nodedef == standard_surface_to_gltf_pbr_id) {
        return read_standard_surface_to_gltf_output(source,
                                                    *ctx.source_output,
                                                    ctx.graph,
                                                    result,
                                                    ctx.active_shaders,
                                                    ctx.float_emitted_shaders,
                                                    ctx.emitted_color4_shaders,
                                                    nullptr,
                                                    ctx.depth,
                                                    ctx.error_message);
      }
      if (nodedef == standard_surface_to_usd_id) {
        /* Expanded computed outputs use "out" rather than the USD named
         * port. Do not cache them in the chain's memo: its lookup
         * reconstructs the USD output name. Existing upstream typed caches
         * remain available. */
        return read_standard_surface_to_usd_output(source,
                                                   *ctx.source_output,
                                                   ctx.graph,
                                                   result,
                                                   ctx.active_shaders,
                                                   ctx.float_emitted_shaders,
                                                   ctx.emitted_color4_shaders,
                                                   ctx.depth,
                                                   ctx.error_message);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      /* The vector3 chain's conditional usd arm. */
      if (nodedef == standard_surface_to_usd_id) {
        if (*ctx.source_output != "normal_out") {
          core_set_error(ctx.error_message, nodedef + " requires vector3 output 'normal_out'");
          return false;
        }
        return read_standard_surface_to_usd_output(source,
                                                   *ctx.source_output,
                                                   ctx.graph,
                                                   result,
                                                   ctx.active_shaders,
                                                   nullptr,
                                                   nullptr,
                                                   ctx.depth,
                                                   ctx.error_message);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (anisotropy) {
        return read_open_pbr_anisotropy_vector2(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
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
    case Type::Boolean:
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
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

void register_surface_models_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_surface_models};
  for (const char *id :
       {standard_surface_to_usd_id, standard_surface_to_gltf_pbr_id, open_pbr_anisotropy_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
