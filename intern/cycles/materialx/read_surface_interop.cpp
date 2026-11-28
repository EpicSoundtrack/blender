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


/* The open_pbr_surface <-> standard_surface translation rewrites
 * (MaterialX 1.39 libraries/bxdf/translation/): each selected output of the
 * translation nodedef expands to the exact reference SDK DAG for that
 * output. The bodies move verbatim from usdshade_reader.cpp; the typed
 * boolean/color3/float chains dispatch here through the registry. The
 * reader-side membership gate is_translation_nodedef() stays in
 * usdshade_reader.cpp (the shared multi-output-source gate reads it). */
constexpr const char *open_pbr_to_standard_surface_id = "ND_open_pbr_surface_to_standard_surface";
constexpr const char *standard_surface_to_open_pbr_id = "ND_standard_surface_to_open_pbr_surface";
/* Ids the rewrites synthesize operand nodes against (the same file-scope
 * spellings as the main reader; those families own their branches). */
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *dot_boolean_id = "ND_dot_boolean";
constexpr const char *dot_color3_id = "ND_dot_color3";
constexpr const char *dot_float_id = "ND_dot_float";
constexpr const char *dotproduct_vector3_id = "ND_dotproduct_vector3";
constexpr const char *extract_color3_id = "ND_extract_color3";
constexpr const char *ifequal_color3_id = "ND_ifequal_color3";
constexpr const char *ifgreater_float_id = "ND_ifgreater_float";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *power_float_id = "ND_power_float";

bool read_open_pbr_to_standard_surface_output(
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
  const string nodedef = open_pbr_to_standard_surface_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base_weight", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"base_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"base_diffuse_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"base_metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_weight", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"specular_ior", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"specular_roughness_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_dispersion_scale", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"subsurface_radius", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_radius_scale", Type::Color3, make_float3(1.0f, 0.5f, 0.25f)},
      {"subsurface_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"fuzz_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"fuzz_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"fuzz_roughness", Type::Float, make_float3(0.5f, 0.5f, 0.5f)},
      {"coat_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"coat_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_roughness_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_ior", Type::Float, make_float3(1.6f, 1.6f, 1.6f)},
      {"coat_darkening", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"thin_film_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_thickness", Type::Float, make_float3(0.5f, 0.5f, 0.5f)},
      {"thin_film_ior", Type::Float, make_float3(1.4f, 1.4f, 1.4f)},
      {"emission_luminance", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"geometry_opacity", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"geometry_thin_walled", Type::Boolean, make_float3(0.0f, 0.0f, 0.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_out", Type::Float, nullptr},
      {"base_color_out", Type::Color3, nullptr},
      {"diffuse_roughness_out", Type::Float, nullptr},
      {"metalness_out", Type::Float, nullptr},
      {"specular_out", Type::Float, nullptr},
      {"specular_color_out", Type::Color3, nullptr},
      {"specular_roughness_out", Type::Float, nullptr},
      {"specular_IOR_out", Type::Float, nullptr},
      {"specular_anisotropy_out", Type::Float, nullptr},
      {"transmission_out", Type::Float, nullptr},
      {"transmission_color_out", Type::Color3, nullptr},
      {"transmission_depth_out", Type::Float, nullptr},
      {"transmission_scatter_out", Type::Color3, nullptr},
      {"transmission_scatter_anisotropy_out", Type::Float, nullptr},
      {"transmission_dispersion_out", Type::Float, nullptr},
      {"subsurface_out", Type::Float, nullptr},
      {"subsurface_color_out", Type::Color3, nullptr},
      {"subsurface_radius_out", Type::Color3, nullptr},
      {"subsurface_scale_out", Type::Float, nullptr},
      {"subsurface_anisotropy_out", Type::Float, nullptr},
      {"sheen_out", Type::Float, nullptr},
      {"sheen_color_out", Type::Color3, nullptr},
      {"sheen_roughness_out", Type::Float, nullptr},
      {"coat_out", Type::Float, nullptr},
      {"coat_color_out", Type::Color3, nullptr},
      {"coat_roughness_out", Type::Float, nullptr},
      {"coat_anisotropy_out", Type::Float, nullptr},
      {"coat_IOR_out", Type::Float, nullptr},
      {"coat_affect_roughness_out", Type::Float, nullptr},
      {"thin_film_thickness_out", Type::Float, nullptr},
      {"thin_film_IOR_out", Type::Float, nullptr},
      {"emission_out", Type::Float, nullptr},
      {"emission_color_out", Type::Color3, nullptr},
      {"opacity_out", Type::Color3, nullptr},
      {"thin_walled_out", Type::Boolean, nullptr},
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
  if (output_name == "base_out") {
    if (!read_operand("base_weight"))
      return false;
    Node node_base;
    copy(node_base, "in", "base_weight", Type::Float);
    const Link link_base = emit(node_base, "ND_dot_float", "base", Type::Float);
    *result = link_base;
    return true;
  }
  if (output_name == "base_color_out") {
    if (!read_operand("base_color") || !read_operand("coat_ior") ||
        !read_operand("specular_weight") || !read_operand("subsurface_color") ||
        !read_operand("subsurface_weight") || !read_operand("base_metalness") ||
        !read_operand("coat_weight") || !read_operand("coat_darkening"))
      return false;
    Node node_coat_ior_minus_one;
    copy(node_coat_ior_minus_one, "in1", "coat_ior", Type::Float);
    node_coat_ior_minus_one.inputs["in2"] = 1.0f;
    const Link link_coat_ior_minus_one = emit(
        node_coat_ior_minus_one, "ND_subtract_float", "coat_ior_minus_one", Type::Float);
    Node node_coat_ior_plus_one;
    node_coat_ior_plus_one.inputs["in1"] = 1.0f;
    copy(node_coat_ior_plus_one, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_plus_one = emit(
        node_coat_ior_plus_one, "ND_add_float", "coat_ior_plus_one", Type::Float);
    Node node_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0_sqrt.links["in1"] = link_coat_ior_minus_one;
    node_coat_ior_to_F0_sqrt.links["in2"] = link_coat_ior_plus_one;
    const Link link_coat_ior_to_F0_sqrt = emit(
        node_coat_ior_to_F0_sqrt, "ND_divide_float", "coat_ior_to_F0_sqrt", Type::Float);
    Node node_coat_ior_to_F0;
    node_coat_ior_to_F0.links["in1"] = link_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0.links["in2"] = link_coat_ior_to_F0_sqrt;
    const Link link_coat_ior_to_F0 = emit(
        node_coat_ior_to_F0, "ND_multiply_float", "coat_ior_to_F0", Type::Float);
    Node node_one_minus_coat_F0;
    node_one_minus_coat_F0.inputs["in1"] = 1.0f;
    node_one_minus_coat_F0.links["in2"] = link_coat_ior_to_F0;
    const Link link_one_minus_coat_F0 = emit(
        node_one_minus_coat_F0, "ND_subtract_float", "one_minus_coat_F0", Type::Float);
    Node node_coat_ior_sqr;
    copy(node_coat_ior_sqr, "in1", "coat_ior", Type::Float);
    copy(node_coat_ior_sqr, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_sqr = emit(
        node_coat_ior_sqr, "ND_multiply_float", "coat_ior_sqr", Type::Float);
    Node node_one_minus_coat_F0_over_eta2;
    node_one_minus_coat_F0_over_eta2.links["in1"] = link_one_minus_coat_F0;
    node_one_minus_coat_F0_over_eta2.links["in2"] = link_coat_ior_sqr;
    const Link link_one_minus_coat_F0_over_eta2 = emit(node_one_minus_coat_F0_over_eta2,
                                                       "ND_divide_float",
                                                       "one_minus_coat_F0_over_eta2",
                                                       Type::Float);
    Node node_Kcoat;
    node_Kcoat.inputs["in1"] = 1.0f;
    node_Kcoat.links["in2"] = link_one_minus_coat_F0_over_eta2;
    const Link link_Kcoat = emit(node_Kcoat, "ND_subtract_float", "Kcoat", Type::Float);
    Node node_one_minus_Kcoat;
    node_one_minus_Kcoat.inputs["in1"] = 1.0f;
    node_one_minus_Kcoat.links["in2"] = link_Kcoat;
    const Link link_one_minus_Kcoat = emit(
        node_one_minus_Kcoat, "ND_subtract_float", "one_minus_Kcoat", Type::Float);
    Node node_one_minus_Kcoat_color;
    node_one_minus_Kcoat_color.links["in"] = link_one_minus_Kcoat;
    const Link link_one_minus_Kcoat_color = emit(node_one_minus_Kcoat_color,
                                                 "ND_convert_float_color3",
                                                 "one_minus_Kcoat_color",
                                                 Type::Color3);
    Node node_Emetal;
    copy(node_Emetal, "in1", "base_color", Type::Color3);
    copy(node_Emetal, "in2", "specular_weight", Type::Float);
    const Link link_Emetal = emit(node_Emetal, "ND_multiply_color3FA", "Emetal", Type::Color3);
    Node node_Edielectric;
    copy(node_Edielectric, "fg", "subsurface_color", Type::Color3);
    copy(node_Edielectric, "bg", "base_color", Type::Color3);
    copy(node_Edielectric, "mix", "subsurface_weight", Type::Float);
    const Link link_Edielectric = emit(
        node_Edielectric, "ND_mix_color3", "Edielectric", Type::Color3);
    Node node_Ebase;
    node_Ebase.links["fg"] = link_Emetal;
    node_Ebase.links["bg"] = link_Edielectric;
    copy(node_Ebase, "mix", "base_metalness", Type::Float);
    const Link link_Ebase = emit(node_Ebase, "ND_mix_color3", "Ebase", Type::Color3);
    Node node_Ebase_Kcoat;
    node_Ebase_Kcoat.links["in1"] = link_Ebase;
    node_Ebase_Kcoat.links["in2"] = link_Kcoat;
    const Link link_Ebase_Kcoat = emit(
        node_Ebase_Kcoat, "ND_multiply_color3FA", "Ebase_Kcoat", Type::Color3);
    Node node_one_minus_Ebase_Kcoat;
    node_one_minus_Ebase_Kcoat.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    node_one_minus_Ebase_Kcoat.links["in2"] = link_Ebase_Kcoat;
    const Link link_one_minus_Ebase_Kcoat = emit(
        node_one_minus_Ebase_Kcoat, "ND_subtract_color3", "one_minus_Ebase_Kcoat", Type::Color3);
    Node node_base_darkening;
    node_base_darkening.links["in1"] = link_one_minus_Kcoat_color;
    node_base_darkening.links["in2"] = link_one_minus_Ebase_Kcoat;
    const Link link_base_darkening = emit(
        node_base_darkening, "ND_divide_color3", "base_darkening", Type::Color3);
    Node node_coat_weight_times_coat_darkening;
    copy(node_coat_weight_times_coat_darkening, "in1", "coat_weight", Type::Float);
    copy(node_coat_weight_times_coat_darkening, "in2", "coat_darkening", Type::Float);
    const Link link_coat_weight_times_coat_darkening = emit(node_coat_weight_times_coat_darkening,
                                                            "ND_multiply_float",
                                                            "coat_weight_times_coat_darkening",
                                                            Type::Float);
    Node node_modulated_base_darkening;
    node_modulated_base_darkening.links["fg"] = link_base_darkening;
    node_modulated_base_darkening.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    node_modulated_base_darkening.links["mix"] = link_coat_weight_times_coat_darkening;
    const Link link_modulated_base_darkening = emit(
        node_modulated_base_darkening, "ND_mix_color3", "modulated_base_darkening", Type::Color3);
    Node node_baseColor;
    copy(node_baseColor, "in1", "base_color", Type::Color3);
    node_baseColor.links["in2"] = link_modulated_base_darkening;
    const Link link_baseColor = emit(
        node_baseColor, "ND_multiply_color3", "baseColor", Type::Color3);
    *result = link_baseColor;
    return true;
  }
  if (output_name == "diffuse_roughness_out") {
    if (!read_operand("base_diffuse_roughness"))
      return false;
    Node node_diffuseRoughness;
    copy(node_diffuseRoughness, "in", "base_diffuse_roughness", Type::Float);
    const Link link_diffuseRoughness = emit(
        node_diffuseRoughness, "ND_dot_float", "diffuseRoughness", Type::Float);
    *result = link_diffuseRoughness;
    return true;
  }
  if (output_name == "metalness_out") {
    if (!read_operand("base_metalness"))
      return false;
    Node node_metalness;
    copy(node_metalness, "in", "base_metalness", Type::Float);
    const Link link_metalness = emit(node_metalness, "ND_dot_float", "metalness", Type::Float);
    *result = link_metalness;
    return true;
  }
  if (output_name == "specular_out") {
    if (!read_operand("specular_weight"))
      return false;
    Node node_spec;
    copy(node_spec, "in", "specular_weight", Type::Float);
    const Link link_spec = emit(node_spec, "ND_dot_float", "spec", Type::Float);
    *result = link_spec;
    return true;
  }
  if (output_name == "specular_color_out") {
    if (!read_operand("specular_color"))
      return false;
    Node node_specColor;
    copy(node_specColor, "in", "specular_color", Type::Color3);
    const Link link_specColor = emit(node_specColor, "ND_dot_color3", "specColor", Type::Color3);
    *result = link_specColor;
    return true;
  }
  if (output_name == "specular_roughness_out") {
    if (!read_operand("coat_roughness") || !read_operand("specular_roughness") ||
        !read_operand("coat_weight"))
      return false;
    Node node_specRoughness;
    copy(node_specRoughness, "fg", "coat_roughness", Type::Float);
    copy(node_specRoughness, "bg", "specular_roughness", Type::Float);
    copy(node_specRoughness, "mix", "coat_weight", Type::Float);
    const Link link_specRoughness = emit(
        node_specRoughness, "ND_mix_float", "specRoughness", Type::Float);
    *result = link_specRoughness;
    return true;
  }
  if (output_name == "specular_IOR_out") {
    if (!read_operand("specular_ior"))
      return false;
    Node node_specIOR;
    copy(node_specIOR, "in", "specular_ior", Type::Float);
    const Link link_specIOR = emit(node_specIOR, "ND_dot_float", "specIOR", Type::Float);
    *result = link_specIOR;
    return true;
  }
  if (output_name == "specular_anisotropy_out") {
    if (!read_operand("specular_roughness_anisotropy"))
      return false;
    Node node_specAnisotropy;
    copy(node_specAnisotropy, "in", "specular_roughness_anisotropy", Type::Float);
    const Link link_specAnisotropy = emit(
        node_specAnisotropy, "ND_dot_float", "specAnisotropy", Type::Float);
    *result = link_specAnisotropy;
    return true;
  }
  if (output_name == "transmission_out") {
    if (!read_operand("transmission_weight"))
      return false;
    Node node_transmission;
    copy(node_transmission, "in", "transmission_weight", Type::Float);
    const Link link_transmission = emit(
        node_transmission, "ND_dot_float", "transmission", Type::Float);
    *result = link_transmission;
    return true;
  }
  if (output_name == "transmission_color_out") {
    if (!read_operand("transmission_color"))
      return false;
    Node node_transmissionColor;
    copy(node_transmissionColor, "in", "transmission_color", Type::Color3);
    const Link link_transmissionColor = emit(
        node_transmissionColor, "ND_dot_color3", "transmissionColor", Type::Color3);
    *result = link_transmissionColor;
    return true;
  }
  if (output_name == "transmission_depth_out") {
    if (!read_operand("transmission_depth"))
      return false;
    Node node_transmissionDepth;
    copy(node_transmissionDepth, "in", "transmission_depth", Type::Float);
    const Link link_transmissionDepth = emit(
        node_transmissionDepth, "ND_dot_float", "transmissionDepth", Type::Float);
    *result = link_transmissionDepth;
    return true;
  }
  if (output_name == "transmission_scatter_out") {
    if (!read_operand("transmission_scatter"))
      return false;
    Node node_transmissionScatter;
    copy(node_transmissionScatter, "in", "transmission_scatter", Type::Color3);
    const Link link_transmissionScatter = emit(
        node_transmissionScatter, "ND_dot_color3", "transmissionScatter", Type::Color3);
    *result = link_transmissionScatter;
    return true;
  }
  if (output_name == "transmission_scatter_anisotropy_out") {
    if (!read_operand("transmission_scatter_anisotropy"))
      return false;
    Node node_transmissionScatterAnisotropy;
    copy(node_transmissionScatterAnisotropy, "in", "transmission_scatter_anisotropy", Type::Float);
    const Link link_transmissionScatterAnisotropy = emit(node_transmissionScatterAnisotropy,
                                                         "ND_dot_float",
                                                         "transmissionScatterAnisotropy",
                                                         Type::Float);
    *result = link_transmissionScatterAnisotropy;
    return true;
  }
  if (output_name == "transmission_dispersion_out") {
    if (!read_operand("transmission_dispersion_scale"))
      return false;
    Node node_transmissionDispersion;
    copy(node_transmissionDispersion, "in", "transmission_dispersion_scale", Type::Float);
    const Link link_transmissionDispersion = emit(
        node_transmissionDispersion, "ND_dot_float", "transmissionDispersion", Type::Float);
    *result = link_transmissionDispersion;
    return true;
  }
  if (output_name == "subsurface_out") {
    if (!read_operand("subsurface_weight"))
      return false;
    Node node_subsurface;
    copy(node_subsurface, "in", "subsurface_weight", Type::Float);
    const Link link_subsurface = emit(node_subsurface, "ND_dot_float", "subsurface", Type::Float);
    *result = link_subsurface;
    return true;
  }
  if (output_name == "subsurface_color_out") {
    if (!read_operand("subsurface_color") || !read_operand("coat_ior") ||
        !read_operand("base_color") || !read_operand("specular_weight") ||
        !read_operand("subsurface_weight") || !read_operand("base_metalness") ||
        !read_operand("coat_weight") || !read_operand("coat_darkening"))
      return false;
    Node node_coat_ior_minus_one;
    copy(node_coat_ior_minus_one, "in1", "coat_ior", Type::Float);
    node_coat_ior_minus_one.inputs["in2"] = 1.0f;
    const Link link_coat_ior_minus_one = emit(
        node_coat_ior_minus_one, "ND_subtract_float", "coat_ior_minus_one", Type::Float);
    Node node_coat_ior_plus_one;
    node_coat_ior_plus_one.inputs["in1"] = 1.0f;
    copy(node_coat_ior_plus_one, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_plus_one = emit(
        node_coat_ior_plus_one, "ND_add_float", "coat_ior_plus_one", Type::Float);
    Node node_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0_sqrt.links["in1"] = link_coat_ior_minus_one;
    node_coat_ior_to_F0_sqrt.links["in2"] = link_coat_ior_plus_one;
    const Link link_coat_ior_to_F0_sqrt = emit(
        node_coat_ior_to_F0_sqrt, "ND_divide_float", "coat_ior_to_F0_sqrt", Type::Float);
    Node node_coat_ior_to_F0;
    node_coat_ior_to_F0.links["in1"] = link_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0.links["in2"] = link_coat_ior_to_F0_sqrt;
    const Link link_coat_ior_to_F0 = emit(
        node_coat_ior_to_F0, "ND_multiply_float", "coat_ior_to_F0", Type::Float);
    Node node_one_minus_coat_F0;
    node_one_minus_coat_F0.inputs["in1"] = 1.0f;
    node_one_minus_coat_F0.links["in2"] = link_coat_ior_to_F0;
    const Link link_one_minus_coat_F0 = emit(
        node_one_minus_coat_F0, "ND_subtract_float", "one_minus_coat_F0", Type::Float);
    Node node_coat_ior_sqr;
    copy(node_coat_ior_sqr, "in1", "coat_ior", Type::Float);
    copy(node_coat_ior_sqr, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_sqr = emit(
        node_coat_ior_sqr, "ND_multiply_float", "coat_ior_sqr", Type::Float);
    Node node_one_minus_coat_F0_over_eta2;
    node_one_minus_coat_F0_over_eta2.links["in1"] = link_one_minus_coat_F0;
    node_one_minus_coat_F0_over_eta2.links["in2"] = link_coat_ior_sqr;
    const Link link_one_minus_coat_F0_over_eta2 = emit(node_one_minus_coat_F0_over_eta2,
                                                       "ND_divide_float",
                                                       "one_minus_coat_F0_over_eta2",
                                                       Type::Float);
    Node node_Kcoat;
    node_Kcoat.inputs["in1"] = 1.0f;
    node_Kcoat.links["in2"] = link_one_minus_coat_F0_over_eta2;
    const Link link_Kcoat = emit(node_Kcoat, "ND_subtract_float", "Kcoat", Type::Float);
    Node node_one_minus_Kcoat;
    node_one_minus_Kcoat.inputs["in1"] = 1.0f;
    node_one_minus_Kcoat.links["in2"] = link_Kcoat;
    const Link link_one_minus_Kcoat = emit(
        node_one_minus_Kcoat, "ND_subtract_float", "one_minus_Kcoat", Type::Float);
    Node node_one_minus_Kcoat_color;
    node_one_minus_Kcoat_color.links["in"] = link_one_minus_Kcoat;
    const Link link_one_minus_Kcoat_color = emit(node_one_minus_Kcoat_color,
                                                 "ND_convert_float_color3",
                                                 "one_minus_Kcoat_color",
                                                 Type::Color3);
    Node node_Emetal;
    copy(node_Emetal, "in1", "base_color", Type::Color3);
    copy(node_Emetal, "in2", "specular_weight", Type::Float);
    const Link link_Emetal = emit(node_Emetal, "ND_multiply_color3FA", "Emetal", Type::Color3);
    Node node_Edielectric;
    copy(node_Edielectric, "fg", "subsurface_color", Type::Color3);
    copy(node_Edielectric, "bg", "base_color", Type::Color3);
    copy(node_Edielectric, "mix", "subsurface_weight", Type::Float);
    const Link link_Edielectric = emit(
        node_Edielectric, "ND_mix_color3", "Edielectric", Type::Color3);
    Node node_Ebase;
    node_Ebase.links["fg"] = link_Emetal;
    node_Ebase.links["bg"] = link_Edielectric;
    copy(node_Ebase, "mix", "base_metalness", Type::Float);
    const Link link_Ebase = emit(node_Ebase, "ND_mix_color3", "Ebase", Type::Color3);
    Node node_Ebase_Kcoat;
    node_Ebase_Kcoat.links["in1"] = link_Ebase;
    node_Ebase_Kcoat.links["in2"] = link_Kcoat;
    const Link link_Ebase_Kcoat = emit(
        node_Ebase_Kcoat, "ND_multiply_color3FA", "Ebase_Kcoat", Type::Color3);
    Node node_one_minus_Ebase_Kcoat;
    node_one_minus_Ebase_Kcoat.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    node_one_minus_Ebase_Kcoat.links["in2"] = link_Ebase_Kcoat;
    const Link link_one_minus_Ebase_Kcoat = emit(
        node_one_minus_Ebase_Kcoat, "ND_subtract_color3", "one_minus_Ebase_Kcoat", Type::Color3);
    Node node_base_darkening;
    node_base_darkening.links["in1"] = link_one_minus_Kcoat_color;
    node_base_darkening.links["in2"] = link_one_minus_Ebase_Kcoat;
    const Link link_base_darkening = emit(
        node_base_darkening, "ND_divide_color3", "base_darkening", Type::Color3);
    Node node_coat_weight_times_coat_darkening;
    copy(node_coat_weight_times_coat_darkening, "in1", "coat_weight", Type::Float);
    copy(node_coat_weight_times_coat_darkening, "in2", "coat_darkening", Type::Float);
    const Link link_coat_weight_times_coat_darkening = emit(node_coat_weight_times_coat_darkening,
                                                            "ND_multiply_float",
                                                            "coat_weight_times_coat_darkening",
                                                            Type::Float);
    Node node_modulated_base_darkening;
    node_modulated_base_darkening.links["fg"] = link_base_darkening;
    node_modulated_base_darkening.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    node_modulated_base_darkening.links["mix"] = link_coat_weight_times_coat_darkening;
    const Link link_modulated_base_darkening = emit(
        node_modulated_base_darkening, "ND_mix_color3", "modulated_base_darkening", Type::Color3);
    Node node_subsurfaceColor;
    copy(node_subsurfaceColor, "in1", "subsurface_color", Type::Color3);
    node_subsurfaceColor.links["in2"] = link_modulated_base_darkening;
    const Link link_subsurfaceColor = emit(
        node_subsurfaceColor, "ND_multiply_color3", "subsurfaceColor", Type::Color3);
    *result = link_subsurfaceColor;
    return true;
  }
  if (output_name == "subsurface_radius_out") {
    if (!read_operand("subsurface_radius_scale"))
      return false;
    Node node_subsurfaceRadius;
    copy(node_subsurfaceRadius, "in", "subsurface_radius_scale", Type::Color3);
    const Link link_subsurfaceRadius = emit(
        node_subsurfaceRadius, "ND_dot_color3", "subsurfaceRadius", Type::Color3);
    *result = link_subsurfaceRadius;
    return true;
  }
  if (output_name == "subsurface_scale_out") {
    if (!read_operand("subsurface_radius"))
      return false;
    Node node_subsurfaceScale;
    copy(node_subsurfaceScale, "in", "subsurface_radius", Type::Float);
    const Link link_subsurfaceScale = emit(
        node_subsurfaceScale, "ND_dot_float", "subsurfaceScale", Type::Float);
    *result = link_subsurfaceScale;
    return true;
  }
  if (output_name == "subsurface_anisotropy_out") {
    if (!read_operand("subsurface_scatter_anisotropy"))
      return false;
    Node node_subsurfaceAnisotropy;
    copy(node_subsurfaceAnisotropy, "in", "subsurface_scatter_anisotropy", Type::Float);
    const Link link_subsurfaceAnisotropy = emit(
        node_subsurfaceAnisotropy, "ND_dot_float", "subsurfaceAnisotropy", Type::Float);
    *result = link_subsurfaceAnisotropy;
    return true;
  }
  if (output_name == "sheen_out") {
    if (!read_operand("fuzz_weight"))
      return false;
    Node node_sheen;
    copy(node_sheen, "in", "fuzz_weight", Type::Float);
    const Link link_sheen = emit(node_sheen, "ND_dot_float", "sheen", Type::Float);
    *result = link_sheen;
    return true;
  }
  if (output_name == "sheen_color_out") {
    if (!read_operand("fuzz_color"))
      return false;
    Node node_sheenColor;
    copy(node_sheenColor, "in", "fuzz_color", Type::Color3);
    const Link link_sheenColor = emit(
        node_sheenColor, "ND_dot_color3", "sheenColor", Type::Color3);
    *result = link_sheenColor;
    return true;
  }
  if (output_name == "sheen_roughness_out") {
    if (!read_operand("fuzz_roughness"))
      return false;
    Node node_sheenRoughness;
    copy(node_sheenRoughness, "in1", "fuzz_roughness", Type::Float);
    node_sheenRoughness.inputs["in2"] = 2.5f;
    const Link link_sheenRoughness = emit(
        node_sheenRoughness, "ND_power_float", "sheenRoughness", Type::Float);
    *result = link_sheenRoughness;
    return true;
  }
  if (output_name == "coat_out") {
    if (!read_operand("coat_weight"))
      return false;
    Node node_coat;
    copy(node_coat, "in", "coat_weight", Type::Float);
    const Link link_coat = emit(node_coat, "ND_dot_float", "coat", Type::Float);
    *result = link_coat;
    return true;
  }
  if (output_name == "coat_color_out") {
    if (!read_operand("coat_color"))
      return false;
    Node node_coatColor;
    copy(node_coatColor, "in", "coat_color", Type::Color3);
    const Link link_coatColor = emit(node_coatColor, "ND_dot_color3", "coatColor", Type::Color3);
    *result = link_coatColor;
    return true;
  }
  if (output_name == "coat_roughness_out") {
    if (!read_operand("coat_roughness"))
      return false;
    Node node_coatRoughness;
    copy(node_coatRoughness, "in", "coat_roughness", Type::Float);
    const Link link_coatRoughness = emit(
        node_coatRoughness, "ND_dot_float", "coatRoughness", Type::Float);
    *result = link_coatRoughness;
    return true;
  }
  if (output_name == "coat_anisotropy_out") {
    if (!read_operand("coat_roughness_anisotropy"))
      return false;
    Node node_coatAnisotropy;
    copy(node_coatAnisotropy, "in", "coat_roughness_anisotropy", Type::Float);
    const Link link_coatAnisotropy = emit(
        node_coatAnisotropy, "ND_dot_float", "coatAnisotropy", Type::Float);
    *result = link_coatAnisotropy;
    return true;
  }
  if (output_name == "coat_IOR_out") {
    if (!read_operand("coat_ior"))
      return false;
    Node node_coatIOR;
    copy(node_coatIOR, "in", "coat_ior", Type::Float);
    const Link link_coatIOR = emit(node_coatIOR, "ND_dot_float", "coatIOR", Type::Float);
    *result = link_coatIOR;
    return true;
  }
  if (output_name == "coat_affect_roughness_out") {
    Node node_coatAffectRoughness;
    node_coatAffectRoughness.inputs["value"] = 1.0f;
    const Link link_coatAffectRoughness = emit(
        node_coatAffectRoughness, "ND_constant_float", "coatAffectRoughness", Type::Float);
    *result = link_coatAffectRoughness;
    return true;
  }
  if (output_name == "thin_film_thickness_out") {
    if (!read_operand("thin_film_weight") || !read_operand("thin_film_thickness"))
      return false;
    Node node_thinFilmThicknessConversion;
    copy(node_thinFilmThicknessConversion, "in1", "thin_film_thickness", Type::Float);
    node_thinFilmThicknessConversion.inputs["in2"] = 1000.0f;
    const Link link_thinFilmThicknessConversion = emit(node_thinFilmThicknessConversion,
                                                       "ND_multiply_float",
                                                       "thinFilmThicknessConversion",
                                                       Type::Float);
    Node node_thinFilmThickness;
    copy(node_thinFilmThickness, "value1", "thin_film_weight", Type::Float);
    node_thinFilmThickness.inputs["value2"] = 0.0f;
    node_thinFilmThickness.links["in1"] = link_thinFilmThicknessConversion;
    node_thinFilmThickness.inputs["in2"] = 0.0f;
    const Link link_thinFilmThickness = emit(
        node_thinFilmThickness, "ND_ifgreater_float", "thinFilmThickness", Type::Float);
    *result = link_thinFilmThickness;
    return true;
  }
  if (output_name == "thin_film_IOR_out") {
    if (!read_operand("thin_film_ior"))
      return false;
    Node node_thinFilmIOR;
    copy(node_thinFilmIOR, "in", "thin_film_ior", Type::Float);
    const Link link_thinFilmIOR = emit(
        node_thinFilmIOR, "ND_dot_float", "thinFilmIOR", Type::Float);
    *result = link_thinFilmIOR;
    return true;
  }
  if (output_name == "emission_out") {
    if (!read_operand("emission_luminance"))
      return false;
    Node node_emission;
    copy(node_emission, "in", "emission_luminance", Type::Float);
    const Link link_emission = emit(node_emission, "ND_dot_float", "emission", Type::Float);
    *result = link_emission;
    return true;
  }
  if (output_name == "emission_color_out") {
    if (!read_operand("emission_color"))
      return false;
    Node node_emissionColor;
    copy(node_emissionColor, "in", "emission_color", Type::Color3);
    const Link link_emissionColor = emit(
        node_emissionColor, "ND_dot_color3", "emissionColor", Type::Color3);
    *result = link_emissionColor;
    return true;
  }
  if (output_name == "opacity_out") {
    if (!read_operand("geometry_opacity"))
      return false;
    Node node_geometryOpacity;
    copy(node_geometryOpacity, "in", "geometry_opacity", Type::Float);
    const Link link_geometryOpacity = emit(
        node_geometryOpacity, "ND_convert_float_color3", "geometryOpacity", Type::Color3);
    *result = link_geometryOpacity;
    return true;
  }
  if (output_name == "thin_walled_out") {
    if (!read_operand("geometry_thin_walled"))
      return false;
    Node node_geometryThinWalled;
    copy(node_geometryThinWalled, "in", "geometry_thin_walled", Type::Boolean);
    const Link link_geometryThinWalled = emit(
        node_geometryThinWalled, "ND_dot_boolean", "geometryThinWalled", Type::Boolean);
    *result = link_geometryThinWalled;
    return true;
  }
  core_set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

bool read_standard_surface_to_open_pbr_output(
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
  const string nodedef = standard_surface_to_open_pbr_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base", Type::Float, make_float3(0.8f, 0.8f, 0.8f)},
      {"base_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"diffuse_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_roughness", Type::Float, make_float3(0.2f, 0.2f, 0.2f)},
      {"specular_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"specular_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_dispersion", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_radius", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_scale", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"sheen_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"coat", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"coat_roughness", Type::Float, make_float3(0.1f, 0.1f, 0.1f)},
      {"coat_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"coat_affect_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_thickness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"emission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"opacity", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"thin_walled", Type::Boolean, make_float3(0.0f, 0.0f, 0.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_weight_out", Type::Float, "base"},
      {"base_color_out", Type::Color3, nullptr},
      {"base_diffuse_roughness_out", Type::Float, "diffuse_roughness"},
      {"base_metalness_out", Type::Float, "metalness"},
      {"specular_weight_out", Type::Float, nullptr},
      {"specular_color_out", Type::Color3, nullptr},
      {"specular_roughness_out", Type::Float, "specular_roughness"},
      {"specular_ior_out", Type::Float, "specular_IOR"},
      {"specular_roughness_anisotropy_out", Type::Float, "specular_anisotropy"},
      {"transmission_weight_out", Type::Float, "transmission"},
      {"transmission_color_out", Type::Color3, "transmission_color"},
      {"transmission_depth_out", Type::Float, "transmission_depth"},
      {"transmission_scatter_out", Type::Color3, "transmission_scatter"},
      {"transmission_scatter_anisotropy_out", Type::Float, "transmission_scatter_anisotropy"},
      {"transmission_dispersion_scale_out", Type::Float, "transmission_dispersion"},
      {"subsurface_weight_out", Type::Float, "subsurface"},
      {"subsurface_color_out", Type::Color3, "subsurface_color"},
      {"subsurface_radius_out", Type::Float, "subsurface_scale"},
      {"subsurface_radius_scale_out", Type::Color3, "subsurface_radius"},
      {"subsurface_scatter_anisotropy_out", Type::Float, "subsurface_anisotropy"},
      {"fuzz_weight_out", Type::Float, "sheen"},
      {"fuzz_color_out", Type::Color3, "sheen_color"},
      {"fuzz_roughness_out", Type::Float, nullptr},
      {"coat_weight_out", Type::Float, nullptr},
      {"coat_color_out", Type::Color3, "coat_color"},
      {"coat_roughness_out", Type::Float, "coat_roughness"},
      {"coat_roughness_anisotropy_out", Type::Float, "coat_anisotropy"},
      {"coat_ior_out", Type::Float, "coat_IOR"},
      {"coat_darkening_out", Type::Float, "coat_affect_roughness"},
      {"thin_film_weight_out", Type::Float, nullptr},
      {"thin_film_thickness_out", Type::Float, nullptr},
      {"thin_film_ior_out", Type::Float, "thin_film_IOR"},
      {"emission_luminance_out", Type::Float, "emission"},
      {"emission_color_out", Type::Color3, "emission_color"},
      {"geometry_opacity_out", Type::Float, nullptr},
      {"geometry_thin_walled_out", Type::Boolean, "thin_walled"},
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
  if (selected->identity) {
    if (!read_operand(selected->identity))
      return false;
    Node identity;
    copy(identity, "in", selected->identity, selected->type);
    const char *id = selected->type == Type::Float  ? dot_float_id :
                     selected->type == Type::Color3 ? dot_color3_id :
                                                      dot_boolean_id;
    *result = emit(identity, id, "identity", selected->type);
    return true;
  }
  if (output_name == "base_color_out") {
    if (!read_operand("base_color") || !read_operand("coat_color") || !read_operand("coat"))
      return false;
    Node coat;
    copy(coat, "fg", "coat_color", Type::Color3);
    coat.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(coat, "mix", "coat", Type::Float);
    const Link attenuation = emit(coat, mix_color3_id, "coatAttenuation", Type::Color3);
    Node base;
    copy(base, "in1", "base_color", Type::Color3);
    base.links["in2"] = attenuation;
    *result = emit(base, multiply_color3_id, "baseColor", Type::Color3);
    return true;
  }
  if (output_name == "specular_color_out") {
    if (!read_operand("specular_color"))
      return false;
    Node vector;
    copy(vector, "in", "specular_color", Type::Color3);
    const Link vector_link = emit(vector, convert_color3_vector3_id, "specVector", Type::Vector3);
    Node sum;
    sum.links["in1"] = vector_link;
    sum.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link total = emit(sum, dotproduct_vector3_id, "dotProd", Type::Float);
    Node select;
    select.inputs["value1"] = 0.0f;
    select.links["value2"] = total;
    select.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(select, "in2", "specular_color", Type::Color3);
    *result = emit(select, ifequal_color3_id, "specColor", Type::Color3);
    return true;
  }
  if (output_name == "fuzz_roughness_out") {
    if (!read_operand("sheen_roughness"))
      return false;
    Node power;
    copy(power, "in1", "sheen_roughness", Type::Float);
    power.inputs["in2"] = 0.4f;
    *result = emit(power, power_float_id, "fuzzRoughness", Type::Float);
    return true;
  }
  if (output_name == "geometry_opacity_out") {
    if (!read_operand("opacity"))
      return false;
    Node extract;
    copy(extract, "in", "opacity", Type::Color3);
    extract.int_inputs["index"] = 0;
    *result = emit(extract, extract_color3_id, "geometryOpacity", Type::Float);
    return true;
  }
  if (output_name == "specular_weight_out") {
    if (!read_operand("metalness") || !read_operand("specular"))
      return false;
    Node select;
    copy(select, "value1", "metalness", Type::Float);
    select.inputs["value2"] = 0.0f;
    select.inputs["in1"] = 1.0f;
    copy(select, "in2", "specular", Type::Float);
    *result = emit(select, ifgreater_float_id, "specWeight", Type::Float);
    return true;
  }
  if (output_name == "coat_weight_out") {
    if (!read_operand("coat") || !read_operand("metalness"))
      return false;
    Node product;
    copy(product, "in1", "coat", Type::Float);
    copy(product, "in2", "metalness", Type::Float);
    const Link metallic = emit(product, multiply_float_id, "coatMetallic", Type::Float);
    Node select;
    select.links["value1"] = metallic;
    select.inputs["value2"] = 0.0f;
    select.inputs["in1"] = 0.0f;
    copy(select, "in2", "coat", Type::Float);
    *result = emit(select, ifgreater_float_id, "coatWeight", Type::Float);
    return true;
  }
  if (output_name == "thin_film_weight_out" || output_name == "thin_film_thickness_out") {
    if (!read_operand("thin_film_thickness"))
      return false;
    Node scale;
    copy(scale, "in1", "thin_film_thickness", Type::Float);
    scale.inputs["in2"] = 0.001f;
    const Link thickness = emit(
        scale, multiply_float_id, "thinFilmThicknessConversion", Type::Float);
    Node select;
    if (output_name == "thin_film_thickness_out") {
      select.links["in"] = thickness;
      *result = emit(select, dot_float_id, "thinFilmThickness", Type::Float);
    }
    else {
      select.links["value1"] = thickness;
      select.inputs["value2"] = 0.0f;
      select.inputs["in1"] = 1.0f;
      select.inputs["in2"] = 0.0f;
      *result = emit(select, ifgreater_float_id, "thinFilmWeight", Type::Float);
    }
    return true;
  }
  core_set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

/* The typed chains' per-id branches for the two ids, one arm per chain the
 * ids appeared in (boolean / color3 / float); every other typed chain
 * reproduces its tail rejection for them. */
bool read_surface_interop(const pxr::UsdShadeShader &source,
                          const string &nodedef,
                          const string &shader_path,
                          const Type output_type,
                          const ReadContext &ctx,
                          Link *result)
{
  const bool to_standard = nodedef == open_pbr_to_standard_surface_id;
  switch (output_type) {
    case Type::Boolean:
      /* The boolean chain's two arms (each computed the selected output
       * name per-arm; the hook hoists it onto ctx.source_output). */
      if (to_standard) {
        return read_open_pbr_to_standard_surface_output(source,
                                                        *ctx.source_output,
                                                        ctx.graph,
                                                        result,
                                                        ctx.active_shaders,
                                                        nullptr,
                                                        nullptr,
                                                        ctx.emitted_shaders,
                                                        ctx.depth,
                                                        ctx.error_message);
      }
      return read_standard_surface_to_open_pbr_output(source,
                                                      *ctx.source_output,
                                                      ctx.graph,
                                                      result,
                                                      ctx.active_shaders,
                                                      nullptr,
                                                      nullptr,
                                                      ctx.emitted_shaders,
                                                      ctx.depth,
                                                      ctx.error_message);
    case Type::Color3:
      /* The color3 chain's two arms. */
      if (to_standard) {
        return read_open_pbr_to_standard_surface_output(source,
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
      return read_standard_surface_to_open_pbr_output(source,
                                                      *ctx.source_output,
                                                      ctx.graph,
                                                      result,
                                                      ctx.active_shaders,
                                                      ctx.color_float_emitted_shaders,
                                                      ctx.emitted_color4_shaders,
                                                      nullptr,
                                                      ctx.depth,
                                                      ctx.error_message);
    case Type::Float:
      /* The float chain's two arms (the chain's recorded section keeps its
       * own memo; these arms dispatched before it and did not record). */
      if (to_standard) {
        return read_open_pbr_to_standard_surface_output(source,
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
      return read_standard_surface_to_open_pbr_output(source,
                                                      *ctx.source_output,
                                                      ctx.graph,
                                                      result,
                                                      ctx.active_shaders,
                                                      ctx.float_emitted_shaders,
                                                      ctx.emitted_color4_shaders,
                                                      nullptr,
                                                      ctx.depth,
                                                      ctx.error_message);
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

void register_surface_interop_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_surface_interop};
  for (const char *id : {open_pbr_to_standard_surface_id, standard_surface_to_open_pbr_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
