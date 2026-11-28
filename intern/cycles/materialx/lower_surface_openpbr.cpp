/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {


/* ND_open_pbr_surface_surfaceshader (the coat-on-base OpenPBR terminal) and
 * its companion helper ND_open_pbr_anisotropy. OpenPBR's creation was the
 * creation pass's trailing generic PrincipledBsdf fallback arm (measured at
 * the extraction base: open_pbr was the ONLY validate-admitted id without an
 * earlier creation arm, so the fallback was family-own); its connection was
 * the connect loop's guarded tail. Both ids keep NULL resolve_output hooks
 * (vector2/SurfaceShader outputs resolve through lowered_output()'s generic
 * type sections unchanged; the open_pbr arm of
 * generic_surface_closure_output_name() stays in graph.cpp). */
constexpr const char *open_pbr_surface_id = "ND_open_pbr_surface_surfaceshader";

/* libraries/bxdf/open_pbr_surface.mtlx declares ND_open_pbr_anisotropy as a
 * float roughness/anisotropy -> vector2 helper. Its NG_open_pbr_anisotropy
 * graph computes:
 *   aniso_invert = 1 - anisotropy
 *   sqrt = sqrt(2 / ((aniso_invert * aniso_invert) + 1))
 *   rough_sq = roughness * roughness
 *   out.x = rough_sq * sqrt
 *   out.y = aniso_invert * out.x
 * This is a direct arithmetic nodegraph expansion, not an approximation. */
constexpr const char *open_pbr_anisotropy_id = "ND_open_pbr_anisotropy";

/* OpenPBR nodedef defaults (libraries/bxdf/open_pbr_surface.mtlx) that differ from, or
 * must not be taken implicitly from, Cycles Principled socket defaults. */
constexpr float open_pbr_default_base_color = 0.8f;
constexpr float open_pbr_default_specular_ior = 1.5f;
constexpr float open_pbr_default_coat_ior = 1.6f;

/* True when an OpenPBR node's coat can be present: coat_weight linked, or a literal > 0
 * (the Cycles kernel ignores coat_weight <= 0, see svm/closure.h). */
bool open_pbr_coat_may_be_active(const Node &node)
{
  if (node.links.contains("coat_weight")) {
    return true;
  }
  const auto weight = node.inputs.find("coat_weight");
  return weight != node.inputs.end() && weight->second > 0.0f;
}

/* A float or color operand of the OpenPBR coat-on-base lowering: a literal value, or the
 * lowered Cycles output that computes it. */
struct OpenPbrCoatScalar {
  float value = 0.0f;
  ShaderOutput *link = nullptr;
};
struct OpenPbrCoatColor {
  float3 value = zero_float3();
  ShaderOutput *link = nullptr;
};

/* Builds the OpenPBR coat-on-base terms from stock Math/VectorMath nodes. An operation on
 * literals only is evaluated here with the same arithmetic as the SVM node (svm/math_util.h:
 * safe division returns 0), so an all-literal surface adds no nodes and sets Principled
 * socket values directly; any linked operand yields a node named <surface><name>. */
class OpenPbrCoatBaseBuilder {
 public:
  OpenPbrCoatBaseBuilder(ShaderGraph *graph, const string &prefix) : graph_(graph), prefix_(prefix)
  {
  }

  OpenPbrCoatScalar math(const NodeMathType type,
                         const OpenPbrCoatScalar a,
                         const OpenPbrCoatScalar b,
                         const char *name)
  {
    if (a.link == nullptr && b.link == nullptr) {
      switch (type) {
        case NODE_MATH_ADD:
          return {a.value + b.value, nullptr};
        case NODE_MATH_SUBTRACT:
          return {a.value - b.value, nullptr};
        case NODE_MATH_MULTIPLY:
          return {a.value * b.value, nullptr};
        case NODE_MATH_DIVIDE:
          return {b.value != 0.0f ? a.value / b.value : 0.0f, nullptr};
        case NODE_MATH_MAXIMUM:
          return {fmaxf(a.value, b.value), nullptr};
        default:
          break;
      }
    }
    MathNode *created = graph_->create_node<MathNode>();
    created->name = prefix_ + name;
    created->set_math_type(type);
    created->set_value1(a.value);
    created->set_value2(b.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Value1"));
    }
    if (b.link != nullptr) {
      graph_->connect(b.link, created->input("Value2"));
    }
    return {0.0f, created->output("Value")};
  }

  OpenPbrCoatColor vmath(const NodeVectorMathType type,
                         const OpenPbrCoatColor a,
                         const OpenPbrCoatColor b,
                         const char *name)
  {
    if (a.link == nullptr && b.link == nullptr) {
      switch (type) {
        case NODE_VECTOR_MATH_ADD:
          return {a.value + b.value, nullptr};
        case NODE_VECTOR_MATH_SUBTRACT:
          return {a.value - b.value, nullptr};
        case NODE_VECTOR_MATH_MULTIPLY:
          return {a.value * b.value, nullptr};
        case NODE_VECTOR_MATH_DIVIDE:
          return {safe_divide(a.value, b.value), nullptr};
        default:
          break;
      }
    }
    VectorMathNode *created = graph_->create_node<VectorMathNode>();
    created->name = prefix_ + name;
    created->set_math_type(type);
    created->set_vector1(a.value);
    created->set_vector2(b.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Vector1"));
    }
    if (b.link != nullptr) {
      graph_->connect(b.link, created->input("Vector2"));
    }
    return {zero_float3(), created->output("Vector")};
  }

  OpenPbrCoatColor scale(const OpenPbrCoatColor a, const OpenPbrCoatScalar s, const char *name)
  {
    if (a.link == nullptr && s.link == nullptr) {
      return {a.value * s.value, nullptr};
    }
    VectorMathNode *created = graph_->create_node<VectorMathNode>();
    created->name = prefix_ + name;
    created->set_math_type(NODE_VECTOR_MATH_SCALE);
    created->set_vector1(a.value);
    created->set_scale(s.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Vector1"));
    }
    if (s.link != nullptr) {
      graph_->connect(s.link, created->input("Scale"));
    }
    return {zero_float3(), created->output("Vector")};
  }

 private:
  ShaderGraph *graph_;
  string prefix_;
};

struct OpenPbrCoatBase {
  OpenPbrCoatColor base_color;
  OpenPbrCoatScalar ior;
};

/* The two places where NG_open_pbr_surface_surfaceshader
 * (libraries/bxdf/open_pbr_surface.mtlx; identical in the OVRTX-bundled library) changes the
 * base under a coat and Cycles Principled's native coat does not (svm/closure.h attenuates the
 * base only by the coat albedo and Coat Tint):
 *
 * 1. Coat darkening (OpenPBR spec, "Coat darkening"): light reflected by the base is partly
 *    reflected back down at the coat's inner interface, so the base substrate is multiplied by
 *      Kcoat = 1 - (1 - F0(coat_ior)) / coat_ior^2,   F0(n) = ((n - 1) / (n + 1))^2
 *      base_darkening = (1 - Kcoat) / (1 - Ebase * Kcoat)
 *      modulated_base_darkening = mix(1, base_darkening, coat_weight * coat_darkening).
 *    Ebase = mix(mix(base_color, subsurface_color, subsurface_weight),
 *                base_color * specular_weight, base_metalness) = base_color, because
 *    subsurface_weight and specular_weight are admitted only at their declared defaults (0, 1),
 *    and coat_darkening is admitted only at its declared default 1. The factor is applied to
 *    Principled Base Color, which scales the Lambertian diffuse lobe exactly and the metal F0
 *    (base_weight * base_color). Approximations: the metal lobe is darkened at normal
 *    incidence only (its generalized-Schlick curve still rises to unit reflectance at grazing
 *    angles); with base_diffuse_roughness > 0 the Oren-Nayar energy compensation is computed
 *    from the darkened rather than the undarkened albedo; the dielectric base specular lobe is
 *    not darkened (after step 2 its F0 under a full coat is ~0.001 for the default IORs).
 * 2. Base specular IOR under the coat (spec "Coat TIR"): the base dielectric interface is
 *    coat-to-base, eta_s = mix(specular_ior, max(specular_ior / coat_ior,
 *    coat_ior / specular_ior), coat_weight) (the graph's ifgreater ratio > 1 inversion), applied
 *    to Principled IOR (modulated_eta_s == eta_s at the only admitted specular_weight, 1).
 *
 * coat_ior is clamped to >= 1 as the kernel clamps the Coat IOR it renders, and coat_weight to
 * >= 0 as the kernel does, so both terms describe the coat Cycles actually draws. The coat
 * roughening of the base specular roughness is not lowered. */
OpenPbrCoatBase lower_open_pbr_coat_base(OpenPbrCoatBaseBuilder &b,
                                         const OpenPbrCoatColor base_color,
                                         const OpenPbrCoatScalar specular_ior,
                                         const OpenPbrCoatScalar coat_weight,
                                         const OpenPbrCoatScalar coat_ior)
{
  const OpenPbrCoatScalar zero{0.0f, nullptr}, one{1.0f, nullptr};
  const OpenPbrCoatColor ones{one_float3(), nullptr};
  const OpenPbrCoatScalar weight = b.math(
      NODE_MATH_MAXIMUM, coat_weight, zero, ".coat_weight_nonnegative");
  const OpenPbrCoatScalar n = b.math(NODE_MATH_MAXIMUM, coat_ior, one, ".coat_ior_clamped");

  /* 1. Coat darkening. */
  const OpenPbrCoatScalar f0_sqrt = b.math(
      NODE_MATH_DIVIDE,
      b.math(NODE_MATH_SUBTRACT, n, one, ".coat_ior_minus_one"),
      b.math(NODE_MATH_ADD, n, one, ".coat_ior_plus_one"),
      ".coat_ior_to_F0_sqrt");
  const OpenPbrCoatScalar f0 = b.math(NODE_MATH_MULTIPLY, f0_sqrt, f0_sqrt, ".coat_ior_to_F0");
  const OpenPbrCoatScalar one_minus_kcoat = b.math(
      NODE_MATH_DIVIDE,
      b.math(NODE_MATH_SUBTRACT, one, f0, ".one_minus_coat_F0"),
      b.math(NODE_MATH_MULTIPLY, n, n, ".coat_ior_sqr"),
      ".one_minus_Kcoat");
  const OpenPbrCoatScalar kcoat = b.math(NODE_MATH_SUBTRACT, one, one_minus_kcoat, ".Kcoat");
  const OpenPbrCoatColor base_darkening = b.vmath(
      NODE_VECTOR_MATH_DIVIDE,
      b.scale(ones, one_minus_kcoat, ".one_minus_Kcoat_color"),
      b.vmath(NODE_VECTOR_MATH_SUBTRACT,
              ones,
              b.scale(base_color, kcoat, ".Ebase_Kcoat"),
              ".one_minus_Ebase_Kcoat"),
      ".base_darkening");
  const OpenPbrCoatColor modulated = b.vmath(
      NODE_VECTOR_MATH_ADD,
      b.scale(
          b.vmath(NODE_VECTOR_MATH_SUBTRACT, base_darkening, ones, ".base_darkening_minus_one"),
          weight,
          ".weighted_base_darkening_minus_one"),
      ones,
      ".modulated_base_darkening");

  /* 2. Base specular IOR relative to the coat. */
  const OpenPbrCoatScalar ratio = b.math(
      NODE_MATH_MAXIMUM,
      b.math(NODE_MATH_DIVIDE, specular_ior, n, ".specular_to_coat_ior_ratio"),
      b.math(NODE_MATH_DIVIDE, n, specular_ior, ".coat_to_specular_ior_ratio"),
      ".specular_to_coat_ior_ratio_tir_fix");
  const OpenPbrCoatScalar eta_s = b.math(
      NODE_MATH_ADD,
      b.math(NODE_MATH_MULTIPLY,
             b.math(NODE_MATH_SUBTRACT, ratio, specular_ior, ".eta_s_minus_specular_ior"),
             weight,
             ".weighted_eta_s_minus_specular_ior"),
      specular_ior,
      ".eta_s");

  return {b.vmath(NODE_VECTOR_MATH_MULTIPLY, base_color, modulated, ".coat_darkened_base_color"),
          eta_s};
}

/* graph.cpp's validate() chain branches for the two ids. */
bool validate_surface_openpbr(const Node &node, const ValidateContext &ctx)
{

  if (node.nodedef == open_pbr_anisotropy_id) {
    const auto valid_float_input = [&](const char *name) {
      /* The guarded raw map reads became checked ValidateContext::find reads. */
      const float *value = ValidateContext::find(node.inputs, name);
      const Link *link = ValidateContext::find(node.links, name);
      return (value != nullptr) != (link != nullptr) &&
             (value != nullptr ? std::isfinite(*value) : ctx.valid_link(*link, Type::Float));
    };
    /* The raw "out" read becomes a checked find: a single output under a
     * different name now fails validation closed instead of throwing. */
    const Type *out_type = ValidateContext::find(node.outputs, "out");
    if (!valid_float_input("roughness") || !valid_float_input("anisotropy") ||
        node.outputs.size() != 1 || out_type == nullptr || *out_type != Type::Vector2 ||
        node.links.size() + node.inputs.size() != 2 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == open_pbr_surface_id) {
    const auto output = node.outputs.find("out");
    const auto base_color = node.links.find("base_color");
    const auto base_weight = node.links.find("base_weight");
    const auto diffuse_roughness = node.links.find("base_diffuse_roughness");
    const auto metalness = node.links.find("base_metalness");
    const auto roughness = node.links.find("specular_roughness");
    const auto ior = node.links.find("specular_ior");
    const auto opacity = node.links.find("geometry_opacity");
    const auto emission_color = node.links.find("emission_color");
    const auto emission_luminance = node.links.find("emission_luminance");
    const auto normal = node.links.find("geometry_normal");
    const auto coat_normal = node.links.find("geometry_coat_normal");
    const auto coat_weight = node.links.find("coat_weight");
    const auto coat_color = node.links.find("coat_color");
    const auto coat_roughness = node.links.find("coat_roughness");
    const auto coat_ior = node.links.find("coat_ior");
    const auto fuzz_weight = node.links.find("fuzz_weight");
    const auto fuzz_color = node.links.find("fuzz_color");
    const auto fuzz_roughness = node.links.find("fuzz_roughness");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader) {
      return false;
    }

    const bool has_base_color_value = node.color3_inputs.find("base_color") !=
                                      node.color3_inputs.end();
    const bool has_base_weight_value = node.inputs.find("base_weight") != node.inputs.end();
    const bool has_diffuse_roughness_value = node.inputs.find("base_diffuse_roughness") !=
                                             node.inputs.end();
    const bool has_metalness_value = node.inputs.find("base_metalness") != node.inputs.end();
    const bool has_roughness_value = node.inputs.find("specular_roughness") != node.inputs.end();
    const bool has_ior_value = node.inputs.find("specular_ior") != node.inputs.end();
    const bool has_opacity_value = node.inputs.find("geometry_opacity") != node.inputs.end();
    const bool has_emission_color_value = node.color3_inputs.find("emission_color") !=
                                          node.color3_inputs.end();
    const bool has_emission_luminance_value = node.inputs.find("emission_luminance") !=
                                              node.inputs.end();
    const bool has_coat_weight_value = node.inputs.find("coat_weight") != node.inputs.end();
    const bool has_coat_color_value = node.color3_inputs.find("coat_color") !=
                                      node.color3_inputs.end();
    const bool has_coat_roughness_value = node.inputs.find("coat_roughness") !=
                                          node.inputs.end();
    const bool has_coat_ior_value = node.inputs.find("coat_ior") != node.inputs.end();
    const bool has_fuzz_weight_value = node.inputs.find("fuzz_weight") != node.inputs.end();
    const bool has_fuzz_color_value = node.color3_inputs.find("fuzz_color") !=
                                      node.color3_inputs.end();
    const bool has_fuzz_roughness_value = node.inputs.find("fuzz_roughness") !=
                                          node.inputs.end();
    if (base_color == node.links.end() && base_weight == node.links.end() &&
        diffuse_roughness == node.links.end() && metalness == node.links.end() &&
        roughness == node.links.end() && ior == node.links.end() &&
        opacity == node.links.end() && emission_color == node.links.end() &&
        emission_luminance == node.links.end() && normal == node.links.end() &&
        coat_normal == node.links.end() && !has_base_color_value && !has_base_weight_value &&
        !has_diffuse_roughness_value && !has_metalness_value && !has_roughness_value &&
        !has_ior_value && !has_opacity_value && !has_emission_color_value &&
        !has_emission_luminance_value && !has_coat_weight_value && !has_coat_color_value &&
        !has_coat_roughness_value && !has_coat_ior_value && !has_fuzz_weight_value &&
        !has_fuzz_color_value && !has_fuzz_roughness_value)
    {
      return false;
    }

    for (const auto link :
         {base_color == node.links.end() ? nullptr : &base_color->second,
          base_weight == node.links.end() ? nullptr : &base_weight->second,
          diffuse_roughness == node.links.end() ? nullptr : &diffuse_roughness->second,
          metalness == node.links.end() ? nullptr : &metalness->second,
          roughness == node.links.end() ? nullptr : &roughness->second,
          ior == node.links.end() ? nullptr : &ior->second,
          opacity == node.links.end() ? nullptr : &opacity->second,
          emission_color == node.links.end() ? nullptr : &emission_color->second,
          emission_luminance == node.links.end() ? nullptr : &emission_luminance->second,
          normal == node.links.end() ? nullptr : &normal->second,
          coat_normal == node.links.end() ? nullptr : &coat_normal->second,
          coat_weight == node.links.end() ? nullptr : &coat_weight->second,
          coat_color == node.links.end() ? nullptr : &coat_color->second,
          coat_roughness == node.links.end() ? nullptr : &coat_roughness->second,
          coat_ior == node.links.end() ? nullptr : &coat_ior->second,
          fuzz_weight == node.links.end() ? nullptr : &fuzz_weight->second,
          fuzz_color == node.links.end() ? nullptr : &fuzz_color->second,
          fuzz_roughness == node.links.end() ? nullptr : &fuzz_roughness->second})
    {
      if (link == nullptr) {
        continue;
      }
      if (!ctx.valid_link(*link, link->type)) {
        return false;
      }
    }
    if ((base_color != node.links.end() && base_color->second.type != Type::Color3) ||
        (base_weight != node.links.end() && base_weight->second.type != Type::Float) ||
        (diffuse_roughness != node.links.end() &&
         diffuse_roughness->second.type != Type::Float) ||
        (metalness != node.links.end() && metalness->second.type != Type::Float) ||
        (roughness != node.links.end() && roughness->second.type != Type::Float) ||
        (ior != node.links.end() && ior->second.type != Type::Float) ||
        (opacity != node.links.end() && opacity->second.type != Type::Float) ||
        (emission_color != node.links.end() && emission_color->second.type != Type::Color3) ||
        (emission_luminance != node.links.end() &&
         emission_luminance->second.type != Type::Float) ||
        (normal != node.links.end() && normal->second.type != Type::Vector3) ||
        (coat_normal != node.links.end() && coat_normal->second.type != Type::Vector3) ||
        (coat_weight != node.links.end() && coat_weight->second.type != Type::Float) ||
        (coat_color != node.links.end() && coat_color->second.type != Type::Color3) ||
        (coat_roughness != node.links.end() && coat_roughness->second.type != Type::Float) ||
        (coat_ior != node.links.end() && coat_ior->second.type != Type::Float) ||
        (fuzz_weight != node.links.end() && fuzz_weight->second.type != Type::Float) ||
        (fuzz_color != node.links.end() && fuzz_color->second.type != Type::Color3) ||
        (fuzz_roughness != node.links.end() && fuzz_roughness->second.type != Type::Float) ||
        (base_color != node.links.end() && has_base_color_value) ||
        (base_weight != node.links.end() && has_base_weight_value) ||
        (diffuse_roughness != node.links.end() && has_diffuse_roughness_value) ||
        (metalness != node.links.end() && has_metalness_value) ||
        (roughness != node.links.end() && has_roughness_value) ||
        (ior != node.links.end() && has_ior_value) ||
        (opacity != node.links.end() && has_opacity_value) ||
        (emission_color != node.links.end() && has_emission_color_value) ||
        (emission_luminance != node.links.end() && has_emission_luminance_value) ||
        (coat_weight != node.links.end() && has_coat_weight_value) ||
        (coat_color != node.links.end() && has_coat_color_value) ||
        (coat_roughness != node.links.end() && has_coat_roughness_value) ||
        (coat_ior != node.links.end() && has_coat_ior_value) ||
        (fuzz_weight != node.links.end() && has_fuzz_weight_value) ||
        (fuzz_color != node.links.end() && has_fuzz_color_value) ||
        (fuzz_roughness != node.links.end() && has_fuzz_roughness_value) ||
        node.links.size() !=
            size_t(base_color != node.links.end()) + size_t(base_weight != node.links.end()) +
                size_t(diffuse_roughness != node.links.end()) +
                size_t(metalness != node.links.end()) + size_t(roughness != node.links.end()) +
                size_t(ior != node.links.end()) + size_t(opacity != node.links.end()) +
                size_t(emission_color != node.links.end()) +
                size_t(emission_luminance != node.links.end()) +
                size_t(normal != node.links.end()) + size_t(coat_normal != node.links.end()) +
                size_t(coat_weight != node.links.end()) +
                size_t(coat_color != node.links.end()) +
                size_t(coat_roughness != node.links.end()) +
                size_t(coat_ior != node.links.end()) + size_t(fuzz_weight != node.links.end()) +
                size_t(fuzz_color != node.links.end()) +
                size_t(fuzz_roughness != node.links.end()) ||
        node.inputs.size() !=
            size_t(has_base_weight_value) + size_t(has_diffuse_roughness_value) +
                size_t(has_metalness_value) + size_t(has_roughness_value) +
                size_t(has_ior_value) + size_t(has_opacity_value) +
                size_t(has_emission_luminance_value) + size_t(has_coat_weight_value) +
                size_t(has_coat_roughness_value) + size_t(has_coat_ior_value) +
                size_t(has_fuzz_weight_value) + size_t(has_fuzz_roughness_value) ||
        node.color3_inputs.size() !=
            size_t(has_base_color_value) + size_t(has_emission_color_value) +
                size_t(has_coat_color_value) + size_t(has_fuzz_color_value) ||
        !node.int_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* The god chain's trailing unsupported-node rejection (a flavor matching
   * no branch above fell through every chain branch before the move). */
  return false;
}

/* graph.cpp's creation-pass arms: the open_pbr_anisotropy seg2 arm and the
 * segment's trailing PrincipledBsdf arm (OpenPBR's creation path), with the
 * segment's shared name/registration tail. */
bool lower_create_surface_openpbr(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;

  if (node.nodedef == open_pbr_anisotropy_id) {
    MathNode *aniso_invert = graph->create_node<MathNode>();
    aniso_invert->name = node.name + ".aniso_invert";
    aniso_invert->set_math_type(NODE_MATH_SUBTRACT);
    aniso_invert->set_value1(1.0f);
    if (const auto v = node.inputs.find("anisotropy"); v != node.inputs.end()) {
      aniso_invert->set_value2(v->second);
    }
    ctx.lowered_nodes.emplace(aniso_invert->name, aniso_invert);

    MathNode *aniso_invert_sq = graph->create_node<MathNode>();
    aniso_invert_sq->name = node.name + ".aniso_invert_sq";
    aniso_invert_sq->set_math_type(NODE_MATH_MULTIPLY);
    ctx.lowered_nodes.emplace(aniso_invert_sq->name, aniso_invert_sq);

    MathNode *denom = graph->create_node<MathNode>();
    denom->name = node.name + ".denom";
    denom->set_math_type(NODE_MATH_ADD);
    denom->set_value2(1.0f);
    ctx.lowered_nodes.emplace(denom->name, denom);

    MathNode *fraction = graph->create_node<MathNode>();
    fraction->name = node.name + ".fraction";
    fraction->set_math_type(NODE_MATH_DIVIDE);
    fraction->set_value1(2.0f);
    ctx.lowered_nodes.emplace(fraction->name, fraction);

    MathNode *sqrt = graph->create_node<MathNode>();
    sqrt->name = node.name + ".sqrt";
    sqrt->set_math_type(NODE_MATH_SQRT);
    ctx.lowered_nodes.emplace(sqrt->name, sqrt);

    MathNode *rough_sq = graph->create_node<MathNode>();
    rough_sq->name = node.name + ".rough_sq";
    rough_sq->set_math_type(NODE_MATH_MULTIPLY);
    if (const auto v = node.inputs.find("roughness"); v != node.inputs.end()) {
      rough_sq->set_value1(v->second);
      rough_sq->set_value2(v->second);
    }
    ctx.lowered_nodes.emplace(rough_sq->name, rough_sq);

    MathNode *alpha_x = graph->create_node<MathNode>();
    alpha_x->name = node.name + ".alpha_x";
    alpha_x->set_math_type(NODE_MATH_MULTIPLY);
    ctx.lowered_nodes.emplace(alpha_x->name, alpha_x);

    MathNode *alpha_y = graph->create_node<MathNode>();
    alpha_y->name = node.name + ".alpha_y";
    alpha_y->set_math_type(NODE_MATH_MULTIPLY);
    ctx.lowered_nodes.emplace(alpha_y->name, alpha_y);

    lowered = graph->create_node<CombineXYZNode>();
    static_cast<CombineXYZNode *>(lowered)->set_z(0.0f);
  }
  else {
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    if (const auto input = node.color3_inputs.find("base_color");
        input != node.color3_inputs.end())
    {
      principled->set_base_color(input->second);
    }
    if (const auto input = node.inputs.find("base_weight"); input != node.inputs.end()) {
      principled->set_base_weight(input->second);
    }
    if (const auto input = node.inputs.find("base_diffuse_roughness");
        input != node.inputs.end())
    {
      principled->set_diffuse_roughness(input->second);
    }
    if (const auto input = node.inputs.find("base_metalness"); input != node.inputs.end()) {
      principled->set_metallic(input->second);
    }
    if (const auto input = node.inputs.find("specular_roughness");
        input != node.inputs.end())
    {
      principled->set_roughness(input->second);
    }
    if (const auto input = node.inputs.find("specular_ior"); input != node.inputs.end()) {
      principled->set_ior(input->second);
    }
    if (const auto input = node.inputs.find("geometry_opacity"); input != node.inputs.end())
    {
      principled->set_alpha(input->second);
    }
    if (const auto input = node.color3_inputs.find("emission_color");
        input != node.color3_inputs.end())
    {
      principled->set_emission_color(input->second);
    }
    if (const auto input = node.inputs.find("emission_luminance");
        input != node.inputs.end())
    {
      principled->set_emission_strength(input->second);
    }
    if (const auto input = node.inputs.find("coat_weight"); input != node.inputs.end()) {
      principled->set_coat_weight(input->second);
    }
    if (const auto input = node.color3_inputs.find("coat_color");
        input != node.color3_inputs.end())
    {
      principled->set_coat_tint(input->second);
    }
    if (const auto input = node.inputs.find("coat_roughness"); input != node.inputs.end()) {
      principled->set_coat_roughness(input->second);
    }
    /* OpenPBR's coat_ior default is 1.6, not Principled's 1.5; the coat-on-base terms in
     * the connect phase (lower_open_pbr_coat_base) use the same value. Only set when the
     * coat can be active, so coat-less surfaces lower exactly as before. */
    if (open_pbr_coat_may_be_active(node)) {
      principled->set_coat_ior(open_pbr_default_coat_ior);
    }
    if (const auto input = node.inputs.find("coat_ior"); input != node.inputs.end()) {
      principled->set_coat_ior(input->second);
    }
    if (const auto input = node.inputs.find("fuzz_weight"); input != node.inputs.end()) {
      principled->set_sheen_weight(input->second);
    }
    if (const auto input = node.color3_inputs.find("fuzz_color");
        input != node.color3_inputs.end())
    {
      principled->set_sheen_tint(input->second);
    }
    if (const auto input = node.inputs.find("fuzz_roughness"); input != node.inputs.end()) {
      principled->set_sheen_roughness(input->second);
    }
    lowered = principled;
  }
  /* Fail-closed replacement for the segment's unguarded tail dereference:
   * both admitted ids have a creation arm above, so this path is
   * unreachable (P8b class). */
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no surface-model creation lowering");
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* graph.cpp's connection-pass branch for open_pbr_anisotropy and the
 * connect loop's OpenPBR tail (coat-on-base terms + surface-terminal
 * wiring). */
bool lower_connect_surface_openpbr(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (node.nodedef == open_pbr_anisotropy_id) {
    ShaderNode *aniso_invert = ctx.require_lowered(node.name + ".aniso_invert", node);
    if (aniso_invert == nullptr) {
      return false;
    }
    ShaderNode *aniso_invert_sq = ctx.require_lowered(node.name + ".aniso_invert_sq", node);
    if (aniso_invert_sq == nullptr) {
      return false;
    }
    ShaderNode *denom = ctx.require_lowered(node.name + ".denom", node);
    if (denom == nullptr) {
      return false;
    }
    ShaderNode *fraction = ctx.require_lowered(node.name + ".fraction", node);
    if (fraction == nullptr) {
      return false;
    }
    ShaderNode *sqrt = ctx.require_lowered(node.name + ".sqrt", node);
    if (sqrt == nullptr) {
      return false;
    }
    ShaderNode *rough_sq = ctx.require_lowered(node.name + ".rough_sq", node);
    if (rough_sq == nullptr) {
      return false;
    }
    ShaderNode *alpha_x = ctx.require_lowered(node.name + ".alpha_x", node);
    if (alpha_x == nullptr) {
      return false;
    }
    ShaderNode *alpha_y = ctx.require_lowered(node.name + ".alpha_y", node);
    if (alpha_y == nullptr) {
      return false;
    }
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }

    if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     aniso_invert->input("Value2"));
    }
    graph->connect(aniso_invert->output("Value"), aniso_invert_sq->input("Value1"));
    graph->connect(aniso_invert->output("Value"), aniso_invert_sq->input("Value2"));
    graph->connect(aniso_invert_sq->output("Value"), denom->input("Value1"));
    graph->connect(denom->output("Value"), fraction->input("Value2"));
    graph->connect(fraction->output("Value"), sqrt->input("Value1"));

    if (const auto link = node.links.find("roughness"); link != node.links.end()) {
      ShaderOutput *roughness = ctx.resolve_output(link->second);
      graph->connect(roughness, rough_sq->input("Value1"));
      graph->connect(roughness, rough_sq->input("Value2"));
    }
    graph->connect(rough_sq->output("Value"), alpha_x->input("Value1"));
    graph->connect(sqrt->output("Value"), alpha_x->input("Value2"));
    graph->connect(aniso_invert->output("Value"), alpha_y->input("Value1"));
    graph->connect(alpha_x->output("Value"), alpha_y->input("Value2"));
    graph->connect(alpha_x->output("Value"), combine->input("X"));
    graph->connect(alpha_y->output("Value"), combine->input("Y"));
    return true;
  }
  if (node.nodedef != open_pbr_surface_id) {
    return true;
  }
  ShaderNode *surface_node = ctx.require_lowered(node.name, node);
    if (surface_node == nullptr) {
      return false;
    }
  const auto open_pbr_link = [&](const char *input) -> ShaderOutput * {
    const auto link = node.links.find(input);
    return link == node.links.end() ? nullptr :
                                      ctx.resolve_output(link->second);
  };
  PrincipledBsdfNode *open_pbr_principled = dynamic_cast<PrincipledBsdfNode *>(surface_node);
  const bool open_pbr_coat_base = open_pbr_principled != nullptr &&
                                  open_pbr_coat_may_be_active(node);
  if (open_pbr_coat_base) {
    /* Coat darkening and the coat-relative base IOR (see lower_open_pbr_coat_base). The
     * Principled Base Color / IOR literals set at creation are the OpenPBR values or
     * defaults; replace them (or the links) with the coated-base terms. */
    const auto literal = [&](const char *input, const float fallback) {
      const auto value = node.inputs.find(input);
      return value == node.inputs.end() ? fallback : value->second;
    };
    const auto base_color_literal = node.color3_inputs.find("base_color");
    OpenPbrCoatBaseBuilder builder(graph, node.name);
    const OpenPbrCoatBase coat_base = lower_open_pbr_coat_base(
        builder,
        {base_color_literal == node.color3_inputs.end() ?
             make_float3(open_pbr_default_base_color,
                         open_pbr_default_base_color,
                         open_pbr_default_base_color) :
             base_color_literal->second,
         open_pbr_link("base_color")},
        {literal("specular_ior", open_pbr_default_specular_ior), open_pbr_link("specular_ior")},
        {literal("coat_weight", 0.0f), open_pbr_link("coat_weight")},
        {literal("coat_ior", open_pbr_default_coat_ior), open_pbr_link("coat_ior")});
    if (coat_base.base_color.link != nullptr) {
      graph->connect(coat_base.base_color.link, open_pbr_principled->input("Base Color"));
    }
    else {
      open_pbr_principled->set_base_color(coat_base.base_color.value);
    }
    if (coat_base.ior.link != nullptr) {
      graph->connect(coat_base.ior.link, open_pbr_principled->input("IOR"));
    }
    else {
      open_pbr_principled->set_ior(coat_base.ior.value);
    }
  }
  else {
    if (ShaderOutput *base_color = open_pbr_link("base_color")) {
      graph->connect(base_color, surface_node->input("Base Color"));
    }
  }
  if (const auto base_weight = node.links.find("base_weight"); base_weight != node.links.end()) {
    graph->connect(ctx.resolve_output(base_weight->second),
                   surface_node->input("Base Weight"));
  }
  if (const auto diffuse_roughness = node.links.find("base_diffuse_roughness");
      diffuse_roughness != node.links.end())
  {
    graph->connect(ctx.resolve_output(diffuse_roughness->second),
                   surface_node->input("Diffuse Roughness"));
  }
  if (const auto metalness = node.links.find("base_metalness"); metalness != node.links.end()) {
    graph->connect(ctx.resolve_output(metalness->second),
                   surface_node->input("Metallic"));
  }
  if (const auto roughness = node.links.find("specular_roughness");
      roughness != node.links.end())
  {
    graph->connect(ctx.resolve_output(roughness->second),
                   surface_node->input("Roughness"));
  }
  if (const auto ior = node.links.find("specular_ior");
      ior != node.links.end() && !open_pbr_coat_base)
  {
    graph->connect(ctx.resolve_output(ior->second),
                   surface_node->input("IOR"));
  }
  if (const auto opacity = node.links.find("geometry_opacity"); opacity != node.links.end()) {
    graph->connect(ctx.resolve_output(opacity->second),
                   surface_node->input("Alpha"));
  }
  if (const auto emission_color = node.links.find("emission_color");
      emission_color != node.links.end())
  {
    graph->connect(ctx.resolve_output(emission_color->second),
                   surface_node->input("Emission Color"));
  }
  if (const auto emission_luminance = node.links.find("emission_luminance");
      emission_luminance != node.links.end())
  {
    graph->connect(ctx.resolve_output(emission_luminance->second),
                   surface_node->input("Emission Strength"));
  }
  if (const auto coat_weight = node.links.find("coat_weight"); coat_weight != node.links.end()) {
    graph->connect(ctx.resolve_output(coat_weight->second),
                   surface_node->input("Coat Weight"));
  }
  if (const auto coat_color = node.links.find("coat_color"); coat_color != node.links.end()) {
    graph->connect(ctx.resolve_output(coat_color->second),
                   surface_node->input("Coat Tint"));
  }
  if (const auto coat_roughness = node.links.find("coat_roughness");
      coat_roughness != node.links.end())
  {
    graph->connect(ctx.resolve_output(coat_roughness->second),
                   surface_node->input("Coat Roughness"));
  }
  if (const auto coat_ior = node.links.find("coat_ior"); coat_ior != node.links.end()) {
    graph->connect(ctx.resolve_output(coat_ior->second),
                   surface_node->input("Coat IOR"));
  }
  if (const auto fuzz_weight = node.links.find("fuzz_weight"); fuzz_weight != node.links.end()) {
    graph->connect(ctx.resolve_output(fuzz_weight->second),
                   surface_node->input("Sheen Weight"));
  }
  if (const auto fuzz_color = node.links.find("fuzz_color"); fuzz_color != node.links.end()) {
    graph->connect(ctx.resolve_output(fuzz_color->second),
                   surface_node->input("Sheen Tint"));
  }
  if (const auto fuzz_roughness = node.links.find("fuzz_roughness");
      fuzz_roughness != node.links.end())
  {
    graph->connect(ctx.resolve_output(fuzz_roughness->second),
                   surface_node->input("Sheen Roughness"));
  }
  if (const auto normal = node.links.find("geometry_normal"); normal != node.links.end()) {
    graph->connect(ctx.resolve_output(normal->second),
                   surface_node->input("Normal"));
  }
  if (const auto coat_normal = node.links.find("geometry_coat_normal");
      coat_normal != node.links.end())
  {
    graph->connect(ctx.resolve_output(coat_normal->second),
                   surface_node->input("Coat Normal"));
  }
  /* An OpenPBR consumed as a surfaceshader operand (two-sided
   * surfacematerial, mix_surfaceshader) feeds its consumer instead. */
  if (!ctx.surface_shader_consumer(node.name)) {
    graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
  }
  return true;
}

}  // namespace

void register_surface_openpbr_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers;
  handlers.validate = validate_surface_openpbr;
  handlers.lower_create = lower_create_surface_openpbr;
  handlers.lower_connect = lower_connect_surface_openpbr;
  for (const char *id : {open_pbr_surface_id, open_pbr_anisotropy_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
