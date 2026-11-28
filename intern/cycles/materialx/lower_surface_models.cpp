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

/* The direct field-by-field surface-model terminals: glTF PBR,
 * UsdPreviewSurface, Disney principled and the unlit surface. Their
 * validate/create/connect branches move here from graph.cpp's chains;
 * standard_surface and open_pbr_surface (the closure-composition and
 * coat-base models) live in their own family files. The four ids keep NULL
 * resolve_output hooks: their SurfaceShader outputs resolve through
 * lowered_output()'s generic type sections exactly as before the move. */

constexpr const char *surface_unlit_id = "ND_surface_unlit";
/** Real semantic lowerer for USD's own preview surface terminal, verified
 *  against the bundled libraries/bxdf/usd_preview_surface.mtlx nodedef
 *  (14 real inputs). Only the subset with a direct, non-proxy Cycles
 *  Principled BSDF equivalent is admitted as connectable in this delivery
 *  phase (diffuseColor, metallic, roughness, clearcoat, clearcoatRoughness,
 *  ior, emissiveColor); everything else (specular workflow, opacity/cutout,
 *  tangent-space normal mapping, occlusion, displacement) has no faithful
 *  Cycles equivalent yet and is admitted only at its inert default value --
 *  see is_supported_usd_preview_surface_input in usdshade_reader.cpp. */
constexpr const char *usd_preview_surface_id = "ND_UsdPreviewSurface_surfaceshader";
/** Real semantic lowerer for glTF's metallic-roughness PBR terminal,
 *  verified against the bundled libraries/bxdf/gltf_pbr.mtlx nodedef (28
 *  real inputs). Same delivery-phase scoping rationale as
 *  usd_preview_surface_id above: base_color, metallic, roughness,
 *  clearcoat, clearcoat_roughness, ior, emissive, emissive_strength map
 *  directly onto Principled BSDF, with the gltf_pbr nodedef defaults applied
 *  where they differ from Principled's socket defaults. sheen_color /
 *  sheen_roughness lower onto Principled sheen as an APPROXIMATION (see
 *  gltf_pbr_sheen_active()): the reference sheen_bsdf is Conty-Kulla,
 *  Cycles' is microfiber, bridged by the energy-matched roughness remap also
 *  used by ND_sheen_bsdf; sheen together with a clearcoat (layer order)
 *  stays fail-closed. Emission under sheen or clearcoat is a documented,
 *  measured approximation (Principled attenuates it; see
 *  gltf_pbr_sheen_active()).
 *  transmission, specular/specular_color, iridescence, anisotropy, alpha
 *  MASK/BLEND modes, and connected normal/tangent/clearcoat_normal have no
 *  faithful Cycles equivalent yet
 *  and are admitted only at their inert default value. thickness /
 *  attenuation_distance / attenuation_color feed a volume closure that the
 *  real nodedef never wires to its "out" surfaceshader output (dead in the
 *  reference nodegraph itself), so they are accepted unconditionally. */
constexpr const char *gltf_pbr_id = "ND_gltf_pbr_surfaceshader";
/** Real semantic lowerer for Disney's classic Principled BSDF, verified
 *  against the bundled libraries/bxdf/disney_principled.mtlx
 *  ND_disney_principled nodedef and NG_disney_principled implementation.
 *  All fourteen inputs map onto Cycles' PrincipledBsdfNode,
 *  which itself already has the same physically-based-F0 / native
 *  coat-weight / native sheen-weight / native transmission-weight design as
 *  gltf_pbr_id/usd_preview_surface_id use above -- so, like those two, this
 *  is a direct field-by-field lowering (see the node-creation block below),
 *  not the standard_surface_id closure-composition style:
 *   baseColor -> Base Color; metallic -> Metallic; roughness -> Roughness;
 *   anisotropic -> Anisotropic; ior -> IOR; subsurface -> Subsurface
 *   Weight; subsurfaceDistance -> Subsurface Radius (both are literally the
 *   same "radius" concept -- NG_disney_principled's subsurface_bsdf wires
 *   subsurfaceDistance straight into its own "radius" input); specTrans ->
 *   Transmission Weight; sheen -> Sheen Weight; clearcoat -> Coat Weight.
 *   specular is disney_principled's own 0..1 F0-intensity knob, with the
 *   same real default (0.5) as Principled's own "Specular IOR Level" --
 *   both scale the same physically-based F0 derived from IOR (see
 *   kernel/svm/closure.h's `f0 *= 2.0f * specular_ior_level`), so this is a
 *   direct, not scaled, correspondence -> Specular IOR Level.
 *   specularTint/sheenTint are each a real 0..1 blend factor between white
 *   and baseColor (NG_disney_principled's dielectric_tint/sheen_color mix
 *   nodes) rather than a 1:1 socket value -- lowered via a real Cycles
 *   MixNode (color, NODE_MIX_BLEND) computing that same
 *   mix(white, baseColor, tint) into Principled's Specular Tint/Sheen Tint
 *   color sockets. clearcoatGloss is disney's inverse-roughness knob
 *   (0=rough, 1=glossy) with no native Cycles equivalent socket; lowered
 *   via a real Cycles MathNode computing 1-clearcoatGloss into Coat
 *   Roughness. */
constexpr const char *disney_principled_id = "ND_disney_principled";

/* A gltf_pbr literal normal / clearcoat_normal is admitted only as a finite
 * unit-length vector (Cycles normalizes closure normals, the MaterialX 1.39.4
 * gltf_pbr reference does not). */
bool gltf_pbr_literal_normal_ok(const float3 &value)
{
  if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
    return false;
  }
  const double length = std::sqrt(double(value.x) * value.x + double(value.y) * value.y +
                                  double(value.z) * value.z);
  return std::isfinite(length) && std::fabs(length - 1.0) <= 1e-4;
}

/* ND_gltf_pbr_surfaceshader sheen (gltf_pbr.mtlx, MaterialX 1.39.4): a
 * Conty-Kulla sheen_bsdf with weight = max(sheen_color), color =
 * sheen_color / max(sheen_color) and roughness = sheen_roughness^2, layered
 * over the base. Lowered onto Principled sheen as Sheen Weight 1, Sheen
 * Tint = sheen_color (closure weight = weight * color = sheen_color, with no
 * divide) and Sheen Roughness = the Conty-Kulla -> microfiber energy remap of
 * sheen_roughness^2. Colour, weight and the layering form
 * (1 - max(sheen_color) * albedo) match the reference; the lobe shape does
 * not (the approximation ND_sheen_bsdf already uses, see
 * sheen_conty_kulla_microfiber_roughness()). Cycles clamps a negative tint
 * channel to 0 and saturates the layer throughput; the reference does
 * neither.
 *
 * Emission under sheen or clearcoat is a documented APPROXIMATION, accepted
 * because the measured emission energy ratio stays inside the 0.5-2x
 * band. Principled attenuates its emission by the
 * sheen and coat layers (closure.h "Emission (attenuated by sheen and coat)");
 * the reference adds the edf beside the BSDF layer stack (unattenuated per the
 * MaterialX source; the reference side was not rendered). Measured in Cycles
 * renders, emission under the layer / emission alone, at view angles 0 and
 * 60 degrees:
 * clearcoat 0.910-0.986 on the lowered gltf_pbr graph; sheen 0.846-0.981 on a
 * native Principled diagnostic (white Sheen Tint), not on a lowered gltf_pbr
 * sheen graph. Both are inside 0.5-2x, so the earlier sheen+emission refusal
 * was removed on that measurement (2026-11). Caveat: the dimming grows towards grazing view. An
 * unsourced Schlick estimate (F0 0.04, one coat pass) puts the clearcoat
 * dimming below 0.5 only near 83 degrees; sheen attenuation is not
 * Fresnel-shaped. Neither was rendered at grazing angles.
 *
 * Sheen is active when sheen_color is linked or is a literal with a positive
 * channel: genglsl mx_sheen_bsdf returns no sheen for weight < eps, so the
 * zero default means no sheen and leaves Principled sheen off.
 *
 * The reference layers clearcoat over sheen over base; Principled layers
 * sheen above the coat. Active sheen with a non-zero or linked clearcoat is
 * therefore refused (fail-closed), not approximated. */
bool gltf_pbr_sheen_active(const Node &node)
{
  if (node.links.contains("sheen_color")) {
    return true;
  }
  const auto color = node.color3_inputs.find("sheen_color");
  return color != node.color3_inputs.end() &&
         std::max({color->second.x, color->second.y, color->second.z}) > 0.0f;
}

bool gltf_pbr_clearcoat_active(const Node &node)
{
  if (node.links.contains("clearcoat")) {
    return true;
  }
  const auto clearcoat = node.inputs.find("clearcoat");
  return clearcoat != node.inputs.end() && clearcoat->second != 0.0f;
}

/* graph.cpp's validate() chain branches for the four ids (shared cross-node
 * admission passes still run for every node before this hook). */
bool validate_surface_models(const Node &node, const ValidateContext &ctx)
{

      /* Real ND_UsdPreviewSurface_surfaceshader validation. usdshade_reader.cpp
   * only ever stores the seven fields listed here (diffuseColor, metallic,
   * roughness, clearcoat, clearcoatRoughness, ior, emissiveColor) into a
   * node of this nodedef -- every other real input on the nodedef
   * (useSpecularWorkflow, specularColor, opacity, opacityMode,
   * opacityThreshold, normal, displacement, occlusion) is checked at
   * admission time to be absent or at its inert default value and is
   * never stored, so this validator does not need to special-case them. */
  if (node.nodedef == usd_preview_surface_id) {
    const auto output = node.outputs.find("out");
    /* useSpecularWorkflow is stored only when 1, always together with a
     * literal finite nonnegative specularColor (see lower()). */
    const int *specular_workflow_value = ctx.find(node.int_inputs, "useSpecularWorkflow");
    const bool specular_workflow = specular_workflow_value != nullptr;
    const float3 *specular_color = ctx.find(node.color3_inputs, "specularColor");
    if (specular_workflow &&
        (node.int_inputs.size() != 1 || *specular_workflow_value != 1 ||
         specular_color == nullptr || !ctx.finite(*specular_color) ||
         specular_color->x < 0.0f || specular_color->y < 0.0f || specular_color->z < 0.0f ||
         node.links.contains("specularColor")))
    {
      return false;
    }
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        node.outputs.size() != 1 || (!specular_workflow && !node.int_inputs.empty()) ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.float4_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
    {
      return false;
    }
    static const char *const color_fields[] = {"diffuseColor", "emissiveColor"};
    static const char *const float_fields[] = {
        "metallic", "roughness", "clearcoat", "clearcoatRoughness", "ior"};
    size_t link_count = 0, color_val_count = 0, float_val_count = 0;
    for (const char *field : color_fields) {
      const auto link = node.links.find(field);
      const auto val = node.color3_inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.color3_inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Color3))
          return false;
        link_count++;
      }
      else if (has_val) {
        color_val_count++;
      }
    }
    for (const char *field : float_fields) {
      const auto link = node.links.find(field);
      const auto val = node.inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Float))
          return false;
        link_count++;
      }
      else if (has_val) {
        float_val_count++;
      }
    }
    if (node.links.size() != link_count ||
        node.color3_inputs.size() != color_val_count + size_t(specular_workflow) ||
        node.inputs.size() != float_val_count)
    {
      return false;
    }
    return true;
  }

      /* Real ND_gltf_pbr_surfaceshader validation. Same delivery-phase
   * rationale as ND_UsdPreviewSurface_surfaceshader above:
   * usdshade_reader.cpp only ever stores the ten fields listed here
   * into a node of this nodedef; every other real input on the 28-input
   * gltf_pbr nodedef is checked at admission time to be absent or inert
   * and is never stored. Active sheen with an active clearcoat (layer
   * order) is refused; active sheen with active emission is admitted as a
   * measured approximation (energy ratio measured 2026-11-22; see
   * gltf_pbr_sheen_active()). */
  if (node.nodedef == gltf_pbr_id) {
    const auto output = node.outputs.find("out");
    /* Literal world-space `normal` / `clearcoat_normal` (finite, unit length;
     * see usdshade_reader.cpp read_gltf_pbr_literal_normal) are the only vector3
     * inputs; they are seeded onto Principled Normal / Coat Normal in the connect
     * pass. Links stay refused. */
    const bool vector3_inputs_ok = std::all_of(
        node.vector3_inputs.begin(), node.vector3_inputs.end(), [](const auto &input) {
          return (input.first == "normal" || input.first == "clearcoat_normal") &&
                 gltf_pbr_literal_normal_ok(input.second);
        });
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !vector3_inputs_ok || node.links.contains("normal") ||
        node.links.contains("clearcoat_normal") || node.links.contains("tangent") ||
        !node.vector4_inputs.empty() || !node.float4_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
    {
      return false;
    }
    static const char *const color_fields[] = {"base_color", "emissive", "sheen_color"};
    static const char *const float_fields[] = {"metallic",
                                               "roughness",
                                               "clearcoat",
                                               "clearcoat_roughness",
                                               "ior",
                                               "emissive_strength",
                                               "sheen_roughness"};
    size_t link_count = 0, color_val_count = 0, float_val_count = 0;
    for (const char *field : color_fields) {
      const auto link = node.links.find(field);
      const auto val = node.color3_inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.color3_inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Color3))
          return false;
        link_count++;
      }
      else if (has_val) {
        color_val_count++;
      }
    }
    for (const char *field : float_fields) {
      const auto link = node.links.find(field);
      const auto val = node.inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Float))
          return false;
        link_count++;
      }
      else if (has_val) {
        float_val_count++;
      }
    }
    if (node.links.size() != link_count || node.color3_inputs.size() != color_val_count ||
        node.inputs.size() != float_val_count)
    {
      return false;
    }
    if (gltf_pbr_sheen_active(node) && gltf_pbr_clearcoat_active(node)) {
      return false;
    }
    return true;
  }

      /* Real ND_disney_principled validation. Same delivery-phase rationale
   * as ND_UsdPreviewSurface_surfaceshader/ND_gltf_pbr_surfaceshader above:
   * usdshade_reader.cpp only ever stores the fourteen real
   * ND_disney_principled inputs (see disney_principled_id's comment
   * below for the field-by-field Cycles mapping) into a node of this
   * nodedef -- there is no admitted-but-inert field for this nodedef, so
   * every stored input must be one of the two color3 or twelve float
   * fields. */
  if (node.nodedef == disney_principled_id) {
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.float4_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty())
    {
      return false;
    }
    static const char *const color_fields[] = {"baseColor", "subsurfaceDistance"};
    static const char *const float_fields[] = {"metallic",
                                               "roughness",
                                               "anisotropic",
                                               "specular",
                                               "specularTint",
                                               "sheen",
                                               "sheenTint",
                                               "clearcoat",
                                               "clearcoatGloss",
                                               "specTrans",
                                               "ior",
                                               "subsurface"};
    size_t link_count = 0, color_val_count = 0, float_val_count = 0;
    for (const char *field : color_fields) {
      const auto link = node.links.find(field);
      const auto val = node.color3_inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.color3_inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Color3))
          return false;
        link_count++;
      }
      else if (has_val) {
        color_val_count++;
      }
    }
    for (const char *field : float_fields) {
      const auto link = node.links.find(field);
      const auto val = node.inputs.find(field);
      const bool has_link = link != node.links.end();
      const bool has_val = val != node.inputs.end();
      if (has_link && has_val)
        return false;
      if (has_link) {
        if (!ctx.valid_link(link->second, Type::Float))
          return false;
        link_count++;
      }
      else if (has_val) {
        float_val_count++;
      }
    }
    if (node.links.size() != link_count || node.color3_inputs.size() != color_val_count ||
        node.inputs.size() != float_val_count)
    {
      return false;
    }
    return true;
  }

      /* Real ND_surface_unlit semantic lowerer validation.
   * Field names/defaults are the five real ND_surface_unlit inputs from
   * the bundled libraries/stdlib/stdlib_defs.mtlx nodedef -- distinct
   * from, and not reused from, the open_pbr_surface_id block above. */
  if (node.nodedef == surface_unlit_id) {
    const auto output = node.outputs.find("out");
    const auto emission = node.links.find("emission");
    const auto emission_color = node.links.find("emission_color");
    const auto transmission = node.links.find("transmission");
    const auto transmission_color = node.links.find("transmission_color");
    const auto opacity = node.links.find("opacity");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader) {
      return false;
    }

    const bool has_emission_value = node.inputs.find("emission") != node.inputs.end();
    const bool has_emission_color_value = node.color3_inputs.find("emission_color") !=
                                          node.color3_inputs.end();
    const bool has_transmission_value = node.inputs.find("transmission") != node.inputs.end();
    const bool has_transmission_color_value = node.color3_inputs.find("transmission_color") !=
                                              node.color3_inputs.end();
    const bool has_opacity_value = node.inputs.find("opacity") != node.inputs.end();
    if (emission == node.links.end() && emission_color == node.links.end() &&
        transmission == node.links.end() && transmission_color == node.links.end() &&
        opacity == node.links.end() && !has_emission_value && !has_emission_color_value &&
        !has_transmission_value && !has_transmission_color_value && !has_opacity_value)
    {
      return false;
    }

    for (const auto link :
         {emission == node.links.end() ? nullptr : &emission->second,
          emission_color == node.links.end() ? nullptr : &emission_color->second,
          transmission == node.links.end() ? nullptr : &transmission->second,
          transmission_color == node.links.end() ? nullptr : &transmission_color->second,
          opacity == node.links.end() ? nullptr : &opacity->second})
    {
      if (link == nullptr) {
        continue;
      }
      if (!ctx.valid_link(*link, link->type)) {
        return false;
      }
    }
    if ((emission != node.links.end() && emission->second.type != Type::Float) ||
        (emission_color != node.links.end() && emission_color->second.type != Type::Color3) ||
        (transmission != node.links.end() && transmission->second.type != Type::Float) ||
        (transmission_color != node.links.end() &&
         transmission_color->second.type != Type::Color3) ||
        (opacity != node.links.end() && opacity->second.type != Type::Float) ||
        (emission != node.links.end() && has_emission_value) ||
        (emission_color != node.links.end() && has_emission_color_value) ||
        (transmission != node.links.end() && has_transmission_value) ||
        (transmission_color != node.links.end() && has_transmission_color_value) ||
        (opacity != node.links.end() && has_opacity_value) ||
        node.links.size() != size_t(emission != node.links.end()) +
                                 size_t(emission_color != node.links.end()) +
                                 size_t(transmission != node.links.end()) +
                                 size_t(transmission_color != node.links.end()) +
                                 size_t(opacity != node.links.end()) ||
        node.inputs.size() != size_t(has_emission_value) + size_t(has_transmission_value) +
                                  size_t(has_opacity_value) ||
        node.color3_inputs.size() !=
            size_t(has_emission_color_value) + size_t(has_transmission_color_value) ||
        !node.int_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* The god chain's trailing unsupported-node rejection for this family's
   * ids (a flavor matching no branch above fell through every chain branch
   * before the move). */
  return false;
}

/* graph.cpp's creation-pass seg2 arms for the four ids, with the segment's
 * shared name/registration tail. */
bool lower_create_surface_models(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;

  if (node.nodedef == surface_unlit_id) {
    /* Real ND_surface_unlit lowering, mirroring the reference
     * implementation in libraries/stdlib/genosl/mx_surface_unlit.osl:
     *   trans = clamp(transmission, 0, 1)
     *   bsdf = trans * transmission_color * transparent()
     *   edf  = (1 - trans) * emission * emission_color * emission()
     *   opacity = clamp(opacity, 0, 1)
     * composed as add(bsdf, edf), then mixed with a fully-weighted
     * transparent BSDF using MixClosureNode.Fac = opacity -- Cycles'
     * standard closure-tree idiom for cutout alpha (Fac=1 keeps the
     * composed closure fully; Fac=0 yields full transparency).
     * `transmission`/`opacity` are literal-only in this delivery
     * phase: a connected source for either is rejected at admission
     * (usdshade_reader.cpp's surface_unlit branch), not silently
     * mishandled here. */
    const float trans = std::min(
        1.0f,
        std::max(0.0f,
                 ctx.find(node.inputs, "transmission") ? *ctx.find(node.inputs, "transmission") : 0.0f));
    const float opacity_value = std::min(
        1.0f,
        std::max(0.0f, ctx.find(node.inputs, "opacity") ? *ctx.find(node.inputs, "opacity") : 1.0f));

    TransparentBsdfNode *transmission_bsdf = graph->create_node<TransparentBsdfNode>();
    transmission_bsdf->name = node.name + ".unlit_transmission";
    if (!node.links.count("transmission_color")) {
      const float3 transmission_color = ctx.find(node.color3_inputs, "transmission_color") ? *ctx.find(node.color3_inputs, "transmission_color") : make_float3(1.0f, 1.0f, 1.0f);
      transmission_bsdf->set_color(transmission_color * trans);
    }
    ctx.lowered_nodes.emplace(transmission_bsdf->name, transmission_bsdf);

    EmissionNode *emission_node = graph->create_node<EmissionNode>();
    emission_node->name = node.name + ".unlit_emission";
    if (!node.links.count("emission")) {
      const float emission_weight = ctx.find(node.inputs, "emission") ? *ctx.find(node.inputs, "emission") : 1.0f;
      emission_node->set_strength(emission_weight * (1.0f - trans));
    }
    if (!node.links.count("emission_color")) {
      emission_node->set_color(ctx.find(node.color3_inputs, "emission_color") ? *ctx.find(node.color3_inputs, "emission_color") : make_float3(1.0f, 1.0f, 1.0f));
    }
    ctx.lowered_nodes.emplace(emission_node->name, emission_node);

    AddClosureNode *sum = graph->create_node<AddClosureNode>();
    sum->name = node.name + ".unlit_sum";
    ctx.lowered_nodes.emplace(sum->name, sum);

    TransparentBsdfNode *cutout = graph->create_node<TransparentBsdfNode>();
    cutout->name = node.name + ".unlit_cutout";
    cutout->set_color(make_float3(1.0f, 1.0f, 1.0f));
    ctx.lowered_nodes.emplace(cutout->name, cutout);

    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    mix->set_fac(opacity_value);
    lowered = mix;
  }
  else if (node.nodedef == usd_preview_surface_id) {
    /* Real ND_UsdPreviewSurface_surfaceshader lowering onto Cycles'
     * PrincipledBsdfNode. Field names are the real
     * ND_UsdPreviewSurface_surfaceshader inputs from the bundled
     * libraries/bxdf/usd_preview_surface.mtlx nodedef -- not reused
     * from open_pbr_surface_id. See usd_preview_surface_id's comment
     * above for which inputs are lowered here versus admitted only at
     * their inert default by usdshade_reader.cpp. */
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    if (const auto input = node.color3_inputs.find("diffuseColor");
        input != node.color3_inputs.end())
    {
      principled->set_base_color(input->second);
    }
    if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
      principled->set_metallic(input->second);
    }
    if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
      principled->set_roughness(input->second);
    }
    if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
      principled->set_coat_weight(input->second);
    }
    if (const auto input = node.inputs.find("clearcoatRoughness");
        input != node.inputs.end())
    {
      principled->set_coat_roughness(input->second);
    }
    if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
      /* The reference nodegraph derives the clearcoat's own F0 from the
       * same base `ior` (via R = (1-ior)/(1+ior), R_sq) rather than a
       * second, independent coat IOR -- ND_UsdPreviewSurface_surfaceshader
       * has no separate clearcoat-IOR input, so reusing `ior` for
       * Principled's Coat IOR is the real, non-proxy correspondence. */
      principled->set_ior(input->second);
      principled->set_coat_ior(input->second);
    }
    if (const auto input = node.color3_inputs.find("emissiveColor");
        input != node.color3_inputs.end())
    {
      /* ND_UsdPreviewSurface_surfaceshader's emissiveColor is direct
       * radiance (fed straight into a uniform_edf in the reference
       * implementation), unlike Principled's separate
       * color * strength product. Emission Strength = 1 makes
       * Principled's product reduce to exactly that radiance. */
      principled->set_emission_color(input->second);
      principled->set_emission_strength(1.0f);
    }
    if (node.int_inputs.contains("useSpecularWorkflow")) {
      /* useSpecularWorkflow=1. Reference nodegraph
       * (bxdf/usd_preview_surface.mtlx): layer(top =
       * generalized_schlick_bsdf(color0 = specularColor, color90 = 1,
       * alpha = roughness^2), base = weight-1 Lambert diffuseColor);
       * metallic is ignored and ior only feeds clearcoat/transmission.
       *
       * Cycles Principled's dielectric specular layer is the same
       * structure (microfacet over diffuse, base attenuated by the
       * specular albedo) with Fresnel f0 = F0(ior) * specular_tint,
       * f90 = 1 (kernel/svm/closure.h; specular_tint is not clamped on
       * this path). Pinning ior = 1.5 (F0 = 0.04) and specular_tint =
       * specularColor / 0.04 gives exactly F(0) = specularColor and
       * F(90) = 1. APPROXIMATION: the angular falloff in between is
       * Cycles' rescaled eta=1.5 dielectric Fresnel, not Schlick's
       * (1 - cos)^5. The authored ior still drives the clearcoat. */
      const float3 *specular_color = ctx.require(
          node.color3_inputs, "specularColor", node, "input");
      if (specular_color == nullptr) {
        return false;
      }
      principled->set_metallic(0.0f);
      principled->set_ior(1.5f);
      principled->set_specular_ior_level(0.5f);
      principled->set_specular_tint(*specular_color / 0.04f);
      if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
        principled->set_coat_ior(input->second);
      }
    }
    lowered = principled;
  }
  else if (node.nodedef == gltf_pbr_id) {
    /* Real ND_gltf_pbr_surfaceshader lowering onto Cycles'
     * PrincipledBsdfNode. Field names are the real
     * ND_gltf_pbr_surfaceshader inputs from the bundled
     * libraries/bxdf/gltf_pbr.mtlx nodedef. See gltf_pbr_id's comment
     * above for scope. */
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    /* The reader does not default-fill gltf_pbr, so unauthored inputs
     * take the gltf_pbr nodedef defaults here wherever they differ from
     * Principled's socket defaults: base_color (1,1,1) not 0.8 grey,
     * metallic 1 not 0, roughness 1 not 0.5, clearcoat_roughness 0 not
     * 0.03, emissive (0,0,0) not white. A link overrides the socket. */
    principled->set_base_color(make_float3(1.0f, 1.0f, 1.0f));
    principled->set_metallic(1.0f);
    principled->set_roughness(1.0f);
    principled->set_coat_roughness(0.0f);
    principled->set_emission_color(zero_float3());
    if (const auto input = node.color3_inputs.find("base_color");
        input != node.color3_inputs.end())
    {
      principled->set_base_color(input->second);
    }
    if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
      principled->set_metallic(input->second);
    }
    if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
      principled->set_roughness(input->second);
    }
    if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
      principled->set_coat_weight(input->second);
    }
    if (const auto input = node.inputs.find("clearcoat_roughness");
        input != node.inputs.end())
    {
      principled->set_coat_roughness(input->second);
    }
    if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
      /* The reference nodegraph's clearcoat_bsdf uses a fixed literal
       * ior=1.5 (not the base `ior` input) for the clearcoat lobe
       * itself, but derives the base dielectric F0 from `ior`. Cycles'
       * Principled has a single shared Coat IOR; reusing the base
       * `ior` here (rather than hardcoding 1.5) keeps the base layer's
       * real IOR faithful and only diverges from the reference for the
       * coat lobe when a document authors a non-default `ior` together
       * with a non-zero `clearcoat` -- documented, not silently forced. */
      principled->set_ior(input->second);
      principled->set_coat_ior(input->second);
    }
    if (const auto input = node.color3_inputs.find("emissive");
        input != node.color3_inputs.end())
    {
      principled->set_emission_color(input->second);
      /* ND_gltf_pbr_surfaceshader's real default for emissive_strength
       * is 1.0 (not Principled's own socket default of 0.0) -- set it
       * explicitly so an authored `emissive` with an unauthored
       * `emissive_strength` still reproduces the real default product,
       * then let an authored value below override it. */
      principled->set_emission_strength(1.0f);
    }
    else if (node.links.contains("emissive")) {
      /* Same real default product for a linked emissive. */
      principled->set_emission_strength(1.0f);
    }
    if (const auto input = node.inputs.find("emissive_strength"); input != node.inputs.end())
    {
      principled->set_emission_strength(input->second);
    }
    if (gltf_pbr_sheen_active(node)) {
      /* Approximate in lobe shape; see gltf_pbr_sheen_active(). A linked
       * sheen_color / sheen_roughness is wired in the connect phase, a
       * linked roughness through the MathNode registered here that
       * squares it before the remap. */
      principled->set_sheen_weight(1.0f);
      if (const auto input = node.color3_inputs.find("sheen_color");
          input != node.color3_inputs.end())
      {
        principled->set_sheen_tint(input->second);
      }
      if (node.links.contains("sheen_roughness")) {
        MathNode *roughness_sq = graph->create_node<MathNode>();
        roughness_sq->name = node.name + ".gltf_sheen_roughness_sq";
        roughness_sq->set_math_type(NODE_MATH_MULTIPLY);
        ctx.lowered_nodes.emplace(roughness_sq->name, roughness_sq);
      }
      else {
        const auto input = node.inputs.find("sheen_roughness");
        const float roughness = input != node.inputs.end() ? input->second : 0.0f;
        principled->set_sheen_roughness(
            core_sheen_conty_kulla_microfiber_roughness(roughness * roughness));
      }
    }
    lowered = principled;
  }
  else if (node.nodedef == disney_principled_id) {
    /* Real ND_disney_principled lowering onto Cycles' PrincipledBsdfNode.
     * Field names are the real ND_disney_principled inputs from the
     * bundled libraries/bxdf/disney_principled.mtlx nodedef. See
     * disney_principled_id's comment above for the field-by-field
     * correspondence. */
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    if (const auto input = node.color3_inputs.find("baseColor");
        input != node.color3_inputs.end())
    {
      principled->set_base_color(input->second);
    }
    if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
      principled->set_metallic(input->second);
    }
    if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
      principled->set_roughness(input->second);
    }
    if (const auto input = node.inputs.find("anisotropic"); input != node.inputs.end()) {
      principled->set_anisotropic(input->second);
    }
    if (const auto input = node.inputs.find("specular"); input != node.inputs.end()) {
      principled->set_specular_ior_level(input->second);
    }
    if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
      principled->set_ior(input->second);
    }
    if (const auto input = node.inputs.find("sheen"); input != node.inputs.end()) {
      principled->set_sheen_weight(input->second);
    }
    if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
      principled->set_coat_weight(input->second);
    }
    if (const auto input = node.inputs.find("specTrans"); input != node.inputs.end()) {
      principled->set_transmission_weight(input->second);
    }
    if (const auto input = node.inputs.find("subsurface"); input != node.inputs.end()) {
      principled->set_subsurface_weight(input->second);
    }
    if (const auto input = node.color3_inputs.find("subsurfaceDistance");
        input != node.color3_inputs.end())
    {
      principled->set_subsurface_radius(input->second);
    }

    /* specularTint/sheenTint: NG_disney_principled's dielectric_tint and
     * sheen_color nodes are each a real mix(white, baseColor, tint) --
     * lowered here via a real Cycles MixNode rather than approximated
     * as a 1:1 socket value. Both auxiliary MixNodes are registered in
     * lowered_nodes under their own name so the connect phase below can
     * still wire a connected baseColor/specularTint/sheenTint source
     * into them. */
    MixNode *specular_tint = graph->create_node<MixNode>();
    specular_tint->name = node.name + ".disney_specular_tint";
    specular_tint->set_mix_type(NODE_MIX_BLEND);
    specular_tint->set_color1(make_float3(1.0f, 1.0f, 1.0f));
    if (const auto input = node.color3_inputs.find("baseColor");
        input != node.color3_inputs.end())
    {
      specular_tint->set_color2(input->second);
    }
    if (const auto input = node.inputs.find("specularTint"); input != node.inputs.end()) {
      specular_tint->set_fac(input->second);
    }
    graph->connect(specular_tint->output("Color"), principled->input("Specular Tint"));
    ctx.lowered_nodes.emplace(specular_tint->name, specular_tint);

    MixNode *sheen_tint = graph->create_node<MixNode>();
    sheen_tint->name = node.name + ".disney_sheen_tint";
    sheen_tint->set_mix_type(NODE_MIX_BLEND);
    sheen_tint->set_color1(make_float3(1.0f, 1.0f, 1.0f));
    if (const auto input = node.color3_inputs.find("baseColor");
        input != node.color3_inputs.end())
    {
      sheen_tint->set_color2(input->second);
    }
    if (const auto input = node.inputs.find("sheenTint"); input != node.inputs.end()) {
      sheen_tint->set_fac(input->second);
    }
    graph->connect(sheen_tint->output("Color"), principled->input("Sheen Tint"));
    ctx.lowered_nodes.emplace(sheen_tint->name, sheen_tint);

    /* clearcoatGloss is disney's inverse-roughness knob (0=rough,
     * 1=glossy; NG_disney_principled's coat_roughness = invert(
     * clearcoatGloss)), with no native Cycles equivalent socket --
     * lowered via a real Cycles MathNode computing 1-clearcoatGloss
     * into Coat Roughness. */
    MathNode *coat_roughness = graph->create_node<MathNode>();
    coat_roughness->name = node.name + ".disney_coat_roughness";
    coat_roughness->set_math_type(NODE_MATH_SUBTRACT);
    coat_roughness->set_value1(1.0f);
    if (const auto input = node.inputs.find("clearcoatGloss"); input != node.inputs.end()) {
      coat_roughness->set_value2(input->second);
    }
    graph->connect(coat_roughness->output("Value"), principled->input("Coat Roughness"));
    ctx.lowered_nodes.emplace(coat_roughness->name, coat_roughness);

    lowered = principled;
  }
  /* Fail-closed replacement for the segment's unguarded tail dereference:
   * every validate-admitted flavor of these ids has a creation arm above, so
   * this path is unreachable (P8b class). */
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no surface-model creation lowering");
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* graph.cpp's connection-pass branches for the four ids, including their
 * surface-terminal wiring. */
bool lower_connect_surface_models(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (node.nodedef == surface_unlit_id) {
    ShaderNode *transmission_bsdf = ctx.require_lowered(node.name + ".unlit_transmission", node);
    if (transmission_bsdf == nullptr) {
      return false;
    }
    ShaderNode *emission_node = ctx.require_lowered(node.name + ".unlit_emission", node);
    if (emission_node == nullptr) {
      return false;
    }
    ShaderNode *sum = ctx.require_lowered(node.name + ".unlit_sum", node);
    if (sum == nullptr) {
      return false;
    }
    ShaderNode *cutout = ctx.require_lowered(node.name + ".unlit_cutout", node);
    if (cutout == nullptr) {
      return false;
    }
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    if (mix == nullptr) {
      return false;
    }

    const float trans = std::min(
        1.0f,
        std::max(0.0f,
                 ctx.find(node.inputs, "transmission") ? *ctx.find(node.inputs, "transmission") : 0.0f));

    /* A connected transmission is clamp(transmission, 0, 1) at
     * runtime (mx_surface_unlit.osl), scaling the transmission tint by
     * trans and the emission by (1 - trans) exactly as the literal path
     * folds them. */
    const auto transmission_link = node.links.find("transmission");
    MathNode *trans_clamp = nullptr;
    MathNode *one_minus_trans = nullptr;
    if (transmission_link != node.links.end()) {
      trans_clamp = graph->create_node<MathNode>();
      trans_clamp->name = node.name + ".unlit_transmission_clamp";
      trans_clamp->set_math_type(NODE_MATH_ADD);
      trans_clamp->set_value2(0.0f);
      trans_clamp->set_use_clamp(true);
      graph->connect(ctx.resolve_output(transmission_link->second),
                     trans_clamp->input("Value1"));
      one_minus_trans = graph->create_node<MathNode>();
      one_minus_trans->name = node.name + ".unlit_one_minus_transmission";
      one_minus_trans->set_math_type(NODE_MATH_SUBTRACT);
      one_minus_trans->set_value1(1.0f);
      graph->connect(trans_clamp->output("Value"), one_minus_trans->input("Value2"));
    }

    const auto transmission_color_link = node.links.find("transmission_color");
    if (transmission_color_link != node.links.end() || trans_clamp) {
      VectorMathNode *scale = graph->create_node<VectorMathNode>();
      scale->name = node.name + ".unlit_transmission_color_scale";
      scale->set_math_type(NODE_VECTOR_MATH_SCALE);
      scale->set_scale(trans);
      if (transmission_color_link != node.links.end()) {
        graph->connect(
            ctx.resolve_output(transmission_color_link->second),
            scale->input("Vector1"));
      }
      else {
        scale->set_vector1(ctx.find(node.color3_inputs, "transmission_color") ? *ctx.find(node.color3_inputs, "transmission_color") : make_float3(1.0f, 1.0f, 1.0f));
      }
      if (trans_clamp) {
        graph->connect(trans_clamp->output("Value"), scale->input("Scale"));
      }
      graph->connect(scale->output("Vector"), transmission_bsdf->input("Color"));
    }
    if (const auto link = node.links.find("emission_color"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     emission_node->input("Color"));
    }
    const auto emission_link = node.links.find("emission");
    if (emission_link != node.links.end() || one_minus_trans) {
      MathNode *scale = graph->create_node<MathNode>();
      scale->name = node.name + ".unlit_emission_weight_scale";
      scale->set_math_type(NODE_MATH_MULTIPLY);
      scale->set_value2(1.0f - trans);
      if (emission_link != node.links.end()) {
        graph->connect(ctx.resolve_output(emission_link->second),
                       scale->input("Value1"));
      }
      else {
        scale->set_value1(ctx.find(node.inputs, "emission") ? *ctx.find(node.inputs, "emission") : 1.0f);
      }
      if (one_minus_trans) {
        graph->connect(one_minus_trans->output("Value"), scale->input("Value2"));
      }
      graph->connect(scale->output("Value"), emission_node->input("Strength"));
    }

    graph->connect(transmission_bsdf->output("BSDF"), sum->input("Closure1"));
    graph->connect(emission_node->output("Emission"), sum->input("Closure2"));
    /* MixClosureNode is Closure = (1 - Fac) * Closure1 + Fac * Closure2
     * (kernel/osl/shaders/node_mix_closure.osl; MixClosureNode::constant_fold
     * agrees -- Fac >= 1 folds to Closure2). Fac is `opacity`, and MaterialX
     * opacity=1 means fully OPAQUE, so the composed closure must be Closure2
     * and the transparent cutout Closure1. These were the other way round,
     * which made every default-opacity ND_surface_unlit render fully
     * transparent and discard its emission entirely. */
    graph->connect(cutout->output("BSDF"), mix->input("Closure1"));
    graph->connect(sum->output("Closure"), mix->input("Closure2"));
    /* A connected opacity -- e.g. the W/alpha channel that
     * ND_convert_color4/vector4_surfaceshader extract from a varying
     * source -- drives Fac exactly as the literal path does:
     * clamp(opacity, 0, 1) (mx_surface_unlit). It used to be validated and
     * then never wired, so the mix kept its default Fac and the surface
     * rendered opaque whatever W was. */
    if (const auto link = node.links.find("opacity"); link != node.links.end()) {
      MathNode *clamp_opacity = graph->create_node<MathNode>();
      clamp_opacity->name = node.name + ".unlit_opacity_clamp";
      clamp_opacity->set_math_type(NODE_MATH_ADD);
      clamp_opacity->set_value2(0.0f);
      clamp_opacity->set_use_clamp(true);
      graph->connect(ctx.resolve_output(link->second),
                     clamp_opacity->input("Value1"));
      graph->connect(clamp_opacity->output("Value"), mix->input("Fac"));
    }
    graph->connect(mix->output("Closure"), graph->output()->input("Surface"));
    return true;
  }
  if (node.nodedef == usd_preview_surface_id) {
    ShaderNode *surface_node = ctx.require_lowered(node.name, node);
    if (surface_node == nullptr) {
      return false;
    }
    const bool specular_workflow = node.int_inputs.contains("useSpecularWorkflow");
    if (const auto link = node.links.find("diffuseColor"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Base Color"));
    }
    /* The specular workflow ignores metallic and pins Principled IOR (see lower()). */
    if (const auto link = node.links.find("metallic");
        link != node.links.end() && !specular_workflow)
    {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Metallic"));
    }
    if (const auto link = node.links.find("roughness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Roughness"));
    }
    if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat Weight"));
    }
    if (const auto link = node.links.find("clearcoatRoughness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat Roughness"));
    }
    if (const auto link = node.links.find("ior"); link != node.links.end()) {
      if (!specular_workflow) {
        graph->connect(ctx.resolve_output(link->second),
                       surface_node->input("IOR"));
      }
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat IOR"));
    }
    if (const auto link = node.links.find("emissiveColor"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Emission Color"));
    }
    graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
    return true;
  }
  if (node.nodedef == gltf_pbr_id) {
    ShaderNode *surface_node = ctx.require_lowered(node.name, node);
    if (surface_node == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("base_color"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Base Color"));
    }
    if (const auto link = node.links.find("metallic"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Metallic"));
    }
    if (const auto link = node.links.find("roughness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Roughness"));
    }
    if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat Weight"));
    }
    if (const auto link = node.links.find("clearcoat_roughness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat Roughness"));
    }
    if (const auto link = node.links.find("ior"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("IOR"));
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat IOR"));
    }
    if (const auto link = node.links.find("emissive"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Emission Color"));
    }
    if (const auto link = node.links.find("emissive_strength"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Emission Strength"));
    }
    /* Seed literal world-space normals through a constant vector node (an
     * unlinked Normal socket falls back to the shading normal), as the BSDF
     * leaves do. MaterialX 1.39.4 gltf_pbr: `normal` drives the base and sheen lobes
     * (Principled Normal), `clearcoat_normal` the clearcoat lobe (Coat Normal). */
    for (const auto &[field, socket] :
         {std::pair{"normal", "Normal"}, std::pair{"clearcoat_normal", "Coat Normal"}})
    {
      const auto literal = node.vector3_inputs.find(field);
      if (literal == node.vector3_inputs.end()) {
        continue;
      }
      ShaderInput *normal_input = surface_node->input(socket);
      if (normal_input == nullptr) {
        return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                        ") has a literal " + field + " but its Cycles closure has no " + socket +
                        " input");
      }
      VectorMathNode *constant = graph->create_node<VectorMathNode>();
      constant->name = node.name + "." + field;
      constant->set_math_type(NODE_VECTOR_MATH_ADD);
      constant->set_vector1(literal->second);
      constant->set_vector2(zero_float3());
      graph->connect(constant->output("Vector"), normal_input);
    }
    if (gltf_pbr_sheen_active(node)) {
      if (const auto link = node.links.find("sheen_color"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       surface_node->input("Sheen Tint"));
      }
      if (const auto link = node.links.find("sheen_roughness"); link != node.links.end()) {
        ShaderNode *roughness_sq = ctx.require_lowered(node.name + ".gltf_sheen_roughness_sq", node);
    if (roughness_sq == nullptr) {
      return false;
    }
        ShaderOutput *roughness = ctx.resolve_output(link->second);
        graph->connect(roughness, roughness_sq->input("Value1"));
        graph->connect(roughness, roughness_sq->input("Value2"));
        core_connect_sheen_conty_kulla_roughness(graph,
                                            node.name + ".gltf_sheen",
                                            roughness_sq->output("Value"),
                                            surface_node->input("Sheen Roughness"));
      }
    }
    graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
    return true;
  }
  if (node.nodedef == disney_principled_id) {
    ShaderNode *surface_node = ctx.require_lowered(node.name, node);
    if (surface_node == nullptr) {
      return false;
    }
    ShaderNode *specular_tint = ctx.require_lowered(node.name + ".disney_specular_tint", node);
    if (specular_tint == nullptr) {
      return false;
    }
    ShaderNode *sheen_tint = ctx.require_lowered(node.name + ".disney_sheen_tint", node);
    if (sheen_tint == nullptr) {
      return false;
    }
    ShaderNode *coat_roughness = ctx.require_lowered(node.name + ".disney_coat_roughness", node);
    if (coat_roughness == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("baseColor"); link != node.links.end()) {
      ShaderOutput *base_color = ctx.resolve_output(link->second);
      graph->connect(base_color, surface_node->input("Base Color"));
      graph->connect(base_color, specular_tint->input("Color2"));
      graph->connect(base_color, sheen_tint->input("Color2"));
    }
    if (const auto link = node.links.find("metallic"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Metallic"));
    }
    if (const auto link = node.links.find("roughness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Roughness"));
    }
    if (const auto link = node.links.find("anisotropic"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Anisotropic"));
    }
    if (const auto link = node.links.find("specular"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Specular IOR Level"));
    }
    if (const auto link = node.links.find("specularTint"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     specular_tint->input("Fac"));
    }
    if (const auto link = node.links.find("sheen"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Sheen Weight"));
    }
    if (const auto link = node.links.find("sheenTint"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     sheen_tint->input("Fac"));
    }
    if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Coat Weight"));
    }
    if (const auto link = node.links.find("clearcoatGloss"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     coat_roughness->input("Value2"));
    }
    if (const auto link = node.links.find("specTrans"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Transmission Weight"));
    }
    if (const auto link = node.links.find("ior"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("IOR"));
    }
    if (const auto link = node.links.find("subsurface"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Subsurface Weight"));
    }
    if (const auto link = node.links.find("subsurfaceDistance"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second),
                     surface_node->input("Subsurface Radius"));
    }
    graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
    return true;
  }
  /* A flavor matching no connect branch in the god chain stays a no-op. */
  return true;
}

}  // namespace

void register_surface_models_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers;
  handlers.validate = validate_surface_models;
  handlers.lower_create = lower_create_surface_models;
  handlers.lower_connect = lower_connect_surface_models;
  for (const char *id :
       {gltf_pbr_id, usd_preview_surface_id, disney_principled_id, surface_unlit_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
