/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <optional>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural noise: the Perlin noise2d/noise3d and
 * fBm fractal2d/fractal3d variants in every value type, the integer-lattice
 * cellnoise, the Worley/Voronoi distance subset, and the artist-facing
 * unifiednoise switch. See each group's lowering below for the exact
 * MaterialX reference semantics it reproduces. */
constexpr const char *noise2d_float_id = "ND_noise2d_float";
constexpr const char *noise2d_color3_id = "ND_noise2d_color3";
constexpr const char *noise2d_color3fa_id = "ND_noise2d_color3FA";
constexpr const char *noise2d_vector2_id = "ND_noise2d_vector2";
constexpr const char *noise2d_vector2fa_id = "ND_noise2d_vector2FA";
constexpr const char *noise2d_vector3_id = "ND_noise2d_vector3";
constexpr const char *noise2d_vector3fa_id = "ND_noise2d_vector3FA";
constexpr const char *cellnoise2d_float_id = "ND_cellnoise2d_float";
constexpr const char *cellnoise3d_float_id = "ND_cellnoise3d_float";
/* MaterialX Worley/Voronoi procedural distance-style subset maps to
 * Cycles' native Voronoi F1/F2 Distance outputs. */
constexpr const char *worleynoise2d_float_id = "ND_worleynoise2d_float";
constexpr const char *worleynoise2d_vector2_id = "ND_worleynoise2d_vector2";
constexpr const char *worleynoise2d_vector3_id = "ND_worleynoise2d_vector3";
constexpr const char *worleynoise3d_float_id = "ND_worleynoise3d_float";
constexpr const char *worleynoise3d_vector2_id = "ND_worleynoise3d_vector2";
constexpr const char *worleynoise3d_vector3_id = "ND_worleynoise3d_vector3";
/* MaterialX unifiednoise is an artist-facing switch over the already-supported
 * procedural noise families. Cycles has no dynamic MaterialX noise-family
 * switch, so this pass admits only a literal type selector and lowers the
 * selected branch exactly, followed by the documented range remap. */
constexpr const char *unifiednoise2d_float_id = "ND_unifiednoise2d_float";
constexpr const char *unifiednoise3d_float_id = "ND_unifiednoise3d_float";
constexpr const char *noise3d_float_id = "ND_noise3d_float";
constexpr const char *noise3d_color3_id = "ND_noise3d_color3";
constexpr const char *noise3d_color3fa_id = "ND_noise3d_color3FA";
constexpr const char *noise3d_vector2_id = "ND_noise3d_vector2";
constexpr const char *noise3d_vector2fa_id = "ND_noise3d_vector2FA";
constexpr const char *noise3d_vector3_id = "ND_noise3d_vector3";
constexpr const char *noise3d_vector3fa_id = "ND_noise3d_vector3FA";
constexpr const char *fractal2d_float_id = "ND_fractal2d_float";
constexpr const char *fractal3d_float_id = "ND_fractal3d_float";
constexpr const char *fractal2d_color3_id = "ND_fractal2d_color3";
constexpr const char *fractal3d_color3_id = "ND_fractal3d_color3";
constexpr const char *fractal2d_color3fa_id = "ND_fractal2d_color3FA";
constexpr const char *fractal3d_color3fa_id = "ND_fractal3d_color3FA";
constexpr const char *fractal2d_vector2_id = "ND_fractal2d_vector2";
constexpr const char *fractal3d_vector2_id = "ND_fractal3d_vector2";
constexpr const char *fractal2d_vector2fa_id = "ND_fractal2d_vector2FA";
constexpr const char *fractal3d_vector2fa_id = "ND_fractal3d_vector2FA";
constexpr const char *fractal2d_vector3_id = "ND_fractal2d_vector3";
constexpr const char *fractal3d_vector3_id = "ND_fractal3d_vector3";
constexpr const char *fractal2d_vector3fa_id = "ND_fractal2d_vector3FA";
constexpr const char *fractal3d_vector3fa_id = "ND_fractal3d_vector3FA";
/* stdlib_defs.mtlx declares the four-channel Perlin/fBm siblings in the same
 * procedural2d/procedural3d families as the existing float/color3/vector2/3
 * lowerers; genosl mx_noise*_vector4.osl and mx_fractal*_vector4.osl compute
 * RGB from the native color noise plus a distinct fourth scalar sample. */
constexpr const char *noise2d_color4_id = "ND_noise2d_color4";
constexpr const char *noise2d_color4fa_id = "ND_noise2d_color4FA";
constexpr const char *noise2d_vector4_id = "ND_noise2d_vector4";
constexpr const char *noise2d_vector4fa_id = "ND_noise2d_vector4FA";
constexpr const char *noise3d_color4_id = "ND_noise3d_color4";
constexpr const char *noise3d_color4fa_id = "ND_noise3d_color4FA";
constexpr const char *noise3d_vector4_id = "ND_noise3d_vector4";
constexpr const char *noise3d_vector4fa_id = "ND_noise3d_vector4FA";
constexpr const char *fractal2d_color4_id = "ND_fractal2d_color4";
constexpr const char *fractal2d_color4fa_id = "ND_fractal2d_color4FA";
constexpr const char *fractal2d_vector4_id = "ND_fractal2d_vector4";
constexpr const char *fractal2d_vector4fa_id = "ND_fractal2d_vector4FA";
constexpr const char *fractal3d_color4_id = "ND_fractal3d_color4";
constexpr const char *fractal3d_color4fa_id = "ND_fractal3d_color4FA";
constexpr const char *fractal3d_vector4_id = "ND_fractal3d_vector4";
constexpr const char *fractal3d_vector4fa_id = "ND_fractal3d_vector4FA";

/* Family-local membership and type predicates. graph.cpp keeps its own copies
 * of the typed subset (native_noise_or_fractal_is_float/_is_color3/
 * _is_vector2/_is_color4 and native_noise_or_fractal_output_type) because its
 * shared admission checks -- validate()'s vector4/color4 literal-payload
 * rules and the ND_extract_vector4 native-W source list -- name them for
 * every node, registered or not. */

bool is_native_noise_family(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise2d_color3_id ||
         nodedef == noise2d_color3fa_id || nodedef == noise2d_color4_id ||
         nodedef == noise2d_color4fa_id || nodedef == noise2d_vector2_id ||
         nodedef == noise2d_vector2fa_id || nodedef == noise2d_vector3_id ||
         nodedef == noise2d_vector3fa_id || nodedef == noise2d_vector4_id ||
         nodedef == noise2d_vector4fa_id || nodedef == noise3d_float_id ||
         nodedef == noise3d_color3_id || nodedef == noise3d_color3fa_id ||
         nodedef == noise3d_color4_id || nodedef == noise3d_color4fa_id ||
         nodedef == noise3d_vector2_id || nodedef == noise3d_vector2fa_id ||
         nodedef == noise3d_vector3_id || nodedef == noise3d_vector3fa_id ||
         nodedef == noise3d_vector4_id || nodedef == noise3d_vector4fa_id;
}

bool is_native_fractal2d_family(const string &nodedef)
{
  return nodedef == fractal2d_float_id || nodedef == fractal2d_color3_id ||
         nodedef == fractal2d_color3fa_id || nodedef == fractal2d_color4_id ||
         nodedef == fractal2d_color4fa_id || nodedef == fractal2d_vector2_id ||
         nodedef == fractal2d_vector2fa_id || nodedef == fractal2d_vector3_id ||
         nodedef == fractal2d_vector3fa_id || nodedef == fractal2d_vector4_id ||
         nodedef == fractal2d_vector4fa_id;
}

bool is_native_fractal3d_family(const string &nodedef)
{
  return nodedef == fractal3d_float_id || nodedef == fractal3d_color3_id ||
         nodedef == fractal3d_color3fa_id || nodedef == fractal3d_color4_id ||
         nodedef == fractal3d_color4fa_id || nodedef == fractal3d_vector2_id ||
         nodedef == fractal3d_vector2fa_id || nodedef == fractal3d_vector3_id ||
         nodedef == fractal3d_vector3fa_id || nodedef == fractal3d_vector4_id ||
         nodedef == fractal3d_vector4fa_id;
}

bool native_noise_or_fractal_is_3d(const string &nodedef)
{
  return nodedef.find("noise3d") != string::npos || nodedef.find("fractal3d") != string::npos;
}

bool native_noise_or_fractal_is_float(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise3d_float_id ||
         nodedef == fractal2d_float_id || nodedef == fractal3d_float_id;
}

bool native_noise_or_fractal_is_color3(const string &nodedef)
{
  return nodedef == noise2d_color3_id || nodedef == noise2d_color3fa_id ||
         nodedef == noise3d_color3_id || nodedef == noise3d_color3fa_id ||
         nodedef == fractal2d_color3_id || nodedef == fractal2d_color3fa_id ||
         nodedef == fractal3d_color3_id || nodedef == fractal3d_color3fa_id;
}

bool native_noise_or_fractal_is_color4(const string &nodedef)
{
  return nodedef == noise2d_color4_id || nodedef == noise2d_color4fa_id ||
         nodedef == noise3d_color4_id || nodedef == noise3d_color4fa_id ||
         nodedef == fractal2d_color4_id || nodedef == fractal2d_color4fa_id ||
         nodedef == fractal3d_color4_id || nodedef == fractal3d_color4fa_id;
}

bool native_noise_or_fractal_is_vector2(const string &nodedef)
{
  return nodedef == noise2d_vector2_id || nodedef == noise2d_vector2fa_id ||
         nodedef == noise3d_vector2_id || nodedef == noise3d_vector2fa_id ||
         nodedef == fractal2d_vector2_id || nodedef == fractal2d_vector2fa_id ||
         nodedef == fractal3d_vector2_id || nodedef == fractal3d_vector2fa_id;
}

bool native_noise_or_fractal_uses_scalar_amplitude(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise2d_color3fa_id ||
         nodedef == noise2d_color4fa_id || nodedef == noise2d_vector2fa_id ||
         nodedef == noise2d_vector3fa_id || nodedef == noise2d_vector4fa_id ||
         nodedef == noise3d_float_id || nodedef == noise3d_color3fa_id ||
         nodedef == noise3d_color4fa_id || nodedef == noise3d_vector2fa_id ||
         nodedef == noise3d_vector3fa_id || nodedef == noise3d_vector4fa_id ||
         nodedef == fractal2d_float_id || nodedef == fractal2d_color3fa_id ||
         nodedef == fractal2d_color4fa_id || nodedef == fractal2d_vector2fa_id ||
         nodedef == fractal2d_vector3fa_id || nodedef == fractal2d_vector4fa_id ||
         nodedef == fractal3d_float_id || nodedef == fractal3d_color3fa_id ||
         nodedef == fractal3d_color4fa_id || nodedef == fractal3d_vector2fa_id ||
         nodedef == fractal3d_vector3fa_id || nodedef == fractal3d_vector4fa_id;
}

Type native_noise_or_fractal_output_type(const string &nodedef)
{
  if (native_noise_or_fractal_is_float(nodedef)) {
    return Type::Float;
  }
  if (native_noise_or_fractal_is_color3(nodedef)) {
    return Type::Color3;
  }
  if (native_noise_or_fractal_is_vector2(nodedef)) {
    return Type::Vector2;
  }
  if (native_noise_or_fractal_is_color4(nodedef)) {
    return Type::Color4;
  }
  if (nodedef.find("vector4") != string::npos) {
    return Type::Vector4;
  }
  return Type::Vector3;
}

struct CellNoiseSpec {
  const char *nodedef;
  const char *input_name;
  Type input_type;
  int dimensions;
};

const CellNoiseSpec *cellnoise_spec(const string &nodedef)
{
  static const CellNoiseSpec specs[] = {
      {cellnoise2d_float_id, "texcoord", Type::Vector2, 2},
      {cellnoise3d_float_id, "position", Type::Vector3, 3},
  };
  for (const CellNoiseSpec &spec : specs) {
    if (nodedef == spec.nodedef) {
      return &spec;
    }
  }
  return nullptr;
}

struct WorleyNoiseSpec {
  const char *nodedef;
  const char *input_name;
  Type input_type;
  Type output_type;
  int dimensions;
};

const WorleyNoiseSpec *worleynoise_spec(const string &nodedef)
{
  static const WorleyNoiseSpec specs[] = {
      {worleynoise2d_float_id, "texcoord", Type::Vector2, Type::Float, 2},
      {worleynoise2d_vector2_id, "texcoord", Type::Vector2, Type::Vector2, 2},
      {worleynoise2d_vector3_id, "texcoord", Type::Vector2, Type::Vector3, 2},
      {worleynoise3d_float_id, "position", Type::Vector3, Type::Float, 3},
      {worleynoise3d_vector2_id, "position", Type::Vector3, Type::Vector2, 3},
      {worleynoise3d_vector3_id, "position", Type::Vector3, Type::Vector3, 3},
  };
  for (const WorleyNoiseSpec &spec : specs) {
    if (nodedef == spec.nodedef) {
      return &spec;
    }
  }
  return nullptr;
}

bool is_unifiednoise(const string &nodedef)
{
  return nodedef == unifiednoise2d_float_id || nodedef == unifiednoise3d_float_id;
}

bool unifiednoise_is_3d(const string &nodedef)
{
  return nodedef == unifiednoise3d_float_id;
}

const char *unifiednoise_coordinate_input(const string &nodedef)
{
  return unifiednoise_is_3d(nodedef) ? "position" : "texcoord";
}

/* Replaces this family's validate() chain branches in graph.cpp. Rejection is
 * `return false` exactly as for a chain-branch rejection; the shared
 * cross-node admission passes still run in graph.cpp for every node. */

bool validate_noise_or_fractal(const Node &node, const ValidateContext &ctx)
{
  /* Every control is exactly one of a literal (in the map matching its
   * MaterialX type) or a link of that type; the reader resolves omitted
   * controls to NodeDef defaults and the coordinate to a linked
   * producer, so the coordinate is always a link. */
  const bool is_fractal = is_native_fractal2d_family(node.nodedef) ||
                          is_native_fractal3d_family(node.nodedef);
  const bool is_3d = native_noise_or_fractal_is_3d(node.nodedef);
  const bool is_vector2 = native_noise_or_fractal_is_vector2(node.nodedef);
  const bool scalar_amplitude = native_noise_or_fractal_uses_scalar_amplitude(node.nodedef);
  const Type output_type = native_noise_or_fractal_output_type(node.nodedef);
  const bool four_channel = output_type == Type::Color4 || output_type == Type::Vector4;
  const auto coordinate = node.links.find(is_3d ? "position" : "texcoord");
  const auto output = node.outputs.find("out");
  size_t expected_links = 1;
  size_t expected_floats = 0;
  const auto float_control = [&](const char *name, const bool positive) {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    if ((literal != node.inputs.end()) == (link != node.links.end())) {
      return false;
    }
    if (link != node.links.end()) {
      ++expected_links;
      return ctx.valid_link(link->second, Type::Float);
    }
    ++expected_floats;
    return std::isfinite(literal->second) && (!positive || literal->second > 0.0f);
  };
  bool valid = coordinate != node.links.end() &&
               ctx.valid_link(coordinate->second, is_3d ? Type::Vector3 : Type::Vector2) &&
               output != node.outputs.end() && output->second == output_type &&
               node.outputs.size() == 1;
  size_t expected_vector2 = 0;
  size_t expected_vector3 = 0;
  size_t expected_vector4 = 0;
  if (valid && scalar_amplitude) {
    valid = float_control("amplitude", false);
  }
  else if (valid) {
    const auto link = node.links.find("amplitude");
    const Type amplitude_type = is_vector2   ? Type::Vector2 :
                                four_channel ? Type::Vector4 :
                                               Type::Vector3;
    const auto vector2 = node.vector2_inputs.find("amplitude");
    const auto vector3 = node.vector3_inputs.find("amplitude");
    const auto vector4 = node.vector4_inputs.find("amplitude");
    const bool literal = amplitude_type == Type::Vector2 ?
                             vector2 != node.vector2_inputs.end() :
                         amplitude_type == Type::Vector4 ?
                             vector4 != node.vector4_inputs.end() :
                             vector3 != node.vector3_inputs.end();
    if (literal == (link != node.links.end())) {
      valid = false;
    }
    else if (link != node.links.end()) {
      ++expected_links;
      valid = ctx.valid_link(link->second, amplitude_type);
    }
    else if (amplitude_type == Type::Vector2) {
      ++expected_vector2;
      valid = std::isfinite(vector2->second.x) && std::isfinite(vector2->second.y);
    }
    else if (amplitude_type == Type::Vector4) {
      ++expected_vector4;
      valid = ctx.finite(vector4->second);
    }
    else {
      ++expected_vector3;
      valid = std::isfinite(vector3->second.x) && std::isfinite(vector3->second.y) &&
              std::isfinite(vector3->second.z);
    }
  }
  size_t expected_ints = 0;
  if (valid && is_fractal) {
    const auto octaves = node.int_inputs.find("octaves");
    const auto octaves_link = node.links.find("octaves");
    if ((octaves != node.int_inputs.end()) == (octaves_link != node.links.end())) {
      valid = false;
    }
    else if (octaves_link != node.links.end()) {
      ++expected_links;
      valid = ctx.valid_link(octaves_link->second, Type::Integer);
    }
    else {
      ++expected_ints;
      valid = octaves->second >= 1;
    }
    valid = valid && float_control("lacunarity", true) && float_control("diminish", false);
  }
  else if (valid) {
    valid = float_control("pivot", false);
  }
  if (!valid || node.links.size() != expected_links || node.inputs.size() != expected_floats ||
      node.int_inputs.size() != expected_ints ||
      node.vector2_inputs.size() != expected_vector2 ||
      node.vector3_inputs.size() != expected_vector3 ||
      node.vector4_inputs.size() != expected_vector4 || !node.color3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_cellnoise(const Node &node, const ValidateContext &ctx)
{
  const CellNoiseSpec *spec = cellnoise_spec(node.nodedef);
  if (spec == nullptr) {
    return false;
  }
  const auto coordinate = node.links.find(spec->input_name);
  const bool coordinate_literal = spec->input_type == Type::Vector2 ?
                                      node.vector2_inputs.contains(spec->input_name) :
                                      node.vector3_inputs.contains(spec->input_name);
  const auto output = node.outputs.find("out");
  if ((coordinate != node.links.end()) == coordinate_literal ||
      (coordinate != node.links.end() &&
       !ctx.valid_link(coordinate->second, spec->input_type)) ||
      output == node.outputs.end() || output->second != Type::Float ||
      node.links.size() != size_t(coordinate != node.links.end()) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      node.vector2_inputs.size() !=
          size_t(spec->input_type == Type::Vector2 && coordinate_literal) ||
      node.vector3_inputs.size() !=
          size_t(spec->input_type == Type::Vector3 && coordinate_literal) ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_worleynoise(const Node &node, const ValidateContext &ctx)
{
  const WorleyNoiseSpec *spec = worleynoise_spec(node.nodedef);
  if (spec == nullptr) {
    return false;
  }
  const auto coordinate = node.links.find(spec->input_name);
  const bool coordinate_literal = spec->input_type == Type::Vector2 ?
                                      node.vector2_inputs.contains(spec->input_name) :
                                      node.vector3_inputs.contains(spec->input_name);
  const auto jitter = node.inputs.find("jitter");
  /* jitter: exactly one of a literal in [0,1] or a float link (wired to
   * the Voronoi Randomness socket). */
  const auto jitter_link = node.links.find("jitter");
  const auto style = node.int_inputs.find("style");
  const auto output = node.outputs.find("out");
  if ((coordinate != node.links.end()) == coordinate_literal ||
      (coordinate != node.links.end() &&
       !ctx.valid_link(coordinate->second, spec->input_type)) ||
      (jitter == node.inputs.end()) == (jitter_link == node.links.end()) ||
      (jitter != node.inputs.end() &&
       (!std::isfinite(jitter->second) || jitter->second < 0.0f || jitter->second > 1.0f)) ||
      (jitter_link != node.links.end() && !ctx.valid_link(jitter_link->second, Type::Float)) ||
      style == node.int_inputs.end() || (style->second != 0 && style->second != 1) ||
      output == node.outputs.end() || output->second != spec->output_type ||
      node.links.size() !=
          size_t(coordinate != node.links.end()) + size_t(jitter_link != node.links.end()) ||
      node.outputs.size() != 1 || node.inputs.size() != size_t(jitter != node.inputs.end()) ||
      node.int_inputs.size() != 1 || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() ||
      node.vector2_inputs.size() !=
          size_t(spec->input_type == Type::Vector2 && coordinate_literal) ||
      node.vector3_inputs.size() !=
          size_t(spec->input_type == Type::Vector3 && coordinate_literal) ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_unifiednoise(const Node &node, const ValidateContext &ctx)
{
  /* type, style, clampoutput and octaves are literals (they select the
   * lowered branch). freq, offset, outmin, outmax, lacunarity, diminish
   * and -- for Worley -- jitter are each exactly one of a literal or a
   * link of their type. */
  const bool is_3d = unifiednoise_is_3d(node.nodedef);
  const Type vector_type = is_3d ? Type::Vector3 : Type::Vector2;
  const auto coordinate = node.links.find(unifiednoise_coordinate_input(node.nodedef));
  const bool coordinate_literal = is_3d ? node.vector3_inputs.contains("position") :
                                          node.vector2_inputs.contains("texcoord");
  const auto clampoutput = node.int_inputs.find("clampoutput");
  const auto octaves = node.int_inputs.find("octaves");
  const auto type = node.int_inputs.find("type");
  const auto style = node.int_inputs.find("style");
  const auto output = node.outputs.find("out");
  size_t expected_links = size_t(coordinate != node.links.end());
  size_t expected_floats = 0;
  size_t expected_vectors = size_t(coordinate_literal);
  bool valid = (coordinate != node.links.end()) != coordinate_literal &&
               (coordinate == node.links.end() ||
                ctx.valid_link(coordinate->second, vector_type));
  const auto vector_control = [&](const char *name) {
    const auto link = node.links.find(name);
    const bool literal = is_3d ? node.vector3_inputs.contains(name) :
                                 node.vector2_inputs.contains(name);
    if (literal == (link != node.links.end())) {
      return false;
    }
    if (link != node.links.end()) {
      ++expected_links;
      return ctx.valid_link(link->second, vector_type);
    }
    ++expected_vectors;
    /* The literal was authenticated present just above; a missing entry is
     * unreachable and fails closed instead of throwing. */
    if (is_3d) {
      const float3 *value = ctx.find(node.vector3_inputs, name);
      return value != nullptr && ctx.finite(*value);
    }
    const float2 *value = ctx.find(node.vector2_inputs, name);
    return value != nullptr && ctx.finite(*value);
  };
  const auto float_control = [&](const char *name) {
    const auto link = node.links.find(name);
    const auto literal = node.inputs.find(name);
    if ((literal != node.inputs.end()) == (link != node.links.end())) {
      return false;
    }
    if (link != node.links.end()) {
      ++expected_links;
      return ctx.valid_link(link->second, Type::Float);
    }
    ++expected_floats;
    return std::isfinite(literal->second);
  };
  valid = valid && vector_control("freq") && vector_control("offset") &&
          float_control("jitter") && float_control("outmin") && float_control("outmax") &&
          float_control("lacunarity") && float_control("diminish");
  const auto literal = [&](const char *name) {
    const auto value = node.inputs.find(name);
    return value == node.inputs.end() ? std::optional<float>() :
                                        std::optional<float>(value->second);
  };
  if (!valid || (literal("lacunarity") && *literal("lacunarity") <= 0.0f) ||
      clampoutput == node.int_inputs.end() ||
      /* N_range is remap + optional clamp(outmin, outmax): an inverted
       * range is an exact linear remap without the clamp. With the clamp
       * GLSL/OSL clamp(x, lo, hi) is undefined for lo > hi, so that
       * combination stays refused. */
      (clampoutput->second != 0 && literal("outmin") && literal("outmax") &&
       *literal("outmin") > *literal("outmax")) ||
      (clampoutput->second != 0 && clampoutput->second != 1) ||
      octaves == node.int_inputs.end() || octaves->second < 1 ||
      type == node.int_inputs.end() || type->second < 0 || type->second > 3 ||
      style == node.int_inputs.end() ||
      (type->second == 2 && style->second != 0 && style->second != 1) ||
      (type->second != 2 && (!literal("jitter") || *literal("jitter") != 1.0f)) ||
      output == node.outputs.end() || output->second != Type::Float ||
      node.links.size() != expected_links || node.outputs.size() != 1 ||
      node.inputs.size() != expected_floats || node.int_inputs.size() != 4 ||
      (is_3d ?
           (node.vector3_inputs.size() != expected_vectors || !node.vector2_inputs.empty()) :
           (node.vector2_inputs.size() != expected_vectors || !node.vector3_inputs.empty())) ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* Replaces this family's lower_nodes() creation-pass branches in graph.cpp.
 * Every raw literal-map lookup of the originals became a checked
 * ctx.require() with an explicit bail-out; the created node network is
 * otherwise each branch unchanged, ending in the pass's shared
 * name-and-register tail spelled out explicitly. */

bool lower_create_noise_or_fractal(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  const bool is_fractal = is_native_fractal2d_family(node.nodedef) ||
                          is_native_fractal3d_family(node.nodedef);
  const bool vector2 = native_noise_or_fractal_is_vector2(node.nodedef);
  const bool is_float = native_noise_or_fractal_is_float(node.nodedef);
  const bool is_color3 = native_noise_or_fractal_is_color3(node.nodedef);
  const bool is_color4 = native_noise_or_fractal_is_color4(node.nodedef);
  const bool scalar_amplitude = native_noise_or_fractal_uses_scalar_amplitude(node.nodedef);
  MaterialXNoiseNode *noise = graph->create_node<MaterialXNoiseNode>();
  noise->name = node.name + ".noise";
  noise->set_dimensions(native_noise_or_fractal_is_3d(node.nodedef) ? 3 : 2);
  /* MaterialX's real genosl/genglsl implementations use raw snoise/Perlin
   * values, not Blender's normalized fBM color ramp.  Plain noise samples a
   * single octave; fractal loops exactly `octaves` times, while Cycles' fBM
   * `detail` counts inclusively (0 -> one octave), so seed detail with
   * octaves - 1. */
  noise->set_use_normalize(false);
  /* Connected or varying controls are wired in the connect pass; only
   * literals are seeded here. A linked octaves count reaches Detail
   * through ".octaves.detail" (octaves - 1). */
  const auto octaves_literal = node.int_inputs.find("octaves");
  noise->set_detail(!is_fractal ? 0.0f :
                    octaves_literal != node.int_inputs.end() ?
                                  float(octaves_literal->second - 1) :
                                  0.0f);
  if (is_fractal && octaves_literal == node.int_inputs.end()) {
    MathNode *detail = graph->create_node<MathNode>();
    detail->name = node.name + ".octaves.detail";
    detail->set_math_type(NODE_MATH_SUBTRACT);
    detail->set_value2(1.0f);
    lowered_nodes.emplace(detail->name, detail);
  }
  /* MaterialX's VECTOR noise is one vector-valued snoise call; Blender builds
   * each channel by offsetting the position (random_vector3_offset). That is
   * the measured divergence -- correlation against the MaterialX reference
   * renderer degraded with every added channel while channel 0 matched at
   * 0.9999.  The family test the guard used to carry is gone on purpose:
   * fractals need this too, and every node reaching here is already a noise
   * or fractal. */
  /* Every variant, the scalar ones included, evaluates MaterialX's own
   * mx_noise.glsl Perlin (kernel mtlx_perlin_noise_float /
   * mtlx_fractal_noise_float): Blender's snoise wraps the lattice at
   * fmod(100000), its fBM scales lacunarity^i * p instead of rescaling p
   * every octave, and the node clamps diminish to [0, 1] and octaves to 16.
   * Fac is the scalar MaterialX result in this mode. */
  /* is_fractal is defined above as exactly the two-family test the incoming
   * branch spelled out; its base predated the local. */
  if (is_fractal) {
    noise->set_type(NODE_NOISE_FBM);
    noise->set_use_materialx_vector_fbm(true);
    if (vector2) {
      noise->set_use_materialx_vector2_fbm(true);
    }
    if (const auto value = node.inputs.find("lacunarity"); value != node.inputs.end()) {
      noise->set_lacunarity(value->second);
    }
    if (const auto value = node.inputs.find("diminish"); value != node.inputs.end()) {
      noise->set_roughness(value->second);
    }
  }
  if (is_float) {
    MathNode *amplitude = graph->create_node<MathNode>();
    amplitude->name = node.name + ".amplitude";
    amplitude->set_math_type(NODE_MATH_MULTIPLY);
    if (const auto value = node.inputs.find("amplitude"); value != node.inputs.end()) {
      amplitude->set_value2(value->second);
    }
    lowered_nodes.emplace(noise->name, noise);
    lowered_nodes.emplace(amplitude->name, amplitude);
    if (is_native_fractal2d_family(node.nodedef) || is_native_fractal3d_family(node.nodedef)) {
      lowered = amplitude;
    }
    else {
      MathNode *pivot = graph->create_node<MathNode>();
      pivot->set_math_type(NODE_MATH_ADD);
      if (const auto value = node.inputs.find("pivot"); value != node.inputs.end()) {
        pivot->set_value2(value->second);
      }
      lowered = pivot;
    }
  }
  else if (is_color3) {
    MixNode *multiply = graph->create_node<MixNode>();
    multiply->name = node.name + ".amplitude";
    multiply->set_mix_type(NODE_MIX_MUL);
    multiply->set_fac(1.0f);
    if (const auto value = node.inputs.find("amplitude"); value != node.inputs.end()) {
      multiply->set_color2(make_float3(value->second));
    }
    else if (const auto value = node.vector3_inputs.find("amplitude");
             value != node.vector3_inputs.end())
    {
      multiply->set_color2(value->second);
    }
    lowered_nodes.emplace(noise->name, noise);
    lowered_nodes.emplace(multiply->name, multiply);
    if (is_native_fractal2d_family(node.nodedef) || is_native_fractal3d_family(node.nodedef)) {
      lowered = multiply;
    }
    else {
      MixNode *pivot = graph->create_node<MixNode>();
      pivot->set_mix_type(NODE_MIX_ADD);
      pivot->set_fac(1.0f);
      if (const auto value = node.inputs.find("pivot"); value != node.inputs.end()) {
        pivot->set_color2(make_float3(value->second));
      }
      lowered = pivot;
    }
  }
  else {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ShaderNode *combine = is_color4 ?
                              static_cast<ShaderNode *>(
                                  graph->create_node<CombineColorNode>()) :
                              static_cast<ShaderNode *>(graph->create_node<CombineXYZNode>());
    if (is_color4) {
      static_cast<CombineColorNode *>(combine)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    const bool is_vector4 = native_noise_or_fractal_output_type(node.nodedef) == Type::Vector4;
    if (is_color4 || is_vector4) {
      VectorMathNode *offset = graph->create_node<VectorMathNode>();
      offset->name = node.name + ".W.offset";
      offset->set_math_type(NODE_VECTOR_MATH_ADD);
      if (is_native_noise_family(node.nodedef)) {
        offset->set_vector2(native_noise_or_fractal_is_3d(node.nodedef) ?
                                make_float3(19.0f, 73.0f, 29.0f) :
                                make_float3(19.0f, 73.0f, 0.0f));
      }
      else {
        offset->set_vector2(native_noise_or_fractal_is_3d(node.nodedef) ?
                                make_float3(19.0f, 193.0f, 17.0f) :
                                make_float3(19.0f, 193.0f, 0.0f));
      }
      MaterialXNoiseNode *fourth_noise = graph->create_node<MaterialXNoiseNode>();
      fourth_noise->name = node.name + ".W.noise";
      fourth_noise->set_dimensions(native_noise_or_fractal_is_3d(node.nodedef) ? 3 : 2);
      fourth_noise->set_use_normalize(false);
      fourth_noise->set_detail(noise->get_detail());
      /* W is the scalar mx_perlin_noise_float / mx_fractal*_noise_float at
       * the offset coordinate (Fac in MaterialX mode). */
      if (is_fractal) {
        fourth_noise->set_use_materialx_vector_fbm(true);
        fourth_noise->set_type(NODE_NOISE_FBM);
        fourth_noise->set_lacunarity(noise->get_lacunarity());
        fourth_noise->set_roughness(noise->get_roughness());
      }
      MathNode *w_amplitude = graph->create_node<MathNode>();
      w_amplitude->name = node.name + ".W.amplitude";
      w_amplitude->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto value = node.inputs.find("amplitude"); value != node.inputs.end()) {
        w_amplitude->set_value2(value->second);
      }
      else if (const auto value = node.vector4_inputs.find("amplitude");
               value != node.vector4_inputs.end())
      {
        w_amplitude->set_value2(value->second.w);
      }
      lowered_nodes.emplace(offset->name, offset);
      lowered_nodes.emplace(fourth_noise->name, fourth_noise);
      lowered_nodes.emplace(w_amplitude->name, w_amplitude);
      if (is_native_fractal2d_family(node.nodedef) || is_native_fractal3d_family(node.nodedef))
      {
        lowered_nodes.emplace(node.name + (is_color4 ? ".Alpha" : ".W"), w_amplitude);
      }
      else {
        MathNode *w_pivot = graph->create_node<MathNode>();
        w_pivot->name = node.name + (is_color4 ? ".Alpha" : ".W");
        w_pivot->set_math_type(NODE_MATH_ADD);
        if (const auto value = node.inputs.find("pivot"); value != node.inputs.end()) {
          w_pivot->set_value2(value->second);
        }
        lowered_nodes.emplace(w_pivot->name, w_pivot);
      }
    }
    if (!is_color4) {
      static_cast<CombineXYZNode *>(combine)->set_z(0.0f);
    }
    /* A linked vector amplitude is split per channel; a linked scalar
     * amplitude feeds every channel directly in the connect pass. */
    const bool amplitude_linked = node.links.contains("amplitude");
    if (amplitude_linked && !scalar_amplitude) {
      SeparateXYZNode *amplitude_separate = graph->create_node<SeparateXYZNode>();
      amplitude_separate->name = node.name + ".amplitude.separate";
      lowered_nodes.emplace(amplitude_separate->name, amplitude_separate);
    }
    for (const char *channel : {"X", "Y", "Z"}) {
      if (vector2 && channel[0] == 'Z') {
        continue;
      }
      MathNode *amplitude = graph->create_node<MathNode>();
      amplitude->name = node.name + "." + channel + ".amplitude";
      amplitude->set_math_type(NODE_MATH_MULTIPLY);
      float amplitude_value = 0.0f;
      if (amplitude_linked) {
        /* Wired in the connect pass. */
      }
      else if (scalar_amplitude) {
        const float *value = ctx.require(node.inputs, "amplitude", node, "input");
        if (value == nullptr) {
          return false;
        }
        amplitude_value = *value;
      }
      else {
        if (vector2) {
          const float2 *value = ctx.require(node.vector2_inputs, "amplitude", node, "input");
          if (value == nullptr) {
            return false;
          }
          amplitude_value = channel[0] == 'X' ? value->x : value->y;
        }
        else if (is_color4 || is_vector4) {
          const float4 *value = ctx.require(node.vector4_inputs, "amplitude", node, "input");
          if (value == nullptr) {
            return false;
          }
          amplitude_value = channel[0] == 'X' ? value->x :
                            channel[0] == 'Y' ? value->y :
                                                value->z;
        }
        else {
          const float3 *value = ctx.require(node.vector3_inputs, "amplitude", node, "input");
          if (value == nullptr) {
            return false;
          }
          amplitude_value = channel[0] == 'X' ? value->x :
                            channel[0] == 'Y' ? value->y :
                                                value->z;
        }
      }
      amplitude->set_value2(amplitude_value);
      lowered_nodes.emplace(amplitude->name, amplitude);
      if (!is_native_fractal2d_family(node.nodedef) &&
          !is_native_fractal3d_family(node.nodedef))
      {
        MathNode *pivot = graph->create_node<MathNode>();
        pivot->name = node.name + "." + channel;
        pivot->set_math_type(NODE_MATH_ADD);
        if (const auto value = node.inputs.find("pivot"); value != node.inputs.end()) {
          pivot->set_value2(value->second);
        }
        lowered_nodes.emplace(pivot->name, pivot);
      }
    }
    lowered_nodes.emplace(noise->name, noise);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_cellnoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const CellNoiseSpec *spec = cellnoise_spec(node.nodedef);
  if (spec == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): not a cellnoise nodedef");
  }
  const bool coordinate_literal = spec->input_type == Type::Vector2 ?
                                      node.vector2_inputs.contains(spec->input_name) :
                                      node.vector3_inputs.contains(spec->input_name);
  VectorMathNode *floor = graph->create_node<VectorMathNode>();
  floor->name = node.name + ".floor";
  floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
  if (coordinate_literal) {
    /* The literal was authenticated by validate(); a missing entry fails
     * closed instead of throwing. */
    if (spec->input_type == Type::Vector2) {
      const float2 *value = ctx.require(node.vector2_inputs, spec->input_name, node, "input");
      if (value == nullptr) {
        return false;
      }
      floor->set_vector1(make_float3(*value, 0.0f));
    }
    else {
      const float3 *value = ctx.require(node.vector3_inputs, spec->input_name, node, "input");
      if (value == nullptr) {
        return false;
      }
      floor->set_vector1(*value);
    }
  }
  MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
  noise->set_dimensions(spec->dimensions);
  /* Exact mx_cell_noise_float (MaterialX's lookup3 of the integer cell). */
  lowered_nodes.emplace(floor->name, floor);
  noise->name = node.name;
  lowered_nodes.emplace(node.name, noise);
  return true;
}

bool lower_create_worleynoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const WorleyNoiseSpec *spec = worleynoise_spec(node.nodedef);
  if (spec == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): not a worleynoise nodedef");
  }
  /* A linked jitter is wired to Randomness in the connect pass. Every
   * Voronoi node evaluates MaterialX's exact mx_worley_noise (its lookup3
   * cell jitter, metric 0 as genglsl/mx_worleynoise*.glsl pass); its
   * Distance is component F1/F2/F3 of mx_worley_noise_vec3 for the vector
   * outputs, and style 1 (solid) returns the nearest feature's cell
   * value: mx_cell_noise_float for float, mx_cell_noise_vec3 channels for
   * vector2/vector3. */
  const int *style = ctx.require(node.int_inputs, "style", node, "input");
  if (style == nullptr) {
    return false;
  }
  const int worley_mode = 1 | (*style == 1 ? 2 : 0) |
                          (spec->output_type == Type::Float ? 0 : 4);
  const auto jitter_literal = node.inputs.find("jitter");
  const float jitter = jitter_literal != node.inputs.end() ? jitter_literal->second : 1.0f;
  const bool coordinate_literal = spec->input_type == Type::Vector2 ?
                                      node.vector2_inputs.contains(spec->input_name) :
                                      node.vector3_inputs.contains(spec->input_name);
  /* The literal coordinate is read once through the checked accessor; the
   * original branch re-read the same literal map at every feature node. */
  float3 coordinate_value = zero_float3();
  if (coordinate_literal) {
    if (spec->input_type == Type::Vector2) {
      const float2 *value = ctx.require(node.vector2_inputs, spec->input_name, node, "input");
      if (value == nullptr) {
        return false;
      }
      coordinate_value = make_float3(*value, 0.0f);
    }
    else {
      const float3 *value = ctx.require(node.vector3_inputs, spec->input_name, node, "input");
      if (value == nullptr) {
        return false;
      }
      coordinate_value = *value;
    }
  }
  if (coordinate_literal) {
    /* Voronoi's Vector socket is LINK_TEXTURE_GENERATED, so
     * ShaderGraph::default_inputs() links an unlinked one to the default
     * geometry and silently drops a set_vector() literal. Carry the
     * literal on a CombineXYZ the connect pass wires into every feature
     * (default_inputs runs before constant folding, so the link holds). */
    CombineXYZNode *carrier = graph->create_node<CombineXYZNode>();
    carrier->name = node.name + ".coordinate";
    carrier->set_x(coordinate_value.x);
    carrier->set_y(coordinate_value.y);
    carrier->set_z(coordinate_value.z);
    lowered_nodes.emplace(carrier->name, carrier);
  }
  MaterialXWorleyNode *f1 = graph->create_node<MaterialXWorleyNode>();
  f1->set_dimensions(spec->dimensions);
  f1->set_component(0);
  f1->set_randomness(jitter);
  f1->set_scale(1.0f);
  f1->set_mode(worley_mode);
  if (coordinate_literal) {
    f1->set_vector(coordinate_value);
  }
  ShaderNode *lowered = nullptr;
  if (spec->output_type == Type::Vector2 || spec->output_type == Type::Vector3) {
    f1->name = node.name + ".f1";
    MaterialXWorleyNode *f2 = graph->create_node<MaterialXWorleyNode>();
    f2->name = node.name + ".f2";
    f2->set_dimensions(spec->dimensions);
    f2->set_component(1);
    f2->set_randomness(jitter);
    f2->set_scale(1.0f);
    f2->set_mode(worley_mode);
    if (coordinate_literal) {
      f2->set_vector(coordinate_value);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(f1->name, f1);
    lowered_nodes.emplace(f2->name, f2);
    if (spec->output_type == Type::Vector3) {
      MaterialXWorleyNode *f3 = graph->create_node<MaterialXWorleyNode>();
      f3->name = node.name + ".f3";
      f3->set_dimensions(spec->dimensions);
      f3->set_component(2);
      f3->set_randomness(jitter);
      f3->set_scale(1.0f);
      f3->set_mode(worley_mode);
      if (coordinate_literal) {
        f3->set_vector(coordinate_value);
      }
      lowered_nodes.emplace(f3->name, f3);
    }
    else {
      combine->set_z(0.0f);
    }
    lowered = combine;
  }
  else {
    lowered = f1;
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_unifiednoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool is_3d = unifiednoise_is_3d(node.nodedef);
  const bool coordinate_literal = (is_3d && node.vector3_inputs.contains("position")) ||
                                  (!is_3d && node.vector2_inputs.contains("texcoord"));
  /* The branch selectors were authenticated as literals by validate(); a
   * missing entry fails closed instead of throwing. */
  const int *type = ctx.require(node.int_inputs, "type", node, "input");
  const int *clampoutput = ctx.require(node.int_inputs, "clampoutput", node, "input");
  if (type == nullptr || clampoutput == nullptr) {
    return false;
  }
  VectorMathNode *frequency = graph->create_node<VectorMathNode>();
  frequency->name = node.name + ".frequency";
  frequency->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
  /* Linked (varying) freq/offset/outmin/outmax/lacunarity/diminish/jitter
   * are wired in the connect pass; only literals are seeded here. */
  if (is_3d) {
    if (coordinate_literal) {
      const float3 *value = ctx.require(node.vector3_inputs, "position", node, "input");
      if (value == nullptr) {
        return false;
      }
      frequency->set_vector1(*value);
    }
    if (const auto value = node.vector3_inputs.find("freq");
        value != node.vector3_inputs.end())
    {
      frequency->set_vector2(value->second);
    }
  }
  else {
    if (coordinate_literal) {
      const float2 *coordinate = ctx.require(node.vector2_inputs, "texcoord", node, "input");
      if (coordinate == nullptr) {
        return false;
      }
      frequency->set_vector1(make_float3(coordinate->x, coordinate->y, 0.0f));
    }
    if (const auto value = node.vector2_inputs.find("freq");
        value != node.vector2_inputs.end())
    {
      frequency->set_vector2(make_float3(value->second.x, value->second.y, 0.0f));
    }
  }
  VectorMathNode *offset = graph->create_node<VectorMathNode>();
  offset->name = node.name + ".offset";
  offset->set_math_type(NODE_VECTOR_MATH_ADD);
  if (is_3d) {
    if (const auto value = node.vector3_inputs.find("offset");
        value != node.vector3_inputs.end())
    {
      offset->set_vector2(value->second);
    }
  }
  else if (const auto value = node.vector2_inputs.find("offset");
           value != node.vector2_inputs.end())
  {
    offset->set_vector2(make_float3(value->second.x, value->second.y, 0.0f));
  }
  MapRangeNode *range = graph->create_node<MapRangeNode>();
  range->set_range_type(NODE_MAP_RANGE_LINEAR);
  range->set_clamp(*clampoutput != 0);
  range->set_from_min(0.0f);
  range->set_from_max(1.0f);
  if (const auto value = node.inputs.find("outmin"); value != node.inputs.end()) {
    range->set_to_min(value->second);
  }
  if (const auto value = node.inputs.find("outmax"); value != node.inputs.end()) {
    range->set_to_max(value->second);
  }
  lowered_nodes.emplace(frequency->name, frequency);
  lowered_nodes.emplace(offset->name, offset);

  if (*type == 0) {
    MaterialXNoiseNode *noise = graph->create_node<MaterialXNoiseNode>();
    noise->name = node.name + ".perlin";
    noise->set_dimensions(is_3d ? 3 : 2);
    /* N_perlin_noise2d/3d: noise2d/noise3d float (amplitude 0.5, pivot
     * 0.5) is MaterialX's raw mx_perlin_noise_float, evaluated in
     * MaterialX mode (Fac = mtlx_perlin_noise_float: no fmod lattice
     * wrap). The 3D branch used to fall through to Blender's normalized
     * 3-octave Noise Texture and was wrong at every contract. */
    noise->set_use_normalize(false);
    noise->set_detail(0.0f);
    MathNode *amplitude = graph->create_node<MathNode>();
    amplitude->name = node.name + ".perlin.amplitude";
    amplitude->set_math_type(NODE_MATH_MULTIPLY);
    amplitude->set_value2(0.5f);
    MathNode *pivot = graph->create_node<MathNode>();
    pivot->name = node.name + ".perlin.pivot";
    pivot->set_math_type(NODE_MATH_ADD);
    pivot->set_value2(0.5f);
    lowered_nodes.emplace(noise->name, noise);
    lowered_nodes.emplace(amplitude->name, amplitude);
    lowered_nodes.emplace(pivot->name, pivot);
  }
  else if (*type == 1) {
    VectorMathNode *floor = graph->create_node<VectorMathNode>();
    floor->name = node.name + ".cell.floor";
    floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
    MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
    noise->name = node.name + ".cell";
    noise->set_dimensions(is_3d ? 3 : 2);
    lowered_nodes.emplace(floor->name, floor);
    lowered_nodes.emplace(noise->name, noise);
  }
  else if (*type == 2) {
    const int *style = ctx.require(node.int_inputs, "style", node, "input");
    if (style == nullptr) {
      return false;
    }
    MaterialXWorleyNode *noise = graph->create_node<MaterialXWorleyNode>();
    noise->name = node.name + ".worley";
    noise->set_dimensions(is_3d ? 3 : 2);
    noise->set_component(0);
    /* N_worleynoise2d/3d float: exact mx_worley_noise_float, style 0/1. */
    noise->set_mode(1 | (*style == 1 ? 2 : 0));
    if (const auto value = node.inputs.find("jitter"); value != node.inputs.end()) {
      noise->set_randomness(value->second);
    }
    noise->set_scale(1.0f);
    lowered_nodes.emplace(noise->name, noise);
  }
  else {
    const int *octaves = ctx.require(node.int_inputs, "octaves", node, "input");
    if (octaves == nullptr) {
      return false;
    }
    MaterialXNoiseNode *noise = graph->create_node<MaterialXNoiseNode>();
    noise->name = node.name + ".fractal";
    noise->set_dimensions(3);
    noise->set_type(NODE_NOISE_FBM);
    /* N_fractal3d (amplitude 1) is mx_fractal3d_noise_float: octaves of
     * raw Perlin with p *= lacunarity each octave and an unclamped
     * diminish -- MaterialX mode's mtlx_fractal_noise_float, whose
     * detail is octaves - 1. The 3D branch used to set detail = octaves
     * on Blender's normalized fBM (one octave too many, normalized,
     * lacunarity^i * p, wrapped lattice). */
    noise->set_use_materialx_vector_fbm(true);
    noise->set_use_normalize(false);
    noise->set_detail(float(*octaves - 1));
    if (const auto value = node.inputs.find("lacunarity"); value != node.inputs.end()) {
      noise->set_lacunarity(value->second);
    }
    if (const auto value = node.inputs.find("diminish"); value != node.inputs.end()) {
      noise->set_roughness(value->second);
    }
    lowered_nodes.emplace(noise->name, noise);
    if (!is_3d) {
      const float *jitter = ctx.require(node.inputs, "jitter", node, "input");
      if (jitter == nullptr) {
        return false;
      }
      SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
      separate->name = node.name + ".fractal.coordinate.separate";
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      combine->name = node.name + ".fractal.coordinate";
      combine->set_z((*jitter - 1.0f) * 90000.0f);
      lowered_nodes.emplace(separate->name, separate);
      lowered_nodes.emplace(combine->name, combine);
    }
  }
  range->name = node.name;
  lowered_nodes.emplace(node.name, range);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branches in graph.cpp.
 * Every raw lowered_nodes lookup of the originals became a checked
 * ctx.require_lowered() with an explicit bail-out, and the direct
 * lowered_output()/lowered_vector4_w_output() calls became the ctx.resolve_*()
 * forwarders; the wiring is otherwise each branch unchanged. */

bool lower_connect_noise_or_fractal(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool is_fractal = is_native_fractal2d_family(node.nodedef) ||
                          is_native_fractal3d_family(node.nodedef);
  const bool vector2 = native_noise_or_fractal_is_vector2(node.nodedef);
  const bool is_color4 = native_noise_or_fractal_is_color4(node.nodedef);
  const bool is_vector4 = native_noise_or_fractal_output_type(node.nodedef) == Type::Vector4;
  const bool scalar_amplitude = native_noise_or_fractal_uses_scalar_amplitude(node.nodedef);
  ShaderNode *noise = ctx.require_lowered(node.name + ".noise", node);
  if (noise == nullptr) {
    return false;
  }
  const char *coordinate_name = native_noise_or_fractal_is_3d(node.nodedef) ? "position" :
                                                                              "texcoord";
  const Link *coordinate_link = ctx.require(node.links, coordinate_name, node, "link");
  if (coordinate_link == nullptr) {
    return false;
  }
  ShaderOutput *coordinate = ctx.resolve_output(*coordinate_link);
  graph->connect(coordinate, noise->input("Vector"));
  /* Connected or varying controls; literals were seeded by lower(). */
  const auto control_output = [&](const char *name) -> ShaderOutput * {
    const auto link = node.links.find(name);
    return link == node.links.end() ? nullptr : ctx.resolve_output(link->second);
  };
  ShaderOutput *pivot_control = is_fractal ? nullptr : control_output("pivot");
  ShaderOutput *detail_control = nullptr;
  if (is_fractal && node.links.contains("octaves")) {
    ShaderNode *detail = ctx.require_lowered(node.name + ".octaves.detail", node);
    if (detail == nullptr) {
      return false;
    }
    graph->connect(control_output("octaves"), detail->input("Value1"));
    detail_control = detail->output("Value");
  }
  ShaderOutput *lacunarity_control = is_fractal ? control_output("lacunarity") : nullptr;
  ShaderOutput *diminish_control = is_fractal ? control_output("diminish") : nullptr;
  const auto wire_fractal_controls = [&](ShaderNode *target) {
    if (detail_control) {
      graph->connect(detail_control, target->input("Detail"));
    }
    if (lacunarity_control) {
      graph->connect(lacunarity_control, target->input("Lacunarity"));
    }
    if (diminish_control) {
      graph->connect(diminish_control, target->input("Roughness"));
    }
  };
  wire_fractal_controls(noise);
  if (native_noise_or_fractal_is_float(node.nodedef)) {
    ShaderNode *amplitude = ctx.require_lowered(node.name + ".amplitude", node);
    if (amplitude == nullptr) {
      return false;
    }
    graph->connect(noise->output("Fac"), amplitude->input("Value1"));
    if (const auto control = node.links.find("amplitude"); control != node.links.end()) {
      graph->connect(ctx.resolve_output(control->second), amplitude->input("Value2"));
    }
    if (!is_fractal) {
      ShaderNode *pivot = ctx.require_lowered(node.name, node);
      if (pivot == nullptr) {
        return false;
      }
      graph->connect(amplitude->output("Value"), pivot->input("Value1"));
      if (const auto control = node.links.find("pivot"); control != node.links.end()) {
        graph->connect(ctx.resolve_output(control->second), pivot->input("Value2"));
      }
    }
    return true;
  }
  if (native_noise_or_fractal_is_color3(node.nodedef)) {
    ShaderNode *amplitude = ctx.require_lowered(node.name + ".amplitude", node);
    if (amplitude == nullptr) {
      return false;
    }
    graph->connect(noise->output("Color"), amplitude->input("Color1"));
    if (ShaderOutput *control = control_output("amplitude")) {
      graph->connect(control, amplitude->input("Color2"));
    }
    if (!is_fractal) {
      ShaderNode *pivot = ctx.require_lowered(node.name, node);
      if (pivot == nullptr) {
        return false;
      }
      graph->connect(amplitude->output("Color"), pivot->input("Color1"));
      if (pivot_control) {
        graph->connect(pivot_control, pivot->input("Color2"));
      }
    }
    return true;
  }
  ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
  ShaderNode *combine = ctx.require_lowered(node.name, node);
  if (separate == nullptr || combine == nullptr) {
    return false;
  }
  graph->connect(noise->output("Color"), separate->input("Color"));
  if (is_color4 || is_vector4) {
    ShaderNode *offset = ctx.require_lowered(node.name + ".W.offset", node);
    ShaderNode *fourth_noise = ctx.require_lowered(node.name + ".W.noise", node);
    ShaderNode *w_amplitude = ctx.require_lowered(node.name + ".W.amplitude", node);
    if (offset == nullptr || fourth_noise == nullptr || w_amplitude == nullptr) {
      return false;
    }
    graph->connect(coordinate, offset->input("Vector1"));
    graph->connect(offset->output("Vector"), fourth_noise->input("Vector"));
    graph->connect(fourth_noise->output("Fac"), w_amplitude->input("Value1"));
    wire_fractal_controls(fourth_noise);
    if (const auto link = node.links.find("amplitude"); link != node.links.end()) {
      graph->connect(scalar_amplitude ? ctx.resolve_output(link->second) :
                                        ctx.resolve_vector4_w(link->second),
                     w_amplitude->input("Value2"));
    }
    if (!is_fractal) {
      ShaderNode *w_pivot = ctx.require_lowered(node.name + (is_color4 ? ".Alpha" : ".W"), node);
      if (w_pivot == nullptr) {
        return false;
      }
      graph->connect(w_amplitude->output("Value"), w_pivot->input("Value1"));
      if (pivot_control) {
        graph->connect(pivot_control, w_pivot->input("Value2"));
      }
    }
  }
  ShaderOutput *amplitude_control = control_output("amplitude");
  ShaderNode *amplitude_separate = nullptr;
  if (amplitude_control && !scalar_amplitude) {
    amplitude_separate = ctx.require_lowered(node.name + ".amplitude.separate", node);
    if (amplitude_separate == nullptr) {
      return false;
    }
    graph->connect(amplitude_control, amplitude_separate->input("Vector"));
  }
  for (const auto &[channel, source] :
       {std::pair{"X", "Red"}, std::pair{"Y", "Green"}, std::pair{"Z", "Blue"}})
  {
    if (vector2 && channel[0] == 'Z') {
      continue;
    }
    ShaderNode *amplitude = ctx.require_lowered(node.name + "." + channel + ".amplitude", node);
    if (amplitude == nullptr) {
      return false;
    }
    graph->connect(separate->output(source), amplitude->input("Value1"));
    if (amplitude_separate) {
      graph->connect(amplitude_separate->output(channel), amplitude->input("Value2"));
    }
    else if (amplitude_control) {
      graph->connect(amplitude_control, amplitude->input("Value2"));
    }
    if (is_fractal) {
      graph->connect(amplitude->output("Value"), combine->input(is_color4 ? source : channel));
    }
    else {
      ShaderNode *pivot = ctx.require_lowered(node.name + "." + channel, node);
      if (pivot == nullptr) {
        return false;
      }
      graph->connect(amplitude->output("Value"), pivot->input("Value1"));
      if (pivot_control) {
        graph->connect(pivot_control, pivot->input("Value2"));
      }
      graph->connect(pivot->output("Value"), combine->input(is_color4 ? source : channel));
    }
  }
  return true;
}

bool lower_connect_unifiednoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *frequency = ctx.require_lowered(node.name + ".frequency", node);
  ShaderNode *offset = ctx.require_lowered(node.name + ".offset", node);
  ShaderNode *range = ctx.require_lowered(node.name, node);
  const int *type = ctx.require(node.int_inputs, "type", node, "input");
  if (frequency == nullptr || offset == nullptr || range == nullptr || type == nullptr) {
    return false;
  }
  if (const auto coordinate_link = node.links.find(
          unifiednoise_coordinate_input(node.nodedef));
      coordinate_link != node.links.end())
  {
    graph->connect(ctx.resolve_output(coordinate_link->second), frequency->input("Vector1"));
  }
  graph->connect(frequency->output("Vector"), offset->input("Vector1"));
  ShaderOutput *sample_coordinate = offset->output("Vector");
  const auto wire_control = [&](const char *name, ShaderInput *target) {
    if (const auto link = node.links.find(name); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), target);
    }
  };
  wire_control("freq", frequency->input("Vector2"));
  wire_control("offset", offset->input("Vector2"));
  wire_control("outmin", range->input("To Min"));
  wire_control("outmax", range->input("To Max"));

  if (*type == 0) {
    ShaderNode *noise = ctx.require_lowered(node.name + ".perlin", node);
    ShaderNode *amplitude = ctx.require_lowered(node.name + ".perlin.amplitude", node);
    ShaderNode *pivot = ctx.require_lowered(node.name + ".perlin.pivot", node);
    if (noise == nullptr || amplitude == nullptr || pivot == nullptr) {
      return false;
    }
    graph->connect(sample_coordinate, noise->input("Vector"));
    graph->connect(noise->output("Fac"), amplitude->input("Value1"));
    graph->connect(amplitude->output("Value"), pivot->input("Value1"));
    graph->connect(pivot->output("Value"), range->input("Value"));
  }
  else if (*type == 1) {
    ShaderNode *floor = ctx.require_lowered(node.name + ".cell.floor", node);
    ShaderNode *noise = ctx.require_lowered(node.name + ".cell", node);
    if (floor == nullptr || noise == nullptr) {
      return false;
    }
    graph->connect(sample_coordinate, floor->input("Vector1"));
    graph->connect(floor->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Value"), range->input("Value"));
  }
  else if (*type == 2) {
    ShaderNode *noise = ctx.require_lowered(node.name + ".worley", node);
    if (noise == nullptr) {
      return false;
    }
    graph->connect(sample_coordinate, noise->input("Vector"));
    wire_control("jitter", noise->input("Randomness"));
    graph->connect(noise->output("Distance"), range->input("Value"));
  }
  else {
    ShaderNode *noise = ctx.require_lowered(node.name + ".fractal", node);
    if (noise == nullptr) {
      return false;
    }
    wire_control("lacunarity", noise->input("Lacunarity"));
    wire_control("diminish", noise->input("Roughness"));
    if (unifiednoise_is_3d(node.nodedef)) {
      graph->connect(sample_coordinate, noise->input("Vector"));
    }
    else {
      ShaderNode *separate = ctx.require_lowered(node.name + ".fractal.coordinate.separate",
                                                 node);
      ShaderNode *combine = ctx.require_lowered(node.name + ".fractal.coordinate", node);
      if (separate == nullptr || combine == nullptr) {
        return false;
      }
      graph->connect(sample_coordinate, separate->input("Vector"));
      graph->connect(separate->output("X"), combine->input("X"));
      graph->connect(separate->output("Y"), combine->input("Y"));
      graph->connect(combine->output("Vector"), noise->input("Vector"));
    }
    graph->connect(noise->output("Fac"), range->input("Value"));
  }
  return true;
}

bool lower_connect_cellnoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const CellNoiseSpec *spec = cellnoise_spec(node.nodedef);
  if (spec == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): not a cellnoise nodedef");
  }
  ShaderNode *floor = ctx.require_lowered(node.name + ".floor", node);
  ShaderNode *noise = ctx.require_lowered(node.name, node);
  if (floor == nullptr || noise == nullptr) {
    return false;
  }
  if (const auto coordinate = node.links.find(spec->input_name);
      coordinate != node.links.end())
  {
    graph->connect(ctx.resolve_output(coordinate->second), floor->input("Vector1"));
  }
  graph->connect(floor->output("Vector"), noise->input("Vector"));
  return true;
}

bool lower_connect_worleynoise(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const WorleyNoiseSpec *spec = worleynoise_spec(node.nodedef);
  if (spec == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): not a worleynoise nodedef");
  }
  const auto coordinate_link = node.links.find(spec->input_name);
  ShaderOutput *coordinate = coordinate_link == node.links.end() ?
                                 nullptr :
                                 ctx.resolve_output(coordinate_link->second);
  if (const auto carrier = lowered_nodes.find(node.name + ".coordinate");
      coordinate == nullptr && carrier != lowered_nodes.end())
  {
    coordinate = carrier->second->output("Vector");
  }
  if (spec->output_type == Type::Vector2 || spec->output_type == Type::Vector3) {
    ShaderNode *f1 = ctx.require_lowered(node.name + ".f1", node);
    ShaderNode *f2 = ctx.require_lowered(node.name + ".f2", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (f1 == nullptr || f2 == nullptr || combine == nullptr) {
      return false;
    }
    if (coordinate) {
      graph->connect(coordinate, f1->input("Vector"));
      graph->connect(coordinate, f2->input("Vector"));
    }
    graph->connect(f1->output("Distance"), combine->input("X"));
    graph->connect(f2->output("Distance"), combine->input("Y"));
    if (spec->output_type == Type::Vector3) {
      ShaderNode *f3 = ctx.require_lowered(node.name + ".f3", node);
      if (f3 == nullptr) {
        return false;
      }
      if (coordinate) {
        graph->connect(coordinate, f3->input("Vector"));
      }
      graph->connect(f3->output("Distance"), combine->input("Z"));
    }
  }
  else if (coordinate) {
    ShaderNode *lowered = ctx.require_lowered(node.name, node);
    if (lowered == nullptr) {
      return false;
    }
    graph->connect(coordinate, lowered->input("Vector"));
  }
  if (const auto jitter = node.links.find("jitter"); jitter != node.links.end()) {
    ShaderOutput *randomness = ctx.resolve_output(jitter->second);
    for (const char *feature : {".f1", ".f2", ".f3"}) {
      if (const auto lowered = lowered_nodes.find(node.name + feature);
          lowered != lowered_nodes.end())
      {
        graph->connect(randomness, lowered->second->input("Randomness"));
      }
    }
    if (spec->output_type == Type::Float) {
      ShaderNode *lowered = ctx.require_lowered(node.name, node);
      if (lowered == nullptr) {
        return false;
      }
      graph->connect(randomness, lowered->input("Randomness"));
    }
  }
  return true;
}

/* Replaces this family's lowered_output() branches in graph.cpp: the Float
 * section's is_unifiednoise ("Result") and worleynoise ("Distance") branches
 * and its generic "Value" tail (plain noise, fractal and cellnoise floats),
 * the Color3 section's generic "Color" tail, the Vector2 and Vector3
 * sections' worley and noise/fractal membership branches and the Vector2
 * generic tail (all "Vector"), and the Color4 ("Color") and Vector4
 * ("Vector") section branches. A link type with no family producer is
 * unreachable past validate() and keeps the chains' trailing-nullptr
 * convention. The family's alpha/W sidecars are the lowered_color4_alpha /
 * lowered_vector4_w hooks below. */
ShaderOutput *resolve_noise_output(const Link &link,
                                   const Node &source,
                                   const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr) {
    return nullptr;
  }
  switch (link.type) {
    case Type::Float:
      if (is_unifiednoise(source.nodedef)) {
        return (*lowered)->output("Result");
      }
      if (worleynoise_spec(source.nodedef)) {
        return (*lowered)->output("Distance");
      }
      return (*lowered)->output("Value");
    case Type::Color3:
    case Type::Color4:
      return (*lowered)->output("Color");
    case Type::Vector2:
    case Type::Vector3:
    case Type::Vector4:
      return (*lowered)->output("Vector");
    default:
      return nullptr;
  }
}

/* Replaces this family's branch in graph.cpp's lowered_color4_alpha_output()
 * chain: lower_create registered the alpha network's final node under
 * "<name>.Alpha". A missing entry is unreachable past this family's
 * lower_create and fails closed through the sidecar chain's trailing-nullptr
 * convention. */
ShaderOutput *lowered_noise_color4_alpha(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces this family's native_noise_or_fractal_output_type() == Vector4
 * membership term in graph.cpp's lowered_vector4_w_output() chain, the same
 * shape as the alpha hook with the ".W" companion. */
ShaderOutput *lowered_noise_vector4_w(const Link &link,
                                      const Node & /*source*/,
                                      const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_noise_nodedefs(NodeDefRegistry &registry)
{
  /* Perlin noise2d/3d and fractal2d/3d: the 28 float/color3/vector2/vector3
   * ids first, then the 8 color4 ids (which own their alpha sidecar) and the
   * 8 vector4 ids (which own their W sidecar). */
  NodeDefHandlers handlers{validate_noise_or_fractal,
                           lower_create_noise_or_fractal,
                           lower_connect_noise_or_fractal,
                           resolve_noise_output};
  for (const char *id : {noise2d_float_id,      noise2d_color3_id,     noise2d_color3fa_id,
                         noise2d_vector2_id,    noise2d_vector2fa_id,  noise2d_vector3_id,
                         noise2d_vector3fa_id,  noise3d_float_id,      noise3d_color3_id,
                         noise3d_color3fa_id,   noise3d_vector2_id,    noise3d_vector2fa_id,
                         noise3d_vector3_id,    noise3d_vector3fa_id,  fractal2d_float_id,
                         fractal2d_color3_id,   fractal2d_color3fa_id, fractal2d_vector2_id,
                         fractal2d_vector2fa_id, fractal2d_vector3_id, fractal2d_vector3fa_id,
                         fractal3d_float_id,    fractal3d_color3_id,   fractal3d_color3fa_id,
                         fractal3d_vector2_id,  fractal3d_vector2fa_id, fractal3d_vector3_id,
                         fractal3d_vector3fa_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = lowered_noise_color4_alpha;
  for (const char *id : {noise2d_color4_id,
                         noise2d_color4fa_id,
                         noise3d_color4_id,
                         noise3d_color4fa_id,
                         fractal2d_color4_id,
                         fractal2d_color4fa_id,
                         fractal3d_color4_id,
                         fractal3d_color4fa_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_color4_alpha = nullptr;
  handlers.lowered_vector4_w = lowered_noise_vector4_w;
  for (const char *id : {noise2d_vector4_id,
                         noise2d_vector4fa_id,
                         noise3d_vector4_id,
                         noise3d_vector4fa_id,
                         fractal2d_vector4_id,
                         fractal2d_vector4fa_id,
                         fractal3d_vector4_id,
                         fractal3d_vector4fa_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;

  /* cellnoise2d/3d. */
  handlers.validate = validate_cellnoise;
  handlers.lower_create = lower_create_cellnoise;
  handlers.lower_connect = lower_connect_cellnoise;
  for (const char *id : {cellnoise2d_float_id, cellnoise3d_float_id}) {
    registry.add(id, handlers);
  }

  /* worleynoise2d/3d (distance-style subset). */
  handlers.validate = validate_worleynoise;
  handlers.lower_create = lower_create_worleynoise;
  handlers.lower_connect = lower_connect_worleynoise;
  for (const char *id : {worleynoise2d_float_id,
                         worleynoise2d_vector2_id,
                         worleynoise2d_vector3_id,
                         worleynoise3d_float_id,
                         worleynoise3d_vector2_id,
                         worleynoise3d_vector3_id})
  {
    registry.add(id, handlers);
  }

  /* unifiednoise2d/3d. */
  handlers.validate = validate_unifiednoise;
  handlers.lower_create = lower_create_unifiednoise;
  handlers.lower_connect = lower_connect_unifiednoise;
  for (const char *id : {unifiednoise2d_float_id, unifiednoise3d_float_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
