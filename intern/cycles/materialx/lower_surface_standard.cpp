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
#include "scene/shader_nodes_materialx.h"

#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {


/* ND_standard_surface_surfaceshader: the closure-composition surface model
 * (Principled base, with separate sheen / transmission lobes and the native
 * coat composed around it). Validation, creation and connection move here
 * from graph.cpp's chains; the id keeps a NULL resolve_output hook (its
 * SurfaceShader output resolves through lowered_output()'s generic
 * SurfaceShader section and generic_surface_closure_output_name(), which
 * stay in graph.cpp and read the id-constant / sheen-transmission probes
 * there). */
constexpr const char *standard_surface_id = "ND_standard_surface_surfaceshader";

float luminance(const float3 color)
{
  return color.x * 0.2126f + color.y * 0.7152f + color.z * 0.0722f;
}

bool is_supported_standard_surface_float_input(const string &name)
{
  return name == "base" || name == "diffuse_roughness" || name == "metalness" ||
         name == "specular" || name == "specular_roughness" || name == "specular_IOR" ||
         name == "specular_anisotropy" || name == "specular_rotation" || name == "transmission" ||
         name == "transmission_depth" || name == "subsurface" || name == "subsurface_scale" ||
         name == "subsurface_anisotropy" || name == "sheen" || name == "sheen_roughness" ||
         name == "coat" || name == "coat_roughness" || name == "coat_IOR" ||
         name == "coat_affect_color" || name == "thin_film_thickness" || name == "thin_film_IOR" ||
         name == "emission";
}

bool is_supported_standard_surface_color_input(const string &name)
{
  return name == "base_color" || name == "specular_color" || name == "transmission_color" ||
         name == "subsurface_color" || name == "subsurface_radius" || name == "sheen_color" ||
         name == "coat_color" || name == "emission_color" || name == "opacity";
}

bool is_supported_standard_surface_vector_input(const string &name)
{
  return name == "normal" || name == "coat_normal" || name == "tangent";
}

bool is_supported_standard_surface_bool_input(const string &name)
{
  return name == "thin_walled";
}

/* Family copies of graph.cpp's has_standard_surface_parameter /
 * _sheen / _transmission (the god originals STAY: lowered_output()'s
 * SurfaceShader catch-all generic_surface_closure_output_name() still reads
 * them for this id's closure-vs-BSDF output choice). */

bool has_standard_surface_parameter(const Node &node, const string &name)
{
  return node.inputs.contains(name) || node.color3_inputs.contains(name) ||
         node.vector3_inputs.contains(name) || node.int_inputs.contains(name) ||
         node.links.contains(name);
}

bool has_standard_surface_sheen(const Node &node)
{
  return has_standard_surface_parameter(node, "sheen") ||
         has_standard_surface_parameter(node, "sheen_color") ||
         has_standard_surface_parameter(node, "sheen_roughness");
}

bool has_standard_surface_transmission(const Node &node)
{
  return has_standard_surface_parameter(node, "transmission") ||
         has_standard_surface_parameter(node, "transmission_color");
}

bool has_standard_surface_coat(const Node &node)
{
  return has_standard_surface_parameter(node, "coat") ||
         has_standard_surface_parameter(node, "coat_color") ||
         has_standard_surface_parameter(node, "coat_roughness") ||
         has_standard_surface_parameter(node, "coat_IOR") ||
         has_standard_surface_parameter(node, "coat_normal");
}

int unconsumed_surface_shader_output_count(const Graph &source)
{
  int count = 0;
  for (const Node &producer : source.nodes) {
    for (const auto &[output_name, type] : producer.outputs) {
      if (type != Type::SurfaceShader) {
        continue;
      }
      bool consumed = false;
      for (const Node &consumer : source.nodes) {
        for (const auto &input_link : consumer.links) {
          const Link &link = input_link.second;
          if (link.type == Type::SurfaceShader && link.source_node == producer.name &&
              link.source_output == output_name)
          {
            consumed = true;
            break;
          }
        }
        if (consumed) {
          break;
        }
      }
      count += !consumed;
    }
  }
  return count;
}

/* MaterialX-reference sheen LAYERING for the standard_surface sheen lobe
 * (sheen-layering review, 2026-11-25).
 *
 * libraries/bxdf/standard_surface.mtlx composes sheen as
 *   sheen_layer = <layer top: sheen_bsdf(weight sheen, color sheen_color,
 *                  roughness sheen_roughness), base: the lobes below>
 * and a sheen_bsdf top layer ATTENUATES its base. The genglsl reference
 * (libraries/pbrlib/genglsl/mx_sheen_bsdf.glsl) multiplies the base by
 *   throughput = 1 - weight * dirAlbedo(NdotV, roughness)
 * with dirAlbedo = clamp(mx_imageworks_sheen_dir_albedo_analytic(NdotV, roughness), 0, 1),
 * the Conty-Kulla directional-albedo rational fit of
 * libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl:
 *   dirAlbedo = rx / ry,
 *   (rx, ry) = (13.67300, 1.0) + (-68.78018, 61.57746) x + (799.08825, 442.78211) r
 *            + (-905.00061, 2597.49308) x r + (60.28956, 121.81241) x^2
 *            + (1086.96473, 3045.55075) r^2,  x = NdotV.
 * genmdl (libraries/mdl/materialx/pbrlib_1_10.mdl mx_sheen_bsdf) layers the same way
 * through df::weighted_layer over the base. The previous lowering ADDED the lobe beside
 * the unattenuated base, which created energy (white-furnace violation at sheen 1).
 *
 * This builds fac = weight * dirAlbedo from stock nodes into `fac_target`, the Fac of a
 * MixClosure whose second closure is unconnected: the kernel then weights the base by
 * 1 - saturate(fac) (svm/closure.h svm_node_mix_closure), the reference throughput.
 *  - x = clamp(|dot(N, Incoming)|, 0, 1). GeometryNode "Incoming" is sd->wi, the genglsl
 *    V; |.| is the reference's forward-facing normal, and the clamp matches the
 *    reference's clamp(NdotV, eps, 1) except for the negligible eps floor (the fit is
 *    finite and smooth at x = 0). N is what the LOBES actually shade with: the linked
 *    standard_surface `normal`, else the shading normal (GeometryNode "Normal"). A
 *    LITERAL authored `normal` is a pre-existing dead store on the lobes -- their Normal
 *    sockets are LINK_NORMAL, which ShaderGraph::default_inputs force-links to the
 *    shading normal when unlinked -- so the chain deliberately uses the shading normal
 *    too, keeping the attenuation consistent with the lobe it attenuates
 *    (sheenlayer-code-review-20261125-a3f7c21e F1).
 *  - The RAW sheen_roughness feeds the fit (the reference evaluates its own roughness);
 *    the Conty-Kulla -> microfiber energy remap applies to the Cycles lobe only.
 *  - A literal roughness folds the r terms into the two quadratics' coefficients here; a
 *    linked one builds them from MULTIPLY_ADD nodes (constant sources constant-fold).
 *  - dirAlbedo is clamped to [0, 1] (DIVIDE, use_clamp) as the reference clamps it, and
 *    fac to [0, 1] (MULTIPLY, use_clamp), matching the kernel's saturate.
 * The lobe Cycles actually adds is NOT the Conty-Kulla lobe: it is Cycles microfiber
 * (the Zeltner model) at the energy-matched roughness r' of
 * core_sheen_conty_kulla_microfiber_roughness(). The remap equates cosine-weighted AVERAGE
 * albedo only, so at mid angles the microfiber lobe reflects more than the Conty-Kulla
 * albedo the reference subtracts, and the pure reference throughput would create energy
 * again (measured up to +0.063 at sheen 1, NdotV 0.4, r 0.6 on the production LUT).
 * dirAlbedo is therefore guarded with the SAME reference file's directional albedo of
 * the lobe model actually added: mx_zeltner_sheen_dir_albedo(x, r'), the Gaussian fit
 * ("Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines", Zeltner et
 * al.; libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl):
 *   E_Z = exp(-0.5 ((x - m)/s)^2) / (s sqrt(2 pi)) + o,  with s(y), m(y), o(y) the
 *   fitted rationals in y = r'. (No 0.01 roughness clamp is needed: r' >= 0.247, the
 *   remap of the 0.005 Conty-Kulla roughness floor.)
 *   fac = weight * max(dirAlbedo_conty_kulla(x, r), E_Z(x, r')).
 * Where the Conty-Kulla term dominates (notably grazing angles) the base attenuation is
 * EXACTLY the reference term; where the remapped lobe carries more energy, the base is
 * attenuated by that lobe's own reference albedo instead, which keeps the white-furnace
 * bound to within the zeltner-fit-vs-LTC-table residual (measured <= +0.0023).
 *
 * Documented APPROXIMATIONS: the max() energy guard above (a deviation from the pure
 * reference throughput only where the pre-existing lobe approximation would otherwise
 * create energy); the scalar throughput attenuates the whole Principled base INCLUDING
 * its emission (the reference layers BSDFs only; Cycles' own native Principled sheen
 * attenuates emission the same way, svm/closure.h principled_bsdf_emission) and
 * including the specular/metal lobes, which standard_surface.mtlx composes ABOVE the
 * sheen layer (also matching Cycles' native Principled sheen layering); the sheen layer
 * stays composed outside Principled, so it is not under the coat (the reference nests
 * sheen under the coat; same pre-existing composition-order approximation documented at
 * the coat lowering); and fac is saturated (MixClosure semantics), where the reference
 * throughput 1 - weight * dirAlbedo can go negative for out-of-spec weights > 1. */
constexpr float sheen_dir_albedo_c0[2] = {13.67300f, 1.0f};
constexpr float sheen_dir_albedo_cx[2] = {-68.78018f, 61.57746f};
constexpr float sheen_dir_albedo_cx2[2] = {60.28956f, 121.81241f};
constexpr float sheen_dir_albedo_cr[2] = {799.08825f, 442.78211f};
constexpr float sheen_dir_albedo_cxr[2] = {-905.00061f, 2597.49308f};
constexpr float sheen_dir_albedo_cr2[2] = {1086.96473f, 3045.55075f};

void connect_standard_surface_sheen_layer_attenuation(ShaderGraph *graph,
                                                      const string &name,
                                                      ShaderOutput *normal,
                                                      ShaderOutput *roughness,
                                                      const float literal_roughness,
                                                      ShaderOutput *lobe_roughness,
                                                      const float literal_lobe_roughness,
                                                      ShaderOutput *weight,
                                                      const float literal_weight,
                                                      ShaderInput *fac_target)
{
  GeometryNode *geometry = graph->create_node<GeometryNode>();
  geometry->name = name + ".geometry";
  VectorMathNode *ndotv = graph->create_node<VectorMathNode>();
  ndotv->name = name + ".ndotv";
  ndotv->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  if (normal != nullptr) {
    graph->connect(normal, ndotv->input("Vector1"));
  }
  else {
    /* Unlinked (unauthored OR literal) `normal`: the lobes' LINK_NORMAL sockets shade
     * with the shading normal (default_inputs), so the chain must too. */
    graph->connect(geometry->output("Normal"), ndotv->input("Vector1"));
  }
  graph->connect(geometry->output("Incoming"), ndotv->input("Vector2"));
  MathNode *x = graph->create_node<MathNode>();
  x->name = name + ".ndotv_clamp";
  x->set_math_type(NODE_MATH_ABSOLUTE);
  x->set_use_clamp(true);
  graph->connect(ndotv->output("Value"), x->input("Value1"));

  /* One half of the rational fit, as Horner MULTIPLY_ADDs in x: (cx2 x + a1) x + a0,
   * a1 = cx + cxr r and a0 = c0 + (cr + cr2 r) r. */
  const auto quadratic = [&](const int half, const string &suffix) {
    ShaderOutput *linear_coefficient = nullptr;
    ShaderOutput *constant_coefficient = nullptr;
    float linear_value = sheen_dir_albedo_cx[half];
    float constant_value = sheen_dir_albedo_c0[half];
    if (roughness != nullptr) {
      MathNode *linear = graph->create_node<MathNode>();
      linear->name = name + suffix + "_r1";
      linear->set_math_type(NODE_MATH_MULTIPLY_ADD);
      linear->set_value2(sheen_dir_albedo_cxr[half]);
      linear->set_value3(sheen_dir_albedo_cx[half]);
      graph->connect(roughness, linear->input("Value1"));
      linear_coefficient = linear->output("Value");
      MathNode *constant_r = graph->create_node<MathNode>();
      constant_r->name = name + suffix + "_r2";
      constant_r->set_math_type(NODE_MATH_MULTIPLY_ADD);
      constant_r->set_value2(sheen_dir_albedo_cr2[half]);
      constant_r->set_value3(sheen_dir_albedo_cr[half]);
      graph->connect(roughness, constant_r->input("Value1"));
      MathNode *constant = graph->create_node<MathNode>();
      constant->name = name + suffix + "_r0";
      constant->set_math_type(NODE_MATH_MULTIPLY_ADD);
      constant->set_value3(sheen_dir_albedo_c0[half]);
      graph->connect(constant_r->output("Value"), constant->input("Value1"));
      graph->connect(roughness, constant->input("Value2"));
      constant_coefficient = constant->output("Value");
    }
    else {
      linear_value = sheen_dir_albedo_cx[half] + sheen_dir_albedo_cxr[half] * literal_roughness;
      constant_value = sheen_dir_albedo_c0[half] +
                       (sheen_dir_albedo_cr[half] +
                        sheen_dir_albedo_cr2[half] * literal_roughness) *
                           literal_roughness;
    }
    MathNode *inner = graph->create_node<MathNode>();
    inner->name = name + suffix + "_x1";
    inner->set_math_type(NODE_MATH_MULTIPLY_ADD);
    inner->set_value2(sheen_dir_albedo_cx2[half]);
    graph->connect(x->output("Value"), inner->input("Value1"));
    if (linear_coefficient != nullptr) {
      graph->connect(linear_coefficient, inner->input("Value3"));
    }
    else {
      inner->set_value3(linear_value);
    }
    MathNode *outer = graph->create_node<MathNode>();
    outer->name = name + suffix;
    outer->set_math_type(NODE_MATH_MULTIPLY_ADD);
    graph->connect(inner->output("Value"), outer->input("Value1"));
    graph->connect(x->output("Value"), outer->input("Value2"));
    if (constant_coefficient != nullptr) {
      graph->connect(constant_coefficient, outer->input("Value3"));
    }
    else {
      outer->set_value3(constant_value);
    }
    return outer->output("Value");
  };

  MathNode *albedo = graph->create_node<MathNode>();
  albedo->name = name + ".albedo";
  albedo->set_math_type(NODE_MATH_DIVIDE);
  albedo->set_use_clamp(true);
  graph->connect(quadratic(0, ".albedo_num"), albedo->input("Value1"));
  graph->connect(quadratic(1, ".albedo_den"), albedo->input("Value2"));

  /* The energy guard: E_Z = mx_zeltner_sheen_dir_albedo(x, y), y the microfiber lobe
   * roughness r'. Gaussian in x with the fitted rationals s(y), m(y), o(y); a literal
   * roughness folds them here, a linked one builds them from Math nodes. */
  ShaderOutput *zeltner = nullptr;
  constexpr float inv_sqrt_two_pi = 0.398942280f;
  if (lobe_roughness == nullptr) {
    const float y = literal_lobe_roughness;
    const float s = y * (0.0206607f + 1.58491f * y) / (0.0379424f + y * (1.32227f + y));
    const float m = y * (-0.193854f + y * (-1.14885f + y * (1.7932f - 0.95943f * y * y))) /
                    (0.046391f + y);
    const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                    (1.26264f + y * (-1.92021f + y));
    MathNode *t = graph->create_node<MathNode>();
    t->name = name + ".zeltner_t";
    t->set_math_type(NODE_MATH_MULTIPLY_ADD);
    t->set_value2(1.0f / s);
    t->set_value3(-m / s);
    graph->connect(x->output("Value"), t->input("Value1"));
    MathNode *t2 = graph->create_node<MathNode>();
    t2->name = name + ".zeltner_t2";
    t2->set_math_type(NODE_MATH_MULTIPLY);
    graph->connect(t->output("Value"), t2->input("Value1"));
    graph->connect(t->output("Value"), t2->input("Value2"));
    MathNode *e = graph->create_node<MathNode>();
    e->name = name + ".zeltner_e";
    e->set_math_type(NODE_MATH_MULTIPLY);
    e->set_value2(-0.5f);
    graph->connect(t2->output("Value"), e->input("Value1"));
    MathNode *g = graph->create_node<MathNode>();
    g->name = name + ".zeltner_g";
    g->set_math_type(NODE_MATH_EXPONENT);
    graph->connect(e->output("Value"), g->input("Value1"));
    MathNode *ez = graph->create_node<MathNode>();
    ez->name = name + ".zeltner";
    ez->set_math_type(NODE_MATH_MULTIPLY_ADD);
    ez->set_value2(inv_sqrt_two_pi / s);
    ez->set_value3(o);
    graph->connect(g->output("Value"), ez->input("Value1"));
    zeltner = ez->output("Value");
  }
  else {
    const auto scalar = [&](const char *suffix,
                            const NodeMathType type,
                            ShaderOutput *value1,
                            ShaderOutput *value2_link,
                            const float value2,
                            ShaderOutput *value3_link,
                            const float value3) {
      MathNode *node = graph->create_node<MathNode>();
      node->name = name + suffix;
      node->set_math_type(type);
      graph->connect(value1, node->input("Value1"));
      if (value2_link != nullptr) {
        graph->connect(value2_link, node->input("Value2"));
      }
      else {
        node->set_value2(value2);
      }
      if (value3_link != nullptr) {
        graph->connect(value3_link, node->input("Value3"));
      }
      else {
        node->set_value3(value3);
      }
      return node->output("Value");
    };
    ShaderOutput *y = lobe_roughness;
    ShaderOutput *y2 = scalar(".zeltner_y2", NODE_MATH_MULTIPLY, y, y, 0.0f, nullptr, 0.0f);
    /* s(y) = y (0.0206607 + 1.58491 y) / (0.0379424 + y (1.32227 + y)) */
    ShaderOutput *s_n1 = scalar(
        ".zeltner_s_n1", NODE_MATH_MULTIPLY_ADD, y, nullptr, 1.58491f, nullptr, 0.0206607f);
    ShaderOutput *s_n = scalar(".zeltner_s_n", NODE_MATH_MULTIPLY, s_n1, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *s_d1 = scalar(
        ".zeltner_s_d1", NODE_MATH_ADD, y, nullptr, 1.32227f, nullptr, 0.0f);
    ShaderOutput *s_d = scalar(
        ".zeltner_s_d", NODE_MATH_MULTIPLY_ADD, s_d1, y, 0.0f, nullptr, 0.0379424f);
    ShaderOutput *s = scalar(".zeltner_s", NODE_MATH_DIVIDE, s_n, s_d, 0.0f, nullptr, 0.0f);
    /* m(y) = y (-0.193854 + y (-1.14885 + y (1.7932 - 0.95943 y^2))) / (0.046391 + y) */
    ShaderOutput *m_n1 = scalar(
        ".zeltner_m_n1", NODE_MATH_MULTIPLY_ADD, y2, nullptr, -0.95943f, nullptr, 1.7932f);
    ShaderOutput *m_n2 = scalar(
        ".zeltner_m_n2", NODE_MATH_MULTIPLY_ADD, m_n1, y, 0.0f, nullptr, -1.14885f);
    ShaderOutput *m_n3 = scalar(
        ".zeltner_m_n3", NODE_MATH_MULTIPLY_ADD, m_n2, y, 0.0f, nullptr, -0.193854f);
    ShaderOutput *m_n = scalar(".zeltner_m_n", NODE_MATH_MULTIPLY, m_n3, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *m_d = scalar(
        ".zeltner_m_d", NODE_MATH_ADD, y, nullptr, 0.046391f, nullptr, 0.0f);
    ShaderOutput *m = scalar(".zeltner_m", NODE_MATH_DIVIDE, m_n, m_d, 0.0f, nullptr, 0.0f);
    /* o(y) = y (0.000654023 + (-0.0207818 + 0.119681 y) y) / (1.26264 + y (-1.92021 + y)) */
    ShaderOutput *o_n1 = scalar(
        ".zeltner_o_n1", NODE_MATH_MULTIPLY_ADD, y, nullptr, 0.119681f, nullptr, -0.0207818f);
    ShaderOutput *o_n2 = scalar(
        ".zeltner_o_n2", NODE_MATH_MULTIPLY_ADD, o_n1, y, 0.0f, nullptr, 0.000654023f);
    ShaderOutput *o_n = scalar(".zeltner_o_n", NODE_MATH_MULTIPLY, o_n2, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *o_d1 = scalar(
        ".zeltner_o_d1", NODE_MATH_ADD, y, nullptr, -1.92021f, nullptr, 0.0f);
    ShaderOutput *o_d = scalar(
        ".zeltner_o_d", NODE_MATH_MULTIPLY_ADD, o_d1, y, 0.0f, nullptr, 1.26264f);
    ShaderOutput *o = scalar(".zeltner_o", NODE_MATH_DIVIDE, o_n, o_d, 0.0f, nullptr, 0.0f);
    /* E_Z = exp(-0.5 ((x - m)/s)^2) / (s sqrt(2 pi)) + o */
    ShaderOutput *xm = scalar(
        ".zeltner_xm", NODE_MATH_SUBTRACT, x->output("Value"), m, 0.0f, nullptr, 0.0f);
    ShaderOutput *t = scalar(".zeltner_t", NODE_MATH_DIVIDE, xm, s, 0.0f, nullptr, 0.0f);
    ShaderOutput *t2 = scalar(".zeltner_t2", NODE_MATH_MULTIPLY, t, t, 0.0f, nullptr, 0.0f);
    ShaderOutput *e = scalar(".zeltner_e", NODE_MATH_MULTIPLY, t2, nullptr, -0.5f, nullptr, 0.0f);
    MathNode *g_node = graph->create_node<MathNode>();
    g_node->name = name + ".zeltner_g";
    g_node->set_math_type(NODE_MATH_EXPONENT);
    graph->connect(e, g_node->input("Value1"));
    ShaderOutput *gs = scalar(
        ".zeltner_gs", NODE_MATH_DIVIDE, g_node->output("Value"), s, 0.0f, nullptr, 0.0f);
    zeltner = scalar(".zeltner", NODE_MATH_MULTIPLY_ADD, gs, nullptr, inv_sqrt_two_pi, o, 0.0f);
  }

  MathNode *albedo_max = graph->create_node<MathNode>();
  albedo_max->name = name + ".albedo_max";
  albedo_max->set_math_type(NODE_MATH_MAXIMUM);
  albedo_max->set_use_clamp(true);
  graph->connect(albedo->output("Value"), albedo_max->input("Value1"));
  graph->connect(zeltner, albedo_max->input("Value2"));

  MathNode *fac = graph->create_node<MathNode>();
  fac->name = name + ".fac";
  fac->set_math_type(NODE_MATH_MULTIPLY);
  fac->set_use_clamp(true);
  graph->connect(albedo_max->output("Value"), fac->input("Value1"));
  if (weight != nullptr) {
    graph->connect(weight, fac->input("Value2"));
  }
  else {
    fac->set_value2(literal_weight);
  }
  graph->connect(fac->output("Value"), fac_target);
}

/* graph.cpp's validate() chain branch for ND_standard_surface_surfaceshader
 * (shared cross-node admission passes still run before this hook). */
bool validate_surface_standard(const Node &node, const ValidateContext &ctx)
{

  if (node.nodedef == standard_surface_id) {
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        node.outputs.size() != 1 || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    const auto coat_affect_color = node.inputs.find("coat_affect_color");
    const float *metalness_value = ctx.find(node.inputs, "metalness");
    const float *subsurface_value = ctx.find(node.inputs, "subsurface");
    if (node.links.contains("coat_affect_color") ||
        (coat_affect_color != node.inputs.end() && coat_affect_color->second != 0.0f &&
         (node.links.contains("coat") || node.links.contains("metalness") ||
          node.links.contains("subsurface") ||
          (metalness_value != nullptr && *metalness_value != 0.0f) ||
          (subsurface_value != nullptr && *subsurface_value != 0.0f) ||
          1.0f + std::clamp(
                     ctx.find(node.inputs, "coat") ? *ctx.find(node.inputs, "coat") : 0.0f, 0.0f, 1.0f) *
                      coat_affect_color->second <=
              0.0f)))
    {
      return false;
    }
    if (const auto depth = node.inputs.find("transmission_depth"); depth != node.inputs.end()) {
      const bool positive = depth->second > 0.0f;
      const int *thin_walled_value = ctx.find(node.int_inputs, "thin_walled");
      const float *transmission_value = ctx.find(node.inputs, "transmission");
      if (depth->second < 0.0f || node.links.contains("transmission_depth") ||
          (positive &&
           (ctx.source_graph->has_volume ||
            ctx.surface_shader_consumer(node.name) ||
            unconsumed_surface_shader_output_count(*ctx.source_graph) != 1 ||
            thin_walled_value != nullptr && *thin_walled_value != 0 ||
            !(node.links.contains("transmission") ||
              transmission_value != nullptr && *transmission_value > 0.0f))))
      {
        return false;
      }
      const float3 *transmission_color_value = ctx.find(node.color3_inputs,
                                                        "transmission_color");
      if (positive && transmission_color_value != nullptr) {
        const float3 color = *transmission_color_value;
        if (color.x < 0.0f || color.y < 0.0f || color.z < 0.0f || color.x > 1.0f ||
            color.y > 1.0f || color.z > 1.0f)
        {
          return false;
        }
      }
    }
    bool has_supported_input = false;
    for (const auto &[name, value] : node.inputs) {
      if (!is_supported_standard_surface_float_input(name) || !std::isfinite(value)) {
        return false;
      }
      has_supported_input = true;
    }
    for (const auto &[name, value] : node.color3_inputs) {
      if (!is_supported_standard_surface_color_input(name) || !std::isfinite(value.x) ||
          !std::isfinite(value.y) || !std::isfinite(value.z))
      {
        return false;
      }
      has_supported_input = true;
    }
    for (const auto &[name, value] : node.vector3_inputs) {
      if (!is_supported_standard_surface_vector_input(name) || !std::isfinite(value.x) ||
          !std::isfinite(value.y) || !std::isfinite(value.z))
      {
        return false;
      }
      has_supported_input = true;
    }
    for (const auto &[name, value] : node.int_inputs) {
      if (!is_supported_standard_surface_bool_input(name) || (value != 0 && value != 1)) {
        return false;
      }
      has_supported_input = true;
    }
    for (const auto &[name, link] : node.links) {
      if (is_supported_standard_surface_float_input(name)) {
        if (link.type != Type::Float || node.inputs.contains(name))
          return false;
      }
      else if (is_supported_standard_surface_color_input(name)) {
        if (link.type != Type::Color3 || node.color3_inputs.contains(name))
          return false;
      }
      else if (is_supported_standard_surface_vector_input(name)) {
        if (link.type != Type::Vector3 || node.vector3_inputs.contains(name))
          return false;
      }
      else {
        return false;
      }
      if (!ctx.valid_link(link, link.type)) {
        return false;
      }
      has_supported_input = true;
    }
    if (!has_supported_input) {
      return false;
    }
    return true;
  }

  /* The god chain's trailing unsupported-node rejection (a flavor matching
   * no branch above fell through every chain branch before the move). */
  return false;
}

/* graph.cpp's creation-pass seg2 arm, with the segment's shared
 * name/registration tail. The Principled base is also recorded in the
 * cross-pass standard_surface_bases map the connect hook reads. */
bool lower_create_surface_standard(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;

  if (node.nodedef == standard_surface_id) {
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    /* Standard Surface keeps diffuse/metal base separate from dielectric specular and SSS.
     */
    principled->set_use_independent_subsurface_color(true);
    principled->set_subsurface_color(one_float3());
    /* MaterialX Standard Surface's specular_roughness default differs from Principled. */
    principled->set_roughness(0.2f);
    principled->set_subsurface_scale(1.0f);
    principled->set_subsurface_radius(one_float3());
    principled->set_thin_film_ior(1.5f);
    if (const auto input = node.color3_inputs.find("base_color");
        input != node.color3_inputs.end())
    {
      principled->set_base_color(input->second);
    }
    if (const auto input = node.inputs.find("base"); input != node.inputs.end()) {
      principled->set_base_weight(input->second);
    }
    if (const auto input = node.inputs.find("metalness"); input != node.inputs.end()) {
      principled->set_metallic(input->second);
    }
    if (const auto input = node.inputs.find("diffuse_roughness"); input != node.inputs.end())
    {
      /* Documented APPROXIMATION:
       * Standard Surface's diffuse lobe is the UNcompensated oren_nayar_diffuse_bsdf
       * (libraries/bxdf/standard_surface.mtlx, energy_compensation false), while
       * Principled Diffuse Roughness > 0 uses Cycles' compensated Oren-Nayar
       * closure. Same gap and same measured energy envelope as
       * ND_oren_nayar_diffuse_bsdf with energy_compensation=false (see the
       * validate() comment there): directional albedo ratio [0.981, 1.595] for
       * roughness 0-1, below 2 beyond. Identical (Lambert) at 0. */
      principled->set_diffuse_roughness(input->second);
    }
    if (const auto input = node.inputs.find("specular"); input != node.inputs.end()) {
      /* Standard Surface weight 1 preserves dielectric F0 at Principled level 0.5.
       * This is a normal-incidence mapping, not exact full-lobe weight equivalence. */
      principled->set_specular_ior_level(input->second * 0.5f);
    }
    if (const auto input = node.color3_inputs.find("specular_color");
        input != node.color3_inputs.end())
    {
      principled->set_specular_tint(input->second);
    }
    if (const auto input = node.inputs.find("specular_roughness");
        input != node.inputs.end())
    {
      principled->set_roughness(input->second);
    }
    if (const auto input = node.inputs.find("specular_IOR"); input != node.inputs.end()) {
      principled->set_ior(input->second);
    }
    if (const auto input = node.inputs.find("specular_anisotropy");
        input != node.inputs.end())
    {
      principled->set_anisotropic(input->second);
    }
    if (const auto input = node.inputs.find("specular_rotation"); input != node.inputs.end())
    {
      principled->set_anisotropic_rotation(input->second);
    }
    if (const auto input = node.inputs.find("subsurface"); input != node.inputs.end()) {
      principled->set_subsurface_weight(input->second);
    }
    if (const auto input = node.color3_inputs.find("subsurface_color");
        input != node.color3_inputs.end())
    {
      principled->set_subsurface_color(input->second);
    }
    if (const auto input = node.color3_inputs.find("subsurface_radius");
        input != node.color3_inputs.end())
    {
      principled->set_subsurface_radius(input->second);
    }
    if (const auto input = node.inputs.find("subsurface_scale"); input != node.inputs.end())
    {
      principled->set_subsurface_scale(input->second);
    }
    if (const auto input = node.inputs.find("subsurface_anisotropy");
        input != node.inputs.end())
    {
      principled->set_subsurface_anisotropy(input->second);
    }
    if (const auto input = node.inputs.find("thin_film_thickness");
        input != node.inputs.end())
    {
      principled->set_thin_film_thickness(input->second);
    }
    if (const auto input = node.inputs.find("thin_film_IOR"); input != node.inputs.end()) {
      principled->set_thin_film_ior(input->second);
    }
    if (const auto input = node.inputs.find("emission"); input != node.inputs.end()) {
      principled->set_emission_strength(input->second);
    }
    if (const auto input = node.color3_inputs.find("emission_color");
        input != node.color3_inputs.end())
    {
      principled->set_emission_color(input->second);
    }
    if (const auto input = node.color3_inputs.find("opacity");
        input != node.color3_inputs.end())
    {
      principled->set_alpha(luminance(input->second));
    }
    if (const auto input = node.int_inputs.find("thin_walled");
        input != node.int_inputs.end())
    {
      principled->set_thin_wall(input->second != 0);
    }
    if (const auto input = node.vector3_inputs.find("normal");
        input != node.vector3_inputs.end())
    {
      principled->set_normal(input->second);
    }
    if (const auto input = node.vector3_inputs.find("tangent");
        input != node.vector3_inputs.end())
    {
      principled->set_tangent(input->second);
    }

    ShaderOutput *closure = principled->output("BSDF");
    string base_name = node.name + ".standard_surface_base";
    for (size_t suffix = 1; ctx.nodes_by_name.contains(base_name) ||
                            std::any_of(graph->nodes.begin(),
                                        graph->nodes.end(),
                                        [&](const ShaderNode *existing) {
                                          return existing != principled &&
                                                 existing->name == base_name;
                                        });
         ++suffix)
    {
      base_name = node.name + ".standard_surface_base." + std::to_string(suffix);
    }
    principled->name = base_name;
    ctx.standard_surface_bases->emplace(node.name, principled);

    if (has_standard_surface_sheen(node)) {
      SheenBsdfNode *sheen = graph->create_node<SheenBsdfNode>();
      sheen->name = node.name + ".standard_surface_sheen";
      /* standard_surface.mtlx's sheen_bsdf leaf sets no mode, i.e. MaterialX's default
       * "conty_kulla": lower it as ND_sheen_bsdf does, to Cycles microfiber with the
       * energy-matched roughness of core_sheen_conty_kulla_microfiber_roughness() (linked
       * roughness: connect_sheen_conty_kulla_roughness in the connect phase). Passing
       * sheen_roughness through unchanged reflected far less energy than the reference
       * (microfiber at r = 0.3 vs Conty-Kulla at r = 0.3). Same APPROXIMATION as
       * ND_sheen_bsdf: energy, not lobe shape. */
      sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
      sheen->set_color(one_float3());
      sheen->set_roughness(core_sheen_conty_kulla_microfiber_roughness(0.3f));
      if (const auto input = node.color3_inputs.find("sheen_color");
          input != node.color3_inputs.end())
      {
        sheen->set_color(input->second);
      }
      if (const auto input = node.inputs.find("sheen_roughness"); input != node.inputs.end())
      {
        sheen->set_roughness(core_sheen_conty_kulla_microfiber_roughness(input->second));
      }
      if (const auto input = node.vector3_inputs.find("normal");
          input != node.vector3_inputs.end())
      {
        sheen->set_normal(input->second);
      }
      AddClosureNode *sum = graph->create_node<AddClosureNode>();
      sum->name = node.name + ".standard_surface_sheen_sum";
      ctx.lowered_nodes.emplace(sheen->name, sheen);
      ctx.lowered_nodes.emplace(sum->name, sum);
      closure = sum->output("Closure");
    }

    if (has_standard_surface_transmission(node)) {
      MaterialXGlassBsdfNode *transmission = graph->create_node<MaterialXGlassBsdfNode>();
      transmission->name = node.name + ".standard_surface_transmission";
      transmission->set_color(one_float3());
      transmission->set_roughness(0.2f);
      transmission->set_thin_film_ior(1.5f);
      const float *transmission_depth_value = ctx.find(node.inputs, "transmission_depth");
      if (const auto input = node.color3_inputs.find("transmission_color");
          input != node.color3_inputs.end() &&
          !(transmission_depth_value != nullptr && *transmission_depth_value > 0.0f))
      {
        transmission->set_color(input->second);
      }
      if (const auto input = node.inputs.find("specular_roughness");
          input != node.inputs.end())
      {
        transmission->set_roughness(input->second);
      }
      if (const auto input = node.inputs.find("specular_IOR"); input != node.inputs.end()) {
        transmission->set_IOR(input->second);
      }
      if (const auto input = node.inputs.find("thin_film_thickness");
          input != node.inputs.end())
      {
        transmission->set_thin_film_thickness(input->second);
      }
      if (const auto input = node.inputs.find("thin_film_IOR"); input != node.inputs.end()) {
        transmission->set_thin_film_ior(input->second);
      }
      if (const auto input = node.vector3_inputs.find("normal");
          input != node.vector3_inputs.end())
      {
        transmission->set_normal(input->second);
      }
      MixClosureNode *mix = graph->create_node<MixClosureNode>();
      mix->name = node.name + ".standard_surface_transmission_mix";
      mix->set_fac(0.0f);
      if (const auto input = node.inputs.find("transmission"); input != node.inputs.end()) {
        mix->set_fac(input->second);
      }
      ctx.lowered_nodes.emplace(transmission->name, transmission);
      ctx.lowered_nodes.emplace(mix->name, mix);
      closure = mix->output("Closure");
    }

    if (has_standard_surface_coat(node)) {
      /* Reference (libraries/bxdf/standard_surface.mtlx): coat_layer =
       * layer(top = dielectric_bsdf(weight = coat, tint = 1, ior = coat_IOR,
       * roughness = coat_roughness, normal = coat_normal, scatter_mode R),
       * base = everything below * mix(1, coat_color, coat)). The coat is an
       * untinted, Fresnel-weighted dielectric that attenuates the layers under it.
       *
       * Principled's native coat is that same structure (kernel/svm/closure.h:
       * GGX dielectric coat with Coat IOR Fresnel; lower layers attenuated by
       * the coat albedo via closure_layering_weight(); Coat Tint absorbs the
       * lower layers and the emission). The previous lowering added a
       * Fresnel-free GlossyBsdf (albedo ~1, wrongly tinted by coat_color) on
       * top of the unattenuated base with an AddClosure and ignored coat_IOR,
       * which created energy (white-furnace violation, vlm-review-20261124).
       *
       * Documented APPROXIMATIONS:
       * - Coat Tint is Beer-Lambert normalized to normal incidence
       *   (tint^(1/cos_t), mixed by Coat Weight) rather than the reference's
       *   view-independent mix(1, coat_color, coat); equal at normal incidence.
       * - The separate sheen lobe (AddClosure) and transmission lobe
       *   (MixClosure) below are composed outside Principled, so they are not
       *   under the coat layer: the coat covers the Principled base only. The
       *   sheen lobe also still adds to an unattenuated base (separate issue).
       * - Emission is attenuated by the coat albedo and Coat Tint, not by the
       *   reference's coat_color * (1 - F0) generalized-Schlick EDF blend.
       * - The kernel clamps Coat IOR to >= 1. */
      principled->set_coat_roughness(0.1f);
      if (const auto input = node.inputs.find("coat"); input != node.inputs.end()) {
        principled->set_coat_weight(input->second);
      }
      if (const auto input = node.color3_inputs.find("coat_color");
          input != node.color3_inputs.end())
      {
        principled->set_coat_tint(input->second);
      }
      if (const auto input = node.inputs.find("coat_roughness"); input != node.inputs.end())
      {
        principled->set_coat_roughness(input->second);
      }
      if (const auto input = node.inputs.find("coat_IOR"); input != node.inputs.end()) {
        principled->set_coat_ior(input->second);
      }
      /* coat_normal: an unauthored or unlinked Coat Normal is the shading
       * normal (ShaderGraph::default_inputs), matching the reference default
       * (Nworld) -- the coat no longer follows a linked base `normal`. A literal
       * is seeded through a constant node in the connect phase. */
    }

    if (closure == principled->output("BSDF")) {
      lowered = principled;
    }
    else {
      lowered = static_cast<ShaderNode *>(closure->parent);
    }
  }
  /* Fail-closed replacement for the segment's unguarded tail dereference:
   * every validate-admitted flavor of this id has a creation arm above, so
   * this path is unreachable (P8b class). */
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no surface-model creation lowering");
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* graph.cpp's connection-pass branch, including the surface-terminal wiring. */
bool lower_connect_surface_standard(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (node.nodedef == standard_surface_id) {
    /* The Principled base recorded by the create hook in the cross-pass map
     * (checked read: a miss fails the lowering instead of throwing). */
    PrincipledBsdfNode *const *base_entry = ctx.find(*ctx.standard_surface_bases, node.name);
    if (base_entry == nullptr) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing lowered standard_surface base");
    }
    ShaderNode *surface_node = *base_entry;
    const auto connect_if_linked = [&](const char *input, const char *socket) {
      if (const auto link = node.links.find(input); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       surface_node->input(socket));
      }
    };
    const float coat_affect_color = ctx.find(node.inputs, "coat_affect_color") ? *ctx.find(node.inputs, "coat_affect_color") : 0.0f;
    const float coat = ctx.find(node.inputs, "coat") ? *ctx.find(node.inputs, "coat") : 0.0f;
    if (coat_affect_color != 0.0f) {
      /* standard_surface.mtlx darkens the diffuse base with
       * pow(max(base_color, 0), 1 + clamp(coat, 0, 1) * coat_affect_color). */
      VectorMathNode *maximum = graph->create_node<VectorMathNode>();
      maximum->name = node.name + ".coat_affect_color.maximum";
      maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
      maximum->set_vector1(
          ctx.find(node.color3_inputs, "base_color") ? *ctx.find(node.color3_inputs, "base_color") : static_cast<PrincipledBsdfNode *>(surface_node)->get_base_color());
      maximum->set_vector2(zero_float3());
      if (const auto link = node.links.find("base_color"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       maximum->input("Vector1"));
      }
      VectorMathNode *power = graph->create_node<VectorMathNode>();
      power->name = node.name + ".coat_affect_color.power";
      power->set_math_type(NODE_VECTOR_MATH_POWER);
      power->set_vector2(make_float3(1.0f + std::clamp(coat, 0.0f, 1.0f) * coat_affect_color));
      graph->connect(maximum->output("Vector"), power->input("Vector1"));
      graph->connect(power->output("Vector"), surface_node->input("Base Color"));
    }
    else {
      connect_if_linked("base_color", "Base Color");
    }
    connect_if_linked("metalness", "Metallic");
    connect_if_linked("diffuse_roughness", "Diffuse Roughness");
    connect_if_linked("specular_color", "Specular Tint");
    connect_if_linked("specular_anisotropy", "Anisotropic");
    connect_if_linked("specular_rotation", "Anisotropic Rotation");
    connect_if_linked("subsurface", "Subsurface Weight");
    connect_if_linked("subsurface_color", "Subsurface Color");
    connect_if_linked("subsurface_radius", "Subsurface Radius");
    connect_if_linked("subsurface_scale", "Subsurface Scale");
    connect_if_linked("subsurface_anisotropy", "Subsurface Anisotropy");
    connect_if_linked("emission", "Emission Strength");
    connect_if_linked("emission_color", "Emission Color");
    connect_if_linked("normal", "Normal");
    connect_if_linked("tangent", "Tangent");
    connect_if_linked("base", "Base Weight");
    if (const auto specular = node.links.find("specular"); specular != node.links.end()) {
      MathNode *scale = graph->create_node<MathNode>();
      scale->name = node.name + ".specular_scale";
      scale->set_math_type(NODE_MATH_MULTIPLY);
      scale->set_value2(0.5f);
      graph->connect(ctx.resolve_output(specular->second),
                     scale->input("Value1"));
      graph->connect(scale->output("Value"), surface_node->input("Specular IOR Level"));
    }
    if (const auto opacity = node.links.find("opacity"); opacity != node.links.end()) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".opacity_luminance.separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineXYZNode *rgb = graph->create_node<CombineXYZNode>();
      rgb->name = node.name + ".opacity_luminance.rgb";
      CombineXYZNode *coefficients = graph->create_node<CombineXYZNode>();
      coefficients->name = node.name + ".opacity_luminance.coefficients";
      coefficients->set_x(0.2126f);
      coefficients->set_y(0.7152f);
      coefficients->set_z(0.0722f);
      VectorMathNode *dot = graph->create_node<VectorMathNode>();
      dot->name = node.name + ".opacity_luminance";
      dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      graph->connect(ctx.resolve_output(opacity->second),
                     separate->input("Color"));
      graph->connect(separate->output("Red"), rgb->input("X"));
      graph->connect(separate->output("Green"), rgb->input("Y"));
      graph->connect(separate->output("Blue"), rgb->input("Z"));
      graph->connect(rgb->output("Vector"), dot->input("Vector1"));
      graph->connect(coefficients->output("Vector"), dot->input("Vector2"));
      graph->connect(dot->output("Value"), surface_node->input("Alpha"));
    }

    /* Leaf lobe weights multiply color. SurfaceMixWeight is reserved for the incoming
     * closure weight assembled by transform_multi_closure(), which adds to stored values. */
    const auto connect_weighted_lobe_color =
        [&](BsdfNode *leaf, const char *weight_name, const char *color_name) {
          const float *weight_value = ctx.find(node.inputs, weight_name);
          const float weight = weight_value != nullptr ? *weight_value : 0.0f;
          const auto weight_link = node.links.find(weight_name);
          const auto color_link = node.links.find(color_name);
          if (weight_link == node.links.end() && color_link == node.links.end()) {
            leaf->set_color(leaf->get_color() * weight);
            return;
          }
          VectorMathNode *scale = graph->create_node<VectorMathNode>();
          scale->name = node.name + "." + weight_name + "_weighted_color";
          scale->set_math_type(NODE_VECTOR_MATH_SCALE);
          scale->set_vector1(leaf->get_color());
          scale->set_scale(weight);
          if (color_link != node.links.end()) {
            graph->connect(ctx.resolve_output(color_link->second),
                           scale->input("Vector1"));
          }
          if (weight_link != node.links.end()) {
            graph->connect(ctx.resolve_output(weight_link->second),
                           scale->input("Scale"));
          }
          graph->connect(scale->output("Vector"), leaf->input("Color"));
        };

    ShaderOutput *closure = surface_node->output("BSDF");
    if (has_standard_surface_sheen(node)) {
      ShaderNode *sheen = ctx.require_lowered(node.name + ".standard_surface_sheen", node);
    if (sheen == nullptr) {
      return false;
    }
      ShaderNode *sum = ctx.require_lowered(node.name + ".standard_surface_sheen_sum", node);
    if (sum == nullptr) {
      return false;
    }
      connect_weighted_lobe_color(static_cast<BsdfNode *>(sheen), "sheen", "sheen_color");
      if (const auto link = node.links.find("sheen_roughness"); link != node.links.end()) {
        core_connect_sheen_conty_kulla_roughness(
            graph,
            node.name + ".standard_surface_sheen",
            ctx.resolve_output(link->second),
            sheen->input("Roughness"));
      }
      if (const auto link = node.links.find("normal"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       sheen->input("Normal"));
      }
      /* MaterialX-reference LAYERING (sheen-layering review, 2026-11-25): the base
       * is attenuated by 1 - sheen * dirAlbedo(NdotV, sheen_roughness) before the lobe
       * is added; see connect_standard_surface_sheen_layer_attenuation(). Inactive at a
       * literal sheen weight <= 0 (the NodeDef default is 0), where the lobe color is
       * black too and the lowering stays exactly as before. */
      const auto weight_link = node.links.find("sheen");
      const float literal_weight = ctx.find(node.inputs, "sheen") ? *ctx.find(node.inputs, "sheen") : 0.0f;
      if (weight_link != node.links.end() || literal_weight > 0.0f) {
        MixClosureNode *layer = graph->create_node<MixClosureNode>();
        layer->name = node.name + ".standard_surface_sheen_layer";
        const auto normal_link = node.links.find("normal");
        const auto roughness_link = node.links.find("sheen_roughness");
        const float literal_roughness = ctx.find(node.inputs, "sheen_roughness") ? *ctx.find(node.inputs, "sheen_roughness") : 0.3f;
        /* The energy guard evaluates the lobe's own albedo at the roughness the lobe
         * actually renders with: the remap chain's output when linked (wired onto the
         * lobe's Roughness input by connect_sheen_conty_kulla_roughness above), else
         * the same literal remap the create phase folded. */
        connect_standard_surface_sheen_layer_attenuation(
            graph,
            node.name + ".standard_surface_sheen_layer",
            normal_link != node.links.end() ?
                ctx.resolve_output(normal_link->second) :
                nullptr,
            roughness_link != node.links.end() ?
                ctx.resolve_output(roughness_link->second) :
                nullptr,
            literal_roughness,
            roughness_link != node.links.end() ? sheen->input("Roughness")->link : nullptr,
            core_sheen_conty_kulla_microfiber_roughness(literal_roughness),
            weight_link != node.links.end() ?
                ctx.resolve_output(weight_link->second) :
                nullptr,
            literal_weight,
            layer->input("Fac"));
        graph->connect(closure, layer->input("Closure1"));
        closure = layer->output("Closure");
      }
      graph->connect(closure, sum->input("Closure1"));
      graph->connect(sheen->output("BSDF"), sum->input("Closure2"));
      closure = sum->output("Closure");
    }

    if (const auto specular_roughness = node.links.find("specular_roughness");
        specular_roughness != node.links.end())
    {
      graph->connect(ctx.resolve_output(specular_roughness->second),
                     surface_node->input("Roughness"));
    }
    if (const auto specular_IOR = node.links.find("specular_IOR");
        specular_IOR != node.links.end())
    {
      graph->connect(ctx.resolve_output(specular_IOR->second),
                     surface_node->input("IOR"));
    }
    if (const auto thin_film_thickness = node.links.find("thin_film_thickness");
        thin_film_thickness != node.links.end())
    {
      graph->connect(ctx.resolve_output(thin_film_thickness->second),
                     surface_node->input("Thin Film Thickness"));
    }
    if (const auto thin_film_IOR = node.links.find("thin_film_IOR");
        thin_film_IOR != node.links.end())
    {
      graph->connect(ctx.resolve_output(thin_film_IOR->second),
                     surface_node->input("Thin Film IOR"));
    }
    if (has_standard_surface_transmission(node)) {
      ShaderNode *transmission = ctx.require_lowered(node.name + ".standard_surface_transmission", node);
    if (transmission == nullptr) {
      return false;
    }
      ShaderNode *mix = ctx.require_lowered(node.name + ".standard_surface_transmission_mix", node);
    if (mix == nullptr) {
      return false;
    }
      const float *transmission_depth_value = ctx.find(node.inputs, "transmission_depth");
      if (const auto link = node.links.find("transmission_color");
          link != node.links.end() &&
          !(transmission_depth_value != nullptr && *transmission_depth_value > 0.0f))
      {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("Color"));
      }
      if (const auto link = node.links.find("specular_roughness"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("Roughness"));
      }
      if (const auto link = node.links.find("specular_IOR"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("IOR"));
      }
      if (const auto link = node.links.find("thin_film_thickness"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("Thin Film Thickness"));
      }
      if (const auto link = node.links.find("thin_film_IOR"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("Thin Film IOR"));
      }
      if (const auto link = node.links.find("normal"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       transmission->input("Normal"));
      }
      if (const auto link = node.links.find("transmission"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       mix->input("Fac"));
      }
      graph->connect(closure, mix->input("Closure1"));
      graph->connect(transmission->output("BSDF"), mix->input("Closure2"));
      closure = mix->output("Closure");
    }

    if (has_standard_surface_coat(node)) {
      /* Principled native coat; see the node-creation block. */
      connect_if_linked("coat", "Coat Weight");
      connect_if_linked("coat_color", "Coat Tint");
      connect_if_linked("coat_roughness", "Coat Roughness");
      connect_if_linked("coat_IOR", "Coat IOR");
      connect_if_linked("coat_normal", "Coat Normal");
      if (const auto literal = node.vector3_inputs.find("coat_normal");
          literal != node.vector3_inputs.end() && !node.links.contains("coat_normal"))
      {
        /* An unlinked LINK_NORMAL socket is replaced by the shading normal, so seed
         * the literal through a constant vector node, as gltf_pbr clearcoat_normal. */
        VectorMathNode *constant = graph->create_node<VectorMathNode>();
        constant->name = node.name + ".coat_normal";
        constant->set_math_type(NODE_VECTOR_MATH_ADD);
        constant->set_vector1(literal->second);
        constant->set_vector2(zero_float3());
        graph->connect(constant->output("Vector"), surface_node->input("Coat Normal"));
      }
    }
    if (!ctx.surface_shader_consumer(node.name)) {
      graph->connect(closure, graph->output()->input("Surface"));
    }
    const float *terminal_transmission_depth = ctx.find(node.inputs, "transmission_depth");
    if (terminal_transmission_depth != nullptr && *terminal_transmission_depth > 0.0f) {
      const float depth = *terminal_transmission_depth;
      constexpr float min_color = 1.0e-6f;
      VolumeCoefficientsNode *volume = graph->create_node<VolumeCoefficientsNode>();
      volume->name = node.name + ".beer_volume";
      if (const auto link = node.links.find("transmission_color"); link != node.links.end()) {
        VectorMathNode *minimum = graph->create_node<VectorMathNode>();
        minimum->name = node.name + ".beer_color_minimum";
        minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
        minimum->set_vector2(one_float3());
        graph->connect(ctx.resolve_output(link->second),
                       minimum->input("Vector1"));
        VectorMathNode *maximum = graph->create_node<VectorMathNode>();
        maximum->name = node.name + ".beer_color_maximum";
        maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
        maximum->set_vector2(make_float3(min_color));
        graph->connect(minimum->output("Vector"), maximum->input("Vector1"));
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        separate->name = node.name + ".beer_color_separate";
        graph->connect(maximum->output("Vector"), separate->input("Vector"));
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->name = node.name + ".beer_color_log";
        for (const char *channel : {"X", "Y", "Z"}) {
          MathNode *logarithm = graph->create_node<MathNode>();
          logarithm->name = node.name + ".beer_log_" + channel;
          logarithm->set_math_type(NODE_MATH_LOGARITHM);
          logarithm->set_value2(M_E);
          graph->connect(separate->output(channel), logarithm->input("Value1"));
          graph->connect(logarithm->output("Value"), combine->input(channel));
        }
        VectorMathNode *scale = graph->create_node<VectorMathNode>();
        scale->name = node.name + ".beer_absorption";
        scale->set_math_type(NODE_VECTOR_MATH_SCALE);
        scale->set_scale(-1.0f / depth);
        graph->connect(combine->output("Vector"), scale->input("Vector1"));
        graph->connect(scale->output("Vector"), volume->input("Absorption Coefficients"));
      }
      else {
        const float3 color = ctx.find(node.color3_inputs, "transmission_color") ? *ctx.find(node.color3_inputs, "transmission_color") : one_float3();
        volume->set_absorption_coeffs(
            make_float3(-std::log(std::max(color.x, min_color)) / depth,
                        -std::log(std::max(color.y, min_color)) / depth,
                        -std::log(std::max(color.z, min_color)) / depth));
      }
      graph->connect(volume->output("Volume"), graph->output()->input("Volume"));
    }
    return true;
  }
  /* A flavor matching no connect branch in the god chain stays a no-op. */
  return true;
}

}  // namespace

void register_surface_standard_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers;
  handlers.validate = validate_surface_standard;
  handlers.lower_create = lower_create_surface_standard;
  handlers.lower_connect = lower_connect_surface_standard;
  registry.add(standard_surface_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
