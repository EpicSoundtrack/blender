/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <limits>
#include <string>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX hex-tiled texture samplers (the plain image/tiledimage siblings
 * lower in lower_textures.cpp): ND_hextiledimage_color3/_color4 and
 * ND_hextilednormalmap_vector3, math-node expansions of MaterialX 1.39
 * genglsl mx_hextiledimage.glsl / mx_hextilednormalmap.glsl + lib/mx_hextile.glsl
 * (Mikkelsen, "Practical Real-Time Hex-Tiling", JCGT 2022). */
constexpr const char *hextiledimage_color3_id = "ND_hextiledimage_color3";
constexpr const char *hextiledimage_color4_id = "ND_hextiledimage_color4";
constexpr const char *hextilednormalmap_vector3_id = "ND_hextilednormalmap_vector3";

/* Checked map read for this file's pure helpers (nullptr when absent). */
template<class Map>
const typename Map::mapped_type *find_in(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* The hex-tiled lowering network, decomposed from graph.cpp's
 * add_hextiledimage_lowering_nodes() into per-stage members (the SPLIT-PLAN
 * section 9 decomposition: cell network, per-tile transform, per-lobe
 * sampling, weight blend, output mix). The math in build order:
 *   coord = texcoord * tiling; st = coord * 2*sqrt(3)
 *   skewed = (st.x - 0.57735027 st.y, 1.15470054 st.y); f = fract, base = floor
 *   z = 1 - f.x - f.y; s = step(0, -z); s2 = 2s - 1
 *   w = (-z s2, s - f.y s2, s - f.x s2); ids = base + (s,s), (s,1-s), (1-s,s)
 *   ctr = (id.x + 0.5 id.y, 0.8660254 id.y) / (2 sqrt 3)
 *   rand = mx_hextile_hash(id + 0.12345) (shadertoy 4djSRW, float32)
 *   rot = mix(rr.x, rr.y, rand.x * rotation) (rr in radians)
 *   scale = mix(1, mix(sr.x, sr.y, rand.y), scale); off = mix(or.x, or.y, rand * offset)
 *   uv_k = ((coord - ctr) * R(rot) / scale) + ctr + off      (row-vector * mat2)
 *   c_k = texture(uv_k); cw = mix(1, dot(c_k.rgb, luma), falloffcontrast)
 *   w = cw * w^7, normalized; falloff != 0.5: Schlick gain per weight, renormalized
 * Approximations (documented): textureGrad's rotated derivatives become
 * Cycles' plain filtered lookup (Cycles has no derivative-driven mip selection
 * on this path); the float32 hash matches GLSL's operation order but an FMA-
 * contracting GPU compiler can perturb it by float rounding; Cycles' divide
 * is IEEE (MATERIALX_DIVIDE) like GLSL. The texcoord socket is wired in the
 * connect pass (node.name + ".hextile.texcoord"). A control operand is a
 * literal or, when linked, the output of a pass-through socket node
 * "<node>.hextile.<name>" that the connect pass wires; literal operands keep
 * the folding exactly. ND_hextilednormalmap_vector3 shares the hex-cell
 * network (the normal tail in sample_normalmap() below). */
class HextileNetworkBuilder {
 public:
  HextileNetworkBuilder(const Node &node, const LowerContext &ctx)
      : node_(node), ctx_(ctx), graph_(ctx.graph), lowered_nodes_(ctx.lowered_nodes)
  {
  }

  /* nullptr only when a literal control key proven present by validate() is
   * missing after all (the checked replacement for the raw unchecked map
   * lookups of the original single function, which would have thrown); the
   * caller routes that through LowerContext::fail and lower_nodes() rolls the
   * created nodes back. */
  ShaderNode *build();

 private:
  struct Operand {
    ShaderOutput *socket;
    float value;
  };

  /* --- toolkit ------------------------------------------------------- */

  void named(ShaderNode *created)
  {
    created->name = node_.name + ".hex" + std::to_string(counter_++);
    lowered_nodes_.emplace(created->name, created);
  }
  ShaderOutput *math(const NodeMathType type,
                     ShaderOutput *a,
                     const float a_value,
                     ShaderOutput *b = nullptr,
                     const float b_value = 0.0f,
                     ShaderOutput *c = nullptr,
                     const float c_value = 0.0f)
  {
    MathNode *created = graph_->create_node<MathNode>();
    named(created);
    created->set_math_type(type);
    created->set_use_clamp(false);
    created->set_value1(a_value);
    created->set_value2(b_value);
    created->set_value3(c_value);
    if (a) {
      graph_->connect(a, created->input("Value1"));
    }
    if (b) {
      graph_->connect(b, created->input("Value2"));
    }
    if (c) {
      graph_->connect(c, created->input("Value3"));
    }
    return created->output("Value");
  }
  ShaderOutput *add(ShaderOutput *a, ShaderOutput *b)
  {
    return math(NODE_MATH_ADD, a, 0.0f, b, 0.0f);
  }
  ShaderOutput *addc(ShaderOutput *a, const float b)
  {
    return math(NODE_MATH_ADD, a, 0.0f, nullptr, b);
  }
  ShaderOutput *sub(ShaderOutput *a, ShaderOutput *b)
  {
    return math(NODE_MATH_SUBTRACT, a, 0.0f, b, 0.0f);
  }
  ShaderOutput *csub(const float a, ShaderOutput *b)
  {
    return math(NODE_MATH_SUBTRACT, nullptr, a, b, 0.0f);
  }
  ShaderOutput *mul(ShaderOutput *a, ShaderOutput *b)
  {
    return math(NODE_MATH_MULTIPLY, a, 0.0f, b, 0.0f);
  }
  ShaderOutput *mulc(ShaderOutput *a, const float b)
  {
    return math(NODE_MATH_MULTIPLY, a, 0.0f, nullptr, b);
  }
  ShaderOutput *div(ShaderOutput *a, ShaderOutput *b)
  {
    return math(NODE_MATH_MATERIALX_DIVIDE, a, 0.0f, b, 0.0f);
  }
  ShaderOutput *divc(ShaderOutput *a, const float b)
  {
    return math(NODE_MATH_MATERIALX_DIVIDE, a, 0.0f, nullptr, b);
  }
  ShaderOutput *fract(ShaderOutput *a)
  {
    return math(NODE_MATH_FRACTION, a, 0.0f);
  }
  VectorMathNode *vmath(const NodeVectorMathType type,
                        ShaderOutput *a,
                        ShaderOutput *b = nullptr,
                        const float3 b_value = zero_float3())
  {
    VectorMathNode *created = graph_->create_node<VectorMathNode>();
    named(created);
    created->set_math_type(type);
    created->set_vector2(b_value);
    if (a) {
      graph_->connect(a, created->input("Vector1"));
    }
    if (b) {
      graph_->connect(b, created->input("Vector2"));
    }
    return created;
  }
  ShaderOutput *vscale(ShaderOutput *v, ShaderOutput *s)
  {
    VectorMathNode *created = vmath(NODE_VECTOR_MATH_SCALE, v);
    graph_->connect(s, created->input("Scale"));
    return created->output("Vector");
  }

  /* --- control operands ---------------------------------------------- */

  Operand scalar_control(const char *name)
  {
    if (!node_.links.contains(name)) {
      const float *value = find_in(node_.inputs, name);
      if (value == nullptr) {
        failed_ = true;
        return {nullptr, 0.0f};
      }
      return {nullptr, *value};
    }
    MathNode *pass = graph_->create_node<MathNode>();
    pass->name = node_.name + ".hextile." + name;
    pass->set_math_type(NODE_MATH_ADD);
    pass->set_use_clamp(false);
    pass->set_value1(0.0f);
    pass->set_value2(0.0f);
    lowered_nodes_.emplace(pass->name, pass);
    return {pass->output("Value"), 0.0f};
  }
  void vector2_control(const char *name, Operand *x, Operand *y)
  {
    if (!node_.links.contains(name)) {
      const float2 *value = find_in(node_.vector2_inputs, name);
      if (value == nullptr) {
        failed_ = true;
        *x = {nullptr, 0.0f};
        *y = {nullptr, 0.0f};
        return;
      }
      *x = {nullptr, value->x};
      *y = {nullptr, value->y};
      return;
    }
    SeparateXYZNode *pass = graph_->create_node<SeparateXYZNode>();
    pass->name = node_.name + ".hextile." + name;
    lowered_nodes_.emplace(pass->name, pass);
    *x = {pass->output("X"), 0.0f};
    *y = {pass->output("Y"), 0.0f};
  }
  ShaderOutput *vector3_control(const char *name)
  {
    VectorMathNode *pass = graph_->create_node<VectorMathNode>();
    pass->name = node_.name + ".hextile." + name;
    pass->set_math_type(NODE_VECTOR_MATH_ADD);
    if (node_.links.contains(name)) {
      pass->set_vector1(zero_float3());
    }
    else {
      const float3 *value = find_in(node_.vector3_inputs, name);
      if (value == nullptr) {
        failed_ = true;
        pass->set_vector1(zero_float3());
      }
      else {
        pass->set_vector1(*value);
      }
    }
    pass->set_vector2(zero_float3());
    lowered_nodes_.emplace(pass->name, pass);
    return pass->output("Vector");
  }
  ShaderOutput *mulo(ShaderOutput *a, const Operand &b)
  {
    return b.socket ? mul(a, b.socket) : mulc(a, b.value);
  }
  /* GLSL mix(x, y, a) = x * (1 - a) + y * a. */
  ShaderOutput *mix_oo(const Operand &x, const Operand &y, ShaderOutput *a)
  {
    return add(mulo(csub(1.0f, a), x), mulo(a, y));
  }
  /* mix(1, v, f) = 1 * (1 - f) + v * f */
  ShaderOutput *mix_one(ShaderOutput *v, const Operand &f)
  {
    return f.socket ? add(mul(v, f.socket), csub(1.0f, f.socket)) :
                      addc(mulc(v, f.value), 1.0f * (1.0f - f.value));
  }
  /* mx_radians(rotation_range) */
  Operand radians(const Operand &degrees)
  {
    return degrees.socket ? Operand{mulc(degrees.socket, deg_to_rad), 0.0f} :
                            Operand{nullptr, degrees.value * deg_to_rad};
  }

  /* --- stages --------------------------------------------------------- */

  bool read_controls();
  void build_cell_network();
  void tile_transform(int k,
                      ShaderOutput **sin_r,
                      ShaderOutput **cos_r,
                      ShaderOutput **uv_x,
                      ShaderOutput **uv_y);
  bool sample_normalmap(int k, ShaderOutput *sin_r, ShaderOutput *cos_r,
                        ShaderOutput *uv_x, ShaderOutput *uv_y);
  bool sample_image(int k, ShaderOutput *uv_x, ShaderOutput *uv_y);
  void blend_weights();
  ShaderOutput *gain(ShaderOutput *x);
  void normalize3(ShaderOutput *w[3]);
  ShaderNode *normalmap_output();
  ShaderNode *color_output();

  /* --- state ---------------------------------------------------------- */

  const Node &node_;
  const LowerContext &ctx_;
  ShaderGraph *graph_;
  unordered_map<string, ShaderNode *> &lowered_nodes_;
  int counter_ = 0;
  bool failed_ = false;

  float sqrt3_2 = 0.0f; /* set in build_cell_network */
  const float inv_skew_y = 1.0f / 1.15470054f;
  const float deg_to_rad = float(M_PI) / 180.0f;

  bool normalmap_ = false;
  bool color4_ = false;
  Operand tiling_x_{}, tiling_y_{}, rr_x_deg_{}, rr_y_deg_{}, sr_x_{}, sr_y_{}, or_x_{}, or_y_{};
  Operand rotation_{}, scale_{}, offset_{}, falloff_{}, contrast_{};
  Operand rr_x_{}, rr_y_{};
  Operand strength_{nullptr, 1.0f};
  ShaderOutput *luma_socket_ = nullptr;
  ShaderOutput *coord_x_ = nullptr;
  ShaderOutput *coord_y_ = nullptr;
  ShaderOutput *weights_[3] = {nullptr, nullptr, nullptr};
  ShaderOutput *ids_[3][2] = {{nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}};
  ShaderOutput *basis_n_ = nullptr, *basis_t_ = nullptr, *basis_b_ = nullptr;
  ShaderOutput *default_sample_ = nullptr;
  ShaderOutput *colors_[3] = {nullptr, nullptr, nullptr};
  ShaderOutput *normals_[3] = {nullptr, nullptr, nullptr};
  ShaderOutput *alphas_[3] = {nullptr, nullptr, nullptr};
  ShaderOutput *blend_[3] = {nullptr, nullptr, nullptr};
  Operand gain_a_{nullptr, 0.0f};
  bool apply_gain_ = false;
};

/* Reads the literal/linked control operands and (for the normal-map id) the
 * basis vectors and empty-file constant sample. */
bool HextileNetworkBuilder::read_controls()
{
  vector2_control("tiling", &tiling_x_, &tiling_y_);
  vector2_control("rotationrange", &rr_x_deg_, &rr_y_deg_);
  vector2_control("scalerange", &sr_x_, &sr_y_);
  vector2_control("offsetrange", &or_x_, &or_y_);
  rotation_ = scalar_control("rotation");
  scale_ = scalar_control("scale");
  offset_ = scalar_control("offset");
  falloff_ = scalar_control("falloff");
  normalmap_ = node_.nodedef == hextilednormalmap_vector3_id;
  contrast_ = normalmap_ ? Operand{nullptr, 0.0f} : scalar_control("falloffcontrast");
  if (node_.links.contains("lumacoeffs")) {
    VectorMathNode *pass = graph_->create_node<VectorMathNode>();
    pass->name = node_.name + ".hextile.lumacoeffs";
    pass->set_math_type(NODE_VECTOR_MATH_ADD);
    pass->set_vector2(zero_float3());
    lowered_nodes_.emplace(pass->name, pass);
    luma_socket_ = pass->output("Vector");
  }
  color4_ = node_.nodedef == hextiledimage_color4_id;
  rr_x_ = radians(rr_x_deg_);
  rr_y_ = radians(rr_y_deg_);
  if (normalmap_) {
    /* N/T/B are literal or linked pass-through vectors (".hextile.normal"
     * etc., wired in the connect pass). */
    basis_n_ = vector3_control("normal");
    basis_t_ = vector3_control("tangent");
    basis_b_ = vector3_control("bitangent");
    strength_ = scalar_control("strength");
    const string *file = find_in(node_.asset_inputs, "file");
    if (file == nullptr) {
      failed_ = true;
      return false;
    }
    if (file->empty()) {
      /* No texture: every tile samples the default (genglsl texture of an
       * unbound/missing file is the default value). */
      const float3 *default_value = find_in(node_.vector3_inputs, "default");
      if (default_value == nullptr) {
        failed_ = true;
        return false;
      }
      VectorMathNode *constant = graph_->create_node<VectorMathNode>();
      named(constant);
      constant->set_math_type(NODE_VECTOR_MATH_ADD);
      constant->set_vector1(*default_value);
      constant->set_vector2(zero_float3());
      default_sample_ = constant->output("Vector");
    }
  }
  return !failed_;
}

/* The shared hex-cell network: texcoord through the per-lobe cell ids and
 * barycentric weights. */
void HextileNetworkBuilder::build_cell_network()
{
  SeparateXYZNode *texcoord = graph_->create_node<SeparateXYZNode>();
  texcoord->name = node_.name + ".hextile.texcoord";
  lowered_nodes_.emplace(texcoord->name, texcoord);
  coord_x_ = mulo(texcoord->output("X"), tiling_x_);
  coord_y_ = mulo(texcoord->output("Y"), tiling_y_);

  sqrt3_2 = std::sqrt(3.0f) * 2.0f;
  ShaderOutput *st_x = mulc(coord_x_, sqrt3_2);
  ShaderOutput *st_y = mulc(coord_y_, sqrt3_2);
  /* to_skewed = mat2(1, 0, -0.57735027, 1.15470054) * st */
  ShaderOutput *skewed_x = add(mulc(st_x, 1.0f), mulc(st_y, -0.57735027f));
  ShaderOutput *skewed_y = add(mulc(st_x, 0.0f), mulc(st_y, 1.15470054f));
  ShaderOutput *frac_x = fract(skewed_x);
  ShaderOutput *frac_y = fract(skewed_y);
  ShaderOutput *base_x = math(NODE_MATH_FLOOR, skewed_x, 0.0f);
  ShaderOutput *base_y = math(NODE_MATH_FLOOR, skewed_y, 0.0f);
  ShaderOutput *temp_z = sub(csub(1.0f, frac_x), frac_y);
  /* s = step(0, -z) = (-z < 0) ? 0 : 1 = 1 - (z > 0) */
  ShaderOutput *s = csub(1.0f, math(NODE_MATH_GREATER_THAN, temp_z, 0.0f, nullptr, 0.0f));
  ShaderOutput *s2 = addc(mulc(s, 2.0f), -1.0f);
  weights_[0] = mul(mulc(temp_z, -1.0f), s2);
  weights_[1] = sub(s, mul(frac_y, s2));
  weights_[2] = sub(s, mul(frac_x, s2));
  ShaderOutput *t = csub(1.0f, s);
  ids_[0][0] = add(base_x, s);
  ids_[0][1] = add(base_y, s);
  ids_[1][0] = add(base_x, s);
  ids_[1][1] = add(base_y, t);
  ids_[2][0] = add(base_x, t);
  ids_[2][1] = add(base_y, s);
}

/* Per-lobe tile transform: cell center, hash, randomized rotation/scale/
 * offset, and the transformed sampling uv. */
void HextileNetworkBuilder::tile_transform(const int k,
                                           ShaderOutput **sin_r,
                                           ShaderOutput **cos_r,
                                           ShaderOutput **uv_x,
                                           ShaderOutput **uv_y)
{
  ShaderOutput *id_x = ids_[k][0];
  ShaderOutput *id_y = ids_[k][1];
  /* inv_skewed = mat2(1, 0, 0.5, 1 / 1.15470054); ctr = inv_skewed * id / sqrt3_2 */
  ShaderOutput *ctr_x = divc(add(mulc(id_x, 1.0f), mulc(id_y, 0.5f)), sqrt3_2);
  ShaderOutput *ctr_y = divc(add(mulc(id_x, 0.0f), mulc(id_y, inv_skew_y)), sqrt3_2);

  /* mx_hextile_hash(id + 0.12345) */
  ShaderOutput *p_x = addc(id_x, 0.12345f);
  ShaderOutput *p_y = addc(id_y, 0.12345f);
  ShaderOutput *p3[3] = {
      fract(mulc(p_x, 0.1031f)), fract(mulc(p_y, 0.1030f)), fract(mulc(p_x, 0.0973f))};
  /* p3 += dot(p3, p3.yzx + 33.33) */
  ShaderOutput *dot = add(add(mul(p3[0], addc(p3[1], 33.33f)), mul(p3[1], addc(p3[2], 33.33f))),
                          mul(p3[2], addc(p3[0], 33.33f)));
  ShaderOutput *q[3] = {add(p3[0], dot), add(p3[1], dot), add(p3[2], dot)};
  /* fract((p3.xx + p3.yz) * p3.zy) */
  ShaderOutput *rand_x = fract(mul(add(q[0], q[1]), q[2]));
  ShaderOutput *rand_y = fract(mul(add(q[0], q[2]), q[1]));

  ShaderOutput *rotation_value = mix_oo(rr_x_, rr_y_, mulo(rand_x, rotation_));
  *sin_r = math(NODE_MATH_MATERIALX_SINE, rotation_value, 0.0f);
  *cos_r = math(NODE_MATH_MATERIALX_COSINE, rotation_value, 0.0f);
  ShaderOutput *inner_scale = mix_oo(sr_x_, sr_y_, rand_y);
  /* mix(1, inner, scale) = 1 * (1 - scale) + inner * scale */
  ShaderOutput *tile_scale = mix_one(inner_scale, scale_);
  ShaderOutput *offset_x = mix_oo(or_x_, or_y_, mulo(rand_x, offset_));
  ShaderOutput *offset_y = mix_oo(or_x_, or_y_, mulo(rand_y, offset_));

  ShaderOutput *d_x = sub(coord_x_, ctr_x);
  ShaderOutput *d_y = sub(coord_y_, ctr_y);
  /* row vector * mat2(cos, -sin, sin, cos) */
  ShaderOutput *r_x = add(mul(d_x, *cos_r), mul(d_y, mulc(*sin_r, -1.0f)));
  ShaderOutput *r_y = add(mul(d_x, *sin_r), mul(d_y, *cos_r));
  *uv_x = add(add(div(r_x, tile_scale), ctr_x), offset_x);
  *uv_y = add(add(div(r_y, tile_scale), ctr_y), offset_y);
}

/* Per-lobe normal-map sample: decode, rotate into the tile frame, convert to
 * a surface-gradient term (mx_normals_to_gradient) and the lobe's blend
 * weight. */
bool HextileNetworkBuilder::sample_normalmap(const int k,
                                             ShaderOutput *sin_r,
                                             ShaderOutput *cos_r,
                                             ShaderOutput *uv_x,
                                             ShaderOutput *uv_y)
{
  ShaderOutput *sample = default_sample_;
  if (sample == nullptr) {
    const string *file = find_in(node_.asset_inputs, "file");
    const string *colorspace = find_in(node_.string_inputs, "colorspace");
    if (file == nullptr || colorspace == nullptr) {
      failed_ = true;
      return false;
    }
    CombineXYZNode *uv = graph_->create_node<CombineXYZNode>();
    named(uv);
    uv->set_z(0.0f);
    graph_->connect(uv_x, uv->input("X"));
    graph_->connect(uv_y, uv->input("Y"));
    ImageTextureNode *image = graph_->create_node<ImageTextureNode>();
    named(image);
    image->set_filename(ustring(*file));
    image->set_colorspace(ctx_.image_colorspace(*colorspace));
    image->set_interpolation(INTERPOLATION_LINEAR);
    image->set_extension(EXTENSION_REPEAT);
    graph_->connect(uv->output("Vector"), image->input("Vector"));
    sample = image->output("Color");
  }
  /* nm.y = flip_g ? 1 - nm.y : nm.y; nm = 2 nm - 1 */
  const int *flip_g = find_in(node_.int_inputs, "flip_g");
  if (flip_g == nullptr) {
    failed_ = true;
    return false;
  }
  if (*flip_g != 0) {
    VectorMathNode *flip = vmath(
        NODE_VECTOR_MATH_MULTIPLY_ADD, sample, nullptr, make_float3(1.0f, -1.0f, 1.0f));
    flip->set_vector3(make_float3(0.0f, 1.0f, 0.0f));
    sample = flip->output("Vector");
  }
  VectorMathNode *decode = vmath(
      NODE_VECTOR_MATH_MULTIPLY_ADD, sample, nullptr, make_float3(2.0f, 2.0f, 2.0f));
  decode->set_vector3(make_float3(-1.0f, -1.0f, -1.0f));
  SeparateXYZNode *nm = graph_->create_node<SeparateXYZNode>();
  named(nm);
  graph_->connect(decode->output("Vector"), nm->input("Vector"));
  /* Tk nm.x + Bk nm.y = Rk (T nm.x + B nm.y) strength, Rk =
   * mx_axis_rotation_matrix(N, -rot_k) (GLSL column-major), i.e.
   * Rk u = cos(rot) u + (1 - cos(rot)) N (N.u) + sin(rot) (N x u). */
  ShaderOutput *u = vmath(NODE_VECTOR_MATH_ADD,
                          vscale(basis_t_, nm->output("X")),
                          vscale(basis_b_, nm->output("Y")))
                        ->output("Vector");
  ShaderOutput *n_dot_u = vmath(NODE_VECTOR_MATH_DOT_PRODUCT, basis_n_, u)->output("Value");
  ShaderOutput *n_cross_u = vmath(NODE_VECTOR_MATH_CROSS_PRODUCT, basis_n_, u)->output("Vector");
  ShaderOutput *rotated = vmath(NODE_VECTOR_MATH_ADD,
                                vmath(NODE_VECTOR_MATH_ADD,
                                      vscale(u, cos_r),
                                      vscale(basis_n_, mul(csub(1.0f, cos_r), n_dot_u)))
                                    ->output("Vector"),
                                vscale(n_cross_u, sin_r))
                              ->output("Vector");
  ShaderOutput *tangent_part = rotated;
  if (strength_.socket) {
    tangent_part = vscale(rotated, strength_.socket);
  }
  else if (strength_.value != 1.0f) {
    VectorMathNode *scaled = vmath(NODE_VECTOR_MATH_SCALE, rotated);
    scaled->set_scale(strength_.value);
    tangent_part = scaled->output("Vector");
  }
  /* Nk = normalize(Tk nm.x + Bk nm.y + N nm.z) */
  ShaderOutput *nk =
      vmath(NODE_VECTOR_MATH_NORMALIZE,
            vmath(NODE_VECTOR_MATH_ADD, tangent_part, vscale(basis_n_, nm->output("Z")))
                ->output("Vector"))
          ->output("Vector");
  /* mx_normals_to_gradient: g = (d N - Nk) / max(1e-8, |d|), d = N.Nk */
  ShaderOutput *d = vmath(NODE_VECTOR_MATH_DOT_PRODUCT, basis_n_, nk)->output("Value");
  ShaderOutput *denominator = math(
      NODE_MATH_MAXIMUM, math(NODE_MATH_ABSOLUTE, d, 0.0f), 0.0f, nullptr, 1e-8f);
  CombineXYZNode *broadcast = graph_->create_node<CombineXYZNode>();
  named(broadcast);
  graph_->connect(denominator, broadcast->input("X"));
  graph_->connect(denominator, broadcast->input("Y"));
  graph_->connect(denominator, broadcast->input("Z"));
  normals_[k] = vmath(NODE_VECTOR_MATH_DIVIDE,
                      vmath(NODE_VECTOR_MATH_SUBTRACT, vscale(basis_n_, d), nk)->output("Vector"),
                      broadcast->output("Vector"))
                    ->output("Vector");
  /* w = pow(weights, 7) (no luminance weighting for normal maps) */
  blend_[k] = math(NODE_MATH_POWER, weights_[k], 0.0f, nullptr, 7.0f);
  return true;
}

/* Per-lobe color sample: the tile's texture lookup, its luminance contrast
 * weight and the lobe's blend weight. */
bool HextileNetworkBuilder::sample_image(const int k, ShaderOutput *uv_x, ShaderOutput *uv_y)
{
  const string *file = find_in(node_.asset_inputs, "file");
  const string *colorspace = find_in(node_.string_inputs, "colorspace");
  if (file == nullptr || colorspace == nullptr) {
    failed_ = true;
    return false;
  }
  CombineXYZNode *uv = graph_->create_node<CombineXYZNode>();
  named(uv);
  uv->set_z(0.0f);
  graph_->connect(uv_x, uv->input("X"));
  graph_->connect(uv_y, uv->input("Y"));
  ImageTextureNode *image = graph_->create_node<ImageTextureNode>();
  named(image);
  image->set_filename(ustring(*file));
  image->set_colorspace(ctx_.image_colorspace(*colorspace));
  image->set_interpolation(INTERPOLATION_LINEAR);
  image->set_extension(EXTENSION_REPEAT);
  graph_->connect(uv->output("Vector"), image->input("Vector"));
  colors_[k] = image->output("Color");
  alphas_[k] = image->output("Alpha");

  VectorMathNode *luminance = graph_->create_node<VectorMathNode>();
  named(luminance);
  luminance->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  if (luma_socket_) {
    graph_->connect(luma_socket_, luminance->input("Vector2"));
  }
  else {
    const float3 *lumacoeffs = find_in(node_.color3_inputs, "lumacoeffs");
    if (lumacoeffs == nullptr) {
      failed_ = true;
      return false;
    }
    luminance->set_vector2(*lumacoeffs);
  }
  graph_->connect(colors_[k], luminance->input("Vector1"));
  /* cw = mix(1, cw, contrast); w = cw * pow(w, 7) */
  ShaderOutput *weight_luma = mix_one(luminance->output("Value"), contrast_);
  blend_[k] = mul(weight_luma, math(NODE_MATH_POWER, weights_[k], 0.0f, nullptr, 7.0f));
  return true;
}

void HextileNetworkBuilder::normalize3(ShaderOutput *w[3])
{
  ShaderOutput *sum = add(add(w[0], w[1]), w[2]);
  for (int k = 0; k < 3; k++) {
    w[k] = div(w[k], sum);
  }
}

/* mx_schlick_gain(x, falloff); both branches are evaluated and selected
 * with an exact 0/1 gate. */
ShaderOutput *HextileNetworkBuilder::gain(ShaderOutput *x)
{
  ShaderOutput *a = mulo(csub(1.0f, mulc(x, 2.0f)), gain_a_);
  ShaderOutput *low = div(x, addc(a, 1.0f));
  ShaderOutput *high = div(sub(a, x), addc(a, -1.0f));
  ShaderOutput *select = math(NODE_MATH_LESS_THAN, x, 0.0f, nullptr, 0.5f);
  return add(mul(low, select), mul(high, csub(1.0f, select)));
}

/* Normalize the lobe weights and apply the Schlick falloff gain.
 * mx_schlick_gain: r = clamp(falloff, 0.001, 0.999), a = (1/r - 2)(1 - 2x).
 * A linked falloff applies the gain unconditionally: at falloff == 0.5,
 * a = 0 and the gain is the identity (x / 1, -x / -1), so only the
 * renormalization of already-normalized weights (float rounding) differs
 * from GLSL's skipped branch. */
void HextileNetworkBuilder::blend_weights()
{
  gain_a_ = Operand{nullptr, 0.0f};
  if (falloff_.socket) {
    ShaderOutput *r = math(NODE_MATH_MINIMUM,
                           math(NODE_MATH_MAXIMUM, falloff_.socket, 0.0f, nullptr, 0.001f),
                           0.0f,
                           nullptr,
                           0.999f);
    gain_a_.socket = addc(math(NODE_MATH_MATERIALX_DIVIDE, nullptr, 1.0f, r, 0.0f), -2.0f);
  }
  else {
    const float gain_r = clamp(falloff_.value, 0.001f, 0.999f);
    gain_a_.value = 1.0f / gain_r - 2.0f;
  }
  apply_gain_ = falloff_.socket != nullptr || falloff_.value != 0.5f;
  normalize3(blend_);
  if (apply_gain_) {
    for (int k = 0; k < 3; k++) {
      blend_[k] = gain(blend_[k]);
    }
    normalize3(blend_);
  }
}

/* mx_gradient_blend_3_normals: gg = sum clamp(w_k, 0, 1) g_k,
 * out = normalize(N - gg). */
ShaderNode *HextileNetworkBuilder::normalmap_output()
{
  ShaderOutput *gradient = nullptr;
  for (int k = 0; k < 3; k++) {
    ShaderOutput *w = math(NODE_MATH_MINIMUM,
                           math(NODE_MATH_MAXIMUM, blend_[k], 0.0f, nullptr, 0.0f),
                           0.0f,
                           nullptr,
                           1.0f);
    ShaderOutput *term = vscale(normals_[k], w);
    gradient = gradient ? vmath(NODE_VECTOR_MATH_ADD, gradient, term)->output("Vector") : term;
  }
  VectorMathNode *out = vmath(
      NODE_VECTOR_MATH_NORMALIZE,
      vmath(NODE_VECTOR_MATH_SUBTRACT, basis_n_, gradient)->output("Vector"));
  return out;
}

/* The weighted per-lobe color mix and (for color4) the ".Alpha" companion
 * carrying the mean (gain'd) lobe alpha. */
ShaderNode *HextileNetworkBuilder::color_output()
{
  ShaderOutput *result = nullptr;
  VectorMathNode *last = nullptr;
  for (int k = 0; k < 3; k++) {
    VectorMathNode *scaled = graph_->create_node<VectorMathNode>();
    named(scaled);
    scaled->set_math_type(NODE_VECTOR_MATH_SCALE);
    graph_->connect(colors_[k], scaled->input("Vector1"));
    graph_->connect(blend_[k], scaled->input("Scale"));
    if (result == nullptr) {
      result = scaled->output("Vector");
      continue;
    }
    last = graph_->create_node<VectorMathNode>();
    named(last);
    last->set_math_type(NODE_VECTOR_MATH_ADD);
    graph_->connect(result, last->input("Vector1"));
    graph_->connect(scaled->output("Vector"), last->input("Vector2"));
    result = last->output("Vector");
  }
  if (color4_) {
    ShaderOutput *alpha = divc(add(add(alphas_[0], alphas_[1]), alphas_[2]), 3.0f);
    if (apply_gain_) {
      alpha = gain(alpha);
    }
    MathNode *alpha_node = graph_->create_node<MathNode>();
    alpha_node->name = node_.name + ".Alpha";
    alpha_node->set_math_type(NODE_MATH_ADD);
    alpha_node->set_value2(0.0f);
    graph_->connect(alpha, alpha_node->input("Value1"));
    lowered_nodes_.emplace(alpha_node->name, alpha_node);
  }
  return last;
}

ShaderNode *HextileNetworkBuilder::build()
{
  if (!read_controls()) {
    return nullptr;
  }
  build_cell_network();
  for (int k = 0; k < 3; k++) {
    ShaderOutput *sin_r = nullptr, *cos_r = nullptr, *uv_x = nullptr, *uv_y = nullptr;
    tile_transform(k, &sin_r, &cos_r, &uv_x, &uv_y);
    if (normalmap_) {
      if (!sample_normalmap(k, sin_r, cos_r, uv_x, uv_y)) {
        return nullptr;
      }
      continue;
    }
    if (!sample_image(k, uv_x, uv_y)) {
      return nullptr;
    }
  }
  blend_weights();
  if (failed_) {
    return nullptr;
  }
  return normalmap_ ? normalmap_output() : color_output();
}

/* ND_hextilednormalmap_vector3 with an empty file, MaterialX 1.39
 * genglsl mx_hextilednormalmap.glsl: every tile samples the default d, so
 *   nm = 2 * (flip_g ? (d.x, 1 - d.y, d.z) : d) - 1
 *   Nk = normalize(Rk T s * nm.x + Rk B s * nm.y + N * nm.z),
 *   Rk = mx_axis_rotation_matrix(N, -rot_k) (GLSL column-major mat3)
 * and with one shared rotation rot = radians(rotationrange.x) (rotation == 0
 * gives mix(rr.x, rr.y, 0) = rr.x; a degenerate range gives rr.x too) all
 * three Nk are equal. mx_gradient_blend_3_normals then gives
 *   g = (dot(N, N1) N - N1) / max(1e-8, |dot(N, N1)|), out = normalize(N - g)
 * because the clamped weights sum to 1. The flat default gives normalize(N).
 * An absent literal key (unreachable past this file's validate handler, which
 * proves every key before calling) returns NaN so the finite admission check
 * fails closed instead of the original unchecked-lookup throw. */
float3 hextilednormalmap_constant_value(const Node &node)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float3 *N_value = find_in(node.vector3_inputs, "normal");
  const float3 *T_value = find_in(node.vector3_inputs, "tangent");
  const float3 *B_value = find_in(node.vector3_inputs, "bitangent");
  const float3 *d_value = find_in(node.vector3_inputs, "default");
  const int *flip_g = find_in(node.int_inputs, "flip_g");
  const float *strength_value = find_in(node.inputs, "strength");
  const float2 *rotation_range = find_in(node.vector2_inputs, "rotationrange");
  if (N_value == nullptr || T_value == nullptr || B_value == nullptr || d_value == nullptr ||
      flip_g == nullptr || strength_value == nullptr || rotation_range == nullptr)
  {
    return make_float3(nan, nan, nan);
  }
  const float3 N = *N_value;
  const float3 T = *T_value;
  const float3 B = *B_value;
  float3 d = *d_value;
  if (d.x == 0.5f && d.y == 0.5f && d.z == 1.0f) {
    return N; /* flat: nm = (0, 0, 1), N1 = normalize(N); lower() normalizes */
  }
  if (*flip_g != 0) {
    d.y = 1.0f - d.y;
  }
  const float3 nm = 2.0f * d - make_float3(1.0f, 1.0f, 1.0f);
  const float strength = *strength_value;
  /* validate() admits a non-flat default only when every tile's rotation is
   * rotationrange.x (the flat default is rotation-independent). */
  const float rotation = rotation_range->x;
  const float r = -(rotation * (M_PI_F / 180.0f));
  const float sn = std::sin(r);
  const float c = std::cos(r);
  const float omc = 1.0f - c;
  /* GLSL mat3(a..i) is column-major: columns (a,b,c), (d,e,f), (g,h,i). */
  const float3 col0 = make_float3(
      N.x * N.x * omc + c, N.x * N.y * omc - N.z * sn, N.x * N.z * omc + N.y * sn);
  const float3 col1 = make_float3(
      N.y * N.x * omc + N.z * sn, N.y * N.y * omc + c, N.y * N.z * omc - N.x * sn);
  const float3 col2 = make_float3(
      N.z * N.x * omc - N.y * sn, N.z * N.y * omc + N.x * sn, N.z * N.z * omc + c);
  const auto rotate = [&](const float3 v) { return col0 * v.x + col1 * v.y + col2 * v.z; };
  const float3 Tk = rotate(T) * strength;
  const float3 Bk = rotate(B) * strength;
  const float3 N1 = normalize(Tk * nm.x + Bk * nm.y + N * nm.z);
  const float dn = dot(N, N1);
  const float3 g = (dn * N - N1) / max(1e-8f, std::fabs(dn));
  return normalize(N - g);
}

/* Replaces this family's validate() chain branches, in the chain's own
 * dispatch order (the texcoord-linked hextilednormalmap branch precedes the
 * literal-constant one, which also matches the id). */
bool validate_textures_hextiled(const Node &node, const ValidateContext &ctx)
{
  if (node.nodedef == hextiledimage_color3_id || node.nodedef == hextiledimage_color4_id) {
    /* Literal controls + linked texcoord (see HextileNetworkBuilder).
     * Every control is a finite literal XOR a typed link. */
    const auto output = node.outputs.find("out");
    const auto texcoord = node.links.find("texcoord");
    const auto file = node.asset_inputs.find("file");
    size_t control_links = 0;
    const auto linked = [&](const char *name, const Type type) {
      const auto link = node.links.find(name);
      if (link == node.links.end()) {
        return false;
      }
      control_links++;
      return ctx.valid_link(link->second, type);
    };
    bool controls = true;
    size_t float_literals = 0, vector2_literals = 0;
    for (const char *name : {"rotation", "scale", "offset", "falloff", "falloffcontrast"}) {
      const float *literal = ctx.find(node.inputs, name);
      const bool has_literal = literal != nullptr;
      const bool has_link = node.links.contains(name);
      controls = controls && has_literal != has_link &&
                 (has_link ? linked(name, Type::Float) : std::isfinite(*literal));
      float_literals += has_literal;
    }
    for (const char *name : {"tiling", "rotationrange", "scalerange", "offsetrange"}) {
      const float2 *literal = ctx.find(node.vector2_inputs, name);
      const bool has_literal = literal != nullptr;
      const bool has_link = node.links.contains(name);
      controls = controls && has_literal != has_link &&
                 (has_link ? linked(name, Type::Vector2) : ctx.finite(*literal));
      vector2_literals += has_literal;
    }
    {
      const float3 *literal = ctx.find(node.color3_inputs, "lumacoeffs");
      const bool has_literal = literal != nullptr;
      const bool has_link = node.links.contains("lumacoeffs");
      controls = controls && has_literal != has_link &&
                 (has_link ? linked("lumacoeffs", Type::Color3) : ctx.finite(*literal));
      controls = controls && node.color3_inputs.size() == size_t(has_literal);
    }
    controls = controls && node.inputs.size() == float_literals &&
               node.vector2_inputs.size() == vector2_literals;
    if (!controls || output == node.outputs.end() ||
        output->second !=
            (node.nodedef == hextiledimage_color4_id ? Type::Color4 : Type::Color3) ||
        node.outputs.size() != 1 || texcoord == node.links.end() ||
        node.links.size() != 1 + control_links ||
        !ctx.valid_link(texcoord->second, Type::Vector2) ||
        file == node.asset_inputs.end() || file->second.empty() ||
        node.asset_inputs.size() != 1 || node.string_inputs.size() != 1 ||
        !node.string_inputs.contains("colorspace") || !node.int_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.float4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == hextilednormalmap_vector3_id && node.links.contains("texcoord")) {
    /* Textured (or empty-file) hex-tiled normal map over a linked texcoord;
     * see HextileNetworkBuilder. Every control and basis vector is a finite
     * literal XOR a typed link. */
    const auto output = node.outputs.find("out");
    const auto file = node.asset_inputs.find("file");
    const auto default_value = node.vector3_inputs.find("default");
    const auto flip_g = node.int_inputs.find("flip_g");
    const Link *texcoord_link = ctx.find(node.links, "texcoord");
    size_t links = 1;
    bool controls = texcoord_link != nullptr && ctx.valid_link(*texcoord_link, Type::Vector2);
    size_t float_literals = 0, vector2_literals = 0, vector3_literals = 1;
    const auto control = [&](const char *name,
                             const Type type,
                             const bool has_literal,
                             const bool finite_literal) {
      const auto link = node.links.find(name);
      const bool has_link = link != node.links.end();
      links += has_link;
      controls = controls && has_literal != has_link &&
                 (has_link ? ctx.valid_link(link->second, type) : finite_literal);
      return has_literal;
    };
    for (const char *name : {"rotation", "scale", "offset", "falloff", "strength"}) {
      const auto value = node.inputs.find(name);
      float_literals += control(name,
                                Type::Float,
                                value != node.inputs.end(),
                                value != node.inputs.end() && std::isfinite(value->second));
    }
    for (const char *name : {"tiling", "rotationrange", "scalerange", "offsetrange"}) {
      const auto value = node.vector2_inputs.find(name);
      vector2_literals += control(name,
                                  Type::Vector2,
                                  value != node.vector2_inputs.end(),
                                  value != node.vector2_inputs.end() &&
                                      ctx.finite(value->second));
    }
    for (const char *name : {"normal", "tangent", "bitangent"}) {
      const auto value = node.vector3_inputs.find(name);
      vector3_literals += control(name,
                                  Type::Vector3,
                                  value != node.vector3_inputs.end(),
                                  value != node.vector3_inputs.end() &&
                                      ctx.finite(value->second));
    }
    if (!controls || node.links.size() != links || node.inputs.size() != float_literals ||
        node.vector2_inputs.size() != vector2_literals ||
        node.vector3_inputs.size() != vector3_literals ||
        default_value == node.vector3_inputs.end() || !ctx.finite(default_value->second) ||
        flip_g == node.int_inputs.end() || (flip_g->second != 0 && flip_g->second != 1) ||
        node.int_inputs.size() != 1 || output == node.outputs.end() ||
        output->second != Type::Vector3 || node.outputs.size() != 1 ||
        file == node.asset_inputs.end() || node.asset_inputs.size() != 1 ||
        node.string_inputs.size() != 1 || !node.string_inputs.contains("colorspace") ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == hextilednormalmap_vector3_id) {
    const auto default_value = node.vector3_inputs.find("default");
    const auto normal = node.vector3_inputs.find("normal");
    const auto tangent = node.vector3_inputs.find("tangent");
    const auto bitangent = node.vector3_inputs.find("bitangent");
    const auto texcoord = node.vector2_inputs.find("texcoord");
    const auto tiling = node.vector2_inputs.find("tiling");
    const auto rotation_range = node.vector2_inputs.find("rotationrange");
    const auto scale_range = node.vector2_inputs.find("scalerange");
    const auto offset_range = node.vector2_inputs.find("offsetrange");
    const auto output = node.outputs.find("out");
    const float *rotation = ctx.find(node.inputs, "rotation");
    const float *scale = ctx.find(node.inputs, "scale");
    const float *offset = ctx.find(node.inputs, "offset");
    const float *falloff = ctx.find(node.inputs, "falloff");
    const float *strength = ctx.find(node.inputs, "strength");
    const int *flip_g = ctx.find(node.int_inputs, "flip_g");
    const string *file = ctx.find(node.asset_inputs, "file");
    /* A non-flat default is exact when every tile shares one rotation
     * (rotation == 0 -> rotationrange.x, or a degenerate range); see
     * hextilednormalmap_constant_value(). */
    const bool flat_default = default_value != node.vector3_inputs.end() &&
                              default_value->second.x == 0.5f &&
                              default_value->second.y == 0.5f && default_value->second.z == 1.0f;
    const bool shared_rotation = rotation != nullptr &&
                                 rotation_range != node.vector2_inputs.end() &&
                                 (*rotation == 0.0f ||
                                  rotation_range->second.x == rotation_range->second.y);
    const bool valid_hextilednormalmap_flat_default =
        default_value != node.vector3_inputs.end() && ctx.finite(default_value->second) &&
        (flat_default || shared_rotation) && normal != node.vector3_inputs.end() &&
        ctx.finite(normal->second) && tangent != node.vector3_inputs.end() &&
        ctx.finite(tangent->second) && bitangent != node.vector3_inputs.end() &&
        ctx.finite(bitangent->second) && texcoord != node.vector2_inputs.end() &&
        ctx.finite(texcoord->second) && tiling != node.vector2_inputs.end() &&
        ctx.finite(tiling->second) && rotation_range != node.vector2_inputs.end() &&
        ctx.finite(rotation_range->second) && scale_range != node.vector2_inputs.end() &&
        ctx.finite(scale_range->second) && offset_range != node.vector2_inputs.end() &&
        ctx.finite(offset_range->second) && rotation != nullptr &&
        std::isfinite(*rotation) && scale != nullptr && std::isfinite(*scale) &&
        offset != nullptr && std::isfinite(*offset) && falloff != nullptr &&
        std::isfinite(*falloff) && strength != nullptr && std::isfinite(*strength) &&
        flip_g != nullptr && (*flip_g == 0 || *flip_g == 1) && node.links.empty() &&
        node.inputs.size() == 5 && node.int_inputs.size() == 1 &&
        node.vector2_inputs.size() == 5 && node.vector3_inputs.size() == 4 &&
        output != node.outputs.end() && output->second == Type::Vector3 &&
        node.outputs.size() == 1 && node.color3_inputs.empty() && node.float4_inputs.empty() &&
        node.vector4_inputs.empty() && node.matrix33_inputs.empty() &&
        node.matrix44_inputs.empty() && node.string_inputs.empty() &&
        node.asset_inputs.size() == 1 && file != nullptr && file->empty();
    if (!valid_hextilednormalmap_flat_default ||
        !ctx.finite(hextilednormalmap_constant_value(node)))
    {
      return false;
    }
    return true;
  }

  /* Every registered id is handled above. */
  return false;
}

/* Replaces this family's lower_nodes() creation-pass branches: the hex-tiled
 * network dispatch and the constant (literal, empty-file) hextilednormalmap
 * fold. Each arm reproduces the pass's shared name-and-register tail. */
bool lower_create_textures_hextiled(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;

  if (node.nodedef == hextiledimage_color3_id || node.nodedef == hextiledimage_color4_id ||
      (node.nodedef == hextilednormalmap_vector3_id && node.links.contains("texcoord")))
  {
    lowered = HextileNetworkBuilder(node, ctx).build();
    if (lowered == nullptr) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing hex-tile control input");
    }
  }
  else if (node.nodedef == hextilednormalmap_vector3_id) {
    /* Exact native subset: with no texture file every tile samples the
     * default, so mx_hextilednormalmap_vector3 is a constant (see
     * hextilednormalmap_constant_value()); the flat default collapses to
     * normalize(N). lower() emits that constant through a vector normalize. */
    VectorMathNode *normal = graph->create_node<VectorMathNode>();
    normal->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
    normal->set_vector1(hextilednormalmap_constant_value(node));
    lowered = normal;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has no hex-tiled creation handler");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branch: the texcoord
 * and linked hex-tiling controls feed their pass-through sockets. The
 * literal constant hextilednormalmap matched no connect branch and still
 * wires nothing. */
bool lower_connect_textures_hextiled(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (node.nodedef == hextiledimage_color3_id || node.nodedef == hextiledimage_color4_id ||
      (node.nodedef == hextilednormalmap_vector3_id && node.links.contains("texcoord")))
  {
    const Link *texcoord = ctx.require(node.links, "texcoord", node, "input");
    ShaderNode *texcoord_node = ctx.require_lowered(node.name + ".hextile.texcoord", node);
    if (texcoord == nullptr || texcoord_node == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*texcoord), texcoord_node->input("Vector"));
    /* Linked hex-tiling controls feed their pass-through sockets. */
    for (const auto &[name, link] : node.links) {
      if (name == "texcoord") {
        continue;
      }
      const char *socket = link.type == Type::Float   ? "Value1" :
                           link.type == Type::Vector2 ? "Vector" :
                                                        "Vector1";
      ShaderNode *pass = ctx.require_lowered(node.name + ".hextile." + name, node);
      if (pass == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(link), pass->input(socket));
    }
    return true;
  }
  return true;
}

/* Replaces this family's lowered_output() branches: the hextiledimage ids
 * resolved ABOVE the typed sections (their mix network's "Vector" output,
 * for any link type); hextilednormalmap resolved in the Vector3 section
 * ("Vector", shared with the staying heighttonormal branch, whose
 * hextilednormalmap term moves here). Combinations with no old branch fell
 * through every later type gate to the chain's trailing nullptr. */
ShaderOutput *resolve_textures_hextiled_output(const Link &link,
                                               const Node &source,
                                               const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (source.nodedef == hextiledimage_color3_id || source.nodedef == hextiledimage_color4_id) {
    return lowered->output("Vector");
  }
  if (link.type == Type::Vector3) {
    return lowered->output("Vector");
  }
  return nullptr;
}

/* Replaces the hextiledimage_color4 branch of graph.cpp's
 * lowered_color4_alpha_output() chain: the mix network emits a ".Alpha"
 * MathNode companion carrying the mean (gain'd) lobe alpha. */
ShaderOutput *lowered_textures_hextiled_color4_alpha(const Link &link,
                                                     const Node & /*source*/,
                                                     const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

}  // namespace

void register_textures_hextiled_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_textures_hextiled,
                           lower_create_textures_hextiled,
                           lower_connect_textures_hextiled,
                           resolve_textures_hextiled_output};
  for (const char *id : {hextiledimage_color3_id, hextilednormalmap_vector3_id}) {
    registry.add(id, handlers);
  }
  /* The color4 sampler owns its alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_textures_hextiled_color4_alpha;
  registry.add(hextiledimage_color4_id, handlers);
  handlers.lowered_color4_alpha = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
