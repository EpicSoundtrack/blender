/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <limits>
#include <tuple>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural2d ramps: the two-endpoint left-right /
 * top-bottom ramps in every value type, their four-corner bilinear ramp4
 * siblings, and the ten-control-point ND_ramp with its ND_ramp_gradient
 * helper. stdlib_ng.mtlx implements the lr/tb ramps as componentwise mixes of
 * the two endpoint values by the clamped texcoord axis, ramp4 as the exact
 * bilinear graph (clamp texcoord, mix the top and bottom edges by x, mix those
 * by y), and NG_ramp as a chain of NG_ramp_gradient evaluations over a
 * ramp-type-selected coordinate (standard/radial/circular/box). */
constexpr const char *ramplr_color3_id = "ND_ramplr_color3";
constexpr const char *ramptb_color3_id = "ND_ramptb_color3";
constexpr const char *ramplr_color4_id = "ND_ramplr_color4";
constexpr const char *ramptb_color4_id = "ND_ramptb_color4";
constexpr const char *ramplr_float_id = "ND_ramplr_float";
constexpr const char *ramptb_float_id = "ND_ramptb_float";
constexpr const char *ramplr_vector2_id = "ND_ramplr_vector2";
constexpr const char *ramptb_vector2_id = "ND_ramptb_vector2";
constexpr const char *ramplr_vector3_id = "ND_ramplr_vector3";
constexpr const char *ramptb_vector3_id = "ND_ramptb_vector3";
constexpr const char *ramplr_vector4_id = "ND_ramplr_vector4";
constexpr const char *ramptb_vector4_id = "ND_ramptb_vector4";
/* MaterialX stdlib_defs.mtlx ND_ramp is a ten-control-point Color4 ramp over a
 * selectable coordinate mapping (standard/radial/circular/box) with linear,
 * smooth or step interpolation between consecutive interval/color pairs. */
constexpr const char *ramp_id = "ND_ramp";
/* MaterialX stdlib_defs.mtlx declares ND_ramp_gradient as the Color4 helper
 * used by ND_ramp. Its stdlib_ng.mtlx graph is exactly collapsible when all
 * controls are literal. */
constexpr const char *ramp_gradient_id = "ND_ramp_gradient";
constexpr const char *ramp4_float_id = "ND_ramp4_float";
constexpr const char *ramp4_color3_id = "ND_ramp4_color3";
constexpr const char *ramp4_color4_id = "ND_ramp4_color4";
constexpr const char *ramp4_vector2_id = "ND_ramp4_vector2";
constexpr const char *ramp4_vector3_id = "ND_ramp4_vector3";
constexpr const char *ramp4_vector4_id = "ND_ramp4_vector4";

bool is_scalar_ramp(const string &nodedef)
{
  return nodedef == ramplr_float_id || nodedef == ramptb_float_id;
}

bool is_color4_ramp(const string &nodedef)
{
  return nodedef == ramplr_color4_id || nodedef == ramptb_color4_id;
}

bool is_vector2_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector2_id || nodedef == ramptb_vector2_id;
}

bool is_vector3_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector3_id || nodedef == ramptb_vector3_id;
}

bool is_vector4_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector4_id || nodedef == ramptb_vector4_id;
}

bool is_vector_ramp(const string &nodedef)
{
  return is_vector2_ramp(nodedef) || is_vector3_ramp(nodedef) || is_vector4_ramp(nodedef);
}

bool is_scalar_ramp4(const string &nodedef)
{
  return nodedef == ramp4_float_id;
}

bool is_color3_ramp4(const string &nodedef)
{
  return nodedef == ramp4_color3_id;
}

bool is_color4_ramp4(const string &nodedef)
{
  return nodedef == ramp4_color4_id;
}

bool is_vector2_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector2_id;
}

bool is_vector3_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector3_id;
}

bool is_vector4_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector4_id;
}

bool is_vector_ramp4(const string &nodedef)
{
  return is_vector2_ramp4(nodedef) || is_vector3_ramp4(nodedef) || is_vector4_ramp4(nodedef);
}

bool is_ramp4(const string &nodedef)
{
  return is_scalar_ramp4(nodedef) || is_color3_ramp4(nodedef) || is_color4_ramp4(nodedef) ||
         is_vector_ramp4(nodedef);
}

/* Family-local copies of graph.cpp's shared one-line value helpers (the
 * originals stay there for the families still dispatching through its
 * chains). */
bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

float color4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'R') {
    return value.x;
  }
  if (channel[0] == 'G') {
    return value.y;
  }
  if (channel[0] == 'B') {
    return value.z;
  }
  return value.w;
}

float vector4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'X') {
    return value.x;
  }
  if (channel[0] == 'Y') {
    return value.y;
  }
  if (channel[0] == 'Z') {
    return value.z;
  }
  return value.w;
}

float smoothstep_scalar(const float low, const float high, const float value)
{
  const float t = clamp((value - low) / (high - low), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/* The literal-fold helpers below read controls that validate_*() has already
 * admitted. A missing control is unreachable past validation and fails closed
 * as NaN (validate() then refuses the graph) instead of the out-of-range
 * throw an unguarded map access would turn into a renderer abort. */
float4 nan_float4()
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return make_float4(nan, nan, nan, nan);
}

float4 ramp_gradient_literal_value(const Node &node)
{
  const float *x_value = ValidateContext::find(node.inputs, "x");
  const float *interval1_value = ValidateContext::find(node.inputs, "interval1");
  const float *interval2_value = ValidateContext::find(node.inputs, "interval2");
  const int *interpolation_value = ValidateContext::find(node.int_inputs, "interpolation");
  const int *interval_num_value = ValidateContext::find(node.int_inputs, "interval_num");
  const int *num_intervals_value = ValidateContext::find(node.int_inputs, "num_intervals");
  const float4 *previous_value = ValidateContext::find(node.float4_inputs, "prev_color");
  const float4 *color1_value = ValidateContext::find(node.float4_inputs, "color1");
  const float4 *color2_value = ValidateContext::find(node.float4_inputs, "color2");
  if (!x_value || !interval1_value || !interval2_value || !interpolation_value ||
      !interval_num_value || !num_intervals_value || !previous_value || !color1_value ||
      !color2_value)
  {
    return nan_float4();
  }
  const float x = *x_value;
  const float interval1 = *interval1_value;
  const float interval2 = *interval2_value;
  const int interpolation = *interpolation_value;
  const int interval_num = *interval_num_value;
  const int num_intervals = *num_intervals_value;
  const float4 previous = *previous_value;
  const float4 color1 = *color1_value;
  const float4 color2 = *color2_value;

  /* Exact NG_ramp_gradient (MaterialX 1.39 stdlib_ng.mtlx, checked against
   * the 1.39.4 genglsl/genmdl output) for ANY interval order and any integer
   * interpolation:
   *   ifgreatereq(interval_num, num_intervals) -> prev_color
   *   ifgreater(x, interval1) false            -> prev_color
   *   switch_color4I(which=interpolation): <1 mix (linear), 1 mix (smooth),
   *     2 step, >=3 the unconnected in4..in10 default (0,0,0,0)
   *   linear factor  = remap(clamp(x, i1, i2), i1, i2, 0, 1) with clamp =
   *     min(max(x, lo), hi) (MDL math::clamp / GLSL); for i1 > i2 this is
   *     (i2 - i1) / (i2 - i1) = 1, for i1 == i2 it is 0/0 = NaN
   *   smooth factor  = mx_smoothstep_float: x >= i2 -> 1, x <= i1 -> 0
   *   step           = i2 > x ? color1 : color2
   * The NaN branch (linear, i1 == i2, x > i1) is returned as NaN so validate()
   * refuses it instead of inventing a color. */
  if (interval_num >= num_intervals || !(x > interval1)) {
    return previous;
  }
  if (interpolation >= 3) {
    return zero_float4();
  }
  if (interpolation == 2) {
    return interval2 > x ? color1 : color2;
  }
  float factor;
  if (interpolation == 1) {
    factor = x >= interval2 ? 1.0f :
             x <= interval1 ? 0.0f :
                              smoothstep_scalar(interval1, interval2, x);
  }
  else {
    const float clamped = min(max(x, interval1), interval2);
    factor = (clamped - interval1) / (interval2 - interval1);
  }
  return color1 * (1.0f - factor) + color2 * factor;
}

float ramp_literal_factor(const Node &node)
{
  const float2 *texcoord_value = ValidateContext::find(node.vector2_inputs, "texcoord");
  const int *type = ValidateContext::find(node.int_inputs, "type");
  if (!texcoord_value || !type) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float2 texcoord = *texcoord_value;
  const float x = texcoord.x - 0.5f;
  const float y = texcoord.y - 0.5f;
  switch (*type) {
    case 1:
      return std::atan2(x, y) / 6.28319f + 0.5f;
    case 2:
      return std::sqrt((x * 1.414f) * (x * 1.414f) + (y * 1.414f) * (y * 1.414f));
    case 3:
      return 2.0f * max(std::fabs(x), std::fabs(y));
    default:
      return texcoord.x;
  }
}

float4 ramp_literal_value(const Node &node)
{
  const float4 *color1 = ValidateContext::find(node.float4_inputs, "color1");
  const int *interpolation = ValidateContext::find(node.int_inputs, "interpolation");
  const int *num_intervals = ValidateContext::find(node.int_inputs, "num_intervals");
  if (!color1 || !interpolation || !num_intervals) {
    return nan_float4();
  }
  float4 value = *color1;
  const float x = ramp_literal_factor(node);
  for (int interval = 1; interval <= 9; interval++) {
    const float *interval1 = ValidateContext::find(node.inputs,
                                                   "interval" + std::to_string(interval));
    const float *interval2 = ValidateContext::find(node.inputs,
                                                   "interval" + std::to_string(interval + 1));
    const float4 *gradient_color1 = ValidateContext::find(node.float4_inputs,
                                                          "color" + std::to_string(interval));
    const float4 *gradient_color2 = ValidateContext::find(node.float4_inputs,
                                                          "color" + std::to_string(interval + 1));
    if (!interval1 || !interval2 || !gradient_color1 || !gradient_color2) {
      return nan_float4();
    }
    Node gradient;
    gradient.inputs["x"] = x;
    gradient.inputs["interval1"] = *interval1;
    gradient.inputs["interval2"] = *interval2;
    gradient.int_inputs["interpolation"] = *interpolation;
    gradient.int_inputs["interval_num"] = interval;
    gradient.int_inputs["num_intervals"] = *num_intervals;
    gradient.float4_inputs["prev_color"] = value;
    gradient.float4_inputs["color1"] = *gradient_color1;
    gradient.float4_inputs["color2"] = *gradient_color2;
    value = ramp_gradient_literal_value(gradient);
  }
  return value;
}

/* ND_ramp with a connected texcoord: an exact math-node expansion of
 * stdlib_ng.mtlx NG_ramp / NG_ramp_gradient with the literal type,
 * interpolation, num_intervals, intervals and colors folded in:
 *   x = ramp_type_selector(texcoord)            (standard/radial/circular/box)
 *   per active interval k (interval_num < num_intervals):
 *     linear: t = remap(clamp(x, i1, i2), i1, i2, 0, 1) = (clamp - i1) / (i2 - i1)
 *     smooth: t = mx_smoothstep_float(x, i1, i2) = s*s*(3 - 2s), s = clamp((x-i1)/(i2-i1))
 *     grad  = mix(c1, c2, t) = c1*(1-t) + c2*t ; step: grad = i2 > x ? c1 : c2
 *     value = x > i1 ? grad : value
 * Two-way selects with a 0/1 gate g are a*g + b*(1-g), exact for finite a, b.
 * Inactive gradients (interval_num >= num_intervals) return prev_color and
 * are omitted. The texcoord socket is wired in the connect pass. Controls
 * were admitted by validate_ramp(); a missing one is unreachable and returns
 * nullptr, which the create handler turns into a lowering failure. */
ShaderNode *add_dynamic_ramp_lowering_nodes(
    const Node &node, ShaderGraph *graph, unordered_map<string, ShaderNode *> &lowered_nodes)
{
  int counter = 0;
  const auto math = [&](const NodeMathType type,
                        ShaderOutput *a,
                        const float a_value,
                        ShaderOutput *b,
                        const float b_value) -> ShaderOutput * {
    MathNode *created = graph->create_node<MathNode>();
    created->name = node.name + ".ramp" + std::to_string(counter++);
    created->set_math_type(type);
    created->set_value1(a_value);
    created->set_value2(b_value);
    if (a) {
      graph->connect(a, created->input("Value1"));
    }
    if (b) {
      graph->connect(b, created->input("Value2"));
    }
    lowered_nodes.emplace(created->name, created);
    return created->output("Value");
  };
  const int *type_value = ValidateContext::find(node.int_inputs, "type");
  const int *interpolation_value = ValidateContext::find(node.int_inputs, "interpolation");
  const int *num_intervals_value = ValidateContext::find(node.int_inputs, "num_intervals");
  const float4 *color1_value = ValidateContext::find(node.float4_inputs, "color1");
  if (!type_value || !interpolation_value || !num_intervals_value || !color1_value) {
    return nullptr;
  }
  SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
  separate->name = node.name + ".ramp.texcoord";
  lowered_nodes.emplace(separate->name, separate);
  ShaderOutput *u = separate->output("X");
  ShaderOutput *v = separate->output("Y");
  ShaderOutput *x = u;
  const int type = *type_value;
  if (type != 0) {
    /* subtract_half: texcoord - 0.5 */
    ShaderOutput *dx = math(NODE_MATH_SUBTRACT, u, 0.0f, nullptr, 0.5f);
    ShaderOutput *dy = math(NODE_MATH_SUBTRACT, v, 0.0f, nullptr, 0.5f);
    if (type == 1) {
      /* radial: atan2(iny = dx, inx = dy) / 6.28319 + 0.5 */
      ShaderOutput *angle = math(NODE_MATH_ARCTAN2, dx, 0.0f, dy, 0.0f);
      x = math(NODE_MATH_ADD,
               math(NODE_MATH_DIVIDE, angle, 0.0f, nullptr, 6.28319f),
               0.0f,
               nullptr,
               0.5f);
    }
    else if (type == 2) {
      /* circular: magnitude((texcoord - 0.5) * 1.414) */
      ShaderOutput *sx = math(NODE_MATH_MULTIPLY, dx, 0.0f, nullptr, 1.414f);
      ShaderOutput *sy = math(NODE_MATH_MULTIPLY, dy, 0.0f, nullptr, 1.414f);
      ShaderOutput *sum = math(NODE_MATH_ADD,
                               math(NODE_MATH_MULTIPLY, sx, 0.0f, sx, 0.0f),
                               0.0f,
                               math(NODE_MATH_MULTIPLY, sy, 0.0f, sy, 0.0f),
                               0.0f);
      x = math(NODE_MATH_SQRT, sum, 0.0f, nullptr, 0.0f);
    }
    else {
      /* box: |d|.x > |d|.y ? 2|d|.x : 2|d|.y */
      ShaderOutput *ax = math(NODE_MATH_ABSOLUTE, dx, 0.0f, nullptr, 0.0f);
      ShaderOutput *ay = math(NODE_MATH_ABSOLUTE, dy, 0.0f, nullptr, 0.0f);
      ShaderOutput *gate = math(NODE_MATH_GREATER_THAN, ax, 0.0f, ay, 0.0f);
      ShaderOutput *x2 = math(NODE_MATH_MULTIPLY, ax, 0.0f, nullptr, 2.0f);
      ShaderOutput *y2 = math(NODE_MATH_MULTIPLY, ay, 0.0f, nullptr, 2.0f);
      ShaderOutput *not_gate = math(NODE_MATH_SUBTRACT, nullptr, 1.0f, gate, 0.0f);
      x = math(NODE_MATH_ADD,
               math(NODE_MATH_MULTIPLY, x2, 0.0f, gate, 0.0f),
               0.0f,
               math(NODE_MATH_MULTIPLY, y2, 0.0f, not_gate, 0.0f),
               0.0f);
    }
  }
  const auto component = [](const float4 &c, const int channel) {
    return channel == 0 ? c.x : channel == 1 ? c.y : channel == 2 ? c.z : c.w;
  };
  const int interpolation = *interpolation_value;
  const int num_intervals = *num_intervals_value;
  ShaderOutput *value[4] = {nullptr, nullptr, nullptr, nullptr};
  float value_literal[4];
  const float4 color1 = *color1_value;
  for (int channel = 0; channel < 4; channel++) {
    value_literal[channel] = component(color1, channel);
  }
  for (int k = 1; k <= 9 && k < num_intervals; k++) {
    const float *i1_value = ValidateContext::find(node.inputs, "interval" + std::to_string(k));
    const float *i2_value = ValidateContext::find(node.inputs, "interval" + std::to_string(k + 1));
    const float4 *c1_value = ValidateContext::find(node.float4_inputs,
                                                   "color" + std::to_string(k));
    const float4 *c2_value = ValidateContext::find(node.float4_inputs,
                                                   "color" + std::to_string(k + 1));
    if (!i1_value || !i2_value || !c1_value || !c2_value) {
      return nullptr;
    }
    const float i1 = *i1_value;
    const float i2 = *i2_value;
    const float4 c1 = *c1_value;
    const float4 c2 = *c2_value;
    /* ifgreater3: x > interval1 */
    ShaderOutput *active = math(NODE_MATH_GREATER_THAN, x, 0.0f, nullptr, i1);
    ShaderOutput *inactive = math(NODE_MATH_SUBTRACT, nullptr, 1.0f, active, 0.0f);
    ShaderOutput *t = nullptr;
    ShaderOutput *not_t = nullptr;
    if (interpolation == 2) {
      /* step_ifgreater: interval2 > x ? color1 : color2 */
      t = math(NODE_MATH_GREATER_THAN, nullptr, i2, x, 0.0f);
    }
    else if (interpolation == 1) {
      ShaderOutput *s0 = math(NODE_MATH_DIVIDE,
                              math(NODE_MATH_SUBTRACT, x, 0.0f, nullptr, i1),
                              0.0f,
                              nullptr,
                              i2 - i1);
      ShaderOutput *s = math(NODE_MATH_MINIMUM,
                             math(NODE_MATH_MAXIMUM, s0, 0.0f, nullptr, 0.0f),
                             0.0f,
                             nullptr,
                             1.0f);
      ShaderOutput *three_minus = math(NODE_MATH_SUBTRACT,
                                       nullptr,
                                       3.0f,
                                       math(NODE_MATH_MULTIPLY, nullptr, 2.0f, s, 0.0f),
                                       0.0f);
      t = math(
          NODE_MATH_MULTIPLY, math(NODE_MATH_MULTIPLY, s, 0.0f, s, 0.0f), 0.0f, three_minus, 0.0f);
    }
    else {
      ShaderOutput *clamped = math(
          NODE_MATH_MINIMUM, math(NODE_MATH_MAXIMUM, x, 0.0f, nullptr, i1), 0.0f, nullptr, i2);
      t = math(NODE_MATH_DIVIDE,
               math(NODE_MATH_SUBTRACT, clamped, 0.0f, nullptr, i1),
               0.0f,
               nullptr,
               i2 - i1);
    }
    not_t = math(NODE_MATH_SUBTRACT, nullptr, 1.0f, t, 0.0f);
    for (int channel = 0; channel < 4; channel++) {
      ShaderOutput *gradient;
      if (interpolation == 2) {
        /* t is the 0/1 gate (interval2 > x) selecting color1. */
        gradient = math(NODE_MATH_ADD,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c1, channel), t, 0.0f),
                        0.0f,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c2, channel), not_t, 0.0f),
                        0.0f);
      }
      else {
        /* mix3: mix(bg = color1, fg = color2, t) = color1 * (1 - t) + color2 * t */
        gradient = math(NODE_MATH_ADD,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c1, channel), not_t, 0.0f),
                        0.0f,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c2, channel), t, 0.0f),
                        0.0f);
      }
      ShaderOutput *previous = value[channel];
      value[channel] = math(
          NODE_MATH_ADD,
          math(NODE_MATH_MULTIPLY, gradient, 0.0f, active, 0.0f),
          0.0f,
          math(NODE_MATH_MULTIPLY, previous, value_literal[channel], inactive, 0.0f),
          0.0f);
    }
  }
  CombineColorNode *color = graph->create_node<CombineColorNode>();
  color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  color->set_r(value_literal[0]);
  color->set_g(value_literal[1]);
  color->set_b(value_literal[2]);
  static const char *channels[] = {"Red", "Green", "Blue"};
  for (int channel = 0; channel < 3; channel++) {
    if (value[channel]) {
      graph->connect(value[channel], color->input(channels[channel]));
    }
  }
  /* Alpha: a pass-through ADD (+0) so ".Alpha" always exposes "Value". */
  MathNode *alpha = graph->create_node<MathNode>();
  alpha->name = node.name + ".Alpha";
  alpha->set_math_type(NODE_MATH_ADD);
  alpha->set_value1(value_literal[3]);
  alpha->set_value2(0.0f);
  if (value[3]) {
    graph->connect(value[3], alpha->input("Value1"));
  }
  lowered_nodes.emplace(alpha->name, alpha);
  return color;
}

/* ND_ramp_gradient with a connected x: an exact math-node expansion of
 * stdlib_ng.mtlx NG_ramp_gradient with the literal controls folded (same
 * operation order as ramp_gradient_literal_value):
 *   interval_num >= num_intervals -> prev_color (x unused)
 *   active = x > interval1 ; out = grad * active + prev_color * (1 - active)
 *   interpolation >= 3: grad = (0,0,0,0) (unconnected switch inputs)
 *   step (2):   grad = interval2 > x ? color1 : color2
 *   smooth (1): t = s*s*(3-2s), s = clamp((x-i1)/(i2-i1), 0, 1) for i1 < i2;
 *               for i1 >= i2 every active x is >= i2, so t = 1
 *   linear (0): t = (min(max(x, i1), i2) - i1) / (i2 - i1) for i1 < i2;
 *               for i1 > i2 the clamp is i2, so t = 1 (i1 == i2 is refused)
 *   grad = color1 * (1 - t) + color2 * t
 * Two-way selects with a 0/1 gate g are a*g + b*(1-g), exact for finite a, b.
 * The x link is wired into "<node>.ramp_gradient.x" in the connect pass.
 * Controls were admitted by validate_ramp_gradient(); a missing one is
 * unreachable and returns nullptr, which the create handler turns into a
 * lowering failure. */
ShaderNode *add_dynamic_ramp_gradient_lowering_nodes(
    const Node &node, ShaderGraph *graph, unordered_map<string, ShaderNode *> &lowered_nodes)
{
  int counter = 0;
  const auto math = [&](const NodeMathType type,
                        ShaderOutput *a,
                        const float a_value,
                        ShaderOutput *b,
                        const float b_value) -> ShaderOutput * {
    MathNode *created = graph->create_node<MathNode>();
    created->name = node.name + ".ramp_gradient" + std::to_string(counter++);
    created->set_math_type(type);
    created->set_value1(a_value);
    created->set_value2(b_value);
    if (a) {
      graph->connect(a, created->input("Value1"));
    }
    if (b) {
      graph->connect(b, created->input("Value2"));
    }
    lowered_nodes.emplace(created->name, created);
    return created->output("Value");
  };
  const float *i1_value = ValidateContext::find(node.inputs, "interval1");
  const float *i2_value = ValidateContext::find(node.inputs, "interval2");
  const int *interpolation_value = ValidateContext::find(node.int_inputs, "interpolation");
  const int *interval_num_value = ValidateContext::find(node.int_inputs, "interval_num");
  const int *num_intervals_value = ValidateContext::find(node.int_inputs, "num_intervals");
  const float4 *previous_value = ValidateContext::find(node.float4_inputs, "prev_color");
  const float4 *c1_value = ValidateContext::find(node.float4_inputs, "color1");
  const float4 *c2_value = ValidateContext::find(node.float4_inputs, "color2");
  if (!i1_value || !i2_value || !interpolation_value || !interval_num_value ||
      !num_intervals_value || !previous_value || !c1_value || !c2_value)
  {
    return nullptr;
  }
  MathNode *x_node = graph->create_node<MathNode>();
  x_node->name = node.name + ".ramp_gradient.x";
  x_node->set_math_type(NODE_MATH_ADD);
  x_node->set_value1(0.0f);
  x_node->set_value2(0.0f);
  lowered_nodes.emplace(x_node->name, x_node);
  ShaderOutput *x = x_node->output("Value");
  const auto component = [](const float4 &c, const int channel) {
    return channel == 0 ? c.x : channel == 1 ? c.y : channel == 2 ? c.z : c.w;
  };
  const float i1 = *i1_value;
  const float i2 = *i2_value;
  const int interpolation = *interpolation_value;
  const float4 previous = *previous_value;
  const float4 c1 = *c1_value;
  const float4 c2 = *c2_value;
  ShaderOutput *value[4] = {nullptr, nullptr, nullptr, nullptr};
  float value_literal[4];
  for (int channel = 0; channel < 4; channel++) {
    value_literal[channel] = component(previous, channel);
  }
  if (*interval_num_value < *num_intervals_value) {
    ShaderOutput *active = math(NODE_MATH_GREATER_THAN, x, 0.0f, nullptr, i1);
    ShaderOutput *inactive = math(NODE_MATH_SUBTRACT, nullptr, 1.0f, active, 0.0f);
    ShaderOutput *t = nullptr;
    if (interpolation == 2) {
      /* t is the 0/1 gate (interval2 > x) selecting color1. */
      t = math(NODE_MATH_GREATER_THAN, nullptr, i2, x, 0.0f);
    }
    else if (interpolation == 1 && i1 < i2) {
      ShaderOutput *s0 = math(NODE_MATH_DIVIDE,
                              math(NODE_MATH_SUBTRACT, x, 0.0f, nullptr, i1),
                              0.0f,
                              nullptr,
                              i2 - i1);
      ShaderOutput *s = math(NODE_MATH_MINIMUM,
                             math(NODE_MATH_MAXIMUM, s0, 0.0f, nullptr, 0.0f),
                             0.0f,
                             nullptr,
                             1.0f);
      ShaderOutput *three_minus = math(NODE_MATH_SUBTRACT,
                                       nullptr,
                                       3.0f,
                                       math(NODE_MATH_MULTIPLY, nullptr, 2.0f, s, 0.0f),
                                       0.0f);
      t = math(
          NODE_MATH_MULTIPLY, math(NODE_MATH_MULTIPLY, s, 0.0f, s, 0.0f), 0.0f, three_minus, 0.0f);
    }
    else if (interpolation == 0 && i1 < i2) {
      ShaderOutput *clamped = math(
          NODE_MATH_MINIMUM, math(NODE_MATH_MAXIMUM, x, 0.0f, nullptr, i1), 0.0f, nullptr, i2);
      t = math(NODE_MATH_DIVIDE,
               math(NODE_MATH_SUBTRACT, clamped, 0.0f, nullptr, i1),
               0.0f,
               nullptr,
               i2 - i1);
    }
    ShaderOutput *not_t = t ? math(NODE_MATH_SUBTRACT, nullptr, 1.0f, t, 0.0f) : nullptr;
    for (int channel = 0; channel < 4; channel++) {
      ShaderOutput *gradient = nullptr;
      float gradient_literal = 0.0f;
      if (interpolation >= 3) {
        gradient_literal = 0.0f;
      }
      else if (!t) {
        /* t == 1 for every active x: color2. */
        gradient_literal = component(c2, channel);
      }
      else if (interpolation == 2) {
        gradient = math(NODE_MATH_ADD,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c1, channel), t, 0.0f),
                        0.0f,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c2, channel), not_t, 0.0f),
                        0.0f);
      }
      else {
        gradient = math(NODE_MATH_ADD,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c1, channel), not_t, 0.0f),
                        0.0f,
                        math(NODE_MATH_MULTIPLY, nullptr, component(c2, channel), t, 0.0f),
                        0.0f);
      }
      value[channel] = math(
          NODE_MATH_ADD,
          math(NODE_MATH_MULTIPLY, gradient, gradient_literal, active, 0.0f),
          0.0f,
          math(NODE_MATH_MULTIPLY, nullptr, value_literal[channel], inactive, 0.0f),
          0.0f);
    }
  }
  CombineColorNode *color = graph->create_node<CombineColorNode>();
  color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  color->set_r(value_literal[0]);
  color->set_g(value_literal[1]);
  color->set_b(value_literal[2]);
  static const char *channels[] = {"Red", "Green", "Blue"};
  for (int channel = 0; channel < 3; channel++) {
    if (value[channel]) {
      graph->connect(value[channel], color->input(channels[channel]));
    }
  }
  /* Alpha: a pass-through ADD (+0) so ".Alpha" always exposes "Value". */
  MathNode *alpha = graph->create_node<MathNode>();
  alpha->name = node.name + ".Alpha";
  alpha->set_math_type(NODE_MATH_ADD);
  alpha->set_value1(value_literal[3]);
  alpha->set_value2(0.0f);
  if (value[3]) {
    graph->connect(value[3], alpha->input("Value1"));
  }
  lowered_nodes.emplace(alpha->name, alpha);
  return color;
}

/* Replaces this family's validate() chain branches in graph.cpp. The guarded
 * raw map reads of the originals became checked ctx.find() pointers;
 * everything else is each branch body unchanged. */

bool validate_ramp(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto texcoord = node.vector2_inputs.find("texcoord");
  /* texcoord: finite literal XOR Vector2 link (the per-pixel route). */
  const auto texcoord_link = node.links.find("texcoord");
  const int *type = ctx.find(node.int_inputs, "type");
  const int *interpolation = ctx.find(node.int_inputs, "interpolation");
  const int *num_intervals = ctx.find(node.int_inputs, "num_intervals");
  if (output == node.outputs.end() || output->second != Type::Color4 ||
      node.outputs.size() != 1 ||
      (texcoord == node.vector2_inputs.end()) == (texcoord_link == node.links.end()) ||
      (texcoord != node.vector2_inputs.end() && !ctx.finite(texcoord->second)) ||
      (texcoord_link != node.links.end() &&
       !ctx.valid_link(texcoord_link->second, Type::Vector2)) ||
      node.links.size() != size_t(texcoord_link != node.links.end()) ||
      node.inputs.size() != 10 || node.int_inputs.size() != 3 ||
      node.float4_inputs.size() != 10 ||
      node.vector2_inputs.size() != size_t(texcoord != node.vector2_inputs.end()) ||
      !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty() || type == nullptr || *type < 0 || *type > 3 ||
      interpolation == nullptr || *interpolation < 0 || *interpolation > 2 ||
      num_intervals == nullptr || *num_intervals < 2 || *num_intervals > 10)
  {
    return false;
  }
  for (int index = 1; index <= 10; index++) {
    const string interval_name = "interval" + std::to_string(index);
    const string color_name = "color" + std::to_string(index);
    const float *interval = ctx.find(node.inputs, interval_name);
    const float4 *color = ctx.find(node.float4_inputs, color_name);
    if (interval == nullptr || !std::isfinite(*interval) || color == nullptr ||
        !color4_has_finite_components(*color))
    {
      return false;
    }
    /* The per-pixel route (linked texcoord) assumes increasing active
     * intervals; the static route evaluates NG_ramp exactly for any
     * order and only refuses a NaN result. */
    if (texcoord_link != node.links.end() && index < *num_intervals) {
      const float *next_interval = ctx.find(node.inputs,
                                            "interval" + std::to_string(index + 1));
      if (next_interval == nullptr || *interval >= *next_interval) {
        return false;
      }
    }
  }
  if (texcoord_link == node.links.end() && !ctx.finite(ramp_literal_value(node))) {
    return false;
  }
  return true;
}

bool validate_ramp_gradient(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto valid_float = [&](const char *name) {
    const auto value = node.inputs.find(name);
    return value != node.inputs.end() && std::isfinite(value->second);
  };
  const auto valid_int = [&](const char *name) {
    return node.int_inputs.find(name) != node.int_inputs.end();
  };
  const auto valid_color4 = [&](const char *name) {
    const auto value = node.float4_inputs.find(name);
    return value != node.float4_inputs.end() && ctx.finite(value->second);
  };
  /* x is a finite literal XOR a Float link (per-pixel route). */
  const auto x_link = node.links.find("x");
  const bool linked_x = x_link != node.links.end();
  const int *interpolation = ctx.find(node.int_inputs, "interpolation");
  const int *interval_num = ctx.find(node.int_inputs, "interval_num");
  const int *num_intervals = ctx.find(node.int_inputs, "num_intervals");
  const float *interval1 = ctx.find(node.inputs, "interval1");
  const float *interval2 = ctx.find(node.inputs, "interval2");
  if (linked_x &&
      (node.inputs.contains("x") || node.links.size() != 1 ||
       !ctx.valid_link(x_link->second, Type::Float) ||
       !valid_float("interval1") || !valid_float("interval2") || !valid_int("interpolation") ||
       !valid_int("interval_num") || !valid_int("num_intervals") || node.inputs.size() != 2 ||
       /* linear with interval1 == interval2 is 0/0 = NaN wherever x > interval1 */
       (interpolation != nullptr && *interpolation == 0 && interval_num != nullptr &&
        num_intervals != nullptr && *interval_num < *num_intervals && interval1 != nullptr &&
        interval2 != nullptr && *interval1 == *interval2)))
  {
    return false;
  }
  if (output == node.outputs.end() || output->second != Type::Color4 ||
      (!linked_x && !valid_float("x")) || !valid_float("interval1") ||
      !valid_float("interval2") || !valid_int("interpolation") || !valid_int("interval_num") ||
      !valid_int("num_intervals") || !valid_color4("color1") || !valid_color4("color2") ||
      !valid_color4("prev_color") || node.inputs.size() != (linked_x ? 2u : 3u) ||
      node.int_inputs.size() != 3 || node.float4_inputs.size() != 3 ||
      node.outputs.size() != 1 || node.links.size() != size_t(linked_x) ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      /* Any interval order / interpolation is MaterialX-defined except
       * linear with interval1 == interval2 (0/0 = NaN). */
      (!linked_x && !ctx.finite(ramp_gradient_literal_value(node))))
  {
    return false;
  }
  return true;
}

bool validate_color_ramp(const Node &node, const ValidateContext &ctx)
{
  const bool color4 = is_color4_ramp(node.nodedef);
  const bool top_to_bottom = node.nodedef == ramptb_color3_id ||
                             node.nodedef == ramptb_color4_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const auto first_color3 = node.color3_inputs.find(first_name);
  const auto second_color3 = node.color3_inputs.find(second_name);
  const auto first_color4 = node.float4_inputs.find(first_name);
  const auto second_color4 = node.float4_inputs.find(second_name);
  const auto first_link = node.links.find(first_name);
  const auto second_link = node.links.find(second_name);
  /* texcoord: link XOR vector2 literal (defaultgeomprop="UV0"). */
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const bool texcoord_link = texcoord_link_value != nullptr;
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const auto output = node.outputs.find("out");
  if ((color4 ?
           ((first_color4 != node.float4_inputs.end() &&
             !color4_has_finite_components(first_color4->second)) ||
            (second_color4 != node.float4_inputs.end() &&
             !color4_has_finite_components(second_color4->second)) ||
            (first_link != node.links.end() &&
             !ctx.valid_link(first_link->second, Type::Color4)) ||
            (second_link != node.links.end() &&
             !ctx.valid_link(second_link->second, Type::Color4)) ||
            (first_color4 != node.float4_inputs.end() && first_link != node.links.end()) ||
            (second_color4 != node.float4_inputs.end() && second_link != node.links.end())) :
           (first_color3 == node.color3_inputs.end() ||
            second_color3 == node.color3_inputs.end())) ||
      texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      output == node.outputs.end() ||
      output->second != (color4 ? Type::Color4 : Type::Color3) ||
      node.color3_inputs.size() != (color4 ? 0 : 2) ||
      node.float4_inputs.size() > (color4 ? 2 : 0) ||
      node.links.size() != size_t(texcoord_link) +
                               size_t(color4 && first_link != node.links.end()) +
                               size_t(color4 && second_link != node.links.end()) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
      node.vector2_inputs.size() != size_t(texcoord_literal) || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_vector_ramp(const Node &node, const ValidateContext &ctx)
{
  const bool vector2 = is_vector2_ramp(node.nodedef);
  const bool vector4 = is_vector4_ramp(node.nodedef);
  const bool top_to_bottom = node.nodedef == ramptb_vector2_id ||
                             node.nodedef == ramptb_vector3_id ||
                             node.nodedef == ramptb_vector4_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const auto first_vector2 = node.vector2_inputs.find(first_name);
  const auto second_vector2 = node.vector2_inputs.find(second_name);
  const auto first_vector3 = node.vector3_inputs.find(first_name);
  const auto second_vector3 = node.vector3_inputs.find(second_name);
  const auto first_vector4 = node.vector4_inputs.find(first_name);
  const auto second_vector4 = node.vector4_inputs.find(second_name);
  /* texcoord: link XOR vector2 literal (defaultgeomprop="UV0"). */
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const bool texcoord_link = texcoord_link_value != nullptr;
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const auto output = node.outputs.find("out");
  if ((vector2 ?
           (first_vector2 == node.vector2_inputs.end() ||
            second_vector2 == node.vector2_inputs.end() ||
            !ctx.finite(first_vector2->second) || !ctx.finite(second_vector2->second)) :
       vector4 ?
           (first_vector4 == node.vector4_inputs.end() ||
            second_vector4 == node.vector4_inputs.end() ||
            !ctx.finite(first_vector4->second) || !ctx.finite(second_vector4->second)) :
           (first_vector3 == node.vector3_inputs.end() ||
            second_vector3 == node.vector3_inputs.end() ||
            !ctx.finite(first_vector3->second) || !ctx.finite(second_vector3->second))) ||
      texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      output == node.outputs.end() ||
      output->second != (vector2 ? Type::Vector2 :
                         vector4 ? Type::Vector4 :
                                   Type::Vector3) ||
      node.outputs.size() != 1 || node.links.size() != size_t(texcoord_link) ||
      !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() ||
      node.vector2_inputs.size() != size_t(texcoord_literal) + (vector2 ? 2 : 0) ||
      node.vector3_inputs.size() != (!vector2 && !vector4 ? 2 : 0) ||
      node.vector4_inputs.size() != (vector4 ? 2 : 0) || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_ramp4(const Node &node, const ValidateContext &ctx)
{
  const Type value_type = is_scalar_ramp4(node.nodedef)  ? Type::Float :
                          is_color3_ramp4(node.nodedef)  ? Type::Color3 :
                          is_color4_ramp4(node.nodedef)  ? Type::Color4 :
                          is_vector2_ramp4(node.nodedef) ? Type::Vector2 :
                          is_vector3_ramp4(node.nodedef) ? Type::Vector3 :
                                                           Type::Vector4;
  const auto finite_literal = [&](const char *name) {
    switch (value_type) {
      case Type::Float: {
        const float *value = ctx.find(node.inputs, name);
        return value != nullptr && std::isfinite(*value);
      }
      case Type::Color3: {
        const float3 *value = ctx.find(node.color3_inputs, name);
        return value != nullptr && ctx.finite(*value);
      }
      case Type::Color4: {
        const float4 *value = ctx.find(node.float4_inputs, name);
        return value != nullptr && color4_has_finite_components(*value);
      }
      case Type::Vector2: {
        const float2 *value = ctx.find(node.vector2_inputs, name);
        return value != nullptr && ctx.finite(*value);
      }
      case Type::Vector3: {
        const float3 *value = ctx.find(node.vector3_inputs, name);
        return value != nullptr && ctx.finite(*value);
      }
      default: {
        const float4 *value = ctx.find(node.vector4_inputs, name);
        return value != nullptr && ctx.finite(*value);
      }
    }
  };
  /* texcoord: link XOR vector2 literal (defaultgeomprop="UV0"). */
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const bool texcoord_link = texcoord_link_value != nullptr;
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const auto output = node.outputs.find("out");
  if (!finite_literal("valuetl") || !finite_literal("valuetr") || !finite_literal("valuebl") ||
      !finite_literal("valuebr") || texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      output == node.outputs.end() || output->second != value_type ||
      node.outputs.size() != 1 || node.links.size() != size_t(texcoord_link) ||
      !node.int_inputs.empty() || !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      node.inputs.size() != (value_type == Type::Float ? 4 : 0) ||
      node.color3_inputs.size() != (value_type == Type::Color3 ? 4 : 0) ||
      node.float4_inputs.size() != (value_type == Type::Color4 ? 4 : 0) ||
      node.vector2_inputs.size() !=
          size_t(texcoord_literal) + (value_type == Type::Vector2 ? 4 : 0) ||
      node.vector3_inputs.size() != (value_type == Type::Vector3 ? 4 : 0) ||
      node.vector4_inputs.size() != (value_type == Type::Vector4 ? 4 : 0))
  {
    return false;
  }
  return true;
}

bool validate_scalar_ramp(const Node &node, const ValidateContext &ctx)
{
  const bool top_to_bottom = node.nodedef == ramptb_float_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const auto first = node.inputs.find(first_name);
  const auto second = node.inputs.find(second_name);
  /* texcoord is legal as a link OR as a vector2 literal -- MaterialX gives
   * it defaultgeomprop="UV0", so literal authoring is the common case.
   * Accept exactly one of the two, never both and never neither. */
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const bool texcoord_link = texcoord_link_value != nullptr;
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const auto output = node.outputs.find("out");
  if (first == node.inputs.end() || second == node.inputs.end() ||
      !std::isfinite(first->second) || !std::isfinite(second->second) ||
      texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      output == node.outputs.end() || output->second != Type::Float ||
      node.inputs.size() != 2 || node.links.size() != size_t(texcoord_link) ||
      node.vector2_inputs.size() != size_t(texcoord_literal) || node.outputs.size() != 1 ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* Replaces this family's lower_nodes() creation-pass branches in graph.cpp.
 * The raw map reads of the originals became checked ctx.find()/require()
 * pointers; branches that relied on the creation pass's shared
 * name-and-register tail perform it explicitly; the node networks are
 * otherwise each branch unchanged. */

bool lower_create_vector_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool vector2 = is_vector2_ramp(node.nodedef);
  const bool vector4 = is_vector4_ramp(node.nodedef);
  const bool top_to_bottom = node.nodedef == ramptb_vector2_id ||
                             node.nodedef == ramptb_vector3_id ||
                             node.nodedef == ramptb_vector4_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  MixVectorNode *mix = graph->create_node<MixVectorNode>();
  mix->set_use_clamp(true);
  if (vector2) {
    const float2 *first = ctx.require(node.vector2_inputs, first_name, node, "input");
    const float2 *second = ctx.require(node.vector2_inputs, second_name, node, "input");
    if (first == nullptr || second == nullptr) {
      return false;
    }
    mix->set_a(make_float3(first->x, first->y, 0.0f));
    mix->set_b(make_float3(second->x, second->y, 0.0f));
  }
  else if (vector4) {
    const float4 *first = ctx.require(node.vector4_inputs, first_name, node, "input");
    const float4 *second = ctx.require(node.vector4_inputs, second_name, node, "input");
    if (first == nullptr || second == nullptr) {
      return false;
    }
    mix->set_a(make_float3(first->x, first->y, first->z));
    mix->set_b(make_float3(second->x, second->y, second->z));
    MathNode *w_delta = graph->create_node<MathNode>();
    w_delta->name = node.name + ".W.delta";
    w_delta->set_math_type(NODE_MATH_SUBTRACT);
    w_delta->set_value1(second->w);
    w_delta->set_value2(first->w);
    MathNode *w_product = graph->create_node<MathNode>();
    w_product->name = node.name + ".W.product";
    w_product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *w_sum = graph->create_node<MathNode>();
    w_sum->name = node.name + ".W";
    w_sum->set_math_type(NODE_MATH_ADD);
    w_sum->set_value1(first->w);
    lowered_nodes.emplace(w_delta->name, w_delta);
    lowered_nodes.emplace(w_product->name, w_product);
    lowered_nodes.emplace(w_sum->name, w_sum);
  }
  else {
    const float3 *first = ctx.require(node.vector3_inputs, first_name, node, "input");
    const float3 *second = ctx.require(node.vector3_inputs, second_name, node, "input");
    if (first == nullptr || second == nullptr) {
      return false;
    }
    mix->set_a(*first);
    mix->set_b(*second);
  }
  SeparateXYZNode *coordinate = graph->create_node<SeparateXYZNode>();
  coordinate->name = node.name + ".coordinate";
  /* Seed a literal texcoord; the connect pass only wires this socket when
   * texcoord was a LINK. */
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate->set_vector(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  ClampNode *clamp = graph->create_node<ClampNode>();
  clamp->name = node.name + ".factor";
  clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  clamp->set_min(0.0f);
  clamp->set_max(1.0f);
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(clamp->name, clamp);
  mix->name = node.name;
  lowered_nodes.emplace(node.name, mix);
  return true;
}

bool lower_create_ramp4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const Type value_type = is_scalar_ramp4(node.nodedef)  ? Type::Float :
                          is_color3_ramp4(node.nodedef)  ? Type::Color3 :
                          is_color4_ramp4(node.nodedef)  ? Type::Color4 :
                          is_vector2_ramp4(node.nodedef) ? Type::Vector2 :
                          is_vector3_ramp4(node.nodedef) ? Type::Vector3 :
                                                           Type::Vector4;
  /* The corner reads below were admitted by validate_ramp4(); a missing
   * corner is unreachable and reads as zero instead of the out-of-range
   * throw the original raw map access would have turned into a renderer
   * abort. */
  const auto scalar_value = [&](const char *name, const char *channel = "X") {
    if (value_type == Type::Float) {
      const float *value = ctx.find(node.inputs, name);
      return value ? *value : 0.0f;
    }
    if (value_type == Type::Color3) {
      const float3 *value = ctx.find(node.color3_inputs, name);
      const float3 v = value ? *value : zero_float3();
      return channel[0] == 'R' ? v.x : channel[0] == 'G' ? v.y : v.z;
    }
    if (value_type == Type::Color4) {
      const float4 *value = ctx.find(node.float4_inputs, name);
      return color4_channel_value(value ? *value : zero_float4(), channel);
    }
    if (value_type == Type::Vector2) {
      const float2 *value = ctx.find(node.vector2_inputs, name);
      const float2 v = value ? *value : zero_float2();
      return channel[0] == 'X' ? v.x : v.y;
    }
    if (value_type == Type::Vector3) {
      const float3 *value = ctx.find(node.vector3_inputs, name);
      const float3 v = value ? *value : zero_float3();
      return channel[0] == 'X' ? v.x : channel[0] == 'Y' ? v.y : v.z;
    }
    const float4 *value = ctx.find(node.vector4_inputs, name);
    return vector4_channel_value(value ? *value : zero_float4(), channel);
  };
  const auto vector_value = [&](const char *name) {
    if (value_type == Type::Vector2) {
      const float2 *value = ctx.find(node.vector2_inputs, name);
      const float2 v = value ? *value : zero_float2();
      return make_float3(v.x, v.y, 0.0f);
    }
    if (value_type == Type::Vector3) {
      const float3 *value = ctx.find(node.vector3_inputs, name);
      return value ? *value : zero_float3();
    }
    const float4 *value = ctx.find(node.vector4_inputs, name);
    const float4 v = value ? *value : zero_float4();
    return make_float3(v.x, v.y, v.z);
  };
  const auto color_value = [&](const char *name) {
    if (value_type == Type::Color3) {
      const float3 *value = ctx.find(node.color3_inputs, name);
      return value ? *value : zero_float3();
    }
    const float4 *value = ctx.find(node.float4_inputs, name);
    const float4 v = value ? *value : zero_float4();
    return make_float3(v.x, v.y, v.z);
  };
  VectorMathNode *coordinate_minimum = graph->create_node<VectorMathNode>();
  coordinate_minimum->name = node.name + ".coordinate.minimum";
  coordinate_minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
  coordinate_minimum->set_vector2(make_float3(1.0f));
  /* Seed a literal texcoord. ramp4 feeds texcoord into coordinate_minimum's
   * Vector1 (not into `coordinate`, which consumes that node's output), so
   * the seed belongs on the same socket the connect pass would have wired. */
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate_minimum->set_vector1(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  VectorMathNode *coordinate = graph->create_node<VectorMathNode>();
  coordinate->name = node.name + ".coordinate";
  coordinate->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
  coordinate->set_vector2(zero_float3());
  SeparateXYZNode *axis = graph->create_node<SeparateXYZNode>();
  axis->name = node.name + ".axis";
  lowered_nodes.emplace(coordinate_minimum->name, coordinate_minimum);
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(axis->name, axis);

  ShaderNode *lowered = nullptr;
  if (value_type == Type::Float) {
    for (const auto &[row, left, right] :
         {std::tuple{"top", "valuetl", "valuetr"}, std::tuple{"bottom", "valuebl", "valuebr"}})
    {
      MathNode *delta = graph->create_node<MathNode>();
      delta->name = node.name + "." + row + ".delta";
      delta->set_math_type(NODE_MATH_SUBTRACT);
      delta->set_value1(scalar_value(right));
      delta->set_value2(scalar_value(left));
      MathNode *product = graph->create_node<MathNode>();
      product->name = node.name + "." + row + ".product";
      product->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *sum = graph->create_node<MathNode>();
      sum->name = node.name + "." + row;
      sum->set_math_type(NODE_MATH_ADD);
      sum->set_value1(scalar_value(left));
      lowered_nodes.emplace(delta->name, delta);
      lowered_nodes.emplace(product->name, product);
      lowered_nodes.emplace(sum->name, sum);
    }
    MathNode *delta = graph->create_node<MathNode>();
    delta->name = node.name + ".delta";
    delta->set_math_type(NODE_MATH_SUBTRACT);
    MathNode *product = graph->create_node<MathNode>();
    product->name = node.name + ".product";
    product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *sum = graph->create_node<MathNode>();
    sum->set_math_type(NODE_MATH_ADD);
    lowered_nodes.emplace(delta->name, delta);
    lowered_nodes.emplace(product->name, product);
    lowered = sum;
  }
  else if (value_type == Type::Color3 || value_type == Type::Color4) {
    MixNode *top = graph->create_node<MixNode>();
    top->name = node.name + ".top";
    top->set_mix_type(NODE_MIX_BLEND);
    top->set_color1(color_value("valuetl"));
    top->set_color2(color_value("valuetr"));
    MixNode *bottom = graph->create_node<MixNode>();
    bottom->name = node.name + ".bottom";
    bottom->set_mix_type(NODE_MIX_BLEND);
    bottom->set_color1(color_value("valuebl"));
    bottom->set_color2(color_value("valuebr"));
    MixNode *result = graph->create_node<MixNode>();
    result->set_mix_type(NODE_MIX_BLEND);
    lowered_nodes.emplace(top->name, top);
    lowered_nodes.emplace(bottom->name, bottom);
    lowered = result;
    if (value_type == Type::Color4) {
      for (const auto &[row, left, right] : {std::tuple{"Alpha.top", "valuetl", "valuetr"},
                                             std::tuple{"Alpha.bottom", "valuebl", "valuebr"}})
      {
        MathNode *delta = graph->create_node<MathNode>();
        delta->name = node.name + "." + row + ".delta";
        delta->set_math_type(NODE_MATH_SUBTRACT);
        delta->set_value1(scalar_value(right, "Alpha"));
        delta->set_value2(scalar_value(left, "Alpha"));
        MathNode *product = graph->create_node<MathNode>();
        product->name = node.name + "." + row + ".product";
        product->set_math_type(NODE_MATH_MULTIPLY);
        MathNode *sum = graph->create_node<MathNode>();
        sum->name = node.name + "." + row;
        sum->set_math_type(NODE_MATH_ADD);
        sum->set_value1(scalar_value(left, "Alpha"));
        lowered_nodes.emplace(delta->name, delta);
        lowered_nodes.emplace(product->name, product);
        lowered_nodes.emplace(sum->name, sum);
      }
      MathNode *alpha_delta = graph->create_node<MathNode>();
      alpha_delta->name = node.name + ".Alpha.delta";
      alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *alpha_product = graph->create_node<MathNode>();
      alpha_product->name = node.name + ".Alpha.product";
      alpha_product->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *alpha_sum = graph->create_node<MathNode>();
      alpha_sum->name = node.name + ".Alpha";
      alpha_sum->set_math_type(NODE_MATH_ADD);
      lowered_nodes.emplace(alpha_delta->name, alpha_delta);
      lowered_nodes.emplace(alpha_product->name, alpha_product);
      lowered_nodes.emplace(alpha_sum->name, alpha_sum);
    }
  }
  else {
    MixVectorNode *top = graph->create_node<MixVectorNode>();
    top->name = node.name + ".top";
    top->set_use_clamp(false);
    top->set_a(vector_value("valuetl"));
    top->set_b(vector_value("valuetr"));
    MixVectorNode *bottom = graph->create_node<MixVectorNode>();
    bottom->name = node.name + ".bottom";
    bottom->set_use_clamp(false);
    bottom->set_a(vector_value("valuebl"));
    bottom->set_b(vector_value("valuebr"));
    MixVectorNode *result = graph->create_node<MixVectorNode>();
    result->set_use_clamp(false);
    lowered_nodes.emplace(top->name, top);
    lowered_nodes.emplace(bottom->name, bottom);
    lowered = result;
    if (value_type == Type::Vector4) {
      for (const auto &[row, left, right] : {std::tuple{"W.top", "valuetl", "valuetr"},
                                             std::tuple{"W.bottom", "valuebl", "valuebr"}})
      {
        MathNode *delta = graph->create_node<MathNode>();
        delta->name = node.name + "." + row + ".delta";
        delta->set_math_type(NODE_MATH_SUBTRACT);
        delta->set_value1(scalar_value(right, "W"));
        delta->set_value2(scalar_value(left, "W"));
        MathNode *product = graph->create_node<MathNode>();
        product->name = node.name + "." + row + ".product";
        product->set_math_type(NODE_MATH_MULTIPLY);
        MathNode *sum = graph->create_node<MathNode>();
        sum->name = node.name + "." + row;
        sum->set_math_type(NODE_MATH_ADD);
        sum->set_value1(scalar_value(left, "W"));
        lowered_nodes.emplace(delta->name, delta);
        lowered_nodes.emplace(product->name, product);
        lowered_nodes.emplace(sum->name, sum);
      }
      MathNode *w_delta = graph->create_node<MathNode>();
      w_delta->name = node.name + ".W.delta";
      w_delta->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *w_product = graph->create_node<MathNode>();
      w_product->name = node.name + ".W.product";
      w_product->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *w_sum = graph->create_node<MathNode>();
      w_sum->name = node.name + ".W";
      w_sum->set_math_type(NODE_MATH_ADD);
      lowered_nodes.emplace(w_delta->name, w_delta);
      lowered_nodes.emplace(w_product->name, w_product);
      lowered_nodes.emplace(w_sum->name, w_sum);
    }
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_ramp_color4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (node.nodedef == ramp_id && node.links.contains("texcoord")) {
    lowered = add_dynamic_ramp_lowering_nodes(node, graph, lowered_nodes);
  }
  else if (node.nodedef == ramp_gradient_id && node.links.contains("x")) {
    lowered = add_dynamic_ramp_gradient_lowering_nodes(node, graph, lowered_nodes);
  }
  else {
    const float4 value = node.nodedef == ramp_id ? ramp_literal_value(node) :
                                                   ramp_gradient_literal_value(node);
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    color->set_r(value.x);
    color->set_g(value.y);
    color->set_b(value.z);
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_value(value.w);
    lowered_nodes.emplace(alpha->name, alpha);
    lowered = color;
  }
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): missing ramp control input");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_color_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool color4 = is_color4_ramp(node.nodedef);
  MixNode *mix = graph->create_node<MixNode>();
  mix->set_mix_type(NODE_MIX_BLEND);
  const bool top_to_bottom = node.nodedef == ramptb_color3_id ||
                             node.nodedef == ramptb_color4_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  if (color4) {
    const float4 *first_value = ctx.find(node.float4_inputs, first_name);
    const float4 *second_value = ctx.find(node.float4_inputs, second_name);
    const float4 first = first_value ? *first_value : zero_float4();
    const float4 second = second_value ? *second_value : zero_float4();
    mix->set_color1(make_float3(first.x, first.y, first.z));
    mix->set_color2(make_float3(second.x, second.y, second.z));
    MathNode *alpha_delta = graph->create_node<MathNode>();
    alpha_delta->name = node.name + ".Alpha.delta";
    alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
    alpha_delta->set_value1(second.w);
    alpha_delta->set_value2(first.w);
    MathNode *alpha_product = graph->create_node<MathNode>();
    alpha_product->name = node.name + ".Alpha.product";
    alpha_product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *alpha_sum = graph->create_node<MathNode>();
    alpha_sum->name = node.name + ".Alpha";
    alpha_sum->set_math_type(NODE_MATH_ADD);
    alpha_sum->set_value1(first.w);
    lowered_nodes.emplace(alpha_delta->name, alpha_delta);
    lowered_nodes.emplace(alpha_product->name, alpha_product);
    lowered_nodes.emplace(alpha_sum->name, alpha_sum);
  }
  else {
    const float3 *first = ctx.require(node.color3_inputs, first_name, node, "input");
    const float3 *second = ctx.require(node.color3_inputs, second_name, node, "input");
    if (first == nullptr || second == nullptr) {
      return false;
    }
    mix->set_color1(*first);
    mix->set_color2(*second);
  }
  SeparateXYZNode *coordinate = graph->create_node<SeparateXYZNode>();
  coordinate->name = node.name + ".coordinate";
  /* Seed a literal texcoord; the connect pass only wires this socket when
   * texcoord was a LINK. */
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate->set_vector(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  ClampNode *clamp = graph->create_node<ClampNode>();
  clamp->name = node.name + ".factor";
  clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  clamp->set_min(0.0f);
  clamp->set_max(1.0f);
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(clamp->name, clamp);
  mix->name = node.name;
  lowered_nodes.emplace(node.name, mix);
  return true;
}

bool lower_create_scalar_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool top_to_bottom = node.nodedef == ramptb_float_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const float *first = ctx.require(node.inputs, first_name, node, "input");
  const float *second = ctx.require(node.inputs, second_name, node, "input");
  if (first == nullptr || second == nullptr) {
    return false;
  }
  SeparateXYZNode *coordinate = graph->create_node<SeparateXYZNode>();
  coordinate->name = node.name + ".coordinate";
  /* Seed a literal texcoord. The connect pass only wires this socket when
   * texcoord was a LINK, so without the seed the literal case would
   * silently separate (0,0,0) and the ramp would evaluate at the origin. */
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate->set_vector(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  ClampNode *clamp = graph->create_node<ClampNode>();
  clamp->name = node.name + ".factor";
  clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  clamp->set_min(0.0f);
  clamp->set_max(1.0f);
  MathNode *delta = graph->create_node<MathNode>();
  delta->name = node.name + ".delta";
  delta->set_math_type(NODE_MATH_SUBTRACT);
  delta->set_value1(*second);
  delta->set_value2(*first);
  MathNode *product = graph->create_node<MathNode>();
  product->name = node.name + ".product";
  product->set_math_type(NODE_MATH_MULTIPLY);
  MathNode *sum = graph->create_node<MathNode>();
  sum->set_math_type(NODE_MATH_ADD);
  sum->set_value1(*first);
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(clamp->name, clamp);
  lowered_nodes.emplace(delta->name, delta);
  lowered_nodes.emplace(product->name, product);
  sum->name = node.name;
  lowered_nodes.emplace(node.name, sum);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branches in graph.cpp.
 * Every raw lowered_nodes lookup of the originals became a checked
 * ctx.require_lowered() with an explicit bail-out, and the direct
 * lowered_output()/lowered_*_output() calls became the ctx.resolve_*()
 * forwarders; the wiring is otherwise each branch unchanged. */

bool lower_connect_ramp_color4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.nodedef == ramp_id) {
    if (const auto texcoord = node.links.find("texcoord"); texcoord != node.links.end()) {
      ShaderNode *separate = ctx.require_lowered(node.name + ".ramp.texcoord", node);
      if (!separate) {
        return false;
      }
      graph->connect(ctx.resolve_output(texcoord->second), separate->input("Vector"));
    }
    return true;
  }
  if (const auto x = node.links.find("x"); x != node.links.end()) {
    ShaderNode *x_node = ctx.require_lowered(node.name + ".ramp_gradient.x", node);
    if (!x_node) {
      return false;
    }
    graph->connect(ctx.resolve_output(x->second), x_node->input("Value1"));
  }
  return true;
}

bool lower_connect_vector_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool top_to_bottom = node.nodedef == ramptb_vector2_id ||
                             node.nodedef == ramptb_vector3_id ||
                             node.nodedef == ramptb_vector4_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  ShaderNode *mix = ctx.require_lowered(node.name, node);
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *clamp = ctx.require_lowered(node.name + ".factor", node);
  if (!mix || !coordinate || !clamp) {
    return false;
  }
  /* Guarded: validate() admits a literal texcoord. lower() seeded the
   * literal onto the same socket. */
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate->input("Vector"));
  }
  graph->connect(coordinate->output(top_to_bottom ? "Y" : "X"), clamp->input("Value"));
  graph->connect(clamp->output("Result"), mix->input("Factor"));
  if (is_vector4_ramp(node.nodedef)) {
    ShaderNode *w_delta = ctx.require_lowered(node.name + ".W.delta", node);
    ShaderNode *w_product = ctx.require_lowered(node.name + ".W.product", node);
    ShaderNode *w_sum = ctx.require_lowered(node.name + ".W", node);
    if (!w_delta || !w_product || !w_sum) {
      return false;
    }
    if (const auto first = node.links.find(first_name); first != node.links.end()) {
      ShaderOutput *first_w = ctx.resolve_vector4_w(first->second);
      graph->connect(first_w, w_delta->input("Value2"));
      graph->connect(first_w, w_sum->input("Value1"));
    }
    if (const auto second = node.links.find(second_name); second != node.links.end()) {
      graph->connect(ctx.resolve_vector4_w(second->second), w_delta->input("Value1"));
    }
    graph->connect(clamp->output("Result"), w_product->input("Value2"));
    graph->connect(w_delta->output("Value"), w_product->input("Value1"));
    graph->connect(w_product->output("Value"), w_sum->input("Value2"));
  }
  return true;
}

bool lower_connect_ramp4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Type value_type = is_scalar_ramp4(node.nodedef)  ? Type::Float :
                          is_color3_ramp4(node.nodedef)  ? Type::Color3 :
                          is_color4_ramp4(node.nodedef)  ? Type::Color4 :
                          is_vector2_ramp4(node.nodedef) ? Type::Vector2 :
                          is_vector3_ramp4(node.nodedef) ? Type::Vector3 :
                                                           Type::Vector4;
  ShaderNode *coordinate_minimum = ctx.require_lowered(node.name + ".coordinate.minimum", node);
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *axis = ctx.require_lowered(node.name + ".axis", node);
  if (!coordinate_minimum || !coordinate || !axis) {
    return false;
  }
  /* Guarded: validate() admits a literal texcoord. lower() seeded the
   * literal onto the same socket. */
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate_minimum->input("Vector1"));
  }
  graph->connect(coordinate_minimum->output("Vector"), coordinate->input("Vector1"));
  graph->connect(coordinate->output("Vector"), axis->input("Vector"));
  if (value_type == Type::Float) {
    for (const char *row : {"top", "bottom"}) {
      ShaderNode *delta = ctx.require_lowered(node.name + "." + row + ".delta", node);
      ShaderNode *product = ctx.require_lowered(node.name + "." + row + ".product", node);
      ShaderNode *sum = ctx.require_lowered(node.name + "." + row, node);
      if (!delta || !product || !sum) {
        return false;
      }
      graph->connect(axis->output("X"), product->input("Value2"));
      graph->connect(delta->output("Value"), product->input("Value1"));
      graph->connect(product->output("Value"), sum->input("Value2"));
    }
    ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
    ShaderNode *product = ctx.require_lowered(node.name + ".product", node);
    ShaderNode *sum = ctx.require_lowered(node.name, node);
    ShaderNode *top = ctx.require_lowered(node.name + ".top", node);
    ShaderNode *bottom = ctx.require_lowered(node.name + ".bottom", node);
    if (!delta || !product || !sum || !top || !bottom) {
      return false;
    }
    graph->connect(bottom->output("Value"), delta->input("Value1"));
    graph->connect(top->output("Value"), delta->input("Value2"));
    graph->connect(top->output("Value"), sum->input("Value1"));
    graph->connect(axis->output("Y"), product->input("Value2"));
    graph->connect(delta->output("Value"), product->input("Value1"));
    graph->connect(product->output("Value"), sum->input("Value2"));
  }
  else if (value_type == Type::Color3 || value_type == Type::Color4) {
    ShaderNode *top = ctx.require_lowered(node.name + ".top", node);
    ShaderNode *bottom = ctx.require_lowered(node.name + ".bottom", node);
    ShaderNode *result = ctx.require_lowered(node.name, node);
    if (!top || !bottom || !result) {
      return false;
    }
    graph->connect(axis->output("X"), top->input("Fac"));
    graph->connect(axis->output("X"), bottom->input("Fac"));
    graph->connect(axis->output("Y"), result->input("Fac"));
    graph->connect(top->output("Color"), result->input("Color1"));
    graph->connect(bottom->output("Color"), result->input("Color2"));
    if (value_type == Type::Color4) {
      for (const char *row : {"Alpha.top", "Alpha.bottom"}) {
        ShaderNode *delta = ctx.require_lowered(node.name + "." + row + ".delta", node);
        ShaderNode *product = ctx.require_lowered(node.name + "." + row + ".product", node);
        ShaderNode *sum = ctx.require_lowered(node.name + "." + row, node);
        if (!delta || !product || !sum) {
          return false;
        }
        graph->connect(axis->output("X"), product->input("Value2"));
        graph->connect(delta->output("Value"), product->input("Value1"));
        graph->connect(product->output("Value"), sum->input("Value2"));
      }
      ShaderNode *alpha_delta = ctx.require_lowered(node.name + ".Alpha.delta", node);
      ShaderNode *alpha_product = ctx.require_lowered(node.name + ".Alpha.product", node);
      ShaderNode *alpha_sum = ctx.require_lowered(node.name + ".Alpha", node);
      ShaderNode *alpha_top = ctx.require_lowered(node.name + ".Alpha.top", node);
      ShaderNode *alpha_bottom = ctx.require_lowered(node.name + ".Alpha.bottom", node);
      if (!alpha_delta || !alpha_product || !alpha_sum || !alpha_top || !alpha_bottom) {
        return false;
      }
      graph->connect(alpha_bottom->output("Value"), alpha_delta->input("Value1"));
      graph->connect(alpha_top->output("Value"), alpha_delta->input("Value2"));
      graph->connect(alpha_top->output("Value"), alpha_sum->input("Value1"));
      graph->connect(axis->output("Y"), alpha_product->input("Value2"));
      graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
      graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
    }
  }
  else {
    ShaderNode *top = ctx.require_lowered(node.name + ".top", node);
    ShaderNode *bottom = ctx.require_lowered(node.name + ".bottom", node);
    ShaderNode *result = ctx.require_lowered(node.name, node);
    if (!top || !bottom || !result) {
      return false;
    }
    graph->connect(axis->output("X"), top->input("Factor"));
    graph->connect(axis->output("X"), bottom->input("Factor"));
    graph->connect(axis->output("Y"), result->input("Factor"));
    graph->connect(top->output("Result"), result->input("A"));
    graph->connect(bottom->output("Result"), result->input("B"));
    if (value_type == Type::Vector4) {
      for (const char *row : {"W.top", "W.bottom"}) {
        ShaderNode *delta = ctx.require_lowered(node.name + "." + row + ".delta", node);
        ShaderNode *product = ctx.require_lowered(node.name + "." + row + ".product", node);
        ShaderNode *sum = ctx.require_lowered(node.name + "." + row, node);
        if (!delta || !product || !sum) {
          return false;
        }
        graph->connect(axis->output("X"), product->input("Value2"));
        graph->connect(delta->output("Value"), product->input("Value1"));
        graph->connect(product->output("Value"), sum->input("Value2"));
      }
      ShaderNode *w_delta = ctx.require_lowered(node.name + ".W.delta", node);
      ShaderNode *w_product = ctx.require_lowered(node.name + ".W.product", node);
      ShaderNode *w_sum = ctx.require_lowered(node.name + ".W", node);
      ShaderNode *w_top = ctx.require_lowered(node.name + ".W.top", node);
      ShaderNode *w_bottom = ctx.require_lowered(node.name + ".W.bottom", node);
      if (!w_delta || !w_product || !w_sum || !w_top || !w_bottom) {
        return false;
      }
      graph->connect(w_bottom->output("Value"), w_delta->input("Value1"));
      graph->connect(w_top->output("Value"), w_delta->input("Value2"));
      graph->connect(w_top->output("Value"), w_sum->input("Value1"));
      graph->connect(axis->output("Y"), w_product->input("Value2"));
      graph->connect(w_delta->output("Value"), w_product->input("Value1"));
      graph->connect(w_product->output("Value"), w_sum->input("Value2"));
    }
  }
  return true;
}

bool lower_connect_color_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *mix = ctx.require_lowered(node.name, node);
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *clamp = ctx.require_lowered(node.name + ".factor", node);
  if (!mix || !coordinate || !clamp) {
    return false;
  }
  /* Guarded: validate() admits a literal texcoord. lower() seeded the
   * literal onto the same socket. */
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate->input("Vector"));
  }
  graph->connect(
      coordinate->output(
          node.nodedef == ramptb_color3_id || node.nodedef == ramptb_color4_id ? "Y" : "X"),
      clamp->input("Value"));
  graph->connect(clamp->output("Result"), mix->input("Fac"));
  if (is_color4_ramp(node.nodedef)) {
    ShaderNode *alpha_delta = ctx.require_lowered(node.name + ".Alpha.delta", node);
    ShaderNode *alpha_product = ctx.require_lowered(node.name + ".Alpha.product", node);
    ShaderNode *alpha_sum = ctx.require_lowered(node.name + ".Alpha", node);
    if (!alpha_delta || !alpha_product || !alpha_sum) {
      return false;
    }
    const bool top_to_bottom = node.nodedef == ramptb_color4_id;
    const char *first_name = top_to_bottom ? "valuet" : "valuel";
    const char *second_name = top_to_bottom ? "valueb" : "valuer";
    if (const auto first = node.links.find(first_name); first != node.links.end()) {
      graph->connect(ctx.resolve_output(first->second), mix->input("Color1"));
      graph->connect(ctx.resolve_color4_alpha(first->second), alpha_delta->input("Value2"));
      graph->connect(ctx.resolve_color4_alpha(first->second), alpha_sum->input("Value1"));
    }
    if (const auto second = node.links.find(second_name); second != node.links.end()) {
      graph->connect(ctx.resolve_output(second->second), mix->input("Color2"));
      graph->connect(ctx.resolve_color4_alpha(second->second), alpha_delta->input("Value1"));
    }
    graph->connect(clamp->output("Result"), alpha_product->input("Value2"));
    graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
    graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
  }
  return true;
}

bool lower_connect_scalar_ramp(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool top_to_bottom = node.nodedef == ramptb_float_id;
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *clamp = ctx.require_lowered(node.name + ".factor", node);
  ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
  ShaderNode *product = ctx.require_lowered(node.name + ".product", node);
  ShaderNode *sum = ctx.require_lowered(node.name, node);
  if (!coordinate || !clamp || !delta || !product || !sum) {
    return false;
  }
  /* Guarded: validate() admits a literal texcoord. lower() seeded the
   * literal into `coordinate`. */
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate->input("Vector"));
  }
  graph->connect(coordinate->output(top_to_bottom ? "Y" : "X"), clamp->input("Value"));
  graph->connect(clamp->output("Result"), product->input("Value2"));
  graph->connect(delta->output("Value"), product->input("Value1"));
  graph->connect(product->output("Value"), sum->input("Value2"));
  return true;
}

/* Replaces this family's lowered_output() branches in graph.cpp: the
 * Vector2/Vector3/Vector4 section membership terms ("Result"), the Color4
 * section terms ("Color"), and the Float and Color3 sections' generic tails
 * ("Value" / "Color") that resolved the scalar and color3 ramps. A link
 * whose type mismatches the producing ramp is unreachable past validate()
 * and keeps the chain's trailing-nullptr convention. The family's alpha/W
 * sidecars are the lowered_color4_alpha / lowered_vector4_w hooks below. */
ShaderOutput *resolve_ramps_output(const Link &link,
                                   const Node & /*source*/,
                                   const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr) {
    return nullptr;
  }
  switch (link.type) {
    case Type::Float:
      return (*lowered)->output("Value");
    case Type::Color3:
    case Type::Color4:
      return (*lowered)->output("Color");
    case Type::Vector2:
    case Type::Vector3:
    case Type::Vector4:
      return (*lowered)->output("Result");
    default:
      return nullptr;
  }
}

/* Replaces this family's terms in graph.cpp's lowered_color4_alpha_output()
 * membership list: lower_create registered the alpha network's final node
 * under "<name>.Alpha". A missing entry is unreachable past this family's
 * lower_create and fails closed through the sidecar chain's
 * trailing-nullptr convention. */
ShaderOutput *lowered_ramp_color4_alpha(const Link &link,
                                        const Node & /*source*/,
                                        const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces this family's terms in graph.cpp's lowered_vector4_w_output()
 * membership list, the same shape as the alpha hook with the ".W"
 * companion. */
ShaderOutput *lowered_ramp_vector4_w(const Link &link,
                                     const Node & /*source*/,
                                     const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_ramps_nodedefs(NodeDefRegistry &registry)
{
  /* ND_ramp / ND_ramp_gradient (Color4, alpha sidecar). */
  NodeDefHandlers handlers{validate_ramp,
                           lower_create_ramp_color4,
                           lower_connect_ramp_color4,
                           resolve_ramps_output};
  handlers.lowered_color4_alpha = lowered_ramp_color4_alpha;
  registry.add(ramp_id, handlers);
  handlers.validate = validate_ramp_gradient;
  registry.add(ramp_gradient_id, handlers);
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_color4_alpha = nullptr;

  /* ramplr/ramptb color3 and color4 (the color4 ids own their alpha). */
  handlers.validate = validate_color_ramp;
  handlers.lower_create = lower_create_color_ramp;
  handlers.lower_connect = lower_connect_color_ramp;
  for (const char *id : {ramplr_color3_id, ramptb_color3_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = lowered_ramp_color4_alpha;
  for (const char *id : {ramplr_color4_id, ramptb_color4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = nullptr;

  /* ramplr/ramptb vector2/vector3/vector4 (the vector4 ids own their W). */
  handlers.validate = validate_vector_ramp;
  handlers.lower_create = lower_create_vector_ramp;
  handlers.lower_connect = lower_connect_vector_ramp;
  for (const char *id : {ramplr_vector2_id,
                         ramptb_vector2_id,
                         ramplr_vector3_id,
                         ramptb_vector3_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = lowered_ramp_vector4_w;
  for (const char *id : {ramplr_vector4_id, ramptb_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;

  /* ramp4 (the color4 id owns its alpha, the vector4 id its W). */
  handlers.validate = validate_ramp4;
  handlers.lower_create = lower_create_ramp4;
  handlers.lower_connect = lower_connect_ramp4;
  for (const char *id : {ramp4_float_id,
                         ramp4_color3_id,
                         ramp4_vector2_id,
                         ramp4_vector3_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = lowered_ramp_color4_alpha;
  registry.add(ramp4_color4_id, handlers);
  handlers.lowered_color4_alpha = nullptr;
  handlers.lowered_vector4_w = lowered_ramp_vector4_w;
  registry.add(ramp4_vector4_id, handlers);
  handlers.lowered_vector4_w = nullptr;

  /* ramplr/ramptb float. */
  handlers.validate = validate_scalar_ramp;
  handlers.lower_create = lower_create_scalar_ramp;
  handlers.lower_connect = lower_connect_scalar_ramp;
  for (const char *id : {ramplr_float_id, ramptb_float_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
