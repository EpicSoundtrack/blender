/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"
#include "materialx/read_registry.h"
#include "materialx/usdshade_reader.h"
#include "scene/constant_fold.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

/* The emission-probe interpreter, the tiledcircles reference evaluator, and
 * the vector3 contract scaffolding below are the same helpers as the
 * remaining god test TU: the probe and the vector3 fixture are copied
 * file-locally (that TU still uses its own copies); the tiledcircles
 * reference moved with its only caller. */
/* read a USDShade graph whose color3 observer feeds an unlit emission,
 * lower it, constant-fold, and return the folded emission color. */
class EmissionProbeFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

/* Minimal CPU interpreter for the lowered node kinds the contract tests read
 * (no constant folding needed). Unknown node kinds fail the test by name. */
float3 emission_probe_eval(ShaderOutput *output);

/* per-shading-point attribute values (by attribute name) for
 * AttributeNode; null outside the attribute-driven tests. */
const std::map<string, float3> *emission_probe_attributes = nullptr;

float3 emission_probe_input(ShaderNode *node, const char *name)
{
  ShaderInput *input = node->input(name);
  if (input == nullptr) {
    ADD_FAILURE() << node->type->name << " has no input " << name;
    return zero_float3();
  }
  if (input->link) {
    return emission_probe_eval(input->link);
  }
  if (input->type() == SocketType::FLOAT) {
    return make_float3(node->get_float(input->socket_type));
  }
  if (input->type() == SocketType::BOOLEAN) {
    return make_float3(node->get_bool(input->socket_type) ? 1.0f : 0.0f);
  }
  return node->get_float3(input->socket_type);
}

float emission_probe_scalar(ShaderNode *node, const char *name)
{
  ShaderInput *input = node->input(name);
  const float3 value = emission_probe_input(node, name);
  if (input && input->link && input->link->type() != SocketType::FLOAT &&
      input->type() == SocketType::FLOAT)
  {
    ADD_FAILURE() << "implicit vector->float conversion into " << node->name << "." << name;
  }
  return value.x;
}

float3 emission_probe_eval(ShaderOutput *output)
{
  ShaderNode *node = output->parent;
  const string socket = output->name().string();
  if (auto *attribute = dynamic_cast<AttributeNode *>(node); attribute && emission_probe_attributes) {
    const auto found = emission_probe_attributes->find(attribute->get_attribute().string());
    const bool present = found != emission_probe_attributes->end();
    const float3 value = present ? found->second :
                         attribute->get_use_fallback() ? attribute->get_fallback_color() :
                                                         zero_float3();
    if (socket == "Alpha") {
      return make_float3(present ? 1.0f :
                         attribute->get_use_fallback() ? attribute->get_fallback_alpha() : 0.0f);
    }
    return socket == "Fac" ? make_float3(value.x) : value;
  }
  if (auto *math = dynamic_cast<MathNode *>(node)) {
    const float a = emission_probe_scalar(node, "Value1");
    const float b = emission_probe_scalar(node, "Value2");
    float r = 0.0f;
    switch (math->get_math_type()) {
      case NODE_MATH_ADD: r = a + b; break;
      case NODE_MATH_SUBTRACT: r = a - b; break;
      case NODE_MATH_MULTIPLY: r = a * b; break;
      case NODE_MATH_DIVIDE: r = b == 0.0f ? 0.0f : a / b; break;
      case NODE_MATH_POWER: r = (a < 0.0f && b != floorf(b)) ? 0.0f : powf(a, b); break;
      case NODE_MATH_ABSOLUTE: r = fabsf(a); break;
      case NODE_MATH_SIGN: r = a > 0.0f ? 1.0f : a < 0.0f ? -1.0f : 0.0f; break;
      case NODE_MATH_MINIMUM: r = fminf(a, b); break;
      case NODE_MATH_MAXIMUM: r = fmaxf(a, b); break;
      case NODE_MATH_FRACTION: r = a - floorf(a); break;
      case NODE_MATH_FLOOR: r = floorf(a); break;
      case NODE_MATH_SQRT: r = a > 0.0f ? sqrtf(a) : 0.0f; break;
      case NODE_MATH_GREATER_THAN: r = a > b ? 1.0f : 0.0f; break;
      case NODE_MATH_LESS_THAN: r = a < b ? 1.0f : 0.0f; break;
      case NODE_MATH_MODULO: r = b == 0.0f ? 0.0f : fmodf(a, b); break;
      case NODE_MATH_FLOORED_MODULO: r = b == 0.0f ? 0.0f : a - floorf(a / b) * b; break;
      case NODE_MATH_MATERIALX_DIVIDE: r = b == 0.0f ? std::nanf("") : a / b; break;
      case NODE_MATH_MATERIALX_MULTIPLY: r = a * b; break;
      case NODE_MATH_MATERIALX_SELECT: r = a != 0.0f ? b : emission_probe_scalar(node, "Value3"); break;
      default: ADD_FAILURE() << "unsupported math type " << int(math->get_math_type());
    }
    return make_float3(r);
  }
  if (auto *range = dynamic_cast<MapRangeNode *>(node)) {
    EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR);
    const float v = emission_probe_scalar(node, "Value");
    const float from_min = emission_probe_scalar(node, "From Min");
    const float from_max = emission_probe_scalar(node, "From Max");
    const float to_min = emission_probe_scalar(node, "To Min");
    const float to_max = emission_probe_scalar(node, "To Max");
    const float factor = from_max != from_min ? (v - from_min) / (from_max - from_min) : 0.0f;
    float r = to_min + factor * (to_max - to_min);
    if (range->get_clamp()) {
      r = to_max > to_min ? fminf(fmaxf(r, to_min), to_max) : fminf(fmaxf(r, to_max), to_min);
    }
    return make_float3(r);
  }
  if (auto *mix = dynamic_cast<MixFloatNode *>(node)) {
    float factor = emission_probe_scalar(node, "Factor");
    if (mix->get_use_clamp()) {
      factor = fminf(fmaxf(factor, 0.0f), 1.0f);
    }
    const float a = emission_probe_scalar(node, "A");
    const float b = emission_probe_scalar(node, "B");
    return make_float3(a + (b - a) * factor);
  }
  if (auto *separate = dynamic_cast<SeparateColorNode *>(node)) {
    EXPECT_EQ(separate->get_color_type(), NODE_COMBSEP_COLOR_RGB);
    const float3 color = emission_probe_input(node, "Color");
    return make_float3(socket == "Red" ? color.x : socket == "Green" ? color.y : color.z);
  }
  if (auto *separate = dynamic_cast<SeparateXYZNode *>(node)) {
    const float3 vector = emission_probe_input(node, "Vector");
    return make_float3(socket == "X" ? vector.x : socket == "Y" ? vector.y : vector.z);
  }
  if (auto *combine = dynamic_cast<CombineColorNode *>(node)) {
    EXPECT_EQ(combine->get_color_type(), NODE_COMBSEP_COLOR_RGB);
    return make_float3(emission_probe_scalar(node, "Red"), emission_probe_scalar(node, "Green"),
                       emission_probe_scalar(node, "Blue"));
  }
  if (auto *value = dynamic_cast<ValueNode *>(node)) {
    return make_float3(value->get_value());
  }
  if (auto *vmath = dynamic_cast<VectorMathNode *>(node)) {
    const float3 a = emission_probe_input(node, "Vector1");
    const float3 b = emission_probe_input(node, "Vector2");
    switch (vmath->get_math_type()) {
      case NODE_VECTOR_MATH_ADD: return a + b;
      case NODE_VECTOR_MATH_SUBTRACT: return a - b;
      case NODE_VECTOR_MATH_MULTIPLY: return a * b;
      case NODE_VECTOR_MATH_ABSOLUTE: return fabs(a);
      case NODE_VECTOR_MATH_DOT_PRODUCT: return make_float3(dot(a, b));
      case NODE_VECTOR_MATH_SCALE: return a * emission_probe_scalar(node, "Scale");
      case NODE_VECTOR_MATH_MODULO:
        return make_float3(b.x == 0.0f ? 0.0f : fmodf(a.x, b.x),
                           b.y == 0.0f ? 0.0f : fmodf(a.y, b.y),
                           b.z == 0.0f ? 0.0f : fmodf(a.z, b.z));
      default: ADD_FAILURE() << "unsupported vector math " << int(vmath->get_math_type());
    }
    return zero_float3();
  }
  if (dynamic_cast<CombineXYZNode *>(node)) {
    return make_float3(emission_probe_scalar(node, "X"), emission_probe_scalar(node, "Y"),
                       emission_probe_scalar(node, "Z"));
  }
  if (dynamic_cast<ConvertNode *>(node)) {
    ShaderInput *input = node->inputs[0];
    const float3 value = emission_probe_input(node, input->name().c_str());
    if (output->type() == SocketType::FLOAT && input->type() != SocketType::FLOAT) {
      ADD_FAILURE() << "emission probe interpreter: vector->float convert " << node->name;
    }
    return input->type() == SocketType::FLOAT ? make_float3(value.x) : value;
  }
  if (auto *clamp = dynamic_cast<ClampNode *>(node)) {
    EXPECT_EQ(clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    return make_float3(fminf(fmaxf(emission_probe_scalar(node, "Value"), emission_probe_scalar(node, "Min")),
                             emission_probe_scalar(node, "Max")));
  }
  if (auto *color = dynamic_cast<ColorNode *>(node)) {
    return color->get_value();
  }
  ADD_FAILURE() << "emission probe interpreter: unsupported node " << node->type->name << " ("
                << node->name << "." << socket << ")";
  return zero_float3();
}

struct EmissionProbe {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage,
                                                                 pxr::SdfPath("/Material"));

  pxr::UsdShadeShader shader(const char *name, const char *id, const pxr::SdfValueTypeName &type)
  {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  }
  pxr::UsdShadeShader constant_integer(const char *name, const int value)
  {
    pxr::UsdShadeShader result = shader(name, "ND_constant_integer", pxr::SdfValueTypeNames->Int);
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(value);
    return result;
  }
  pxr::UsdShadeShader constant_boolean(const char *name, const bool value)
  {
    pxr::UsdShadeShader result = shader(name, "ND_constant_boolean", pxr::SdfValueTypeNames->Bool);
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(value);
    return result;
  }
  void observe_color3(const pxr::UsdShadeShader &color3)
  {
    pxr::UsdShadeShader surface = shader("Surface", "ND_surface_unlit",
                                         pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
        .ConnectToSource(color3.GetOutput(pxr::TfToken("out")));
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.GetOutput(pxr::TfToken("out")));
  }
  void observe_integer(const pxr::UsdShadeShader &integer)
  {
    pxr::UsdShadeShader color = shader("Observed", "ND_convert_integer_color3",
                                       pxr::SdfValueTypeNames->Color3f);
    color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
        .ConnectToSource(integer.GetOutput(pxr::TfToken("out")));
    observe_color3(color);
  }
  /* Returns false (with error) if reading or lowering refuses the graph; otherwise the
   * folded constant emission color, or NaN if the emission color stays linked. */
  bool evaluate(float3 *color, string *error)
  {
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    EmissionProbeFoldGraph lowered;
    if (!materialx::lower(graph, &lowered, error)) {
      return false;
    }
    lowered.fold_constants();
    for (ShaderNode *node : lowered.nodes) {
      if (auto *emission = dynamic_cast<EmissionNode *>(node)) {
        *color = emission->input("Color")->link ? make_float3(std::nanf("")) :
                                                  emission->get_color();
        return true;
      }
    }
    *error = "no emission";
    return false;
  }
  /* As evaluate(), but interprets the unfolded lowered graph on the CPU. */
  bool interpret(float3 *color, string *error)
  {
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    ShaderGraph lowered;
    if (!materialx::lower(graph, &lowered, error)) {
      return false;
    }
    for (ShaderNode *node : lowered.nodes) {
      if (auto *emission = dynamic_cast<EmissionNode *>(node)) {
        *color = emission_probe_input(emission, "Color");
        return true;
      }
    }
    *error = "no emission";
    return false;
  }
};

/* MaterialX NG_tiledcircles_color3 reference (stdlib_ng.mtlx), for positive
 * biased coordinates (floored and truncated modulo agree there). */
static float tiledcircles_reference(const float2 uv,
                                            const float2 tiling,
                                            const float2 offset,
                                            const float size,
                                            const bool staggered)
{
  const auto mod = [](const float a, const float b) { return a - b * floorf(a / b); };
  const auto circle = [](const float x, const float y, const float radius) {
    return x * x + y * y <= radius * radius ? 1.0f : 0.0f;
  };
  const float bx = uv.x * tiling.x - offset.x, by = uv.y * tiling.y - offset.y;
  if (!staggered) {
    return circle(mod(bx, 1.0f) * 2.0f - 1.0f, mod(by, 1.0f) * 2.0f - 1.0f, size);
  }
  const float delta_x = mod(by, 1.73205f) > 0.866025f ? 0.5f : 0.0f;
  const float mx = mod(bx + delta_x, 1.0f), my = mod(by, 0.866025f);
  const float half = size / 2.0f;
  return fmaxf(fmaxf(circle(mx, my, half), circle(1.0f - mx, my, half)),
               circle(mx - 0.5f, 0.866025f - my, half));
}

namespace {
struct Vector3ContractFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));

  Vector3ContractFixture()
  {
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.8f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }

  pxr::UsdShadeShader shader(const char *name, const char *id)
  {
    auto result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  }

  pxr::UsdShadeShader constant(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("Constant", "ND_constant_vector3");
    node.CreateInput(pxr::TfToken("value"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  }

  pxr::UsdShadeShader convert(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("Convert", "ND_convert_vector3_color3");
    node.CreateInput(pxr::TfToken("in"), type);
    node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
        .ConnectToSource(node.GetOutput(pxr::TfToken("out")));
    return node;
  }

  pxr::UsdShadeShader normalmap(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("NormalMap", "ND_normalmap_float");
    node.CreateInput(pxr::TfToken("in"), type).Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
    node.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateOutput(pxr::TfToken("out"), type);
    surface.CreateInput(pxr::TfToken("geometry_normal"), type)
        .ConnectToSource(node.GetOutput(pxr::TfToken("out")));
    return node;
  }
};

void expect_vector3_rejection_without_mutation(const Vector3ContractFixture &fixture)
{
  string before;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  graph.nodes[0].vector3_inputs["retained"] = make_float3(0.1f, 0.2f, 0.3f);
  graph.has_displacement = true;
  graph.displacement.value = 0.42f;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  EXPECT_EQ(graph.nodes[0].nodedef, "unsupported");
  EXPECT_EQ(graph.nodes[0].vector3_inputs.at("retained"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 0.42f);
  string after;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
}

void expect_equivalent_lowered_vector3_graphs(ShaderGraph &first, ShaderGraph &second)
{
  ASSERT_EQ(first.nodes.size(), second.nodes.size());
  for (size_t i = 0; i < first.nodes.size(); ++i) {
    ShaderNode *a = first.nodes[i];
    ShaderNode *b = second.nodes[i];
    ASSERT_EQ(a->type, b->type);
    EXPECT_EQ(a->name, b->name);
    /* Compare all native socket values, then graph edges separately. */
    EXPECT_TRUE(a->Node::equals(*b));
    ASSERT_EQ(a->inputs.size(), b->inputs.size());
    for (size_t j = 0; j < a->inputs.size(); ++j) {
      const ShaderInput *ai = a->inputs[j];
      const ShaderInput *bi = b->inputs[j];
      EXPECT_EQ(ai->name(), bi->name());
      ASSERT_EQ(ai->link != nullptr, bi->link != nullptr);
      if (ai->link) {
        EXPECT_EQ(ai->link->parent->name, bi->link->parent->name);
        EXPECT_EQ(ai->link->name(), bi->link->name());
      }
    }
  }
}
}  // namespace

namespace {
/* The same constant-fold scaffolding class as the remaining god test TU,
 * under a file-local copy. */
class CombineVFConsumerGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};
}  // namespace

TEST(materialx_usdshade_reader, reads_and_lowers_tiledcircles_color3_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TiledCircles"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader tiled = shader("TiledCirclesNode");
  tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tiledcircles_color3")));
  tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.25f));
  tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(false);
  tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "TiledCirclesNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_tiledcircles_color3");
  EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FLOAT_EQ(node->inputs.at("size"), 0.4f);
  EXPECT_EQ(node->int_inputs.at("staggered"), 0);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_checkerboard_color3_nonuniform_literal_controls)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Checkerboard"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader checker = shader("CheckerNode");
  checker.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_checkerboard_color3")));
  checker.CreateInput(pxr::TfToken("color1"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  checker.CreateInput(pxr::TfToken("color2"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.7f, 0.6f));
  checker.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  checker.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.25f));
  checker.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  checker.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(checker.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "CheckerNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_checkerboard_color3");
  EXPECT_EQ(node->color3_inputs.at("color1"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(node->color3_inputs.at("color2"), make_float3(0.8f, 0.7f, 0.6f));
  EXPECT_EQ(node->vector2_inputs.at("uvtiling"), make_float2(2.0f, 3.0f));
  EXPECT_EQ(node->vector2_inputs.at("uvoffset"), make_float2(0.125f, 0.25f));
  EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_checkerboard_color3_linked_colors)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CheckerboardLinkedColors"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader color1 = shader("White");
  color1.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color1.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  color1.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader color2 = shader("Black");
  color2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color2.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  color2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader checker = shader("CheckerNode");
  checker.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_checkerboard_color3")));
  ASSERT_TRUE(checker.CreateInput(pxr::TfToken("color1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color1.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(checker.CreateInput(pxr::TfToken("color2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color2.ConnectableAPI(), pxr::TfToken("out")));
  checker.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(8.0f, 8.0f));
  checker.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 0.0f));
  checker.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.05f, 0.05f));
  checker.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(checker.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "CheckerNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->links.at("color1").source_node, "White");
  EXPECT_EQ(node->links.at("color2").source_node, "Black");
  EXPECT_FALSE(node->color3_inputs.contains("color1"));
  EXPECT_FALSE(node->color3_inputs.contains("color2"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_tiledcloverleafs_color3_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TiledCloverleafs"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader tiled = shader("TiledCloverleafsNode");
  tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tiledcloverleafs_color3")));
  tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.25f));
  tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(false);
  tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "TiledCloverleafsNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_tiledcloverleafs_color3");
  EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FLOAT_EQ(node->inputs.at("size"), 0.4f);
  EXPECT_EQ(node->int_inputs.at("staggered"), 0);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

/* Staggered tiledcloverleafs reads, and a 'size' connected to a static
 * literal ND_constant_float is that literal. A cloverleaf size connected to
 * anything else stays refused; staggered tiledcircles also reads. */
TEST(materialx_usdshade_reader, tiledcloverleafs_staggered_and_constant_connected_size)
{
  enum Mode { STAGGERED, CONSTANT_SIZE, COMPUTED_SIZE, CIRCLES_STAGGERED };
  for (const Mode mode : {STAGGERED, CONSTANT_SIZE, COMPUTED_SIZE, CIRCLES_STAGGERED}) {
    SCOPED_TRACE(int(mode));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TiledB16"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader tiled = shader("Tiled");
    tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken(
        mode == CIRCLES_STAGGERED ? "ND_tiledcircles_color3" : "ND_tiledcloverleafs_color3")));
    tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.278625f, 0.47575f));
    tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool)
        .Set(mode == STAGGERED || mode == CIRCLES_STAGGERED);
    pxr::UsdShadeInput size = tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float);
    if (mode == CONSTANT_SIZE || mode == COMPUTED_SIZE) {
      pxr::UsdShadeShader k = shader("KSize");
      k.CreateIdAttr(pxr::VtValue(pxr::TfToken(
          mode == CONSTANT_SIZE ? "ND_constant_float" : "ND_absval_float")));
      k.CreateInput(pxr::TfToken(mode == CONSTANT_SIZE ? "value" : "in"),
                    pxr::SdfValueTypeNames->Float)
          .Set(0.3f);
      k.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(size.ConnectToSource(k.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      size.Set(0.4f);
    }
    tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    if (mode == COMPUTED_SIZE) {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      continue;
    }
    if (mode == CIRCLES_STAGGERED) {
      /* Staggered tiledcircles lowers
       * (tiled_circles_hexagons_connected_controls checks its values). */
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered));
      continue;
    }
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                   [](const materialx::Node &n) { return n.name == "Tiled"; });
    ASSERT_NE(node, graph.nodes.end());
    EXPECT_FLOAT_EQ(node->inputs.at("size"), mode == CONSTANT_SIZE ? 0.3f : 0.4f);
    EXPECT_FALSE(node->links.contains("size"));
    EXPECT_EQ(node->int_inputs.at("staggered"), mode == STAGGERED ? 1 : 0);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* A declared but unvalued texcoord (as the add-on transport
 * authors defaultgeomprop inputs) is UV0, not a refusal. */
TEST(materialx_usdshade_reader, tiled_shapes_unvalued_texcoord_is_uv0)
{
  for (const char *id : {"ND_tiledcloverleafs_color3", "ND_tiledcircles_color3"}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TiledUV0"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader tiled = shader("Tiled");
    tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
    tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(2.0f, 3.0f));
    tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.0f));
    tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(false);
    tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << id << error;
    const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                   [](const materialx::Node &n) { return n.name == "Tiled"; });
    ASSERT_NE(node, graph.nodes.end());
    ASSERT_TRUE(node->links.contains("texcoord")) << id;
    EXPECT_FALSE(node->vector2_inputs.contains("texcoord"));
    const auto uv = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &n) {
      return n.name == node->links.at("texcoord").source_node;
    });
    ASSERT_NE(uv, graph.nodes.end());
    EXPECT_EQ(uv->nodedef, "ND_geompropvalue_vector2");
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered)) << id;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_tiledhexagons_color3_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TiledHexagons"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader tiled = shader("TiledHexagonsNode");
  tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tiledhexagons_color3")));
  tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.25f));
  tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(false);
  tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "TiledHexagonsNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_tiledhexagons_color3");
  EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FLOAT_EQ(node->inputs.at("size"), 0.4f);
  EXPECT_EQ(node->int_inputs.at("staggered"), 0);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_tiledhexagons_color3_staggered_literal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TiledHexagonsStaggered"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader tiled = shader("TiledHexagonsNode");
  tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tiledhexagons_color3")));
  tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.25f));
  tiled.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  tiled.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(true);
  tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.name == "TiledHexagonsNode";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_tiledhexagons_color3");
  EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FLOAT_EQ(node->inputs.at("size"), 0.4f);
  EXPECT_EQ(node->int_inputs.at("staggered"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_grid_mask)
{
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/GridMaterial"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader grid = shader("Grid", "ND_grid_color3", pxr::SdfValueTypeNames->Color3f);
  grid.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  grid.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  grid.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  grid.CreateInput(pxr::TfToken("thickness"), pxr::SdfValueTypeNames->Float).Set(0.125f);
  grid.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(true);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(grid.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_grid = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_grid = node.nodedef == "ND_grid_color3" ? &node : read_grid;
  }
  ASSERT_NE(read_grid, nullptr);
  EXPECT_EQ(read_grid->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_EQ(read_grid->vector2_inputs.at("uvtiling"), make_float2(2.0f, 3.0f));
  EXPECT_EQ(read_grid->vector2_inputs.at("uvoffset"), make_float2(0.25f, 0.5f));
  EXPECT_FLOAT_EQ(read_grid->inputs.at("thickness"), 0.125f);
  EXPECT_EQ(read_grid->int_inputs.at("staggered"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Grid.scale"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Grid.mask"]), nullptr);
  EXPECT_NE(dynamic_cast<CombineColorNode *>(nodes["Grid"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_crosshatch_mask)
{
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage,
                                                                 pxr::SdfPath("/CrosshatchMaterial"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader crosshatch = shader(
      "Crosshatch", "ND_crosshatch_color3", pxr::SdfValueTypeNames->Color3f);
  crosshatch.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  crosshatch.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  crosshatch.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  crosshatch.CreateInput(pxr::TfToken("thickness"), pxr::SdfValueTypeNames->Float)
      .Set(0.125f);
  crosshatch.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(true);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(crosshatch.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_crosshatch = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_crosshatch = node.nodedef == "ND_crosshatch_color3" ? &node : read_crosshatch;
  }
  ASSERT_NE(read_crosshatch, nullptr);
  EXPECT_EQ(read_crosshatch->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_EQ(read_crosshatch->vector2_inputs.at("uvtiling"), make_float2(2.0f, 3.0f));
  EXPECT_EQ(read_crosshatch->vector2_inputs.at("uvoffset"), make_float2(0.25f, 0.5f));
  EXPECT_FLOAT_EQ(read_crosshatch->inputs.at("thickness"), 0.125f);
  EXPECT_EQ(read_crosshatch->int_inputs.at("staggered"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(nodes["Crosshatch.sample_vec"]), nullptr);
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Crosshatch.line_diag1.distance"]), nullptr);
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Crosshatch.line_diag2.projected"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Crosshatch.composite_diags"]), nullptr);
  EXPECT_NE(dynamic_cast<CombineColorNode *>(nodes["Crosshatch"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_circle_and_line_masks)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ProceduralShapes"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader circle = shader("Circle", "ND_circle_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(circle.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  circle.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  circle.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  pxr::UsdShadeShader line = shader("Line", "ND_line_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(line.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  line.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  line.CreateInput(pxr::TfToken("point1"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 0.0f));
  line.CreateInput(pxr::TfToken("point2"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 0.0f));
  line.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.1f);

  pxr::UsdShadeShader cloverleaf = shader(
      "Cloverleaf", "ND_cloverleaf_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(cloverleaf.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  cloverleaf.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  cloverleaf.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.125f);

  pxr::UsdShadeShader hexagon = shader("Hexagon", "ND_hexagon_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(hexagon.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  hexagon.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  hexagon.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(circle.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(line.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cloverleaf.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader final_sum = shader(
      "FinalSum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(final_sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(final_sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(hexagon.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(final_sum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_circle = nullptr;
  const materialx::Node *read_line = nullptr;
  const materialx::Node *read_cloverleaf = nullptr;
  const materialx::Node *read_hexagon = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_circle = node.nodedef == "ND_circle_float" ? &node : read_circle;
    read_line = node.nodedef == "ND_line_float" ? &node : read_line;
    read_cloverleaf = node.nodedef == "ND_cloverleaf_float" ? &node : read_cloverleaf;
    read_hexagon = node.nodedef == "ND_hexagon_float" ? &node : read_hexagon;
  }
  ASSERT_NE(read_circle, nullptr);
  EXPECT_EQ(read_circle->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_EQ(read_circle->vector2_inputs.at("center"), make_float2(0.5f, 0.5f));
  EXPECT_FLOAT_EQ(read_circle->inputs.at("radius"), 0.25f);
  ASSERT_NE(read_line, nullptr);
  EXPECT_EQ(read_line->vector2_inputs.at("point1"), make_float2(0.0f, 0.0f));
  EXPECT_EQ(read_line->vector2_inputs.at("point2"), make_float2(1.0f, 0.0f));
  EXPECT_FLOAT_EQ(read_line->inputs.at("radius"), 0.1f);
  ASSERT_NE(read_cloverleaf, nullptr);
  EXPECT_EQ(read_cloverleaf->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_EQ(read_cloverleaf->vector2_inputs.at("center"), make_float2(0.5f, 0.5f));
  EXPECT_FLOAT_EQ(read_cloverleaf->inputs.at("radius"), 0.125f);
  ASSERT_NE(read_hexagon, nullptr);
  EXPECT_EQ(read_hexagon->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_EQ(read_hexagon->vector2_inputs.at("center"), make_float2(0.5f, 0.5f));
  EXPECT_FLOAT_EQ(read_hexagon->inputs.at("radius"), 0.25f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Circle.dist_square"]), nullptr);
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Line.distance"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Line.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Cloverleaf.circle1.dist_square"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Cloverleaf.circle4.mask"]), nullptr);
  EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes["Hexagon.delta_abs"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Hexagon"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_scalar_shapes_with_literal_texcoords)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralProceduralShapes"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader circle = shader("Circle", "ND_circle_float", pxr::SdfValueTypeNames->Float);
  circle.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  circle.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  circle.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  pxr::UsdShadeShader line = shader("Line", "ND_line_float", pxr::SdfValueTypeNames->Float);
  line.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  line.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  line.CreateInput(pxr::TfToken("point1"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 0.0f));
  line.CreateInput(pxr::TfToken("point2"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 0.0f));
  line.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.1f);

  pxr::UsdShadeShader cloverleaf = shader(
      "Cloverleaf", "ND_cloverleaf_float", pxr::SdfValueTypeNames->Float);
  cloverleaf.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.375f, 0.625f));
  cloverleaf.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  cloverleaf.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.125f);

  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(circle.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(line.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cloverleaf.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const materialx::Node *read_circle = nullptr;
  const materialx::Node *read_line = nullptr;
  const materialx::Node *read_cloverleaf = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_circle = node.name == "Circle" ? &node : read_circle;
    read_line = node.name == "Line" ? &node : read_line;
    read_cloverleaf = node.name == "Cloverleaf" ? &node : read_cloverleaf;
  }
  ASSERT_NE(read_circle, nullptr);
  ASSERT_NE(read_line, nullptr);
  ASSERT_NE(read_cloverleaf, nullptr);
  EXPECT_EQ(read_circle->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(read_circle->links.contains("texcoord"));
  EXPECT_EQ(read_line->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_FALSE(read_line->links.contains("texcoord"));
  EXPECT_EQ(read_cloverleaf->vector2_inputs.at("texcoord"), make_float2(0.375f, 0.625f));
  EXPECT_FALSE(read_cloverleaf->links.contains("texcoord"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

/* ND_splitlr_float and ND_splittb_float previously fell through read_float_output's
 * dispatcher to its "requires a supported float node" error: the color3/color4 split
 * variants were reachable through the specialized 8-arg read_color_output overload, and
 * is_scalar_split()/split_is_top_to_bottom() already existed as helpers, but the split
 * branch was never added next to the pre-existing ramplr_float/ramptb_float handling in
 * the primary read_float_output dispatcher. */
TEST(materialx_usdshade_reader, reads_and_lowers_splitlr_and_splittb_float)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SplitFloat"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/SplitFloat").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.4f, 0.6f));

  pxr::UsdShadeShader splitlr = shader(
      "SplitLR", "ND_splitlr_float", pxr::SdfValueTypeNames->Float);
  splitlr.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  splitlr.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  splitlr.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(splitlr.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader splittb = shader(
      "SplitTB", "ND_splittb_float", pxr::SdfValueTypeNames->Float);
  splittb.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  splittb.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  ASSERT_TRUE(splittb.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader roughness = shader(
      "Roughness", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(splitlr.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(splittb.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto splitlr_node = std::find_if(source.nodes.begin(), source.nodes.end(),
                                          [](const materialx::Node &n) { return n.name == "SplitLR"; });
  ASSERT_NE(splitlr_node, source.nodes.end());
  EXPECT_EQ(splitlr_node->nodedef, "ND_splitlr_float");
  EXPECT_EQ(splitlr_node->outputs.at("out"), materialx::Type::Float);
  EXPECT_EQ(splitlr_node->inputs.at("valuel"), 0.2f);
  EXPECT_EQ(splitlr_node->inputs.at("valuer"), 0.8f);
  EXPECT_EQ(splitlr_node->inputs.at("center"), 0.5f);
  EXPECT_EQ(splitlr_node->links.at("texcoord").type, materialx::Type::Vector2);

  const auto splittb_node = std::find_if(source.nodes.begin(), source.nodes.end(),
                                          [](const materialx::Node &n) { return n.name == "SplitTB"; });
  ASSERT_NE(splittb_node, source.nodes.end());
  EXPECT_EQ(splittb_node->nodedef, "ND_splittb_float");
  EXPECT_EQ(splittb_node->outputs.at("out"), materialx::Type::Float);
  EXPECT_EQ(splittb_node->inputs.at("valuet"), 0.1f);
  EXPECT_EQ(splittb_node->inputs.at("valueb"), 0.9f);
  /* No literal 'center' was given for the top/bottom split, so the reader must default it. */
  EXPECT_EQ(splittb_node->inputs.at("center"), 0.5f);
  EXPECT_EQ(splittb_node->links.at("texcoord").type, materialx::Type::Vector2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_split_defaults_and_linked_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SplitDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader center = shader("Center", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  center.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader left = shader("Left", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  left.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(
      pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  pxr::UsdShadeShader split = shader("Split", "ND_splitlr_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(left.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(center.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader alpha = shader("Alpha", "ND_extract_color4", pxr::SdfValueTypeNames->Float);
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(split.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Split";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_splitlr_color4");
  EXPECT_EQ(found->links.at("valuel").source_node, "Left");
  EXPECT_EQ(found->links.at("center").source_node, "Center");
  ASSERT_TRUE(found->float4_inputs.contains("valuer"));
  EXPECT_FLOAT_EQ(found->float4_inputs.at("valuer").w, 0.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, MathNode *> math_nodes;
  MixFloatNode *split_alpha = nullptr;
  ValueNode *left_alpha = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *math = dynamic_cast<MathNode *>(node)) {
      math_nodes[node->name.string()] = math;
    }
    if (node->name == "Split.Alpha") split_alpha = dynamic_cast<MixFloatNode *>(node);
    if (node->name == "Left.Alpha") left_alpha = dynamic_cast<ValueNode *>(node);
    if (auto *surface = dynamic_cast<PrincipledBsdfNode *>(node)) principled = surface;
  }
  ASSERT_NE(math_nodes["Split.factor"], nullptr);
  ASSERT_NE(split_alpha, nullptr);
  ASSERT_NE(left_alpha, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(math_nodes["Split.factor"]->input("Value2")->link, nullptr);
  /* factor = (x < center) selects A, so valuel is B. */
  EXPECT_EQ(split_alpha->input("B")->link, left_alpha->output("Value"));
  EXPECT_EQ(split_alpha->input("A")->link, nullptr);
  EXPECT_FLOAT_EQ(split_alpha->get_a(), 0.0f);
  EXPECT_EQ(split_alpha->input("Factor")->link, math_nodes["Split.factor"]->output("Value"));
  EXPECT_TRUE(split_alpha->get_use_clamp());
  ASSERT_NE(split_alpha->output("Result"), nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, split_alpha->output("Result"));
}

TEST(materialx_usdshade_reader, rejects_bad_split_shape_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadSplit"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadSplit/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadSplit/UV"));
  pxr::UsdShadeShader split = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadSplit/Split"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  split.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_splitlr_float")));
  split.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  split.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(
      std::numeric_limits<float>::infinity());
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  split.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(split.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_EQ(graph.nodes.size(), 1);
}

/* ND_hexagon_float center and radius may be connected; the interpreted lowered
 * graph equals the literal-operand lowering inside, outside and on the clamp edge. */
TEST(materialx_usdshade_reader, hexagon_linked_center_radius_match_literal)
{
  const pxr::GfVec2f samples[] = {{0.5f, 0.5f}, {0.62f, 0.55f}, {0.9f, 0.5f},
                                  {0.5f, 0.88f}, {0.7f, 0.75f}, {0.1f, 0.2f}};
  int inside = 0;
  for (const pxr::GfVec2f &uv : samples) {
    for (const int linked_mask : {1, 2, 3}) {
      float3 results[2];
      for (const bool linked : {false, true}) {
        SCOPED_TRACE(std::to_string(uv[0]) + "," + std::to_string(uv[1]) + " mask " +
                     std::to_string(linked_mask) + (linked ? " linked" : " literal"));
        EmissionProbe probe;
        const pxr::SdfValueTypeName vector2 = pxr::SdfValueTypeNames->Float2;
        const pxr::SdfValueTypeName scalar = pxr::SdfValueTypeNames->Float;
        pxr::UsdShadeShader hexagon = probe.shader("Hexagon", "ND_hexagon_float", scalar);
        hexagon.CreateInput(pxr::TfToken("texcoord"), vector2).Set(uv);
        pxr::UsdShadeInput center = hexagon.CreateInput(pxr::TfToken("center"), vector2);
        pxr::UsdShadeInput radius = hexagon.CreateInput(pxr::TfToken("radius"), scalar);
        if (linked && (linked_mask & 1)) {
          pxr::UsdShadeShader k = probe.shader("K_center", "ND_constant_vector2", vector2);
          k.CreateInput(pxr::TfToken("value"), vector2).Set(pxr::GfVec2f(0.55f, 0.5f));
          center.ConnectToSource(k.GetOutput(pxr::TfToken("out")));
        }
        else {
          center.Set(pxr::GfVec2f(0.55f, 0.5f));
        }
        if (linked && (linked_mask & 2)) {
          pxr::UsdShadeShader k = probe.shader("K_radius", "ND_constant_float", scalar);
          k.CreateInput(pxr::TfToken("value"), scalar).Set(0.3f);
          radius.ConnectToSource(k.GetOutput(pxr::TfToken("out")));
        }
        else {
          radius.Set(0.3f);
        }
        pxr::UsdShadeShader observed = probe.shader("Observed", "ND_convert_float_color3",
                                                    pxr::SdfValueTypeNames->Color3f);
        observed.CreateInput(pxr::TfToken("in"), scalar)
            .ConnectToSource(hexagon.GetOutput(pxr::TfToken("out")));
        probe.observe_color3(observed);
        string error;
        ASSERT_TRUE(probe.interpret(&results[linked], &error)) << error;
      }
      EXPECT_EQ(results[1].x, results[0].x);
      inside += results[0].x > 0.5f;
    }
  }
  /* The sample set covers both inside and outside the hexagon. */
  EXPECT_GT(inside, 0);
  EXPECT_LT(inside, 18);
}

/* tiledcircles/tiledhexagons take connected uvtiling, uvoffset, size and
 * staggered, and literal staggered tiledcircles. Interpreted lowered values
 * equal the literal-control lowering (both shapes) and the MaterialX
 * reference (circles). */
TEST(materialx_usdshade_reader, tiled_circles_hexagons_connected_controls)
{
  const float2 tiling = make_float2(2.0f, 3.0f), offset = make_float2(0.125f, 0.25f);
  const float size = 0.4f;
  int lit[2] = {0, 0};
  for (const char *id : {"ND_tiledcircles_color3", "ND_tiledhexagons_color3"}) {
    const bool circles = string(id) == "ND_tiledcircles_color3";
    for (const bool staggered : {false, true}) {
      for (int sample = 0; sample < 24; sample++) {
        const float2 uv = make_float2(0.1f + 0.037f * sample, 0.2f + 0.029f * float((sample * 7) % 24));
        float3 results[2];
        for (const bool linked : {false, true}) {
          SCOPED_TRACE(string(id) + (staggered ? " staggered " : " regular ") +
                       std::to_string(sample) + (linked ? " linked" : " literal"));
          EmissionProbe probe;
          const pxr::SdfValueTypeName vector2 = pxr::SdfValueTypeNames->Float2;
          const pxr::SdfValueTypeName scalar = pxr::SdfValueTypeNames->Float;
          pxr::UsdShadeShader tiled = probe.shader("Tiled", id, pxr::SdfValueTypeNames->Color3f);
          tiled.CreateInput(pxr::TfToken("texcoord"), vector2).Set(pxr::GfVec2f(uv.x, uv.y));
          const auto vector_control = [&](const char *name, const float2 value) {
            pxr::UsdShadeInput input = tiled.CreateInput(pxr::TfToken(name), vector2);
            if (!linked) {
              input.Set(pxr::GfVec2f(value.x, value.y));
              return;
            }
            pxr::UsdShadeShader k = probe.shader((string("K_") + name).c_str(),
                                                 "ND_constant_vector2", vector2);
            k.CreateInput(pxr::TfToken("value"), vector2).Set(pxr::GfVec2f(value.x, value.y));
            input.ConnectToSource(k.GetOutput(pxr::TfToken("out")));
          };
          vector_control("uvtiling", tiling);
          vector_control("uvoffset", offset);
          pxr::UsdShadeInput size_input = tiled.CreateInput(pxr::TfToken("size"), scalar);
          pxr::UsdShadeInput staggered_input = tiled.CreateInput(pxr::TfToken("staggered"),
                                                                 pxr::SdfValueTypeNames->Bool);
          if (linked) {
            /* A non-constant size producer (multiply) exercises the runtime size route. */
            pxr::UsdShadeShader k = probe.shader("K_size", "ND_multiply_float", scalar);
            k.CreateInput(pxr::TfToken("in1"), scalar).Set(size * 2.0f);
            k.CreateInput(pxr::TfToken("in2"), scalar).Set(0.5f);
            size_input.ConnectToSource(k.GetOutput(pxr::TfToken("out")));
            staggered_input.ConnectToSource(probe.constant_boolean("K_staggered", staggered)
                                                .GetOutput(pxr::TfToken("out")));
          }
          else {
            size_input.Set(size);
            staggered_input.Set(staggered);
          }
          probe.observe_color3(tiled);
          string error;
          ASSERT_TRUE(probe.interpret(&results[linked], &error)) << error;
        }
        EXPECT_EQ(results[1].x, results[0].x);
        EXPECT_EQ(results[1].y, results[1].x);
        if (circles) {
          EXPECT_EQ(results[1].x,
                    tiledcircles_reference(uv, tiling, offset, size, staggered))
              << uv.x << "," << uv.y;
        }
        lit[circles] += results[1].x > 0.5f;
      }
    }
  }
  /* Both shapes produce inside and outside samples. */
  EXPECT_GT(lit[0], 0);
  EXPECT_LT(lit[0], 48);
  EXPECT_GT(lit[1], 0);
  EXPECT_LT(lit[1], 48);
}

TEST(materialx_usdshade_reader, split_vector2_linked_endpoints_reach_lowered_mix)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LinkedSplit2"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LinkedSplit2").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  const auto source = [&](const char *name, const pxr::GfVec2f &value) {
    auto node = shader(name, "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
    node.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(value);
    return node;
  };
  const auto left = source("Left", pxr::GfVec2f(0.125f, 0.25f));
  const auto right = source("Right", pxr::GfVec2f(0.75f, 0.875f));
  auto split = shader("Split", "ND_splitlr_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(left.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(right.ConnectableAPI(), pxr::TfToken("out")));
  split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.75f, 0.25f));
  auto to_vector3 = shader("ToVector3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(split.ConnectableAPI(), pxr::TfToken("out")));
  auto to_color = shader("ToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(to_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(to_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                 [](const materialx::Node &n) { return n.name == "Split"; });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->links.at("valuel").source_node, "Left");
  EXPECT_EQ(node->links.at("valuer").source_node, "Right");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  MixVectorNode *mix = nullptr;
  for (ShaderNode *candidate : lowered.nodes) {
    if (candidate->name == "Split") mix = dynamic_cast<MixVectorNode *>(candidate);
  }
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(mix->input("A")->link, nullptr);
  ASSERT_NE(mix->input("B")->link, nullptr);
  EXPECT_EQ(mix->input("A")->link->parent->name, "Right");
  EXPECT_EQ(mix->input("B")->link->parent->name, "Left");

  /* An authored dangling path must not be ignored in favor of an endpoint
   * literal. Keep the existing graph intact when the composed path is invalid. */
  const pxr::UsdShadeInput damaged = split.GetInput(pxr::TfToken("valuel"));
  ASSERT_TRUE(damaged.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
  ASSERT_TRUE(damaged.Set(pxr::GfVec2f(0.375f, 0.625f)));
  materialx::Graph unchanged;
  materialx::Node sentinel;
  sentinel.name = "sentinel";
  unchanged.nodes.push_back(sentinel);
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
  ASSERT_EQ(unchanged.nodes.size(), 1u);
  EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
}

TEST(materialx_usdshade_reader, split_vector3_linked_endpoints_accept_vector_roles)
{
  for (const auto &input_role : {pxr::SdfValueTypeNames->Float3,
                                 pxr::SdfValueTypeNames->Vector3f}) {
    for (const auto &source_role : {pxr::SdfValueTypeNames->Float3,
                                    pxr::SdfValueTypeNames->Vector3f}) {
      SCOPED_TRACE(input_role.GetAsToken().GetString());
      SCOPED_TRACE(source_role.GetAsToken().GetString());
      Vector3ContractFixture fixture;
      auto split = fixture.shader("Split", "ND_splitlr_vector3");
      split.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
      auto make_source = [&](const char *name, const pxr::GfVec3f &value) {
        auto node = fixture.shader(name, "ND_constant_vector3");
        node.CreateInput(pxr::TfToken("value"), source_role).Set(value);
        node.CreateOutput(pxr::TfToken("out"), source_role);
        return node;
      };
      auto left = make_source("Left", pxr::GfVec3f(0.125f, 0.25f, 0.5f));
      auto right = make_source("Right", pxr::GfVec3f(0.75f, 0.875f, 1.0f));
      ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuel"), input_role)
                      .ConnectToSource(left.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuer"), input_role)
                      .ConnectToSource(right.ConnectableAPI(), pxr::TfToken("out")));
      split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
      split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.75f, 0.25f));
      auto convert = fixture.convert(pxr::SdfValueTypeNames->Float3);
      ASSERT_TRUE(convert.GetInput(pxr::TfToken("in")).ConnectToSource(
          split.GetOutput(pxr::TfToken("out"))));

      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(),
          [](const materialx::Node &n) { return n.name == "Split"; });
      ASSERT_NE(node, graph.nodes.end());
      EXPECT_EQ(node->links.at("valuel").source_node, "Left");
      EXPECT_EQ(node->links.at("valuer").source_node, "Right");
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      MixVectorNode *mix = nullptr;
      for (ShaderNode *candidate : lowered.nodes) {
        if (candidate->name == "Split") mix = dynamic_cast<MixVectorNode *>(candidate);
      }
      ASSERT_NE(mix, nullptr);
      ASSERT_NE(mix->input("A")->link, nullptr);
      ASSERT_NE(mix->input("B")->link, nullptr);
      EXPECT_EQ(mix->input("A")->link->parent->name, "Right");
      EXPECT_EQ(mix->input("B")->link->parent->name, "Left");
    }
  }
}

TEST(materialx_usdshade_reader, split_vector3_wrong_linked_role_rejects_transactionally)
{
  Vector3ContractFixture fixture;
  auto split = fixture.shader("Split", "ND_splitlr_vector3");
  split.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  auto wrong = fixture.shader("Wrong", "ND_constant_vector3");
  wrong.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Point3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  wrong.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Point3f);
  ASSERT_TRUE(split.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Point3f)
                  .ConnectToSource(wrong.ConnectableAPI(), pxr::TfToken("out")));
  split.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.75f, 0.25f));
  auto convert = fixture.convert(pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(convert.GetInput(pxr::TfToken("in")).ConnectToSource(
      split.GetOutput(pxr::TfToken("out"))));
  expect_vector3_rejection_without_mutation(fixture);
}

TEST(materialx_usdshade_reader, split_vector4_linked_endpoints_reach_lowered_color)
{
  for (const auto &test : {std::pair<const char *, const char *>{"ND_splitlr_vector4", "valuel"},
                           {"ND_splittb_vector4", "valuet"}}) {
    for (const float position : {0.25f, 0.75f}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Material"));
    const auto shader = [&](const char *name, const char *id,
                            const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Material").AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    const auto source = [&](const char *name, const pxr::GfVec4f &value) {
      auto node = shader(name, "ND_constant_vector4", pxr::SdfValueTypeNames->Float4);
      node.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4).Set(value);
      return node;
    };
    const auto left = source("Left", pxr::GfVec4f(-1.25f, 12.125f, 65.125f, -2.5f));
    const auto right = source("Right", pxr::GfVec4f(17.25f, -129.5f, 3.125f, 4.75f));
    auto split = shader("Split", test.first, pxr::SdfValueTypeNames->Float4);
    const char *second = std::string(test.second) == "valuel" ? "valuer" : "valueb";
    ASSERT_TRUE(split.CreateInput(pxr::TfToken(test.second), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(left.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(split.CreateInput(pxr::TfToken(second), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(right.ConnectableAPI(), pxr::TfToken("out")));
    split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(std::string(test.first) == "ND_splitlr_vector4" ?
                 pxr::GfVec2f(position, 0.75f) :
                 pxr::GfVec2f(0.25f, position));
    auto convert = shader("ToColor", "ND_convert_vector4_color3", pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(split.ConnectableAPI(), pxr::TfToken("out")));
    auto extract = shader("ExtractW", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(split.ConnectableAPI(), pxr::TfToken("out")));
    auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(1.0f));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.GetInput(pxr::TfToken("emission"))
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto parsed = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                     [](const materialx::Node &n) { return n.name == "Split"; });
    ASSERT_NE(parsed, graph.nodes.end());
    EXPECT_EQ(parsed->links.at(test.second).source_node, "Left");
    EXPECT_EQ(parsed->links.at(second).source_node, "Right");
    CombineVFConsumerGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    EmissionNode *emission = nullptr;
    for (ShaderNode *candidate : lowered.nodes) {
      if (auto *node = dynamic_cast<EmissionNode *>(candidate)) emission = node;
    }
    ASSERT_NE(emission, nullptr);
    lowered.fold_constants();
    const bool first_selected = position < 0.375f;
    EXPECT_EQ(emission->get_color(),
              first_selected ? make_float3(-1.25f, 12.125f, 65.125f) :
                               make_float3(17.25f, -129.5f, 3.125f));
    EXPECT_FLOAT_EQ(emission->get_strength(), first_selected ? -2.5f : 4.75f);
    EXPECT_EQ(emission->input("Color")->link, nullptr);
    EXPECT_EQ(emission->input("Strength")->link, nullptr);

    const pxr::UsdShadeInput damaged = split.GetInput(pxr::TfToken(second));
    ASSERT_TRUE(damaged.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
    ASSERT_TRUE(damaged.Set(pxr::GfVec4f(0.0f, 1.0f, 2.0f, 3.0f)));
    materialx::Graph unchanged;
    materialx::Node sentinel;
    sentinel.name = "sentinel";
    unchanged.nodes.push_back(sentinel);
    unchanged.has_displacement = true;
    unchanged.displacement.value = 0.42f;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
    ASSERT_EQ(unchanged.nodes.size(), 1u);
    EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
    EXPECT_TRUE(unchanged.has_displacement);
    EXPECT_FLOAT_EQ(unchanged.displacement.value, 0.42f);

    ASSERT_TRUE(damaged.GetAttr().SetConnections({}));
    ASSERT_TRUE(split.GetPrim().RemoveProperty(damaged.GetAttr().GetName()));
    ASSERT_TRUE(split.CreateInput(pxr::TfToken(second), pxr::SdfValueTypeNames->Color4f)
                    .Set(pxr::GfVec4f(0.0f, 1.0f, 2.0f, 3.0f)));
    string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    unchanged.nodes[0].name = "sentinel";
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
    ASSERT_EQ(unchanged.nodes.size(), 1u);
    EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
    string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, split12_implicit_uv0_preserves_geometry_and_rejects_malformed_inputs)
{
  for (const string family : {"splitlr", "splittb"}) {
    for (const string kind : {"float", "color3", "color4", "vector2", "vector3", "vector4"}) {
      const string id = "ND_" + family + "_" + kind;
      SCOPED_TRACE(id);
      const auto setup = [&](Vector3ContractFixture &fixture) {
        pxr::SdfValueTypeName type = pxr::SdfValueTypeNames->Float;
        if (kind == "color3") type = pxr::SdfValueTypeNames->Color3f;
        else if (kind == "color4") type = pxr::SdfValueTypeNames->Color4f;
        else if (kind == "vector2") type = pxr::SdfValueTypeNames->Float2;
        else if (kind == "vector3") type = pxr::SdfValueTypeNames->Vector3f;
        else if (kind == "vector4") type = pxr::SdfValueTypeNames->Float4;
        auto split = fixture.shader("Split", id.c_str());
        split.CreateOutput(pxr::TfToken("out"), type);
        split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
        const char *first = family == "splitlr" ? "valuel" : "valuet";
        const char *second = family == "splitlr" ? "valuer" : "valueb";
        for (const char *name : {first, second}) {
          const bool is_first = string(name) == first;
          auto input = split.CreateInput(pxr::TfToken(name), type);
          if (kind == "float") input.Set(is_first ? 0.125f : 0.875f);
          else if (kind == "vector2") input.Set(is_first ? pxr::GfVec2f(0.125f, 0.25f) : pxr::GfVec2f(0.75f, 0.875f));
          else if (kind == "color3" || kind == "vector3") input.Set(is_first ? pxr::GfVec3f(0.125f, 0.25f, 0.375f) : pxr::GfVec3f(0.625f, 0.75f, 0.875f));
          else input.Set(is_first ? pxr::GfVec4f(0.125f, 0.25f, 0.375f, -0.5f) : pxr::GfVec4f(0.625f, 0.75f, 0.875f, 1.25f));
        }
        if (kind == "float") {
          fixture.surface.CreateInput(pxr::TfToken("specular_roughness"), type)
              .ConnectToSource(split.GetOutput(pxr::TfToken("out")));
        }
        else if (kind == "color3") {
          fixture.surface.CreateInput(pxr::TfToken("base_color"), type)
              .ConnectToSource(split.GetOutput(pxr::TfToken("out")));
        }
        else if (kind == "vector2") {
          auto widen = fixture.shader("Widen", "ND_convert_vector2_vector3");
          widen.CreateInput(pxr::TfToken("in"), type).ConnectToSource(split.GetOutput(pxr::TfToken("out")));
          widen.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
          fixture.convert(pxr::SdfValueTypeNames->Float3).GetInput(pxr::TfToken("in"))
              .ConnectToSource(widen.GetOutput(pxr::TfToken("out")));
        }
        else if (kind == "vector3") {
          fixture.convert(type).GetInput(pxr::TfToken("in"))
              .ConnectToSource(split.GetOutput(pxr::TfToken("out")));
        }
        else {
          const string convert_id = "ND_convert_" + kind + "_color3";
          auto convert = fixture.shader("Convert", convert_id.c_str());
          convert.CreateInput(pxr::TfToken("in"), type).ConnectToSource(split.GetOutput(pxr::TfToken("out")));
          convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
          fixture.surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
              .ConnectToSource(convert.GetOutput(pxr::TfToken("out")));
        }
        return split;
      };
      for (const bool canonical_port : {false, true}) {
        SCOPED_TRACE(canonical_port ? "public canonical UV0 metadata" : "omitted texcoord");
        Vector3ContractFixture fixture;
        auto split = setup(fixture);
        if (canonical_port) {
          auto uv = split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
          uv.SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "UV0");
          ASSERT_FALSE(uv.GetAttr().HasAuthoredValueOpinion());
          ASSERT_FALSE(uv.GetAttr().HasAuthoredConnections());
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                       [](const materialx::Node &n) { return n.name == "Split"; });
        ASSERT_NE(found, graph.nodes.end());
        ASSERT_TRUE(found->links.contains("texcoord"));
        const auto link = found->links.at("texcoord");
        EXPECT_EQ(link.type, materialx::Type::Vector2);
        const auto uv = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [&](const materialx::Node &n) { return n.name == link.source_node; });
        ASSERT_NE(uv, graph.nodes.end());
        EXPECT_EQ(uv->nodedef, "ND_geompropvalue_vector2");
        EXPECT_TRUE(uv->string_inputs.at("geomprop").empty());
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        UVMapNode *uv_map = nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name.string() == uv->name) uv_map = dynamic_cast<UVMapNode *>(node);
        }
        ASSERT_NE(uv_map, nullptr);
        EXPECT_EQ(uv_map->get_attribute(), ustring(""));
        bool reaches_consumer = false;
        for (ShaderNode *node : lowered.nodes) {
          for (ShaderInput *input : node->inputs) {
            if (input->link && input->link->parent == uv_map) reaches_consumer = true;
          }
        }
        EXPECT_TRUE(reaches_consumer);
      }
      for (const string bad : {"wrongtype", "dangling", "valueblock", "timevarying", "blank", "UV1", "multiple"}) {
        SCOPED_TRACE(bad);
        Vector3ContractFixture fixture;
        auto split = setup(fixture);
        auto uv = split.CreateInput(pxr::TfToken("texcoord"), bad == "wrongtype" ?
                                   pxr::SdfValueTypeNames->Float3 : pxr::SdfValueTypeNames->Float2);
        uv.SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), bad == "UV1" ? "UV1" : "UV0");
        if (bad == "wrongtype") uv.Set(pxr::GfVec3f(0.25f, 0.75f, 0.0f));
        else if (bad == "dangling") {
          uv.Set(pxr::GfVec2f(0.25f, 0.75f));
          ASSERT_TRUE(uv.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
        }
        else if (bad == "valueblock") uv.GetAttr().Block();
        else if (bad == "timevarying") uv.Set(pxr::GfVec2f(0.25f, 0.75f), pxr::UsdTimeCode(1.0));
        else if (bad == "blank") uv.ClearSdrMetadataByKey(pxr::TfToken("defaultgeomprop"));
        else if (bad == "multiple") {
          auto first = fixture.shader("FirstUV", "ND_constant_vector2");
          auto second = fixture.shader("SecondUV", "ND_constant_vector2");
          for (auto source : {first, second}) {
            source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
            source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
          }
          ASSERT_TRUE(uv.GetAttr().SetConnections({first.GetOutput(pxr::TfToken("out")).GetAttr().GetPath(),
                                                  second.GetOutput(pxr::TfToken("out")).GetAttr().GetPath()}));
        }
        expect_vector3_rejection_without_mutation(fixture);
      }
    }
  }
}

TEST(materialx_usdshade_reader, split_float_recursive_links_defaults_and_native_consumer)
{
  for (const bool tb : {false, true}) {
    for (const int mode : {0, 1, 2, 3}) {
      SCOPED_TRACE(mode);
      const auto stage = pxr::UsdStage::CreateInMemory();
      const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
      const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
        auto n = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material").AppendChild(pxr::TfToken(name)));
        n.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        n.CreateOutput(pxr::TfToken("out"), type);
        return n;
      };
      auto position = shader("Position", "ND_position_vector3", pxr::SdfValueTypeNames->Float3);
      position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(std::string("world"));
      auto first = shader("First", mode == 2 ? "ND_extract_vector3" : "ND_constant_float", pxr::SdfValueTypeNames->Float);
      if (mode == 2) {
        first.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        ASSERT_TRUE(first.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
      }
      else first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(-0.625f);
      auto second = shader("Second", "ND_constant_float", pxr::SdfValueTypeNames->Float);
      second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.75f);
      auto center = shader("Center", mode == 2 ? "ND_extract_vector3" : "ND_constant_float", pxr::SdfValueTypeNames->Float);
      if (mode == 2) {
        center.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
        ASSERT_TRUE(center.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
      }
      else center.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
      auto split = shader("Split", tb ? "ND_splittb_float" : "ND_splitlr_float", pxr::SdfValueTypeNames->Float);
      const char *a = tb ? "valuet" : "valuel";
      const char *b = tb ? "valueb" : "valuer";
      if (mode == 0) {
        split.CreateInput(pxr::TfToken(a), pxr::SdfValueTypeNames->Float).Set(-0.625f);
        split.CreateInput(pxr::TfToken(b), pxr::SdfValueTypeNames->Float).Set(2.75f);
        split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
      }
      else if (mode != 3) {
        ASSERT_TRUE(split.CreateInput(pxr::TfToken(a), pxr::SdfValueTypeNames->Float).ConnectToSource(first.GetOutput(pxr::TfToken("out"))));
        ASSERT_TRUE(split.CreateInput(pxr::TfToken(b), pxr::SdfValueTypeNames->Float).ConnectToSource(second.GetOutput(pxr::TfToken("out"))));
        ASSERT_TRUE(split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).ConnectToSource(center.GetOutput(pxr::TfToken("out"))));
      }
      if (mode <= 1) split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.75f, 0.25f));
      if (mode == 2) {
        auto uv = shader("UV", "ND_texcoord_vector2", pxr::SdfValueTypeNames->Float2);
        uv.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        ASSERT_TRUE(split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).ConnectToSource(uv.GetOutput(pxr::TfToken("out"))));
      }
      auto color = shader("Color", "ND_convert_float_color3", pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(split.GetOutput(pxr::TfToken("out"))));
      auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
      surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.GetOutput(pxr::TfToken("out"))));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      const auto parsed = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Split"; });
      ASSERT_NE(parsed, source.nodes.end());
      if (mode == 1 || mode == 2) {
        EXPECT_EQ(parsed->links.at(a).source_node, "First");
        EXPECT_EQ(parsed->links.at(b).source_node, "Second");
        EXPECT_EQ(parsed->links.at("center").source_node, "Center");
      }
      if (mode == 3) {
        EXPECT_FLOAT_EQ(parsed->inputs.at(a), 0.0f);
        EXPECT_FLOAT_EQ(parsed->inputs.at(b), 0.0f);
        EXPECT_FLOAT_EQ(parsed->inputs.at("center"), 0.5f);
        EXPECT_EQ(parsed->links.at("texcoord").type, materialx::Type::Vector2);
      }
      CombineVFConsumerGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
      std::unordered_map<string, ShaderNode *> nodes;
      for (ShaderNode *n : lowered.nodes) nodes[n->name.string()] = n;
      ASSERT_EQ(nodes.at("Split")->type, MixFloatNode::get_node_type());
      auto *mix = static_cast<MixFloatNode *>(nodes.at("Split"));
      ASSERT_NE(mix->input("Factor")->link, nullptr);
      if (mode == 1 || mode == 2) {
        ASSERT_NE(mix->input("A")->link, nullptr);
        ASSERT_NE(mix->input("B")->link, nullptr);
        EXPECT_EQ(mix->input("A")->link->parent, nodes.at("Second"));
        EXPECT_EQ(mix->input("B")->link->parent, nodes.at("First"));
        ASSERT_NE(nodes.at("Split.factor")->input("Value2")->link, nullptr);
        EXPECT_EQ(nodes.at("Split.factor")->input("Value2")->link->parent, nodes.at("Center"));
      }
      if (mode <= 1) {
        ASSERT_EQ(nodes.at("Surface.unlit_emission")->type, EmissionNode::get_node_type());
        auto *emission = static_cast<EmissionNode *>(nodes.at("Surface.unlit_emission"));
        ASSERT_NE(emission->input("Color")->link, nullptr);
        EXPECT_EQ(emission->input("Color")->link->parent, nodes.at("Color"));
        ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
        EXPECT_EQ(lowered.output()->input("Surface")->link->parent, nodes.at("Surface"));
        ASSERT_NE(nodes.at("Surface")->input("Closure2")->link, nullptr);
        EXPECT_EQ(nodes.at("Surface")->input("Closure2")->link->parent, nodes.at("Surface.unlit_sum"));
        ASSERT_NE(nodes.at("Surface.unlit_sum")->input("Closure2")->link, nullptr);
        EXPECT_EQ(nodes.at("Surface.unlit_sum")->input("Closure2")->link->parent, emission);
        EXPECT_FLOAT_EQ(emission->get_strength(), 1.0f);
        lowered.fold_constants();
        EXPECT_EQ(emission->input("Color")->link, nullptr);
        EXPECT_EQ(emission->get_color(), make_float3(tb ? -0.625f : 2.75f));
      }
      if (mode == 1) {
        for (const char *port : {a, b, "center"}) {
          auto input = split.GetInput(pxr::TfToken(port));
          for (const int damage : {0, 1, 2}) {
            if (damage == 0) ASSERT_TRUE(input.ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
            if (damage == 1) ASSERT_TRUE(input.ConnectToSource(split.GetOutput(pxr::TfToken("out"))));
            if (damage == 2) {
              ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
              ASSERT_TRUE(input.Set(0.125f));
            }
            materialx::Graph unchanged;
            materialx::Node sentinel;
            sentinel.name = "sentinel";
            unchanged.nodes.push_back(sentinel);
            unchanged.has_displacement = true;
            unchanged.displacement.value = 0.42f;
            EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error)) << port << damage;
            ASSERT_EQ(unchanged.nodes.size(), 1u);
            EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
            EXPECT_TRUE(unchanged.has_displacement);
            EXPECT_FLOAT_EQ(unchanged.displacement.value, 0.42f);
          }
          ASSERT_TRUE(input.ClearSources());
          ASSERT_TRUE(input.ConnectToSource((std::string(port) == a ? first : std::string(port) == b ? second : center).GetOutput(pxr::TfToken("out"))));
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, split_vector_centers_reach_native_selector_transactionally)
{
  for (const auto &role : {pxr::SdfValueTypeNames->Float2,
                           pxr::SdfValueTypeNames->Float3,
                           pxr::SdfValueTypeNames->Vector3f}) {
    const bool vector2 = role == pxr::SdfValueTypeNames->Float2;
    for (const bool tb : {false, true}) {
      for (const int mode : {0, 1, 2, 3}) {
        SCOPED_TRACE(role.GetAsToken().GetString());
        SCOPED_TRACE(tb);
        SCOPED_TRACE(mode);
        auto stage = pxr::UsdStage::CreateInMemory();
        auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
        const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
          auto n = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material").AppendChild(pxr::TfToken(name)));
          n.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
          n.CreateOutput(pxr::TfToken("out"), type);
          return n;
        };
        auto position = shader("Position", "ND_position_vector3", pxr::SdfValueTypeNames->Float3);
        position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(std::string("world"));
        auto center = shader("Center", mode == 2 ? "ND_extract_vector3" : "ND_constant_float", pxr::SdfValueTypeNames->Float);
        if (mode == 2) {
          center.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
          ASSERT_TRUE(center.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
        }
        else center.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
        auto split = shader("Split", vector2 ? (tb ? "ND_splittb_vector2" : "ND_splitlr_vector2") : (tb ? "ND_splittb_vector3" : "ND_splitlr_vector3"), role);
        const char *a = tb ? "valuet" : "valuel";
        const char *b = tb ? "valueb" : "valuer";
        if (vector2) {
          split.CreateInput(pxr::TfToken(a), role).Set(pxr::GfVec2f(-0.625f, -1.25f));
          split.CreateInput(pxr::TfToken(b), role).Set(pxr::GfVec2f(2.75f, 4.5f));
        }
        else {
          split.CreateInput(pxr::TfToken(a), role).Set(pxr::GfVec3f(-0.625f, -1.25f, -2.0f));
          split.CreateInput(pxr::TfToken(b), role).Set(pxr::GfVec3f(2.75f, 4.5f, 8.0f));
        }
        if (mode == 0) split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.5f);
        if (mode == 1 || mode == 2) {
          ASSERT_TRUE(split.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).ConnectToSource(center.GetOutput(pxr::TfToken("out"))));
        }
        split.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.75f, 0.25f));
        pxr::UsdShadeShader vector = split;
        if (vector2) {
          vector = shader("ToVector3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
          ASSERT_TRUE(vector.CreateInput(pxr::TfToken("in"), role).ConnectToSource(split.GetOutput(pxr::TfToken("out"))));
        }
        auto color = shader("Color", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
        ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), vector2 ? pxr::SdfValueTypeNames->Float3 : role).ConnectToSource(vector.GetOutput(pxr::TfToken("out"))));
        auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
        surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
        ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.GetOutput(pxr::TfToken("out"))));
        ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
        auto parsed = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) { return n.name == "Split"; });
        ASSERT_NE(parsed, graph.nodes.end());
        if (mode == 1 || mode == 2) EXPECT_EQ(parsed->links.at("center").source_node, "Center");
        else EXPECT_FLOAT_EQ(parsed->inputs.at("center"), 0.5f);
        CombineVFConsumerGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        std::unordered_map<string, ShaderNode *> nodes;
        for (ShaderNode *n : lowered.nodes) nodes[n->name.string()] = n;
        ASSERT_EQ(nodes.at("Split")->type, MixVectorNode::get_node_type());
        auto *mix = static_cast<MixVectorNode *>(nodes.at("Split"));
        ASSERT_NE(mix->input("Factor")->link, nullptr);
        EXPECT_EQ(mix->input("Factor")->link->parent, nodes.at("Split.factor"));
        ASSERT_EQ(nodes.at("Split.factor")->type, MathNode::get_node_type());
        auto *factor = static_cast<MathNode *>(nodes.at("Split.factor"));
        EXPECT_EQ(factor->get_math_type(), NODE_MATH_LESS_THAN);
        ASSERT_NE(factor->input("Value1")->link, nullptr);
        EXPECT_EQ(factor->input("Value1")->link, nodes.at("Split.coordinate")->output(tb ? "Y" : "X"));
        if (mode == 1 || mode == 2) {
          ASSERT_NE(factor->input("Value2")->link, nullptr);
          EXPECT_EQ(factor->input("Value2")->link->parent, nodes.at("Center"));
        }
        else EXPECT_FLOAT_EQ(factor->get_value2(), 0.5f);
        ASSERT_EQ(nodes.at("Surface.unlit_emission")->type, EmissionNode::get_node_type());
        auto *emission = static_cast<EmissionNode *>(nodes.at("Surface.unlit_emission"));
        ASSERT_NE(emission->input("Color")->link, nullptr);
        EXPECT_EQ(emission->input("Color")->link->parent, nodes.at("Color"));
        if (mode != 2) {
          lowered.fold_constants();
          EXPECT_EQ(emission->input("Color")->link, nullptr);
          EXPECT_EQ(emission->get_color(), tb ? make_float3(-0.625f, -1.25f, vector2 ? 0.0f : -2.0f) : make_float3(2.75f, 4.5f, vector2 ? 0.0f : 8.0f));
        }
        if (mode == 1) {
          auto input = split.GetInput(pxr::TfToken("center"));
          auto cyclic = shader("Cyclic", "ND_add_float", pxr::SdfValueTypeNames->Float);
          ASSERT_TRUE(cyclic.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(cyclic.GetOutput(pxr::TfToken("out"))));
          cyclic.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
          for (const int damage : {0, 1, 2, 3}) {
            if (damage == 0) ASSERT_TRUE(input.ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
            if (damage == 1) ASSERT_TRUE(input.ConnectToSource(cyclic.GetOutput(pxr::TfToken("out"))));
            if (damage == 2) {
              ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
              ASSERT_TRUE(input.Set(0.5f));
            }
            if (damage == 3) ASSERT_TRUE(input.GetAttr().SetConnections({center.GetOutput(pxr::TfToken("out")).GetAttr().GetPath(), cyclic.GetOutput(pxr::TfToken("out")).GetAttr().GetPath()}));
            materialx::Graph unchanged;
            materialx::Node sentinel;
            sentinel.name = "sentinel";
            unchanged.nodes.push_back(sentinel);
            unchanged.has_displacement = true;
            unchanged.displacement.value = 0.42f;
            EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error)) << damage;
            ASSERT_EQ(unchanged.nodes.size(), 1u);
            EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
            EXPECT_TRUE(unchanged.has_displacement);
            EXPECT_FLOAT_EQ(unchanged.displacement.value, 0.42f);
            ASSERT_TRUE(input.ClearSources());
            ASSERT_TRUE(input.ConnectToSource(center.GetOutput(pxr::TfToken("out"))));
          }
        }
      }
    }
  }
}

/* Linked center/radius on ND_circle_float and linked point1/point2/center/
 * radius on ND_line_float were refused with "does not match its exact
 * MaterialX signature". The NodeDefs declare these as ordinary connectable
 * inputs, so linked procedural2d controls must resolve (ND_hexagon_float
 * keeps literal controls). */
namespace {
/* The same retained-USDA fixture scaffolding as the remaining god test TU,
 * copied file-locally: parse an inline USDA material, read and lower it, and
 * find a lowered node by name suffix. */
bool fixture_lower_usda(const string &usda, ShaderGraph *lowered, string *error)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  if (!stage->GetRootLayer()->ImportFromString(usda)) {
    *error = "USDA fixture did not parse";
    return false;
  }
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  if (!material) {
    *error = "fixture has no /Looks/Material";
    return false;
  }
  materialx::Graph graph;
  if (!materialx::read_usdshade_graph(material, &graph, error)) {
    return false;
  }
  return materialx::lower(graph, lowered, error);
}

string fixture_material(const string &surface_source, const string &shaders)
{
  return "#usda 1.0\ndef Scope \"Looks\" {\n def Material \"Material\" {\n"
         "  token outputs:mtlx:surface.connect = <" + surface_source + ">\n" + shaders +
         " }\n}\n";
}

ShaderNode *fixture_find(ShaderGraph &graph, const string &suffix)
{
  for (ShaderNode *node : graph.nodes) {
    const string name = node->name.string();
    if (name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
    {
      return node;
    }
  }
  return nullptr;
}
}  // namespace

TEST(materialx_usdshade_reader, circle_and_line_float_linked_controls)
{
  const string controls =
      "  def Shader \"uv\" {\n"
      "   uniform token info:id = \"ND_constant_vector2\"\n"
      "   float2 inputs:value = (0.1, 0.1)\n"
      "   float2 outputs:out\n"
      "  }\n"
      "  def Shader \"center\" {\n"
      "   uniform token info:id = \"ND_constant_vector2\"\n"
      "   float2 inputs:value = (0.5, 0.5)\n"
      "   float2 outputs:out\n"
      "  }\n"
      "  def Shader \"far\" {\n"
      "   uniform token info:id = \"ND_constant_vector2\"\n"
      "   float2 inputs:value = (0.9, 0.2)\n"
      "   float2 outputs:out\n"
      "  }\n"
      /* A varying radius: a constant_float producer may be folded to a literal. */
      "  def Shader \"radius\" {\n"
      "   uniform token info:id = \"ND_geompropvalue_float\"\n"
      "   uniform string inputs:geomprop = \"shape_radius\"\n"
      "   float inputs:default = 0.25\n"
      "   float outputs:out\n"
      "  }\n";
  const string consumer =
      "   float outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
      "   float inputs:in.connect = </Looks/Material/shape.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n";
  {
    const string usda = fixture_material(
        "/Looks/Material/convert.outputs:out",
        controls +
            "  def Shader \"shape\" {\n"
            "   uniform token info:id = \"ND_circle_float\"\n"
            "   float2 inputs:center.connect = </Looks/Material/center.outputs:out>\n"
            "   float inputs:radius.connect = </Looks/Material/radius.outputs:out>\n"
            "   float2 inputs:texcoord.connect = </Looks/Material/uv.outputs:out>\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(fixture_lower_usda(usda, &lowered, &error)) << error;
    ShaderNode *delta = fixture_find(lowered, "shape.delta");
    ShaderNode *square = fixture_find(lowered, "shape.radius_square");
    ShaderNode *condition = fixture_find(lowered, "shape.condition");
    ASSERT_NE(delta, nullptr);
    ASSERT_NE(square, nullptr);
    ASSERT_NE(condition, nullptr);
    EXPECT_NE(delta->input("Vector2")->link, nullptr);
    EXPECT_NE(square->input("Value1")->link, nullptr);
    EXPECT_EQ(condition->input("Value2")->link, square->output("Value"));
  }
  {
    const string usda = fixture_material(
        "/Looks/Material/convert.outputs:out",
        controls +
            "  def Shader \"shape\" {\n"
            "   uniform token info:id = \"ND_line_float\"\n"
            "   float2 inputs:center.connect = </Looks/Material/center.outputs:out>\n"
            "   float2 inputs:point1.connect = </Looks/Material/center.outputs:out>\n"
            "   float2 inputs:point2.connect = </Looks/Material/far.outputs:out>\n"
            "   float inputs:radius.connect = </Looks/Material/radius.outputs:out>\n"
            "   float2 inputs:texcoord.connect = </Looks/Material/uv.outputs:out>\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(fixture_lower_usda(usda, &lowered, &error)) << error;
    ShaderNode *p_a = fixture_find(lowered, "shape.p_a");
    ShaderNode *b_a = fixture_find(lowered, "shape.b_a");
    ShaderNode *condition = fixture_find(lowered, "shape.condition");
    ASSERT_NE(p_a, nullptr);
    ASSERT_NE(b_a, nullptr);
    ASSERT_NE(condition, nullptr);
    EXPECT_NE(p_a->input("Vector2")->link, nullptr);
    EXPECT_NE(b_a->input("Vector1")->link, nullptr);
    EXPECT_NE(b_a->input("Vector2")->link, nullptr);
    /* ND_line_float compares the distance against the radius itself (no square). */
    EXPECT_NE(condition->input("Value2")->link, nullptr);
    EXPECT_EQ(fixture_find(lowered, "shape.radius_square"), nullptr);
  }
}

/* checkerboard/cloverleaf with an omitted texcoord use the
 * NodeDef's defaultgeomprop UV0 coordinate. */
TEST(materialx_usdshade_reader, checkerboard_and_cloverleaf_default_texcoord_is_uv0)
{
  for (const char *nodedef : {"ND_checkerboard_color3", "ND_cloverleaf_float"}) {
    SCOPED_TRACE(nodedef);
    const bool checker = string(nodedef) == "ND_checkerboard_color3";
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DefaultUV"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader pattern = shader("Pattern");
    pattern.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    if (checker) {
      pattern.CreateInput(pxr::TfToken("color1"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(1.0f));
      pattern.CreateInput(pxr::TfToken("color2"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.0f));
      pattern.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(8.0f, 8.0f));
      pattern.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.0f, 0.0f));
    }
    else {
      pattern.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.5f, 0.5f));
      pattern.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Float).Set(0.5f);
      /* typed but unvalued, as the importer authors an omitted input */
      pattern.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
    }
    pattern.CreateOutput(pxr::TfToken("out"), checker ? pxr::SdfValueTypeNames->Color3f :
                                                        pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface
                    .CreateInput(pxr::TfToken(checker ? "base_color" : "base_weight"),
                                 checker ? pxr::SdfValueTypeNames->Color3f :
                                           pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(pattern.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [&](const materialx::Node &node) {
                                      return node.nodedef == nodedef;
                                    });
    ASSERT_NE(found, graph.nodes.end());
    ASSERT_TRUE(found->links.contains("texcoord"));
    const auto uv = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                 [&](const materialx::Node &node) {
                                   return node.name == found->links.at("texcoord").source_node;
                                 });
    ASSERT_NE(uv, graph.nodes.end());
    EXPECT_EQ(uv->nodedef, "ND_geompropvalue_vector2");
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* grid, crosshatch and ramp declare texcoord
 * defaultgeomprop="UV0"; a typed-but-unvalued (omitted) texcoord reads the UV0 coordinate instead of being refused. */
TEST(materialx_usdshade_reader, grid_crosshatch_ramp_default_texcoord_is_uv0)
{
  for (const char *nodedef : {"ND_grid_color3", "ND_crosshatch_color3", "ND_ramp"}) {
    SCOPED_TRACE(nodedef);
    const bool ramp = string(nodedef) == "ND_ramp";
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DefaultUV"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader pattern = shader("Pattern");
    pattern.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    if (ramp) {
      pattern.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(0);
      pattern.CreateInput(pxr::TfToken("interpolation"), pxr::SdfValueTypeNames->Int).Set(0);
      pattern.CreateInput(pxr::TfToken("num_intervals"), pxr::SdfValueTypeNames->Int).Set(3);
      for (int index = 1; index <= 10; index++) {
        pattern
            .CreateInput(pxr::TfToken("interval" + std::to_string(index)),
                         pxr::SdfValueTypeNames->Float)
            .Set(index <= 3 ? 0.1f + 0.4f * float(index - 1) : 1.0f);
        pattern
            .CreateInput(pxr::TfToken("color" + std::to_string(index)),
                         pxr::SdfValueTypeNames->Color4f)
            .Set(pxr::GfVec4f(0.1f * float(index), 0.2f, 0.3f, 1.0f));
      }
      /* typed but unvalued, as the importer authors an omitted input */
      pattern.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
    }
    else {
      pattern.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(8.0f, 8.0f));
      pattern.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.0f, 0.0f));
      pattern.CreateInput(pxr::TfToken("thickness"), pxr::SdfValueTypeNames->Float).Set(0.05f);
      pattern.CreateInput(pxr::TfToken("staggered"), pxr::SdfValueTypeNames->Bool).Set(false);
      /* typed but unvalued, as the importer authors an omitted input */
      pattern.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
    }
    pattern.CreateOutput(pxr::TfToken("out"), ramp ? pxr::SdfValueTypeNames->Color4f :
                                                     pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader to_color3;
    if (ramp) {
      to_color3 = shader("ToColor3");
      to_color3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
      ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                      .ConnectToSource(pattern.ConnectableAPI(), pxr::TfToken("out")));
      to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    }
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource((ramp ? to_color3 : pattern).ConnectableAPI(),
                                     pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [&](const materialx::Node &node) {
                                      return node.nodedef == nodedef;
                                    });
    ASSERT_NE(found, graph.nodes.end());
    ASSERT_TRUE(found->links.contains("texcoord"));
    EXPECT_FALSE(found->vector2_inputs.contains("texcoord"));
    const auto uv = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                 [&](const materialx::Node &node) {
                                   return node.name == found->links.at("texcoord").source_node;
                                 });
    ASSERT_NE(uv, graph.nodes.end());
    EXPECT_EQ(uv->nodedef, "ND_geompropvalue_vector2");
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* The Boolean and Integer reader chains dispatch every registered NodeDef;
 * they never carried a 2D-shape branch and failed closed at their trailing
 * unsupported-node tails before registration. The family dispatcher's
 * Boolean/Integer mismatch arms must reproduce exactly those tails. The
 * chains are reachable for these producers only through type-inconsistent
 * USD (an authored Bool/Int output on a 2D-shape prim). */
TEST(materialx_usdshade_reader, shape2d_boolean_and_integer_chain_requests_fail_closed)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto shape = [&](const char *name, const pxr::SdfValueTypeName &out_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ShapeGate").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_checkerboard_color3")));
    node.CreateOutput(pxr::TfToken("out"), out_type);
    return node;
  };
  const pxr::UsdShadeShader shape_bool = shape("CheckerBool", pxr::SdfValueTypeNames->Bool);
  const pxr::UsdShadeShader shape_int = shape("CheckerInt", pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader consumer = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ShapeGate/Consumer"));
  pxr::UsdShadeInput flag = consumer.CreateInput(pxr::TfToken("flag"),
                                                 pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(flag.ConnectToSource(shape_bool.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput count = consumer.CreateInput(pxr::TfToken("count"),
                                                  pxr::SdfValueTypeNames->Int);
  ASSERT_TRUE(count.ConnectToSource(shape_int.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  materialx::Link link;
  std::unordered_set<string> active;
  std::unordered_map<string, string> emitted;
  string error;
  EXPECT_FALSE(
      materialx::core_read_boolean_output(flag, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Boolean node 'ND_checkerboard_color3' is not a supported native Boolean "
            "lowerer (ND_constant_boolean and integer-to-boolean convert are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
  error.clear();
  active.clear();
  emitted.clear();
  EXPECT_FALSE(
      materialx::core_read_integer_output(count, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Integer node 'ND_checkerboard_color3' is not a supported native Integer "
            "lowerer (ND_constant_integer, literal integer math, and bool/int converts are "
            "implemented)");
  EXPECT_TRUE(graph.nodes.empty());
}

CCL_NAMESPACE_END
