/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX matrix family reader: the literal matrix33/44 arithmetic and
 * creatematrix branches of the two matrix typed chains, the
 * transformmatrix consumer branches of the vector2/vector3/vector4 chains,
 * and the determinant branch of the float chain. The matrix family's
 * LOWERING stays in graph.cpp for now: its validate/creation branches and
 * lower()'s runtime matrix passes share one recursive fold surface that the
 * current registry hooks cannot carry (measured at the split; see the
 * verification records). The shared fold and operand-reader services
 * (fold_full16_matrix44_input, the runtime-select consumer, the matrix
 * conditional-operand readers) also stay in usdshade_reader.cpp -- the
 * staying matrix-conditional chain branches call them there -- and are
 * reached through core_ forwarders. */
constexpr const char *add_matrix33_id = "ND_add_matrix33";
constexpr const char *add_matrix33fa_id = "ND_add_matrix33FA";
constexpr const char *add_matrix44_id = "ND_add_matrix44";
constexpr const char *add_matrix44fa_id = "ND_add_matrix44FA";
constexpr const char *subtract_matrix33_id = "ND_subtract_matrix33";
constexpr const char *subtract_matrix33fa_id = "ND_subtract_matrix33FA";
constexpr const char *subtract_matrix44_id = "ND_subtract_matrix44";
constexpr const char *subtract_matrix44fa_id = "ND_subtract_matrix44FA";
constexpr const char *multiply_matrix33_id = "ND_multiply_matrix33";
constexpr const char *multiply_matrix44_id = "ND_multiply_matrix44";
constexpr const char *divide_matrix33_id = "ND_divide_matrix33";
constexpr const char *divide_matrix44_id = "ND_divide_matrix44";
constexpr const char *transpose_matrix33_id = "ND_transpose_matrix33";
constexpr const char *transpose_matrix44_id = "ND_transpose_matrix44";
constexpr const char *invertmatrix_matrix33_id = "ND_invertmatrix_matrix33";
constexpr const char *invertmatrix_matrix44_id = "ND_invertmatrix_matrix44";
constexpr const char *determinant_matrix33_id = "ND_determinant_matrix33";
constexpr const char *determinant_matrix44_id = "ND_determinant_matrix44";
constexpr const char *creatematrix_vector3_matrix33_id = "ND_creatematrix_vector3_matrix33";
constexpr const char *creatematrix_vector3_matrix44_id = "ND_creatematrix_vector3_matrix44";
constexpr const char *creatematrix_vector4_matrix44_id = "ND_creatematrix_vector4_matrix44";
constexpr const char *transformmatrix_vector2m3_id = "ND_transformmatrix_vector2M3";
constexpr const char *transformmatrix_vector3_id = "ND_transformmatrix_vector3";
constexpr const char *transformmatrix_vector3m4_id = "ND_transformmatrix_vector3M4";
constexpr const char *transformmatrix_vector4_id = "ND_transformmatrix_vector4";

/* Family-domain predicate copies (the usdshade_reader.cpp originals moved
 * with this family's branches). */
bool is_matrix33_literal_arithmetic(const string &nodedef)
{
  return nodedef == add_matrix33_id || nodedef == add_matrix33fa_id ||
         nodedef == subtract_matrix33_id || nodedef == subtract_matrix33fa_id ||
         nodedef == multiply_matrix33_id || nodedef == divide_matrix33_id ||
         nodedef == transpose_matrix33_id || nodedef == invertmatrix_matrix33_id;
}

bool is_matrix44_literal_arithmetic(const string &nodedef)
{
  return nodedef == add_matrix44_id || nodedef == add_matrix44fa_id ||
         nodedef == subtract_matrix44_id || nodedef == subtract_matrix44fa_id ||
         nodedef == multiply_matrix44_id || nodedef == divide_matrix44_id ||
         nodedef == transpose_matrix44_id || nodedef == invertmatrix_matrix44_id;
}

bool matrix_arithmetic_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_matrix33fa_id || nodedef == subtract_matrix33fa_id ||
         nodedef == add_matrix44fa_id || nodedef == subtract_matrix44fa_id;
}

bool matrix_arithmetic_is_unary(const string &nodedef)
{
  return nodedef == transpose_matrix33_id || nodedef == invertmatrix_matrix33_id ||
         nodedef == transpose_matrix44_id || nodedef == invertmatrix_matrix44_id;
}

bool is_creatematrix_matrix33(const string &nodedef)
{
  return nodedef == creatematrix_vector3_matrix33_id;
}

bool is_creatematrix_matrix44(const string &nodedef)
{
  return nodedef == creatematrix_vector3_matrix44_id ||
         nodedef == creatematrix_vector4_matrix44_id;
}

bool is_transformmatrix_vector2(const string &nodedef)
{
  return nodedef == transformmatrix_vector2m3_id;
}

bool is_transformmatrix_vector3(const string &nodedef)
{
  return nodedef == transformmatrix_vector3_id || nodedef == transformmatrix_vector3m4_id;
}

bool is_transformmatrix_vector4(const string &nodedef)
{
  return nodedef == transformmatrix_vector4_id;
}

/* Checked lookup for a key the handler itself just filled (the insert-
 * then-read replacement for the raw map lookup idiom). */
template<class Map>
const typename Map::mapped_type *find_value(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* --- Matrix33 chain branches (verbatim; each reproduces its branch's own
 * memoizing commit against the chain's shader-path-keyed memo). --- */

bool read_matrix33_arithmetic_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node arithmetic;
  arithmetic.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  arithmetic.nodedef = nodedef;
  const bool unary = matrix_arithmetic_is_unary(nodedef);
  const bool scalar_second = matrix_arithmetic_uses_scalar_second(nodedef);
  const int expected_inputs = 1 + int(!unary);
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Matrix3d ||
      int(source_shader.GetInputs().size()) != expected_inputs ||
      source_shader.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message, nodedef + " requires exact Matrix3d arithmetic signature");
    return false;
  }
  for (const char *name : {"in1", "in2"}) {
    if (string(name) == "in2" && unary) {
      break;
    }
    if (string(name) == "in2" && scalar_second) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      const float *scalar = nullptr;
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          operand.HasConnectedSource() || !operand.Get(&arithmetic.inputs[name]) ||
          (scalar = find_value(arithmetic.inputs, name)) == nullptr || !std::isfinite(*scalar))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input 'in2'");
        return false;
      }
    }
    else if (!core_read_matrix33_conditional_operand(source_shader,
                                                     nodedef,
                                                     name,
                                                     graph,
                                                     &arithmetic,
                                                     ctx.active_shaders,
                                                     ctx.emitted_shaders,
                                                     ctx.depth,
                                                     ctx.error_message,
                                                     unary ? "in" : name))
    {
      return false;
    }
  }
  arithmetic.outputs["out"] = Type::Matrix33;
  *result = {arithmetic.name, "out", Type::Matrix33};
  ctx.emitted_shaders->emplace(shader_path, arithmetic.name);
  graph->nodes.push_back(std::move(arithmetic));
  return true;
}

bool read_creatematrix_matrix33_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  /* Rows are literal or connected vector3s; a connected row makes a runtime
   * Matrix33 that graph.cpp's runtime Matrix33 pass consumes. */
  std::unordered_set<string> active_row_shaders;
  Node create;
  create.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  create.nodedef = nodedef;
  const auto read_row = [&](const char *name) {
    return core_read_vector3_operand(source_shader,
                                     nodedef,
                                     name,
                                     graph,
                                     &create,
                                     &active_row_shaders,
                                     ctx.depth + 1,
                                     ctx.error_message);
  };
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!core_shader_has_exact_signature(
          source_shader, {"in1", "in2", "in3"}, {"out"}, ctx.error_message) ||
      !output || output.GetTypeName() != pxr::SdfValueTypeNames->Matrix3d ||
      !read_row("in1") || !read_row("in2") || !read_row("in3"))
  {
    return false;
  }
  create.outputs["out"] = Type::Matrix33;
  *result = {create.name, "out", Type::Matrix33};
  ctx.emitted_shaders->emplace(shader_path, create.name);
  graph->nodes.push_back(std::move(create));
  return true;
}

/* --- Matrix44 chain branches (verbatim). --- */

bool read_matrix44_arithmetic_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node arithmetic;
  arithmetic.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  arithmetic.nodedef = nodedef;
  const bool unary = matrix_arithmetic_is_unary(nodedef);
  const bool scalar_second = matrix_arithmetic_uses_scalar_second(nodedef);
  const int expected_inputs = 1 + int(!unary);
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
      int(source_shader.GetInputs().size()) != expected_inputs ||
      source_shader.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message, nodedef + " requires exact Matrix4d arithmetic signature");
    return false;
  }
  for (const char *name : {"in1", "in2"}) {
    if (string(name) == "in2" && unary) {
      break;
    }
    if (string(name) == "in2" && nodedef == divide_matrix44_id) {
      /* A static affine divisor reached through ND_constant_matrix44 (or
       * another full16-foldable static node) is the literal in2 of the
       * multiply-by-inverse route below. */
      const int divisor_fold = core_fold_static_affine_divisor44(
          source_shader, &arithmetic, ctx.depth, ctx.error_message);
      if (divisor_fold < 0) {
        return false;
      }
      if (divisor_fold > 0) {
        continue;
      }
    }
    if (string(name) == "in2" && scalar_second) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      const float *scalar = nullptr;
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          operand.HasConnectedSource() || !operand.Get(&arithmetic.inputs[name]) ||
          (scalar = find_value(arithmetic.inputs, name)) == nullptr || !std::isfinite(*scalar))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input 'in2'");
        return false;
      }
    }
    else if (!core_read_matrix44_conditional_operand(
                 source_shader,
                 nodedef,
                 name,
                 graph,
                 &arithmetic,
                 ctx.active_shaders,
                 ctx.emitted_shaders,
                 ctx.depth,
                 ctx.error_message,
                 (nodedef == add_matrix44_id || nodedef == subtract_matrix44_id) &&
                     string(name) == "in2",
                 false,
                 unary ? "in" : name))
    {
      return false;
    }
  }
  const std::array<float, 16> *divisor = find_value(arithmetic.matrix44_inputs, "in2");
  if (nodedef == divide_matrix44_id && arithmetic.links.contains("in1") && divisor != nullptr &&
      !arithmetic.links.contains("in2"))
  {
    /* genglsl divide_matrix44 is mx_inverse(in2) * in1 and multiply_matrix44
     * is in2 * in1, so a runtime in1 over a literal in2 is exactly
     * multiply(in1, inverse(in2)) -- lowered by the runtime element-wise
     * Matrix44 route. The inverse is precomputed in float32 like the static
     * full16 fold. */
    std::array<float, 16> inverse{};
    if (!core_full16_inverse(*divisor, &inverse)) {
      core_set_error(ctx.error_message, nodedef + " requires a nonsingular finite literal 'in2'");
      return false;
    }
    arithmetic.nodedef = multiply_matrix44_id;
    arithmetic.matrix44_inputs["in2"] = inverse;
  }
  arithmetic.outputs["out"] = Type::Matrix44;
  *result = {arithmetic.name, "out", Type::Matrix44};
  ctx.emitted_shaders->emplace(shader_path, arithmetic.name);
  graph->nodes.push_back(std::move(arithmetic));
  return true;
}

bool read_creatematrix_matrix44_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Node create;
  create.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  create.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
      source_shader.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message, nodedef + " requires Matrix4d output 'out'");
    return false;
  }
  if (nodedef == creatematrix_vector3_matrix44_id) {
    if (!core_shader_has_exact_signature(
            source_shader, {"in1", "in2", "in3", "in4"}, {"out"}, ctx.error_message) ||
        !core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in1",
                                   graph,
                                   &create,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message) ||
        !core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in2",
                                   graph,
                                   &create,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message) ||
        !core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in3",
                                   graph,
                                   &create,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message) ||
        !core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in4",
                                   graph,
                                   &create,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  else {
    /* Each vector4 row is a literal or a connected vector4. A connected row
     * makes a runtime matrix that only ND_transformmatrix_vector4 (directly
     * or through ND_invertmatrix_matrix44) can consume -- graph.cpp's
     * validate() enforces that boundary. */
    if (!core_shader_has_exact_signature(
            source_shader, {"in1", "in2", "in3", "in4"}, {"out"}, ctx.error_message))
    {
      return false;
    }
    for (const char *row : {"in1", "in2", "in3", "in4"}) {
      if (!core_read_vector4_operand(source_shader,
                                     nodedef,
                                     row,
                                     graph,
                                     &create,
                                     ctx.active_shaders,
                                     ctx.depth + 1,
                                     ctx.error_message))
      {
        return false;
      }
    }
  }
  create.outputs["out"] = Type::Matrix44;
  *result = {create.name, "out", Type::Matrix44};
  ctx.emitted_shaders->emplace(shader_path, create.name);
  graph->nodes.push_back(std::move(create));
  return true;
}

/* --- Transformmatrix consumer branches of the vector typed chains
 * (verbatim; each reproduces its chain's commit). --- */

bool read_transformmatrix_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  switch (core_read_runtime_matrix_select_consumer(source_shader,
                                                   nodedef,
                                                   Type::Vector4,
                                                   graph,
                                                   ctx.active_shaders,
                                                   ctx.depth,
                                                   result,
                                                   ctx.error_message))
  {
    case RuntimeMatrixSelect::Error:
      return false;
    case RuntimeMatrixSelect::Done:
      ctx.emitted_shaders->emplace(shader_path, result->source_node);
      return true;
    case RuntimeMatrixSelect::NotApplicable:
      break;
  }
  Node transform;
  transform.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  transform.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!core_shader_has_exact_signature(source_shader, {"in", "mat"}, {"out"}, ctx.error_message) ||
      !output || output.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
      /* Literal or connected 'in': graph.cpp lowers a connected/varying
       * operand through the runtime per-element v*M expression. */
      !core_read_vector4_operand(source_shader,
                                 nodedef,
                                 "in",
                                 graph,
                                 &transform,
                                 ctx.active_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message) ||
      !core_read_matrix44_conditional_operand(source_shader,
                                              nodedef,
                                              "mat",
                                              graph,
                                              &transform,
                                              ctx.active_shaders,
                                              ctx.emitted_shaders,
                                              ctx.depth,
                                              ctx.error_message,
                                              false,
                                              true))
  {
    return false;
  }
  transform.outputs["out"] = Type::Vector4;
  *result = {transform.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, transform.name);
  graph->nodes.push_back(std::move(transform));
  return true;
}

bool read_transformmatrix_vector3_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  switch (core_read_runtime_matrix_select_consumer(
      source, nodedef, Type::Vector3, graph, ctx.active_shaders, ctx.depth, result,
      ctx.error_message))
  {
    case RuntimeMatrixSelect::Error:
      return false;
    case RuntimeMatrixSelect::Done:
      return true;
    case RuntimeMatrixSelect::NotApplicable:
      break;
  }
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool matrix44 = nodedef == transformmatrix_vector3m4_id;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!core_shader_has_exact_signature(source, {"in", "mat"}, {"out"}, ctx.error_message) ||
      !output || !core_is_usd_vector3_type(output.GetTypeName()) ||
      /* 'in' is a literal XOR a connected vector3 for both matrix sizes. */
      !core_read_vector3_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message) ||
      !(matrix44 ? core_read_matrix44_conditional_operand(source,
                                                          nodedef,
                                                          "mat",
                                                          graph,
                                                          &node,
                                                          ctx.active_shaders,
                                                          nullptr,
                                                          ctx.depth,
                                                          ctx.error_message,
                                                          false,
                                                          true) :
                   core_read_matrix33_conditional_operand(source,
                                                          nodedef,
                                                          "mat",
                                                          graph,
                                                          &node,
                                                          ctx.active_shaders,
                                                          nullptr,
                                                          ctx.depth,
                                                          ctx.error_message)))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_transformmatrix_vector2_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  switch (core_read_runtime_matrix_select_consumer(
      source, nodedef, Type::Vector2, graph, ctx.active_shaders, ctx.depth, result,
      ctx.error_message))
  {
    case RuntimeMatrixSelect::Error:
      return false;
    case RuntimeMatrixSelect::Done:
      return true;
    case RuntimeMatrixSelect::NotApplicable:
      break;
  }
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!core_shader_has_exact_signature(source, {"in", "mat"}, {"out"}, ctx.error_message) ||
      !output || output.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      /* 'in' is a literal or a connected vector2; a connected one lowers
       * through graph.cpp's runtime Matrix33 pass. */
      !core_read_vector2_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message) ||
      !core_read_matrix33_conditional_operand(
          source, nodedef, "mat", graph, &node, ctx.active_shaders, nullptr, ctx.depth,
          ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Float chain branch (self-committing against the chain's memo key). --- */

bool read_determinant_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const bool matrix44 = nodedef == determinant_matrix44_id;
  if (!core_shader_has_exact_signature(source, {"in"}, {"out"}, ctx.error_message) ||
      source.GetInput(pxr::TfToken("in")).GetTypeName() !=
          (matrix44 ? pxr::SdfValueTypeNames->Matrix4d : pxr::SdfValueTypeNames->Matrix3d) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(ctx.error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (matrix44) {
    if (!core_read_matrix44_conditional_operand(source,
                                                nodedef,
                                                "in",
                                                graph,
                                                &node,
                                                ctx.active_shaders,
                                                ctx.float_emitted_shaders,
                                                ctx.depth,
                                                ctx.error_message,
                                                false,
                                                true))
    {
      return false;
    }
  }
  else if (!core_read_matrix33_conditional_operand(source,
                                                   nodedef,
                                                   "in",
                                                   graph,
                                                   &node,
                                                   ctx.active_shaders,
                                                   ctx.float_emitted_shaders,
                                                   ctx.depth,
                                                   ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: the matrix family's branches across the typed chains,
 * dispatched by the calling chain's output type. A family id reaching a
 * chain that had no branch for it fell through to that chain's
 * unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim (every registered id intercepts all ten hooked chains). */
bool read_matrix_family(const pxr::UsdShadeShader &source,
                        const string &nodedef,
                        const string &shader_path,
                        const Type output_type,
                        const ReadContext &ctx,
                        Link *result)
{
  switch (output_type) {
    case Type::Matrix33:
      if (is_matrix33_literal_arithmetic(nodedef)) {
        return read_matrix33_arithmetic_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_creatematrix_matrix33(nodedef)) {
        return read_creatematrix_matrix33_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Matrix33 node '" + nodedef +
                         "' is not a supported native Matrix33 lowerer (only "
                         "ND_constant_matrix33, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Matrix44:
      if (is_matrix44_literal_arithmetic(nodedef)) {
        return read_matrix44_arithmetic_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_creatematrix_matrix44(nodedef)) {
        return read_creatematrix_matrix44_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Matrix44 node '" + nodedef +
                         "' is not a supported native Matrix44 lowerer (only "
                         "ND_constant_matrix44, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Vector4:
      if (is_transformmatrix_vector4(nodedef)) {
        return read_transformmatrix_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Vector3:
      if (is_transformmatrix_vector3(nodedef)) {
        return read_transformmatrix_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (is_transformmatrix_vector2(nodedef)) {
        return read_transformmatrix_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == determinant_matrix33_id || nodedef == determinant_matrix44_id) {
        return read_determinant_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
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
    default:
      /* Only the ten typed chains dispatch through the reader registry;
       * any other output type is unreachable. */
      return false;
  }
}

}  // namespace

void register_matrix_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_matrix_family};
  for (const char *id : {add_matrix33_id,
                         add_matrix33fa_id,
                         add_matrix44_id,
                         add_matrix44fa_id,
                         subtract_matrix33_id,
                         subtract_matrix33fa_id,
                         subtract_matrix44_id,
                         subtract_matrix44fa_id,
                         multiply_matrix33_id,
                         multiply_matrix44_id,
                         divide_matrix33_id,
                         divide_matrix44_id,
                         transpose_matrix33_id,
                         transpose_matrix44_id,
                         invertmatrix_matrix33_id,
                         invertmatrix_matrix44_id,
                         determinant_matrix33_id,
                         determinant_matrix44_id,
                         creatematrix_vector3_matrix33_id,
                         creatematrix_vector3_matrix44_id,
                         creatematrix_vector4_matrix44_id,
                         transformmatrix_vector2m3_id,
                         transformmatrix_vector3_id,
                         transformmatrix_vector3m4_id,
                         transformmatrix_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
