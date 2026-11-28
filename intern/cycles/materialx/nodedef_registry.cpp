/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/nodedef_registry.h"

#include "materialx/nodedef_families.h"

#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

namespace materialx {

void NodeDefRegistry::add(const char *nodedef_id, const NodeDefHandlers &handlers)
{
  const bool inserted = handlers_.emplace(nodedef_id, handlers).second;
  if (!inserted) {
    /* A duplicate id is a programming error that would silently dispatch the
     * id to whichever family registered first. Fail loudly in every build
     * type, naming the colliding id (an assert disappears under NDEBUG). */
    fprintf(stderr, "Cycles MaterialX: duplicate NodeDef registration for '%s'\n", nodedef_id);
    fflush(stderr);
    abort();
  }
}

const NodeDefHandlers *NodeDefRegistry::find(const string &nodedef_id) const
{
  const auto it = handlers_.find(nodedef_id);
  return it == handlers_.end() ? nullptr : &it->second;
}

const NodeDefRegistry &nodedef_registry()
{
  static const NodeDefRegistry registry = []() {
    NodeDefRegistry built;
    /* Explicit per-family registration, one call per family file. */
    register_closures_combine_nodedefs(built);
    register_closures_leaf_nodedefs(built);
    register_color_nodedefs(built);
    register_color_transform_nodedefs(built);
    register_color4_nodedefs(built);
    register_color4_adapter_nodedefs(built);
    register_color4_composite_nodedefs(built);
    register_color4_mix_nodedefs(built);
    register_combine_separate_nodedefs(built);
    register_conditionals_nodedefs(built);
    register_convolution_nodedefs(built);
    register_conditionals_predicate_nodedefs(built);
    register_core_matrix_nodedefs(built);
    register_core_normalmap_nodedefs(built);
    register_extract_nodedefs(built);
    register_geometric_nodedefs(built);
    register_logic_nodedefs(built);
    register_math_nodedefs(built);
    register_math_color_nodedefs(built);
    register_math_integer_nodedefs(built);
    register_math_range_nodedefs(built);
    register_math_vector_nodedefs(built);
    register_math_vector4_nodedefs(built);
    register_math_smoothstep_nodedefs(built);
    register_noise_nodedefs(built);
    register_ramps_nodedefs(built);
    register_random_nodedefs(built);
    register_shading_util_nodedefs(built);
    register_shapes2d_nodedefs(built);
    register_shapes2d_tiled_nodedefs(built);
    register_surface_interop_nodedefs(built);
    register_surface_models_nodedefs(built);
    register_surface_openpbr_nodedefs(built);
    register_surface_standard_nodedefs(built);
    register_switch_nodedefs(built);
    register_textures_nodedefs(built);
    register_textures_hextiled_nodedefs(built);
    register_textures_misc_nodedefs(built);
    register_triplanar_nodedefs(built);
    register_vector_nodedefs(built);
    return built;
  }();
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
