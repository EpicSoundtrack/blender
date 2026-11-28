/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_registry.h"

#include "materialx/read_families.h"

#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

namespace materialx {

void ReaderRegistry::add(const char *nodedef_id, const ReaderHandlers &handlers)
{
  const bool inserted = handlers_.emplace(nodedef_id, handlers).second;
  if (!inserted) {
    /* A duplicate id is a programming error that would silently dispatch the
     * id to whichever family registered first. Fail loudly in every build
     * type, naming the colliding id (an assert disappears under NDEBUG). */
    fprintf(
        stderr, "Cycles MaterialX: duplicate NodeDef reader registration for '%s'\n", nodedef_id);
    fflush(stderr);
    abort();
  }
}

const ReaderHandlers *ReaderRegistry::find(const string &nodedef_id) const
{
  const auto it = handlers_.find(nodedef_id);
  return it == handlers_.end() ? nullptr : &it->second;
}

const ReaderRegistry &reader_registry()
{
  static const ReaderRegistry registry = []() {
    ReaderRegistry built;
    /* Explicit per-family registration, one call per family file. */
    register_closures_combine_reader_nodedefs(built);
    register_closures_lama_reader_nodedefs(built);
    register_closures_leaf_reader_nodedefs(built);
    register_color_reader_nodedefs(built);
    register_color4_reader_nodedefs(built);
    register_compositing_reader_nodedefs(built);
    register_conditionals_reader_nodedefs(built);
    register_convolution_reader_nodedefs(built);
    register_convert_reader_nodedefs(built);
    register_math_reader_nodedefs(built);
    register_math_color_reader_nodedefs(built);
    register_math_integer_reader_nodedefs(built);
    register_math_vector_reader_nodedefs(built);
    register_matrix_reader_nodedefs(built);
    register_geometric_reader_nodedefs(built);
    register_gltf_textures_reader_nodedefs(built);
    register_noise_reader_nodedefs(built);
    register_ramps_reader_nodedefs(built);
    register_random_reader_nodedefs(built);
    register_shading_util_reader_nodedefs(built);
    register_shapes2d_reader_nodedefs(built);
    register_surface_interop_reader_nodedefs(built);
    register_surface_models_reader_nodedefs(built);
    register_textures_reader_nodedefs(built);
    register_textures_hextiled_reader_nodedefs(built);
    register_textures_misc_reader_nodedefs(built);
    register_triplanar_reader_nodedefs(built);
    register_vector_reader_nodedefs(built);
    register_vector_adapters_reader_nodedefs(built);
    return built;
  }();
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
