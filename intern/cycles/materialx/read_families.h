/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

CCL_NAMESPACE_BEGIN

namespace materialx {

class ReaderRegistry;

/* Per-family reader registration, one function per read_<family>.cpp file:
 * the mirror of nodedef_families.h. read_registry.cpp calls each exactly
 * once, in declaration order. */

void register_closures_combine_reader_nodedefs(ReaderRegistry &registry);
void register_closures_lama_reader_nodedefs(ReaderRegistry &registry);
void register_closures_leaf_reader_nodedefs(ReaderRegistry &registry);
void register_color_reader_nodedefs(ReaderRegistry &registry);
void register_color4_reader_nodedefs(ReaderRegistry &registry);
void register_compositing_reader_nodedefs(ReaderRegistry &registry);
void register_conditionals_reader_nodedefs(ReaderRegistry &registry);
void register_convolution_reader_nodedefs(ReaderRegistry &registry);
void register_convert_reader_nodedefs(ReaderRegistry &registry);
void register_math_reader_nodedefs(ReaderRegistry &registry);
void register_math_color_reader_nodedefs(ReaderRegistry &registry);
void register_math_integer_reader_nodedefs(ReaderRegistry &registry);
void register_math_vector_reader_nodedefs(ReaderRegistry &registry);
void register_matrix_reader_nodedefs(ReaderRegistry &registry);
void register_geometric_reader_nodedefs(ReaderRegistry &registry);
void register_gltf_textures_reader_nodedefs(ReaderRegistry &registry);
void register_noise_reader_nodedefs(ReaderRegistry &registry);
void register_ramps_reader_nodedefs(ReaderRegistry &registry);
void register_random_reader_nodedefs(ReaderRegistry &registry);
void register_shading_util_reader_nodedefs(ReaderRegistry &registry);
void register_shapes2d_reader_nodedefs(ReaderRegistry &registry);
void register_surface_interop_reader_nodedefs(ReaderRegistry &registry);
void register_surface_models_reader_nodedefs(ReaderRegistry &registry);
void register_textures_reader_nodedefs(ReaderRegistry &registry);
void register_textures_hextiled_reader_nodedefs(ReaderRegistry &registry);
void register_textures_misc_reader_nodedefs(ReaderRegistry &registry);
void register_triplanar_reader_nodedefs(ReaderRegistry &registry);
void register_vector_reader_nodedefs(ReaderRegistry &registry);
void register_vector_adapters_reader_nodedefs(ReaderRegistry &registry);

}  // namespace materialx

CCL_NAMESPACE_END
