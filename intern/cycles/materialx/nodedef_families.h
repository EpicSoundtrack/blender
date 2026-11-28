/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

CCL_NAMESPACE_BEGIN

namespace materialx {

class NodeDefRegistry;

/* Per-family NodeDef registration, one function per lower_<family>.cpp file.
 * nodedef_registry.cpp calls each exactly once, in declaration order. */

void register_closures_combine_nodedefs(NodeDefRegistry &registry);
void register_closures_leaf_nodedefs(NodeDefRegistry &registry);
void register_color_nodedefs(NodeDefRegistry &registry);
void register_color_transform_nodedefs(NodeDefRegistry &registry);
void register_color4_nodedefs(NodeDefRegistry &registry);
void register_color4_adapter_nodedefs(NodeDefRegistry &registry);
void register_color4_composite_nodedefs(NodeDefRegistry &registry);
void register_color4_mix_nodedefs(NodeDefRegistry &registry);
void register_combine_separate_nodedefs(NodeDefRegistry &registry);
void register_conditionals_nodedefs(NodeDefRegistry &registry);
void register_convolution_nodedefs(NodeDefRegistry &registry);
void register_conditionals_predicate_nodedefs(NodeDefRegistry &registry);
/* lower_core.cpp: the matrix family under the step-15 P10.1 ruling (core, not
 * a family file — the branches, fold/runtime surface and runtime post-passes
 * live whole in lower_core.cpp). */
void register_core_matrix_nodedefs(NodeDefRegistry &registry);
/* lower_core.cpp: the normalmap pair (step 15; the cross-pass pre-scale
 * state rides LowerContext::normalmap_scale_nodes). */
void register_core_normalmap_nodedefs(NodeDefRegistry &registry);
void register_extract_nodedefs(NodeDefRegistry &registry);
void register_geometric_nodedefs(NodeDefRegistry &registry);
void register_logic_nodedefs(NodeDefRegistry &registry);
void register_math_nodedefs(NodeDefRegistry &registry);
void register_math_color_nodedefs(NodeDefRegistry &registry);
void register_math_integer_nodedefs(NodeDefRegistry &registry);
void register_math_range_nodedefs(NodeDefRegistry &registry);
void register_math_vector_nodedefs(NodeDefRegistry &registry);
void register_math_vector4_nodedefs(NodeDefRegistry &registry);
void register_math_smoothstep_nodedefs(NodeDefRegistry &registry);
void register_noise_nodedefs(NodeDefRegistry &registry);
void register_ramps_nodedefs(NodeDefRegistry &registry);
void register_random_nodedefs(NodeDefRegistry &registry);
void register_shading_util_nodedefs(NodeDefRegistry &registry);
void register_shapes2d_nodedefs(NodeDefRegistry &registry);
void register_shapes2d_tiled_nodedefs(NodeDefRegistry &registry);
void register_surface_interop_nodedefs(NodeDefRegistry &registry);
void register_surface_models_nodedefs(NodeDefRegistry &registry);
void register_surface_openpbr_nodedefs(NodeDefRegistry &registry);
void register_surface_standard_nodedefs(NodeDefRegistry &registry);
void register_switch_nodedefs(NodeDefRegistry &registry);
void register_textures_nodedefs(NodeDefRegistry &registry);
void register_textures_hextiled_nodedefs(NodeDefRegistry &registry);
void register_textures_misc_nodedefs(NodeDefRegistry &registry);
void register_triplanar_nodedefs(NodeDefRegistry &registry);
void register_vector_nodedefs(NodeDefRegistry &registry);

}  // namespace materialx

CCL_NAMESPACE_END
