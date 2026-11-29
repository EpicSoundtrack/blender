/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>
#include <string>

namespace blender {

struct Image;

/* Create python module _cycles used by addon. */
void *CCL_python_module_init();

void CCL_log_init();
void CCL_implicit_sharing_init();

/* Texture cache generation. */

bool CCL_resolve_texture_cache(const Image *image,
                               const char *filepath,
                               const char *texture_cache_directory,
                               std::string &r_tx_filepath);

bool CCL_generate_texture_cache(const Image *image,
                                const char *filepath,
                                const char *texture_cache_directory = "");

/* MaterialX source assignment for the USD importer.
 *
 * Both functions are defined only in builds with WITH_MATERIALX (the
 * assignment additionally requires WITH_USD); callers guard accordingly.
 * The opaque pointer keeps pxr types out of this boundary header -- both
 * sides compile against the same USD. */

/**
 * Read the UsdShadeMaterial (`usd_shade_material` is a
 * `const pxr::UsdShadeMaterial *`) into the MaterialX intermediate graph and
 * assign it to the process-wide source registry under the ORIGINAL
 * Material's session_uid. Returns false with `r_error` set when the material
 * could not be read into the MaterialX IR; the caller keeps its existing
 * conversion (the imported USD Preview Surface node tree stays the
 * persistent form a saved .blend keeps either way).
 */
bool CCL_materialx_assign_material_source(uint32_t material_session_uid,
                                          const void *usd_shade_material,
                                          std::string *r_error);

/**
 * Drop the registry entry for a material, if any; used by the USD import
 * rollback for materials it rolls back. Returns false when none existed.
 */
bool CCL_materialx_clear_material_source(uint32_t material_session_uid);

}  // namespace blender
