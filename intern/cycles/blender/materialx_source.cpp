/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/materialx_source.h"

#include "blender/CCL_api.h"

#if defined(WITH_USD)
#  include <pxr/usd/sdf/layer.h>
#  include <pxr/usd/sdf/path.h>
#  include <pxr/usd/usd/stage.h>
#  include <pxr/usd/usdShade/material.h>
#endif

#include "materialx/graph.h"
#include "materialx/source_registry.h"
#if defined(WITH_USD)
#  include "materialx/usdshade_reader.h"
#endif

#include "util/log.h"

#include "DNA_ID.h"
#include "DNA_material_types.h"

CCL_NAMESPACE_BEGIN

uint32_t materialx_source_key(const blender::ID &id)
{
  /* Rationale in materialx_source.h: evaluated copies do not carry the
   * original's session_uid, they point at the original through orig_id. */
  return id.orig_id ? id.orig_id->session_uid : id.session_uid;
}

bool build_materialx_graph_from_source_registry(const blender::Material &material,
                                                ShaderGraph *graph)
{
  const materialx::MaterialXSource *source = materialx::source_registry().lookup(
      materialx_source_key(material.id));
  if (source == nullptr) {
    return false;
  }

  string error;
  if (!materialx::lower(source->graph, graph, &error)) {
    /* Fail closed, like the ID-property authority arm: the material stays
     * selected and renders the (empty) graph instead of an unrelated node
     * tree. One stable log line for external log consumers; the structured
     * error-shader channel replaces this arm in a later phase. */
    LOG_ERROR << "MaterialX source could not be lowered: " << error;
  }
  return true;
}

bool clear_materialx_source(const uint32_t material_session_uid)
{
  return materialx::source_registry().clear(material_session_uid);
}

#if defined(WITH_USD)
bool assign_materialx_source_from_usda(const uint32_t material_session_uid,
                                       const string &usda,
                                       const string &material_path,
                                       string *r_phase,
                                       string *r_error,
                                       uint64_t *r_revision)
{
  *r_phase = "parse";
  *r_error = "";
  *r_revision = 0;

  if (material_path.empty() || material_path[0] != '/') {
    *r_error = "MaterialX source material path must be an absolute prim path";
    return false;
  }

  const pxr::SdfLayerRefPtr layer = pxr::SdfLayer::CreateAnonymous(".usda");
  if (!layer || !layer->ImportFromString(usda)) {
    *r_error = "MaterialX source USDA could not be parsed";
    return false;
  }

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(layer);
  if (!stage) {
    *r_error = "MaterialX source USD stage could not be opened";
    return false;
  }

  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath(material_path)));
  if (!material) {
    *r_error = "MaterialX source material path is missing or not a material";
    return false;
  }

  *r_phase = "read";
  materialx::Graph source;
  if (!materialx::read_usdshade_graph(material, &source, r_error)) {
    return false;
  }

  *r_phase = "assigned";
  *r_revision = materialx::source_registry().assign(
      material_session_uid, std::move(source), "assigned:usda|" + material_path);
  return true;
}
#endif

CCL_NAMESPACE_END

/* The CCL_api boundary for the USD importer (declared in CCL_api.h). */

namespace blender {

#if defined(WITH_USD)
bool CCL_materialx_assign_material_source(const uint32_t material_session_uid,
                                          const void *usd_shade_material,
                                          std::string *r_error)
{
  const pxr::UsdShadeMaterial *material = static_cast<const pxr::UsdShadeMaterial *>(
      usd_shade_material);
  if (material == nullptr || !*material) {
    if (r_error) {
      *r_error = "MaterialX source assignment requires a valid UsdShadeMaterial";
    }
    return false;
  }

  ccl::materialx::Graph source;
  ccl::string error;
  if (!ccl::materialx::read_usdshade_graph(*material, &source, &error)) {
    if (r_error) {
      *r_error = std::string(error.c_str());
    }
    return false;
  }

  const pxr::UsdPrim prim = material->GetPrim();
  const std::string identity = prim.GetStage()->GetRootLayer()->GetIdentifier() + "|" +
                               prim.GetPath().GetAsString();
  ccl::materialx::source_registry().assign(
      material_session_uid, std::move(source), ccl::string(identity.c_str()));
  return true;
}
#endif

bool CCL_materialx_clear_material_source(const uint32_t material_session_uid)
{
  return ccl::materialx::source_registry().clear(material_session_uid);
}

void CCL_materialx_alias_material_source(const uint32_t alias_session_uid,
                                         const uint32_t original_session_uid)
{
  ccl::materialx::source_registry().alias(alias_session_uid, original_session_uid);
}

bool CCL_materialx_unalias_material_source(const uint32_t alias_session_uid)
{
  return ccl::materialx::source_registry().unalias(alias_session_uid);
}

}  // namespace blender
