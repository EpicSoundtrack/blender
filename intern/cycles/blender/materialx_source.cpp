/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/materialx_source.h"

#include <exception>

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

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/log.h"

#include "BKE_lib_id.hh"

#include "BLI_listbase.hh"
#include "BLI_utildefines.hh"

#include "DNA_ID.h"
#include "DNA_material_types.h"
#include "DNA_userdef_types.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

CCL_NAMESPACE_BEGIN

uint32_t materialx_source_key(const blender::ID &id)
{
  /* Rationale in materialx_source.h: evaluated copies do not carry the
   * original's session_uid, they point at the original through orig_id. */
  return id.orig_id ? id.orig_id->session_uid : id.session_uid;
}

/* Remove everything a failed lowering added to the graph, links included, so
 * no surviving node keeps a link into a node that no longer exists. Only
 * linked sockets are unlinked: ShaderGraph::disconnect(ShaderInput *) requires
 * a link. */
static void roll_back_added_nodes(ShaderGraph *graph, const size_t original_node_count)
{
  for (size_t i = original_node_count; i < graph->nodes.size(); i++) {
    ShaderNode *node = graph->nodes[i];
    for (ShaderInput *input : node->inputs) {
      if (input->link != nullptr) {
        graph->disconnect(input);
      }
    }
    for (ShaderOutput *output : node->outputs) {
      if (!output->links.empty()) {
        graph->disconnect(output);
      }
    }
  }
  graph->nodes.resize(original_node_count);
}

string format_lowering_failure_message(const string &material_name,
                                       const uint64_t revision,
                                       const string &reason)
{
  /* The name sits between quotes on a line that consumers match with a lazy
   * "up to the first quote, comma, revision" segment, so it may contain
   * neither a quote (a name spelling out that terminator would end the
   * segment early) nor anything that splits the line. Quotes become
   * apostrophes; every line-splitting character becomes a space: the C0
   * controls (CR and LF included), DEL, and the UTF-8 forms of NEL (U+0085),
   * LINE SEPARATOR (U+2028) and PARAGRAPH SEPARATOR (U+2029). */
  string name;
  name.reserve(material_name.size());
  for (size_t i = 0; i < material_name.size(); i++) {
    const unsigned char c = static_cast<unsigned char>(material_name[i]);
    if (c == '"') {
      name += '\'';
    }
    else if (c < 0x20 || c == 0x7f) {
      name += ' ';
    }
    else if (c == 0xc2 && i + 1 < material_name.size() &&
             static_cast<unsigned char>(material_name[i + 1]) == 0x85)
    {
      name += ' ';
      i += 1;
    }
    else if (c == 0xe2 && i + 2 < material_name.size() &&
             static_cast<unsigned char>(material_name[i + 1]) == 0x80 &&
             (static_cast<unsigned char>(material_name[i + 2]) == 0xa8 ||
              static_cast<unsigned char>(material_name[i + 2]) == 0xa9))
    {
      name += ' ';
      i += 2;
    }
    else {
      name += static_cast<char>(c);
    }
  }
  return "MaterialX source could not be lowered [material \"" + name +
         "\", revision " + std::to_string(revision) + "]: " + reason;
}

bool lower_with_containment(ShaderGraph *graph,
                            string *r_error,
                            const std::function<bool(string *)> &lowering)
{
  const size_t original_node_count = graph ? graph->nodes.size() : 0;
  string reason;
  try {
    return lowering(r_error);
  }
  catch (const std::exception &exception) {
    reason = exception.what();
  }
  catch (...) {
    /* The lowering reads user-authored documents through third-party
     * libraries; whatever they throw must not unwind through sync. */
    reason = "unknown exception";
  }
  if (graph != nullptr) {
    roll_back_added_nodes(graph, original_node_count);
  }
  if (r_error != nullptr) {
    *r_error = "internal error: " + reason;
  }
  return false;
}

bool build_materialx_graph_from_source_registry(const blender::Material &material,
                                                ShaderGraph *graph,
                                                string *r_failure_reason)
{
  if (r_failure_reason != nullptr) {
    r_failure_reason->clear();
  }

  const uint32_t key = materialx_source_key(material.id);
  const materialx::MaterialXSource *source = materialx::source_registry().lookup(key);
  if (source == nullptr) {
    return false;
  }
  const uint64_t revision = source->revision;

  string error;
  const bool lowered = lower_with_containment(graph, &error, [&](string *r_error) {
    return materialx::lower(source->graph, graph, r_error);
  });
  materialx::source_registry().record_lowering(key, revision, lowered, error);
  if (!lowered) {
    error = materialx::describe_lowering_failure(error);
    /* Fail closed: the material stays selected and renders the (empty)
     * graph instead of an unrelated node tree. One stable log line for
     * external log consumers, naming the material and the entry revision
     * that failed; the caller may replace the empty result with the visible
     * error shader (apply_materialx_error_shader). */
    LOG_ERROR << format_lowering_failure_message(BKE_id_name(material.id), revision, error);
    if (r_failure_reason != nullptr) {
      *r_failure_reason = error;
    }
  }
  return true;
}

bool materialx_error_shader_enabled()
{
  /* The Cycles add-on preferences are found the same way the device
   * selection finds them. */
  for (blender::bAddon &addon : blender::U.addons) {
    if (!STREQ(addon.module, "cycles")) {
      continue;
    }
    blender::PointerRNA addon_rna_ptr = RNA_pointer_create_discrete(
        nullptr, blender::RNA_Addon, &addon);
    blender::PointerRNA preferences = RNA_pointer_get(&addon_rna_ptr, "preferences");
    if (preferences.data == nullptr ||
        RNA_struct_find_property(&preferences, "use_materialx_error_shader") == nullptr)
    {
      return false;
    }
    return RNA_boolean_get(&preferences, "use_materialx_error_shader");
  }
  return false;
}

bool apply_materialx_error_shader(unique_ptr<ShaderGraph> &graph, const bool enabled)
{
  if (!enabled) {
    return false;
  }
  /* Whatever the failed lowering left behind is dropped: nothing from a
   * half-lowered graph may leak into the error result. */
  graph = make_unique<ShaderGraph>();
  EmissionNode *emission = graph->create_node<EmissionNode>();
  emission->set_color(make_float3(1.0f, 0.0f, 1.0f));
  emission->set_strength(1.0f);
  graph->connect(emission->output("Emission"), graph->output()->input("Surface"));
  return true;
}

MaterialXSourceStatusReply materialx_source_status_reply(const uint32_t material_session_uid)
{
  MaterialXSourceStatusReply reply;
  materialx::LoweringStatus status;
  if (!materialx::source_registry().status(material_session_uid, &status)) {
    reply.state = "unassigned";
    return reply;
  }
  reply.state = materialx::lowering_state_name(status.state);
  reply.phase = status.phase;
  reply.error = status.error;
  reply.revision = status.revision;
  return reply;
}

bool clear_materialx_source(const uint32_t material_session_uid)
{
  return materialx::source_registry().clear(material_session_uid);
}

#if defined(WITH_USD)
static bool assign_from_usda(const uint32_t material_session_uid,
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

bool assign_materialx_source_from_usda(const uint32_t material_session_uid,
                                       const string &usda,
                                       const string &material_path,
                                       string *r_phase,
                                       string *r_error,
                                       uint64_t *r_revision)
{
  const bool assigned = assign_from_usda(
      material_session_uid, usda, material_path, r_phase, r_error, r_revision);
  if (!assigned) {
    /* Recorded only when the material has no entry; a refused re-assignment
     * keeps the previous entry and its status. */
    materialx::source_registry().record_refusal(material_session_uid, *r_phase, *r_error);
  }
  return assigned;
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
    const ccl::string reason = "MaterialX source assignment requires a valid UsdShadeMaterial";
    ccl::materialx::source_registry().record_refusal(material_session_uid, "parse", reason);
    if (r_error) {
      *r_error = std::string(reason.c_str());
    }
    return false;
  }

  ccl::materialx::Graph source;
  ccl::string error;
  if (!ccl::materialx::read_usdshade_graph(*material, &source, &error)) {
    ccl::materialx::source_registry().record_refusal(material_session_uid, "read", error);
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
