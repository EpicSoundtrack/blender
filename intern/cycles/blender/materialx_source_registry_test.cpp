/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"
#if defined(WITH_USD)
#  include <pxr/usd/sdf/layer.h>
#  include <pxr/usd/usd/stage.h>
#  include <pxr/usd/usdShade/material.h>
#endif
#include "blender/CCL_api.h"
#include "blender/materialx_authority.h"
#include "blender/materialx_source.h"
#include "materialx/source_registry.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "MEM_guardedalloc.h"
#include "BKE_gtest_base.hh"
#include "BKE_idprop.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_text.h"
#include "DNA_material_types.h"
#include "DNA_text_types.h"

CCL_NAMESPACE_BEGIN
namespace {
using namespace blender;

/* SourceRegistry session_uid semantics under the two Material copy shapes
 * Cycles actually meets: depsgraph-evaluated copies (what shader sync
 * iterates) and material-preview localized copies. These pin the measured
 * ID-header behavior the registry lookup depends on -- including the
 * localization alias that carries the original's entry to its re-uided
 * preview copy -- standing in for the Text-pointer localization contract of
 * MaterialXTextDependency once the ID-property authority is deleted. */
class MaterialXSourceRegistryLocalization : public bke::BlenderGTestBase {
 protected:
  Main *main = nullptr;
  Material *material = nullptr;
  const string usda = "#usda 1.0\ndef Material \"Material\" {}\n";
  const string document_uuid = "00000000-0000-0000-0000-000000000007";

  void SetUp() override
  {
    main = BKE_main_new();
    material = static_cast<Material *>(BKE_id_new(main, ID_MA, "Source"));
    materialx::source_registry().clear_all();
  }
  void TearDown() override
  {
    materialx::source_registry().clear_all();
    BKE_main_free(main);
  }

  materialx::Graph graph_with_float_constant(const char *node_name, const float value)
  {
    materialx::Graph source;
    materialx::Node constant;
    constant.name = node_name;
    constant.nodedef = "ND_dot_float";
    constant.inputs["in"] = value;
    constant.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(constant));
    return source;
  }

  uint64_t assign_constant(const char *node_name, const float value)
  {
    return materialx::source_registry().assign(material->id.session_uid,
                                               graph_with_float_constant(node_name, value),
                                               string("test|") + node_name);
  }

  /* Same copy shape as the depsgraph's evaluated-copy expansion (allocation
   * as in IDNode::init_copy_on_write, the in-place copy as in
   * id_copy_inplace_no_main, orig_id as in deg_tag_eval_copy_id). */
  Material *evaluated_copy_of(Material *source)
  {
    ID *copy = BKE_libblock_alloc_notest(ID_MA);
    EXPECT_NE(BKE_id_copy_ex(nullptr,
                             &source->id,
                             &copy,
                             LIB_ID_COPY_LOCALIZE | LIB_ID_CREATE_NO_ALLOCATE |
                                 LIB_ID_COPY_SET_COPIED_ON_WRITE),
              nullptr);
    copy->orig_id = &source->id;
    return reinterpret_cast<Material *>(copy);
  }

  Material *evaluated_copy()
  {
    return evaluated_copy_of(material);
  }

  void free_evaluated_copy(Material *copy)
  {
    /* Same teardown order as the depsgraph's evaluated-copy destruction. */
    BKE_libblock_free_datablock(&copy->id, 0);
    BKE_libblock_free_data(&copy->id, false);
    MEM_delete(&copy->id);
  }

  bool lowered_value_node_present(ShaderGraph &graph, const char *node_name)
  {
    for (ShaderNode *node : graph.nodes) {
      if (string(node->name.c_str()) == node_name) {
        return dynamic_cast<ValueNode *>(node) != nullptr;
      }
    }
    return false;
  }

  void set_string(const char *key, const string &value)
  {
    IDP_ReplaceInGroup(material->id.properties, IDP_NewString(value.c_str(), key));
  }
};

TEST_F(MaterialXSourceRegistryLocalization, EvaluatedCopyResolvesEntryThroughOriginal)
{
  assign_constant("Constant", 0.25f);

  Material *copy = evaluated_copy();
  /* The evaluated ID header is rebuilt, not copied: the copy does not carry
   * the original's session_uid, it points at the original through orig_id. */
  EXPECT_NE(copy->id.session_uid, material->id.session_uid);
  ASSERT_EQ(copy->id.orig_id, &material->id);
  EXPECT_EQ(materialx_source_key(copy->id), material->id.session_uid);

  const materialx::MaterialXSource *source = materialx::source_registry().lookup(
      materialx_source_key(copy->id));
  ASSERT_NE(source, nullptr);
  ASSERT_EQ(source->graph.nodes.size(), 1u);
  EXPECT_EQ(source->graph.nodes[0].name, "Constant");
  free_evaluated_copy(copy);
}

TEST_F(MaterialXSourceRegistryLocalization, PreviewLocalizedCopyMissesUntilAliasedThenResolves)
{
  assign_constant("Constant", 0.25f);

  /* Same localization flags as editors/render/render_preview.cc:duplicate_ids. */
  ID *copy = BKE_id_copy_ex(nullptr,
                            &material->id,
                            nullptr,
                            LIB_ID_CREATE_LOCAL | LIB_ID_COPY_LOCALIZE | LIB_ID_COPY_NO_ANIMDATA);
  ASSERT_NE(copy, nullptr);

  /* Measured, load-bearing for the later authority deletion: a preview
   * localized copy gets a FRESH session_uid and a null orig_id, so uid
   * lineage does not survive this copy shape and the bare registry lookup
   * MISSES. This is why the localization carrier below exists; keep these
   * assertions so a Blender-side change to either fact is caught here. */
  EXPECT_NE(copy->session_uid, material->id.session_uid);
  EXPECT_EQ(copy->orig_id, nullptr);
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(*copy)), nullptr);

  /* The carrier, in the exact call shape duplicate_ids uses right after
   * making the copy: the copy's fresh uid becomes a lookup alias of the
   * original's, and the copy now resolves the original's entry. */
  blender::CCL_materialx_alias_material_source(copy->session_uid, material->id.session_uid);
  const materialx::MaterialXSource *via_copy = materialx::source_registry().lookup(
      materialx_source_key(*copy));
  ASSERT_NE(via_copy, nullptr);
  EXPECT_EQ(via_copy, materialx::source_registry().lookup(material->id.session_uid));

  /* What preview shader sync actually iterates: a depsgraph-EVALUATED copy
   * of the localized copy. Its orig_id points at the localized copy, so the
   * key hop lands on the copy's fresh uid and the alias resolves it. */
  Material *evaluated = evaluated_copy_of(reinterpret_cast<Material *>(copy));
  ASSERT_EQ(evaluated->id.orig_id, copy);
  const materialx::MaterialXSource *via_evaluated = materialx::source_registry().lookup(
      materialx_source_key(evaluated->id));
  ASSERT_NE(via_evaluated, nullptr);
  ASSERT_EQ(via_evaluated->graph.nodes.size(), 1u);
  EXPECT_EQ(via_evaluated->graph.nodes[0].name, "Constant");
  free_evaluated_copy(evaluated);

  /* The free seam, in the exact call shape preview_id_copy_free uses: the
   * alias dies with the copy (idempotently), the original's entry does not. */
  EXPECT_TRUE(blender::CCL_materialx_unalias_material_source(copy->session_uid));
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(*copy)), nullptr);
  EXPECT_FALSE(blender::CCL_materialx_unalias_material_source(copy->session_uid));

  /* The original resolves directly throughout. */
  EXPECT_NE(materialx::source_registry().lookup(materialx_source_key(material->id)), nullptr);
  BKE_id_free(nullptr, copy);
}

TEST_F(MaterialXSourceRegistryLocalization, LookupNeverFallsBackToADifferentMaterial)
{
  Material *other = static_cast<Material *>(BKE_id_new(main, ID_MA, "Other"));
  assign_constant("Constant", 0.25f);

  /* A material without an entry misses even while another material's entry
   * exists, and a cleared entry never resolves through anything else. */
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(other->id)), nullptr);
  EXPECT_TRUE(materialx::source_registry().clear(material->id.session_uid));
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(material->id)), nullptr);
}

TEST_F(MaterialXSourceRegistryLocalization, EvaluatedCopySeesCurrentAssignmentOnly)
{
  const uint64_t first = assign_constant("First", 0.25f);
  Material *copy = evaluated_copy();

  const uint64_t second = assign_constant("Second", 0.5f);
  EXPECT_LT(first, second);

  /* The copy resolves the CURRENT assignment, not the one that existed when
   * the copy was made. */
  const materialx::MaterialXSource *source = materialx::source_registry().lookup(
      materialx_source_key(copy->id));
  ASSERT_NE(source, nullptr);
  EXPECT_EQ(source->revision, second);
  ASSERT_EQ(source->graph.nodes.size(), 1u);
  EXPECT_EQ(source->graph.nodes[0].name, "Second");

  EXPECT_TRUE(materialx::source_registry().clear(material->id.session_uid));
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(copy->id)), nullptr);
  free_evaluated_copy(copy);
}

TEST_F(MaterialXSourceRegistryLocalization, RegistryTakesPrecedenceAndFallsThroughToAuthority)
{
  /* A material carrying BOTH transports: a valid ID-property authority
   * (fixture shape from the MaterialXTextDependency tests) and a registry
   * entry. */
  Text *text = BKE_text_add(main,
                            (string(materialx::usda_text_prefix) + document_uuid).c_str());
  txt_insert_buf(text, usda.c_str(), int(usda.size()));
  material->id.properties = IDP_New(IDP_GROUP, nullptr, "properties");
  IDPropertyTemplate enabled = {};
  enabled.i = 1;
  IDP_AddToGroup(material->id.properties,
                 IDP_New(IDP_BOOLEAN, &enabled, materialx::authority_enabled_property));
  set_string(materialx::document_uuid_property, document_uuid);
  set_string(materialx::document_digest_property, materialx::usda_sha256_digest(usda));
  set_string(materialx::document_usda_text_property, text->id.name + 2);
  set_string(materialx::material_path_property, "/Material");
  ASSERT_TRUE(find_blender_materialx_authority(*material, *main).is_valid());

  assign_constant("RegistryConstant", 0.25f);

  /* Registry first: the sync seam selects the registry entry's graph. */
  ShaderGraph lowered;
  EXPECT_TRUE(build_materialx_graph_from_source_registry(*material, &lowered));
  EXPECT_TRUE(lowered_value_node_present(lowered, "RegistryConstant"));

  /* Authority second: with the entry cleared the seam reports no selection,
   * and the still-intact ID-property authority remains valid for the
   * caller's fall-through arm. */
  EXPECT_TRUE(materialx::source_registry().clear(material->id.session_uid));
  ShaderGraph fallthrough_graph;
  EXPECT_FALSE(build_materialx_graph_from_source_registry(*material, &fallthrough_graph));
  EXPECT_TRUE(find_blender_materialx_authority(*material, *main).is_valid());
}

#if defined(WITH_USD)

/* The importer feeder seam: CCL_materialx_assign_material_source and the
 * Python feeder's core, each against a real in-memory UsdShadeMaterial. */

const char *mtlx_surface_usda =
    "#usda 1.0\n"
    "def Material \"Material\"\n"
    "{\n"
    "    token outputs:mtlx:surface.connect = </Material/Surface.outputs:out>\n"
    "    def Shader \"Surface\"\n"
    "    {\n"
    "        uniform token info:id = \"ND_standard_surface_surfaceshader\"\n"
    "        token outputs:out\n"
    "    }\n"
    "}\n";

const char *unreadable_surface_usda =
    "#usda 1.0\n"
    "def Material \"Material\"\n"
    "{\n"
    "    token outputs:mtlx:surface.connect = </Material/Surface.outputs:out>\n"
    "    def Shader \"Surface\"\n"
    "    {\n"
    "        uniform token info:id = \"ND_not_a_real_nodedef\"\n"
    "        token outputs:out\n"
    "    }\n"
    "}\n";

pxr::UsdShadeMaterial usd_material_from(const char *usda, pxr::UsdStageRefPtr *r_stage)
{
  const pxr::SdfLayerRefPtr layer = pxr::SdfLayer::CreateAnonymous(".usda");
  EXPECT_TRUE(layer && layer->ImportFromString(usda));
  *r_stage = pxr::UsdStage::Open(layer);
  EXPECT_TRUE(bool(*r_stage));
  return pxr::UsdShadeMaterial((*r_stage)->GetPrimAtPath(pxr::SdfPath("/Material")));
}

TEST_F(MaterialXSourceRegistryLocalization, CclAssignMaterialSourceFeedsRegistry)
{
  pxr::UsdStageRefPtr stage;
  const pxr::UsdShadeMaterial usd_material = usd_material_from(mtlx_surface_usda, &stage);
  ASSERT_TRUE(bool(usd_material));

  std::string error;
  ASSERT_TRUE(blender::CCL_materialx_assign_material_source(
      material->id.session_uid, &usd_material, &error))
      << error;

  const materialx::MaterialXSource *source = materialx::source_registry().lookup(
      material->id.session_uid);
  ASSERT_NE(source, nullptr);
  ASSERT_FALSE(source->graph.nodes.empty());
  EXPECT_EQ(source->graph.nodes[0].nodedef, "ND_standard_surface_surfaceshader");
  /* Identity carries root-layer identifier and prim path, split by '|'. */
  EXPECT_NE(source->identity.find("|/Material"), string::npos);

  /* The rollback seam drops exactly this entry. */
  EXPECT_TRUE(blender::CCL_materialx_clear_material_source(material->id.session_uid));
  EXPECT_EQ(materialx::source_registry().lookup(material->id.session_uid), nullptr);
  EXPECT_FALSE(blender::CCL_materialx_clear_material_source(material->id.session_uid));
}

TEST_F(MaterialXSourceRegistryLocalization, CclAssignRejectsUnreadableMaterialWithoutAnEntry)
{
  pxr::UsdStageRefPtr stage;
  const pxr::UsdShadeMaterial usd_material = usd_material_from(unreadable_surface_usda, &stage);
  ASSERT_TRUE(bool(usd_material));

  std::string error;
  EXPECT_FALSE(blender::CCL_materialx_assign_material_source(
      material->id.session_uid, &usd_material, &error));
  EXPECT_FALSE(error.empty());
  /* Fail closed: a rejected read assigns nothing, so the importer's Preview
   * Surface conversion stays the material's only form. */
  EXPECT_EQ(materialx::source_registry().lookup(material->id.session_uid), nullptr);

  std::string null_error;
  EXPECT_FALSE(
      blender::CCL_materialx_assign_material_source(material->id.session_uid, nullptr, &null_error));
  EXPECT_FALSE(null_error.empty());
}

TEST_F(MaterialXSourceRegistryLocalization, AssignSourceFromUsdaReportsPhases)
{
  string phase;
  string error;
  uint64_t revision = 0;
  const uint32_t key = material->id.session_uid;

  /* Unparseable document. */
  EXPECT_FALSE(assign_materialx_source_from_usda(
      key, "not a usda document", "/Material", &phase, &error, &revision));
  EXPECT_EQ(phase, "parse");
  EXPECT_FALSE(error.empty());

  /* Non-absolute prim path. */
  EXPECT_FALSE(assign_materialx_source_from_usda(
      key, mtlx_surface_usda, "Material", &phase, &error, &revision));
  EXPECT_EQ(phase, "parse");

  /* Missing material prim. */
  EXPECT_FALSE(assign_materialx_source_from_usda(
      key, mtlx_surface_usda, "/Missing", &phase, &error, &revision));
  EXPECT_EQ(phase, "parse");

  /* Readable document, unreadable material graph. */
  EXPECT_FALSE(assign_materialx_source_from_usda(
      key, unreadable_surface_usda, "/Material", &phase, &error, &revision));
  EXPECT_EQ(phase, "read");
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(materialx::source_registry().lookup(key), nullptr);

  /* Success: parsed once, read, assigned. */
  EXPECT_TRUE(assign_materialx_source_from_usda(
      key, mtlx_surface_usda, "/Material", &phase, &error, &revision));
  EXPECT_EQ(phase, "assigned");
  EXPECT_EQ(error, "");
  EXPECT_GT(revision, 0u);
  const materialx::MaterialXSource *source = materialx::source_registry().lookup(key);
  ASSERT_NE(source, nullptr);
  EXPECT_EQ(source->revision, revision);
}

#endif /* WITH_USD */

}  // namespace
CCL_NAMESPACE_END
