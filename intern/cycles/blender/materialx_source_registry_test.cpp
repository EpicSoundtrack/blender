/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"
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
 * ID-header behavior the registry lookup depends on, standing in for the
 * Text-pointer localization contract of MaterialXTextDependency once the
 * ID-property authority is deleted. */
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
  Material *evaluated_copy()
  {
    ID *copy = BKE_libblock_alloc_notest(ID_MA);
    EXPECT_NE(BKE_id_copy_ex(nullptr,
                             &material->id,
                             &copy,
                             LIB_ID_COPY_LOCALIZE | LIB_ID_CREATE_NO_ALLOCATE |
                                 LIB_ID_COPY_SET_COPIED_ON_WRITE),
              nullptr);
    copy->orig_id = &material->id;
    return reinterpret_cast<Material *>(copy);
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

TEST_F(MaterialXSourceRegistryLocalization, PreviewLocalizedCopyReUidsAndMissesRegistry)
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
   * lineage does not survive this copy shape and the registry lookup
   * misses. While both transports coexist the preview copy falls through to
   * the ID-property authority / node-tree arm; a preview path for
   * registry-fed materials needs its own carrier before the authority can
   * go away. */
  EXPECT_NE(copy->session_uid, material->id.session_uid);
  EXPECT_EQ(copy->orig_id, nullptr);
  EXPECT_EQ(materialx::source_registry().lookup(materialx_source_key(*copy)), nullptr);

  /* The original still resolves. */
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

}  // namespace
CCL_NAMESPACE_END
