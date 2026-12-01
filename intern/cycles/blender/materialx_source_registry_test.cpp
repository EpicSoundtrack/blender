/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"
#include <cstring>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <vector>
#if defined(WITH_USD)
#  include <pxr/usd/sdf/layer.h>
#  include <pxr/usd/usd/stage.h>
#  include <pxr/usd/usdShade/material.h>
#endif
#include "blender/CCL_api.h"
#include "blender/materialx_source.h"
#include "materialx/source_registry.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
/* The Cycles log macros (LOG, CHECK, DCHECK and their variants) replace glog's
 * in this file, which the test headers above already pulled in; the
 * redefinition itself is intended. */
#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4005)
#endif
#include "util/log.h"
#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
#include "MEM_guardedalloc.h"
#include "BKE_gtest_base.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "DNA_material_types.h"

CCL_NAMESPACE_BEGIN
namespace {
using namespace blender;

/* SourceRegistry session_uid semantics under the two Material copy shapes
 * Cycles actually meets: depsgraph-evaluated copies (what shader sync
 * iterates) and material-preview localized copies. These pin the measured
 * ID-header behavior the registry lookup depends on -- including the
 * localization alias that carries the original's entry to its re-uided
 * preview copy. */
class MaterialXSourceRegistryLocalization : public bke::BlenderGTestBase {
 protected:
  Main *main = nullptr;
  Material *material = nullptr;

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

  materialx::Graph graph_with_unsupported_nodedef()
  {
    materialx::Graph source;
    materialx::Node node;
    node.name = "Unsupported";
    node.nodedef = "ND_not_a_registered_nodedef";
    node.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(node));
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

  /* No socket of a surviving node refers to a socket that is not one of the
   * graph's own: every input link is an output of a node in the graph and every
   * output link list holds inputs of nodes in the graph. Only pointer values
   * are compared, nothing is dereferenced through a stale link. */
  static void expect_links_stay_inside(ShaderGraph &graph)
  {
    std::set<const ShaderInput *> inputs;
    std::set<const ShaderOutput *> outputs;
    for (ShaderNode *node : graph.nodes) {
      inputs.insert(node->inputs.begin(), node->inputs.end());
      outputs.insert(node->outputs.begin(), node->outputs.end());
    }
    for (ShaderNode *node : graph.nodes) {
      for (const ShaderInput *input : node->inputs) {
        EXPECT_TRUE(input->link == nullptr || outputs.count(input->link) == 1)
            << "input " << input->name().c_str() << " of " << node->name.c_str();
      }
      for (const ShaderOutput *output : node->outputs) {
        for (const ShaderInput *consumer : output->links) {
          EXPECT_EQ(inputs.count(consumer), 1u)
              << "output " << output->name().c_str() << " of " << node->name.c_str();
        }
      }
    }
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

  /* Measured, load-bearing: a preview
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

TEST_F(MaterialXSourceRegistryLocalization, RegistryMembershipSelectsAndClearDeselects)
{
  /* Registry membership IS MaterialX selection: the sync seam selects the
   * entry's graph while one exists, and reports no selection once it is
   * cleared so the caller falls through to the material's node-tree path. */
  assign_constant("RegistryConstant", 0.25f);

  ShaderGraph lowered;
  EXPECT_TRUE(build_materialx_graph_from_source_registry(*material, &lowered));
  EXPECT_TRUE(lowered_value_node_present(lowered, "RegistryConstant"));

  EXPECT_TRUE(materialx::source_registry().clear(material->id.session_uid));
  ShaderGraph fallthrough_graph;
  EXPECT_FALSE(build_materialx_graph_from_source_registry(*material, &fallthrough_graph));
  EXPECT_FALSE(lowered_value_node_present(fallthrough_graph, "RegistryConstant"));
}

TEST_F(MaterialXSourceRegistryLocalization, FailingSourceRecordsLowerFailedWithReason)
{
  const uint32_t key = material->id.session_uid;
  const uint64_t revision = materialx::source_registry().assign(
      key, graph_with_unsupported_nodedef(), "test|unsupported");

  ShaderGraph graph;
  const size_t node_count_before = graph.nodes.size();
  string reason = "stale";
  /* The material stays selected: true is returned even though lowering failed. */
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  EXPECT_FALSE(reason.empty());
  EXPECT_NE(reason, "stale");
  EXPECT_EQ(reason.find('\n'), string::npos);

  materialx::LoweringStatus status;
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::LowerFailed);
  EXPECT_EQ(status.phase, "lower");
  EXPECT_EQ(status.error, reason);
  EXPECT_EQ(status.revision, revision);

  /* The recording changes nothing the graph shows: the destination graph is
   * exactly what lower() alone leaves behind. */
  ShaderGraph direct;
  string direct_error;
  EXPECT_FALSE(materialx::lower(graph_with_unsupported_nodedef(), &direct, &direct_error));
  EXPECT_EQ(graph.nodes.size(), direct.nodes.size());
  EXPECT_EQ(graph.nodes.size(), node_count_before);
  EXPECT_EQ(materialx::describe_lowering_failure(direct_error), reason);

  /* Every further sync of the same failing revision records again. */
  ShaderGraph again;
  string again_reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &again, &again_reason));
  EXPECT_EQ(again_reason, reason);
}

TEST_F(MaterialXSourceRegistryLocalization, SuccessRecordsLowered)
{
  const uint64_t revision = assign_constant("Recorded", 0.25f);

  ShaderGraph graph;
  string reason = "stale";
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  EXPECT_TRUE(reason.empty());
  EXPECT_TRUE(lowered_value_node_present(graph, "Recorded"));

  materialx::LoweringStatus status;
  ASSERT_TRUE(materialx::source_registry().status(material->id.session_uid, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Lowered);
  EXPECT_EQ(status.phase, "lower");
  EXPECT_TRUE(status.error.empty());
  EXPECT_EQ(status.revision, revision);

  /* A sync of the depsgraph-evaluated copy records on the original. */
  materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|replaced");
  Material *copy = evaluated_copy();
  ShaderGraph copy_graph;
  string copy_reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*copy, &copy_graph, &copy_reason));
  EXPECT_FALSE(copy_reason.empty());
  ASSERT_TRUE(materialx::source_registry().status(material->id.session_uid, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::LowerFailed);
  free_evaluated_copy(copy);
}

TEST_F(MaterialXSourceRegistryLocalization, UnassignedMaterialReturnsFalseAndRecordsNothing)
{
  ShaderGraph graph;
  string reason = "stale";
  EXPECT_FALSE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  EXPECT_TRUE(reason.empty());

  materialx::LoweringStatus status;
  EXPECT_FALSE(materialx::source_registry().status(material->id.session_uid, &status));
}

TEST_F(MaterialXSourceRegistryLocalization, ThrowingLoweringIsContainedAndRolledBack)
{
  ShaderGraph graph;
  EmissionNode *kept = graph.create_node<EmissionNode>();
  const size_t node_count_before = graph.nodes.size();

  string error;
  const bool lowered = lower_with_containment(&graph, &error, [&](string *) {
    EmissionNode *added = graph.create_node<EmissionNode>();
    graph.connect(added->output("Emission"), graph.output()->input("Surface"));
    graph.connect(kept->output("Emission"), added->input("Color"));
    throw std::out_of_range("table lookup failed");
    return true;
  });

  EXPECT_FALSE(lowered);
  EXPECT_EQ(error, "internal error: table lookup failed");
  EXPECT_EQ(graph.nodes.size(), node_count_before);
  /* No surviving node keeps a link into a removed one. */
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  EXPECT_TRUE(kept->output("Emission")->links.empty());

  /* A lowering that does not throw passes through untouched. */
  string passthrough_error = "unchanged";
  EXPECT_TRUE(lower_with_containment(&graph, &passthrough_error, [](string *) { return true; }));
  EXPECT_EQ(passthrough_error, "unchanged");
  EXPECT_FALSE(lower_with_containment(&graph, &passthrough_error, [](string *r_error) {
    *r_error = "plain failure";
    return false;
  }));
  EXPECT_EQ(passthrough_error, "plain failure");
}

TEST_F(MaterialXSourceRegistryLocalization, RollbackNeverUnlinksAnUnlinkedSocket)
{
  /* ShaderGraph::disconnect(ShaderInput *) requires a link: it asserts in
   * assert-enabled builds and clears the `simplified` flag in every build.
   * Rolling back a node none of whose sockets were ever linked must therefore
   * not go through it. The flag is the observable that also holds in builds
   * without asserts: it stays as the lowering left it. */
  ShaderGraph graph;
  const size_t node_count_before = graph.nodes.size();

  string error;
  const bool lowered = lower_with_containment(&graph, &error, [&](string *) {
    graph.create_node<EmissionNode>();
    graph.simplified = true;
    throw std::runtime_error("unlinked sockets only");
    return true;
  });

  EXPECT_FALSE(lowered);
  EXPECT_EQ(error, "internal error: unlinked sockets only");
  EXPECT_EQ(graph.nodes.size(), node_count_before);
  EXPECT_TRUE(graph.simplified);
}

TEST_F(MaterialXSourceRegistryLocalization, NonStandardExceptionIsContainedAndRolledBack)
{
  struct NotAStandardException {
    int code;
  };

  ShaderGraph graph;
  EmissionNode *kept = graph.create_node<EmissionNode>();
  const size_t node_count_before = graph.nodes.size();

  string error = "stale";
  const bool lowered = lower_with_containment(&graph, &error, [&](string *) {
    EmissionNode *added = graph.create_node<EmissionNode>();
    graph.connect(added->output("Emission"), graph.output()->input("Surface"));
    graph.connect(kept->output("Emission"), added->input("Color"));
    throw NotAStandardException{7};
    return true;
  });

  EXPECT_FALSE(lowered);
  EXPECT_EQ(error, "internal error: unknown exception");
  EXPECT_EQ(graph.nodes.size(), node_count_before);
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  EXPECT_TRUE(kept->output("Emission")->links.empty());

  /* The reason is optional at the boundary. */
  EXPECT_FALSE(lower_with_containment(&graph, nullptr, [](string *) -> bool {
    throw NotAStandardException{8};
  }));
}

TEST_F(MaterialXSourceRegistryLocalization,
       FailureReportedByReturningFalseIsRolledBackWithoutDanglingLinks)
{
  ShaderGraph graph;
  ValueNode *source_value = graph.create_node<ValueNode>();
  EmissionNode *kept_emission = graph.create_node<EmissionNode>();
  EmissionNode *target_emission = graph.create_node<EmissionNode>();
  /* A link between two surviving nodes is not the lowering's and stays. */
  graph.connect(source_value->output("Value"), kept_emission->input("Strength"));
  const size_t node_count_before = graph.nodes.size();

  string error = "stale";
  const bool lowered = lower_with_containment(&graph, &error, [&](string *r_error) {
    /* A lowering that connects into the output node's Surface input and into
     * a surviving node's input, takes a surviving node's output, and then
     * reports failure by returning false instead of throwing. */
    EmissionNode *added = graph.create_node<EmissionNode>();
    ValueNode *added_value = graph.create_node<ValueNode>();
    graph.connect(added->output("Emission"), graph.output()->input("Surface"));
    graph.connect(source_value->output("Value"), added->input("Strength"));
    graph.connect(added_value->output("Value"), target_emission->input("Strength"));
    EXPECT_NE(graph.output()->input("Surface")->link, nullptr);
    EXPECT_NE(target_emission->input("Strength")->link, nullptr);
    *r_error = "stub failure";
    return false;
  });

  EXPECT_FALSE(lowered);
  EXPECT_EQ(error, "stub failure");
  EXPECT_EQ(graph.nodes.size(), node_count_before);
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  EXPECT_EQ(target_emission->input("Strength")->link, nullptr);
  EXPECT_EQ(source_value->output("Value")->links.size(), 1u);
  EXPECT_EQ(kept_emission->input("Strength")->link, source_value->output("Value"));
  expect_links_stay_inside(graph);

  /* The graph is usable: the next lowering of a good source succeeds. */
  ASSERT_TRUE(materialx::lower(graph_with_float_constant("After", 0.25f), &graph, &error));
  EXPECT_TRUE(lowered_value_node_present(graph, "After"));
  expect_links_stay_inside(graph);
}

TEST_F(MaterialXSourceRegistryLocalization,
       FailureWithErrorShaderPreferenceLeavesExactlyOneEmission)
{
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  ValueNode *source_value = graph->create_node<ValueNode>();
  const size_t node_count_before = graph->nodes.size();

  string error;
  ASSERT_FALSE(lower_with_containment(graph.get(), &error, [&](string *r_error) {
    EmissionNode *added = graph->create_node<EmissionNode>();
    graph->connect(added->output("Emission"), graph->output()->input("Surface"));
    graph->connect(source_value->output("Value"), added->input("Strength"));
    *r_error = "stub failure";
    return false;
  }));
  EXPECT_EQ(graph->nodes.size(), node_count_before);
  EXPECT_EQ(graph->output()->input("Surface")->link, nullptr);
  EXPECT_TRUE(source_value->output("Value")->links.empty());

  /* The seam's next step with the preference on: the one magenta Emission and
   * nothing else, no link left over from the failed lowering. */
  ASSERT_TRUE(apply_materialx_error_shader(graph, true));
  ASSERT_EQ(graph->nodes.size(), 2u);
  EmissionNode *emission = nullptr;
  for (ShaderNode *node : graph->nodes) {
    if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
      emission = candidate;
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(graph->output()->input("Surface")->link, nullptr);
  EXPECT_EQ(graph->output()->input("Surface")->link->parent, emission);
  EXPECT_EQ(graph->output()->input("Volume")->link, nullptr);
  EXPECT_EQ(graph->output()->input("Displacement")->link, nullptr);
  for (const ShaderInput *input : emission->inputs) {
    EXPECT_EQ(input->link, nullptr);
  }
  EXPECT_EQ(emission->output("Emission")->links.size(), 1u);
  expect_links_stay_inside(*graph);
}

TEST_F(MaterialXSourceRegistryLocalization, RollbackIsNullSafeAndIdempotent)
{
  materialx::roll_back_lowered_nodes(nullptr, 0);

  ShaderGraph graph;
  ValueNode *source_value = graph.create_node<ValueNode>();
  const size_t original = graph.nodes.size();
  const auto add_linked_nodes = [&]() {
    EmissionNode *added = graph.create_node<EmissionNode>();
    graph.connect(added->output("Emission"), graph.output()->input("Surface"));
    graph.connect(source_value->output("Value"), added->input("Strength"));
  };

  add_linked_nodes();
  materialx::roll_back_lowered_nodes(&graph, original);
  EXPECT_EQ(graph.nodes.size(), original);
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  EXPECT_TRUE(source_value->output("Value")->links.empty());

  /* Again, and with a count above the current size: nothing changes and the
   * graph never grows. */
  materialx::roll_back_lowered_nodes(&graph, original);
  materialx::roll_back_lowered_nodes(&graph, original + 5);
  EXPECT_EQ(graph.nodes.size(), original);

  /* A lowering that already rolled itself back before reporting failure. */
  string error;
  EXPECT_FALSE(lower_with_containment(&graph, &error, [&](string *r_error) {
    add_linked_nodes();
    materialx::roll_back_lowered_nodes(&graph, original);
    *r_error = "self rolled back";
    return false;
  }));
  EXPECT_EQ(error, "self rolled back");
  EXPECT_EQ(graph.nodes.size(), original);
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  expect_links_stay_inside(graph);
}

TEST_F(MaterialXSourceRegistryLocalization, StatusReplyNamesEveryState)
{
  const uint32_t key = material->id.session_uid;

  MaterialXSourceStatusReply reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "unassigned");
  EXPECT_EQ(reply.phase, "");
  EXPECT_EQ(reply.error, "");
  EXPECT_EQ(reply.revision, 0u);

  materialx::source_registry().record_refusal(key, "read", "reader refused");
  reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "refused");
  EXPECT_EQ(reply.phase, "read");
  EXPECT_EQ(reply.error, "reader refused");
  EXPECT_EQ(reply.revision, 0u);

  const uint64_t revision = assign_constant("Reported", 0.25f);
  reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "assigned");
  EXPECT_EQ(reply.phase, "assigned");
  EXPECT_EQ(reply.error, "");
  EXPECT_EQ(reply.revision, revision);

  ShaderGraph lowered;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &lowered));
  reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "lowered");
  EXPECT_EQ(reply.phase, "lower");
  EXPECT_EQ(reply.error, "");
  EXPECT_EQ(reply.revision, revision);

  const uint64_t failing_revision = materialx::source_registry().assign(
      key, graph_with_unsupported_nodedef(), "test|unsupported");
  ShaderGraph failed;
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &failed, &reason));
  reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "lower_failed");
  EXPECT_EQ(reply.phase, "lower");
  EXPECT_EQ(reply.error, reason);
  EXPECT_EQ(reply.revision, failing_revision);

  /* The error text is present exactly for the two failure states. */
  EXPECT_FALSE(reply.error.empty());
}

TEST_F(MaterialXSourceRegistryLocalization, StatusReplyErrorsAreSingleLine)
{
  const uint32_t key = material->id.session_uid;

  materialx::source_registry().record_refusal(key, "read", "first line\r\nsecond line\n");
  EXPECT_EQ(materialx_source_status_reply(key).error, "first line second line");

  const uint64_t revision = assign_constant("Reported", 0.25f);
  materialx::source_registry().record_lowering(key, revision, false, "\n  failed\nbecause\n");
  const MaterialXSourceStatusReply reply = materialx_source_status_reply(key);
  EXPECT_EQ(reply.state, "lower_failed");
  EXPECT_EQ(reply.error.find_first_of("\r\n"), string::npos);
  EXPECT_FALSE(reply.error.empty());
}

TEST_F(MaterialXSourceRegistryLocalization, StatusReplyIsReadOnlyAndFollowsClear)
{
  const uint32_t key = material->id.session_uid;
  assign_constant("Reported", 0.25f);

  /* Reading never changes the state it reports. */
  const MaterialXSourceStatusReply first = materialx_source_status_reply(key);
  const MaterialXSourceStatusReply second = materialx_source_status_reply(key);
  EXPECT_EQ(first.state, "assigned");
  EXPECT_EQ(second.state, first.state);
  EXPECT_EQ(second.revision, first.revision);

  /* Clearing, repeatedly, leaves the material unassigned. */
  EXPECT_TRUE(clear_materialx_source(key));
  EXPECT_FALSE(clear_materialx_source(key));
  const MaterialXSourceStatusReply cleared = materialx_source_status_reply(key);
  EXPECT_EQ(cleared.state, "unassigned");
  EXPECT_EQ(cleared.revision, 0u);

  /* A preview alias reports the original's state. */
  assign_constant("Reported", 0.5f);
  materialx::source_registry().alias(key + 1000u, key);
  EXPECT_EQ(materialx_source_status_reply(key + 1000u).state, "assigned");
}

TEST_F(MaterialXSourceRegistryLocalization, PrefOffFailureLeavesGraphUnchanged)
{
  materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|unsupported");

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, graph.get(), &reason));
  ASSERT_FALSE(reason.empty());

  /* With the preference off the failed graph is exactly what lower() alone
   * leaves behind, and nothing is replaced. */
  ShaderGraph direct;
  string direct_error;
  EXPECT_FALSE(materialx::lower(graph_with_unsupported_nodedef(), &direct, &direct_error));
  const ShaderGraph *const failed_graph = graph.get();
  const size_t failed_node_count = graph->nodes.size();
  EXPECT_FALSE(apply_materialx_error_shader(graph, false));
  EXPECT_EQ(graph.get(), failed_graph);
  EXPECT_EQ(graph->nodes.size(), failed_node_count);
  EXPECT_EQ(graph->nodes.size(), direct.nodes.size());
  for (ShaderNode *node : graph->nodes) {
    EXPECT_EQ(dynamic_cast<EmissionNode *>(node), nullptr);
  }
}

TEST_F(MaterialXSourceRegistryLocalization, PrefOnFailureYieldsOneMagentaEmission)
{
  materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|unsupported");

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, graph.get(), &reason));
  ASSERT_FALSE(reason.empty());

  ASSERT_TRUE(apply_materialx_error_shader(graph, true));

  /* The output node plus exactly one Emission. */
  ASSERT_EQ(graph->nodes.size(), 2u);
  EmissionNode *emission = nullptr;
  for (ShaderNode *node : graph->nodes) {
    if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
      EXPECT_EQ(emission, nullptr);
      emission = candidate;
    }
  }
  ASSERT_NE(emission, nullptr);
  EXPECT_EQ(emission->get_color(), make_float3(1.0f, 0.0f, 1.0f));
  EXPECT_EQ(emission->get_strength(), 1.0f);

  /* Surface only: Volume and Displacement stay unconnected. */
  OutputNode *output = graph->output();
  ASSERT_NE(output->input("Surface")->link, nullptr);
  EXPECT_EQ(output->input("Surface")->link->parent, emission);
  EXPECT_EQ(output->input("Volume")->link, nullptr);
  EXPECT_EQ(output->input("Displacement")->link, nullptr);
}

TEST_F(MaterialXSourceRegistryLocalization, PrefOnSuccessUntouched)
{
  assign_constant("Passing", 0.25f);

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  string reason = "stale";
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, graph.get(), &reason));

  /* A passing graph reports no failure reason, which is the gate in front of
   * the error shader, so the lowered graph is never replaced. */
  EXPECT_TRUE(reason.empty());
  EXPECT_TRUE(lowered_value_node_present(*graph, "Passing"));
  for (ShaderNode *node : graph->nodes) {
    EXPECT_EQ(dynamic_cast<EmissionNode *>(node), nullptr);
  }
}

TEST_F(MaterialXSourceRegistryLocalization, EnabledReadsFalseWhenAddonMissing)
{
  /* No Cycles add-on preferences exist in the test process. */
  EXPECT_FALSE(materialx_error_shader_enabled());
}

/* The failure log line. The pattern is the one a log scraper uses to read the
 * reason out of either form of the line: one capture group, the reason; the
 * bracketed attribution never enters it. */
const char *const lowering_line_pattern =
    R"re(MaterialX source could not be lowered(?: \[material "[^\r\n]*?", revision \d+\])?:\s*(.+?)\s*$)re";
/* The attributed form alone, with the name and the revision captured. */
const char *const attributed_line_pattern =
    R"re(^MaterialX source could not be lowered \[material "([^\r\n]*?)", revision (\d+)\]: (.*)$)re";

struct NameCase {
  const char *label;
  string name;
  string expected_name;
};

std::vector<NameCase> lowering_name_cases()
{
  return {
      {"plain", "Wood", "Wood"},
      {"spaces", "Brushed Steel 02", "Brushed Steel 02"},
      {"brackets and colons", "a]: b [c:d]", "a]: b [c:d]"},
      {"quotes", "say \"hi\"", "say 'hi'"},
      {"only a quote", "\"", "'"},
      {"terminator lookalike", "x\", revision 9]: y", "x', revision 9]: y"},
      {"terminator lookalike twice",
       "\", revision 1]: \", revision 2]: ",
       "', revision 1]: ', revision 2]: "},
      {"line breaks", "a\r\nb\nc\rd", "a  b c d"},
      {"tab and delete", "a\tb\x7f"
                         "c",
       "a b c"},
      {"nul", string("a\0b", 3), "a b"},
      {"line break then terminator", "x\n\", revision 3]: y", "x ', revision 3]: y"},
      {"unicode kept",
       "caf"
       "\xc3\xa9"
       " "
       "\xe6\x97\xa5"
       "\xe6\x9c\xac",
       "caf"
       "\xc3\xa9"
       " "
       "\xe6\x97\xa5"
       "\xe6\x9c\xac"},
      {"unicode line separators",
       "a"
       "\xc2\x85"
       "b"
       "\xe2\x80\xa8"
       "c"
       "\xe2\x80\xa9"
       "d",
       "a b c d"},
      {"look-alike code points kept",
       "\xe2\x80\xa7"
       "\xc2\xa0"
       "\xc2\x86"
       "\xe2\x80\xb0",
       "\xe2\x80\xa7"
       "\xc2\xa0"
       "\xc2\x86"
       "\xe2\x80\xb0"},
      {"truncated sequence kept", "x\xe2\x80", "x\xe2\x80"},
      {"empty", "", ""},
  };
}

/* Replaces the Cycles log sink for its lifetime and records every message.
 * The sink is a plain function pointer, so the records live in statics. */
class ScopedLogCapture {
 public:
  ScopedLogCapture()
  {
    messages().clear();
    log_init([](const LogLevel level,
                const char * /*file_line*/,
                const char * /*func*/,
                const char *msg) {
      std::lock_guard<std::mutex> lock(mutex());
      messages().push_back(string(log_level_to_string(level)) + "|" + msg);
    });
  }
  ~ScopedLogCapture()
  {
    log_init(nullptr);
  }

  /* Each entry is "<LEVEL>|<message>". */
  static std::vector<string> &messages()
  {
    static std::vector<string> storage;
    return storage;
  }

 private:
  static std::mutex &mutex()
  {
    static std::mutex storage;
    return storage;
  }
};

TEST_F(MaterialXSourceRegistryLocalization, LoweringFailureMessageHasTheExactAttributedForm)
{
  EXPECT_EQ(
      format_lowering_failure_message("Wood", 7, "MaterialX node 'n' (ND_x) rejected by validate()"),
      "MaterialX source could not be lowered [material \"Wood\", revision 7]: "
      "MaterialX node 'n' (ND_x) rejected by validate()");

  /* The revision is plain decimal over the whole uint64 range. */
  EXPECT_EQ(format_lowering_failure_message("M", 0, "r"),
            "MaterialX source could not be lowered [material \"M\", revision 0]: r");
  EXPECT_EQ(format_lowering_failure_message("M", 4294967296ull, "r"),
            "MaterialX source could not be lowered [material \"M\", revision 4294967296]: r");
  EXPECT_EQ(format_lowering_failure_message("M", 18446744073709551615ull, "r"),
            "MaterialX source could not be lowered [material \"M\", revision "
            "18446744073709551615]: r");

  /* The reason is copied verbatim, nothing is trimmed or quoted. */
  EXPECT_EQ(format_lowering_failure_message("M", 1, "  spaced: \"q\" [b]  "),
            "MaterialX source could not be lowered [material \"M\", revision 1]:   spaced: "
            "\"q\" [b]  ");

  /* The unattributed form (no bracketed segment) is never produced. */
  EXPECT_EQ(
      format_lowering_failure_message("M", 1, "r").find("MaterialX source could not be lowered: "),
      string::npos);
}

TEST_F(MaterialXSourceRegistryLocalization, LoweringFailureMessageSanitizesTheName)
{
  for (const NameCase &name_case : lowering_name_cases()) {
    SCOPED_TRACE(name_case.label);
    EXPECT_EQ(format_lowering_failure_message(name_case.name, 12, "why"),
              "MaterialX source could not be lowered [material \"" + name_case.expected_name +
                  "\", revision 12]: why");
  }

  /* Very long names are kept whole: no truncation, no change. */
  const string long_name(100000, 'n');
  const string long_line = format_lowering_failure_message(long_name, 5, "why");
  EXPECT_EQ(long_line,
            "MaterialX source could not be lowered [material \"" + long_name +
                "\", revision 5]: why");
}

TEST_F(MaterialXSourceRegistryLocalization, LoweringFailureMessageMatchesTheConsumerPattern)
{
  const std::regex consumer(lowering_line_pattern);
  const std::regex attributed(attributed_line_pattern);

  std::vector<NameCase> cases = lowering_name_cases();
  cases.push_back({"long", string(400, 'n'), string(400, 'n')});
  for (const NameCase &name_case : cases) {
    SCOPED_TRACE(name_case.label);
    const string reason = "MaterialX node 'a' (ND_b) rejected by validate()";
    const string line = format_lowering_failure_message(name_case.name, 12, reason);

    /* One line, no matter what the name held. */
    EXPECT_EQ(line.find_first_of("\r\n"), string::npos);
    EXPECT_EQ(line.find('\0'), string::npos);

    /* The consumer's one capture group is exactly the reason. */
    std::smatch match;
    ASSERT_TRUE(std::regex_search(line, match, consumer));
    ASSERT_EQ(match.size(), 2u);
    EXPECT_EQ(match[1].str(), reason);

    /* And the bracketed segment ends at the real terminator: the name and
     * the revision come back as written. */
    std::smatch parts;
    ASSERT_TRUE(std::regex_match(line, parts, attributed));
    EXPECT_EQ(parts[1].str(), name_case.expected_name);
    EXPECT_EQ(parts[2].str(), "12");
    EXPECT_EQ(parts[3].str(), reason);
  }

  /* The plain, unattributed line is also an alternative of the pattern, for
   * hosts that emit it; the seam always emits the attributed form. */
  std::smatch plain;
  const string plain_line = "MaterialX source could not be lowered: because";
  ASSERT_TRUE(std::regex_search(plain_line, plain, consumer));
  EXPECT_EQ(plain[1].str(), "because");
}

TEST_F(MaterialXSourceRegistryLocalization, FailureReasonIsTrimmedAndSplitLikeTheConsumerPattern)
{
  struct ReasonCase {
    const char *label;
    string raw;
    string expected;
  };
  const string unrecorded(materialx::unrecorded_lowering_failure_reason);
  const std::vector<ReasonCase> cases = {
      {"ascii", " \t why \r\n", "why"},
      {"no-break space ends", "\xc2\xa0why\xc2\xa0", "why"},
      {"next line ends", "\xc2\x85why\xc2\x85", "why"},
      {"line and paragraph separator ends", "\xe2\x80\xa8why\xe2\x80\xa9", "why"},
      {"vertical tab, form feed, separators", "\x0bwhy\x0c\x1c\x1d\x1e\x1f", "why"},
      {"other unicode spaces",
       "\xe1\x9a\x80\xe2\x80\x83why\xe2\x80\xaf\xe2\x81\x9f\xe3\x80\x80",
       "why"},
      {"line-splitting characters inside collapse",
       "a\xe2\x80\xa8"
       "b\xc2\x85"
       "c\x0b\x0c"
       "d",
       "a b c d"},
      {"no-break space inside is kept",
       "a\xc2\xa0"
       "b",
       "a\xc2\xa0"
       "b"},
      {"only whitespace", "\xc2\xa0\xe2\x80\xa8\x0b \xe3\x80\x80", unrecorded},
      {"text is kept", "caf\xc3\xa9", "caf\xc3\xa9"},
      {"truncated sequence is kept", "x\xe2\x80", "x\xe2\x80"},
      {"overlong form is not a space",
       "\xe0\x82\x85"
       "x",
       "\xe0\x82\x85"
       "x"},
  };

  /* std::regex's \s is the ASCII class, so the equality on the bytes below is
   * what pins the Unicode part; the line must still match whatever the reason
   * held and capture exactly the described reason. */
  const std::regex consumer(lowering_line_pattern);
  for (const ReasonCase &reason_case : cases) {
    SCOPED_TRACE(reason_case.label);
    const string reason = materialx::describe_lowering_failure(reason_case.raw);
    EXPECT_EQ(reason, reason_case.expected);
    EXPECT_EQ(materialx::describe_lowering_failure(reason), reason);

    const string line = format_lowering_failure_message("M", 3, reason);
    std::smatch match;
    ASSERT_TRUE(std::regex_search(line, match, consumer));
    ASSERT_EQ(match.size(), 2u);
    EXPECT_EQ(match[1].str(), reason);
  }
}

TEST_F(MaterialXSourceRegistryLocalization, FailedLoweringLogsTheAttributedLineOnce)
{
  const uint64_t revision = materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|unsupported");

  ScopedLogCapture capture;
  ShaderGraph graph;
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  ASSERT_FALSE(reason.empty());

  /* Exactly one line, at error level, in the attributed form, carrying the
   * same reason the caller and the status record hold. */
  ASSERT_EQ(ScopedLogCapture::messages().size(), 1u);
  EXPECT_EQ(ScopedLogCapture::messages()[0],
            "ERROR|MaterialX source could not be lowered [material \"Source\", revision " +
                std::to_string(revision) + "]: " + reason);
  EXPECT_EQ(ScopedLogCapture::messages()[0].find("MaterialX source could not be lowered: "),
            string::npos);

  materialx::LoweringStatus status;
  ASSERT_TRUE(materialx::source_registry().status(material->id.session_uid, &status));
  EXPECT_EQ(status.error, reason);
  EXPECT_EQ(status.revision, revision);
}

TEST_F(MaterialXSourceRegistryLocalization, FailedLoweringLogNamesTheMaterialAndTheCurrentRevision)
{
  /* A hostile name, written straight into the ID: the seam sanitizes it. */
  const char hostile[] = "bad\"name\n\", revision 9]: x";
  ASSERT_LT(sizeof(hostile), sizeof(material->id.name) - 2);
  std::memcpy(material->id.name + 2, hostile, sizeof(hostile));

  materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|first");
  const uint64_t second = materialx::source_registry().assign(
      material->id.session_uid, graph_with_unsupported_nodedef(), "test|second");

  /* A depsgraph-evaluated copy keeps the name and resolves the entry. */
  Material *copy = evaluated_copy();
  ScopedLogCapture capture;
  ShaderGraph graph;
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*copy, &graph, &reason));
  free_evaluated_copy(copy);

  ASSERT_EQ(ScopedLogCapture::messages().size(), 1u);
  const string &line = ScopedLogCapture::messages()[0];
  EXPECT_EQ(line,
            "ERROR|MaterialX source could not be lowered [material \"bad'name ', revision 9]: "
            "x\", revision " +
                std::to_string(second) + "]: " + reason);
  EXPECT_EQ(line.find_first_of("\r\n"), string::npos);

  std::smatch match;
  ASSERT_TRUE(std::regex_search(line, match, std::regex(lowering_line_pattern)));
  EXPECT_EQ(match[1].str(), reason);
}

TEST_F(MaterialXSourceRegistryLocalization, SuccessfulLoweringLogsNoFailureLine)
{
  assign_constant("Passing", 0.5f);

  ScopedLogCapture capture;
  ShaderGraph graph;
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  EXPECT_TRUE(reason.empty());
  for (const string &message : ScopedLogCapture::messages()) {
    EXPECT_EQ(message.find("could not be lowered"), string::npos);
  }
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

/* A burley diffuse leaf under a per-channel (non-uniform) ND_multiply_bsdfC.
 * The leaf's `weight` is the only thing varied between the two documents. */
string burley_under_per_channel_tint_usda(const char *weight)
{
  return string(
             "#usda 1.0\n"
             "def Material \"Material\"\n"
             "{\n"
             "    token outputs:mtlx:surface.connect = </Material/Surface.outputs:out>\n"
             "    def Shader \"Surface\"\n"
             "    {\n"
             "        uniform token info:id = \"ND_surface\"\n"
             "        token inputs:bsdf.connect = </Material/Multiply.outputs:out>\n"
             "        token outputs:out\n"
             "    }\n"
             "    def Shader \"Multiply\"\n"
             "    {\n"
             "        uniform token info:id = \"ND_multiply_bsdfC\"\n"
             "        token inputs:in1.connect = </Material/Leaf.outputs:out>\n"
             "        color3f inputs:in2 = (0.2, 0.5, 0.9)\n"
             "        token outputs:out\n"
             "    }\n"
             "    def Shader \"Leaf\"\n"
             "    {\n"
             "        uniform token info:id = \"ND_burley_diffuse_bsdf\"\n"
             "        color3f inputs:color = (0.5, 0.6, 0.7)\n"
             "        float inputs:roughness = 0.4\n"
             "        float inputs:weight = ") +
         weight +
         "\n"
         "        token outputs:out\n"
         "    }\n"
         "}\n";
}

TEST_F(MaterialXSourceRegistryLocalization, SourceFailingAfterTheConnectPassLeavesNoDanglingLinks)
{
  const uint32_t key = material->id.session_uid;
  string phase;
  string error;
  uint64_t revision = 0;

  /* Control: with a unit weight the same document lowers. */
  ASSERT_TRUE(assign_materialx_source_from_usda(
      key, burley_under_per_channel_tint_usda("1"), "/Material", &phase, &error, &revision))
      << error;
  {
    ShaderGraph lowered;
    string reason;
    ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &lowered, &reason));
    EXPECT_TRUE(reason.empty()) << reason;
    EXPECT_NE(lowered.output()->input("Surface")->link, nullptr);
  }

  /* A weighted leaf passes validate() and the node-creation and connection
   * passes, which connect the closure into the output node's Surface input,
   * and is refused only by the per-channel post-pass. */
  ASSERT_TRUE(assign_materialx_source_from_usda(
      key, burley_under_per_channel_tint_usda("0.5"), "/Material", &phase, &error, &revision))
      << error;
  ShaderGraph graph;
  const size_t node_count_before = graph.nodes.size();
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  EXPECT_NE(reason.find("unweighted diffuse leaf"), string::npos) << reason;

  EXPECT_EQ(graph.nodes.size(), node_count_before);
  EXPECT_EQ(graph.output()->input("Surface")->link, nullptr);
  EXPECT_EQ(graph.output()->input("Volume")->link, nullptr);
  EXPECT_EQ(graph.output()->input("Displacement")->link, nullptr);
  expect_links_stay_inside(graph);

  materialx::LoweringStatus status;
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::LowerFailed);
  EXPECT_EQ(status.error, reason);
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

TEST_F(MaterialXSourceRegistryLocalization, RefusedAssignmentsAreRecordedWhenNoEntryExists)
{
  const uint32_t key = material->id.session_uid;
  materialx::LoweringStatus status;

  /* The importer feeder: an unreadable material records the reader's reason. */
  pxr::UsdStageRefPtr stage;
  const pxr::UsdShadeMaterial usd_material = usd_material_from(unreadable_surface_usda, &stage);
  ASSERT_TRUE(bool(usd_material));
  std::string error;
  ASSERT_FALSE(blender::CCL_materialx_assign_material_source(key, &usd_material, &error));
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Refused);
  EXPECT_EQ(status.phase, "read");
  EXPECT_EQ(status.error, string(error.c_str()));
  EXPECT_EQ(status.revision, 0u);

  /* The importer feeder: no material at all. */
  materialx::source_registry().clear_all();
  ASSERT_FALSE(blender::CCL_materialx_assign_material_source(key, nullptr, &error));
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Refused);
  EXPECT_EQ(status.phase, "parse");
  EXPECT_FALSE(status.error.empty());

  /* The Python feeder's core records its own phase and text. */
  materialx::source_registry().clear_all();
  string phase;
  string python_error;
  uint64_t revision = 0;
  ASSERT_FALSE(assign_materialx_source_from_usda(
      key, "not a usda document", "/Material", &phase, &python_error, &revision));
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Refused);
  EXPECT_EQ(status.phase, "parse");
  EXPECT_EQ(status.error, python_error);

  /* A later successful assignment replaces the refusal. */
  ASSERT_TRUE(assign_materialx_source_from_usda(
      key, mtlx_surface_usda, "/Material", &phase, &python_error, &revision));
  ASSERT_TRUE(materialx::source_registry().status(key, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);
  EXPECT_EQ(status.revision, revision);
}

TEST_F(MaterialXSourceRegistryLocalization, RefusedReassignLeavesPreviousEntryAndStatus)
{
  const uint32_t key = material->id.session_uid;
  string phase;
  string error;
  uint64_t revision = 0;
  ASSERT_TRUE(assign_materialx_source_from_usda(
      key, mtlx_surface_usda, "/Material", &phase, &error, &revision));

  ShaderGraph graph;
  string reason;
  ASSERT_TRUE(build_materialx_graph_from_source_registry(*material, &graph, &reason));
  materialx::LoweringStatus before;
  ASSERT_TRUE(materialx::source_registry().status(key, &before));

  uint64_t refused_revision = 0;
  ASSERT_FALSE(assign_materialx_source_from_usda(
      key, unreadable_surface_usda, "/Material", &phase, &error, &refused_revision));
  EXPECT_EQ(phase, "read");

  /* The previous entry and its status survive the refusal unchanged. */
  const materialx::MaterialXSource *source = materialx::source_registry().lookup(key);
  ASSERT_NE(source, nullptr);
  EXPECT_EQ(source->revision, revision);
  materialx::LoweringStatus after;
  ASSERT_TRUE(materialx::source_registry().status(key, &after));
  EXPECT_EQ(after.state, before.state);
  EXPECT_EQ(after.phase, before.phase);
  EXPECT_EQ(after.error, before.error);
  EXPECT_EQ(after.revision, revision);
}

#endif /* WITH_USD */

}  // namespace
CCL_NAMESPACE_END
