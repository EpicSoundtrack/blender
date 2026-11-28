/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

#include "materialx/graph.h"
#include "materialx/nodedef_registry.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace {

/* The same scaffolding class as the other materialx test TUs, under a
 * file-local name so concurrent suites never share a temp path. */
class TemporaryImage {
 public:
  TemporaryImage()
      : path_(std::filesystem::temp_directory_path() /
              "cycles_materialx_nodedef_registry_test.ppm")
  {
    std::ofstream file(path_, std::ios::binary);
    file << "P6\n1 1\n255\n";
    const char pixel[] = {0, static_cast<char>(255), 0};
    file.write(pixel, sizeof(pixel));
  }

  ~TemporaryImage()
  {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  string path() const
  {
    return path_.string();
  }

 private:
  std::filesystem::path path_;
};

bool stub_validate(const materialx::Node & /*node*/, const materialx::ValidateContext & /*ctx*/)
{
  return true;
}

ShaderOutput *stub_alpha(const materialx::Link & /*link*/,
                         const materialx::Node & /*source*/,
                         const materialx::ResolveContext & /*ctx*/)
{
  return nullptr;
}

}  // namespace

/* The registry refuses a duplicate NodeDef id loudly in every build type
 * (review finding F2): a release build must not silently keep the first
 * handler and dispatch the id to the wrong family. */
TEST(materialx_nodedef_registry, duplicate_registration_aborts_naming_the_colliding_id)
{
  EXPECT_DEATH(
      {
        materialx::NodeDefRegistry registry;
        const materialx::NodeDefHandlers handlers{};
        registry.add("ND_phase3b_duplicate_id", handlers);
        registry.add("ND_phase3b_duplicate_id", handlers);
      },
      "duplicate NodeDef registration for 'ND_phase3b_duplicate_id'");
}

/* A find miss is a nullptr fall-through to the existing chains, never a
 * throw; registered ids come back with exactly the handlers they supplied,
 * including defaulted-null optional hooks (review findings F1 and F6). */
TEST(materialx_nodedef_registry, find_miss_and_unregistered_ids_fall_through_as_nullptr)
{
  materialx::NodeDefRegistry registry;
  EXPECT_EQ(registry.find("ND_phase3b_never_registered"), nullptr);

  materialx::NodeDefHandlers handlers;
  EXPECT_EQ(handlers.validate, nullptr);
  EXPECT_EQ(handlers.lower_create, nullptr);
  EXPECT_EQ(handlers.lower_connect, nullptr);
  EXPECT_EQ(handlers.resolve_output, nullptr);
  EXPECT_EQ(handlers.lowered_color4_alpha, nullptr);
  EXPECT_EQ(handlers.lowered_vector4_w, nullptr);

  handlers.validate = stub_validate;
  registry.add("ND_phase3b_registered_id", handlers);
  const materialx::NodeDefHandlers *found = registry.find("ND_phase3b_registered_id");
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->validate, stub_validate);
  EXPECT_EQ(found->lowered_color4_alpha, nullptr);
  EXPECT_EQ(registry.find("ND_phase3b_other_id"), nullptr);

  /* The global registry falls through the same way for unknown ids. */
  EXPECT_EQ(materialx::nodedef_registry().find("ND_phase3b_not_a_real_nodedef"), nullptr);
}

/* The checked accessors fail through the named-error channel, never a throw
 * (audit C-13): a missing key yields nullptr plus a message naming the node,
 * its nodedef, and the missing key. */
TEST(materialx_nodedef_registry, checked_accessor_miss_produces_the_named_error_not_a_throw)
{
  const unordered_map<string, const materialx::Node *> nodes_by_name;
  unordered_map<string, ShaderNode *> lowered_nodes;
  string error_message;
  const materialx::LowerContext ctx{nullptr, nodes_by_name, lowered_nodes, &error_message};

  materialx::Node node;
  node.name = "Phase3bNode";
  node.nodedef = "ND_phase3b_registered_id";
  node.inputs["present"] = 1.0f;

  EXPECT_EQ(materialx::LowerContext::find(node.inputs, "absent"), nullptr);
  ASSERT_NE(ctx.require(node.inputs, "present", node, "input"), nullptr);
  EXPECT_TRUE(error_message.empty());

  EXPECT_EQ(ctx.require(node.inputs, "absent", node, "input"), nullptr);
  EXPECT_EQ(error_message,
            "MaterialX node 'Phase3bNode' (ND_phase3b_registered_id): missing input 'absent'");

  error_message.clear();
  EXPECT_EQ(ctx.require_lowered("Phase3bNode.Alpha", node), nullptr);
  EXPECT_EQ(error_message,
            "MaterialX node 'Phase3bNode' (ND_phase3b_registered_id): missing lowered node "
            "'Phase3bNode.Alpha'");
}

/* The nullable alpha/W sidecar hooks (review finding F5) are stored per id:
 * a registered id carries exactly the hooks it supplied, other ids fall
 * through, and the worked example -- triplanar's four-component ids -- is
 * wired into the global registry while its other ids keep null hooks. */
TEST(materialx_nodedef_registry, sidecar_hooks_dispatch_for_registered_ids_and_fall_through)
{
  materialx::NodeDefRegistry registry;
  materialx::NodeDefHandlers with_alpha;
  with_alpha.lowered_color4_alpha = stub_alpha;
  registry.add("ND_phase3b_with_alpha", with_alpha);
  registry.add("ND_phase3b_without_alpha", materialx::NodeDefHandlers{});

  const materialx::NodeDefHandlers *registered = registry.find("ND_phase3b_with_alpha");
  ASSERT_NE(registered, nullptr);
  EXPECT_EQ(registered->lowered_color4_alpha, stub_alpha);
  EXPECT_EQ(registered->lowered_vector4_w, nullptr);

  const materialx::NodeDefHandlers *without = registry.find("ND_phase3b_without_alpha");
  ASSERT_NE(without, nullptr);
  EXPECT_EQ(without->lowered_color4_alpha, nullptr);
  EXPECT_EQ(without->lowered_vector4_w, nullptr);

  const materialx::NodeDefHandlers *tri_color4 = materialx::nodedef_registry().find(
      "ND_triplanarprojection_color4");
  ASSERT_NE(tri_color4, nullptr);
  EXPECT_NE(tri_color4->lowered_color4_alpha, nullptr);
  EXPECT_EQ(tri_color4->lowered_vector4_w, nullptr);

  const materialx::NodeDefHandlers *tri_vector4 = materialx::nodedef_registry().find(
      "ND_triplanarprojection_vector4");
  ASSERT_NE(tri_vector4, nullptr);
  EXPECT_EQ(tri_vector4->lowered_color4_alpha, nullptr);
  EXPECT_NE(tri_vector4->lowered_vector4_w, nullptr);

  const materialx::NodeDefHandlers *tri_float = materialx::nodedef_registry().find(
      "ND_triplanarprojection_float");
  ASSERT_NE(tri_float, nullptr);
  EXPECT_EQ(tri_float->lowered_color4_alpha, nullptr);
  EXPECT_EQ(tri_float->lowered_vector4_w, nullptr);
}

/* End-to-end sidecar dispatch: ND_extract_color4(index=3) resolves through
 * lowered_color4_alpha_output() and ND_extract_vector4(index=3) through
 * lowered_vector4_w_output(); with triplanar's branches migrated onto the
 * registry hooks, this wiring proves the chains dispatch registered ids
 * through the hooks and still resolve the family's ".Alpha"/".W" companions. */
TEST(materialx_nodedef_registry, extract_alpha_and_w_off_triplanar_dispatch_through_the_hooks)
{
  const TemporaryImage image_asset;
  materialx::Node position;
  position.name = "Position";
  position.nodedef = "ND_constant_vector3";
  position.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node normal = position;
  normal.name = "Normal";

  const auto make_triplanar = [&](const char *name, const char *nodedef, materialx::Type type) {
    materialx::Node tri;
    tri.name = name;
    tri.nodedef = nodedef;
    tri.asset_inputs["filex"] = image_asset.path();
    tri.asset_inputs["filey"] = image_asset.path();
    tri.asset_inputs["filez"] = image_asset.path();
    tri.links["position"] = {"Position", "out", materialx::Type::Vector3};
    tri.links["normal"] = {"Normal", "out", materialx::Type::Vector3};
    tri.inputs["blend"] = 1.0f;
    tri.int_inputs["upaxis"] = 2;
    tri.string_inputs["filtertype"] = "linear";
    tri.outputs["out"] = type;
    return tri;
  };
  const materialx::Node tri_color4 = make_triplanar(
      "TriColor4", "ND_triplanarprojection_color4", materialx::Type::Color4);
  const materialx::Node tri_vector4 = make_triplanar(
      "TriVector4", "ND_triplanarprojection_vector4", materialx::Type::Vector4);

  materialx::Node alpha;
  alpha.name = "TriAlpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.links["in"] = {"TriColor4", "out", materialx::Type::Color4};
  alpha.int_inputs["index"] = 3;
  alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node w;
  w.name = "TriW";
  w.nodedef = "ND_extract_vector4";
  w.links["in"] = {"TriVector4", "out", materialx::Type::Vector4};
  w.int_inputs["index"] = 3;
  w.outputs["out"] = materialx::Type::Float;

  /* Consumers, so the alpha/W are actually wired rather than merely
   * resolved. */
  materialx::Node consumer;
  consumer.name = "AlphaWSum";
  consumer.nodedef = "ND_add_float";
  consumer.links["in1"] = {"TriAlpha", "out", materialx::Type::Float};
  consumer.links["in2"] = {"TriW", "out", materialx::Type::Float};
  consumer.outputs["out"] = materialx::Type::Float;

  const materialx::Graph source{{position, normal, tri_color4, tri_vector4, alpha, w, consumer}};
  ASSERT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ShaderNode *tri_alpha = nullptr;
  ShaderNode *tri_w = nullptr;
  MathNode *sum = nullptr;
  for (ShaderNode *node : graph.nodes) {
    tri_alpha = node->name == "TriColor4.Alpha" ? node : tri_alpha;
    tri_w = node->name == "TriVector4.W" ? node : tri_w;
    sum = node->name == "AlphaWSum" ? dynamic_cast<MathNode *>(node) : sum;
  }
  ASSERT_NE(tri_alpha, nullptr);
  ASSERT_NE(tri_w, nullptr);
  ASSERT_NE(sum, nullptr);
  ASSERT_NE(sum->input("Value1")->link, nullptr);
  EXPECT_EQ(sum->input("Value1")->link->parent, tri_alpha);
  EXPECT_EQ(sum->input("Value1")->link->name(), ustring("Value"));
  ASSERT_NE(sum->input("Value2")->link, nullptr);
  EXPECT_EQ(sum->input("Value2")->link->parent, tri_w);
  EXPECT_EQ(sum->input("Value2")->link->name(), ustring("Value"));
}

CCL_NAMESPACE_END
