/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/material.h>

#include "materialx/graph.h"
#include "materialx/source_registry.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"

CCL_NAMESPACE_BEGIN
#include "materialx_standard_surface_defaults_fixtures.h"
namespace {

/* The sync-cost regression canary for the source-registry cache. The dual
 * transport window measured a per-sync digest+parse+read+lower loop against
 * these loops in one binary; that earlier headline number is not re-measured
 * here. The canary keeps:
 *
 *   loop B -- the registry's per-sync cost: lower alone, over the Graph
 *             parsed once at assignment.
 *   loop C -- the assignment cost paid once per import/publish: parse + read
 *             into a fresh Graph.
 *
 * Loop B calls materialx::lower() directly; it does not go through the real
 * sync path (build_materialx_graph_from_source_registry). The assertion below
 * therefore guards the per-sync lowering cost against the per-assignment parse
 * cost (loop C): it trips if lower() ever costs more than the parse+read it
 * spares each sync. It does NOT detect parse work creeping back into the real
 * sync path. Non-rendering; medians and p90s are reported through
 * RecordProperty and stdout for the retained log.
 */

constexpr int iterations = 100;

struct LoopStats {
  int64_t median_us;
  int64_t p90_us;
};

LoopStats summarize(std::vector<int64_t> &samples_us)
{
  std::sort(samples_us.begin(), samples_us.end());
  const size_t count = samples_us.size();
  return {samples_us[count / 2], samples_us[(count * 9) / 10]};
}

template<typename Body> LoopStats time_loop(const Body &body)
{
  std::vector<int64_t> samples_us;
  samples_us.reserve(iterations);
  for (int iteration = 0; iteration < iterations; iteration++) {
    const auto start = std::chrono::steady_clock::now();
    body();
    const auto end = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  }
  return summarize(samples_us);
}

TEST(materialx_source_cache, per_sync_relower_beats_per_sync_reparse)
{
  /* The canonical standard-surface document the defaults-completion tests
   * parse and lower: a real, representative fixture, not a toy. */
  const auto &fixture = ss_completion_data::fixtures[0];
  const string usda = fixture.usda;
  const string material_path = "/Looks/Material";

  /* Parse once, as assignment does. */
  const auto parse_and_read = [&](materialx::Graph *source) {
    const pxr::SdfLayerRefPtr layer = pxr::SdfLayer::CreateAnonymous(".usda");
    ASSERT_TRUE(layer && layer->ImportFromString(usda));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::Open(layer);
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath(material_path)));
    ASSERT_TRUE(bool(material));
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, source, &error)) << error;
  };

  materialx::SourceRegistry registry;
  {
    materialx::Graph parsed;
    parse_and_read(&parsed);
    registry.assign(1u, std::move(parsed), "benchmark|" + material_path);
  }
  const materialx::MaterialXSource *entry = registry.lookup(1u);
  ASSERT_NE(entry, nullptr);

  /* Loop B: the registry's per-sync cost -- re-lower the cached Graph. */
  const LoopStats loop_b = time_loop([&]() {
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(entry->graph, &graph, &error)) << error;
  });

  /* Loop C: the once-per-assignment cost -- parse + read a fresh Graph. */
  const LoopStats loop_c = time_loop([&]() {
    materialx::Graph source;
    parse_and_read(&source);
  });

  RecordProperty("cached_relower_median_us", std::to_string(loop_b.median_us));
  RecordProperty("cached_relower_p90_us", std::to_string(loop_b.p90_us));
  RecordProperty("assign_parse_read_median_us", std::to_string(loop_c.median_us));
  RecordProperty("assign_parse_read_p90_us", std::to_string(loop_c.p90_us));

  printf("materialx_source_cache: cached re-lower               median %lld us, p90 %lld us\n",
         (long long)loop_b.median_us,
         (long long)loop_b.p90_us);
  printf("materialx_source_cache: assignment (parse+read)       median %lld us, p90 %lld us\n",
         (long long)loop_c.median_us,
         (long long)loop_c.p90_us);

  /* The structural claim, kept loose against machine noise: re-lowering the
   * cached graph never costs more than the parse+read it spares every sync. */
  EXPECT_LE(loop_b.median_us, loop_c.median_us);
}

}  // namespace

CCL_NAMESPACE_END
