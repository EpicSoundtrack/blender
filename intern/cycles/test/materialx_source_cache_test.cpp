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

#include "materialx/authority.h"
#include "materialx/authority_pipeline.h"
#include "materialx/graph.h"
#include "materialx/source_registry.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"

CCL_NAMESPACE_BEGIN
#include "materialx_standard_surface_defaults_fixtures.h"
namespace {

/* The one measured sync-cost comparison for the source-registry cache, taken
 * while both transports coexist in one binary:
 *
 *   loop A -- the ID-property authority's per-sync cost today: digest check,
 *             USDA parse, anonymous stage open, graph read, lower.
 *   loop B -- the registry's per-sync cost: lower alone, over the Graph
 *             parsed once at assignment.
 *   loop C -- the assignment cost paid once per import/publish: parse + read
 *             into a fresh Graph.
 *
 * The headline number is median(A) - median(B): the per-interactive-sync cost
 * the parse-once registry removes on the canonical standard-surface document.
 * Non-rendering; medians and p90s are reported through RecordProperty and
 * stdout for the retained test log.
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
  const string document_uuid = "00000000-0000-0000-0000-000000000042";

  materialx::Authority authority;
  authority.document_uuid = document_uuid;
  authority.usda_text_name = string(materialx::usda_text_prefix) + document_uuid;
  authority.material_path = material_path;
  authority.usda = usda;
  authority.digest = materialx::usda_sha256_digest(usda);

  /* Loop A: the authority pipeline end to end, as every triggered sync runs
   * it today. */
  const LoopStats loop_a = time_loop([&]() {
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower_usdshade_authority(authority, &graph, &error)) << error;
  });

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

  const int64_t eliminated_us = loop_a.median_us - loop_b.median_us;

  RecordProperty("old_per_sync_median_us", std::to_string(loop_a.median_us));
  RecordProperty("old_per_sync_p90_us", std::to_string(loop_a.p90_us));
  RecordProperty("cached_relower_median_us", std::to_string(loop_b.median_us));
  RecordProperty("cached_relower_p90_us", std::to_string(loop_b.p90_us));
  RecordProperty("assign_parse_read_median_us", std::to_string(loop_c.median_us));
  RecordProperty("assign_parse_read_p90_us", std::to_string(loop_c.p90_us));
  RecordProperty("eliminated_per_sync_median_us", std::to_string(eliminated_us));

  printf("materialx_source_cache: old per-sync (parse+read+lower) median %lld us, p90 %lld us\n",
         (long long)loop_a.median_us,
         (long long)loop_a.p90_us);
  printf("materialx_source_cache: cached re-lower               median %lld us, p90 %lld us\n",
         (long long)loop_b.median_us,
         (long long)loop_b.p90_us);
  printf("materialx_source_cache: assignment (parse+read)       median %lld us, p90 %lld us\n",
         (long long)loop_c.median_us,
         (long long)loop_c.p90_us);
  printf("materialx_source_cache: eliminated per-sync median    %lld us\n",
         (long long)eliminated_us);

  /* The structural claim, kept loose against machine noise: re-lowering the
   * cached graph never costs more than the full re-parse pipeline it
   * replaces. */
  EXPECT_LE(loop_b.median_us, loop_a.median_us);
}

}  // namespace

CCL_NAMESPACE_END
