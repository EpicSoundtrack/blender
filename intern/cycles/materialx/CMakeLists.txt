# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ..
)

set(INC_SYS
)

set(SRC
  authority.cpp
  graph.cpp
  lower_closures_combine.cpp
  lower_closures_leaf.cpp
  lower_color.cpp
  lower_color_transform.cpp
  lower_color4.cpp
  lower_color4_adapters.cpp
  lower_combine_separate.cpp
  lower_color4_composite.cpp
  lower_color4_mix.cpp
  lower_conditionals.cpp
  lower_conditionals_predicate.cpp
  lower_convolution.cpp
  lower_core.cpp
  lower_core_matrix.cpp
  lower_extract.cpp
  lower_geometric.cpp
  lower_logic.cpp
  lower_math.cpp
  lower_math_color.cpp
  lower_math_integer.cpp
  lower_math_range.cpp
  lower_math_smoothstep.cpp
  lower_math_vector.cpp
  lower_math_vector4.cpp
  lower_noise.cpp
  lower_ramps.cpp
  lower_random.cpp
  lower_shading_util.cpp
  lower_shapes2d.cpp
  lower_shapes2d_tiled.cpp
  lower_surface_interop.cpp
  lower_surface_models.cpp
  lower_surface_openpbr.cpp
  lower_surface_standard.cpp
  lower_switch.cpp
  lower_textures.cpp
  lower_textures_hextiled.cpp
  lower_textures_misc.cpp
  lower_triplanar.cpp
  lower_vector.cpp
  nodedef_registry.cpp
  sha256.cpp
  source_registry.cpp
)

set(SRC_HEADERS
  authority.h
  graph.h
  nodedef_families.h
  nodedef_registry.h
  sha256.h
  source_registry.h
)

set(LIB
  PUBLIC cycles_scene
)

if(WITH_USD)
  list(APPEND SRC
    authority_pipeline.cpp
    read_closures_combine.cpp
    read_closures_lama.cpp
    read_closures_leaf.cpp
    read_color.cpp
    read_color4.cpp
    read_compositing.cpp
    read_conditionals.cpp
    read_convert.cpp
    read_convolution.cpp
    read_core.cpp
    read_geometric.cpp
    read_gltf_textures.cpp
    read_math.cpp
    read_math_color.cpp
    read_math_integer.cpp
    read_math_vector.cpp
  read_matrix.cpp
    read_noise.cpp
    read_ramps.cpp
    read_random.cpp
    read_shading_util.cpp
    read_shapes2d.cpp
    read_registry.cpp
    read_surface_interop.cpp
    read_surface_models.cpp
    read_textures.cpp
    read_textures_hextiled.cpp
    read_textures_misc.cpp
    read_triplanar.cpp
  read_vector.cpp
  read_vector_adapters.cpp
    usdshade_reader.cpp
  )
  list(APPEND SRC_HEADERS
    authority_pipeline.h
    read_families.h
    read_registry.h
    usdshade_reader.h
  )
  list(APPEND LIB
    PRIVATE bf::dependencies::optional::usd
    PRIVATE bf::dependencies::optional::python
  )
  if(WITH_MATERIALX)
    list(APPEND LIB
      PRIVATE MaterialXCore
      PRIVATE MaterialXFormat
    )
  endif()
endif()

include_directories(${INC})
include_directories(SYSTEM ${INC_SYS})

cycles_add_library(cycles_materialx "${LIB}" ${SRC} ${SRC_HEADERS})

if(WITH_MATERIALX)
  target_compile_definitions(cycles_materialx
    PRIVATE
    WITH_MATERIALX
  )
endif()

if(WITH_USD)
  # MSVC's conformant preprocessor (/Zc:preprocessor) combined with a Debug
  # config's empty-valued _DEBUG macro breaks oneTBB's TBB_USE_DEBUG
  # auto-detection in tbb/version.h (included transitively via USD headers),
  # producing a "fatal error C1017: invalid integer constant expression".
  # Same known issue and same fix as intern/cycles/hydra/CMakeLists.txt.
  target_compile_definitions(cycles_materialx
    PRIVATE
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
endif()
