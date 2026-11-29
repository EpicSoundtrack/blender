# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ..
  ../../../source/blender/makesrna
  # RNA_prototypes.hh
  ${CMAKE_BINARY_DIR}/source/blender/makesrna
)

set(INC_SYS
)

set(SRC
  camera.cpp
  device.cpp
  display_driver.cpp
  image.cpp
  implicit_sharing.cpp
  geometry.cpp
  light.cpp
  light_linking.cpp
  mesh.cpp
  object.cpp
  object_cull.cpp
  output_driver.cpp
  particles.cpp
  pointcloud.cpp
  curves.cpp
  logging.cpp
  python.cpp
  session.cpp
  shader.cpp
  sync.cpp
  texture_cache.cpp
  viewport.cpp
  volume.cpp

  attribute_convert.h
  CCL_api.h
  device.h
  display_driver.h
  id_map.h
  image.h
  light_linking.h
  object_cull.h
  output_driver.h
  sync.h
  session.h
  util.h
  viewport.h
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::depsgraph
  PRIVATE bf::blenlib
  PRIVATE bf::dna
  PRIVATE bf::imbuf
  PRIVATE bf::geometry
  PRIVATE bf::gpu
  PRIVATE bf::intern::guardedalloc
  PRIVATE bf::intern::clog
  PRIVATE bf::nodes
  PRIVATE bf::nodes::shader
  PRIVATE bf::render
  PRIVATE cycles_bvh
  PRIVATE cycles_device
  PRIVATE cycles_graph
  PRIVATE cycles_kernel
  PRIVATE cycles_scene
  PRIVATE cycles_session
  PRIVATE cycles_subd
  PRIVATE cycles_util

  PRIVATE bf::dependencies::epoxy
  PRIVATE bf::dependencies::optional::python
  PRIVATE bf::dependencies::optional::openimagedenoise
  PRIVATE bf::dependencies::optional::openvdb
  PRIVATE bf::dependencies::optional::osl
)

# MaterialX-only: native USDShade authority lookup and lowering (cycles_materialx).
if(WITH_MATERIALX)
  list(APPEND SRC
    materialx_authority.cpp
    materialx_authority.h
    materialx_source.cpp
    materialx_source.h
  )
  list(APPEND LIB
    PRIVATE cycles_materialx
  )
  if(WITH_USD)
    # materialx_source.cpp parses USDA documents at assignment time.
    list(APPEND LIB
      PRIVATE bf::dependencies::optional::usd
    )
  endif()
endif()

set(ADDON_FILES
  addon/__init__.py
  addon/camera.py
  addon/engine.py
  addon/maketx.py
  addon/operators.py
  addon/osl.py
  addon/presets.py
  addon/properties.py
  addon/ui.py
  addon/version_update.py
)

if(WITH_CYCLES_DEVICE_HIP)
  add_definitions(-DWITH_HIP)
endif()

if(WITH_CYCLES_DEVICE_METAL)
  add_definitions(-DWITH_METAL)
endif()

if(WITH_MOD_FLUID)
  add_definitions(-DWITH_FLUID)
endif()

blender_add_lib(bf_intern_cycles "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")

if(WITH_MATERIALX)
  target_compile_definitions(bf_intern_cycles
    PRIVATE
    WITH_MATERIALX
  )
endif()

add_dependencies(bf_intern_cycles bf_rna)

delayed_install(${CMAKE_CURRENT_SOURCE_DIR} "${ADDON_FILES}" ${CYCLES_INSTALL_PATH})

# Actual localized Material copies and a separate preview Main; no render execution.
if(WITH_GTESTS AND WITH_MATERIALX)
  blender_add_test_suite_lib(cycles_blender_authority
    "materialx_authority_test.cpp"
    "${INC}"
    "${INC_SYS}"
    "${LIB};PRIVATE;bf_intern_cycles"
  )

  # SourceRegistry session_uid semantics under evaluated/localized Material
  # copies, and the registry-first/authority-second sync precedence; no
  # render execution.
  blender_add_test_suite_lib(cycles_blender_source_registry
    "materialx_source_registry_test.cpp"
    "${INC}"
    "${INC_SYS}"
    "${LIB};PRIVATE;bf_intern_cycles;PRIVATE;bf::dependencies::optional::usd"
  )
endif()
