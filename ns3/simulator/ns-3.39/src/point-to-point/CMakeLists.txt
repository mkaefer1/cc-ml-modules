set(mpi_sources)
set(mpi_headers)
set(mpi_libraries)

if(${ENABLE_MPI})
  set(mpi_sources
      model/point-to-point-remote-channel.cc
  )
  set(mpi_headers
      model/point-to-point-remote-channel.h
  )
  set(mpi_libraries
      ${libmpi}
      ${MPI_CXX_LIBRARIES}
  )
endif()

build_lib(
  LIBNAME point-to-point
  SOURCE_FILES
    ${mpi_sources}
    helper/point-to-point-helper.cc
    model/point-to-point-channel.cc
    model/point-to-point-net-device.cc
    model/ppp-header.cc
    model/cn-header.cc
    model/pause-header.cc
    model/pint.cc
    model/qbb-channel.cc
    model/qbb-header.cc
    model/qbb-net-device.cc
    model/qbb-remote-channel.cc
    model/rdma-driver.cc
    model/rdma-hw.cc
    model/cc-ml.cc
    model/rdma-queue-pair.cc
    model/switch-mmu.cc
    model/switch-node.cc
    helper/qbb-helper.cc
  HEADER_FILES
    ${mpi_headers}
    helper/point-to-point-helper.h
    model/point-to-point-channel.h
    model/point-to-point-net-device.h
    model/ppp-header.h
    model/cn-header.h
    model/pause-header.h
    model/pint.h
    model/qbb-channel.h
    model/qbb-header.h
    model/qbb-net-device.h
    model/qbb-remote-channel.h
    model/rdma-driver.h
    model/rdma-hw.h
    model/cc-ml.h
    model/rdma-queue-pair.h
    model/switch-mmu.h
    model/switch-node.h
    model/trace-format.h
    helper/qbb-helper.h
    helper/sim-setting.h
  LIBRARIES_TO_LINK ${libnetwork}
                    ${mpi_libraries}
                    ${internet}
  TEST_SOURCES test/point-to-point-test.cc
)

# CC mode 12: cc-ml-modules modules (model/cc-ml.h), compiled in from the build setup that `ccml sim` generates in
# cc-ml-modules (out/sim/cc_ml.cmake, used by default if it exists; or configure with -DCC_ML_SIM_CMAKE=<file>)
set(CC_ML_SIM_CMAKE "" CACHE FILEPATH "cc-ml-modules build setup (ccml sim), default <cc-ml-modules>/out/sim/cc_ml.cmake")
set(_cc_ml_cmake "${CC_ML_SIM_CMAKE}")
if(NOT _cc_ml_cmake)
  get_filename_component(_cc_ml_cmake "${PROJECT_SOURCE_DIR}/../../../out/sim/cc_ml.cmake" ABSOLUTE)
endif()
if(EXISTS "${_cc_ml_cmake}")
  include("${_cc_ml_cmake}")
  message(STATUS "cc-ml: modules ${CC_ML_MODULES} from ${_cc_ml_cmake}")
  set(_cc_ml_target ${libpoint-to-point})
  if(TARGET ${libpoint-to-point}-obj)
    set(_cc_ml_target ${libpoint-to-point}-obj)
  endif()
  target_sources(${_cc_ml_target} PRIVATE ${CC_ML_SOURCES})
  target_include_directories(${_cc_ml_target} PRIVATE ${CC_ML_INCLUDE_DIRS})
  set_source_files_properties(model/cc-ml.cc PROPERTIES COMPILE_DEFINITIONS CC_ML_ENABLED)
else()
  message(STATUS "cc-ml: no modules (${_cc_ml_cmake} not found, run `ccml sim` in cc-ml-modules)")
endif()
