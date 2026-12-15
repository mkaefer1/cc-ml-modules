build_example(
  NAME rdma_many_to_one
  SOURCE_FILES
    rdma_many_to_one.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_elephant_mouse
  SOURCE_FILES
    rdma_elephant_mice.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_synchronized_burst
  SOURCE_FILES
    rdma_synchronized_bursts.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_all_to_all
  SOURCE_FILES
    rdma_all_to_all.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_one2one
  SOURCE_FILES
    rdma_simple_packet.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libinternet}
    ${libapplications}
    ${libflow-monitor}
)
build_example(
  NAME rdma_2rings
  SOURCE_FILES
    rdma_ring.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_dynamic
  SOURCE_FILES
    rdma_dynamic.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_many2many
  SOURCE_FILES
    rdma_many_to_many.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_disappear
  SOURCE_FILES
    rdma_disappear.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_ml
  SOURCE_FILES
    rdma_ml.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_ml2
  SOURCE_FILES
    rdma_ml2.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
set_source_files_properties(cdf.c PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
build_example(
  NAME rdma_rl_link
  SOURCE_FILES
    rdma_rl_link.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
