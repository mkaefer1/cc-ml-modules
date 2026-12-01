build_example(
  NAME rdma_simple
  SOURCE_FILES
    rdma_simple.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libinternet}
    ${libapplications}
    ${libflow-monitor}
)

build_example(
  NAME rdma_many_to_many
  SOURCE_FILES
    rdma_many_to_many.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)

build_example(
  NAME rdma_many_comp
  SOURCE_FILES
    rdma_many_comp.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_simple_packet
  SOURCE_FILES
    rdma_simple_packet.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_incast_packets
  SOURCE_FILES
    rdma_incast_packets.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
# rdma_hacc.cc is not in the repository (upstream ns3_rdma lists it but never committed it)
# build_example(
#   NAME rdma_hacc
#   SOURCE_FILES
#     rdma_hacc.cc
#   LIBRARIES_TO_LINK
#     ${libpoint-to-point}
#     ${libtraffic-control}
#     ${libinternet}
#     ${libapplications}
# )

build_example(
  NAME rdma_alltoall
  SOURCE_FILES
    rdma_all_to_all.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)

build_example(
  NAME rdma_elephant_mice
  SOURCE_FILES
    rdma_elephant_mice.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_synchronized_bursts
  SOURCE_FILES
    rdma_synchronized_bursts.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_ring
  SOURCE_FILES
    rdma_ring.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
set_source_files_properties(cdf.c PROPERTIES SKIP_PRECOMPILE_HEADERS ON)