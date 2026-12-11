#ifndef DEFINES_H_
#define DEFINES_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "nnet_utils/nnet_types.h"
#include <array>
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <tuple>


// hls-fpga-machine-learning insert numbers

// hls-fpga-machine-learning insert layer-precision
typedef ap_fixed<16,1,AP_RND_CONV,AP_SAT,0> input_t;
typedef ap_fixed<39,13> Dense_MatMul_0_accum_t;
typedef ap_fixed<39,13> Dense_MatMul_0_result_t;
typedef ap_fixed<10,8,AP_RND_CONV,AP_SAT_SYM,0> weight82_t;
typedef ap_fixed<32,6,AP_RND_CONV,AP_SAT,0> bias82_t;
typedef ap_uint<1> layer82_index;
typedef ap_ufixed<10,2,AP_RND_CONV,AP_SAT,0> layer60_t;
typedef ap_fixed<18,8> Relu_0_table_t;
typedef ap_fixed<28,12> Dense_MatMul_1_accum_t;
typedef ap_fixed<28,12> Dense_MatMul_1_result_t;
typedef ap_fixed<10,2,AP_RND_CONV,AP_SAT_SYM,0> weight83_t;
typedef ap_fixed<10,-1,AP_RND_CONV,AP_SAT,0> bias83_t;
typedef ap_uint<1> layer83_index;
typedef ap_ufixed<10,2,AP_RND_CONV,AP_SAT,0> layer64_t;
typedef ap_fixed<18,8> Relu_1_table_t;
typedef ap_fixed<27,10> Dense_MatMul_2_accum_t;
typedef ap_fixed<27,10> Dense_MatMul_2_result_t;
typedef ap_fixed<10,1,AP_RND_CONV,AP_SAT_SYM,0> weight84_t;
typedef ap_fixed<10,0,AP_RND_CONV,AP_SAT,0> bias84_t;
typedef ap_uint<1> layer84_index;
typedef ap_ufixed<10,1,AP_RND_CONV,AP_SAT,0> layer68_t;
typedef ap_fixed<18,8> Relu_2_table_t;
typedef ap_fixed<28,7> Dense_MatMul_3_accum_t;
typedef ap_fixed<12,2,AP_RND_CONV,AP_SAT,0> result_t;
typedef ap_fixed<12,0,AP_RND_CONV,AP_SAT_SYM,0> weight85_t;
typedef ap_fixed<12,-2,AP_RND_CONV,AP_SAT,0> bias85_t;
typedef ap_uint<1> layer85_index;

// hls-fpga-machine-learning insert emulator-defines


#endif
